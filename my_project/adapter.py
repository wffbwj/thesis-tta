"""
MA-RTA (Memory-Augmented Robust Test-Time Adaptation) 适配器

本模块实现了完整的测试时适应流程，整合了以下技术：
- Teacher-Student 架构（带 EMA 更新）
- 基于熵的样本筛选
- 类别平衡回放的记忆库
- 双视图增强（时域加噪 + 频域掩码）
- 鲁棒损失计算（SLR + 教师一致性）
- 时间感知重加权
- 多样性加权

参考架构流程:
    数据流 (Input Stream)
          ↓
    [Teacher Model] → 推理
          ↓
    [Entropy Filter] → 筛选不可靠样本
          ↓
          ├──> [Memory Bank] → 存储可靠样本
          ↓
    [Batch Re-Composition] → 混合当前样本 + 记忆样本
          ↓
    [Dual-View Augmentation] → 生成双视图（时域加噪 + 频域掩码）
          ↓
    [Student Model] → 前向传播 + 训练
          ↓
    [Loss Calculation] → SLR Loss + 教师一致性 Loss
          ↓
    [Weighted Loss] → 时间权重 × 多样性权重
          ↓
    [EMA Update] → 更新 Teacher 参数

使用示例:
    >>> from my_project.adapter import MA_RTA_Adapter
    >>> adapter = MA_RTA_Adapter(model, optimizer, memory_bank, loss_fn)
    >>> for x, _ in test_loader:
    ...     outputs = adapter.adapt_and_predict(x)
"""

from typing import Optional, Tuple, Dict, Any
from copy import deepcopy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from my_project.components import (
    CSTU, 
    SoftLikelihoodRatio, 
    SymmetricCrossEntropy,
    DualViewAugmentation,
)


class MA_RTA_Adapter(nn.Module):
    """
    MA-RTA (Memory-Augmented Robust Test-Time Adaptation) 适配器
    
    本类实现了完整的测试时适应流程，整合了多种先进技术：
    
    1. **Teacher-Student 架构** (CoTTA): 
       - Teacher 通过 EMA 提供稳定的伪标签
       - Student 从筛选后的样本中学习
    
    2. **熵筛选** (EATA):
       - 过滤高熵（不可靠）样本
       - 仅在置信预测上进行适应
    
    3. **记忆库** (RoTTA):
       - 使用类别平衡策略存储可靠样本
       - 回放以防止灾难性遗忘
    
    4. **双视图增强**:
       - 时域加噪：添加高斯噪声
       - 频域掩码：随机遮住部分频率
       - 强制两个视图的一致性
    
    5. **鲁棒损失** (ROID):
       - SLR Loss: 抗噪声的伪标签损失
       - 教师一致性 Loss: 两个视图都逼近教师预测
    
    6. **时间感知重加权** (RoTTA):
       - 新样本权重更高，适应分布变化
    
    7. **多样性加权**:
       - 根据与记忆库的相似度计算权重
       - 冗余样本权重低，新颖样本权重高
    
    参数:
        model: Student 模型（将被训练）
        optimizer: Student 模型参数的优化器
        memory_bank: CSTU 记忆库实例（可选，如果为 None 则自动创建）
        loss_fn: 主要损失函数（可选，默认为 SoftLikelihoodRatio）
        teacher_momentum: Teacher EMA 更新的动量（默认: 0.999）
        entropy_threshold: 熵筛选阈值（默认: 自动计算）
        noise_std: 高斯噪声增强的标准差（默认: 0.1）
        consistency_weight: 一致性损失的权重（默认: 0.5）
        num_classes: 类别数（默认: 10）
        memory_capacity: 记忆库容量（默认: 64）
        warmup_steps: 预热步数（默认: 20）。在预热阶段：
            - Teacher 冻结，不进行 EMA 更新
            - 禁用多样性加权（强制设为 1.0）
            - 禁用一致性损失（仅使用 SLR 损失）
    
    示例:
        >>> from my_project.models import resnet18_1d
        >>> from my_project.adapter import MA_RTA_Adapter
        >>> 
        >>> # 设置
        >>> model = resnet18_1d(num_classes=10)
        >>> model.load_state_dict(torch.load("pretrained.pth"))
        >>> model.replace_bn_with_robust_bn(momentum=0.1)
        >>> 
        >>> optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)
        >>> adapter = MA_RTA_Adapter(model, optimizer, num_classes=10)
        >>> 
        >>> # 适应
        >>> for x, _ in test_loader:
        ...     outputs = adapter.adapt_and_predict(x)
        ...     predictions = outputs.argmax(dim=1)
    """
    
    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        memory_bank: Optional[CSTU] = None,
        loss_fn: Optional[nn.Module] = None,
        teacher_momentum: float = 0.999,
        entropy_threshold: Optional[float] = None,
        noise_std: float = 0.1,
        consistency_weight: float = 0.5,
        num_classes: int = 10,
        memory_capacity: int = 64,
        use_memory: bool = True,
        use_entropy_filter: bool = True,
        use_augmentation: bool = True,
        use_consistency: bool = True,
        use_time_reweighting: bool = True,
        use_diversity_weighting: bool = True,
        warmup_steps: int = 20,
        clip_grad_norm: Optional[float] = None,
    ):
        super().__init__()
        
        # Student model
        self.model = model
        self.optimizer = optimizer
        self.clip_grad_norm = clip_grad_norm  # 梯度裁剪，None 表示不裁剪
        
        # Create Teacher model as a copy of Student
        self.teacher_model = self._create_teacher(model)
        
        # Memory bank
        self.use_memory = use_memory
        if memory_bank is not None:
            self.memory_bank = memory_bank
        else:
            self.memory_bank = CSTU(
                capacity=memory_capacity,
                num_class=num_classes,
                lambda_t=1.0,
                lambda_u=1.0
            )
        
        # Loss functions
        if loss_fn is not None:
            self.slr_loss = loss_fn
        else:
            self.slr_loss = SoftLikelihoodRatio(clip=0.99, eps=1e-5)
        self.consistency_loss = SymmetricCrossEntropy(alpha=0.5)
        
        # Hyperparameters
        self.teacher_momentum = teacher_momentum
        self.noise_std = noise_std
        self.consistency_weight = consistency_weight
        self.num_classes = num_classes
        self.use_diversity_weighting = use_diversity_weighting  # 多样性加权开关
        
        # Entropy threshold (auto-calculate if not provided)
        # Default: ln(num_classes) / 2 (half of maximum entropy)
        if entropy_threshold is not None:
            self.entropy_threshold = entropy_threshold
        else:
            self.entropy_threshold = math.log(num_classes) / 2
        
        # Feature flags
        self.use_entropy_filter = use_entropy_filter
        self.use_augmentation = use_augmentation
        self.use_consistency = use_consistency
        self.use_time_reweighting = use_time_reweighting
        
        # Dual-view augmentation (在设置 use_augmentation 之后初始化)
        if self.use_augmentation:
            self.augmentor = DualViewAugmentation(
                noise_std=noise_std,
                mask_ratio=0.15,
                mask_ratio_min=0.10,
                mask_ratio_max=0.20,
                random_mask_ratio=True,
            )
        else:
            self.augmentor = None
        
        # Warmup mechanism
        self.warmup_steps = warmup_steps
        
        # Statistics tracking
        self.step_counter = 0
        self.total_samples = 0
        self.filtered_samples = 0
        self.memory_updates = 0
    
    def _create_teacher(self, model: nn.Module) -> nn.Module:
        """
        创建 Teacher 模型作为 Student 的深拷贝
        
        Teacher 的参数被分离（不计算梯度）
        """
        teacher = deepcopy(model)
        for param in teacher.parameters():
            param.detach_()
            param.requires_grad = False
        return teacher
    
    @torch.no_grad()
    def _compute_entropy(self, logits: torch.Tensor) -> torch.Tensor:
        """
        计算预测的熵
        
        参数:
            logits: 模型输出，形状为 (N, C)
        
        返回:
            熵值，形状为 (N,)
        """
        probs = F.softmax(logits, dim=1)
        entropy = -(probs * torch.log(probs + 1e-8)).sum(dim=1)
        return entropy
    
    @torch.no_grad()
    def _teacher_inference(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        使用 Teacher 模型进行推理
        
        参数:
            x: 输入张量，1D 信号形状为 (N, C, L)，2D 图像形状为 (N, C, H, W)
        
        返回:
            元组 (logits, entropy, pseudo_labels)
        """
        self.teacher_model.eval()
        logits = self.teacher_model(x)
        entropy = self._compute_entropy(logits)
        probs = F.softmax(logits, dim=1)
        pseudo_labels = probs.argmax(dim=1)
        return logits, entropy, pseudo_labels
    
    def _entropy_filter(
        self, 
        x: torch.Tensor, 
        entropy: torch.Tensor,
        pseudo_labels: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        基于熵阈值筛选样本
        
        熵 < 阈值的样本被认为是"可靠的"
        
        参数:
            x: 输入特征
            entropy: 每个样本的熵值
            pseudo_labels: Teacher 的伪标签
        
        返回:
            元组 (reliable_mask, reliable_x, reliable_entropy, reliable_labels)
        """
        if not self.use_entropy_filter:
            # 如果禁用，将所有样本视为可靠
            reliable_mask = torch.ones(x.size(0), dtype=torch.bool, device=x.device)
        else:
            reliable_mask = entropy < self.entropy_threshold
        
        reliable_x = x[reliable_mask]
        reliable_entropy = entropy[reliable_mask]
        reliable_labels = pseudo_labels[reliable_mask]
        
        return reliable_mask, reliable_x, reliable_entropy, reliable_labels
    
    @torch.no_grad()
    def _update_memory(
        self,
        x: torch.Tensor,
        pseudo_labels: torch.Tensor,
        entropy: torch.Tensor
    ) -> None:
        """
        将可靠样本添加到记忆库
        
        参数:
            x: 可靠的输入样本
            pseudo_labels: 对应的伪标签
            entropy: 对应的熵值（用作不确定性）
        """
        if not self.use_memory or len(x) == 0:
            return
        
        for i in range(len(x)):
            instance = (
                x[i].detach(),
                pseudo_labels[i].item(),
                entropy[i].item()
            )
            self.memory_bank.add_instance(instance)
        
        self.memory_updates += len(x)
    
    def _recompose_batch(
        self, 
        x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        通过混合当前样本和记忆样本重组批次
        
        参数:
            x: 当前输入批次
        
        返回:
            元组 (mixed_batch, ages)，其中 ages 是归一化的样本年龄
        """
        if not self.use_memory or len(self.memory_bank) == 0:
            # 没有记忆可混合，返回原始输入和零年龄
            ages = torch.zeros(x.size(0), device=x.device)
            return x, ages
        
        # 获取记忆样本
        memory_data, memory_ages = self.memory_bank.get_memory_as_batch()
        
        if memory_data is None or len(memory_data) == 0:
            ages = torch.zeros(x.size(0), device=x.device)
            return x, ages
        
        # 移动到相同设备
        memory_data = memory_data.to(x.device)
        
        # 连接当前样本和记忆样本
        x_mixed = torch.cat([x, memory_data], dim=0)
        
        # 创建年龄张量（当前样本年龄为 0）
        current_ages = torch.zeros(x.size(0), device=x.device)
        memory_ages_tensor = torch.tensor(memory_ages, device=x.device, dtype=torch.float32)
        ages = torch.cat([current_ages, memory_ages_tensor], dim=0)
        
        return x_mixed, ages
    
    @torch.no_grad()
    def _compute_diversity_weights(
        self,
        x: torch.Tensor,
        memory_data: Optional[torch.Tensor] = None,
        entropy: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        计算多样性权重 (Diversity Weighting)，支持熵感知以抑制噪声/离群点。

        通过当前样本与记忆库的余弦相似度得到原始多样性权重；若提供 entropy，
        则用 final_weight = diversity_weight * (1 - entropy_weight) 降低高熵样本权重，
        避免模型错误适应不确定的“新颖”样本（实为噪声）。

        公式:
            raw_diversity = 1.0 - mean(cosine_similarity(x, memory_samples))
            entropy_weight = entropy / max_entropy  # 归一化到 [0,1]
            final_weight = raw_diversity * (1 - entropy_weight)

        参数:
            x: 当前输入样本，形状为 (N, C, L) 或 (N, C)
            memory_data: 记忆库中的样本，形状为 (M, C, L) 或 (M, C)，可选
            entropy: 每个样本的熵，形状为 (N,)，可选；提供时启用熵感知

        返回:
            (final_weights, raw_weights): 熵感知后的权重与原始多样性权重，
            形状均为 (N,)，用于后续 stability 置零高风险异常点。
        """
        if not self.use_diversity_weighting:
            ones = torch.ones(x.size(0), device=x.device, dtype=torch.float32)
            return ones, ones

        if memory_data is None or len(memory_data) == 0:
            ones = torch.ones(x.size(0), device=x.device, dtype=torch.float32)
            return ones, ones

        if x.dim() > 2:
            x_flat = x.view(x.size(0), -1)
            memory_flat = memory_data.view(memory_data.size(0), -1)
        else:
            x_flat = x
            memory_flat = memory_data

        x_normalized = F.normalize(x_flat, p=2, dim=1)
        memory_normalized = F.normalize(memory_flat, p=2, dim=1)
        cosine_sim = torch.mm(x_normalized, memory_normalized.t())
        mean_similarity = cosine_sim.mean(dim=1)

        raw_diversity_weights = 1.0 - mean_similarity
        raw_diversity_weights = torch.clamp(raw_diversity_weights, min=0.0, max=1.0)

        if entropy is not None and entropy.numel() == x.size(0):
            max_entropy = math.log(self.num_classes)
            entropy_weight = (entropy / (max_entropy + 1e-8)).clamp(0.0, 1.0)
            final_diversity_weights = raw_diversity_weights * (1.0 - entropy_weight)
            final_diversity_weights = torch.clamp(final_diversity_weights, min=0.0, max=1.0)
            return final_diversity_weights, raw_diversity_weights
        return raw_diversity_weights, raw_diversity_weights
    
    def _compute_time_weights(self, ages: torch.Tensor) -> torch.Tensor:
        """
        计算时间感知权重用于损失重加权
        
        新样本（年龄小）获得更高权重
        
        公式: w = exp(-age) / (1 + exp(-age))
        
        参数:
            ages: 归一化的样本年龄（0 = 最新）
        
        返回:
            权重张量
        """
        if not self.use_time_reweighting:
            return torch.ones_like(ages)
        
        # Sigmoid 式加权：新样本获得更高权重
        weights = torch.exp(-ages) / (1 + torch.exp(-ages))
        return weights
    
    @torch.no_grad()
    def _update_teacher(self, student_entropy: Optional[torch.Tensor] = None) -> None:
        """
        使用 EMA 更新 Teacher 模型参数
        
        修复：添加条件更新，当 Student 熵值过高时暂停更新
        
        teacher_param = momentum * teacher_param + (1 - momentum) * student_param
        
        参数:
            student_entropy: Student 模型的熵值，用于判断是否需要暂停更新
        """
        # 修复：如果 Student 熵值过高（可能坍塌），暂停 Teacher 更新
        if student_entropy is not None:
            avg_entropy = student_entropy.mean().item()
            max_entropy = math.log(self.num_classes)  # 最大熵值
            # 如果平均熵值超过阈值的 80%，暂停更新
            if avg_entropy > 0.8 * max_entropy:
                return  # 不更新 Teacher，保持稳定
        
        with torch.no_grad():
            for teacher_param, student_param in zip(
                self.teacher_model.parameters(), 
                self.model.parameters()
            ):
                teacher_param.data.mul_(self.teacher_momentum)
                teacher_param.data.add_(student_param.data, alpha=1 - self.teacher_momentum)
    
    @torch.enable_grad()
    def adapt_and_predict(
        self, 
        x: torch.Tensor,
        return_stats: bool = False
    ) -> torch.Tensor:
        """
        执行测试时适应并返回预测
        
        这是协调完整适应流程的主入口点：
        
        1. Teacher 推理 → 获取伪标签和熵
        2. 熵筛选 → 识别可靠样本
        3. 记忆更新 → 存储可靠样本
        4. Batch 重组 → 混合当前样本 + 记忆样本
        5. Teacher 推理（混合批次）→ 获取教师预测用于一致性约束
        6. 双视图增强 → 生成 view_a（时域加噪）和 view_b（频域掩码）
        7. Student 前向 → 获取两个视图的学生预测
        8. 损失计算 → SLR Loss（两个视图） + 教师一致性 Loss
        9. 权重计算 → 时间权重 × 多样性权重
        10. 优化器更新 → 更新 Student
        11. Teacher 更新 → EMA 更新
        
        参数:
            x: 输入张量，1D 信号形状为 (N, C, L)
            return_stats: 如果为 True，返回额外统计信息
        
        返回:
            Teacher 对原始输入 x 的 logits（更稳定的预测）
            如果 return_stats=True，返回 (logits, stats_dict)
        """
        self.step_counter += 1
        batch_size = x.size(0)
        self.total_samples += batch_size
        
        # ============================================================
        # Step 1: Teacher Inference
        # ============================================================
        teacher_logits, entropy, pseudo_labels = self._teacher_inference(x)
        
        # ============================================================
        # Step 2: Entropy Filter
        # ============================================================
        reliable_mask, reliable_x, reliable_entropy, reliable_labels = \
            self._entropy_filter(x, entropy, pseudo_labels)
        
        num_reliable = reliable_mask.sum().item()
        self.filtered_samples += (batch_size - num_reliable)
        
        # ============================================================
        # Step 3: Memory Update (with reliable samples only)
        # ============================================================
        if num_reliable > 0:
            self._update_memory(reliable_x, reliable_labels, reliable_entropy)
        
        # ============================================================
        # Step 4: Batch Re-composition
        # ============================================================
        x_mixed, ages = self._recompose_batch(x)
        
        # ============================================================
        # Step 5: Teacher Inference on Mixed Batch
        # ============================================================
        # 获取教师模型对混合批次的预测（用于一致性约束）
        teacher_logits_mixed, _, _ = self._teacher_inference(x_mixed)
        
        # ============================================================
        # Step 6: Dual-View Augmentation
        # ============================================================
        if self.use_augmentation and self.augmentor is not None:
            # 生成双视图：view_a (时域加噪) 和 view_b (频域掩码)
            view_a, view_b = self.augmentor(x_mixed)
        else:
            # 如果禁用增强，使用原始输入作为两个视图
            view_a = x_mixed
            view_b = x_mixed
        
        # ============================================================
        # Step 7: Student Forward Pass
        # ============================================================
        self.model.train()
        # 学生模型对两个视图的预测
        student_logits_a = self.model(view_a)
        student_logits_b = self.model(view_b)
        
        # ============================================================
        # Step 8: Loss Computation (完整版)
        # ============================================================
        # 检查是否在预热阶段
        is_warmup = self.step_counter < self.warmup_steps
        
        # 8.1 计算时间权重
        time_weights = self._compute_time_weights(ages)
        
        # 8.2 计算多样性权重（熵感知：高熵样本降权，避免适应噪声）
        # 预热阶段：禁用多样性加权，强制设为 1.0
        raw_diversity_current = None  # 仅当前批次有，用于 stability 置零
        if is_warmup:
            diversity_weights = torch.ones(x_mixed.size(0), device=x_mixed.device, dtype=torch.float32)
        else:
            memory_data, _ = self.memory_bank.get_memory_as_batch()
            if memory_data is not None:
                memory_data = memory_data.to(x_mixed.device)

            current_batch_size = x.size(0)
            if current_batch_size > 0:
                # 传入当前批次的熵，得到熵感知的 final 与原始 raw（用于后续高风险置零）
                diversity_weights_current, raw_diversity_current = self._compute_diversity_weights(
                    x, memory_data, entropy=entropy
                )
            else:
                diversity_weights_current = torch.ones(0, device=x_mixed.device)
                raw_diversity_current = torch.ones(0, device=x_mixed.device)

            memory_batch_size = x_mixed.size(0) - current_batch_size
            if memory_batch_size > 0:
                diversity_weights_memory = torch.ones(memory_batch_size, device=x_mixed.device)
                diversity_weights = torch.cat([diversity_weights_current, diversity_weights_memory], dim=0)
            else:
                diversity_weights = diversity_weights_current

        # 8.3 组合权重: combined_weight = time_weight * diversity_weight * stability_factor
        # stability_factor: 若 raw_diversity > 0.8 且 entropy > 0.5*entropy_threshold，视为高风险异常点，权重置 0
        current_batch_size = x.size(0)
        memory_batch_size = x_mixed.size(0) - current_batch_size

        if current_batch_size > 0:
            current_reliability = reliable_mask.float()
            # 高风险异常点：与记忆库极不相似（raw_diversity 高）且不确定（熵高）→ 不参与更新
            stability_factor = torch.ones(current_batch_size, device=x_mixed.device, dtype=torch.float32)
            if raw_diversity_current is not None and raw_diversity_current.numel() == current_batch_size:
                high_risk = (raw_diversity_current > 0.8) & (entropy > 0.5 * self.entropy_threshold)
                stability_factor = 1.0 - high_risk.float()
            current_combined = (
                time_weights[:current_batch_size]
                * diversity_weights[:current_batch_size]
                * current_reliability
                * stability_factor
            )
        else:
            current_combined = torch.tensor([], device=x_mixed.device)

        if memory_batch_size > 0:
            memory_reliability = torch.ones(memory_batch_size, device=x_mixed.device)
            memory_combined = (
                time_weights[current_batch_size:]
                * diversity_weights[current_batch_size:]
                * memory_reliability
            )
        else:
            memory_combined = torch.tensor([], device=x_mixed.device)
        
        # 合并权重
        if len(current_combined) > 0 and len(memory_combined) > 0:
            combined_weights = torch.cat([current_combined, memory_combined], dim=0)
        elif len(current_combined) > 0:
            combined_weights = current_combined
        elif len(memory_combined) > 0:
            combined_weights = memory_combined
        else:
            combined_weights = torch.ones(x_mixed.size(0), device=x_mixed.device)
        
        # 8.4 SLR Loss: 分别计算 view_a 和 view_b 的 SLR Loss
        loss_slr_a = self.slr_loss(student_logits_a)  # (N,)
        loss_slr_b = self.slr_loss(student_logits_b)  # (N,)
        
        # 加权平均
        loss_slr_a_weighted = (loss_slr_a * combined_weights).mean()
        loss_slr_b_weighted = (loss_slr_b * combined_weights).mean()
        loss_slr_total = loss_slr_a_weighted + loss_slr_b_weighted
        
        # 8.5 教师一致性 Loss (Teacher Consistency)
        # 约束学生模型的两个视图都必须逼近教师模型的预测
        # 预热阶段：禁用一致性损失，因为 Teacher 可能仍然困惑
        loss_cons_a = torch.tensor(0.0, device=x_mixed.device)
        loss_cons_b = torch.tensor(0.0, device=x_mixed.device)
        
        if self.use_consistency and not is_warmup:
            # 正常阶段：计算一致性损失
            # 视图 A 与教师的一致性
            loss_cons_a = self.consistency_loss(
                student_logits_a, 
                teacher_logits_mixed.detach()
            )  # (N,)
            
            # 视图 B 与教师的一致性
            loss_cons_b = self.consistency_loss(
                student_logits_b, 
                teacher_logits_mixed.detach()
            )  # (N,)
            
            # 加权平均
            loss_cons_a_weighted = (loss_cons_a * combined_weights).mean()
            loss_cons_b_weighted = (loss_cons_b * combined_weights).mean()
            loss_consistency_total = loss_cons_a_weighted + loss_cons_b_weighted
        else:
            # 预热阶段或禁用一致性：设置为 0
            loss_consistency_total = torch.tensor(0.0, device=x_mixed.device)
        
        # 8.6 总损失
        # Total_Loss = (SLR_a + SLR_b + lambda * (cons_a + cons_b)) * combined_weight
        # 注意：权重已经在各项损失中应用，这里直接相加
        total_loss = loss_slr_total + self.consistency_weight * loss_consistency_total
        
        # ============================================================
        # Step 9: Optimizer Step (Update Student)
        # ============================================================
        self.optimizer.zero_grad()
        if total_loss.requires_grad:
            total_loss.backward()
            if self.clip_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.clip_grad_norm,
                )
            self.optimizer.step()
        # 当 total_loss 无梯度时（如 ZeroLoss + warmup 阶段）跳过 backward/step，避免 RuntimeError
        
        # ============================================================
        # Step 10: Teacher Update (EMA) - 修复：传入熵值进行条件更新
        # ============================================================
        # 预热阶段：冻结 Teacher，不进行更新
        # 让 Student 先适应新域的 BN 统计信息
        teacher_updated = False
        if not is_warmup:
            # 正常阶段：更新 Teacher
            # 计算 Student 的熵值用于条件更新
            with torch.no_grad():
                student_entropy_for_teacher = self._compute_entropy(student_logits_a)
            self._update_teacher(student_entropy=student_entropy_for_teacher)
            teacher_updated = True
        # else: 预热阶段，Teacher 保持不变
        
        # ============================================================
        # Return: Teacher logits for original input (more stable)
        # ============================================================
        if return_stats:
            stats = {
                'step': self.step_counter,
                'batch_size': batch_size,
                'num_reliable': num_reliable,
                'num_filtered': batch_size - num_reliable,
                'memory_size': len(self.memory_bank),
                'is_warmup': is_warmup,
                'warmup_remaining': max(0, self.warmup_steps - self.step_counter),
                'loss_slr_a': loss_slr_a_weighted.item(),
                'loss_slr_b': loss_slr_b_weighted.item(),
                'loss_slr_total': loss_slr_total.item(),
                'loss_cons_a': loss_cons_a.mean().item() if (self.use_consistency and not is_warmup) else 0.0,
                'loss_cons_b': loss_cons_b.mean().item() if (self.use_consistency and not is_warmup) else 0.0,
                'loss_consistency_total': loss_consistency_total.item() if (self.use_consistency and not is_warmup) else 0.0,
                'total_loss': total_loss.item(),
                'avg_entropy': entropy.mean().item(),
                'avg_time_weight': time_weights.mean().item(),
                'avg_diversity_weight': diversity_weights.mean().item(),
                'avg_combined_weight': combined_weights.mean().item(),
                'teacher_updated': teacher_updated,  # 新增：跟踪 Teacher 是否更新
            }
            return teacher_logits, stats
        
        return teacher_logits
    
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """
        不进行适应，仅推理
        
        使用 Teacher 模型进行稳定预测
        
        参数:
            x: 输入张量
        
        返回:
            Teacher 模型的 logits
        """
        with torch.no_grad():
            self.teacher_model.eval()
            return self.teacher_model(x)
    
    def reset(self) -> None:
        """重置适配器状态（记忆库、计数器等）"""
        self.memory_bank.clear()
        self.step_counter = 0
        self.total_samples = 0
        self.filtered_samples = 0
        self.memory_updates = 0
    
    def get_statistics(self) -> Dict[str, Any]:
        """获取当前适应统计信息"""
        return {
            'step_counter': self.step_counter,
            'total_samples': self.total_samples,
            'filtered_samples': self.filtered_samples,
            'filter_rate': self.filtered_samples / max(self.total_samples, 1),
            'memory_size': len(self.memory_bank),
            'memory_capacity': self.memory_bank.capacity,
            'memory_utilization': len(self.memory_bank) / self.memory_bank.capacity,
            'memory_per_class': self.memory_bank.per_class_dist(),
        }
    
    def __repr__(self) -> str:
        stats = self.get_statistics()
        return (
            f"MA_RTA_Adapter(\n"
            f"  step_counter={stats['step_counter']},\n"
            f"  total_samples={stats['total_samples']},\n"
            f"  filter_rate={stats['filter_rate']:.2%},\n"
            f"  memory={stats['memory_size']}/{stats['memory_capacity']},\n"
            f"  entropy_threshold={self.entropy_threshold:.4f},\n"
            f"  teacher_momentum={self.teacher_momentum},\n"
            f"  clip_grad_norm={self.clip_grad_norm},\n"
            f"  features=[memory={self.use_memory}, filter={self.use_entropy_filter}, "
            f"aug={self.use_augmentation}, consistency={self.use_consistency}, "
            f"time_weight={self.use_time_reweighting}, diversity_weight={self.use_diversity_weighting}]\n"
            f")"
        )


def timeliness_reweighting(ages: torch.Tensor) -> torch.Tensor:
    """
    计算基于时效性的样本权重
    
    来自 RoTTA 论文：新样本获得更高权重
    
    参数:
        ages: 归一化的年龄（0 = 最新，1 = 最旧）
    
    返回:
        权重，范围在 (0.5, 1)
    """
    return torch.exp(-ages) / (1 + torch.exp(-ages))
