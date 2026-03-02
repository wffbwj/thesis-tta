"""
PU数据集消融实验脚本

本脚本用于系统性地验证MA-RTA适配器各个组件的有效性。
通过逐步移除或禁用各个组件，找出导致性能下降的关键组件。

实验配置：
- 配置0: Source-Only Baseline（不使用TTA）
- 配置1: Full MA-RTA（完整配置）
- 配置2: 移除重加权
- 配置3: 移除一致性损失
- 配置4: 移除数据增强
- 配置5: 移除记忆库
- 配置6: 移除熵筛选
- 配置7: 核心架构（Teacher-Student + 一致性损失，使用Entropy损失）
- 配置8: 核心架构 + SLR损失（验证SLR损失的有效性）
- 配置9: 仅一致性损失（Teacher-Student + 一致性损失，不使用任何自监督损失）
- 配置10: 仅更新BN统计量（不进行梯度反向传播，不更新模型权重，仅更新RobustBN统计量）
- 配置11: Oracle (Supervised)（使用真实标签交叉熵损失，验证适应能力理论上限）
- 配置12: Simple Tent（仅熵最小化更新 BN，无 Teacher-Student/记忆库/增强，最简单 TTA 基准）

实验设置：
- 任务：Source (Cond 0) -> Target (Cond 2)
- 模型：加载 ckpt/source_pu_c0.pth 中的权重
- 数据集：PU数据集（11个类别）
"""

import argparse
import os
import sys
import json
from itertools import cycle
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, asdict
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

# 添加项目路径
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from my_project.datasets.pu_dtcc import PUDataset
from my_project.models.backbone import resnet18_1d
from my_project.adapter import MA_RTA_Adapter
from my_project.components.loss import SoftLikelihoodRatio, Entropy
from my_project.components.robust_bn import RobustBN1d, RobustBN2d


class ZeroLoss(nn.Module):
    """
    返回零的损失模块，用于配置9（仅一致性损失）时禁用自监督损失。
    forward(logits) 返回与 logits 同 batch 维度的零向量。
    """

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        return torch.zeros(logits.size(0), device=logits.device, dtype=logits.dtype)


@dataclass
class ExperimentConfig:
    """实验配置数据类"""
    config_id: int
    name: str
    description: str
    use_memory: bool
    use_entropy_filter: bool
    use_augmentation: bool
    use_consistency: bool
    use_time_reweighting: bool
    use_diversity_weighting: bool
    use_slr_loss: bool  # True=使用SLR损失, False=使用Entropy损失, None=不使用自监督损失
    use_self_supervised_loss: bool = True  # 是否使用自监督损失（SLR或Entropy），False=只使用一致性损失
    update_model_weights: bool = True  # 是否更新模型权重，False=只更新BN统计量


def _compute_diagnostics(
    all_predictions: torch.Tensor,
    all_labels: torch.Tensor,
    num_classes: int,
) -> Dict[str, Any]:
    """
    根据预测与标签计算诊断信息：预测类别分布（bincount）、各类别准确率。
    用于确认模式坍塌（预测是否集中在少数类）。
    """
    pred_bincount = torch.bincount(all_predictions, minlength=num_classes)
    per_class_correct = []
    per_class_total = []
    per_class_accuracy = []
    for c in range(num_classes):
        mask = (all_labels == c)
        total_c = mask.sum().item()
        correct_c = ((all_predictions == all_labels) & mask).sum().item()
        per_class_total.append(total_c)
        per_class_correct.append(correct_c)
        per_class_accuracy.append(100.0 * correct_c / total_c if total_c > 0 else 0.0)
    return {
        'prediction_bincount': pred_bincount.tolist(),
        'per_class_correct': per_class_correct,
        'per_class_total': per_class_total,
        'per_class_accuracy': per_class_accuracy,
        'num_classes': num_classes,
    }


@dataclass
class ExperimentResult:
    """实验结果数据类"""
    config_id: int
    config_name: str
    final_accuracy: float
    total_samples: int
    correct_predictions: int
    accuracy_history: List[float]  # 每100个样本的准确率
    loss_history: List[Dict[str, float]]  # 每100个样本的损失值
    adapter_stats: Dict[str, Any]
    execution_time: float  # 执行时间（秒）
    diagnostics: Optional[Dict[str, Any]] = None  # 预测分布与 per-class 准确率（可选）


# 定义所有实验配置
EXPERIMENT_CONFIGS = {
    0: ExperimentConfig(
        config_id=0,
        name="Source-Only Baseline",
        description="不使用任何TTA，直接推理",
        use_memory=False,
        use_entropy_filter=False,
        use_augmentation=False,
        use_consistency=False,
        use_time_reweighting=False,
        use_diversity_weighting=False,
        use_slr_loss=True,  # 默认值，此配置不使用
        use_self_supervised_loss=False,
        update_model_weights=False,
    ),
    1: ExperimentConfig(
        config_id=1,
        name="Full MA-RTA",
        description="完整配置（所有组件启用）",
        use_memory=True,
        use_entropy_filter=True,
        use_augmentation=True,
        use_consistency=True,
        use_time_reweighting=True,
        use_diversity_weighting=True,
        use_slr_loss=True,  # 使用SLR损失
        use_self_supervised_loss=True,
        update_model_weights=True,
    ),
    2: ExperimentConfig(
        config_id=2,
        name="移除重加权",
        description="移除时间重加权和多样性加权",
        use_memory=True,
        use_entropy_filter=True,
        use_augmentation=True,
        use_consistency=True,
        use_time_reweighting=False,
        use_diversity_weighting=False,
        use_slr_loss=True,  # 使用SLR损失
        use_self_supervised_loss=True,
        update_model_weights=True,
    ),
    3: ExperimentConfig(
        config_id=3,
        name="移除一致性损失",
        description="只使用SLR Loss，不使用一致性损失",
        use_memory=True,
        use_entropy_filter=True,
        use_augmentation=True,
        use_consistency=False,
        use_time_reweighting=True,
        use_diversity_weighting=True,
        use_slr_loss=True,  # 使用SLR损失
        use_self_supervised_loss=True,
        update_model_weights=True,
    ),
    4: ExperimentConfig(
        config_id=4,
        name="移除数据增强",
        description="不使用双视图增强",
        use_memory=True,
        use_entropy_filter=True,
        use_augmentation=False,
        use_consistency=True,
        use_time_reweighting=True,
        use_diversity_weighting=True,
        use_slr_loss=True,  # 使用SLR损失
        use_self_supervised_loss=True,
        update_model_weights=True,
    ),
    5: ExperimentConfig(
        config_id=5,
        name="移除记忆库",
        description="不使用记忆库回放",
        use_memory=False,
        use_entropy_filter=True,
        use_augmentation=True,
        use_consistency=True,
        use_time_reweighting=True,
        use_diversity_weighting=True,
        use_slr_loss=True,  # 使用SLR损失
        use_self_supervised_loss=True,
        update_model_weights=True,
    ),
    6: ExperimentConfig(
        config_id=6,
        name="移除熵筛选",
        description="使用所有样本，不过滤",
        use_memory=True,
        use_entropy_filter=False,
        use_augmentation=True,
        use_consistency=True,
        use_time_reweighting=True,
        use_diversity_weighting=True,
        use_slr_loss=True,  # 使用SLR损失
        use_self_supervised_loss=True,
        update_model_weights=True,
    ),
    7: ExperimentConfig(
        config_id=7,
        name="核心架构",
        description="Teacher-Student + 一致性损失（使用Entropy损失）",
        use_memory=False,
        use_entropy_filter=False,
        use_augmentation=False,
        use_consistency=True,  # 启用一致性损失
        use_time_reweighting=False,
        use_diversity_weighting=False,
        use_slr_loss=False,  # 使用Entropy损失
        use_self_supervised_loss=True,
        update_model_weights=True,
    ),
    8: ExperimentConfig(
        config_id=8,
        name="核心架构 + SLR损失",
        description="核心架构基础上，验证SLR损失的有效性",
        use_memory=False,
        use_entropy_filter=False,
        use_augmentation=False,
        use_consistency=True,  # 启用一致性损失
        use_time_reweighting=False,
        use_diversity_weighting=False,
        use_slr_loss=True,  # 使用SLR损失
        use_self_supervised_loss=True,
        update_model_weights=True,
    ),
    9: ExperimentConfig(
        config_id=9,
        name="仅一致性损失",
        description="Teacher-Student + 一致性损失，不使用任何自监督损失（SLR/Entropy）",
        use_memory=False,
        use_entropy_filter=False,
        use_augmentation=False,
        use_consistency=True,  # 启用一致性损失
        use_time_reweighting=False,
        use_diversity_weighting=False,
        use_slr_loss=False,  # 不使用（因为use_self_supervised_loss=False）
        use_self_supervised_loss=False,  # 禁用自监督损失
        update_model_weights=True,
    ),
    10: ExperimentConfig(
        config_id=10,
        name="仅更新BN统计量",
        description="不进行梯度反向传播，不更新模型权重，仅更新RobustBN的均值和方差",
        use_memory=False,
        use_entropy_filter=False,
        use_augmentation=False,
        use_consistency=False,  # 不需要一致性损失
        use_time_reweighting=False,
        use_diversity_weighting=False,
        use_slr_loss=False,  # 不使用
        use_self_supervised_loss=False,  # 不使用
        update_model_weights=False,  # 不更新模型权重
    ),
    11: ExperimentConfig(
        config_id=11,
        name="Oracle (Supervised)",
        description="使用真实标签计算交叉熵损失，验证适应能力的理论上限",
        use_memory=False,
        use_entropy_filter=False,
        use_augmentation=False,
        use_consistency=False,
        use_time_reweighting=False,
        use_diversity_weighting=False,
        use_slr_loss=False,
        use_self_supervised_loss=False,
        update_model_weights=True,  # 启用 BN 层更新
    ),
    12: ExperimentConfig(
        config_id=12,
        name="Simple Tent",
        description="仅使用熵最小化损失 (Entropy Loss) 更新 BN 参数，不使用 Teacher-Student、记忆库或数据增强",
        use_memory=False,
        use_entropy_filter=False,
        use_augmentation=False,
        use_consistency=False,
        use_time_reweighting=False,
        use_diversity_weighting=False,
        use_slr_loss=False,  # 使用标准 Entropy 而非 SLR
        use_self_supervised_loss=True,  # 使用 Entropy 损失
        update_model_weights=True,
    ),
}


def load_model(checkpoint_path: str, device: torch.device, num_classes: int = 2):
    """
    加载训练好的模型
    
    参数:
        checkpoint_path: 模型权重路径
        device: 设备
        num_classes: 类别数
    
    返回:
        加载权重的模型
    """
    # 加载权重
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"模型权重文件不存在: {checkpoint_path}")
    
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    
    # 获取state_dict
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
    else:
        # 如果直接是state_dict
        state_dict = checkpoint
    
    # 从checkpoint中推断kernel_size
    # 注意：conv1.weight可能被强制设置为15，所以应该从中间层推断实际的kernel_size
    checkpoint_kernel_size = None
    
    # 优先从中间层推断kernel_size（更准确）
    if 'layer1.0.conv1.weight' in state_dict:
        layer1_conv1_weight = state_dict['layer1.0.conv1.weight']
        checkpoint_kernel_size = layer1_conv1_weight.shape[2]
        print(f"从中间层推断kernel_size: {checkpoint_kernel_size}")
    elif 'conv1.weight' in state_dict:
        # 如果找不到中间层，从第一层推断（但第一层可能被强制设置为15）
        conv1_weight = state_dict['conv1.weight']
        conv1_kernel_size = conv1_weight.shape[2]
        # 如果第一层是15，可能是被强制设置的，尝试使用默认值7
        if conv1_kernel_size == 15:
            print(f"检测到conv1.kernel_size=15（可能是强制设置），尝试使用默认值7")
            checkpoint_kernel_size = 7
        else:
            checkpoint_kernel_size = conv1_kernel_size
        print(f"从第一层推断kernel_size: {checkpoint_kernel_size}")
    else:
        # 如果都找不到，使用默认值7
        checkpoint_kernel_size = 7
        print(f"未找到权重，使用默认kernel_size: {checkpoint_kernel_size}")
    
    # 检查第一层的kernel_size（可能被强制设置为15）
    conv1_kernel_size = None
    if 'conv1.weight' in state_dict:
        conv1_kernel_size = state_dict['conv1.weight'].shape[2]
    
    # 创建模型结构
    # 如果checkpoint的kernel_size < 15，禁用强制设置以匹配checkpoint
    if checkpoint_kernel_size < 15:
        print(f"检测到checkpoint的kernel_size ({checkpoint_kernel_size}) < 15，禁用强制设置")
        model = resnet18_1d(
            num_classes=num_classes,
            input_channels=1,
            kernel_size=checkpoint_kernel_size,
            force_initial_kernel_size=False  # 禁用强制设置，使用checkpoint的kernel_size
        )
        
        # 如果第一层被强制设置为15，需要修改第一层以匹配checkpoint
        if conv1_kernel_size is not None and conv1_kernel_size == 15 and model.conv1.kernel_size[0] != 15:
            print(f"检测到checkpoint的第一层kernel_size=15，但模型第一层={model.conv1.kernel_size[0]}，需要修改")
            import torch.nn as nn
            in_channels = model.conv1.in_channels
            out_channels = model.conv1.out_channels
            stride = model.conv1.stride[0] if isinstance(model.conv1.stride, tuple) else model.conv1.stride
            padding = 15 // 2
            
            # 创建新的卷积层以匹配checkpoint
            new_conv1 = nn.Conv1d(
                in_channels,
                out_channels,
                kernel_size=15,
                stride=stride,
                padding=padding,
                bias=False
            )
            model.conv1 = new_conv1
            print(f"已修改conv1: kernel_size=15, stride={stride}, padding={padding}")
    else:
        # 如果checkpoint的kernel_size >= 15，使用默认强制设置
        model = resnet18_1d(
            num_classes=num_classes,
            input_channels=1,
            kernel_size=checkpoint_kernel_size
        )
    
    # 加载权重
    try:
        model.load_state_dict(state_dict, strict=True)
        print("✓ 成功加载模型权重")
        # 如果checkpoint包含训练信息，打印出来
        if isinstance(checkpoint, dict):
            if 'epoch' in checkpoint:
                print(f"  训练Epoch: {checkpoint.get('epoch', 'N/A')}")
            if 'train_acc' in checkpoint:
                print(f"  训练准确率: {checkpoint.get('train_acc', 0)*100:.2f}%")
            if 'val_acc' in checkpoint:
                print(f"  验证准确率: {checkpoint.get('val_acc', 0)*100:.2f}%")
    except RuntimeError as e:
        # 如果严格加载失败，尝试非严格加载
        print(f"⚠️  严格加载失败，尝试非严格加载")
        missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
        if missing_keys:
            print(f"  缺失的键: {len(missing_keys)} 个")
            if len(missing_keys) <= 10:
                print(f"    详情: {missing_keys}")
        if unexpected_keys:
            print(f"  意外的键: {len(unexpected_keys)} 个")
            if len(unexpected_keys) <= 10:
                print(f"    详情: {unexpected_keys}")
    
    model = model.to(device)
    
    # 将 BatchNorm 替换为 RobustBN，用于测试时适应
    print("正在将 BatchNorm 替换为 RobustBN...")
    model.replace_bn_with_robust_bn(momentum=0.01)  # 降低以适应 Batch=1
    print("✓ BatchNorm 替换完成")
    
    return model


def run_source_only_baseline(
    model: nn.Module,
    test_loader: DataLoader,
    device: torch.device,
    num_classes: int = 11,
    enable_diagnostics: bool = True,
) -> ExperimentResult:
    """
    运行Source-Only基线实验（配置0）

    参数:
        model: 源域模型
        test_loader: 测试数据加载器
        device: 设备
        num_classes: 类别数（用于诊断 per-class 准确率）
        enable_diagnostics: 是否收集预测分布与 per-class 准确率

    返回:
        实验结果
    """
    import time
    start_time = time.time()

    print("=" * 80)
    print("配置0: Source-Only Baseline")
    print("=" * 80)
    print()

    model.eval()
    model.requires_grad_(False)

    total_samples = 0
    correct_predictions = 0
    accuracy_history = []
    loss_history = []
    all_preds_list: List[torch.Tensor] = []
    all_labels_list: List[torch.Tensor] = []

    with torch.no_grad():
        for step, (samples, labels) in enumerate(test_loader, 1):
            samples = samples.to(device)
            labels = labels.to(device)

            # 前向传播
            outputs = model(samples)
            predictions = outputs.argmax(dim=1)

            if enable_diagnostics:
                all_preds_list.append(predictions.cpu())
                all_labels_list.append(labels.cpu())

            # 更新统计
            batch_correct = (predictions == labels).sum().item()
            correct_predictions += batch_correct
            total_samples += samples.size(0)

            # 每100个样本记录一次
            if step % 100 == 0 or step == len(test_loader):
                current_acc = 100.0 * correct_predictions / total_samples
                accuracy_history.append(current_acc)
                loss_history.append({
                    'slr_loss': 0.0,
                    'consistency_loss': 0.0,
                    'total_loss': 0.0
                })

                if step % 100 == 0:
                    print(f"  [步骤 {step:5d}/{len(test_loader)}] "
                          f"准确率: {current_acc:.2f}%")

    final_accuracy = 100.0 * correct_predictions / total_samples
    execution_time = time.time() - start_time

    diagnostics = None
    if enable_diagnostics and all_preds_list:
        all_preds = torch.cat(all_preds_list)
        all_labels = torch.cat(all_labels_list)
        diagnostics = _compute_diagnostics(all_preds, all_labels, num_classes)
        diagnostics['scope'] = 'full'

    print()
    print(f"最终准确率: {final_accuracy:.2f}%")
    print(f"执行时间: {execution_time:.2f}秒")
    print()

    return ExperimentResult(
        config_id=0,
        config_name="Source-Only Baseline",
        final_accuracy=final_accuracy,
        total_samples=total_samples,
        correct_predictions=correct_predictions,
        accuracy_history=accuracy_history,
        loss_history=loss_history,
        adapter_stats={},
        execution_time=execution_time,
        diagnostics=diagnostics,
    )


def run_tta_experiment(
    config: ExperimentConfig,
    model: nn.Module,
    test_loader: DataLoader,
    device: torch.device,
    num_classes: int = 2,
    learning_rate: float = 1e-3,
    memory_capacity: int = 64,
    teacher_momentum: float = 0.999,
    max_adapt_steps: Optional[int] = None,
    enable_diagnostics: bool = True,
    bn_lr_scale: float = 1.0,
    clip_grad_norm: Optional[float] = None,
) -> ExperimentResult:
    """
    运行TTA实验（配置1-12）

    max_adapt_steps: 若为 None，对所有 batch 做适应；若为正整数，仅在前 max_adapt_steps 步做适应，
        之后仅前向推理并统计准确率（不更新模型）。准确率仍在整个 test_loader 上累计。

    参数:
        config: 实验配置
        model: 源域模型
        test_loader: 测试数据加载器
        device: 设备
        num_classes: 类别数
        learning_rate: 学习率
        memory_capacity: 记忆库容量
        teacher_momentum: Teacher EMA动量
        max_adapt_steps: 限制适应步数，None 表示全量适应
        enable_diagnostics: 是否收集预测分布与 per-class 准确率
        bn_lr_scale: BN 层学习率缩放，实际 lr = learning_rate * bn_lr_scale
        clip_grad_norm: 梯度裁剪最大范数，None 表示不裁剪

    返回:
        实验结果
    """
    import time
    start_time = time.time()
    
    print("=" * 80)
    print(f"配置{config.config_id}: {config.name}")
    print(f"描述: {config.description}")
    print("=" * 80)
    print()
    
    # 打印配置信息
    print("组件配置:")
    print(f"  记忆库: {config.use_memory}")
    print(f"  熵筛选: {config.use_entropy_filter}")
    print(f"  数据增强: {config.use_augmentation}")
    print(f"  一致性损失: {config.use_consistency}")
    print(f"  时间重加权: {config.use_time_reweighting}")
    print(f"  多样性加权: {config.use_diversity_weighting}")
    if config.use_self_supervised_loss:
        print(f"  自监督损失: {'SLR Loss' if config.use_slr_loss else 'Entropy Loss'}")
    else:
        print(f"  自监督损失: 禁用（仅使用一致性损失）")
    print(f"  更新模型权重: {config.update_model_weights}")
    print()
    
    # 设置为训练模式（用于TTA，特别是配置10需要train模式来更新BN统计量）
    model.train()
    
    # 根据配置决定是否启用梯度（TTA 标准：仅更新 BN 层参数，冻结卷积/全连接等）
    if config.update_model_weights:
        # 先冻结所有参数
        model.requires_grad_(False)
        # 仅解冻 BN 层（BatchNorm / RobustBN）的参数
        def _is_bn_module(m: nn.Module) -> bool:
            return (
                isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d))
                or isinstance(m, (RobustBN1d, RobustBN2d))
            )
        for mod in model.modules():
            if _is_bn_module(mod):
                for p in mod.parameters(recurse=False):
                    p.requires_grad = True
        bn_params = [p for p in model.parameters() if p.requires_grad]
        effective_lr = learning_rate * bn_lr_scale
        optimizer = optim.SGD(bn_params, lr=effective_lr, momentum=0.9)
        print(f"  TTA 仅更新 BN 参数: {len(bn_params)} 个可训练参数 (lr={effective_lr}, bn_lr_scale={bn_lr_scale})")
    else:
        # 配置10：不更新权重，但需要 train 模式来更新 BN 统计量
        model.requires_grad_(False)
        optimizer = optim.SGD(model.parameters(), lr=learning_rate, momentum=0.9)
    
    # 根据配置选择损失函数
    if config.use_self_supervised_loss:
        if config.use_slr_loss:
            loss_fn = SoftLikelihoodRatio(clip=0.99, eps=1e-5)
        else:
            loss_fn = Entropy()
    else:
        # 配置9：不使用自监督损失，传入 ZeroLoss（nn.Module）
        loss_fn = ZeroLoss()
    
    # 初始化适配器
    adapter = MA_RTA_Adapter(
        model=model,
        optimizer=optimizer,
        loss_fn=loss_fn,  # 传入选择的损失函数
        num_classes=num_classes,
        use_memory=config.use_memory,
        use_entropy_filter=config.use_entropy_filter,
        use_augmentation=config.use_augmentation,
        use_consistency=config.use_consistency,
        use_time_reweighting=config.use_time_reweighting,
        use_diversity_weighting=config.use_diversity_weighting,
        memory_capacity=memory_capacity,
        teacher_momentum=teacher_momentum,
        clip_grad_norm=clip_grad_norm,
    )
    adapter = adapter.to(device)
    
    # 配置10的特殊处理：只更新BN统计量，不更新模型权重
    original_optimizer_step = None
    if not config.update_model_weights:
        # 保存原始optimizer.step，替换为no-op
        original_optimizer_step = adapter.optimizer.step
        adapter.optimizer.step = lambda: None  # 禁用权重更新
        # 禁用梯度计算（但BN统计量仍会更新，因为统计量更新不依赖梯度）
        model.requires_grad_(False)
        print("⚠️  配置10：已禁用模型权重更新，仅更新BN统计量")
    
    if not config.use_self_supervised_loss and config.config_id != 11:
        print("⚠️  配置9：已禁用自监督损失，仅使用一致性损失（loss_fn=ZeroLoss）")

    if config.config_id == 11:
        ce_loss_fn = nn.CrossEntropyLoss()
        print("⚠️  配置11 (Oracle)：使用真实标签交叉熵损失进行监督适应")

    num_samples = len(test_loader.dataset)
    # 全量适应时：更新次数 = 样本数，与 batch_size 无关，保证不同 batch_size 下公平对比
    if max_adapt_steps is None:
        num_adapt_steps = num_samples
        print(f"⚠️  全量适应: 更新次数 = 样本数 = {num_adapt_steps}（与 batch_size 无关，公平对比）")
    else:
        num_adapt_steps = max_adapt_steps
        print(f"⚠️  适应步数限制: 仅前 {num_adapt_steps} 步做适应，之后仅推理并统计准确率")

    # 统计变量
    total_samples = 0
    correct_predictions = 0
    accuracy_history = []
    loss_history = []
    all_preds_list: List[torch.Tensor] = []
    all_labels_list: List[torch.Tensor] = []
    preds_after_adapt_list: List[torch.Tensor] = []
    labels_after_adapt_list: List[torch.Tensor] = []

    # 测试时适应循环
    print("开始测试时适应...")
    print("-" * 80)

    if max_adapt_steps is None:
        # 全量适应：先做 num_adapt_steps 次更新（循环取 batch），再做一次完整评估
        loader_cycle = cycle(test_loader)
        for step in range(1, num_adapt_steps + 1):
            samples, labels = next(loader_cycle)
            samples = samples.to(device)
            labels = labels.to(device)
            if config.config_id == 11:
                logits = model(samples)
                loss = ce_loss_fn(logits, labels)
                adapter.optimizer.zero_grad()
                loss.backward()
                adapter.optimizer.step()
                stats = {
                    'loss_slr_total': 0.0,
                    'loss_consistency_total': 0.0,
                    'total_loss': loss.item(),
                    'avg_entropy': 0.0,
                    'memory_size': len(adapter.memory_bank),
                }
            else:
                _, stats = adapter.adapt_and_predict(samples, return_stats=True)
            if step % 100 == 0:
                loss_history.append({
                    'slr_loss': stats.get('loss_slr_total', 0.0),
                    'consistency_loss': stats.get('loss_consistency_total', 0.0),
                    'total_loss': stats.get('total_loss', 0.0),
                    'avg_entropy': stats.get('avg_entropy', 0.0),
                })
                memory_size = stats.get('memory_size', 0)
                print(f"  [适应步骤 {step:5d}/{num_adapt_steps}] 记忆库: {memory_size:3d} | 总损失: {stats.get('total_loss', 0.0):.4f}")
        print("  适应完成，开始在全量测试集上评估（不更新参数）...")
        # 评估阶段：一次完整遍历，不更新参数
        model.eval()
        for samples, labels in test_loader:
            samples = samples.to(device)
            labels = labels.to(device)
            with torch.no_grad():
                logits = adapter.predict(samples)
            predictions = logits.argmax(dim=1)
            if enable_diagnostics:
                all_preds_list.append(predictions.cpu())
                all_labels_list.append(labels.cpu())
            batch_correct = (predictions == labels).sum().item()
            correct_predictions += batch_correct
            total_samples += samples.size(0)
        accuracy_history.append(100.0 * correct_predictions / total_samples)
        model.train()  # 恢复 train 以便后续可能使用
    else:
        # 限制步数：单遍遍历，前 max_adapt_steps 步做适应，全程累计准确率
        for step, (samples, labels) in enumerate(test_loader, 1):
            samples = samples.to(device)
            labels = labels.to(device)
            do_adapt = step <= max_adapt_steps
            if do_adapt and config.config_id == 11:
                logits = model(samples)
                loss = ce_loss_fn(logits, labels)
                adapter.optimizer.zero_grad()
                loss.backward()
                adapter.optimizer.step()
                stats = {
                    'loss_slr_total': 0.0,
                    'loss_consistency_total': 0.0,
                    'total_loss': loss.item(),
                    'avg_entropy': 0.0,
                    'memory_size': len(adapter.memory_bank),
                }
            elif do_adapt:
                logits, stats = adapter.adapt_and_predict(samples, return_stats=True)
            else:
                logits = adapter.predict(samples)
                stats = {
                    'loss_slr_total': 0.0,
                    'loss_consistency_total': 0.0,
                    'total_loss': 0.0,
                    'avg_entropy': 0.0,
                    'memory_size': len(adapter.memory_bank),
                }
            predictions = logits.argmax(dim=1)
            if enable_diagnostics:
                all_preds_list.append(predictions.cpu())
                all_labels_list.append(labels.cpu())
                if step <= max_adapt_steps:
                    preds_after_adapt_list.append(predictions.cpu())
                    labels_after_adapt_list.append(labels.cpu())
            batch_correct = (predictions == labels).sum().item()
            correct_predictions += batch_correct
            total_samples += samples.size(0)
            if step % 100 == 0 or step == len(test_loader):
                current_acc = 100.0 * correct_predictions / total_samples
                accuracy_history.append(current_acc)
                loss_history.append({
                    'slr_loss': stats.get('loss_slr_total', 0.0),
                    'consistency_loss': stats.get('loss_consistency_total', 0.0),
                    'total_loss': stats.get('total_loss', 0.0),
                    'avg_entropy': stats.get('avg_entropy', 0.0),
                })
                if step % 100 == 0:
                    memory_size = stats.get('memory_size', 0)
                    print(f"  [步骤 {step:5d}/{len(test_loader)}] "
                          f"准确率: {current_acc:.2f}% | "
                          f"记忆库: {memory_size:3d} | "
                          f"总损失: {stats.get('total_loss', 0.0):.4f}")

    # 恢复原始方法（如果被修改了）
    if original_optimizer_step is not None:
        adapter.optimizer.step = original_optimizer_step

    final_accuracy = 100.0 * correct_predictions / total_samples
    execution_time = time.time() - start_time

    # 获取适配器统计信息
    adapter_stats = adapter.get_statistics()

    # 诊断：预测分布与 per-class 准确率
    diagnostics = None
    if enable_diagnostics and all_preds_list:
        all_preds = torch.cat(all_preds_list)
        all_labels = torch.cat(all_labels_list)
        diagnostics = {
            'full': _compute_diagnostics(all_preds, all_labels, num_classes),
            'scope_full_samples': total_samples,
        }
        diagnostics['full']['scope'] = 'full'
        if max_adapt_steps is not None and preds_after_adapt_list:
            pa = torch.cat(preds_after_adapt_list)
            la = torch.cat(labels_after_adapt_list)
            diagnostics['after_adapt'] = _compute_diagnostics(pa, la, num_classes)
            diagnostics['after_adapt']['scope'] = f'first_{max_adapt_steps}_steps'
            diagnostics['after_adapt_samples'] = pa.size(0)

    print()
    print(f"最终准确率: {final_accuracy:.2f}%")
    print(f"执行时间: {execution_time:.2f}秒")
    print()
    print("适配器统计信息:")
    print(f"  总步数: {adapter_stats['step_counter']}")
    print(f"  筛选率: {adapter_stats['filter_rate']:.2%}")
    print(f"  记忆库利用率: {adapter_stats['memory_utilization']:.2%}")
    print()

    return ExperimentResult(
        config_id=config.config_id,
        config_name=config.name,
        final_accuracy=final_accuracy,
        total_samples=total_samples,
        correct_predictions=correct_predictions,
        accuracy_history=accuracy_history,
        loss_history=loss_history,
        adapter_stats=adapter_stats,
        execution_time=execution_time,
        diagnostics=diagnostics,
    )


def save_results(
    results: List[ExperimentResult],
    output_path: str,
    max_adapt_steps: Optional[int] = None,
    batch_size: Optional[int] = None,
):
    """
    保存实验结果到JSON文件

    参数:
        results: 实验结果列表
        output_path: 输出文件路径
        max_adapt_steps: 若设置，表示本次实验限制了适应步数，便于复现与对比
        batch_size: 若设置，表示本次实验使用的 batch 大小，便于复现与对比
    """
    # 创建输出目录
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # 转换为字典格式
    results_dict = {
        'timestamp': datetime.now().isoformat(),
        'max_adapt_steps': max_adapt_steps,
        'batch_size': batch_size,
        'experiments': [asdict(result) for result in results]
    }
    
    # 保存到JSON
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results_dict, f, indent=2, ensure_ascii=False)
    
    print(f"✓ 实验结果已保存到: {output_path}")


def write_diagnostics_report(
    results: List[ExperimentResult],
    report_path: str,
    num_classes: int = 11,
    batch_size: Optional[int] = None,
) -> None:
    """
    将各配置的预测分布与 per-class 准确率写入单独报告，用于确认模式坍塌。
    """
    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    lines = []
    lines.append("=" * 80)
    lines.append("消融实验诊断报告（预测分布与各类别准确率）")
    lines.append("=" * 80)
    if batch_size is not None:
        lines.append(f"Batch size: {batch_size}")
    lines.append("")
    for result in sorted(results, key=lambda x: x.config_id):
        if result.diagnostics is None:
            continue
        lines.append("-" * 60)
        lines.append(f"配置 {result.config_id}: {result.config_name}")
        lines.append(f"  最终准确率: {result.final_accuracy:.2f}%")
        # 兼容两种格式：Source-Only 的 diagnostics 是单层 dict；TTA 的带 full/after_adapt
        diag = result.diagnostics
        if 'full' in diag:
            full_d = diag['full']
            lines.append("  [全量测试集] 预测类别分布 (bincount):")
            bincount = full_d.get('prediction_bincount', [])
            for c in range(min(len(bincount), num_classes)):
                lines.append(f"    类 {c}: {bincount[c]}")
            lines.append("  [全量测试集] 各类别准确率 (%):")
            acc = full_d.get('per_class_accuracy', [])
            for c in range(min(len(acc), num_classes)):
                lines.append(f"    类 {c}: {acc[c]:.1f}%")
            if 'after_adapt' in diag:
                ad = diag['after_adapt']
                lines.append("  [适应阶段样本] 预测类别分布 (bincount):")
                bincount_ad = ad.get('prediction_bincount', [])
                for c in range(min(len(bincount_ad), num_classes)):
                    lines.append(f"    类 {c}: {bincount_ad[c]}")
                lines.append("  [适应阶段样本] 各类别准确率 (%):")
                acc_ad = ad.get('per_class_accuracy', [])
                for c in range(min(len(acc_ad), num_classes)):
                    lines.append(f"    类 {c}: {acc_ad[c]:.1f}%")
        else:
            bincount = diag.get('prediction_bincount', [])
            acc = diag.get('per_class_accuracy', [])
            lines.append("  预测类别分布 (bincount):")
            for c in range(min(len(bincount), num_classes)):
                lines.append(f"    类 {c}: {bincount[c]}")
            lines.append("  各类别准确率 (%):")
            for c in range(min(len(acc), num_classes)):
                lines.append(f"    类 {c}: {acc[c]:.1f}%")
        lines.append("")
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("\n".join(lines))
    print(f"✓ 诊断报告已保存到: {report_path}")


def generate_comparison_report(
    results: List[ExperimentResult],
    max_adapt_steps: Optional[int] = None,
    batch_size: Optional[int] = None,
) -> str:
    """
    生成对比报告

    参数:
        results: 实验结果列表
        max_adapt_steps: 若设置，在报告中注明适应步数限制
        batch_size: 若设置，在报告中注明 batch 大小

    返回:
        报告字符串
    """
    # 按配置ID排序
    results_sorted = sorted(results, key=lambda x: x.config_id)

    # 找到Source-Only基线
    baseline_result = next((r for r in results_sorted if r.config_id == 0), None)
    baseline_acc = baseline_result.final_accuracy if baseline_result else 0.0

    report_lines = []
    report_lines.append("=" * 80)
    report_lines.append("消融实验结果对比报告")
    report_lines.append("=" * 80)
    report_lines.append("")
    if batch_size is not None:
        report_lines.append(f"Batch size: {batch_size}")
        report_lines.append("")
    if max_adapt_steps is not None:
        report_lines.append(f"适应步数限制: 仅前 {max_adapt_steps} 步做适应，准确率在全量测试集上统计")
        report_lines.append("")
    report_lines.append(f"基线准确率 (Source-Only): {baseline_acc:.2f}%")
    report_lines.append("")
    report_lines.append("-" * 80)
    report_lines.append(f"{'配置':<6} {'名称':<20} {'准确率':<12} {'相对基线':<12} {'执行时间':<12}")
    report_lines.append("-" * 80)
    
    for result in results_sorted:
        relative_improvement = result.final_accuracy - baseline_acc
        relative_pct = (relative_improvement / baseline_acc * 100) if baseline_acc > 0 else 0.0
        
        report_lines.append(
            f"{result.config_id:<6} "
            f"{result.config_name:<20} "
            f"{result.final_accuracy:>10.2f}% "
            f"{relative_improvement:>+10.2f}% ({relative_pct:>+6.2f}%) "
            f"{result.execution_time:>10.2f}s"
        )
    
    report_lines.append("-" * 80)
    report_lines.append("")
    
    # 分析最佳和最差配置
    if len(results_sorted) > 1:
        best_result = max(results_sorted, key=lambda x: x.final_accuracy)
        worst_result = min(results_sorted, key=lambda x: x.final_accuracy)
        
        report_lines.append("关键发现:")
        report_lines.append(f"  最佳配置: 配置{best_result.config_id} ({best_result.config_name}) - {best_result.final_accuracy:.2f}%")
        report_lines.append(f"  最差配置: 配置{worst_result.config_id} ({worst_result.config_name}) - {worst_result.final_accuracy:.2f}%")
        report_lines.append("")
        
        # 找出比基线差的配置
        worse_than_baseline = [r for r in results_sorted if r.config_id != 0 and r.final_accuracy < baseline_acc]
        if worse_than_baseline:
            report_lines.append("⚠️  以下配置性能低于基线:")
            for result in worse_than_baseline:
                diff = baseline_acc - result.final_accuracy
                report_lines.append(f"  配置{result.config_id} ({result.config_name}): 低{diff:.2f}%")
            report_lines.append("")
        
        # 找出比基线好的配置
        better_than_baseline = [r for r in results_sorted if r.config_id != 0 and r.final_accuracy > baseline_acc]
        if better_than_baseline:
            report_lines.append("✓ 以下配置性能优于基线:")
            for result in better_than_baseline:
                diff = result.final_accuracy - baseline_acc
                report_lines.append(f"  配置{result.config_id} ({result.config_name}): 高{diff:.2f}%")
            report_lines.append("")
    
    report_lines.append("=" * 80)
    
    return "\n".join(report_lines)


def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description='PU数据集消融实验：验证MA-RTA各组件有效性',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        '--lr', '--learning_rate',
        type=float,
        default=1e-3,
        dest='learning_rate',
        help='TTA 学习率（仅更新 BN 参数）',
    )
    parser.add_argument(
        '--max_adapt_steps',
        type=int,
        default=1500,
        metavar='N',
        help='仅前 N 步做适应，之后仅推理；设为 0 表示全量适应（对所有 batch 做适应）',
    )
    parser.add_argument(
        '--configs',
        type=int,
        nargs='+',
        default=None,
        metavar='ID',
        help='要运行的配置 ID 列表，例如 --configs 0 1 12；不指定则运行全部 0-12',
    )
    parser.add_argument(
        '--clip_grad_norm',
        type=float,
        default=None,
        metavar='MAX_NORM',
        help='梯度裁剪最大范数，不指定则不裁剪；例如 1.0 可缓解坍塌',
    )
    parser.add_argument(
        '--bn_lr_scale',
        type=float,
        default=1.0,
        metavar='SCALE',
        help='BN 层学习率缩放因子，实际 lr = learning_rate * bn_lr_scale；<1 更保守',
    )
    parser.add_argument(
        '--batch_size',
        type=int,
        default=16,
        metavar='B',
        help='TTA 时每批样本数；1=严格在线流式（梯度噪声大、易坍塌），8/16/32 更稳定、便于公平消融',
    )
    args = parser.parse_args()

    learning_rate = args.learning_rate
    max_adapt_steps: Optional[int] = args.max_adapt_steps if args.max_adapt_steps > 0 else None

    print("=" * 80)
    print("PU数据集消融实验")
    print("=" * 80)
    print()
    print("实验目标: 系统性地验证MA-RTA适配器各个组件的有效性")
    print("实验设置:")
    print("  任务: Source (Cond 0) -> Target (Cond 2)")
    print("  模型: ResNet18-1D")
    print("  数据集: PU数据集（11个类别）")
    print()
    
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print()
    
    # 实验参数
    checkpoint_path = 'ckpt/source_pu_c0.pth'
    data_root = "my_project/data/PU"
    target_condition_idx = 2  # N15_M07_F04 (目标域)
    input_kind = 'fft'  # 输入类型：'fft' 或 'raw'
    num_classes = 11  # PU数据集有11个类别
    memory_capacity = 128  # PU数据集使用更大的记忆库容量
    teacher_momentum = 0.999
    batch_size = args.batch_size

    if max_adapt_steps is not None:
        print(f"适应步数限制: 仅前 {max_adapt_steps} 步做适应")
    else:
        print("适应步数: 全量适应（对所有 batch 做适应）")
    print(f"Batch size: {batch_size} (1=在线流式，建议 8/16 做消融)")
    print(f"学习率: {learning_rate}")
    if args.bn_lr_scale != 1.0:
        print(f"BN 学习率缩放: {args.bn_lr_scale} (实际 BN lr = {learning_rate * args.bn_lr_scale})")
    if args.clip_grad_norm is not None:
        print(f"梯度裁剪: max_norm={args.clip_grad_norm}")
    print()
    
    # 要运行的配置ID列表
    config_ids_to_run = list(EXPERIMENT_CONFIGS.keys()) if args.configs is None else args.configs
    print(f"将运行 {len(config_ids_to_run)} 个实验配置")
    print()
    
    # 加载目标域测试数据
    print("正在加载目标域数据...")
    print(f"数据根目录: {data_root}")
    print(f"目标域工况索引: {target_condition_idx}")
    print(f"输入类型: {input_kind}")
    print()
    
    test_dataset = PUDataset(
        root=data_root,
        condition_idx=target_condition_idx,
        input_kind=input_kind,
        verbose=True
    )
    
    print(f"\n目标域数据集大小: {len(test_dataset)}")
    print()
    
    # 创建数据加载器
    # 注意：对于TTA实验，必须打乱数据以避免模式坍塌（Mode Collapse）
    # 因为PU数据集是按类别顺序排列的（Ordered Stream）
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=True,  # 打乱数据，模拟i.i.d.分布，避免模式坍塌
        num_workers=0,  # 设置为0以避免多进程问题
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    # 运行所有实验
    results = []
    
    for config_id in config_ids_to_run:
        config = EXPERIMENT_CONFIGS[config_id]
        
        # 重新加载模型（确保干净状态）
        print(f"\n{'='*80}")
        print(f"准备运行配置{config_id}: {config.name}")
        print(f"{'='*80}\n")
        
        model = load_model(checkpoint_path, device, num_classes)
        
        # 运行实验
        if config_id == 0:
            # Source-Only基线
            result = run_source_only_baseline(
                model, test_loader, device,
                num_classes=num_classes,
                enable_diagnostics=True,
            )
        else:
            # TTA实验
            result = run_tta_experiment(
                config=config,
                model=model,
                test_loader=test_loader,
                device=device,
                num_classes=num_classes,
                learning_rate=learning_rate,
                memory_capacity=memory_capacity,
                teacher_momentum=teacher_momentum,
                max_adapt_steps=max_adapt_steps,
                enable_diagnostics=True,
                bn_lr_scale=args.bn_lr_scale,
                clip_grad_norm=args.clip_grad_norm,
            )
        
        results.append(result)
        
        # 清理GPU缓存
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    
    # 保存结果
    output_dir = Path('results')
    output_dir.mkdir(exist_ok=True)
    output_path = output_dir / 'ablation_pu.json'
    save_results(
        results,
        str(output_path),
        max_adapt_steps=max_adapt_steps,
        batch_size=batch_size,
    )

    # 写入诊断报告（预测分布与 per-class 准确率）
    write_diagnostics_report(
        results,
        str(output_dir / 'ablation_pu_diagnostics.txt'),
        num_classes=num_classes,
        batch_size=batch_size,
    )

    # 生成并打印对比报告
    print()
    report = generate_comparison_report(
        results,
        max_adapt_steps=max_adapt_steps,
        batch_size=batch_size,
    )
    print(report)
    
    # 保存报告到文件
    report_path = output_dir / 'ablation_pu_report.txt'
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report)
    print(f"✓ 对比报告已保存到: {report_path}")
    print()


if __name__ == '__main__':
    main()
