"""
测试时适应的损失函数模块

本模块实现了用于测试时适应的各种损失函数，
重点关注标准交叉熵的鲁棒替代方案。

主要损失函数:
- SoftLikelihoodRatio: 用于伪标签的噪声鲁棒损失
- Entropy: 标准熵最小化
- SymmetricCrossEntropy: 双向一致性损失

参考:
    Döbler et al., "ROID: Universal Test-time Adaptation through Weight 
    Ensembling, Diversity Weighting, and Prior Correction", ICCV 2023
    https://github.com/mariodoebler/test-time-adaptation
"""

from typing import Optional

import torch
import torch.nn as nn


class SoftLikelihoodRatio(nn.Module):
    """
    软似然比 (SLR) 损失，用于鲁棒的伪标签学习
    
    与对噪声预测敏感的标准熵最小化不同，
    SLR 损失使用似然比 log(p/(1-p))，对标签噪声和错误伪标签更加鲁棒。
    
    数学公式:
        对于每个具有预测概率 p_i 的样本:
        SLR = -∑_i p_i * log(p_i / (1 - p_i))
    
    关键特性:
        - 比交叉熵对噪声伪标签更鲁棒
        - 鼓励置信预测（高最大概率）
        - 裁剪参数防止 p_i → 1 时的数值不稳定
    
    属性:
        clip: 最大概率值（默认: 0.99），避免 log(0)
        eps: 数值稳定性小常数（默认: 1e-5）
    
    参考:
        Döbler et al., "Universal Test-time Adaptation through Weight Ensembling, 
        Diversity Weighting, and Prior Correction", ICCV 2023
    
    示例:
        >>> slr_loss = SoftLikelihoodRatio(clip=0.99, eps=1e-5)
        >>> logits = torch.randn(32, 10)  # (batch_size, num_classes)
        >>> loss = slr_loss(logits)
        >>> loss.mean().backward()  # loss shape: (32,)
    """
    
    def __init__(self, clip: float = 0.99, eps: float = 1e-5):
        """
        初始化软似然比损失
        
        参数:
            clip: 裁剪到的最大概率值 (0 < clip < 1)
                 当 p_i → 1 时防止 log(0)。默认: 0.99
            eps: 为数值稳定性添加的小常数。默认: 1e-5
        """
        super(SoftLikelihoodRatio, self).__init__()
        self.eps = eps
        self.clip = clip
        
        if not (0.0 < clip < 1.0):
            raise ValueError(f"clip must be in (0, 1), got {clip}")
        if eps <= 0:
            raise ValueError(f"eps must be positive, got {eps}")

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        """
        计算软似然比损失
        
        参数:
            logits: 原始模型输出（softmax 之前），形状为 (N, C)
                   其中 N 是批次大小，C 是类别数
        
        返回:
            损失值，形状为 (N,)，每个样本一个标量
            使用 .mean() 或 .sum() 进行最终聚合
        """
        # 将 logits 转换为概率
        probs = logits.softmax(dim=1)  # Shape: (N, C)
        
        # 裁剪概率以防止数值问题
        probs = torch.clamp(probs, min=0.0, max=self.clip)
        
        # 计算似然比: p / (1 - p)
        # 添加 eps 以保证数值稳定性
        ratio = probs / (torch.ones_like(probs) - probs + self.eps)
        
        # 计算 SLR: -∑_i p_i * log(ratio_i)
        loss = -(probs * torch.log(ratio + self.eps)).sum(dim=1)  # Shape: (N,)
        
        return loss
    
    def __call__(self, logits: torch.Tensor) -> torch.Tensor:
        """forward() 的别名，保持与原始 API 的一致性"""
        return self.forward(logits)


class Entropy(nn.Module):
    """
    用于无监督学习的标准熵损失
    
    熵 = -∑_i p_i * log(p_i)
    
    最小化熵鼓励模型做出置信预测，
    这在没有标签可用的测试时适应中很有用。
    
    示例:
        >>> entropy_loss = Entropy()
        >>> logits = torch.randn(32, 10)
        >>> loss = entropy_loss(logits).mean()
    """
    
    def __init__(self):
        super(Entropy, self).__init__()

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        """
        计算熵损失
        
        参数:
            logits: 原始模型输出，形状为 (N, C)
        
        返回:
            熵值，形状为 (N,)
        """
        return -(logits.softmax(1) * logits.log_softmax(1)).sum(1)
    
    def __call__(self, logits: torch.Tensor) -> torch.Tensor:
        return self.forward(logits)


class SymmetricCrossEntropy(nn.Module):
    """
    用于一致性正则化的对称交叉熵
    
    计算两个交叉熵项的加权组合:
        Loss = (1-α) * CE(x_ema, x) + α * CE(x, x_ema)
    
    这种双向损失鼓励模型输出之间的一致性
    （例如，均值教师框架中的学生和教师预测）。
    
    属性:
        alpha: 第二项的权重（默认: 0.5，等权重）
    
    示例:
        >>> loss_fn = SymmetricCrossEntropy(alpha=0.5)
        >>> logits_student = torch.randn(32, 10)
        >>> logits_teacher = torch.randn(32, 10)
        >>> loss = loss_fn(logits_student, logits_teacher).mean()
    """
    
    def __init__(self, alpha: float = 0.5):
        """
        初始化对称交叉熵损失
        
        参数:
            alpha: 反向交叉熵项的权重 (0 ≤ alpha ≤ 1)
                  alpha=0: 仅 CE(x_ema, x)
                  alpha=0.5: 等权重（对称）
                  alpha=1: 仅 CE(x, x_ema)
        """
        super(SymmetricCrossEntropy, self).__init__()
        self.alpha = alpha

    def forward(self, x: torch.Tensor, x_ema: torch.Tensor) -> torch.Tensor:
        """
        计算对称交叉熵
        
        参数:
            x: 学生模型 logits，形状为 (N, C)
            x_ema: 教师/EMA 模型 logits，形状为 (N, C)
        
        返回:
            损失值，形状为 (N,)
        """
        ce_forward = -(x_ema.softmax(1) * x.log_softmax(1)).sum(1)
        ce_reverse = -(x.softmax(1) * x_ema.log_softmax(1)).sum(1)
        return (1 - self.alpha) * ce_forward + self.alpha * ce_reverse
    
    def __call__(self, x: torch.Tensor, x_ema: torch.Tensor) -> torch.Tensor:
        return self.forward(x, x_ema)


class AugCrossEntropy(nn.Module):
    """
    用于一致性正则化的增强感知交叉熵
    
    计算原始预测和增强预测之间的一致性损失，
    两者都由教师/EMA 模型监督:
        Loss = (1-α) * CE(x_ema, x) + α * CE(x_ema, x_aug)
    
    这鼓励模型对同一输入的不同增强版本产生一致的预测。
    
    属性:
        alpha: 增强项的权重（默认: 0.5）
    
    示例:
        >>> loss_fn = AugCrossEntropy(alpha=0.5)
        >>> logits_orig = torch.randn(32, 10)
        >>> logits_aug = torch.randn(32, 10)
        >>> logits_teacher = torch.randn(32, 10)
        >>> loss = loss_fn(logits_orig, logits_aug, logits_teacher).mean()
    """
    
    def __init__(self, alpha: float = 0.5):
        """
        初始化增强交叉熵损失
        
        参数:
            alpha: 增强预测项的权重 (0 ≤ alpha ≤ 1)
        """
        super(AugCrossEntropy, self).__init__()
        self.alpha = alpha

    def forward(
        self, 
        x: torch.Tensor, 
        x_aug: torch.Tensor, 
        x_ema: torch.Tensor
    ) -> torch.Tensor:
        """
        计算增强交叉熵
        
        参数:
            x: 原始输入 logits，形状为 (N, C)
            x_aug: 增强输入 logits，形状为 (N, C)
            x_ema: 教师/EMA 模型 logits，形状为 (N, C)
        
        返回:
            损失值，形状为 (N,)
        """
        ce_orig = -(x.softmax(1) * x_ema.log_softmax(1)).sum(1)
        ce_aug = -(x_aug.softmax(1) * x_ema.log_softmax(1)).sum(1)
        return (1 - self.alpha) * ce_orig + self.alpha * ce_aug
    
    def __call__(
        self, 
        x: torch.Tensor, 
        x_aug: torch.Tensor, 
        x_ema: torch.Tensor
    ) -> torch.Tensor:
        return self.forward(x, x_aug, x_ema)


class GeneralizedCrossEntropy(nn.Module):
    """
    用于噪声鲁棒学习的广义交叉熵 (GCE) 损失
    
    GCE 是交叉熵的推广，对标签噪声更加鲁棒。
    它使用参数 q 的 Box-Cox 变换:
        GCE = (1 - p_y^q) / q
    
    当 q=0 时，退化为标准交叉熵。
    当 q>0 时，对噪声标签更加鲁棒。
    
    参考:
        Zhang & Sabuncu, "Generalized Cross Entropy Loss for Training Deep 
        Neural Networks with Noisy Labels", NeurIPS 2018
        https://arxiv.org/abs/1805.07836
    
    属性:
        q: Box-Cox 变换参数（默认: 0.8）
    
    示例:
        >>> gce_loss = GeneralizedCrossEntropy(q=0.8)
        >>> logits = torch.randn(32, 10)
        >>> loss = gce_loss(logits).mean()  # 无监督（使用 argmax）
        >>> 
        >>> targets = torch.randint(0, 10, (32,))
        >>> loss = gce_loss(logits, targets).mean()  # 有监督
    """
    
    def __init__(self, q: float = 0.8):
        """
        初始化广义交叉熵损失
        
        参数:
            q: 鲁棒性参数 (0 ≤ q ≤ 1)
               q=0: 标准交叉熵
               q→1: 对标签噪声更鲁棒
        """
        super(GeneralizedCrossEntropy, self).__init__()
        self.q = q

    def forward(
        self, 
        logits: torch.Tensor, 
        targets: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        计算广义交叉熵
        
        参数:
            logits: 模型 logits，形状为 (N, C)
            targets: 可选的目标类别索引，形状为 (N,)
                    如果为 None，使用 logits 的 argmax（伪标签）
        
        返回:
            损失值，形状为 (N,)
        """
        probs = logits.softmax(1)
        
        if targets is None:
            targets = probs.argmax(dim=1)
        
        # 获取目标类别的概率
        probs_with_correct_idx = probs.index_select(-1, targets).diag()
        
        # 计算 GCE: (1 - p^q) / q
        return (1.0 - probs_with_correct_idx ** self.q) / self.q
    
    def __call__(
        self, 
        logits: torch.Tensor, 
        targets: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        return self.forward(logits, targets)
