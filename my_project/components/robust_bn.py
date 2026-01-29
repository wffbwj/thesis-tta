"""
用于测试时适应的鲁棒批归一化模块

本模块实现了鲁棒批归一化层，使用指数移动平均（EMA）维护全局统计信息，
而不是仅依赖批统计信息。这使得它们在测试时适应期间对小批次大小和
非平稳数据分布具有鲁棒性。

关键特性:
- 维护源域统计信息（来自预训练）
- 在适应期间使用基于动量的 EMA 更新统计信息
- 防止小批次或不具代表性批次的不稳定性

参考:
    Yuan et al., "Robust Test-Time Adaptation in Dynamic Scenarios", CVPR 2023
    https://github.com/BIT-DA/RoTTA
"""

from typing import Optional
from copy import deepcopy

import torch
import torch.nn as nn


class MomentumBN(nn.Module):
    """
    基于动量的批归一化基类
    
    此类作为 RobustBN1d 和 RobustBN2d 的基础。
    它初始化源域统计信息的缓冲区和可学习的仿射参数（权重和偏置）。
    
    前向传播在子类中实现，以处理不同的输入维度（1D 与 2D）。
    
    属性:
        num_features: 特征/通道数
        momentum: 更新统计信息的动量因子（0 到 1）
                 更高的动量给当前批次更多权重
        source_mean: 来自源域的运行均值（预训练）
        source_var: 来自源域的运行方差（预训练）
        target_mean: 目标域的运行均值（原始实现中未积极使用）
        target_var: 目标域的运行方差（原始实现中未积极使用）
        weight: 可学习的仿射缩放参数（gamma）
        bias: 可学习的仿射偏移参数（beta）
        eps: 数值稳定性小常数
    """
    
    def __init__(
        self, 
        bn_layer: nn.BatchNorm2d,  # 也可以是 BatchNorm1d
        momentum: float
    ):
        """
        从现有 BatchNorm 层初始化 MomentumBN
        
        参数:
            bn_layer: 预训练的 BatchNorm 层（BatchNorm1d 或 BatchNorm2d），
                     从中复制统计信息和参数
            momentum: EMA 更新的动量因子
                     - momentum=0: 仅使用源统计信息（无适应）
                     - momentum=1: 仅使用当前批次（如标准 BN）
                     - momentum 在 (0,1): 混合源和当前批次
        """
        super().__init__()
        self.num_features = bn_layer.num_features
        self.momentum = momentum
        
        # 从预训练的 BN 层复制源域统计信息
        if (bn_layer.track_running_stats and 
            bn_layer.running_var is not None and 
            bn_layer.running_mean is not None):
            self.register_buffer("source_mean", deepcopy(bn_layer.running_mean))
            self.register_buffer("source_var", deepcopy(bn_layer.running_var))
            self.source_num = bn_layer.num_batches_tracked
        else:
            raise ValueError(
                "BatchNorm 层必须具有 track_running_stats=True 和 "
                "有效的 running_mean/running_var"
            )
        
        # 复制可学习的仿射参数
        self.weight = deepcopy(bn_layer.weight)
        self.bias = deepcopy(bn_layer.bias)

        # 初始化目标域统计信息（供将来潜在使用）
        self.register_buffer("target_mean", torch.zeros_like(self.source_mean))
        self.register_buffer("target_var", torch.ones_like(self.source_var))
        
        # 存储用于数值稳定性的 epsilon
        self.eps = bn_layer.eps

        # 当前批次统计信息的占位符（未积极使用）
        self.current_mu: Optional[torch.Tensor] = None
        self.current_sigma: Optional[torch.Tensor] = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播 - 必须在子类中实现"""
        raise NotImplementedError("子类必须实现 forward()")


class RobustBN1d(MomentumBN):
    """
    用于 1D 数据的鲁棒批归一化
    
    对形状为 (N, C) 的 2D 张量应用鲁棒批归一化，其中:
    - N 是批次大小
    - C 是特征/通道数
    
    在训练（适应）期间:
        - 在维度 0 上计算批统计信息
        - 使用 EMA 更新源统计信息: 
          new_stat = (1 - momentum) * source_stat + momentum * batch_stat
        - 使用更新的统计信息进行归一化
    
    在评估期间:
        - 仅使用累积的源统计信息（不计算批统计信息）
    
    示例:
        >>> bn_layer = nn.BatchNorm1d(128)
        >>> robust_bn = RobustBN1d(bn_layer, momentum=0.1)
        >>> x = torch.randn(32, 128)  # (batch_size, features)
        >>> output = robust_bn(x)
    """
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        1D 输入的前向传播
        
        参数:
            x: 输入张量，形状为 (N, C) 或 (N, C, L)，其中:
               - N 是批次大小
               - C 是特征/通道数
               - L 是序列长度（可选）
        
        返回:
            归一化和仿射变换后的张量，形状与输入相同
        """
        # 确定输入是 2D 还是 3D
        is_3d = (x.dim() == 3)
        
        if self.training:
            # 修复：检查有效 batch size
            batch_size = x.size(0)
            min_batch_size = 2  # 最小有效 batch size
            
            if is_3d:
                # 对于 (N, C, L): 在批次和序列维度上计算统计信息（维度 [0, 2]）
                b_var, b_mean = torch.var_mean(
                    x, dim=[0, 2], unbiased=False, keepdim=False
                )  # 输出形状: (C,)
            else:
                # 对于 (N, C): 在批次维度上计算统计信息（维度 0）
                b_var, b_mean = torch.var_mean(
                    x, dim=0, unbiased=False, keepdim=False
                )  # 输出形状: (C,)
            
            # 修复：如果 batch size 太小，使用更保守的更新策略
            if batch_size < min_batch_size:
                # 使用更小的动量，更依赖源域统计量
                effective_momentum = self.momentum * (batch_size / min_batch_size)
            else:
                effective_momentum = self.momentum
            
            # 使用基于动量的 EMA 更新源统计信息
            mean = (1 - effective_momentum) * self.source_mean + effective_momentum * b_mean
            var = (1 - effective_momentum) * self.source_var + effective_momentum * b_var
            
            # 存储更新的统计信息
            self.source_mean = deepcopy(mean.detach())
            self.source_var = deepcopy(var.detach())
            
            # 重塑以进行广播
            if is_3d:
                mean = mean.view(1, -1, 1)  # (1, C, 1)
                var = var.view(1, -1, 1)    # (1, C, 1)
            else:
                mean = mean.view(1, -1)     # (1, C)
                var = var.view(1, -1)       # (1, C)
        else:
            # 评估模式：仅使用累积的源统计信息
            if is_3d:
                mean = self.source_mean.view(1, -1, 1)
                var = self.source_var.view(1, -1, 1)
            else:
                mean = self.source_mean.view(1, -1)
                var = self.source_var.view(1, -1)

        # 归一化: (x - mean) / sqrt(var + eps)
        x = (x - mean) / torch.sqrt(var + self.eps)
        
        # 应用仿射变换: gamma * x + beta
        if is_3d:
            weight = self.weight.view(1, -1, 1)
            bias = self.bias.view(1, -1, 1)
        else:
            weight = self.weight.view(1, -1)
            bias = self.bias.view(1, -1)
        
        return x * weight + bias


class RobustBN2d(MomentumBN):
    """
    用于 2D 数据（图像）的鲁棒批归一化
    
    对形状为 (N, C, H, W) 的 4D 张量应用鲁棒批归一化，其中:
    - N 是批次大小
    - C 是通道数
    - H 是高度
    - W 是宽度
    
    在训练（适应）期间:
        - 在维度 [0, 2, 3]（批次、高度、宽度）上计算批统计信息
        - 使用 EMA 更新源统计信息:
          new_stat = (1 - momentum) * source_stat + momentum * batch_stat
        - 使用更新的统计信息进行归一化
    
    在评估期间:
        - 仅使用累积的源统计信息（不计算批统计信息）
    
    这是基于图像的测试时适应中最常用的变体。
    
    示例:
        >>> bn_layer = nn.BatchNorm2d(64)
        >>> robust_bn = RobustBN2d(bn_layer, momentum=0.1)
        >>> x = torch.randn(8, 64, 32, 32)  # (batch, channels, height, width)
        >>> output = robust_bn(x)
    """
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        2D 输入（图像）的前向传播
        
        参数:
            x: 输入张量，形状为 (N, C, H, W)，其中 N 是批次大小，
               C 是通道数，H 是高度，W 是宽度
        
        返回:
            归一化和仿射变换后的张量，形状与输入相同
        """
        if self.training:
            # 修复：检查有效 batch size
            batch_size = x.size(0)
            min_batch_size = 2  # 最小有效 batch size
            
            # 在批次、高度、宽度维度上计算批统计信息（维度 [0, 2, 3]）
            # 仅保留通道维度
            b_var, b_mean = torch.var_mean(
                x, dim=[0, 2, 3], unbiased=False, keepdim=False
            )  # 输出形状: (C,)
            
            # 修复：如果 batch size 太小，使用更保守的更新策略
            if batch_size < min_batch_size:
                # 使用更小的动量，更依赖源域统计量
                effective_momentum = self.momentum * (batch_size / min_batch_size)
            else:
                effective_momentum = self.momentum
            
            # 使用基于动量的 EMA 更新源统计信息
            mean = (1 - effective_momentum) * self.source_mean + effective_momentum * b_mean
            var = (1 - effective_momentum) * self.source_var + effective_momentum * b_var
            
            # 存储更新的统计信息
            self.source_mean = deepcopy(mean.detach())
            self.source_var = deepcopy(var.detach())
            
            # 重塑以进行广播: (C,) -> (1, C, 1, 1)
            mean = mean.view(1, -1, 1, 1)
            var = var.view(1, -1, 1, 1)
        else:
            # 评估模式：仅使用累积的源统计信息
            mean = self.source_mean.view(1, -1, 1, 1)
            var = self.source_var.view(1, -1, 1, 1)

        # 归一化: (x - mean) / sqrt(var + eps)
        x = (x - mean) / torch.sqrt(var + self.eps)
        
        # 应用仿射变换: gamma * x + beta
        weight = self.weight.view(1, -1, 1, 1)
        bias = self.bias.view(1, -1, 1, 1)
        
        return x * weight + bias


def replace_bn_with_robust_bn(
    model: nn.Module,
    momentum: float = 0.1,
    inplace: bool = True
) -> nn.Module:
    """
    将模型中的所有 BatchNorm 层替换为 RobustBN 层
    
    此实用函数遍历模型的模块并替换:
    - BatchNorm1d -> RobustBN1d
    - BatchNorm2d -> RobustBN2d
    
    参数:
        model: 要修改的 PyTorch 模型
        momentum: RobustBN 层的动量因子
        inplace: 如果为 True，则就地修改模型。如果为 False，则创建副本
    
    返回:
        具有 RobustBN 层的修改后模型
    
    示例:
        >>> model = torchvision.models.resnet18(pretrained=True)
        >>> model = replace_bn_with_robust_bn(model, momentum=0.1)
    """
    if not inplace:
        model = deepcopy(model)
    
    # 收集需要替换的所有 BN 层名称
    bn_layer_names = []
    for name, module in model.named_modules():
        if isinstance(module, nn.BatchNorm1d) or isinstance(module, nn.BatchNorm2d):
            bn_layer_names.append(name)
    
    # 替换每个 BN 层
    for name in bn_layer_names:
        # 获取 BN 层
        name_parts = name.split('.')
        parent = model
        for part in name_parts[:-1]:
            parent = getattr(parent, part)
        
        bn_layer = getattr(parent, name_parts[-1])
        
        # 创建相应的 RobustBN 层
        if isinstance(bn_layer, nn.BatchNorm1d):
            robust_bn = RobustBN1d(bn_layer, momentum)
        elif isinstance(bn_layer, nn.BatchNorm2d):
            robust_bn = RobustBN2d(bn_layer, momentum)
        else:
            continue
        
        # 替换层
        setattr(parent, name_parts[-1], robust_bn)
    
    return model
