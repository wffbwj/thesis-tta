"""
用于工业故障检测的 1D ResNet 骨干网络

本模块实现了专门用于处理工业故障检测任务中振动信号的 1D ResNet 架构。

核心特性:
- 适配 1D 时间序列数据的 ResNet 架构
- 使用 RobustBN1d 替代标准 BatchNorm，用于测试时适应
- 适用于输入形状: (Batch, 1, Sequence_Length)
- 支持 ResNet-18 和 ResNet-34 配置

示例:
    >>> from my_project.models import resnet18_1d
    >>> model = resnet18_1d(num_classes=10, input_channels=1)
    >>> x = torch.randn(32, 1, 2048)  # Batch=32, Channels=1, Length=2048
    >>> output = model(x)  # Shape: (32, 10)
"""

from typing import List, Optional, Type, Union

import torch
import torch.nn as nn
from my_project.components.robust_bn import RobustBN1d


class BasicBlock1D(nn.Module):
    """
    用于 1D 信号的基础 ResNet 块。
    
    结构:
        Conv1d -> RobustBN1d -> ReLU -> Conv1d -> RobustBN1d -> (+shortcut) -> ReLU
    
    注意: 初始化时使用标准 BatchNorm1d，训练完成后通过 replace_bn_with_robust_bn() 
    方法替换为 RobustBN1d 用于测试时适应。
    
    参数:
        in_channels: 输入通道数
        out_channels: 输出通道数
        stride: 第一个卷积的步长 (默认: 1)
        downsample: 用于快捷连接的降采样层 (可选)
        kernel_size: 卷积核大小 (默认: 7)
    """
    
    expansion: int = 1
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        downsample: Optional[nn.Module] = None,
        kernel_size: int = 7,
    ):
        super(BasicBlock1D, self).__init__()
        
        padding = kernel_size // 2
        
        # First convolution
        self.conv1 = nn.Conv1d(
            in_channels, 
            out_channels, 
            kernel_size=kernel_size,
            stride=stride, 
            padding=padding, 
            bias=False
        )
        # 第一个 BN 层 - 初始化为占位符（标准 BatchNorm1d）
        # 注意: 训练完成后应通过 replace_bn_with_robust_bn() 替换为 RobustBN1d
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        
        # Second convolution
        self.conv2 = nn.Conv1d(
            out_channels, 
            out_channels, 
            kernel_size=kernel_size,
            stride=1, 
            padding=padding, 
            bias=False
        )
        self.bn2 = nn.BatchNorm1d(out_channels)
        
        self.downsample = downsample
        self.stride = stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """基础块的前向传播。"""
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out


class Bottleneck1D(nn.Module):
    """
    用于 1D 信号的瓶颈 ResNet 块（用于更深的网络）。
    
    结构:
        Conv1d(1x1) -> BN -> ReLU -> Conv1d(kx1) -> BN -> ReLU -> Conv1d(1x1) -> BN -> (+shortcut) -> ReLU
    
    参数:
        in_channels: 输入通道数
        out_channels: 输出通道数（将被扩展 4 倍）
        stride: 中间卷积的步长 (默认: 1)
        downsample: 用于快捷连接的降采样层 (可选)
        kernel_size: 中间卷积的核大小 (默认: 7)
    """
    
    expansion: int = 4
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        downsample: Optional[nn.Module] = None,
        kernel_size: int = 7,
    ):
        super(Bottleneck1D, self).__init__()
        
        width = out_channels
        padding = kernel_size // 2
        
        # 1x1 conv
        self.conv1 = nn.Conv1d(in_channels, width, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm1d(width)
        
        # kxk conv
        self.conv2 = nn.Conv1d(
            width, width, kernel_size=kernel_size, 
            stride=stride, padding=padding, bias=False
        )
        self.bn2 = nn.BatchNorm1d(width)
        
        # 1x1 conv (expansion)
        self.conv3 = nn.Conv1d(width, out_channels * self.expansion, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm1d(out_channels * self.expansion)
        
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """瓶颈块的前向传播。"""
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out


class ResNet1D(nn.Module):
    """
    用于时间序列分类的 1D ResNet（例如，振动信号故障检测）。
    
    该架构从原始 ResNet 论文适配而来，用于处理 1D 信号。
    处理输入形状为 (Batch, Channels, Sequence_Length) 的数据。
    
    架构:
        - 初始卷积层: 7x1 卷积，步长=2
        - 最大池化: 3x1，步长=2
        - 4 个残差层组 (layer1-layer4)
        - 全局平均池化
        - 全连接层
    
    参数:
        block: 块类型 (BasicBlock1D 或 Bottleneck1D)
        layers: 每个层组中块的数量列表
        num_classes: 输出类别数 (默认: 10)
        input_channels: 输入通道数 (默认: 1，单传感器)
        kernel_size: 卷积核大小 (默认: 7)
        initial_channels: 第一个卷积后的通道数 (默认: 64)
    
    示例:
        >>> model = ResNet1D(BasicBlock1D, [2, 2, 2, 2], num_classes=10)
        >>> x = torch.randn(16, 1, 2048)
        >>> output = model(x)  # Shape: (16, 10)
    """
    
    def __init__(
        self,
        block: Type[Union[BasicBlock1D, Bottleneck1D]],
        layers: List[int],
        num_classes: int = 10,
        input_channels: int = 1,
        kernel_size: int = 7,
        initial_channels: int = 64,
        force_initial_kernel_size: bool = True,  # 是否强制第一层kernel_size至少为15
    ):
        super(ResNet1D, self).__init__()
        
        self.in_channels = initial_channels
        self.kernel_size = kernel_size
        
        # Initial convolution: 修复感受野过小的问题
        # 原问题: kernel_size=7, stride=2 导致感受野过小（仅0.54%），无法捕获完整信号特征
        # 修复: 增加kernel_size到15，减小stride到1，扩大感受野
        # 注意: 如果force_initial_kernel_size=False，则使用传入的kernel_size（用于加载旧checkpoint）
        if force_initial_kernel_size:
            initial_kernel_size = max(kernel_size, 15)  # 至少15，保证足够大的感受野
        else:
            initial_kernel_size = kernel_size  # 使用传入的kernel_size
        self.conv1 = nn.Conv1d(
            input_channels, 
            self.in_channels, 
            kernel_size=initial_kernel_size,
            stride=1,  # 改为1，减少信息丢失
            padding=initial_kernel_size // 2, 
            bias=False
        )
        self.bn1 = nn.BatchNorm1d(self.in_channels)
        self.relu = nn.ReLU(inplace=True)
        
        # Max pooling: reduce sequence length by 2 again
        self.maxpool = nn.MaxPool1d(kernel_size=3, stride=2, padding=1)
        
        # Residual layers
        self.layer1 = self._make_layer(block, 64, layers[0], stride=1)
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)
        
        # Global average pooling and classifier
        self.avgpool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(512 * block.expansion, num_classes)
        
        # Initialize weights
        self._initialize_weights()

    def _make_layer(
        self,
        block: Type[Union[BasicBlock1D, Bottleneck1D]],
        channels: int,
        num_blocks: int,
        stride: int = 1,
    ) -> nn.Sequential:
        """
        创建残差层组
        
        参数:
            block: 要使用的块类型
            channels: 输出通道数
            num_blocks: 此层中的块数
            stride: 第一个块的步长（用于下采样）
        
        返回:
            包含所有块的顺序模块
        """
        downsample = None
        
        # 如果需要，创建下采样层（当维度改变时）
        if stride != 1 or self.in_channels != channels * block.expansion:
            downsample = nn.Sequential(
                nn.Conv1d(
                    self.in_channels, 
                    channels * block.expansion,
                    kernel_size=1, 
                    stride=stride, 
                    bias=False
                ),
                nn.BatchNorm1d(channels * block.expansion),
            )
        
        layers = []
        # 第一个块（可能下采样）
        layers.append(
            block(
                self.in_channels, 
                channels, 
                stride, 
                downsample,
                kernel_size=self.kernel_size
            )
        )
        self.in_channels = channels * block.expansion
        
        # 剩余块
        for _ in range(1, num_blocks):
            layers.append(
                block(
                    self.in_channels, 
                    channels,
                    kernel_size=self.kernel_size
                )
            )
        
        return nn.Sequential(*layers)

    def _initialize_weights(self):
        """使用 Kaiming 初始化初始化权重"""
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                # 修复：将初始化标准差从 0.01 改为 0.1，避免 logits 过小
                # 原问题：std=0.01 导致 FC 层输出过小，Softmax 接近均匀分布，准确率接近随机猜测
                nn.init.normal_(m.weight, 0, 0.1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        网络的前向传播
        
        参数:
            x: 输入张量，形状为 (Batch, Channels, Sequence_Length)
        
        返回:
            输出 logits，形状为 (Batch, num_classes)
        """
        # 初始层
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        
        # 残差层
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        
        # 全局池化和分类器
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        
        return x
    
    def replace_bn_with_robust_bn(self, momentum: float = 0.1) -> None:
        """
        将所有 BatchNorm1d 层替换为 RobustBN1d，用于测试时适应
        
        重要: 此方法应在模型在源域上训练后、测试时适应之前调用
        
        参数:
            momentum: RobustBN1d 的动量参数（默认: 0.1）
        
        示例:
            >>> model = resnet18_1d(num_classes=10)
            >>> # ... 训练模型 ...
            >>> model.eval()
            >>> model.replace_bn_with_robust_bn(momentum=0.1)
            >>> # 现在可以进行测试时适应
        """
        def replace_bn_recursive(module: nn.Module, name: str = ''):
            """递归替换 BN 层"""
            for child_name, child_module in module.named_children():
                full_name = f"{name}.{child_name}" if name else child_name
                
                if isinstance(child_module, nn.BatchNorm1d):
                    # 替换为 RobustBN1d
                    robust_bn = RobustBN1d(child_module, momentum=momentum)
                    setattr(module, child_name, robust_bn)
                    print(f"  已替换 {full_name}: BatchNorm1d -> RobustBN1d")
                else:
                    # 递归处理子模块
                    replace_bn_recursive(child_module, full_name)
        
        print("正在将 BatchNorm1d 层替换为 RobustBN1d...")
        replace_bn_recursive(self)
        print("✓ 所有 BatchNorm1d 层已替换！")


def resnet18_1d(
    num_classes: int = 10, 
    input_channels: int = 1,
    kernel_size: int = 7,
    pretrained: bool = False,
    force_initial_kernel_size: bool = True,  # 是否强制第一层kernel_size至少为15
) -> ResNet1D:
    """
    构建用于 1D 信号的 ResNet-18 模型
    
    参数:
        num_classes: 输出类别数
        input_channels: 输入通道数（默认: 1）
        kernel_size: 卷积核大小（默认: 7）
        pretrained: 是否加载预训练权重（未实现）
        force_initial_kernel_size: 是否强制第一层kernel_size至少为15（默认: True）
                                  设置为False以加载使用较小kernel_size训练的checkpoint
    
    返回:
        18 层的 ResNet1D 模型
    
    示例:
        >>> model = resnet18_1d(num_classes=10, input_channels=1)
        >>> model.eval()
        >>> model.replace_bn_with_robust_bn(momentum=0.1)  # 用于测试时适应
    """
    if pretrained:
        raise NotImplementedError("Pretrained weights not available for 1D ResNet")
    
    model = ResNet1D(
        BasicBlock1D, 
        [2, 2, 2, 2], 
        num_classes=num_classes,
        input_channels=input_channels,
        kernel_size=kernel_size,
        force_initial_kernel_size=force_initial_kernel_size,
    )
    return model


def resnet34_1d(
    num_classes: int = 10, 
    input_channels: int = 1,
    kernel_size: int = 7,
    pretrained: bool = False,
) -> ResNet1D:
    """
    构建用于 1D 信号的 ResNet-34 模型
    
    参数:
        num_classes: 输出类别数
        input_channels: 输入通道数（默认: 1）
        kernel_size: 卷积核大小（默认: 7）
        pretrained: 是否加载预训练权重（未实现）
    
    返回:
        34 层的 ResNet1D 模型
    
    示例:
        >>> model = resnet34_1d(num_classes=10, input_channels=1)
    """
    if pretrained:
        raise NotImplementedError("Pretrained weights not available for 1D ResNet")
    
    model = ResNet1D(
        BasicBlock1D, 
        [3, 4, 6, 3], 
        num_classes=num_classes,
        input_channels=input_channels,
        kernel_size=kernel_size,
    )
    return model


def resnet50_1d(
    num_classes: int = 10, 
    input_channels: int = 1,
    kernel_size: int = 7,
    pretrained: bool = False,
) -> ResNet1D:
    """
    构建用于 1D 信号的 ResNet-50 模型（使用瓶颈块）
    
    参数:
        num_classes: 输出类别数
        input_channels: 输入通道数（默认: 1）
        kernel_size: 卷积核大小（默认: 7）
        pretrained: 是否加载预训练权重（未实现）
    
    返回:
        50 层的 ResNet1D 模型
    """
    if pretrained:
        raise NotImplementedError("Pretrained weights not available for 1D ResNet")
    
    model = ResNet1D(
        Bottleneck1D, 
        [3, 4, 6, 3], 
        num_classes=num_classes,
        input_channels=input_channels,
        kernel_size=kernel_size,
    )
    return model
