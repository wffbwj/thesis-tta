"""
MA-RTA 的模型模块

包含用于工业故障检测任务的骨干网络和模型架构。
"""

from .backbone import ResNet1D, resnet18_1d, resnet34_1d, resnet50_1d

__all__ = [
    "ResNet1D",
    "resnet18_1d",
    "resnet34_1d",
    "resnet50_1d",
]
