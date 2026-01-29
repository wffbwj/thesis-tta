"""
MA-RTA（记忆增强鲁棒测试时适应）的组件模块

本模块包含从参考实现（RoTTA、CoTTA、EATA、ROID）中提取和重构的可重用组件。
"""

from .memory import MemoryItem, CSTU
from .robust_bn import MomentumBN, RobustBN1d, RobustBN2d, replace_bn_with_robust_bn
from .loss import (
    SoftLikelihoodRatio,
    Entropy,
    SymmetricCrossEntropy,
    AugCrossEntropy,
    GeneralizedCrossEntropy,
)
from .augmentation import (
    DualViewAugmentation,
    TimeDomainAugmentation,
    FrequencyDomainAugmentation,
)

__all__ = [
    # Memory Bank
    "MemoryItem",
    "CSTU",
    # Robust Batch Normalization
    "MomentumBN",
    "RobustBN1d",
    "RobustBN2d",
    "replace_bn_with_robust_bn",
    # Loss Functions
    "SoftLikelihoodRatio",
    "Entropy",
    "SymmetricCrossEntropy",
    "AugCrossEntropy",
    "GeneralizedCrossEntropy",
    # Augmentation
    "DualViewAugmentation",
    "TimeDomainAugmentation",
    "FrequencyDomainAugmentation",
]
