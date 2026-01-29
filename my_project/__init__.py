"""
MA-RTA: 记忆增强鲁棒测试时适应

用于工业故障检测的测试时适应框架。

主要组件:
- components: 核心构建块（记忆库、鲁棒 BN、损失函数）
- models: 骨干网络（用于振动信号的 1D ResNet）
- adapter: 测试时适应流程（MA_RTA_Adapter）

快速开始:
    >>> from my_project.models import resnet18_1d
    >>> from my_project.adapter import MA_RTA_Adapter
    >>> 
    >>> # 创建并加载预训练模型
    >>> model = resnet18_1d(num_classes=10)
    >>> model.load_state_dict(torch.load("pretrained.pth"))
    >>> model.replace_bn_with_robust_bn(momentum=0.1)
    >>> 
    >>> # 创建适配器
    >>> optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)
    >>> adapter = MA_RTA_Adapter(model, optimizer, num_classes=10)
    >>> 
    >>> # 在测试时适应
    >>> for x, _ in test_loader:
    ...     outputs = adapter.adapt_and_predict(x)
"""

from my_project.adapter import MA_RTA_Adapter

__version__ = "0.1.0"
__all__ = ["MA_RTA_Adapter"]
