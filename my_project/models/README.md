# 1D ResNet Backbone for Industrial Fault Detection

## 📖 概述

本模块实现了专门用于工业振动信号故障检测的 1D ResNet 架构。

**核心特性**：
- ✅ 适配 1D 时间序列数据（振动信号）
- ✅ 使用 **RobustBN1d** 替代标准 BatchNorm（用于测试时适应）
- ✅ 支持输入形状：`(Batch, Channels, Sequence_Length)`
- ✅ 提供 ResNet-18、ResNet-34、ResNet-50 配置
- ✅ 灵活的序列长度（256-8192+）

---

## 🏗️ 模型架构

### ResNet-18-1D

```
输入: (Batch, 1, 2048)
  ↓
Conv1d (7x1, stride=2, 64 channels)
  ↓
BatchNorm1d / RobustBN1d
  ↓
ReLU + MaxPool1d (3x1, stride=2)
  ↓
Layer1: 2 × BasicBlock (64 channels)
  ↓
Layer2: 2 × BasicBlock (128 channels, stride=2)
  ↓
Layer3: 2 × BasicBlock (256 channels, stride=2)
  ↓
Layer4: 2 × BasicBlock (512 channels, stride=2)
  ↓
AdaptiveAvgPool1d(1)
  ↓
Fully Connected (512 → num_classes)
  ↓
输出: (Batch, num_classes)
```

**参数量**: ~8.7M

---

## 🚀 快速开始

### 1. 创建模型

```python
from my_project.models import resnet18_1d

# 基本用法：10 个故障类别
model = resnet18_1d(num_classes=10, input_channels=1)

# 多传感器输入（例如3个加速度计）
model = resnet18_1d(num_classes=10, input_channels=3)

# 不同的卷积核大小
model = resnet18_1d(num_classes=10, kernel_size=11)  # 更大的感受野
```

### 2. 训练模型（源域）

```python
import torch
import torch.nn as nn
import torch.optim as optim

# 初始化
model = resnet18_1d(num_classes=10, input_channels=1)
model.train()

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)

# 训练循环
for epoch in range(num_epochs):
    for vibration_signals, labels in train_loader:
        # vibration_signals: (Batch, 1, 2048)
        
        optimizer.zero_grad()
        outputs = model(vibration_signals)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
    
    print(f"Epoch {epoch+1}: Loss = {loss.item():.4f}")

# 保存模型
torch.save(model.state_dict(), "resnet18_1d_source.pth")
```

### 3. 测试时适应（⭐关键步骤）

```python
from my_project.models import resnet18_1d

# 加载预训练模型
model = resnet18_1d(num_classes=10, input_channels=1)
model.load_state_dict(torch.load("resnet18_1d_source.pth"))
model.eval()

# 【关键】替换 BatchNorm 为 RobustBN
model.replace_bn_with_robust_bn(momentum=0.1)

# 现在模型准备好进行测试时适应
model.train()  # 开启适应模式

# 只更新 BN 参数
bn_params = []
for name, param in model.named_parameters():
    if 'bn' in name or 'downsample.1' in name:  # BN layers
        param.requires_grad = True
        bn_params.append(param)
    else:
        param.requires_grad = False

optimizer = optim.SGD(bn_params, lr=1e-3)

# 测试时适应循环
from my_project.components import SoftLikelihoodRatio
loss_fn = SoftLikelihoodRatio()

for test_signals, _ in test_loader:
    outputs = model(test_signals)
    loss = loss_fn(outputs).mean()
    
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
```

---

## 📊 输入/输出规格

| 参数 | 说明 | 示例 |
|------|------|------|
| **输入形状** | `(Batch, Channels, Length)` | `(32, 1, 2048)` |
| Batch | 批量大小 | 8, 16, 32, ... |
| Channels | 传感器数量 | 1 (单传感器), 3 (三轴) |
| Length | 序列长度 | 256, 512, 1024, 2048, 4096, ... |
| **输出形状** | `(Batch, num_classes)` | `(32, 10)` |

---

## 🎛️ 超参数配置

### 模型配置

```python
# ResNet-18 (推荐用于轻量级应用)
model = resnet18_1d(
    num_classes=10,      # 故障类别数
    input_channels=1,    # 输入通道数
    kernel_size=7,       # 卷积核大小
)

# ResNet-34 (更深的网络)
model = resnet34_1d(num_classes=10)

# ResNet-50 (使用 Bottleneck blocks)
from my_project.models.backbone import resnet50_1d
model = resnet50_1d(num_classes=10)
```

### RobustBN Momentum

| Momentum | 适应速度 | 适用场景 |
|----------|---------|---------|
| 0.01-0.05 | 非常慢 | 高噪声环境 |
| **0.1** | **标准** | **推荐默认值** |
| 0.3-0.5 | 快速 | 分布漂移严重 |

---

## 🔬 模型变体对比

| 模型 | 层数 | 参数量 | 计算量 (GFLOPs) | 推荐场景 |
|------|------|--------|----------------|---------|
| ResNet-18-1D | 18 | 8.7M | ~1.2 | 实时监测、边缘设备 |
| ResNet-34-1D | 34 | 16.6M | ~2.4 | 精度优先、离线分析 |
| ResNet-50-1D | 50 | ~23M | ~3.8 | 复杂故障模式 |

---

## 💡 使用建议

### 1. 序列长度选择

```python
# 采样率 × 时间窗口
sampling_rate = 12800 Hz  # 高速采样
window_size = 0.16 s
sequence_length = int(sampling_rate * window_size)  # 2048

model = resnet18_1d(num_classes=10, input_channels=1)
```

### 2. 数据预处理

```python
import numpy as np

def preprocess_vibration(signal):
    """振动信号预处理"""
    # 1. 归一化
    signal = (signal - signal.mean()) / (signal.std() + 1e-8)
    
    # 2. 转换为 PyTorch 张量
    signal = torch.tensor(signal, dtype=torch.float32)
    
    # 3. 添加 channel 维度
    signal = signal.unsqueeze(0)  # (Length,) -> (1, Length)
    
    return signal

# 使用
signal = np.random.randn(2048)
processed = preprocess_vibration(signal)  # Shape: (1, 2048)
```

### 3. 批量推理

```python
model.eval()  # 评估模式

with torch.no_grad():
    batch_signals = torch.randn(32, 1, 2048)  # Batch of 32
    predictions = model(batch_signals)        # Shape: (32, 10)
    
    # 获取预测类别
    predicted_classes = predictions.argmax(dim=1)
    print(f"Predicted faults: {predicted_classes}")
```

---

## ⚠️ 重要注意事项

### 1. RobustBN 替换时机

```python
# ✓ 正确：在训练完成后替换
model.eval()
model.replace_bn_with_robust_bn(momentum=0.1)

# ✗ 错误：在训练前替换（会失去源域统计量）
model.replace_bn_with_robust_bn(momentum=0.1)
model.train()  # 然后再训练
```

### 2. 序列长度限制

模型可以处理任意长度的序列，但需要确保：
- 最小长度: ~256（避免过度下采样）
- 最大长度: 受内存限制
- 推荐范围: 1024-4096

### 3. 内存优化

```python
# 对于长序列或大 batch，使用混合精度
from torch.cuda.amp import autocast, GradScaler

scaler = GradScaler()

with autocast():
    outputs = model(inputs)
    loss = criterion(outputs, labels)

scaler.scale(loss).backward()
scaler.step(optimizer)
scaler.update()
```

---

## 📁 文件结构

```
my_project/models/
├── __init__.py           # 模块导出
├── backbone.py           # ⭐ ResNet1D 实现
├── README.md             # 本文档
└── test_backbone.py      # 测试脚本（位于上级目录）
```

---

## 🧪 测试

```bash
# 运行完整测试套件
python -m my_project.test_backbone

# 预期输出：
# ✓ PASSED: Model Creation
# ✓ PASSED: Forward Pass
# ✓ PASSED: RobustBN Replacement
# ✓ PASSED: Gradient Flow
# ✓ PASSED: Multi-Channel Input
# ✓ PASSED: Sequence Length Flexibility
# 🎉 All tests passed!
```

---

## 📚 参考资料

1. **ResNet 原论文**: He et al., "Deep Residual Learning for Image Recognition", CVPR 2016
2. **RobustBN**: Yuan et al., "Robust Test-Time Adaptation in Dynamic Scenarios", CVPR 2023
3. **1D CNN for 振动信号**: Zhang et al., "Deep Learning Algorithms for Bearing Fault Diagnosis", MIE 2016

---

## 🔗 相关组件

- [RobustBN1d](../components/robust_bn.py) - 鲁棒批归一化层
- [SoftLikelihoodRatio](../components/loss.py) - 测试时损失函数
- [Memory Bank](../components/memory.py) - 样本记忆库

---

## 💬 常见问题

### Q: 为什么要用 RobustBN 而不是标准 BN？
A: 标准 BN 在小 batch 或分布漂移时不稳定。RobustBN 使用 EMA 混合源域和当前统计量，更鲁棒。

### Q: 可以用于多传感器融合吗？
A: 可以！设置 `input_channels` 为传感器数量（例如 3 个加速度计 = 3 channels）。

### Q: 序列长度必须是 2048 吗？
A: 不需要。模型支持任意长度（建议 256-8192），会通过 AdaptiveAvgPool1d 自动适配。

### Q: 如何在 GPU 上运行？
```python
model = model.cuda()
inputs = inputs.cuda()
outputs = model(inputs)
```
