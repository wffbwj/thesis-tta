# MA-RTA Adapter 使用指南

## 📖 概述

`MA_RTA_Adapter` 是 MA-RTA 框架的核心类，整合了所有测试时适应技术，提供完整的适应流程。

### 集成的技术

| 技术 | 来源 | 作用 |
|------|------|------|
| Teacher-Student 架构 | CoTTA | 稳定的伪标签生成 |
| 熵筛选 (Entropy Filter) | EATA | 过滤不可靠样本 |
| 记忆库 (Memory Bank) | RoTTA | 类别平衡回放 |
| 鲁棒批归一化 (RobustBN) | RoTTA | 稳定的统计量更新 |
| SLR Loss | ROID | 抗噪声伪标签损失 |
| 时间感知重加权 | RoTTA | 优先适应新样本 |

---

## 🔄 适应流程

```
输入数据流 x
      ↓
┌─────────────────────┐
│  1. Teacher 推理    │  → 获取伪标签和熵
└─────────────────────┘
      ↓
┌─────────────────────┐
│  2. 熵筛选          │  → 过滤高熵（不可靠）样本
└─────────────────────┘
      ↓
┌─────────────────────┐
│  3. 记忆库更新      │  → 存储可靠样本
└─────────────────────┘
      ↓
┌─────────────────────┐
│  4. Batch 重组      │  → 混合当前样本 + 记忆样本
└─────────────────────┘
      ↓
┌─────────────────────┐
│  5. 数据增强        │  → 添加高斯噪声（时域视图）
└─────────────────────┘
      ↓
┌─────────────────────┐
│  6. Student 前向    │  → 获取学生模型预测
└─────────────────────┘
      ↓
┌─────────────────────┐
│  7. 损失计算        │  → SLR + 一致性损失
└─────────────────────┘
      ↓
┌─────────────────────┐
│  8. 优化器更新      │  → 更新 Student 参数
└─────────────────────┘
      ↓
┌─────────────────────┐
│  9. Teacher EMA     │  → 滑动平均更新 Teacher
└─────────────────────┘
      ↓
返回: Teacher 的预测（更稳定）
```

---

## 🚀 快速开始

### 1. 基本使用

```python
import torch
from my_project.models import resnet18_1d
from my_project.adapter import MA_RTA_Adapter

# 1. 加载预训练模型
model = resnet18_1d(num_classes=10, input_channels=1)
model.load_state_dict(torch.load("pretrained_model.pth"))
model.eval()

# 2. 替换 BN 为 RobustBN（关键步骤！）
model.replace_bn_with_robust_bn(momentum=0.1)

# 3. 创建优化器（只更新 BN 参数）
bn_params = [p for n, p in model.named_parameters() if 'bn' in n]
optimizer = torch.optim.SGD(bn_params, lr=1e-3, momentum=0.9)

# 4. 创建适配器
adapter = MA_RTA_Adapter(
    model=model,
    optimizer=optimizer,
    num_classes=10,
)

# 5. 测试时适应
for x, _ in test_loader:
    outputs = adapter.adapt_and_predict(x)
    predictions = outputs.argmax(dim=1)
```

### 2. 带统计信息的适应

```python
# 获取详细统计
outputs, stats = adapter.adapt_and_predict(x, return_stats=True)

print(f"Step: {stats['step']}")
print(f"Reliable: {stats['num_reliable']}/{stats['batch_size']}")
print(f"Memory: {stats['memory_size']}")
print(f"Loss: {stats['total_loss']:.4f}")
print(f"Avg Entropy: {stats['avg_entropy']:.4f}")
```

### 3. 仅推理（不适应）

```python
# 使用 Teacher 模型进行稳定预测
outputs = adapter.predict(x)
```

---

## ⚙️ 配置参数

### 初始化参数

```python
adapter = MA_RTA_Adapter(
    model=model,                    # Student 模型
    optimizer=optimizer,            # 优化器
    memory_bank=None,              # 记忆库（可选，自动创建）
    loss_fn=None,                  # 损失函数（默认 SLR）
    
    # 核心超参数
    teacher_momentum=0.999,        # Teacher EMA 动量
    entropy_threshold=None,        # 熵阈值（默认 ln(C)/2）
    noise_std=0.1,                 # 增强噪声标准差
    consistency_weight=0.5,        # 一致性损失权重
    
    # 容量设置
    num_classes=10,                # 类别数
    memory_capacity=64,            # 记忆库容量
    
    # 功能开关
    use_memory=True,               # 是否使用记忆库
    use_entropy_filter=True,       # 是否熵筛选
    use_augmentation=True,         # 是否数据增强
    use_consistency=True,          # 是否一致性损失
    use_time_reweighting=True,     # 是否时间重加权
)
```

### 超参数调优指南

| 参数 | 默认值 | 调优建议 |
|------|--------|---------|
| `teacher_momentum` | 0.999 | 0.99-0.9999，越大越稳定 |
| `entropy_threshold` | ln(C)/2 | 训练好的模型用更低的值 |
| `noise_std` | 0.1 | 0.05-0.2，根据噪声水平调整 |
| `consistency_weight` | 0.5 | 0.3-0.7 |
| `memory_capacity` | 64 | 32-256，根据类别数调整 |

---

## 📊 方法详解

### `adapt_and_predict(x, return_stats=False)`

主要适应方法，执行完整的适应流程。

**参数**:
- `x`: 输入张量 `(Batch, Channels, Length)`
- `return_stats`: 是否返回统计信息

**返回**:
- `outputs`: Teacher 模型的 logits（更稳定）
- `stats` (可选): 统计字典

**统计字典包含**:
```python
stats = {
    'step': 1,              # 当前步数
    'batch_size': 16,       # 批量大小
    'num_reliable': 12,     # 可靠样本数
    'num_filtered': 4,      # 被过滤样本数
    'memory_size': 32,      # 记忆库大小
    'loss_slr': 0.85,       # SLR 损失
    'loss_consistency': 0.42,  # 一致性损失
    'total_loss': 1.06,     # 总损失
    'avg_entropy': 1.23,    # 平均熵
}
```

### `predict(x)`

仅推理，不进行适应。使用 Teacher 模型。

### `reset()`

重置适配器状态（清空记忆库、计数器）。

### `get_statistics()`

获取当前适应统计信息。

---

## 🔧 高级用法

### 1. 自定义记忆库

```python
from my_project.components import CSTU

# 创建自定义记忆库
memory = CSTU(
    capacity=128,
    num_class=10,
    lambda_t=1.5,  # 时间权重
    lambda_u=0.8,  # 不确定性权重
)

adapter = MA_RTA_Adapter(
    model=model,
    optimizer=optimizer,
    memory_bank=memory,
)
```

### 2. 自定义损失函数

```python
from my_project.components import SoftLikelihoodRatio

# 自定义 SLR 损失
loss_fn = SoftLikelihoodRatio(clip=0.95, eps=1e-6)

adapter = MA_RTA_Adapter(
    model=model,
    optimizer=optimizer,
    loss_fn=loss_fn,
)
```

### 3. 禁用特定功能

```python
# 仅使用熵最小化（类似 Tent）
adapter = MA_RTA_Adapter(
    model=model,
    optimizer=optimizer,
    use_memory=False,           # 禁用记忆库
    use_entropy_filter=False,   # 禁用熵筛选
    use_augmentation=False,     # 禁用增强
    use_consistency=False,      # 禁用一致性
    use_time_reweighting=False, # 禁用时间重加权
)
```

### 4. GPU 加速

```python
# 移动模型到 GPU
model = model.cuda()
adapter = MA_RTA_Adapter(model, optimizer, num_classes=10)

# 适应时自动处理设备
for x, _ in test_loader:
    x = x.cuda()
    outputs = adapter.adapt_and_predict(x)
```

---

## 💡 最佳实践

### 1. 熵阈值选择

```python
import math

num_classes = 10
max_entropy = math.log(num_classes)  # 最大熵（均匀分布）

# 推荐阈值
entropy_threshold = max_entropy * 0.3  # 保守：只接受高置信度
entropy_threshold = max_entropy * 0.5  # 标准：适中
entropy_threshold = max_entropy * 0.7  # 宽松：接受更多样本
```

### 2. 学习率设置

```python
# 较小的学习率用于稳定适应
optimizer = torch.optim.SGD(bn_params, lr=1e-3)  # 推荐

# 如果适应效果不好，可以尝试
optimizer = torch.optim.SGD(bn_params, lr=1e-4)  # 更保守
optimizer = torch.optim.SGD(bn_params, lr=5e-3)  # 更激进
```

### 3. 记忆库容量

```python
# 根据类别数选择容量
num_classes = 10
memory_capacity = num_classes * 8  # 每类约 8 个样本

# 或根据测试集大小
test_size = 1000
memory_capacity = int(test_size * 0.05)  # 5% 的测试集大小
```

---

## ⚠️ 注意事项

### 1. 模型准备

```python
# ✓ 正确顺序
model.load_state_dict(...)        # 1. 加载预训练权重
model.eval()                      # 2. 设为 eval 模式
model.replace_bn_with_robust_bn() # 3. 替换 BN

# ✗ 错误顺序
model.replace_bn_with_robust_bn() # 先替换会丢失源域统计量！
model.load_state_dict(...)
```

### 2. 熵阈值与训练状态

对于**随机初始化**的模型：
- 预测熵很高（接近 ln(num_classes)）
- 几乎所有样本会被过滤
- 需要设置较高的阈值

对于**训练好**的模型：
- 预测熵较低
- 默认阈值通常合适
- 可以使用更严格的阈值

### 3. 内存考虑

```python
# 长序列时减少记忆库容量
adapter = MA_RTA_Adapter(
    ...,
    memory_capacity=32,  # 较小的容量节省内存
)

# 或禁用记忆库
adapter = MA_RTA_Adapter(
    ...,
    use_memory=False,
)
```

---

## 📈 性能监控

```python
# 定期检查适应状态
for batch_idx, (x, _) in enumerate(test_loader):
    outputs, stats = adapter.adapt_and_predict(x, return_stats=True)
    
    if batch_idx % 10 == 0:
        full_stats = adapter.get_statistics()
        print(f"Batch {batch_idx}:")
        print(f"  Memory: {full_stats['memory_size']}/{full_stats['memory_capacity']}")
        print(f"  Filter rate: {full_stats['filter_rate']:.1%}")
        print(f"  Per-class: {full_stats['memory_per_class']}")
```

---

## 🧪 测试验证

```bash
# 运行适配器测试
python -m my_project.test_adapter

# 预期输出
# ✓ PASSED: Initialization
# ✓ PASSED: Single Step Adaptation
# ✓ PASSED: Teacher EMA Update
# ✓ PASSED: Memory Bank Integration
# ✓ PASSED: Entropy Filter
# ✓ PASSED: Augmentation
# ✓ PASSED: Full Adaptation Loop
# ✓ PASSED: Predict Without Adaptation
# 🎉 All tests passed!
```

---

## 🔗 相关文档

- [组件文档](./components/README.md)
- [模型文档](./models/README.md)
- [架构设计](./architecture_design.md)
- [测试指南](./TEST_GUIDE.md)

---

## 📚 参考文献

1. **RoTTA**: Yuan et al., "Robust Test-Time Adaptation in Dynamic Scenarios", CVPR 2023
2. **CoTTA**: Wang et al., "Continual Test-Time Domain Adaptation", CVPR 2022
3. **EATA**: Niu et al., "Efficient Test-Time Model Adaptation without Forgetting", ICML 2022
4. **ROID**: Döbler et al., "Universal Test-time Adaptation through Weight Ensembling...", ICCV 2023
