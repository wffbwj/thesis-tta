# 双视图增强模块使用指南

## 📖 概述

`DualViewAugmentation` 实现了架构设计中的"第三步：魔鬼训练 —— 时频双视图增强"。

**核心思想**：通过生成两个"找茬版"视图，强迫模型即使在恶劣情况下也能产生一致的预测。

---

## 🎯 功能特性

### 视图 A：时域加噪
- 在原始波形上添加高斯噪声
- 模拟工业环境中的传感器干扰
- 可配置噪声强度（`noise_std`）

### 视图 B：频域掩码
- 将信号转换到频域（FFT）
- 随机掩码掉 10%~20% 的频率系数
- 转回时域（IFFT）
- 模拟传感器失真或关键特征丢失

---

## 🚀 快速开始

### 基本使用

```python
from my_project.components import DualViewAugmentation
import torch

# 创建增强器
aug = DualViewAugmentation(
    noise_std=0.1,      # 时域噪声标准差
    mask_ratio=0.15,    # 频域掩码比例（15%）
)

# 输入信号 (Batch, 1, Length)
x = torch.randn(32, 1, 2048)

# 生成双视图
view_a, view_b = aug(x)

# view_a: 时域加噪结果
# view_b: 频域掩码结果
```

### 在适配器中使用

```python
from my_project.adapter import MA_RTA_Adapter
from my_project.components import DualViewAugmentation

# 创建适配器（内部已集成增强）
adapter = MA_RTA_Adapter(model, optimizer, num_classes=10)

# 适配器会自动应用双视图增强
for x, _ in test_loader:
    outputs = adapter.adapt_and_predict(x)
```

---

## ⚙️ 参数配置

### DualViewAugmentation

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `noise_std` | 0.1 | 高斯噪声标准差 |
| `mask_ratio` | 0.15 | 固定掩码比例（15%） |
| `mask_ratio_min` | 0.10 | 随机掩码最小比例 |
| `mask_ratio_max` | 0.20 | 随机掩码最大比例 |
| `random_mask_ratio` | True | 是否随机化掩码比例 |

### 推荐配置

```python
# 标准配置（推荐）
aug = DualViewAugmentation(
    noise_std=0.1,
    mask_ratio_min=0.10,
    mask_ratio_max=0.20,
    random_mask_ratio=True,
)

# 高噪声环境
aug = DualViewAugmentation(
    noise_std=0.2,  # 更强的噪声
    mask_ratio=0.15,
)

# 保守增强（轻微扰动）
aug = DualViewAugmentation(
    noise_std=0.05,  # 更弱的噪声
    mask_ratio_min=0.05,
    mask_ratio_max=0.10,
)
```

---

## 📊 技术细节

### 时域加噪

```python
# 数学公式
noise ~ N(0, noise_std^2)
x_noisy = x + noise
```

**特点**：
- 保持信号的整体结构
- 增加局部扰动
- 模拟传感器噪声

### 频域掩码

```python
# 步骤 1: 时域 -> 频域
x_freq = FFT(x)  # 实数 FFT (rfft)

# 步骤 2: 随机掩码
mask = random_mask(ratio=10~20%)
x_freq_masked = x_freq * mask

# 步骤 3: 频域 -> 时域
x_masked = IFFT(x_freq_masked)  # 逆实数 FFT (irfft)
```

**特点**：
- 保留大部分频率信息
- 随机丢失部分频率特征
- 模拟频率选择性失真

---

## 💡 使用示例

### 示例 1：基本增强

```python
import torch
from my_project.components import DualViewAugmentation

# 创建增强器
aug = DualViewAugmentation(noise_std=0.1, mask_ratio=0.15)

# 模拟振动信号
vibration_signal = torch.randn(16, 1, 2048)  # 16个样本，2048点

# 生成双视图
view_a, view_b = aug(vibration_signal)

print(f"原始信号形状: {vibration_signal.shape}")
print(f"视图 A 形状: {view_a.shape}")
print(f"视图 B 形状: {view_b.shape}")

# 计算差异
diff_a = (view_a - vibration_signal).abs().mean()
diff_b = (view_b - vibration_signal).abs().mean()
print(f"视图 A 平均差异: {diff_a:.4f}")
print(f"视图 B 平均差异: {diff_b:.4f}")
```

### 示例 2：在训练循环中使用

```python
from my_project.components import DualViewAugmentation
from my_project.components import SymmetricCrossEntropy

aug = DualViewAugmentation(noise_std=0.1)
consistency_loss = SymmetricCrossEntropy(alpha=0.5)

model.train()
for x, _ in train_loader:
    # 生成双视图
    view_a, view_b = aug(x)
    
    # 前向传播
    logits_a = model(view_a)
    logits_b = model(view_b)
    
    # 计算一致性损失
    loss = consistency_loss(logits_a, logits_b).mean()
    
    # 反向传播
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
```

### 示例 3：单独使用增强类

```python
from my_project.components import (
    TimeDomainAugmentation,
    FrequencyDomainAugmentation,
)

# 仅时域增强
time_aug = TimeDomainAugmentation(noise_std=0.1)
x_noisy = time_aug(x)

# 仅频域增强
freq_aug = FrequencyDomainAugmentation(mask_ratio=0.15)
x_masked = freq_aug(x)
```

---

## 🔬 测试验证

```bash
# 运行测试
python -m my_project.test_augmentation

# 预期输出
# ✓ 通过: 双视图增强基本功能
# ✓ 通过: 时域加噪功能
# ✓ 通过: 频域掩码功能
# ✓ 通过: 随机掩码比例
# ✓ 通过: 不同序列长度
# ✓ 通过: 单独的增强类
# 🎉 所有测试通过！
```

---

## ⚠️ 注意事项

### 1. 输入形状要求

```python
# ✓ 正确：1D 信号
x = torch.randn(32, 1, 2048)  # (Batch, Channels, Length)

# ✗ 错误：2D 图像
x = torch.randn(32, 3, 224, 224)  # 不支持
```

### 2. 频域掩码的对称性

由于使用实数 FFT (`rfft`)，只处理正频率部分。负频率部分会自动通过共轭对称性恢复，这是正确的行为。

### 3. 掩码比例

- 10%~20% 是推荐范围
- 过高的掩码比例（>30%）可能导致信号严重失真
- 过低的掩码比例（<5%）可能效果不明显

### 4. 设备兼容性

```python
# 自动处理设备
x = x.cuda()  # GPU
view_a, view_b = aug(x)  # 自动在 GPU 上计算
```

---

## 📈 性能影响

| 操作 | 计算开销 | 内存开销 |
|------|---------|---------|
| 时域加噪 | 极低 | 无额外开销 |
| 频域掩码 | 中等（FFT/IFFT） | 临时频域张量 |

**建议**：
- 对于实时应用，可以只使用时域加噪
- 对于离线训练，双视图增强效果更好

---

## 🔗 相关组件

- [MA-RTA Adapter](../adapter.py) - 已集成双视图增强
- [SymmetricCrossEntropy](./loss.py) - 一致性损失
- [架构设计](../architecture_design.md) - 完整设计文档

---

## 📚 参考文献

架构设计文档中的"第三步：魔鬼训练 —— 时频双视图增强"部分。
