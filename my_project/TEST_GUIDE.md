# 组件测试指南

## 🧪 测试脚本说明

`test_components.py` 是一个全面的测试脚本，用于验证 MA-RTA 项目的所有核心组件。

---

## 📋 测试内容

### 1. Memory Bank 测试
- ✅ 初始化 CSTU (容量=10, 类别=4)
- ✅ 创建虚拟特征 (batch=4, feature_dim=128)
- ✅ 添加样本到记忆库
- ✅ 验证 `get_memory()` 返回正确形状
- ✅ 验证 `get_memory_as_batch()` 批量获取
- ✅ 检查类别分布和占用率

### 2. Robust Batch Normalization 测试
- ✅ 测试 RobustBN1d (2D 输入: batch_size × features)
- ✅ 测试 RobustBN2d (4D 输入: batch_size × channels × height × width)
- ✅ 验证输出形状与输入一致
- ✅ 验证统计量更新机制

### 3. Loss Functions 测试
- ✅ 初始化 SoftLikelihoodRatio
- ✅ 创建虚拟 logits (16 × 10)
- ✅ 计算损失并验证形状
- ✅ 验证梯度计算
- ✅ 测试数值稳定性（无 NaN/Inf）
- ✅ 对比测试 Entropy 和 SymmetricCrossEntropy

### 4. 集成测试
- ✅ 模拟完整的测试时适应场景
- ✅ 组合使用 Memory Bank + RobustBN + SLR Loss
- ✅ 验证组件协同工作

---

## 🚀 运行测试

### 方法 1: 作为模块运行（推荐）
```bash
cd /home/gaoyiwen/workspace/thesis_tta
python -m my_project.test_components
```

### 方法 2: 直接运行
```bash
cd /home/gaoyiwen/workspace/thesis_tta
python my_project/test_components.py
```

---

## 📊 预期输出

```
============================================================
MA-RTA Components Test Suite
============================================================

============================================================
Testing Memory Bank (CSTU)
============================================================
✓ Initialized CSTU: capacity=10, num_class=4
✓ Created dummy data: features shape=torch.Size([4, 128]), labels=[...]
...
✓ Memory Bank test passed!

============================================================
Testing Robust Batch Normalization
============================================================
...
✓ Robust BN test passed!

============================================================
Testing Loss Functions
============================================================
...
✓ Loss Functions test passed!

============================================================
Testing Component Integration
============================================================
...
✓ Integration test passed!

============================================================
Test Summary
============================================================
✓ PASSED: Memory Bank
✓ PASSED: Robust BN
✓ PASSED: Loss Functions
✓ PASSED: Integration
============================================================
🎉 All tests passed!
============================================================
```

---

## 🔍 测试细节

### Memory Bank 测试细节
```python
# 创建的数据
features: torch.Tensor, shape=(4, 128)  # 4个样本，每个128维特征
labels: torch.Tensor, shape=(4,)        # 4个类别标签
uncertainties: torch.Tensor, shape=(4,) # 4个不确定性分数

# 验证点
- len(memory) <= capacity
- sum(per_class_dist()) == len(memory)
- batch shape: (num_stored, feature_dim)
```

### RobustBN 测试细节
```python
# RobustBN1d
input_2d: (16, 128)      # batch_size=16, features=128
output_2d: (16, 128)     # 形状保持不变

# RobustBN2d  
input_4d: (8, 64, 32, 32)   # batch=8, channels=64, H=32, W=32
output_4d: (8, 64, 32, 32)  # 形状保持不变
```

### SLR Loss 测试细节
```python
# 输入
logits: (16, 10)         # batch_size=16, num_classes=10

# 输出
loss: (16,)              # per-sample loss

# 梯度
loss.mean().backward()   # ✓ 可以反向传播
logits.grad: (16, 10)    # ✓ 梯度形状正确
```

---

## ⚠️ 常见问题

### Q1: ImportError: No module named 'my_project'
**解决方案**: 确保在项目根目录运行，或添加到 PYTHONPATH：
```bash
export PYTHONPATH=/home/gaoyiwen/workspace/thesis_tta:$PYTHONPATH
```

### Q2: 测试失败 - 形状不匹配
**检查**: 
- 确保 PyTorch 版本兼容 (推荐 ≥1.8)
- 检查输入数据的维度顺序

### Q3: RobustBN 需要预热数据
**说明**: RobustBN 需要从已有的 BatchNorm 层初始化，因此测试中会先创建标准 BN 并用数据预热。

---

## 🎯 自定义测试

您可以修改测试参数来适应您的需求：

```python
# 修改 Memory Bank 容量
memory = CSTU(capacity=64, num_class=10)  # 更大的容量

# 修改特征维度
features = torch.randn(batch_size, 512)   # 更高维特征

# 修改 RobustBN momentum
robust_bn = RobustBN2d(bn, momentum=0.05)  # 更慢的适应

# 修改 SLR clip 参数
slr = SoftLikelihoodRatio(clip=0.95)      # 更保守的截断
```

---

## 📈 性能基准

在标准硬件（CPU）上的预期运行时间：
- Memory Bank 测试: ~0.5秒
- Robust BN 测试: ~0.3秒
- Loss Functions 测试: ~0.2秒
- Integration 测试: ~0.5秒
- **总计**: ~1.5秒

---

## ✅ 验证清单

运行测试后，确认以下内容：
- [ ] 所有 4 个测试套件显示 "PASSED"
- [ ] 没有警告或错误信息
- [ ] 最终输出 "🎉 All tests passed!"
- [ ] 返回代码为 0

---

## 📝 添加新测试

要添加新的测试函数：

1. 在 `test_components.py` 中创建新函数：
```python
def test_new_component():
    """Test description."""
    print("Testing New Component")
    # Your test code here
    return True
```

2. 在 `main()` 函数的 `tests` 列表中注册：
```python
tests = [
    ("Memory Bank", test_memory_bank),
    ("Robust BN", test_robust_bn),
    ("Loss Functions", test_loss_functions),
    ("Integration", test_integration),
    ("New Component", test_new_component),  # 添加这行
]
```

---

## 🔗 相关文档

- [组件使用文档](./components/README.md)
- [架构设计](./architecture_design.md)
- [Memory Bank API](./components/memory.py)
- [Robust BN API](./components/robust_bn.py)
- [Loss Functions API](./components/loss.py)
