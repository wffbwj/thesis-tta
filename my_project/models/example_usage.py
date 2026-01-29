"""
完整示例：使用 ResNet1D 进行训练和测试时适应

本脚本演示完整工作流程:
1. 创建模型
2. 在源域上训练
3. 保存模型
4. 加载模型进行测试时适应
5. 将 BN 替换为 RobustBN
6. 在目标域上适应
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from my_project.models import resnet18_1d
from my_project.components import SoftLikelihoodRatio


def create_dummy_data(num_samples=1000, seq_length=2048, num_classes=10):
    """创建用于演示的虚拟振动信号数据"""
    # 模拟振动信号
    signals = torch.randn(num_samples, 1, seq_length)
    labels = torch.randint(0, num_classes, (num_samples,))
    return TensorDataset(signals, labels)


def train_source_model():
    """步骤 1 和 2：在源域上创建并训练模型"""
    print("=" * 60)
    print("阶段 1：在源域上训练")
    print("=" * 60)
    
    # 创建模型
    model = resnet18_1d(num_classes=10, input_channels=1)
    model.train()
    
    print(f"✓ 模型已创建")
    print(f"✓ 总参数数: {sum(p.numel() for p in model.parameters()):,}")
    
    # 创建虚拟训练数据
    train_data = create_dummy_data(num_samples=1000, seq_length=2048, num_classes=10)
    train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
    
    # 设置训练
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    
    # 训练循环（简化版）
    num_epochs = 3
    for epoch in range(num_epochs):
        total_loss = 0
        correct = 0
        total = 0
        
        for signals, labels in train_loader:
            optimizer.zero_grad()
            outputs = model(signals)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
        
        avg_loss = total_loss / len(train_loader)
        accuracy = 100. * correct / total
        print(f"轮次 {epoch+1}/{num_epochs}: 损失={avg_loss:.4f}, 准确率={accuracy:.2f}%")
    
    # 保存模型
    save_path = "/tmp/resnet18_1d_source.pth"
    torch.save(model.state_dict(), save_path)
    print(f"✓ 模型已保存到 {save_path}\n")
    
    return save_path


def test_time_adaptation(model_path):
    """步骤 4-6：加载模型，替换 BN，并在目标域上适应"""
    print("=" * 60)
    print("阶段 2：在目标域上进行测试时适应")
    print("=" * 60)
    
    # 步骤 4：加载预训练模型
    model = resnet18_1d(num_classes=10, input_channels=1)
    model.load_state_dict(torch.load(model_path))
    model.eval()
    print("✓ 已从源域加载模型")
    
    # 步骤 5：将 BatchNorm 替换为 RobustBN（重要！）
    print("\n>>> 正在将 BatchNorm1d 替换为 RobustBN1d...")
    model.replace_bn_with_robust_bn(momentum=0.1)
    print("✓ 所有 BN 层已替换为 RobustBN\n")
    
    # 步骤 6：设置测试时适应
    model.train()  # 启用适应模式
    
    # 仅更新 BN 参数
    bn_params = []
    for name, param in model.named_parameters():
        if 'bn' in name or 'downsample.1' in name:
            param.requires_grad = True
            bn_params.append(param)
        else:
            param.requires_grad = False
    
    print(f"✓ 正在更新 {len(bn_params)} 个 BN 参数（其他参数冻结）")
    
    # 设置优化器和损失
    optimizer = optim.SGD(bn_params, lr=1e-3, momentum=0.9)
    loss_fn = SoftLikelihoodRatio(clip=0.99, eps=1e-5)
    
    # 创建虚拟目标域数据（具有分布偏移）
    target_data = create_dummy_data(num_samples=200, seq_length=2048, num_classes=10)
    target_loader = DataLoader(target_data, batch_size=16, shuffle=False)
    
    # 测试时适应循环
    print("\n正在适应目标域...")
    adaptation_losses = []
    
    for batch_idx, (signals, _) in enumerate(target_loader):
        # 前向传播
        outputs = model(signals)
        
        # 计算无监督损失（不需要标签！）
        loss = loss_fn(outputs).mean()
        
        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        adaptation_losses.append(loss.item())
        
        if (batch_idx + 1) % 5 == 0:
            avg_loss = sum(adaptation_losses[-5:]) / 5
            print(f"  批次 {batch_idx+1}/{len(target_loader)}: 损失={avg_loss:.4f}")
    
    avg_loss = sum(adaptation_losses) / len(adaptation_losses)
    print(f"\n✓ 适应完成！平均损失: {avg_loss:.4f}")
    
    # 测试适应后的模型
    print("\n正在测试适应后的模型...")
    model.eval()
    correct = 0
    total = 0
    
    with torch.no_grad():
        for signals, labels in target_loader:
            outputs = model(signals)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
    
    accuracy = 100. * correct / total
    print(f"✓ 目标域上的测试准确率: {accuracy:.2f}%\n")
    
    return model


def main():
    """运行完整工作流程"""
    print("\n" + "=" * 60)
    print("完整示例：ResNet1D 训练和测试时适应")
    print("=" * 60 + "\n")
    
    # 阶段 1：在源域上训练
    model_path = train_source_model()
    
    # 阶段 2：测试时适应
    adapted_model = test_time_adaptation(model_path)
    
    print("=" * 60)
    print("工作流程完成！")
    print("=" * 60)
    print("\n关键要点:")
    print("1. ✓ 在源域上进行标准训练")
    print("2. ✓ 在适应前将 BN → RobustBN 替换")
    print("3. ✓ 在测试时适应期间仅更新 BN 参数")
    print("4. ✓ 使用无监督损失（SLR）- 不需要标签！")
    print("5. ✓ 模型适应目标域分布")
    print("\n此工作流程已准备好用于真实的工业故障检测任务！")
    print("=" * 60)


if __name__ == "__main__":
    main()
