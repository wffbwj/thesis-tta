"""
源域预训练模拟脚本

本脚本用于模拟在源域上预训练 ResNet1D 模型的过程。
生成模拟数据，训练模型，并保存检查点供后续测试时适应使用。
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from my_project.models import resnet18_1d


def create_simulated_data(num_samples=1000, seq_length=2048, num_classes=3, batch_size=32):
    """
    创建模拟的振动信号数据
    
    参数:
        num_samples: 总样本数
        seq_length: 序列长度
        num_classes: 类别数
        batch_size: 批次大小
    
    返回:
        DataLoader 对象
    """
    # 生成模拟信号数据 (Batch, Channel, Length)
    signals = torch.randn(num_samples, 1, seq_length)
    
    # 生成随机标签
    labels = torch.randint(0, num_classes, (num_samples,))
    
    # 创建数据集和数据加载器
    dataset = TensorDataset(signals, labels)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    return dataloader


def train_source_model():
    """在源域上训练模型"""
    print("=" * 70)
    print("源域预训练模拟")
    print("=" * 70)
    print()
    
    # 设置设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    print()
    
    # 超参数
    num_classes = 3
    input_channels = 1
    seq_length = 2048
    batch_size = 32
    num_epochs = 10
    learning_rate = 1e-3
    num_train_samples = 1000
    
    # 创建模型
    print("正在初始化 ResNet1D 模型...")
    model = resnet18_1d(
        num_classes=num_classes,
        input_channels=input_channels,
        kernel_size=7
    )
    model = model.to(device)
    model.train()
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"✓ 模型已创建")
    print(f"  - 总参数数: {total_params:,}")
    print(f"  - 可训练参数数: {trainable_params:,}")
    print(f"  - 输入形状: (Batch, {input_channels}, {seq_length})")
    print(f"  - 输出类别数: {num_classes}")
    print()
    
    # 创建模拟训练数据
    print("正在生成模拟训练数据...")
    train_loader = create_simulated_data(
        num_samples=num_train_samples,
        seq_length=seq_length,
        num_classes=num_classes,
        batch_size=batch_size
    )
    print(f"✓ 训练数据已生成")
    print(f"  - 总样本数: {num_train_samples}")
    print(f"  - 批次大小: {batch_size}")
    print(f"  - 批次数量: {len(train_loader)}")
    print()
    
    # 设置损失函数和优化器
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    print("=" * 70)
    print("开始训练")
    print("=" * 70)
    print()
    
    # 训练循环
    for epoch in range(1, num_epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for batch_idx, (signals, labels) in enumerate(train_loader, 1):
            signals = signals.to(device)
            labels = labels.to(device)
            
            # 前向传播
            optimizer.zero_grad()
            outputs = model(signals)
            loss = criterion(outputs, labels)
            
            # 反向传播
            loss.backward()
            optimizer.step()
            
            # 统计
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
        
        # 计算平均损失和准确率
        avg_loss = running_loss / len(train_loader)
        accuracy = 100. * correct / total
        
        # 打印训练日志
        print(f"轮次 [{epoch:2d}/{num_epochs}] | "
              f"损失: {avg_loss:.4f} | "
              f"准确率: {accuracy:.2f}% | "
              f"正确: {correct}/{total}")
    
    print()
    print("=" * 70)
    print("训练完成")
    print("=" * 70)
    print()
    
    # 保存模型
    os.makedirs("ckpt", exist_ok=True)
    save_path = "ckpt/source_model.pth"
    
    print(f"正在保存模型到: {save_path}")
    torch.save(model.state_dict(), save_path)
    print(f"✓ 模型已保存")
    print()
    
    # 最终评估
    model.eval()
    test_correct = 0
    test_total = 0
    
    with torch.no_grad():
        for signals, labels in train_loader:
            signals = signals.to(device)
            labels = labels.to(device)
            outputs = model(signals)
            _, predicted = outputs.max(1)
            test_total += labels.size(0)
            test_correct += predicted.eq(labels).sum().item()
    
    final_accuracy = 100. * test_correct / test_total
    print(f"最终评估准确率: {final_accuracy:.2f}% ({test_correct}/{test_total})")
    print()
    print("=" * 70)
    print("源域预训练完成！")
    print("=" * 70)
    
    return save_path


if __name__ == "__main__":
    train_source_model()
