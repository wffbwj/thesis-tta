"""
癫痫数据集源域训练脚本

本脚本用于在癫痫数据集上进行源域模型训练。
使用 ResNet-18 1D 架构，输入长度为 178。
"""

import os
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

# 添加项目路径
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from my_project.datasets.epilepsy import EpilepsyDataset
from my_project.models.backbone import resnet18_1d


def train_epoch(model, train_loader, criterion, optimizer, device):
    """
    训练一个epoch
    
    参数:
        model: 模型
        train_loader: 训练数据加载器
        criterion: 损失函数
        optimizer: 优化器
        device: 设备
    
    返回:
        平均损失
    """
    model.train()
    running_loss = 0.0
    num_batches = 0
    
    for batch_idx, (samples, labels) in enumerate(train_loader):
        samples = samples.to(device)
        labels = labels.to(device)
        
        # 前向传播
        optimizer.zero_grad()
        outputs = model(samples)
        loss = criterion(outputs, labels)
        
        # 反向传播
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        num_batches += 1
    
    avg_loss = running_loss / num_batches if num_batches > 0 else 0.0
    return avg_loss


def validate(model, val_loader, criterion, device):
    """
    验证模型
    
    参数:
        model: 模型
        val_loader: 验证数据加载器
        criterion: 损失函数
        device: 设备
    
    返回:
        平均损失和准确率
    """
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    num_batches = 0
    
    with torch.no_grad():
        for samples, labels in val_loader:
            samples = samples.to(device)
            labels = labels.to(device)
            
            outputs = model(samples)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item()
            num_batches += 1
            
            # 计算准确率
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    avg_loss = running_loss / num_batches if num_batches > 0 else 0.0
    accuracy = 100.0 * correct / total if total > 0 else 0.0
    
    return avg_loss, accuracy


def main():
    """主训练函数"""
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 数据路径
    train_data_path = 'my_project/data/epilepsy/train.pt'
    val_data_path = 'my_project/data/epilepsy/val.pt'
    
    # 检查数据文件是否存在
    if not os.path.exists(train_data_path):
        raise FileNotFoundError(f"训练数据文件不存在: {train_data_path}")
    if not os.path.exists(val_data_path):
        raise FileNotFoundError(f"验证数据文件不存在: {val_data_path}")
    
    # 创建数据集
    print("正在加载数据集...")
    train_dataset = EpilepsyDataset(train_data_path)
    val_dataset = EpilepsyDataset(val_data_path)
    print(f"训练集大小: {len(train_dataset)}")
    print(f"验证集大小: {len(val_dataset)}")
    
    # 创建数据加载器
    batch_size = 16
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True,
        num_workers=0  # 设置为0避免多进程问题
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=batch_size, 
        shuffle=False,
        num_workers=0
    )
    
    # 创建模型
    # 注意：输入长度为178，ResNet1D的下采样过程：
    #   conv1(stride=2): 178 -> 89
    #   maxpool(stride=2): 89 -> 45
    #   layer2(stride=2): 45 -> 23
    #   layer3(stride=2): 23 -> 12
    #   layer4(stride=2): 12 -> 6
    #   最后使用AdaptiveAvgPool1d(1)，所以可以正常工作
    # 使用kernel_size=5以适配较短的输入（默认是7）
    print("正在初始化模型...")
    model = resnet18_1d(
        num_classes=2,  # 二分类
        input_channels=1,
        kernel_size=5  # 使用较小的kernel_size以适配较短的输入
    )
    model = model.to(device)
    
    # 打印模型信息
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"模型总参数数: {total_params:,}")
    print(f"可训练参数数: {trainable_params:,}")
    
    # 测试模型前向传播
    print("测试模型前向传播...")
    with torch.no_grad():
        test_sample = torch.randn(1, 1, 178).to(device)
        test_output = model(test_sample)
        print(f"测试输入形状: {test_sample.shape}")
        print(f"测试输出形状: {test_output.shape}")
        if test_output.shape[1] != 2:
            raise ValueError(f"模型输出类别数不正确，期望2，得到{test_output.shape[1]}")
    print("✓ 模型前向传播测试通过")
    
    # 损失函数和优化器
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    
    # 训练参数
    num_epochs = 50
    best_val_acc = 0.0
    
    # 创建保存目录
    save_dir = 'ckpt'
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, 'source_model_epi.pth')
    
    print(f"\n开始训练，共 {num_epochs} 个epoch...")
    print("=" * 60)
    
    # 训练循环
    for epoch in range(1, num_epochs + 1):
        # 训练
        train_loss = train_epoch(model, train_loader, criterion, optimizer, device)
        
        # 验证
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        
        # 打印日志
        print(f"Epoch [{epoch:3d}/{num_epochs}] | "
              f"训练损失: {train_loss:.4f} | "
              f"验证损失: {val_loss:.4f} | "
              f"验证准确率: {val_acc:.2f}%")
        
        # 保存最佳模型
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'val_loss': val_loss,
            }, save_path)
            print(f"  ✓ 保存最佳模型 (验证准确率: {val_acc:.2f}%)")
    
    print("=" * 60)
    print(f"训练完成！")
    print(f"最佳验证准确率: {best_val_acc:.2f}%")
    print(f"模型已保存到: {save_path}")


if __name__ == '__main__':
    main()
