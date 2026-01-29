#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
PU数据集源域预训练脚本

用于在PU数据集的源域（工况0: N15_M07_F10）上预训练ResNet1d模型。

参考: Zhu et al. 2024
"""

import os
import sys
from pathlib import Path
from typing import Tuple

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split

# tqdm 是可选的，如果没有安装则使用简单的迭代
try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False
    # 简单的 tqdm 替代
    def tqdm(iterable, desc=None, **kwargs):
        if desc:
            print(desc)
        return iterable

# 添加项目路径
sys.path.insert(0, str(Path(__file__).parent))

from my_project.datasets.pu_dtcc import PUDataset
from my_project.models.backbone import resnet18_1d


def calculate_accuracy(outputs: torch.Tensor, labels: torch.Tensor) -> float:
    """
    计算准确率
    
    参数:
        outputs: 模型输出，形状为 (batch_size, num_classes)
        labels: 真实标签，形状为 (batch_size,)
    
    返回:
        float: 准确率 (0-1)
    """
    _, predicted = torch.max(outputs.data, 1)
    correct = (predicted == labels).sum().item()
    total = labels.size(0)
    return correct / total


def train_epoch(
    model: nn.Module,
    train_loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
    epoch: int,
    total_epochs: int
) -> Tuple[float, float]:
    """
    训练一个epoch
    
    参数:
        model: 模型
        train_loader: 训练数据加载器
        criterion: 损失函数
        optimizer: 优化器
        device: 设备
        epoch: 当前epoch
        total_epochs: 总epoch数
    
    返回:
        Tuple[float, float]: (平均损失, 平均准确率)
    """
    model.train()
    running_loss = 0.0
    running_acc = 0.0
    total_samples = 0
    
    # 使用tqdm显示进度条
    pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{total_epochs}')
    
    for batch_idx, (data, labels) in enumerate(pbar):
        # 移动数据到设备
        data = data.to(device)
        labels = labels.to(device)
        
        # 前向传播
        optimizer.zero_grad()
        outputs = model(data)
        loss = criterion(outputs, labels)
        
        # 反向传播
        loss.backward()
        optimizer.step()
        
        # 统计
        batch_size = data.size(0)
        running_loss += loss.item() * batch_size
        acc = calculate_accuracy(outputs, labels)
        running_acc += acc * batch_size
        total_samples += batch_size
        
        # 更新进度条
        pbar.set_postfix({
            'Loss': f'{loss.item():.4f}',
            'Acc': f'{acc*100:.2f}%'
        })
    
    avg_loss = running_loss / total_samples
    avg_acc = running_acc / total_samples
    
    return avg_loss, avg_acc


def validate(
    model: nn.Module,
    val_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device
) -> Tuple[float, float]:
    """
    验证模型
    
    参数:
        model: 模型
        val_loader: 验证数据加载器
        criterion: 损失函数
        device: 设备
    
    返回:
        Tuple[float, float]: (平均损失, 平均准确率)
    """
    model.eval()
    running_loss = 0.0
    running_acc = 0.0
    total_samples = 0
    
    with torch.no_grad():
        for data, labels in tqdm(val_loader, desc='Validating'):
            # 移动数据到设备
            data = data.to(device)
            labels = labels.to(device)
            
            # 前向传播
            outputs = model(data)
            loss = criterion(outputs, labels)
            
            # 统计
            batch_size = data.size(0)
            running_loss += loss.item() * batch_size
            acc = calculate_accuracy(outputs, labels)
            running_acc += acc * batch_size
            total_samples += batch_size
    
    avg_loss = running_loss / total_samples
    avg_acc = running_acc / total_samples
    
    return avg_loss, avg_acc


def main():
    """主函数"""
    print("=" * 80)
    print("PU数据集源域预训练")
    print("=" * 80)
    print()
    
    # ========== 配置参数 ==========
    # 数据集配置
    data_root = "my_project/data/PU"
    source_condition_idx = 0  # N15_M07_F10
    input_kind = 'fft'  # 使用FFT频谱
    val_split = 0.2  # 验证集比例
    
    # 模型配置
    num_classes = 11  # PU数据集有11个故障类型
    input_channels = 1  # 单通道输入
    
    # 训练配置
    num_epochs = 50  # 增加训练轮数，因为准确率可能还在上升
    batch_size = 64
    learning_rate = 1e-3
    
    # 设备配置
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print()
    
    # ========== 加载数据集 ==========
    print("加载数据集...")
    print(f"数据根目录: {data_root}")
    print(f"源域工况索引: {source_condition_idx}")
    print(f"输入类型: {input_kind}")
    print()
    
    # 加载完整的源域数据集
    full_dataset = PUDataset(
        root=data_root,
        condition_idx=source_condition_idx,
        input_kind=input_kind,
        verbose=True
    )
    
    print(f"\n完整数据集大小: {len(full_dataset)}")
    
    # 划分训练集和验证集
    val_size = int(len(full_dataset) * val_split)
    train_size = len(full_dataset) - val_size
    
    train_dataset, val_dataset = random_split(
        full_dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42)  # 固定随机种子以确保可复现
    )
    
    print(f"训练集大小: {len(train_dataset)}")
    print(f"验证集大小: {len(val_dataset)}")
    print()
    
    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    # ========== 创建模型 ==========
    print("创建模型...")
    print(f"类别数: {num_classes}")
    print(f"输入通道数: {input_channels}")
    print(f"输入形状: (batch, {input_channels}, 2048)  # FFT频谱长度")
    print()
    
    model = resnet18_1d(
        num_classes=num_classes,
        input_channels=input_channels
    )
    model = model.to(device)
    
    # 打印模型参数数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"模型总参数数: {total_params:,}")
    print(f"可训练参数数: {trainable_params:,}")
    print()
    
    # ========== 定义损失函数和优化器 ==========
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    # 使用余弦退火学习率调度器，让学习率平滑衰减到0，防止后期震荡
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=num_epochs
    )
    
    print("训练配置:")
    print(f"  Epochs: {num_epochs}")
    print(f"  Batch Size: {batch_size}")
    print(f"  Learning Rate: {learning_rate}")
    print(f"  Optimizer: Adam")
    print(f"  Loss: CrossEntropyLoss")
    print(f"  LR Scheduler: CosineAnnealingLR (T_max={num_epochs})")
    print()
    
    # ========== 训练循环 ==========
    print("=" * 80)
    print("开始训练")
    print("=" * 80)
    print()
    
    # 创建保存目录
    save_dir = Path("ckpt")
    save_dir.mkdir(exist_ok=True)
    model_path = save_dir / "source_pu_c0.pth"
    
    best_val_acc = 0.0
    train_losses = []
    train_accs = []
    val_losses = []
    val_accs = []
    
    # 早停机制相关变量
    early_stop_patience = 5  # 连续5个epoch
    early_stop_threshold = 0.995  # 99.5%准确率阈值
    high_acc_count = 0  # 连续高准确率计数
    no_improve_count = 0  # 连续无提升计数
    
    for epoch in range(num_epochs):
        # 训练
        train_loss, train_acc = train_epoch(
            model=model,
            train_loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            epoch=epoch,
            total_epochs=num_epochs
        )
        
        # 验证
        val_loss, val_acc = validate(
            model=model,
            val_loader=val_loader,
            criterion=criterion,
            device=device
        )
        
        # 记录
        train_losses.append(train_loss)
        train_accs.append(train_acc)
        val_losses.append(val_loss)
        val_accs.append(val_acc)
        
        # 获取当前学习率
        current_lr = optimizer.param_groups[0]['lr']
        
        # 打印epoch结果
        print(f"\nEpoch {epoch+1}/{num_epochs}:")
        print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc*100:.2f}%")
        print(f"  Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc*100:.2f}%")
        print(f"  Learning Rate: {current_lr:.6f}")
        
        # 严格的"最佳模型"保存机制：仅当验证准确率提升时才保存
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            # 保存最佳模型
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'train_acc': train_acc,
                'val_acc': val_acc,
                'best_val_acc': best_val_acc,
                'num_classes': num_classes,
                'input_channels': input_channels,
                'train_losses': train_losses,
                'train_accs': train_accs,
                'val_losses': val_losses,
                'val_accs': val_accs,
            }, model_path)
            print(f"  ✓ 保存最佳模型 (Acc: {val_acc*100:.2f}%)")
            no_improve_count = 0  # 重置无提升计数
        else:
            no_improve_count += 1
        
        # 更新学习率调度器（在每个epoch结束时调用）
        scheduler.step()
        
        # 早停机制：如果验证集准确率连续5个Epoch保持在99.5%以上，则提前停止
        if val_acc >= early_stop_threshold:
            high_acc_count += 1
            if high_acc_count >= early_stop_patience:
                print(f"\n  ⚠ 早停触发: 验证集准确率连续{early_stop_patience}个Epoch保持在{early_stop_threshold*100:.1f}%以上")
                print(f"  当前准确率: {val_acc*100:.2f}%")
                break
        else:
            high_acc_count = 0  # 重置计数
        
        # 如果准确率很高但连续无提升，也可以提前停止
        if best_val_acc >= early_stop_threshold and no_improve_count >= early_stop_patience:
            print(f"\n  ⚠ 早停触发: 最佳准确率已达到{best_val_acc*100:.2f}%，连续{early_stop_patience}个Epoch无提升")
            break
        
        print()
    
    # ========== 训练完成 ==========
    print("=" * 80)
    print("训练完成")
    print("=" * 80)
    print()
    
    # 打印最终结果
    final_train_acc = train_accs[-1]
    final_val_acc = val_accs[-1]
    
    print("最终结果:")
    print(f"  训练准确率: {final_train_acc*100:.2f}%")
    print(f"  验证准确率: {final_val_acc*100:.2f}%")
    print(f"  最佳验证准确率: {best_val_acc*100:.2f}%")
    print()
    
    # ========== 模型保存信息 ==========
    # 注意：最佳模型已在训练过程中自动保存
    print(f"最佳模型已保存到: {model_path}")
    print(f"  (保存的是验证准确率最高({best_val_acc*100:.2f}%)的模型，而非最后一个epoch的模型)")
    print()
    
    # 打印训练曲线摘要
    print("训练曲线摘要:")
    print(f"  训练损失: {min(train_losses):.4f} (最小) -> {max(train_losses):.4f} (最大)")
    print(f"  训练准确率: {min(train_accs)*100:.2f}% (最小) -> {max(train_accs)*100:.2f}% (最大)")
    print(f"  验证损失: {min(val_losses):.4f} (最小) -> {max(val_losses):.4f} (最大)")
    print(f"  验证准确率: {min(val_accs)*100:.2f}% (最小) -> {max(val_accs)*100:.2f}% (最大)")
    print()


if __name__ == '__main__':
    main()
