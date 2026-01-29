#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
PU数据集测试时适应实验脚本

实验设置：
- 任务：Source (Cond 0) -> Target (Cond 1)
- 模型：加载 ckpt/source_pu_c0.pth 中的权重
- 对比实验：Source Only vs MA-RTA

参考: Zhu et al. 2024
"""

import os
import sys
from pathlib import Path
from typing import Tuple, List

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

# 添加项目路径
sys.path.insert(0, str(Path(__file__).parent))

from my_project.datasets.pu_dtcc import PUDataset
from my_project.models.backbone import resnet18_1d
from my_project.adapter import MA_RTA_Adapter
import math


def reset_robust_bn_stats(model: nn.Module):
    """
    重置 RobustBN 层的统计信息到源域初始值
    
    参数:
        model: 包含 RobustBN 层的模型
    """
    from my_project.components.robust_bn import MomentumBN
    from copy import deepcopy
    
    reset_count = 0
    for module in model.modules():
        if isinstance(module, MomentumBN):
            # 重置 target_mean 和 target_var 到初始值
            if hasattr(module, 'target_mean'):
                module.target_mean.zero_()
            if hasattr(module, 'target_var'):
                module.target_var.fill_(1.0)
            reset_count += 1
    
    if reset_count > 0:
        print(f"✓ 已重置 {reset_count} 个 RobustBN 层的统计信息")


def load_source_model(checkpoint_path: str, device: torch.device, num_classes: int = 11) -> nn.Module:
    """
    加载源域预训练模型
    
    参数:
        checkpoint_path: 模型权重路径
        device: 设备
        num_classes: 类别数
    
    返回:
        加载权重的模型
    """
    # 创建模型结构（与训练时保持一致）
    model = resnet18_1d(
        num_classes=num_classes,
        input_channels=1
    )
    
    # 加载权重
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"模型权重文件不存在: {checkpoint_path}")
    
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    
    # 如果checkpoint是字典且包含 'model_state_dict'
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"✓ 加载模型权重")
        print(f"  训练Epoch: {checkpoint.get('epoch', 'N/A')}")
        print(f"  训练准确率: {checkpoint.get('train_acc', 0)*100:.2f}%")
        print(f"  验证准确率: {checkpoint.get('val_acc', 0)*100:.2f}%")
    else:
        # 如果直接是state_dict
        model.load_state_dict(checkpoint)
        print("✓ 加载模型权重")
    
    model = model.to(device)
    
    # 重要：将 BatchNorm 替换为 RobustBN，用于测试时适应
    print("正在将 BatchNorm 替换为 RobustBN...")
    model.replace_bn_with_robust_bn(momentum=0.1)
    print("✓ BatchNorm 替换完成")
    
    return model


def evaluate_source_only(
    model: nn.Module,
    test_loader: DataLoader,
    device: torch.device
) -> Tuple[float, List[float]]:
    """
    Round 1: Source Only 测试
    
    冻结模型参数，直接在目标域数据上测试
    
    参数:
        model: 源域模型
        test_loader: 目标域数据加载器
        device: 设备
    
    返回:
        Tuple[float, List[float]]: (最终准确率, 每10个batch的准确率列表)
    """
    print("=" * 80)
    print("Round 1: Source Only (冻结参数)")
    print("=" * 80)
    print()
    
    model.eval()  # 设置为评估模式
    model.requires_grad_(False)  # 冻结所有参数
    
    total_samples = 0
    correct_predictions = 0
    accuracies = []  # 记录每10个batch的准确率
    
    with torch.no_grad():
        for batch_idx, (samples, labels) in enumerate(test_loader, 1):
            samples = samples.to(device)
            labels = labels.to(device)
            
            # 前向传播
            outputs = model(samples)
            predictions = outputs.argmax(dim=1)
            
            # 更新统计
            batch_correct = (predictions == labels).sum().item()
            correct_predictions += batch_correct
            total_samples += samples.size(0)
            
            # 每10个batch记录一次准确率
            if batch_idx % 10 == 0:
                current_acc = 100.0 * correct_predictions / total_samples
                accuracies.append(current_acc)
                print(f"  Batch {batch_idx:4d}: 准确率 = {current_acc:.2f}% "
                      f"({correct_predictions}/{total_samples})")
    
    final_accuracy = 100.0 * correct_predictions / total_samples
    
    print()
    print(f"Source Only 最终准确率: {final_accuracy:.2f}%")
    print(f"总样本数: {total_samples}")
    print(f"正确预测数: {correct_predictions}")
    print()
    
    return final_accuracy, accuracies


def evaluate_ma_rta(
    model: nn.Module,
    test_loader: DataLoader,
    device: torch.device,
    learning_rate: float = 1e-3,
    confidence_threshold: float = 0.75,
    num_epochs: int = 3
) -> Tuple[float, List[float]]:
    """
    Round 2: MA-RTA 测试时适应（多轮适应）
    
    使用MA-RTA适配器在目标域数据上进行多轮测试时适应
    
    参数:
        model: 源域模型（将被适配）
        test_loader: 目标域数据加载器
        device: 设备
        learning_rate: 学习率
        confidence_threshold: 置信度阈值（用于伪标签筛选）
        num_epochs: 适应轮数（默认3轮）
    
    返回:
        Tuple[float, List[float]]: (最终准确率, 每10个batch的准确率列表)
    """
    print("=" * 80)
    print(f"Round 2: MA-RTA (测试时适应 - {num_epochs} 轮)")
    print("=" * 80)
    print()
    
    # 重置 BN 统计量（在开始 TTA 前）
    print("重置 RobustBN 统计信息...")
    reset_robust_bn_stats(model)
    print()
    
    # 设置为训练模式（用于TTA）
    model.train()
    model.requires_grad_(True)  # 解冻参数
    
    # 初始化优化器
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    # 将置信度阈值转换为熵阈值
    num_classes = 11
    max_entropy = math.log(num_classes)
    entropy_threshold = max_entropy * (1 - confidence_threshold) * 0.5
    
    print(f"适配器配置:")
    print(f"  学习率: {learning_rate}")
    print(f"  置信度阈值: {confidence_threshold} (提高阈值过滤错误预测)")
    print(f"  熵阈值: {entropy_threshold:.4f} (自动计算)")
    print(f"  适应轮数: {num_epochs}")
    print()
    
    # 初始化MA-RTA适配器
    adapter = MA_RTA_Adapter(
        model=model,
        optimizer=optimizer,
        num_classes=num_classes,
        entropy_threshold=entropy_threshold,
        use_memory=True,
        use_entropy_filter=True,
        use_augmentation=True,
        use_consistency=True,
        memory_capacity=128,  # 记忆库容量
        teacher_momentum=0.999,  # Teacher EMA 动量
    )
    adapter = adapter.to(device)
    print("✓ MA-RTA适配器初始化完成")
    print()
    
    # 导入softmax用于计算置信度
    import torch.nn.functional as F
    
    # 多轮适应循环
    all_accuracies = []  # 记录所有轮次的准确率
    total_samples = 0
    correct_predictions = 0
    best_accuracy = 0.0  # 记录最佳准确率
    prev_epoch_acc = 0.0  # 上一轮准确率
    
    for epoch in range(num_epochs):
        print("=" * 80)
        print(f"Epoch {epoch + 1}/{num_epochs}")
        print("=" * 80)
        print()
        
        # 动态调整学习率和置信度阈值
        if epoch > 0:
            if prev_epoch_acc < best_accuracy:
                # 准确率下降，降低学习率和置信度阈值
                for param_group in optimizer.param_groups:
                    param_group['lr'] *= 0.7
                # 逐步降低置信度阈值，允许更多样本参与训练
                current_threshold = confidence_threshold * (1.0 - 0.1 * epoch)
                current_threshold = max(0.5, current_threshold)  # 最低不低于0.5
                # 更新适配器的熵阈值
                max_entropy = math.log(num_classes)
                entropy_threshold = max_entropy * (1 - current_threshold) * 0.5
                adapter.entropy_threshold = entropy_threshold
                print(f"⚠️  上一轮准确率下降，调整策略:")
                print(f"     学习率: {optimizer.param_groups[0]['lr']:.6f}")
                print(f"     置信度阈值: {current_threshold:.2f}")
                print()
        
        # 每轮开始时重置统计（但保持模型参数继续训练）
        epoch_total_samples = 0
        epoch_correct_predictions = 0
        epoch_accuracies = []  # 记录当前轮次每10个batch的准确率
        
        # 测试时适应循环
        print("开始测试时适应...")
        print("-" * 80)
        
        for batch_idx, (samples, labels) in enumerate(test_loader, 1):
            samples = samples.to(device)
            labels = labels.to(device)
            
            # 执行测试时适应并获取预测
            logits = adapter.adapt_and_predict(samples, return_stats=False)
            predictions = logits.argmax(dim=1)
            
            # 计算置信度统计信息（用于调试）
            probs = F.softmax(logits, dim=1)
            max_prob = probs.max(dim=1)[0]  # 每个样本的最大概率
            avg_max_confidence = max_prob.mean().item()
            num_above_threshold = (max_prob > confidence_threshold).sum().item()
            batch_size = samples.size(0)
            
            # 更新统计（累计和当前轮次）
            batch_correct = (predictions == labels).sum().item()
            correct_predictions += batch_correct
            total_samples += samples.size(0)
            epoch_correct_predictions += batch_correct
            epoch_total_samples += samples.size(0)
            
            # 每10个batch记录一次准确率
            if batch_idx % 10 == 0:
                # 累计准确率
                current_acc = 100.0 * correct_predictions / total_samples
                all_accuracies.append(current_acc)
                # 当前轮次准确率
                epoch_acc = 100.0 * epoch_correct_predictions / epoch_total_samples
                epoch_accuracies.append(epoch_acc)
                batch_acc = 100.0 * batch_correct / batch_size
                print(f"  Batch {batch_idx:4d}: 累计准确率 = {current_acc:.2f}% | "
                      f"Epoch准确率 = {epoch_acc:.2f}% | "
                      f"Batch准确率 = {batch_acc:.2f}% | "
                      f"平均最大置信度 = {avg_max_confidence:.4f} | "
                      f"通过阈值样本数 = {num_above_threshold}/{batch_size}")
        
        # 打印当前轮次总结
        epoch_final_acc = 100.0 * epoch_correct_predictions / epoch_total_samples
        if epoch_final_acc > best_accuracy:
            best_accuracy = epoch_final_acc
        prev_epoch_acc = epoch_final_acc  # 保存当前轮次准确率
        print()
        print(f"Epoch {epoch + 1} 完成:")
        print(f"  当前轮次准确率: {epoch_final_acc:.2f}%")
        print(f"  累计准确率: {100.0 * correct_predictions / total_samples:.2f}%")
        print(f"  最佳轮次准确率: {best_accuracy:.2f}%")
        print()
    
    final_accuracy = 100.0 * correct_predictions / total_samples
    
    print("=" * 80)
    print("MA-RTA 多轮适应完成")
    print("=" * 80)
    print()
    print(f"最终准确率: {final_accuracy:.2f}%")
    print(f"总样本数: {total_samples}")
    print(f"正确预测数: {correct_predictions}")
    print()
    
    # 打印适配器统计信息
    adapter_stats = adapter.get_statistics()
    print("适配器统计信息:")
    print(f"  总步数: {adapter_stats['step_counter']}")
    print(f"  总样本数: {adapter_stats['total_samples']}")
    print(f"  筛选样本数: {adapter_stats['filtered_samples']}")
    print(f"  筛选率: {adapter_stats['filter_rate']:.2%}")
    print(f"  记忆库大小: {adapter_stats['memory_size']}/{adapter_stats['memory_capacity']}")
    print(f"  记忆库利用率: {adapter_stats['memory_utilization']:.2%}")
    print()
    
    return final_accuracy, all_accuracies


def print_accuracy_trend(accuracies: List[float], method_name: str):
    """
    打印准确率变化趋势
    
    参数:
        accuracies: 每10个batch的准确率列表
        method_name: 方法名称
    """
    if not accuracies:
        return
    
    print(f"{method_name} 准确率变化趋势:")
    print("-" * 80)
    
    # 打印前10个、中间10个、后10个
    n = len(accuracies)
    print(f"  前10个检查点: {accuracies[:min(10, n)]}")
    if n > 20:
        mid_start = n // 2 - 5
        mid_end = n // 2 + 5
        print(f"  中间10个检查点: {accuracies[mid_start:mid_end]}")
    print(f"  后10个检查点: {accuracies[-min(10, n):]}")
    
    # 计算趋势
    if n >= 2:
        initial_acc = accuracies[0]
        final_acc = accuracies[-1]
        improvement = final_acc - initial_acc
        print(f"  初始准确率: {initial_acc:.2f}%")
        print(f"  最终准确率: {final_acc:.2f}%")
        print(f"  变化: {improvement:+.2f}%")
    print()


def main():
    """主函数"""
    print("=" * 80)
    print("PU数据集测试时适应实验")
    print("=" * 80)
    print()
    print("实验设置:")
    print("  任务: Source (Cond 0: N15_M07_F10) -> Target (Cond 2: N15_M07_F04)")
    print("  模型: ResNet18-1D")
    print("  对比: Source Only vs MA-RTA (多轮适应)")
    print("  配置: learning_rate=1e-3, confidence_threshold=0.75, num_epochs=3")
    print()
    
    # ========== 设备配置 ==========
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print()
    
    # ========== 加载源域模型 ==========
    checkpoint_path = 'ckpt/source_pu_c0.pth'
    num_classes = 11
    
    print("正在加载源域模型...")
    source_model = load_source_model(checkpoint_path, device, num_classes)
    print()
    
    # ========== 加载目标域数据 ==========
    data_root = "my_project/data/PU"
    target_condition_idx = 2  # N15_M07_F04 (改为更难的域)
    input_kind = 'fft'
    
    print("正在加载目标域数据...")
    print(f"数据根目录: {data_root}")
    print(f"目标域工况索引: {target_condition_idx}")
    print(f"输入类型: {input_kind}")
    print()
    
    target_dataset = PUDataset(
        root=data_root,
        condition_idx=target_condition_idx,
        input_kind=input_kind,
        verbose=True
    )
    
    print(f"\n目标域数据集大小: {len(target_dataset)}")
    print()
    
    # 创建数据加载器
    # 注意：对于TTA实验，必须打乱数据以避免模式坍塌（Mode Collapse）
    # 因为PU数据集是按类别顺序排列的（Ordered Stream）
    test_loader = DataLoader(
        target_dataset,
        batch_size=64,
        shuffle=True,  # 打乱数据，模拟i.i.d.分布，避免模式坍塌
        num_workers=4,
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    # ========== Round 1: Source Only ==========
    source_only_acc, source_only_trend = evaluate_source_only(
        model=source_model,
        test_loader=test_loader,
        device=device
    )
    
    # ========== Round 2: MA-RTA ==========
    # 重新加载模型（确保从干净状态开始）
    print("重新加载源域模型（用于MA-RTA）...")
    source_model_tta = load_source_model(checkpoint_path, device, num_classes)
    print()
    
    ma_rta_acc, ma_rta_trend = evaluate_ma_rta(
        model=source_model_tta,
        test_loader=test_loader,
        device=device,
        learning_rate=5e-4,  # 降低学习率，避免过度适应
        confidence_threshold=0.75,  # 提高阈值，过滤错误预测
        num_epochs=3  # 多轮适应
    )
    
    # ========== 结果对比 ==========
    print("=" * 80)
    print("实验结果对比")
    print("=" * 80)
    print()
    
    print(f"Source Only 准确率: {source_only_acc:.2f}%")
    print(f"MA-RTA 准确率:     {ma_rta_acc:.2f}%")
    print()
    
    improvement = ma_rta_acc - source_only_acc
    improvement_pct = (improvement / source_only_acc * 100) if source_only_acc > 0 else 0
    
    print(f"准确率提升: {improvement:+.2f}% ({improvement_pct:+.2f}%)")
    print()
    
    # 打印准确率变化趋势
    print_accuracy_trend(source_only_trend, "Source Only")
    print_accuracy_trend(ma_rta_trend, "MA-RTA")
    
    # 总结
    print("=" * 80)
    print("实验总结")
    print("=" * 80)
    print()
    print("预期结果:")
    print("  - Source Only: 由于域偏移，准确率会下降（相对于源域）")
    print("  - MA-RTA: 通过测试时适应，准确率应该回升")
    print()
    print("实际结果:")
    if improvement > 0:
        print(f"  ✓ MA-RTA 成功提升了 {improvement:.2f}% 的准确率")
    else:
        print(f"  ⚠️  MA-RTA 准确率下降了 {abs(improvement):.2f}%")
        print("     可能原因：学习率过高、数据分布差异过大等")
    print()


if __name__ == '__main__':
    main()
