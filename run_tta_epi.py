"""
癫痫数据集测试时适应脚本

本脚本用于在癫痫数据集上进行测试时适应（Test-Time Adaptation）。
使用 MA-RTA 适配器，模拟在线流式处理（batch_size=1）。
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
from my_project.adapter import MA_RTA_Adapter


def load_model(checkpoint_path: str, device: torch.device, num_classes: int = 2):
    """
    加载训练好的模型
    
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
        input_channels=1,
        kernel_size=5  # 与训练时保持一致
    )
    
    # 加载权重
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"模型权重文件不存在: {checkpoint_path}")
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # 如果checkpoint是字典且包含 'model_state_dict'
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"✓ 加载模型权重 (Epoch: {checkpoint.get('epoch', 'N/A')}, "
              f"验证准确率: {checkpoint.get('val_acc', 'N/A'):.2f}%)")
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


def main():
    """主函数"""
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    print("=" * 60)
    
    # ============================================================
    # 1. 加载模型
    # ============================================================
    checkpoint_path = 'ckpt/source_model_epi.pth'
    num_classes = 2
    
    print("正在加载模型...")
    model = load_model(checkpoint_path, device, num_classes)
    print()
    
    # ============================================================
    # 2. 加载测试数据
    # ============================================================
    test_data_path = 'my_project/data/epilepsy/test.pt'
    
    if not os.path.exists(test_data_path):
        raise FileNotFoundError(f"测试数据文件不存在: {test_data_path}")
    
    print("正在加载测试数据...")
    test_dataset = EpilepsyDataset(test_data_path)
    print(f"测试集大小: {len(test_dataset)}")
    
    # 创建数据加载器，batch_size=1（模拟在线流）
    test_loader = DataLoader(
        test_dataset,
        batch_size=1,
        shuffle=True,  # 开启打乱：防止模型因连续看到同类数据而遗忘
        num_workers=0
    )
    print()
    
    # ============================================================
    # 3. 初始化优化器和适配器
    # ============================================================
    print("正在初始化适配器...")
    optimizer = optim.SGD(model.parameters(), lr=1e-5, momentum=0.9)  # 降低学习率防止崩盘
    
    adapter = MA_RTA_Adapter(
        model=model,
        optimizer=optimizer,
        num_classes=num_classes,
        use_memory=True,
        use_entropy_filter=True,
        memory_capacity=64,  # 记忆库容量
        teacher_momentum=0.999,  # Teacher EMA 动量
    )
    adapter = adapter.to(device)
    print("✓ 适配器初始化完成")
    print()
    
    # ============================================================
    # 4. 测试时适应循环
    # ============================================================
    print("开始测试时适应...")
    print("=" * 60)
    
    # 统计变量
    total_samples = 0
    correct_predictions = 0
    cumulative_accuracy = 0.0
    
    # 用于记录最近100个样本的熵值
    recent_entropies = []
    
    # 遍历测试集
    for step, (samples, labels) in enumerate(test_loader, 1):
        samples = samples.to(device)
        labels = labels.to(device)
        
        # 执行测试时适应并获取预测
        # 使用 return_stats=True 获取统计信息
        logits, stats = adapter.adapt_and_predict(samples, return_stats=True)
        
        # 获取预测结果
        predictions = logits.argmax(dim=1)
        
        # 更新统计
        batch_correct = (predictions == labels).sum().item()
        correct_predictions += batch_correct
        total_samples += samples.size(0)
        cumulative_accuracy = 100.0 * correct_predictions / total_samples
        
        # 记录熵值
        avg_entropy = stats.get('avg_entropy', 0.0)
        recent_entropies.append(avg_entropy)
        if len(recent_entropies) > 100:
            recent_entropies.pop(0)
        
        # 每处理100个样本，打印日志
        if step % 100 == 0 or step == len(test_dataset):
            # 计算最近100个样本的平均熵
            avg_recent_entropy = sum(recent_entropies) / len(recent_entropies) if recent_entropies else 0.0
            
            # 获取记忆库大小
            memory_size = stats.get('memory_size', len(adapter.memory_bank))
            
            print(f"[步骤 {step:5d}/{len(test_dataset)}] "
                  f"当前准确率: {cumulative_accuracy:.2f}% | "
                  f"记忆库大小: {memory_size:3d} | "
                  f"熵值: {avg_recent_entropy:.2f}")
    
    # ============================================================
    # 5. 最终结果
    # ============================================================
    print("=" * 60)
    print(f"测试完成！")
    print(f"总样本数: {total_samples}")
    print(f"正确预测数: {correct_predictions}")
    print(f"整体测试准确率: {cumulative_accuracy:.2f}%")
    
    # 打印适配器统计信息
    adapter_stats = adapter.get_statistics()
    print(f"\n适配器统计信息:")
    print(f"  总步数: {adapter_stats['step_counter']}")
    print(f"  总样本数: {adapter_stats['total_samples']}")
    print(f"  筛选样本数: {adapter_stats['filtered_samples']}")
    print(f"  筛选率: {adapter_stats['filter_rate']:.2%}")
    print(f"  记忆库大小: {adapter_stats['memory_size']}/{adapter_stats['memory_capacity']}")
    print(f"  记忆库利用率: {adapter_stats['memory_utilization']:.2%}")
    print(f"  每类样本数: {adapter_stats['memory_per_class']}")


if __name__ == '__main__':
    main()
