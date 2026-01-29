"""
在线测试时适应主流程脚本

本脚本模拟 MA-RTA 适配器在在线数据流上的测试时适应过程。
模拟工况变化场景：前 50 步为正常状态（类别 0），后 50 步为故障状态（类别 1）。
"""

import os
import torch
import torch.optim as optim
import torch.nn.functional as F

from my_project.models import resnet18_1d
from my_project.adapter import MA_RTA_Adapter


def create_simulated_sample(seq_length=2048, class_label=0, device="cpu"):
    """
    创建单个模拟样本
    
    参数:
        seq_length: 序列长度
        class_label: 类别标签（用于生成不同分布的信号）
        device: 设备
    
    返回:
        形状为 (1, 1, seq_length) 的张量
    """
    # 根据类别生成不同特征的信号
    # 类别 0: 正常信号（低噪声）
    # 类别 1: 故障信号（高噪声 + 偏移）
    if class_label == 0:
        signal = torch.randn(1, 1, seq_length) * 0.5
    else:
        signal = torch.randn(1, 1, seq_length) * 1.0 + 0.3
    
    return signal.to(device)


def compute_entropy(logits):
    """计算预测的熵值"""
    probs = F.softmax(logits, dim=1)
    entropy = -(probs * torch.log(probs + 1e-8)).sum(dim=1)
    return entropy.mean().item()


def main_tta():
    """主测试时适应流程"""
    print("=" * 70)
    print("在线测试时适应主流程")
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
    num_steps = 100
    log_interval = 10
    
    # 检查模型文件是否存在
    model_path = "ckpt/source_model.pth"
    if not os.path.exists(model_path):
        print(f"错误: 模型文件不存在: {model_path}")
        print("请先运行 train_source.py 进行源域预训练")
        return
    
    # 加载预训练模型
    print("正在加载预训练模型...")
    model = resnet18_1d(
        num_classes=num_classes,
        input_channels=input_channels,
        kernel_size=7
    )
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model = model.to(device)
    print(f"✓ 模型已加载: {model_path}")
    print()
    
    # 替换 BatchNorm 为 RobustBN（重要！）
    print("正在将 BatchNorm 替换为 RobustBN...")
    model.replace_bn_with_robust_bn(momentum=0.1)
    print("✓ BatchNorm 已替换为 RobustBN")
    print()
    
    # 创建优化器（仅更新 BN 参数）
    print("正在设置优化器...")
    bn_params = []
    for name, param in model.named_parameters():
        if 'bn' in name.lower() or 'downsample.1' in name:
            param.requires_grad = True
            bn_params.append(param)
        else:
            param.requires_grad = False
    
    optimizer = optim.SGD(bn_params, lr=1e-3, momentum=0.9)
    print(f"✓ 优化器已设置（更新 {len(bn_params)} 个 BN 参数）")
    print()
    
    # 初始化 MA-RTA 适配器
    print("正在初始化 MA-RTA 适配器...")
    adapter = MA_RTA_Adapter(
        model=model,
        optimizer=optimizer,
        memory_bank=None,  # 自动创建
        loss_fn=None,  # 使用默认 SoftLikelihoodRatio
        teacher_momentum=0.999,
        entropy_threshold=None,  # 自动计算
        noise_std=0.1,
        consistency_weight=0.5,
        num_classes=num_classes,
        memory_capacity=64,
        use_memory=True,  # 启用记忆库
        use_entropy_filter=True,  # 启用熵筛选
        use_augmentation=True,  # 启用双视图增强
        use_consistency=True,  # 启用一致性损失
        use_time_reweighting=True,  # 启用时间重加权
    )
    adapter = adapter.to(device)
    print("✓ MA-RTA 适配器已初始化")
    print(f"  - 记忆库容量: {adapter.memory_bank.capacity}")
    print(f"  - 熵阈值: {adapter.entropy_threshold:.4f}")
    print(f"  - 教师动量: {adapter.teacher_momentum}")
    print()
    
    print("=" * 70)
    print("开始在线适应流程")
    print("=" * 70)
    print()
    print("模拟场景: 前 50 步为正常状态（类别 0），后 50 步为故障状态（类别 1）")
    print()
    
    # 存储统计信息
    all_losses = []
    all_entropies = []
    
    # 在线适应循环
    for step in range(1, num_steps + 1):
        # 确定当前步骤的类别（模拟工况变化）
        if step <= 50:
            current_class = 0  # 正常状态
        else:
            current_class = 1  # 故障状态
        
        # 生成模拟样本
        x = create_simulated_sample(
            seq_length=seq_length,
            class_label=current_class,
            device=device
        )
        
        # 执行适应和预测
        logits, stats = adapter.adapt_and_predict(x, return_stats=True)
        
        # 提取统计信息
        loss = stats['total_loss']
        entropy = stats['avg_entropy']
        memory_size = stats['memory_size']
        memory_capacity = adapter.memory_bank.capacity
        memory_utilization = memory_size / memory_capacity
        
        all_losses.append(loss)
        all_entropies.append(entropy)
        
        # 获取预测类别
        predicted_class = logits.argmax(dim=1).item()
        
        # 定期打印日志
        if step % log_interval == 0 or step == 1:
            print(f"步骤 [{step:3d}/{num_steps}] | "
                  f"真实类别: {current_class} | "
                  f"预测类别: {predicted_class} | "
                  f"损失: {loss:.4f} | "
                  f"熵值: {entropy:.4f} | "
                  f"记忆库: {memory_size}/{memory_capacity} ({memory_utilization*100:.1f}%)")
    
    print()
    print("=" * 70)
    print("在线适应完成")
    print("=" * 70)
    print()
    
    # 打印最终统计
    final_stats = adapter.get_statistics()
    print("最终统计信息:")
    print(f"  - 总步数: {final_stats['step_counter']}")
    print(f"  - 总样本数: {final_stats['total_samples']}")
    print(f"  - 筛选样本数: {final_stats['filtered_samples']}")
    print(f"  - 筛选率: {final_stats['filter_rate']*100:.2f}%")
    print(f"  - 记忆库大小: {final_stats['memory_size']}/{final_stats['memory_capacity']}")
    print(f"  - 记忆库利用率: {final_stats['memory_utilization']*100:.2f}%")
    print(f"  - 每类样本分布: {final_stats['memory_per_class']}")
    print()
    
    # 计算平均统计
    avg_loss = sum(all_losses) / len(all_losses)
    avg_entropy = sum(all_entropies) / len(all_entropies)
    
    print("平均统计:")
    print(f"  - 平均损失: {avg_loss:.4f}")
    print(f"  - 平均熵值: {avg_entropy:.4f}")
    print()
    
    print("=" * 70)
    print("测试时适应流程完成！")
    print("=" * 70)


if __name__ == "__main__":
    main_tta()
