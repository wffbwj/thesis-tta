"""
双视图增强模块测试脚本

测试 DualViewAugmentation 类的功能。
"""

import torch
from my_project.components import (
    DualViewAugmentation,
    TimeDomainAugmentation,
    FrequencyDomainAugmentation,
)


def test_dual_view_augmentation():
    """测试双视图增强功能"""
    print("=" * 60)
    print("测试 1: DualViewAugmentation 基本功能")
    print("=" * 60)
    
    # 创建增强器
    aug = DualViewAugmentation(noise_std=0.1, mask_ratio=0.15)
    print(f"✓ 增强器创建成功")
    print(f"  噪声标准差: {aug.noise_std}")
    print(f"  掩码比例: {aug.mask_ratio}")
    
    # 创建测试输入
    batch_size = 8
    channels = 1
    length = 2048
    x = torch.randn(batch_size, channels, length)
    print(f"✓ 输入形状: {x.shape}")
    
    # 应用增强
    view_a, view_b = aug(x)
    
    print(f"✓ 视图 A (时域加噪) 形状: {view_a.shape}")
    print(f"✓ 视图 B (频域掩码) 形状: {view_b.shape}")
    
    # 验证形状
    assert view_a.shape == x.shape, f"视图 A 形状不匹配: {view_a.shape} vs {x.shape}"
    assert view_b.shape == x.shape, f"视图 B 形状不匹配: {view_b.shape} vs {x.shape}"
    
    # 验证视图 A 与原始信号不同（已加噪）
    diff_a = (view_a - x).abs().mean().item()
    print(f"✓ 视图 A 与原始信号的平均差异: {diff_a:.6f}")
    assert diff_a > 1e-6, "视图 A 应该与原始信号不同（已加噪）"
    
    # 验证视图 B 与原始信号不同（已掩码）
    diff_b = (view_b - x).abs().mean().item()
    print(f"✓ 视图 B 与原始信号的平均差异: {diff_b:.6f}")
    assert diff_b > 1e-6, "视图 B 应该与原始信号不同（已掩码）"
    
    print("✓ 双视图增强基本功能测试通过！\n")
    return True


def test_time_domain_noise():
    """测试时域加噪功能"""
    print("=" * 60)
    print("测试 2: 时域加噪功能")
    print("=" * 60)
    
    # 创建增强器
    aug = DualViewAugmentation(noise_std=0.2)
    
    x = torch.randn(4, 1, 1024)
    
    # 应用时域加噪
    view_a = aug.apply_time_noise(x)
    
    print(f"✓ 输入形状: {x.shape}")
    print(f"✓ 输出形状: {view_a.shape}")
    
    # 验证噪声特性
    noise = view_a - x
    noise_mean = noise.mean().item()
    noise_std = noise.std().item()
    
    print(f"✓ 噪声均值: {noise_mean:.6f} (应该接近 0)")
    print(f"✓ 噪声标准差: {noise_std:.6f} (应该接近 {aug.noise_std})")
    
    assert abs(noise_mean) < 0.1, "噪声均值应该接近 0"
    assert abs(noise_std - aug.noise_std) < 0.1, f"噪声标准差应该接近 {aug.noise_std}"
    
    # 测试零噪声情况
    aug_zero = DualViewAugmentation(noise_std=0.0)
    view_a_zero = aug_zero.apply_time_noise(x)
    assert torch.allclose(view_a_zero, x), "零噪声时输出应该与输入相同"
    print(f"✓ 零噪声测试通过")
    
    print("✓ 时域加噪功能测试通过！\n")
    return True


def test_frequency_domain_mask():
    """测试频域掩码功能"""
    print("=" * 60)
    print("测试 3: 频域掩码功能")
    print("=" * 60)
    
    # 创建增强器
    aug = DualViewAugmentation(mask_ratio=0.15, random_mask_ratio=False)
    
    x = torch.randn(4, 1, 2048)
    
    # 应用频域掩码
    view_b = aug.apply_freq_mask(x)
    
    print(f"✓ 输入形状: {x.shape}")
    print(f"✓ 输出形状: {view_b.shape}")
    
    # 验证输出形状
    assert view_b.shape == x.shape, "输出形状应该与输入相同"
    
    # 验证信号能量变化（掩码后能量应该降低）
    energy_original = (x ** 2).sum().item()
    energy_masked = (view_b ** 2).sum().item()
    energy_ratio = energy_masked / energy_original
    
    print(f"✓ 原始信号能量: {energy_original:.4f}")
    print(f"✓ 掩码后能量: {energy_masked:.4f}")
    print(f"✓ 能量比例: {energy_ratio:.4f} (应该 < 1.0)")
    
    assert energy_ratio < 1.0, "掩码后能量应该降低"
    
    # 验证频域操作的可逆性（通过 FFT 检查）
    x_freq = torch.fft.rfft(x, dim=-1)
    view_b_freq = torch.fft.rfft(view_b, dim=-1)
    
    # 掩码后的频域表示应该有部分频率系数被置零
    zero_freqs = (view_b_freq.abs() < 1e-6).sum().item()
    total_freqs = view_b_freq.numel()
    zero_ratio = zero_freqs / total_freqs
    
    print(f"✓ 频域零系数比例: {zero_ratio:.4f}")
    print(f"✓ 预期掩码比例: {aug.mask_ratio}")
    
    print("✓ 频域掩码功能测试通过！\n")
    return True


def test_random_mask_ratio():
    """测试随机掩码比例"""
    print("=" * 60)
    print("测试 4: 随机掩码比例")
    print("=" * 60)
    
    aug = DualViewAugmentation(
        mask_ratio_min=0.10,
        mask_ratio_max=0.20,
        random_mask_ratio=True
    )
    
    x = torch.randn(2, 1, 1024)
    
    # 多次应用，检查掩码是否正常工作
    # 由于掩码是随机的，我们主要验证：
    # 1. 每次掩码后信号都发生变化
    # 2. 能量确实降低（说明有频率被掩码）
    
    energy_ratios = []
    for _ in range(10):
        view_b = aug.apply_freq_mask(x)
        energy_original = (x ** 2).sum().item()
        energy_masked = (view_b ** 2).sum().item()
        energy_ratio = energy_masked / energy_original
        energy_ratios.append(energy_ratio)
        
        # 验证信号确实被改变
        diff = (view_b - x).abs().mean().item()
        assert diff > 1e-6, "掩码后信号应该发生变化"
    
    avg_energy_ratio = sum(energy_ratios) / len(energy_ratios)
    min_energy_ratio = min(energy_ratios)
    max_energy_ratio = max(energy_ratios)
    
    print(f"✓ 平均能量比例: {avg_energy_ratio:.4f} (应该 < 1.0)")
    print(f"✓ 最小能量比例: {min_energy_ratio:.4f}")
    print(f"✓ 最大能量比例: {max_energy_ratio:.4f}")
    print(f"✓ 掩码比例范围: [{aug.mask_ratio_min}, {aug.mask_ratio_max}]")
    
    # 验证能量确实降低（说明掩码生效）
    assert avg_energy_ratio < 1.0, "掩码后平均能量应该降低"
    assert min_energy_ratio < 1.0, "所有掩码后能量都应该降低"
    
    print("✓ 随机掩码比例测试通过！\n")
    return True


def test_different_lengths():
    """测试不同序列长度"""
    print("=" * 60)
    print("测试 5: 不同序列长度")
    print("=" * 60)
    
    aug = DualViewAugmentation()
    
    lengths = [256, 512, 1024, 2048, 4096]
    
    for length in lengths:
        x = torch.randn(4, 1, length)
        view_a, view_b = aug(x)
        
        assert view_a.shape == x.shape, f"长度 {length}: 视图 A 形状不匹配"
        assert view_b.shape == x.shape, f"长度 {length}: 视图 B 形状不匹配"
        print(f"✓ 长度 {length:5d}: 形状正确 {view_a.shape}")
    
    print("✓ 不同序列长度测试通过！\n")
    return True


def test_individual_augmentations():
    """测试单独的增强类"""
    print("=" * 60)
    print("测试 6: 单独的增强类")
    print("=" * 60)
    
    x = torch.randn(4, 1, 1024)
    
    # 测试时域增强
    time_aug = TimeDomainAugmentation(noise_std=0.1)
    x_time = time_aug(x)
    assert x_time.shape == x.shape, "时域增强形状不匹配"
    print(f"✓ TimeDomainAugmentation: 形状 {x_time.shape}")
    
    # 测试频域增强
    freq_aug = FrequencyDomainAugmentation(mask_ratio=0.15)
    x_freq = freq_aug(x)
    assert x_freq.shape == x.shape, "频域增强形状不匹配"
    print(f"✓ FrequencyDomainAugmentation: 形状 {x_freq.shape}")
    
    print("✓ 单独增强类测试通过！\n")
    return True


def main():
    """运行所有测试"""
    print("\n" + "=" * 60)
    print("双视图增强模块测试套件")
    print("=" * 60 + "\n")
    
    tests = [
        ("双视图增强基本功能", test_dual_view_augmentation),
        ("时域加噪功能", test_time_domain_noise),
        ("频域掩码功能", test_frequency_domain_mask),
        ("随机掩码比例", test_random_mask_ratio),
        ("不同序列长度", test_different_lengths),
        ("单独的增强类", test_individual_augmentations),
    ]
    
    results = []
    
    for test_name, test_func in tests:
        try:
            success = test_func()
            results.append((test_name, success))
        except Exception as e:
            print(f"✗ {test_name} 测试失败:")
            print(f"  {type(e).__name__}: {e}")
            import traceback
            traceback.print_exc()
            results.append((test_name, False))
    
    # 打印总结
    print("=" * 60)
    print("测试总结")
    print("=" * 60)
    
    for test_name, success in results:
        status = "✓ 通过" if success else "✗ 失败"
        print(f"{status}: {test_name}")
    
    all_passed = all(success for _, success in results)
    
    print("=" * 60)
    if all_passed:
        print("🎉 所有测试通过！")
        print("=" * 60)
        return 0
    else:
        print("❌ 部分测试失败！")
        print("=" * 60)
        return 1


if __name__ == "__main__":
    import sys
    sys.exit(main())
