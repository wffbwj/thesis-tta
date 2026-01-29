"""
双视图数据增强模块

本模块实现了用于测试时适应的双视图数据增强策略，包括：
- 时域加噪：模拟工业环境中的传感器噪声
- 频域掩码：模拟传感器失真或关键频率特征丢失

参考架构设计中的"第三步：魔鬼训练 —— 时频双视图增强"。

Reference:
    架构设计文档: my_project/architecture_design.md
"""

from typing import Tuple, Optional
import torch
import torch.nn as nn


class DualViewAugmentation(nn.Module):
    """
    双视图数据增强类
    
    对 1D 振动信号应用两种不同的增强策略，生成两个"找茬版"视图：
    1. 视图 A（时域加噪）：在波形上添加高斯噪声，模拟工业环境干扰
    2. 视图 B（频域掩码）：将信号转换到频域，随机遮住一段频率，再转回时域，
       模拟传感器失真或关键特征丢失
    
    目的：强迫模型即使在恶劣情况下，对两个视图的预测也要一致。
    
    输入形状: (Batch, 1, Length)
    输出: 两个增强后的视图，形状与输入相同
    
    示例:
        >>> aug = DualViewAugmentation(noise_std=0.1, mask_ratio=0.15)
        >>> x = torch.randn(32, 1, 2048)  # (Batch, Channels, Length)
        >>> view_a, view_b = aug(x)
        >>> # view_a: 时域加噪结果
        >>> # view_b: 频域掩码结果
    """
    
    def __init__(
        self,
        noise_std: float = 0.1,
        mask_ratio: float = 0.15,
        mask_ratio_min: float = 0.10,
        mask_ratio_max: float = 0.20,
        random_mask_ratio: bool = True,
    ):
        """
        初始化双视图增强器
        
        参数:
            noise_std: 高斯噪声的标准差（默认: 0.1）
            mask_ratio: 频域掩码的比例（默认: 0.15，即 15%）
            mask_ratio_min: 随机掩码比例的最小值（默认: 0.10）
            mask_ratio_max: 随机掩码比例的最大值（默认: 0.20）
            random_mask_ratio: 是否随机化掩码比例（默认: True）
        """
        super(DualViewAugmentation, self).__init__()
        
        self.noise_std = noise_std
        self.mask_ratio = mask_ratio
        self.mask_ratio_min = mask_ratio_min
        self.mask_ratio_max = mask_ratio_max
        self.random_mask_ratio = random_mask_ratio
        
        # 验证参数
        if not (0.0 < mask_ratio_min < mask_ratio_max <= 1.0):
            raise ValueError(
                f"掩码比例范围无效: mask_ratio_min={mask_ratio_min}, "
                f"mask_ratio_max={mask_ratio_max}，应在 (0, 1] 范围内且 min < max"
            )
        if noise_std < 0:
            raise ValueError(f"噪声标准差必须非负，得到: {noise_std}")
    
    def apply_time_noise(self, x: torch.Tensor) -> torch.Tensor:
        """
        应用时域高斯噪声增强
        
        在原始信号上添加随机高斯噪声，模拟工业环境中的传感器噪声干扰。
        噪声强度由 noise_std 控制。
        
        参数:
            x: 输入信号张量，形状为 (Batch, 1, Length)
        
        返回:
            增强后的信号，形状与输入相同
        """
        if self.noise_std == 0.0:
            return x
        
        # 生成与输入形状相同的随机高斯噪声
        noise = torch.randn_like(x) * self.noise_std
        
        # 将噪声添加到原始信号
        x_noisy = x + noise
        
        return x_noisy
    
    def apply_freq_mask(self, x: torch.Tensor) -> torch.Tensor:
        """
        应用频域掩码增强
        
        将信号从时域转换到频域，随机掩码掉一部分频率系数，然后转回时域。
        这模拟了传感器失真或关键频率特征丢失的情况。
        
        步骤:
        1. 使用 FFT 将信号转换到频域
        2. 随机生成掩码，将 10%~20% 的频率系数置为 0
        3. 使用 IFFT 转回时域
        
        参数:
            x: 输入信号张量，形状为 (Batch, 1, Length)
        
        返回:
            增强后的信号，形状与输入相同
        """
        batch_size, channels, length = x.shape
        
        # 确定掩码比例
        if self.random_mask_ratio:
            # 在 [mask_ratio_min, mask_ratio_max] 范围内随机选择
            current_mask_ratio = torch.empty(1, device=x.device).uniform_(
                self.mask_ratio_min, self.mask_ratio_max
            ).item()
        else:
            current_mask_ratio = self.mask_ratio
        
        # 步骤 1: 转换到频域
        # 使用 rfft 进行实数 FFT（只保留正频率部分，更高效）
        # 输入: (Batch, 1, Length) -> 输出: (Batch, 1, Length//2 + 1) 复数
        x_freq = torch.fft.rfft(x, dim=-1)
        
        # 获取频域表示的频率数量
        num_freqs = x_freq.shape[-1]
        
        # 步骤 2: 生成随机掩码
        # 计算需要掩码的频率数量
        num_masked = int(num_freqs * current_mask_ratio)
        
        # 为每个样本随机选择要掩码的频率位置
        # 创建掩码张量，形状与 x_freq 相同
        mask = torch.ones_like(x_freq, dtype=torch.float32)
        
        for b in range(batch_size):
            # 随机选择要掩码的频率索引
            masked_indices = torch.randperm(num_freqs, device=x.device)[:num_masked]
            
            # 将选中的频率系数置为 0
            # 注意: x_freq 是复数，需要同时掩码实部和虚部
            mask[b, :, masked_indices] = 0.0
        
        # 应用掩码（复数乘法）
        x_freq_masked = x_freq * mask
        
        # 步骤 3: 转换回时域
        # 使用 irfft 进行逆实数 FFT
        # 输入: (Batch, 1, Length//2 + 1) 复数 -> 输出: (Batch, 1, Length)
        x_masked = torch.fft.irfft(x_freq_masked, n=length, dim=-1)
        
        return x_masked
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        前向传播：生成双视图增强
        
        对输入信号同时应用时域加噪和频域掩码，生成两个不同的增强视图。
        这两个视图用于训练模型的一致性，使其对同一信号的不同增强版本
        产生相似的预测。
        
        参数:
            x: 输入信号张量，形状为 (Batch, 1, Length)
        
        返回:
            元组 (view_a, view_b):
                - view_a: 时域加噪结果，形状为 (Batch, 1, Length)
                - view_b: 频域掩码结果，形状为 (Batch, 1, Length)
        """
        # 视图 A: 时域加噪
        view_a = self.apply_time_noise(x)
        
        # 视图 B: 频域掩码
        view_b = self.apply_freq_mask(x)
        
        return view_a, view_b
    
    def __call__(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """调用 forward 方法的别名，保持 API 一致性"""
        return self.forward(x)


class TimeDomainAugmentation(nn.Module):
    """
    仅时域增强（用于对比或简化场景）
    
    只应用时域高斯噪声，不进行频域操作。
    """
    
    def __init__(self, noise_std: float = 0.1):
        """
        初始化时域增强器
        
        参数:
            noise_std: 高斯噪声的标准差
        """
        super(TimeDomainAugmentation, self).__init__()
        self.noise_std = noise_std
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        应用时域噪声
        
        参数:
            x: 输入信号，形状为 (Batch, 1, Length)
        
        返回:
            增强后的信号
        """
        if self.noise_std == 0.0:
            return x
        
        noise = torch.randn_like(x) * self.noise_std
        return x + noise


class FrequencyDomainAugmentation(nn.Module):
    """
    仅频域增强（用于对比或简化场景）
    
    只应用频域掩码，不进行时域操作。
    """
    
    def __init__(
        self,
        mask_ratio: float = 0.15,
        mask_ratio_min: float = 0.10,
        mask_ratio_max: float = 0.20,
        random_mask_ratio: bool = True,
    ):
        """
        初始化频域增强器
        
        参数:
            mask_ratio: 掩码比例
            mask_ratio_min: 最小掩码比例
            mask_ratio_max: 最大掩码比例
            random_mask_ratio: 是否随机化掩码比例
        """
        super(FrequencyDomainAugmentation, self).__init__()
        self.mask_ratio = mask_ratio
        self.mask_ratio_min = mask_ratio_min
        self.mask_ratio_max = mask_ratio_max
        self.random_mask_ratio = random_mask_ratio
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        应用频域掩码
        
        参数:
            x: 输入信号，形状为 (Batch, 1, Length)
        
        返回:
            增强后的信号
        """
        batch_size, channels, length = x.shape
        
        # 确定掩码比例
        if self.random_mask_ratio:
            current_mask_ratio = torch.empty(1, device=x.device).uniform_(
                self.mask_ratio_min, self.mask_ratio_max
            ).item()
        else:
            current_mask_ratio = self.mask_ratio
        
        # 转换到频域
        x_freq = torch.fft.rfft(x, dim=-1)
        num_freqs = x_freq.shape[-1]
        
        # 生成掩码
        num_masked = int(num_freqs * current_mask_ratio)
        mask = torch.ones_like(x_freq, dtype=torch.float32)
        
        for b in range(batch_size):
            masked_indices = torch.randperm(num_freqs, device=x.device)[:num_masked]
            mask[b, :, masked_indices] = 0.0
        
        # 应用掩码并转回时域
        x_freq_masked = x_freq * mask
        x_masked = torch.fft.irfft(x_freq_masked, n=length, dim=-1)
        
        return x_masked
