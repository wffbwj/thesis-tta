"""
PU数据集加载模块

本模块定义了 PUDataset 类，用于加载和处理PU轴承故障诊断数据集。
数据集文件格式为 .mat 文件，包含不同工况和故障类型的振动信号数据。

参考代码来源: references/DtCC_TTA_MFD-main/Dataset/PU.py
数据格式发现: 通过 inspect_mat.py 分析，振动信号在 Y.Data 字段中
"""

import os
from pathlib import Path
from typing import Tuple, Optional, List
from glob import glob
import numpy as np
import torch
from torch.utils.data import Dataset
from scipy.io import loadmat


# 常量定义（硬编码）
SIGNAL_SIZE = 4096  # 窗口大小（覆盖 >1.5 个旋转周期，N15 工况需要 2560 点）
STRIDE = 1024  # 滑动窗口步长（增加样本量，保证总样本数 >3000）
FFT_SIZE = 2048  # FFT后保留的频率点数（window_size // 2）
CONDITIONS = ["N15_M07_F10", "N15_M01_F10", "N15_M07_F04"]  # 三种工况
CLASS_CODES = ['KA04', 'KA15', 'KA16', 'KA22', 'KA30', 'KB23', 'KB24', 'KB27', 'KI14', 'KI17', 'KI21']  # 11种故障类型
NUM_CLASSES = len(CLASS_CODES)  # 11个类别


def _load_data_from_mat(filename: str, input_kind: str = 'time') -> List[np.ndarray]:
    """
    从 .mat 文件中加载并处理振动信号数据
    
    根据 inspect_mat.py 的发现，数据路径为: struct['Y'][0, 0]['Data'][0, 0]
    
    参数:
        filename (str): .mat 文件路径
        input_kind (str): 输入类型，'fft' 表示使用FFT频谱，'time' 表示使用原始信号
    
    返回:
        List[np.ndarray]: 处理后的数据列表，每个元素形状为 (1, sequence_length)
            - 如果 input_kind='fft': sequence_length=2048
            - 如果 input_kind='time': sequence_length=4096
    
    异常:
        FileNotFoundError: 如果文件不存在
        KeyError: 如果MAT文件中没有期望的键或字段
        ValueError: 如果数据格式不正确
    """
    if not os.path.exists(filename):
        raise FileNotFoundError(f"文件不存在: {filename}")
    
    # 1. 加载MAT文件
    mat_data = loadmat(filename)
    
    # 2. 获取主键（文件名，去掉.mat后缀）
    file_stem = Path(filename).stem
    if file_stem not in mat_data:
        # 尝试查找其他可能的键（排除MATLAB内部变量）
        available_keys = [k for k in mat_data.keys() if not k.startswith('__')]
        if not available_keys:
            raise KeyError(f"MAT文件中没有找到数据变量。文件: {filename}")
        # 使用第一个可用的键
        file_stem = available_keys[0]
        print(f"警告: 使用键 '{file_stem}' 而不是文件名 '{Path(filename).stem}'")
    
    # 3. 提取结构化数组
    struct = mat_data[file_stem]
    
    # 4. 按照 inspect_mat.py 的发现提取振动信号
    # 路径: struct['Y'][0, 0]['Data'][0, 0]
    try:
        raw_signal = struct['Y'][0, 0]['Data'][0, 0]
    except (KeyError, IndexError, TypeError) as e:
        # 如果新路径失败，尝试参考代码的路径
        try:
            raw_signal = struct[0][0][2][0][6][2]
            print(f"警告: 使用参考代码路径提取数据: {filename}")
        except (IndexError, TypeError):
            raise ValueError(
                f"无法从MAT文件中提取振动信号数据。文件: {filename}\n"
                f"尝试的路径: struct['Y'][0, 0]['Data'][0, 0] 和 struct[0][0][2][0][6][2]\n"
                f"错误: {str(e)}"
            )
    
    # 5. 展平为一维数组
    raw_signal = raw_signal.flatten()
    
    # 6. 滑动窗口切分信号
    data_windows = []
    start, end = 0, SIGNAL_SIZE
    
    while end <= raw_signal.shape[0]:
        window = raw_signal[start:end]
        
        # 7. 根据 input_kind 决定是否进行FFT变换
        if input_kind == 'fft':
            # FFT变换（严谨复刻参考代码）
            fft_result = np.fft.fft(window)
            fft_abs = np.abs(fft_result) / len(window)  # 归一化幅值
            fft_half = fft_abs[:FFT_SIZE]  # 只取前半部分（对称性）
            
            # Global Scaling: 使用固定标量缩放，保持相对能量差异
            # 移除 Instance Normalization，避免放大健康样本的背景噪声
            # 使用全局缩放因子，将数据缩放到合理范围
            GLOBAL_SCALE_FACTOR = 1000.0  # 根据数据集幅值范围调整
            normalized = fft_half / GLOBAL_SCALE_FACTOR
            # 裁剪到合理范围，防止异常值
            normalized = np.clip(normalized, -1.0, 1.0)
            
            # 重塑为 (1, 2048)
            window_data = normalized.reshape(1, FFT_SIZE)
        else:
            # 原始信号模式（时间域）
            # Global Scaling: 使用固定标量缩放，保持相对能量差异
            # 移除 Instance Normalization，避免放大健康样本的背景噪声
            # 使用全局缩放因子，将数据缩放到合理范围 [-1, 1]
            GLOBAL_SCALE_FACTOR = 1000.0  # 根据数据集幅值范围调整
            normalized = window / GLOBAL_SCALE_FACTOR
            # 裁剪到合理范围，防止异常值
            normalized = np.clip(normalized, -1.0, 1.0)
            
            # 重塑为 (1, 4096)
            window_data = normalized.reshape(1, SIGNAL_SIZE)
        
        data_windows.append(window_data)
        
        # 移动窗口（步长 STRIDE，增加样本量）
        start += STRIDE
        end += STRIDE
    
    return data_windows


def _find_mat_files(root: str, condition_name: str, fault_type: str) -> List[str]:
    """
    智能查找MAT文件，支持多种目录结构，使用glob匹配所有相关文件
    
    查找策略（按优先级）:
    1. root/工况名/*故障类型*.mat (如 root/N15_M07_F10/*KA04*.mat)
    2. root/*故障类型*.mat (扁平结构)
    3. root/故障类型/*工况名*故障类型*.mat (DtCC结构，如 root/KA04/*N15_M07_F10*KA04*.mat)
    
    参数:
        root (str): 数据根目录
        condition_name (str): 工况名称，如 "N15_M07_F10"
        fault_type (str): 故障类型，如 "KA04"
    
    返回:
        List[str]: 找到的所有文件路径列表，按文件名排序
    """
    found_files = []
    
    # 策略1: root/工况名/*故障类型*.mat
    pattern1 = os.path.join(root, condition_name, f"*{fault_type}*.mat")
    files1 = glob(pattern1)
    if files1:
        found_files.extend(sorted(files1))
        return found_files
    
    # 策略2: root/*故障类型*.mat (扁平结构)
    pattern2 = os.path.join(root, f"*{fault_type}*.mat")
    files2 = glob(pattern2)
    if files2:
        # 进一步过滤：只包含当前工况的文件
        filtered_files2 = [f for f in files2 if condition_name in os.path.basename(f)]
        if filtered_files2:
            found_files.extend(sorted(filtered_files2))
            return found_files
    
    # 策略3: root/故障类型/*工况名*故障类型*.mat (DtCC结构)
    pattern3 = os.path.join(root, fault_type, f"*{condition_name}*{fault_type}*.mat")
    files3 = glob(pattern3)
    if files3:
        found_files.extend(sorted(files3))
        return found_files
    
    # 如果都找不到，返回空列表
    return found_files


class PUDataset(Dataset):
    """
    PU轴承故障诊断数据集类
    
    用于加载和处理PU数据集的振动信号数据。支持按工况索引选择数据，
    并支持FFT频谱或原始时域信号两种输入模式。
    
    数据组织结构（支持多种）:
        策略1: root/工况名/文件名.mat
        策略2: root/文件名.mat (扁平)
        策略3: root/故障类型/文件名.mat (DtCC结构)
    
    属性:
        samples (torch.Tensor): 样本数据，形状为 [N, 1, sequence_length]
        labels (torch.Tensor): 标签数据，形状为 [N]
        num_samples (int): 数据集中的样本数量
    
    示例:
        >>> # 加载工况0的数据，使用FFT频谱
        >>> dataset = PUDataset(root='./data/PU', condition_idx=0, input_kind='fft')
        >>> sample, label = dataset[0]
        >>> print(sample.shape)  # torch.Size([1, 2048])
        >>> print(label)  # 标签值 (0-10)
    """
    
    def __init__(
        self, 
        root: str, 
        condition_idx: int, 
        input_kind: str = 'time',
        verbose: bool = True
    ):
        """
        初始化数据集
        
        参数:
            root (str): 数据集根目录路径
            condition_idx (int): 工况索引，0/1/2 对应三种工况
            input_kind (str): 输入类型，'fft' 表示FFT频谱，'time' 表示原始信号
            verbose (bool): 是否显示加载进度
        
        异常:
            ValueError: 如果 condition_idx 不在 [0, 1, 2] 范围内
            FileNotFoundError: 如果数据根目录不存在
            ValueError: 如果未能加载任何数据
        """
        # 验证工况索引
        if condition_idx not in [0, 1, 2]:
            raise ValueError(f"condition_idx 必须在 [0, 1, 2] 范围内，当前值: {condition_idx}")
        
        self.root = root
        self.condition_idx = condition_idx
        self.condition_name = CONDITIONS[condition_idx]
        self.input_kind = input_kind
        self.verbose = verbose
        
        # 检查根目录是否存在
        if not os.path.exists(root):
            raise FileNotFoundError(
                f"数据根目录不存在: {root}\n"
                f"请确保PU数据集的 .mat 文件已放置在正确位置。"
            )
        
        # 加载所有数据
        all_data = []
        all_labels = []
        
        if self.verbose:
            print(f"正在加载PU数据集...")
            print(f"根目录: {root}")
            print(f"工况索引: {condition_idx} ({self.condition_name})")
            print(f"输入类型: {input_kind}")
            print(f"故障类型: {CLASS_CODES}")
        
        # 遍历所有故障类型
        found_file_count = 0
        missing_files = []
        
        for label, fault_type in enumerate(CLASS_CODES):
            # 智能查找所有相关文件（使用glob匹配）
            file_paths = _find_mat_files(root, self.condition_name, fault_type)
            
            if not file_paths:
                missing_files.append(fault_type)
                if self.verbose:
                    print(f"⚠️  未找到文件: {fault_type} (工况: {self.condition_name})")
                continue
            
            # 加载所有找到的文件
            fault_type_samples = 0
            for file_path in file_paths:
                try:
                    if self.verbose and len(file_paths) > 1:
                        print(f"加载: {fault_type} -> {os.path.basename(file_path)}")
                    
                    data_windows = _load_data_from_mat(file_path, input_kind=input_kind)
                    
                    # 为每个窗口分配标签
                    for window in data_windows:
                        all_data.append(window)
                        all_labels.append(label)
                    
                    fault_type_samples += len(data_windows)
                    found_file_count += 1
                    
                except Exception as e:
                    if self.verbose:
                        print(f"❌ 加载文件失败: {file_path}")
                        print(f"   错误: {str(e)}")
                    continue
            
            if self.verbose and fault_type_samples > 0:
                print(f"  ✅ {fault_type}: {len(file_paths)} 个文件, {fault_type_samples} 个样本")
        
        # 检查是否加载到数据
        if len(all_data) == 0:
            raise ValueError(
                f"未能加载任何数据。请检查:\n"
                f"1. 数据根目录是否正确: {root}\n"
                f"2. 文件命名是否符合规范: <工况>_<故障类型>_1.mat\n"
                f"3. 目录结构是否为以下之一:\n"
                f"   - {root}/<工况名>/<文件名>.mat\n"
                f"   - {root}/<文件名>.mat\n"
                f"   - {root}/<故障类型>/<文件名>.mat\n"
                f"缺失的文件: {missing_files}"
            )
        
        # 转换为 numpy 数组
        # all_data 中每个元素已经是 (1, sequence_length) 形状
        data_array = np.array(all_data)  # [N, 1, sequence_length]
        
        # 转换为 PyTorch Tensor
        self.samples = torch.from_numpy(data_array).float()  # float32
        self.labels = torch.from_numpy(np.array(all_labels)).long()  # int64
        
        # 记录数据集大小
        self.num_samples = len(self.samples)
        
        if self.verbose:
            print(f"\n✅ 数据加载完成:")
            print(f"   成功加载: {len(CLASS_CODES) - len(missing_files)}/{len(CLASS_CODES)} 个故障类型")
            print(f"   加载文件数: {found_file_count}")
            print(f"   总样本数: {self.num_samples}")
            print(f"   样本形状: {self.samples.shape}")
            print(f"   标签范围: {self.labels.min().item()} - {self.labels.max().item()}")
            if missing_files:
                print(f"   缺失文件: {missing_files}")
    
    def __len__(self) -> int:
        """
        返回数据集大小
        
        返回:
            int: 数据集中的样本数量
        """
        return self.num_samples
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        获取指定索引的样本和标签
        
        参数:
            idx (int): 样本索引
        
        返回:
            Tuple[torch.Tensor, torch.Tensor]: (sample, label) 元组
                - sample: 形状为 [1, sequence_length] 的样本数据，数据类型为 torch.float32
                    - 如果 input_kind='fft': sequence_length=2048
                    - 如果 input_kind='time': sequence_length=4096
                - label: 标签值 (0-10)，数据类型为 torch.long
        
        异常:
            IndexError: 如果索引超出范围
        """
        if idx < 0 or idx >= self.num_samples:
            raise IndexError(
                f"索引 {idx} 超出范围 [0, {self.num_samples - 1}]"
            )
        
        # 获取样本和标签
        sample = self.samples[idx]  # [1, sequence_length]
        label = self.labels[idx]     # scalar
        
        # 确保数据类型正确
        sample = sample.to(torch.float32)
        label = label.to(torch.long)
        
        return sample, label
    
    @staticmethod
    def get_num_classes() -> int:
        """
        返回数据集的类别数量
        
        返回:
            int: 类别数量，PU数据集有11种故障类型
        """
        return NUM_CLASSES
    
    @staticmethod
    def get_input_shape(input_kind: str = 'fft') -> Tuple[int, int]:
        """
        返回输入数据的形状
        
        参数:
            input_kind (str): 输入类型，'fft' 或 'time'
        
        返回:
            Tuple[int, int]: (channels, sequence_length)
                - 如果 input_kind='fft': (1, 2048)
                - 如果 input_kind='time': (1, 4096)
        """
        if input_kind == 'fft':
            return (1, FFT_SIZE)
        elif input_kind == 'time':
            return (1, SIGNAL_SIZE)
        else:
            raise ValueError(f"不支持的 input_kind: {input_kind}，应为 'fft' 或 'time'")


if __name__ == '__main__':
    # 测试代码
    print("=" * 80)
    print("PU数据集测试 - 验证全局缩放归一化")
    print("=" * 80)
    
    # 测试参数
    test_root = "my_project/data/PU"
    
    try:
        # 测试加载工况0的数据（时间域模式，默认）
        print("\n测试1: 加载工况0，时间域模式（默认）")
        print("-" * 80)
        dataset_time = PUDataset(
            root=test_root,
            condition_idx=0,
            input_kind='time',  # 默认使用时间域
            verbose=True
        )
        
        print(f"\n数据集信息:")
        print(f"  数据集大小: {len(dataset_time)}")
        print(f"  类别数量: {PUDataset.get_num_classes()}")
        print(f"  输入形状 (Time): {PUDataset.get_input_shape('time')}")
        
        # 测试获取样本并验证归一化效果
        if len(dataset_time) > 0:
            # 随机采样几个样本进行统计
            import random
            sample_indices = random.sample(range(len(dataset_time)), min(10, len(dataset_time)))
            
            all_mins = []
            all_maxs = []
            all_means = []
            all_stds = []
            
            for idx in sample_indices:
                sample, label = dataset_time[idx]
                all_mins.append(sample.min().item())
                all_maxs.append(sample.max().item())
                all_means.append(sample.mean().item())
                all_stds.append(sample.std().item())
            
            print(f"\n样本统计信息（基于 {len(sample_indices)} 个随机样本）:")
            print(f"  数值范围: [{min(all_mins):.6f}, {max(all_maxs):.6f}]")
            print(f"  均值范围: [{min(all_means):.6f}, {max(all_means):.6f}]")
            print(f"  标准差范围: [{min(all_stds):.6f}, {max(all_stds):.6f}]")
            
            # 验证数据是否在合理范围内（不应该爆炸或消失）
            if max(all_maxs) > 10.0 or min(all_mins) < -10.0:
                print(f"  ⚠️  警告: 数据范围超出预期，可能存在异常值")
            elif max(all_maxs) < 0.001 and min(all_mins) > -0.001:
                print(f"  ⚠️  警告: 数据范围过小，可能缩放过度")
            else:
                print(f"  ✅ 数据范围正常，未发现爆炸或消失问题")
            
            # 显示第一个样本的详细信息
            sample, label = dataset_time[0]
            print(f"\n第一个样本详细信息:")
            print(f"  样本形状: {sample.shape}")
            print(f"  样本类型: {sample.dtype}")
            print(f"  标签: {label.item()}, 类型: {label.dtype}")
            print(f"  数值范围: [{sample.min().item():.6f}, {sample.max().item():.6f}]")
            print(f"  均值: {sample.mean().item():.6f}, 标准差: {sample.std().item():.6f}")
        
        # 测试加载工况1的数据（时间域模式）
        print("\n\n测试2: 加载工况1，时间域模式")
        print("-" * 80)
        dataset_time2 = PUDataset(
            root=test_root,
            condition_idx=1,
            input_kind='time',
            verbose=True
        )
        
        print(f"\n数据集信息:")
        print(f"  数据集大小: {len(dataset_time2)}")
        print(f"  输入形状 (Time): {PUDataset.get_input_shape('time')}")
        
        if len(dataset_time2) > 0:
            sample, label = dataset_time2[0]
            print(f"\n样本信息:")
            print(f"  样本形状: {sample.shape}")
            print(f"  标签: {label.item()}")
            print(f"  数值范围: [{sample.min().item():.6f}, {sample.max().item():.6f}]")
            print(f"  均值: {sample.mean().item():.6f}, 标准差: {sample.std().item():.6f}")
        
        print("\n" + "=" * 80)
        print("✅ 所有测试通过！")
        print("=" * 80)
        
    except FileNotFoundError as e:
        print(f"\n❌ 错误: {e}")
        print("\n请确保:")
        print("1. 数据根目录路径正确")
        print("2. 目录结构为以下之一:")
        print("   - <root>/<工况名>/<文件名>.mat")
        print("   - <root>/<文件名>.mat")
        print("   - <root>/<故障类型>/<文件名>.mat")
    except Exception as e:
        print(f"\n❌ 错误: {e}")
        import traceback
        traceback.print_exc()
