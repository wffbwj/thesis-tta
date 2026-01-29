"""
癫痫数据集加载模块

本模块定义了 EpilepsyDataset 类，用于加载和处理癫痫检测数据集。
数据集文件格式为 .pt 文件，包含样本和标签信息。
"""

import os
from typing import Tuple
import torch
from torch.utils.data import Dataset


class EpilepsyDataset(Dataset):
    """
    癫痫数据集类
    
    用于加载和处理癫痫检测数据。数据文件为 .pt 格式的 PyTorch 文件，
    包含 'samples' 和 'labels' 两个键。
    
    属性:
        samples (torch.Tensor): 样本数据，形状为 [N, 1, 178]
        labels (torch.Tensor): 标签数据，形状为 [N]
    
    示例:
        >>> dataset = EpilepsyDataset(data_path='path/to/data.pt')
        >>> sample, label = dataset[0]
        >>> print(sample.shape)  # torch.Size([1, 178])
        >>> print(label)  # 标签值
    """
    
    def __init__(self, data_path: str):
        """
        初始化数据集
        
        参数:
            data_path (str): 数据文件路径，应为 .pt 格式的 PyTorch 文件
        
        异常:
            FileNotFoundError: 如果指定的文件路径不存在
            ValueError: 如果文件格式不正确或缺少必需的键
        """
        # 检查文件是否存在
        if not os.path.exists(data_path):
            raise FileNotFoundError(f"数据文件不存在: {data_path}")
        
        # 检查文件扩展名
        if not data_path.endswith('.pt'):
            raise ValueError(f"数据文件必须是 .pt 格式，当前文件: {data_path}")
        
        # 加载数据文件
        try:
            data = torch.load(data_path, map_location='cpu')
        except Exception as e:
            raise ValueError(f"无法加载数据文件 {data_path}: {str(e)}")
        
        # 验证数据结构
        if not isinstance(data, dict):
            raise ValueError(f"数据文件应包含字典，但得到类型: {type(data)}")
        
        # 检查必需的键
        if 'samples' not in data:
            raise ValueError("数据字典中缺少 'samples' 键")
        if 'labels' not in data:
            raise ValueError("数据字典中缺少 'labels' 键")
        
        # 提取样本和标签
        self.samples = data['samples']
        self.labels = data['labels']
        
        # 验证数据形状
        if not isinstance(self.samples, torch.Tensor):
            self.samples = torch.tensor(self.samples)
        if not isinstance(self.labels, torch.Tensor):
            self.labels = torch.tensor(self.labels)
        
        # 检查样本形状是否为 [N, 1, 178]
        if len(self.samples.shape) != 3:
            raise ValueError(
                f"样本形状应为 [N, 1, 178]，但得到: {self.samples.shape}"
            )
        if self.samples.shape[1] != 1 or self.samples.shape[2] != 178:
            raise ValueError(
                f"样本的第二和第三维度应为 (1, 178)，但得到: "
                f"({self.samples.shape[1]}, {self.samples.shape[2]})"
            )
        
        # 检查标签形状是否为 [N]
        if len(self.labels.shape) != 1:
            raise ValueError(
                f"标签形状应为 [N]，但得到: {self.labels.shape}"
            )
        
        # 检查样本和标签的数量是否一致
        if self.samples.shape[0] != self.labels.shape[0]:
            raise ValueError(
                f"样本数量 ({self.samples.shape[0]}) 与标签数量 "
                f"({self.labels.shape[0]}) 不匹配"
            )
        
        # 记录数据集大小
        self.num_samples = self.samples.shape[0]
    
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
                - sample: 形状为 [1, 178] 的样本数据，数据类型为 torch.float32
                - label: 标签值，数据类型为 torch.long
        
        异常:
            IndexError: 如果索引超出范围
        """
        if idx < 0 or idx >= self.num_samples:
            raise IndexError(
                f"索引 {idx} 超出范围 [0, {self.num_samples - 1}]"
            )
        
        # 获取样本和标签
        sample = self.samples[idx]
        label = self.labels[idx]
        
        # 转换数据类型
        # sample 转为 float32
        sample = sample.to(torch.float32)
        # label 转为 long (int64)
        label = label.to(torch.long)
        
        return sample, label
