"""
测试时适应的记忆库模块

本模块实现了来自 RoTTA 论文的 CSTU（基于类别平衡、时效性和不确定性的采样）
记忆库策略。

参考:
    Yuan et al., "Robust Test-Time Adaptation in Dynamic Scenarios", CVPR 2023
    https://github.com/BIT-DA/RoTTA
"""

import math
from typing import List, Tuple, Optional, Any

import torch


class MemoryItem:
    """
    记忆库中的单个项目
    
    属性:
        data: 存储的数据（例如，表示样本的张量）
        uncertainty: 模型对此样本预测的不确定性/熵
        age: 自添加此项目以来经过的时间步数
    """
    
    def __init__(self, data: Any = None, uncertainty: float = 0.0, age: int = 0):
        """
        初始化记忆项
        
        参数:
            data: 要存储的数据（通常是张量）
            uncertainty: 此样本的不确定性分数（例如，熵）
            age: 此项目的初始年龄（默认: 0）
        """
        self.data = data
        self.uncertainty = uncertainty
        self.age = age

    def increase_age(self) -> None:
        """如果此项目不为空，则将其年龄增加 1"""
        if not self.empty():
            self.age += 1

    def get_data(self) -> Tuple[Any, float, int]:
        """
        获取此项目的所有属性
        
        返回:
            元组 (data, uncertainty, age)
        """
        return self.data, self.uncertainty, self.age

    def empty(self) -> bool:
        """检查此项目是否为空（占位符）"""
        return self.data is None or self.data == "empty"
    
    def __repr__(self) -> str:
        return f"MemoryItem(uncertainty={self.uncertainty:.4f}, age={self.age}, empty={self.empty()})"


class CSTU:
    """
    基于类别平衡、时效性和不确定性的采样 (CSTU) 记忆库
    
    此记忆库维护一个固定容量的缓冲区，具有以下特性:
    1. 在类别之间平衡样本（类别平衡）
    2. 优先考虑较新的样本（时效性）
    3. 优先考虑低不确定性/高置信度样本（不确定性）
    
    用于驱逐的启发式分数为:
        score = lambda_t * sigmoid(age/capacity) + lambda_u * uncertainty/log(num_class)
    
    分数越高表示应优先驱逐的样本。
    
    属性:
        capacity: 记忆库中的最大样本数
        num_class: 分类任务中的类别数
        lambda_t: 启发式分数中时效性项的权重
        lambda_u: 启发式分数中不确定性项的权重
    """
    
    def __init__(
        self, 
        capacity: int, 
        num_class: int, 
        lambda_t: float = 1.0, 
        lambda_u: float = 1.0
    ):
        """
        初始化 CSTU 记忆库
        
        参数:
            capacity: 要存储的最大总样本数
            num_class: 用于类别平衡采样的类别数
            lambda_t: 启发式分数中时效性的权重（默认: 1.0）
            lambda_u: 启发式分数中不确定性的权重（默认: 1.0）
        """
        self.capacity = capacity
        self.num_class = num_class
        self.per_class = self.capacity / self.num_class
        self.lambda_t = lambda_t
        self.lambda_u = lambda_u

        # 初始化空存储：每个类别一个列表
        self.data: List[List[MemoryItem]] = [[] for _ in range(self.num_class)]

    def get_occupancy(self) -> int:
        """
        获取记忆库中当前的样本总数
        
        返回:
            存储的样本总数
        """
        occupancy = 0
        for data_per_cls in self.data:
            occupancy += len(data_per_cls)
        return occupancy

    def per_class_dist(self) -> List[int]:
        """
        Get the number of samples stored per class.
        
        Returns:
            A list where index i contains the count of samples for class i.
        """
        per_class_occupied = [0] * self.num_class
        for cls, class_list in enumerate(self.data):
            per_class_occupied[cls] = len(class_list)
        return per_class_occupied

    def add_instance(self, instance: Tuple[Any, int, float]) -> bool:
        """
        Add a new instance to the memory bank.
        
        The instance may replace an existing sample if the memory is full,
        based on the heuristic score (older/more uncertain samples are evicted first).
        
        Args:
            instance: A tuple of (data, predicted_class, uncertainty).
                - data: The sample data (e.g., tensor).
                - predicted_class: The model's predicted class index.
                - uncertainty: The uncertainty/entropy of the prediction.
        
        Returns:
            True if the instance was added, False otherwise.
        """
        assert len(instance) == 3, "Instance must be a tuple of (data, prediction, uncertainty)"
        x, prediction, uncertainty = instance
        
        new_item = MemoryItem(data=x, uncertainty=uncertainty, age=0)
        new_score = self.heuristic_score(age=0, uncertainty=uncertainty)
        
        added = False
        if self.remove_instance(prediction, new_score):
            self.data[prediction].append(new_item)
            added = True
        
        # Increase age of all existing items
        self.add_age()
        return added

    def remove_instance(self, cls: int, score: float) -> bool:
        """
        Determine if we can add a new sample and remove an old one if necessary.
        
        Args:
            cls: The class of the new sample to be added.
            score: The heuristic score of the new sample.
        
        Returns:
            True if the new sample can be added (possibly after eviction), False otherwise.
        """
        class_list = self.data[cls]
        class_occupied = len(class_list)
        all_occupancy = self.get_occupancy()
        
        if class_occupied < self.per_class:
            # This class has room
            if all_occupancy < self.capacity:
                # Total capacity not reached, just add
                return True
            else:
                # Total capacity reached, evict from majority classes
                majority_classes = self.get_majority_classes()
                # 修复：如果新类别样本很少，强制从多数类别驱逐
                per_class_dist = self.per_class_dist()
                if per_class_dist[cls] < self.per_class * 0.5:  # 新类别样本少于一半配额
                    # 强制驱逐：即使新样本 score 较高，也要为新类别腾出空间
                    return self.remove_from_classes(majority_classes, score, force_evict=True)
                return self.remove_from_classes(majority_classes, score)
        else:
            # This class is full, try to evict from this class
            return self.remove_from_classes([cls], score)

    def remove_from_classes(self, classes: List[int], score_base: float, force_evict: bool = False) -> bool:
        """
        Find and remove the sample with the highest score from the given classes.
        
        Only removes if the found sample has a higher score than score_base,
        ensuring we only evict samples that are "worse" than the incoming one.
        
        Args:
            classes: List of class indices to consider for eviction.
            score_base: The score of the incoming sample.
            force_evict: If True, always evict the worst sample even if score_base is higher.
                        This is used to ensure class balance when a minority class needs space.
        
        Returns:
            True if a sample was evicted (or classes were empty), False otherwise.
        """
        max_class: Optional[int] = None
        max_index: Optional[int] = None
        max_score: Optional[float] = None
        
        for cls in classes:
            for idx, item in enumerate(self.data[cls]):
                uncertainty = item.uncertainty
                age = item.age
                score = self.heuristic_score(age=age, uncertainty=uncertainty)
                if max_score is None or score >= max_score:
                    max_score = score
                    max_index = idx
                    max_class = cls

        if max_class is not None and max_index is not None and max_score is not None:
            # 修复：如果 force_evict=True，强制驱逐最差的样本（为新类别腾出空间）
            if force_evict or max_score > score_base:
                self.data[max_class].pop(max_index)
                return True
            else:
                return False
        else:
            # No samples in the given classes, can add freely
            return True

    def get_majority_classes(self) -> List[int]:
        """
        Get the class indices that have the most samples.
        
        Returns:
            List of class indices with the maximum sample count.
        """
        per_class_dist = self.per_class_dist()
        max_occupied = max(per_class_dist)
        classes = []
        for i, occupied in enumerate(per_class_dist):
            if occupied == max_occupied:
                classes.append(i)
        return classes

    def heuristic_score(self, age: int, uncertainty: float) -> float:
        """
        计算样本的启发式分数
        
        分数越高表示应优先驱逐的样本:
        - 较旧的样本具有更高的分数（时效性）
        - 更不确定的样本具有更高的分数（不确定性）
        
        公式:
            score = lambda_t * sigmoid(age/capacity) + lambda_u * uncertainty/log(num_class)
        
        参数:
            age: 样本的年龄（自添加以来的时间步数）
            uncertainty: 样本的不确定性/熵
        
        返回:
            启发式分数
        """
        timeliness_term = self.lambda_t * (1 / (1 + math.exp(-age / self.capacity)))
        uncertainty_term = self.lambda_u * uncertainty / math.log(self.num_class)
        return timeliness_term + uncertainty_term

    def add_age(self) -> None:
        """Increment the age of all items in the memory bank."""
        for class_list in self.data:
            for item in class_list:
                item.increase_age()

    def get_memory(self) -> Tuple[List[Any], List[float]]:
        """
        Retrieve all data and normalized ages from the memory bank.
        
        Returns:
            A tuple of (data_list, normalized_age_list):
                - data_list: List of all stored data items.
                - normalized_age_list: List of ages normalized by capacity (0 to 1+).
        """
        tmp_data = []
        tmp_age = []

        for class_list in self.data:
            for item in class_list:
                tmp_data.append(item.data)
                tmp_age.append(item.age)

        # Normalize ages by capacity
        tmp_age = [x / self.capacity for x in tmp_age]

        return tmp_data, tmp_age
    
    def get_memory_as_batch(self) -> Tuple[Optional[torch.Tensor], List[float]]:
        """
        Retrieve memory data as a stacked tensor batch.
        
        Returns:
            A tuple of (batch_tensor, normalized_age_list):
                - batch_tensor: Stacked tensor of all data, or None if empty.
                - normalized_age_list: List of ages normalized by capacity.
        """
        data_list, ages = self.get_memory()
        if len(data_list) == 0:
            return None, []
        
        # 如果它们是 torch 张量，则堆叠张量
        if isinstance(data_list[0], torch.Tensor):
            batch = torch.stack(data_list)
        else:
            batch = data_list  # type: ignore
        
        return batch, ages

    def clear(self) -> None:
        """清除记忆库中的所有项目"""
        self.data = [[] for _ in range(self.num_class)]
    
    def __repr__(self) -> str:
        """返回记忆库状态的字符串表示"""
        occupancy = self.get_occupancy()
        dist = self.per_class_dist()
        return (
            f"CSTU Memory Bank(\n"
            f"  capacity={self.capacity}, num_class={self.num_class},\n"
            f"  lambda_t={self.lambda_t}, lambda_u={self.lambda_u},\n"
            f"  occupancy={occupancy}/{self.capacity} ({100*occupancy/self.capacity:.1f}%),\n"
            f"  per_class_dist={dist}\n"
            f")"
        )
    
    def __len__(self) -> int:
        """返回记忆库中当前的项目数"""
        return self.get_occupancy()
