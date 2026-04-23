import torch
from torch.utils.data import DataLoader, Dataset, Sampler
import numpy as np

# 假设这两个数据集已经定义好
# db_train_subset: 原始数据集
# syn_train: 合成数据集

class BalancedBatchSampler(Sampler):
    def __init__(self, dataset_a, dataset_b, batch_size, shuffle=True):
        """
        Args:
            dataset_a: 第一个数据集 (例如 db_train_subset)
            dataset_b: 第二个数据集 (例如 syn_train)
            batch_size: 每个批次的大小
            shuffle: 是否打乱数据
        """
        self.dataset_a = dataset_a
        self.dataset_b = dataset_b
        self.batch_size = batch_size
        self.shuffle = shuffle
        
        # 获取数据集的大小
        self.len_a = len(dataset_a)
        self.len_b = len(dataset_b)
        
        # 计算每个批次中来自两个数据集的样本数
        self.batch_size_a = self.batch_size // 2
        self.batch_size_b = self.batch_size - self.batch_size_a  # 保证总和为 batch_size
        
        # 创建索引
        self.indices_a = np.arange(self.len_a)
        self.indices_b = np.arange(self.len_b)
        
        if self.shuffle:
            np.random.shuffle(self.indices_a)
            np.random.shuffle(self.indices_b)
        
    def __iter__(self):
        # 用于生成平衡批次的索引
        a_idx = 0
        b_idx = 0
        
        while a_idx < self.len_a and b_idx < self.len_b:
            # 从数据集 A 和 B 中分别取样
            batch_a = self.indices_a[a_idx:a_idx + self.batch_size_a]
            batch_b = self.indices_b[b_idx:b_idx + self.batch_size_b]
            
            # 更新索引
            a_idx += self.batch_size_a
            b_idx += self.batch_size_b
            
            # 合并 A 和 B 的批次
            yield np.concatenate([batch_a, batch_b])
        
        # 如果还有剩余的样本（不满足完整批次的情况），可以继续采样
        if a_idx < self.len_a:
            yield self.indices_a[a_idx:]
        if b_idx < self.len_b:
            yield self.indices_b[b_idx:]

    def __len__(self):
        # 每个数据集的批次数量
        return min(self.len_a // self.batch_size_a, self.len_b // self.batch_size_b)


# # 假设你有两个数据集 db_train_subset 和 syn_train
# # db_train_subset = Dataset(...)
# # syn_train = Dataset(...)

# # 假设我们有两个数据集 db_train_subset 和 syn_train
# db_train_subset = [i for i in range(100)]  # 模拟数据集
# syn_train = [i for i in range(50)]  # 模拟数据集

# # 创建平衡采样器
# balanced_sampler = BalancedBatchSampler(
#     dataset_a=db_train_subset,
#     dataset_b=syn_train,
#     batch_size=16,
#     shuffle=True
# )

# # 创建数据加载器
# train_loader = DataLoader(
#     db_train_subset + syn_train,  # 将两个数据集合并成一个大数据集
#     batch_sampler=balanced_sampler,  # 使用自定义的 batch sampler
#     num_workers=4
# )

# # 测试加载器
# for batch in train_loader:
#     print(batch)
