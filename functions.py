from typing import Sequence
import random
from torch.utils.data import Dataset
import torch
import torchvision.transforms.functional as TF
from collections import OrderedDict
import torchvision.transforms as T 
import numpy as np
import math


TRAIN_BATCH_SIZE = 128
LEARNING_RATE = 0.0001
EPOCHS = 300



# --- 1D 生理信号数据增强 ---
class AddGaussianNoise(object):
    """
    添加高斯噪声
    输入: Tensor (C, L) 或 (L)
    作用: 模拟生理信号采集中的电子噪声，提高模型对噪声的鲁棒性
    """
    def __init__(self, mean=0., std=0.01):
        self.std = std
        self.mean = mean
        
    def __call__(self, tensor):
        return tensor + torch.randn(tensor.size()) * self.std + self.mean
class RandomScale(object):
    """
    随机幅度缩放
    输入: Tensor
    作用: 模拟不同设备或个体差异导致的信号幅度（电压）变化
    """
    def __init__(self, scale_range=(0.9, 1.1)):
        self.scale_range = scale_range

    def __call__(self, tensor):
        scale = np.random.uniform(self.scale_range[0], self.scale_range[1])
        return tensor * scale
    
transform = T.Compose([
    # 50% 概率添加噪声
    T.RandomApply([AddGaussianNoise(std=0.05)], p=0.5),
    # 50% 概率进行幅度缩放 (0.9倍 到 1.1倍之间)
    T.RandomApply([RandomScale(scale_range=(0.9, 1.1))], p=0.5),
])

class MyDataset(Dataset):
    def __init__(self, data, targets, transform=None):
        self.data = data
        self.targets = torch.LongTensor(targets)
        self.transform = transform
        
    def __getitem__(self, index):
        x = self.data[index]
        y = self.targets[index]
        
        if self.transform:
            if np.random.uniform() > .5:
                x = self.transform(x)
        
        return x, y
    
    def __len__(self):
        return len(self.data)
