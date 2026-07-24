import torch
import torch.nn.functional as F
import numpy as np
from torch_geometric.loader import DataLoader
from torch_geometric.datasets import TUDataset
from torch.utils.data import Subset
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score
import os
from copy import deepcopy

def get_train_val_test_loaders(dataset, train_idx, val_idx, test_idx, batch_size=64):
    """返回 train / val / test 三个 DataLoader"""
    train_loader = DataLoader(Subset(dataset, train_idx), batch_size=batch_size, shuffle=True)
    val_loader   = DataLoader(Subset(dataset, val_idx),   batch_size=batch_size, shuffle=False)
    test_loader  = DataLoader(Subset(dataset, test_idx),  batch_size=batch_size, shuffle=False)
    return train_loader, val_loader, test_loader