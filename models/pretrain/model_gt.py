""" Graph Transformer. v2

"""


import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import TransformerConv, global_add_pool, global_mean_pool, global_max_pool
from torch_geometric.utils import to_dense_adj, mask_feature
from torch_geometric.data import Data, Batch
from torch_geometric.loader import DataLoader
from typing import Optional


import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import TransformerConv, global_add_pool, global_mean_pool, global_max_pool
from torch_geometric.utils import to_dense_adj, mask_feature
from torch_geometric.data import Data, Batch
from torch_geometric.loader import DataLoader
from typing import Optional


class GraphTransformerEncoder(nn.Module):
    def __init__(
        self, 
        in_channels: int, 
        hidden_channels: int = 256, 
        num_layers: int = 6,
        num_heads: int = 8, 
        dropout: float = 0.1
    ):
        super().__init__()
        self.node_emb = nn.Linear(in_channels, hidden_channels)
        self.layers = nn.ModuleList([
            TransformerConv(hidden_channels, hidden_channels // num_heads, heads=num_heads,
                            dropout=dropout, concat=True, beta=True)
            for _ in range(num_layers)
        ])
        self.norm_layers = nn.ModuleList([nn.LayerNorm(hidden_channels) for _ in range(num_layers)])
        self.dropout = dropout

    def forward(self, x, edge_index, return_attention: bool = False):
        x = self.node_emb(x)
        attns = []
        for layer, norm in zip(self.layers, self.norm_layers):
            x_new, attn = layer(x, edge_index, return_attention_weights=True)
            x = norm(x_new + x)          # residual + LN
            x = F.dropout(x, p=self.dropout, training=self.training)
            if return_attention:
                attns.append(attn)
        return x, attns
    

def mask_nodes(x, mask=0.75):
    """随机 mask 节点特征，返回 mask 后的特征和 mask 标记"""
    num_nodes = x.size(0)
    perm = torch.randperm(num_nodes, device=x.device)
    num_mask_nodes = int(mask * num_nodes)

    # 被 mask 的节点全部置为 0（或者可学习 mask token）
    masked_x = x.clone()
    mask = torch.zeros(num_nodes, dtype=torch.bool, device=x.device)
    mask[perm[:num_mask_nodes]] = True
    masked_x[mask] = 0.0

    return masked_x, mask, perm

