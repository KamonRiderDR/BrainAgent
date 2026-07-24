
import copy

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import TransformerConv, global_add_pool, global_mean_pool, global_max_pool
from torch_geometric.utils import to_dense_adj, mask_feature
from torch_geometric.data import Data, Batch
from torch_geometric.loader import DataLoader
from typing import Optional


from .model_gt import GraphTransformerEncoder, mask_nodes
from .pos_embed import *


POOLINGS = {
    "sum": global_add_pool,
    "mean": global_mean_pool,
    "max": global_max_pool
}


class GFM(nn.Module):
    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 256,
        pe_type: str = "rwse",
        dim_pe: int = 32,
        decoder_dim: int = 512,
        num_layers: int = 6,
        mask_rate: float = 0.75,
        edge_drop_rate: float = 0.2,
        alpha: float = 0.5,
        temperature: float = 0.2,
        num_heads: int = 8,
        dropout: float = 0.1
    ):
        super(GFM, self).__init__()

        self.pe_type = pe_type
        self.dim_pe = dim_pe
        self.input_dim = in_channels
        self.hidden_dim = hidden_channels
        self.num_layers = num_layers
        self.mask_rate = mask_rate
        self.edge_drop_rate = edge_drop_rate
        self.alpha = alpha
        self.temperature = temperature
        self.dropout = dropout
        self.num_heads = num_heads

        #* input_dim <= num_features + pos_embed
        # total_in_channels = in_channels + (dim_pe if pe_type != "none" else 0)
        total_in_channels = in_channels + (in_channels if pe_type != "none" else 0)

        #* learnable pe projection (PE)
        if pe_type != "none":
            self.pe_proj = nn.Linear(dim_pe, in_channels)
            self.pe_norm = nn.BatchNorm1d(in_channels)
            self.pe_dropout = nn.Dropout(0.1)

        #* add pos encoding
        if pe_type == "rwse":
            self.pe_encoder = RWSE(dim_pe=dim_pe, max_steps=32)
        elif pe_type == "lap":
            self.pe_encoder = LapPE(dim_pe=dim_pe)
        else:
            self.pe_encoder = None

        #* Encoder
        self.encoder = GraphTransformerEncoder(
            total_in_channels, hidden_channels, self.num_layers, self.num_heads, self.dropout
        )

        #* Decoder
        # mae head 
        self.fc1 = nn.Linear(hidden_channels, decoder_dim)
        self.decoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=decoder_dim, nhead=8, batch_first=True),
            num_layers=self.num_layers // 2
        )
        self.decoder_head = nn.Linear(decoder_dim, in_channels)  # 只重建原始特征，不重建 PE

        # cl head
        self.proj = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels),
            nn.ELU(),
            nn.Linear(hidden_channels, hidden_channels)
        )

    def add_pos_embedding(self, x, edge_index, batch):
        if self.pe_encoder is None:
            return x

        device = x.device
        num_nodes = x.size(0)
        pe = self.pe_encoder(edge_index, num_nodes)           # (N, dim_pe)
        pe = self.pe_proj(pe)                                 # (N, hidden)
        pe = self.pe_norm(pe)
        pe = self.pe_dropout(pe)

        # IMPORTANT: 只把 PE 加到被 mask 的节点上
        _, mask, _ = mask_nodes(x, self.mask_rate)
        x = x.clone()
        x[mask] = 0  # 原始特征被 mask 的地方填 0
        x = torch.cat([x, pe], dim=-1) if self.pe_type != "none" else x
        return x

    def get_two_views(self, x, edge_index, batch):
        """
        返回两个增强视图：
        - 特征随机 mask（不同种子）
        - 边随机 dropout（不同种子）
        - 位置编码在 mask 位置注入
        """
        # View 1
        x1, mask1 = self.mask_feature(x, mask_rate=self.mask_rate)
        edge_index1 = self.random_edge_dropout(edge_index, p=self.edge_drop_rate)
        # View 2
        x2, mask2 = self.mask_feature(x, mask_rate=self.mask_rate)
        edge_index2 = self.random_edge_dropout(edge_index, p=self.edge_drop_rate)

        # 注入位置编码（只在被 mask 的位置加，保持未 mask 节点原始信息）
        if self.pe_encoder is not None:
            pe = self.pe_encoder(edge_index, batch=batch)           # (N, dim_pe)
            pe = self.pe_proj(pe)
            pe = self.pe_norm(pe)
            pe = self.pe_dropout(pe)

            # 只给被 mask 的节点加上 PE（经典 trick）
            x1 = x1 + pe * mask1.float().unsqueeze(-1)
            x2 = x2 + pe * mask2.float().unsqueeze(-1)
            
            # NOTE
            # Here I do not know why add first then concat, and I just follow GMAE's practice. (from Grok)
            x1 = torch.cat([x1, pe], dim=-1)
            x2 = torch.cat([x2, pe], dim=-1)
        else:
            # 如果不用 PE，至少把被 mask 的位置置 0
            x1 = x1 * (~mask1).float().unsqueeze(-1)
            x2 = x2 * (~mask2).float().unsqueeze(-1)

        return (x1, edge_index1, mask1), (x2, edge_index2, mask2)

    def mask_feature(self, x, mask_rate=0.75):
        """随机 mask 节点特征，返回 masked_x 和 mask 标记"""
        num_nodes = x.size(0)
        perm = torch.randperm(num_nodes, device=x.device)
        num_mask = int(mask_rate * num_nodes)

        mask = torch.zeros(num_nodes, dtype=torch.bool, device=x.device)
        mask[perm[:num_mask]] = True

        masked_x = x.clone()
        masked_x[mask] = 0.0
        return masked_x, mask

    def random_edge_dropout(self, edge_index, p=0.2):
        if p == 0.0:
            return edge_index
        mask = torch.rand(edge_index.size(1), device=edge_index.device) > p
        return edge_index[:, mask]

    def contrastive_loss(self, z1, z2):
        z1 = F.normalize(self.proj(z1), dim=1)
        z2 = F.normalize(self.proj(z2), dim=1)
        logits = torch.mm(z1, z2.t()) / self.temperature
        labels = torch.arange(z1.size(0), device=z1.device)
        loss = F.cross_entropy(logits, labels)
        return loss

    def pretrain(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch

        (x1, edge_index1, mask1), (x2, edge_index2, mask2) = \
                self.get_two_views(x, edge_index, batch)

        h1, _ = self.encoder(x1, edge_index1)
        h2, _ = self.encoder(x2, edge_index2)

        # CL Learning
        z1 = global_mean_pool(h1, batch)
        z2 = global_mean_pool(h2, batch)
        loss_cl = self.contrastive_loss(z1, z2)

        # MAE
        h_mask = h1.detach()
        h_dec = F.elu(self.fc1(h_mask))
        h_dec = self.decoder(h_dec)
        
        pred = self.decoder_head(h_dec)
        
        loss_mae = F.mse_loss(pred[mask1], x[mask1])
        loss = loss_cl * self.alpha + loss_mae * (1 - self.alpha)
        
        return {
            "loss": loss,
            "loss_cl": loss_cl,
            "loss_mae": loss_mae
        }

    def forward(self, data):
        """Return graph-level embeddind: [B, 1, hidden]"""
        x, edge_index, batch = data.x, data.edge_index, data.batch
        if self.pe_encoder is not None:
            pe = self.pe_encoder(edge_index, batch=batch)
            pe = self.pe_proj(pe)
            pe = self.pe_norm(pe)
            pe = self.pe_dropout(pe)

            x = torch.cat([x, pe], dim=-1)
        
        h, _ = self.encoder(x, edge_index)

        # return h
        return global_mean_pool(h, batch)
    

class GFM4Classification(nn.Module):
    def __init__(
        self,
        pretrained,
        num_classes: int=2,
        freeze: bool=True,
        pooling: str="mean",
        dropout: float=0.1
    ):
        super(GFM4Classification, self).__init__()
        
        self.model = copy.deepcopy(pretrained)
        self.freeze = freeze
        self.pooling = pooling
        hidden =  self.model.hidden_dim
        
        self.norm = nn.BatchNorm1d(hidden)
        self.classifier = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.BatchNorm1d(hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.BatchNorm1d(hidden // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, num_classes)
        )
        
        if self.freeze:
            for param in self.model.parameters():
                param.requires_grad = False
    
    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch

        h_ = self.model(data)
        h_ = POOLINGS[self.pooling](h_, batch)
        h_ = self.norm(h_)
        h_ = self.classifier(h_)

        return h_

