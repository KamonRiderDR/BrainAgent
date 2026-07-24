import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_scatter import scatter_add, scatter
from torch_geometric.utils import (
    add_self_loops, 
    degree, 
    get_laplacian, 
    to_dense_adj,
    remove_self_loops,
)


# positional encoding for GMAE (v1.0)
def add_laplacian_pe(data, k=8):
    """为每个图添加前 k 个 Laplacian 特征向量（不可学习）"""
    edge_index = data.edge_index
    num_nodes = data.x.size(0)
    
    deg = degree(edge_index[0], num_nodes=num_nodes).float()
    deg_inv_sqrt = deg.pow(-0.5)
    deg_inv_sqrt[deg_inv_sqrt == float('inf')] = 0
    D_inv_sqrt = torch.diag(deg_inv_sqrt)
    
    edge_index_loop, _ = add_self_loops(edge_index)
    adj = torch.zeros(num_nodes, num_nodes, device=edge_index.device)
    adj[edge_index_loop[0], edge_index_loop[1]] = 1.0
    
    L = torch.eye(num_nodes, device=edge_index.device) - D_inv_sqrt @ adj @ D_inv_sqrt
    
    eigvals, eigvecs = torch.linalg.eigh(L)
    pe = eigvecs[:, 1:k+1]  

    return pe

    # data.x = torch.cat([data.x, pe], dim=-1)
    # return data

def add_rwse(data, k=8, restart_prob=0.2):
    """Random Walk Structural Encoding"""
    edge_index = data.edge_index
    num_nodes = data.x.size(0)
    deg = degree(edge_index[0], num_nodes).float()
    deg_inv = 1.0 / deg.clamp(min=1.0)
    P = torch.zeros(num_nodes, num_nodes, device=edge_index.device)
    src, dst = edge_index
    P[dst, src] = deg_inv[src]
    
    rw_probs = torch.zeros(num_nodes, k, device=edge_index.device)
    dist = torch.eye(num_nodes, device=edge_index.device)
    
    for step in range(k):
        dist = (1 - restart_prob) * dist @ P + restart_prob * torch.eye(num_nodes, device=edge_index.device)
        rw_probs[:, step] = dist.diag()
    
    return rw_probs



# New version of positional encoding.
# Reference from GMAE: https://github.com/THUDM/GraphMAE

class RWSE(nn.Module):
    def __init__(self, dim_pe: int = 32, max_steps: int = 32):
        super().__init__()
        self.dim_pe = dim_pe
        self.max_steps = max_steps

        self.step_embedding = torch.nn.Embedding(max_steps, dim_pe)

        self.diag_enhance = torch.nn.Parameter(torch.zeros(max_steps))

    def forward(self, edge_index, batch):
        """
        Args:
            edge_index: (2, E)
            batch: (N,) 图所属索引
        Returns:
            pe: (N, dim_pe)
        """
        device = edge_index.device
        num_nodes = batch.size(0)

        row, col = edge_index
        deg = degree(col, num_nodes=num_nodes, dtype=torch.float)          
        deg_inv_sqrt = deg.pow(-0.5)
        deg_inv_sqrt[deg_inv_sqrt == float('inf')] = 0.0

        norm = deg_inv_sqrt[row] * deg_inv_sqrt[col]                        

        P = torch.zeros(num_nodes, num_nodes, device=device)
        P[row, col] = norm

        diag_probs_list = [] 

        current_prob = torch.eye(num_nodes, device=device)  

        for k in range(1, self.max_steps + 1):
            current_prob = current_prob @ P                          
            diag_k = current_prob.diagonal(dim1=-2, dim2=-1)         
            diag_k = diag_k + self.diag_enhance[k-1]                 
            diag_probs_list.append(diag_k.unsqueeze(-1))            

        rw_probs = torch.cat(diag_probs_list, dim=-1)                
        pe = rw_probs @ self.step_embedding.weight                   

        pe_mean = scatter(pe, batch, dim=0, reduce='mean')
        pe = pe - pe_mean[batch]

        return pe

class LapPE(nn.Module):
    """Laplacian Positional Encoding"""
    def __init__(self, dim_pe=16, num_eigen=20, normalization='sym'):
        super().__init__()
        self.dim_pe = dim_pe
        self.mlp = nn.Sequential(
            nn.Linear(num_eigen, dim_pe),
            nn.ReLU(),
            nn.Linear(dim_pe, dim_pe)
        )

    def forward(self, edge_index, num_nodes):
        L = get_laplacian(edge_index, normalization='sym')
        eigvals, eigvecs = torch.lobpcg(L[0], L[1], num_nodes, largest=False, k=20)
        pe = self.mlp(eigvecs[:, :20])  
        return pe