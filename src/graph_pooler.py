#!/usr/bin/env python3
from __future__ import annotations

from typing import Dict, List, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from torch_geometric.nn import GATConv
    from torch_geometric.data import Data
    TORCH_GEOMETRIC_AVAILABLE = True
except ImportError:
    TORCH_GEOMETRIC_AVAILABLE = False
    print("警告: torch_geometric未安装，请运行: pip install torch-geometric")
    # 使用PyTorch原生实现作为fallback
    class GATConv:
        def __init__(self, in_channels, out_channels, heads=1, dropout=0.0, concat=True):
            self.in_channels = in_channels
            self.out_channels = out_channels
            self.heads = heads
            self.dropout = dropout
            self.concat = concat
            self.linear = nn.Linear(in_channels, out_channels * heads)
            
        def forward(self, x, edge_index):
            return self.linear(x)
    
    class Data:
        def __init__(self, **kwargs):
            for k, v in kwargs.items():
                setattr(self, k, v)


def _parent_children(edge_index: torch.Tensor, num_nodes: int) -> Tuple[Dict[int, List[int]], List[int]]:
    mp: Dict[int, List[int]] = {i: [] for i in range(num_nodes)}
    indeg = [0] * num_nodes
    if edge_index.numel() == 0:
        return mp, indeg
    src, dst = edge_index[0].tolist(), edge_index[1].tolist()
    for p, c in zip(src, dst):
        if 0 <= p < num_nodes and 0 <= c < num_nodes:
            mp[p].append(c)
            indeg[c] += 1
    return mp, indeg


def _levels(mp: Dict[int, List[int]], indeg: List[int]) -> List[int]:
    from collections import deque
    lvl = [-1] * len(indeg)
    q = deque([i for i, d in enumerate(indeg) if d == 0])
    for i in q:
        lvl[i] = 0
    
    visited = set(q)  # 🔧 关键修复：记录已访问节点，避免重复加入队列
    while q:
        u = q.popleft()
        for v in mp.get(u, []):
            if lvl[v] < lvl[u] + 1:
                lvl[v] = lvl[u] + 1
                if v not in visited:  # 🔧 只在未访问时加入队列
                    q.append(v)
                    visited.add(v)
    for i, v in enumerate(lvl):
        if v < 0:
            lvl[i] = 0
    return lvl


class HierarchicalGraphPooler(nn.Module):
    def __init__(self, hidden_dim: int = 768, num_heads: int = 4, dropout: float = 0.1, residual: bool = True):
        super().__init__()
        assert hidden_dim % num_heads == 0
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.residual = residual
        
        # 使用标准 GATConv 执行窗口内聚合（动态窗口）
        if TORCH_GEOMETRIC_AVAILABLE:
            self.gat = GATConv(hidden_dim, hidden_dim // num_heads, heads=num_heads, dropout=dropout, concat=True)
        else:
            self.gat = GATConv(hidden_dim, hidden_dim // num_heads, heads=num_heads, dropout=dropout, concat=True)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        n = x.size(0)
        mp, indeg = _parent_children(edge_index, n)
        lvl = _levels(mp, indeg)
        node_repr = x
        max_lv = max(lvl) if lvl else 0
        for lv in range(max_lv, 0, -1):
            parents = [i for i in range(n) if lvl[i] == lv - 1]
            for p in parents:
                children = [c for c in mp.get(p, []) if lvl[c] >= lv]
                if not children:
                    continue
                # 构造窗口子图：节点= [parent] + children，边：仅 child -> parent（与图示一致）
                window_nodes = [p] + children
                idx_map = {old: i for i, old in enumerate(window_nodes)}
                win_x = node_repr[window_nodes]
                # 边集合
                edges = []
                for c in children:
                    edges.append([idx_map[c], idx_map[p]])  # child -> parent
                if not edges:
                    edges = [[0, 0]]
                win_edge_index = torch.tensor(edges, dtype=torch.long, device=node_repr.device).t().contiguous()
                # 用 GATConv 在窗口内聚合
                out = self.gat(win_x, win_edge_index)
                out = F.relu(out)
                parent_upd = out[idx_map[p]:idx_map[p]+1]
                upd = self.norm(node_repr[p:p+1] + parent_upd) if self.residual else self.norm(parent_upd)
                node_repr = node_repr.clone()
                node_repr[p:p+1] = upd
        # 假设单根：取唯一根；若多根，取入度为0的第一个
        roots = [i for i, d in enumerate(indeg) if d == 0]
        root_idx = roots[0] if roots else 0
        return node_repr[root_idx]