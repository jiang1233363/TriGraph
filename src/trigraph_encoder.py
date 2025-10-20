#!/usr/bin/env python3
from __future__ import annotations

import torch
import torch.nn as nn
from typing import Dict

from node_text_initializer import NodeTextInitializer
from graph_pooler import HierarchicalGraphPooler
from cfg_builder import build_cfg_graph
from ddg_builder import build_ddg_graph


class GraphEncoder(nn.Module):
    """通用：节点初始化 + 简单自注意力 + 层次池化 -> 全局向量"""
    def __init__(self, hidden_dim: int = 768, num_heads: int = 4, model_name: str = None, device: torch.device = None):
        super().__init__()
        self.device = device if device is not None else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.init = NodeTextInitializer(output_dim=hidden_dim, model_name=model_name, device=self.device)
        from torch_geometric.nn import GATConv
        self.gat = GATConv(hidden_dim, hidden_dim // num_heads, heads=num_heads, dropout=0.1, concat=True).to(self.device)
        self.norm = nn.LayerNorm(hidden_dim).to(self.device)
        self.pool = HierarchicalGraphPooler(hidden_dim, num_heads).to(self.device)

    def forward(self, node_data, edge_index: torch.Tensor = None) -> torch.Tensor:
        """
        Args:
            node_data: 可以是list[str]（传统）或dict（预tokenized）
            edge_index: 边索引tensor，可以为None
        """
        device = self.device
        
        # NodeTextInitializer支持两种格式：list[str]或dict{'input_ids', 'attention_mask'}
        x = self.init(node_data)  # 已经在cuda上了
        
        # 确保edge_index也在相同设备（如果存在）
        if edge_index is not None:
            edge_index = edge_index.to(device)
        
        if x.size(1) != self.norm.normalized_shape[0]:
            if x.size(1) < self.norm.normalized_shape[0]:
                pad = torch.zeros(x.size(0), self.norm.normalized_shape[0] - x.size(1), device=device)
                x = torch.cat([x, pad], dim=1)
            else:
                x = x[:, : self.norm.normalized_shape[0]]
        
        # GAT和pool都需要edge_index，如果为None则创建完全连接图
        if edge_index is None:
            # 创建完全连接图
            num_nodes = x.size(0)
            row = torch.arange(num_nodes, device=device).repeat_interleave(num_nodes)
            col = torch.arange(num_nodes, device=device).repeat(num_nodes)
            edge_index = torch.stack([row, col], dim=0)
        
        h = self.gat(x, edge_index)
        h = self.norm(torch.relu(h))
        return self.pool(h, edge_index)


class MultiViewEncoder(nn.Module):
    """同时对 AST/CFG/DDG 编码并使用注意力机制融合。"""
    def __init__(self, hidden_dim: int = 768, num_heads: int = 8, dropout: float = 0.1, model_name: str = None, device: torch.device = None):
        super().__init__()
        self.device = device if device is not None else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.ast = GraphEncoder(hidden_dim, num_heads, model_name=model_name, device=self.device)
        self.cfg = GraphEncoder(hidden_dim, num_heads, model_name=model_name, device=self.device)
        self.ddg = GraphEncoder(hidden_dim, num_heads, model_name=model_name, device=self.device)
        
        # 注意力融合层
        self.att_q = nn.Linear(hidden_dim, hidden_dim)
        self.att_k = nn.Linear(hidden_dim, hidden_dim)
        self.out = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, ast_data, cfg_data, ddg_data, device=None) -> torch.Tensor:
        """
        支持两种格式：
        1. PyG Data对象: 有node_texts和edge_index属性
        2. dict: 预tokenized数据 {'input_ids': [...], 'attention_mask': [...], 'edge_index': ...}
        """
        if device is None:
            device = self.device
        
        # 单个样本处理（避免批处理复杂性）
        return self._forward_single(ast_data, cfg_data, ddg_data, device)
    
    def _forward_single(self, ast_data, cfg_data, ddg_data, device):
        """处理单个样本"""
        # 🚀 处理预tokenized格式
        if isinstance(ast_data, dict):
            # 预tokenized格式
            ast_node_data = {'input_ids': ast_data['input_ids'], 'attention_mask': ast_data['attention_mask']}
            cfg_node_data = {'input_ids': cfg_data['input_ids'], 'attention_mask': cfg_data['attention_mask']}
            ddg_node_data = {'input_ids': ddg_data['input_ids'], 'attention_mask': ddg_data['attention_mask']}
            
            # edge_index处理：避免重复转换，并在CPU上验证索引范围
            def process_edge_index(edge_data, num_nodes):
                """处理edge_index并确保索引在有效范围内"""
                edge_index = edge_data.get('edge_index')
                if edge_index is not None:
                    if not isinstance(edge_index, torch.Tensor):
                        edge_index = torch.tensor(edge_index, dtype=torch.long)
                    
                    # 🔧 关键：在CPU上验证edge_index，避免GPU上的assert错误
                    if edge_index.numel() > 0:
                        edge_index_cpu = edge_index.cpu() if edge_index.is_cuda else edge_index
                        max_idx = edge_index_cpu.max().item()
                        if max_idx >= num_nodes:
                            # 过滤掉无效边
                            valid_mask = (edge_index_cpu[0] < num_nodes) & (edge_index_cpu[1] < num_nodes)
                            edge_index = edge_index_cpu[:, valid_mask]
                    
                    # 验证后再移到GPU
                    edge_index = edge_index.to(device)
                    
                return edge_index
            
            # 获取节点数量
            ast_num_nodes = len(ast_data['input_ids'])
            cfg_num_nodes = len(cfg_data['input_ids'])
            ddg_num_nodes = len(ddg_data['input_ids'])
            
            ast_edge_index = process_edge_index(ast_data, ast_num_nodes)
            cfg_edge_index = process_edge_index(cfg_data, cfg_num_nodes)
            ddg_edge_index = process_edge_index(ddg_data, ddg_num_nodes)
        else:
            # 传统PyG Data格式
            ast_node_data = ast_data.node_texts
            cfg_node_data = cfg_data.node_texts
            ddg_node_data = ddg_data.node_texts
            
            # 验证并修复edge_index（PyG Data格式）
            def validate_edge_index_pyg(data):
                """验证PyG Data的edge_index"""
                edge_index = data.edge_index
                num_nodes = data.num_nodes
                
                # 🔧 关键：在CPU上验证edge_index，避免GPU上的assert错误
                if edge_index.numel() > 0:
                    edge_index_cpu = edge_index.cpu() if edge_index.is_cuda else edge_index
                    max_idx = edge_index_cpu.max().item()
                    if max_idx >= num_nodes:
                        # 过滤掉无效边
                        valid_mask = (edge_index_cpu[0] < num_nodes) & (edge_index_cpu[1] < num_nodes)
                        edge_index = edge_index_cpu[:, valid_mask]
                
                # 验证后再移到GPU
                return edge_index.to(device)
            
            ast_edge_index = validate_edge_index_pyg(ast_data)
            cfg_edge_index = validate_edge_index_pyg(cfg_data)
            ddg_edge_index = validate_edge_index_pyg(ddg_data)
        
        # 分别编码三个视角
        try:
            ast_vec = self.ast(ast_node_data, ast_edge_index)
            cfg_vec = self.cfg(cfg_node_data, cfg_edge_index)
            ddg_vec = self.ddg(ddg_node_data, ddg_edge_index)

            # 注意力融合：以 AST 为 query，对 {CFG, DDG} 为 keys/values
            q = self.att_q(ast_vec)
            ks = torch.stack([self.att_k(cfg_vec), self.att_k(ddg_vec)])  # [2, D]
            scores = torch.matmul(ks, q) / (q.numel() ** 0.5)            # [2]
            w = torch.softmax(scores, dim=0)
            context = w[0] * cfg_vec + w[1] * ddg_vec
            fused = self.out(q + context)

            # 清理中间变量，释放内存
            del ast_vec, cfg_vec, ddg_vec, q, ks, scores, w, context
            
            return fused
            
        except Exception as e:
            import logging
            logger = logging.getLogger(__name__)
            logger.error(f"[MultiViewEncoder] Error: {e}")
            # 返回零向量作为fallback
            return torch.zeros(self.ast.init.output_dim, device=device)


