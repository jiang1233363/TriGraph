#!/usr/bin/env python3
"""
AST构建器 - 只构建AST，不包含PDG
"""

import ast
import torch
from torch_geometric.data import Data
from typing import List, Tuple, Dict, Any
from tree_sitter import Language, Parser
import ctypes
import os

# 加载tree-sitter解析器（与SEA一致，使用ctypes避免API兼容问题）
try:
    lib_path = '/data/disk1/zzj/jgy/trigraph-code-search/code_search/parser_graphCodeBert/my-languages.so'
    lib = ctypes.cdll.LoadLibrary(lib_path)
    lang_func = getattr(lib, 'tree_sitter_python')
    lang_func.restype = ctypes.c_void_p
    PYTHON_LANGUAGE = Language(lang_func())
    TREE_SITTER_PARSER = Parser(PYTHON_LANGUAGE)
except Exception as e:
    print(f"Warning: Failed to load tree-sitter parser: {e}")
    TREE_SITTER_PARSER = None


def extract_ast_info(node: ast.AST, parent_id: int = -1) -> Tuple[List[str], List[Tuple[int, int]]]:
    """
    从AST节点提取信息
    返回: (节点文本列表, 边列表)
    """
    node_texts = []
    edges = []
    node_id = 0
    
    def _traverse(n: ast.AST, parent: int = -1) -> int:
        nonlocal node_id
        current_id = node_id
        node_id += 1
        
        # 提取节点文本
        node_type = type(n).__name__
        if hasattr(n, 'name') and n.name:
            node_text = f"{node_type}:{n.name}"
        elif hasattr(n, 'id') and n.id:
            node_text = f"{node_type}:{n.id}"
        elif hasattr(n, 'value'):
            node_text = f"{node_type}:{n.value}"
        else:
            node_text = node_type
        
        node_texts.append(node_text)
        
        # 添加父子边
        if parent >= 0:
            edges.append((parent, current_id))
        
        # 遍历子节点
        for child in ast.iter_child_nodes(n):
            child_id = _traverse(child, current_id)
        
        return current_id
    
    _traverse(node, parent_id)
    return node_texts, edges


def build_ast_graph(code: str) -> Data:
    """
    从Python代码构建AST图（使用tree-sitter，与SEA一致）
    """
    try:
        # 优先使用tree-sitter解析（与SEA一致，支持所有语言）
        if TREE_SITTER_PARSER is not None:
            tree = TREE_SITTER_PARSER.parse(bytes(code, 'utf8'))
            root_node = tree.root_node
            
            # 从tree-sitter AST提取节点和边
            node_texts = []
            edges = []
            
            def traverse_tree_sitter(node, parent_id=-1):
                current_id = len(node_texts)
                node_texts.append(node.type)
                if parent_id >= 0:
                    edges.append((parent_id, current_id))
                for child in node.children:
                    traverse_tree_sitter(child, current_id)
            
            traverse_tree_sitter(root_node)
        else:
            # 直接使用Python AST解析，不进行任何fallback
            # 先清理非ASCII字符，避免语法错误
            import re
            cleaned_code = re.sub(r'[├└│─]+', ' ', code)  # 移除树形结构字符
            cleaned_code = re.sub(r'[^\x00-\x7F]+', ' ', cleaned_code)  # 移除非ASCII字符
            
            # 直接解析，不修复Python 2语法
            tree = ast.parse(cleaned_code)
            # 提取节点和边
            node_texts, edges = extract_ast_info(tree)
        
        # 构建边索引并验证
        num_nodes = len(node_texts)
        if edges:
            edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
            
            # 🔧 关键修复：验证并过滤无效边
            if edge_index.numel() > 0:
                valid_mask = (edge_index[0] < num_nodes) & (edge_index[1] < num_nodes) & \
                             (edge_index[0] >= 0) & (edge_index[1] >= 0)
                edge_index = edge_index[:, valid_mask]
        else:
            edge_index = torch.empty((2, 0), dtype=torch.long)
        
        # 创建Data对象
        data = Data(
            num_nodes=num_nodes,
            edge_index=edge_index,
            node_texts=node_texts
        )
        
        return data
        
    except Exception as e:
        # 如果解析失败，打印错误并返回空图
        print(f"AST构建失败: {e}")
        import traceback
        traceback.print_exc()
        return Data(
            num_nodes=1,
            edge_index=torch.empty((2, 0), dtype=torch.long),
            node_texts=["Error:InvalidCode"]
        )


def test_ast_builder():
    """测试AST构建器"""
    test_code = """
def hello_world():
    print("Hello, World!")
    return 42
"""
    
    ast_data = build_ast_graph(test_code)
    print(f"节点数: {ast_data.num_nodes}")
    print(f"边数: {ast_data.num_edges}")
    print(f"节点文本: {ast_data.node_texts}")
    
    return ast_data


if __name__ == "__main__":
    test_ast_builder()
