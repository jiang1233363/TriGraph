#!/usr/bin/env python3
from __future__ import annotations

import os
from typing import List, Optional
import torch
import torch.nn as nn


class NodeTextInitializer(nn.Module):
    """为节点文本生成初始向量。

    默认严格使用本地 GraphCodeBERT，但也支持切换至本地的其它模型：
    - graphcodebert-base
    - codebert-base
    - roberta-base
    - unixcoder-base
    - codet5p-220m（使用均值池化）

    切换方式：
    1) 传参: NodeTextInitializer(model_name="roberta-base")
    2) 环境变量: AST_INIT_MODEL=roberta-base
    """

    def __init__(
        self,
        model_name: Optional[str] = None,
        output_dim: int = 768,
        model_root: Optional[str] = None,
        device: Optional[torch.device] = None,
    ):
        super().__init__()
        self.output_dim = output_dim
        # 优先使用传入的device，否则使用默认cuda
        self.device = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # 自动检测model路径
        if model_root is None:
            # 尝试从当前文件路径推断项目根目录
            current_file = os.path.abspath(__file__)
            project_root = os.path.dirname(os.path.dirname(os.path.dirname(current_file)))
            model_root = os.path.join(project_root, 'model')
            # 如果项目内没有model目录，回退到原路径
            if not os.path.exists(model_root):
                model_root = "/data/disk1/zzj/jgy/model"

        try:
            from transformers import AutoTokenizer, AutoModel

            # 解析模型名（优先级：入参 > 环境变量 > 默认）
            self.model_name = model_name or os.environ.get("AST_INIT_MODEL") or "graphcodebert-base"
            self.model_root = model_root
            
            # 如果model_name已经是路径（包含/或\），直接使用；否则拼接model_root
            if '/' in self.model_name or '\\' in self.model_name:
                local_model_path = self.model_name
            else:
                local_model_path = os.path.join(self.model_root, self.model_name) if self.model_root else None

            if local_model_path and os.path.isdir(local_model_path):
                print(f"使用本地模型: {local_model_path}")
                self.tokenizer = AutoTokenizer.from_pretrained(local_model_path, local_files_only=True)
                self.model = AutoModel.from_pretrained(local_model_path, local_files_only=True)
                self.model.to(self.device)
            else:
                # 只要无法访问 HuggingFace，就强制要求本地存在
                raise RuntimeError(
                    f"未找到本地模型目录: {local_model_path}. 请将模型放到本地后再试。"
                )

            hidden = getattr(self.model.config, 'hidden_size', None)
            if hidden is None:
                # 一些模型可能使用d_model而不是hidden_size
                hidden = getattr(self.model.config, 'd_model', None)
            if hidden is None:
                raise RuntimeError(
                    f"无法从模型配置中获取hidden_size。模型配置: {self.model.config}"
                )
            # 确保参数是Python int类型（避免numpy.int64等导致的类型问题）
            self.proj = nn.Linear(int(hidden), int(output_dim))

            # 设置池化方式：Roberta/Bert 用 [CLS]，T5 类模型用 mean pooling
            model_type = getattr(self.model.config, "model_type", "")
            if model_type in ("t5", "mt5") or "t5" in (self.model_name or "").lower():
                self.pooling = "mean"
            else:
                self.pooling = "cls"

        except Exception as e:
            raise RuntimeError(f"加载节点初始化模型失败: {e}")

    def forward(self, node_data) -> torch.Tensor:
        """
        支持两种输入格式：
        1. List[str]: 传统的节点文本列表（慢，需要实时tokenize）
        2. dict: 预先tokenized的数据 {'input_ids': [[...]], 'attention_mask': [[...]]}（快！）
        """
        # 🚀 方案2：如果是预tokenized数据，直接使用！
        if isinstance(node_data, dict) and 'input_ids' in node_data:
            # 预tokenized数据，已经是tensor或list
            if isinstance(node_data['input_ids'], torch.Tensor):
                input_ids = node_data['input_ids'].to(self.device)
                attention_mask = node_data['attention_mask'].to(self.device)
            else:
                input_ids = torch.tensor(node_data['input_ids'], dtype=torch.long).to(self.device)
                attention_mask = torch.tensor(node_data['attention_mask'], dtype=torch.long).to(self.device)
            
            enc = {
                'input_ids': input_ids,
                'attention_mask': attention_mask
            }
        else:
            # 传统方式：实时tokenize（后备方案）
            node_texts = node_data if isinstance(node_data, list) else [node_data]
            
            # 限制每个文本的长度（保留这个优化，减少token数量）
            node_texts = [txt[:20] if len(txt) > 20 else txt for txt in node_texts]
            
            # Tokenize
            enc = self.tokenizer(node_texts, padding=True, truncation=True, max_length=16, return_tensors='pt')
            enc = {k: v.to(self.device) for k, v in enc.items()}
        
        # 🚀 优化：使用eval模式加速推理，减少内存
        self.model.eval()
        with torch.no_grad():
            outputs = self.model(**enc)
            hidden = outputs.last_hidden_state  # [B, L, D]
            if self.pooling == "cls":
                rep = hidden[:, 0]
            else:
                mask = enc.get("attention_mask", None)
                if mask is None:
                    rep = hidden.mean(dim=1)
                else:
                    mask = mask.unsqueeze(-1).to(hidden.dtype)
                    rep = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1e-6)
            
            # 立即清理不需要的变量
            del outputs, hidden
            if 'mask' in locals():
                del mask
        
        # 关键：detach并重新启用梯度，这样projection层可以训练
        rep = rep.detach().requires_grad_(True)
        
        # 确保proj层也在同一设备上（只在第一次调用时需要）
        if self.proj.weight.device != rep.device:
            self.proj = self.proj.to(rep.device)
        
        result = self.proj(rep)
        
        # 清理中间变量
        del rep, enc
        
        # 保持在GPU上，不返回CPU（避免设备不匹配）
        return result


