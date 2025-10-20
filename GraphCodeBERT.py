"""
GraphCodeBERT utilities - Minimal version for TriGraph
Removed DFG dependencies - only keeps essential classes
"""

import torch
from transformers import RobertaModel


class InputFeatures(object):
    """A single training/test features for a example."""
    def __init__(self,
                 code_tokens,
                 code_ids,
                 position_idx,
                 nl_tokens,
                 nl_ids):
        self.code_tokens = code_tokens
        self.code_ids = code_ids
        self.position_idx = position_idx
        self.nl_tokens = nl_tokens
        self.nl_ids = nl_ids


class GraphCodeBert(torch.nn.Module):
    """GraphCodeBERT encoder - simplified wrapper"""
    
    def __init__(self, encoder):
        super(GraphCodeBert, self).__init__()
        self.encoder = encoder
    
    def forward(self, code_inputs=None, attn_mask=None, position_idx=None, nl_inputs=None):
        if code_inputs is not None:
            outputs = self.encoder(code_inputs, attention_mask=attn_mask)[1]
            return torch.nn.functional.normalize(outputs, p=2, dim=1)
        else:
            outputs = self.encoder(nl_inputs, attention_mask=nl_inputs.ne(1))[1]
            return torch.nn.functional.normalize(outputs, p=2, dim=1)
