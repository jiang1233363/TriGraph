"""
TriGraph 独立训练脚本 - 所有代码在一个文件中
包含：数据加载、模型定义、训练循环、评估
"""

import os
import sys
import json
import logging
import argparse
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import (
    RobertaTokenizer, 
    RobertaModel, 
    RobertaConfig,
    get_linear_schedule_with_warmup,
    AutoTokenizer,
    AutoModel
)
from torch.optim import AdamW
from tqdm import tqdm
import numpy as np
import random
import pickle
from pathlib import Path
import ast
import time
from concurrent.futures import ThreadPoolExecutor
from torch_geometric.data import Data, Batch

# 添加src模块路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

# 导入完整的图构建和编码器模块
from src.ast_builder import build_ast_graph
from src.cfg_builder import build_cfg_graph
from src.ddg_builder import build_ddg_graph
from src.trigraph_encoder import GraphEncoder, MultiViewEncoder

# ============================================================================
# 1. 日志和工具函数
# ============================================================================

logging.basicConfig(
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%H:%M:%S',
    level=logging.INFO
)
logger = logging.getLogger(__name__)


def set_seed(seed):
    """设置随机种子"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================================
# 2. 图构建器 - 已迁移到 trigraph 模块
# ============================================================================
# 注：完整的 AST/CFG/DDG Builder 已从 src/trigraph 模块导入


# ============================================================================
# 3. 节点文本初始化器
# ============================================================================

class NodeTextInitializer:
    """使用预训练模型初始化节点文本特征"""
    
    def __init__(self, model_name: str, device: str = 'cpu'):
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(device)
        self.model.eval()
    
    def initialize(self, graph_data: Data, max_length: int = 128) -> torch.Tensor:
        """
        将节点文本转换为embedding
        
        Returns:
            node_features: [num_nodes, hidden_dim]
        """
        if graph_data is None or not hasattr(graph_data, 'node_texts'):
            return None
        
        node_texts = graph_data.node_texts
        if not node_texts:
            return None
        
        with torch.no_grad():
            # Tokenize所有节点文本
            encoded = self.tokenizer(
                node_texts,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors='pt'
            ).to(self.device)
            
            # 获取embeddings
            outputs = self.model(**encoded)
            node_features = outputs.last_hidden_state[:, 0, :]  # [CLS] token
        
        return node_features


# ============================================================================
# 4. 多视图图编码器 - 已迁移到 trigraph 模块
# ============================================================================
# 注：完整的 GraphEncoder 和 MultiViewEncoder 已从 src/trigraph/trigraph_encoder.py 导入
# 包含：
# - GraphEncoder: GAT + 层次池化
# - MultiViewEncoder: 多视图注意力融合


# ============================================================================
# 5. TriGraph 模型
# ============================================================================

class TriGraph(nn.Module):
    """TriGraph模型"""
    
    def __init__(self, config, tokenizer, model_name: str):
        super().__init__()
        self.config = config
        self.tokenizer = tokenizer
        self.model_name = model_name
        
        # NL编码器（RoBERTa）
        self.nl_encoder = RobertaModel.from_pretrained(model_name)
        
        # 多视图图编码器（不在这里初始化NodeTextInitializer，延迟到forward时）
        self.multiview_encoder = None
        self._model_name = model_name
        
        # 输出投影
        self.output_projection = nn.Linear(config.hidden_size, config.hidden_size)
        
        # Loss函数
        self.loss_func = nn.CrossEntropyLoss()
        
        # 图构建统计
        self.graph_build_stats = {
            'total': 0,
            'success': 0,
            'failed': 0
        }
    
    def build_graphs(self, code_text: str):
        """为单个代码样本构建三个图（使用完整版本的graph builders）"""
        ast_graph = build_ast_graph(code_text)
        cfg_graph = build_cfg_graph(code_text)
        ddg_graph = build_ddg_graph(code_text)
        return ast_graph, cfg_graph, ddg_graph
    
    def forward(self, nl_inputs, code_inputs, labels, code_raw_texts, return_vec=False):
        """
        前向传播
        
        Args:
            nl_inputs: [batch_size, seq_len]
            code_inputs: [batch_size, seq_len] (用于fallback)
            labels: [batch_size]
            code_raw_texts: List[str], 原始代码文本
            return_vec: 是否返回向量
        """
        batch_size = len(code_raw_texts)
        device = nl_inputs.device
        
        # 延迟初始化multiview_encoder（确保在正确的device上）
        if self.multiview_encoder is None:
            print(f"   🔧 初始化MultiViewEncoder...", flush=True)
            self.multiview_encoder = MultiViewEncoder(
                model_name=self._model_name,
                hidden_dim=self.config.hidden_size,
                device=str(device)
            ).to(device)
            print(f"   ✅ MultiViewEncoder初始化完成", flush=True)
        
        # 1. 编码NL
        print(f"   🔤 编码NL ({batch_size}条)...", flush=True)
        nl_outputs = self.nl_encoder(nl_inputs, attention_mask=nl_inputs.ne(1))
        nl_vec = nl_outputs[1]  # [batch_size, hidden_dim]
        print(f"   ✅ NL编码完成", flush=True)
        
        # 2. 编码Code（使用图）
        code_vecs = []
        
        for i, code_text in enumerate(code_raw_texts):
            print(f"   📊 [{i+1}/{batch_size}] 开始构建图...", flush=True)
            self.graph_build_stats['total'] += 1
            
            try:
                # 构建图
                print(f"   📊 [{i+1}/{batch_size}] build_graphs...", flush=True)
                ast_graph, cfg_graph, ddg_graph = self.build_graphs(code_text)
                
                # 统计节点数量
                ast_nodes = ast_graph.num_nodes if ast_graph else 0
                cfg_nodes = cfg_graph.num_nodes if cfg_graph else 0
                ddg_nodes = ddg_graph.num_nodes if ddg_graph else 0
                total_nodes = ast_nodes + cfg_nodes + ddg_nodes
                print(f"   📊 [{i+1}/{batch_size}] 图构建完成 - AST:{ast_nodes}节点, CFG:{cfg_nodes}节点, DDG:{ddg_nodes}节点, 总计:{total_nodes}节点", flush=True)
                
                # 检查是否至少有一个图构建成功
                has_valid_graph = any([
                    ast_graph is not None and ast_graph.num_nodes > 0,
                    cfg_graph is not None and cfg_graph.num_nodes > 0,
                    ddg_graph is not None and ddg_graph.num_nodes > 0
                ])
                
                if not has_valid_graph:
                    raise ValueError("All graphs are None or empty")
                
                # 移到device
                print(f"   📊 [{i+1}/{batch_size}] 移动图到GPU...", flush=True)
                if ast_graph: ast_graph = ast_graph.to(device)
                if cfg_graph: cfg_graph = cfg_graph.to(device)
                if ddg_graph: ddg_graph = ddg_graph.to(device)
                
                # 编码（传递device参数给完整版MultiViewEncoder）
                print(f"   🔮 [{i+1}/{batch_size}] MultiViewEncoder编码...", flush=True)
                multiview_output = self.multiview_encoder(ast_graph, cfg_graph, ddg_graph, device=device)
                print(f"   🔮 [{i+1}/{batch_size}] 投影到768维...", flush=True)
                code_vec = self.output_projection(multiview_output)
                
                code_vecs.append(code_vec)
                self.graph_build_stats['success'] += 1
                print(f"   ✅ [{i+1}/{batch_size}] 样本编码成功！", flush=True)
                
            except Exception as e:
                # Fallback: 使用token编码
                code_token = code_inputs[i:i+1].to(device)
                code_output = self.nl_encoder(code_token, attention_mask=code_token.ne(1))
                code_vecs.append(code_output[1].squeeze(0))
                self.graph_build_stats['failed'] += 1
                
                # 记录失败详情（只在前几次失败时打印）
                if self.graph_build_stats['failed'] <= 5:
                    logger.warning(f"⚠️  Sample {i} graph build failed: {e}, using token-only encoding")
        
        # Stack所有code向量
        code_vec = torch.stack(code_vecs)  # [batch_size, hidden_dim]
        
        # 3. 计算相似度矩阵
        scores = torch.matmul(nl_vec, code_vec.T)  # [batch_size, batch_size]
        
        # 4. 计算Loss
        loss = self.loss_func(scores, labels)
        
        if return_vec:
            return {'loss': loss}, (nl_vec, code_vec)
        else:
            return {'loss': loss}, None


# ============================================================================
# 6. 数据集
# ============================================================================

class CodeSearchDataset(Dataset):
    """代码搜索数据集 - 加载训练数据（图构建在模型forward中进行）"""
    
    def __init__(self, data_file: str, tokenizer, max_length: int = 256, debug: bool = False):
        """
        Args:
            data_file: jsonl文件路径
            tokenizer: 分词器
            max_length: 最大长度
            debug: 是否debug模式（只加载100条）
        """
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.data = []
        
        logger.info(f"📂 Loading data from {data_file}")
        
        with open(data_file, 'r', encoding='utf-8') as f:
            for i, line in enumerate(f):
                if debug and i >= 100:
                    break
                
                item = json.loads(line.strip())
                # 字段名: original_string (code), docstring_tokens (nl)
                docstring = ' '.join(item.get('docstring_tokens', []))
                self.data.append({
                    'code': item['original_string'],
                    'docstring': docstring
                })
        
        logger.info(f"✅ Loaded {len(self.data)} samples")
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        
        # Tokenize
        code_tokens = self.tokenizer.encode(
            item['code'],
            max_length=self.max_length,
            padding='max_length',
            truncation=True
        )
        
        nl_tokens = self.tokenizer.encode(
            item['docstring'],
            max_length=128,
            padding='max_length',
            truncation=True
        )
        
        return {
            'code_ids': torch.tensor(code_tokens),
            'nl_ids': torch.tensor(nl_tokens),
            'code_raw': item['code']
        }


def collate_fn(batch):
    """自定义collate函数"""
    return {
        'code_inputs': torch.stack([item['code_ids'] for item in batch]),
        'nl_inputs': torch.stack([item['nl_ids'] for item in batch]),
        'labels': torch.arange(len(batch)),
        'code_raw_texts': [item['code_raw'] for item in batch]
    }


# ============================================================================
# 7. 训练和评估
# ============================================================================

def train_epoch(model, train_loader, optimizer, scheduler, device, epoch):
    """训练一个epoch"""
    model.train()
    total_loss = 0
    num_batches = 0
    
    print(f"\n{'='*60}", flush=True)
    print(f"开始训练 Epoch {epoch}，共 {len(train_loader)} 个batch", flush=True)
    print(f"{'='*60}\n", flush=True)
    
    for batch_idx, batch in enumerate(train_loader):
        # 实时打印进度
        print(f"[{batch_idx+1}/{len(train_loader)}] 开始处理batch...", flush=True)
        
        # 移动到GPU
        code_inputs = batch['code_inputs'].to(device)
        nl_inputs = batch['nl_inputs'].to(device)
        labels = batch['labels'].to(device)
        code_raw_texts = batch['code_raw_texts']
        
        # Forward
        print(f"[{batch_idx+1}/{len(train_loader)}] Forward...", flush=True)
        loss_dict, _ = model(
            nl_inputs=nl_inputs,
            code_inputs=code_inputs,
            labels=labels,
            code_raw_texts=code_raw_texts,
            return_vec=False
        )
        
        loss = loss_dict['loss']
        print(f"[{batch_idx+1}/{len(train_loader)}] Loss = {loss.item():.4f}", flush=True)
        
        if loss.item() > 0:
            # Backward
            print(f"[{batch_idx+1}/{len(train_loader)}] Backward...", flush=True)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            
            total_loss += loss.item()
            num_batches += 1
        
        avg_loss = total_loss / max(num_batches, 1)
        print(f"[{batch_idx+1}/{len(train_loader)}] ✅ 完成，平均loss = {avg_loss:.4f}\n", flush=True)
        
        # 每10个batch打印图构建统计
        if (batch_idx + 1) % 10 == 0:
            stats = model.graph_build_stats
            success_rate = 100 * stats['success'] / max(stats['total'], 1)
            logger.info(f"📊 [Batch {batch_idx+1}] 图构建统计: "
                       f"✅ 成功 {stats['success']}, "
                       f"❌ 失败 {stats['failed']}, "
                       f"📈 成功率 {success_rate:.1f}%")
    
    return total_loss / max(num_batches, 1)


def evaluate_model(model, eval_dataset, device, batch_size=256):
    """
    使用SEA的评估方法评估模型
    
    Args:
        model: TriGraph模型
        eval_dataset: BaseStageCodeSearch数据集实例
        device: 设备
        batch_size: 评估batch size
    
    Returns:
        dict: 包含MRR和Recall@k的评估结果
    """
    import sys
    import evaluation  # 导入SEA的evaluation模块
    import torch.utils.data as torch_data
    
    model.eval()
    logger.info("=" * 60)
    logger.info("🔍 开始评估...")
    
    with torch.no_grad():
        # 1. 编码所有queries
        nl_vec = None
        logger.info("   编码queries...")
        for each in tqdm(torch_data.DataLoader(
            dataset=eval_dataset.test_query_tokened, 
            batch_size=batch_size, 
            shuffle=False, 
            num_workers=0)):
            each = each.to(device)
            each_vec = model.nl_encoder(each, attention_mask=each.ne(1))[1].cpu()
            nl_vec = each_vec if nl_vec is None else torch.cat((nl_vec, each_vec), dim=0)
        
        logger.info(f"   ✅ 编码了 {nl_vec.shape[0]} 个queries")
        
        # 2. 编码所有codes (使用图)
        code_vec = None
        logger.info("   编码codes (使用AST/CFG/DDG图)...")
        
        raw_codes = eval_dataset.retrieval_raw_code_base
        
        for i in tqdm(range(0, len(raw_codes), batch_size), desc="Encoding codes"):
            batch_codes = raw_codes[i:i+batch_size]
            
            batch_vecs = []
            for code_text in batch_codes:
                try:
                    # 构建图
                    ast_graph, cfg_graph, ddg_graph = model.build_graphs(code_text)
                    
                    # 检查是否至少有一个图
                    has_valid_graph = any([
                        ast_graph is not None and ast_graph.num_nodes > 0,
                        cfg_graph is not None and cfg_graph.num_nodes > 0,
                        ddg_graph is not None and ddg_graph.num_nodes > 0
                    ])
                    
                    if has_valid_graph:
                        # 移到device
                        if ast_graph: ast_graph = ast_graph.to(device)
                        if cfg_graph: cfg_graph = cfg_graph.to(device)
                        if ddg_graph: ddg_graph = ddg_graph.to(device)
                        
                        # 编码
                        multiview_output = model.multiview_encoder(ast_graph, cfg_graph, ddg_graph)
                        code_vec_single = model.output_projection(multiview_output)
                        batch_vecs.append(code_vec_single.cpu())
                    else:
                        # Fallback
                        raise ValueError("No valid graph")
                        
                except Exception as e:
                    # Fallback: 直接tokenize原始代码并编码
                    code_tokens = model.tokenizer(
                        code_text,
                        max_length=256,
                        padding='max_length',
                        truncation=True,
                        return_tensors='pt'
                    ).to(device)
                    code_output = model.nl_encoder(
                        code_tokens['input_ids'],
                        attention_mask=code_tokens['attention_mask']
                    )
                    batch_vecs.append(code_output[1].squeeze(0).cpu())
            
            batch_vec = torch.stack(batch_vecs)
            code_vec = batch_vec if code_vec is None else torch.cat((code_vec, batch_vec), dim=0)
        
        logger.info(f"   ✅ 编码了 {code_vec.shape[0]} 个codes")
        
        # 3. 计算相似度矩阵
        logger.info("   计算相似度矩阵...")
        similarity_matrix = nl_vec.mm(code_vec.T)  # [num_queries, num_codes]
        logger.info(f"   ✅ 相似度矩阵: {similarity_matrix.shape}")
        
        # 4. 使用SEA的evaluation函数计算MRR
        logger.info("   计算MRR...")
        mrr_dict = evaluation.get_mrr(
            similarity_matrix,
            eval_dataset.code_ids,
            eval_dataset.query_ids,
            device=device,
            new_query_ids=eval_dataset.new_query_ids
        )
        mrr = mrr_dict['mrr']
        
        # 5. 使用SEA的evaluation函数计算Recall
        logger.info("   计算Recall...")
        recall_output = evaluation.recall_eval(
            similarity_matrix,
            eval_dataset.code_ids,
            eval_dataset.query_ids,
            num_workers=0,
            new_query_ids=eval_dataset.new_query_ids
        )
        
        # 解析recall输出 (可能是dict或字符串)
        recall_dict = {}
        if isinstance(recall_output, dict):
            # 直接是dict
            recall_dict = recall_output
        else:
            # 字符串格式，需要解析
            for line in recall_output.strip().split('\n'):
                if 'Recall@' in line:
                    parts = line.split(':')
                    if len(parts) == 2:
                        k = parts[0].strip().replace('Recall@', '')
                        value = float(parts[1].strip())
                        recall_dict[f'Recall@{k}'] = value
        
        logger.info("=" * 60)
        logger.info("📊 评估结果:")
        logger.info(f"   MRR: {mrr:.4f}")
        for k, v in sorted(recall_dict.items()):
            if isinstance(v, (int, float)):
                logger.info(f"   {k}: {v:.4f}")
            else:
                logger.info(f"   {k}: {v}")
        logger.info("=" * 60)
        
        return {
            'mrr': mrr,
            **recall_dict
        }


def main():
    # ========================================================================
    # 参数解析
    # ========================================================================
    parser = argparse.ArgumentParser()
    
    # 数据参数
    parser.add_argument("--data_file", type=str, required=True,
                       help="训练数据文件(jsonl格式)")
    parser.add_argument("--output_dir", type=str, default="./output_standalone",
                       help="输出目录")
    parser.add_argument("--root_path", type=str, default="/home/zzj/data/archieve/VisualSearch",
                       help="SEA数据根目录")
    parser.add_argument("--lang", type=str, default="python",
                       help="编程语言")
    parser.add_argument("--do_eval", action="store_true",
                       help="是否在每个epoch后评估")
    
    # 模型参数
    parser.add_argument("--model_name", type=str, 
                       default="./model/graphcodebert-base",
                       help="预训练模型路径")
    parser.add_argument("--code_length", type=int, default=256)
    parser.add_argument("--nl_length", type=int, default=128)
    
    # 训练参数
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_epochs", type=int, default=2)
    parser.add_argument("--learning_rate", type=float, default=2e-5)
    parser.add_argument("--warmup_steps", type=int, default=100)
    parser.add_argument("--num_workers", type=int, default=2)
    
    # 其他参数
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--debug", action="store_true",
                       help="Debug模式（只加载100条数据）")
    
    args = parser.parse_args()
    
    # ========================================================================
    # 初始化
    # ========================================================================
    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    os.makedirs(args.output_dir, exist_ok=True)
    
    logger.info("=" * 60)
    logger.info("🚀 TriGraph 独立训练脚本")
    logger.info("=" * 60)
    logger.info(f"📂 数据文件: {args.data_file}")
    logger.info(f"🤖 模型: {args.model_name}")
    logger.info(f"💻 设备: {device}")
    logger.info(f"📊 Batch size: {args.batch_size}")
    logger.info(f"🔄 Epochs: {args.num_epochs}")
    logger.info(f"🐛 Debug模式: {args.debug}")
    
    # ========================================================================
    # 加载数据
    # ========================================================================
    logger.info("=" * 60)
    logger.info("📚 Loading data...")
    
    tokenizer = RobertaTokenizer.from_pretrained(args.model_name)
    
    train_dataset = CodeSearchDataset(
        data_file=args.data_file,
        tokenizer=tokenizer,
        max_length=args.code_length,
        debug=args.debug
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=True
    )
    
    # 加载验证数据集 (使用SEA的BaseStageCodeSearch)
    valid_dataset = None
    if args.do_eval:
        logger.info("=" * 60)
        logger.info("📊 加载验证数据集...")
        if args.debug:
            logger.info("   🐛 Debug模式：加载完整验证集（用于测试评估流程）")
        logger.info("   ⏳ 这可能需要1-3分钟，请耐心等待...")
        from StageClass_use_ids import BaseStageCodeSearch
        import time
        start_time = time.time()
        
        # 创建args对象用于BaseStageCodeSearch
        eval_args = argparse.Namespace(
            root_path=args.root_path,
            lang=args.lang,
            encoder_name_or_path=args.model_name,
            code_length=args.code_length,
            nl_length=args.nl_length,
            do_debug=args.debug,
            device=args.device,
            neg_candidate=1,
            data_flow_length=64,
            split_type=0,
            window_setting="win_5,win_10",  # window设置格式
            min_line=-1,
            nl_num=1,
            num_workers=0  # 评估时使用0避免序列化问题
        )
        
        logger.info(f"   • 数据路径: {args.root_path}")
        logger.info(f"   • 语言: {args.lang}")
        
        valid_dataset_name = "GraphCodeBERTvalid_" + args.lang
        logger.info(f"   • 数据集名称: {valid_dataset_name}")
        logger.info("   📂 加载文件...")
        
        # 加载验证数据集（注意：BaseStageCodeSearch内部没有进度条，会比较慢）
        print("   ⏳ 正在tokenize queries和codes，请耐心等待...", flush=True)
        valid_dataset = BaseStageCodeSearch(
            dataset=valid_dataset_name,
            code_pre_process_config=[],
            query_pre_process_config=[],
            args=eval_args
        )
        
        elapsed = time.time() - start_time
        logger.info(f"   ✅ 验证数据集加载完成！耗时: {elapsed:.1f}秒")
        logger.info(f"   • Queries数量: {len(valid_dataset.query_ids)}")
        logger.info(f"   • Codes数量: {len(valid_dataset.code_ids)}")
        logger.info(f"   ✅ 验证数据集: {len(valid_dataset.retrieval_code_base_tokened)} codes, "
                   f"{len(valid_dataset.test_query_tokened)} queries")
    
    # ========================================================================
    # 加载模型
    # ========================================================================
    logger.info("=" * 60)
    logger.info("🤖 Loading model...")
    
    config = RobertaConfig.from_pretrained(args.model_name)
    config._attn_implementation = "eager"
    
    model = TriGraph(config, tokenizer, args.model_name)
    model = model.to(device)
    
    num_params = sum(p.numel() for p in model.parameters()) / 1e6
    logger.info(f"✅ Model loaded: {num_params:.1f}M parameters")
    
    # ========================================================================
    # 优化器
    # ========================================================================
    optimizer = AdamW(model.parameters(), lr=args.learning_rate)
    
    total_steps = len(train_loader) * args.num_epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=args.warmup_steps,
        num_training_steps=total_steps
    )
    
    # ========================================================================
    # 训练
    # ========================================================================
    logger.info("=" * 60)
    logger.info("🚀 Starting training...")
    logger.info(f"   Total steps: {total_steps}")
    logger.info(f"   Warmup steps: {args.warmup_steps}")
    
    best_loss = float('inf')
    best_mrr = 0.0
    
    for epoch in range(1, args.num_epochs + 1):
        logger.info(f"\n{'=' * 60}")
        logger.info(f"Epoch {epoch}/{args.num_epochs}")
        logger.info('=' * 60)
        
        # 训练
        avg_loss = train_epoch(model, train_loader, optimizer, scheduler, device, epoch)
        
        logger.info(f"\n✅ Epoch {epoch} completed - Avg Loss: {avg_loss:.4f}")
        
        # 评估 (如果有验证数据集)
        if args.do_eval and valid_dataset is not None:
            eval_results = evaluate_model(model, valid_dataset, device, batch_size=args.batch_size*4)
            current_mrr = eval_results['mrr']
            
            # 保存最佳模型 (根据MRR)
            if current_mrr > best_mrr:
                best_mrr = current_mrr
                best_loss = avg_loss
                checkpoint_path = os.path.join(args.output_dir, "best_model.pt")
                torch.save(model.state_dict(), checkpoint_path)
                logger.info(f"💾 Saved best model (MRR: {best_mrr:.4f}) to {checkpoint_path}")
        else:
            # 保存checkpoint (根据loss)
            if avg_loss < best_loss:
                best_loss = avg_loss
                checkpoint_path = os.path.join(args.output_dir, "best_model.pt")
                torch.save(model.state_dict(), checkpoint_path)
                logger.info(f"💾 Saved best model to {checkpoint_path}")
        
        # 打印图构建统计
        stats = model.graph_build_stats
        success_rate = 100 * stats['success'] / max(stats['total'], 1)
        logger.info(f"\n📊 图构建统计:")
        logger.info(f"   总计: {stats['total']}")
        logger.info(f"   成功: {stats['success']} ({success_rate:.1f}%)")
        logger.info(f"   失败: {stats['failed']}")
    
    logger.info("\n" + "=" * 60)
    logger.info("✅ 训练完成!")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()


