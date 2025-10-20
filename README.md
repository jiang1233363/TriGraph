# TriGraph

A novel code search model that leverages multi-view graph representations (AST, CFG, DDG) with Graph Attention Networks (GAT) for enhanced code understanding.

## Overview

TriGraph combines three complementary graph views of source code:
- **AST (Abstract Syntax Tree)**: Syntactic structure
- **CFG (Control Flow Graph)**: Execution flow
- **DDG (Data Dependency Graph)**: Data dependencies

These graphs are encoded using GAT layers and fused via attention mechanism to produce rich code representations.

## Features

- ✅ **Multi-view Graph Encoding**: AST + CFG + DDG
- ✅ **Graph Attention Networks**: 1-layer GAT for each view
- ✅ **Hierarchical Pooling**: Efficient graph-level embeddings
- ✅ **Attention Fusion**: Learned fusion of multiple graph views
- ✅ **GraphCodeBERT Integration**: Pre-trained embeddings for node initialization
- ✅ **Efficient Training**: Optimized for large-scale datasets

## Requirements

```
torch>=1.9.0
torch-geometric>=2.0.0
transformers>=4.0.0
tree-sitter>=0.20.0
```

## Quick Start

### Training

```bash
python train.py \
    --data_file /path/to/train.jsonl \
    --output_dir ./output \
    --model_name ./model/graphcodebert-base \
    --batch_size 32 \
    --num_epochs 10 \
    --learning_rate 2e-5
```

### Debug Mode

```bash
python train.py \
    --data_file /path/to/train.jsonl \
    --output_dir ./output_debug \
    --model_name ./model/graphcodebert-base \
    --batch_size 8 \
    --do_debug \
    --do_eval
```

## Project Structure

```
trigraph_training/
├── train.py                    # Main training script
├── StageClass_use_ids.py       # Data loading (SEA-compatible)
├── evaluation.py               # Evaluation metrics (MRR, Recall)
├── GraphCodeBERT.py            # DFG extraction utilities
├── src/
│   ├── ast_builder.py          # AST construction
│   ├── cfg_builder.py          # CFG construction
│   ├── ddg_builder.py          # DDG construction
│   ├── trigraph_encoder.py     # MultiViewEncoder + GraphEncoder
│   ├── graph_pooler.py         # HierarchicalGraphPooler
│   └── node_text_initializer.py # Node embedding initialization
└── model/
    └── graphcodebert-base/     # Pre-trained model
```

## Model Architecture

```
Input Code
    ↓
[AST Builder] [CFG Builder] [DDG Builder]
    ↓              ↓              ↓
  AST Graph     CFG Graph     DDG Graph
    ↓              ↓              ↓
[GAT Layer]   [GAT Layer]   [GAT Layer]
    ↓              ↓              ↓
[Pooling]     [Pooling]     [Pooling]
    ↓              ↓              ↓
    └──────[Attention Fusion]──────┘
                   ↓
            Code Embedding
```

## Training Progress

- **Dataset**: Python code search (457,461 samples)
- **Evaluation**: MRR, Recall@1/5/10
- **Hardware**: NVIDIA GPU (CUDA)
- **Speed**: ~120-180 samples/sec

## Acknowledgments

- **GraphCodeBERT**: Pre-trained model for code understanding
- **SEA**: Evaluation framework and data loading utilities
- **PyTorch Geometric**: Graph neural network library

## License

MIT License

## Citation

If you use TriGraph in your research, please cite:

```bibtex
@software{trigraph2025,
  title={TriGraph: Multi-view Graph Neural Network for Code Search},
  author={Your Name},
  year={2025},
  url={https://github.com/jiang1233363/TriGraph}
}
```
