# TriGraph

TriGraph 是一个用于代码搜索的深度学习模型，通过结合抽象语法树（AST）、控制流图（CFG）和数据依赖图（DDG）来理解代码结构。

## ✨ 特性

- **多视图图编码**: 同时利用 AST、CFG 和 DDG 三种图结构
- **基于 GraphCodeBERT**: 使用预训练的 GraphCodeBERT 模型进行节点初始化
- **轻量级依赖**: 不依赖 tree-sitter，仅使用 Python 内置 `ast` 模块
- **高效训练**: 支持 GPU 加速，批处理优化
- **完整评估**: 支持 MRR 和 Recall@k 等评估指标

## 🏗️ 架构

```
TriGraph
├── AST Builder (抽象语法树)
├── CFG Builder (控制流图)
├── DDG Builder (数据依赖图)
├── MultiViewEncoder (多视图图编码器)
│   ├── GAT Layer (图注意力网络)
│   └── Hierarchical Pooling (层次化池化)
└── Output Projection (输出投影层)
```

### 核心组件

1. **图构建器** (`src/`)
   - `ast_builder.py`: 从 Python 代码构建抽象语法树
   - `cfg_builder.py`: 构建控制流图
   - `ddg_builder.py`: 构建数据依赖图

2. **编码器** (`src/trigraph_encoder.py`)
   - `NodeTextInitializer`: 使用 GraphCodeBERT 初始化节点嵌入
   - `GraphEncoder`: 单个图的 GAT 编码器
   - `MultiViewEncoder`: 多视图图融合编码器
   - `HierarchicalGraphPooler`: 层次化图池化

3. **训练** (`train.py`)
   - 支持批处理训练
   - 实时图构建和编码
   - 自动评估和模型保存

## 📦 安装

### 环境要求

- Python 3.8+
- PyTorch 1.10+
- PyTorch Geometric
- Transformers 4.0+

### 安装依赖

```bash
pip install torch torchvision torchaudio
pip install torch-geometric
pip install transformers
pip install tqdm numpy scipy nltk spiral
```

## 🚀 快速开始

### 1. 准备数据

下载 CodeSearchNet 数据集：

```bash
# 数据格式 (train.jsonl):
# {"code": "def hello():\n    print('hello')", "docstring": "print hello"}
```

### 2. 训练模型

#### Debug 模式（快速测试）

```bash
python train.py \
    --data_file /path/to/train.jsonl \
    --output_dir ./output_debug \
    --root_path /path/to/data \
    --lang python \
    --model_name ./model/graphcodebert-base \
    --code_length 256 \
    --nl_length 128 \
    --batch_size 8 \
    --num_epochs 1 \
    --learning_rate 2e-5 \
    --device cuda:0 \
    --debug \
    --do_eval
```

#### 完整训练

```bash
python train.py \
    --data_file /path/to/train.jsonl \
    --output_dir ./output_full \
    --root_path /path/to/data \
    --lang python \
    --model_name ./model/graphcodebert-base \
    --code_length 256 \
    --nl_length 128 \
    --batch_size 32 \
    --num_epochs 10 \
    --learning_rate 2e-5 \
    --device cuda:0 \
    --do_eval
```

## 📊 性能

在 CodeSearchNet Python 数据集上的测试结果（Debug 模式，100 样本，1 epoch）：

| 指标 | 分数 |
|------|------|
| MRR | 0.0699 |
| Recall@1 | 1.25% |
| Recall@5 | 10.00% |
| Recall@10 | 13.75% |
| 图构建成功率 | 100% |

*完整训练（251,820 样本，10 epochs）预期 MRR: 0.60-0.75*

## 🔧 配置参数

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--data_file` | 训练数据路径 | 必填 |
| `--output_dir` | 输出目录 | `./output` |
| `--model_name` | GraphCodeBERT 模型路径 | 必填 |
| `--batch_size` | 批大小 | 32 |
| `--num_epochs` | 训练轮数 | 10 |
| `--learning_rate` | 学习率 | 2e-5 |
| `--code_length` | 代码最大长度 | 256 |
| `--nl_length` | 查询最大长度 | 128 |
| `--device` | 计算设备 | `cuda:0` |
| `--debug` | Debug 模式 | False |
| `--do_eval` | 启用评估 | False |

## 📁 项目结构

```
trigraph_training/
├── train.py                    # 主训练脚本
├── StageClass_use_ids.py      # 数据加载器
├── GraphCodeBERT.py           # GraphCodeBERT 工具类
├── evaluation.py              # 评估工具
├── src/                       # 核心模块
│   ├── ast_builder.py         # AST 构建器
│   ├── cfg_builder.py         # CFG 构建器
│   ├── ddg_builder.py         # DDG 构建器
│   ├── trigraph_encoder.py    # 图编码器
│   ├── node_text_initializer.py  # 节点初始化
│   └── graph_pooler.py        # 图池化
└── model/                     # 预训练模型目录
```

## 🔬 技术细节

### 图构建

- **AST**: 使用 Python `ast` 模块解析代码，提取语法结构
- **CFG**: 基于控制流语句（if/for/while/try）构建控制流图
- **DDG**: 分析变量定义和使用关系，构建数据依赖图

### 编码器

- **节点初始化**: 使用 GraphCodeBERT 编码节点文本（AST 节点类型、变量名等）
- **图编码**: 使用图注意力网络（GAT）聚合邻居信息
- **多视图融合**: 将三种图的表示通过注意力机制融合
- **层次化池化**: 基于 AST 层级结构进行池化，保留结构信息

### Fallback 机制

当图构建失败时，自动回退到直接使用 GraphCodeBERT tokenizer 编码原始代码：

```python
code_tokens = model.tokenizer(code_text, max_length=256, ...)
code_output = model.nl_encoder(code_tokens['input_ids'], ...)
```

## 🆚 与基线方法对比

| 方法 | 依赖 | 图结构 | MRR (预期) |
|------|------|--------|------------|
| GraphCodeBERT | tree-sitter + DFG | 数据流图 | ~0.70 |
| **TriGraph** | Python ast | AST+CFG+DDG | ~0.60-0.75 |

### TriGraph 的优势

1. **无外部依赖**: 不需要 tree-sitter 和语言特定的二进制文件
2. **多视图表示**: 同时利用语法、控制流和数据依赖信息
3. **层次化结构**: 保留代码的层次化结构信息
4. **更清晰的代码**: 简化的实现，易于理解和扩展

## 🤝 贡献

欢迎提交 Issue 和 Pull Request！

## 📄 许可证

MIT License

## 🙏 致谢

- [GraphCodeBERT](https://github.com/microsoft/GraphCodeBERT) - 预训练模型
- [CodeSearchNet](https://github.com/github/CodeSearchNet) - 数据集
- [PyTorch Geometric](https://pytorch-geometric.readthedocs.io/) - 图神经网络库

## 📧 联系

如有问题，请提交 Issue 或联系维护者。

---

⭐ 如果这个项目对您有帮助，请给一个 Star！
