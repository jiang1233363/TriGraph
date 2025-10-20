# TriGraph

基于图神经网络的代码搜索模型，结合 AST、CFG 和 DDG 三种图结构。

## 安装

```bash
pip install torch torchvision torchaudio
pip install torch-geometric
pip install transformers tqdm numpy scipy nltk spiral
```

## 使用

### Debug 模式测试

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

### 完整训练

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

## 参数说明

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

## 项目结构

```
trigraph_training/
├── train.py                    # 训练脚本
├── StageClass_use_ids.py      # 数据加载
├── GraphCodeBERT.py           # 工具类
├── evaluation.py              # 评估
└── src/                       # 核心模块
    ├── ast_builder.py         # AST 构建
    ├── cfg_builder.py         # CFG 构建
    ├── ddg_builder.py         # DDG 构建
    ├── trigraph_encoder.py    # 图编码器
    ├── node_text_initializer.py
    └── graph_pooler.py
```

## 测试结果

Debug 模式（100 样本，1 epoch）：

- MRR: 0.0699
- Recall@1: 1.25%
- Recall@5: 10.00%
- Recall@10: 13.75%
- 图构建成功率: 100%

## 许可证

MIT License
