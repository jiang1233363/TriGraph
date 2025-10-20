#!/bin/bash

export CUDA_VISIBLE_DEVICES=2

OUTPUT_DIR="./output_debug"
mkdir -p $OUTPUT_DIR

DATA_FILE="/home/zzj/data/archieve/VisualSearch/GraphCodeBERT_dataset/python/train.jsonl"
ROOT_PATH="/home/zzj/data/archieve/VisualSearch"
MODEL_NAME="./model/graphcodebert-base"

# Debug配置 - 小规模测试
BATCH_SIZE=4
NUM_EPOCHS=1
LEARNING_RATE=2e-5
WARMUP_STEPS=10
NUM_WORKERS=0

echo "╔══════════════════════════════════════════════════════════════╗"
echo "║                                                              ║"
echo "║          🐛 TriGraph Debug 模式                               ║"
echo "║                                                              ║"
echo "╚══════════════════════════════════════════════════════════════╝"
echo ""
echo "📋 Debug配置："
echo "   • 数据集：前100条样本"
echo "   • Batch size：$BATCH_SIZE"
echo "   • Epochs：$NUM_EPOCHS"
echo "   • Learning rate：$LEARNING_RATE"
echo ""
echo "🎯 目的：测试完整图构建器和GNN是否正常工作"
echo ""
echo "🚀 启动debug训练..."
echo ""

PYTHONUNBUFFERED=1 python -u train.py \
    --data_file $DATA_FILE \
    --output_dir $OUTPUT_DIR \
    --root_path $ROOT_PATH \
    --lang python \
    --model_name $MODEL_NAME \
    --code_length 256 \
    --nl_length 128 \
    --batch_size $BATCH_SIZE \
    --num_epochs $NUM_EPOCHS \
    --learning_rate $LEARNING_RATE \
    --warmup_steps $WARMUP_STEPS \
    --num_workers $NUM_WORKERS \
    --device cuda \
    --debug \
    --do_eval 2>&1 | tee $OUTPUT_DIR/debug.log

echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "✅ Debug运行完成！"
echo "   查看日志：cat $OUTPUT_DIR/debug.log"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

