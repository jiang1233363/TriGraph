#!/bin/bash

export CUDA_VISIBLE_DEVICES=2

OUTPUT_DIR="./output"
mkdir -p $OUTPUT_DIR

DATA_FILE="/home/zzj/data/archieve/VisualSearch/GraphCodeBERT_dataset/python/train.jsonl"
ROOT_PATH="/home/zzj/data/archieve/VisualSearch"
MODEL_NAME="./model/graphcodebert-base"

# 训练配置
BATCH_SIZE=8
NUM_EPOCHS=10
LEARNING_RATE=2e-5
WARMUP_STEPS=100
NUM_WORKERS=0

# 检查是否有训练进程在运行
PID=$(ps aux | grep 'python train.py' | grep -v grep | awk '{print $2}')
if [ ! -z "$PID" ]; then
    echo "⚠️  检测到正在运行的训练进程 (PID: $PID)，停止中..."
    kill $PID
    sleep 5
fi

echo "╔══════════════════════════════════════════════════════════════╗"
echo "║                                                              ║"
echo "║          🚀 TriGraph 训练启动                                 ║"
echo "║                                                              ║"
echo "╚══════════════════════════════════════════════════════════════╝"
echo ""
echo "📋 训练配置："
echo "   • 数据集：Python完整训练集 (412,178样本)"
echo "   • Batch size：$BATCH_SIZE"
echo "   • Epochs：$NUM_EPOCHS"
echo "   • Learning rate：$LEARNING_RATE"
echo "   • GPU：2"
echo ""
echo "📂 输出目录：$OUTPUT_DIR"
echo ""
echo "🚀 启动训练..."
echo ""

PYTHONUNBUFFERED=1 nohup python -u train.py \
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
    --do_eval \
    > $OUTPUT_DIR/training.log 2>&1 &

echo "✅ 训练已启动 (PID: $!)"
echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "📊 监控命令："
echo "   查看日志：tail -f ./output/training.log"
echo "   查看进度：./monitor.sh"
echo "   检查进程：ps aux | grep train.py"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""
echo "💡 提示：训练时间较长，建议使用screen或tmux"
echo ""

