#!/bin/bash

OUTPUT_DIR="./output"
LOG_FILE="$OUTPUT_DIR/training.log"

echo "╔══════════════════════════════════════════════════════════════╗"
echo "║          🔍 TriGraph 训练监控                                 ║"
echo "╚══════════════════════════════════════════════════════════════╝"
echo ""

PID=$(ps aux | grep 'python train.py' | grep -v grep | awk '{print $2}')

if [ -z "$PID" ]; then
    echo "❌ 训练进程未运行。"
else
    echo "✅ 训练进程运行中"
    echo "   PID: $PID"
    # Get process status (CPU, Memory, Time)
    PROCESS_INFO=$(ps -p $PID -o %cpu,%mem,etime --no-headers)
    CPU_USAGE=$(echo $PROCESS_INFO | awk '{print $1}')
    MEM_USAGE=$(echo $PROCESS_INFO | awk '{print $2}')
    ELAPSED_TIME=$(echo $PROCESS_INFO | awk '{print $3}')
    echo ""
    echo "📊 进程状态："
    echo "   CPU: $CPU_USAGE%   内存: $MEM_USAGE%   运行时间: $ELAPSED_TIME"
fi

echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "📝 最新日志 (最后50行)："
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

if [ -f "$LOG_FILE" ]; then
    tail -n 50 $LOG_FILE
else
    echo "⚠️  日志文件不存在: $LOG_FILE"
fi

echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "💡 提示："
echo "   • 实时查看日志：tail -f $LOG_FILE"
echo "   • 再次运行此脚本查看最新进度"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

