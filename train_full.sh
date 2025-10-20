#!/bin/bash
cd /data/disk1/zzj/jgy/trigraph_training
export CUDA_VISIBLE_DEVICES=2

nohup python -u train.py \
  --data_file /home/zzj/data/archieve/VisualSearch/GraphCodeBERT_dataset/python/train.jsonl \
  --output_dir ./output_full \
  --root_path /home/zzj/data/archieve/VisualSearch \
  --lang python \
  --model_name ./model/graphcodebert-base \
  --code_length 256 \
  --nl_length 128 \
  --batch_size 32 \
  --num_epochs 10 \
  --learning_rate 2e-5 \
  --warmup_steps 1000 \
  --num_workers 4 \
  --device cuda \
  --do_eval \
  > output_full/training.log 2>&1 &

echo "完整数据集训练已启动"
echo "PID: $!"
echo "日志: output_full/training.log"
echo ""
echo "监控命令:"
echo "  tail -f output_full/training.log"
