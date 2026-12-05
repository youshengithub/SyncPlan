#!/bin/bash
# monitor_final.sh — 等训练结束后自动汇总结果
LOG=/path/to/workspace/lora_train/logs/train_20261021_204732.log
OUT=/path/to/workspace/runs/overcooked_qwen25_7b_lora_v1

while pgrep -f "torchrun|train.py" >/dev/null; do sleep 30; done

echo "=== TRAINING FINISHED $(date) ==="
echo "--- last progress ---"
tr "\r" "\n" < "$LOG" | grep -oE "[0-9]+/882 \[[^]]*\]" | tail -1
echo "--- output dir ---"
ls "$OUT/" 2>/dev/null
echo "--- loss history per checkpoint ---"
for ckpt in "$OUT"/checkpoint-*; do
  [ -d "$ckpt" ] || continue
  python3 -c "
import json
d = json.load(open('$ckpt/trainer_state.json'))
losses = [round(h['loss'], 4) for h in d['log_history'] if 'loss' in h]
evals = [round(h['eval_loss'], 4) for h in d['log_history'] if 'eval_loss' in h]
print('$(basename $ckpt)', 'train_last3=', losses[-3:], 'evals=', evals)
" 2>/dev/null
done
echo "--- adapter files ---"
ls -la "$OUT"/checkpoint-*/adapter_model.safetensors 2>/dev/null
ls -la "$OUT"/*.png 2>/dev/null
