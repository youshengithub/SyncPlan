#!/bin/bash
# ═══════════════════════════════════════════════════════════════════
# EIA Offline Evaluator — 一键运行脚本
# ═══════════════════════════════════════════════════════════════════
# 用法:
#   bash run.sh <experiment_dir> [--max_episodes N] [--model MODEL]
#
# 示例:
#   bash run.sh /path/to/workspace/Adaptive-ToM/overcooked/results/v11/syncplan_director_vs_syncplan_director_qwen3.5-397b-a17b
#   bash run.sh /path/to/workspace/Adaptive-ToM/overcooked/results/v11/syncplan_director_vs_syncplan_director_qwen3.5-397b-a17b --max_episodes 3
#
# 步骤:
#   1. 运行 evaluate.py — 调用 LLM 评估每步每 agent 的任务链可行性
#   2. 运行 construct_data.py — 将评估结果转换为 .pt 训练数据
# ═══════════════════════════════════════════════════════════════════

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXP_DIR="$1"

if [ -z "$EXP_DIR" ]; then
    echo "Usage: bash run.sh <experiment_dir> [extra args for evaluate.py]"
    echo ""
    echo "Example:"
    echo "  bash run.sh /path/to/experiment --max_episodes 3"
    exit 1
fi

shift

echo "═══════════════════════════════════════════════════════════════"
echo "  Step 1/2: Running LLM Evaluation"
echo "═══════════════════════════════════════════════════════════════"
python3 "$SCRIPT_DIR/evaluate.py" "$EXP_DIR" "$@"

echo ""
echo "═══════════════════════════════════════════════════════════════"
echo "  Step 2/2: Constructing Training Data (.pt)"
echo "═══════════════════════════════════════════════════════════════"
python3 "$SCRIPT_DIR/construct_data.py" "$EXP_DIR" --L_max 16 --N_max 20 --M 2

echo ""
echo "═══════════════════════════════════════════════════════════════"
echo "  ✅ All done!"
echo "═══════════════════════════════════════════════════════════════"
echo "  训练数据: $EXP_DIR/eia_train_data_offline.pt"
echo ""
echo "  训练命令:"
echo "    cd /path/to/workspace/SyncPlan/eia"
echo "    python train.py --data $EXP_DIR/eia_train_data_offline.pt --L_max 16 --N_max 20 --M 2 --save $EXP_DIR/eia_model_offline.pt"
