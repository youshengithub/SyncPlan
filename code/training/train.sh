#!/bin/bash
# ===========================================================================
# train.sh — LoRA SFT 训练启动脚本（4card · 单卡）
#
# 背景说明（为什么需要这个包装）：
#   1. LLaMA-Factory 0.9.5 的 launcher 固定通过 `torchrun` 拉起训练进程，
#      torchrun 在 venv/bin 下，必须把 venv/bin 放进 PATH，否则报
#      FileNotFoundError: 'torchrun'。
#   2. triton JIT 编译驱动模块需要 Python.h（transformers 的 masking_utils
#      带 torch.compile 会触发 triton），系统 Python 无开发头文件，
#      因此本 venv 必须用 uv 管理的独立 Python 3.12 创建（自带头文件）。
#   3. GPU0 常被 Ollama 的推理模型占用，训练默认钉在 GPU1。
#
# 用法：
#   ./train.sh                 # 用默认配置训练（在本目录下执行）
#   GPU=0 ./train.sh           # 换卡
#   YAML=other.yaml ./train.sh # 换配置
# ===========================================================================
set -e

TRAIN_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
YAML="${YAML:-overcooked_qwen25_7b_lora_4card.yaml}"
GPU="${GPU:-1}"

cd "$TRAIN_DIR"
mkdir -p logs
LOG="$TRAIN_DIR/logs/train_$(date +%Y%m%d_%H%M%S).log"

CUDA_VISIBLE_DEVICES="$GPU" nohup env PATH="$TRAIN_DIR/.venv/bin:$PATH" \
    "$TRAIN_DIR/.venv/bin/llamafactory-cli" train "$YAML" > "$LOG" 2>&1 &

sleep 5
echo "launched pid=$! gpu=$GPU yaml=$YAML"
echo "log=$LOG"
tail -3 "$LOG"
