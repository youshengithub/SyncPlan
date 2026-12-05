#!/usr/bin/env bash
# =====================================================================
# 启动一个 vLLM Inference Server（OpenAI 兼容协议）。
#
# 必备特性：
#   --enable-lora           : 支持 LoRA 热加载
#   --served-model-name     : OpenAI 兼容协议下的 model 字段
#
# 关键阈值（max-num-seqs / gpu-memory-utilization 等）留为环境变量占位，
# 由运维方在部署时按机型实际填入。
#
# 用法（部署机器侧）:
#   bash scripts/start_inference_server.sh \
#       --port 8001 \
#       --gpu 0 \
#       --lora-name initial \
#       --lora-path <SHARED_ROOT>/runs/<RUN_ID>/checkpoints/iter_0/
#
# 注意：本脚本只是入口模板，正式部署仍需运维侧 supervisor / systemd 接管。
# =====================================================================

set -euo pipefail

# -------- 默认值（可通过环境变量覆盖） --------
BASE_MODEL="${LLM_CHAIN_RL_BASE_MODEL:-/nas/model/trained_model}"
SERVED_MODEL_NAME="${LLM_CHAIN_RL_SERVED_MODEL_NAME:-trained_model}"
PORT="${LLM_CHAIN_RL_INFER_PORT:-8001}"
HOST="${LLM_CHAIN_RL_INFER_HOST:-0.0.0.0}"
GPU="${CUDA_VISIBLE_DEVICES:-0}"
MAX_NUM_SEQS="${LLM_CHAIN_RL_MAX_NUM_SEQS:-128}"
GPU_MEM_UTIL="${LLM_CHAIN_RL_GPU_MEM_UTIL:-0.85}"
MAX_LORAS="${LLM_CHAIN_RL_MAX_LORAS:-4}"
MAX_LORA_RANK="${LLM_CHAIN_RL_MAX_LORA_RANK:-64}"
DTYPE="${LLM_CHAIN_RL_DTYPE:-bfloat16}"

LORA_NAME=""
LORA_PATH=""

# -------- CLI 参数解析 --------
while [[ $# -gt 0 ]]; do
  case "$1" in
    --port) PORT="$2"; shift 2 ;;
    --host) HOST="$2"; shift 2 ;;
    --gpu) GPU="$2"; shift 2 ;;
    --base-model) BASE_MODEL="$2"; shift 2 ;;
    --served-model-name) SERVED_MODEL_NAME="$2"; shift 2 ;;
    --lora-name) LORA_NAME="$2"; shift 2 ;;
    --lora-path) LORA_PATH="$2"; shift 2 ;;
    --max-num-seqs) MAX_NUM_SEQS="$2"; shift 2 ;;
    --gpu-mem-util) GPU_MEM_UTIL="$2"; shift 2 ;;
    *) echo "未知参数: $1" >&2; exit 2 ;;
  esac
done

export CUDA_VISIBLE_DEVICES="${GPU}"

# 允许 /v1/load_lora_adapter 与 /v1/unload_lora_adapter 运行时端点
# vLLM 0.5+ 默认禁用，必须显式开启才能 hotswap
export VLLM_ALLOW_RUNTIME_LORA_UPDATING="${VLLM_ALLOW_RUNTIME_LORA_UPDATING:-true}"

# -------- 拼装 vLLM 启动参数 --------
ARGS=(
  --model "${BASE_MODEL}"
  --served-model-name "${SERVED_MODEL_NAME}"
  --host "${HOST}"
  --port "${PORT}"
  --enable-lora
  --max-loras "${MAX_LORAS}"
  --max-lora-rank "${MAX_LORA_RANK}"
  --dtype "${DTYPE}"
  --max-num-seqs "${MAX_NUM_SEQS}"
  --gpu-memory-utilization "${GPU_MEM_UTIL}"
)

# 启动时如果指定了初始 LoRA，则注册（运行时也可通过 /v1/load_lora_adapter 增量加载）
if [[ -n "${LORA_NAME}" && -n "${LORA_PATH}" ]]; then
  ARGS+=(--lora-modules "${LORA_NAME}=${LORA_PATH}")
fi

echo "[start_inference_server] CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
echo "[start_inference_server] base_model=${BASE_MODEL}"
echo "[start_inference_server] listen on ${HOST}:${PORT}"
echo "[start_inference_server] command: python -m vllm.entrypoints.openai.api_server ${ARGS[*]}"

exec python -m vllm.entrypoints.openai.api_server "${ARGS[@]}"
