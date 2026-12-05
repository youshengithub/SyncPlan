#!/bin/bash
# =============================================================================
# Worker Agent 启动脚本
# 在每台 GPU 节点上运行此脚本启动常驻 Worker Agent
#
# 用法：
#   bash scripts/start_worker_agent.sh [--port 8090] [--gpu-ids 0-7]
#
# 环境变量：
#   LLM_CHAIN_RL_SHARED_ROOT       共享盘根路径（默认 /path/to/workspace）
#   LLM_CHAIN_RL_ROLLOUT_MODULE    rollout 模块（默认 rollout_real，可选 rollout_stub）
#   LLM_CHAIN_RL_V103_PATH         auto_generate_v103.py 路径
#   LLM_CHAIN_RL_SIMULATOR_DIR     Simulator 目录
#   LLM_CHAIN_RL_LLM_URL           vLLM 推理服务地址
#   LLM_CHAIN_RL_V103_GAMES        每个 episode 跑的局数
#   LLM_CHAIN_RL_V103_WORKERS      并发 worker 数
# =============================================================================

set -e

# -------- Rollout 模式 --------
# 不在 shell 中强行写默认值；由 Python settings 按 环境变量 > config.yaml > 默认值 解析。
ROLLOUT_MODULE_DISPLAY="${LLM_CHAIN_RL_ROLLOUT_MODULE:-config.yaml/default}"

PORT="${1:-8090}"
GPU_IDS="${2:-0,1,2,3,4,5,6,7}"
MAX_CONCURRENT="${3:-80}"
SHARED_ROOT="${LLM_CHAIN_RL_SHARED_ROOT:-/path/to/workspace}"
LOG_DIR="${SHARED_ROOT}/logs"

# 先停止已有的 Worker Agent
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
echo "[$(date)] 检查并停止已有的 Worker Agent ..."
bash "${SCRIPT_DIR}/stop_worker_agent.sh"
echo ""

mkdir -p "${LOG_DIR}"

HOSTNAME=$(hostname)
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_FILE="${LOG_DIR}/worker_agent_${HOSTNAME}_${TIMESTAMP}.log"

echo "[$(date)] 启动 Worker Agent on ${HOSTNAME}"
echo "  端口: ${PORT}"
echo "  GPU IDs: ${GPU_IDS}"
echo "  最大并发: ${MAX_CONCURRENT}"
echo "  Rollout 模块: ${ROLLOUT_MODULE_DISPLAY}"
echo "  共享盘: ${SHARED_ROOT}"
echo "  日志: ${LOG_FILE}"

PYTHON="${PYTHON:-python3}"

nohup ${PYTHON} -m llm_chain_rl.worker.agent \
    --port "${PORT}" \
    --gpu-ids "${GPU_IDS}" \
    --max-concurrent "${MAX_CONCURRENT}" \
    --shared-root "${SHARED_ROOT}" \
    --log-level INFO \
    > "${LOG_FILE}" 2>&1 &

AGENT_PID=$!
echo "[$(date)] Worker Agent 已启动 PID=${AGENT_PID}"
echo "${AGENT_PID}" > "${LOG_DIR}/worker_agent_${HOSTNAME}.pid"
