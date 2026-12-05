#!/bin/bash
# =============================================================================
# Orchestrator 启动脚本（仅在主节点 node1 运行）
#
# 用法：
#   bash scripts/start_orchestrator.sh --run-id my_run [--total-iters 10]
#
# 前置条件：
#   1. 所有节点已启动 Worker Agent（scripts/start_worker_agent.sh）
#   2. 所有节点已启动 vLLM 推理服务（scripts/start_inference_server.sh）
#   3. 共享盘可访问
#
# 环境变量：
#   LLM_CHAIN_RL_SHARED_ROOT       共享盘根路径
#   LLM_CHAIN_RL_GPU_PLAN          GPU plan 配置
#   LLM_CHAIN_RL_BASE_MODEL_PATH   Base 模型路径
#   LLM_CHAIN_RL_LORA_INIT_PATH    初始 LoRA 权重路径
# =============================================================================

set -e

SHARED_ROOT="${LLM_CHAIN_RL_SHARED_ROOT:-/path/to/workspace}"

# GPU Plan: 优先使用环境变量，否则从 node_registry.json 自动生成
if [[ -n "${LLM_CHAIN_RL_GPU_PLAN:-}" ]]; then
    GPU_PLAN="${LLM_CHAIN_RL_GPU_PLAN}"
else
    REGISTRY_FILE="${SHARED_ROOT}/node_registry.json"
    if [[ -f "${REGISTRY_FILE}" ]]; then
        # 从 node_registry.json 自动提取 host:port:gpu_range 格式
        # 端口来自 Worker Agent 注册信息，避免 Agent 使用非默认端口时仍连接 8090。
        GPU_PLAN=$(python3 -c "
import json, sys
with open('${REGISTRY_FILE}') as f:
    reg = json.load(f)
parts = []
for node in reg.get('nodes', []):
    host = node.get('host', '')
    port = int(node.get('port', 8090) or 8090)
    gpus = node.get('gpu_ids', [])
    if host and gpus:
        parts.append(f'{host}:{port}:{gpus[0]}-{gpus[-1]}')
print(','.join(parts))
")
        if [[ -z "${GPU_PLAN}" ]]; then
            echo "[ERROR] node_registry.json 存在但无法解析 GPU 信息"
            exit 1
        fi
    else
        echo "[ERROR] 未设置 LLM_CHAIN_RL_GPU_PLAN 且 ${REGISTRY_FILE} 不存在"
        echo "  请先启动各节点的 Worker Agent，或手动指定 --gpu-plan 参数"
        exit 1
    fi
fi
LORA_INIT="${LLM_CHAIN_RL_LORA_INIT_PATH:-/path/to/workspace/runs/sftv3_lora_qwen25_7b_rule_based_full}"

# 默认参数
RUN_ID="${RUN_ID:-grpo_run_$(date +%Y%m%d_%H%M%S)}"
TOTAL_ITERS="${TOTAL_ITERS:-10}"
EPISODES_PER_ITER="${EPISODES_PER_ITER:-80}"

# 解析命令行参数（覆盖默认值）
SKIP_TO_TRAIN=""
while [[ $# -gt 0 ]]; do
    case $1 in
        --run-id) RUN_ID="$2"; shift 2 ;;
        --total-iters) TOTAL_ITERS="$2"; shift 2 ;;
        --episodes-per-iter) EPISODES_PER_ITER="$2"; shift 2 ;;
        --gpu-plan) GPU_PLAN="$2"; shift 2 ;;
        --resume) RESUME="--resume"; shift ;;
        --skip-to-train) SKIP_TO_TRAIN="$2"; shift 2 ;;
        *) echo "未知参数: $1"; exit 1 ;;
    esac
done

LOG_DIR="${SHARED_ROOT}/logs"
mkdir -p "${LOG_DIR}"

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_FILE="${LOG_DIR}/orchestrator_${RUN_ID}_${TIMESTAMP}.log"

echo "============================================="
echo " LLM Chain RL Orchestrator"
echo "============================================="
echo "  Run ID:           ${RUN_ID}"
echo "  Total Iters:      ${TOTAL_ITERS}"
echo "  Episodes/Iter:    ${EPISODES_PER_ITER}"
echo "  GPU Plan:         ${GPU_PLAN}"
echo "  Actor Checkpoint: ${LORA_INIT}"
echo "  Shared Root:      ${SHARED_ROOT}"
echo "  Log File:         ${LOG_FILE}"
if [[ -n "${SKIP_TO_TRAIN}" ]]; then
echo "  Skip-to-Train:    ${SKIP_TO_TRAIN}"
fi
echo "============================================="

python3 -m llm_chain_rl.orchestrator.main \
    --run-id "${RUN_ID}" \
    --total-iters "${TOTAL_ITERS}" \
    --episodes-per-iter "${EPISODES_PER_ITER}" \
    --gpu-plan "${GPU_PLAN}" \
    --actor-checkpoint "${LORA_INIT}" \
    ${RESUME:-} \
    ${SKIP_TO_TRAIN:+--skip-to-train "${SKIP_TO_TRAIN}"} \
    2>&1 | tee "${LOG_FILE}"
