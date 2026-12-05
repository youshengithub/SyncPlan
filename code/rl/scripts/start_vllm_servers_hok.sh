#!/usr/bin/env bash
# =============================================================================
# 启动 7 个 vLLM 服务（每个 GPU 一个，端口 8001-8007）
#
# 模式（环境变量 VLLM_MODE 切换）：
#   merged（默认，推荐用于 RL 训练）：
#     启动前自动 merge(base + SFT_LoRA) → merged 模型，并新建一个全零 dummy LoRA
#     vLLM 加载 merged 作为基模，--lora-modules rl_adapter={dummy_lora} 占位
#     第一轮 rollout: merged + dummy(B=0) ≡ merged ≡ SFT 模型（数学严格等价）
#     训练完成后 hotswap 把真实 RL adapter 推到 rl_adapter 槽位，自然覆盖 dummy
#     ★ 这种方式保证 grpo/grpo_trl 的 KL 锚点（disable_adapter_layers）= SFT
#
#   lora（兼容旧行为）：
#     vLLM 加载 base 作为基模，--lora-modules rl_adapter={SFT_LoRA}
#
# 用法：
#   bash start_vllm_servers_hok.sh                  # 默认 merged 模式启动
#   VLLM_MODE=lora bash start_vllm_servers_hok.sh   # lora 模式启动（旧行为）
#   bash start_vllm_servers_hok.sh stop             # 停止所有服务
#   bash start_vllm_servers_hok.sh status           # 查看服务状态
# =============================================================================

set -euo pipefail

MODEL_BASE="/path/to/workspace/models"
LORA_BASE="/path/to/workspace/models"
LOG_DIR="/tmp/vllm_hok_logs"
PID_FILE="/tmp/vllm_hok.pids"
MANIFEST_FILE="/tmp/vllm_hok_assets.json"
PREPARE_SCRIPT="/path/to/workspace/llm_chain_rl/scripts/prepare_vllm_assets.py"

mkdir -p "$LOG_DIR"

GPU_MEM_UTIL="${VLLM_GPU_MEM_UTIL:-0.9}"
ALLOW_LORA_UPDATING="${VLLM_ALLOW_RUNTIME_LORA_UPDATING:-true}"
VLLM_MODE="${VLLM_MODE:-merged}"
PREPARE_FORCE="${VLLM_PREPARE_FORCE:-0}"

# =============================================================================
# 服务配置：(GPU_ID, 端口, 基础模型, LoRA路径, served-model-name, model_id)
# =============================================================================
declare -a CONFIGS=(
    "0 8001 Qwen2.5-0.5B-Instruct  hok_qwen25_0.5b_lora_v1  hok_qwen25_0.5b  qwen25_0.5b"
    "1 8002 Qwen2.5-1.5B-Instruct  hok_qwen25_1.5b_lora_v1  hok_qwen25_1.5b  qwen25_1.5b"
    "2 8003 Qwen2.5-3B-Instruct    hok_qwen25_3b_lora_v1    hok_qwen25_3b    qwen25_3b"
    "3 8004 Qwen2.5-7B-Instruct    hok_qwen25_7b_lora_v1    hok_qwen25_7b    qwen25_7b"
    "4 8005 Llama-3.2-1B-Instruct  hok_llama32_1b_lora_v1   hok_llama32_1b   llama32_1b"
    "5 8006 Llama-3.2-3B-Instruct  hok_llama32_3b_lora_v1   hok_llama32_3b   llama32_3b"
    "6 8007 Llama-3.1-8B-Instruct  hok_llama31_8b_lora_v1   hok_llama31_8b   llama31_8b"
)

# =============================================================================
# 从 manifest JSON 中查询某个 model_id 对应的字段
# =============================================================================
manifest_get() {
    local model_id=$1
    local field=$2
    python3 -c "
import json, sys
with open('${MANIFEST_FILE}') as f:
    m = json.load(f)
for e in m['models']:
    if e['model_id'] == '${model_id}':
        print(e['${field}'])
        sys.exit(0)
sys.exit(1)
"
}

prepare_assets() {
    if [[ ! -f "${PREPARE_SCRIPT}" ]]; then
        echo "[ERROR] 找不到准备脚本: ${PREPARE_SCRIPT}"
        exit 1
    fi
    echo "[PREPARE] 准备 merged 模型 + dummy LoRA..."
    local extra_args=()
    if [[ "${PREPARE_FORCE}" == "1" ]]; then
        extra_args+=(--force)
    fi
    python3 "${PREPARE_SCRIPT}" \
        --game hok \
        --manifest "${MANIFEST_FILE}" \
        "${extra_args[@]}"
    echo "[PREPARE] 完成，manifest: ${MANIFEST_FILE}"
}

# =============================================================================
# 启动单个服务
# =============================================================================
start_one() {
    local gpu_id=$1
    local port=$2
    local base_model=$3
    local lora_name=$4
    local served_name=$5
    local model_id=$6

    local log_file="${LOG_DIR}/vllm_gpu${gpu_id}_port${port}.log"

    local model_path lora_path
    if [[ "${VLLM_MODE}" == "merged" ]]; then
        model_path=$(manifest_get "${model_id}" "merged") || {
            echo "[ERROR] manifest 中找不到 model_id=${model_id} 的 merged 路径"
            exit 1
        }
        lora_path=$(manifest_get "${model_id}" "dummy_lora") || {
            echo "[ERROR] manifest 中找不到 model_id=${model_id} 的 dummy_lora 路径"
            exit 1
        }
        echo "[START][merged] GPU=${gpu_id} port=${port} merged=$(basename ${model_path}) dummy_lora=$(basename ${lora_path})"
    else
        model_path="${MODEL_BASE}/${base_model}"
        lora_path="${LORA_BASE}/${lora_name}"
        echo "[START][lora]   GPU=${gpu_id} port=${port} base=${base_model} lora=${lora_name}"
    fi

    # 构造基础启动命令
    local base_cmd=(
        vllm serve "${model_path}"
        --served-model-name "${served_name}"
        --tensor-parallel-size 1
        --port "${port}"
        --max-model-len 9684
        --max-num-seqs 128
        --gpu-memory-utilization "${GPU_MEM_UTIL}"
        --dtype bfloat16
        --trust-remote-code
        --enable-lora
        --max-lora-rank 64
        --max-loras 2
        --max-cpu-loras 4
        --disable-custom-all-reduce
    )

    if [[ -d "${lora_path}" ]]; then
        echo "  -> 加载 rl_adapter=${lora_path}"
        CUDA_VISIBLE_DEVICES=${gpu_id} VLLM_ALLOW_RUNTIME_LORA_UPDATING="${ALLOW_LORA_UPDATING}" "${base_cmd[@]}" \
            --lora-modules "rl_adapter=${lora_path}" \
            > "${log_file}" 2>&1 &
    else
        echo "  -> LoRA 路径不存在（${lora_path}），仅启动 base model"
        CUDA_VISIBLE_DEVICES=${gpu_id} VLLM_ALLOW_RUNTIME_LORA_UPDATING="${ALLOW_LORA_UPDATING}" "${base_cmd[@]}" \
            > "${log_file}" 2>&1 &
    fi

    local pid=$!
    echo "${pid}" >> "${PID_FILE}"
    echo "  -> PID=${pid}  log=${log_file}"
}

# =============================================================================
# 停止所有服务（幂等：PID 文件 + 端口占用双重清理）
# =============================================================================
stop_all() {
    echo "[STOP] 停止所有 hok vLLM 服务..."

    if [[ -f "${PID_FILE}" ]]; then
        while read -r pid; do
            if kill -0 "${pid}" 2>/dev/null; then
                kill "${pid}" 2>/dev/null && echo "  -> 已停止 PID=${pid}"
            else
                echo "  -> PID=${pid} 已不存在"
            fi
        done < "${PID_FILE}"
        rm -f "${PID_FILE}"
    else
        echo "  -> 未找到 PID 文件，跳过"
    fi

    for cfg in "${CONFIGS[@]}"; do
        read -r gpu_id port base_model lora_name served_name model_id <<< "${cfg}"
        local pids_on_port
        pids_on_port=$(lsof -ti tcp:"${port}" 2>/dev/null || true)
        if [[ -n "${pids_on_port}" ]]; then
            echo "  -> 端口 ${port} 残留进程: ${pids_on_port}，强制 kill"
            echo "${pids_on_port}" | xargs kill -9 2>/dev/null || true
        fi
    done

    echo "[STOP] 完成"
}

# =============================================================================
# 查看服务状态
# =============================================================================
status_all() {
    echo "============================================================"
    echo "hok vLLM 服务状态  (mode=${VLLM_MODE})"
    echo "============================================================"
    for cfg in "${CONFIGS[@]}"; do
        read -r gpu_id port base_model lora_name served_name model_id <<< "${cfg}"
        if curl -sf "http://localhost:${port}/health" > /dev/null 2>&1; then
            echo "  [UP]   GPU=${gpu_id}  port=${port}  model=${served_name}"
        else
            echo "  [DOWN] GPU=${gpu_id}  port=${port}  model=${served_name}"
        fi
    done
    echo "============================================================"
}

# =============================================================================
# 等待服务就绪
# =============================================================================
wait_ready() {
    local port=$1
    local served_name=$2
    local max_wait=120
    local elapsed=0
    echo -n "  等待 port=${port} 就绪..."
    while ! curl -sf "http://localhost:${port}/health" > /dev/null 2>&1; do
        sleep 5
        elapsed=$((elapsed + 5))
        echo -n "."
        if [[ ${elapsed} -ge ${max_wait} ]]; then
            echo " 超时！"
            return 1
        fi
    done
    echo " OK (${elapsed}s)"
}

# =============================================================================
# 主逻辑
# =============================================================================
CMD="${1:-start}"

case "${CMD}" in
    stop)
        stop_all
        ;;
    status)
        status_all
        ;;
    start)
        echo "[IDEMPOTENT] 检查并清理残留服务..."
        stop_all
        sleep 2

        echo "============================================================"
        echo "启动 7 个 vLLM 服务（hok，mode=${VLLM_MODE}）"
        echo "============================================================"
        echo "基础模型路径: ${MODEL_BASE}"
        echo "日志目录:     ${LOG_DIR}"
        echo "============================================================"

        if [[ "${VLLM_MODE}" == "merged" ]]; then
            prepare_assets
        fi

        for cfg in "${CONFIGS[@]}"; do
            read -r gpu_id port base_model lora_name served_name model_id <<< "${cfg}"
            start_one "${gpu_id}" "${port}" "${base_model}" "${lora_name}" "${served_name}" "${model_id}"
            sleep 2
        done

        echo ""
        echo "============================================================"
        echo "所有服务已在后台启动，等待就绪..."
        echo "============================================================"
        for cfg in "${CONFIGS[@]}"; do
            read -r gpu_id port base_model lora_name served_name model_id <<< "${cfg}"
            wait_ready "${port}" "${served_name}" || true
        done

        echo ""
        echo "============================================================"
        echo "服务端口汇总："
        for cfg in "${CONFIGS[@]}"; do
            read -r gpu_id port base_model lora_name served_name model_id <<< "${cfg}"
            echo "  http://localhost:${port}  ->  ${served_name} (GPU ${gpu_id})"
        done
        echo "============================================================"
        echo "停止命令: bash start_vllm_servers_hok.sh stop"
        echo "状态查看: bash start_vllm_servers_hok.sh status"
        echo "日志查看: tail -f ${LOG_DIR}/vllm_gpu<N>_port<PORT>.log"
        ;;
    *)
        echo "用法: $0 [start|stop|status]"
        exit 1
        ;;
esac
