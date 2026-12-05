#!/bin/bash
# =============================================================================
# 一键停止所有 LLM Chain RL 服务
#
# 停止顺序：
#   1. Orchestrator（主控）
#   2. Worker Agent（各节点任务代理）
#   3. 推理服务（vLLM / publisher）
#   4. 训练进程（accelerate / deepspeed）
#   5. Rollout 子进程
#
# 用法：
#   bash scripts/stop_all.sh [--force]
#
# 选项：
#   --force    跳过优雅关闭，直接 SIGKILL
#
# 环境变量：
#   LLM_CHAIN_RL_SHARED_ROOT  共享盘根路径（默认 /path/to/workspace）
# =============================================================================

SHARED_ROOT="${LLM_CHAIN_RL_SHARED_ROOT:-/path/to/workspace}"
LOG_DIR="${SHARED_ROOT}/logs"
FORCE=false

# 解析参数
while [[ $# -gt 0 ]]; do
    case $1 in
        --force|-f) FORCE=true; shift ;;
        *) shift ;;
    esac
done

# 优雅关闭超时（秒）
GRACEFUL_TIMEOUT=10

# ============================================================
# 工具函数
# ============================================================

kill_by_pattern() {
    local PATTERN="$1"
    local LABEL="$2"

    PIDS=$(pgrep -f "${PATTERN}" 2>/dev/null || true)
    if [ -z "${PIDS}" ]; then
        echo "  [跳过] 未发现 ${LABEL} 进程"
        return 0
    fi

    echo "  [停止] ${LABEL} (PIDs: ${PIDS})"

    if [ "${FORCE}" = true ]; then
        for PID in ${PIDS}; do
            kill -9 "${PID}" 2>/dev/null || true
        done
        echo "  [完成] ${LABEL} 已强制终止"
        return 0
    fi

    # 优雅关闭
    for PID in ${PIDS}; do
        kill "${PID}" 2>/dev/null || true
    done

    # 等待退出
    WAITED=0
    while [ ${WAITED} -lt ${GRACEFUL_TIMEOUT} ]; do
        REMAINING=$(pgrep -f "${PATTERN}" 2>/dev/null || true)
        if [ -z "${REMAINING}" ]; then
            echo "  [完成] ${LABEL} 已优雅退出"
            return 0
        fi
        sleep 1
        WAITED=$((WAITED + 1))
    done

    # 超时强制终止
    REMAINING=$(pgrep -f "${PATTERN}" 2>/dev/null || true)
    if [ -n "${REMAINING}" ]; then
        echo "  [超时] 强制终止 ${LABEL} (PIDs: ${REMAINING})"
        for PID in ${REMAINING}; do
            kill -9 "${PID}" 2>/dev/null || true
        done
    fi
    echo "  [完成] ${LABEL} 已停止"
}

kill_by_pid_file() {
    local PID_FILE="$1"
    local LABEL="$2"

    if [ ! -f "${PID_FILE}" ]; then
        return 1
    fi

    PID=$(cat "${PID_FILE}")
    if [ -z "${PID}" ] || ! kill -0 "${PID}" 2>/dev/null; then
        rm -f "${PID_FILE}"
        return 1
    fi

    echo "  [停止] ${LABEL} (PID=${PID}, from ${PID_FILE})"

    if [ "${FORCE}" = true ]; then
        kill -9 "${PID}" 2>/dev/null || true
    else
        kill "${PID}" 2>/dev/null || true
        WAITED=0
        while kill -0 "${PID}" 2>/dev/null && [ ${WAITED} -lt ${GRACEFUL_TIMEOUT} ]; do
            sleep 1
            WAITED=$((WAITED + 1))
        done
        if kill -0 "${PID}" 2>/dev/null; then
            kill -9 "${PID}" 2>/dev/null || true
        fi
    fi

    rm -f "${PID_FILE}"
    echo "  [完成] ${LABEL} 已停止"
    return 0
}

# ============================================================
# 开始停止
# ============================================================

echo "============================================="
echo " LLM Chain RL - 停止所有服务"
echo "============================================="
echo "  模式: $([ "${FORCE}" = true ] && echo '强制终止' || echo '优雅关闭')"
echo "  共享盘: ${SHARED_ROOT}"
echo "  时间: $(date)"
echo "============================================="
echo ""

# --- 1. 停止 Orchestrator ---
echo "[1/5] 停止 Orchestrator ..."
kill_by_pattern "llm_chain_rl.orchestrator.main" "Orchestrator"
echo ""

# --- 2. 停止 Worker Agent ---
echo "[2/5] 停止 Worker Agent ..."
HOSTNAME=$(hostname)
PID_FILE="${LOG_DIR}/worker_agent_${HOSTNAME}.pid"
if ! kill_by_pid_file "${PID_FILE}" "Worker Agent (PID file)"; then
    kill_by_pattern "llm_chain_rl.worker.agent" "Worker Agent"
fi
echo ""

# --- 3. 停止推理服务 ---
echo "[3/5] 停止推理服务 ..."
kill_by_pattern "llm_chain_rl.inference.publisher" "Inference Publisher"
kill_by_pattern "vllm.entrypoints" "vLLM Server"
echo ""

# --- 4. 停止训练进程 ---
echo "[4/5] 停止训练进程 ..."
kill_by_pattern "llm_chain_rl.train_grpo" "GRPO 训练"
kill_by_pattern "accelerate.commands.launch" "Accelerate Launcher"
kill_by_pattern "deepspeed" "DeepSpeed"
echo ""

# --- 5. 停止 Rollout 子进程 ---
echo "[5/5] 停止 Rollout 子进程 ..."
kill_by_pattern "llm_chain_rl.rollout" "Rollout Worker"
echo ""

# ============================================================
# 最终确认
# ============================================================

echo "============================================="
REMAINING=$(pgrep -f "llm_chain_rl" 2>/dev/null || true)
if [ -n "${REMAINING}" ]; then
    echo " [警告] 仍有残留进程:"
    ps -p $(echo "${REMAINING}" | tr '\n' ',') -o pid,cmd --no-headers 2>/dev/null || true
    echo ""
    echo " 可使用 --force 强制终止:"
    echo "   bash scripts/stop_all.sh --force"
else
    echo " ✓ 所有 LLM Chain RL 服务已完全停止"
fi
echo "============================================="
