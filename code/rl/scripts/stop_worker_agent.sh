#!/bin/bash
# =============================================================================
# Worker Agent 停止脚本
# 优雅关闭当前节点上运行的 Worker Agent
#
# 用法：
#   bash scripts/stop_worker_agent.sh
#
# 环境变量：
#   LLM_CHAIN_RL_SHARED_ROOT  共享盘根路径（默认 /path/to/workspace）
# =============================================================================

SHARED_ROOT="${LLM_CHAIN_RL_SHARED_ROOT:-/path/to/workspace}"
LOG_DIR="${SHARED_ROOT}/logs"
HOSTNAME=$(hostname)
PID_FILE="${LOG_DIR}/worker_agent_${HOSTNAME}.pid"

# 优雅关闭超时时间（秒）
GRACEFUL_TIMEOUT=10

stop_agent() {
    # 方式1：通过 PID 文件关闭
    if [ -f "${PID_FILE}" ]; then
        PID=$(cat "${PID_FILE}")
        if [ -n "${PID}" ] && kill -0 "${PID}" 2>/dev/null; then
            echo "[$(date)] 正在停止 Worker Agent (PID=${PID}) on ${HOSTNAME} ..."
            kill "${PID}"

            # 等待进程优雅退出
            WAITED=0
            while kill -0 "${PID}" 2>/dev/null && [ ${WAITED} -lt ${GRACEFUL_TIMEOUT} ]; do
                sleep 1
                WAITED=$((WAITED + 1))
            done

            # 超时则强制终止
            if kill -0 "${PID}" 2>/dev/null; then
                echo "[$(date)] 优雅关闭超时，强制终止 PID=${PID}"
                kill -9 "${PID}" 2>/dev/null
                sleep 1
            fi

            echo "[$(date)] Worker Agent 已停止 (PID=${PID})"
            rm -f "${PID_FILE}"
            return 0
        else
            echo "[$(date)] PID 文件存在但进程 (PID=${PID}) 已不存在，清理 PID 文件"
            rm -f "${PID_FILE}"
        fi
    fi

    # 方式2：通过进程名查找并关闭
    PIDS=$(pgrep -f "llm_chain_rl.worker.agent" 2>/dev/null || true)
    if [ -n "${PIDS}" ]; then
        echo "[$(date)] 通过进程名找到 Worker Agent 进程: ${PIDS}"
        for PID in ${PIDS}; do
            echo "[$(date)] 正在停止 PID=${PID} ..."
            kill "${PID}" 2>/dev/null

            WAITED=0
            while kill -0 "${PID}" 2>/dev/null && [ ${WAITED} -lt ${GRACEFUL_TIMEOUT} ]; do
                sleep 1
                WAITED=$((WAITED + 1))
            done

            if kill -0 "${PID}" 2>/dev/null; then
                echo "[$(date)] 强制终止 PID=${PID}"
                kill -9 "${PID}" 2>/dev/null
            fi
        done
        echo "[$(date)] 所有 Worker Agent 进程已停止"
        return 0
    fi

    echo "[$(date)] 未发现运行中的 Worker Agent on ${HOSTNAME}"
    return 0
}

stop_agent
