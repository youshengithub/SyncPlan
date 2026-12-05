#!/bin/bash
# =============================================================================
# 停止训练 & Rollout 进程
#
# 停止以下进程：
#   - v103 (auto_generate_v103) 游戏模拟脚本
#   - sgame_simulator_repeated 模拟器进程
#   - rollout_real 桥接脚本
#   - GRPO / Accelerate / DeepSpeed / torch.distributed 训练进程
#
# 不影响 Orchestrator、Worker Agent、推理服务等其他组件
#
# 用法：
#   bash scripts/stop_training.sh [--force]
#
# 选项：
#   --force    跳过优雅关闭，直接 SIGKILL
# =============================================================================

FORCE=false

# 解析参数
while [[ $# -gt 0 ]]; do
    case $1 in
        --force|-f) FORCE=true; shift ;;
        *) shift ;;
    esac
done

# 优雅关闭超时（秒）
GRACEFUL_TIMEOUT=15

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

    echo "  [停止] ${LABEL} (PIDs: $(echo ${PIDS} | tr '\n' ' '))"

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
        echo "  [超时] 强制终止 ${LABEL} (PIDs: $(echo ${REMAINING} | tr '\n' ' '))"
        for PID in ${REMAINING}; do
            kill -9 "${PID}" 2>/dev/null || true
        done
    fi
    echo "  [完成] ${LABEL} 已停止"
}

# ============================================================
# 开始停止训练
# ============================================================

echo "============================================="
echo " LLM Chain RL - 停止训练 & Rollout 进程"
echo "============================================="
echo "  模式: $([ "${FORCE}" = true ] && echo '强制终止' || echo '优雅关闭')"
echo "  时间: $(date)"
echo "============================================="
echo ""

# --- 1. 停止 v103 主脚本 ---
echo "[1/7] 停止 v103 (auto_generate_v103) ..."
kill_by_pattern "auto_generate_v103" "v103 主脚本"
echo ""

# --- 2. 停止 sgame_simulator 进程 ---
echo "[2/7] 停止 sgame_simulator ..."
kill_by_pattern "sgame_simulator_repeated" "sgame_simulator"
echo ""

# --- 3. 停止 rollout_real 进程 ---
echo "[3/7] 停止 rollout_real ..."
kill_by_pattern "rollout_real" "rollout_real 桥接脚本"
echo ""

# --- 4. 停止 GRPO 训练主进程 ---
echo "[4/7] 停止 GRPO 训练 ..."
kill_by_pattern "llm_chain_rl.train_grpo" "GRPO 训练主进程"
echo ""

# --- 5. 停止 Accelerate Launcher ---
echo "[5/7] 停止 Accelerate ..."
kill_by_pattern "accelerate.commands.launch" "Accelerate Launcher"
echo ""

# --- 6. 停止 DeepSpeed 进程 ---
echo "[6/7] 停止 DeepSpeed ..."
kill_by_pattern "deepspeed" "DeepSpeed"
echo ""

# --- 7. 停止 torch.distributed 残留进程 ---
echo "[7/7] 停止 torch.distributed 残留 ..."
kill_by_pattern "torch.distributed" "torch.distributed"
echo ""

# ============================================================
# 清理 GPU 显存（可选）
# ============================================================

# 检查是否有残留的 python 训练进程占用 GPU
echo "---------------------------------------------"
echo " 检查 GPU 占用情况 ..."
if command -v nvidia-smi &>/dev/null; then
    GPU_PROCS=$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader 2>/dev/null || true)
    if [ -n "${GPU_PROCS}" ]; then
        echo "  [警告] 仍有进程占用 GPU:"
        echo "${GPU_PROCS}" | sed 's/^/    /'
        echo ""
        echo "  如需强制释放 GPU，请运行:"
        echo "    bash scripts/stop_training.sh --force"
        echo "  或手动 kill 对应 PID"
    else
        echo "  ✓ GPU 无残留训练进程"
    fi
else
    echo "  [跳过] nvidia-smi 不可用"
fi

echo ""
echo "============================================="
echo " ✓ 训练 & Rollout 进程清理完成"
echo "============================================="
