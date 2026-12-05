#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# stop_agent.sh
#   在 GPU 机端运行：优雅停止本节点的 agent.sh，并连带清理占卡进程组。
#
#   逻辑：
#     1) 找到本节点 agent.sh 主进程（按命令行匹配 "agent.sh <node_name>"）
#     2) 给 agent 发 SIGTERM，agent 的 trap 会自动 stop_burn + 清理 PID 文件
#     3) 兜底：若 agent 已不在或 trap 没生效，手动按 BURN_PID_FILE 杀整个占卡进程组
#
# 用法：
#   bash stop_agent.sh <node_name>
#
#   推荐配合 tmux：
#     tmux send-keys -t dist_agent C-c
#   或者直接：
#     bash stop_agent.sh gpu2
# ---------------------------------------------------------------------------
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/lib/common.sh"

ensure_runtime_dirs

if [[ $# -lt 1 ]]; then
    echo "用法：bash stop_agent.sh <node_name>"
    exit 1
fi

NODE_NAME="$1"
BURN_PID_FILE="$DIST_STATUS_DIR/${NODE_NAME}.burn.pid"
STOP_GRACE_SEC=30

log_info "================================================================"
log_info "  dist_launcher · stop_agent"
log_info "  node_name = $NODE_NAME"
log_info "  hostname  = $(hostname)"
log_info "================================================================"

# ---------------------------------------------------------------------------
# 1) 找 agent.sh 主进程
# ---------------------------------------------------------------------------
# 注意：pgrep -f 会匹配命令行；用 "agent.sh ${NODE_NAME}\b" 限制只杀本节点的 agent
AGENT_PIDS="$(pgrep -f "agent\\.sh[[:space:]]+${NODE_NAME}([[:space:]]|$)" 2>/dev/null || true)"
# 排除当前 stop_agent.sh 自己（理论上不会匹配，但防御一下）
SELF_PID=$$
FILTERED=""
for pid in $AGENT_PIDS; do
    [[ "$pid" == "$SELF_PID" ]] && continue
    FILTERED="$FILTERED $pid"
done
AGENT_PIDS="$(echo $FILTERED | xargs -n1 2>/dev/null || true)"

if [[ -z "$AGENT_PIDS" ]]; then
    log_warn "未找到正在运行的 agent.sh（node=$NODE_NAME）"
else
    log_info "找到 agent 进程：$AGENT_PIDS，发送 SIGTERM ..."
    for pid in $AGENT_PIDS; do
        kill -TERM "$pid" 2>/dev/null || true
    done

    # 等待 agent 退出（trap 会自己清理占卡）
    waited=0
    while [[ $waited -lt $STOP_GRACE_SEC ]]; do
        alive=0
        for pid in $AGENT_PIDS; do
            if kill -0 "$pid" 2>/dev/null; then
                alive=1
                break
            fi
        done
        [[ $alive -eq 0 ]] && break
        sleep 1
        waited=$((waited+1))
    done

    # 仍未退出 -> SIGKILL 兜底
    for pid in $AGENT_PIDS; do
        if kill -0 "$pid" 2>/dev/null; then
            log_warn "agent pid=$pid 未在 ${STOP_GRACE_SEC}s 内退出，发送 SIGKILL"
            kill -KILL "$pid" 2>/dev/null || true
        fi
    done
fi

# ---------------------------------------------------------------------------
# 2) 兜底清理占卡进程组（防止 agent 被 SIGKILL / trap 没生效的情况）
# ---------------------------------------------------------------------------
cleanup_burn() {
    [[ -f "$BURN_PID_FILE" ]] || return 0
    local raw pid pgid
    raw="$(cat "$BURN_PID_FILE" 2>/dev/null || echo '')"
    [[ -z "$raw" ]] && { rm -f "$BURN_PID_FILE"; return 0; }
    if [[ "$raw" == *:* ]]; then
        pid="${raw%%:*}"
        pgid="${raw##*:}"
    else
        pid="$raw"
        pgid="$(ps -o pgid= -p "$pid" 2>/dev/null | tr -d ' ' || true)"
        [[ -z "$pgid" ]] && pgid="$pid"
    fi

    if ! kill -0 "$pid" 2>/dev/null; then
        log_info "占卡 pid=$pid 已不存在，清理 PID 文件"
        rm -f "$BURN_PID_FILE"
        return 0
    fi

    log_info "兜底清理占卡进程组 pid=$pid pgid=$pgid（SIGTERM）"
    if [[ -n "$pgid" ]] && [[ "$pgid" != "0" ]]; then
        kill -TERM -- "-${pgid}" 2>/dev/null || true
    else
        kill -TERM "$pid" 2>/dev/null || true
    fi

    waited=0
    while kill -0 "$pid" 2>/dev/null && [[ $waited -lt $STOP_GRACE_SEC ]]; do
        sleep 1
        waited=$((waited+1))
    done

    if kill -0 "$pid" 2>/dev/null; then
        log_warn "占卡 pid=$pid 未在 ${STOP_GRACE_SEC}s 内退出，SIGKILL 整个进程组"
        if [[ -n "$pgid" ]] && [[ "$pgid" != "0" ]]; then
            kill -KILL -- "-${pgid}" 2>/dev/null || true
        else
            kill -KILL "$pid" 2>/dev/null || true
        fi
    fi

    # pgrep 兜底（worker 子进程可能已游离）
    if [[ -n "$pgid" ]] && [[ "$pgid" != "0" ]]; then
        leftover="$(pgrep -g "$pgid" 2>/dev/null || true)"
        if [[ -n "$leftover" ]]; then
            log_warn "占卡进程组内仍有残留进程：$leftover，强杀"
            kill -KILL $leftover 2>/dev/null || true
        fi
    fi
    rm -f "$BURN_PID_FILE"
}
cleanup_burn

# ---------------------------------------------------------------------------
# 3) 终极兜底：按命令行模式扫一遍 gpu_burn_insist.py
#    （应对 PID 文件丢失但孤儿进程仍占卡的极端情况）
# ---------------------------------------------------------------------------
ORPHANS="$(pgrep -f "gpu_burn_insist\\.py" 2>/dev/null || true)"
if [[ -n "$ORPHANS" ]]; then
    log_warn "检测到孤儿占卡进程（无 PID 文件登记）：$ORPHANS，统一 SIGKILL"
    for p in $ORPHANS; do
        # 杀整个进程组以包含 multiprocessing worker
        ppgid="$(ps -o pgid= -p "$p" 2>/dev/null | tr -d ' ' || true)"
        if [[ -n "$ppgid" ]] && [[ "$ppgid" != "0" ]]; then
            kill -KILL -- "-${ppgid}" 2>/dev/null || true
        else
            kill -KILL "$p" 2>/dev/null || true
        fi
    done
fi

log_info "✅ stop_agent 完成（node=$NODE_NAME）"
log_info "   - agent.sh : 已停止"
log_info "   - 占卡进程  : 已停止（含 multiprocessing worker）"
log_info "   - 心跳文件 : $DIST_STATUS_DIR/${NODE_NAME}.heartbeat 不再更新"
