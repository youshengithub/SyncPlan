#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# tail_log.sh
#   tail -f 指定 job 的训练日志（默认 master 节点）。
# 用法：
#   bash tail_log.sh <job_id> [<node_name>]
# ---------------------------------------------------------------------------
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/lib/common.sh"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/lib/nodes.sh"

if [[ $# -lt 1 ]]; then
    echo "用法：bash tail_log.sh <job_id> [<node_name>]"
    exit 1
fi

JOB_ID="$1"
NODE="${2:-}"

if [[ -z "$NODE" ]]; then
    # 默认 master = rank=0 的节点
    if ! validate_nodes_json; then exit 1; fi
    MASTER_IP="$(get_master_addr)"
    NODE="$(get_all_node_ranks | awk -v ip="$MASTER_IP" '$3==ip {print $1; exit}')"
    if [[ -z "$NODE" ]]; then
        echo "无法从 nodes.json 推断 master 节点名"
        exit 1
    fi
    echo "(默认跟踪 master 节点: $NODE)"
fi

LOG="$DIST_LOGS_DIR/${JOB_ID}__${NODE}.log"
if [[ ! -f "$LOG" ]]; then
    echo "日志文件不存在：$LOG"
    echo "可能日志尚未生成，等待几秒后重试。"
    # 尝试 tail -F（即使不存在也等待）
    exec tail -F "$LOG"
fi
exec tail -F "$LOG"
