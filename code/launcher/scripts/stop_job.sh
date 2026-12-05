#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# stop_job.sh
#   投递停止信号；agent 主循环会检测到并向训练进程发 SIGTERM/SIGKILL。
# 用法：
#   bash stop_job.sh <job_id>
# ---------------------------------------------------------------------------
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/lib/common.sh"

ensure_runtime_dirs

if [[ $# -lt 1 ]]; then
    echo "用法：bash stop_job.sh <job_id>"
    exit 1
fi

JOB_ID="$1"
FLAG="$DIST_STOP_DIR/${JOB_ID}.stop"

# 幂等：已存在直接成功
if [[ -f "$FLAG" ]]; then
    echo "stop 信号已存在：$FLAG（幂等，无需重复）"
    exit 0
fi

atomic_write "$FLAG" "$(date '+%F %T') stop requested for $JOB_ID"
echo "✅ 已投递停止信号：$FLAG"
echo "   各 GPU 节点的 agent 会在下次轮询时向训练进程发送 SIGTERM；"
echo "   30s 内未退出则发送 SIGKILL。"
echo "   监控状态：bash $DIST_SCRIPTS_DIR/watch_status.sh"
