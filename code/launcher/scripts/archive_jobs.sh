#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# archive_jobs.sh
#   将 done/error 状态超过 N 天（默认 7）的任务归档到 archive/<YYYYMM>/。
#
# 用法：
#   bash archive_jobs.sh           # 实际执行归档
#   bash archive_jobs.sh --dry-run # 仅打印要归档的文件，不移动
#   bash archive_jobs.sh --days 14 # 阈值 14 天（默认 7）
# ---------------------------------------------------------------------------
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/lib/common.sh"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/lib/nodes.sh"

ensure_runtime_dirs

DRY_RUN=0
DAYS=7
while [[ $# -gt 0 ]]; do
    case "$1" in
        --dry-run) DRY_RUN=1; shift ;;
        --days)    DAYS="$2"; shift 2 ;;
        -h|--help)
            sed -n '2,12p' "$0"; exit 0 ;;
        *) log_error "未知参数：$1"; exit 1 ;;
    esac
done

if ! [[ "$DAYS" =~ ^[0-9]+$ ]] || [[ "$DAYS" -lt 1 ]]; then
    log_error "--days 必须是正整数"
    exit 1
fi

CUTOFF_TS=$(( $(date +%s) - DAYS * 86400 ))
log_info "阈值：$DAYS 天（cutoff ts=$CUTOFF_TS = $(date -d @"$CUTOFF_TS" '+%F %T')）"
[[ $DRY_RUN -eq 1 ]] && log_info "DRY-RUN 模式：不会实际移动文件"

YYYYMM="$(date '+%Y%m')"
ARCHIVE_DEST="$DIST_ARCHIVE_DIR/${YYYYMM}"
mkdir -p "$ARCHIVE_DEST"
MANIFEST="$ARCHIVE_DEST/manifest.txt"

shopt -s nullglob
ARCHIVED_COUNT=0
TOTAL_FILES=0

for jp in "$DIST_JOBS_DIR"/job_*.json; do
    jid=$(basename "$jp" .json)

    # 找出对应的 done/error 标记里最新的时间
    last_state_files=()
    for f in "$DIST_STATUS_DIR"/*."${jid}".done "$DIST_STATUS_DIR"/*."${jid}".error; do
        [[ -f "$f" ]] && last_state_files+=("$f")
    done
    if [[ ${#last_state_files[@]} -eq 0 ]]; then
        # 还没结束，跳过
        continue
    fi

    # 取最大 mtime
    max_mtime=0
    for f in "${last_state_files[@]}"; do
        mt=$(stat -c %Y "$f" 2>/dev/null || echo 0)
        [[ $mt -gt $max_mtime ]] && max_mtime=$mt
    done

    if [[ $max_mtime -gt $CUTOFF_TS ]]; then
        continue
    fi

    log_info "归档 $jid （最近状态时间：$(date -d @"$max_mtime" '+%F %T')）"

    # 收集要归档的文件：job json + 各节点 logs + 状态文件
    files_to_move=( "$jp" )
    for f in "$DIST_LOGS_DIR/${jid}__"*.log; do
        [[ -f "$f" ]] && files_to_move+=("$f")
    done
    for f in "$DIST_STATUS_DIR"/*."${jid}".done \
             "$DIST_STATUS_DIR"/*."${jid}".error \
             "$DIST_STATUS_DIR"/*."${jid}".netchoice \
             "$DIST_STATUS_DIR"/*."${jid}".pid; do
        [[ -f "$f" ]] && files_to_move+=("$f")
    done
    # stop flag
    if [[ -f "$DIST_STOP_DIR/${jid}.stop" ]]; then
        files_to_move+=("$DIST_STOP_DIR/${jid}.stop")
    fi

    for f in "${files_to_move[@]}"; do
        TOTAL_FILES=$((TOTAL_FILES+1))
        if [[ $DRY_RUN -eq 1 ]]; then
            echo "  [DRY] $f -> $ARCHIVE_DEST/"
        else
            mv -f "$f" "$ARCHIVE_DEST/"
        fi
    done
    ARCHIVED_COUNT=$((ARCHIVED_COUNT+1))
done

if [[ $DRY_RUN -ne 1 ]] && [[ $ARCHIVED_COUNT -gt 0 ]]; then
    {
        echo "[$(date '+%F %T')] archived ${ARCHIVED_COUNT} jobs / ${TOTAL_FILES} files (cutoff=${DAYS}d)"
    } >> "$MANIFEST"
fi

log_info "完成：归档任务数=${ARCHIVED_COUNT}, 文件数=${TOTAL_FILES}"
[[ $DRY_RUN -eq 1 ]] && log_info "（DRY-RUN，未实际移动）"
