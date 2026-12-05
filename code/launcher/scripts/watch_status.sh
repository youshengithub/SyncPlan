#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# watch_status.sh
#   遍历 nodes.json 中所有节点，输出每节点的：
#     - 心跳年龄（秒）/ alive 或 stale（>30s 标记 ⚠️）
#     - 最近一次任务的状态（running/done/error）与退出码
#   一次性打印（非循环）；若需循环：watch -n5 bash watch_status.sh
# ---------------------------------------------------------------------------
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/lib/common.sh"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/lib/nodes.sh"

ensure_runtime_dirs

if ! validate_nodes_json; then
    exit 1
fi

NOW=$(date +%s)
STALE_THRESHOLD=30

printf "%-8s %-16s %-7s %-30s %-10s %-10s\n" \
    "NODE" "IP" "RANK" "HEARTBEAT" "LAST_JOB" "STATUS"
printf "%-8s %-16s %-7s %-30s %-10s %-10s\n" \
    "----" "--" "----" "---------" "--------" "------"

while IFS=' ' read -r name rank ip; do
    [[ -z "$name" ]] && continue
    hb_file="$DIST_STATUS_DIR/${name}.heartbeat"
    if [[ -f "$hb_file" ]]; then
        ts=$(awk '{print $1}' "$hb_file" 2>/dev/null)
        if [[ -z "$ts" ]]; then
            hb_str="bad-format"
        else
            age=$(( NOW - ts ))
            if [[ $age -gt $STALE_THRESHOLD ]]; then
                hb_str="⚠️  stale ${age}s"
            else
                hb_str="alive ${age}s"
            fi
        fi
    else
        hb_str="(never)"
    fi

    # 找到最近的 done / error / pid 文件
    last_job=""
    last_state=""
    # 正在 running 的：pid 文件存在且 pid 存活
    for pf in "$DIST_STATUS_DIR/${name}".*.pid; do
        [[ -f "$pf" ]] || continue
        p=$(cat "$pf" 2>/dev/null)
        # 提取 job_id：文件名形如 <name>.<job_id>.pid
        bn=$(basename "$pf" .pid)
        jid="${bn#${name}.}"
        # 只把 mtime 最大的当作 last
        if [[ -z "$last_job" ]] || [[ "$pf" -nt "/tmp/.dist_lastref.$$" ]]; then
            last_job="$jid"
            last_state="running"
            touch -r "$pf" "/tmp/.dist_lastref.$$" 2>/dev/null || true
        fi
    done
    # done / error
    for sf in $(ls -t "$DIST_STATUS_DIR/${name}".*.done 2>/dev/null); do
        bn=$(basename "$sf" .done)
        jid="${bn#${name}.}"
        if [[ -z "$last_job" ]]; then
            last_job="$jid"
            content="$(cat "$sf" 2>/dev/null)"
            ec=$(echo "$content" | grep -oE 'exit_code=[0-9]+' | head -n1 | cut -d= -f2)
            stopped=$(echo "$content" | grep -oE 'stopped=[0-9]+' | head -n1 | cut -d= -f2)
            if [[ "${stopped:-0}" == "1" ]]; then
                last_state="stopped(${ec:-?})"
            elif [[ "${ec:-1}" == "0" ]]; then
                last_state="done(0)"
            else
                last_state="error(${ec:-?})"
            fi
        fi
        break
    done
    rm -f "/tmp/.dist_lastref.$$"

    printf "%-8s %-16s %-7s %-30s %-10s %-10s\n" \
        "$name" "$ip" "$rank" "$hb_str" "${last_job:--}" "${last_state:--}"
done < <(get_all_node_ranks)

echo ""
echo "提示：watch -n5 'bash $0' 可循环刷新"
