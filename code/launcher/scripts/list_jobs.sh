#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# list_jobs.sh
#   列出 jobs/ 下所有任务及其状态（pending / running / done / error）。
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

# 节点名列表
mapfile -t NODE_NAMES < <(get_all_node_names)

shopt -s nullglob
JOBS=( "$DIST_JOBS_DIR"/job_*.json )
if [[ ${#JOBS[@]} -eq 0 ]]; then
    echo "(jobs/ 目录下没有任务)"
    exit 0
fi

printf "%-22s %-9s %-50s %s\n" "JOB_ID" "OVERALL" "PER_NODE_STATUS" "YAML"
printf "%-22s %-9s %-50s %s\n" "------" "-------" "----------------" "----"

# 按时间倒序
mapfile -t JOBS_SORTED < <(printf '%s\n' "${JOBS[@]}" | sort -r)

for jp in "${JOBS_SORTED[@]}"; do
    jid=$(basename "$jp" .json)
    yaml=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1])).get('yaml',''))" "$jp" 2>/dev/null || echo "?")

    parts=""
    overall_done=0
    overall_running=0
    overall_error=0
    overall_pending=0

    for nm in "${NODE_NAMES[@]}"; do
        st="-"
        if [[ -f "$DIST_STATUS_DIR/${nm}.${jid}.done" ]]; then
            content="$(cat "$DIST_STATUS_DIR/${nm}.${jid}.done")"
            ec=$(echo "$content" | grep -oE 'exit_code=[0-9]+' | head -n1 | cut -d= -f2)
            stopped=$(echo "$content" | grep -oE 'stopped=[0-9]+' | head -n1 | cut -d= -f2)
            if [[ "${stopped:-0}" == "1" ]]; then
                st="stopped(${ec:-?})"
                overall_error=$((overall_error+1))
            elif [[ "${ec:-1}" == "0" ]]; then
                st="done(0)"
                overall_done=$((overall_done+1))
            else
                st="error(${ec:-?})"
                overall_error=$((overall_error+1))
            fi
        elif [[ -f "$DIST_STATUS_DIR/${nm}.${jid}.pid" ]]; then
            p=$(cat "$DIST_STATUS_DIR/${nm}.${jid}.pid" 2>/dev/null)
            if [[ -n "$p" ]] && kill -0 "$p" 2>/dev/null; then
                st="running"
                overall_running=$((overall_running+1))
            else
                st="zombie"
                overall_error=$((overall_error+1))
            fi
        elif [[ -f "$DIST_STATUS_DIR/${nm}.${jid}.error" ]]; then
            st="error"
            overall_error=$((overall_error+1))
        else
            st="pending"
            overall_pending=$((overall_pending+1))
        fi
        parts+="${nm}:${st} "
    done

    if   [[ $overall_running -gt 0 ]]; then overall="running"
    elif [[ $overall_error   -gt 0 ]]; then overall="error"
    elif [[ $overall_pending -gt 0 ]]; then overall="pending"
    elif [[ $overall_done    -gt 0 ]]; then overall="done"
    else overall="?"
    fi

    printf "%-22s %-9s %-50s %s\n" "$jid" "$overall" "${parts% }" "$yaml"
done
