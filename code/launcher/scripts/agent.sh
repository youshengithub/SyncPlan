#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# agent.sh
#   GPU 机端常驻 agent。负责：
#     - 周期扫描 jobs/，按本节点 rank 拉起 llamafactory-cli train
#     - 后台心跳协程
#     - idle 时拉起占卡进程；训练前停掉占卡，训练后重新拉起
#     - 任务停止信号（stop/<job_id>.stop）
#     - 节点拓扑热重载（按 nodes.json 的 version 字段）
#     - W&B 环境变量注入
#
# 用法：
#   bash agent.sh <node_name>
#   推荐用 tmux 持久化：tmux new -s dist_agent  ;  bash agent.sh gpu1
# ---------------------------------------------------------------------------
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/lib/common.sh"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/lib/nodes.sh"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/lib/network_probe.sh"

ensure_runtime_dirs

if [[ $# -lt 1 ]]; then
    log_error "用法：bash agent.sh <node_name>"
    exit 1
fi
NODE_NAME="$1"

AGENT_LOG="$DIST_LOGS_DIR/${NODE_NAME}.agent.log"
HEARTBEAT_FILE="$DIST_STATUS_DIR/${NODE_NAME}.heartbeat"
BURN_PID_FILE="$DIST_STATUS_DIR/${NODE_NAME}.burn.pid"
BURN_LOG_FILE="$DIST_LOGS_DIR/${NODE_NAME}.burn.log"
BURN_ERR_FILE="$DIST_STATUS_DIR/${NODE_NAME}.burn.error"

POLL_INTERVAL=5
HEARTBEAT_INTERVAL=10
STOP_GRACE_SEC=30

# 子协程 PID
HEARTBEAT_PID=""

# ---------------------------------------------------------------------------
# 重定向 agent 自身 stdout/stderr 到 AGENT_LOG（同时保留 tty 原输出）
# ---------------------------------------------------------------------------
exec > >(tee -a "$AGENT_LOG") 2>&1

log_info "================================================================"
log_info "  dist_launcher · agent 启动"
log_info "  node_name = $NODE_NAME"
log_info "  hostname  = $(hostname)"
log_info "  DIST_ROOT = $DIST_ROOT"
log_info "================================================================"

# ---------------------------------------------------------------------------
# nodes.json 校验 + 加载
# ---------------------------------------------------------------------------
if ! validate_nodes_json; then
    log_error "nodes.json 校验失败，agent 无法启动"
    exit 1
fi
if ! load_nodes "$NODE_NAME"; then
    log_error "本节点 name=$NODE_NAME 未在 nodes.json 中找到，agent 无法启动"
    exit 1
fi
log_info "已加载本节点配置：rank=$NODE_RANK ip=$NODE_IP_LOCAL master=$MASTER_ADDR:$MASTER_PORT"

# ---------------------------------------------------------------------------
# 启动时网卡探测
# ---------------------------------------------------------------------------
log_info "----------- network_probe -----------"
probe_network "$NODE_NAME"
log_info "------------------------------------"
if [[ "${PROBE_FATAL:-0}" == "1" ]]; then
    log_warn "本节点必备网卡缺失（FATAL），后续任务将以 error 收尾，但 agent 主循环继续运行"
fi
if [[ "${PROBE_LIBIBVERBS_OK:-0}" != "1" ]] && [[ -n "${NCCL_IB_HCA_CFG:-}" ]]; then
    log_crit "libibverbs.so.1 未安装，但 nodes.json 声明了 nccl_ib_hca=$NCCL_IB_HCA_CFG。
NCCL 将被迫降级到 socket fallback，性能会下降几个数量级。
强烈建议安装：
  CentOS/TencentOS: yum install -y libibverbs librdmacm rdma-core
  Ubuntu/Debian   : apt-get install -y libibverbs1 librdmacm1 ibverbs-providers rdma-core ibverbs-utils"
fi

# ===========================================================================
# 占卡进程子模块
# ===========================================================================
is_burn_disabled() {
    [[ -f "$DIST_BURN_DISABLED_FLAG" ]]
}

# BURN_PID_FILE 内容格式（向后兼容）：
#   - 旧格式：仅一个 pid（例如 "5386"）
#   - 新格式："pid:pgid"（例如 "5386:5386"），便于按进程组清理 fork 出的 worker
read_burn_pid_pgid() {
    # 输出 "pid pgid"（用空格分隔），失败返回非零
    [[ -f "$BURN_PID_FILE" ]] || return 1
    local raw pid pgid
    raw="$(cat "$BURN_PID_FILE" 2>/dev/null || echo '')"
    [[ -z "$raw" ]] && return 1
    if [[ "$raw" == *:* ]]; then
        pid="${raw%%:*}"
        pgid="${raw##*:}"
    else
        pid="$raw"
        # 旧 pid 文件没有 pgid，尽量用 ps 推断；推断失败就用 pid 作为兜底
        pgid="$(ps -o pgid= -p "$pid" 2>/dev/null | tr -d ' ' || true)"
        [[ -z "$pgid" ]] && pgid="$pid"
    fi
    [[ -z "$pid" ]] && return 1
    echo "$pid $pgid"
}

is_burn_running() {
    local pp
    pp="$(read_burn_pid_pgid 2>/dev/null || true)"
    [[ -z "$pp" ]] && return 1
    local pid="${pp%% *}"
    if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
        return 0
    fi
    return 1
}

start_burn() {
    if is_burn_disabled; then
        log_info "burn.disabled 存在，跳过占卡进程拉起"
        return 0
    fi
    if is_burn_running; then
        return 0
    fi
    if [[ ! -f "$BURN_SCRIPT" ]]; then
        atomic_write "$BURN_ERR_FILE" "$(date '+%F %T') 占卡脚本不存在：$BURN_SCRIPT"
        log_warn "占卡脚本不存在：$BURN_SCRIPT；跳过占卡，不影响训练"
        return 0
    fi
    log_info "拉起占卡进程：python3 $BURN_SCRIPT"
    # 用 setsid 让占卡进程独立成会话/进程组的 leader（PID==PGID），
    # 这样 stop_burn 时可以一次性 kill 整个进程组，覆盖 multiprocessing fork 出的所有 worker。
    setsid bash -c "exec python3 '$BURN_SCRIPT' >>'$BURN_LOG_FILE' 2>&1" </dev/null &
    local pid=$!
    # setsid 后该子进程是其 PGID 的 leader，所以 pgid == pid（理论上）
    local pgid
    pgid="$(ps -o pgid= -p "$pid" 2>/dev/null | tr -d ' ' || true)"
    [[ -z "$pgid" ]] && pgid="$pid"
    echo "${pid}:${pgid}" | atomic_write_stdin "$BURN_PID_FILE"
    # 简单 health 检查
    sleep 1
    if ! kill -0 "$pid" 2>/dev/null; then
        atomic_write "$BURN_ERR_FILE" "$(date '+%F %T') 占卡进程拉起后立即退出，pid=$pid pgid=$pgid"
        log_warn "占卡进程拉起失败（已立即退出），但不影响训练"
        rm -f "$BURN_PID_FILE"
    else
        log_info "占卡进程已拉起 pid=$pid pgid=$pgid"
        rm -f "$BURN_ERR_FILE"
    fi
}

stop_burn() {
    local pp pid pgid
    pp="$(read_burn_pid_pgid 2>/dev/null || true)"
    if [[ -z "$pp" ]]; then
        rm -f "$BURN_PID_FILE"
        return 0
    fi
    pid="${pp%% *}"
    pgid="${pp##* }"
    if ! kill -0 "$pid" 2>/dev/null; then
        rm -f "$BURN_PID_FILE"
        return 0
    fi
    # gpu_burn_insist.py 使用 multiprocessing 会 fork 出每张 GPU 一个 worker 子进程，
    # 必须按进程组（PGID）一并杀掉，否则主进程被杀但 worker 仍持有显存。
    log_info "停止占卡进程 pid=$pid pgid=$pgid（SIGTERM 整个进程组，最多等 ${STOP_GRACE_SEC}s）"
    if [[ -n "$pgid" ]] && [[ "$pgid" != "0" ]]; then
        kill -TERM -- "-${pgid}" 2>/dev/null || true
    else
        kill -TERM "$pid" 2>/dev/null || true
    fi
    local waited=0
    while kill -0 "$pid" 2>/dev/null && [[ $waited -lt $STOP_GRACE_SEC ]]; do
        sleep 1
        waited=$((waited+1))
    done
    if kill -0 "$pid" 2>/dev/null; then
        log_warn "占卡进程未在 ${STOP_GRACE_SEC}s 内退出，发送 SIGKILL"
        if [[ -n "$pgid" ]] && [[ "$pgid" != "0" ]]; then
            kill -KILL -- "-${pgid}" 2>/dev/null || true
        else
            kill -KILL "$pid" 2>/dev/null || true
        fi
        sleep 1
    fi
    # 兜底：用 pgrep 兜一遍属于该进程组的孤儿
    if [[ -n "$pgid" ]] && [[ "$pgid" != "0" ]]; then
        local leftover
        leftover="$(pgrep -g "$pgid" 2>/dev/null || true)"
        if [[ -n "$leftover" ]]; then
            log_warn "占卡进程组内仍有残留进程：$leftover，强杀"
            kill -KILL $leftover 2>/dev/null || true
        fi
    fi
    rm -f "$BURN_PID_FILE"
}

# ===========================================================================
# 训练前清理：上一轮失败/被杀的训练残留进程 + MASTER_PORT 占用
# ---------------------------------------------------------------------------
#   背景：torchrun 主进程被 SIGKILL 后，elastic agent 监听的 rendezvous TCPStore
#         端口（默认 29500）以及 worker python 子进程经常残留，下一次启动会报
#         EADDRINUSE。这里在每次 run_training 开始前做一次本节点防御性清理。
#
#   策略：
#     1) 用 pgrep 找匹配 cmdline 的残留：torchrun / llamafactory_cli / launcher.py
#        / LLaMA-Factory/src 等关键词，但排除当前 agent 自己的 PID 和 PPID。
#     2) 如果端口 $port 仍被占用，用 fuser/ss/lsof 任意可用工具找到 PID 并杀。
#     3) SIGTERM -> 等待 5s -> SIGKILL 兜底。
#     4) 全程仅 log，不阻断训练；杀错风险低（只匹配 torchrun/llamafactory 关键词）。
# ===========================================================================
pre_train_cleanup_ghosts() {
    local jid="$1"
    local port="$2"
    local tlog="$3"
    local self_pid=$$
    local self_ppid=${PPID:-0}

    # ---- 1) 找残留训练进程（按 cmdline 关键词）----
    local pattern='torchrun|llamafactory-cli|llamafactory/launcher\.py|LLaMA-Factory/src/llamafactory'
    local pids=""
    if command -v pgrep >/dev/null 2>&1; then
        pids="$(pgrep -af "$pattern" 2>/dev/null \
                 | awk -v me="$self_pid" -v pa="$self_ppid" '$1!=me && $1!=pa {print $1}' \
                 | sort -u | xargs)"
    fi

    # ---- 2) 找占用 MASTER_PORT 的 PID ----
    local port_pids=""
    if [[ -n "$port" ]]; then
        # 优先 fuser（最简洁可靠）
        if command -v fuser >/dev/null 2>&1; then
            port_pids="$(fuser -n tcp "$port" 2>/dev/null | tr -s ' ' '\n' | grep -E '^[0-9]+$' | sort -u | xargs)"
        fi
        # 退路：ss -tlnp
        if [[ -z "$port_pids" ]] && command -v ss >/dev/null 2>&1; then
            port_pids="$(ss -tlnpH "sport = :$port" 2>/dev/null \
                          | grep -oE 'pid=[0-9]+' | cut -d= -f2 | sort -u | xargs)"
        fi
        # 再退路：lsof
        if [[ -z "$port_pids" ]] && command -v lsof >/dev/null 2>&1; then
            port_pids="$(lsof -nP -iTCP:"$port" -sTCP:LISTEN -t 2>/dev/null | sort -u | xargs)"
        fi
        # 排除 agent 自身
        if [[ -n "$port_pids" ]]; then
            port_pids="$(echo "$port_pids" | tr ' ' '\n' \
                          | awk -v me="$self_pid" -v pa="$self_ppid" '$1!=me && $1!=pa' \
                          | xargs)"
        fi
    fi

    # 合并去重
    local all_pids
    all_pids="$(echo "$pids $port_pids" | tr ' ' '\n' | grep -E '^[0-9]+$' | sort -u | xargs)"

    if [[ -z "$all_pids" ]]; then
        echo "[$(date '+%F %T')] [pre-cleanup] no ghost train procs / port $port free" >>"$tlog"
        return 0
    fi

    log_warn "[$jid] 发现训练残留进程：$all_pids（端口 $port 占用：${port_pids:-none}），先 SIGTERM"
    echo "[$(date '+%F %T')] [pre-cleanup] kill -TERM $all_pids (port=$port)" >>"$tlog"
    kill -TERM $all_pids 2>/dev/null || true

    # 等最多 5s
    local waited=0
    while [[ $waited -lt 5 ]]; do
        local still=""
        for p in $all_pids; do
            kill -0 "$p" 2>/dev/null && still="$still $p"
        done
        [[ -z "${still// /}" ]] && break
        sleep 1
        waited=$((waited+1))
    done

    # 仍在 -> SIGKILL
    local still=""
    for p in $all_pids; do
        kill -0 "$p" 2>/dev/null && still="$still $p"
    done
    if [[ -n "${still// /}" ]]; then
        log_warn "[$jid] 残留进程未在 5s 内退出，SIGKILL：$still"
        echo "[$(date '+%F %T')] [pre-cleanup] kill -KILL$still" >>"$tlog"
        kill -KILL $still 2>/dev/null || true
        sleep 1
    fi

    # 二次确认端口
    if [[ -n "$port" ]] && command -v ss >/dev/null 2>&1; then
        if ss -tlnH "sport = :$port" 2>/dev/null | grep -q LISTEN; then
            log_warn "[$jid] 端口 $port 仍被占用，本次训练可能仍会 EADDRINUSE。请人工排查。"
            echo "[$(date '+%F %T')] [pre-cleanup][WARN] port $port still in use after cleanup" >>"$tlog"
        else
            echo "[$(date '+%F %T')] [pre-cleanup] port $port released" >>"$tlog"
        fi
    fi
}

# ===========================================================================
# 内存盘数据集准备（ramdisk）
# ---------------------------------------------------------------------------
#   动机：NAS 随机 IO 在 8K cutoff_len + 大 epoch 场景下会是主要瓶颈。
#   思路：训练拉起前，由本节点 agent 把 yaml 中的 dataset_dir 复制一份到
#         /dev/shm/dist_launcher_data/<job_id>/<basename>，然后生成一份临时 yaml
#         把 dataset_dir 指向内存盘路径，传给 llamafactory-cli train。
#   只复制数据集，模型不动（模型只读一次，复制不划算）。
#   训练结束 / 出错 / agent 退出 都会清理。
# ===========================================================================

# 设置成为该节点上 ramdisk 总路径（不包含 job_id）
RAMDISK_BASE_DIR=""
# prepare_ramdisk_dataset 的输出【全局变量】：不依赖 stdout（避免被 tee 重定向干扰）
RAMDISK_EFFECTIVE_YAML=""

# 提取 yaml 中的 dataset_dir / output_dir / dataset 字段
yaml_get_field() {
    # $1=yaml_path  $2=field名
    local yp="$1" key="$2"
    YP="$yp" KEY="$key" python3 - <<'PY' 2>/dev/null
import os, re, sys
p = os.environ["YP"]; k = os.environ["KEY"]
try:
    with open(p, 'r', encoding='utf-8') as f:
        for raw in f:
            line = raw.split('#', 1)[0].rstrip()
            m = re.match(rf'^\s*{re.escape(k)}\s*:\s*(.+?)\s*$', line)
            if m:
                v = m.group(1).strip().strip('"').strip("'")
                print(v)
                break
except Exception:
    pass
PY
}

# 获取路径可用空间（KB）
get_avail_kb() {
    df -Pk "$1" 2>/dev/null | awk 'NR==2 {print $4}'
}
# 获取路径总占用（KB）
get_size_kb() {
    du -sk "$1" 2>/dev/null | awk '{print $1}'
}

# 准备内存盘数据集：
#   输入：$1=ramdisk_root  $2=job_id  $3=src_yaml_path  $4=train_log
#   输出：设置全局变量 RAMDISK_EFFECTIVE_YAML 为最终使用的 yaml 路径
#         （未启用 / 失败 / 跳过时为原 yaml 路径）
#   副作用：设置 RAMDISK_BASE_DIR=<ramdisk_root>/<job_id>【仅在复制成功时】
prepare_ramdisk_dataset() {
    local rd_root="$1" jid="$2" src_yaml="$3" tlog="$4"
    RAMDISK_EFFECTIVE_YAML="$src_yaml"
    RAMDISK_BASE_DIR=""

    # 未启用 → 返回原 yaml
    if [[ "${RAMDISK_ENABLED_J:-0}" != "1" ]]; then
        return 0
    fi

    # 解析 yaml 中的 dataset_dir
    local ds_dir
    ds_dir="$(yaml_get_field "$src_yaml" dataset_dir || true)"
    if [[ -z "$ds_dir" ]] || [[ ! -d "$ds_dir" ]]; then
        log_warn "[$jid] ramdisk 启用但 yaml 中 dataset_dir 未找到或不是目录：'$ds_dir'，跳过复制。"
        echo "[$(date '+%F %T')] [ramdisk] dataset_dir 未找到或不存在，跳过复制" >>"$tlog"
        return 0
    fi

    # 计算源/目路径
    local ds_basename target_dir local_base
    ds_basename="$(basename "$ds_dir")"
    local_base="${rd_root}/${jid}"
    target_dir="${local_base}/${ds_basename}"
    mkdir -p "$local_base"

    # 空间检查（1.5x 冗余）
    local need_kb avail_kb
    need_kb="$(get_size_kb "$ds_dir")"
    avail_kb="$(get_avail_kb "$rd_root")"
    if [[ -z "$need_kb" ]] || [[ -z "$avail_kb" ]]; then
        log_warn "[$jid] ramdisk 空间检查失败，跳过复制。"
        return 0
    fi
    local need_kb_15=$(( need_kb * 3 / 2 ))
    if [[ "$avail_kb" -lt "$need_kb_15" ]]; then
        log_warn "[$jid] ramdisk 空间不足：需 ~$((need_kb_15/1024))MB（含 1.5x 冗余），可用 $((avail_kb/1024))MB。降级走原 NAS 路径。"
        echo "[$(date '+%F %T')] [ramdisk] 空间不足，跳过：need=${need_kb}KB avail=${avail_kb}KB" >>"$tlog"
        return 0
    fi

    # rsync 优先（增量+快），否则 cp -a
    log_info "[$jid] ramdisk 复制 dataset_dir：$ds_dir -> $target_dir  (~$((need_kb/1024))MB)"
    echo "[$(date '+%F %T')] [ramdisk] copy begin: $ds_dir -> $target_dir (~$((need_kb/1024))MB)" >>"$tlog"
    local t0=$(date +%s)
    if command -v rsync >/dev/null 2>&1; then
        if ! rsync -a --delete "$ds_dir/" "$target_dir/" >>"$tlog" 2>&1; then
            log_warn "[$jid] ramdisk rsync 失败，回退原 NAS 路径。"
            rm -rf "$local_base" 2>/dev/null || true
            return 0
        fi
    else
        rm -rf "$target_dir" 2>/dev/null || true
        if ! cp -a "$ds_dir" "$target_dir" >>"$tlog" 2>&1; then
            log_warn "[$jid] ramdisk cp 失败，回退原 NAS 路径。"
            rm -rf "$local_base" 2>/dev/null || true
            return 0
        fi
    fi
    local t1=$(date +%s)
    log_info "[$jid] ramdisk 复制完成，耗时 $((t1-t0))s"
    echo "[$(date '+%F %T')] [ramdisk] copy done in $((t1-t0))s" >>"$tlog"

    # 生成一份临时 yaml，把 dataset_dir 改指 ramdisk。
    local tmp_yaml="${local_base}/$(basename "$src_yaml" .yaml).ram.yaml"
    SRC_Y="$src_yaml" NEW_DS="$target_dir" OUT_Y="$tmp_yaml" python3 - <<'PY'
import os, re, sys
src = os.environ["SRC_Y"]
new_ds = os.environ["NEW_DS"]
out = os.environ["OUT_Y"]
lines = open(src, 'r', encoding='utf-8').readlines()
repl = []
hit = False
for ln in lines:
    # 保留原始缩进与注释；只重写 dataset_dir 一行
    m = re.match(r'^(\s*)dataset_dir\s*:\s*(.*?)(\s*#.*)?$', ln.rstrip("\n"))
    if m and not hit:
        indent = m.group(1)
        comment = m.group(3) or ""
        repl.append(f"{indent}dataset_dir: {new_ds}{comment}\n")
        hit = True
    else:
        repl.append(ln)
if not hit:
    repl.append(f"\ndataset_dir: {new_ds}\n")
open(out, 'w', encoding='utf-8').writelines(repl)
PY
    if [[ ! -f "$tmp_yaml" ]]; then
        log_warn "[$jid] ramdisk yaml 生成失败，回退原 yaml。"
        rm -rf "$local_base" 2>/dev/null || true
        return 0
    fi
    log_info "[$jid] ramdisk yaml 已生成：$tmp_yaml"
    echo "[$(date '+%F %T')] [ramdisk] effective yaml: $tmp_yaml" >>"$tlog"
    # 只有复制成功且 yaml 生成成功后，才设置这两个变量【供后续清理使用】
    RAMDISK_BASE_DIR="$local_base"
    RAMDISK_EFFECTIVE_YAML="$tmp_yaml"
    return 0
}

# 清理某个 job 的 ramdisk。可以重复调用。
cleanup_ramdisk_dataset() {
    local jid="$1"
    if [[ -n "${RAMDISK_BASE_DIR:-}" ]] && [[ -d "$RAMDISK_BASE_DIR" ]]; then
        log_info "[$jid] 清理 ramdisk：$RAMDISK_BASE_DIR"
        rm -rf "$RAMDISK_BASE_DIR" 2>/dev/null || true
    fi
    RAMDISK_BASE_DIR=""
}

# agent 退出时的兜底清理：扫并删除本节点上 /dev/shm/dist_launcher_data/* 中所有已 done 的 job
cleanup_all_ramdisk_residuals() {
    local rd_root="${1:-/dev/shm/dist_launcher_data}"
    [[ -d "$rd_root" ]] || return 0
    shopt -s nullglob
    for d in "$rd_root"/job_*; do
        [[ -d "$d" ]] || continue
        local jid
        jid="$(basename "$d")"
        # 本节点已 done 的任务才清理，避免误删别人还在用的
        if [[ -f "$DIST_STATUS_DIR/${NODE_NAME}.${jid}.done" ]]; then
            log_info "清理历史 ramdisk：$d"
            rm -rf "$d" 2>/dev/null || true
        fi
    done
    shopt -u nullglob
}

# ===========================================================================
# 模型缓存（model cache）—— 把 NAS 上的模型一次性复制到 /dev/shm，多 job 复用
# ---------------------------------------------------------------------------
#   动机：模型权重位于 NAS（/path/to/nas/...），每次训练 8 个 rank 同时随机读 ~15GB
#         shard 文件，NAS 并发性能差 → "Loading weights" 耗时长达 5~10 分钟。
#   思路：把 model_name_or_path 整个目录 rsync 到 /dev/shm/dist_launcher_models/
#         <basename>，用 flock 防并发拷贝；之后所有 job 复用，无需再拷。
#   触发条件：
#     - job_json 中 model_cache_enabled = true（默认 true）
#     - yaml 中 model_name_or_path 是绝对路径，且位于 /mnt/ 下（NAS/共享盘）
#       本地路径（/dev/shm /home /data /root /tmp）已经够快，不缓存
#   重写 yaml：把 model_name_or_path 改指 cache 目录；如果 prepare_ramdisk_dataset
#         之前已生成临时 yaml，则在那份 yaml 上继续改，避免两份 yaml 互相覆盖。
# ===========================================================================
MODEL_CACHE_EFFECTIVE_PATH=""

# 判断模型路径是否值得 cache（在 NAS / 共享盘上）
should_cache_model() {
    local p="$1"
    # 绝对路径检查
    [[ "$p" == /* ]] || return 1
    # 已在内存盘 / 本地盘 → 不需要再 cache
    case "$p" in
        /dev/shm/*|/run/shm/*|/tmp/*|/home/*|/root/*|/data/*|/var/*) return 1 ;;
    esac
    # 一般 NAS 位于 /mnt/* 或 /nfs/* / /cfs/* / /alluxio/* 等，统一视为远端
    return 0
}

# 安全计算模型大小（KB）
get_size_kb_safe() {
    du -sk "$1" 2>/dev/null | awk '{print $1}'
}

# 准备模型缓存：
#   $1=cache_root  $2=job_id  $3=src_yaml（可能是 ramdisk 改写后的临时 yaml）  $4=train_log
#   输出：设置 MODEL_CACHE_EFFECTIVE_PATH=<缓存后的本地路径> 或 "" 表示不缓存
#         如果发生改写，会在 $3 这份 yaml 上原地重写 model_name_or_path
prepare_ramdisk_model() {
    local cache_root="$1" jid="$2" yaml_path="$3" tlog="$4"
    MODEL_CACHE_EFFECTIVE_PATH=""

    # 未启用 → 跳过
    if [[ "${MODEL_CACHE_ENABLED_J:-1}" != "1" ]]; then
        echo "[$(date '+%F %T')] [model_cache] disabled by job, skip" >>"$tlog"
        return 0
    fi

    # 读 yaml 中的 model_name_or_path
    local mp
    mp="$(yaml_get_field "$yaml_path" model_name_or_path || true)"
    if [[ -z "$mp" ]]; then
        echo "[$(date '+%F %T')] [model_cache] model_name_or_path 未在 yaml 中找到，跳过" >>"$tlog"
        return 0
    fi
    if [[ ! -d "$mp" ]]; then
        # 也可能是 hf hub 名，比如 "Qwen/Qwen2.5-7B" 这种就不能 cache
        echo "[$(date '+%F %T')] [model_cache] model_name_or_path 不是本地目录：$mp，跳过" >>"$tlog"
        return 0
    fi
    if ! should_cache_model "$mp"; then
        echo "[$(date '+%F %T')] [model_cache] $mp 已在本地/内存盘，无需缓存" >>"$tlog"
        return 0
    fi

    local model_name target need_kb avail_kb
    model_name="$(basename "$mp")"
    target="${cache_root}/${model_name}"
    mkdir -p "$cache_root"

    # 命中缓存（且大小一致 → 认为有效）：直接走
    if [[ -d "$target" ]]; then
        local src_kb tgt_kb
        src_kb="$(get_size_kb_safe "$mp")"
        tgt_kb="$(get_size_kb_safe "$target")"
        if [[ -n "$src_kb" ]] && [[ -n "$tgt_kb" ]]; then
            local diff=$(( src_kb > tgt_kb ? src_kb - tgt_kb : tgt_kb - src_kb ))
            local tol=$(( src_kb / 100 ))   # 1% 容差
            [[ "$tol" -lt 1024 ]] && tol=1024
            if [[ "$diff" -le "$tol" ]]; then
                log_info "[$jid] model_cache 命中：$target（src=${src_kb}KB tgt=${tgt_kb}KB diff=${diff}KB）"
                echo "[$(date '+%F %T')] [model_cache] hit: $target (src=${src_kb}KB tgt=${tgt_kb}KB)" >>"$tlog"
                MODEL_CACHE_EFFECTIVE_PATH="$target"
                _rewrite_yaml_model_path "$yaml_path" "$target" "$jid" "$tlog"
                return 0
            else
                log_warn "[$jid] model_cache 大小不匹配（src=${src_kb}KB tgt=${tgt_kb}KB），重新拷贝"
                echo "[$(date '+%F %T')] [model_cache] size mismatch, recopy" >>"$tlog"
            fi
        fi
    fi

    # 空间检查（1.2x 冗余）
    need_kb="$(get_size_kb_safe "$mp")"
    avail_kb="$(df -Pk "$cache_root" 2>/dev/null | awk 'NR==2 {print $4}')"
    if [[ -z "$need_kb" ]] || [[ -z "$avail_kb" ]]; then
        log_warn "[$jid] model_cache 空间检查失败，跳过缓存"
        return 0
    fi
    local need_kb_12=$(( need_kb * 12 / 10 ))
    if [[ "$avail_kb" -lt "$need_kb_12" ]]; then
        log_warn "[$jid] model_cache 空间不足：需 ~$((need_kb_12/1024))MB（含 1.2x 冗余），可用 $((avail_kb/1024))MB。跳过缓存。"
        echo "[$(date '+%F %T')] [model_cache] not enough space: need=${need_kb_12}KB avail=${avail_kb}KB" >>"$tlog"
        return 0
    fi

    # 用 flock 防止多个 job/agent 并发拷贝同一个模型
    local lock_file="${cache_root}/.${model_name}.lock"
    log_info "[$jid] model_cache 复制：$mp -> $target  (~$((need_kb/1024))MB)，加锁 $lock_file"
    echo "[$(date '+%F %T')] [model_cache] copy begin: $mp -> $target (~$((need_kb/1024))MB)" >>"$tlog"
    local t0=$(date +%s)
    (
        # 在子 shell 中加锁，避免影响 agent 主进程
        if command -v flock >/dev/null 2>&1; then
            exec 9>"$lock_file"
            flock 9
        fi
        # 进入临界区后再 check 一次（其它 job 可能已经拷好）
        if [[ -d "$target" ]]; then
            local s1 s2
            s1="$(get_size_kb_safe "$mp")"
            s2="$(get_size_kb_safe "$target")"
            if [[ -n "$s1" ]] && [[ -n "$s2" ]]; then
                local d=$(( s1 > s2 ? s1 - s2 : s2 - s1 ))
                local tl=$(( s1 / 100 ))
                [[ "$tl" -lt 1024 ]] && tl=1024
                if [[ "$d" -le "$tl" ]]; then
                    echo "[$(date '+%F %T')] [model_cache] another agent already cached, skip" >>"$tlog"
                    exit 0
                fi
            fi
        fi
        # 拷贝（原子化：先写到 .partial，再 rename）
        local partial="${target}.partial"
        rm -rf "$partial" 2>/dev/null || true
        if command -v rsync >/dev/null 2>&1; then
            rsync -a "$mp/" "$partial/" >>"$tlog" 2>&1
        else
            cp -a "$mp" "$partial" >>"$tlog" 2>&1
        fi
        local rc=$?
        if [[ $rc -ne 0 ]]; then
            rm -rf "$partial" 2>/dev/null || true
            exit $rc
        fi
        rm -rf "$target" 2>/dev/null || true
        mv "$partial" "$target" || exit 1
    )
    local rc=$?
    if [[ $rc -ne 0 ]]; then
        log_warn "[$jid] model_cache 复制失败（rc=$rc），回退原 NAS 路径"
        echo "[$(date '+%F %T')] [model_cache] copy FAILED rc=$rc, fallback NAS" >>"$tlog"
        return 0
    fi
    local t1=$(date +%s)
    log_info "[$jid] model_cache 复制完成，耗时 $((t1-t0))s"
    echo "[$(date '+%F %T')] [model_cache] copy done in $((t1-t0))s" >>"$tlog"

    MODEL_CACHE_EFFECTIVE_PATH="$target"
    _rewrite_yaml_model_path "$yaml_path" "$target" "$jid" "$tlog"
    return 0
}

# 在指定 yaml 文件上原地重写 model_name_or_path（保留缩进与同行注释）
_rewrite_yaml_model_path() {
    local yaml_path="$1" new_mp="$2" jid="$3" tlog="$4"
    [[ -f "$yaml_path" ]] || return 1
    SRC_Y="$yaml_path" NEW_MP="$new_mp" python3 - <<'PY' 2>>"$tlog" || return 1
import os, re
src = os.environ["SRC_Y"]
new_mp = os.environ["NEW_MP"]
lines = open(src, 'r', encoding='utf-8').readlines()
hit = False
out = []
for ln in lines:
    m = re.match(r'^(\s*)model_name_or_path\s*:\s*(.*?)(\s*#.*)?$', ln.rstrip("\n"))
    if m and not hit:
        indent = m.group(1)
        comment = m.group(3) or ""
        out.append(f"{indent}model_name_or_path: {new_mp}{comment}\n")
        hit = True
    else:
        out.append(ln)
if not hit:
    out.append(f"\nmodel_name_or_path: {new_mp}\n")
open(src, 'w', encoding='utf-8').writelines(out)
PY
    log_info "[$jid] model_cache yaml 已重写：$yaml_path → model_name_or_path=$new_mp"
    echo "[$(date '+%F %T')] [model_cache] yaml rewritten: model_name_or_path=$new_mp" >>"$tlog"
    return 0
}

# 注意：模型缓存为多 job 共享资源，故训练结束 / agent 退出都"不删除"。
# 如果 /dev/shm 空间紧张，需手动 rm -rf /dev/shm/dist_launcher_models/<model_name>。


start_heartbeat() {
    (
        while true; do
            date '+%s %Y-%m-%d %H:%M:%S' | atomic_write_stdin "$HEARTBEAT_FILE" 2>/dev/null || true
            sleep "$HEARTBEAT_INTERVAL"
        done
    ) &
    HEARTBEAT_PID=$!
    log_info "心跳协程已启动 pid=$HEARTBEAT_PID（间隔 ${HEARTBEAT_INTERVAL}s）"
}

stop_heartbeat() {
    if [[ -n "$HEARTBEAT_PID" ]] && kill -0 "$HEARTBEAT_PID" 2>/dev/null; then
        kill -TERM "$HEARTBEAT_PID" 2>/dev/null || true
    fi
}

# ===========================================================================
# 任务读取（含 stat 刷新 + 重试）
# ===========================================================================
parse_job_json() {
    # 输入 $1=job_path，输出多行 KEY=VAL 到 stdout（供 source 风格读取）
    local job_path="$1"
    local attempt=0
    while [[ $attempt -lt 3 ]]; do
        stat "$job_path" >/dev/null 2>&1 || true
        local out
        if out="$(JOB_PATH="$job_path" python3 - <<'PY' 2>&1
import json, os, sys
p = os.environ["JOB_PATH"]
with open(p, "r", encoding="utf-8") as f:
    d = json.load(f)
def esc(v):
    s = str(v).replace("\\", "\\\\").replace('"', '\\"')
    return f'"{s}"'
print(f'JOB_ID={esc(d.get("job_id",""))}')
print(f'YAML={esc(d.get("yaml",""))}')
print(f'NNODES={esc(d.get("nnodes",1))}')
print(f'JOB_MASTER_ADDR={esc(d.get("master_addr",""))}')
print(f'JOB_MASTER_PORT={esc(d.get("master_port",29500))}')
print(f'JOB_NCCL_SOCKET_IFNAME={esc(d.get("nccl_socket_ifname",""))}')
print(f'WORKDIR={esc(d.get("workdir",""))}')
print(f'WANDB_PROJECT_J={esc(d.get("wandb_project","hok_vla_sft"))}')
print(f'WANDB_NAME_J={esc(d.get("wandb_run_name",""))}')
print(f'WANDB_MODE_J={esc(d.get("wandb_mode","online"))}')
print(f'FORCE_SOCKET_J={esc("1" if d.get("force_socket_nccl") else "0")}')
print(f'FORCE_IB_J={esc("1" if d.get("force_ib_nccl") else "0")}')
print(f'RAMDISK_ENABLED_J={esc("1" if d.get("ramdisk_enabled") else "0")}')
print(f'RAMDISK_ROOT_J={esc(d.get("ramdisk_root","/dev/shm/dist_launcher_data"))}')
print(f'MODEL_CACHE_ENABLED_J={esc("1" if d.get("model_cache_enabled", True) else "0")}')
print(f'MODEL_CACHE_ROOT_J={esc(d.get("model_cache_root","/dev/shm/dist_launcher_models"))}')
# extra_env 转为 K=V 形式逗号分隔
ee = d.get("extra_env") or {}
items = ",".join(f"{k}={v}" for k,v in ee.items())
print(f'EXTRA_ENV_J={esc(items)}')
# node_rank_map：JSON 字符串
nrm = d.get("node_rank_map")
print(f'NODE_RANK_MAP_J={esc(json.dumps(nrm) if nrm is not None else "")}')
PY
)"; then
            echo "$out"
            return 0
        fi
        attempt=$((attempt+1))
        sleep 1
    done
    return 1
}

resolve_node_rank_for_job() {
    # 给定 NODE_RANK_MAP_J（可能为空 JSON），返回当前节点的 rank
    local nrm_json="$1"
    if [[ -z "$nrm_json" || "$nrm_json" == "null" ]]; then
        echo "$NODE_RANK"
        return 0
    fi
    NRM_JSON="$nrm_json" NODE_NAME="$NODE_NAME" python3 <<'PY'
import json, os, sys
m = json.loads(os.environ["NRM_JSON"])
nm = os.environ["NODE_NAME"]
if nm in m:
    print(m[nm])
else:
    sys.exit(2)
PY
}

# ===========================================================================
# 启动训练
# ===========================================================================
run_training() {
    local job_path="$1"
    local job_id_local

    # 解析任务 JSON
    local parsed
    if ! parsed="$(parse_job_json "$job_path")"; then
        local jid
        jid="$(basename "$job_path" .json)"
        atomic_write "$DIST_STATUS_DIR/${NODE_NAME}.${jid}.error" \
            "$(date '+%F %T') JSON 解析失败：$job_path"
        log_warn "任务 JSON 解析失败：$job_path"
        return 0
    fi
    eval "$parsed"
    job_id_local="$JOB_ID"

    local pid_file="$DIST_STATUS_DIR/${NODE_NAME}.${job_id_local}.pid"
    local done_file="$DIST_STATUS_DIR/${NODE_NAME}.${job_id_local}.done"
    local err_file="$DIST_STATUS_DIR/${NODE_NAME}.${job_id_local}.error"
    local train_log="$DIST_LOGS_DIR/${job_id_local}__${NODE_NAME}.log"
    local stop_flag="$DIST_STOP_DIR/${job_id_local}.stop"

    # 已 done -> 跳过
    if [[ -f "$done_file" ]]; then
        return 0
    fi
    # 已有 pid 文件 + 进程存活 -> 跳过
    if [[ -f "$pid_file" ]]; then
        local existing_pid
        existing_pid="$(cat "$pid_file" 2>/dev/null || echo '')"
        if [[ -n "$existing_pid" ]] && kill -0 "$existing_pid" 2>/dev/null; then
            return 0
        else
            rm -f "$pid_file"
        fi
    fi

    log_info "================================================================"
    log_info "[$job_id_local] 检测到新任务，准备拉起训练"
    log_info "  yaml          = $YAML"
    log_info "  nnodes        = $NNODES"
    log_info "  job_master    = $JOB_MASTER_ADDR:$JOB_MASTER_PORT"
    log_info "  wandb         = project=$WANDB_PROJECT_J name=$WANDB_NAME_J mode=$WANDB_MODE_J"
    log_info "  force         = socket=$FORCE_SOCKET_J ib=$FORCE_IB_J"

    # 校验 yaml 文件存在
    if [[ ! -f "$YAML" ]]; then
        atomic_write "$err_file" "$(date '+%F %T') YAML 文件不存在：$YAML"
        log_warn "[$job_id_local] YAML 文件不存在：$YAML"
        atomic_write "$done_file" "exit_code=2 reason=yaml_missing finished_at=$(date '+%F %T')"
        return 0
    fi

    # FATAL 网络 -> 直接报错
    if [[ "${PROBE_FATAL:-0}" == "1" ]]; then
        atomic_write "$err_file" "$(date '+%F %T') 必备网卡（$GLOO_IFNAME_CFG / $NCCL_SOCKET_IFNAME_CFG）在本机不存在，请检查 nodes.json"
        log_warn "[$job_id_local] FATAL 网卡缺失，无法启动训练"
        atomic_write "$done_file" "exit_code=3 reason=iface_missing finished_at=$(date '+%F %T')"
        return 0
    fi

    # 解析当前节点的 rank（考虑 node_rank_map）
    local task_rank
    if ! task_rank="$(resolve_node_rank_for_job "$NODE_RANK_MAP_J")"; then
        log_info "[$job_id_local] 本节点($NODE_NAME) 不在 node_rank_map 中，跳过"
        atomic_write "$done_file" "exit_code=0 reason=skipped_not_in_subset finished_at=$(date '+%F %T')"
        return 0
    fi

    # NCCL 决策
    decide_nccl_strategy "$FORCE_SOCKET_J" "$FORCE_IB_J"
    write_netchoice "$NODE_NAME" "$job_id_local"
    log_info "[$job_id_local] NCCL 决策："
    echo "$NCCL_ENV_LINES" | sed 's/^/    /'

    # 停掉占卡进程
    stop_burn

    # 清理上一轮失败残留的训练进程 / MASTER_PORT 占用，避免 EADDRINUSE / 显存被占
    pre_train_cleanup_ghosts "$job_id_local" "$JOB_MASTER_PORT" "$train_log"

    # 内存盘准备 dataset_dir（结果通过全局变量 RAMDISK_EFFECTIVE_YAML 返回，避免 stdout 被日志污染）
    prepare_ramdisk_dataset "$RAMDISK_ROOT_J" "$job_id_local" "$YAML" "$train_log"
    local effective_yaml="${RAMDISK_EFFECTIVE_YAML:-$YAML}"

    # 模型缓存：把 NAS 上的 model_name_or_path 复制到 /dev/shm，多 job 复用。
    # 如果 effective_yaml 还指向原始 YAML（数据集 ramdisk 未启用），需要先复制一份临时 yaml，
    # 避免污染用户的原始 YAML 模板文件。
    if [[ "${MODEL_CACHE_ENABLED_J:-1}" == "1" ]] && [[ "$effective_yaml" == "$YAML" ]]; then
        local mc_tmp_dir="${RAMDISK_ROOT_J:-/dev/shm/dist_launcher_data}/${job_id_local}"
        mkdir -p "$mc_tmp_dir" 2>/dev/null || true
        local mc_tmp_yaml="${mc_tmp_dir}/$(basename "$YAML" .yaml).mc.yaml"
        if cp -f "$YAML" "$mc_tmp_yaml" 2>/dev/null; then
            effective_yaml="$mc_tmp_yaml"
            # 让 cleanup_ramdisk_dataset 能顺手清这份临时 yaml（设置 RAMDISK_BASE_DIR）
            RAMDISK_BASE_DIR="$mc_tmp_dir"
            log_info "[$job_id_local] 为 model_cache 创建临时 yaml：$mc_tmp_yaml"
        else
            log_warn "[$job_id_local] 创建 model_cache 临时 yaml 失败，将跳过模型缓存（避免污染原 YAML）"
        fi
    fi
    if [[ "$effective_yaml" != "$YAML" ]]; then
        prepare_ramdisk_model "$MODEL_CACHE_ROOT_J" "$job_id_local" "$effective_yaml" "$train_log"
    fi

    # 准备环境变量（在 sub-shell 中运行训练，避免污染 agent）
    EFFECTIVE_YAML="$effective_yaml"
    export EFFECTIVE_YAML
    (
        set +e
        cd "${WORKDIR:-$DIST_ROOT}" 2>/dev/null || true

        # torchrun / 分布式
        export FORCE_TORCHRUN=1
        export NNODES="$NNODES"
        export NODE_RANK="$task_rank"
        export MASTER_ADDR="$JOB_MASTER_ADDR"
        export MASTER_PORT="$JOB_MASTER_PORT"
        # 显式指定每节点 worker 数（= 本节点可见 GPU 数），与你已验证可跑通的
        # 单机脚本 `FORCE_TORCHRUN=1 NNODES=1 NPROC_PER_NODE=$NUM_GPUS` 保持一致。
        # 不设的话 LLaMA-Factory launcher 会去探测，少数环境探测异常会导致
        # NCCL 卡 init / weight 加载分钟级慢。
        local _nproc_pn=""
        if command -v nvidia-smi >/dev/null 2>&1; then
            _nproc_pn="$(nvidia-smi -L 2>/dev/null | wc -l | tr -d ' ')"
        fi
        if [[ -z "$_nproc_pn" || "$_nproc_pn" == "0" ]]; then
            _nproc_pn=8
        fi
        export NPROC_PER_NODE="$_nproc_pn"
        export NCCL_DEBUG="${NCCL_DEBUG:-INFO}"
        export GLOO_SOCKET_IFNAME="$GLOO_IFNAME_CFG"
        # NCCL_SOCKET_IFNAME / NCCL_IB_DISABLE / NCCL_IB_HCA 已由 decide_nccl_strategy 导出

        # W&B
        local wandb_key: ""
        if [[ -s "$DIST_WANDB_KEY_FILE" ]]; then
            wandb_key: "" -d '[:space:]' < "$DIST_WANDB_KEY_FILE")"
        fi
        local wandb_mode="$WANDB_MODE_J"
        [[ -z "$wandb_mode" ]] && wandb_mode="online"
        if [[ -z "$wandb_key" ]] && [[ "$wandb_mode" == "online" ]]; then
            atomic_write "$err_file" "$(date '+%F %T') W&B key 缺失，已自动降级 WANDB_MODE=offline（不阻断训练）"
            log_warn "[$job_id_local] .wandb_key 不存在或为空，wandb 强制 offline"
            wandb_mode="offline"
        fi
        if [[ -n "$wandb_key" ]]; then
            export WANDB_API_KEY="$wandb_key"
        fi
        export WANDB_PROJECT="$WANDB_PROJECT_J"
        local yaml_stem
        yaml_stem="$(basename "$YAML")"
        yaml_stem="${yaml_stem%.yaml}"
        yaml_stem="${yaml_stem%.yml}"
        export WANDB_RUN_GROUP="$yaml_stem"
        if [[ -n "$WANDB_NAME_J" ]]; then
            export WANDB_NAME="$WANDB_NAME_J"
        else
            export WANDB_NAME="${yaml_stem}__${job_id_local}"
        fi
        export WANDB_MODE="$wandb_mode"

        # extra_env（K=V,K=V）
        if [[ -n "$EXTRA_ENV_J" ]]; then
            local IFS=','
            for kv in $EXTRA_ENV_J; do
                [[ -z "$kv" ]] && continue
                export "$kv"
            done
        fi

        echo "[$(date '+%F %T')] === Effective env for $job_id_local ===" >>"$train_log"
        env | grep -E '^(FORCE_TORCHRUN|NNODES|NPROC_PER_NODE|NODE_RANK|MASTER_|NCCL_|GLOO_|WANDB_)' \
            | sort >>"$train_log"
        echo "[$(date '+%F %T')] === Begin training ===" >>"$train_log"

        # 拉起训练
        if ! command -v llamafactory-cli >/dev/null 2>&1; then
            echo "[$(date '+%F %T')] [ERROR] llamafactory-cli not found in PATH" >>"$train_log"
            exit 127
        fi
        exec llamafactory-cli train "$EFFECTIVE_YAML" >>"$train_log" 2>&1
    ) &
    local train_pid=$!
    echo "$train_pid" | atomic_write_stdin "$pid_file"
    log_info "[$job_id_local] 训练进程已拉起 pid=$train_pid -> $train_log"

    # 等待训练结束 + 监听 stop 信号
    local exit_code=0
    while kill -0 "$train_pid" 2>/dev/null; do
        if [[ -f "$stop_flag" ]]; then
            log_info "[$job_id_local] 收到 stop 信号，发送 SIGTERM 给训练进程 pid=$train_pid"
            kill -TERM "$train_pid" 2>/dev/null || true
            local waited=0
            while kill -0 "$train_pid" 2>/dev/null && [[ $waited -lt $STOP_GRACE_SEC ]]; do
                sleep 1
                waited=$((waited+1))
            done
            if kill -0 "$train_pid" 2>/dev/null; then
                log_warn "[$job_id_local] 训练进程未在 ${STOP_GRACE_SEC}s 内退出，发送 SIGKILL"
                kill -KILL "$train_pid" 2>/dev/null || true
            fi
            break
        fi
        sleep 2
    done

    wait "$train_pid" 2>/dev/null
    exit_code=$?
    rm -f "$pid_file"

    local stopped=0
    [[ -f "$stop_flag" ]] && stopped=1
    atomic_write "$done_file" "exit_code=$exit_code stopped=$stopped finished_at=$(date '+%F %T')"
    log_info "[$job_id_local] 训练结束 exit_code=$exit_code stopped=$stopped"

    # 清理 ramdisk（无论训练成功与否）
    cleanup_ramdisk_dataset "$job_id_local"

    # 训练结束后重新拉起占卡
    start_burn
}

# ===========================================================================
# 主循环
# ===========================================================================
AGENT_EXITING=0
on_exit() {
    # 重入保护：trap 可能被 INT/TERM/HUP/EXIT 多次触发
    if [[ "$AGENT_EXITING" == "1" ]]; then
        return 0
    fi
    AGENT_EXITING=1
    log_info "agent 收到退出信号，开始清理 ..."
    stop_heartbeat
    stop_burn
    cleanup_ramdisk_dataset "agent_exit"
    cleanup_all_ramdisk_residuals "${RAMDISK_ROOT_J:-/dev/shm/dist_launcher_data}"
    # 清理本节点持有的所有 PID 文件（注意 glob 不能放进引号里）
    rm -f "$DIST_STATUS_DIR/${NODE_NAME}."*.pid 2>/dev/null || true
    log_info "清理完成，再见。"
}
# INT/TERM/HUP：用户主动停止 / tmux 关闭等
# EXIT：脚本因任何原因退出（包括 set -e、异常）的兜底
trap on_exit INT TERM HUP
trap on_exit EXIT

start_heartbeat
start_burn

CURRENT_NODES_VERSION="${NODES_VERSION:-0}"

while true; do
    # 检查 nodes.json 版本是否变化（热重载）
    NEW_VER="$(get_nodes_version 2>/dev/null || echo "$CURRENT_NODES_VERSION")"
    if [[ "$NEW_VER" != "$CURRENT_NODES_VERSION" ]]; then
        log_info "检测到 nodes.json version 变化：$CURRENT_NODES_VERSION -> $NEW_VER，热重载"
        if validate_nodes_json && load_nodes "$NODE_NAME"; then
            CURRENT_NODES_VERSION="$NEW_VER"
            log_info "热重载完成：rank=$NODE_RANK ip=$NODE_IP_LOCAL"
        else
            log_warn "新的 nodes.json 校验失败，继续使用旧配置"
        fi
    fi

    # 占卡 idle 监控（防止意外死亡）
    if ! is_burn_running && ! is_burn_disabled; then
        # 仅在没有正在运行的训练任务时才拉起
        local_running=0
        for pf in "$DIST_STATUS_DIR/${NODE_NAME}".*.pid; do
            [[ -f "$pf" ]] || continue
            p="$(cat "$pf" 2>/dev/null)"
            if [[ -n "$p" ]] && kill -0 "$p" 2>/dev/null; then
                local_running=1; break
            fi
        done
        if [[ $local_running -eq 0 ]]; then
            start_burn
        fi
    fi

    # 扫描 jobs/
    shopt -s nullglob
    for jp in "$DIST_JOBS_DIR"/job_*.json; do
        jid="$(basename "$jp" .json)"
        # 已完成 / 出错 / 正在运行（pid 文件存活）的任务跳过
        if [[ -f "$DIST_STATUS_DIR/${NODE_NAME}.${jid}.done" ]]; then
            continue
        fi
        run_training "$jp"
    done
    shopt -u nullglob

    sleep "$POLL_INTERVAL"
done
