#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# network_probe.sh
#   网卡 / RDMA HCA 探测与 NCCL 决策核心库。
#
#   导出函数：
#     - probe_network <node_name>
#         探测网卡与 HCA，写入 status/<node_name>.netinfo，并设置以下导出变量：
#           PROBE_IFACE_OK         : 0/1，所有声明的网卡是否都存在且 UP
#           PROBE_HCA_ACTIVE_LIST  : 空格分隔的 ACTIVE HCA 名（如 "mlx5_0 mlx5_2"）
#           PROBE_HCA_ACTIVE_COUNT : ACTIVE HCA 数量
#           PROBE_LIBIBVERBS_OK    : 0/1，libibverbs.so.1 是否可加载
#           PROBE_FATAL            : 0/1，是否致命（声明的 ifname 在本机缺失）
#
#     - decide_nccl_strategy <force_socket:0/1> <force_ib:0/1>
#         根据探测结果决定 NCCL 策略，导出：
#           NCCL_STRATEGY          : "IB" 或 "SOCKET"
#           NCCL_ENV_LINES         : 多行字符串，可作为环境变量打印
#         以及实际的 NCCL_IB_DISABLE / NCCL_IB_HCA / NCCL_SOCKET_IFNAME。
#
#     - write_netchoice <node_name> <job_id>
#         将本次决策结果以人类可读形式写入
#         status/<node_name>.<job_id>.netchoice
# ---------------------------------------------------------------------------

if [[ -n "${__DIST_NETPROBE_SH_LOADED:-}" ]]; then
    return 0 2>/dev/null || true
fi
__DIST_NETPROBE_SH_LOADED=1

if [[ -z "${DIST_ROOT:-}" ]]; then
    _here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    # shellcheck disable=SC1091
    source "$_here/common.sh"
fi
# shellcheck disable=SC1091
source "$(dirname "${BASH_SOURCE[0]}")/nodes.sh"

# ---------------------------------------------------------------------------
# 内部：检查单张网卡（存在/UP/IP/MTU），输出一行可读信息到 stdout
#   _check_iface <ifname> -> "ifname: status=UP|DOWN|MISSING ip=... mtu=..."
# ---------------------------------------------------------------------------
_check_iface() {
    local ifname="$1"
    if ! ip link show "$ifname" >/dev/null 2>&1; then
        echo "  $ifname : MISSING (网卡不存在)"
        return 1
    fi
    local state mtu ipaddr
    state="$(ip -o link show "$ifname" 2>/dev/null | grep -oE 'state [A-Z]+' | awk '{print $2}')"
    mtu="$(ip -o link show "$ifname" 2>/dev/null | grep -oE 'mtu [0-9]+' | awk '{print $2}')"
    ipaddr="$(ip -o -4 addr show "$ifname" 2>/dev/null | awk '{print $4}' | head -n1)"
    [[ -z "$ipaddr" ]] && ipaddr="-"
    echo "  $ifname : state=${state:-?} ip=${ipaddr} mtu=${mtu:-?}"
    [[ "$state" == "UP" ]] || return 1
    return 0
}

# ---------------------------------------------------------------------------
# 内部：枚举 /sys/class/infiniband/ 下匹配 prefix 的 HCA，输出表格
#   _enum_hca <prefix>
#   设置全局 _HCA_ACTIVE_LIST / _HCA_ACTIVE_COUNT
# ---------------------------------------------------------------------------
_enum_hca() {
    local prefix="$1"
    _HCA_ACTIVE_LIST=""
    _HCA_ACTIVE_COUNT=0
    if [[ -z "$prefix" ]]; then
        echo "  (nccl_ib_hca 留空，跳过 HCA 枚举)"
        return 0
    fi
    if [[ ! -d /sys/class/infiniband ]]; then
        echo "  (/sys/class/infiniband 不存在，本机不具备 RDMA HCA)"
        return 0
    fi
    local found=0
    for hca_path in /sys/class/infiniband/${prefix}*; do
        [[ -d "$hca_path" ]] || continue
        found=1
        local hca state rate phys
        hca="$(basename "$hca_path")"
        state="$(cat "$hca_path/ports/1/state" 2>/dev/null || echo '?')"
        rate="$(cat "$hca_path/ports/1/rate" 2>/dev/null || echo '?')"
        phys="$(cat "$hca_path/ports/1/phys_state" 2>/dev/null || echo '?')"
        echo "  $hca : state=${state} phys=${phys} rate=${rate}"
        if [[ "$state" == *"ACTIVE"* ]]; then
            _HCA_ACTIVE_LIST+="$hca "
            _HCA_ACTIVE_COUNT=$(( _HCA_ACTIVE_COUNT + 1 ))
        fi
    done
    if [[ $found -eq 0 ]]; then
        echo "  (未找到匹配前缀 ${prefix} 的 HCA)"
    fi
    _HCA_ACTIVE_LIST="${_HCA_ACTIVE_LIST% }"
}

# ---------------------------------------------------------------------------
# 内部：libibverbs.so.1 可加载性检查
# ---------------------------------------------------------------------------
_check_libibverbs() {
    if python3 -c "import ctypes; ctypes.CDLL('libibverbs.so.1')" >/dev/null 2>&1; then
        echo "  libibverbs.so.1 : OK"
        return 0
    else
        echo "  libibverbs.so.1 : MISSING （RDMA 用户态库未安装，NCCL 将无法走 RDMA）"
        return 1
    fi
}

# ---------------------------------------------------------------------------
# probe_network <node_name>
# ---------------------------------------------------------------------------
probe_network() {
    local node_name="$1"
    local outfile="$DIST_STATUS_DIR/${node_name}.netinfo"
    local tmpreport="$DIST_STATUS_DIR/.${node_name}.netinfo.build.$$"
    mkdir -p "$DIST_STATUS_DIR"

    # 加载 nodes.json 字段
    local gloo_if nccl_if hca_prefix data_ifs
    gloo_if="$(get_gloo_ifname)"
    nccl_if="$(get_nccl_socket_ifname)"
    hca_prefix="$(get_nccl_ib_hca)"
    data_ifs="$(get_nccl_socket_ifname_data)"

    PROBE_IFACE_OK=1
    PROBE_FATAL=0
    PROBE_HCA_ACTIVE_LIST=""
    PROBE_HCA_ACTIVE_COUNT=0
    PROBE_LIBIBVERBS_OK=0

    # 把全部输出重定向到一个临时文件（不使用管道，避免子 shell 吞掉变量）
    {
        echo "# network_probe report for node: $node_name"
        echo "# generated: $(date '+%Y-%m-%d %H:%M:%S')"
        echo ""
        echo "[Ethernet IFaces]"
        # 收集所有需要检查的网卡（去重）
        local all_ifs
        all_ifs="$(echo "$gloo_if,$nccl_if,$data_ifs" | tr ',' '\n' | awk 'NF' | sort -u)"
        local fatal=0
        while IFS= read -r ifname; do
            [[ -z "$ifname" ]] && continue
            if ! _check_iface "$ifname"; then
                # gloo / nccl_socket 缺失视为 FATAL（数据面只是 fallback）
                if [[ "$ifname" == "$gloo_if" ]] || [[ "$ifname" == "$nccl_if" ]]; then
                    fatal=1
                fi
                PROBE_IFACE_OK=0
            fi
        done <<< "$all_ifs"
        echo ""
        echo "[InfiniBand HCAs] (prefix=$hca_prefix)"
        _enum_hca "$hca_prefix"
        echo ""
        echo "[libibverbs]"
        if _check_libibverbs; then
            PROBE_LIBIBVERBS_OK=1
        fi
        echo ""
        echo "[Summary]"
        echo "  iface_ok=$PROBE_IFACE_OK fatal=$fatal active_hca_count=$_HCA_ACTIVE_COUNT libibverbs_ok=$PROBE_LIBIBVERBS_OK"
        if [[ $fatal -eq 1 ]]; then
            echo "  FATAL: 必备网卡（$gloo_if 或 $nccl_if）在本机缺失"
        fi
        PROBE_FATAL=$fatal
        PROBE_HCA_ACTIVE_LIST="$_HCA_ACTIVE_LIST"
        PROBE_HCA_ACTIVE_COUNT=$_HCA_ACTIVE_COUNT
    } > "$tmpreport"

    # 原子搬运
    mv -f "$tmpreport" "$outfile"

    # 同时打印到 stdout（agent 可重定向到 agent.log）
    cat "$outfile"

    export PROBE_IFACE_OK PROBE_FATAL PROBE_HCA_ACTIVE_LIST PROBE_HCA_ACTIVE_COUNT PROBE_LIBIBVERBS_OK
}

# ---------------------------------------------------------------------------
# decide_nccl_strategy <force_socket> <force_ib>
#   force_socket / force_ib 取值 0 或 1（互斥）
#   依赖 probe_network 已执行过、PROBE_* 与 NCCL_*_CFG 变量已就绪
#
#   设置：
#     NCCL_STRATEGY      : IB / SOCKET
#     NCCL_ENV_LINES     : 多行 KEY=VAL 列表（用于打印）
#     并 export 真实的 NCCL_IB_DISABLE/NCCL_IB_HCA/NCCL_SOCKET_IFNAME
# ---------------------------------------------------------------------------
decide_nccl_strategy() {
    local force_socket="${1:-0}"
    local force_ib="${2:-0}"

    local hca_prefix="${NCCL_IB_HCA_CFG:-$(get_nccl_ib_hca)}"
    local socket_ctrl="${NCCL_SOCKET_IFNAME_CFG:-$(get_nccl_socket_ifname)}"
    local socket_data="${NCCL_SOCKET_IFNAME_DATA_CFG:-$(get_nccl_socket_ifname_data)}"

    # 决策
    local choose_ib=0
    if [[ "$force_socket" == "1" ]]; then
        choose_ib=0
    elif [[ "$force_ib" == "1" ]]; then
        choose_ib=1
    else
        if [[ -n "$hca_prefix" ]] && [[ "${PROBE_HCA_ACTIVE_COUNT:-0}" -gt 0 ]]; then
            choose_ib=1
        fi
    fi

    if [[ $choose_ib -eq 1 ]]; then
        # 即使强制 IB，也警告 libibverbs 缺失
        if [[ "${PROBE_LIBIBVERBS_OK:-0}" != "1" ]]; then
            log_crit "libibverbs.so.1 未安装但仍按 RDMA 路径配置 NCCL，强烈建议安装：
  CentOS/TencentOS: yum install -y libibverbs librdmacm rdma-core
  Ubuntu/Debian   : apt-get install -y libibverbs1 librdmacm1 ibverbs-providers rdma-core"
        fi
        export NCCL_STRATEGY="IB"
        export NCCL_IB_DISABLE=0
        export NCCL_IB_HCA="$hca_prefix"
        # bootstrap 走 socket_ctrl
        export NCCL_SOCKET_IFNAME="$socket_ctrl"
    else
        export NCCL_STRATEGY="SOCKET"
        export NCCL_IB_DISABLE=1
        unset NCCL_IB_HCA
        export NCCL_SOCKET_IFNAME="$socket_data"
    fi

    NCCL_ENV_LINES="NCCL_STRATEGY=$NCCL_STRATEGY
NCCL_IB_DISABLE=${NCCL_IB_DISABLE}
NCCL_IB_HCA=${NCCL_IB_HCA:-}
NCCL_SOCKET_IFNAME=${NCCL_SOCKET_IFNAME}
NCCL_HCA_ACTIVE_COUNT=${PROBE_HCA_ACTIVE_COUNT:-0}
NCCL_HCA_ACTIVE_LIST=${PROBE_HCA_ACTIVE_LIST:-}
NCCL_LIBIBVERBS_OK=${PROBE_LIBIBVERBS_OK:-0}"
    export NCCL_ENV_LINES
}

# ---------------------------------------------------------------------------
# write_netchoice <node_name> <job_id>
# ---------------------------------------------------------------------------
write_netchoice() {
    local node_name="$1"
    local job_id="$2"
    local outfile="$DIST_STATUS_DIR/${node_name}.${job_id}.netchoice"
    mkdir -p "$DIST_STATUS_DIR"
    {
        echo "# netchoice for node=$node_name job=$job_id"
        echo "# generated: $(date '+%Y-%m-%d %H:%M:%S')"
        echo "$NCCL_ENV_LINES"
    } | atomic_write_stdin "$outfile"
}
