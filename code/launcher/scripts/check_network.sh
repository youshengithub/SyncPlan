#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# check_network.sh
#   人工排错工具：在任意 GPU 机上手动运行，一次性输出完整网卡 / RDMA / libibverbs 报告。
#   用法：
#     bash scripts/check_network.sh [<node_name>]
#   不传 node_name 时也可用，仅打印通用诊断；传入则同步将探测结果写入 status/。
# ---------------------------------------------------------------------------
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/lib/common.sh"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/lib/nodes.sh"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/lib/network_probe.sh"

NODE_NAME="${1:-}"

ensure_runtime_dirs

echo "==========================================================="
echo "  dist_launcher · 网络环境诊断"
echo "  时间：$(date '+%Y-%m-%d %H:%M:%S')"
echo "  主机：$(hostname)"
echo "==========================================================="
echo ""

if ! validate_nodes_json; then
    log_error "nodes.json 校验失败，无法继续"
    exit 1
fi

echo "[nodes.json 关键字段]"
echo "  master_addr            = $(get_master_addr)"
echo "  master_port            = $(get_master_port)"
echo "  gloo_ifname            = $(get_gloo_ifname)"
echo "  nccl_socket_ifname     = $(get_nccl_socket_ifname)"
echo "  nccl_ib_hca            = $(get_nccl_ib_hca)"
echo "  nccl_socket_ifname_data= $(get_nccl_socket_ifname_data)"
echo ""

echo "[全部以太网卡 (ip -o link show)]"
ip -o link show 2>/dev/null | awk -F': ' '{print "  "$2}' | head -30
echo ""

echo "[InfiniBand HCA 总览 (/sys/class/infiniband)]"
if [[ -d /sys/class/infiniband ]]; then
    for hca_path in /sys/class/infiniband/*; do
        [[ -d "$hca_path" ]] || continue
        hca="$(basename "$hca_path")"
        state="$(cat "$hca_path/ports/1/state" 2>/dev/null || echo '?')"
        rate="$(cat "$hca_path/ports/1/rate" 2>/dev/null || echo '?')"
        phys="$(cat "$hca_path/ports/1/phys_state" 2>/dev/null || echo '?')"
        printf "  %-10s state=%-15s phys=%-15s rate=%s\n" "$hca" "$state" "$phys" "$rate"
    done
else
    echo "  (无 /sys/class/infiniband 目录)"
fi
echo ""

echo "[libibverbs.so.1 加载测试]"
if python3 -c "import ctypes; ctypes.CDLL('libibverbs.so.1')" >/dev/null 2>&1; then
    echo "  ✅ libibverbs.so.1 加载成功，RDMA 用户态库可用"
    LIBIBVERBS_OK=1
else
    echo "  ❌ libibverbs.so.1 无法加载"
    echo "     CentOS/TencentOS: yum install -y libibverbs librdmacm rdma-core"
    echo "     Ubuntu/Debian   : apt-get install -y libibverbs1 librdmacm1 ibverbs-providers rdma-core ibverbs-utils"
    LIBIBVERBS_OK=0
fi
echo ""

# 如果指定了 node_name，跑一次完整的 probe_network
if [[ -n "$NODE_NAME" ]]; then
    echo "[完整 probe_network 报告（node=$NODE_NAME）]"
    probe_network "$NODE_NAME"
    echo ""
    echo "[NCCL 默认策略决策（无强制开关）]"
    decide_nccl_strategy 0 0
    echo "$NCCL_ENV_LINES" | sed 's/^/  /'
    echo ""
fi

echo "==========================================================="
# 总结
ACTIVE_COUNT=0
if [[ -d /sys/class/infiniband ]]; then
    PREFIX="$(get_nccl_ib_hca)"
    if [[ -n "$PREFIX" ]]; then
        for hca_path in /sys/class/infiniband/${PREFIX}*; do
            [[ -d "$hca_path" ]] || continue
            state="$(cat "$hca_path/ports/1/state" 2>/dev/null || echo '?')"
            [[ "$state" == *"ACTIVE"* ]] && ACTIVE_COUNT=$((ACTIVE_COUNT+1))
        done
    fi
fi
if [[ ${LIBIBVERBS_OK:-0} -eq 1 ]] && [[ $ACTIVE_COUNT -gt 0 ]]; then
    echo "  🎉 RDMA 可用：libibverbs OK + ${ACTIVE_COUNT} 张 ACTIVE HCA"
else
    echo "  ⚠️  RDMA 不可用（libibverbs_ok=${LIBIBVERBS_OK:-0}, active_hca=${ACTIVE_COUNT}），训练将走 socket fallback"
fi
echo "==========================================================="
