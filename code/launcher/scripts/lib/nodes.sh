#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# nodes.sh
#   nodes.json 的加载、解析与校验工具函数。
#   依赖：python3（用于稳健的 JSON 解析）。
#
#   导出函数：
#     - validate_nodes_json                 : 校验 nodes.json 合法性
#     - get_nodes_version                   : 输出 version 字段
#     - get_master_addr                     : 输出 master_addr
#     - get_master_port                     : 输出 master_port
#     - get_gloo_ifname                     : 输出 gloo_ifname
#     - get_nccl_socket_ifname              : 输出 nccl_socket_ifname（控制面）
#     - get_nccl_ib_hca                     : 输出 nccl_ib_hca
#     - get_nccl_socket_ifname_data         : 输出 nccl_socket_ifname_data
#     - get_total_nodes                     : 输出节点总数
#     - get_rank <node_name>                : 输出该节点 rank（找不到则返回 1）
#     - get_node_ip <node_name>             : 输出该节点 ip
#     - get_all_node_names                  : 一行一节点 name
#     - get_all_node_ranks                  : 一行 "name rank ip"
# ---------------------------------------------------------------------------

# 防止重复 source
if [[ -n "${__DIST_NODES_SH_LOADED:-}" ]]; then
    return 0 2>/dev/null || true
fi
__DIST_NODES_SH_LOADED=1

# 依赖 common.sh 提供 DIST_NODES_JSON
if [[ -z "${DIST_NODES_JSON:-}" ]]; then
    _here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    # shellcheck disable=SC1091
    source "$_here/common.sh"
fi

# ---------------------------------------------------------------------------
# 内部：通过 python3 抽取 JSON 字段
#   _nodes_py "<python代码片段，可使用变量 d>"
# ---------------------------------------------------------------------------
_nodes_py() {
    local code="$1"
    python3 - "$DIST_NODES_JSON" <<PY
import json, sys
path = sys.argv[1]
with open(path, 'r', encoding='utf-8') as f:
    d = json.load(f)
$code
PY
}

# ---------------------------------------------------------------------------
# validate_nodes_json
#   校验 nodes.json 合法性；不合法则打印错误并返回 1
# ---------------------------------------------------------------------------
validate_nodes_json() {
    if [[ ! -f "$DIST_NODES_JSON" ]]; then
        log_error "nodes.json 不存在：$DIST_NODES_JSON"
        return 1
    fi
    local errmsg
    errmsg="$(python3 - "$DIST_NODES_JSON" <<'PY' 2>&1
import json, sys
path = sys.argv[1]
errs = []
try:
    with open(path, 'r', encoding='utf-8') as f:
        d = json.load(f)
except Exception as e:
    print(f"FATAL: nodes.json 解析失败：{e}")
    sys.exit(1)

required = ["version","master_addr","master_port","gloo_ifname",
           "nccl_socket_ifname","nccl_ib_hca","nccl_socket_ifname_data","nodes"]
for k in required:
    if k not in d:
        errs.append(f"缺少必填字段：{k}")

nodes = d.get("nodes", [])
if not isinstance(nodes, list) or not nodes:
    errs.append("nodes 字段必须是非空数组")
else:
    names, ranks = [], []
    for i, n in enumerate(nodes):
        for fk in ("name","rank","ip"):
            if fk not in n:
                errs.append(f"nodes[{i}] 缺少字段：{fk}")
        names.append(n.get("name"))
        ranks.append(n.get("rank"))
    # 重复 name / rank
    seen_n, seen_r = set(), set()
    for nm in names:
        if nm in seen_n:
            errs.append(f"重复的节点 name：{nm}")
        seen_n.add(nm)
    for rk in ranks:
        if rk in seen_r:
            errs.append(f"重复的节点 rank：{rk}")
        seen_r.add(rk)

    # master_addr 必须对应 rank=0 的节点 IP
    master_addr = d.get("master_addr")
    rank0 = [n for n in nodes if n.get("rank") == 0]
    if not rank0:
        errs.append("nodes 中未找到 rank=0 的节点（master 必须是 rank=0）")
    elif rank0[0].get("ip") != master_addr:
        errs.append(
            f"master_addr({master_addr}) 与 rank=0 节点 IP({rank0[0].get('ip')}) 不一致"
        )

if errs:
    for e in errs:
        print("ERR: " + e)
    sys.exit(1)
print("OK")
PY
)" || {
        log_error "nodes.json 校验失败："
        echo "$errmsg" >&2
        return 1
    }
    return 0
}

# ---------------------------------------------------------------------------
# 顶层标量字段 getter
# ---------------------------------------------------------------------------
get_nodes_version() {
    _nodes_py 'print(d.get("version", 0))'
}
get_master_addr() {
    _nodes_py 'print(d["master_addr"])'
}
get_master_port() {
    _nodes_py 'print(d.get("master_port", 29500))'
}
get_gloo_ifname() {
    _nodes_py 'print(d.get("gloo_ifname", "bond1"))'
}
get_nccl_socket_ifname() {
    _nodes_py 'print(d.get("nccl_socket_ifname", "bond1"))'
}
get_nccl_ib_hca() {
    _nodes_py 'print(d.get("nccl_ib_hca", "") or "")'
}
get_nccl_socket_ifname_data() {
    _nodes_py 'print(d.get("nccl_socket_ifname_data", "bond2,bond3,bond4,bond5"))'
}
get_total_nodes() {
    _nodes_py 'print(len(d.get("nodes", [])))'
}

# ---------------------------------------------------------------------------
# get_rank <node_name>
# ---------------------------------------------------------------------------
get_rank() {
    local name="$1"
    NODE_NAME="$name" python3 - "$DIST_NODES_JSON" <<'PY'
import json, os, sys
path = sys.argv[1]
name = os.environ["NODE_NAME"]
with open(path, 'r', encoding='utf-8') as f:
    d = json.load(f)
for n in d.get("nodes", []):
    if n.get("name") == name:
        print(n.get("rank"))
        sys.exit(0)
sys.exit(1)
PY
}

# ---------------------------------------------------------------------------
# get_node_ip <node_name>
# ---------------------------------------------------------------------------
get_node_ip() {
    local name="$1"
    NODE_NAME="$name" python3 - "$DIST_NODES_JSON" <<'PY'
import json, os, sys
path = sys.argv[1]
name = os.environ["NODE_NAME"]
with open(path, 'r', encoding='utf-8') as f:
    d = json.load(f)
for n in d.get("nodes", []):
    if n.get("name") == name:
        print(n.get("ip"))
        sys.exit(0)
sys.exit(1)
PY
}

# ---------------------------------------------------------------------------
# get_all_node_names
# ---------------------------------------------------------------------------
get_all_node_names() {
    _nodes_py '
for n in d.get("nodes", []):
    print(n.get("name"))
'
}

# ---------------------------------------------------------------------------
# get_all_node_ranks
#   每行输出： "<name> <rank> <ip>"
# ---------------------------------------------------------------------------
get_all_node_ranks() {
    _nodes_py '
for n in d.get("nodes", []):
    nm = n.get("name"); rk = n.get("rank"); ip = n.get("ip")
    print(f"{nm} {rk} {ip}")
'
}

# ---------------------------------------------------------------------------
# load_nodes <node_name>
#   将本节点的 rank/ip 与全局参数导出为环境变量，方便其它脚本直接使用。
#   使用前请先 validate_nodes_json。
# ---------------------------------------------------------------------------
load_nodes() {
    local name="$1"
    if ! validate_nodes_json; then
        return 1
    fi
    if ! NODE_RANK="$(get_rank "$name")"; then
        log_error "本节点 name=$name 未在 nodes.json 中找到"
        return 1
    fi
    export NODE_NAME_LOCAL="$name"
    export NODE_RANK
    export NODE_IP_LOCAL="$(get_node_ip "$name")"
    export MASTER_ADDR="$(get_master_addr)"
    export MASTER_PORT="$(get_master_port)"
    export GLOO_IFNAME_CFG="$(get_gloo_ifname)"
    export NCCL_SOCKET_IFNAME_CFG="$(get_nccl_socket_ifname)"
    export NCCL_IB_HCA_CFG="$(get_nccl_ib_hca)"
    export NCCL_SOCKET_IFNAME_DATA_CFG="$(get_nccl_socket_ifname_data)"
    export NODES_VERSION="$(get_nodes_version)"
    export NODES_TOTAL="$(get_total_nodes)"
    return 0
}
