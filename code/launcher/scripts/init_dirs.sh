#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# init_dirs.sh
#   首次部署时执行：创建所有运行期目录、生成默认 nodes.json、空 .wandb_key、
#   .gitignore 等，幂等可反复执行。
# ---------------------------------------------------------------------------
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/lib/common.sh"

log_info "DIST_ROOT = $DIST_ROOT"
log_info "BURN_SCRIPT = $BURN_SCRIPT"

ensure_runtime_dirs
log_info "已创建运行期子目录：scripts/ jobs/ status/ logs/ stop/ templates/ archive/"

# ---------------------------------------------------------------------------
# 1) 生成默认 nodes.json（仅当不存在时）
# ---------------------------------------------------------------------------
if [[ ! -f "$DIST_NODES_JSON" ]]; then
    log_info "生成默认 4 节点 nodes.json -> $DIST_NODES_JSON"
    atomic_write_stdin "$DIST_NODES_JSON" <<'JSON'
{
  "version": 1,
  "master_addr": "29.231.83.18",
  "master_port": 29500,
  "gloo_ifname": "bond1",
  "nccl_socket_ifname": "bond1",
  "nccl_ib_hca": "mlx5",
  "nccl_socket_ifname_data": "bond2,bond3,bond4,bond5",
  "nodes": [
    {"name": "gpu1", "rank": 0, "ip": "29.231.83.18"},
    {"name": "gpu2", "rank": 1, "ip": "29.231.85.38"},
    {"name": "gpu3", "rank": 2, "ip": "29.231.85.47"},
    {"name": "gpu4", "rank": 3, "ip": "29.231.85.8"}
  ]
}
JSON
else
    log_info "nodes.json 已存在，跳过生成：$DIST_NODES_JSON"
fi

# ---------------------------------------------------------------------------
# 2) 创建空的 .wandb_key（chmod 600，由用户后续填入）
# ---------------------------------------------------------------------------
if [[ ! -f "$DIST_WANDB_KEY_FILE" ]]; then
    log_info "创建空的 .wandb_key（请用户随后写入 W&B API Key）"
    : > "$DIST_WANDB_KEY_FILE"
fi
chmod 600 "$DIST_WANDB_KEY_FILE" 2>/dev/null || true

# ---------------------------------------------------------------------------
# 3) 写入 .gitignore（屏蔽密钥、运行期产物、归档）
# ---------------------------------------------------------------------------
GITIGNORE_FILE="$DIST_ROOT/.gitignore"
atomic_write_stdin "$GITIGNORE_FILE" <<'IGN'
# 严禁提交：W&B API Key
.wandb_key

# 运行期产物：心跳/任务/日志/停止信号/归档
status/
logs/
jobs/
stop/
archive/

# 占卡总开关
burn.disabled

# 临时文件
*.tmp
*.tmp.*
IGN
log_info "已写入 .gitignore"

# ---------------------------------------------------------------------------
# 4) 友好提示
# ---------------------------------------------------------------------------
cat <<EOF

==============================================================
dist_launcher 初始化完成。后续步骤：
  1) 编辑 $DIST_NODES_JSON 调整节点拓扑（如需）
  2) 写入 W&B API Key:  echo -n 'wandb_v1_xxx' > $DIST_WANDB_KEY_FILE && chmod 600 $DIST_WANDB_KEY_FILE
  3) 在每台 GPU 机上执行（建议 tmux 持久化）：
        bash $DIST_SCRIPTS_DIR/agent.sh <node_name>     # 例如 gpu1 / gpu2 / gpu3 / gpu4
  4) 在工作机端投递任务：
        bash $DIST_SCRIPTS_DIR/submit_job.sh <yaml_path>
==============================================================

EOF
