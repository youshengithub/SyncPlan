#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# common.sh
#   统一的常量与工具函数，所有脚本通过 `source` 该文件来获取根目录与帮助函数。
# ---------------------------------------------------------------------------

# 启动器根目录（所有资产都放在这里）
export DIST_ROOT="${DIST_ROOT:-/path/to/dist_launcher}"

# 占卡脚本路径
export BURN_SCRIPT="${BURN_SCRIPT:-/path/to/third_party/gpu_burn_insist.py}"

# 子目录
export DIST_SCRIPTS_DIR="$DIST_ROOT/scripts"
export DIST_LIB_DIR="$DIST_ROOT/scripts/lib"
export DIST_JOBS_DIR="$DIST_ROOT/jobs"
export DIST_STATUS_DIR="$DIST_ROOT/status"
export DIST_LOGS_DIR="$DIST_ROOT/logs"
export DIST_STOP_DIR="$DIST_ROOT/stop"
export DIST_TEMPLATES_DIR="$DIST_ROOT/templates"
export DIST_ARCHIVE_DIR="$DIST_ROOT/archive"

# 配置文件
export DIST_NODES_JSON="$DIST_ROOT/nodes.json"
export DIST_WANDB_KEY_FILE="$DIST_ROOT/.wandb_key"
export DIST_BURN_DISABLED_FLAG="$DIST_ROOT/burn.disabled"

# 默认共享文件 umask（同组可读写）
umask 0002

# ---------------------------------------------------------------------------
# 日志工具
# ---------------------------------------------------------------------------
log_info()  { echo "[$(date '+%Y-%m-%d %H:%M:%S')] [INFO]  $*"; }
log_warn()  { echo "[$(date '+%Y-%m-%d %H:%M:%S')] [WARN]  $*" >&2; }
log_error() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] [ERROR] $*" >&2; }
log_crit()  {
    echo "" >&2
    echo "================================================================" >&2
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] [CRITICAL] $*" >&2
    echo "================================================================" >&2
    echo "" >&2
}

# ---------------------------------------------------------------------------
# 原子写：先写 tmp 再 mv（mv 在同一文件系统上是原子操作）
#   用法：atomic_write <target_path> <content_string>
# ---------------------------------------------------------------------------
atomic_write() {
    local target="$1"
    local content="$2"
    local tmp
    tmp="${target}.tmp.$$"
    mkdir -p "$(dirname "$target")"
    printf '%s' "$content" > "$tmp"
    mv -f "$tmp" "$target"
}

# 通过 stdin 写入：cat ... | atomic_write_stdin <target>
atomic_write_stdin() {
    local target="$1"
    local tmp
    tmp="${target}.tmp.$$"
    mkdir -p "$(dirname "$target")"
    cat > "$tmp"
    mv -f "$tmp" "$target"
}

# ---------------------------------------------------------------------------
# 必要命令存在性检查
# ---------------------------------------------------------------------------
require_cmd() {
    local cmd="$1"
    if ! command -v "$cmd" >/dev/null 2>&1; then
        log_error "缺少必要命令：$cmd"
        return 1
    fi
}

# ---------------------------------------------------------------------------
# 确保所有运行期目录都已创建
# ---------------------------------------------------------------------------
ensure_runtime_dirs() {
    mkdir -p "$DIST_SCRIPTS_DIR" "$DIST_LIB_DIR" "$DIST_JOBS_DIR" \
             "$DIST_STATUS_DIR" "$DIST_LOGS_DIR" "$DIST_STOP_DIR" \
             "$DIST_TEMPLATES_DIR" "$DIST_ARCHIVE_DIR"
}
