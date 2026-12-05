#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# submit_job.sh
#   工作机端任务投递。
#
# 用法：
#   bash submit_job.sh <yaml_path> [选项]
#
# 选项：
#   --nnodes N                 本次训练使用的节点数（默认取 nodes.json 中节点总数）
#   --nodes name1,name2,...    精选子集节点（按传入顺序重新编号 rank 从 0 开始）
#   --wandb-project X          W&B project（默认 hok_vla_sft）
#   --wandb-name Y             W&B run name（默认 <yaml_stem>__<timestamp>）
#   --wandb-mode online|offline|disabled    （默认 online）
#   --force-socket             强制 NCCL 走 socket fallback
#   --force-ib                 强制 NCCL 走 RDMA / IB
#   --extra-env "K1=V1,K2=V2"  追加任意环境变量（逗号分隔）
#   --ramdisk                  训练前把 dataset_dir 复制到 /dev/shm，加速 dataloader（默认开启）
#   --no-ramdisk               关闭数据集 ramdisk（如 shm 紧张或数据集本就在本地盘）
#   --ramdisk-dir DIR          自定义数据集内存盘根目录（默认 /dev/shm/dist_launcher_data）
#   --model-cache              训练前把 model_name_or_path 缓存到 /dev/shm，加速 weight 加载（默认开启）
#   --no-model-cache           关闭模型缓存（如果 shm 紧张或模型本身就在本地盘）
#   --model-cache-dir DIR      自定义模型缓存根目录（默认 /dev/shm/dist_launcher_models）
#   -y                         不交互确认（CI 友好）
# ---------------------------------------------------------------------------
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/lib/common.sh"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/lib/nodes.sh"

ensure_runtime_dirs

# ---------------------------------------------------------------------------
# 参数解析
# ---------------------------------------------------------------------------
YAML_PATH=""
NNODES=""
NODES_SUBSET=""
WANDB_PROJECT_DEFAULT="hok_vla_sft"
WANDB_PROJECT="$WANDB_PROJECT_DEFAULT"
WANDB_NAME=""
WANDB_MODE="online"
FORCE_SOCKET=0
FORCE_IB=0
EXTRA_ENV=""
# 数据集 ramdisk 默认开启：dataloader 每个 epoch 都会反复读，NAS 随机 IO 慢
RAMDISK_ENABLED=1
RAMDISK_ROOT="/dev/shm/dist_launcher_data"
# 模型缓存默认开启：模型只读一次但每次加载都从 NAS 读，成本高于复制
MODEL_CACHE_ENABLED=1
MODEL_CACHE_ROOT="/dev/shm/dist_launcher_models"
ASSUME_YES=0

print_usage() {
    sed -n '2,24p' "$0"
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --nnodes)        NNODES="$2"; shift 2 ;;
        --nodes)         NODES_SUBSET="$2"; shift 2 ;;
        --wandb-project) WANDB_PROJECT="$2"; shift 2 ;;
        --wandb-name)    WANDB_NAME="$2"; shift 2 ;;
        --wandb-mode)    WANDB_MODE="$2"; shift 2 ;;
        --force-socket)  FORCE_SOCKET=1; shift ;;
        --force-ib)      FORCE_IB=1; shift ;;
        --extra-env)     EXTRA_ENV="$2"; shift 2 ;;
        --ramdisk)       RAMDISK_ENABLED=1; shift ;;
        --no-ramdisk)    RAMDISK_ENABLED=0; shift ;;
        --ramdisk-dir)   RAMDISK_ROOT="$2"; RAMDISK_ENABLED=1; shift 2 ;;
        --model-cache)        MODEL_CACHE_ENABLED=1; shift ;;
        --no-model-cache)     MODEL_CACHE_ENABLED=0; shift ;;
        --model-cache-dir)    MODEL_CACHE_ROOT="$2"; MODEL_CACHE_ENABLED=1; shift 2 ;;
        -y|--yes)        ASSUME_YES=1; shift ;;
        -h|--help)       print_usage; exit 0 ;;
        --) shift; break ;;
        -*)
            log_error "未知参数：$1"
            print_usage; exit 1 ;;
        *)
            if [[ -z "$YAML_PATH" ]]; then
                YAML_PATH="$1"
            else
                log_error "多余参数：$1"
                exit 1
            fi
            shift ;;
    esac
done

if [[ -z "$YAML_PATH" ]]; then
    log_error "缺少必填参数 <yaml_path>"
    print_usage; exit 1
fi
if [[ ! -f "$YAML_PATH" ]]; then
    log_error "YAML 文件不存在：$YAML_PATH"
    exit 1
fi
# 解析为绝对路径，避免 GPU 机端 cwd 不同
YAML_PATH="$(readlink -f "$YAML_PATH")"

if [[ "$FORCE_SOCKET" == "1" && "$FORCE_IB" == "1" ]]; then
    log_error "--force-socket 与 --force-ib 互斥"
    exit 1
fi
if [[ "$WANDB_MODE" != "online" && "$WANDB_MODE" != "offline" && "$WANDB_MODE" != "disabled" ]]; then
    log_error "--wandb-mode 必须是 online / offline / disabled"
    exit 1
fi

# ---------------------------------------------------------------------------
# 校验 nodes.json
# ---------------------------------------------------------------------------
if ! validate_nodes_json; then
    log_error "nodes.json 校验失败，无法投递任务"
    exit 1
fi

TOTAL_NODES="$(get_total_nodes)"
MASTER_ADDR_VAL="$(get_master_addr)"
MASTER_PORT_VAL="$(get_master_port)"
NCCL_SOCKET_IFNAME_VAL="$(get_nccl_socket_ifname)"

# 默认 nnodes
if [[ -z "$NNODES" ]]; then
    NNODES="$TOTAL_NODES"
fi
if ! [[ "$NNODES" =~ ^[0-9]+$ ]] || [[ "$NNODES" -lt 1 ]]; then
    log_error "--nnodes 必须是正整数"
    exit 1
fi

if [[ "$NNODES" != "$TOTAL_NODES" ]]; then
    log_warn "本次 nnodes=$NNODES 与 nodes.json 中配置的总节点数 $TOTAL_NODES 不一致"
    if [[ $ASSUME_YES -ne 1 ]]; then
        read -r -p "是否继续？(y/N) " ans
        [[ "${ans,,}" == "y" || "${ans,,}" == "yes" ]] || { log_info "已取消"; exit 1; }
    fi
fi

# ---------------------------------------------------------------------------
# 处理子集 --nodes：构造 node_rank_map
# ---------------------------------------------------------------------------
NODE_RANK_MAP_JSON="null"
if [[ -n "$NODES_SUBSET" ]]; then
    SUBSET_OUT="$(SUBSET="$NODES_SUBSET" python3 - "$DIST_NODES_JSON" <<'PY' 2>&1
import json, os, sys
path = sys.argv[1]
subset = [s.strip() for s in os.environ["SUBSET"].split(",") if s.strip()]
with open(path,'r',encoding='utf-8') as f:
    d = json.load(f)
known = {n["name"]: n for n in d["nodes"]}
unknown = [s for s in subset if s not in known]
if unknown:
    print(f"[ERR] 未知节点名：{unknown}")
    sys.exit(1)
mp = {nm: i for i, nm in enumerate(subset)}
print(json.dumps(mp, ensure_ascii=False))
PY
)"
    SUBSET_RC=$?
    if [[ $SUBSET_RC -ne 0 ]]; then
        echo "$SUBSET_OUT" >&2
        log_error "--nodes 子集校验失败"
        exit 1
    fi
    NODE_RANK_MAP_JSON="$(echo "$SUBSET_OUT" | tail -n1)"
    SUBSET_NNODES="$(echo "$NODES_SUBSET" | tr ',' '\n' | awk 'NF' | wc -l)"
    if [[ "$NNODES" != "$SUBSET_NNODES" ]]; then
        log_warn "--nodes 子集大小=$SUBSET_NNODES 与 --nnodes=$NNODES 不一致，已自动用子集大小覆盖"
        NNODES="$SUBSET_NNODES"
    fi
fi

# ---------------------------------------------------------------------------
# 生成 job_id 与任务 JSON
# ---------------------------------------------------------------------------
TS="$(date '+%Y%m%d_%H%M%S')"
JOB_ID="job_${TS}"
JOB_FILE="$DIST_JOBS_DIR/${JOB_ID}.json"

# 默认 wandb_run_name
if [[ -z "$WANDB_NAME" ]]; then
    YAML_STEM="$(basename "$YAML_PATH" .yaml)"
    YAML_STEM="${YAML_STEM%.yml}"
    WANDB_NAME="${YAML_STEM}__${TS}"
fi

WORKDIR="$(pwd)"

# ---------------------------------------------------------------------------
# 用 python3 安全生成 JSON（避免 shell 拼接转义错误）
# ---------------------------------------------------------------------------
JOB_FILE="$JOB_FILE" \
JOB_ID="$JOB_ID" \
YAML_PATH="$YAML_PATH" \
NNODES="$NNODES" \
MASTER_ADDR_VAL="$MASTER_ADDR_VAL" \
MASTER_PORT_VAL="$MASTER_PORT_VAL" \
NCCL_SOCKET_IFNAME_VAL="$NCCL_SOCKET_IFNAME_VAL" \
WORKDIR="$WORKDIR" \
WANDB_PROJECT="$WANDB_PROJECT" \
WANDB_NAME="$WANDB_NAME" \
WANDB_MODE="$WANDB_MODE" \
FORCE_SOCKET="$FORCE_SOCKET" \
FORCE_IB="$FORCE_IB" \
EXTRA_ENV="$EXTRA_ENV" \
RAMDISK_ENABLED="$RAMDISK_ENABLED" \
RAMDISK_ROOT="$RAMDISK_ROOT" \
MODEL_CACHE_ENABLED="$MODEL_CACHE_ENABLED" \
MODEL_CACHE_ROOT="$MODEL_CACHE_ROOT" \
NODE_RANK_MAP_JSON="$NODE_RANK_MAP_JSON" \
python3 <<'PY'
import json, os, time

def parse_extra(s):
    out = {}
    if not s.strip():
        return out
    for kv in s.split(","):
        kv = kv.strip()
        if not kv:
            continue
        if "=" not in kv:
            continue
        k, v = kv.split("=", 1)
        out[k.strip()] = v.strip()
    return out

nrm_raw = os.environ.get("NODE_RANK_MAP_JSON", "null")
node_rank_map = None
if nrm_raw and nrm_raw != "null":
    try:
        node_rank_map = json.loads(nrm_raw)
    except Exception:
        node_rank_map = None

job = {
    "job_id": os.environ["JOB_ID"],
    "yaml": os.environ["YAML_PATH"],
    "nnodes": int(os.environ["NNODES"]),
    "master_addr": os.environ["MASTER_ADDR_VAL"],
    "master_port": int(os.environ["MASTER_PORT_VAL"]),
    "nccl_socket_ifname": os.environ["NCCL_SOCKET_IFNAME_VAL"],
    "workdir": os.environ["WORKDIR"],
    "submit_time": time.strftime("%Y-%m-%d %H:%M:%S"),
    "wandb_project": os.environ.get("WANDB_PROJECT") or "hok_vla_sft",
    "wandb_run_name": os.environ.get("WANDB_NAME") or "",
    "wandb_mode": os.environ.get("WANDB_MODE") or "online",
    "force_socket_nccl": os.environ.get("FORCE_SOCKET") == "1",
    "force_ib_nccl": os.environ.get("FORCE_IB") == "1",
    "extra_env": parse_extra(os.environ.get("EXTRA_ENV","")),
    "ramdisk_enabled": os.environ.get("RAMDISK_ENABLED") == "1",
    "ramdisk_root": os.environ.get("RAMDISK_ROOT") or "/dev/shm/dist_launcher_data",
    "model_cache_enabled": os.environ.get("MODEL_CACHE_ENABLED") == "1",
    "model_cache_root": os.environ.get("MODEL_CACHE_ROOT") or "/dev/shm/dist_launcher_models",
}
if node_rank_map is not None:
    job["node_rank_map"] = node_rank_map

target = os.environ["JOB_FILE"]
tmp = target + ".tmp." + str(os.getpid())
with open(tmp, "w", encoding="utf-8") as f:
    json.dump(job, f, ensure_ascii=False, indent=2)
os.replace(tmp, target)
print(target)
PY

cat <<EOF

✅ 任务已投递：
   job_id     : $JOB_ID
   yaml       : $YAML_PATH
   nnodes     : $NNODES
   master     : $MASTER_ADDR_VAL:$MASTER_PORT_VAL
   wandb_run  : $WANDB_NAME (project=$WANDB_PROJECT, mode=$WANDB_MODE)
   force_*    : socket=$FORCE_SOCKET ib=$FORCE_IB
   ramdisk    : enabled=$RAMDISK_ENABLED root=$RAMDISK_ROOT
   model_cache: enabled=$MODEL_CACHE_ENABLED root=$MODEL_CACHE_ROOT
   job_file   : $JOB_FILE

📌 跟进命令：
   监控状态 :  bash $DIST_SCRIPTS_DIR/watch_status.sh
   查看日志 :  bash $DIST_SCRIPTS_DIR/tail_log.sh $JOB_ID
   停止任务 :  bash $DIST_SCRIPTS_DIR/stop_job.sh $JOB_ID

EOF
