#!/bin/bash
# 单机循环 rollout + 训练 —— 已迁移到 Python，本脚本仅做转发。
#
#   bash scripts/single_node_loop.sh --run-id mytest --total-iters 10
# 等价于
#   python3 scripts/single_node_loop.py --run-id mytest --total-iters 10

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "${PYTHON:-python3}" "${SCRIPT_DIR}/single_node_loop.py" "$@"
