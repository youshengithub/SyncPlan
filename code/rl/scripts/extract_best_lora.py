#!/usr/bin/env python3
"""
extract_best_lora.py
====================
从 /path/to/workspace/rl_runs 中，为每个模型找到达成率（TAR）最高的 LoRA adapter，
并复制到本地 /path/to/workspace/models/<model_name>_rl_best_lora 目录。

评判标准：
  - 解析每个实验目录下的 worker.log，提取每个 iter 的达成率
  - 同一模型可能有多个实验目录，取所有目录中全局最优的 iter
  - 复制对应 iter_XXXX/adapter/ 目录内容

用法：
  python extract_best_lora.py [--rl-runs-dir DIR] [--output-dir DIR] [--models MODEL1,MODEL2] [--dry-run]
"""

import argparse
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Optional

# ============================================================
# 默认配置
# ============================================================
DEFAULT_RL_RUNS_DIR = "/path/to/workspace/rl_runs"
DEFAULT_OUTPUT_DIR  = "/path/to/workspace/models"

# 目标模型列表（后缀名 -> 输出目录名）
TARGET_MODELS = {
    "llama31_8b":  "Llama-3.1-8B-Instruct_rl_best_lora",
    "llama32_3b":  "Llama-3.2-3B-Instruct_rl_best_lora",
    "llama32_1b":  "Llama-3.2-1B-Instruct_rl_best_lora",
    "qwen25_7b":   "Qwen2.5-7B-Instruct_rl_best_lora",
    "qwen25_3b":   "Qwen2.5-3B-Instruct_rl_best_lora",
    "qwen25_1.5b": "Qwen2.5-1.5B-Instruct_rl_best_lora",
    "qwen25_0.5b": "Qwen2.5-0.5B-Instruct_rl_best_lora",
}

# ============================================================
# 解析 worker.log：提取每个 iter 的达成率
# ============================================================
ITER_HEADER_RE = re.compile(r"===== (iter_\d+) 本轮统计")
TAR_RE          = re.compile(r"达成率\s*:\s*([\d.]+)%")


def parse_worker_log(log_path: Path) -> dict[str, float]:
    """
    返回 {iter_name: tar_percent} 字典，例如 {"iter_0000": 5.0, "iter_0001": 8.3, ...}
    """
    results: dict[str, float] = {}
    current_iter: Optional[str] = None

    try:
        with open(log_path, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                m_iter = ITER_HEADER_RE.search(line)
                if m_iter:
                    current_iter = m_iter.group(1)
                    continue
                if current_iter:
                    m_tar = TAR_RE.search(line)
                    if m_tar:
                        results[current_iter] = float(m_tar.group(1))
                        current_iter = None  # 每个 iter 只取第一次出现的达成率
    except Exception as e:
        print(f"  [WARN] 读取 {log_path} 失败: {e}")

    return results


# ============================================================
# 扫描 rl_runs 目录，为每个目标模型找到最优 iter
# ============================================================
def find_best_adapters(rl_runs_dir: Path, target_models: dict[str, str], min_iters: int = 20) -> dict[str, dict]:
    """
    返回 {model_key: {"run_dir": Path, "iter": str, "tar": float}} 或 None（未找到）
    只考虑 iter 数 >= min_iters 的实验目录。
    """
    best: dict[str, Optional[dict]] = {k: None for k in target_models}

    if not rl_runs_dir.exists():
        print(f"[ERROR] rl_runs 目录不存在: {rl_runs_dir}")
        sys.exit(1)

    # 遍历所有实验目录
    run_dirs = sorted([d for d in rl_runs_dir.iterdir() if d.is_dir()])
    print(f"[INFO] 共找到 {len(run_dirs)} 个实验目录，开始扫描...\n")

    for run_dir in run_dirs:
        dir_name = run_dir.name

        # 判断属于哪个目标模型
        matched_model = None
        for model_key in target_models:
            if dir_name.endswith(f"_{model_key}"):
                matched_model = model_key
                break
        if matched_model is None:
            continue

        log_path = run_dir / "worker.log"
        if not log_path.exists():
            print(f"  [SKIP] {dir_name}: 无 worker.log")
            continue

        iter_tars = parse_worker_log(log_path)
        if not iter_tars:
            print(f"  [SKIP] {dir_name}: worker.log 中未找到达成率数据")
            continue

        # 过滤轮数不足的实验
        if len(iter_tars) < min_iters:
            print(f"  [SKIP] {dir_name}: 仅 {len(iter_tars)} 轮，不足 {min_iters} 轮")
            continue

        # 找本实验目录中达成率最高的 iter        local_best_iter = None
        local_best_tar  = -1.0
        for iter_name, tar in sorted(iter_tars.items()):
            adapter_path = run_dir / iter_name / "adapter"
            if adapter_path.exists():
                if tar > local_best_tar:
                    local_best_tar  = tar
                    local_best_iter = iter_name

        if local_best_iter is None:
            print(f"  [SKIP] {dir_name}: 没有可用的 adapter 目录")
            continue

        print(f"  [SCAN] {dir_name}: 最优 iter={local_best_iter}, TAR={local_best_tar:.1f}%  (共 {len(iter_tars)} 轮)")

        # 与全局最优比较
        current_best = best[matched_model]
        if current_best is None or local_best_tar > current_best["tar"]:
            best[matched_model] = {
                "run_dir": run_dir,
                "iter":    local_best_iter,
                "tar":     local_best_tar,
            }

    return best


# ============================================================
# 复制 adapter 到目标目录
# ============================================================
def copy_adapter(src_adapter: Path, dst_dir: Path, dry_run: bool = False) -> bool:
    if not src_adapter.exists():
        print(f"  [ERROR] adapter 目录不存在: {src_adapter}")
        return False

    if dry_run:
        print(f"  [DRY-RUN] cp -r {src_adapter} -> {dst_dir}")
        return True

    if dst_dir.exists():
        print(f"  [INFO] 目标目录已存在，先删除: {dst_dir}")
        shutil.rmtree(dst_dir)

    dst_dir.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src_adapter, dst_dir)
    return True


# ============================================================
# 主函数
# ============================================================
def main():
    parser = argparse.ArgumentParser(description="提取每个模型最优 RL LoRA adapter")
    parser.add_argument("--rl-runs-dir", default=DEFAULT_RL_RUNS_DIR,
                        help=f"RL 实验根目录（默认: {DEFAULT_RL_RUNS_DIR}）")
    parser.add_argument("--output-dir",  default=DEFAULT_OUTPUT_DIR,
                        help=f"本地输出根目录（默认: {DEFAULT_OUTPUT_DIR}）")
    parser.add_argument("--models", default=None,
                        help="只处理指定模型，逗号分隔，例如: qwen25_3b,llama31_8b")
    parser.add_argument("--min-iters", type=int, default=20,
                        help="跳过 iter 数低于此值的实验目录（默认: 20）")
    parser.add_argument("--dry-run", action="store_true",
                        help="只打印操作，不实际复制文件")
    args = parser.parse_args()

    rl_runs_dir = Path(args.rl_runs_dir)
    output_dir  = Path(args.output_dir)

    # 过滤目标模型
    target_models = TARGET_MODELS
    if args.models:
        keys = [k.strip() for k in args.models.split(",")]
        target_models = {k: v for k, v in TARGET_MODELS.items() if k in keys}
        unknown = [k for k in keys if k not in TARGET_MODELS]
        if unknown:
            print(f"[WARN] 未知模型 key: {unknown}")
            print(f"[INFO] 支持的模型 key: {list(TARGET_MODELS.keys())}")

    print("=" * 60)
    print("  RL LoRA Best Adapter Extractor")
    print("=" * 60)
    print(f"  rl_runs_dir : {rl_runs_dir}")
    print(f"  output_dir  : {output_dir}")
    print(f"  目标模型    : {list(target_models.keys())}")
    print(f"  min_iters   : {args.min_iters}")
    print(f"  dry_run     : {args.dry_run}")
    print("=" * 60)
    print()

    # 扫描找最优
    best_map = find_best_adapters(rl_runs_dir, target_models, min_iters=args.min_iters)

    # 汇总并复制
    print()
    print("=" * 60)
    print("  汇总 & 复制")
    print("=" * 60)

    success_count = 0
    fail_count    = 0

    for model_key, output_name in target_models.items():
        info = best_map.get(model_key)
        if info is None:
            print(f"\n[MISS] {model_key}: 未找到任何有效实验数据")
            fail_count += 1
            continue

        src_adapter = info["run_dir"] / info["iter"] / "adapter"
        dst_dir     = output_dir / output_name

        print(f"\n[COPY] {model_key}")
        print(f"       来源: {src_adapter}")
        print(f"       目标: {dst_dir}")
        print(f"       最优: {info['iter']}  TAR={info['tar']:.1f}%  (实验: {info['run_dir'].name})")

        ok = copy_adapter(src_adapter, dst_dir, dry_run=args.dry_run)
        if ok:
            print(f"       状态: {'[DRY-RUN OK]' if args.dry_run else '[DONE]'}")
            success_count += 1
        else:
            print(f"       状态: [FAILED]")
            fail_count += 1

    print()
    print("=" * 60)
    print(f"  完成: 成功 {success_count} 个，失败/缺失 {fail_count} 个")
    print("=" * 60)


if __name__ == "__main__":
    main()
