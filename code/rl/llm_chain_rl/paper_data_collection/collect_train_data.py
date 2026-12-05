#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Collect and visualize RL training data for paper.

Scans each run directory under --src, reads up to --n iterations,
aggregates:
  * Task metrics (per-iter, from reward_records.jsonl):
      TAR, DLR, AED, Action Steps
  * Train metrics (per-iter aggregated, from adapter/train_log.jsonl):
      Loss, KL Loss, Entropy, Reward

Outputs CSV + per-metric PNG + overview PNG under
    <dst>/<run_name>/{task_metrics,train_metrics}/

Default args match the user-specified pipeline (no flags needed).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import ast

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------
DEFAULT_SRC = "/path/to/workspace/rl_runs"
DEFAULT_DST = (
    "/path/to/workspace/llm_chain_rl/llm_chain_rl/"
    "paper_data_collection/results"
)
DEFAULT_N = -1           # take all iters per run (-1 = no limit)
DEFAULT_MIN_ITERS = 10   # skip runs with fewer than this many iters
DEFAULT_EMA = 0.3        # smoothing factor for plots

ITER_RE = re.compile(r"^iter_(\d+)$")

# Plot styling -------------------------------------------------------------
plt.rcParams.update({
    "font.size": 15,
    "axes.titlesize": 17,
    "axes.labelsize": 15,
    "legend.fontsize": 11,
    "figure.dpi": 110,
    "savefig.dpi": 150,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "lines.linewidth": 1.6,
})

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("collect")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    """Read a .jsonl file; tolerate broken last line."""
    records: List[Dict[str, Any]] = []
    if not path.exists():
        return records
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return records


def list_iter_dirs(run_dir: Path) -> List[Tuple[int, Path]]:
    """Return sorted list of (iter_idx, iter_path) under a run dir."""
    out: List[Tuple[int, Path]] = []
    for entry in run_dir.iterdir():
        if not entry.is_dir():
            continue
        m = ITER_RE.match(entry.name)
        if not m:
            continue
        out.append((int(m.group(1)), entry))
    out.sort(key=lambda x: x[0])
    return out


def _moving_average(values: List[float], window: int) -> List[float]:
    """中心化简单移动平均（SMA）。返回与输入同长度的列表，边界使用收缩窗口。"""
    n = len(values)
    if n == 0 or window < 2:
        return list(values)
    half = window // 2
    out = []
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        seg = [v for v in values[lo:hi] if v is not None and not (isinstance(v, float) and np.isnan(v))]
        out.append(sum(seg) / len(seg) if seg else None)
    return out


def _adaptive_window(n: int, frac: float = 0.1, min_w: int = 5, max_w: int = 200) -> int:
    """自适应窗口大小：约为序列长度的 10%，clamp 到 [5, 200]，偏好奇数。"""
    w = max(min_w, min(max_w, int(round(n * frac))))
    if w % 2 == 0:
        w += 1
    return w


def _smooth_series(
    x: np.ndarray,
    y: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """过滤 NaN 后做自适应 SMA，返回 (xs, ys_smooth)。"""
    mask = ~np.isnan(y)
    if mask.sum() == 0:
        return x, y
    xv = x[mask]
    yv = y[mask]
    w = _adaptive_window(len(yv))
    ma = _moving_average(yv.tolist(), w)
    return xv, np.array(ma, dtype=float)


def _draw_band_and_line(
    ax,
    x: np.ndarray,
    y: np.ndarray,
    color: str,
    label: str,
    *,
    linestyle: str = "-",
    band_alpha: float = 0.12,
    line_alpha: float = 0.95,
    linewidth: float = 2.0,
    band_window: int = 50,
) -> Any:
    """画参考图风格：fill_between 半透明色带（原始波动范围）+ 粗实线 MA。

    返回用于图例的 Line2D 对象。
    """
    mask = ~np.isnan(y)
    if mask.sum() == 0:
        return None
    xv = x[mask]
    yv = y[mask]

    # 色带（原始波动范围 ±1 std，滑动窗口）
    w = min(band_window, max(3, len(yv) // 10))
    half = w // 2
    lo_band, hi_band = [], []
    for i in range(len(yv)):
        seg = yv[max(0, i - half): min(len(yv), i + half + 1)]
        mu = seg.mean()
        sd = seg.std()
        lo_band.append(mu - sd)
        hi_band.append(mu + sd)
    ax.fill_between(xv, lo_band, hi_band, color=color, alpha=band_alpha, zorder=2)

    # MA 粗线
    xs_ma, ys_ma = _smooth_series(xv, yv)
    ln, = ax.plot(
        xs_ma, ys_ma,
        color=color,
        linewidth=linewidth,
        linestyle=linestyle,
        alpha=line_alpha,
        label=label,
        zorder=5,
    )
    return ln


def _draw_line_only(
    ax,
    x: np.ndarray,
    y: np.ndarray,
    color: str,
    label: str,
    *,
    linestyle: str = "-",
    line_alpha: float = 0.95,
    linewidth: float = 2.0,
    band_alpha: float = 0.10,
    band_window: int = 100,
) -> Any:
    """画 MA 平滑线 + 很小的色带（train 图使用）。"""
    mask = ~np.isnan(y)
    if mask.sum() == 0:
        return None
    xv = x[mask]
    yv = y[mask]

    xs_ma, ys_ma = _smooth_series(xv, yv)

    # 小色带：围绕 MA 线，宽度为数值范围的固定比例（视觉上统一且很窄）
    val_range = np.nanmax(ys_ma) - np.nanmin(ys_ma)
    half_band = val_range * 0.16   # 色带宽度 = 数值范围的 16%
    lo_band = ys_ma - half_band
    hi_band = ys_ma + half_band
    ax.fill_between(xs_ma, lo_band, hi_band, color=color, alpha=band_alpha, zorder=2)

    ln, = ax.plot(
        xs_ma, ys_ma,
        color=color,
        linewidth=linewidth,
        linestyle=linestyle,
        alpha=line_alpha,
        label=label,
        zorder=5,
    )
    return ln


def safe_mean(seq: List[float]) -> float:
    arr = [x for x in seq if x is not None and not (isinstance(x, float) and np.isnan(x))]
    if not arr:
        return float("nan")
    return float(np.mean(arr))


# ---------------------------------------------------------------------------
# Per-iter aggregation
# ---------------------------------------------------------------------------

# Regex patterns for worker.log stats block
_RE_ITER_HEADER = re.compile(r"iter_(?P<idx>\d+)\s+本轮统计.*共\s*(?P<n>\d+)\s*局")
_RE_TAR         = re.compile(r"达成率\s*:\s*(?P<v>[\d.]+)%")
_RE_STEPS       = re.compile(r"平均完成步数\s*:\s*(?P<aed>[\d.]+)\s*\(movement=(?P<mv>[\d.]+)\)")
_RE_DEADLOCK    = re.compile(r"deadlock=(?P<v>[\d.]+)")
_RE_REWARD      = re.compile(r"平均\s*reward\s*:\s*(?P<v>[\-\d.]+)")


def parse_worker_log(run_dir: Path) -> Dict[int, Dict[str, float]]:
    """Parse worker.log and return {iter_idx: metrics_dict}."""
    log_path = run_dir / "worker.log"
    if not log_path.exists():
        return {}

    result: Dict[int, Dict[str, float]] = {}
    current: Optional[Dict[str, float]] = None
    current_idx: Optional[int] = None

    with log_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            # detect iter header
            m = _RE_ITER_HEADER.search(line)
            if m:
                # save previous block
                if current_idx is not None and current is not None:
                    result[current_idx] = current
                current_idx = int(m.group("idx"))
                current = {"n_samples": int(m.group("n"))}
                continue

            if current is None:
                continue

            m = _RE_TAR.search(line)
            if m:
                current["TAR"] = float(m.group("v")) / 100.0
                continue

            m = _RE_STEPS.search(line)
            if m:
                current["AED"]          = float(m.group("aed"))
                current["Action Steps"] = float(m.group("mv"))
                continue

            m = _RE_DEADLOCK.search(line)
            if m and "DLR" not in current:
                current["DLR"] = float(m.group("v"))
                continue

            m = _RE_REWARD.search(line)
            if m:
                current["Reward"] = float(m.group("v"))
                continue

    # save last block
    if current_idx is not None and current is not None:
        result[current_idx] = current

    return result


def aggregate_task_metrics(iter_dir: Path) -> Optional[Dict[str, float]]:
    """Fallback: aggregate one iter's reward_records.jsonl into task metrics.
    Used only when worker.log data is unavailable for this iter."""
    records = read_jsonl(iter_dir / "reward_records.jsonl")
    if not records:
        return None

    outcomes = [r.get("outcome", "") for r in records]
    n = len(outcomes)
    successes = sum(1 for o in outcomes if o == "success")
    deadlocks = sum(1 for o in outcomes if o == "deadlock")

    return {
        "TAR": successes / n,
        "DLR": deadlocks / n,
        "AED": safe_mean([r.get("completion_steps") for r in records if r.get("outcome") == "success"]),
        "Action Steps": safe_mean([r.get("movement_steps") for r in records]),
        "Reward": safe_mean([r.get("reward") for r in records]),
        "n_samples": n,
    }


# 旧格式正则：[step N/M] loss=... policy=... kl=... lr=... reward_avg=...
_TRAIN_STEP_RE = re.compile(
    r"\[step\s+(\d+)/(\d+)\]\s+"
    r"loss=([\-\d.]+)\s+"
    r"policy=([\-\d.]+)\s+"
    r"kl=([\-\d.]+)\s+"
    r"lr=([\-\d.eE+]+)\s+"
    r"reward_avg=([\-\d.]+)"
    r"(?:\s+\|\s+([\d.]+)s/step)?"
)


def _parse_train_log(log_path: Path) -> List[Dict[str, Any]]:
    """解析 iter_dir/train.log，自动识别两种格式（与 dashboard data_loader 完全一致）：

    1) 旧 single_node_loop 文本格式：
       [step N/M] loss=... policy=... kl=... lr=... reward_avg=...
    2) TRL GRPOTrainer dict 格式（每行一个 Python dict repr）：
       {'loss': ..., 'learning_rate': ..., 'offline_reward': ..., 'entropy': ..., 'epoch': ...}

    字段映射（TRL 格式）：
      learning_rate  -> lr
      kl             -> kl_loss
      offline_reward -> reward_mean
      entropy        -> entropy_mean
    """
    if not log_path.is_file():
        return []

    trl_rename = {
        "learning_rate": "lr",
        "kl": "kl_loss",
        "offline_reward": "reward_mean",
        "offline_reward_std": "reward_std",
        "entropy": "entropy_mean",
        "clip_ratio/region_mean": "clip_fraction",
    }
    trl_keep = {"loss", "grad_norm", "epoch"}

    entries: List[Dict[str, Any]] = []
    trl_step = 0

    with log_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            # 1) 旧格式
            m = _TRAIN_STEP_RE.search(line)
            if m:
                entry: Dict[str, Any] = {
                    "step":        int(m.group(1)),
                    "total_steps": int(m.group(2)),
                    "loss":        float(m.group(3)),
                    "policy_loss": float(m.group(4)),
                    "kl_loss":     float(m.group(5)),
                    "lr":          float(m.group(6)),
                    "reward_mean": float(m.group(7)),
                }
                if m.group(8):
                    entry["elapsed_s"] = float(m.group(8))
                entries.append(entry)
                continue

            # 2) TRL dict 格式
            stripped = line.strip()
            if not (stripped.startswith("{") and stripped.endswith("}") and "'loss'" in stripped):
                continue
            try:
                d = ast.literal_eval(stripped)
            except (ValueError, SyntaxError):
                continue
            if not isinstance(d, dict):
                continue
            out: Dict[str, Any] = {}
            for k in trl_keep:
                if k in d:
                    try:
                        out[k] = float(d[k])
                    except (TypeError, ValueError):
                        pass
            for src, dst in trl_rename.items():
                if src in d:
                    try:
                        out[dst] = float(d[src])
                    except (TypeError, ValueError):
                        pass
            if not out:
                continue
            trl_step += 1
            out["step"] = trl_step
            entries.append(out)

    return entries


def collect_train_metrics(
    iter_dirs: List[Tuple[int, Path]],
) -> pd.DataFrame:
    """从每个 iter_dir/train.log 提取 TRL 训练步指标，累积为全局 step。

    与 dashboard data_loader 保持一致：
      - 读 iter_dir/train.log（TRL dict 格式）
      - 字段映射：offline_reward→Reward, entropy→Entropy, loss→Loss
    """
    rows: List[Dict[str, Any]] = []
    global_step = 0
    for iter_idx, iter_dir in iter_dirs:
        recs = _parse_train_log(iter_dir / "train.log")
        if not recs:
            continue
        for r in recs:
            global_step += 1
            rows.append({
                "global_step": global_step,
                "iter":        iter_idx,
                "Loss":        r.get("loss"),
                "KL Loss":     r.get("kl_loss"),
                "Entropy":     r.get("entropy_mean"),
                "Reward":      r.get("reward_mean"),
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
def plot_metric(
    x: np.ndarray,
    y: np.ndarray,
    *,
    xlabel: str,
    ylabel: str,
    title: str,
    out_path: Path,
    ema: float,
    color: str = "C0",
) -> None:
    if (~np.isnan(y)).sum() == 0:
        log.warning("    skip plot (all NaN): %s", out_path.name)
        return

    fig, ax = plt.subplots(figsize=(7, 4.2))
    _draw_band_and_line(ax, x, y, color, label=ylabel)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend(loc="best", fontsize=9)
    # 横坐标从0开始，去掉两端空白
    if len(x) > 0:
        ax.set_xlim(left=0, right=float(x.max()))
    ax.margins(x=0)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    # 同时保存 PDF
    pdf_path = out_path.with_suffix(".pdf")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)


def plot_dual_axis(
    x: np.ndarray,
    left_series: List[Tuple[str, np.ndarray, str]],    # (label, y, color)
    right_series: List[Tuple[str, np.ndarray, str]],
    *,
    xlabel: str,
    left_ylabel: str,
    right_ylabel: str,
    title: str,
    out_path: Path,
    ema: float,
    left_ylim: Optional[Tuple[float, float]] = None,
    right_ylim: Optional[Tuple[float, float]] = None,
    left_pct: bool = False,
    draw_fn=None,
) -> None:
    """Plot multiple metrics on a single figure with dual Y axes.

    Each metric is drawn as: faint raw line + solid EMA-smoothed line.
    """
    if not left_series and not right_series:
        return

    fig, ax_left = plt.subplots(figsize=(7, 5.25))
    ax_right = ax_left.twinx() if right_series else None

    handles: List[Any] = []
    labels: List[str] = []

    # draw_fn 默认用带色带的函数，可通过参数覆盖
    _fn = draw_fn if draw_fn is not None else _draw_band_and_line

    def _draw(ax, series, linestyle="-"):
        for label, y, color in series:
            ln = _fn(
                ax, x, y, color, label,
                linestyle=linestyle,
            )
            if ln is not None:
                handles.append(ln)
                labels.append(label)

    _draw(ax_left, left_series, linestyle="-")
    ax_left.set_xlabel(xlabel)
    ax_left.set_ylabel(left_ylabel)
    ax_left.grid(True, alpha=0.25)
    if left_ylim is not None:
        ax_left.set_ylim(left_ylim)
    if left_pct:
        ax_left.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v*100:.0f}%"))

    if ax_right is not None:
        _draw(ax_right, right_series, linestyle="--")
        ax_right.set_ylabel(right_ylabel)
        ax_right.grid(False)
        if right_ylim is not None:
            ax_right.set_ylim(right_ylim)

    if handles:
        ax_left.legend(
            handles, labels,
            loc="upper right",
            ncol=min(len(handles), 2),
            frameon=False,
        )

    # 横坐标从0开始，去掉两端空白
    if len(x) > 0:
        ax_left.set_xlim(left=0, right=float(x.max()))
    ax_left.margins(x=0)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    # 同时保存 PDF
    pdf_path = out_path.with_suffix(".pdf")
    fig.savefig(out_path, bbox_inches="tight")
    # 同时保存 PDF
    pdf_path = out_path.with_suffix(".pdf")
    fig.savefig(pdf_path, bbox_inches="tight")
    # 同时保存 SVG
    svg_path = out_path.with_suffix(".svg")
    fig.savefig(svg_path, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Per-run processing# ---------------------------------------------------------------------------
TASK_METRIC_COLORS = {
    "TAR": "tab:green",
    "DLR": "tab:red",
    "AED": "tab:blue",
    "Action Steps": "tab:orange",
    "Reward": "tab:purple",
}

# 图例显示名称（缩写 → 全称）
TASK_METRIC_LABELS = {
    "TAR": "Task Achievement Rate",
    "DLR": "Deadlock Rate",
    "AED": "Avg. Episode Duration",
    "Action Steps": "Action Steps",
    "Reward": "Reward",
}

TRAIN_METRIC_COLORS = {
    "Loss":    "tab:red",
    "KL Loss": "tab:orange",
    "Entropy": "tab:blue",
    "Reward":  "tab:purple",
}


def process_run(
    run_dir: Path,
    out_root: Path,
    n: int,
    min_iters: int,
    ema: float,
) -> Optional[str]:
    """Return status string for summary log; None if skipped silently."""
    iters = list_iter_dirs(run_dir)
    if len(iters) < min_iters:
        log.info("  skip %s (only %d iters < min_iters=%d)",
                 run_dir.name, len(iters), min_iters)
        return None

    if n > 0:
        iters = iters[:n]

    log.info("  process %s  (%d iters)", run_dir.name, len(iters))

    # 从 run_dir 名字中提取模型名和大小，格式如 multi_rl_260623_113953_qwen25_3b
    # 取最后两段作为模型标识，例如 qwen25_3b
    parts = run_dir.name.split("_")
    model_tag = "_".join(parts[-2:]) if len(parts) >= 2 else run_dir.name

    # --- task metrics (prefer worker.log, fallback to reward_records.jsonl) ---
    worker_data = parse_worker_log(run_dir)
    task_rows: List[Dict[str, Any]] = []
    for iter_idx, iter_path in iters:
        if iter_idx in worker_data:
            agg = dict(worker_data[iter_idx])
        else:
            agg = aggregate_task_metrics(iter_path)
            if agg is None:
                continue
        agg["iter"] = iter_idx
        task_rows.append(agg)
    task_df = pd.DataFrame(task_rows)
    if not task_df.empty:
        task_df = task_df[
            ["iter", "TAR", "DLR", "AED", "Action Steps", "n_samples"]
        ].sort_values("iter").reset_index(drop=True)

    # --- train metrics ---
    train_df = collect_train_metrics(iters)

    # --- output dir ---
    run_out = out_root / run_dir.name
    task_out = run_out / "task_metrics"
    train_out = run_out / "train_metrics"
    task_out.mkdir(parents=True, exist_ok=True)
    train_out.mkdir(parents=True, exist_ok=True)

    # --- save CSV ---
    if not task_df.empty:
        task_df.to_csv(task_out / "metrics.csv", index=False)
        task_df.to_json(task_out / "metrics.json", orient="records", indent=2)
    if not train_df.empty:
        train_df.to_csv(train_out / "metrics.csv", index=False)

    # --- plots: task ---
    if not task_df.empty:
        x = task_df["iter"].to_numpy()
        left_cols = ["TAR", "DLR"]                       # rates in [0, 1]
        right_cols = ["AED", "Action Steps"]               # steps scale

        # per-metric single plots (kept for inspection)
        for col in left_cols + right_cols:
            y = task_df[col].to_numpy(dtype=float)
            color = TASK_METRIC_COLORS[col]
            fname = col.replace(" ", "_") + ".png"
            plot_metric(
                x, y,
                xlabel="Iteration",
                ylabel=col,
                title=f"{run_dir.name} — {col}",
                out_path=task_out / fname,
                ema=ema,
                color=color,
            )

        left_series = [
            (TASK_METRIC_LABELS.get(c, c), task_df[c].to_numpy(dtype=float), TASK_METRIC_COLORS[c])
            for c in left_cols
        ]
        right_series = [
            (TASK_METRIC_LABELS.get(c, c), task_df[c].to_numpy(dtype=float), TASK_METRIC_COLORS[c])
            for c in right_cols
        ]
        plot_dual_axis(
            x, left_series, right_series,
            xlabel="Iteration",
            left_ylabel="Rate",
            right_ylabel="Steps",
            title=f"{run_dir.name} — Task Metrics",
            out_path=task_out / f"{model_tag}_task.png",
            ema=ema,
            left_ylim=(0.0, 1.2),
            right_ylim=(0.0, 100.0),
            left_pct=True,
        )

    # --- plots: train ---
    if not train_df.empty:
        train_df = train_df.sort_values("global_step").reset_index(drop=True)
        x = train_df["global_step"].to_numpy()
        left_cols  = ["Loss", "KL Loss", "Reward"]   # left axis
        right_cols = ["Entropy"]                      # right axis (different scale)

        # per-metric single plots (kept for inspection)
        for col in left_cols + right_cols:
            y = train_df[col].to_numpy(dtype=float)
            color = TRAIN_METRIC_COLORS[col]
            fname = col.replace(" ", "_") + ".png"
            plot_metric(
                x, y,
                xlabel="Global Step",
                ylabel=col,
                title=f"{run_dir.name} — {col}",
                out_path=train_out / fname,
                ema=ema,
                color=color,
            )

        # 检测 Entropy 是否有有效数据
        entropy_y = train_df["Entropy"].to_numpy(dtype=float)
        has_entropy = (~np.isnan(entropy_y)).sum() > 0

        left_series = [
            (c, train_df[c].to_numpy(dtype=float), TRAIN_METRIC_COLORS[c])
            for c in left_cols
        ]

        if has_entropy:
            right_series = [
                (c, train_df[c].to_numpy(dtype=float), TRAIN_METRIC_COLORS[c])
                for c in right_cols
            ]
            plot_dual_axis(
                x, left_series, right_series,
                xlabel="Global Step",
                left_ylabel="Loss / KL Loss / Reward",
                right_ylabel="Entropy",
                title=f"{run_dir.name} — Train Metrics",
                out_path=train_out / f"{model_tag}_train.png",
                ema=ema,
                left_ylim=(-0.1, 1.0),
                right_ylim=(0.0, 0.1),
                draw_fn=_draw_line_only,
            )
        else:
            # 没有 Entropy，单坐标轴
            fig, ax = plt.subplots(figsize=(7, 5.25))
            handles, labels_list = [], []
            for label, y, color in left_series:
                ln = _draw_line_only(ax, x, y, color, label)
                if ln is not None:
                    handles.append(ln)
                    labels_list.append(label)
            ax.set_xlabel("Global Step")
            ax.set_ylabel("Loss / KL Loss / Reward")
            ax.grid(True, alpha=0.25)
            if handles:
                ax.legend(handles, labels_list, loc="best", frameon=False,
                          fontsize=14)
            if len(x) > 0:
                ax.set_xlim(left=0, right=float(x.max()))
            ax.margins(x=0)
            fig.tight_layout()
            out_path = train_out / f"{model_tag}_train.png"
            fig.savefig(out_path, bbox_inches="tight")
            fig.savefig(out_path.with_suffix(".pdf"), bbox_inches="tight")
            fig.savefig(out_path.with_suffix(".svg"), bbox_inches="tight")
            plt.close(fig)

    return (
        f"{run_dir.name}: "
        f"task_rows={len(task_df)}, train_rows={len(train_df)}"
    )


# ---------------------------------------------------------------------------
# Entry
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Collect & plot RL training data from rl_runs.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--src", type=str, default=DEFAULT_SRC,
                   help="Directory containing run subfolders.")
    p.add_argument("--dst", type=str, default=DEFAULT_DST,
                   help="Output directory.")
    p.add_argument("--n", type=int, default=DEFAULT_N,
                   help="Take only the first N iters per run "
                        "(use -1 for all).")
    p.add_argument("--min-iters", type=int, default=DEFAULT_MIN_ITERS,
                   help="Skip runs whose iter count is below this.")
    p.add_argument("--ema", type=float, default=DEFAULT_EMA,
                   help="EMA smoothing alpha (0 < a <= 1).")
    p.add_argument("--include", type=str, default="",
                   help="Optional substring filter on run dir name.")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    src = Path(args.src)
    dst = Path(args.dst)

    if not src.exists():
        log.error("Source directory does not exist: %s", src)
        return 1

    dst.mkdir(parents=True, exist_ok=True)

    run_dirs = sorted(
        [d for d in src.iterdir() if d.is_dir() and not d.name.startswith(".")]
    )
    if args.include:
        run_dirs = [d for d in run_dirs if args.include in d.name]

    log.info("Source : %s", src)
    log.info("Dest   : %s", dst)
    log.info("Runs   : %d", len(run_dirs))
    log.info("n=%s  min_iters=%s  ema=%s",
             args.n, args.min_iters, args.ema)

    summary: List[str] = []
    workers = min(20, len(run_dirs)) if run_dirs else 1
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(
                process_run,
                run_dir, dst,
                args.n, args.min_iters, args.ema,
            ): run_dir
            for run_dir in run_dirs
        }
        for fut in as_completed(futures):
            run_dir = futures[fut]
            try:
                res = fut.result()
                if res:
                    summary.append(res)
                    log.info("  OK  %s", res)
            except Exception as e:                      # noqa: BLE001
                log.exception("  FAILED %s: %s", run_dir.name, e)

    # write summary
    if summary:
        summary_path = dst / "_summary.txt"
        summary_path.write_text("\n".join(summary), encoding="utf-8")

    log.info("Done. Processed %d run(s). See %s",
             len(summary), dst)
    return 0


if __name__ == "__main__":
    sys.exit(main())
