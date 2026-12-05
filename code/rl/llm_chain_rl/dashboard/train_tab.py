"""GRPO Training tab for the dashboard.

Reads train_log.jsonl produced by trainer/grpo.py and displays:
- Loss curves (policy_loss, kl_loss, total loss)
- Reward distribution
- KL divergence over steps
- Clip fraction over steps
- Learning rate schedule
- Sample browser (from grpo_data.jsonl)
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _load_train_log(log_path: Path) -> List[Dict[str, Any]]:
    """Load train_log.jsonl into list of dicts."""
    if not log_path.is_file():
        return []
    entries = []
    with open(log_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    entries.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return entries


def _load_grpo_data(data_path: Path, max_samples: int = 500) -> List[Dict[str, Any]]:
    """Load grpo_data.jsonl samples for browsing."""
    if not data_path.is_file():
        return []
    samples = []
    with open(data_path, "r", encoding="utf-8") as f:
        for line in f:
            if len(samples) >= max_samples:
                break
            line = line.strip()
            if line:
                try:
                    samples.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return samples


def _ema_nan(values: List[float], alpha: Optional[float] = None) -> List[float]:
    """nan-aware EMA：遇到 nan 沿用上一次 EMA 值；全 nan 则返回全 nan。"""
    import math as _m
    if not values:
        return []
    valid = [v for v in values if not _m.isnan(v)]
    if not valid:
        return [float("nan")] * len(values)
    if alpha is None:
        n = max(5, len(valid) // 30)
        alpha = 2.0 / (n + 1)
    out: List[float] = []
    last_ema: Optional[float] = None
    for v in values:
        if _m.isnan(v):
            out.append(last_ema if last_ema is not None else float("nan"))
            continue
        last_ema = v if last_ema is None else alpha * v + (1 - alpha) * last_ema
        out.append(last_ema)
    return out


def build_entropy_chart(entries: List[Dict[str, Any]]) -> Optional[plt.Figure]:
    """策略熵监控图（参考 ICLR 2026 *On Entropy Control in LLM-RL Algorithms*）。

    左图：full-vocab token-level entropy（H = -Σ p log p）随训练演化
    右图：clamped entropy（top-K=20 重归一化熵，AEnt 论文式诊断指标）

    缺字段（旧 train_log）会以 nan 显示，自然断线。
    """
    import math as _m
    if not entries:
        return None

    steps = [e.get("step", i) for i, e in enumerate(entries)]
    ent_full = [e.get("entropy_mean", float("nan")) for e in entries]
    ent_clamp = [e.get("clamped_entropy_mean", float("nan")) for e in entries]

    has_full = any(not _m.isnan(v) for v in ent_full)
    has_clamp = any(not _m.isnan(v) for v in ent_clamp)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    if not has_full and not has_clamp:
        for ax in axes:
            ax.text(0.5, 0.5,
                    "尚未记录 entropy 字段\n"
                    "（trainer 已支持，需重新跑一轮 RL iter 才能产生）",
                    ha="center", va="center", transform=ax.transAxes,
                    color="#999", fontsize=11)
            ax.set_axis_off()
        fig.tight_layout()
        return fig

    # 左：full entropy
    ax = axes[0]
    if has_full:
        arr = np.array(ent_full, dtype=float)
        ax.plot(steps, arr, linewidth=0.7, color="#7b1fa2", alpha=0.3, label="raw")
        ax.plot(steps, _ema_nan(ent_full), linewidth=1.8, color="#7b1fa2",
                alpha=0.95, label="EMA")
    else:
        ax.text(0.5, 0.5, "no full-entropy data", ha="center", va="center",
                transform=ax.transAxes, color="#999")
    ax.set_title("Policy Entropy (full vocab)\nH = -Σ p log p, per response token", fontsize=10)
    ax.set_xlabel("Step")
    ax.set_ylabel("entropy (nats)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="best", framealpha=0.85)

    # 右：clamped entropy
    ax = axes[1]
    if has_clamp:
        arr = np.array(ent_clamp, dtype=float)
        ax.plot(steps, arr, linewidth=0.7, color="#00897b", alpha=0.3, label="raw")
        ax.plot(steps, _ema_nan(ent_clamp), linewidth=1.8, color="#00897b",
                alpha=0.95, label="EMA")
        # 上界 log(K=20) ≈ 2.996，标注以便参照
        ax.axhline(np.log(20), color="#999", linestyle="--", linewidth=0.8,
                   alpha=0.6, label=f"max = log(20) ≈ {np.log(20):.2f}")
    else:
        ax.text(0.5, 0.5, "no clamped-entropy data", ha="center", va="center",
                transform=ax.transAxes, color="#999")
    ax.set_title("Clamped Entropy (top-20, AEnt)\nrenormalized over top-K tokens", fontsize=10)
    ax.set_xlabel("Step")
    ax.set_ylabel("entropy (nats)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="best", framealpha=0.85)

    fig.tight_layout()
    return fig


# 旧 EMA 别名，向后兼容（_ema_nan 对无 nan 数据行为完全一致）
_ema = _ema_nan


def _plot_loss_panel(ax, steps, values, color, title, *, show_zero=True, show_sign_fill=False):
    """单个 loss 子图：原始数据(细+半透明) + EMA 平滑(粗) + y=0 baseline。"""
    arr = np.array(values, dtype=float)
    # 原始细线
    ax.plot(steps, arr, linewidth=0.7, color=color, alpha=0.28, label="raw")
    # EMA 平滑
    ema = _ema(values)
    ax.plot(steps, ema, linewidth=1.8, color=color, alpha=0.95, label="EMA")
    if show_zero:
        ax.axhline(0, color="#666", linewidth=0.8, linestyle="--", alpha=0.55)
    # 正负区微填色，强调"围绕 0 震荡"
    if show_sign_fill:
        ax.fill_between(steps, ema, 0, where=np.array(ema) >= 0,
                        color="#ef5350", alpha=0.08, interpolate=True)
        ax.fill_between(steps, ema, 0, where=np.array(ema) < 0,
                        color="#42a5f5", alpha=0.08, interpolate=True)
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("Step")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="upper right", framealpha=0.85)


def build_loss_curves(entries: List[Dict[str, Any]]) -> Optional[plt.Figure]:
    """Build loss curves: total loss, policy loss, KL loss.

    显示策略：原始细线 + EMA 平滑（粗线），并标 y=0 baseline。
    GRPO 中 advantage 标准化后均值=0，所以 policy/total loss 围绕 0 震荡是正常现象，
    EMA 趋势 ≈ 0 即代表训练稳定；真正反映学习效果的是 reward_mean 与 success rate。
    """
    if not entries:
        return None

    steps = [e["step"] for e in entries]
    total_loss = [e.get("loss", 0) for e in entries]
    policy_loss = [e.get("policy_loss", 0) for e in entries]
    kl_loss = [e.get("kl_loss", 0) for e in entries]

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    _plot_loss_panel(axes[0], steps, total_loss, "#1565c0",
                     "Total Loss (= policy + β·KL)", show_sign_fill=True)
    _plot_loss_panel(axes[1], steps, policy_loss, "#e65100",
                     "Policy Loss  (clipped surrogate)", show_sign_fill=True)
    # KL loss 始终 ≥ 0，不需要正负填色和 zero line 视觉强调
    _plot_loss_panel(axes[2], steps, kl_loss, "#6a1b9a",
                     "KL Loss  (≥ 0)", show_zero=False, show_sign_fill=False)

    fig.tight_layout()
    return fig


def build_metrics_curves(entries: List[Dict[str, Any]]) -> Optional[plt.Figure]:
    """Build secondary metrics: clip_fraction, grad_norm, lr, ratio_mean.

    每个指标显示 raw（细线半透明）+ EMA（粗实线），便于看出整体趋势。
    """
    if not entries:
        return None

    steps = [e["step"] for e in entries]

    def _draw(ax, ys, color, *, with_ema=True):
        ax.plot(steps, ys, linewidth=0.7, color=color, alpha=0.3,
                label="raw" if with_ema else None)
        if with_ema:
            ax.plot(steps, _ema(ys), linewidth=1.8, color=color, alpha=0.95, label="EMA")

    fig, axes = plt.subplots(2, 2, figsize=(12, 7))

    # Clip fraction
    ax = axes[0, 0]
    _draw(ax, [e.get("clip_fraction", 0) for e in entries], "#c62828")
    ax.set_title("Clip Fraction", fontsize=11)
    ax.set_xlabel("Step")
    ax.axhline(y=0.2, color="gray", linestyle="--", alpha=0.5, label="typical threshold")
    ax.legend(fontsize=8, loc="best", framealpha=0.85)
    ax.grid(True, alpha=0.3)

    # Grad norm
    ax = axes[0, 1]
    _draw(ax, [e.get("grad_norm", 0) for e in entries], "#2e7d32")
    ax.set_title("Gradient Norm", fontsize=11)
    ax.set_xlabel("Step")
    ax.legend(fontsize=8, loc="best", framealpha=0.85)
    ax.grid(True, alpha=0.3)

    # Learning rate (lr 通常单调下降，不需要 EMA)
    ax = axes[1, 0]
    _draw(ax, [e.get("lr", 0) for e in entries], "#00838f", with_ema=False)
    ax.set_title("Learning Rate", fontsize=11)
    ax.set_xlabel("Step")
    ax.ticklabel_format(axis="y", style="scientific", scilimits=(-3, -3))
    ax.grid(True, alpha=0.3)

    # Ratio mean
    ax = axes[1, 1]
    _draw(ax, [e.get("ratio_mean", 1.0) for e in entries], "#e65100")
    ax.axhline(y=1.0, color="gray", linestyle="--", alpha=0.5, label="ratio=1 (no update)")
    ax.set_title("Policy Ratio (mean)", fontsize=11)
    ax.set_xlabel("Step")
    ax.legend(fontsize=8, loc="best", framealpha=0.85)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    return fig


def build_reward_advantage_chart(entries: List[Dict[str, Any]]) -> Optional[plt.Figure]:
    """Build reward and advantage distribution over training steps.

    左图：reward_mean（含 ±std 阴影 + EMA 趋势线）
    右图：advantage_mean（标准化后理论上 ≈ 0；显示 ±std 阴影 + EMA）
    """
    if not entries:
        return None

    steps = [e["step"] for e in entries]
    reward_mean = [e.get("reward_mean", 0) for e in entries]
    reward_std = [e.get("reward_std", 0) for e in entries]
    adv_mean = [e.get("advantage_mean", 0) for e in entries]
    adv_std = [e.get("advantage_std", 0) for e in entries]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    ax = axes[0]
    rm = np.array(reward_mean)
    rs = np.array(reward_std)
    st = np.array(steps)
    ax.plot(st, rm, linewidth=0.8, color="#1565c0", alpha=0.35, label="raw mean")
    ax.fill_between(st, rm - rs, rm + rs, alpha=0.15, color="#1565c0", label="±std")
    rm_ema = np.array(_ema(reward_mean))
    ax.plot(st, rm_ema, linewidth=2.0, color="#0d47a1", label="EMA mean")
    ax.set_title("Batch Reward (mean ± std, with EMA)", fontsize=11)
    ax.set_xlabel("Step")
    ax.legend(fontsize=8, loc="best", framealpha=0.85)
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    am = np.array(adv_mean)
    a_s = np.array(adv_std)
    ax.plot(st, am, linewidth=0.8, color="#e65100", alpha=0.35, label="raw mean")
    ax.fill_between(st, am - a_s, am + a_s, alpha=0.15, color="#e65100", label="±std")
    am_ema = np.array(_ema(adv_mean))
    ax.plot(st, am_ema, linewidth=2.0, color="#bf360c", label="EMA mean")
    ax.axhline(0, color="#666", linewidth=0.8, linestyle="--", alpha=0.55)
    ax.set_title("Batch Advantage (mean ± std, with EMA)", fontsize=11)
    ax.set_xlabel("Step")
    ax.legend(fontsize=8, loc="best", framealpha=0.85)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    return fig


def build_training_summary_html(entries: List[Dict[str, Any]], config: Optional[Dict] = None) -> str:
    """Build HTML summary of training run."""
    if not entries:
        return '<div style="font-family: sans-serif; padding: 16px; color: #666;">No training data found. Run <code>python -m llm_chain_rl.train_grpo --data grpo_data.jsonl --output ./output</code> to generate training logs.</div>'

    first = entries[0]
    last = entries[-1]
    total_steps = last.get("total_steps", len(entries))
    current_step = last.get("step", 0)
    n_epochs = last.get("epoch", 0)
    total_time = sum(e.get("elapsed_s", 0) for e in entries)

    # Final metrics
    final_loss = last.get("loss", 0)
    final_kl = last.get("kl_loss", 0)
    final_clip = last.get("clip_fraction", 0)
    best_loss = min(e.get("loss", float("inf")) for e in entries)

    # Progress bar
    pct = min(100, current_step / total_steps * 100) if total_steps > 0 else 0

    html = f"""
    <div style="font-family: sans-serif; padding: 16px;">
        <h2>GRPO Training Status</h2>
        <div style="background: #e0e0e0; border-radius: 8px; height: 24px; width: 100%; margin-bottom: 16px;">
            <div style="background: #1565c0; border-radius: 8px; height: 24px; width: {pct}%;
                        display: flex; align-items: center; justify-content: center; color: white; font-size: 12px;">
                {pct:.0f}% ({current_step}/{total_steps} steps)
            </div>
        </div>
        <table style="border-collapse: collapse; width: 100%; margin-bottom: 16px;">
            <tr><td style="padding: 4px 12px; color: #666; width: 180px;">Steps</td>
                <td style="padding: 4px 12px;"><b>{current_step}</b> / {total_steps}</td></tr>
            <tr><td style="padding: 4px 12px; color: #666;">Epoch</td>
                <td style="padding: 4px 12px;">{n_epochs}</td></tr>
            <tr><td style="padding: 4px 12px; color: #666;">Total Time</td>
                <td style="padding: 4px 12px;">{total_time:.1f}s ({total_time/60:.1f} min)</td></tr>
            <tr><td style="padding: 4px 12px; color: #666;">Final Loss</td>
                <td style="padding: 4px 12px;">{final_loss:.4f} (best: {best_loss:.4f})</td></tr>
            <tr><td style="padding: 4px 12px; color: #666;">Final KL Loss</td>
                <td style="padding: 4px 12px;">{final_kl:.4f}</td></tr>
            <tr><td style="padding: 4px 12px; color: #666;">Final Clip Fraction</td>
                <td style="padding: 4px 12px;">{final_clip:.4f}</td></tr>
            <tr><td style="padding: 4px 12px; color: #666;">Last Updated</td>
                <td style="padding: 4px 12px;">{last.get("timestamp", "N/A")}</td></tr>
        </table>
    """

    # Config section
    if config:
        html += '<h3>Training Configuration</h3>'
        html += '<table style="border-collapse: collapse; width: 100%; font-size: 13px;">'
        for k, v in sorted(config.items()):
            html += f'<tr><td style="padding: 3px 8px; color: #666; border-bottom: 1px solid #eee;">{k}</td>'
            html += f'<td style="padding: 3px 8px; border-bottom: 1px solid #eee;"><code>{v}</code></td></tr>'
        html += '</table>'

    html += '</div>'
    return html


def build_sample_table(samples: List[Dict[str, Any]]) -> List[List]:
    """Build table rows from grpo_data.jsonl for sample browser."""
    rows = []
    for i, s in enumerate(samples):
        adv = s.get("advantage")
        adv_str = f"{adv:.4f}" if adv is not None else "N/A"
        rows.append([
            i,
            s.get("group_id", ""),
            f"{s.get('reward', 0.0):.4f}",
            adv_str,
            s.get("prompt", "")[:80] + ("..." if len(s.get("prompt", "")) > 80 else ""),
            s.get("response", "")[:80] + ("..." if len(s.get("response", "")) > 80 else ""),
        ])
    return rows


def find_train_log(search_dirs: List[Path]) -> Tuple[Optional[Path], Optional[Path], Optional[Dict]]:
    """Find the most recent train_log.jsonl and associated files.

    递归搜索（最深 3 层），按 mtime 选最新；同目录或上一级找 grpo_data.jsonl 与 config.json。

    Returns (train_log_path, grpo_data_path, config_dict).
    """
    train_log = None
    grpo_data = None
    config = None

    candidates: List[Path] = []
    for d in search_dirs:
        if not d.is_dir():
            continue
        # 直接命中
        c = d / "train_log.jsonl"
        if c.is_file():
            candidates.append(c)
        # 递归 glob（深度限制 3：root/A/train_log.jsonl 与 root/A/B/train_log.jsonl）
        try:
            candidates.extend(d.glob("*/train_log.jsonl"))
            candidates.extend(d.glob("*/*/train_log.jsonl"))
        except OSError:
            pass

    if candidates:
        # 取最新（按 mtime）
        candidates = sorted(set(candidates), key=lambda p: p.stat().st_mtime, reverse=True)
        train_log = candidates[0]
        # config.json：同目录优先
        for cfg_dir in (train_log.parent, train_log.parent.parent):
            cfg_path = cfg_dir / "config.json"
            if cfg_path.is_file():
                try:
                    config = json.loads(cfg_path.read_text(encoding="utf-8"))
                    break
                except (json.JSONDecodeError, OSError):
                    pass

    # grpo_data.jsonl：紧邻 train_log 优先，再退到祖先目录
    if train_log:
        for gd_dir in (train_log.parent, train_log.parent.parent, train_log.parent.parent.parent):
            gd = gd_dir / "grpo_data.jsonl"
            if gd.is_file():
                grpo_data = gd
                break

    # 兜底：search_dirs 下递归找
    if not grpo_data:
        for d in search_dirs:
            if not d.is_dir():
                continue
            for cand in [d / "grpo_data.jsonl", *d.glob("*/grpo_data.jsonl"), *d.glob("*/*/grpo_data.jsonl")]:
                if cand.is_file():
                    grpo_data = cand
                    break
            if grpo_data:
                break

    return train_log, grpo_data, config


def find_all_train_logs(search_dirs: List[Path]) -> List[Path]:
    """递归找出所有 train_log.jsonl，按路径排序（自然就是 iter_0000、iter_0001…）。"""
    found: List[Path] = []
    for d in search_dirs:
        if not d.is_dir():
            continue
        try:
            found.extend(d.glob("*/train_log.jsonl"))
            found.extend(d.glob("*/*/train_log.jsonl"))
            c = d / "train_log.jsonl"
            if c.is_file():
                found.append(c)
        except OSError:
            pass
    return sorted(set(found), key=lambda p: str(p))


def load_merged_train_logs(paths: List[Path]) -> List[Dict[str, Any]]:
    """把多个 iter 的 train_log.jsonl 拼成一个连续的训练历史。

    - 每条记录加 ``iter`` 字段（来自路径中的 iter_XXXX 或顺序号）
    - ``step`` 改写为 **全局累加 step**（保留原始 step 到 ``local_step``）
    - 对图表完全透明：仍然是 dict-of-list 的 List[Dict]，可直接喂给 build_*
    """
    import re

    merged: List[Dict[str, Any]] = []
    cum_offset = 0
    for idx, p in enumerate(paths):
        # 解析 iter 编号
        m = re.search(r"iter_(\d+)", str(p))
        iter_id = int(m.group(1)) if m else idx

        entries = _load_train_log(p)
        if not entries:
            continue

        max_local_step = 0
        for e in entries:
            local_step = e.get("step", 0)
            max_local_step = max(max_local_step, local_step)
            merged.append({
                **e,
                "local_step": local_step,
                "step": cum_offset + local_step,
                "iter": iter_id,
            })
        # 下一轮 step 在当前最大 step 之后继续累加
        cum_offset += max_local_step + 1
    return merged
