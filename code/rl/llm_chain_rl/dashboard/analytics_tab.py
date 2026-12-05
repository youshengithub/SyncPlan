"""Rollout Analytics tab for the dashboard.

Visualizes per-iteration rollout quality metrics computed from
grpo_data.jsonl + meta.jsonl, including:
- Reward distribution trends
- Success rate, completion rate, timeout ratio, empty chain rate
- LLM response quality (JSON parseable rate, empty response rate)
- GRPO group variance
- End reason distribution
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .data_loader import RunData


# ════════════════════════════════════════════════════════════════════════
# 移动平均工具
# ════════════════════════════════════════════════════════════════════════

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
        seg = [v for v in values[lo:hi] if v is not None]
        out.append(sum(seg) / len(seg) if seg else None)
    return out


def _adaptive_window(n: int, frac: float = 0.2, min_w: int = 3, max_w: int = 11) -> int:
    """自适应窗口大小：约为序列长度的 20%，clamp 到 [3, 11]，偏好奇数。"""
    w = max(min_w, min(max_w, int(round(n * frac))))
    if w % 2 == 0:
        w += 1
    return w


def _add_ma_overlay(
    ax,
    x,
    y,
    color: str,
    *,
    label_prefix: str = "MA",
    min_points: int = 4,
    linewidth: float = 1.8,
    alpha: float = 0.95,
) -> bool:
    """在已有序列上叠加虚线移动平均。返回是否成功画线。

    - 自动过滤 None 值
    - 自适应窗口大小
    - 数据点 < min_points 时跳过
    """
    pairs = [(xi, yi) for xi, yi in zip(x, y) if yi is not None]
    if len(pairs) < min_points:
        return False
    xs, ys = zip(*pairs)
    w = _adaptive_window(len(ys))
    if w < 2 or w >= len(ys):
        return False
    ma = _moving_average(list(ys), w)
    ax.plot(
        xs, ma,
        linestyle="--",
        linewidth=linewidth,
        color=color,
        label=f"{label_prefix} (w={w})",
        alpha=alpha,
        zorder=5,
    )
    return True


def _collect_analytics(run: RunData) -> List[Dict[str, Any]]:
    """Collect rollout_analytics across iterations, skipping those without data."""
    results = []
    for it in run.iterations:
        if it.rollout_analytics and it.rollout_analytics.get("reward"):
            results.append({
                "iteration": it.iteration,
                **it.rollout_analytics,
            })
    return results


def build_analytics_summary_html(run: RunData) -> str:
    """Build an HTML summary card for rollout analytics."""
    data = _collect_analytics(run)
    if not data:
        return """
        <div style="font-family: sans-serif; padding: 12px; color: #666;">
            <p>暂无 Rollout 分析数据。需要 grpo_data.jsonl + meta.jsonl 文件。</p>
        </div>
        """

    latest = data[-1]
    r = latest.get("reward", {})
    c = latest.get("components", {})
    rsp = latest.get("response", {})
    g = latest.get("group", {})

    # Trend arrows
    def trend(metric_path, higher_is_better=True):
        if len(data) < 2:
            return ""
        keys = metric_path.split(".")
        def extract(d):
            v = d
            for k in keys:
                v = v.get(k, {}) if isinstance(v, dict) else 0
            return v or 0
        prev_val = extract(data[-2])
        curr_val = extract(data[-1])
        diff = curr_val - prev_val
        if abs(diff) < 0.001:
            return '<span style="color:#999;">→</span>'
        if (diff > 0) == higher_is_better:
            return f'<span style="color:#4caf50;">↑{abs(diff):.2f}</span>'
        return f'<span style="color:#f44336;">↓{abs(diff):.2f}</span>'

    # 判断是否为 overcooked 环境（有 avg_score 字段）
    is_overcooked = "avg_score" in c

    # 通用卡片
    cards_html = f"""
            <div style="background:#fafafa; border:1px solid #e0e0e0; border-radius:8px; padding:12px 20px; text-align:center; min-width:120px;">
                <div style="font-size:24px; font-weight:bold; color:#2196f3;">{r.get('mean', 0):.4f}</div>
                <div style="font-size:11px; color:#666;">Reward 均值 {trend('reward.mean')}</div>
            </div>
            <div style="background:#fafafa; border:1px solid #e0e0e0; border-radius:8px; padding:12px 20px; text-align:center; min-width:120px;">
                <div style="font-size:24px; font-weight:bold; color:#4caf50;">{c.get('success_rate', 0):.1f}%</div>
                <div style="font-size:11px; color:#666;">成功率 {trend('components.success_rate')}</div>
            </div>"""

    if is_overcooked:
        # overcooked 特有卡片
        rc = c.get("reward_components", {})
        cards_html += f"""
            <div style="background:#fafafa; border:1px solid #e0e0e0; border-radius:8px; padding:12px 20px; text-align:center; min-width:120px;">
                <div style="font-size:24px; font-weight:bold; color:#ff9800;">{c.get('avg_score', 0):.1f}</div>
                <div style="font-size:11px; color:#666;">平均得分 {trend('components.avg_score')}</div>
            </div>
            <div style="background:#fafafa; border:1px solid #e0e0e0; border-radius:8px; padding:12px 20px; text-align:center; min-width:120px;">
                <div style="font-size:24px; font-weight:bold; color:#795548;">{c.get('avg_completion_steps', 0):.1f}</div>
                <div style="font-size:11px; color:#666;">平均完成步数 {trend('components.avg_completion_steps', False)}</div>
            </div>
            <div style="background:#fafafa; border:1px solid #e0e0e0; border-radius:8px; padding:12px 20px; text-align:center; min-width:120px;">
                <div style="font-size:24px; font-weight:bold; color:#e53935;">{g.get('groups_with_zero_variance_pct', 0):.1f}%</div>
                <div style="font-size:11px; color:#666;">零方差组 {trend('group.groups_with_zero_variance_pct', False)}</div>
            </div>
            <div style="background:#fafafa; border:1px solid #e0e0e0; border-radius:8px; padding:12px 20px; text-align:center; min-width:120px;">
                <div style="font-size:24px; font-weight:bold; color:#00838f;">{r.get('count', 0)}</div>
                <div style="font-size:11px; color:#666;">数据量 (iter {latest['iteration']})</div>
            </div>"""
        # reward 分量小表格
        comp_rows = ""
        comp_label_map = {
            "r_task": ("任务完成", "#4caf50"),
            "r_efficiency": ("效率", "#2196f3"),
            "r_progress": ("进度", "#ff9800"),
            "r_replan": ("重规划", "#f44336"),
            "r_schema": ("Schema", "#9c27b0"),
        }
        for k, (label, color) in comp_label_map.items():
            val = rc.get(k, 0)
            comp_rows += f'<tr><td style="padding:2px 8px;color:#555;">{label}</td><td style="padding:2px 8px;font-weight:bold;color:{color};">{val:.4f}</td></tr>'
        extra_section = f"""
        <div style="margin-top:12px;">
            <div style="font-size:12px; font-weight:bold; color:#555; margin-bottom:4px;">Reward 分量均值（最新轮）</div>
            <table style="font-size:12px; border-collapse:collapse;">{comp_rows}</table>
        </div>"""
    else:
        # hok 原有卡片
        cards_html += f"""
            <div style="background:#fafafa; border:1px solid #e0e0e0; border-radius:8px; padding:12px 20px; text-align:center; min-width:120px;">
                <div style="font-size:24px; font-weight:bold; color:#ff9800;">{c.get('empty_chain_rate', 0):.1f}%</div>
                <div style="font-size:11px; color:#666;">空Chain率 {trend('components.empty_chain_rate', False)}</div>
            </div>
            <div style="background:#fafafa; border:1px solid #e0e0e0; border-radius:8px; padding:12px 20px; text-align:center; min-width:120px;">
                <div style="font-size:24px; font-weight:bold; color:#9c27b0;">{rsp.get('json_parseable_rate', 0):.1f}%</div>
                <div style="font-size:11px; color:#666;">JSON可解析 {trend('response.json_parseable_rate')}</div>
            </div>
            <div style="background:#fafafa; border:1px solid #e0e0e0; border-radius:8px; padding:12px 20px; text-align:center; min-width:120px;">
                <div style="font-size:24px; font-weight:bold; color:#e53935;">{g.get('groups_with_zero_variance_pct', 0):.1f}%</div>
                <div style="font-size:11px; color:#666;">零方差组 {trend('group.groups_with_zero_variance_pct', False)}</div>
            </div>
            <div style="background:#fafafa; border:1px solid #e0e0e0; border-radius:8px; padding:12px 20px; text-align:center; min-width:120px;">
                <div style="font-size:24px; font-weight:bold; color:#00838f;">{r.get('count', 0)}</div>
                <div style="font-size:11px; color:#666;">数据量 (iter {latest['iteration']})</div>
            </div>"""
        extra_section = ""

    html = f"""
    <div style="font-family: sans-serif; padding: 12px;">
        <div style="display: flex; flex-wrap: wrap; gap: 12px; margin-bottom: 16px;">
            {cards_html}
        </div>
        {extra_section}
        <div style="font-size:12px; color:#888; margin-top:8px;">
            共 {len(data)} 轮有分析数据 | 最新: iter_{latest['iteration']}
        </div>
    </div>
    """
    return html


def build_reward_trend_chart(run: RunData) -> Optional[plt.Figure]:
    """Build reward distribution trend across iterations (mean, median, std)."""
    data = _collect_analytics(run)
    if not data:
        return None

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    iters = [d["iteration"] for d in data]
    means = [d["reward"].get("mean", 0) for d in data]
    medians = [d["reward"].get("median", 0) for d in data]
    stds = [d["reward"].get("std", 0) for d in data]
    pct_pos = [d["reward"].get("pct_positive", 0) for d in data]
    pct_neg = [d["reward"].get("pct_negative", 0) for d in data]
    pct_zero = [d["reward"].get("pct_zero", 0) for d in data]

    # Chart 1: Mean & Median
    ax = axes[0]
    ax.plot(iters, means, marker="o", linewidth=2, color="#2196f3", label="Mean", markersize=5)
    ax.plot(iters, medians, marker="s", linewidth=2, color="#ff9800", label="Median", markersize=5)
    ax.fill_between(iters,
                     [m - s for m, s in zip(means, stds)],
                     [m + s for m, s in zip(means, stds)],
                     alpha=0.15, color="#2196f3")
    _add_ma_overlay(ax, iters, means, "#0d47a1", label_prefix="Mean MA")
    _add_ma_overlay(ax, iters, medians, "#e65100", label_prefix="Median MA")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Reward")
    ax.set_title("Reward Mean/Median ± Std")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # Chart 2: Reward distribution ratio
    ax = axes[1]
    width = 0.8
    ax.bar(iters, pct_pos, width, label="Positive %", color="#4caf50", alpha=0.8)
    ax.bar(iters, pct_zero, width, bottom=pct_pos, label="Zero %", color="#9e9e9e", alpha=0.8)
    ax.bar(iters, pct_neg, width,
           bottom=[p + z for p, z in zip(pct_pos, pct_zero)],
           label="Negative %", color="#f44336", alpha=0.8)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("%")
    ax.set_title("Reward Distribution Ratio")
    ax.set_ylim(0, 100)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, axis="y")

    # Chart 3: Std trend
    ax = axes[2]
    ax.plot(iters, stds, marker="D", linewidth=2, color="#9c27b0", markersize=5, label="Std")
    if _add_ma_overlay(ax, iters, stds, "#4a148c", label_prefix="Std MA"):
        ax.legend(fontsize=8)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Std")
    ax.set_title("Reward Std (diversity)")
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    return fig


def build_component_trend_chart(run: RunData) -> Optional[plt.Figure]:
    """Build component metrics trend: success rate, completion, timeout, empty chain, chain length."""
    data = _collect_analytics(run)
    if not data or not any(d.get("components") for d in data):
        return None

    iters = [d["iteration"] for d in data]

    # 判断是否为 overcooked 环境
    is_overcooked = any("avg_score" in d.get("components", {}) for d in data)

    if is_overcooked:
        # overcooked：显示成功率、平均得分、平均步数、reward 分量趋势
        fig, axes = plt.subplots(2, 3, figsize=(15, 8))
        axes = axes.flatten()

        # Chart 1: 成功率
        ax = axes[0]
        vals = [d.get("components", {}).get("success_rate", 0) for d in data]
        ax.plot(iters, vals, marker="o", linewidth=2, color="#4caf50", markersize=5)
        ax.fill_between(iters, vals, alpha=0.12, color="#4caf50")
        _add_ma_overlay(ax, iters, vals, "#1b5e20", label_prefix="MA")
        ax.set_xlabel("Iteration")
        ax.set_ylabel("%")
        ax.set_title("Success Rate (%)")
        ax.set_ylim(0, 105)
        ax.grid(True, alpha=0.3)
        for x, v in zip(iters, vals):
            ax.annotate(f"{v:.1f}%", (x, v), textcoords="offset points", xytext=(0, 8),
                        ha="center", fontsize=7, color="#4caf50")

        # Chart 2: 平均得分
        ax = axes[1]
        vals = [d.get("components", {}).get("avg_score", 0) for d in data]
        ax.plot(iters, vals, marker="s", linewidth=2, color="#ff9800", markersize=5)
        ax.fill_between(iters, vals, alpha=0.12, color="#ff9800")
        _add_ma_overlay(ax, iters, vals, "#e65100", label_prefix="MA")
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Score")
        ax.set_title("Avg Score")
        ax.grid(True, alpha=0.3)
        for x, v in zip(iters, vals):
            ax.annotate(f"{v:.1f}", (x, v), textcoords="offset points", xytext=(0, 8),
                        ha="center", fontsize=7, color="#ff9800")

        # Chart 3: 平均完成步数
        ax = axes[2]
        vals = [d.get("components", {}).get("avg_completion_steps", 0) for d in data]
        ax.plot(iters, vals, marker="D", linewidth=2, color="#795548", markersize=5)
        ax.fill_between(iters, vals, alpha=0.12, color="#795548")
        _add_ma_overlay(ax, iters, vals, "#4e342e", label_prefix="MA")
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Steps")
        ax.set_title("Avg Completion Steps")
        ax.grid(True, alpha=0.3)

        # Chart 4-6: reward 分量趋势
        comp_metrics = [
            ("r_task", "r_task (任务完成)", "#4caf50"),
            ("r_efficiency", "r_efficiency (效率)", "#2196f3"),
            ("r_progress", "r_progress (进度)", "#ff9800"),
        ]
        for idx, (key, title, color) in enumerate(comp_metrics):
            ax = axes[3 + idx]
            vals = [d.get("components", {}).get("reward_components", {}).get(key, 0) for d in data]
            ax.plot(iters, vals, marker="o", linewidth=2, color=color, markersize=5)
            ax.fill_between(iters, vals, alpha=0.12, color=color)
            ax.set_xlabel("Iteration")
            ax.set_ylabel("Avg Value")
            ax.set_title(title)
            ax.grid(True, alpha=0.3)
            for x, v in zip(iters, vals):
                ax.annotate(f"{v:.3f}", (x, v), textcoords="offset points", xytext=(0, 8),
                            ha="center", fontsize=7, color=color)

        fig.tight_layout()
        return fig

    # hok 原有逻辑
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes = axes.flatten()

    metrics = [
        ("success_rate", "Success Rate (%)", "#4caf50", "%", "#1b5e20"),
        ("avg_completion_rate", "Avg Completion Rate", "#2196f3", "", "#0d47a1"),
        ("avg_timeout_ratio", "Avg Timeout Ratio", "#f44336", "", "#b71c1c"),
        ("empty_chain_rate", "Empty Chain Rate (%)", "#ff9800", "%", "#e65100"),
        ("avg_chain_len", "Avg Chain Length", "#9c27b0", "", "#4a148c"),
    ]

    for idx, (key, title, color, suffix, ma_color) in enumerate(metrics):
        ax = axes[idx]
        vals = [d.get("components", {}).get(key, 0) for d in data]
        ax.plot(iters, vals, marker="o", linewidth=2, color=color, markersize=5, label=key)
        ax.fill_between(iters, vals, alpha=0.12, color=color)
        if _add_ma_overlay(ax, iters, vals, ma_color, label_prefix="MA"):
            ax.legend(fontsize=7, loc="best")
        ax.set_xlabel("Iteration")
        ax.set_ylabel(title)
        ax.set_title(title)
        ax.grid(True, alpha=0.3)

        # Annotate values
        for i, (x, v) in enumerate(zip(iters, vals)):
            fmt = f"{v:.1f}{suffix}" if suffix == "%" else f"{v:.3f}"
            ax.annotate(fmt, (x, v), textcoords="offset points", xytext=(0, 8),
                        ha="center", fontsize=7, color=color)

    # Chart 6: end_reason stacked bar (latest iteration)
    ax = axes[5]
    latest_reasons = data[-1].get("components", {}).get("end_reasons", {})
    if latest_reasons:
        reasons = sorted(latest_reasons.keys())
        counts = [latest_reasons[r] for r in reasons]
        total = sum(counts)
        pcts = [c / total * 100 for c in counts]

        colors = plt.cm.Set3(np.linspace(0, 1, len(reasons)))
        bars = ax.barh(reasons, pcts, color=colors)
        ax.set_xlabel("%")
        ax.set_title(f"End Reasons (iter {data[-1]['iteration']})")
        ax.set_xlim(0, 100)

        for bar, cnt, pct in zip(bars, counts, pcts):
            ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height() / 2,
                    f"{cnt} ({pct:.0f}%)", va="center", fontsize=8, color="#555")
    else:
        ax.text(0.5, 0.5, "No end reason data", ha="center", va="center",
                transform=ax.transAxes, color="#999")
        ax.set_title("End Reasons")

    fig.tight_layout()
    return fig


def build_response_quality_chart(run: RunData) -> Optional[plt.Figure]:
    """Build response quality trend: empty rate, JSON parseable rate, avg length."""
    data = _collect_analytics(run)
    if not data or not any(d.get("response") for d in data):
        return None

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    iters = [d["iteration"] for d in data]

    # Chart 1: Empty response rate
    ax = axes[0]
    vals = [d.get("response", {}).get("empty_response_rate", 0) for d in data]
    ax.plot(iters, vals, marker="o", linewidth=2, color="#f44336", markersize=5, label="Empty %")
    ax.fill_between(iters, vals, alpha=0.12, color="#f44336")
    if _add_ma_overlay(ax, iters, vals, "#b71c1c", label_prefix="MA"):
        ax.legend(fontsize=7, loc="best")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("%")
    ax.set_title("Empty Response Rate (%)")
    ax.set_ylim(0, max(max(vals) * 1.2, 10))
    ax.grid(True, alpha=0.3)

    # Chart 2: JSON parseable rate
    ax = axes[1]
    vals = [d.get("response", {}).get("json_parseable_rate", 0) for d in data]
    ax.plot(iters, vals, marker="o", linewidth=2, color="#4caf50", markersize=5, label="JSON %")
    ax.fill_between(iters, vals, alpha=0.12, color="#4caf50")
    if _add_ma_overlay(ax, iters, vals, "#1b5e20", label_prefix="MA"):
        ax.legend(fontsize=7, loc="best")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("%")
    ax.set_title("JSON Parseable Rate (%)")
    ax.set_ylim(0, 105)
    ax.grid(True, alpha=0.3)

    # Chart 3: Avg response length
    ax = axes[2]
    vals = [d.get("response", {}).get("avg_response_len", 0) for d in data]
    ax.plot(iters, vals, marker="s", linewidth=2, color="#9c27b0", markersize=5, label="Avg Len")
    if _add_ma_overlay(ax, iters, vals, "#4a148c", label_prefix="MA"):
        ax.legend(fontsize=7, loc="best")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Characters")
    ax.set_title("Avg Response Length")
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    return fig


def build_group_variance_chart(run: RunData) -> Optional[plt.Figure]:
    """Build GRPO group variance trend."""
    data = _collect_analytics(run)
    if not data or not any(d.get("group") for d in data):
        return None

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    iters = [d["iteration"] for d in data]

    # Chart 1: Avg intra-group std
    ax = axes[0]
    vals = [d.get("group", {}).get("avg_intra_group_std", 0) for d in data]
    ax.plot(iters, vals, marker="o", linewidth=2, color="#2196f3", markersize=5, label="Intra Std")
    ax.fill_between(iters, vals, alpha=0.12, color="#2196f3")
    if _add_ma_overlay(ax, iters, vals, "#0d47a1", label_prefix="MA"):
        ax.legend(fontsize=7, loc="best")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Std")
    ax.set_title("Avg Intra-Group Std")
    ax.grid(True, alpha=0.3)

    # Chart 2: Zero variance groups %
    ax = axes[1]
    vals = [d.get("group", {}).get("groups_with_zero_variance_pct", 0) for d in data]
    ax.plot(iters, vals, marker="o", linewidth=2, color="#f44336", markersize=5, label="Zero Var %")
    ax.fill_between(iters, vals, alpha=0.12, color="#f44336")
    if _add_ma_overlay(ax, iters, vals, "#b71c1c", label_prefix="MA"):
        ax.legend(fontsize=7, loc="best")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("%")
    ax.set_title("Zero Variance Groups (%)")
    ax.set_ylim(0, max(max(vals) * 1.2, 10) if vals else 10)
    ax.grid(True, alpha=0.3)

    # Chart 3: N groups & avg group size
    ax = axes[2]
    n_groups = [d.get("group", {}).get("n_groups", 0) for d in data]
    avg_size = [d.get("group", {}).get("avg_group_size", 0) for d in data]
    ax2 = ax.twinx()
    l1 = ax.plot(iters, n_groups, marker="o", linewidth=2, color="#4caf50", label="N Groups", markersize=5)
    l2 = ax2.plot(iters, avg_size, marker="s", linewidth=2, color="#ff9800", label="Avg Size", markersize=5)
    _add_ma_overlay(ax, iters, n_groups, "#1b5e20", label_prefix="N MA")
    _add_ma_overlay(ax2, iters, avg_size, "#e65100", label_prefix="Size MA")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("N Groups", color="#4caf50")
    ax2.set_ylabel("Avg Group Size", color="#ff9800")
    ax.set_title("Group Count & Size")
    # 合并所有图例（含 MA）
    h1, lab1 = ax.get_legend_handles_labels()
    h2, lab2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, lab1 + lab2, fontsize=7, loc="best")
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    return fig


def build_success_by_chain_count_chart(run: RunData) -> Optional[plt.Figure]:
    """按 chain 数量（=参与英雄数）的成功率分析。

    左图：最新一轮各 chain 数量的成功率柱状图 + 样本数标注
    右图：跨 iteration 的趋势（每个 chain count 一条线）
    """
    data = _collect_analytics(run)
    if not data:
        return None

    # 收集所有 chain count
    all_counts = set()
    for d in data:
        all_counts.update(d.get("by_chain_count", {}).keys())
    if not all_counts:
        return None
    all_counts = sorted(all_counts)

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))

    # ── 左图：最新一轮 ──
    ax = axes[0]
    latest = data[-1]
    bcc = latest.get("by_chain_count", {})
    counts_with_data = [c for c in all_counts if c in bcc and bcc[c]["total"] > 0]

    if counts_with_data:
        rates = [bcc[c]["rate"] for c in counts_with_data]
        totals = [bcc[c]["total"] for c in counts_with_data]

        # 颜色按成功率渐变
        colors = ["#4caf50" if r >= 70 else "#ff9800" if r >= 40 else "#f44336" for r in rates]
        bars = ax.bar([str(c) for c in counts_with_data], rates, color=colors, alpha=0.85)
        ax.set_xlabel("人数 (chain 数量)")
        ax.set_ylabel("Success Rate (%)")
        ax.set_title(f"最新一轮 (iter {latest['iteration']}) 按人数成功率")
        ax.set_ylim(0, 105)
        ax.grid(True, alpha=0.3, axis="y")

        for bar, total, rate in zip(bars, totals, rates):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                    f"{rate:.0f}%\nn={total}", ha="center", va="bottom",
                    fontsize=8, color="#555")
    else:
        ax.text(0.5, 0.5, "No data", ha="center", va="center",
                transform=ax.transAxes, color="#999")

    # ── 右图：跨 iteration 趋势 ──
    ax = axes[1]
    iters = [d["iteration"] for d in data]
    cmap = plt.cm.viridis(np.linspace(0, 0.9, len(all_counts)))

    for c, color in zip(all_counts, cmap):
        rates = []
        for d in data:
            bcc = d.get("by_chain_count", {})
            if c in bcc and bcc[c]["total"] >= 3:  # 至少 3 个样本才画点
                rates.append(bcc[c]["rate"])
            else:
                rates.append(None)
        # 过滤 None 用于绘图
        valid = [(it, r) for it, r in zip(iters, rates) if r is not None]
        if len(valid) >= 1:
            xs, ys = zip(*valid)
            ax.plot(xs, ys, marker="o", linewidth=1.6, color=color,
                    label=f"{c} 人", markersize=4, alpha=0.85)

    ax.set_xlabel("Iteration")
    ax.set_ylabel("Success Rate (%)")
    ax.set_title("各人数成功率随 Iteration 变化")
    ax.set_ylim(0, 105)
    ax.legend(fontsize=8, loc="lower right", ncol=2)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    return fig


def build_success_by_time_chart(run: RunData) -> Optional[plt.Figure]:
    """按游戏时间（event_start_frame → 分钟）的成功率分析。

    左图：最新一轮各时间段的成功率柱状图
    右图：跨 iteration 的趋势（每个时间段一条线）
    """
    data = _collect_analytics(run)
    if not data:
        return None

    # 取分箱大小（取第一个有数据的）
    bin_min = 2
    for d in data:
        btb = d.get("by_time_bin", {})
        if isinstance(btb, dict) and btb.get("bin_minutes"):
            bin_min = btb["bin_minutes"]
            break

    # 收集所有时间段
    all_bins = set()
    for d in data:
        btb = d.get("by_time_bin", {}).get("data", {}) if isinstance(d.get("by_time_bin"), dict) else {}
        all_bins.update(btb.keys())
    if not all_bins:
        return None
    all_bins = sorted(all_bins)

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))

    # ── 左图：最新一轮 ──
    ax = axes[0]
    latest = data[-1]
    btb = latest.get("by_time_bin", {}).get("data", {})
    bins_with_data = [b for b in all_bins if b in btb and btb[b]["total"] > 0]

    if bins_with_data:
        rates = [btb[b]["rate"] for b in bins_with_data]
        totals = [btb[b]["total"] for b in bins_with_data]
        labels = [f"{b}-{b + bin_min}" for b in bins_with_data]

        colors = ["#4caf50" if r >= 70 else "#ff9800" if r >= 40 else "#f44336" for r in rates]
        bars = ax.bar(labels, rates, color=colors, alpha=0.85)
        ax.set_xlabel(f"游戏时间 (分钟，bin={bin_min}min)")
        ax.set_ylabel("Success Rate (%)")
        ax.set_title(f"最新一轮 (iter {latest['iteration']}) 按游戏时间成功率")
        ax.set_ylim(0, 105)
        ax.grid(True, alpha=0.3, axis="y")
        if len(labels) > 6:
            ax.tick_params(axis="x", rotation=30)

        for bar, total, rate in zip(bars, totals, rates):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                    f"{rate:.0f}%\nn={total}", ha="center", va="bottom",
                    fontsize=8, color="#555")
    else:
        ax.text(0.5, 0.5, "No data", ha="center", va="center",
                transform=ax.transAxes, color="#999")

    # ── 右图：跨 iteration 趋势 ──
    ax = axes[1]
    iters = [d["iteration"] for d in data]
    cmap = plt.cm.plasma(np.linspace(0, 0.9, len(all_bins)))

    for b, color in zip(all_bins, cmap):
        rates = []
        for d in data:
            btb_d = d.get("by_time_bin", {}).get("data", {})
            if b in btb_d and btb_d[b]["total"] >= 3:
                rates.append(btb_d[b]["rate"])
            else:
                rates.append(None)
        valid = [(it, r) for it, r in zip(iters, rates) if r is not None]
        if len(valid) >= 1:
            xs, ys = zip(*valid)
            ax.plot(xs, ys, marker="o", linewidth=1.6, color=color,
                    label=f"{b}-{b + bin_min}min", markersize=4, alpha=0.85)

    ax.set_xlabel("Iteration")
    ax.set_ylabel("Success Rate (%)")
    ax.set_title("各时间段成功率随 Iteration 变化")
    ax.set_ylim(0, 105)
    ax.legend(fontsize=8, loc="lower right", ncol=2)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    return fig


def build_success_by_avg_chain_len_chart(run: RunData) -> Optional[plt.Figure]:
    """人均链长 (chain_len / n_heroes) vs 成功率分析。

    左图：最新一轮人均链长分箱的成功率柱状图 + Pearson 相关系数标注
    右图：跨 iteration 的趋势（按分箱 + 相关系数曲线）
    """
    data = _collect_analytics(run)
    if not data:
        return None

    # 收集所有人均链长分箱
    all_bins = set()
    bin_size = 1.0
    for d in data:
        bcl = d.get("by_avg_chain_len", {})
        if isinstance(bcl, dict):
            bin_size = bcl.get("bin_size", 1.0)
            all_bins.update(bcl.get("data", {}).keys())
    if not all_bins:
        return None
    all_bins = sorted(all_bins)

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))

    # ── 左图：最新一轮 ──
    ax = axes[0]
    latest = data[-1]
    bcl = latest.get("by_avg_chain_len", {})
    bcl_data = bcl.get("data", {}) if isinstance(bcl, dict) else {}
    pearson = bcl.get("pearson_corr", 0.0) if isinstance(bcl, dict) else 0.0
    n_samples = bcl.get("n_samples", 0) if isinstance(bcl, dict) else 0
    mean_avg = bcl.get("mean", 0.0) if isinstance(bcl, dict) else 0.0

    bins_with_data = [b for b in all_bins if b in bcl_data and bcl_data[b]["total"] > 0]
    if bins_with_data:
        rates = [bcl_data[b]["rate"] for b in bins_with_data]
        totals = [bcl_data[b]["total"] for b in bins_with_data]
        labels = [f"{b:g}-{b + bin_size:g}" for b in bins_with_data]

        colors = ["#4caf50" if r >= 70 else "#ff9800" if r >= 40 else "#f44336" for r in rates]
        bars = ax.bar(labels, rates, color=colors, alpha=0.85)

        # 相关系数 + 平均值 标注
        corr_color = "#4caf50" if abs(pearson) < 0.1 else ("#ff9800" if abs(pearson) < 0.3 else "#f44336")
        info_text = f"Pearson r = {pearson:+.3f}\nn = {n_samples}, mean = {mean_avg:.2f}"
        ax.text(0.02, 0.98, info_text, transform=ax.transAxes, fontsize=10,
                verticalalignment="top", color=corr_color, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.4", facecolor="#fafafa",
                          edgecolor=corr_color, alpha=0.85))

        ax.set_xlabel(f"Avg Chain Length per Hero (bin={bin_size:.1f})")
        ax.set_ylabel("Success Rate (%)")
        ax.set_title(f"最新一轮 (iter {latest['iteration']}) 人均链长 vs 成功率")
        ax.set_ylim(0, 105)
        ax.grid(True, alpha=0.3, axis="y")
        if len(labels) > 8:
            ax.tick_params(axis="x", rotation=30)

        for bar, total, rate in zip(bars, totals, rates):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                    f"{rate:.0f}%\nn={total}", ha="center", va="bottom",
                    fontsize=8, color="#555")
    else:
        ax.text(0.5, 0.5, "No data", ha="center", va="center",
                transform=ax.transAxes, color="#999")

    # ── 右图：跨 iteration 趋势 + 相关系数曲线 ──
    ax = axes[1]
    iters = [d["iteration"] for d in data]

    cmap = plt.cm.coolwarm(np.linspace(0, 1, max(len(all_bins), 2)))
    for b, color in zip(all_bins, cmap):
        rates = []
        for d in data:
            bcl_d = d.get("by_avg_chain_len", {}).get("data", {})
            if b in bcl_d and bcl_d[b]["total"] >= 3:
                rates.append(bcl_d[b]["rate"])
            else:
                rates.append(None)
        valid = [(it, r) for it, r in zip(iters, rates) if r is not None]
        if valid:
            xs, ys = zip(*valid)
            ax.plot(xs, ys, marker="o", linewidth=1.4, color=color,
                    label=f"{b:g}-{b + bin_size:g}", markersize=4, alpha=0.8)

    ax.set_xlabel("Iteration")
    ax.set_ylabel("Success Rate (%)")
    ax.set_title("各人均链长分箱成功率 + Pearson r")
    ax.set_ylim(0, 105)
    ax.legend(fontsize=7, loc="lower right", ncol=2, title="avg_len")
    ax.grid(True, alpha=0.3)

    # 右轴：相关系数随 iter 变化
    ax2 = ax.twinx()
    corrs = [d.get("by_avg_chain_len", {}).get("pearson_corr", 0.0) for d in data]
    ax2.plot(iters, corrs, marker="D", linewidth=2.2, color="#000000",
             markersize=6, label="Pearson r", markerfacecolor="#ffeb3b")
    _add_ma_overlay(ax2, iters, corrs, "#666666", label_prefix="r MA")
    ax2.axhline(0, color="#666", linewidth=0.8, linestyle="--", alpha=0.5)
    ax2.set_ylabel("Pearson r (avg_len, success)", color="#000000")
    ax2.set_ylim(-1.0, 1.0)
    ax2.tick_params(axis="y", labelcolor="#000000")

    fig.tight_layout()
    return fig


def build_end_reason_trend_chart(run: RunData) -> Optional[plt.Figure]:
    """Build end reason distribution trend across iterations (stacked area)."""
    data = _collect_analytics(run)
    if not data:
        return None

    # Collect all end reasons across iterations
    all_reasons = set()
    for d in data:
        reasons = d.get("components", {}).get("end_reasons", {})
        all_reasons.update(reasons.keys())
    all_reasons = sorted(all_reasons)

    if not all_reasons:
        return None

    iters = [d["iteration"] for d in data]

    # Build per-reason percentage arrays
    reason_pcts = {}
    for reason in all_reasons:
        pcts = []
        for d in data:
            reasons = d.get("components", {}).get("end_reasons", {})
            total = sum(reasons.values()) if reasons else 1
            pcts.append(reasons.get(reason, 0) / total * 100)
        reason_pcts[reason] = pcts

    fig, ax = plt.subplots(1, 1, figsize=(12, 5))

    colors = plt.cm.Set2(np.linspace(0, 1, len(all_reasons)))
    bottom = np.zeros(len(iters))

    for reason, color in zip(all_reasons, colors):
        vals = reason_pcts[reason]
        ax.bar(iters, vals, bottom=bottom, label=reason, color=color, alpha=0.85, width=0.8)
        bottom += np.array(vals)

    ax.set_xlabel("Iteration")
    ax.set_ylabel("%")
    ax.set_title("End Reason Distribution Across Iterations")
    ax.set_ylim(0, 100)
    ax.legend(fontsize=8, bbox_to_anchor=(1.02, 1), loc="upper left")
    ax.grid(True, alpha=0.3, axis="y")

    fig.tight_layout()
    return fig
