"""Gradio-based visualization dashboard for GRPO RL training runs."""
from __future__ import annotations

import datetime
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .data_loader import (
    RunData, load_run, load_run_list, NodeHealthSnapshot, NodeHealthRecord,
    build_rollout_index, load_rollout_detail_fast, find_event_videos,
)
from .train_tab import (
    build_loss_curves,
    build_metrics_curves,
    build_reward_advantage_chart,
    build_entropy_chart,
    build_training_summary_html,
    build_sample_table,
    find_train_log,
    find_all_train_logs,
    load_merged_train_logs,
    _load_train_log,
    _load_grpo_data,
)
from .analytics_tab import (
    build_analytics_summary_html,
    build_reward_trend_chart,
    build_component_trend_chart,
    build_response_quality_chart,
    build_group_variance_chart,
    build_end_reason_trend_chart,
    build_success_by_chain_count_chart,
    build_success_by_time_chart,
    build_success_by_avg_chain_len_chart,
)


def _fmt_time(ts: float) -> str:
    if ts == 0:
        return "N/A"
    return datetime.datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S")


def _fmt_duration(s: float) -> str:
    if s <= 0:
        return "N/A"
    if s < 60:
        return f"{s:.1f}s"
    m = int(s // 60)
    sec = s % 60
    return f"{m}m {sec:.0f}s"


def _stage_color(stage: str) -> str:
    return {
        "DONE": "#4caf50",
        "FAILED": "#f44336",
        "TRAIN": "#ff9800",
        "ROLLOUT": "#2196f3",
        "REWARD": "#9c27b0",
        "HOTSWAP": "#00bcd4",
        "INIT": "#607d8b",
    }.get(stage, "#9e9e9e")


# ─── Tab 1: Overview ─────────────────────────────────────────────────────────

def build_overview(run: RunData) -> str:
    """Build HTML overview of the run."""
    n_done = sum(1 for it in run.iterations if it.stage == "DONE")
    n_total = len(run.iterations)
    n_failed = sum(1 for it in run.iterations if it.stage == "FAILED")

    first_start = min((it.started_at for it in run.iterations if it.started_at), default=0)
    last_update = max((it.updated_at for it in run.iterations if it.updated_at), default=0)
    total_duration = last_update - first_start if first_start and last_update else 0

    pct = (n_done / n_total * 100) if n_total > 0 else 0

    html = f"""
    <div style="font-family: sans-serif; padding: 16px;">
        <h2 style="margin-bottom: 8px;">Run: <code>{run.run_id}</code></h2>
        <table style="border-collapse: collapse; margin-bottom: 16px;">
            <tr><td style="padding: 4px 12px; color: #666;">Actor Checkpoint</td>
                <td style="padding: 4px 12px;"><code>{run.actor_checkpoint}</code></td></tr>
            <tr><td style="padding: 4px 12px; color: #666;">GPU Plan</td>
                <td style="padding: 4px 12px;"><code>{run.gpu_plan}</code></td></tr>
            <tr><td style="padding: 4px 12px; color: #666;">Start Time</td>
                <td style="padding: 4px 12px;">{_fmt_time(first_start)}</td></tr>
            <tr><td style="padding: 4px 12px; color: #666;">End Time</td>
                <td style="padding: 4px 12px;">{_fmt_time(last_update)}</td></tr>
            <tr><td style="padding: 4px 12px; color: #666;">Total Duration</td>
                <td style="padding: 4px 12px;">{_fmt_duration(total_duration)}</td></tr>
            <tr><td style="padding: 4px 12px; color: #666;">Progress</td>
                <td style="padding: 4px 12px;"><b>{n_done}/{n_total}</b> iterations done
                    {f', <span style="color:red">{n_failed} failed</span>' if n_failed else ''}</td></tr>
        </table>

        <div style="background: #e0e0e0; border-radius: 8px; height: 24px; width: 100%; margin-bottom: 16px;">
            <div style="background: #4caf50; border-radius: 8px; height: 24px; width: {pct}%;
                        display: flex; align-items: center; justify-content: center; color: white; font-size: 12px;">
                {pct:.0f}%
            </div>
        </div>

        <h3>Iterations</h3>
        <div style="display: flex; flex-wrap: wrap; gap: 8px;">
    """

    for it in run.iterations:
        color = _stage_color(it.stage)
        html += f"""
            <div style="background: {color}; color: white; border-radius: 6px; padding: 8px 12px;
                        min-width: 80px; text-align: center; font-size: 13px;">
                <div style="font-weight: bold;">iter {it.iteration}</div>
                <div style="font-size: 11px;">{it.stage}</div>
                <div style="font-size: 10px; opacity: 0.8;">{_fmt_duration(it.duration_s)}</div>
            </div>
        """

    html += "</div></div>"
    return html


# ─── Tab 2: Training Curves ──────────────────────────────────────────────────

_KEY_METRICS = [
    "actor/pg_loss",
    "actor/entropy_loss",
    "actor/grad_norm",
    "critic/kl",
    "critic/score/mean",
    "response_length/mean",
    "perf/throughput",
    "perf/time_per_step",
]


def _ema_curve(values: list, alpha: Optional[float] = None) -> list:
    """指数滑动平均；窗口自适应（约 1/30 总长，至少 5）。"""
    if not values:
        return []
    if alpha is None:
        n = max(5, len(values) // 30)
        alpha = 2.0 / (n + 1)
    out = [values[0]]
    for v in values[1:]:
        out.append(alpha * v + (1 - alpha) * out[-1])
    return out


def build_training_curves(run: RunData, selected_metrics: list[str]) -> Optional[plt.Figure]:
    """Build matplotlib figure with training curves.

    每个指标显示：raw 细线（半透明）+ EMA 粗线（实线）。
    对 loss 类指标（名字含 'loss'/'advantage'）额外画 y=0 baseline，
    便于看清"是否围绕 0 震荡"——这是 GRPO 标准化 advantage 后的正常现象。
    """
    if not run.tb_scalars:
        return None

    # Filter to selected metrics that exist
    available = [m for m in selected_metrics if m in run.tb_scalars]
    if not available:
        return None

    n = len(available)
    cols = 2
    rows = (n + 1) // 2

    fig, axes = plt.subplots(rows, cols, figsize=(12, 3 * rows))
    if rows == 1 and cols == 1:
        axes = np.array([axes])
    axes = axes.flatten()

    for i, metric in enumerate(available):
        ax = axes[i]
        data = run.tb_scalars[metric]
        steps = [d[0] for d in data]
        values = [d[1] for d in data]

        # 智能选色 + 是否需要 zero baseline
        ml = metric.lower()
        if "kl" in ml:
            color = "#6a1b9a"
            show_zero = False  # KL ≥ 0
        elif "policy" in ml or "loss" in ml:
            color = "#1565c0" if "total" in ml or ml.endswith("loss") else "#e65100"
            show_zero = True
        elif "reward" in ml:
            color = "#2e7d32"
            show_zero = False
        elif "advantage" in ml or "adv" in ml:
            color = "#bf360c"
            show_zero = True
        elif "clip" in ml:
            color = "#c62828"
            show_zero = False
        elif "ratio" in ml:
            color = "#ef6c00"
            show_zero = False
        elif "grad" in ml:
            color = "#00838f"
            show_zero = False
        else:
            color = "#455a64"
            show_zero = False

        # raw 细线 + EMA 粗线
        ax.plot(steps, values, linewidth=0.7, color=color, alpha=0.3, label="raw")
        if len(values) >= 3:
            ema = _ema_curve(values)
            ax.plot(steps, ema, linewidth=1.8, color=color, alpha=0.95, label="EMA")

        if show_zero:
            ax.axhline(0, color="#666", linewidth=0.8, linestyle="--", alpha=0.55)

        ax.set_title(metric, fontsize=10)
        ax.set_xlabel("step", fontsize=8)
        ax.grid(True, alpha=0.3)
        ax.tick_params(labelsize=8)
        ax.legend(fontsize=7, loc="best", framealpha=0.85)

    # Hide unused axes
    for i in range(len(available), len(axes)):
        axes[i].set_visible(False)

    fig.tight_layout()
    return fig


# ─── Tab 3: Reward Analysis ──────────────────────────────────────────────────

def build_reward_chart(run: RunData) -> Optional[plt.Figure]:
    """Build reward analysis charts."""
    if not run.iterations:
        return None

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Chart 1: Reward avg per iteration
    iters = [it.iteration for it in run.iterations if it.metrics]
    rewards = [it.metrics.get("reward_avg", 0) for it in run.iterations if it.metrics]

    ax = axes[0]
    ax.bar(iters, rewards, color="#2196f3", alpha=0.8)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Reward (avg)")
    ax.set_title("Average Reward per Iteration")
    ax.grid(True, alpha=0.3, axis="y")

    # Chart 2: Per-episode scatter
    ax = axes[1]
    all_x = []
    all_y = []
    for it in run.iterations:
        for rec in it.reward_records:
            all_x.append(it.iteration)
            all_y.append(rec.get("total", 0.0))

    if all_x:
        ax.scatter(all_x, all_y, alpha=0.6, s=20, color="#ff9800")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Episode Reward")
    ax.set_title("Per-Episode Rewards")
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    return fig


def build_kill_rate_chart(run: RunData) -> Optional[plt.Figure]:
    """Build kill rate analysis charts (per iteration + by event type)."""
    if not run.iterations:
        return None

    # 收集有击杀率数据的迭代
    iters_with_kill = [(it.iteration, it.kill_stats)
                       for it in run.iterations if it.kill_stats]
    if not iters_with_kill:
        return None

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Chart 1: 每轮迭代的击杀率趋势
    ax = axes[0]
    iter_nums = [x[0] for x in iters_with_kill]
    kill_rates = [x[1]["kill_rate"] * 100 for x in iters_with_kill]

    ax.plot(iter_nums, kill_rates, marker="o", linewidth=2, color="#e53935",
            markersize=6, markerfacecolor="#c62828")
    ax.fill_between(iter_nums, kill_rates, alpha=0.15, color="#e53935")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Kill Rate (%)")
    ax.set_title("Kill Rate per Iteration")
    ax.set_ylim(0, 100)
    ax.grid(True, alpha=0.3)

    # 在数据点上标注具体数值
    for i, (it_num, rate) in enumerate(zip(iter_nums, kill_rates)):
        ax.annotate(f"{rate:.1f}%", (it_num, rate),
                    textcoords="offset points", xytext=(0, 8),
                    ha="center", fontsize=8, color="#c62828")

    # Chart 2: 最新一轮按事件类型的击杀率
    ax = axes[1]
    latest_stats = iters_with_kill[-1][1]
    by_event_type = latest_stats.get("by_event_type", {})

    if by_event_type:
        event_types = sorted(by_event_type.keys())
        rates = [by_event_type[et]["rate"] * 100 for et in event_types]
        totals = [by_event_type[et]["total"] for et in event_types]

        bars = ax.bar(event_types, rates, color="#ff7043", alpha=0.8)
        ax.set_xlabel("Event Type")
        ax.set_ylabel("Kill Rate (%)")
        ax.set_title(f"Kill Rate by Event Type (iter {iters_with_kill[-1][0]})")
        ax.set_ylim(0, 100)
        ax.grid(True, alpha=0.3, axis="y")

        # 在柱状图上标注 killed/total
        for bar, et in zip(bars, event_types):
            stats = by_event_type[et]
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2., height + 1,
                    f'{stats["killed"]}/{stats["total"]}',
                    ha="center", va="bottom", fontsize=9, color="#555")

        # 旋转 x 轴标签避免重叠
        if len(event_types) > 4:
            ax.tick_params(axis="x", rotation=30)
    else:
        ax.text(0.5, 0.5, "No event type breakdown available",
                ha="center", va="center", transform=ax.transAxes, color="#999")
        ax.set_title("Kill Rate by Event Type")

    fig.tight_layout()
    return fig


def build_kill_rate_summary_html(run: RunData) -> str:
    """Build HTML summary of kill rate statistics."""
    iters_with_kill = [(it.iteration, it.kill_stats)
                       for it in run.iterations if it.kill_stats]
    if not iters_with_kill:
        return """
        <div style="font-family: sans-serif; padding: 12px; color: #666;">
            <p>暂无击杀率数据。击杀率数据在 Rollout 阶段完成后自动统计。</p>
        </div>
        """

    latest_iter, latest_stats = iters_with_kill[-1]
    kill_rate = latest_stats["kill_rate"] * 100
    killed = latest_stats["killed"]
    total = latest_stats["total"]

    # 计算趋势
    trend_html = ""
    if len(iters_with_kill) >= 2:
        prev_rate = iters_with_kill[-2][1]["kill_rate"] * 100
        diff = kill_rate - prev_rate
        if diff > 0:
            trend_html = f'<span style="color: #4caf50; font-size: 14px;">↑ +{diff:.1f}%</span>'
        elif diff < 0:
            trend_html = f'<span style="color: #f44336; font-size: 14px;">↓ {diff:.1f}%</span>'
        else:
            trend_html = '<span style="color: #999; font-size: 14px;">→ 持平</span>'

    # 击杀率颜色
    if kill_rate >= 60:
        rate_color = "#4caf50"
    elif kill_rate >= 40:
        rate_color = "#ff9800"
    else:
        rate_color = "#f44336"

    html = f"""
    <div style="font-family: sans-serif; padding: 12px;">
        <div style="display: flex; align-items: center; gap: 16px; margin-bottom: 12px;">
            <div style="background: #fafafa; border: 1px solid #e0e0e0; border-radius: 8px;
                        padding: 12px 20px; text-align: center;">
                <div style="font-size: 28px; font-weight: bold; color: {rate_color};">{kill_rate:.1f}%</div>
                <div style="font-size: 12px; color: #666;">最新击杀率 (iter {latest_iter})</div>
                <div style="font-size: 11px; color: #888;">{killed}/{total} events</div>
            </div>
            <div style="font-size: 14px;">
                {trend_html}
                <div style="font-size: 12px; color: #666; margin-top: 4px;">
                    共 {len(iters_with_kill)} 轮有击杀率数据
                </div>
            </div>
        </div>
    </div>
    """
    return html


# ─── Tab 4: Iteration Detail ─────────────────────────────────────────────────

def build_iter_detail(run: RunData, iter_idx: int):
    """Return details for a specific iteration."""
    if iter_idx < 0 or iter_idx >= len(run.iterations):
        return "No data", None, ""

    it = run.iterations[iter_idx]

    # Info text
    info = {
        "iteration": it.iteration,
        "stage": it.stage,
        "stage_attempt": it.stage_attempt,
        "duration": _fmt_duration(it.duration_s),
        "started_at": _fmt_time(it.started_at),
        "updated_at": _fmt_time(it.updated_at),
        "last_error": it.last_error or "(none)",
        "metrics": it.metrics,
    }

    # Episode table
    episodes = []
    for rec in it.reward_records:
        episodes.append({
            "episode_id": rec.get("episode_id", ""),
            "reward": rec.get("total", 0.0),
            "event_id": rec.get("event_id", ""),
            "frame_no": rec.get("frame_no", 0),
        })

    # training log tail
    log_path = run.log_dir / f"iter_{it.iteration + 1:04d}" / "checkpoints" / "train_log.jsonl"
    log_tail = ""
    if log_path.is_file():
        with open(log_path) as f:
            lines = f.readlines()
            log_tail = "".join(lines[-50:])

    return info, episodes, log_tail


# ─── Tab 5: Infrastructure ────────────────────────────────────────────────────

def _fmt_uptime(seconds: float) -> str:
    if seconds <= 0:
        return "-"
    if seconds < 3600:
        return f"{seconds / 60:.0f}m"
    if seconds < 86400:
        return f"{seconds / 3600:.1f}h"
    return f"{seconds / 86400:.1f}d"


def build_infra_overview(run: RunData) -> str:
    """Build HTML cards for node status from the latest health snapshot."""
    if not run.node_health:
        return """
        <div style="font-family: sans-serif; padding: 16px;">
            <h3>Node Infrastructure</h3>
            <p style="color: #666;">No node health data recorded yet.
            Health snapshots are recorded at each iteration start/end during training.</p>
            <p style="color: #666;">GPU Plan: <code>{}</code></p>
        </div>
        """.format(run.gpu_plan or "N/A")

    # Use the latest snapshot
    latest = run.node_health[-1]

    html = f"""
    <div style="font-family: sans-serif; padding: 16px;">
        <h3>Node Status <span style="font-size: 12px; color: #666;">
            (Last check: {_fmt_time(latest.ts)} — iter {latest.iteration} {latest.event})</span></h3>
        <div style="display: flex; flex-wrap: wrap; gap: 12px; margin-top: 12px;">
    """

    for node in latest.nodes:
        status_color = "#4caf50" if node.healthy else "#f44336"
        status_icon = "\u25cf" if node.healthy else "\u25cb"
        status_text = "Online" if node.healthy else "Offline"

        gpu_pct = (node.gpu_available / node.gpu_total * 100) if node.gpu_total > 0 else 0
        gpu_bar_color = "#4caf50" if gpu_pct > 50 else "#ff9800" if gpu_pct > 20 else "#f44336"

        html += f"""
        <div style="border: 1px solid #e0e0e0; border-radius: 8px; padding: 12px 16px;
                    min-width: 180px; background: #fafafa;">
            <div style="font-weight: bold; font-size: 14px; margin-bottom: 6px;">
                {node.host}:{node.port}
            </div>
            <div style="color: {status_color}; font-size: 13px; margin-bottom: 8px;">
                {status_icon} {status_text}
            </div>
        """

        if node.healthy:
            html += f"""
            <div style="font-size: 12px; margin-bottom: 4px;">
                <b>GPU:</b> {node.gpu_available}/{node.gpu_total} available
            </div>
            <div style="background: #e0e0e0; border-radius: 4px; height: 8px; margin-bottom: 6px;">
                <div style="background: {gpu_bar_color}; border-radius: 4px; height: 8px;
                            width: {gpu_pct}%;"></div>
            </div>
            <div style="font-size: 12px; color: #555;">
                <div>Tasks: {node.tasks_running} running / {node.tasks_total} total</div>
                <div>Disk: {node.shared_disk_free_gb:.0f} GB free</div>
                <div>Uptime: {_fmt_uptime(node.uptime_s)}</div>
            </div>
            """
        else:
            html += """
            <div style="font-size: 12px; color: #999;">
                <div>GPU: -/-</div>
                <div>Tasks: -</div>
                <div>Disk: -</div>
                <div>Uptime: -</div>
            </div>
            """

        html += "</div>"

    html += "</div></div>"
    return html


def build_infra_timeline(run: RunData) -> Optional[plt.Figure]:
    """Build GPU availability timeline chart."""
    if not run.node_health:
        return None

    # Collect data: for each snapshot, track gpu_available per node
    hosts = set()
    for snap in run.node_health:
        for node in snap.nodes:
            hosts.add(node.host)
    hosts = sorted(hosts)

    if not hosts:
        return None

    fig, ax = plt.subplots(1, 1, figsize=(12, 4))

    for host in hosts:
        iters = []
        gpu_avails = []
        for snap in run.node_health:
            for node in snap.nodes:
                if node.host == host:
                    iters.append(snap.iteration + (0.5 if snap.event == "iter_end" else 0))
                    gpu_avails.append(node.gpu_available)
                    break
        if iters:
            ax.plot(iters, gpu_avails, marker="o", markersize=4, linewidth=1.2, label=host)

    ax.set_xlabel("Iteration")
    ax.set_ylabel("GPU Available")
    ax.set_title("GPU Availability Over Time")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def build_infra_table(run: RunData) -> List[Dict[str, Any]]:
    """Build health history table data."""
    rows = []
    for snap in run.node_health:
        for node in snap.nodes:
            rows.append({
                "time": _fmt_time(snap.ts),
                "iteration": snap.iteration,
                "event": snap.event,
                "host": node.host,
                "status": "Online" if node.healthy else "Offline",
                "gpu_avail": f"{node.gpu_available}/{node.gpu_total}" if node.healthy else "-",
                "tasks_running": node.tasks_running if node.healthy else 0,
                "disk_free_gb": f"{node.shared_disk_free_gb:.0f}" if node.healthy else "-",
            })
    return rows


# ─── Tab 6: LLM 决策详情 ──────────────────────────────────────────────────────

def _detect_record_format(records: List[Dict[str, Any]]) -> str:
    """Detect whether records are orchestrator format, single_node_loop format, or overcooked format."""
    if not records:
        return "empty"
    sample = records[0]
    # overcooked 格式：有 task_completion 或 r_task 字段（无 components 字段）
    if "task_completion" in sample or "r_task" in sample:
        return "overcooked"
    comps = sample.get("components", {})
    if "success" in comps or "completion_rate" in comps or "timeout" in comps:
        return "single_node_loop"
    return "orchestrator"


def _build_record_table(records: List[Dict[str, Any]]) -> List[List]:
    """Build table rows from reward records for display. Auto-adapts to format."""
    fmt = _detect_record_format(records)
    rows = []
    for i, rec in enumerate(records):
        comps = rec.get("components", {})
        if fmt == "overcooked":
            rows.append([
                i,
                rec.get("group_id", ""),
                rec.get("sample_index", 0),
                f"{rec.get('reward', 0.0):.4f}",
                "✓" if rec.get("task_completion", 0) == 1 else "✗",
                rec.get("score", 0),
                rec.get("completion_steps", 0),
                rec.get("movement_steps", 0),
                rec.get("replan_count", 0),
                f"{rec.get('r_task', 0.0):.3f}",
                f"{rec.get('r_efficiency', 0.0):.3f}",
                f"{rec.get('r_progress', 0.0):.3f}",
                f"{rec.get('r_replan', 0.0):.3f}",
                f"{rec.get('r_schema', 0.0):.3f}",
            ])
        elif fmt == "single_node_loop":
            # single_node_loop 格式: success, completion, timeout, empty_chain, chain_len
            rows.append([
                i,
                rec.get("event_start_frame", rec.get("frame_no", 0)),
                rec.get("event_type", rec.get("event_id", "")),
                rec.get("event_target", ""),
                rec.get("end_reason", ""),
                f"{rec.get('total', 0.0):.4f}",
                f"{comps.get('success', 0.0):.0f}",
                f"{comps.get('completion', comps.get('completion_rate', 0.0)):.3f}",
                f"{comps.get('timeout', comps.get('timeout_ratio', 0.0)):.3f}",
                f"{comps.get('empty_chain', 0.0):.0f}",
                f"{comps.get('chain_len', 0)}",
                rec.get("group_id", "")[:30],
            ])
        else:
            # orchestrator 格式
            chain = rec.get("chain", {})
            meta = chain.get("_meta", {}) if isinstance(chain.get("_meta"), dict) else {}
            hero_chains = {k: v for k, v in chain.items() if isinstance(v, list)} if chain else {}
            n_heroes = len(hero_chains)
            tactic = meta.get("tactic_theme", "")
            rows.append([
                i,
                rec.get("frame_no", 0),
                rec.get("event_id", ""),
                tactic,
                n_heroes,
                f"{rec.get('total', 0.0):.4f}",
                f"{comps.get('completion', 0.0):.3f}",
                f"{comps.get('efficiency', 0.0):.3f}",
                f"{comps.get('deadlock', 0.0):.3f}",
                f"{comps.get('acd', 0.0):.3f}",
                f"{comps.get('phi', 0.0):.3f}",
                f"{comps.get('schema', 0.0):.3f}",
            ])
    return rows


def _get_record_headers(records: List[Dict[str, Any]]) -> List[str]:
    """Return appropriate headers based on record format."""
    fmt = _detect_record_format(records)
    if fmt == "overcooked":
        return ["idx", "group_id", "sample", "reward", "success",
                "score", "steps", "move_steps", "replan",
                "r_task", "r_eff", "r_prog", "r_replan", "r_schema"]
    if fmt == "single_node_loop":
        return ["idx", "frame", "event_type", "target", "end_reason",
                "reward", "success", "completion", "timeout", "empty", "chain_len", "group"]
    return ["idx", "frame", "event_id", "tactic", "heroes",
            "reward", "completion", "efficiency", "deadlock", "acd", "phi", "schema"]


def _build_record_detail_html(rec: Dict[str, Any], rollout_detail: Optional[Dict[str, Any]] = None) -> str:
    """Build HTML detail view for a single reward record.

    Args:
        rec: The reward record (from grpo+meta merge).
        rollout_detail: Optional rollout json data with chain_summary, subtask_outcomes, event etc.
    """
    comps = rec.get("components", {})
    total = rec.get("total", 0.0)

    # Detect format
    is_snl = "success" in comps or "event_type" in rec

    # Header
    html = '<div style="font-family: sans-serif; padding: 12px;">'

    if is_snl:
        # single_node_loop format
        event_type = rec.get("event_type", "")
        event_target = rec.get("event_target", "")
        end_reason = rec.get("end_reason", "")
        frame = rec.get("event_start_frame", rec.get("frame_no", 0))
        group_id = rec.get("group_id", "")
        gen_id = rec.get("generation_id", 0)

        success = comps.get("success", 0.0) > 0
        reward_color = "#4caf50" if total > 0.5 else "#ff9800" if total > 0 else "#f44336"
        success_badge = '<span style="background:#4caf50;color:white;padding:2px 8px;border-radius:4px;font-size:12px;">✓ KILL</span>' if success else '<span style="background:#f44336;color:white;padding:2px 8px;border-radius:4px;font-size:12px;">✗ FAIL</span>'

        html += f'<h3>{event_type} → {event_target} {success_badge}</h3>'
        html += f'<div style="font-size: 12px; color: #666; margin-bottom: 4px;">Frame: {frame} | End: <code>{end_reason}</code> | Gen: {gen_id}</div>'
        html += f'<div style="font-size: 12px; color: #888; margin-bottom: 8px;">Group: <code>{group_id[:70]}</code></div>'
        html += f'<h4>Reward: <span style="color: {reward_color}">{total:.4f}</span></h4>'

        # Component bars (single_node_loop style)
        html += '<div style="margin: 12px 0;">'
        html += '<h4 style="margin-bottom: 8px;">Reward Components</h4>'
        snl_comps = [
            ("success", comps.get("success", 0.0), "#4caf50", "1.0=killed"),
            ("completion", comps.get("completion", comps.get("completion_rate", 0.0)), "#2196f3", "subtask完成率"),
            ("timeout", comps.get("timeout", comps.get("timeout_ratio", 0.0)), "#f44336", "超时率(越低越好)"),
            ("empty_chain", comps.get("empty_chain", 0.0), "#9c27b0", "1.0=空chain"),
            ("chain_len", comps.get("chain_len", 0), "#ff9800", f"指令数={comps.get('chain_len', 0)}"),
        ]
        for name, val, color, desc in snl_comps:
            if isinstance(val, (int, float)):
                bar_val = float(val)
                if name == "chain_len":
                    bar_width = max(0, min(100, bar_val / 30 * 100))
                else:
                    bar_width = max(0, min(100, abs(bar_val) * 100))
                html += f'''
                <div style="display: flex; align-items: center; margin: 4px 0;">
                    <span style="width: 100px; font-size: 12px; color: #555;">{name}</span>
                    <div style="flex: 1; background: #e0e0e0; height: 16px; border-radius: 3px; margin: 0 8px;">
                        <div style="background: {color}; height: 16px; border-radius: 3px;
                                    width: {bar_width}%; opacity: 0.8;"></div>
                    </div>
                    <span style="width: 120px; font-size: 11px; text-align: right; color: #666;">
                        {bar_val:.4f} <span style="color:#999;">({desc})</span>
                    </span>
                </div>
                '''
        html += '</div>'

        # ─── Rollout 执行细节 (从 rollout json 加载) ───
        if rollout_detail:
            html += _build_rollout_detail_html(rollout_detail)
        else:
            html += '<div style="margin-top: 16px; padding: 8px; background: #fff8e1; border-radius: 4px; font-size: 12px; color: #f57c00;">⚠ 未找到 rollout 执行细节文件 (collect_workdir 可能已清理)</div>'

    else:
        # Orchestrator format (original)
        chain = rec.get("chain", {})
        meta_info = chain.get("_meta", {}) if isinstance(chain.get("_meta"), dict) else {}
        tactic = meta_info.get("tactic_theme", "")
        hero_chains = {k: v for k, v in chain.items() if isinstance(v, list)} if chain else {}

        html += f'<h3>Record: frame={rec.get("frame_no", 0)} | event_id={rec.get("event_id", "")}'
        if tactic:
            html += f' | <span style="color:#1565c0;">{tactic}</span>'
        html += '</h3>'
        heroes_str = ", ".join(hero_chains.keys()) if hero_chains else "(none)"
        html += f'<div style="font-size: 12px; color: #666; margin-bottom: 8px;">Heroes: {heroes_str}</div>'
        html += f'<h4>Total Reward: <span style="color: {"#4caf50" if total > 0 else "#f44336"}">{total:.4f}</span></h4>'

        # Component bars (orchestrator style)
        html += '<div style="margin: 12px 0;">'
        html += '<h4 style="margin-bottom: 8px;">Reward Components</h4>'
        comp_colors = {
            "completion": "#4caf50",
            "efficiency": "#2196f3",
            "deadlock": "#f44336",
            "acd": "#ff9800",
            "phi": "#9c27b0",
            "schema": "#00bcd4",
        }
        for name, color in comp_colors.items():
            val = comps.get(name, 0.0)
            bar_width = max(0, min(100, abs(val) * 100))
            html += f'''
            <div style="display: flex; align-items: center; margin: 4px 0;">
                <span style="width: 90px; font-size: 12px; color: #555;">{name}</span>
                <div style="flex: 1; background: #e0e0e0; height: 16px; border-radius: 3px; margin: 0 8px;">
                    <div style="background: {color}; height: 16px; border-radius: 3px;
                                width: {bar_width}%; opacity: 0.8;"></div>
                </div>
                <span style="width: 60px; font-size: 12px; text-align: right;">{val:.4f}</span>
            </div>
            '''
        html += '</div>'

    # ─── Chain section (orchestrator 格式, 从 rec 中直接取) ───
    chain = rec.get("chain", {})
    hero_chains = {k: v for k, v in chain.items() if isinstance(v, list)} if chain else {}
    meta_info = chain.get("_meta", {}) if isinstance(chain.get("_meta"), dict) else {}

    if hero_chains:
        tactic = meta_info.get("tactic_theme", "")
        reason = meta_info.get("reason", "")
        header_extra = f' — <span style="color:#1565c0;">{tactic}</span>' if tactic else ""
        html += f'<h4 style="margin-top: 16px;">Action Chain (Multi-Hero){header_extra}</h4>'
        if reason:
            html += f'<p style="font-size: 12px; color: #555; margin: 4px 0 8px 0; font-style: italic;">{reason}</p>'

        _hero_colors = ["#1565c0", "#c62828", "#2e7d32", "#e65100", "#6a1b9a",
                        "#00838f", "#4e342e", "#37474f", "#ad1457", "#283593"]

        for h_idx, (hero, subtasks) in enumerate(hero_chains.items()):
            h_color = _hero_colors[h_idx % len(_hero_colors)]
            n_steps = len(subtasks)
            html += f'''
            <div style="margin: 8px 0; padding: 8px 12px; border-left: 4px solid {h_color};
                        background: #fafafa; border-radius: 0 6px 6px 0;">
                <div style="font-weight: bold; font-size: 13px; color: {h_color}; margin-bottom: 4px;">
                    {hero} <span style="font-size: 11px; color: #888;">({n_steps} steps)</span>
                </div>
                <div style="display: flex; flex-wrap: wrap; gap: 4px; align-items: center;">
            '''
            for s_idx, st in enumerate(subtasks):
                text = st.get("text", "") if isinstance(st, dict) else str(st)
                kind = st.get("kind", "") if isinstance(st, dict) else ""
                kind_bg = {
                    "移动至": "#e3f2fd", "攻击": "#fce4ec", "等待": "#fff3e0",
                    "其他": "#f3e5f5", "击杀": "#ffebee", "推塔": "#e8f5e9",
                }.get(kind, "#f5f5f5")
                html += f'''
                    <span style="background: {kind_bg}; border-radius: 4px; padding: 3px 8px;
                                 font-size: 11px; border: 1px solid #e0e0e0; white-space: nowrap;">{text}</span>
                '''
                if s_idx < n_steps - 1:
                    html += '<span style="color: #bbb; font-size: 14px;">→</span>'
            html += '</div></div>'

    # ─── Subtask outcomes (orchestrator 格式, 从 rec 中直接取) ───
    outcomes = rec.get("subtask_outcomes", [])
    if outcomes:
        html += '<h4 style="margin-top: 16px;">Execution Results</h4>'
        has_hero = any(out.get("hero") for out in outcomes)
        if has_hero:
            from collections import OrderedDict
            grouped: Dict[str, list] = OrderedDict()
            for out in outcomes:
                hero = out.get("hero", "unknown")
                grouped.setdefault(hero, []).append(out)

            for hero, hero_outcomes in grouped.items():
                n_done = sum(1 for o in hero_outcomes if o.get("completed"))
                n_total = len(hero_outcomes)
                pct_color = "#4caf50" if n_done == n_total else "#ff9800"
                html += f'''
                <div style="margin: 6px 0 2px 0; font-size: 12px; font-weight: bold; color: #333;">
                    {hero} <span style="color: {pct_color};">({n_done}/{n_total} completed)</span>
                </div>
                <table style="border-collapse: collapse; width: 100%; font-size: 12px; margin-bottom: 8px;">
                <tr style="background: #f5f5f5;">
                    <th style="padding: 4px 6px; border: 1px solid #ddd;">Cmd</th>
                    <th style="padding: 4px 6px; border: 1px solid #ddd;">Done</th>
                    <th style="padding: 4px 6px; border: 1px solid #ddd;">Elapsed</th>
                    <th style="padding: 4px 6px; border: 1px solid #ddd;">Deadlocks</th></tr>
                '''
                for out in hero_outcomes:
                    completed = out.get("completed", False)
                    c_color = "#4caf50" if completed else "#f44336"
                    c_icon = "\u2713" if completed else "\u2717"
                    cmd_text = out.get("cmd", "")
                    deadlocks = out.get("deadlock_durations_s", [])
                    deadlock_str = ", ".join(f"{d:.1f}s" for d in deadlocks) if deadlocks else "-"
                    html += f'''<tr>
                        <td style="padding: 4px 6px; border: 1px solid #ddd; max-width: 300px; word-break: break-all;">{cmd_text}</td>
                        <td style="padding: 4px 6px; border: 1px solid #ddd; color: {c_color}; text-align: center;">{c_icon}</td>
                        <td style="padding: 4px 6px; border: 1px solid #ddd;">{out.get("elapsed_s", 0.0):.2f}s</td>
                        <td style="padding: 4px 6px; border: 1px solid #ddd;">{deadlock_str}</td>
                    </tr>'''
                html += '</table>'
        else:
            html += '<table style="border-collapse: collapse; width: 100%; font-size: 12px; margin-top: 4px;">'
            html += '<tr style="background: #f5f5f5;">'
            html += '<th style="padding: 6px; border: 1px solid #ddd;">Index</th>'
            html += '<th style="padding: 6px; border: 1px solid #ddd;">Completed</th>'
            html += '<th style="padding: 6px; border: 1px solid #ddd;">Elapsed (s)</th>'
            html += '<th style="padding: 6px; border: 1px solid #ddd;">Deadlocks</th></tr>'
            for out in outcomes:
                completed = out.get("completed", False)
                c_color = "#4caf50" if completed else "#f44336"
                c_icon = "\u2713" if completed else "\u2717"
                deadlocks = out.get("deadlock_durations_s", [])
                deadlock_str = ", ".join(f"{d:.1f}s" for d in deadlocks) if deadlocks else "-"
                html += f'''<tr>
                    <td style="padding: 4px 6px; border: 1px solid #ddd;">{out.get("subtask_index", "")}</td>
                    <td style="padding: 4px 6px; border: 1px solid #ddd; color: {c_color};">{c_icon}</td>
                    <td style="padding: 4px 6px; border: 1px solid #ddd;">{out.get("elapsed_s", 0.0):.2f}</td>
                    <td style="padding: 4px 6px; border: 1px solid #ddd;">{deadlock_str}</td>
                </tr>'''
            html += '</table>'

    # Schema validation
    schema_valid = rec.get("schema_valid", True)
    schema_errors = rec.get("schema_errors", [])
    if not schema_valid:
        html += f'<h4 style="margin-top: 16px; color: #f44336;">Schema Invalid</h4>'
        html += f'<pre style="font-size: 11px; background: #fff3f3; padding: 8px; border-radius: 4px;">{json.dumps(schema_errors, ensure_ascii=False, indent=2)}</pre>'

    html += '</div>'
    return html


def _build_rollout_detail_html(rd: Dict[str, Any]) -> str:
    """渲染 rollout json 中的执行细节 (chain_summary + subtask_outcomes + event)."""
    html = ''

    # ── 1. 事件参数 ──
    event = rd.get("event", {})
    if event:
        params = event.get("params", {})
        html += '<h4 style="margin-top: 16px;">📋 Event Parameters</h4>'
        html += '<div style="background: #f8f9fa; border-radius: 6px; padding: 10px; font-size: 12px; margin-bottom: 8px;">'

        # 关键参数高亮
        key_params = [
            ("target_hero", params.get("target_hero", "")),
            ("target_lane", params.get("target_lane", "")),
            ("target_hp_pct", params.get("target_hp_pct", "")),
            ("zone", params.get("zone", "")),
            ("tactic_theme", params.get("tactic_theme", "")),
        ]
        for name, val in key_params:
            if val:
                html += f'<span style="display: inline-block; margin: 2px 4px; background: #e3f2fd; padding: 2px 8px; border-radius: 3px;"><b>{name}:</b> {val}</span>'

        # 可招募队友
        allies = params.get("recruitable_allies", [])
        if allies:
            html += '<div style="margin-top: 6px;"><b>可招募队友:</b></div>'
            for ally in allies:
                name = ally.get("name", "")
                eta = ally.get("eta", 0)
                dist = ally.get("dist", 0)
                eta_color = "#4caf50" if eta <= 3 else "#ff9800" if eta <= 6 else "#f44336"
                html += f'<span style="display: inline-block; margin: 2px 4px; background: #fafafa; border: 1px solid #e0e0e0; padding: 2px 8px; border-radius: 3px;">{name} (<span style="color:{eta_color};">{eta:.1f}s</span>, {dist:.0f}m)</span>'

        # 机会原因
        reasons = params.get("opportunity_reasons", [])
        if reasons:
            html += f'<div style="margin-top: 6px;"><b>机会原因:</b> {", ".join(reasons)}</div>'

        html += '</div>'

    # ── 2. Chain Summary (按英雄) ──
    chain_summary = rd.get("chain_summary", {})
    if chain_summary:
        html += '<h4 style="margin-top: 16px;">🔗 Action Chain (LLM 生成)</h4>'

        _hero_colors = ["#1565c0", "#c62828", "#2e7d32", "#e65100", "#6a1b9a",
                        "#00838f", "#4e342e", "#37474f", "#ad1457", "#283593"]

        for h_idx, (hero, info) in enumerate(chain_summary.items()):
            h_color = _hero_colors[h_idx % len(_hero_colors)]
            role = info.get("role", "")
            total_steps = info.get("total", 0)
            completed_steps = info.get("completed", 0)
            current = info.get("current", "")
            original_chain = info.get("original_chain", [])

            # 角色标签颜色
            role_colors = {
                "initiator": "#e53935", "carry": "#1e88e5", "victim": "#757575",
                "support": "#43a047", "scout": "#fb8c00",
            }
            role_bg = role_colors.get(role, "#9e9e9e")
            pct_color = "#4caf50" if completed_steps == total_steps else "#ff9800"

            html += f'''
            <div style="margin: 8px 0; padding: 8px 12px; border-left: 4px solid {h_color};
                        background: #fafafa; border-radius: 0 6px 6px 0;">
                <div style="display: flex; align-items: center; gap: 8px; margin-bottom: 6px;">
                    <span style="font-weight: bold; font-size: 13px; color: {h_color};">{hero}</span>
                    <span style="background: {role_bg}; color: white; padding: 1px 6px; border-radius: 3px; font-size: 10px;">{role}</span>
                    <span style="font-size: 11px; color: {pct_color};">{completed_steps}/{total_steps} completed</span>
                    <span style="font-size: 11px; color: #888;">current: {current}</span>
                </div>
                <div style="display: flex; flex-wrap: wrap; gap: 4px; align-items: center;">
            '''
            for s_idx, cmd in enumerate(original_chain):
                is_done = s_idx < completed_steps
                bg = "#e8f5e9" if is_done else "#ffebee"
                border = "#4caf50" if is_done else "#ef5350"
                icon = "✓" if is_done else "○"
                # 指令分类着色
                if "moveto" in cmd.lower() or "移动" in cmd:
                    bg = "#e3f2fd" if is_done else "#ffebee"
                elif "攻击" in cmd or "击杀" in cmd:
                    bg = "#fce4ec" if is_done else "#ffebee"
                elif "wait" in cmd.lower():
                    bg = "#fff3e0" if is_done else "#ffebee"
                html += f'''
                    <span style="background: {bg}; border: 1px solid {border}; border-radius: 4px; padding: 3px 8px;
                                 font-size: 11px; white-space: nowrap;">
                        <span style="color: {border}; font-size: 10px;">{icon}</span> {cmd}
                    </span>
                '''
                if s_idx < len(original_chain) - 1:
                    html += '<span style="color: #bbb; font-size: 14px;">→</span>'

            html += '</div></div>'

    # ── 3. Subtask Outcomes (详细执行结果) ──
    outcomes = rd.get("subtask_outcomes", [])
    if outcomes:
        html += '<h4 style="margin-top: 16px;">⚡ Execution Results (详细)</h4>'

        # 按 hero 分组
        from collections import OrderedDict
        grouped: Dict[str, list] = OrderedDict()
        for out in outcomes:
            hero = out.get("hero", "unknown")
            grouped.setdefault(hero, []).append(out)

        for hero, hero_outcomes in grouped.items():
            n_done = sum(1 for o in hero_outcomes if o.get("completed"))
            n_total = len(hero_outcomes)
            pct_color = "#4caf50" if n_done == n_total else "#ff9800" if n_done > 0 else "#f44336"
            html += f'''
            <div style="margin: 6px 0 2px 0; font-size: 12px; font-weight: bold; color: #333;">
                {hero} <span style="color: {pct_color};">({n_done}/{n_total} completed)</span>
            </div>
            <table style="border-collapse: collapse; width: 100%; font-size: 12px; margin-bottom: 8px;">
            <tr style="background: #f5f5f5;">
                <th style="padding: 4px 6px; border: 1px solid #ddd; width: 30px;">#</th>
                <th style="padding: 4px 6px; border: 1px solid #ddd;">指令</th>
                <th style="padding: 4px 6px; border: 1px solid #ddd; width: 35px;">完成</th>
                <th style="padding: 4px 6px; border: 1px solid #ddd; width: 80px;">耗时</th>
                <th style="padding: 4px 6px; border: 1px solid #ddd; width: 100px;">完成方式</th>
                <th style="padding: 4px 6px; border: 1px solid #ddd; width: 60px;">Deadlock</th></tr>
            '''
            for out in hero_outcomes:
                idx = out.get("subtask_index", "")
                cmd_text = out.get("cmd", "")
                completed = out.get("completed", False)
                elapsed_s = out.get("elapsed_s", 0.0)
                finish_reason = out.get("finish_reason", out.get("final_state", ""))
                deadlocks = out.get("deadlock_durations_s", [])

                c_color = "#4caf50" if completed else "#f44336"
                c_icon = "✓" if completed else "✗"

                # 完成方式着色
                reason_color = "#666"
                if "timeout" in finish_reason:
                    reason_color = "#f44336"
                elif "arrived" in finish_reason or "rule_attack" in finish_reason:
                    reason_color = "#4caf50"
                elif "wait" in finish_reason:
                    reason_color = "#ff9800"
                elif finish_reason == "pending":
                    reason_color = "#9e9e9e"

                # Deadlock 标记
                deadlock_total = sum(deadlocks) if deadlocks else 0
                if deadlock_total > 0:
                    dl_str = f'<span style="color: #f44336;">{deadlock_total:.1f}s</span>'
                else:
                    dl_str = '<span style="color: #ccc;">-</span>'

                # elapsed 颜色
                e_color = "#4caf50" if elapsed_s < 3 else "#ff9800" if elapsed_s < 8 else "#f44336"

                html += f'''<tr>
                    <td style="padding: 4px 6px; border: 1px solid #ddd; text-align: center; color: #888;">{idx}</td>
                    <td style="padding: 4px 6px; border: 1px solid #ddd; max-width: 300px; word-break: break-all;">{cmd_text}</td>
                    <td style="padding: 4px 6px; border: 1px solid #ddd; color: {c_color}; text-align: center; font-weight: bold;">{c_icon}</td>
                    <td style="padding: 4px 6px; border: 1px solid #ddd; color: {e_color};">{elapsed_s:.2f}s</td>
                    <td style="padding: 4px 6px; border: 1px solid #ddd; color: {reason_color}; font-size: 11px;">{finish_reason}</td>
                    <td style="padding: 4px 6px; border: 1px solid #ddd; text-align: center;">{dl_str}</td>
                </tr>'''
            html += '</table>'

    # ── 4. 时间线信息 ──
    end_frame = rd.get("event_end_frame", 0)
    start_frame = rd.get("event_start_frame", 0)
    if start_frame and end_frame:
        duration_frames = end_frame - start_frame
        duration_s = duration_frames / 15.0  # ~15fps
        html += f'''
        <div style="margin-top: 12px; padding: 8px 12px; background: #f5f5f5; border-radius: 6px; font-size: 12px;">
            <b>Timeline:</b> Frame {start_frame} → {end_frame} ({duration_frames} frames, ~{duration_s:.1f}s)
            | <b>Chain生成次数:</b> {rd.get("chain_gen_count", "?")}
        </div>
        '''

    return html


# ─── Main App ────────────────────────────────────────────────────────────────

def create_app(log_dir: str) -> gr.Blocks:
    """Create the Gradio dashboard app."""
    root_path = Path(log_dir)

    # Discover runs
    run_list = load_run_list(root_path)
    if not run_list:
        # Treat as empty single run
        run_list = [("(empty)", root_path)]

    # Initial run
    initial_run_id, initial_run_path = run_list[0]
    run = load_run(initial_run_path)

    # State holder (mutable list to allow nonlocal update)
    state = {"run": run, "run_path": initial_run_path}

    # Get available metric names for the checkbox
    available_metrics = sorted(run.tb_scalars.keys()) if run.tb_scalars else []
    default_selected = [m for m in _KEY_METRICS if m in available_metrics]
    if not default_selected and available_metrics:
        default_selected = available_metrics[:8]

    iter_choices = [f"iter_{it.iteration} ({it.stage})" for it in run.iterations]

    run_choices = [f"{rid}" for rid, _ in run_list]
    multi_run = len(run_list) > 1

    with gr.Blocks(title=f"RL Dashboard - {run.run_id}", theme=gr.themes.Soft()) as app:
        gr.Markdown("# GRPO RL Training Dashboard")

        # ─── Run selector (only shown for multi-run) ───
        if multi_run:
            with gr.Row():
                run_selector = gr.Dropdown(
                    choices=run_choices,
                    value=run_choices[0],
                    label="Select Run",
                    scale=3,
                )
                run_refresh_btn = gr.Button("Reload Runs", variant="secondary", size="sm", scale=1)

        with gr.Tab("Overview"):
            overview_html = gr.HTML(value=build_overview(run))
            refresh_btn = gr.Button("Refresh", variant="secondary", size="sm")

            def refresh_overview():
                state["run"] = load_run(state["run_path"])
                return build_overview(state["run"])

            refresh_btn.click(fn=refresh_overview, outputs=overview_html)

        with gr.Tab("Training Curves"):
            if available_metrics:
                gr.Markdown(
                    "> 每条曲线显示 **raw（细线半透明）+ EMA（粗实线）** 两层。"
                    "GRPO 中 advantage 在 group 内做了标准化（mean=0），所以 `*_loss` 和 `advantage_*` "
                    "围绕 **y=0** 震荡是正常现象，看 EMA 是否平稳即可；KL 与 grad_norm 越小越好。"
                )
                metric_selector = gr.CheckboxGroup(
                    choices=available_metrics,
                    value=default_selected,
                    label="Select Metrics",
                )
                curve_plot = gr.Plot(value=build_training_curves(run, default_selected))

                def update_curves(selected):
                    return build_training_curves(state["run"], selected)

                metric_selector.change(fn=update_curves, inputs=metric_selector, outputs=curve_plot)
            else:
                gr.Markdown("No training metrics data found (TensorBoard events or train logs).")

        with gr.Tab("Reward Analysis"):
            reward_plot = gr.Plot(value=build_reward_chart(run))

            gr.Markdown("### Kill Rate (击杀率)")
            kill_rate_summary = gr.HTML(value=build_kill_rate_summary_html(run))
            kill_rate_plot = gr.Plot(value=build_kill_rate_chart(run))

        with gr.Tab("Iteration Detail"):
            if iter_choices:
                iter_dropdown = gr.Dropdown(
                    choices=iter_choices,
                    value=iter_choices[0] if iter_choices else None,
                    label="Select Iteration",
                )
                iter_info = gr.JSON(label="State & Metrics")
                iter_episodes = gr.Dataframe(
                    headers=["episode_id", "reward", "event_id", "frame_no"],
                    label="Episodes",
                )
                iter_log = gr.Code(label="train_log.jsonl (last 50 lines)", language=None)

                def update_detail(choice):
                    r = state["run"]
                    choices = [f"iter_{it.iteration} ({it.stage})" for it in r.iterations]
                    idx = choices.index(choice) if choice in choices else 0
                    info, episodes, log_tail = build_iter_detail(r, idx)
                    return info, episodes, log_tail

                iter_dropdown.change(
                    fn=update_detail,
                    inputs=iter_dropdown,
                    outputs=[iter_info, iter_episodes, iter_log],
                )

                # Load initial detail
                app.load(
                    fn=lambda: update_detail(iter_choices[0]),
                    outputs=[iter_info, iter_episodes, iter_log],
                )
            else:
                gr.Markdown("No iteration data found.")

        with gr.Tab("Infrastructure"):
            infra_html = gr.HTML(value=build_infra_overview(run))
            infra_refresh_btn = gr.Button("Refresh", variant="secondary", size="sm")

            def refresh_infra():
                state["run"] = load_run(state["run_path"])
                return build_infra_overview(state["run"])

            infra_refresh_btn.click(fn=refresh_infra, outputs=infra_html)

            gr.Markdown("### GPU Availability Over Time")
            infra_plot = gr.Plot(value=build_infra_timeline(run))

            gr.Markdown("### Health History")
            history_data = build_infra_table(run)
            if history_data:
                gr.Dataframe(
                    value=history_data,
                    headers=["time", "iteration", "event", "host", "status",
                             "gpu_avail", "tasks_running", "disk_free_gb"],
                    label="Node Health History",
                )
            else:
                gr.Markdown("No health history data available yet.")

        # ─── Tab 6: LLM 决策详情 ───
        with gr.Tab("LLM Decision Detail"):
            gr.Markdown("### LLM Decision Reward & Execution Details")
            gr.Markdown("Select an iteration, then click a row to view full details.")

            with gr.Row():
                llm_iter_dropdown = gr.Dropdown(
                    choices=iter_choices if iter_choices else ["(no data)"],
                    value=iter_choices[0] if iter_choices else "(no data)",
                    label="Iteration",
                    scale=2,
                )
                llm_refresh_btn = gr.Button("Refresh", variant="secondary", size="sm", scale=1)

            # Records table (auto-detect headers based on format)
            initial_records = run.iterations[0].reward_records if run.iterations else []
            _RECORD_HEADERS = _get_record_headers(initial_records)

            record_table = gr.Dataframe(
                value=_build_record_table(initial_records),
                headers=_RECORD_HEADERS,
                label="LLM Decision Records",
                interactive=False,
            )

            # Record index input for selection
            with gr.Row():
                record_idx_input = gr.Number(
                    value=0, label="Record Index (click row above or enter manually)",
                    precision=0, minimum=0,
                )
                show_detail_btn = gr.Button("Show Detail", variant="primary", size="sm")

            # Detail panels
            detail_html = gr.HTML(value="<p style='color:#999;'>Select a record to view details.</p>")

            # ─── 视频播放区 (支持最多 10 个英雄视角) ───
            _MAX_VIDEO_PLAYERS = 10
            with gr.Accordion("🎬 Event Videos (各英雄视角)", open=True):
                video_status_html = gr.HTML(
                    value="<p style='color:#999; font-size:12px;'>选择记录后将显示事件视频（如已生成）</p>"
                )
                _video_players = []
                # 蓝方 5 英雄
                gr.Markdown("#### 🔵 蓝方", visible=True)
                with gr.Row():
                    for i in range(5):
                        vp = gr.Video(label=f"Hero {i+1}", visible=False)
                        _video_players.append(vp)
                # 红方 5 英雄
                gr.Markdown("#### 🔴 红方", visible=True)
                with gr.Row():
                    for i in range(5, 10):
                        vp = gr.Video(label=f"Hero {i+1}", visible=False)
                        _video_players.append(vp)

            with gr.Accordion("Prompt (LLM Input)", open=False):
                prompt_display = gr.Code(value="", language=None, label="Prompt")

            with gr.Accordion("Response (LLM Output)", open=False):
                response_display = gr.Code(value="", language=None, label="Response")

            # ─── Callbacks ───

            def load_records_for_iter(choice):
                """Load records when iteration changes."""
                r = state["run"]
                choices = [f"iter_{it.iteration} ({it.stage})" for it in r.iterations]
                idx = choices.index(choice) if choice in choices else 0
                if idx < len(r.iterations):
                    records = r.iterations[idx].reward_records
                    return _build_record_table(records)
                return []

            def show_record_detail(choice, record_idx):
                """Show detail for a selected record, including rollout execution details and videos."""
                import traceback

                # 空返回值: detail_html + video_status + N video players + prompt + response
                empty_video = gr.update(value=None, visible=False)
                _empty_result = (
                    "<p>No data</p>",
                    "<p style='color:#999;'>No data</p>",
                    *[empty_video] * _MAX_VIDEO_PLAYERS,
                    "", "",
                )

                try:
                    r = state["run"]
                    choices = [f"iter_{it.iteration} ({it.stage})" for it in r.iterations]
                    iter_idx = choices.index(choice) if choice in choices else 0

                    if iter_idx >= len(r.iterations):
                        return _empty_result

                    records = r.iterations[iter_idx].reward_records
                    rec_idx = int(record_idx)
                    if rec_idx < 0 or rec_idx >= len(records):
                        return (
                            "<p>Invalid record index</p>",
                            "<p style='color:#999;'>Invalid index</p>",
                            *[empty_video] * _MAX_VIDEO_PLAYERS,
                            "", "",
                        )

                    rec = records[rec_idx]

                    # 尝试加载 rollout 执行细节
                    rollout_detail = None
                    group_id = rec.get("group_id", "")
                    generation_id = rec.get("generation_id", 0)
                    it = r.iterations[iter_idx]
                    iter_dir = r.log_dir / f"iter_{it.iteration:04d}"

                    if group_id:
                        try:
                            # 使用/建立索引（缓存在 state 中）
                            cache_key = f"rollout_index_{it.iteration}"
                            if cache_key not in state:
                                state[cache_key] = build_rollout_index(iter_dir)
                            rollout_index = state[cache_key]

                            lookup_key = f"{group_id}|{generation_id}"
                            if lookup_key in rollout_index:
                                rollout_detail = load_rollout_detail_fast(rollout_index[lookup_key])
                        except Exception as e:
                            print(f"[WARN] Failed to load rollout detail: {e}")

                    detail = _build_record_detail_html(rec, rollout_detail=rollout_detail)
                    prompt = rec.get("prompt", "")
                    response = rec.get("response", "")

                    # ─── 查找事件视频 ───
                    video_updates = []
                    video_status = ""

                    try:
                        if group_id:
                            video_files = find_event_videos(iter_dir, group_id, generation_id)
                        else:
                            video_files = []
                    except Exception as e:
                        print(f"[WARN] Failed to find event videos: {e}")
                        video_files = []

                    if video_files:
                        # 过滤掉不存在或 0 字节的视频
                        valid_videos = [v for v in video_files if v.is_file() and v.stat().st_size > 0]
                        video_status = f'''
                        <div style="font-size:12px; color:#4caf50; padding: 4px 0;">
                            🎬 找到 {len(valid_videos)} 个英雄视频
                            {f'（{len(video_files) - len(valid_videos)} 个无效已过滤）' if len(valid_videos) < len(video_files) else ''}
                        </div>'''
                        for i in range(_MAX_VIDEO_PLAYERS):
                            if i < len(valid_videos):
                                # 从文件名提取英雄名 (hero_XXX.mp4 → XXX)
                                hero_name = valid_videos[i].stem.replace("hero_", "")
                                video_updates.append(
                                    gr.update(value=str(valid_videos[i]),
                                              label=f"🎮 {hero_name}",
                                              visible=True)
                                )
                            else:
                                video_updates.append(empty_video)
                    else:
                        video_status = '''
                        <div style="font-size:12px; color:#999; padding: 4px 0;">
                            📭 暂无视频。视频在 normal/detail 模式下由后台进程异步生成，
                            可能尚在渲染中或 collect_workdir 已清理。
                        </div>'''
                        video_updates = [empty_video] * _MAX_VIDEO_PLAYERS

                    return (detail, video_status, *video_updates, prompt, response)

                except Exception as e:
                    err_msg = traceback.format_exc()
                    print(f"[ERROR] show_record_detail failed:\n{err_msg}")
                    return (
                        f'<div style="color:#f44336; padding:12px;"><b>Error loading detail:</b><pre>{err_msg}</pre></div>',
                        "<p style='color:#f44336;'>加载失败</p>",
                        *[empty_video] * _MAX_VIDEO_PLAYERS,
                        "", "",
                    )

            def refresh_llm_tab():
                """Refresh data for current run."""
                state["run"] = load_run(state["run_path"])
                r = state["run"]
                new_choices = [f"iter_{it.iteration} ({it.stage})" for it in r.iterations]
                # 当没有 iter 时，choices 也必须包含 "(no data)"，
                # 否则 gradio 严格校验会抛 'Value not in choices' 错误。
                if not new_choices:
                    new_choices = ["(no data)"]
                    first = "(no data)"
                else:
                    first = new_choices[0]
                records = r.iterations[0].reward_records if r.iterations else []
                return (
                    gr.update(choices=new_choices, value=first),
                    _build_record_table(records),
                )

            llm_iter_dropdown.change(
                fn=load_records_for_iter,
                inputs=llm_iter_dropdown,
                outputs=record_table,
            )

            show_detail_btn.click(
                fn=show_record_detail,
                inputs=[llm_iter_dropdown, record_idx_input],
                outputs=[detail_html, video_status_html,
                         *_video_players,
                         prompt_display, response_display],
            )

            llm_refresh_btn.click(
                fn=refresh_llm_tab,
                outputs=[llm_iter_dropdown, record_table],
            )

        # ─── Tab 7: Rollout Analytics ───
        with gr.Tab("Rollout Analytics"):
            gr.Markdown("### 📊 Rollout 质量分析 (per-iteration)")
            gr.Markdown("分析每轮 rollout 的 reward 分布、成功率、完成率、超时率、空 chain 率、"
                        "LLM response 格式质量、GRPO 组方差、end reason 分布等。")

            analytics_summary = gr.HTML(value=build_analytics_summary_html(run))
            analytics_refresh_btn = gr.Button("🔄 Refresh Analytics", variant="secondary", size="sm")

            gr.Markdown("### Reward 分布趋势")
            analytics_reward_plot = gr.Plot(value=build_reward_trend_chart(run))

            gr.Markdown("### Reward Components 趋势")
            analytics_component_plot = gr.Plot(value=build_component_trend_chart(run))

            gr.Markdown("### LLM Response 质量")
            analytics_response_plot = gr.Plot(value=build_response_quality_chart(run))

            gr.Markdown("### GRPO Group 方差")
            analytics_group_plot = gr.Plot(value=build_group_variance_chart(run))

            gr.Markdown("### End Reason 分布趋势")
            analytics_end_reason_plot = gr.Plot(value=build_end_reason_trend_chart(run))

            gr.Markdown("### 🎯 按人数 (chain 数量) 成功率")
            gr.Markdown("人数 = response 中 chain 的数量（参与英雄数）。"
                        "Success = `end_reason` 包含 `target_killed`。")
            analytics_by_count_plot = gr.Plot(value=build_success_by_chain_count_chart(run))

            gr.Markdown("### ⏱️ 按游戏时间成功率")
            gr.Markdown("游戏时间 = `event_start_frame / 15fps / 60`，每段 2 分钟。")
            analytics_by_time_plot = gr.Plot(value=build_success_by_time_chart(run))

            gr.Markdown("### 🔗 人均链长 vs 成功率")
            gr.Markdown("`avg_chain_len = chain_len / 英雄数`，即每位英雄平均承担的指令条数。"
                        "右图黑色菱形线为 **Pearson 相关系数**，r≈0 说明人均链长与成功率无关，"
                        "r>0 表示人均链越长越成功，r<0 反之。")
            analytics_by_len_plot = gr.Plot(value=build_success_by_avg_chain_len_chart(run))

            def refresh_analytics():
                state["run"] = load_run(state["run_path"])
                r = state["run"]
                return (
                    build_analytics_summary_html(r),
                    build_reward_trend_chart(r),
                    build_component_trend_chart(r),
                    build_response_quality_chart(r),
                    build_group_variance_chart(r),
                    build_end_reason_trend_chart(r),
                    build_success_by_chain_count_chart(r),
                    build_success_by_time_chart(r),
                    build_success_by_avg_chain_len_chart(r),
                )

            analytics_refresh_btn.click(
                fn=refresh_analytics,
                outputs=[
                    analytics_summary,
                    analytics_reward_plot,
                    analytics_component_plot,
                    analytics_response_plot,
                    analytics_group_plot,
                    analytics_end_reason_plot,
                    analytics_by_count_plot,
                    analytics_by_time_plot,
                    analytics_by_len_plot,
                ],
            )

        # ─── Tab 8: GRPO Training ───
        with gr.Tab("GRPO Training"):
            # Search for train_log in common locations
            _search_dirs = [
                root_path,
                root_path / "output",
                Path("/path/to/workspace/runs/adapters"),
                Path.cwd(),
            ]
            _train_log_path, _grpo_data_path, _train_config = find_train_log(_search_dirs)
            _all_train_logs = find_all_train_logs(_search_dirs)

            # 默认：合并所有 iter 的训练历史（如果有 ≥1 个 train_log），否则单文件
            if _all_train_logs:
                _train_entries = load_merged_train_logs(_all_train_logs)
            else:
                _train_entries = _load_train_log(_train_log_path) if _train_log_path else []
            _grpo_samples = _load_grpo_data(_grpo_data_path) if _grpo_data_path else []

            # State for this tab
            train_state = {
                "log_path": _train_log_path,
                "data_path": _grpo_data_path,
                "entries": _train_entries,
                "samples": _grpo_samples,
                "config": _train_config,
                "all_logs": _all_train_logs,
                "merged": True,  # 默认合并视图
            }

            _info_md = (
                f"已发现 **{len(_all_train_logs)}** 个 `train_log.jsonl`（{root_path}）。"
                "默认显示**合并所有 iter** 的连续训练曲线（step 全局累加）。"
                if _all_train_logs
                else "未找到任何 `train_log.jsonl`。可手动在下方输入路径加载。"
            )
            gr.Markdown(_info_md)

            # 视图模式开关
            with gr.Row():
                merged_toggle = gr.Checkbox(
                    value=True,
                    label="合并所有 iter（推荐：看完整 RL loop 训练历史）",
                    interactive=bool(_all_train_logs),
                )

            # Log path input for manual override
            with gr.Row():
                train_log_input = gr.Textbox(
                    value=str(_train_log_path) if _train_log_path else "",
                    label="train_log.jsonl path (单文件模式生效)",
                    scale=4,
                )
                train_load_btn = gr.Button("Load", variant="primary", size="sm", scale=1)
                train_refresh_btn = gr.Button("Refresh", variant="secondary", size="sm", scale=1)

            # Summary
            train_summary_html = gr.HTML(
                value=build_training_summary_html(_train_entries, _train_config)
            )

            # Loss curves
            gr.Markdown("### Loss Curves")
            gr.Markdown(
                "> **关于 GRPO loss 的解读**："
                "advantage 在 group 内做了标准化（均值=0、std=1），因此 `policy_loss = -E[min(ratio·adv, clip(ratio)·adv)]` "
                "本身就**围绕 0 震荡**，单步看到 ±数倍 的跳动属于正常，真正有意义的是粗线 (EMA) 是否平稳。"
                "看训练效果应优先关注下方的 **Reward & Advantage** 与 Rollout 的 **success rate** 曲线，"
                "Loss 三图主要用于诊断：① EMA 是否漂移过远 ② KL Loss 是否爆炸 ③ Clip Fraction 是否过高。"
            )
            train_loss_plot = gr.Plot(value=build_loss_curves(_train_entries))

            # Secondary metrics
            gr.Markdown("### Training Metrics")
            train_metrics_plot = gr.Plot(value=build_metrics_curves(_train_entries))

            # Reward & advantage
            gr.Markdown("### Reward & Advantage")
            train_reward_plot = gr.Plot(value=build_reward_advantage_chart(_train_entries))

            # Policy Entropy（参考 ICLR 2026 "On Entropy Control in LLM-RL Algorithms" arxiv:2509.03493）
            gr.Markdown("### 🌀 Policy Entropy (entropy collapse 监控)")
            gr.Markdown(
                "> **左图 Full Entropy**：response token 上的 `H = -Σ p log p`，全词表（V≈150k）。"
                "**右图 Clamped Entropy (AEnt)**：先取 top-20 logits 重归一化再算熵；"
                "上界为 `log(20) ≈ 3.0`。"
                "**判读**：理想情况下 entropy 缓慢**单调下降**——下降太慢=没在学，"
                "**快速塌到 ≈ 0** = entropy collapse（policy 退化为贪婪），通常伴随 reward 停滞。"
                "Clamped 熵对前 K 个候选间的不确定性更敏感，比 full entropy 更早预警 collapse。"
            )
            train_entropy_plot = gr.Plot(value=build_entropy_chart(_train_entries))

            # Sample browser
            gr.Markdown("### Sample Browser (from grpo_data.jsonl)")
            _SAMPLE_HEADERS = ["idx", "group_id", "reward", "advantage", "prompt (truncated)", "response (truncated)"]
            sample_table = gr.Dataframe(
                value=build_sample_table(_grpo_samples),
                headers=_SAMPLE_HEADERS,
                label="Training Samples",
                interactive=False,
            )

            with gr.Row():
                sample_idx_input = gr.Number(value=0, label="Sample Index", precision=0, minimum=0)
                show_sample_btn = gr.Button("Show Full Sample", variant="primary", size="sm")

            with gr.Accordion("Full Prompt", open=False):
                sample_prompt_display = gr.Code(value="", language=None, label="Prompt")

            with gr.Accordion("Full Response", open=False):
                sample_response_display = gr.Code(value="", language=None, label="Response")

            sample_meta_html = gr.HTML(value="")

            # ─── Callbacks for GRPO Training tab ───

            def _reload_entries():
                """根据当前 merged 状态重载 entries。"""
                if train_state.get("merged") and train_state.get("all_logs"):
                    # 重新扫描以发现新的 iter
                    train_state["all_logs"] = find_all_train_logs(_search_dirs)
                    train_state["entries"] = load_merged_train_logs(train_state["all_logs"])
                else:
                    lp = train_state["log_path"]
                    if lp and Path(lp).is_file():
                        train_state["entries"] = _load_train_log(Path(lp))

            def _refresh_train_data():
                """Reload train log from current path / merged set."""
                _reload_entries()
                entries = train_state["entries"]
                cfg = train_state["config"]
                return (
                    build_training_summary_html(entries, cfg),
                    build_loss_curves(entries),
                    build_metrics_curves(entries),
                    build_reward_advantage_chart(entries),
                    build_entropy_chart(entries),
                )

            def _toggle_merged(use_merged):
                """切换 merged / 单文件模式。"""
                train_state["merged"] = bool(use_merged) and bool(train_state.get("all_logs"))
                _reload_entries()
                entries = train_state["entries"]
                cfg = train_state["config"]
                return (
                    build_training_summary_html(entries, cfg),
                    build_loss_curves(entries),
                    build_metrics_curves(entries),
                    build_reward_advantage_chart(entries),
                    build_entropy_chart(entries),
                )

            def _load_custom_path(path_str):
                """Load from a user-specified path (强制单文件模式)。"""
                p = Path(path_str.strip())
                if p.is_file():
                    train_state["log_path"] = p
                    train_state["merged"] = False
                    train_state["entries"] = _load_train_log(p)
                    # Try config.json in same dir
                    cfg_path = p.parent / "config.json"
                    if cfg_path.is_file():
                        try:
                            train_state["config"] = json.loads(cfg_path.read_text(encoding="utf-8"))
                        except (json.JSONDecodeError, OSError):
                            pass
                    # Try grpo_data.jsonl
                    gd = p.parent / "grpo_data.jsonl"
                    if gd.is_file():
                        train_state["data_path"] = gd
                        train_state["samples"] = _load_grpo_data(gd)
                entries = train_state["entries"]
                cfg = train_state["config"]
                samples = train_state["samples"]
                return (
                    build_training_summary_html(entries, cfg),
                    build_loss_curves(entries),
                    build_metrics_curves(entries),
                    build_reward_advantage_chart(entries),
                    build_entropy_chart(entries),
                    build_sample_table(samples),
                )

            def _show_sample(idx):
                """Show full prompt/response for a sample."""
                samples = train_state["samples"]
                idx = int(idx)
                if idx < 0 or idx >= len(samples):
                    return "", "", "<p style='color:#999;'>Invalid index</p>"
                s = samples[idx]
                meta_html = f"""
                <div style="font-family: sans-serif; padding: 8px; font-size: 13px;">
                    <b>Group:</b> {s.get('group_id', '')} |
                    <b>Reward:</b> {s.get('reward', 0):.4f} |
                    <b>Advantage:</b> {s.get('advantage', 0):.4f}
                </div>
                """
                return s.get("prompt", ""), s.get("response", ""), meta_html

            train_refresh_btn.click(
                fn=_refresh_train_data,
                outputs=[train_summary_html, train_loss_plot, train_metrics_plot,
                         train_reward_plot, train_entropy_plot],
            )

            merged_toggle.change(
                fn=_toggle_merged,
                inputs=merged_toggle,
                outputs=[train_summary_html, train_loss_plot, train_metrics_plot,
                         train_reward_plot, train_entropy_plot],
            )

            train_load_btn.click(
                fn=_load_custom_path,
                inputs=train_log_input,
                outputs=[train_summary_html, train_loss_plot, train_metrics_plot,
                         train_reward_plot, train_entropy_plot, sample_table],
            )

            show_sample_btn.click(
                fn=_show_sample,
                inputs=sample_idx_input,
                outputs=[sample_prompt_display, sample_response_display, sample_meta_html],
            )

        # ─── Multi-run switching callback ───
        if multi_run:
            def switch_run(run_name):
                for rid, rpath in run_list:
                    if rid == run_name:
                        state["run_path"] = rpath
                        state["run"] = load_run(rpath)
                        break
                r = state["run"]
                new_iter_choices = [f"iter_{it.iteration} ({it.stage})" for it in r.iterations]
                # 当没有 iter 时，choices 中必须包含被设置的 value，
                # 否则 gradio 严格校验会抛 'Value not in choices' 错误。
                _iter_choices_safe = new_iter_choices if new_iter_choices else ["(no data)"]
                _iter_first_value = new_iter_choices[0] if new_iter_choices else "(no data)"
                overview = build_overview(r)
                reward = build_reward_chart(r)
                kill_summary = build_kill_rate_summary_html(r)
                kill_chart = build_kill_rate_chart(r)
                infra = build_infra_overview(r)
                # Analytics tab
                a_summary = build_analytics_summary_html(r)
                a_reward = build_reward_trend_chart(r)
                a_component = build_component_trend_chart(r)
                a_response = build_response_quality_chart(r)
                a_group = build_group_variance_chart(r)
                a_end_reason = build_end_reason_trend_chart(r)
                a_by_count = build_success_by_chain_count_chart(r)
                a_by_time = build_success_by_time_chart(r)
                a_by_len = build_success_by_avg_chain_len_chart(r)
                # LLM tab records
                records = r.iterations[0].reward_records if r.iterations else []
                return (
                    overview,
                    reward,
                    kill_summary,
                    kill_chart,
                    infra,
                    gr.update(choices=_iter_choices_safe, value=_iter_first_value),
                    gr.update(choices=_iter_choices_safe, value=_iter_first_value),
                    _build_record_table(records),
                    a_summary,
                    a_reward,
                    a_component,
                    a_response,
                    a_group,
                    a_end_reason,
                    a_by_count,
                    a_by_time,
                    a_by_len,
                )

            switch_outputs = [
                overview_html,
                reward_plot,
                kill_rate_summary,
                kill_rate_plot,
                infra_html,
            ]
            if iter_choices:
                switch_outputs.append(iter_dropdown)
            else:
                # Need a placeholder; create hidden component
                switch_outputs.append(gr.Dropdown(visible=False))
            switch_outputs.append(llm_iter_dropdown)
            switch_outputs.append(record_table)
            # Analytics tab outputs
            switch_outputs.append(analytics_summary)
            switch_outputs.append(analytics_reward_plot)
            switch_outputs.append(analytics_component_plot)
            switch_outputs.append(analytics_response_plot)
            switch_outputs.append(analytics_group_plot)
            switch_outputs.append(analytics_end_reason_plot)
            switch_outputs.append(analytics_by_count_plot)
            switch_outputs.append(analytics_by_time_plot)
            switch_outputs.append(analytics_by_len_plot)

            run_selector.change(
                fn=switch_run,
                inputs=run_selector,
                outputs=switch_outputs,
            )

            def reload_runs():
                nonlocal run_list, run_choices
                run_list = load_run_list(root_path)
                run_choices = [rid for rid, _ in run_list]
                return gr.update(choices=run_choices, value=run_choices[0] if run_choices else "")

            run_refresh_btn.click(fn=reload_runs, outputs=run_selector)

    return app
