"""
IPC Metrics Calculator
基于事件执行状态的新指标体系（替换旧 FV 指标）。

指标说明：
    - replan_count    : 事件内重规划（Module 1 重新推理）触发次数 ↓
    - total_steps     : 事件内完成的 IPC step 步数
    - event_completed : 事件是否成功完成（1/0）↑
    - deadlock_count  : 事件内检测到的死锁次数 ↓
    - llm_call_count  : 事件内 LLM 实际调用总次数（整数）

非指标字段（仅用于调试）：
    - task_chain_details : 每个 Agent 的任务链详细信息列表
"""
from typing import List, Dict, Any, Optional


class IPCMetrics:
    """
    IPC 指标计算器。

    计算单次事件的核心指标，并支持多事件聚合与可视化。
    """

    def __init__(self, num_agents: int = 1, **kwargs):
        """
        Args:
            num_agents: Agent 数量（保留参数，向后兼容）。
            **kwargs  : 忽略旧参数（如 delta）。
        """
        self.num_agents = num_agents

    def compute_episode_metrics(
        self,
        replan_count: int = 0,
        total_steps: int = 0,
        event_completed: bool = False,
        deadlock_count: int = 0,
        llm_call_count: int = 0,
        task_chain_details: Optional[List[Any]] = None,
        # 通用指标（所有 agent 都有）
        completion_steps: int = 0,          # 完成所需步数（从开始到完成）
        movement_steps: int = 0,            # 移动步数（不是 stay 的步数总数）
        completion_time: float = 0.0,       # 完成耗时（秒）
        # 事件相关指标
        events_triggered: int = 0,          # 触发的动态事件总数
        events_affected_steps: int = 0,     # 被事件影响的步数
        # 事件触发重规划指标（可选，仅 --event_replan 启用时传入）
        event_replan_count: Optional[int] = None,
        event_replan_success_count: Optional[int] = None,
        event_replan_fail_count: Optional[int] = None,
        **kwargs,  # 忽略旧参数（feasibility_log、correction_history 等）
    ) -> Dict[str, Any]:
        """
        计算单次事件的指标。包含通用指标（所有 agent）+ IPC 专有指标 + 事件相关指标。

        ===== 通用指标 =====
        Args:
            completion_steps       : 完成所需步数（从开始到完成）。↓ 越少越好
            movement_steps         : 移动步数（不是 stay 的步数总数）。↓ 越少越好
            completion_time        : 完成耗时（秒）。↓ 越少越好

        ===== IPC 专有指标 =====
            replan_count       : 事件内重规划触发次数。↓
            total_steps        : 事件内完成的 IPC step 步数（= completion_steps）。
            event_completed    : 事件是否成功完成。↑
            deadlock_count     : 事件内检测到的死锁次数。↓
            llm_call_count     : 事件内 LLM 实际调用总次数。↓

        ===== 事件相关指标 =====
            events_triggered       : 触发的动态事件总数。
            events_affected_steps   : 被事件影响的步数。

        ===== 调试字段 =====
            task_chain_details : 每个 Agent 的任务链详细信息（调试用，不纳入指标）。
            **kwargs           : 忽略旧参数，保持向后兼容。

        Returns:
            包含通用指标 + IPC 指标 + 事件指标 + task_chain_details 的字典。
        """
        result = {
            # ===== 通用指标 =====
            "completion_steps": int(completion_steps),
            "movement_steps": int(movement_steps),
            "completion_time": float(completion_time),
            
            # ===== IPC 专有指标 =====
            "replan_count": int(replan_count),
            "total_steps": int(total_steps),
            "event_completed": 1 if event_completed else 0,
            "deadlock_count": int(deadlock_count),
            "llm_call_count": int(llm_call_count),
            
            # ===== 事件相关指标 =====
            "events_triggered": int(events_triggered),
            "events_affected_steps": int(events_affected_steps),
            
            # 非指标字段：任务链详细信息（调试用）
            "task_chain_details": task_chain_details if task_chain_details is not None else [],
        }
        # ===== 事件触发重规划指标（可选）=====
        if event_replan_count is not None:
            result["event_replan_count"] = int(event_replan_count)
        if event_replan_success_count is not None:
            result["event_replan_success_count"] = int(event_replan_success_count)
        if event_replan_fail_count is not None:
            result["event_replan_fail_count"] = int(event_replan_fail_count)
        return result

    @staticmethod
    def aggregate_episodes(episode_metrics_list: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        聚合多个事件的指标（均值 ± 标准差）。

        仅对数值型指标计算统计量，跳过 task_chain_details 等非数值字段。

        Args:
            episode_metrics_list: 多个事件的指标字典列表。

        Returns:
            聚合后的指标字典（每个数值指标含 _mean / _std / _n 三个子字段）。
        """
        import numpy as np

        if not episode_metrics_list:
            return {}

        # 数值型指标字段（固定列表，不包含 task_chain_details）
        numeric_keys = [
            # 通用指标
            "completion_steps", "movement_steps", "completion_time",
            # IPC 专有指标
            "replan_count", "total_steps", "event_completed",
            "deadlock_count", "llm_call_count",
            # 事件相关指标
            "events_triggered", "events_affected_steps",
        ]

        agg = {}
        for key in numeric_keys:
            values = [
                m[key] for m in episode_metrics_list
                if key in m and isinstance(m[key], (int, float)) and m[key] is not None
            ]
            if values:
                agg[f"{key}_mean"] = float(np.mean(values))
                agg[f"{key}_std"] = float(np.std(values))
                agg[f"{key}_n"] = len(values)

        return agg

    @staticmethod
    def plot_distributions(
        episode_metrics_list: List[Dict[str, Any]],
        save_dir: str = ".",
        show: bool = False,
    ) -> None:
        """
        生成三类可视化分布图（直方图）。

        图表：
            1. 重规划分布图（replan_count）
            2. 死锁分布图（deadlock_count）
            3. LLM 调用次数分布图（llm_call_count）

        每张图标注均值（mean）和标准差（std）。

        Args:
            episode_metrics_list: 多个事件的指标字典列表。
            save_dir            : 图表保存目录（默认当前目录）。
            show                : 是否调用 plt.show() 显示图表（默认 False）。
        """
        import os
        import numpy as np
        import matplotlib
        matplotlib.use("Agg")  # 无头环境兼容
        import matplotlib.pyplot as plt

        if not episode_metrics_list:
            print("[IPCMetrics] WARNING: episode_metrics_list 为空，跳过可视化生成。")
            return

        os.makedirs(save_dir, exist_ok=True)

        plot_configs = [
            ("replan_count",   "重规划次数分布",       "replan_count",   "replan_distribution.png"),
            ("deadlock_count", "死锁次数分布",         "deadlock_count", "deadlock_distribution.png"),
            ("llm_call_count", "LLM 调用次数分布",     "llm_call_count", "llm_call_distribution.png"),
        ]

        for key, title, xlabel, filename in plot_configs:
            values = [
                m[key] for m in episode_metrics_list
                if key in m and isinstance(m[key], (int, float))
            ]
            if not values:
                print(f"[IPCMetrics] WARNING: 字段 '{key}' 无有效数据，跳过该图表。")
                continue

            arr = np.array(values)
            mean_val = float(np.mean(arr))
            std_val = float(np.std(arr))

            fig, ax = plt.subplots(figsize=(7, 4))
            ax.hist(arr, bins=max(1, len(set(arr))), color="#4C72B0", edgecolor="white", alpha=0.85)
            ax.axvline(mean_val, color="#DD4444", linestyle="--", linewidth=1.5,
                       label=f"均值 = {mean_val:.2f}")
            ax.set_title(f"{title}\n(mean={mean_val:.2f}, std={std_val:.2f}, n={len(arr)})",
                         fontsize=12)
            ax.set_xlabel(xlabel, fontsize=11)
            ax.set_ylabel("事件数量", fontsize=11)
            ax.legend(fontsize=10)
            plt.tight_layout()

            save_path = os.path.join(save_dir, filename)
            fig.savefig(save_path, dpi=120)
            plt.close(fig)
            print(f"[IPCMetrics] 已保存分布图: {save_path}")

        if show:
            plt.show()
