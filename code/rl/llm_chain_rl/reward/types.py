"""Reward 数据契约（仅定义，不做语义计算）。

字段语义详见 ``docs/interfaces.md`` 中"PlanTrajectory / RewardResult"条目。
本期所有字段仅作数据传递，不在此处对内容进行校验或计算。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


# ---------------------------------------------------------------------
# Sub-task 与轨迹要素
# ---------------------------------------------------------------------


@dataclass
class Subtask:
    """LLM 输出链中的单个子任务。

    字段:
        kind: sub-task 类型（如 "推塔"、"主动攻击"、"wait_entity" 等）。
        weight: LLM 给定的重要性权重 w_i。
        text: 原始文本（保留 LLM 原文，便于 reward 公式追溯）。
        extra: 其他附加字段（target、参数等），保持松散结构。
    """

    kind: str = ""
    weight: float = 0.0
    text: str = ""
    extra: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SubtaskOutcome:
    """子任务执行结果。

    字段:
        subtask_index: 该 outcome 对应的 sub-task 在 chain 中的下标。
        completed: 是否完成（c_i）。
        elapsed_s: 实际耗时（t_i，秒）。
        deadlock_durations_s: 该 sub-task 期间的 deadlock 事件时长列表 {d_j}。
        extra: 其他元信息（异常原因、终止帧号等）。
    """

    subtask_index: int = -1
    completed: bool = False
    elapsed_s: float = 0.0
    deadlock_durations_s: List[float] = field(default_factory=list)
    extra: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ACDEvent:
    """ACD（重规划/纠错）触发事件。

    字段:
        relative_t: 相对 plan 起点的相对时间戳 ρ_k，归一化到 [0, 1] 区间。
        kind: 事件类型（"acd_trigger" / "replan" 等）。
        extra: 调试信息。
    """

    relative_t: float = 0.0
    kind: str = ""
    extra: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------
# 主体数据类
# ---------------------------------------------------------------------


@dataclass
class PlanTrajectory:
    """一个事件 plan 的完整执行轨迹（reward 阶段的输入单元）。

    所有字段均为可选默认值，便于后续 ``TrajectoryLoader`` 填充时按需赋值。
    """

    # 标识
    episode_id: str = ""
    event_id: str = ""
    frame_no: int = 0

    # LLM 原始 IO（驱动 GRPO）
    prompt: str = ""
    response: str = ""

    # LLM 输出的链：hero_name -> [Subtask, ...]
    chain: Dict[str, List[Subtask]] = field(default_factory=dict)

    # 执行轨迹要素
    subtask_outcomes: List[SubtaskOutcome] = field(default_factory=list)
    acd_events: List[ACDEvent] = field(default_factory=list)

    # plan 起止状态特征（具体语义在 reward 公式实现侧定义）
    phi_features_start: Dict[str, Any] = field(default_factory=dict)
    phi_features_end: Dict[str, Any] = field(default_factory=dict)

    # JSON schema 校验结果
    schema_valid: bool = True
    schema_errors: List[Any] = field(default_factory=list)

    # 自由扩展位（不参与 reward 公式，仅供调试/落盘）
    extra: Dict[str, Any] = field(default_factory=dict)


@dataclass
class RewardResult:
    """Reward 计算结果。

    Attributes:
        total: 标量总 reward（GRPO 直接消费）。
        components: 各分量明细，用于 TensorBoard / 排查。
        meta: 辅助信息（calculator 版本、stub 标记等）。
    """

    total: float = 0.0
    components: Dict[str, float] = field(default_factory=dict)
    meta: Dict[str, Any] = field(default_factory=dict)
