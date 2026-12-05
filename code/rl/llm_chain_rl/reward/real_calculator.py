"""真实 Reward 计算器。

基于 actions.json 中的真实执行数据计算六分量加权和奖励：
- R_completion：动作真实完成率（基于 final_state）
- R_efficiency：LLM 响应效率（latency + token 效率）
- R_deadlock：超时/死锁惩罚
- R_acd：重规划频率惩罚（被 SUPERSEDED 的动作）
- R_phi：战术态势评估（己方优势度）
- R_schema：格式合规性

总 reward = Σ λ_i * R_i
"""

from __future__ import annotations

import logging
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from .calculator import RewardCalculator
from .types import PlanTrajectory, RewardResult

_logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------
# 超参配置
# ---------------------------------------------------------------------

@dataclass
class RewardHyperParams:
    """Reward 计算超参数。"""

    # 各分量权重 λ
    lambda_completion: float = 0.35
    lambda_efficiency: float = 0.20
    lambda_deadlock: float = 0.15
    lambda_acd: float = 0.10
    lambda_phi: float = 0.10
    lambda_schema: float = 0.10

    # efficiency 参考值
    latency_ref: float = 1.5  # 参考 latency（秒），低于此值视为高效
    token_ref: float = 150.0  # 参考 token 数，低于此值视为精炼

    # deadlock 参考值
    timeout_penalty_per_action: float = 0.3  # 每个 timeout 动作的惩罚

    # ACD 重规划参考值
    k_ref: int = 3  # ACD 事件参考值

    # phi 战术态势参考值
    advantage_ref: float = 2.0  # 人数/脆弱度优势参考值

    # schema 惩罚
    schema_penalty: float = -1.0

    # 后续 chain 折扣因子
    successor_chain_gamma: float = 0.5

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "RewardHyperParams":
        """从字典加载超参。"""
        params = cls()
        for key, value in d.items():
            if hasattr(params, key):
                current = getattr(params, key)
                if isinstance(current, dict) and isinstance(value, dict):
                    current.update(value)
                    setattr(params, key, current)
                else:
                    setattr(params, key, type(current)(value))
        return params

    @classmethod
    def from_yaml(cls, yaml_path: str) -> "RewardHyperParams":
        """从 YAML 文件加载超参。

        Args:
            yaml_path: YAML 配置文件路径

        Returns:
            RewardHyperParams 实例
        """
        import yaml

        path = Path(yaml_path)
        if not path.exists():
            _logger.warning("reward 配置文件不存在: %s，使用默认值", yaml_path)
            return cls()

        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}

        _logger.info("从 YAML 加载 reward 超参: %s", yaml_path)
        return cls.from_dict(data)

    @classmethod
    def load(cls, config_path: Optional[str] = None) -> "RewardHyperParams":
        """加载超参，优先级：显式路径 > 环境变量 > 默认值。

        Args:
            config_path: 显式指定的 YAML 路径（优先级最高）

        Returns:
            RewardHyperParams 实例
        """
        # 1. 显式路径
        if config_path:
            return cls.from_yaml(config_path)

        # 2. 环境变量
        env_path = os.environ.get("REWARD_CONFIG_PATH")
        if env_path:
            return cls.from_yaml(env_path)

        # 3. 默认配置文件（与本模块同目录）
        default_path = Path(__file__).parent / "reward_config.yaml"
        if default_path.exists():
            return cls.from_yaml(str(default_path))

        # 4. 硬编码默认值
        return cls()


# ---------------------------------------------------------------------
# 真实 Reward 计算器
# ---------------------------------------------------------------------

class RealRewardCalculator(RewardCalculator):
    """六分量加权和 Reward 计算器。

    R_total = λ_completion * R_completion
            + λ_efficiency * R_efficiency
            + λ_deadlock * R_deadlock
            + λ_acd * R_acd
            + λ_phi * R_phi
            + λ_schema * R_schema

    各分量取值范围 [-1, 1]，总 reward 范围约 [-1, 1]。
    """

    def __init__(self, params: Optional[RewardHyperParams] = None) -> None:
        self._params = params or RewardHyperParams()

    @property
    def params(self) -> RewardHyperParams:
        return self._params

    def compute(self, traj: PlanTrajectory) -> RewardResult:
        """计算六分量加权和 reward。"""
        p = self._params

        # 计算各分量
        r_completion = self._compute_completion(traj)
        r_efficiency = self._compute_efficiency(traj)
        r_deadlock = self._compute_deadlock(traj)
        r_acd = self._compute_acd(traj)
        r_phi = self._compute_phi(traj)
        r_schema = self._compute_schema(traj)

        # 加权求和
        total = (
            p.lambda_completion * r_completion
            + p.lambda_efficiency * r_efficiency
            + p.lambda_deadlock * r_deadlock
            + p.lambda_acd * r_acd
            + p.lambda_phi * r_phi
            + p.lambda_schema * r_schema
        )

        components = {
            "completion": r_completion,
            "efficiency": r_efficiency,
            "deadlock": r_deadlock,
            "acd": r_acd,
            "phi": r_phi,
            "schema": r_schema,
        }

        return RewardResult(
            total=round(total, 6),
            components={k: round(v, 6) for k, v in components.items()},
            meta={
                "calculator": "RealRewardCalculator",
                "episode_id": traj.episode_id,
                "event_id": traj.event_id,
                "frame_no": traj.frame_no,
                "n_subtasks": len(traj.subtask_outcomes),
                "n_acd_events": len(traj.acd_events),
            },
        )

    # ------------------------------------------------------------------
    # 分量计算
    # ------------------------------------------------------------------

    def _compute_completion(self, traj: PlanTrajectory) -> float:
        """R_completion：动作真实完成率。

        基于 subtask_outcomes 中的 completed 字段（来自 actions.json 的 final_state）：
        - completed=True (finish) → 1.0
        - completed=False but final_state=rejected_by_llm (reject 决策) → 0.0 (中性，reject 不惩罚)
        - completed=False (pending/reject/superseded) → 0.0

        对于 reject 决策（LLM 主动拒绝事件），给予中性 reward (0.0)。
        对于 accept 决策，用真实完成率映射到 [-1, 1]。
        """
        outcomes = traj.subtask_outcomes
        if not outcomes:
            return 0.0

        # 检查是否为 reject 决策
        meta = traj.extra.get("event_meta", {})
        decision = (meta.get("decision", "") or "").lower()
        if decision == "reject":
            # reject 决策：不惩罚也不奖励（中性）
            return 0.0

        # accept 决策：基于真实执行完成率
        n_total = len(outcomes)
        n_done = sum(1 for o in outcomes if o.completed)

        # 也检查 extra 中的 final_state（如果有的话）
        # pending 状态的动作视为"未执行"
        if n_total == 0:
            return 0.0

        rate = n_done / n_total
        # 映射到 [-1, 1]: 0% → -1, 50% → 0, 100% → 1
        return 2.0 * rate - 1.0

    def _compute_efficiency(self, traj: PlanTrajectory) -> float:
        """R_efficiency：LLM 响应效率。

        两个子信号：
        1. 延迟效率: latency_ref / max(latency_sec, 0.1) - 1.0
        2. Token 效率: 1 - json_token_count / token_ref

        组合后归一化到 [-1, 1]。
        无 latency 数据时返回 0（中性）。
        """
        p = self._params
        latency_sec = traj.extra.get("latency_sec", 0.0) or 0.0
        token_count = traj.extra.get("json_token_count", 0) or 0

        if latency_sec <= 0 and token_count <= 0:
            return 0.0

        score = 0.0
        n_signals = 0

        if latency_sec > 0:
            # 低 latency → 高分; latency_ref 以下满分
            latency_ratio = p.latency_ref / max(latency_sec, 0.1)
            latency_score = min(latency_ratio - 1.0, 1.0)  # cap at 1.0
            latency_score = max(latency_score, -1.0)
            score += latency_score
            n_signals += 1

        if token_count > 0:
            # 少 token → 高分
            token_ratio = token_count / p.token_ref
            token_score = 1.0 - token_ratio  # 低于 ref → 正, 高于 → 负
            token_score = max(-1.0, min(1.0, token_score))
            score += token_score
            n_signals += 1

        return score / max(n_signals, 1)

    def _compute_deadlock(self, traj: PlanTrajectory) -> float:
        """R_deadlock：超时/死锁惩罚。

        基于 subtask_outcomes 中有 deadlock_durations_s 的动作比例。
        无死锁 → 0（中性），有死锁 → 负值。
        结果 clamp 到 [-1, 0]。
        """
        outcomes = traj.subtask_outcomes
        if not outcomes:
            return 0.0

        n_timeout = 0
        for o in outcomes:
            if o.deadlock_durations_s:
                n_timeout += 1

        if n_timeout == 0:
            return 0.0

        p = self._params
        # 每个 timeout 动作产生固定惩罚
        penalty = n_timeout * p.timeout_penalty_per_action
        return max(-1.0, -penalty)

    def _compute_acd(self, traj: PlanTrajectory) -> float:
        """R_acd：重规划频率惩罚。

        基于 acd_events 数量（被 SUPERSEDED 的动作数）。
        无重规划 → 0，重规划次数达到 K_ref → -1。
        """
        k = len(traj.acd_events)
        if k == 0:
            return 0.0

        k_ref = max(self._params.k_ref, 1)
        return -min(k / k_ref, 1.0)

    def _compute_phi(self, traj: PlanTrajectory) -> float:
        """R_phi：战术态势评估。

        基于 phi_features 中的 advantage 值：
        - advantage = (my_count / enemy_count) * (1 - target_hp)
        - 高 advantage 的 accept → 正向（抓住好机会）
        - 低 advantage 的 reject → 正向（明智拒绝）
        - 高 advantage 的 reject → 负向（错过机会）
        - 低 advantage 的 accept → 负向（冒险决策）

        无 event_params 数据时返回 0（中性）。
        """
        phi_end = traj.phi_features_end
        if not phi_end:
            return 0.0

        advantage = phi_end.get("advantage")
        if advantage is None:
            return 0.0

        # 获取 decision
        meta = traj.extra.get("event_meta", {})
        decision = (meta.get("decision", "") or "").lower()

        p = self._params
        # 归一化 advantage 到 [0, 1] 区间
        norm_adv = min(float(advantage) / p.advantage_ref, 1.0)

        if decision == "accept":
            # accept: 高 advantage → 正向（好决策），低 advantage → 负向（冒险）
            return 2.0 * norm_adv - 1.0
        elif decision == "reject":
            # reject: 低 advantage → 正向（明智），高 advantage → 负向（错过）
            return 1.0 - 2.0 * norm_adv
        else:
            return 0.0

    def _compute_schema(self, traj: PlanTrajectory) -> float:
        """R_schema：格式合规性。

        schema_valid=True → 0（中性，不额外奖励）
        schema_valid=False → schema_penalty（负值惩罚）
        parse_failed → 更重的惩罚
        """
        meta = traj.extra.get("event_meta", {})
        if meta.get("parse_failed"):
            return max(-1.0, self._params.schema_penalty)

        if traj.schema_valid:
            return 0.0
        return max(-1.0, self._params.schema_penalty)
