"""Reward 计算器抽象基类与 Stub 实现。

设计要点：
- ``compute(traj) -> RewardResult`` 签名固定，供 GRPO 数据流上下游依赖。
- 任何真实实现（公式版本、超参解析、phi(s) 特征等）都通过子类完成；
  本仓库本期不实现具体公式。
- 通过配置项 ``REWARD_CALCULATOR_CLASS`` 切换实现，无需改动上下游。
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from .types import PlanTrajectory, RewardResult


class RewardCalculator(ABC):
    """Reward 计算器抽象基类。

    实现者注意：
    - ``compute`` 必须是无副作用的（不写盘、不发请求）；
      所有 IO 由 ``runner.py`` 统一处理。
    - 异常应原样抛出，由 ``runner.py`` 捕获并写入 ``reward_failures.jsonl``。
    """

    @abstractmethod
    def compute(self, traj: PlanTrajectory) -> RewardResult:
        """对一个 plan 轨迹计算 reward。"""
        raise NotImplementedError


class StubRewardCalculator(RewardCalculator):
    """本期默认 Stub 实现：返回全零 reward。

    用途：
    - 验证整条 ``rollout → reward → train → hotswap`` 管线连通性；
    - 在用户提供真实公式实现前作为占位，保证训练流程不报错（GRPO
      在全零 reward 下不会产生有效梯度，但管线可跑通）。
    """

    META_NOTE: str = "stub, awaiting real implementation"

    def compute(self, traj: PlanTrajectory) -> RewardResult:
        # 故意忽略 traj 内容，只做"接口存在性"演示。
        return RewardResult(
            total=0.0,
            components={},
            meta={
                "note": self.META_NOTE,
                "calculator": "StubRewardCalculator",
                "episode_id": traj.episode_id,
                "event_id": traj.event_id,
                "frame_no": traj.frame_no,
            },
        )
