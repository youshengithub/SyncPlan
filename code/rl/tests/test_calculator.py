"""Tests for RewardCalculator abstract base & StubRewardCalculator."""

import inspect

import pytest

from llm_chain_rl.reward.calculator import RewardCalculator, StubRewardCalculator
from llm_chain_rl.reward.factory import build_reward_calculator
from llm_chain_rl.reward.types import (
    ACDEvent,
    PlanTrajectory,
    RewardResult,
    Subtask,
    SubtaskOutcome,
)


def test_reward_calculator_is_abstract():
    """The base class must not be instantiable."""
    with pytest.raises(TypeError):
        RewardCalculator()  # type: ignore[abstract]


def test_reward_calculator_signature_stable():
    """``compute(traj) -> RewardResult`` must be the only abstract method."""
    sig = inspect.signature(RewardCalculator.compute)
    params = list(sig.parameters)
    assert params == ["self", "traj"], (
        f"RewardCalculator.compute params changed: {params!r}"
    )


def _build_full_trajectory() -> PlanTrajectory:
    return PlanTrajectory(
        episode_id="ep_001",
        event_id="evt_42",
        frame_no=12345,
        prompt="<sys>...<user>...",
        response="<chain>...</chain>",
        chain={
            "hero_a": [
                Subtask(kind="推塔", weight=1.0, text="推中路一塔"),
                Subtask(kind="主动攻击", weight=0.5, text="集火脆皮"),
            ],
        },
        subtask_outcomes=[
            SubtaskOutcome(subtask_index=0, completed=True, elapsed_s=12.3),
            SubtaskOutcome(
                subtask_index=1, completed=False, elapsed_s=20.0,
                deadlock_durations_s=[3.5, 1.0],
            ),
        ],
        acd_events=[ACDEvent(relative_t=0.4, kind="acd_trigger")],
        phi_features_start={"gold_diff": -100},
        phi_features_end={"gold_diff": 250},
        schema_valid=True,
        schema_errors=[],
    )


def test_stub_returns_zero_total_and_empty_components():
    calc = StubRewardCalculator()
    res = calc.compute(_build_full_trajectory())
    assert isinstance(res, RewardResult)
    assert res.total == 0.0
    assert res.components == {}
    assert isinstance(res.meta, dict)
    assert res.meta.get("note") == StubRewardCalculator.META_NOTE
    assert res.meta.get("calculator") == "StubRewardCalculator"
    assert res.meta.get("episode_id") == "ep_001"
    assert res.meta.get("event_id") == "evt_42"
    assert res.meta.get("frame_no") == 12345


def test_stub_handles_minimal_trajectory():
    calc = StubRewardCalculator()
    res = calc.compute(PlanTrajectory())
    assert res.total == 0.0
    assert res.components == {}
    assert res.meta["calculator"] == "StubRewardCalculator"


def test_factory_returns_stub_by_default():
    obj = build_reward_calculator(
        "llm_chain_rl.reward.calculator.StubRewardCalculator"
    )
    assert isinstance(obj, StubRewardCalculator)


def test_factory_rejects_non_subclass():
    with pytest.raises(TypeError):
        build_reward_calculator("builtins.dict")
