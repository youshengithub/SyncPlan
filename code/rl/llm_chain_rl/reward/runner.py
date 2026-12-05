"""Reward 阶段批量调度。

输入：``runs/<run_id>/iter_<k>/episodes/`` 根目录。
输出：
- ``runs/<run_id>/iter_<k>/reward/reward_records.jsonl``
- ``runs/<run_id>/iter_<k>/reward/reward_failures.jsonl``
- ``runs/<run_id>/iter_<k>/reward/summary.json``
- ``runs/<run_id>/tb/`` 下追加该 iteration 的 reward 曲线点

异常处理策略（需求 4.6）：单条 ``compute`` 抛异常 → 写入 failures，
不阻塞其他条目。
"""

from __future__ import annotations

import json
import logging
import time
import traceback
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..reward.calculator import RewardCalculator
from ..reward.factory import build_reward_calculator
from ..reward.types import PlanTrajectory, RewardResult
from ..trajectory.loader import TrajectoryLoader
from ..utils.atomic import append_jsonl, atomic_write_json

_logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------
# TensorBoard 写入（失败时降级为 no-op，不阻塞 reward 阶段）
# ---------------------------------------------------------------------


class _TBWriter:
    """对 ``torch.utils.tensorboard.SummaryWriter`` 的薄封装。

    如果 tensorboard 不可用（例如开发机本地校验时），降级为 no-op。
    """

    def __init__(self, log_dir: Path):
        self.log_dir = Path(log_dir)
        self._impl = None
        try:
            from torch.utils.tensorboard import SummaryWriter  # type: ignore

            self.log_dir.mkdir(parents=True, exist_ok=True)
            self._impl = SummaryWriter(log_dir=str(self.log_dir))
        except Exception as exc:  # pragma: no cover
            _logger.warning(
                "[reward.runner] TensorBoard 不可用，跳过曲线写入: %s", exc,
            )
            self._impl = None

    def add_scalar(self, tag: str, value: float, step: int) -> None:
        if self._impl is None:
            return
        try:
            self._impl.add_scalar(tag, value, global_step=step)
        except Exception as exc:  # pragma: no cover
            _logger.warning("[reward.runner] add_scalar 失败 tag=%s: %s", tag, exc)

    def close(self) -> None:
        if self._impl is None:
            return
        try:
            self._impl.flush()
            self._impl.close()
        except Exception:  # pragma: no cover
            pass


# ---------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------


def run_reward_phase(
    iter_dir: Path,
    *,
    tb_log_dir: Optional[Path] = None,
    iteration_index: int = 0,
    calculator: Optional[RewardCalculator] = None,
) -> Dict[str, Any]:
    """对一个 iteration 的 episodes 目录跑 reward 计算并落盘。

    Args:
        iter_dir: ``runs/<run_id>/iter_<k>/`` 路径。
        tb_log_dir: TensorBoard 日志目录；为 None 时跳过写入。
        iteration_index: 当前 iteration 序号（用于 TB step）。
        calculator: 注入测试用 calculator；为 None 时使用配置工厂构造。

    Returns:
        summary dict（同时也写入 ``reward/summary.json``）。
    """
    iter_dir = Path(iter_dir)
    episodes_root = iter_dir / "episodes"
    reward_root = iter_dir / "reward"
    reward_root.mkdir(parents=True, exist_ok=True)

    records_path = reward_root / "reward_records.jsonl"
    failures_path = reward_root / "reward_failures.jsonl"
    summary_path = reward_root / "summary.json"

    # 重置历史 records（同一 iteration 重跑时避免追加污染）
    for p in (records_path, failures_path):
        if p.exists():
            p.unlink()

    calc: RewardCalculator = calculator or build_reward_calculator()
    loader = TrajectoryLoader(episodes_root)

    tb = _TBWriter(tb_log_dir) if tb_log_dir is not None else None

    n_ok = 0
    n_fail = 0
    total_sum = 0.0
    components_sum: Dict[str, float] = defaultdict(float)
    components_n: Dict[str, int] = defaultdict(int)

    started_at = time.time()

    for traj in loader:
        try:
            res: RewardResult = calc.compute(traj)
            _write_record(records_path, traj, res)
            n_ok += 1
            total_sum += float(res.total)
            for k, v in (res.components or {}).items():
                try:
                    components_sum[k] += float(v)
                    components_n[k] += 1
                except (TypeError, ValueError):
                    continue
        except Exception as exc:
            n_fail += 1
            _write_failure(failures_path, traj, exc)
            _logger.warning(
                "[reward.runner] compute 失败 episode=%s event=%s frame=%s: %s",
                traj.episode_id, traj.event_id, traj.frame_no, exc,
            )

    elapsed = time.time() - started_at

    avg_total = (total_sum / n_ok) if n_ok > 0 else 0.0
    components_mean: Dict[str, float] = {
        k: (components_sum[k] / components_n[k]) for k in components_sum
    }

    summary: Dict[str, Any] = {
        "iter_dir": str(iter_dir),
        "n_records": n_ok,
        "n_failures": n_fail,
        "avg_total": avg_total,
        "components_mean": components_mean,
        "elapsed_s": elapsed,
    }
    atomic_write_json(summary_path, summary)

    # TensorBoard 曲线
    if tb is not None:
        tb.add_scalar("reward/total_avg", avg_total, iteration_index)
        tb.add_scalar("reward/n_records", n_ok, iteration_index)
        tb.add_scalar("reward/n_failures", n_fail, iteration_index)
        for k, v in components_mean.items():
            tb.add_scalar(f"reward/components/{k}", v, iteration_index)
        tb.close()

    _logger.info(
        "[reward.runner] iter=%s done: ok=%d fail=%d avg=%.4f elapsed=%.2fs",
        iter_dir.name, n_ok, n_fail, avg_total, elapsed,
    )
    return summary


# ---------------------------------------------------------------------
# 内部辅助
# ---------------------------------------------------------------------


def _serialize_chain(chain: Dict[str, list]) -> Dict[str, Any]:
    """将 chain 中的 Subtask dataclass 序列化为 dict，保留 _meta。"""
    result: Dict[str, Any] = {}
    for hero, subtasks in chain.items():
        result[hero] = [
            {"kind": s.kind, "weight": s.weight, "text": s.text,
             **(s.extra.get("extra", {}) if "extra" in s.extra and len(s.extra) == 1 else s.extra)}
            for s in subtasks
        ]
    return result


def _serialize_outcomes(outcomes: list) -> List[Dict[str, Any]]:
    """将 SubtaskOutcome dataclass 列表序列化为 dict 列表。"""
    return [
        {
            "subtask_index": o.subtask_index,
            "completed": o.completed,
            "elapsed_s": o.elapsed_s,
            "deadlock_durations_s": o.deadlock_durations_s,
            "extra": o.extra,
        }
        for o in outcomes
    ]


def _write_record(path: Path, traj: PlanTrajectory, res: RewardResult) -> None:
    # Serialize chain and inject _meta if available
    chain_data: Dict[str, Any] = _serialize_chain(traj.chain) if traj.chain else {}
    chain_meta = traj.extra.get("chain_meta")
    if chain_meta:
        chain_data["_meta"] = chain_meta

    record: Dict[str, Any] = {
        "episode_id": traj.episode_id,
        "event_id": traj.event_id,
        "frame_no": traj.frame_no,
        "prompt": traj.prompt,
        "response": traj.response,
        "total": float(res.total),
        "components": dict(res.components or {}),
        "meta": dict(res.meta or {}),
        # 详情字段：chain（多英雄协同结构 + _meta）、执行结果、schema
        "chain": chain_data,
        "subtask_outcomes": _serialize_outcomes(traj.subtask_outcomes) if traj.subtask_outcomes else [],
        "schema_valid": traj.schema_valid,
        "schema_errors": list(traj.schema_errors) if traj.schema_errors else [],
    }
    append_jsonl(path, record)


def _write_failure(path: Path, traj: PlanTrajectory, exc: BaseException) -> None:
    payload: Dict[str, Any] = {
        "episode_id": traj.episode_id,
        "event_id": traj.event_id,
        "frame_no": traj.frame_no,
        "error_type": type(exc).__name__,
        "error_message": str(exc),
        "traceback": traceback.format_exc(limit=5),
    }
    append_jsonl(path, payload)
