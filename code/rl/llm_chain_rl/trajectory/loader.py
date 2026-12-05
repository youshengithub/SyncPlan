"""TrajectoryLoader 骨架。

职责：
- **仅负责定位与打开** episode 目录下的产物文件（``_actions.json``、
  事件 pkl、chain 列表 JSON 等），不做字段语义解析。
- 缺失或损坏的轨迹跳过并记录 warning，不阻塞其他轨迹。

字段解析（``subtask_outcomes`` / ``acd_events`` / ``phi_features_*`` /
``schema_*``）的具体逻辑在本期为占位，待 ``llm_planner`` 侧产出物
schema 稳定后再补全。
"""

from __future__ import annotations

import json
import logging
import pickle
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from ..reward.types import (
    ACDEvent,
    PlanTrajectory,
    Subtask,
    SubtaskOutcome,
)

_logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------
# Episode 目录文件扫描器
# ---------------------------------------------------------------------


class EpisodeFiles:
    """对单个 ``episodes/<episode_id>/`` 目录下文件的薄封装。"""

    def __init__(self, episode_dir: Path):
        self.episode_dir: Path = Path(episode_dir)

    @property
    def episode_id(self) -> str:
        return self.episode_dir.name

    @property
    def actions_json(self) -> Optional[Path]:
        p = self.episode_dir / "_actions.json"
        return p if p.is_file() else None

    @property
    def done_flag(self) -> Optional[Path]:
        p = self.episode_dir / "done.flag"
        return p if p.is_file() else None

    @property
    def failed_flag(self) -> Optional[Path]:
        p = self.episode_dir / "failed.flag"
        return p if p.is_file() else None

    def list_event_pkls(self) -> List[Path]:
        events = self.episode_dir / "events"
        if not events.is_dir():
            return []
        return sorted(events.glob("*.pkl"))

    def list_chain_jsons(self) -> List[Path]:
        chains = self.episode_dir / "chains"
        if not chains.is_dir():
            return []
        return sorted(chains.glob("*.json"))


# ---------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------


class TrajectoryLoader:
    """从 ``episodes/`` 根目录迭代 ``PlanTrajectory``。

    使用方式::

        loader = TrajectoryLoader(episodes_root)
        for traj in loader:
            ...

    注意：本期 ``__iter__`` 会调用 ``_build_trajectory_from_episode``
    返回**仅含 episode_id 的 PlanTrajectory 占位对象**，并在元信息中
    标注 ``loader_stub=True``，以便下游 reward/runner 在 stub 阶段也能
    正常迭代（reward 公式实现前不要求字段完整）。
    """

    def __init__(self, episodes_root: Path):
        self.episodes_root: Path = Path(episodes_root)

    def __iter__(self) -> Iterator[PlanTrajectory]:
        if not self.episodes_root.is_dir():
            _logger.warning(
                "[TrajectoryLoader] episodes_root 不存在: %s", self.episodes_root,
            )
            return iter([])
        return self._iter_impl()

    def _iter_impl(self) -> Iterator[PlanTrajectory]:
        for episode_path in sorted(p for p in self.episodes_root.iterdir() if p.is_dir()):
            try:
                yield from self._iter_episode(EpisodeFiles(episode_path))
            except Exception as exc:  # 单个 episode 出错不阻塞整体
                _logger.warning(
                    "[TrajectoryLoader] 跳过损坏的 episode=%s: %s",
                    episode_path.name, exc,
                )

    def _iter_episode(self, ef: EpisodeFiles) -> Iterator[PlanTrajectory]:
        """对单个 episode 产出若干 PlanTrajectory（每个事件 plan 一条）。"""
        if ef.failed_flag is not None:
            _logger.info(
                "[TrajectoryLoader] 跳过 failed episode=%s (failure_reason 见目录)",
                ef.episode_id,
            )
            return

        if ef.done_flag is None:
            _logger.warning(
                "[TrajectoryLoader] episode=%s 缺 done.flag，本期仍尝试加载",
                ef.episode_id,
            )

        actions_payload: Dict[str, Any] = {}
        if ef.actions_json is not None:
            try:
                actions_payload = json.loads(ef.actions_json.read_text(encoding="utf-8"))
            except Exception as exc:
                _logger.warning(
                    "[TrajectoryLoader] _actions.json 解析失败 episode=%s: %s",
                    ef.episode_id, exc,
                )
                actions_payload = {}

        # 为每个事件 pkl 产出一条占位 PlanTrajectory；
        # 若没有事件 pkl，则至少产出一条空轨迹便于下游验证管线。
        event_files = ef.list_event_pkls()
        chain_files = ef.list_chain_jsons()

        if not event_files:
            yield self._build_trajectory_from_episode(
                ef=ef,
                event_path=None,
                chain_path=None,
                actions_payload=actions_payload,
            )
            return

        for idx, event_path in enumerate(event_files):
            chain_path = chain_files[idx] if idx < len(chain_files) else None
            try:
                yield self._build_trajectory_from_episode(
                    ef=ef,
                    event_path=event_path,
                    chain_path=chain_path,
                    actions_payload=actions_payload,
                )
            except Exception as exc:
                _logger.warning(
                    "[TrajectoryLoader] 跳过损坏的事件 episode=%s event=%s: %s",
                    ef.episode_id, event_path.name, exc,
                )

    # ------------------------------------------------------------------
    # 字段映射占位区
    # ------------------------------------------------------------------

    def _build_trajectory_from_episode(
        self,
        *,
        ef: EpisodeFiles,
        event_path: Optional[Path],
        chain_path: Optional[Path],
        actions_payload: Dict[str, Any],
    ) -> PlanTrajectory:
        """把扫描到的文件映射为 ``PlanTrajectory``。

        解析流程：
        1. 从 actions_payload 中提取 frame_no、prompt、response
        2. 从 chain JSON 解析任务链
        3. 从 event pkl 解析 subtask_outcomes、acd_events、phi_features
        4. 从 actions_payload 解析 schema 校验结果
        """
        event_id = event_path.stem if event_path is not None else ""

        # 基础字段
        frame_no = 0
        prompt = ""
        response = ""
        if isinstance(actions_payload, dict):
            try:
                frame_no = int(actions_payload.get("frame_no", 0))
            except (TypeError, ValueError):
                frame_no = 0
            prompt = str(actions_payload.get("prompt", "") or "")
            response = str(actions_payload.get("response", "") or "")

        traj = PlanTrajectory(
            episode_id=ef.episode_id,
            event_id=event_id,
            frame_no=frame_no,
            prompt=prompt,
            response=response,
        )

        # 解析 chain
        if chain_path is not None and chain_path.is_file():
            try:
                traj.chain, chain_meta = self._parse_chain(chain_path)
                if chain_meta:
                    traj.extra["chain_meta"] = chain_meta
            except Exception as exc:
                _logger.warning(
                    "[TrajectoryLoader] _parse_chain 失败 episode=%s: %s",
                    ef.episode_id, exc,
                )

        # 解析事件数据（subtask_outcomes、acd_events、phi_features）
        event_payload: Any = None
        if event_path is not None and event_path.is_file():
            try:
                event_payload = self._safe_load_pickle(event_path)
            except Exception as exc:
                _logger.warning(
                    "[TrajectoryLoader] 加载事件 pkl 失败 episode=%s event=%s: %s",
                    ef.episode_id, event_path.name, exc,
                )

        if event_payload is not None:
            try:
                traj.subtask_outcomes = self._parse_subtask_outcomes(event_payload)
            except Exception as exc:
                _logger.debug(
                    "[TrajectoryLoader] _parse_subtask_outcomes 失败: %s", exc,
                )

            try:
                traj.acd_events = self._parse_acd_events(event_payload)
            except Exception as exc:
                _logger.debug(
                    "[TrajectoryLoader] _parse_acd_events 失败: %s", exc,
                )

            try:
                phi = self._parse_phi_features(event_payload)
                traj.phi_features_start = phi.get("start", {})
                traj.phi_features_end = phi.get("end", {})
            except Exception as exc:
                _logger.debug(
                    "[TrajectoryLoader] _parse_phi_features 失败: %s", exc,
                )

            # 从 event pkl 补充 prompt/response（优先级高于 _actions.json 的空值）
            if isinstance(event_payload, dict):
                if event_payload.get("prompt"):
                    traj.prompt = str(event_payload["prompt"])
                if event_payload.get("response"):
                    traj.response = str(event_payload["response"])
                # 额外字段：latency、token_count、event_params、meta
                if event_payload.get("latency_sec"):
                    traj.extra["latency_sec"] = float(event_payload["latency_sec"])
                if event_payload.get("json_token_count"):
                    traj.extra["json_token_count"] = int(event_payload["json_token_count"])
                if event_payload.get("event_params"):
                    traj.extra["event_params"] = event_payload["event_params"]
                if event_payload.get("meta"):
                    traj.extra["event_meta"] = event_payload["meta"]
                if event_payload.get("frame"):
                    traj.frame_no = int(event_payload["frame"])
                # per-chain 折扣信息（供 reward 计算器使用）
                if event_payload.get("successor_chain_info"):
                    traj.extra["successor_chain_info"] = event_payload["successor_chain_info"]

        # 解析 schema 校验结果
        if isinstance(actions_payload, dict):
            traj.schema_valid = bool(actions_payload.get("schema_valid", True))
            traj.schema_errors = actions_payload.get("schema_errors", []) or []

        # 元信息
        traj.extra["loader_stub"] = False
        traj.extra["event_pkl"] = str(event_path) if event_path else ""
        traj.extra["chain_json"] = str(chain_path) if chain_path else ""
        traj.extra["actions_json"] = (
            str(ef.actions_json) if ef.actions_json else ""
        )
        return traj

    # ------------------------------------------------------------------
    # 字段映射实现
    # ------------------------------------------------------------------

    def _parse_chain(self, chain_path: Path):
        """解析 chain JSON 为 ({hero_name: [Subtask, ...]}, meta_dict)。

        期望 JSON 格式（_action_chains.json）：
        {
            "hero_name": "鲁班七号",
            "chains": [
                {"kind": "推塔", "weight": 1.0, "text": "推塔", ...},
                {"kind": "移动至", "weight": 0.8, "text": "移动至(100,200)", "target": [100,200]},
                ...
            ]
        }
        或多英雄格式：
        {
            "鲁班七号": [{"kind": ..., "weight": ..., "text": ...}, ...],
            "孙尚香": [...],
            "_meta": {"event_type": ..., "tactic_theme": ..., ...}
        }

        Returns:
            Tuple of (chain_dict, meta_dict)
        """
        raw = json.loads(chain_path.read_text(encoding="utf-8"))
        result: Dict[str, List[Subtask]] = {}
        meta: Dict[str, Any] = {}

        if isinstance(raw, dict):
            # Extract _meta if present
            if "_meta" in raw and isinstance(raw["_meta"], dict):
                meta = raw["_meta"]

            # 单英雄格式：{"hero_name": "...", "chains": [...]}
            if "chains" in raw and "hero_name" in raw:
                hero_name = str(raw["hero_name"])
                chains_list = raw["chains"]
                if isinstance(chains_list, list):
                    result[hero_name] = [
                        self._dict_to_subtask(item)
                        for item in chains_list
                        if isinstance(item, dict)
                    ]
            else:
                # 多英雄格式：{hero_name: [subtask_dict, ...]}
                for key, value in raw.items():
                    if isinstance(value, list):
                        result[str(key)] = [
                            self._dict_to_subtask(item)
                            for item in value
                            if isinstance(item, dict)
                        ]

        return result, meta

    def _parse_subtask_outcomes(
        self, event_payload: Any
    ) -> List[SubtaskOutcome]:
        """从事件 pkl 解析每个子任务的执行结果。

        期望 event_payload 结构（dict）：
        {
            "subtask_outcomes": [
                {
                    "subtask_index": 0,
                    "completed": true,
                    "elapsed_s": 12.5,
                    "deadlock_durations_s": [2.1, 1.3],
                    ...
                },
                ...
            ]
        }
        """
        outcomes: List[SubtaskOutcome] = []

        if not isinstance(event_payload, dict):
            return outcomes

        raw_outcomes = event_payload.get("subtask_outcomes", [])
        if not isinstance(raw_outcomes, list):
            return outcomes

        for idx, item in enumerate(raw_outcomes):
            if not isinstance(item, dict):
                continue
            outcome = SubtaskOutcome(
                subtask_index=int(item.get("subtask_index", idx)),
                completed=bool(item.get("completed", False)),
                elapsed_s=float(item.get("elapsed_s", 0.0)),
                deadlock_durations_s=[
                    float(d) for d in (item.get("deadlock_durations_s", []) or [])
                    if isinstance(d, (int, float))
                ],
                extra={k: v for k, v in item.items()
                       if k not in ("subtask_index", "completed", "elapsed_s",
                                    "deadlock_durations_s")},
            )
            outcomes.append(outcome)

        return outcomes

    def _parse_acd_events(self, event_payload: Any) -> List[ACDEvent]:
        """解析 ACD/重规划事件列表。

        期望 event_payload 结构（dict）：
        {
            "acd_events": [
                {"relative_t": 0.35, "kind": "acd_trigger", ...},
                {"relative_t": 0.72, "kind": "replan", ...},
                ...
            ]
        }
        """
        events: List[ACDEvent] = []

        if not isinstance(event_payload, dict):
            return events

        raw_events = event_payload.get("acd_events", [])
        if not isinstance(raw_events, list):
            return events

        for item in raw_events:
            if not isinstance(item, dict):
                continue
            event = ACDEvent(
                relative_t=float(item.get("relative_t", 0.0)),
                kind=str(item.get("kind", "") or ""),
                extra={k: v for k, v in item.items()
                       if k not in ("relative_t", "kind")},
            )
            events.append(event)

        return events

    def _parse_phi_features(self, event_payload: Any) -> Dict[str, Any]:
        """解析 plan 起止状态特征。

        期望 event_payload 结构（dict）：
        {
            "phi_features": {
                "start": {"hp_ratio": 0.8, "gold": 3000, "tower_hp": 5000, ...},
                "end": {"hp_ratio": 0.6, "gold": 4500, "tower_hp": 3000, ...}
            }
        }
        或扁平格式：
        {
            "phi_features_start": {...},
            "phi_features_end": {...}
        }
        """
        if not isinstance(event_payload, dict):
            return {"start": {}, "end": {}}

        # 嵌套格式
        phi = event_payload.get("phi_features", None)
        if isinstance(phi, dict) and ("start" in phi or "end" in phi):
            return {
                "start": phi.get("start", {}) or {},
                "end": phi.get("end", {}) or {},
            }

        # 扁平格式
        start = event_payload.get("phi_features_start", {})
        end = event_payload.get("phi_features_end", {})
        return {
            "start": start if isinstance(start, dict) else {},
            "end": end if isinstance(end, dict) else {},
        }

    @staticmethod
    def _dict_to_subtask(d: Dict[str, Any]) -> Subtask:
        """将字典转换为 Subtask 数据类。"""
        return Subtask(
            kind=str(d.get("kind", "") or ""),
            weight=float(d.get("weight", 0.0) or 0.0),
            text=str(d.get("text", "") or ""),
            extra={k: v for k, v in d.items()
                   if k not in ("kind", "weight", "text")},
        )

    @staticmethod
    def _safe_load_pickle(path: Path) -> Any:
        """供子类复用的 pickle 安全加载工具。"""
        with open(path, "rb") as fp:
            return pickle.load(fp)
