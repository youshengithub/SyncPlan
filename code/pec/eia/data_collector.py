"""
EIA Data Collector
==================
Records (E, S, D, old_chain, new_chain, state_text, metadata) at every step
during data-collection mode.  Each record is appended as one JSON line to a
JSONL file so that:
  - Multiple episodes can write to the same file (append mode)
  - Partial results are never lost (flush after each step)
  - Post-processing can filter / label freely

Usage (inside Director):
    collector = EIADataCollector(save_path="/path/to/eia_data.jsonl")
    collector.start_episode(episode_id=0, config=cfg)

    # ... each step in act():
    collector.record_step(
        step=step,
        S_prev=S_prev, S_curr=S_curr, D=D, E=E,
        old_chains=old_chains, new_chains=new_chains,
        state_text=state_text,
    )

    collector.end_episode(total_reward=score)
"""

import json
import os
import logging
import time
from typing import Any, Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)


class EIADataCollector:
    """
    Append-only JSONL writer for EIA training data.

    Each line is a self-contained JSON object with all the information
    needed to construct one training sample (or discard it) later.

    Args:
        save_path:  Full path to the output .jsonl file.
                    Parent directories are created automatically.
    """

    def __init__(self, save_path: str):
        self.save_path = save_path
        os.makedirs(os.path.dirname(save_path), exist_ok=True)

        self._episode_id: Optional[int] = None
        self._episode_config: Optional[dict] = None
        self._episode_start_time: Optional[float] = None
        self._step_count = 0

        logger.info("[EIADataCollector] Writing to %s", save_path)

    # ================================================================
    # Episode lifecycle
    # ================================================================

    def start_episode(self, episode_id: int, config: Optional[dict] = None) -> None:
        """Mark the beginning of a new episode."""
        self._episode_id = episode_id
        self._episode_config = config or {}
        self._episode_start_time = time.time()
        self._step_count = 0

        # Write episode-start marker
        self._append({
            "type": "episode_start",
            "episode_id": episode_id,
            "timestamp": self._episode_start_time,
            "config_summary": {
                k: v for k, v in self._episode_config.items()
                if k in ("env_name", "model_name", "env_params", "eia", "ablation")
            },
        })
        logger.info("[EIADataCollector] Episode %d started", episode_id)

    def end_episode(self, total_reward: float = 0.0, extra: Optional[dict] = None) -> None:
        """Mark the end of an episode."""
        elapsed = time.time() - (self._episode_start_time or time.time())
        record = {
            "type": "episode_end",
            "episode_id": self._episode_id,
            "total_steps": self._step_count,
            "total_reward": total_reward,
            "elapsed_seconds": round(elapsed, 2),
        }
        if extra:
            record["extra"] = extra
        self._append(record)
        logger.info("[EIADataCollector] Episode %d ended — %d steps, reward=%.1f",
                     self._episode_id, self._step_count, total_reward)

    # ================================================================
    # Per-step recording
    # ================================================================

    def record_step(
        self,
        step: int,
        S_prev: np.ndarray,
        S_curr: np.ndarray,
        D: np.ndarray,
        E: np.ndarray,
        chain_length: int,
        old_chains: Dict[str, List[str]],
        new_chains: Dict[str, List[str]],
        chains_changed: bool,
        state_text: str = "",
        extra: Optional[dict] = None,
    ) -> None:
        """
        Record one step of data.

        Args:
            step:           Current game step number.
            S_prev:         Previous-frame entity state matrix, shape (n, m).
            S_curr:         Current-frame entity state matrix, shape (n, m).
            D:              Frame diff |S_curr - S_prev|, shape (n, m).
            E:              Task-Entity dependency matrix, shape (w, n).
            chain_length:   Number of active subtasks (w).
            old_chains:     {agent_name: [subtask, ...]} BEFORE replanning.
            new_chains:     {agent_name: [subtask, ...]} AFTER replanning.
            chains_changed: Whether new_chains differs from old_chains.
            state_text:     Env state text description (for debugging).
            extra:          Any extra metadata to attach.
        """
        self._step_count += 1

        record = {
            "type": "step",
            "episode_id": self._episode_id,
            "step": step,
            "S_prev": self._ndarray_to_list(S_prev),
            "S_curr": self._ndarray_to_list(S_curr),
            "D": self._ndarray_to_list(D),
            "E": self._ndarray_to_list(E),
            "chain_length": chain_length,
            "old_chains": old_chains,
            "new_chains": new_chains,
            "chains_changed": chains_changed,
            "state_text": state_text,
        }
        if extra:
            record["extra"] = extra

        self._append(record)

    # ================================================================
    # Internal helpers
    # ================================================================

    def _append(self, record: dict) -> None:
        """Append one JSON line and flush."""
        with open(self.save_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    @staticmethod
    def _ndarray_to_list(arr: Optional[np.ndarray]):
        """Convert ndarray to nested list for JSON serialization."""
        if arr is None:
            return None
        return arr.tolist()
