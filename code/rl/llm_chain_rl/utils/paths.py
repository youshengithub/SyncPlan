"""共享盘路径生成工具函数。

约定目录布局（详见 ``docs/deployment.md`` 的"目录布局表"）：

    <SHARED_ROOT>/runs/<run_id>/
        iter_<k>/
            iter_meta.json
            state.json
            manifest.json
            episodes/<episode_id>/
                _actions.json
                events/*.pkl
                chains/*.json
                done.flag | failed.flag | failure_reason.txt
            reward/
                reward_records.jsonl
                reward_failures.jsonl
                summary.json
            checkpoints/         # 训练后 LoRA adapter 落盘点
                latest.flag
            tb/                  # TensorBoard 日志
        inference_endpoints.json # publisher 原子写
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Union

from ..config import settings as _settings

PathLike = Union[str, os.PathLike]


def shared_root() -> Path:
    return Path(_settings.SHARED_ROOT)


def run_dir(run_id: str, *, shared_root_override: PathLike | None = None) -> Path:
    """返回 ``<shared_root>/runs/<run_id>``。"""
    root = Path(shared_root_override) if shared_root_override else shared_root()
    return root / "runs" / run_id


def iter_dir(run_id: str, k: int, *, shared_root_override: PathLike | None = None) -> Path:
    return run_dir(run_id, shared_root_override=shared_root_override) / f"iter_{k:04d}"


def episodes_dir(run_id: str, k: int) -> Path:
    return iter_dir(run_id, k) / "episodes"


def episode_dir(run_id: str, k: int, episode_id: str) -> Path:
    return episodes_dir(run_id, k) / episode_id


def reward_dir(run_id: str, k: int) -> Path:
    return iter_dir(run_id, k) / "reward"


def checkpoints_dir(run_id: str, k: int) -> Path:
    return iter_dir(run_id, k) / "checkpoints"


def tb_dir(run_id: str) -> Path:
    """TensorBoard 全 run 共用一个根目录，便于跨 iteration 对比曲线。"""
    return run_dir(run_id) / "tb"


def endpoints_file(*, shared_root_override: PathLike | None = None) -> Path:
    """``inference_endpoints.json`` 路径。

    单 publisher 模式：仅由集中探活进程原子写出，多 worker 只读。
    """
    root = Path(shared_root_override) if shared_root_override else shared_root()
    return root / _settings.ENDPOINTS_FILE_NAME


def state_file(run_id: str, k: int) -> Path:
    return iter_dir(run_id, k) / "state.json"


def iter_meta_file(run_id: str, k: int) -> Path:
    return iter_dir(run_id, k) / "iter_meta.json"


def manifest_file(run_id: str, k: int) -> Path:
    return iter_dir(run_id, k) / "manifest.json"


def latest_flag(run_id: str, k: int) -> Path:
    """LoRA adapter 训练完成的标志文件，由 trainer 写出。"""
    return checkpoints_dir(run_id, k) / "latest.flag"


def ensure_dir(p: Path) -> Path:
    """幂等创建目录。"""
    p.mkdir(parents=True, exist_ok=True)
    return p
