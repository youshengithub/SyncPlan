"""Iteration 目录初始化与状态收集（需求 3）。

职责：
- 创建 ``runs/<run_id>/iter_<k>/`` 与子目录；
- 写入 ``iter_meta.json``（git commit、checkpoint 路径、对局摘要）；
- 提供"已完成 / 失败"统计辅助函数，供 Orchestrator 判断是否进入 reward。
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..config import settings as _settings
from ..utils.atomic import atomic_write_json
from ..utils.paths import (
    checkpoints_dir,
    ensure_dir,
    episodes_dir,
    iter_dir,
    iter_meta_file,
    reward_dir,
    tb_dir,
)

_logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------
# 初始化
# ---------------------------------------------------------------------


def init_iteration(
    run_id: str,
    k: int,
    *,
    fixed_match_cfg: Optional[Dict[str, Any]] = None,
    actor_checkpoint: str = "",
) -> Path:
    """创建 iteration 目录并写入元信息，返回 ``iter_dir``。"""
    target = iter_dir(run_id, k)
    ensure_dir(target)
    ensure_dir(episodes_dir(run_id, k))
    ensure_dir(reward_dir(run_id, k))
    ensure_dir(checkpoints_dir(run_id, k))
    ensure_dir(tb_dir(run_id))

    meta = {
        "run_id": run_id,
        "iteration": k,
        "created_at": time.time(),
        "git_commit": _detect_git_commit(),
        "actor_checkpoint": actor_checkpoint,
        "fixed_match_cfg": fixed_match_cfg or {},
        "settings_snapshot": _settings_snapshot(),
    }
    atomic_write_json(iter_meta_file(run_id, k), meta)
    _logger.info(
        "[iteration] init run_id=%s iter=%d dir=%s", run_id, k, target,
    )
    return target


def _detect_git_commit() -> str:
    """尝试获取本仓库当前 git commit；失败返回空串。"""
    try:
        repo_root = Path(__file__).resolve().parents[2]
        out = subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            timeout=2,
        )
        return out.decode().strip()
    except Exception:
        return ""


def _settings_snapshot() -> Dict[str, Any]:
    return {
        "shared_root": _settings.SHARED_ROOT,
        "chain_generator_backend": _settings.CHAIN_GENERATOR_BACKEND,
        "reward_calculator_class": _settings.REWARD_CALCULATOR_CLASS,
        "min_completed_episodes": _settings.MIN_COMPLETED_EPISODES,
        "failure_quota": _settings.FAILURE_QUOTA,
    }


# ---------------------------------------------------------------------
# Episode 状态扫描
# ---------------------------------------------------------------------


def scan_episode_flags(run_id: str, k: int) -> Dict[str, List[str]]:
    """返回 {"done": [...], "failed": [...], "in_progress": [...]}。"""
    root = episodes_dir(run_id, k)
    result: Dict[str, List[str]] = {"done": [], "failed": [], "in_progress": []}
    if not root.is_dir():
        return result
    for ep_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        if (ep_dir / "done.flag").is_file():
            result["done"].append(ep_dir.name)
        elif (ep_dir / "failed.flag").is_file():
            result["failed"].append(ep_dir.name)
        else:
            result["in_progress"].append(ep_dir.name)
    return result


def is_ready_for_reward(
    run_id: str,
    k: int,
    *,
    min_completed: Optional[int] = None,
    failure_quota: Optional[int] = None,
) -> bool:
    """根据 ``MIN_COMPLETED_EPISODES`` / ``FAILURE_QUOTA`` 判断是否进入 reward。"""
    flags = scan_episode_flags(run_id, k)
    mc = min_completed if min_completed is not None else _settings.MIN_COMPLETED_EPISODES
    fq = failure_quota if failure_quota is not None else _settings.FAILURE_QUOTA

    if len(flags["done"]) >= mc:
        return True
    if len(flags["failed"]) > fq:
        # 失败超配额，但已完成数也不足 → 仍返回 True 进入 reward 阶段（容忍长尾）
        return True
    return False


# ---------------------------------------------------------------------
# 共享盘空间检查（需求 3.5；本期接口预留）
# ---------------------------------------------------------------------


def check_shared_disk_space(min_free_gb: Optional[float] = None) -> bool:
    """共享盘剩余空间充足返回 True，否则返回 False（不抛异常）。

    TODO(disk-cleanup): 本期不实现具体清理策略，仅做阈值检查；
    返回 False 时由 orchestrator 拒绝启动新 rollout。
    """
    threshold = (
        min_free_gb
        if min_free_gb is not None
        else _settings.SHARED_DISK_FREE_GB_THRESHOLD
    )
    root = _settings.SHARED_ROOT
    if not os.path.isdir(root):
        return False
    try:
        usage = shutil.disk_usage(root)
        free_gb = usage.free / (1024 ** 3)
        return free_gb >= threshold
    except Exception as exc:
        _logger.warning("[iteration] disk_usage 失败 root=%s: %s", root, exc)
        return False
