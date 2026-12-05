"""Worker rollout module for llm_planner/grpo_abs_rollout.py.

This module is invoked by Worker Agent when:

    LLM_CHAIN_RL_ROLLOUT_MODULE=llm_chain_rl.worker.rollout_abs_grpo

It writes ``<episode_dir>/grpo_data.jsonl`` directly.  Orchestrator detects and
aggregates these files in REWARD stage, so the normal TRAIN stage can consume
``iter_xxxx/reward/grpo_data.jsonl`` without changing the trainer.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
from pathlib import Path
from typing import List, Optional

logging.basicConfig(
    level=logging.INFO,
    format="[rollout_abs_grpo] %(asctime)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
_logger = logging.getLogger(__name__)

DEFAULT_ABS_GRPO_PATH = "/path/to/workspace/llm_planner/grpo_abs_rollout.py"
DEFAULT_PLANNER_PYTHON = "/path/to/workspace/anaconda3/envs/planner/bin/python"
DEFAULT_SIMULATOR_DIR = "/path/to/workspace/ai_simulator_repeated_20260122_11020117"
DEFAULT_LLM_URL = "http://127.0.0.1:8000/v1"


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, str(default)))
    except (TypeError, ValueError):
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, str(default)))
    except (TypeError, ValueError):
        return default


def _write_failure(episode_dir: Path, reason: str) -> None:
    episode_dir.mkdir(parents=True, exist_ok=True)
    (episode_dir / "failed.flag").write_text("1", encoding="utf-8")
    (episode_dir / "failure_reason.txt").write_text(reason, encoding="utf-8")


def _count_jsonl(path: Path) -> int:
    if not path.is_file():
        return 0
    n = 0
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                n += 1
    return n


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Rollout via llm_planner/grpo_abs_rollout.py")
    parser.add_argument("--episode-dir", required=True)
    parser.add_argument("--run-id", default="")
    parser.add_argument("--iteration", type=int, default=0)
    parser.add_argument("--episode-id", default="")
    args = parser.parse_args(argv)

    episode_dir = Path(args.episode_dir)
    episode_dir.mkdir(parents=True, exist_ok=True)

    abs_dir = os.environ.get("LLM_CHAIN_RL_ABS_DIR", "")
    if not abs_dir:
        _write_failure(episode_dir, "LLM_CHAIN_RL_ABS_DIR is required for rollout_abs_grpo")
        return 2

    abs_grpo_path = os.environ.get("LLM_CHAIN_RL_ABS_GRPO_PATH", DEFAULT_ABS_GRPO_PATH)
    planner_python = os.environ.get("LLM_PLANNER_PYTHON", DEFAULT_PLANNER_PYTHON)
    simulator_dir = os.environ.get("LLM_CHAIN_RL_SIMULATOR_DIR", DEFAULT_SIMULATOR_DIR)
    llm_url = os.environ.get("LLM_CHAIN_RL_LLM_URL", DEFAULT_LLM_URL)
    model = os.environ.get("RULE_GEN_LLM_MODEL", os.environ.get("EVENT_GATE_LORA", "rl_adapter"))

    # Reuse familiar V103 envs as defaults, but allow abs-grpo specific overrides.
    num_events = _env_int("LLM_CHAIN_RL_ABS_GRPO_EVENTS", _env_int("LLM_CHAIN_RL_V103_GAMES", 1))
    num_generations = _env_int("LLM_CHAIN_RL_ABS_GRPO_GENERATIONS", _env_int("LLM_CHAIN_RL_V103_WORKERS", 4))
    timeout = _env_int("LLM_CHAIN_RL_ABS_GRPO_TIMEOUT", _env_int("LLM_CHAIN_RL_V103_TIMEOUT", 2400))
    random_start_min = _env_int("LLM_CHAIN_RL_RANDOM_START_MIN", 1)
    random_start_max = _env_int("LLM_CHAIN_RL_RANDOM_START_MAX", 12000)
    event_wait_frames = _env_int("LLM_CHAIN_RL_EVENT_WAIT_FRAMES", 3000)
    rollout_max_event_frames = _env_int("LLM_CHAIN_RL_ROLLOUT_MAX_EVENT_FRAMES", 900)
    proxy_port_base = _env_int("LLM_CHAIN_RL_PROXY_PORT_BASE", 25700)
    temperature = _env_float("RULE_GEN_LLM_TEMPERATURE", 0.7)
    max_tokens = _env_int("RULE_GEN_LLM_MAX_TOKENS", 4096)
    allowed_event_types = os.environ.get("LLM_CHAIN_RL_ALLOWED_EVENT_TYPES", "Gank")
    server_ip = os.environ.get("LLM_CHAIN_RL_SERVER_IP", "")

    output_path = episode_dir / "grpo_data.jsonl"
    tmp_root = episode_dir / "_abs_grpo_tmp"
    log_dir = episode_dir / "_abs_grpo_logs"
    cmd = [
        planner_python,
        abs_grpo_path,
        "--abs-dir", abs_dir,
        "--output", str(output_path),
        "--num-events", str(num_events),
        "--num-generations", str(num_generations),
        "--simulator-dir", simulator_dir,
        "--llm-url", llm_url,
        "--model", model,
        "--tmp-root", str(tmp_root),
        "--log-dir", str(log_dir),
        "--proxy-port-base", str(proxy_port_base),
        "--random-start-min", str(random_start_min),
        "--random-start-max", str(random_start_max),
        "--event-wait-frames", str(event_wait_frames),
        "--rollout-max-event-frames", str(rollout_max_event_frames),
        "--allowed-event-types", allowed_event_types,
        "--temperature", str(temperature),
        "--max-tokens", str(max_tokens),
        "--debug-mode", os.environ.get("DEBUG_MODE_LEVEL", "off"),
        "-v",
    ]
    if server_ip:
        cmd.extend(["--server-ip", server_ip])

    _logger.info(
        "episode=%s events=%d generations=%d abs_dir=%s output=%s",
        args.episode_id, num_events, num_generations, abs_dir, output_path,
    )
    _logger.info("cmd: %s", " ".join(cmd))

    env = os.environ.copy()
    env.setdefault("LLM_CHAIN_RL_LLM_URL", llm_url)
    env.setdefault("RULE_GEN_LLM_MODEL", model)
    env.setdefault("RULE_GEN_MODE", "llm")
    # 透传剧本模式开关（由上层 loop 通过环境变量设置）
    if "SYNCPLAN_ENABLE_SCRIPT_TARGET" in os.environ:
        env["SYNCPLAN_ENABLE_SCRIPT_TARGET"] = os.environ["SYNCPLAN_ENABLE_SCRIPT_TARGET"]

    try:
        proc = subprocess.run(cmd, env=env, timeout=timeout)
    except subprocess.TimeoutExpired:
        _write_failure(episode_dir, f"grpo_abs_rollout timeout after {timeout}s")
        return 1

    if proc.returncode != 0:
        _write_failure(episode_dir, f"grpo_abs_rollout exited rc={proc.returncode}")
        return int(proc.returncode)

    n_rows = _count_jsonl(output_path)
    if n_rows <= 0:
        _write_failure(episode_dir, "grpo_abs_rollout produced 0 rows")
        return 1

    summary = {
        "episode_id": args.episode_id,
        "run_id": args.run_id,
        "iteration": args.iteration,
        "backend": "abs-grpo",
        "abs_dir": abs_dir,
        "num_events": num_events,
        "num_generations": num_generations,
        "rows": n_rows,
        "output": str(output_path),
    }
    (episode_dir / "_actions.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    (episode_dir / "done.flag").write_text("1", encoding="utf-8")
    _logger.info("done episode=%s rows=%d", args.episode_id, n_rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
