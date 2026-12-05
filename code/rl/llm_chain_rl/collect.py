"""模块 A: 数据采集 CLI。

用法:
    python -m llm_chain_rl.collect --games 10 --workers 10 --output grpo_data.jsonl

流程:
    1. 调用 v103 跑 N 局游戏
    2. 收集 actions.json + llm_io.jsonl
    3. 转换为 events/chains (复用 rollout_real 逻辑)
    4. 计算 reward (复用 RealRewardCalculator)
    5. 输出 grpo_data.jsonl
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import pickle
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

from .reward.factory import build_reward_calculator
from .reward.types import PlanTrajectory
from .trajectory.loader import EpisodeFiles, TrajectoryLoader
from .worker.rollout_real import (
    _convert_all_games,
    _run_v103,
    _GAME_FPS,
)

logging.basicConfig(
    level=logging.INFO,
    format="[collect] %(asctime)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
_logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 默认配置
# ---------------------------------------------------------------------------
DEFAULT_V103_PATH = "/path/to/workspace/llm_planner/auto_generate_v103.py"
DEFAULT_ABS_GRPO_PATH = "/path/to/workspace/llm_planner/grpo_abs_rollout.py"
DEFAULT_PLANNER_PYTHON = "python3"
DEFAULT_SIMULATOR_DIR = "/path/to/workspace/ai_simulator_repeated_20260122_11020117"
DEFAULT_LLM_URL = "http://localhost:8000/v1"
DEFAULT_TIMEOUT = 2400
DEFAULT_MODEL = "/path/to/workspace/runs/sftv3_merged_qwen25_7b"


def _apply_successor_chain_discount(records: List[Dict[str, Any]], gamma: float = 0.5) -> None:
    """对同一事件内的多个 chain 做后续 chain 折扣递推。

    逻辑：
    - 找到有 successor_chain_info 的 record，按事件分组
    - 从后往前递推：reward(A) += gamma * reward(B)
    - 这样 A chain 的 reward 不仅反映自身执行进度，还包含后续 chain 的折扣贡献

    Args:
        records: 所有 reward record 列表
        gamma: 后续 chain 折扣因子（从 reward_config.yaml 读取）

    示例：事件内有 A → B → C 三个 chain
    - C 的 reward 不变（最后一个 chain）
    - B 的 reward += gamma * reward(C)
    - A 的 reward += gamma * reward(B)  （B 已经包含了 C 的折扣）
    """
    from collections import defaultdict

    # 按事件分组：找到有 successor_chain_info 的 record
    event_groups: Dict[str, List[int]] = defaultdict(list)  # event_key → [record_indices]

    for idx, rec in enumerate(records):
        sci = rec.get("_successor_chain_info")
        if not sci:
            continue
        # 用 group_id 的前缀（sgame_id + event_type）+ total_chains 作为事件标识
        # 更精确：用 meta 中的 sgame_id + frame_bucket 来分组
        meta = rec.get("meta", {})
        sgame_id = meta.get("sgame_id", "")
        # 同一事件内的 chain 共享相同的 group_id（sgame_id_eventType_frameBucket）
        # 但 chain_index 不同
        chain_index = sci.get("chain_index", 0)
        total_chains = sci.get("total_chains_in_event", 1)

        if total_chains <= 1:
            continue  # 单 chain 事件无需折扣

        # 用 group_id 作为事件标识（同一事件内的多个 chain 共享相同的 group_id）
        event_key = rec.get("group_id", "")
        event_groups[event_key].append(idx)

    # 对每个事件组做折扣递推
    n_discounted = 0
    for event_key, indices in event_groups.items():
        if len(indices) <= 1:
            continue

        # 按 chain_index 排序
        indices.sort(key=lambda i: (records[i].get("_successor_chain_info") or {}).get("chain_index", 0))

        # 从后往前递推（使用传入的 gamma 参数）
        for i in range(len(indices) - 2, -1, -1):
            current_idx = indices[i]
            next_idx = indices[i + 1]
            # reward(current) += gamma * reward(next)
            successor_reward = records[next_idx]["reward"]
            records[current_idx]["reward"] += gamma * successor_reward
            n_discounted += 1

    if n_discounted:
        _logger.info("后续 chain 折扣递推: 更新 %d 条 record 的 reward", n_discounted)


def _run_abs_grpo_backend(args: argparse.Namespace, work_dir: Path) -> int:
    """调用 llm_planner/grpo_abs_rollout.py，直接生成 train_grpo 可消费的 grpo_data.jsonl。

    保持 collect 原命令兼容：
    - ``--games`` 映射为 ``--num-events``；
    - ``--workers/-j`` 映射为 ``--num-generations``；
    - ``--output`` 仍是最终 grpo_data.jsonl。
    """
    if not args.abs_dir:
        _logger.error("abs-grpo 后端必须提供 --abs-dir 或环境变量 LLM_CHAIN_RL_ABS_DIR")
        return 2
    planner_python = args.planner_python
    abs_grpo_path = args.abs_grpo_path
    if not Path(abs_grpo_path).is_file():
        _logger.error("abs-grpo 脚本不存在: %s", abs_grpo_path)
        return 2

    tmp_root = work_dir / "abs_grpo_tmp"
    log_dir = work_dir / "abs_grpo_logs"
    cmd = [
        planner_python,
        abs_grpo_path,
        "--abs-dir", args.abs_dir,
        "--output", args.output,
        "--num-events", str(args.games),
        "--num-generations", str(args.workers),
        "--num-event-workers", str(args.event_workers),
        "--simulator-dir", args.simulator_dir,
        "--llm-url", args.llm_url,
        "--model", args.model,
        "--loop-model", args.loop_model,
        "--tmp-root", str(tmp_root),
        "--log-dir", str(log_dir),
        "--proxy-port-base", str(args.proxy_port_base),
        "--random-start-min", str(args.random_start_min),
        "--random-start-max", str(args.random_start_max),
        "--event-wait-frames", str(args.event_wait_frames),
        "--seed", str(args.seed),
        "--rollout-max-event-frames", str(args.rollout_max_event_frames),
        "--allowed-event-types", args.allowed_event_types,
        "--temperature", str(args.temperature),
        "--max-tokens", str(args.max_tokens),
        "--debug-mode", args.debug_mode,
    ]
    if getattr(args, "loop_temperature", None) is not None:
        cmd.extend(["--loop-temperature", str(args.loop_temperature)])
    if args.server_ip:
        cmd.extend(["--server-ip", args.server_ip])
    if getattr(args, "event_db_csv", ""):
        cmd.extend(["--event-db-csv", args.event_db_csv])

    _logger.info("abs-grpo 采集: events=%d generations=%d output=%s", args.games, args.workers, args.output)
    _logger.info("执行: %s", " ".join(cmd))
    env = os.environ.copy()
    env.setdefault("LLM_CHAIN_RL_LLM_URL", args.llm_url)
    env.setdefault("RULE_GEN_LLM_MODEL", args.model)
    env.setdefault("RULE_GEN_MODE", "llm")
    # 剧本模式开关：on → 不设（config_ipc 默认 True）；off → "false"
    if args.script_target == "off":
        env["IPC_ENABLE_SCRIPT_TARGET"] = "false"
    try:
        proc = subprocess.run(cmd, env=env, timeout=args.timeout, text=True)
    except subprocess.TimeoutExpired:
        _logger.error("abs-grpo 采集超时: %ss", args.timeout)
        return 1
    if proc.returncode != 0:
        _logger.error("abs-grpo 采集失败 rc=%d", proc.returncode)
        return proc.returncode
    _logger.info("abs-grpo 采集完成: %s", args.output)
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="数据采集: v103 游戏 → grpo_data.jsonl"
    )
    parser.add_argument("--games", type=int, default=10, help="总局数；abs-grpo 后端下表示事件组数")
    parser.add_argument("--workers", "-j", type=int, default=10, help="并发数；abs-grpo 后端下表示每事件 generation 数")
    parser.add_argument("--event-workers", type=int,
                        default=int(os.environ.get("LLM_CHAIN_RL_EVENT_WORKERS", "1")),
                        help="abs-grpo 后端：同时并发跑多少个事件 worker（每个 worker 串行 probe+rollout）")
    parser.add_argument("--output", "-o", required=True, help="输出 jsonl 路径")
    parser.add_argument(
        "--backend", choices=["v103", "abs-grpo"],
        default=os.environ.get("LLM_CHAIN_RL_COLLECT_BACKEND", "v103"),
        help="采集后端；默认 v103，abs-grpo 直接调用 llm_planner/grpo_abs_rollout.py 输出 grpo_data.jsonl",
    )
    parser.add_argument("--v103-path", default=DEFAULT_V103_PATH)
    parser.add_argument("--abs-grpo-path", default=os.environ.get("LLM_CHAIN_RL_ABS_GRPO_PATH", DEFAULT_ABS_GRPO_PATH))
    parser.add_argument("--planner-python", default=os.environ.get("LLM_PLANNER_PYTHON", DEFAULT_PLANNER_PYTHON))
    parser.add_argument("--abs-dir", default=os.environ.get("LLM_CHAIN_RL_ABS_DIR", ""), help="abs-grpo 后端输入 .abs 目录")
    parser.add_argument("--simulator-dir", default=DEFAULT_SIMULATOR_DIR)
    parser.add_argument("--llm-url", default=DEFAULT_LLM_URL)
    parser.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT)
    parser.add_argument("--work-dir", default=None, help="工作目录(默认临时目录)")
    parser.add_argument("--reward-config", default=None,
                        help="reward 超参数 YAML 配置文件路径（默认自动查找，仅 v103 后端使用）")
    parser.add_argument("--model", default=os.environ.get("EVENT_GATE_LORA", os.environ.get("RULE_GEN_LLM_MODEL", "rl_adapter")), help="abs-grpo event_gate（被训练）LoRA/模型名")
    parser.add_argument("--loop-model", default=os.environ.get("LOOP_LORA", "loop_decision_4b_lora"), help="abs-grpo loop（冻结）LoRA/模型名")
    parser.add_argument("--random-start-min", type=int, default=int(os.environ.get("LLM_CHAIN_RL_RANDOM_START_MIN", "1")))
    parser.add_argument("--random-start-max", type=int, default=int(os.environ.get("LLM_CHAIN_RL_RANDOM_START_MAX", "12000")))
    parser.add_argument("--event-wait-frames", type=int, default=int(os.environ.get("LLM_CHAIN_RL_EVENT_WAIT_FRAMES", "3000")))
    parser.add_argument("--rollout-max-event-frames", type=int, default=int(os.environ.get("LLM_CHAIN_RL_ROLLOUT_MAX_EVENT_FRAMES", "900")))
    parser.add_argument("--allowed-event-types", default=os.environ.get("LLM_CHAIN_RL_ALLOWED_EVENT_TYPES", "Gank,AttackDragon,PushTower,InvadeJungle_Level1"))
    parser.add_argument("--event-db-csv", default=os.environ.get("EVENT_DB_CSV", ""), help="abs-grpo 事件数据库 CSV；设置后跳过 probe 直接采样")
    parser.add_argument("--proxy-port-base", type=int, default=int(os.environ.get("LLM_CHAIN_RL_PROXY_PORT_BASE", "25700")))
    parser.add_argument("--seed", default=os.environ.get("LLM_CHAIN_RL_SEED", ""), help="透传给 abs-grpo rollout 的随机种子；留空表示不设")
    parser.add_argument("--server-ip", default=os.environ.get("LLM_CHAIN_RL_SERVER_IP", ""))
    parser.add_argument("--temperature", type=float, default=float(os.environ.get("RULE_GEN_LLM_TEMPERATURE", "0.7")))
    parser.add_argument("--max-tokens", type=int, default=int(os.environ.get("RULE_GEN_LLM_MAX_TOKENS", "4096")))
    parser.add_argument("--loop-temperature", type=float, default=None,
                        help="loop 采样温度。默认不注入（loop 用 llm_runtime.py 固定 0.1）；设 0 全链路 greedy")
    parser.add_argument("--debug-mode", choices=["detail", "normal", "off"], default=os.environ.get("DEBUG_MODE_LEVEL", "normal"))
    parser.add_argument("--script-target", choices=["on", "off"], default=os.environ.get("IPC_ENABLE_SCRIPT_TARGET", "on"),
                        help="敌方剧本控制: on=下发敌方指令(剧本模式), off=跳过敌方指令(真实模式)")
    args = parser.parse_args(argv)

    # 工作目录
    if args.work_dir:
        work_dir = Path(args.work_dir)
        work_dir.mkdir(parents=True, exist_ok=True)
    else:
        work_dir = Path(tempfile.mkdtemp(prefix="collect_"))

    if args.backend == "abs-grpo":
        return _run_abs_grpo_backend(args, work_dir)

    v103_output = work_dir / "_v103_output"
    v103_output.mkdir(parents=True, exist_ok=True)

    _logger.info("开始采集: games=%d workers=%d output=%s", args.games, args.workers, args.output)
    _logger.info("工作目录: %s", work_dir)

    # 1. 跑 v103
    event_gate_lora = os.environ.get("EVENT_GATE_LORA", "rl_adapter")
    loop_lora = os.environ.get("LOOP_LORA", "rl_adapter")

    success = _run_v103(
        v103_path=args.v103_path,
        output_dir=str(v103_output.resolve()),
        simulator_dir=args.simulator_dir,
        llm_url=args.llm_url,
        timeout=args.timeout,
        total_games=args.games,
        num_workers=args.workers,
        event_gate_lora=event_gate_lora,
        loop_lora=loop_lora,
    )
    if not success:
        _logger.error("v103 执行失败")
        return 1

    # 2. 找到 actions.json
    actions_files = sorted(v103_output.rglob("*_actions.json"))
    if not actions_files:
        _logger.error("未找到 actions.json")
        return 1
    _logger.info("找到 %d 个 actions.json", len(actions_files))

    # 3. 转换为 events/chains
    episode_dir = work_dir / "episode"
    episode_dir.mkdir(exist_ok=True)

    # 创建到 v103_output 的软链接（_convert_all_games 需要查找 llm_io.jsonl）
    link_target = episode_dir / "_v103_output"
    if not link_target.exists():
        link_target.symlink_to(v103_output)

    total_records = _convert_all_games(
        actions_files=actions_files,
        episode_dir=episode_dir,
        episode_id="collect",
        run_id="collect",
        iteration=0,
    )
    _logger.info("转换完成: %d 条 record", total_records)

    if total_records == 0:
        _logger.error("无有效记录")
        return 1

    # 4. 加载 trajectory 并计算 reward，输出 grpo_data.jsonl
    calc = build_reward_calculator(reward_config_path=args.reward_config)
    ef = EpisodeFiles(episode_dir)

    # 构建 loader（直接遍历 episode 目录）
    loader = TrajectoryLoader.__new__(TrajectoryLoader)
    loader.episodes_root = episode_dir.parent

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    n_ok = 0
    n_fail = 0
    n_small_group = 0

    # 先收集所有记录
    records: List[Dict[str, Any]] = []
    for traj in loader._iter_episode(ef):
        try:
            result = calc.compute(traj)
            # 构建 group_id: sgame_id + event_type + frame_bucket
            meta = traj.extra or {}
            event_type = meta.get("event_meta", {}).get("event_type", "") if isinstance(meta.get("event_meta"), dict) else ""
            if not event_type:
                event_type = meta.get("chain_meta", {}).get("event_type", "") if isinstance(meta.get("chain_meta"), dict) else "unknown"
            sgame_id = ""
            if isinstance(meta.get("event_meta"), dict):
                sgame_id = meta["event_meta"].get("sgame_id", "")

            frame_bucket = traj.frame_no // 1000

            group_id = f"{sgame_id}_{event_type}_{frame_bucket}"

            record = {
                "prompt": traj.prompt,
                "response": traj.response,
                "reward": float(result.total),
                "group_id": group_id,
                "meta": {
                    "sgame_id": sgame_id,
                    "event_type": event_type,
                    "frame": traj.frame_no,
                    "episode_id": traj.episode_id,
                    "event_id": traj.event_id,
                    "components": dict(result.components) if result.components else {},
                },
                # 临时字段，用于后续 chain 折扣递推
                "_successor_chain_info": meta.get("successor_chain_info"),
            }
            records.append(record)
            n_ok += 1
        except Exception as exc:
            n_fail += 1
            _logger.warning("reward 计算失败: %s", exc)

    # 4.5 后续 chain 折扣递推：对同一事件内的多个 chain 做 reward 折扣
    # 从 reward 配置中读取 gamma
    from .reward.real_calculator import RewardHyperParams
    _reward_params = RewardHyperParams.load(args.reward_config)
    _apply_successor_chain_discount(records, gamma=_reward_params.successor_chain_gamma)

    # 5. 写入 jsonl（移除临时字段）
    with open(output_path, "w", encoding="utf-8") as fp:
        for rec in records:
            rec.pop("_successor_chain_info", None)
            fp.write(json.dumps(rec, ensure_ascii=False) + "\n")

    _logger.info(
        "采集完成: %d 条输出, %d 失败, 输出文件: %s",
        n_ok, n_fail, output_path,
    )

    # 打印统计
    if records:
        rewards = [r["reward"] for r in records]
        _logger.info(
            "reward 统计: mean=%.4f min=%.4f max=%.4f non_zero=%d/%d",
            sum(rewards) / len(rewards),
            min(rewards),
            max(rewards),
            sum(1 for r in rewards if r != 0.0),
            len(rewards),
        )
        # group 统计
        from collections import Counter
        groups = Counter(r["group_id"] for r in records)
        _logger.info("group 数: %d, 最大组: %d 条, 最小组: %d 条",
                     len(groups), max(groups.values()), min(groups.values()))

    return 0


if __name__ == "__main__":
    sys.exit(main())
