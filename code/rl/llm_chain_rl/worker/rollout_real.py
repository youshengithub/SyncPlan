"""真实 Rollout 桥接脚本：调用 auto_generate_v103.py 启动多局游戏。

职责：
1. 调用 llm_planner/auto_generate_v103.py（N 局 -j M 并发）
2. 将 v103 产出文件转换为 TrajectoryLoader 期望的目录结构
   - 每个 llm_call 拆成独立的 events/*.pkl，使每次 LLM 决策都成为一条 reward record
3. 写出 done.flag / failed.flag

环境变量：
- LLM_CHAIN_RL_SIMULATOR_DIR: simulator 路径
 - LLM_CHAIN_RL_LLM_URL: vLLM 推理端口（默认 http://localhost:8000/v1）
- LLM_CHAIN_RL_V103_PATH: auto_generate_v103.py 路径
- LLM_CHAIN_RL_V103_TIMEOUT: 超时秒数（默认 1800）
- LLM_CHAIN_RL_V103_GAMES: 总局数（默认 100）
- LLM_CHAIN_RL_V103_WORKERS: 并发 worker 数（默认 100）
- EVENT_GATE_LORA: vLLM event_gate 模型名（默认 rl_adapter）
- LOOP_LORA: vLLM loop_decision 模型名（默认 rl_adapter）
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import pickle
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

logging.basicConfig(
    level=logging.INFO,
    format="[rollout_real] %(asctime)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
_logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 默认配置
# ---------------------------------------------------------------------------
DEFAULT_V103_PATH = "/path/to/workspace/llm_planner/auto_generate_v103.py"
DEFAULT_SIMULATOR_DIR = "/path/to/workspace/ai_simulator_repeated_20260122_11020117"
DEFAULT_LLM_URL = "http://localhost:8000/v1"
DEFAULT_TIMEOUT = 2400  # 40 分钟（100 局并发，单局 1000-1500s + 调度开销）
DEFAULT_GAMES = 100
DEFAULT_WORKERS = 100
DEFAULT_EVENT_GATE_LORA = "rl_adapter"
DEFAULT_LOOP_LORA = "rl_adapter"


def main(argv=None):
    parser = argparse.ArgumentParser(description="Real rollout via auto_generate_v103.py")
    parser.add_argument("--episode-dir", required=True)
    parser.add_argument("--run-id", default="")
    parser.add_argument("--iteration", type=int, default=0)
    parser.add_argument("--episode-id", default="")
    args = parser.parse_args(argv)

    episode_dir = Path(args.episode_dir)
    episode_dir.mkdir(parents=True, exist_ok=True)

    v103_path = os.environ.get("LLM_CHAIN_RL_V103_PATH", DEFAULT_V103_PATH)
    simulator_dir = os.environ.get("LLM_CHAIN_RL_SIMULATOR_DIR", DEFAULT_SIMULATOR_DIR)
    llm_url = os.environ.get("LLM_CHAIN_RL_LLM_URL", DEFAULT_LLM_URL)
    timeout = int(os.environ.get("LLM_CHAIN_RL_V103_TIMEOUT", str(DEFAULT_TIMEOUT)))
    total_games = int(os.environ.get("LLM_CHAIN_RL_V103_GAMES", str(DEFAULT_GAMES)))
    num_workers = int(os.environ.get("LLM_CHAIN_RL_V103_WORKERS", str(DEFAULT_WORKERS)))
    event_gate_lora = os.environ.get("EVENT_GATE_LORA", DEFAULT_EVENT_GATE_LORA)
    loop_lora = os.environ.get("LOOP_LORA", DEFAULT_LOOP_LORA)

    _logger.info(
        "开始执行 episode_id=%s iteration=%d games=%d workers=%d",
        args.episode_id, args.iteration, total_games, num_workers,
    )

    # 创建 v103 输出目录
    v103_output = episode_dir / "_v103_output"
    v103_output.mkdir(parents=True, exist_ok=True)

    try:
        # 1. 调用 v103：N 局，M 并发
        success = _run_v103(
            v103_path=v103_path,
            output_dir=str(v103_output),
            simulator_dir=simulator_dir,
            llm_url=llm_url,
            timeout=timeout,
            total_games=total_games,
            num_workers=num_workers,
            event_gate_lora=event_gate_lora,
            loop_lora=loop_lora,
        )

        if not success:
            _write_failure(episode_dir, "v103 进程执行失败或超时")
            sys.exit(1)

        # 2. 找到所有 *_actions.json
        actions_files = sorted(v103_output.rglob("*_actions.json"))
        if not actions_files:
            _write_failure(episode_dir, "v103 未产出任何 *_actions.json 文件")
            sys.exit(1)

        _logger.info("找到 %d 个 actions.json 文件", len(actions_files))

        # 3. 转换为 TrajectoryLoader 格式
        #    每个 llm_call 拆成独立的 event record
        total_records = _convert_all_games(
            actions_files=actions_files,
            episode_dir=episode_dir,
            episode_id=args.episode_id,
            run_id=args.run_id,
            iteration=args.iteration,
        )

        _logger.info("共产出 %d 条 reward record", total_records)

        # 3.5 统计击杀率（从 action_execution_log.txt 中解析）
        kill_stats = _compute_kill_rate(v103_output)
        if kill_stats:
            _logger.info(
                "击杀率统计: %d/%d (%.1f%%)",
                kill_stats["killed"], kill_stats["total"],
                kill_stats["kill_rate"] * 100,
            )
            # 写入 kill_stats.json 供 Dashboard 读取
            (episode_dir / "kill_stats.json").write_text(
                json.dumps(kill_stats, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

        # 4. 写出 done.flag
        (episode_dir / "done.flag").write_text("1", encoding="utf-8")
        _logger.info("成功完成 episode_id=%s, %d games, %d records",
                     args.episode_id, len(actions_files), total_records)
        sys.exit(0)

    except Exception as exc:
        _logger.exception("执行异常: %s", exc)
        _write_failure(episode_dir, f"异常: {exc}")
        sys.exit(1)


# ---------------------------------------------------------------------------
# v103 调用
# ---------------------------------------------------------------------------

def _run_v103(
    *,
    v103_path: str,
    output_dir: str,
    simulator_dir: str,
    llm_url: str,
    timeout: int,
    total_games: int,
    num_workers: int,
    event_gate_lora: str,
    loop_lora: str,
) -> bool:
    """调用 auto_generate_v103.py 跑 N 局 M 并发。

    等待 v103 进程自然完成（包括 proxy cooldown），
    或超时后强制终止。
    """
    cmd = [
        sys.executable, v103_path,
        str(total_games),
        "-j", str(num_workers),
        "-o", output_dir,
        "--simulator-dir", simulator_dir,
        "--", "--mode", "sft",
        "--llm-url", llm_url,
    ]
    _logger.info("执行: %s", " ".join(cmd))

    # 确保 LoRA 模型名和 LLM URL 传递给子进程
    env = os.environ.copy()
    env["EVENT_GATE_LORA"] = event_gate_lora
    env["LOOP_LORA"] = loop_lora
    env["LLM_CHAIN_RL_LLM_URL"] = llm_url

    # stdout/stderr 重定向到 DEVNULL（v103 自带日志文件），
    # 避免 pipe buffer 满导致子进程 deadlock
    try:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            cwd=os.path.dirname(v103_path),
            start_new_session=True,
            env=env,
        )
    except Exception as exc:
        _logger.error("v103 启动异常: %s", exc)
        return False

    output_path = Path(output_dir)
    deadline = time.time() + timeout

    try:
        while time.time() < deadline:
            ret = proc.poll()
            if ret is not None:
                if ret != 0:
                    _logger.error(
                        "v103 退出码=%d（详细日志见 output_dir 下的 auto_generate*.log）",
                        ret,
                    )
                    # 即便退出码非0，如果已产出 actions 则视为成功
                    if list(output_path.rglob("*_actions.json")):
                        _logger.info("v103 非零退出但已产出 actions，视为成功")
                        return True
                    return False
                _logger.info("v103 正常完成")
                return True

            # 定期报告进度
            actions_count = len(list(output_path.rglob("*_actions.json")))
            sim_count = _count_simulators()
            if actions_count > 0 or sim_count > 0:
                _logger.info(
                    "进度: %d/%d games 已产出 actions, %d simulator 运行中",
                    actions_count, total_games, sim_count,
                )

            time.sleep(30)

        # 超时
        _logger.error("v103 超时（%d 秒）", timeout)
        _kill_process_tree(proc.pid)
        proc.wait(timeout=10)
        if list(output_path.rglob("*_actions.json")):
            _logger.info("v103 超时但已产出部分 actions，视为成功")
            return True
        return False

    except Exception as exc:
        _logger.error("v103 监控异常: %s", exc)
        _kill_process_tree(proc.pid)
        return False


def _count_simulators() -> int:
    """统计运行中的 simulator 进程数。"""
    try:
        result = subprocess.run(
            ["pgrep", "-c", "-f", "sgame_simulator_repeated"],
            capture_output=True, text=True, timeout=3,
        )
        return int(result.stdout.strip()) if result.returncode == 0 else 0
    except Exception:
        return 0


def _kill_process_tree(pid: int) -> None:
    """终止进程及其所有子进程。"""
    import signal as _signal
    try:
        os.killpg(pid, _signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        pass
    time.sleep(2)
    try:
        os.killpg(pid, _signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


# ---------------------------------------------------------------------------
# 格式转换：每个 llm_call 拆成独立 reward record
# ---------------------------------------------------------------------------

# 游戏帧率（v103 默认 15fps）
_GAME_FPS = 15.0


def _convert_all_games(
    *,
    actions_files: List[Path],
    episode_dir: Path,
    episode_id: str,
    run_id: str,
    iteration: int,
) -> int:
    """将所有 v103 games 转换为 TrajectoryLoader 格式。

    每个 llm_call 拆成一个 events/*.pkl + 对应的 chains/*.json，
    使 TrajectoryLoader 对每个 LLM 决策产出一条 PlanTrajectory。
    """
    events_dir = episode_dir / "events"
    events_dir.mkdir(exist_ok=True)
    chains_dir = episode_dir / "chains"
    chains_dir.mkdir(exist_ok=True)

    # 加载所有 llm_io.jsonl（prompt/response 数据）
    llm_io_index = _load_llm_io_index(episode_dir / "_v103_output")
    # 加载 chain_completion.jsonl（真实 subtask 完成状态）
    chain_completion_index = _load_chain_completion_index(episode_dir / "_v103_output")

    record_idx = 0

    for actions_file in actions_files:
        try:
            raw = json.loads(actions_file.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            _logger.warning("跳过无法解析的 actions: %s (%s)", actions_file, exc)
            continue

        sgame_id = raw.get("sgame_id", "")
        llm_calls = raw.get("llm_calls", [])
        all_actions = raw.get("actions", {})  # action lifecycle 数据
        global_events = raw.get("global_events", [])

        # 建立 global_events 索引: frame → [event, ...]
        ge_by_frame: Dict[int, List[Dict]] = {}
        for ge in global_events:
            f = ge.get("frame", 0)
            ge_by_frame.setdefault(f, []).append(ge)

        # 按帧分组：同一帧的多条 llm_calls 代表同一次 LLM 决策（给不同英雄分配任务），
        # 应合并为一条 record（合并 action_ids），避免重复且确保 reward 计算完整。
        from collections import defaultdict
        calls_by_frame: Dict[int, List[Dict]] = defaultdict(list)
        for call in llm_calls:
            calls_by_frame[call.get("frame", 0)].append(call)

        n_skipped = 0
        n_merged = 0
        for call_frame, frame_calls in sorted(calls_by_frame.items()):
            # 查找对应的 prompt/response
            io_data = llm_io_index["by_frame"].get((sgame_id, call_frame), {})
            if not io_data:
                # 尝试用第一条 call 的 call_index 精确匹配
                first_call_index = frame_calls[0].get("call_index", 0)
                io_data = llm_io_index["by_call_index"].get((sgame_id, first_call_index), {})

            # 只保留有真实 LLM 调用的记录（有 prompt/response），
            # 跳过 rule_generate 每帧产出的执行状态快照
            if not io_data or not io_data.get("prompt"):
                n_skipped += len(frame_calls)
                continue

            # 合并同帧所有 llm_calls 的 action_ids 和 plan_cmds_by_hero
            merged_call = dict(frame_calls[0])  # 以第一条为基础
            if len(frame_calls) > 1:
                n_merged += len(frame_calls) - 1
                all_action_ids = []
                merged_plan_cmds: Dict[str, list] = {}
                merged_heroes: List[str] = []
                for c in frame_calls:
                    all_action_ids.extend(c.get("action_ids", []))
                    for hero, cmds in (c.get("plan_cmds_by_hero", {}) or {}).items():
                        merged_plan_cmds.setdefault(hero, []).extend(cmds if isinstance(cmds, list) else [])
                    merged_heroes.extend(c.get("heroes_planned", []))
                merged_call["action_ids"] = all_action_ids
                merged_call["plan_cmds_by_hero"] = merged_plan_cmds
                merged_call["heroes_planned"] = list(dict.fromkeys(merged_heroes))  # 去重保序

            prefix = f"{record_idx:04d}"

            # 写 events/*.pkl — 包含合并后的 llm_call 全部信息 + 真实执行数据
            event_data = _llm_call_to_event(
                merged_call, sgame_id, all_actions, ge_by_frame, io_data,
                chain_completion_index,
            )
            with open(events_dir / f"{prefix}.pkl", "wb") as fp:
                pickle.dump(event_data, fp)

            # 写 chains/*.json — 从 plan_by_hero 构造任务链
            chain_data = _llm_call_to_chain(merged_call)
            (chains_dir / f"{prefix}.json").write_text(
                json.dumps(chain_data, ensure_ascii=False),
                encoding="utf-8",
            )

            record_idx += 1

        if n_skipped:
            _logger.info("跳过 %d 条无 prompt 的帧级快照（仅保留真实 LLM 调用）", n_skipped)
        if n_merged:
            _logger.info("合并 %d 条同帧英雄记录（每次 LLM 调用 → 1 条 record）", n_merged)

    # ===== 后续 chain 折扣递推：对同一事件内的多个 chain 做 reward 折扣 =====
    _apply_successor_discount(events_dir, record_idx, chain_completion_index)

    # 写 _actions.json 汇总（TrajectoryLoader 需要这个文件来加载基本元信息）
    summary = {
        "episode_id": episode_id,
        "run_id": run_id,
        "iteration": iteration,
        "frame_no": 0,
        "prompt": "",
        "response": "",
        "schema_valid": True,
        "schema_errors": [],
        "total_games": len(actions_files),
        "total_llm_calls": record_idx,
    }
    (episode_dir / "_actions.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    return record_idx


def _load_llm_io_index(v103_output_dir: Path) -> Dict[str, Any]:
    """加载 v103 输出目录下所有 llm_io.jsonl，建立多级索引。

    返回 dict 包含:
      - "by_call_index": {(sgame_id, call_index) → record}  精确匹配
      - "by_frame": {(sgame_id, frame) → record}  帧级匹配（同帧多个 llm_call 共享同一 prompt/response）
    """
    by_call_index: Dict[tuple, Dict[str, Any]] = {}
    by_frame: Dict[tuple, Dict[str, Any]] = {}

    if not v103_output_dir.is_dir():
        return {"by_call_index": by_call_index, "by_frame": by_frame}

    io_files = list(v103_output_dir.rglob("llm_io.jsonl"))
    for io_file in io_files:
        try:
            for line in io_file.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    sgame_id = rec.get("sgame_id", "")
                    call_idx = rec.get("call_index", 0)
                    frame = rec.get("frame", 0)
                    by_call_index[(sgame_id, call_idx)] = rec
                    by_frame[(sgame_id, frame)] = rec
                except json.JSONDecodeError:
                    continue
        except OSError:
            continue

    total = len(by_call_index)
    if total:
        _logger.info("加载 %d 条 llm_io 记录（prompt/response）", total)
    return {"by_call_index": by_call_index, "by_frame": by_frame}


def _load_chain_completion_index(v103_output_dir: Path) -> Dict[str, Any]:
    """加载 chain_completion.jsonl，建立多级索引。

    chain_completion.jsonl 在事件结束时由 rule_generate_wrapper 写入，
    包含每个事件的真实 subtask 完成状态（基于 chain_manager 的执行进度）。

    返回 dict 包含:
      - "by_event": {(sgame_id, event_start_frame) → record}  事件级匹配（向后兼容）
      - "by_chain_frame": {(sgame_id, chain_gen_frame) → per_chain_record}  per-chain 精确匹配
      - "event_chains": {(sgame_id, event_start_frame) → [per_chain_record, ...]}  同事件所有 chain 列表
    """
    by_event: Dict[tuple, Dict[str, Any]] = {}
    by_chain_frame: Dict[tuple, Dict[str, Any]] = {}
    event_chains: Dict[tuple, List[Dict[str, Any]]] = {}

    if not v103_output_dir.is_dir():
        return {"by_event": by_event, "by_chain_frame": by_chain_frame, "event_chains": event_chains}

    cc_files = list(v103_output_dir.rglob("chain_completion.jsonl"))
    for cc_file in cc_files:
        try:
            for line in cc_file.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    sgame_id = rec.get("sgame_id", "")
                    event_start = rec.get("event_start_frame", 0)
                    by_event[(sgame_id, event_start)] = rec

                    # 建立 per-chain 索引
                    per_chain_list = rec.get("per_chain_completions", [])
                    if per_chain_list:
                        chains_for_event = []
                        for pc in per_chain_list:
                            chain_gen_frame = pc.get("chain_gen_frame", 0)
                            by_chain_frame[(sgame_id, chain_gen_frame)] = pc
                            chains_for_event.append(pc)
                        event_chains[(sgame_id, event_start)] = chains_for_event
                except json.JSONDecodeError:
                    continue
        except OSError:
            continue

    n_events = len(by_event)
    n_chains = len(by_chain_frame)
    if n_events:
        _logger.info("加载 %d 条 chain_completion 记录（%d 个 per-chain 记录）", n_events, n_chains)
    return {"by_event": by_event, "by_chain_frame": by_chain_frame, "event_chains": event_chains}


def _llm_call_to_event(
    call: Dict[str, Any],
    sgame_id: str,
    all_actions: Dict[str, Any],
    ge_by_frame: Dict[int, List[Dict]],
    io_data: Dict[str, Any],
    chain_completion_index: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """将单个 llm_call 转为 events/*.pkl 的数据结构。

    优先使用 per_chain_completions 中该 chain 独立的 subtask 完成状态。
    如果没有 per-chain 数据，fallback 到事件级 chain_completion 或 actions.json。
    """
    frame = call.get("frame", 0)
    event_type = call.get("event_type", "")
    heroes_planned = call.get("heroes_planned", [])
    meta = call.get("meta", {}) or {}
    extra_info = call.get("extra_info", {}) or {}
    diff = call.get("diff", {}) or {}
    event_params = call.get("event_params", {}) or {}

    # 本次 llm_call 创建的 action_ids
    action_ids = call.get("action_ids", [])

    subtask_outcomes = []
    acd_events = []
    global_idx = 0

    # ===== 优先使用 per-chain completion 数据（精确匹配该次 LLM 调用）=====
    pc_data = None  # per-chain 数据
    cc_data = None  # 事件级数据（fallback）
    if chain_completion_index:
        by_chain_frame = chain_completion_index.get("by_chain_frame", {})
        by_event = chain_completion_index.get("by_event", {})

        # 优先用当前帧精确匹配 per-chain 记录
        pc_data = by_chain_frame.get((sgame_id, frame))

        # fallback: 用 event_start_frame 匹配事件级记录
        if not pc_data:
            event_start_frame = io_data.get("event_start_frame", frame)
            # 如果当前帧就是 event_start_frame，说明是第一个 chain
            pc_data = by_chain_frame.get((sgame_id, event_start_frame))

        if not pc_data:
            # 最终 fallback: 事件级数据
            event_start_frame = io_data.get("event_start_frame", frame)
            cc_data = by_event.get((sgame_id, event_start_frame))
            if not cc_data:
                cc_data = by_event.get((sgame_id, frame))

    if pc_data and pc_data.get("subtask_completions"):
        # ===== 使用 per-chain 独立完成数据 =====
        for sc in pc_data["subtask_completions"]:
            is_timeout = sc.get("is_timeout", False)
            elapsed_frames = sc.get("elapsed_frames", 0)
            elapsed_s = elapsed_frames / _GAME_FPS if elapsed_frames else 0.0

            deadlock_durations = []
            if is_timeout:
                deadlock_durations.append(elapsed_s if elapsed_s > 0 else 5.0)

            subtask_outcomes.append({
                "subtask_index": global_idx,
                "completed": sc.get("completed", False),
                "elapsed_s": elapsed_s,
                "deadlock_durations_s": deadlock_durations,
                "hero": sc.get("hero", ""),
                "cmd": sc.get("action", ""),
                "final_state": "finish" if sc.get("completed") else "pending",
                "finish_reason": sc.get("method", ""),
            })
            global_idx += 1

        # ACD 事件：如果该 chain 因 regen 结束，记录一次 ACD
        end_reason = pc_data.get("end_reason", "")
        if end_reason == "regen":
            acd_events.append({
                "relative_t": 1.0,
                "kind": "regen",
                "hero": "",
                "action_id": "",
                "reason": "chain_regen",
            })

    elif cc_data and cc_data.get("subtask_completions"):
        # ===== Fallback: 事件级 chain_completion（旧格式兼容）=====
        for sc in cc_data["subtask_completions"]:
            is_timeout = sc.get("is_timeout", False)
            elapsed_frames = sc.get("elapsed_frames", 0)
            elapsed_s = elapsed_frames / _GAME_FPS if elapsed_frames else 0.0

            deadlock_durations = []
            if is_timeout:
                deadlock_durations.append(elapsed_s if elapsed_s > 0 else 5.0)

            subtask_outcomes.append({
                "subtask_index": global_idx,
                "completed": sc.get("completed", False),
                "elapsed_s": elapsed_s,
                "deadlock_durations_s": deadlock_durations,
                "hero": sc.get("hero", ""),
                "cmd": sc.get("action", ""),
                "final_state": "finish" if sc.get("completed") else "pending",
                "finish_reason": sc.get("method", ""),
            })
            global_idx += 1

        # ACD 事件：从 chain_completion 的 chain_gen_count 推断重规划次数
        chain_gen_count = cc_data.get("chain_gen_count", 1)
        if chain_gen_count > 1:
            for i in range(1, chain_gen_count):
                acd_events.append({
                    "relative_t": float(i) / max(chain_gen_count, 1),
                    "kind": "regen",
                    "hero": "",
                    "action_id": "",
                    "reason": "chain_regen",
                })
    else:
        # ===== Fallback: 从 all_actions 中提取（旧逻辑）=====
        for aid in action_ids:
            action_data = all_actions.get(aid, {})
            if not action_data:
                continue

            hero_name = action_data.get("hero_name", "")
            cmd = action_data.get("command", "") or action_data.get("original_command", "")
            final_state = action_data.get("final_state") or action_data.get("current_state", "pending")
            finish_reason = action_data.get("finish_reason", "") or ""
            created_frame = action_data.get("created_frame", 0) or 0
            finish_frame = action_data.get("finish_frame") or 0

            # 计算真实耗时
            if finish_frame and created_frame and finish_frame > created_frame:
                elapsed_s = (finish_frame - created_frame) / _GAME_FPS
            else:
                elapsed_s = 0.0

            # 判断是否完成
            completed = (final_state == "finish")

            # 检测死锁（timeout 相关的完成原因）
            deadlock_durations = []
            reason_lower = finish_reason.lower()
            if "timeout" in reason_lower or "deadlock" in reason_lower:
                deadlock_durations.append(elapsed_s if elapsed_s > 0 else 5.0)

            # 检测被重规划替换（ACD 事件）
            if "superseded" in reason_lower:
                acd_events.append({
                    "relative_t": float(global_idx) / max(len(action_ids), 1),
                    "kind": "superseded",
                    "hero": hero_name,
                    "action_id": aid,
                    "reason": finish_reason,
                })

            subtask_outcomes.append({
                "subtask_index": global_idx,
                "completed": completed,
                "elapsed_s": elapsed_s,
                "deadlock_durations_s": deadlock_durations,
                "hero": hero_name,
                "cmd": cmd,
                "final_state": final_state,
                "finish_reason": finish_reason,
            })
            global_idx += 1

        # 如果 action_ids 为空（reject 决策没有创建 actions），从 plan_cmds 构造
        if not subtask_outcomes:
            plan_cmds = call.get("plan_cmds_by_hero", {}) or {}
            source = plan_cmds if plan_cmds else (call.get("plan_by_hero", {}) or {})
            for hero_name, cmds in source.items():
                cmd_list = cmds if isinstance(cmds, list) else (cmds.get("cmds", []) if isinstance(cmds, dict) else [])
                for cmd in cmd_list:
                    subtask_outcomes.append({
                        "subtask_index": global_idx,
                        "completed": False,  # reject = 未执行
                        "elapsed_s": 0.0,
                        "deadlock_durations_s": [],
                        "hero": hero_name,
                        "cmd": cmd if isinstance(cmd, str) else str(cmd),
                        "final_state": "rejected_by_llm",
                        "finish_reason": "",
                    })
                    global_idx += 1

    # 提取 global_events 中本次调用相关的 latency 信息
    latency_sec = 0.0
    json_token_count = 0
    # 搜索附近帧的 llm_result_cached 事件
    for delta in range(0, 5):
        for ge in ge_by_frame.get(frame + delta, []):
            if ge.get("type") == "llm_result_cached":
                details = ge.get("details", {})
                # 匹配 llm_round
                if details.get("llm_round") == meta.get("llm_round"):
                    latency_sec = details.get("latency_sec", 0.0)
                    json_token_count = details.get("json_token_count", 0)
                    break
        if latency_sec > 0:
            break

    # phi_features: 战术态势
    phi_start = {"frame": frame}
    phi_end = {"frame": frame}
    if event_params:
        # 计算态势优势度
        my_count = event_params.get("my_participant_count", 0) or 0
        enemy_count = event_params.get("enemy_nearby_count", 0) or 0
        target_hp = event_params.get("target_hp_pct", 1.0) or 1.0
        # advantage: 己方人数优势 * 目标脆弱度
        advantage = (my_count / max(enemy_count, 1)) * (1.0 - target_hp)
        phi_start["advantage"] = 0.0
        phi_end["advantage"] = advantage
        phi_start["target_hp_pct"] = target_hp
        phi_end["target_hp_pct"] = target_hp

    # prompt / response（来自 llm_io.jsonl）
    prompt = io_data.get("prompt", "") or ""
    response = io_data.get("response", "") or ""

    return {
        "frame": frame,
        "event_type": event_type,
        "sgame_id": sgame_id,
        "heroes_planned": heroes_planned,
        "meta": meta,
        "extra_info": extra_info,
        "event_params": event_params,
        "diff": diff,
        "subtask_outcomes": subtask_outcomes,
        "acd_events": acd_events,
        "phi_features": {
            "start": phi_start,
            "end": phi_end,
        },
        "latency_sec": latency_sec,
        "json_token_count": json_token_count,
        "prompt": prompt,
        "response": response,
        "parse_failed": meta.get("parse_failed", False),
        # per-chain 元信息（供后续 chain 折扣计算使用）
        "event_start_frame": io_data.get("event_start_frame", frame),
        "chain_gen_frame": frame,
    }


def _llm_call_to_chain(call: Dict[str, Any]) -> Dict[str, Any]:
    """将单个 llm_call 转为 chains/*.json — 多英雄协同 action chain 结构。

    输出格式直接对应 PlanTrajectory.chain: Dict[str, List[Subtask]]
    即 {hero_name: [{"kind":..., "weight":..., "text":..., "extra":...}, ...], ...}

    一个 llm_call = 一个完整的多英雄 action chain = 一个 reward 单位。
    """
    # plan_cmds_by_hero 是实际命令：{hero: [cmd_str, ...]}
    plan_cmds = call.get("plan_cmds_by_hero", {}) or {}
    meta = call.get("meta", {}) or {}
    heroes_planned = call.get("heroes_planned", [])

    # 构建多英雄 chain：{hero_name: [subtask_dict, ...]}
    chain_by_hero: Dict[str, list] = {}

    for hero_name, cmds in plan_cmds.items():
        if not isinstance(cmds, list):
            continue
        subtasks = []
        for i, cmd in enumerate(cmds):
            cmd_str = cmd if isinstance(cmd, str) else str(cmd)
            subtasks.append({
                "kind": _infer_cmd_kind(cmd_str),
                "weight": 1.0,
                "text": cmd_str,
                "extra": {"index": i},
            })
        if subtasks:
            chain_by_hero[hero_name] = subtasks

    # 如果 plan_cmds_by_hero 为空，回退到 plan_by_hero
    if not chain_by_hero:
        plan_by_hero = call.get("plan_by_hero", {}) or {}
        for hero_name, plan in plan_by_hero.items():
            if isinstance(plan, list):
                subtasks = []
                for i, item in enumerate(plan):
                    item_str = item if isinstance(item, str) else str(item)
                    subtasks.append({
                        "kind": _infer_cmd_kind(item_str),
                        "weight": 1.0,
                        "text": item_str,
                        "extra": {"index": i},
                    })
                if subtasks:
                    chain_by_hero[hero_name] = subtasks
            elif isinstance(plan, dict):
                cmds = plan.get("cmds", []) or []
                subtasks = []
                for i, cmd in enumerate(cmds):
                    cmd_str = cmd if isinstance(cmd, str) else str(cmd)
                    subtasks.append({
                        "kind": _infer_cmd_kind(cmd_str),
                        "weight": 1.0,
                        "text": cmd_str,
                        "extra": {"index": i},
                    })
                if subtasks:
                    chain_by_hero[hero_name] = subtasks

    return {
        # 多英雄协同结构 — 直接被 _parse_chain 读取为 {hero: [Subtask, ...]}
        **chain_by_hero,
        # 元信息（_parse_chain 会忽略非-list value）
        "_meta": {
            "event_type": call.get("event_type", ""),
            "frame": call.get("frame", 0),
            "tactic_theme": meta.get("tactic_theme", ""),
            "reason": meta.get("reason", ""),
            "heroes_planned": heroes_planned,
        },
    }


def _apply_successor_discount(
    events_dir: Path,
    total_records: int,
    chain_completion_index: Dict[str, Any],
    gamma: float = 0.5,
) -> None:
    """对同一事件内的多个 chain 做后续 chain 折扣递推。

    注意：此处的 gamma 仅用于写入元信息，实际折扣计算在 collect.py 中完成。
    gamma 值从 reward_config.yaml 的 successor_chain_gamma 读取。

    逻辑：
    - 同一事件（相同 sgame_id + event_start_frame）内的多个 chain，按帧号排序
    - 从后往前递推：reward(A) += gamma * reward(B)
    - 在 event_data 中写入 successor_discount 字段，供 reward 计算时使用

    这样 A chain 的 reward 不仅反映自身执行进度，还包含后续 chain 的折扣贡献。
    """
    if not chain_completion_index:
        return

    event_chains = chain_completion_index.get("event_chains", {})
    if not event_chains:
        return

    # 加载所有 events，按 (sgame_id, event_start_frame) 分组
    events_by_event: Dict[tuple, List[tuple]] = {}  # key → [(prefix, event_data), ...]

    for i in range(total_records):
        prefix = f"{i:04d}"
        pkl_path = events_dir / f"{prefix}.pkl"
        if not pkl_path.exists():
            continue
        try:
            with open(pkl_path, "rb") as fp:
                event_data = pickle.load(fp)
        except Exception:
            continue

        sgame_id = event_data.get("sgame_id", "")
        event_start_frame = event_data.get("event_start_frame", 0)
        key = (sgame_id, event_start_frame)

        # 只处理有 per-chain 数据的事件
        if key in event_chains:
            events_by_event.setdefault(key, []).append((prefix, event_data))

    # 对每个事件内的多个 chain 做折扣递推
    n_discounted = 0
    for key, records in events_by_event.items():
        if len(records) <= 1:
            continue  # 单 chain 事件无需折扣

        # 按 chain_gen_frame 排序（时间顺序）
        records.sort(key=lambda x: x[1].get("chain_gen_frame", 0))

        # 从后往前递推：计算每个 chain 的 successor_discount
        # successor_discount[i] = gamma * successor_discount[i+1] + gamma * (后续 chain 的自身 completion 信号)
        # 简化实现：直接在 event_data 中记录 successor_chain_frames，
        # 让 reward 计算器在计算时做递推
        n_chains = len(records)
        for i in range(n_chains):
            prefix_i, event_data_i = records[i]
            # 记录后续 chain 的帧号列表和折扣因子
            successor_frames = [r[1].get("chain_gen_frame", 0) for r in records[i+1:]]
            event_data_i["successor_chain_info"] = {
                "chain_index": i,
                "total_chains_in_event": n_chains,
                "successor_frames": successor_frames,
                "gamma": gamma,
                "is_last_chain": (i == n_chains - 1),
            }

            # 重新写入 pkl
            pkl_path = events_dir / f"{prefix_i}.pkl"
            try:
                with open(pkl_path, "wb") as fp:
                    pickle.dump(event_data_i, fp)
                n_discounted += 1
            except Exception:
                pass

    if n_discounted:
        _logger.info("后续 chain 折扣递推: 更新 %d 条 event record", n_discounted)


def _infer_cmd_kind(text: str) -> str:
    """从命令文本推断类型。"""
    text_lower = text.lower()
    if "移动" in text_lower or "move" in text_lower:
        return "移动至"
    elif "击杀" in text_lower or "kill" in text_lower:
        return "击杀"
    elif "推塔" in text_lower or "push" in text_lower:
        return "推塔"
    elif "wait" in text_lower or "等待" in text_lower:
        return "等待"
    elif "攻击" in text_lower or "attack" in text_lower:
        return "攻击"
    else:
        return "其他"


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------

def _compute_kill_rate(v103_output: Path) -> Optional[Dict[str, Any]]:
    """从 v103 输出目录中解析 action_execution_log.txt，统计击杀率。

    返回:
        {"killed": int, "total": int, "kill_rate": float,
         "by_event_type": {event_type: {"killed": int, "total": int, "rate": float}}}
    """
    # 查找所有 action_execution_log.txt（在 replays/events/videos/<stem>/ 下）
    log_files = list(v103_output.rglob("action_execution_log.txt"))
    if not log_files:
        _logger.info("未找到 action_execution_log.txt，跳过击杀率统计")
        return None

    total_events = 0
    killed_events = 0
    by_event_type: Dict[str, Dict[str, int]] = {}  # {type: {killed, total}}

    import re

    for log_file in log_files:
        try:
            content = log_file.read_text(encoding="utf-8")
        except OSError:
            continue

        event_type = ""
        is_killed = False

        for line in content.split("\n"):
            line = line.strip()
            if line.startswith("事件类型:"):
                event_type = line.split(":", 1)[1].strip()
            elif line.startswith("结束原因:"):
                reason = line.split(":", 1)[1].strip()
                if "target_killed" in reason:
                    is_killed = True

        total_events += 1
        if is_killed:
            killed_events += 1

        if event_type:
            if event_type not in by_event_type:
                by_event_type[event_type] = {"killed": 0, "total": 0}
            by_event_type[event_type]["total"] += 1
            if is_killed:
                by_event_type[event_type]["killed"] += 1

    if total_events == 0:
        return None

    # 计算各事件类型的击杀率
    by_event_type_with_rate = {}
    for et, stats in by_event_type.items():
        rate = stats["killed"] / stats["total"] if stats["total"] > 0 else 0.0
        by_event_type_with_rate[et] = {
            "killed": stats["killed"],
            "total": stats["total"],
            "rate": round(rate, 4),
        }

    return {
        "killed": killed_events,
        "total": total_events,
        "kill_rate": round(killed_events / total_events, 4),
        "by_event_type": by_event_type_with_rate,
    }


def _write_failure(episode_dir: Path, reason: str) -> None:
    """写失败标记。"""
    (episode_dir / "failed.flag").write_text("1", encoding="utf-8")
    (episode_dir / "failure_reason.txt").write_text(reason, encoding="utf-8")
    _logger.error("失败: %s", reason)


if __name__ == "__main__":
    main()
