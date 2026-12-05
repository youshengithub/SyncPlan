"""
Overcooked SFT 蒸馏批量入口（顶层启动器）。

CLI 示例：

    # 单布局
    cd /path/to/workspace/SyncPlan && python run_distill.py \
        --layout simple --num_episodes 1000 --output_dir /path/to/workspace/Overcooked_exp/sft_data

    # 所有布局各 3000 条
    cd /path/to/workspace/SyncPlan && python run_distill.py \
        --layout all --num_episodes 3000 --output_dir /path/to/workspace/Overcooked_exp/sft_data

参数：
    --layout              三选一：simple / symmetric_room / forced_coordination
    --num_episodes        本次要采集的有效样本数（断点续跑时只跑差额）
    --seed                base_seed，每局 = base_seed + episode_id（默认 42）
    --horizon             单局最大步数（默认 100）
    --max_wait_steps      单条 wait 指令最大等待步数（默认 100）
    --workers             并发 worker 数（默认 12）
    --output_dir          SFT 输出目录
    --config              SyncPlan overcooked.yaml 路径（可选，默认相对本文件解析）
    --max_attempts        每个 episode_id 上限尝试次数（避免 LLM 抽风导致死循环；默认 3）
    --target              "valid" | "attempts"  停止条件：
                            valid     = 达到 num_episodes 条**成功**样本（默认）
                            attempts  = 达到 num_episodes 次尝试（不论成功失败）
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional

import yaml

# 让 SyncPlan 根目录可 import core / adapters / eia
_HERE = os.path.dirname(os.path.abspath(__file__))
_SYNCPLAN_ROOT = _HERE
if _SYNCPLAN_ROOT not in sys.path:
    sys.path.insert(0, _SYNCPLAN_ROOT)

# Overcooked 环境（提供 overcooked_env 与 overcooked_ai_py）
# 解析顺序：OVERCOOKED_ROOT（直接指向 Adaptive-ToM 根）> WORKSPACE_ROOT 下的
# Adaptive-ToM / adaptive-tom > 本文件上一级目录下的同名目录。
_WORKSPACE_ROOT = os.environ.get("WORKSPACE_ROOT", "/path/to/workspace")
_overcooked_candidates = [
    os.environ.get("OVERCOOKED_ROOT", ""),
    os.path.join(_WORKSPACE_ROOT, "Adaptive-ToM"),
    os.path.join(_WORKSPACE_ROOT, "adaptive-tom"),
    os.path.abspath(os.path.join(_SYNCPLAN_ROOT, "..", "Adaptive-ToM")),
    os.path.abspath(os.path.join(_SYNCPLAN_ROOT, "..", "adaptive-tom")),
]
_ADAPTIVE_TOM_ROOT = next(
    (c for c in _overcooked_candidates if c and os.path.isdir(c)),
    _overcooked_candidates[1],
)
if not os.path.isdir(_ADAPTIVE_TOM_ROOT):
    raise ImportError(
        "找不到 Overcooked 环境目录。请设置 OVERCOOKED_ROOT 指向包含 "
        "overcooked_env/ 与 overcooked_ai_py/ 的目录（见 README 第 1 步）。"
    )
if _ADAPTIVE_TOM_ROOT not in sys.path:
    sys.path.insert(0, _ADAPTIVE_TOM_ROOT)
# overcooked_ai_py lives at Adaptive-ToM/overcooked/overcooked_ai_py
_ADAPTIVE_TOM_OVERCOOKED = os.path.join(_ADAPTIVE_TOM_ROOT, "overcooked")
if _ADAPTIVE_TOM_OVERCOOKED not in sys.path:
    sys.path.insert(0, _ADAPTIVE_TOM_OVERCOOKED)

from overcooked_env.overcooked_grid import (  # noqa: E402
    OvercookedCoordinationEnv,
    accessable_counter_locations,
    shared_counter_locations,
)

from adapters.overcooked_adapter import OvercookedAdapter  # noqa: E402
from core.chain_executor import EpisodeRunner  # noqa: E402
from core.input_builder import build_input  # noqa: E402
from core.llm_client import GeminiOpenAIClient, LLMConfig, default_config_path  # noqa: E402

logger = logging.getLogger(__name__)


# ================================================================
# Output 字段：纯 JSON 字符串（无 markdown 包装）
# ================================================================


def _build_output_json(c1: List[str], c2: List[str]) -> str:
    return json.dumps(
        {"player1_chain": c1, "player2_chain": c2},
        ensure_ascii=False,
    )


# ================================================================
# 单局蒸馏（一个 worker 任务）
# ================================================================


def _seed_initial_objects(env: OvercookedCoordinationEnv) -> int:
    """
    第一阶段：往「干净的」初始 state 上播种物品，用于把开局散落态尽量铺满
    可能性空间。设计目标：单局开局 input 与「全空默认开局」相同的概率
    控制在 5% 以下。

    播种规则（在 mdp 层面构造 ObjectState 并 add_object 到 state）：

      A. pot（每个独立判定，70% 概率非空）
         - 69% 概率：1~2 颗 onion（未启动），soup state = ('onion', n, 0)
         - 1% 概率：满 3 颗 onion 已 cooked（('onion', 3, COOK_TIME)），
           模拟「上一锅刚煮好」。
         - 30% 概率：保持空。

      B. counter onion（70% 概率播种 1~3 个）
         - 在所有空闲可达 counter 中随机选 1~3 个位置放 onion。

      C. counter dish/plate（50% 概率播种 1~2 个）
         - 在所有剩余空闲 counter 中随机选 1~2 个位置放 dish。

      D. counter onion-soup（10% 概率播种 1 个 cooked soup 在 counter 上）
         - 模拟「partner 已盛好放下了」，让 LLM 学会拿汤直送的捷径。

      期望：~95% 的局至少触发一项；plot/counter/handheld 三个维度独立
      叠加，理论组合数 >> 100，能覆盖远超 100 条样本所需的多样性。

    返回实际播种的物体数量（仅计 counter+pot，不含手持）。
    """
    import numpy as _np
    from overcooked_ai_py.mdp.overcooked_mdp import ObjectState  # noqa: WPS433

    state = env.mdp_state
    mdp = env.mdp
    seeded = 0

    # COOK_TIME：未导出常量，从 mdp 实例读，缺省 20
    cook_time = getattr(mdp, "soup_cooking_time", 20)

    # ---- A. pot ----
    try:
        empty_pots = mdp.get_pot_states(state).get("empty", [])
    except Exception:  # noqa: BLE001
        empty_pots = list(mdp.get_pot_locations())
    for pot_loc in empty_pots:
        r = _np.random.rand()
        if r < 0.01:
            # 满 3 颗 + cooked（1% 概率）
            state.objects[pot_loc] = ObjectState(
                "soup", pot_loc, ("onion", 3, cook_time)
            )
            seeded += 1
        elif r < 0.70:
            # 1~2 颗 onion，未启动
            n = int(_np.random.randint(1, 3))
            state.objects[pot_loc] = ObjectState(
                "soup", pot_loc, ("onion", n, 0)
            )
            seeded += 1
        # else: 30% 保持空

    # ---- counter pool ----
    layout_name = env.layout_name
    # accessable_counter_locations 可能为空（如 random0/random1），
    # 此时使用 shared_counter_locations 作为备选
    counter_pool = list(accessable_counter_locations.get(layout_name, []))
    if not counter_pool:
        counter_pool = list(shared_counter_locations.get(layout_name, []))
    _np.random.shuffle(counter_pool)
    free_counters = [c for c in counter_pool if not state.has_object(c)]

    def _take_free(k: int):
        nonlocal free_counters
        picked, free_counters = free_counters[:k], free_counters[k:]
        return picked

    # ---- B. counter onion ----
    if free_counters and _np.random.rand() < 0.70:
        k = min(len(free_counters), int(_np.random.randint(1, 4)))  # 1~3
        for pos in _take_free(k):
            state.add_object(ObjectState("onion", pos), pos)
            seeded += 1

    # ---- C. counter dish ----
    if free_counters and _np.random.rand() < 0.50:
        k = min(len(free_counters), int(_np.random.randint(1, 3)))  # 1~2
        for pos in _take_free(k):
            state.add_object(ObjectState("dish", pos), pos)
            seeded += 1

    # ---- D. counter cooked soup（罕见但有教学价值的捷径态）----
    if free_counters and _np.random.rand() < 0.10:
        for pos in _take_free(1):
            state.add_object(
                ObjectState("soup", pos, ("onion", 3, cook_time)), pos
            )
            seeded += 1

    return seeded


def _randomize_player_facing_and_held(env: OvercookedCoordinationEnv) -> Dict[str, int]:
    """
    第三维度随机化：玩家的朝向 + 手持物品。

    - 朝向：每个 player 独立 100% 重抽（NORTH/SOUTH/EAST/WEST 均匀）。
    - 手持物品：每个 player 独立按以下概率分布：
        * 60% 空手（保持原状）
        * 20% 持 onion
        * 15% 持 dish (plate)
        * 5%  持 cooked soup（('onion', 3, cook_time)）

    返回 {"facing": 改朝向次数, "held": 手持物数}，用于 meta 回溯。
    朝向是「重抽」，新值可能与旧值相同，所以 facing 计数是「实际改变」次数。
    """
    import numpy as _np
    from overcooked_ai_py.mdp.actions import Direction  # noqa: WPS433
    from overcooked_ai_py.mdp.overcooked_mdp import ObjectState  # noqa: WPS433

    mdp = env.mdp
    cook_time = getattr(mdp, "soup_cooking_time", 20)
    dirs = list(Direction.ALL_DIRECTIONS)
    facing_changed = 0
    held_count = 0

    for player in env.mdp_state.players:
        # 朝向重抽
        idx = int(_np.random.randint(0, len(dirs)))
        new_orient = dirs[idx]
        if tuple(new_orient) != tuple(player.orientation):
            facing_changed += 1
        player.orientation = tuple(new_orient)

        # 手持物随机化（仅当当前空手时；若 player 已持物则不再覆盖避免冲突）
        if player.held_object is None:
            r = _np.random.rand()
            if r < 0.20:
                player.set_object(ObjectState("onion", player.position))
                held_count += 1
            elif r < 0.35:
                player.set_object(ObjectState("dish", player.position))
                held_count += 1
            elif r < 0.40:
                player.set_object(
                    ObjectState("soup", player.position, ("onion", 3, cook_time))
                )
                held_count += 1
            # else: 60% 保持空手

    return {"facing": facing_changed, "held": held_count}


def _warmup_randomize(env: OvercookedCoordinationEnv) -> Dict[str, int]:
    """
    Warmup 三维度随机化（每一维都独立、可叠加）：
      1) _seed_initial_objects：往 pot / counter 播种物品（开局散落态）。
      2) _teleport_player：1~3 次必生效的玩家位置瞬移，打散起点格子。
      3) _randomize_player_facing_and_held：朝向 100% 重抽、手持物 40% 概率非空。

    不调用 env._maybe_trigger_event()，避免冷却/概率门槛干扰。

    安全性：
      - _teleport_player 已过滤 current player positions → 两人永不同格。
      - 播种只往「空闲 counter」加 onion/dish/soup；soup 只入空 pot。
      - 兜底校验：万一 player 重叠则 env.reset() 回退到标准起点，
        计数清零返回。

    返回 {"seed", "teleport", "facing", "held"}，便于在样本 meta 中回溯。
    """
    import numpy as _np

    # ---- 阶段 1：物品播种 ----
    seed_count = _seed_initial_objects(env)

    # ---- 阶段 2：玩家位置瞬移（1~3 次必生效）----
    n_tp = int(_np.random.randint(1, 4))  # 1~3，含两端
    tp_count = 0
    for _ in range(n_tp):
        try:
            info = env._teleport_player()
            if info is not None:
                tp_count += 1
        except Exception as e:  # noqa: BLE001
            logger.warning(f"[Warmup] teleport_player raised, skip: {e}")
            continue

    # ---- 阶段 3：朝向 + 手持物随机化 ----
    fh = _randomize_player_facing_and_held(env)

    # 兜底：理论上不会发生，但万一两个 player 同格就回退到标准起点
    pp = list(env.mdp_state.player_positions)
    if len(pp) == 2 and pp[0] == pp[1]:
        logger.error(
            f"[Warmup] players overlap at {pp[0]} after warmup; "
            f"resetting environment to standard start."
        )
        env.reset()
        return {"seed": 0, "teleport": 0, "facing": 0, "held": 0}

    # 关键：把对 mdp_state 的所有修改同步刷新到 env.state（dict 快照）
    # 否则 build_input 等读 env.state 的下游会看到 reset 时的旧快照（"全空"）。
    env.state = env.mdp_state.to_dict()
    env._update_state()
    env.av_actions = env.get_avaliabe_actions()

    # 清理事件状态，避免污染后续 step（dynamic_events_enabled=False 实际上不会再触发，
    # 但显式归零更稳妥；event_log 仅用于诊断，不影响逻辑。）
    env.event_log.clear()
    env.last_event = None
    env.steps_since_last_event = 0
    env.step_count = 0
    return {
        "seed": seed_count,
        "teleport": tp_count,
        "facing": fh["facing"],
        "held": fh["held"],
    }


def _make_env(layout: str, horizon: int, seed: int) -> tuple:
    """
    每局独立 env；动态事件全部关闭（D18 / 8.2）。

    使用 seed 让本进程的 random / numpy 在 reset 前确定初始状态分布。
    返回 (env, warmup_info)，其中 warmup_info = {"seed": k1, "teleport": k2}。
    """
    random.seed(seed)
    try:
        import numpy as _np
        _np.random.seed(seed)
    except ImportError:
        pass

    env = OvercookedCoordinationEnv(
        layout_name=layout,
        max_steps=horizon,
        add_obj_pos=True,
        use_counter=True,
        dynamic_events_enabled=False,
    )
    env.reset()
    warmup_info = _warmup_randomize(env)
    return env, warmup_info


def _run_one_episode(
    *,
    layout: str,
    episode_id: int,
    seed: int,
    horizon: int,
    max_wait_steps: int,
    llm_client: GeminiOpenAIClient,
    llm_system_prompt: str,
    sft_instruction: str,
) -> Dict[str, Any]:
    """
    返回一条结果字典，含 success / sample / fail_record。

    策略：
      - 给 LLM 的 system prompt 包含 few-shot 示例（提高生成质量）
      - SFT 训练数据中保存的 instruction 是不含示例的 base prompt
    """
    env, warmup_info = _make_env(layout, horizon, seed)
    adapter = OvercookedAdapter(config={"env_params": {"cook_time": getattr(env.mdp, "soup_cooking_time", 20)}})

    # 构建 input（与蒸馏版完全一致）
    input_text = build_input(env, layout)

    # 调 LLM（使用包含 few-shot 的完整 prompt）
    try:
        raw = llm_client.chat(llm_system_prompt, input_text)
    except Exception as e:  # noqa: BLE001
        return {
            "success": False,
            "fail_record": {
                "episode_id": episode_id,
                "seed": seed,
                "fail_stage": "llm_api",
                "fail_reason": f"LLM API failed after retries: {e}",
                "step_count": 0,
            },
        }

    # 执行
    runner = EpisodeRunner(
        env=env, adapter=adapter,
        horizon=horizon, max_wait_steps=max_wait_steps,
    )
    result = runner.run(raw)

    if result.success:
        c1 = result.parsed_chain["player1_chain"] if result.parsed_chain else []
        c2 = result.parsed_chain["player2_chain"] if result.parsed_chain else []
        sample = {
            "instruction": sft_instruction,  # SFT 训练用：不含 few-shot
            "input": input_text,
            "output": _build_output_json(c1, c2),
            "meta": {
                "layout": layout,
                "seed": seed,
                "score": result.score,
                "horizon_used": result.horizon_used,
                "model": llm_client.model_name,
                "warmup_seed_objects": warmup_info.get("seed", 0),
                "warmup_teleport_count": warmup_info.get("teleport", 0),
                "warmup_facing_changes": warmup_info.get("facing", 0),
                "warmup_held": warmup_info.get("held", 0),
            },
        }
        return {"success": True, "sample": sample}

    return {
        "success": False,
        "fail_record": {
            "episode_id": episode_id,
            "seed": seed,
            "fail_stage": result.fail_stage,
            "fail_reason": result.fail_reason,
            "raw_response": result.raw_response,
            "parsed_chain": result.parsed_chain,
            "step_count": result.horizon_used,
        },
    }


# ================================================================
# 输出文件管理（断点续跑 + 线程安全写入）
# ================================================================


class JsonlWriter:
    """每个文件一把锁的 JSONL writer。"""

    def __init__(self, path: str):
        self.path = path
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self._lock = threading.Lock()
        self._fh = open(path, "a", encoding="utf-8")

    def write(self, obj: Dict[str, Any]) -> None:
        line = json.dumps(obj, ensure_ascii=False)
        with self._lock:
            self._fh.write(line + "\n")
            self._fh.flush()

    def close(self) -> None:
        with self._lock:
            try:
                self._fh.close()
            except Exception:
                pass

    @staticmethod
    def count_lines(path: str) -> int:
        if not os.path.exists(path):
            return 0
        n = 0
        with open(path, "r", encoding="utf-8") as f:
            for _ in f:
                n += 1
        return n


# ================================================================
# 主流程
# ================================================================


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Overcooked SFT distillation runner")
    ALL_LAYOUTS = ["random0", "simple", "symmetric_room", "random1"]
    parser.add_argument("--layout", required=True,
                        choices=ALL_LAYOUTS + ["forced_coordination", "all"])
    parser.add_argument("--num_episodes", type=int, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--horizon", type=int, default=100)
    parser.add_argument("--max_wait_steps", type=int, default=100)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--config", type=str, default=None,
                        help="SyncPlan/configs/overcooked.yaml path (default auto)")
    parser.add_argument("--max_attempts", type=int, default=3,
                        help="per-episode-id retry cap on transient errors")
    parser.add_argument(
        "--target", choices=["valid", "attempts"], default="valid",
        help="'valid' = collect num_episodes successful samples (default); "
             "'attempts' = run num_episodes attempts regardless of success",
    )
    parser.add_argument("--log_level", default="INFO")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    # 如果 --layout all，则依次为每个布局运行
    if args.layout == "all":
        logger.info(f"[Distill] === ALL mode: will run layouts {ALL_LAYOUTS} x {args.num_episodes} each ===")
        total_start = time.time()
        for layout_name in ALL_LAYOUTS:
            logger.info(f"[Distill] ======== Starting layout: {layout_name} ========")
            sub_argv = [
                "--layout", layout_name,
                "--num_episodes", str(args.num_episodes),
                "--seed", str(args.seed),
                "--horizon", str(args.horizon),
                "--max_wait_steps", str(args.max_wait_steps),
                "--workers", str(args.workers),
                "--output_dir", args.output_dir,
                "--max_attempts", str(args.max_attempts),
                "--target", args.target,
                "--log_level", args.log_level,
            ]
            if args.config:
                sub_argv += ["--config", args.config]
            main(sub_argv)
            logger.info(f"[Distill] ======== Finished layout: {layout_name} ========")
        total_elapsed = time.time() - total_start
        logger.info(f"[Distill] === ALL layouts done in {total_elapsed:.1f}s ===")
        return 0

    # 输出文件
    success_path = os.path.join(args.output_dir, f"{args.layout}.jsonl")
    failure_path = os.path.join(args.output_dir, f"{args.layout}_failures.jsonl")
    os.makedirs(args.output_dir, exist_ok=True)

    success_writer = JsonlWriter(success_path)
    failure_writer = JsonlWriter(failure_path)

    # 断点续跑：已有成功样本数
    existing = JsonlWriter.count_lines(success_path)
    logger.info(f"[Distill] Existing samples in {success_path}: {existing}")

    # 创建 LLM 客户端 + 加载 system prompt
    cfg_path = args.config or default_config_path()
    llm_client = GeminiOpenAIClient(config_path=cfg_path, temperature=0.9)

    # 加载 prompt：给 LLM 的包含 few-shot 示例（提高生成质量），
    # SFT 训练数据中保存的 instruction 是不含示例的 base prompt
    env_fragments_path = os.path.join(_SYNCPLAN_ROOT, "prompts", "overcooked", "env_fragments.yaml")
    with open(env_fragments_path, "r", encoding="utf-8") as f:
        _frag_data = yaml.safe_load(f) or {}
    _base_prompt = _frag_data.get("distill_system_prompt_base", "")
    _few_shot = _frag_data.get("few_shot_examples", "")
    # 给 LLM 的完整 prompt（含 few-shot 示例）
    if _base_prompt and _few_shot:
        llm_system_prompt = _base_prompt.replace(
            "Output the JSON object now.",
            _few_shot + "\n\n  Output the JSON object now."
        )
    else:
        llm_system_prompt = _base_prompt
    # SFT 训练数据中保存的 instruction：只保留简短角色描述，不含详细规则和 few-shot 示例
    sft_instruction = (
        "You are a planner for the cooperative cooking game **Overcooked**. "
        "Two players (player1, player2) share one kitchen and must work together "
        "to cook **one** onion soup and deliver it. The episode ends the moment "
        "the first soup is served."
    )

    logger.info(f"[Distill] LLM model={llm_client.model_name}")
    logger.info(f"[Distill] LLM prompt length (with few-shot): {len(llm_system_prompt)} chars")
    logger.info(f"[Distill] SFT instruction length (base only): {len(sft_instruction)} chars")

    # 任务调度
    target_total = args.num_episodes if args.target == "attempts" else (existing + args.num_episodes)
    success_count = existing
    attempt_count = 0
    next_episode_id = existing  # episode_id = current existing count; seed = base + episode_id

    # 简单基于"持续派发任务直至达到 target"的滚动调度，保证并发利用率
    pending: Dict[int, int] = {}  # future_id → episode_id
    futures = []

    t_start = time.time()

    def _need_more() -> bool:
        if args.target == "valid":
            return success_count < target_total
        return attempt_count < target_total

    def _submit(executor: ThreadPoolExecutor, eid: int):
        seed = args.seed + eid
        fut = executor.submit(
            _run_one_episode,
            layout=args.layout,
            episode_id=eid,
            seed=seed,
            horizon=args.horizon,
            max_wait_steps=args.max_wait_steps,
            llm_client=llm_client,
            llm_system_prompt=llm_system_prompt,
            sft_instruction=sft_instruction,
        )
        futures.append(fut)
        pending[id(fut)] = eid

    try:
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            # 预填充 worker 通道
            for _ in range(min(args.workers, max(1, target_total - attempt_count))):
                if not _need_more():
                    break
                _submit(executor, next_episode_id)
                next_episode_id += 1
                attempt_count += 1

            while futures:
                fut = next(as_completed(futures))
                futures.remove(fut)
                eid = pending.pop(id(fut), -1)

                try:
                    res = fut.result()
                except Exception as e:  # noqa: BLE001
                    logger.exception(f"[Distill] worker raised: {e}")
                    res = {
                        "success": False,
                        "fail_record": {
                            "episode_id": eid,
                            "seed": args.seed + eid,
                            "fail_stage": "worker_exception",
                            "fail_reason": str(e),
                            "step_count": 0,
                        },
                    }

                if res.get("success"):
                    success_writer.write(res["sample"])
                    success_count += 1
                    logger.info(
                        f"[Distill] ✅ ep={eid} success ({success_count}/{target_total if args.target=='valid' else 'attempts:'+str(target_total)})"
                    )
                else:
                    failure_writer.write(res["fail_record"])
                    logger.info(
                        f"[Distill] ❌ ep={eid} fail stage={res['fail_record'].get('fail_stage')} "
                        f"reason={res['fail_record'].get('fail_reason')!r:.120}"
                    )

                # 派发新任务
                if _need_more():
                    _submit(executor, next_episode_id)
                    next_episode_id += 1
                    attempt_count += 1

    finally:
        # 清理 director（无需特殊操作，OpenAI 客户端无持久连接）
        success_writer.close()
        failure_writer.close()

    elapsed = time.time() - t_start
    logger.info(
        f"[Distill] DONE layout={args.layout} success={success_count} attempts={attempt_count} "
        f"elapsed={elapsed:.1f}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
