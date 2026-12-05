"""
Overcooked SFT 蒸馏 —— 手写正样本测试脚本。

目的：跳过 LLM，用人工编写的 player1_chain / player2_chain 直接喂给 EpisodeRunner，
验证整条流水线（解析 → 校验 → 同步执行 → 计分）是否能产生 success=True。

用法：
    cd /path/to/workspace/SyncPlan && python test_handcrafted.py --layout simple

会输出：
    1) 当前 layout 的 ASCII 网格（含设施位置 / 玩家初始位置）
    2) 设施坐标列表
    3) 手写的双链 JSON
    4) EpisodeRunner.run 的结果（success / score / horizon_used / fail_*）
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys

# 顶层启动器：把 SyncPlan 根目录加入 sys.path
_HERE = os.path.dirname(os.path.abspath(__file__))
_SYNCPLAN_ROOT = _HERE
if _SYNCPLAN_ROOT not in sys.path:
    sys.path.insert(0, _SYNCPLAN_ROOT)
_ADAPTIVE_TOM_ROOT = os.path.abspath(os.path.join(_SYNCPLAN_ROOT, "..", "Adaptive-ToM"))
if _ADAPTIVE_TOM_ROOT not in sys.path:
    sys.path.insert(0, _ADAPTIVE_TOM_ROOT)
_ADAPTIVE_TOM_OVERCOOKED = os.path.join(_ADAPTIVE_TOM_ROOT, "overcooked")
if _ADAPTIVE_TOM_OVERCOOKED not in sys.path:
    sys.path.insert(0, _ADAPTIVE_TOM_OVERCOOKED)

from adapters.overcooked_adapter import OvercookedAdapter  # noqa: E402
from core.chain_executor import EpisodeRunner  # noqa: E402
from core.input_builder import build_input  # noqa: E402
from run_distill import _make_env  # noqa: E402

logger = logging.getLogger(__name__)


# ================================================================
# 手写的双链：每个 layout 一组
# ----------------------------------------------------------------
# 设计原则：
#   * SUCCESS_SCORE = 20 → 至少完成一份汤的递送（serving 一次 = +20）
#   * 完整流程：取 3 个洋葱 → 全部放入同一口锅 → 等待煮熟 → 取盘 → 盛汤 → 上菜
#   * 两个 player 协作：一个负责放洋葱，另一个负责取盘 + 盛汤 + 上菜
#   * 用 wait_entity 等待锅煮熟，避免靠延时硬等
# ================================================================

# simple 布局参考 ASCII：
#     XOSXX
#     X1  X
#     X  2X
#     XXPDX
#   walkable = (1,1),(2,1),(3,1),(1,2),(2,2),(3,2)
#   pot      = (2,3) ... 但需要 _make_env 实际打印来确认
HANDCRAFTED_CHAINS = {
    # simple 布局：
    #   y=0: XXPXX   pot(2,0)
    #   y=1: O 2 O   onion_dispenser(0,1), (4,1)；player2 起始 (3,1)
    #   y=2: X1  X   player1 起始 (1,2)
    #   y=3: XDXSX   dish_dispenser(1,3), serving(3,3)
    #   walkable = {(1,1),(2,1),(3,1),(1,2),(2,2),(3,2)}
    #
    # 协作流程（成功 = 上一份汤 +20）：
    #   player1：3 次（取洋葱 (0,1) → 投 pot(2,0)）→ 末尾让出 (2,1)
    #   player2：等 player1 第 1 次 move_to(1,1) 让位 → 取盘 → 等 pot 煮熟 → 盛汤 → 上菜
    #
    # 注意 wait_agents 的 1-based @index 必须与对方 chain 完全一致。
    "simple": (
        # player1_chain
        [
            "move_to(1,1)",                                  # 1
            "face(left)",                                    # 2
            "interact(onion_dispenser(0,1))",                # 3
            "move_to(2,1)",                                  # 4
            "face(up)",                                      # 5
            "interact(pot(2,0))",                            # 6
            "move_to(1,1)",                                  # 7
            "face(left)",                                    # 8
            "interact(onion_dispenser(0,1))",                # 9
            "move_to(2,1)",                                  # 10
            "face(up)",                                      # 11
            "interact(pot(2,0))",                            # 12
            "move_to(1,1)",                                  # 13
            "face(left)",                                    # 14
            "interact(onion_dispenser(0,1))",                # 15
            "move_to(2,1)",                                  # 16
            "face(up)",                                      # 17
            "interact(pot(2,0))",                            # 18
            "move_to(1,1)",                                  # 19  让出 (2,1) 给 player2
            "face(left)",                                    # 20  靠左墙站定
        ],
        # player2_chain
        [
            "wait_agents(player1,done,move_to(1,1)@1)",      # 1  等 player1 让出 (1,2)
            "move_to(1,2)",                                  # 2
            "face(down)",                                    # 3
            "interact(dish_dispenser(1,3))",                 # 4  取盘
            "wait_entity(pot(2,0),cooked,eq,true)",          # 5  等汤煮熟
            "move_to(2,1)",                                  # 6
            "face(up)",                                      # 7
            "interact(pot(2,0))",                            # 8  盛汤
            "move_to(3,2)",                                  # 9
            "face(down)",                                    # 10
            "interact(serving(3,3))",                        # 11  上菜 → +20
        ],
    ),
}


# ================================================================
# Inspect：打印 layout 信息，方便撰写 chain
# ================================================================


def inspect(env, layout_name: str) -> None:
    """打印当前 env 的布局/玩家/设施全部诊断信息。"""
    print("=" * 72)
    print(f"Layout: {layout_name}")
    print("=" * 72)

    print("\n--- terrain_mtx (raw) ---")
    for y, row in enumerate(env.mdp.terrain_mtx):
        print(f"y={y}: {''.join(row)}")

    print("\n--- valid player positions (walkable cells) ---")
    walkable = sorted(env.mdp.get_valid_player_positions())
    print(walkable)

    print("\n--- players ---")
    for idx, p in enumerate(env.state.get("players", [])):
        print(f"  player{idx+1}: position={p.get('position')}, "
              f"orientation={p.get('orientation')}, held={p.get('held_object')}")

    print("\n--- input (what LLM would see) ---")
    print(build_input(env, layout_name))


# ================================================================
# 主入口
# ================================================================


def _build_raw_response(c1, c2) -> str:
    return json.dumps({"player1_chain": c1, "player2_chain": c2}, ensure_ascii=False)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Overcooked distill handcrafted test")
    parser.add_argument("--layout", default="simple",
                        choices=["simple", "symmetric_room", "forced_coordination"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--horizon", type=int, default=100)
    parser.add_argument("--max_wait_steps", type=int, default=100)
    parser.add_argument("--inspect_only", action="store_true",
                        help="只打印布局/玩家/设施信息，不跑 EpisodeRunner")
    parser.add_argument("--player1", type=str, default=None,
                        help="可选：用 JSON 数组覆盖默认 player1_chain")
    parser.add_argument("--player2", type=str, default=None,
                        help="可选：用 JSON 数组覆盖默认 player2_chain")
    parser.add_argument("--log_level", default="INFO")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    env = _make_env(args.layout, args.horizon, args.seed)
    # _make_env 返回 (env, warmup_info)，此处只需 env
    if isinstance(env, tuple):
        env = env[0]
    # 取消 warmup：手写 chain 是基于 layout 的标准初始状态写的，
    # 这里直接 reset 抹掉 _warmup_randomize 带来的瞬移/手持/锅内播种。
    env.reset()
    adapter = OvercookedAdapter(config={
        "env_params": {"cook_time": getattr(env.mdp, "soup_cooking_time", 20)},
    })

    inspect(env, args.layout)

    if args.inspect_only:
        return 0

    # 取 chain：优先 CLI 覆盖，否则用预置
    if args.player1 and args.player2:
        c1 = json.loads(args.player1)
        c2 = json.loads(args.player2)
    else:
        chains = HANDCRAFTED_CHAINS.get(args.layout)
        if chains is None:
            print(f"\n[!] No handcrafted chain registered for layout={args.layout}.")
            print("    Pass --player1 / --player2 JSON arrays explicitly, or run --inspect_only first.")
            return 2
        c1, c2 = chains

    raw = _build_raw_response(c1, c2)
    print("\n--- handcrafted raw_response ---")
    print(raw)

    runner = EpisodeRunner(
        env=env, adapter=adapter,
        horizon=args.horizon, max_wait_steps=args.max_wait_steps,
    )
    result = runner.run(raw)

    print("\n--- EpisodeResult ---")
    print(f"  success         = {result.success}")
    print(f"  score           = {result.score}")
    print(f"  horizon_used    = {result.horizon_used}")
    print(f"  fail_stage      = {result.fail_stage}")
    print(f"  fail_reason     = {result.fail_reason}")
    return 0 if result.success else 1


if __name__ == "__main__":
    raise SystemExit(main())
