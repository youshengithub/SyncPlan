"""
SyncPlan Chain Executor — Overcooked 执行引擎（core 内部唯一真理源）

包含：
  - 指令格式校验（validate_chain）
  - A* 路径规划（_astar_next_step）
  - 单步动作决策（_decide_step_for_player）
  - PlayerRuntime / StepDecision / EpisodeResult / FailStage
  - EpisodeRunner（整局执行器，供顶层 run_distill.py 调用）

使用方：
  - core/director.py    → 在线逐帧调用（main.py / Adaptive-ToM 入口）
  - run_distill.py      → 离线整局蒸馏
  - test_handcrafted.py → 手写双链回归测试
"""

from __future__ import annotations

import heapq
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

from core.agent import SyncPlanAgent
from core.deadlock_detector import (
    StructuredWaitDeadlockDetector,
    WaitDeadlockDetector,
)
from core.parser import SyncPlanResponseParser
from core.wait_evaluator import evaluate_wait
from core.wait_parser import (
    WaitAgents,
    WaitCompound,
    WaitEntity,
    WaitParseError,
    WaitValidationError,
    parse_wait,
)

from adapters.overcooked_adapter import (
    OvercookedAdapter,
    is_player_at_interact_position,
    is_player_facing,
)

logger = logging.getLogger(__name__)

# ================================================================
# 指令格式校验正则（解析期使用）
# ================================================================

_MOVE_RE = re.compile(r"^move_to\((\d+),(\d+)\)$")
_FACE_RE = re.compile(r"^face\((up|down|left|right)\)$")
_INTERACT_RE = re.compile(r"^interact\(([a-z_]+\(\d+,\d+\))\)$")
_FACILITY_COORD_RE = re.compile(r"^([a-z_]+)\((\d+),(\d+)\)$")

ALLOWED_DIRECTIONS = {"up", "down", "left", "right"}
INTERACT_FACILITY_TYPES = {"pot", "onion_dispenser", "dish_dispenser", "serving", "counter"}

DIRECTION_VECTORS = {
    "up": (0, -1),
    "down": (0, 1),
    "left": (-1, 0),
    "right": (1, 0),
}

# Overcooked-AI 的 Action / Direction
# 本模块可能在任何 sys.path 配置之前被导入（例如 test_handcrafted），
# 所以先确保模拟器路径就位，再解析方向映射；否则映射为空会静默退化成字符串。
try:
    from .env_paths import ensure_overcooked_on_path
except ImportError:  # 直接以脚本方式运行本文件时
    from env_paths import ensure_overcooked_on_path

ensure_overcooked_on_path()

try:
    from overcooked_ai_py.mdp.actions import Action, Direction  # type: ignore
    DIR_NAME_TO_ACTION = {
        "up": Direction.NORTH,
        "down": Direction.SOUTH,
        "left": Direction.WEST,
        "right": Direction.EAST,
    }
    INTERACT_ACTION = Action.INTERACT
    STAY_ACTION = Action.STAY
except ImportError:  # pragma: no cover
    DIR_NAME_TO_ACTION = {}
    INTERACT_ACTION = "interact"
    STAY_ACTION = "stay"

# ================================================================
# 失败原因枚举
# ================================================================

class FailStage:
    PARSE = "parse"
    RUNTIME = "runtime"
    DEADLOCK = "deadlock"
    WAIT_TIMEOUT = "wait_timeout"
    HORIZON_EXHAUSTED = "horizon_exhausted"

# ================================================================
# Episode Result
# ================================================================

@dataclass
class EpisodeResult:
    success: bool
    fail_stage: Optional[str] = None
    fail_reason: Optional[str] = None
    score: int = 0
    horizon_used: int = 0
    raw_response: str = ""
    parsed_chain: Optional[Dict[str, List[str]]] = None

    def to_meta(self) -> Dict[str, Any]:
        return {
            "success": self.success,
            "fail_stage": self.fail_stage,
            "fail_reason": self.fail_reason,
            "score": self.score,
            "horizon_used": self.horizon_used,
        }

# ================================================================
# Per-player 运行时状态
# ================================================================

@dataclass
class PlayerRuntime:
    agent: SyncPlanAgent
    chain: List[str]
    cursor: int = 0  # 0-based 当前指令索引
    started_indices: Set[int] = field(default_factory=set)
    wait_steps: int = 0  # 当前 wait 指令已等待步数

    @property
    def has_more(self) -> bool:
        return self.cursor < len(self.chain)

    @property
    def current(self) -> Optional[str]:
        return self.chain[self.cursor] if self.has_more else None

# ================================================================
# 解析期校验
# ================================================================

def _validate_no_space_lowercase(instr: str) -> Optional[str]:
    """返回 None 表示通过；否则返回错误原因。"""
    if not isinstance(instr, str):
        return f"instruction is not a string: {type(instr).__name__}"
    if any(ch.isspace() for ch in instr) and not (" & " in instr or " | " in instr):
        return f"instruction contains forbidden whitespace: '{instr}'"
    # 大小写：除数字、( ) , @ & |  空格 外，其他字符必须是 a-z / _
    body = instr
    for ch in body:
        if ch.isalpha() and not ch.islower():
            return f"instruction must be lowercase, got: '{instr}'"
    return None

def _validate_wait_agents_refs(
    chain_self: List[str],
    chain_other: List[str],
    self_name: str,
    other_name: str,
) -> Optional[str]:
    """
    校验 self chain 中所有 wait_agents 的 (agent_name, instruction_text, instruction_index)
    一致性：
      - 引用的 agent_name 必须是 other_name（不允许等待自己）
      - @<index> 必须 1-based 在 other chain 范围内
      - instruction_text 必须 == chain_other[index-1]

    返回 None 表示通过；否则错误原因。
    """
    for i, instr in enumerate(chain_self):
        if "wait_agents(" not in instr:
            continue
        try:
            parsed = parse_wait(instr, valid_agents=["player1", "player2"])
        except (WaitParseError, WaitValidationError) as e:
            return f"{self_name} chain[{i}] wait parse error: {e}"
        # 提取所有 WaitAgents 子条件
        wa_list: List[WaitAgents] = []
        if isinstance(parsed, WaitAgents):
            wa_list.append(parsed)
        elif isinstance(parsed, WaitCompound):
            for c in parsed.conditions:
                if isinstance(c, WaitAgents):
                    wa_list.append(c)
        for wa in wa_list:
            if wa.agent_name == self_name:
                return (
                    f"{self_name} chain[{i}] cannot wait_agents on itself "
                    f"('{wa.agent_name}')"
                )
            if wa.agent_name != other_name:
                return (
                    f"{self_name} chain[{i}] wait_agents references unknown agent "
                    f"'{wa.agent_name}'"
                )
            idx1 = wa.instruction_index
            if idx1 < 1 or idx1 > len(chain_other):
                return (
                    f"{self_name} chain[{i}] wait_agents @{idx1} out of range "
                    f"(other chain has {len(chain_other)} instructions)"
                )
            actual = chain_other[idx1 - 1]
            if actual != wa.instruction_text:
                return (
                    f"{self_name} chain[{i}] wait_agents text mismatch: "
                    f"expected '{wa.instruction_text}' but {other_name}[{idx1}]='{actual}'"
                )
    return None

def validate_chain(
    chain: List[str],
    other_chain: List[str],
    self_name: str,
    other_name: str,
    valid_player_positions: Set[Tuple[int, int]],
    facility_positions: Dict[str, Set[Tuple[int, int]]],
) -> Optional[str]:
    """
    解析期对一条 chain 做完整校验。返回 None 表示通过；否则错误原因字符串。
    """
    if not isinstance(chain, list):
        return f"{self_name} chain is not a list"

    for i, instr in enumerate(chain):
        err = _validate_no_space_lowercase(instr)
        if err is not None:
            return f"{self_name}[{i}]: {err}"

        # 5 类分支
        m = _MOVE_RE.match(instr)
        if m:
            x, y = int(m.group(1)), int(m.group(2))
            if (x, y) not in valid_player_positions:
                return f"{self_name}[{i}] move_to({x},{y}) target is not walkable"
            continue

        m = _FACE_RE.match(instr)
        if m:
            if m.group(1) not in ALLOWED_DIRECTIONS:
                return f"{self_name}[{i}] invalid face direction"
            continue

        m = _INTERACT_RE.match(instr)
        if m:
            inner = m.group(1)
            mc = _FACILITY_COORD_RE.match(inner)
            if mc is None:
                return f"{self_name}[{i}] interact target malformed: '{inner}'"
            ftype = mc.group(1)
            fx, fy = int(mc.group(2)), int(mc.group(3))
            if ftype not in INTERACT_FACILITY_TYPES:
                return f"{self_name}[{i}] interact unsupported facility type: '{ftype}'"
            if (fx, fy) not in facility_positions.get(ftype, set()):
                return (
                    f"{self_name}[{i}] interact references {ftype}({fx},{fy}) "
                    f"which does not exist in this layout"
                )
            continue

        if instr.startswith("wait_entity(") or instr.startswith("wait_agents(") \
                or " & " in instr or " | " in instr:
            try:
                parse_wait(instr, valid_agents=["player1", "player2"])
            except (WaitParseError, WaitValidationError) as e:
                return f"{self_name}[{i}] wait parse error: {e}"
            continue

        return f"{self_name}[{i}] unknown instruction: '{instr}'"

    # wait_agents 的跨 chain 引用校验
    ref_err = _validate_wait_agents_refs(chain, other_chain, self_name, other_name)
    if ref_err is not None:
        return ref_err

    return None


def validate_chain_all_errors(
    chain: List[str],
    other_chain: List[str],
    self_name: str,
    other_name: str,
    valid_player_positions: Set[Tuple[int, int]],
    facility_positions: Dict[str, Set[Tuple[int, int]]],
) -> Tuple[List[str], int]:
    """
    逐条校验 chain 中的每一条指令，收集所有错误（不在第一个错误处停止）。

    与 validate_chain 的区别：
      - validate_chain：遇到第一个错误立即返回（用于执行前快速判断是否重试）
      - validate_chain_all_errors：遍历全部指令，返回完整错误列表（用于 reward 计算）

    Returns:
        (errors, total)
        errors : 所有失败指令的错误描述列表，格式与 validate_chain 一致
                 例如 ["player1[2] move_to(0,1) target is not walkable",
                        "player1[5] unknown instruction: 'foo'"]
        total  : chain 中指令总数（含成功和失败）
    """
    errors: List[str] = []

    if not isinstance(chain, list):
        return [f"{self_name} chain is not a list"], 0

    total = len(chain)

    for i, instr in enumerate(chain):
        err = _validate_no_space_lowercase(instr)
        if err is not None:
            errors.append(f"{self_name}[{i}]: {err}")
            continue

        # 5 类分支
        m = _MOVE_RE.match(instr)
        if m:
            x, y = int(m.group(1)), int(m.group(2))
            if (x, y) not in valid_player_positions:
                errors.append(f"{self_name}[{i}] move_to({x},{y}) target is not walkable")
            continue

        m = _FACE_RE.match(instr)
        if m:
            if m.group(1) not in ALLOWED_DIRECTIONS:
                errors.append(f"{self_name}[{i}] invalid face direction")
            continue

        m = _INTERACT_RE.match(instr)
        if m:
            inner = m.group(1)
            mc = _FACILITY_COORD_RE.match(inner)
            if mc is None:
                errors.append(f"{self_name}[{i}] interact target malformed: '{inner}'")
                continue
            ftype = mc.group(1)
            fx, fy = int(mc.group(2)), int(mc.group(3))
            if ftype not in INTERACT_FACILITY_TYPES:
                errors.append(f"{self_name}[{i}] interact unsupported facility type: '{ftype}'")
            elif (fx, fy) not in facility_positions.get(ftype, set()):
                errors.append(
                    f"{self_name}[{i}] interact references {ftype}({fx},{fy}) "
                    f"which does not exist in this layout"
                )
            continue

        if instr.startswith("wait_entity(") or instr.startswith("wait_agents(") \
                or " & " in instr or " | " in instr:
            try:
                parse_wait(instr, valid_agents=["player1", "player2"])
            except (WaitParseError, WaitValidationError) as e:
                errors.append(f"{self_name}[{i}] wait parse error: {e}")
            continue

        errors.append(f"{self_name}[{i}] unknown instruction: '{instr}'")

    # wait_agents 的跨 chain 引用校验（整体校验，不逐条拆分）
    ref_err = _validate_wait_agents_refs(chain, other_chain, self_name, other_name)
    if ref_err is not None:
        errors.append(ref_err)

    return errors, total


# ================================================================
# A* 路径规划（4 连通，对方 player 当障碍）
# ================================================================

def _astar_next_step(
    start: Tuple[int, int],
    goal: Tuple[int, int],
    walkable: Set[Tuple[int, int]],
    blocked: Set[Tuple[int, int]],
) -> Optional[Tuple[int, int]]:
    """
    返回从 start 朝 goal 的下一步坐标；起点 == 终点时返回 start；不可达返回 None。
    """
    if start == goal:
        return start

    def h(p: Tuple[int, int]) -> int:
        return abs(p[0] - goal[0]) + abs(p[1] - goal[1])

    open_heap: List[Tuple[int, int, Tuple[int, int]]] = []
    heapq.heappush(open_heap, (h(start), 0, start))
    came_from: Dict[Tuple[int, int], Tuple[int, int]] = {}
    g_score: Dict[Tuple[int, int], int] = {start: 0}

    counter = 0
    while open_heap:
        _, _, current = heapq.heappop(open_heap)
        if current == goal:
            # 回溯到 start 的下一格
            node = current
            while came_from.get(node) is not None and came_from[node] != start:
                node = came_from[node]
            return node

        cx, cy = current
        for dx, dy in DIRECTION_VECTORS.values():
            nb = (cx + dx, cy + dy)
            if nb not in walkable:
                continue
            if nb in blocked and nb != goal:
                continue
            tentative = g_score[current] + 1
            if tentative < g_score.get(nb, 10 ** 9):
                g_score[nb] = tentative
                came_from[nb] = current
                counter += 1
                heapq.heappush(open_heap, (tentative + h(nb), counter, nb))
    return None

# ================================================================
# 单步动作决策
# ================================================================

@dataclass
class StepDecision:
    """一个 player 在这一帧的执行结果。"""
    action: Any  # Action.STAY / Action.INTERACT / Direction.* | str
    advance: bool = False  # 该指令是否在本帧完成（done 事件）
    fail_reason: Optional[str] = None  # 立即失败的原因（None=继续）
    is_wait: bool = False  # 当前指令是否是 wait（用于死锁检测）

def _orient_name(orientation) -> Optional[str]:
    if orientation is None:
        return None
    if isinstance(orientation, list):
        orientation = tuple(orientation)
    for n, v in DIRECTION_VECTORS.items():
        if tuple(orientation) == v:
            return n
    return None

def _decide_step_for_player(
    rt: PlayerRuntime,
    other_rt: PlayerRuntime,
    state: Dict[str, Any],
    adapter: OvercookedAdapter,
    walkable: Set[Tuple[int, int]],
    all_agents: List[SyncPlanAgent],
    step: int,
    sync_ablation: Optional[str] = None,
) -> StepDecision:
    """
    给定一个 player 的当前 runtime + state，决定本帧底层动作。
    返回 StepDecision；调用方负责把 advance=True 时的 done 事件落账并 cursor++。

    注意：本函数不修改 rt（除 wait_steps）；advance / fail 由调用方处理。
    """
    if not rt.has_more:
        return StepDecision(action=STAY_ACTION)

    instr = rt.current  # type: ignore[assignment]
    agent_idx = rt.agent.agent_idx
    me = state["players"][agent_idx]
    my_pos = tuple(me["position"])
    my_orient = _orient_name(me.get("orientation"))

    # ----------- move_to -----------
    m = _MOVE_RE.match(instr)
    if m:
        target = (int(m.group(1)), int(m.group(2)))
        if my_pos == target:
            return StepDecision(action=STAY_ACTION, advance=True)
        # 对方位置作为障碍
        try:
            other_pos = tuple(state["players"][other_rt.agent.agent_idx]["position"])
        except Exception:  # noqa: BLE001
            other_pos = None
        blocked = {other_pos} if other_pos else set()
        nxt = _astar_next_step(my_pos, target, walkable, blocked)
        if nxt is None or nxt == my_pos:
            return StepDecision(action=STAY_ACTION)
        # 转换为方向键
        dx = nxt[0] - my_pos[0]
        dy = nxt[1] - my_pos[1]
        for name, vec in DIRECTION_VECTORS.items():
            if vec == (dx, dy):
                return StepDecision(action=DIR_NAME_TO_ACTION[name])
        return StepDecision(action=STAY_ACTION)

    # ----------- face -----------
    m = _FACE_RE.match(instr)
    if m:
        direction = m.group(1)
        if my_orient == direction:
            return StepDecision(action=STAY_ACTION, advance=True)
        # 校验：朝向相邻格不是 walkable 空地（必须是设施/墙）
        dx, dy = DIRECTION_VECTORS[direction]
        front = (my_pos[0] + dx, my_pos[1] + dy)
        if front in walkable:
            return StepDecision(
                action=STAY_ACTION,
                fail_reason=(
                    f"face({direction}) at {my_pos} would actually move "
                    f"(front cell {front} is walkable)"
                ),
            )
        # 发出方向键 → 环境会原地转身
        return StepDecision(action=DIR_NAME_TO_ACTION[direction])

    # ----------- interact -----------
    m = _INTERACT_RE.match(instr)
    if m:
        inner = m.group(1)
        mc = _FACILITY_COORD_RE.match(inner)
        if mc is None:
            return StepDecision(action=STAY_ACTION, fail_reason=f"interact malformed: {instr}")
        target_pos = (int(mc.group(2)), int(mc.group(3)))
        if not is_player_at_interact_position(me, target_pos, state):
            return StepDecision(
                action=STAY_ACTION,
                fail_reason=(
                    f"{rt.agent.name} interact{inner} but player at {my_pos} "
                    f"is not adjacent to {target_pos}"
                ),
            )
        if not is_player_facing(me, target_pos, state):
            return StepDecision(
                action=STAY_ACTION,
                fail_reason=(
                    f"{rt.agent.name} interact{inner} but player facing {my_orient} "
                    f"is not toward {target_pos}"
                ),
            )
        # 注意：advance/done 由调用方在「环境推进后」用 check_task_completion 验证
        return StepDecision(action=INTERACT_ACTION)

    # ----------- wait_* -----------
    if instr.startswith("wait_entity(") or instr.startswith("wait_agents(") \
            or " & " in instr or " | " in instr:
        try:
            parsed = parse_wait(instr, valid_agents=["player1", "player2"])
        except (WaitParseError, WaitValidationError) as e:
            return StepDecision(action=STAY_ACTION, fail_reason=f"wait parse error: {e}")

        # 同步消融：按类型把被消融的原语视为「已满足」，从判定中剔除
        parsed = _apply_sync_ablation(parsed, sync_ablation)
        if parsed is None:
            return StepDecision(action=STAY_ACTION, advance=True, is_wait=True)

        # 注入 mdp 让 adapter.resolve_entity 能查 terrain
        ctx = state
        ok = bool(evaluate_wait(parsed, all_agents, ctx, adapter))
        if ok:
            return StepDecision(action=STAY_ACTION, advance=True, is_wait=True)
        return StepDecision(action=STAY_ACTION, is_wait=True)

    return StepDecision(
        action=STAY_ACTION,
        fail_reason=f"unknown instruction at runtime: '{instr}'",
    )


def _apply_sync_ablation(parsed, sync_ablation: Optional[str]):
    """
    Sync ablation: strip the corresponding wait primitive from evaluation.

    - None / 'full' / 'wo_deadlock'  -> return as-is
    - 'wo_wait_agents'               -> drop WaitAgents conditions
    - 'wo_wait_entity'               -> drop WaitEntity conditions
    - 'wo_both'                      -> drop all wait conditions

    Returns None when all conditions are dropped (caller advances immediately).
    """
    if sync_ablation in (None, "full", "wo_deadlock"):
        return parsed

    def keep(cond):
        if sync_ablation == "wo_wait_agents":
            return not isinstance(cond, WaitAgents)
        if sync_ablation == "wo_wait_entity":
            return not isinstance(cond, WaitEntity)
        if sync_ablation == "wo_both":
            return False
        return True

    if isinstance(parsed, WaitCompound):
        kept = [c for c in parsed.conditions if keep(c)]
        if not kept:
            return None
        if len(kept) == 1:
            return kept[0]
        parsed.conditions = kept
        return parsed

    return parsed if keep(parsed) else None

# ================================================================
# Episode Runner（整局执行器，供蒸馏使用）
# ================================================================

class EpisodeRunner:
    """
    一局执行器。失败即丢弃，不向 LLM 反馈。

    使用方式：
        runner = EpisodeRunner(env, adapter, horizon=100, max_wait_steps=100)
        result = runner.run(raw_response)
    """

    SUCCESS_SCORE = 20

    def __init__(
        self,
        env,
        adapter: OvercookedAdapter,
        horizon: int = 100,
        max_wait_steps: int = 100,
        wait_deadlock_threshold: int = 30,
    ):
        self.env = env
        self.adapter = adapter
        self.horizon = horizon
        self.max_wait_steps = max_wait_steps

        self._counter_deadlock = WaitDeadlockDetector(threshold=wait_deadlock_threshold)
        self._struct_deadlock = StructuredWaitDeadlockDetector()

    # ----------------------------------------------------------------
    # Layout 信息提取
    # ----------------------------------------------------------------

    def _walkable_set(self) -> Set[Tuple[int, int]]:
        return set(tuple(p) for p in self.env.mdp.get_valid_player_positions())

    def _facility_positions(self) -> Dict[str, Set[Tuple[int, int]]]:
        out: Dict[str, Set[Tuple[int, int]]] = {
            "pot": set(),
            "onion_dispenser": set(),
            "dish_dispenser": set(),
            "serving": set(),
            "counter": set(),
        }
        terrain = self.env.mdp.terrain_mtx
        for y, row in enumerate(terrain):
            for x, ch in enumerate(row):
                if ch == "P":
                    out["pot"].add((x, y))
                elif ch == "O":
                    out["onion_dispenser"].add((x, y))
                elif ch == "D":
                    out["dish_dispenser"].add((x, y))
                elif ch == "S":
                    out["serving"].add((x, y))
                elif ch == "X":
                    out["counter"].add((x, y))
        return out

    # ----------------------------------------------------------------
    # 主入口
    # ----------------------------------------------------------------

    def run(self, raw_response: str) -> EpisodeResult:
        """
        参数：
            raw_response: LLM 原始响应（含可能的 markdown 包装）
        """
        # 1) 解析 JSON 对象
        try:
            c1, c2 = SyncPlanResponseParser.parse_dual_chain(raw_response)
        except (ValueError, KeyError) as e:
            return EpisodeResult(
                success=False, fail_stage=FailStage.PARSE,
                fail_reason=f"parse_dual_chain failed: {e}",
                raw_response=raw_response,
            )

        # 2) 解析期校验
        walkable = self._walkable_set()
        facilities = self._facility_positions()

        for self_name, self_chain, other_chain, other_name in [
            ("player1", c1, c2, "player2"),
            ("player2", c2, c1, "player1"),
        ]:
            err = validate_chain(
                self_chain, other_chain, self_name, other_name, walkable, facilities,
            )
            if err is not None:
                return EpisodeResult(
                    success=False, fail_stage=FailStage.PARSE,
                    fail_reason=err, raw_response=raw_response,
                    parsed_chain={"player1_chain": c1, "player2_chain": c2},
                )

        # 3) 同步执行
        agent1 = SyncPlanAgent(agent_idx=0, name="player1")
        agent2 = SyncPlanAgent(agent_idx=1, name="player2")
        all_agents = [agent1, agent2]

        rt1 = PlayerRuntime(agent=agent1, chain=c1)
        rt2 = PlayerRuntime(agent=agent2, chain=c2)

        score = 0
        step = 0
        prev_state = self._snapshot_state()

        while step < self.horizon:
            # 没有更多指令 → 双方 stay
            if not rt1.has_more and not rt2.has_more:
                break

            curr_state = self._snapshot_state()

            # record start 事件（仅一次）
            for rt in (rt1, rt2):
                if rt.has_more and rt.cursor not in rt.started_indices:
                    rt.agent.record_event(
                        event_type="start",
                        instruction_text=rt.current,  # type: ignore[arg-type]
                        instruction_index=rt.cursor + 1,
                        step=step,
                    )
                    rt.started_indices.add(rt.cursor)

            # 决定双方动作
            d1 = _decide_step_for_player(
                rt1, rt2, curr_state, self.adapter, walkable, all_agents, step,
            )
            if d1.fail_reason:
                return EpisodeResult(
                    success=False, fail_stage=FailStage.RUNTIME,
                    fail_reason=f"player1: {d1.fail_reason}",
                    score=score, horizon_used=step, raw_response=raw_response,
                    parsed_chain={"player1_chain": c1, "player2_chain": c2},
                )
            d2 = _decide_step_for_player(
                rt2, rt1, curr_state, self.adapter, walkable, all_agents, step,
            )
            if d2.fail_reason:
                return EpisodeResult(
                    success=False, fail_stage=FailStage.RUNTIME,
                    fail_reason=f"player2: {d2.fail_reason}",
                    score=score, horizon_used=step, raw_response=raw_response,
                    parsed_chain={"player1_chain": c1, "player2_chain": c2},
                )

            # wait 步数累加 / 超时检测
            for rt, d in [(rt1, d1), (rt2, d2)]:
                if rt.has_more and d.is_wait and not d.advance:
                    rt.wait_steps += 1
                    if rt.wait_steps > self.max_wait_steps:
                        return EpisodeResult(
                            success=False, fail_stage=FailStage.WAIT_TIMEOUT,
                            fail_reason=f"{rt.agent.name} wait_steps exceeded {self.max_wait_steps} on '{rt.current}'",
                            score=score, horizon_used=step, raw_response=raw_response,
                            parsed_chain={"player1_chain": c1, "player2_chain": c2},
                        )
                else:
                    rt.wait_steps = 0

            # wait 同帧命中：advance=True 的 wait → cursor++ 并立即记 done
            for rt, d in [(rt1, d1), (rt2, d2)]:
                if d.advance and d.is_wait and rt.has_more:
                    rt.agent.record_event(
                        event_type="done",
                        instruction_text=rt.current,  # type: ignore[arg-type]
                        instruction_index=rt.cursor + 1,
                        step=step,
                    )
                    rt.cursor += 1

            # 计数器死锁检测
            chained = [r for r in (rt1, rt2) if r.has_more]
            all_in_wait = bool(chained) and all(d.is_wait for r, d in zip([rt1, rt2], [d1, d2]) if r.has_more)
            no_progress = all_in_wait and not (d1.advance or d2.advance)
            if self._counter_deadlock.update(all_in_wait, no_progress):
                return EpisodeResult(
                    success=False, fail_stage=FailStage.DEADLOCK,
                    fail_reason="counter-style wait deadlock",
                    score=score, horizon_used=step, raw_response=raw_response,
                    parsed_chain={"player1_chain": c1, "player2_chain": c2},
                )

            # 结构化死锁检测
            wait_map: Dict[str, Any] = {}
            for rt, d in [(rt1, d1), (rt2, d2)]:
                if rt.has_more and d.is_wait and not d.advance:
                    instr = rt.current
                    if instr and ("wait_agents(" in instr):
                        try:
                            parsed_wait = parse_wait(instr, valid_agents=["player1", "player2"])
                            if isinstance(parsed_wait, (WaitAgents, WaitCompound)):
                                wait_map[rt.agent.name] = parsed_wait
                        except (WaitParseError, WaitValidationError):
                            pass
            if self._struct_deadlock.check(wait_map):
                return EpisodeResult(
                    success=False, fail_stage=FailStage.DEADLOCK,
                    fail_reason="structured wait_agents cycle",
                    score=score, horizon_used=step, raw_response=raw_response,
                    parsed_chain={"player1_chain": c1, "player2_chain": c2},
                )

            # 执行 env step
            joint = [d1.action, d2.action]
            try:
                state_after, reward, _ = self.env.step(joint)
            except Exception as e:  # noqa: BLE001
                return EpisodeResult(
                    success=False, fail_stage=FailStage.RUNTIME,
                    fail_reason=f"env.step failed: {e}",
                    score=score, horizon_used=step, raw_response=raw_response,
                    parsed_chain={"player1_chain": c1, "player2_chain": c2},
                )
            score += int(reward or 0)
            step += 1

            # 验证 move_to / face / interact 完成
            curr_state_after = self._snapshot_state()
            for rt in (rt1, rt2):
                if not rt.has_more:
                    continue
                instr = rt.current  # type: ignore[assignment]
                if instr is None or instr.startswith("wait_entity(") or instr.startswith("wait_agents(") \
                        or " & " in instr or " | " in instr:
                    continue  # wait 已在前面处理
                done = self.adapter.check_task_completion(
                    instr, prev_state, curr_state_after, agent_idx=rt.agent.agent_idx,
                )
                if done:
                    rt.agent.record_event(
                        event_type="done",
                        instruction_text=instr,
                        instruction_index=rt.cursor + 1,
                        step=step,
                    )
                    rt.cursor += 1
                else:
                    # interact 未完成 → 立即失败
                    if instr.startswith("interact("):
                        return EpisodeResult(
                            success=False, fail_stage=FailStage.RUNTIME,
                            fail_reason=(
                                f"{rt.agent.name} interact failed (semantic mismatch): "
                                f"'{instr}'"
                            ),
                            score=score, horizon_used=step, raw_response=raw_response,
                            parsed_chain={"player1_chain": c1, "player2_chain": c2},
                        )
                    # move_to / face 未完成 → 继续下一帧推进

            prev_state = curr_state_after

            # 终局：score >= SUCCESS_SCORE
            if score >= self.SUCCESS_SCORE:
                return EpisodeResult(
                    success=True, score=score, horizon_used=step,
                    raw_response=raw_response,
                    parsed_chain={"player1_chain": c1, "player2_chain": c2},
                )

        # horizon 用尽
        return EpisodeResult(
            success=False, fail_stage=FailStage.HORIZON_EXHAUSTED,
            fail_reason=f"horizon {self.horizon} exhausted, score={score}",
            score=score, horizon_used=step, raw_response=raw_response,
            parsed_chain={"player1_chain": c1, "player2_chain": c2},
        )

    # ----------------------------------------------------------------
    # 状态快照（注入 mdp 引用以便 adapter.resolve_entity 查 terrain）
    # ----------------------------------------------------------------

    def _snapshot_state(self) -> Dict[str, Any]:
        s = dict(self.env.state)  # 浅拷贝
        s["_mdp"] = self.env.mdp
        return s
