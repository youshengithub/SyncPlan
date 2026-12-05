"""
Overcooked Environment Adapter（5 类原子指令版）

支持的指令类型：
    - move_to(x,y)
    - face(direction)               direction ∈ {up,down,left,right}
    - interact(<target>)            target: facility(x,y) | counter(x,y) | ...
    - wait_entity(...)              结构化（由 wait_evaluator 评估）
    - wait_agents(...)              结构化（由 wait_evaluator 评估）

核心接口：
    - classify_task(task_str): "move_to" / "face" / "interact" / "wait" / "unknown"
    - check_task_completion(task_str, prev_state, curr_state): bool
    - resolve_entity(entity_str, state): (kind, info_dict) | (None, None)
    - query_entity_attribute(kind, info, attr, state): Any
    - is_player_at_interact_position(player, target_pos, state): bool
    - is_player_facing(player, target_pos, state): bool
"""

import logging
import re
from typing import Any, Dict, List, Optional, Tuple

from .base import EnvAdapter

logger = logging.getLogger(__name__)


# ================================================================
# 静态常量
# ================================================================

# Overcooked 4 个移动方向（环境坐标系：x 向右为 +，y 向下为 +）
DIRECTION_VECTORS: Dict[str, Tuple[int, int]] = {
    "up": (0, -1),
    "down": (0, 1),
    "left": (-1, 0),
    "right": (1, 0),
}

# 设施类型集合（resolve_entity 接受的 facility 根类型）
FACILITY_TYPES = {"pot", "onion_dispenser", "dish_dispenser", "serving", "counter"}

# AgentName 到 player_idx 的映射
PLAYER_NAME_TO_IDX = {"player1": 0, "player2": 1}

# 解析正则
_MOVE_TO_RE = re.compile(r"^move_to\((\d+),(\d+)\)$")
_FACE_RE = re.compile(r"^face\((up|down|left|right)\)$")
_INTERACT_RE = re.compile(r"^interact\((.+)\)$")
_FACILITY_COORD_RE = re.compile(r"^([a-z_]+)\((\d+),(\d+)\)$")


# ================================================================
# 辅助函数（与玩家/位置/朝向相关）
# ================================================================


def _orientation_to_dir_name(orientation) -> Optional[str]:
    """
    把环境的 orientation（dx,dy）转为方向名。
    Overcooked-AI 的 orientation 通常是 (0,-1)/(0,1)/(-1,0)/(1,0)。
    """
    if orientation is None:
        return None
    if isinstance(orientation, list):
        orientation = tuple(orientation)
    for name, vec in DIRECTION_VECTORS.items():
        if tuple(orientation) == vec:
            return name
    return None


def _pos_tuple(pos) -> Tuple[int, int]:
    if isinstance(pos, list):
        return (pos[0], pos[1])
    return tuple(pos)


def is_player_at_interact_position(
    player: Dict[str, Any],
    target_pos: Tuple[int, int],
    state: Dict[str, Any],
) -> bool:
    """玩家是否站在 target_pos 的 4 邻接 walkable 格上（即可对其 interact）。"""
    p_pos = _pos_tuple(player["position"])
    tx, ty = target_pos
    for dx, dy in DIRECTION_VECTORS.values():
        if (tx + dx, ty + dy) == p_pos:
            return True
    return False


def is_player_facing(
    player: Dict[str, Any],
    target_pos: Tuple[int, int],
    state: Dict[str, Any],
) -> bool:
    """玩家朝向是否正对 target_pos。"""
    p_pos = _pos_tuple(player["position"])
    orient = player.get("orientation")
    dir_name = _orientation_to_dir_name(orient)
    if dir_name is None:
        return False
    dx, dy = DIRECTION_VECTORS[dir_name]
    return (p_pos[0] + dx, p_pos[1] + dy) == tuple(target_pos)


# ================================================================
# 状态查询辅助（从 OvercookedCoordinationEnv state 提取）
# ================================================================


def _normalize_held_item_name(held: Optional[Dict[str, Any]]) -> str:
    """
    返回小写物品名。Overcooked 中 "dish" 与 "plate" 是同一物（环境已统一为 plate）。
    """
    if not held:
        return "none"
    name = (held.get("name") or "").lower()
    if name == "dish":
        return "plate"
    return name or "none"


def _facility_at(state: Dict[str, Any], pos: Tuple[int, int]) -> Optional[Tuple[str, Dict[str, Any]]]:
    """
    在 state 中查找 pos 处的设施，返回 (facility_root_type, info)。

    注意：state 中 facility 列表的 'name' 类似 "Pot at (3,1)" / "Onion Dispenser 1 at (0,1)"，
    这里我们只关心位置匹配，不依赖名字。
    """
    pos = tuple(pos)

    # Pot
    for pot in state.get("pot", []) or []:
        if tuple(pot.get("position", (-1, -1))) == pos:
            return "pot", pot

    # Counter（包含 shared 与普通 counter，统一视作 counter 类型）
    for c in (state.get("kitchen_counter", []) or []) + (state.get("shared_kitchen_counter", []) or []):
        if tuple(c.get("position", (-1, -1))) == pos:
            return "counter", c

    return None


def _terrain_lookup(state: Dict[str, Any], pos: Tuple[int, int]) -> Optional[str]:
    """
    通过 mdp.terrain_mtx[y][x] 查询设施字符；未提供 mdp 时返回 None。

    我们将 'O' / 'D' / 'S' / 'P' / 'X' 映射为 facility root type；空格表示空地。
    """
    mdp = state.get("_mdp")
    if mdp is None:
        return None
    try:
        terrain_mtx = mdp.terrain_mtx
        x, y = pos
        ch = terrain_mtx[y][x]
    except (AttributeError, IndexError, TypeError):
        return None

    return {
        "O": "onion_dispenser",
        "D": "dish_dispenser",
        "S": "serving",
        "P": "pot",
        "X": "counter",
        " ": None,
    }.get(ch)


# ================================================================
# OvercookedAdapter
# ================================================================


class OvercookedAdapter(EnvAdapter):
    """
    Overcooked 环境适配器（5 类原子指令版）。

    使用方式约定：
        - state 是 OvercookedCoordinationEnv.state（dict）。
        - 为了让 resolve_entity 能查询 terrain，调用方应在每一步把 env.mdp
          注入到 state 字典：state["_mdp"] = env.mdp（适配器对此做容错处理）。
    """

    def __init__(self, config: dict):
        super().__init__(config)

    # ================================================================
    # state_to_text（base abstract，蒸馏 pipeline 不使用，但需提供实现）
    # ================================================================

    def state_to_text(
        self,
        state: Any,
        available_actions: List[List[str]],
        env_string: str,
    ) -> str:
        """
        使用 build_input() 构建结构化状态文本，与蒸馏版本 prompt 完全一致。
        需要 state 中包含 '_env' 键（OvercookedCoordinationEnv 实例）和 '_layout_name' 键。
        若无法获取 env 实例，则降级返回 env_string。
        """
        env = None
        layout_name = ""
        if isinstance(state, dict):
            env = state.get("_env")
            layout_name = state.get("_layout_name", "")
        if env is not None:
            try:
                from core.input_builder import build_input
                return build_input(env, layout_name)
            except Exception as e:
                logger.warning(f"[OvercookedAdapter] build_input failed: {e}, fallback to env_string")
        return env_string or ""

    def parse_actions(
        self,
        parsed_response: Dict[str, Any],
        available_actions: List[List[str]],
    ) -> List[str]:
        """蒸馏 pipeline 不走该路径，留一个安全降级：全员 stay。"""
        defaults = self.get_default_actions(available_actions)
        return defaults

    # ================================================================
    # classify_task：5 类指令分类
    # ================================================================

    def classify_task(self, task: str) -> str:
        """
        将任务字符串分类为 5 种之一：move_to / face / interact / wait / unknown。
        """
        if not task:
            return "unknown"
        t = task.strip()
        if t.startswith("move_to(") and t.endswith(")"):
            return "move_to"
        if t.startswith("face(") and t.endswith(")"):
            return "face"
        if t.startswith("interact(") and t.endswith(")"):
            return "interact"
        if t.startswith("wait_entity(") or t.startswith("wait_agents("):
            return "wait"
        # 组合 wait（' & ' / ' | '）
        if " & " in t or " | " in t:
            if "wait_entity(" in t or "wait_agents(" in t:
                return "wait"
        return "unknown"

    # ================================================================
    # check_task_completion：仅 move_to / face / interact 在此判定
    # ================================================================

    def check_task_completion(
        self,
        task_str: str,
        prev_state: Dict[str, Any],
        curr_state: Dict[str, Any],
        agent_idx: int = 0,
    ) -> bool:
        """
        判定 move_to / face / interact 三类指令是否完成。

        Args:
            task_str: 指令文本
            prev_state: 执行前 state
            curr_state: 执行后 state
            agent_idx: 该指令所属玩家索引（0 / 1）

        Returns:
            True 表示已完成
        """
        if not task_str:
            return False

        ttype = self.classify_task(task_str)
        if ttype == "wait":
            # wait 由 wait_evaluator 单独驱动，这里恒返回 False
            return False

        try:
            curr_player = curr_state["players"][agent_idx]
        except (KeyError, IndexError, TypeError):
            return False

        # ---------- move_to(x,y) ----------
        m = _MOVE_TO_RE.match(task_str)
        if m:
            tx, ty = int(m.group(1)), int(m.group(2))
            return _pos_tuple(curr_player["position"]) == (tx, ty)

        # ---------- face(direction) ----------
        m = _FACE_RE.match(task_str)
        if m:
            direction = m.group(1)
            return _orientation_to_dir_name(curr_player.get("orientation")) == direction

        # ---------- interact(<target>) ----------
        m = _INTERACT_RE.match(task_str)
        if m:
            target_str = m.group(1)
            return self._check_interact_completion(
                target_str, prev_state, curr_state, agent_idx
            )

        return False

    # ----------------------------------------------------------------
    # interact 语义判定：按 6 大设施分支匹配
    # ----------------------------------------------------------------

    def _check_interact_completion(
        self,
        target_str: str,
        prev_state: Dict[str, Any],
        curr_state: Dict[str, Any],
        agent_idx: int,
    ) -> bool:
        """
        target_str 形如 'pot(3,1)' / 'onion_dispenser(0,2)' / 'counter(3,2)'。
        """
        m = _FACILITY_COORD_RE.match(target_str)
        if m is None:
            return False
        ftype = m.group(1)
        target_pos = (int(m.group(2)), int(m.group(3)))

        try:
            prev_player = prev_state["players"][agent_idx]
            curr_player = curr_state["players"][agent_idx]
        except (KeyError, IndexError, TypeError):
            return False

        # 位置 / 朝向前置条件（必须执行前已就位且朝向 target）
        if not is_player_at_interact_position(prev_player, target_pos, prev_state):
            return False
        if not is_player_facing(prev_player, target_pos, prev_state):
            return False

        prev_held = _normalize_held_item_name(prev_player.get("held_object"))
        curr_held = _normalize_held_item_name(curr_player.get("held_object"))

        if ftype == "onion_dispenser":
            # 执行前手为空 + 执行后手持 onion
            return prev_held == "none" and curr_held == "onion"

        if ftype == "dish_dispenser":
            # 执行前手为空 + 执行后手持 plate
            return prev_held == "none" and curr_held == "plate"

        if ftype == "pot":
            prev_pot = self._get_pot_info(prev_state, target_pos)
            curr_pot = self._get_pot_info(curr_state, target_pos)
            if prev_pot is None or curr_pot is None:
                return False
            prev_n = self._pot_onion_count(prev_pot)
            curr_n = self._pot_onion_count(curr_pot)

            # 放洋葱
            if prev_held == "onion":
                return curr_held == "none" and curr_n == prev_n + 1
            # 舀汤（执行前手持 plate）
            if prev_held == "plate":
                return curr_held == "soup"
            return False

        if ftype == "serving":
            # 执行前手持 soup + 执行后手为空
            return prev_held == "soup" and curr_held == "none"

        if ftype == "counter":
            prev_counter = self._get_counter_info(prev_state, target_pos)
            curr_counter = self._get_counter_info(curr_state, target_pos)
            if prev_counter is None or curr_counter is None:
                return False
            prev_item = (prev_counter.get("item") or "empty").lower()
            curr_item = (curr_counter.get("item") or "empty").lower()
            # 标准化 dish→plate
            prev_item = "plate" if prev_item == "dish" else prev_item
            curr_item = "plate" if curr_item == "dish" else curr_item

            # 放下：执行前手持物品 + 执行后手为空 + counter 现在 == 之前手持物品
            if prev_held != "none" and curr_held == "none":
                return curr_item == prev_held
            # 拿起：执行前手为空 + counter 之前有物品 + 执行后手 == 之前 counter 物品 + counter 空
            if prev_held == "none" and curr_held != "none":
                return curr_item in ("empty", "none") and curr_held == prev_item
            return False

        return False

    # ----------------------------------------------------------------
    # 设施信息查询
    # ----------------------------------------------------------------

    @staticmethod
    def _get_pot_info(state: Dict[str, Any], pos: Tuple[int, int]) -> Optional[Dict[str, Any]]:
        for pot in state.get("pot", []) or []:
            if tuple(pot.get("position", (-1, -1))) == tuple(pos):
                return pot
        return None

    @staticmethod
    def _pot_onion_count(pot: Dict[str, Any]) -> int:
        s = pot.get("state", "empty")
        if s == "empty" or not isinstance(s, (list, tuple)) or len(s) < 2:
            return 0
        return int(s[1])

    @staticmethod
    def _pot_cook_time(pot: Dict[str, Any]) -> int:
        s = pot.get("state", "empty")
        if s == "empty" or not isinstance(s, (list, tuple)) or len(s) < 3:
            return 0
        return int(s[2])

    @staticmethod
    def _get_counter_info(state: Dict[str, Any], pos: Tuple[int, int]) -> Optional[Dict[str, Any]]:
        for c in (state.get("kitchen_counter", []) or []) + (state.get("shared_kitchen_counter", []) or []):
            if tuple(c.get("position", (-1, -1))) == tuple(pos):
                return c
        return None

    # ================================================================
    # resolve_entity / query_entity_attribute（供 wait_evaluator 使用）
    # ================================================================

    def resolve_entity(
        self,
        entity_str: str,
        state: Dict[str, Any],
    ) -> Tuple[Optional[str], Optional[Dict[str, Any]]]:
        """
        解析 entity 字符串：
            - 'pot(x,y)' / 'counter(x,y)' / 'onion_dispenser(x,y)'
              / 'dish_dispenser(x,y)' / 'serving(x,y)' → ("facility", info_dict)
              其中 info_dict 至少包含 {"facility_type", "position", "raw"}
              （raw 为 state 中的原始 dict，可能为 None：dispenser/serving 等通常无独立条目）
            - 'player1' / 'player2' → ("player", player_dict)
            - 其他 → (None, None)
        """
        if not entity_str:
            return None, None

        # player1 / player2
        if entity_str in PLAYER_NAME_TO_IDX:
            idx = PLAYER_NAME_TO_IDX[entity_str]
            try:
                player = state["players"][idx]
            except (KeyError, IndexError, TypeError):
                return None, None
            return "player", {"agent_idx": idx, "raw": player}

        # facility(x,y)
        m = _FACILITY_COORD_RE.match(entity_str)
        if m is None:
            return None, None
        ftype = m.group(1)
        if ftype not in FACILITY_TYPES:
            return None, None
        pos = (int(m.group(2)), int(m.group(3)))

        # 校验该坐标在地图上是否真的为该设施
        terrain_ftype = _terrain_lookup(state, pos)
        if terrain_ftype is None:
            # 没 mdp，松校验：直接接受（但运行期 query 仍可能找不到 entity）
            pass
        elif terrain_ftype != ftype:
            return None, None

        info: Dict[str, Any] = {"facility_type": ftype, "position": pos, "raw": None}

        if ftype == "pot":
            info["raw"] = self._get_pot_info(state, pos)
        elif ftype == "counter":
            info["raw"] = self._get_counter_info(state, pos)
        # onion_dispenser / dish_dispenser / serving 没有独立 state 条目，raw 保持 None

        return "facility", info

    def query_entity_attribute(
        self,
        kind: str,
        info: Dict[str, Any],
        attr: str,
        state: Dict[str, Any],
    ) -> Any:
        """
        查询实体属性。

        kind == "facility":
            - pot 支持: cooked / cooking / onion_count / empty / has_soup
            - counter 支持: empty / has_item / item
            - dispenser / serving 支持: 无（返回 None）

        kind == "player":
            - has_onion / has_dish / has_soup → bool
            - held_item → str ("none" | "onion" | "plate" | "soup")
            - position → tuple
            - orientation → str ("up"/"down"/"left"/"right" 或 None)

        未知属性 → None
        """
        if not info or kind is None:
            return None

        if kind == "player":
            return self._query_player_attribute(info, attr)

        if kind == "facility":
            return self._query_facility_attribute(info, attr, state)

        return None

    @staticmethod
    def _query_player_attribute(info: Dict[str, Any], attr: str) -> Any:
        player = info.get("raw") or {}
        held = _normalize_held_item_name(player.get("held_object"))
        if attr == "has_onion":
            return held == "onion"
        if attr == "has_dish":
            return held == "plate"
        if attr == "has_soup":
            return held == "soup"
        if attr == "held_item":
            return held
        if attr == "position":
            return _pos_tuple(player.get("position", (-1, -1)))
        if attr == "orientation":
            return _orientation_to_dir_name(player.get("orientation"))
        return None

    def _query_facility_attribute(
        self,
        info: Dict[str, Any],
        attr: str,
        state: Dict[str, Any],
    ) -> Any:
        ftype = info.get("facility_type")
        pos = info.get("position")
        raw = info.get("raw")

        if ftype == "pot":
            if raw is None:
                raw = self._get_pot_info(state, pos)
            cook_time_total = self.config.get("env_params", {}).get("cook_time", 20)
            n = self._pot_onion_count(raw or {})
            ct = self._pot_cook_time(raw or {})
            cooked = (n >= 3 and ct >= cook_time_total)
            cooking = (n >= 3 and ct < cook_time_total)
            if attr == "cooked":
                return cooked
            if attr == "cooking":
                return cooking
            if attr == "onion_count":
                return n
            if attr == "empty":
                return n == 0
            if attr == "has_soup":
                return cooked
            return None

        if ftype == "counter":
            if raw is None:
                raw = self._get_counter_info(state, pos)
            item = (raw or {}).get("item", "empty") or "empty"
            item = item.lower()
            if item == "dish":
                item = "plate"
            if attr == "empty":
                return item in ("empty", "none")
            if attr == "has_item":
                return item not in ("empty", "none")
            if attr == "item":
                return "none" if item in ("empty", "none") else item
            return None

        # dispenser / serving 暂不暴露属性
        return None
