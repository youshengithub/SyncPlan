"""
Overcooked SFT 蒸馏：动态构建 SFT 样本的 `input` 字段。

需求 5.3 / D30 / D35：
    - 不读取 prompts/overcooked/layouts/*.yaml
    - 直接从 OvercookedCoordinationEnv 的 state + mdp 生成
    - 包含：layout 名称、ASCII 网格、设施带坐标列表、设施使用通用规则、
            双 player 初始状态、Counter 散落物品、锅初始状态

输出风格：纯文本 + 简短小节，便于 LLM 一次性消化。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

# Overcooked 地形字符 → 设施根类型
_TERRAIN_CHAR_TO_FACILITY = {
    "P": "pot",
    "O": "onion_dispenser",
    "D": "dish_dispenser",
    "S": "serving",
    "X": "counter",
}

# 4 邻接方向，用于推断玩家初始朝向
_DIRECTION_VECTORS = {
    "up": (0, -1),
    "down": (0, 1),
    "left": (-1, 0),
    "right": (1, 0),
}


def _orientation_to_name(orientation) -> str:
    if orientation is None:
        return "down"
    if isinstance(orientation, list):
        orientation = tuple(orientation)
    for name, vec in _DIRECTION_VECTORS.items():
        if tuple(orientation) == vec:
            return name
    return "down"


def _normalize_held(held: Optional[Dict[str, Any]]) -> str:
    if not held:
        return "none"
    name = (held.get("name") or "").lower()
    if name == "dish":
        return "plate"
    return name or "none"


def _ascii_grid_with_players(env) -> str:
    """
    在 mdp.terrain_mtx 基础上，把当前 state 中两个玩家位置渲染为 '1' / '2'。
    """
    terrain = env.mdp.terrain_mtx
    h = len(terrain)
    w = len(terrain[0]) if h > 0 else 0

    grid = [list(row) for row in terrain]
    state = env.state
    for idx, p in enumerate(state.get("players", [])[:2]):
        try:
            x, y = p["position"]
        except (KeyError, TypeError, ValueError):
            continue
        if 0 <= y < h and 0 <= x < w:
            # 仅当原格是 walkable 空格时才覆盖（避免破坏地形显示）
            if grid[y][x] == " ":
                grid[y][x] = str(idx + 1)

    return "\n".join("".join(row) for row in grid)


def _list_facilities(env) -> Dict[str, List[Tuple[int, int]]]:
    """
    扫描 mdp.terrain_mtx，返回 {facility_root_type: [(x,y), ...]} 顺序按从上到下、从左到右。
    """
    terrain = env.mdp.terrain_mtx
    out: Dict[str, List[Tuple[int, int]]] = {
        "pot": [], "onion_dispenser": [], "dish_dispenser": [],
        "serving": [], "counter": [],
    }
    for y, row in enumerate(terrain):
        for x, ch in enumerate(row):
            ftype = _TERRAIN_CHAR_TO_FACILITY.get(ch)
            if ftype is None:
                continue
            out[ftype].append((x, y))
    return out


def _format_facility_list(facilities: Dict[str, List[Tuple[int, int]]]) -> str:
    """
    渲染为：
        - pot: pot(3,1)
        - onion_dispenser: onion_dispenser(0,1), onion_dispenser(4,1)
        ...
    """
    lines: List[str] = []
    order = ["pot", "onion_dispenser", "dish_dispenser", "serving", "counter"]
    for ftype in order:
        coords = facilities.get(ftype, [])
        if not coords:
            continue
        items = ", ".join(f"{ftype}({x},{y})" for (x, y) in coords)
        lines.append(f"  - {ftype}: {items}")
    return "\n".join(lines)


def _format_players(env) -> str:
    state = env.state
    lines: List[str] = []
    for idx, p in enumerate(state.get("players", [])[:2]):
        pos = tuple(p.get("position", (-1, -1)))
        ori = _orientation_to_name(p.get("orientation"))
        held = _normalize_held(p.get("held_object"))
        lines.append(
            f"  - player{idx+1}: position=({pos[0]},{pos[1]}), facing={ori}, held_item={held}"
        )
    return "\n".join(lines)


def _format_pots(env) -> str:
    state = env.state
    lines: List[str] = []
    cook_time_total = getattr(env.mdp, "soup_cooking_time", 20)
    for pot in state.get("pot", []) or []:
        try:
            x, y = pot["position"]
        except (KeyError, TypeError, ValueError):
            continue
        s = pot.get("state", "empty")
        if s == "empty" or not isinstance(s, (list, tuple)) or len(s) < 3:
            n = 0
            ct = 0
        else:
            n = int(s[1])
            ct = int(s[2])
        cooked = (n >= 3 and ct >= cook_time_total)
        cooking = (n >= 3 and ct < cook_time_total)
        lines.append(
            f"  - pot({x},{y}): onion_count={n}, cooking={str(cooked or cooking).lower()}, cooked={str(cooked).lower()}"
        )
    if not lines:
        lines.append("  (no pots in this layout)")
    return "\n".join(lines)


def _format_counters(env) -> str:
    state = env.state
    lines: List[str] = []
    counters = (state.get("kitchen_counter", []) or []) + (state.get("shared_kitchen_counter", []) or [])
    for c in counters:
        try:
            x, y = c["position"]
        except (KeyError, TypeError, ValueError):
            continue
        item = (c.get("item") or "empty").lower()
        if item == "dish":
            item = "plate"
        if item not in ("empty", "none"):
            lines.append(f"  - counter({x},{y}): item={item}")
    if not lines:
        lines.append("  (all counters are currently empty)")
    return "\n".join(lines)


def _list_walkable_cells(env) -> List[Tuple[int, int]]:
    """
    从地形网格中提取所有可行走格子（空格）。
    顺序：从上到下、从左到右。
    """
    terrain = env.mdp.terrain_mtx
    cells: List[Tuple[int, int]] = []
    for y, row in enumerate(terrain):
        for x, ch in enumerate(row):
            if ch == " ":
                cells.append((x, y))
    return cells


def _format_walkable_cells(cells: List[Tuple[int, int]]) -> str:
    """渲染为紧凑坐标列表，如：(1,1), (2,1), (3,1), (1,2), (2,2), (3,2)"""
    return ", ".join(f"({x},{y})" for (x, y) in cells)


# ================================================================
# 公共入口
# ================================================================


FACILITY_USAGE_RULES = (
    "Facility usage (general rule for all coordinates):\n"
    "  * To `interact` with any facility at (x,y), the player must stand on a walkable cell\n"
    "    immediately adjacent to (x,y) (4-connected) AND face toward (x,y).\n"
    "  * `pot(x,y)`: hold onion → put it in; hold plate when cooked=true → scoop soup.\n"
    "  * `onion_dispenser(x,y)`: hand empty → pick up an onion.\n"
    "  * `dish_dispenser(x,y)`: hand empty → pick up a plate.\n"
    "  * `serving(x,y)`: hold soup → deliver (score +20, episode ends).\n"
    "  * `counter(x,y)`: hold any item → drop it; hand empty → pick up the item already there.\n"
    "  * `face(direction)` is only legal when the cell in `direction` from the player is\n"
    "    a registered facility or a wall — never use it on open ground."
)


def build_input(env, layout_name: str) -> str:
    """
    给定一个已 reset 的 OvercookedCoordinationEnv，构建 SFT 样本的 input 字段。

    Args:
        env: OvercookedCoordinationEnv 实例（state 已 reset）
        layout_name: 当前 layout 名（写入 input 顶部）

    Returns:
        str: input 字段文本
    """
    facilities = _list_facilities(env)
    walkable = _list_walkable_cells(env)
    grid = _ascii_grid_with_players(env)
    fac_text = _format_facility_list(facilities)
    walkable_text = _format_walkable_cells(walkable)
    players_text = _format_players(env)
    pots_text = _format_pots(env)
    counters_text = _format_counters(env)

    parts: List[str] = []
    parts.append(f"Layout: {layout_name}")
    parts.append("")

    # 布局专属提示（LLM 空间推理弱，直接告诉我们不能走）
    if layout_name == "random0":
        parts.append("⚠️  random0 SPECIAL RULES (MUST follow):")
        parts.append("  - x=2 column is ALL WALLS. Players CANNOT walk between left and right corridors.")
        parts.append("  - Left-side player (near x=1): ONLY access onion_dispenser(0,*), dish_dispenser(0,3).")
        parts.append("    Drop items at counter(2,y) using face(right) interact(counter(2,y)).")
        parts.append("  - Right-side player (near x=3): ONLY access pot(3,0), pot(4,1), serving(3,4).")
        parts.append("    Pick up items from counter(2,y) using wait_entity(counter(2,y),has_item,eq,true)")
        parts.append("    then face(left) interact(counter(2,y)).")
        parts.append("  - DO NOT generate move_to from left corridor to right corridor — it is IMPOSSIBLE.")
        parts.append("")

    parts.append("ASCII grid (X=counter/wall, P=pot, O=onion_dispenser, "
                 "D=dish_dispenser, S=serving, space=walkable, 1/2=player initial cell):")
    parts.append("```")
    parts.append(grid)
    parts.append("```")
    parts.append("")
    parts.append("Walkable cells (ONLY these cells are valid targets for move_to):")
    parts.append(f"  {walkable_text}")
    parts.append("  WARNING: move_to(x,y) targeting ANY cell not listed above is an instant failure.")
    parts.append("")
    parts.append("Facilities (use these EXACT names with coordinates in your chains):")
    parts.append(fac_text if fac_text else "  (none)")
    parts.append("")
    parts.append(FACILITY_USAGE_RULES)
    parts.append("")
    parts.append("Initial player state:")
    parts.append(players_text)
    parts.append("")
    parts.append("Initial pot state:")
    parts.append(pots_text)
    parts.append("")
    parts.append("Items currently scattered on counters:")
    parts.append(counters_text)
    parts.append("")
    parts.append("Now produce the JSON object with `player1_chain` and `player2_chain`.")

    return "\n".join(parts)
