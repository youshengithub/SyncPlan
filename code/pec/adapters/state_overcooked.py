"""
Overcooked State Extractor
===========================
Extracts a (6 × 2) entity position matrix from the Overcooked game state.

Entities (n=6, fixed order):
    0  Onion1      first tracked onion
    1  Onion2      second tracked onion
    2  Onion3      third tracked onion
    3  Plate        the single tracked plate
    4  Chef         player 0
    5  Assistant    player 1

Attributes (m=2):
    0  pos_x       normalised x ∈ [0, 1]   (raw_x / max_x)
    1  pos_y       normalised y ∈ [0, 1]   (raw_y / max_y)

Design rationale — why pure positions suffice:
    Facility positions are FIXED in Overcooked.  An onion at (2, 0) in
    symmetric_room implicitly means "in the Pot" because the Pot is always
    at (2, 0).  The EIA model can learn these positional associations.

Entity location rules:
    ┌───────────────────┬─────────────────────────────────────────────┐
    │ Situation         │ Position used                               │
    ├───────────────────┼─────────────────────────────────────────────┤
    │ Free on ground /  │ object's own position from state["objects"] │
    │ counter           │                                             │
    │ Held by player i  │ player i's position                         │
    │ Onion in Pot      │ Pot position (from state["pot"])            │
    │ Not spawned yet   │ Dispenser position — onions use the first   │
    │                   │ Onion Dispenser, plate uses the first Plate │
    │                   │ Dispenser.  Semantically correct: items sit │
    │                   │ in their dispenser until taken out.         │
    └───────────────────┴─────────────────────────────────────────────┘

    Onion assignment priority (to maintain stable ordering):
        1. Onions held by players (Chef first, then Assistant)
        2. Onions in the Pot (up to pot's ingredient count)
        3. Free onions on the map (sorted by position for determinism)
        Remaining slots filled with sentinel (0, 0).

    Plate assignment priority:
        1. Plate held by a player
        2. Free plate on the map
        3. Sentinel (0, 0)
"""

import numpy as np
from typing import Dict, Any, List, Tuple
from .state_base import StateBase


# ── Map dimensions (max_x, max_y) per layout ─────────────
_LAYOUT_DIMS = {
    "symmetric_room": (4, 3),   # 5×4 grid → x∈[0,4], y∈[0,3]
    "simple":         (4, 3),
    "schelling":      (6, 6),
    "scenario3":      (9, 5),
    "forced_coordination":      (6, 4),
    "forced_coordination_mini": (4, 2),
}

# ── Pot positions per layout ──────────────────────────────
_POT_POSITIONS = {
    "symmetric_room": [(2, 0)],
    "simple":         [(2, 0)],
    "schelling":      [(3, 0), (3, 6)],
    "scenario3":      [(8, 1)],
    "forced_coordination":      [(5, 0)],
    "forced_coordination_mini": [(3, 0)],
}

# ── Onion Dispenser positions (first one used as "home" for unspawned onions)
_ONION_DISP_POSITIONS = {
    "symmetric_room": [(0, 1), (4, 1)],
    "simple":         [(0, 1), (4, 1)],
    "schelling":      [(0, 3), (6, 3)],
    "scenario3":      [(5, 0), (9, 4)],
    "forced_coordination":      [(1, 0), (1, 4)],
    "forced_coordination_mini": [(1, 0)],
}

# ── Plate Dispenser positions (first one used as "home" for unspawned plate)
_PLATE_DISP_POSITIONS = {
    "symmetric_room": [(0, 2), (4, 2)],
    "simple":         [(1, 3)],
    "schelling":      [(4, 0), (2, 6)],
    "scenario3":      [(0, 3)],
    "forced_coordination":      [(5, 2)],
    "forced_coordination_mini": [(4, 1)],
}

# ── Constants ─────────────────────────────────────────────
_ENTITY_NAMES = ["Onion1", "Onion2", "Onion3", "Plate", "Chef", "Assistant"]
_ATTR_NAMES   = ["pos_x", "pos_y"]
_N = 6   # entities
_M = 2   # attributes


class OvercookedStateExtractor(StateBase):
    """
    Overcooked-specific state extractor.  Produces a (6, 2) matrix of
    normalised entity positions from the Overcooked game state dict.

    Args:
        layout_name: One of the supported layout names.
    """

    def __init__(self, layout_name: str = "symmetric_room"):
        super().__init__()
        if layout_name not in _LAYOUT_DIMS:
            raise ValueError(
                f"Unknown layout '{layout_name}'. "
                f"Supported: {list(_LAYOUT_DIMS.keys())}"
            )
        self.layout_name = layout_name
        self._max_x, self._max_y = _LAYOUT_DIMS[layout_name]
        self._pot_positions = _POT_POSITIONS[layout_name]
        # "Home" positions for unspawned entities (first dispenser of each type)
        self._onion_home = _ONION_DISP_POSITIONS[layout_name][0]
        self._plate_home = _PLATE_DISP_POSITIONS[layout_name][0]

    # ── StateBase interface ───────────────────────────────

    @property
    def n_entities(self) -> int:
        return _N

    @property
    def m_attributes(self) -> int:
        return _M

    @property
    def entity_names(self) -> List[str]:
        return list(_ENTITY_NAMES)

    @property
    def attribute_names(self) -> List[str]:
        return list(_ATTR_NAMES)

    # ── Core extraction ───────────────────────────────────

    def _extract_raw_matrix(self, state) -> np.ndarray:
        """
        Build the (6, 2) normalised position matrix.

        Accepts either:
          - OvercookedState object (attribute access)
          - dict with keys: players, objects, pot (legacy)
        """
        matrix = np.zeros((_N, _M), dtype=np.float32)

        # ── 统一访问接口：兼容 OvercookedState 对象和 dict ──
        is_obj = not isinstance(state, dict)

        def _player_pos(i):
            if is_obj:
                return state.players[i].position
            return tuple(state["players"][i]["position"])

        def _player_held_name(i):
            if is_obj:
                h = state.players[i].held_object
                return h.name if h is not None else None
            h = state["players"][i].get("held_object")
            return h.get("name") if h else None

        def _free_objects_by_name(name):
            """返回地图上自由摆放的指定名称物品的位置列表。"""
            if is_obj:
                return [o.position for o in state.all_objects_by_type.get(name, [])]
            return [
                tuple(obj["position"])
                for obj in state.get("objects", [])
                if obj.get("name") == name
            ]

        def _soup_onion_count_at(pot_pos):
            """返回指定锅位置里的洋葱数量（来自 soup 对象的 state 字段）。"""
            if is_obj:
                soup_list = state.all_objects_by_type.get("soup", [])
                for soup in soup_list:
                    if tuple(soup.position) == tuple(pot_pos):
                        s = soup.state
                        # state = ('onion', num_onions, cook_time) 或 'cooking' 等
                        if isinstance(s, (tuple, list)) and len(s) >= 2:
                            return int(s[1])
                return 0
            else:
                for pot_info in state.get("pot", []):
                    if tuple(pot_info.get("position", ())) == tuple(pot_pos):
                        pot_state = pot_info.get("state")
                        if pot_state and pot_state != "empty":
                            if isinstance(pot_state, (tuple, list)) and len(pot_state) >= 2:
                                return int(pot_state[1])
                return 0

        # ── Players (indices 4, 5) ────────────────────────
        for i in range(2):
            px, py = _player_pos(i)
            matrix[4 + i, 0] = px / self._max_x
            matrix[4 + i, 1] = py / self._max_y

        # ── Collect all onion positions ───────────────────
        onion_positions: List[Tuple[float, float]] = []

        # 1) Onions held by players (Chef first for stable ordering)
        for i in range(2):
            if _player_held_name(i) == "onion":
                onion_positions.append(_player_pos(i))

        # 2) Onions in the Pot（通过 soup 对象的 state 字段获取数量）
        for pot_pos in self._pot_positions:
            num_onions = _soup_onion_count_at(pot_pos)
            for _ in range(num_onions):
                onion_positions.append(pot_pos)

        # 3) Free onions on the map (sorted for determinism)
        free_onions = sorted(_free_objects_by_name("onion"))
        onion_positions.extend(free_onions)

        # Assign up to 3 onion slots
        for idx in range(3):
            if idx < len(onion_positions):
                ox, oy = onion_positions[idx]
            else:
                # Not spawned yet → sits in the Onion Dispenser
                ox, oy = self._onion_home
            matrix[idx, 0] = ox / self._max_x
            matrix[idx, 1] = oy / self._max_y

        # ── Plate (index 3) ──────────────────────────────
        plate_pos = None

        # 1) Plate held by a player
        for i in range(2):
            if _player_held_name(i) in ("plate", "dish"):
                plate_pos = _player_pos(i)
                break

        # 2) Soup (cooked dish) held by a player — also uses plate
        if plate_pos is None:
            for i in range(2):
                if _player_held_name(i) == "soup":
                    plate_pos = _player_pos(i)
                    break

        # 3) Free plate / soup on the map
        if plate_pos is None:
            for name in ("plate", "dish", "soup"):
                positions = _free_objects_by_name(name)
                if positions:
                    plate_pos = positions[0]
                    break

        if plate_pos is not None:
            matrix[3, 0] = plate_pos[0] / self._max_x
            matrix[3, 1] = plate_pos[1] / self._max_y
        else:
            # Not spawned yet → sits in the Plate Dispenser
            matrix[3, 0] = self._plate_home[0] / self._max_x
            matrix[3, 1] = self._plate_home[1] / self._max_y

        return matrix

    # ── Enhanced pretty-print with denormalised coordinates ──

    def pretty_print(self, S: np.ndarray, D: np.ndarray, title: str = "") -> str:
        """
        Overcooked-specific pretty print showing all 6 entities across 3 tables:
          1. S_prev (previous frame state)
          2. S_curr (current frame, recovered from S_prev + D sign)
          3. D (frame diff)
        """
        names = self.entity_names
        n, m = S.shape
        # Recover S_curr:  we only know |S_curr - S_prev|, but we can
        # read the actual current matrix from internal memory.
        S_curr = self._prev_matrix if self._prev_matrix is not None else S

        lines = []
        if title:
            lines.append(f"{'=' * 68}")
            lines.append(f"  {title}")
            lines.append(f"{'=' * 68}")

        # ── S_prev table ──
        lines.append("")
        lines.append(f"  S_prev (Previous Frame)  [{self.layout_name}  {self._max_x+1}×{self._max_y+1}]")
        lines.append(f"  {'─' * 62}")
        lines.append(f"  {'Entity':<12}  {'pos_x':>7}  {'pos_y':>7}  {'grid':>10}  note")
        lines.append(f"  {'─' * 62}")
        for i in range(n):
            px, py = S[i, 0], S[i, 1]
            gx, gy = px * self._max_x, py * self._max_y
            coord = f"({gx:.1f},{gy:.1f})"
            note = self._infer_location(gx, gy, names[i])
            lines.append(f"  {names[i]:<12}  {px:>7.4f}  {py:>7.4f}  {coord:>10}  {note}")

        # ── S_curr table ──
        lines.append("")
        lines.append(f"  S_curr (Current Frame)")
        lines.append(f"  {'─' * 62}")
        lines.append(f"  {'Entity':<12}  {'pos_x':>7}  {'pos_y':>7}  {'grid':>10}  note")
        lines.append(f"  {'─' * 62}")
        for i in range(n):
            px, py = S_curr[i, 0], S_curr[i, 1]
            gx, gy = px * self._max_x, py * self._max_y
            coord = f"({gx:.1f},{gy:.1f})"
            note = self._infer_location(gx, gy, names[i])
            lines.append(f"  {names[i]:<12}  {px:>7.4f}  {py:>7.4f}  {coord:>10}  {note}")

        # ── D table ──
        lines.append("")
        lines.append(f"  D (Frame Diff = |S_curr − S_prev|)")
        lines.append(f"  {'─' * 62}")
        lines.append(f"  {'Entity':<12}  {'Δpos_x':>7}  {'Δpos_y':>7}  {'Δdist':>7}  status")
        lines.append(f"  {'─' * 62}")
        for i in range(n):
            dx, dy = D[i, 0], D[i, 1]
            dist = np.sqrt(dx**2 + dy**2)
            if dx > 1e-6 or dy > 1e-6:
                # Show where it moved from → to
                prev_gx = S[i, 0] * self._max_x
                prev_gy = S[i, 1] * self._max_y
                curr_gx = S_curr[i, 0] * self._max_x
                curr_gy = S_curr[i, 1] * self._max_y
                status = f"({prev_gx:.0f},{prev_gy:.0f})→({curr_gx:.0f},{curr_gy:.0f})"
            else:
                status = "(static)"
            lines.append(f"  {names[i]:<12}  {dx:>7.4f}  {dy:>7.4f}  {dist:>7.4f}  {status}")

        lines.append("")
        return "\n".join(lines)

    def _infer_location(self, raw_x: float, raw_y: float, entity_name: str) -> str:
        """
        Best-effort guess of what facility an entity is at, based on position.
        Only for display — not used in the model.
        """
        # Round to nearest integer grid position
        gx, gy = round(raw_x), round(raw_y)

        # Check known facility positions for this layout
        facility_map = {
            "symmetric_room": {
                (2, 0): "@ Pot",
                (0, 1): "@ Onion Disp.1",
                (4, 1): "@ Onion Disp.2",
                (0, 2): "@ Plate Disp.1",
                (4, 2): "@ Plate Disp.2",
                (2, 3): "@ Serving Area",
                (1, 0): "@ Counter1",
                (3, 0): "@ Counter2",
                (1, 3): "@ Counter3",
                (3, 3): "@ Counter4",
            },
            "simple": {
                (2, 0): "@ Pot",
                (0, 1): "@ Onion Disp.1",
                (4, 1): "@ Onion Disp.2",
                (1, 3): "@ Plate Disp.",
                (3, 3): "@ Serving Area",
            },
        }

        fmap = facility_map.get(self.layout_name, {})
        label = fmap.get((gx, gy), "")

        # For players: if on walkable cell, just show grid pos
        if entity_name in ("Chef", "Assistant") and not label:
            label = f"walkable ({gx},{gy})"

        return label
