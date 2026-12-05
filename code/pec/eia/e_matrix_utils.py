"""
EIA E-Matrix Utilities (共享模块)
==================================
E 矩阵（Task-Entity Dependency Matrix）构建的核心逻辑。

此模块是 **唯一的真相来源 (single source of truth)**，被以下两处共同使用：
  - eia/construct_data.py  (训练数据构建)
  - eia/eia_manager.py     (推理时 E 矩阵构建)

任何对 E 矩阵构建逻辑的修改都应在此模块中进行，以确保训练和推理的一致性。
"""

from typing import List, Optional


def extract_task_entity(task_text: str) -> Optional[str]:
    """从任务文本中提取关联的设施名称。

    增强版：补充了 wait/move/stay 等任务类型的实体映射：
      - 'wait for cooking to complete' → Pot（等待锅烹饪完成）
      - 'wait for partner to load soup' / 'wait for soup' → Pot（等待装汤，涉及锅和盘子）
      - 'wait for Player X to load soup' → Pot
      - 'load soup onto plate' → Pot（装汤操作涉及锅）
      - 'move to (x, y)' → None（通用移动，无法确定目标设施）
      - 'stay' → None（原地等待，不涉及特定设施）

    Args:
        task_text: 任务描述文本

    Returns:
        设施名称字符串，或 None（无法映射时）
    """
    if not task_text:
        return None
    tl = task_text.lower()

    # 精确匹配已知设施名（最长匹配优先）
    known = [
        "Onion Dispenser 1", "Onion Dispenser 2",
        "Plate Dispenser 1", "Plate Dispenser 2",
        "Kitchen Counter 1", "Kitchen Counter 2",
        "Kitchen Counter 3", "Kitchen Counter 4",
        "Shared Counter 1", "Shared Counter 2", "Shared Counter 3",
        "Serving Area", "Pot",
    ]
    matches = [n for n in known if n.lower() in tl]
    if matches:
        return max(matches, key=len)

    # ── 补充：wait/cooking/soup 相关任务 → Pot ──
    # 'wait for cooking to complete' → 等待锅烹饪，关注 Pot
    if 'cooking' in tl:
        return "Pot"
    # 'load soup onto plate' → 装汤操作，涉及 Pot
    if 'load soup' in tl or 'soup' in tl:
        return "Pot"

    # ── 通用关键词匹配 ──
    if "pot" in tl:
        return "Pot"
    if "serving" in tl or "deliver" in tl:
        return "Serving Area"
    if "plate" in tl:
        return "Plate Dispenser"
    if "onion" in tl or "dispenser" in tl:
        return "Onion Dispenser"
    if "counter" in tl:
        return "Counter"

    # 'move to (x, y)' / 'stay' 等无法映射到设施的任务 → None
    return None


def facility_to_entity_indices(facility: str) -> List[int]:
    """将设施名称映射到 EIA 实体索引列表。

    实体索引约定 (Overcooked symmetric_room):
        0 = Onion1, 1 = Onion2, 2 = Onion3, 3 = Plate,
        4 = Chef (Player 1), 5 = Assistant (Player 2)

    映射逻辑:
        Pot / cook / soup 相关    → Onion1,2,3 (indices 0,1,2)
        Onion Dispenser / fetch   → Onion1,2,3 (indices 0,1,2)
        Plate Dispenser / plate   → Plate (index 3)
        Serving Area / serve      → Plate (index 3) — 汤在盘子上
        Kitchen Counter / Counter → 所有物品 (indices 0,1,2,3)

    注意: Agent 实体索引 (4=Chef, 5=Assistant) 由 build_E_row 中的
    方案 A+B 单独处理，不在此函数中。

    Args:
        facility: 设施名称字符串

    Returns:
        实体索引列表
    """
    fl = facility.lower()

    # Pot: 所有洋葱相关
    if "pot" in fl:
        return [0, 1, 2]  # Onion1, Onion2, Onion3

    # Onion Dispenser: 洋葱实体
    if "onion" in fl:
        return [0, 1, 2]  # Onion1, Onion2, Onion3

    # Plate / Dish Dispenser
    if "plate" in fl or "dish" in fl:
        return [3]  # Plate

    # Serving Area: 涉及盘子（端汤）
    if "serv" in fl:
        return [3]  # Plate

    # Kitchen Counter: 可能有洋葱或盘子
    if "counter" in fl:
        return [0, 1, 2, 3]  # 所有物品

    return []


def agent_name_to_entity_index(agent_name: str) -> int:
    """将 agent 名称映射到实体索引。

    映射: Chef/Player1 = 4, Assistant/Player2 = 5

    Args:
        agent_name: agent 名称字符串

    Returns:
        实体索引，无法映射时返回 -1
    """
    if not agent_name:
        return -1
    al = agent_name.lower()
    if 'player 1' in al or 'chef' in al or 'player1' in al:
        return 4
    if 'player 2' in al or 'assistant' in al or 'player2' in al:
        return 5
    return -1


def get_other_agent_index(agent_name: str) -> int:
    """获取对方 agent 的实体索引。

    Args:
        agent_name: 当前 agent 名称

    Returns:
        对方 agent 的实体索引，无法确定时返回 -1
    """
    my_idx = agent_name_to_entity_index(agent_name)
    if my_idx == 4:
        return 5  # 我是 Chef，对方是 Assistant
    if my_idx == 5:
        return 4  # 我是 Assistant，对方是 Chef
    return -1


def is_collaborative_task(task_text: str) -> bool:
    """判断任务是否涉及协作/等待对方 agent。

    精确匹配协作关键词（避免误判）：
    - 'wait for partner' / 'wait for player' → 明确等待对方
    - 'coordinate' / 'other player' / 'teammate' → 明确协作
    - 'help' / 'assist' → 需要对方帮助
    - 'pass to' / 'hand to' → 传递物品给对方
    - 'together' / '一起' → 共同完成

    注意：以下不算协作任务：
    - 'wait for cooking to complete' → 等待锅烹饪，不涉及对方 agent
    - 'wait for soup to be loaded' → 等待装汤完成，不一定需要对方

    Args:
        task_text: 任务描述文本

    Returns:
        True 如果任务涉及协作
    """
    if not task_text:
        return False
    tl = task_text.lower()
    collab_keywords = [
        # 明确等待对方 agent 的关键词
        'wait for partner', 'wait for player',
        'wait for other',
        # 明确提到对方 agent
        'coordinate', 'other player', 'partner', 'teammate',
        'player 1', 'player 2', 'chef', 'assistant',
        # 需要对方帮助/传递
        'help', 'assist', 'pass to', 'hand to', 'together',
        # 中文关键词
        '等待对方', '协调', '配合', '传递', '一起',
    ]
    return any(kw in tl for kw in collab_keywords)


def build_E_row(task_text: str, n_entities: int = 6,
                agent_name: str = None) -> List[float]:
    """构建单个任务的 E 矩阵行。

    方案 A+B：
      A) 标记自身 agent 的 entity 列 = 1（"这是我的任务"）
      B) 如果任务文本涉及协作/等待，额外标记对方 agent 的 entity 列 = 1

    这样模型可以利用 S/D 中 agent 位置信息来判断：
      - 自己的位置变化是否影响自己的任务
      - 对方的位置变化是否影响需要协作的任务

    Args:
        task_text: 任务描述文本
        n_entities: 实体总数（默认 6）
        agent_name: agent 名称（用于方案 A+B）

    Returns:
        长度为 n_entities 的浮点数列表，1.0 表示该任务依赖该实体
    """
    row = [0.0] * n_entities

    # 提取设施并映射到实体索引
    facility = extract_task_entity(task_text)
    if facility:
        for idx in facility_to_entity_indices(facility):
            if idx < n_entities:
                row[idx] = 1.0

    # 方案 A：标记自身 agent
    if agent_name:
        my_idx = agent_name_to_entity_index(agent_name)
        if 0 <= my_idx < n_entities:
            row[my_idx] = 1.0

    # 方案 B：如果任务涉及协作，标记对方 agent
    if agent_name and is_collaborative_task(task_text):
        other_idx = get_other_agent_index(agent_name)
        if 0 <= other_idx < n_entities:
            row[other_idx] = 1.0

    return row


# ═══════════════════════════════════════════════════════════════════════
#  HoK (Honor of Kings) E-Matrix Construction — Simplified 4-Instruction Set
# ═══════════════════════════════════════════════════════════════════════
#
# HoK task chains use ONLY 4 atomic instructions (regex-parseable):
#   1. 等待(condition)      → agent self + entities mentioned in condition
#   2. 主动攻击{target}     → agent self + target entity
#   3. 推塔                 → agent self + nearest enemy tower
#   4. 移动至(z,x)          → agent self only
#
# Entity indices are defined in eia/games/hok/hok_constants.py

import logging as _hok_logging
import re as _hok_re

_hok_e_logger = _hok_logging.getLogger(__name__)

try:
    from eia.games.hok.hok_constants import (
        N_ENTITIES as HOK_N_ENTITIES,
        ALLY_TOP, ALLY_JUNGLE, ALLY_MID, ALLY_ADC, ALLY_SUPPORT,
        ENEMY_TOP, ENEMY_JUNGLE, ENEMY_MID, ENEMY_ADC, ENEMY_SUPPORT,
        ENEMY_TOWER_TOP_OUTER, ENEMY_TOWER_MID_OUTER, ENEMY_TOWER_BOT_OUTER,
        TYRANT, OVERLORD,
        ALLY_RED_BUFF, ALLY_BLUE_BUFF, ENEMY_RED_BUFF, ENEMY_BLUE_BUFF,
        RIVER_CRAB_TOP, RED_BIRD_BOT,
        ALLY_BLUE_CAMP, ALLY_RED_CAMP, ENEMY_BLUE_CAMP, ENEMY_RED_CAMP,
        MINION_FRONT_MID,
        ALLY_ROLE_KEYWORDS, ENEMY_ROLE_KEYWORDS,
        TOWER_KEYWORDS, MONSTER_KEYWORDS, BUFF_KEYWORDS,
        LANE_KEYWORDS, RIVER_CREATURE_KEYWORDS, JUNGLE_CAMP_KEYWORDS,
        # 4-instruction patterns
        PATTERN_WAIT, PATTERN_ATTACK, PATTERN_PUSH_TOWER, PATTERN_MOVE_TO,
        classify_instruction,
        # Name-to-index mappings
        HERO_NAME_TO_INDEX, MONSTER_NAME_TO_INDEX, TARGET_NAME_TO_INDEX,
    )
    _HOK_CONSTANTS_AVAILABLE = True
except ImportError:
    _HOK_CONSTANTS_AVAILABLE = False
    HOK_N_ENTITIES = 41


# ── HoK agent name → entity index mapping ──

_HOK_AGENT_INDEX_MAP = {
    "上路": 0, "对抗路": 0,
    "打野": 1,
    "中路": 2, "中单": 2,
    "射手": 3, "发育路": 3, "下路": 3,
    "辅助": 4, "游走": 4,
}


def parse_hero_role_map_from_state_text(state_text: str) -> dict:
    """从 state_text 中解析英雄名→分路映射。

    state_text 中英雄信息格式为:
      VIP: 刘禅(射手) ...
      队友: 后羿(辅助) ...
      敌方: 朵莉亚(辅助) ...

    Args:
        state_text: 帧状态文本

    Returns:
        {英雄名: 分路名} 映射，如 {"刘禅": "射手", "后羿": "辅助", ...}
    """
    if not state_text:
        return {}
    hero_role_map = {}
    pattern = _hok_re.compile(r'(?:VIP|队友|敌方):\s*(\S+?)\((\S+?)\)')
    for match in pattern.finditer(state_text):
        hero_name = match.group(1)
        role_name = match.group(2)
        hero_role_map[hero_name] = role_name
    return hero_role_map


def hok_agent_name_to_entity_index(agent_name: str,
                                   hero_role_map: dict = None) -> int:
    """Map HoK agent name to ally hero entity index.

    优先使用 hero_role_map（从帧数据中解析的实际分路映射），
    其次尝试角色关键词匹配，最后回退到 HERO_NAME_TO_INDEX 硬编码映射。

    Args:
        agent_name: Agent role name or hero name.
        hero_role_map: 可选的 {英雄名: 分路名} 映射（从 state_text 解析）。
            提供此参数可确保使用实际对局分路而非硬编码的典型分路。

    Returns:
        Entity index (0-4 for ally heroes), or -1 if not found.
    """
    if not agent_name:
        return -1
    # Direct match on role keywords (e.g. agent_name = "上路")
    if agent_name in _HOK_AGENT_INDEX_MAP:
        return _HOK_AGENT_INDEX_MAP[agent_name]
    # Try substring match on role keywords
    for keyword, idx in _HOK_AGENT_INDEX_MAP.items():
        if keyword in agent_name:
            return idx
    # 优先使用 hero_role_map（实际对局分路）
    if hero_role_map and agent_name in hero_role_map:
        role = hero_role_map[agent_name]
        if role in _HOK_AGENT_INDEX_MAP:
            return _HOK_AGENT_INDEX_MAP[role]
    # 回退：hero name → enemy index → ally index (offset by -5)
    if _HOK_CONSTANTS_AVAILABLE and agent_name in HERO_NAME_TO_INDEX:
        enemy_idx = HERO_NAME_TO_INDEX[agent_name]
        ally_idx = enemy_idx - 5  # enemy 5-9 → ally 0-4
        if 0 <= ally_idx <= 4:
            return ally_idx
    return -1


def _extract_entities_from_condition(condition_text: str) -> List[int]:
    """Extract entity indices from a 等待(condition) condition text.

    Scans the condition text for hero names, monster names, tower names,
    buff names, river creature names, and jungle camp names.

    Args:
        condition_text: The condition string inside 等待(...).

    Returns:
        List of entity indices found in the condition text.
    """
    if not condition_text or not _HOK_CONSTANTS_AVAILABLE:
        return []

    indices = []

    # Check hero names (longest match first to avoid partial matches)
    hero_matches = [(name, idx) for name, idx in HERO_NAME_TO_INDEX.items()
                    if name in condition_text]
    if hero_matches:
        best = max(hero_matches, key=lambda x: len(x[0]))
        indices.append(best[1])

    # Check monster names
    for name, idx in MONSTER_NAME_TO_INDEX.items():
        if name in condition_text:
            indices.append(idx)
            break

    # Check tower keywords
    tower_matches = [(kw, idx) for kw, idx in TOWER_KEYWORDS.items()
                     if kw in condition_text]
    if tower_matches:
        best = max(tower_matches, key=lambda x: len(x[0]))
        indices.append(best[1])

    # Check river creature keywords
    for kw, idx in RIVER_CREATURE_KEYWORDS.items():
        if kw in condition_text:
            indices.append(idx)
            break

    # Check jungle camp keywords
    for kw, idx in JUNGLE_CAMP_KEYWORDS.items():
        if kw in condition_text:
            indices.append(idx)
            break

    # Check lane keywords (for minion frontline)
    for kw, idx in LANE_KEYWORDS.items():
        if kw in condition_text:
            indices.append(idx)
            break

    # Check ally role keywords (e.g. "队友韩信到达" → ally hero)
    ally_keywords = ["队友", "友方", "己方"]
    if any(kw in condition_text for kw in ally_keywords):
        for kw, idx in ALLY_ROLE_KEYWORDS.items():
            if kw in condition_text:
                indices.append(idx)
                break

    return list(set(indices))


def _resolve_attack_target(target_text: str) -> List[int]:
    """Resolve the target of a 主动攻击{target} instruction to entity indices.

    Args:
        target_text: The target string after "主动攻击".

    Returns:
        List of entity indices for the target.
    """
    if not target_text or not _HOK_CONSTANTS_AVAILABLE:
        return []

    target_text = target_text.strip()

    # 拦截泛称："敌方英雄" / "敌人" / "对面" 等 → 标记所有敌方英雄 (5-9)
    generic_enemy_keywords = ["敌方英雄", "敌人", "对面", "敌方"]
    if target_text in generic_enemy_keywords:
        _hok_e_logger.warning(
            "攻击目标使用了泛称 '%s'，应在 Prompt 中约束 LLM 输出具体目标名。"
            "降级处理：标记所有敌方英雄 (indices 5-9)。", target_text
        )
        return list(range(ENEMY_TOP, ENEMY_SUPPORT + 1))  # [5,6,7,8,9]

    # Try exact match in TARGET_NAME_TO_INDEX
    if target_text in TARGET_NAME_TO_INDEX:
        return [TARGET_NAME_TO_INDEX[target_text]]

    # Try substring match (longest first)
    matches = [(name, idx) for name, idx in TARGET_NAME_TO_INDEX.items()
               if name in target_text]
    if matches:
        best = max(matches, key=lambda x: len(x[0]))
        return [best[1]]

    # Try enemy role keywords
    for kw, idx in ENEMY_ROLE_KEYWORDS.items():
        if kw in target_text:
            return [idx]

    return []


# ── 附近实体名 → entity index 映射 ──

def _nearby_entity_name_to_indices(entity_name: str, entity_camp: str) -> List[int]:
    """将附近实体的名称和阵营映射到 E 矩阵 entity index。

    用于 移动至(z,x) 指令标记目标坐标附近的实体。

    Args:
        entity_name: 实体名称（如 "马可波罗", "暴君", "己方外塔"）
        entity_camp: 实体阵营 ("ally" / "enemy" / "neutral")

    Returns:
        对应的 entity index 列表
    """
    if not _HOK_CONSTANTS_AVAILABLE:
        return []

    # 英雄名 → 直接查 TARGET_NAME_TO_INDEX（返回的是 enemy 5-9 的 index）
    if entity_name in HERO_NAME_TO_INDEX:
        hero_idx = HERO_NAME_TO_INDEX[entity_name]  # enemy index 5-9
        if entity_camp == "ally":
            # 友方英雄：转换为 ally index 0-4
            return [hero_idx - 5]
        else:
            return [hero_idx]

    # 野怪/buff 名
    if entity_name in MONSTER_NAME_TO_INDEX:
        return [MONSTER_NAME_TO_INDEX[entity_name]]

    # 河道生物
    for kw, idx in RIVER_CREATURE_KEYWORDS.items():
        if kw in entity_name:
            return [idx]

    # 建筑（塔/水晶）
    for kw, idx in TOWER_KEYWORDS.items():
        if kw in entity_name:
            return [idx]

    # 兵线前沿
    if "兵线" in entity_name:
        for kw, idx in LANE_KEYWORDS.items():
            if kw in entity_name:
                return [idx]

    return []


def build_hok_E_row(task_text: str, n_entities: int = 41,
                    agent_name: str = None,
                    hero_role_map: dict = None,
                    frame_entities: list = None) -> List[float]:
    """Build a single E-matrix row for a HoK task using the 4-instruction set.

    Instruction mapping rules:
      1. 等待(condition)  → agent self + entities from condition text
      2. 主动攻击{target} → agent self + target entity
      3. 推塔             → agent self + nearest enemy tower (default: mid outer)
      4. 移动至(z,x)      → agent self + (z,x) 附近的实体

    If the task text doesn't match any of the 4 instructions, logs a warning
    and falls back to marking only the agent's own entity (degraded mode).

    Args:
        task_text: Chinese task description (must be one of 4 instruction types).
        n_entities: Total entity count (default 41 for HoK).
        agent_name: Agent role name (e.g. "上路", "打野", "韩信").
        hero_role_map: 可选的 {英雄名: 分路名} 映射（从 state_text 解析）。
        frame_entities: 可选的帧实体列表（来自 nearby_entity_utils.extract_all_entities_from_frame）。
            提供此参数时，移动至(z,x) 会标记目标坐标附近的实体。

    Returns:
        List of floats, length n_entities. 1.0 = task depends on entity.
    """
    row = [0.0] * n_entities

    # Always mark agent's own entity
    my_idx = -1
    if agent_name:
        my_idx = hok_agent_name_to_entity_index(agent_name, hero_role_map)
        if 0 <= my_idx < n_entities:
            row[my_idx] = 1.0

    if not task_text or not _HOK_CONSTANTS_AVAILABLE:
        return row

    # Classify instruction using regex patterns
    itype, match = classify_instruction(task_text)

    if itype == "move_to":
        # 移动至(z,x) → agent self + 目标坐标附近的实体
        target_z = int(match.group(1))
        target_x = int(match.group(2))
        if frame_entities:
            _mark_nearby_entities_on_row(
                row, (target_z, target_x), frame_entities,
                n_entities, exclude_name=agent_name,
                distance_threshold=3,
            )

    elif itype == "attack":
        # 主动攻击{target} → agent self + target entity
        target_text = match.group(1)
        target_indices = _resolve_attack_target(target_text)
        for idx in target_indices:
            if 0 <= idx < n_entities:
                row[idx] = 1.0

    elif itype == "push_tower":
        # 推塔 → agent self + nearest enemy tower
        # Default to enemy mid outer tower; in practice, the nearest tower
        # depends on agent position, but for E-matrix we use a reasonable default
        if _HOK_CONSTANTS_AVAILABLE:
            row[ENEMY_TOWER_MID_OUTER] = 1.0

    elif itype == "wait":
        # 等待(condition) → agent self + entities from condition
        condition_text = match.group(1)
        condition_indices = _extract_entities_from_condition(condition_text)
        for idx in condition_indices:
            if 0 <= idx < n_entities:
                row[idx] = 1.0

    else:
        # Unknown instruction — degraded mode: only agent self
        _hok_e_logger.warning(
            "Task text does not match any of the 4 instruction patterns: '%s'. "
            "Falling back to agent-self-only marking.", task_text
        )

    return row


def _mark_nearby_entities_on_row(
    row: List[float],
    center_pos: tuple,
    frame_entities: list,
    n_entities: int,
    exclude_name: str = None,
    distance_threshold: int = 3,
) -> None:
    """扫描 center_pos 附近的实体，将对应的 entity index 标记到 E 矩阵行中。

    Args:
        row: E 矩阵行（原地修改）
        center_pos: 目标网格坐标 (z, x)
        frame_entities: 帧实体列表（来自 nearby_entity_utils.extract_all_entities_from_frame）
        n_entities: 实体总数
        exclude_name: 要排除的实体名称（如 agent 自身）
        distance_threshold: 曼哈顿距离阈值（默认 3 格）
    """
    for entity in frame_entities:
        if not entity.get("alive", True):
            continue
        if exclude_name and entity.get("name") == exclude_name:
            continue
        entity_pos = tuple(entity.get("pos", [0, 0]))
        dist = abs(center_pos[0] - entity_pos[0]) + abs(center_pos[1] - entity_pos[1])
        if dist <= distance_threshold:
            indices = _nearby_entity_name_to_indices(
                entity["name"], entity.get("camp", "neutral")
            )
            for idx in indices:
                if 0 <= idx < n_entities:
                    row[idx] = 1.0


def build_hok_e_matrix(task_chain_dict: dict, agent_name: str,
                       n_entities: int = 41,
                       hero_role_map: dict = None,
                       frame_entities: list = None) -> List[List[float]]:
    """Build the complete E-matrix for a HoK agent's task chain.

    This is the **single source of truth** for HoK E-matrix construction,
    used by both training (construct_data.py) and inference (eia_manager.py).

    Only the 4 atomic instructions are supported:
      - 等待(condition), 主动攻击{target}, 推塔, 移动至(z,x)

    Args:
        task_chain_dict: Dict mapping agent names to task lists.
            Example: {"韩信": ["移动至(14,14)", "等待(妲己出现在视野)", "主动攻击妲己"],
                      "瑶": ["移动至(13,13)", "等待(韩信发起攻击)", "主动攻击妲己"]}
        agent_name: The agent whose E-matrix to build (e.g. "打野", "韩信").
        n_entities: Total entity count (default 41).
        hero_role_map: 可选的 {英雄名: 分路名} 映射（从 state_text 解析）。
        frame_entities: 可选的帧实体列表（用于移动至指令的附近实体标记）。

    Returns:
        E-matrix as list of lists, shape (L, n_entities),
        where L = number of sub-tasks for this agent.
    """
    # Get this agent's task chain
    tasks = task_chain_dict.get(agent_name, [])
    if not tasks:
        # Try matching by role keyword
        my_idx = hok_agent_name_to_entity_index(agent_name, hero_role_map)
        if my_idx >= 0:
            for key, task_list in task_chain_dict.items():
                if hok_agent_name_to_entity_index(key, hero_role_map) == my_idx:
                    tasks = task_list
                    break

    if not tasks:
        return []

    # Ensure tasks is a list of strings
    if isinstance(tasks, str):
        tasks = [tasks]

    e_matrix = []
    for task_text in tasks:
        row = build_hok_E_row(task_text, n_entities, agent_name,
                              hero_role_map=hero_role_map,
                              frame_entities=frame_entities)
        e_matrix.append(row)

    return e_matrix


def validate_hok_instruction(task_text: str) -> bool:
    """Check if a task text is a valid 4-instruction-set instruction.

    Args:
        task_text: Task text to validate.

    Returns:
        True if the text matches one of the 4 instruction patterns.
    """
    if not task_text or not _HOK_CONSTANTS_AVAILABLE:
        return False
    itype, _ = classify_instruction(task_text)
    return itype != "unknown"


def _strip_whitespace_around_parens(text: str) -> str:
    """Remove whitespace between instruction keyword and parenthesis.

    Handles LLM output variants like:
      - "移动至 (19,25)"  → "移动至(19,25)"
      - "等待 (条件)"     → "等待(条件)"
      - "主动攻击 妲己"   → "主动攻击妲己"
    """
    import re
    # "移动至 (" → "移动至("
    text = re.sub(r"移动至\s+\(", "移动至(", text)
    # "移动到 (" → "移动到("
    text = re.sub(r"移动到\s+\(", "移动到(", text)
    # "等待 (" → "等待("
    text = re.sub(r"等待\s+\(", "等待(", text)
    # "主动攻击 target" → "主动攻击target"
    text = re.sub(r"主动攻击\s+", "主动攻击", text)
    # Normalize whitespace inside coordinates: "(19, 25)" → "(19,25)"
    text = re.sub(r"\(\s*(\d+)\s*,\s*(\d+)\s*\)", r"(\1,\2)", text)
    return text


def normalize_hok_instruction(task_text: str) -> Optional[str]:
    """Try to normalize a non-standard instruction to one of the 4 types.

    Common mappings:
      - "Gank妲己" → "主动攻击妲己"
      - "击杀暴君" → "主动攻击暴君"
      - "清兵" → None (cannot be reliably mapped)
      - "跟随韩信" → "等待(韩信到达附近)"
      - "移动至 (19,25)" → "移动至(19,25)"  (whitespace tolerance)
      - "等待 (条件)" → "等待(条件)"  (whitespace tolerance)

    Args:
        task_text: Possibly non-standard task text.

    Returns:
        Normalized instruction string, or None if cannot be mapped.
    """
    if not task_text:
        return None

    # Step 1: Strip whitespace around parentheses (LLM output tolerance)
    cleaned = _strip_whitespace_around_parens(task_text.strip())

    # Already valid after whitespace normalization?
    if validate_hok_instruction(cleaned):
        return cleaned

    text = cleaned

    # Gank/击杀/攻击/追击/消耗 + target → 主动攻击{target}
    attack_prefixes = ["Gank", "gank", "GANK", "击杀", "攻击", "追击", "主动消耗", "抓"]
    for prefix in attack_prefixes:
        if text.startswith(prefix):
            target = text[len(prefix):].strip()
            if target:
                return f"主动攻击{target}"

    # 争夺{monster} → 主动攻击{monster}
    if text.startswith("争夺"):
        target = text[2:].strip()
        if target:
            return f"主动攻击{target}"

    # 推X塔 → 推塔
    if "推" in text and "塔" in text:
        return "推塔"

    # 移动到/移动至 without coordinates → cannot map precisely
    if text.startswith("移动到") or text.startswith("移动至"):
        return None

    # 跟随/保护/协助 + hero → 等待(hero到达附近)
    follow_prefixes = ["跟随", "保护", "协助", "支援"]
    for prefix in follow_prefixes:
        if text.startswith(prefix):
            target = text[len(prefix):].strip()
            if target:
                return f"等待({target}到达附近)"

    return None
