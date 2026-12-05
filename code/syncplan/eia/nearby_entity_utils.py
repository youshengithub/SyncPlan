"""
EIA 附近实体计算工具（共享模块）
================================
纯规则驱动的附近实体计算，基于帧数据中实体的网格坐标。

此模块是 **共享模块**，被以下三处共同使用：
  - eia/games/hok/collect_hok_eia.py     (数据采集端)
  - eia/eia_manager.py                   (推理端，未来接入)
  - llm_planner/syncplan_pipeline/...         (SyncPlan 离线数据构造 Pipeline)

设计原则：
  - 不考虑战争迷雾，默认所有实体均可见
  - 距离计算自 v1 起使用 **欧氏距离** ``sqrt(dx^2 + dy^2)``，默认阈值 5（``<=`` 含边界）
  - 兵线前沿标注为"兵线前沿"而非具体小兵
  - Agent 自身在 agent_nearby 中被排除

变更记录：
  - v1 (SyncPlan Pipeline)：``_scan_nearby`` 距离度量从曼哈顿改为欧氏，默认阈值 3 → 5。
    ``_manhattan_distance`` 函数保留以兼容潜在外部调用，但本模块内的扫描函数不再使用。
"""

from __future__ import annotations

import re
import logging
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# ── 坐标转换常量 ──
_RAW_MIN = -59493.5
_BLOCK = 4103


def _raw_to_grid(x: float, z: float) -> Tuple[int, int]:
    """将原始 HoK 坐标转换为 29×29 网格坐标。

    Args:
        x: 原始 X 坐标
        z: 原始 Z 坐标

    Returns:
        (grid_x, grid_z) 网格坐标
    """
    gx = min(max(int((float(x) - _RAW_MIN) // _BLOCK), 0), 28)
    gz = min(max(int((float(z) - _RAW_MIN) // _BLOCK), 0), 28)
    return gx, gz


def _manhattan_distance(pos1: Tuple[int, int], pos2: Tuple[int, int]) -> int:
    """计算两个网格坐标之间的曼哈顿距离。

    保留以兼容潜在外部调用者；本模块内的 ``_scan_nearby`` 已迁移至欧氏距离。
    """
    return abs(pos1[0] - pos2[0]) + abs(pos1[1] - pos2[1])


def _euclidean_distance(pos1: Tuple[int, int], pos2: Tuple[int, int]) -> float:
    """计算两个网格坐标之间的欧氏距离 ``sqrt(dx^2 + dy^2)``。

    自 SyncPlan Pipeline v1 起，附近实体扫描统一使用欧氏距离 + 默认阈值 5（含边界）。
    """
    dx = pos1[0] - pos2[0]
    dy = pos1[1] - pos2[1]
    return (dx * dx + dy * dy) ** 0.5


# ═══════════════════════════════════════════════════════════════
#  帧实体提取
# ═══════════════════════════════════════════════════════════════

def extract_all_entities_from_frame(frame_dict: Dict[str, Any]) -> List[Dict]:
    """从 abs JSON 帧数据中提取所有实体信息。

    不考虑战争迷雾，默认所有实体可见。
    兵线前沿标注为"兵线前沿"而非具体小兵。

    Args:
        frame_dict: abs JSON 帧数据字典

    Returns:
        实体列表，每个实体包含：
        {
            "name": str,          # 实体名称（中文）
            "camp": str,          # 阵营: "ally" / "enemy" / "neutral"
            "pos": [int, int],    # 网格坐标 [x, z]
            "entity_type": str,   # 实体类型: "hero" / "building" / "monster" / "minion_front"
            "hp_pct": float,      # HP 百分比（仅英雄和建筑有此字段）
            "alive": bool,        # 是否存活
        }
    """
    entities = frame_dict.get("entities", [])
    result = []

    # 用于兵线前沿聚合
    minion_fronts = {"ally": {}, "enemy": {}}  # camp -> {lane: [positions]}

    for e in entities:
        etype = str(e.get("type", "")).upper()
        camp_id = int(e.get("belong_camp", 0) or 0)
        camp_str = "ally" if camp_id == 1 else "enemy" if camp_id == 2 else "neutral"

        loc_x = float(e.get("location_x", 0) or 0)
        loc_z = float(e.get("location_z", 0) or 0)
        gx, gz = _raw_to_grid(loc_x, loc_z)

        hp = int(e.get("hp", 0) or 0)
        max_hp = int(e.get("max_hp", 1) or 1)
        hp_pct = round(hp / max(max_hp, 1) * 100, 1)
        alive = hp > 0

        if etype == "PLAYER":
            hero_name = e.get("hero_name", "") or ""
            config_id = str(e.get("hero_config_id", ""))
            born_pos = int(e.get("born_position", 0) or 0)
            # 使用英雄名，如果没有则用 config_id
            name = hero_name if hero_name else f"英雄({config_id})"
            result.append({
                "name": name,
                "camp": camp_str,
                "pos": [gx, gz],
                "entity_type": "hero",
                "hp_pct": hp_pct,
                "alive": alive,
            })

        elif etype == "ORGAN":
            sub = str(e.get("sub_type", "") or "")
            if sub in ("21", "22", "24"):
                tower_type = {"21": "外塔", "22": "高地塔", "24": "水晶"}[sub]
                camp_prefix = "己方" if camp_id == 1 else "敌方"
                name = f"{camp_prefix}{tower_type}"
                result.append({
                    "name": name,
                    "camp": camp_str,
                    "pos": [gx, gz],
                    "entity_type": "building",
                    "hp_pct": hp_pct,
                    "alive": alive,
                })

        elif etype == "MONSTER":
            sub = str(e.get("sub_type", "") or "")
            if sub in ("12", "16", "17"):
                name = "暴君"
                result.append({
                    "name": name,
                    "camp": "neutral",
                    "pos": [gx, gz],
                    "entity_type": "monster",
                    "hp_pct": hp_pct,
                    "alive": alive,
                })
            elif sub in ("13", "18", "19"):
                name = "主宰"
                result.append({
                    "name": name,
                    "camp": "neutral",
                    "pos": [gx, gz],
                    "entity_type": "monster",
                    "hp_pct": hp_pct,
                    "alive": alive,
                })
            elif sub in ("14",):
                name = "蓝buff"
                result.append({
                    "name": name,
                    "camp": camp_str,
                    "pos": [gx, gz],
                    "entity_type": "monster",
                    "hp_pct": hp_pct,
                    "alive": alive,
                })
            elif sub in ("15",):
                name = "红buff"
                result.append({
                    "name": name,
                    "camp": camp_str,
                    "pos": [gx, gz],
                    "entity_type": "monster",
                    "hp_pct": hp_pct,
                    "alive": alive,
                })
            elif sub in ("25",):
                name = "空间之灵"
                result.append({
                    "name": name,
                    "camp": "neutral",
                    "pos": [gx, gz],
                    "entity_type": "monster",
                    "hp_pct": hp_pct,
                    "alive": alive,
                })
            elif sub in ("26",):
                name = "红隼"
                result.append({
                    "name": name,
                    "camp": "neutral",
                    "pos": [gx, gz],
                    "entity_type": "monster",
                    "hp_pct": hp_pct,
                    "alive": alive,
                })
            elif sub == "11":
                # 小兵 → 聚合为兵线前沿
                # 根据位置判断路线
                if gz < 10:
                    lane = "上路"
                elif gz > 18:
                    lane = "下路"
                else:
                    lane = "中路"
                if camp_str not in minion_fronts:
                    minion_fronts[camp_str] = {}
                if lane not in minion_fronts[camp_str]:
                    minion_fronts[camp_str][lane] = []
                minion_fronts[camp_str][lane].append((gx, gz))

    # 聚合兵线前沿
    for camp_str, lanes in minion_fronts.items():
        for lane, positions in lanes.items():
            if not positions:
                continue
            # 取最前沿的位置（对于己方兵线取最远的，对于敌方兵线取最近的）
            avg_x = sum(p[0] for p in positions) // len(positions)
            avg_z = sum(p[1] for p in positions) // len(positions)
            camp_prefix = "己方" if camp_str == "ally" else "敌方"
            result.append({
                "name": f"{camp_prefix}{lane}兵线前沿",
                "camp": camp_str,
                "pos": [avg_x, avg_z],
                "entity_type": "minion_front",
                "alive": True,
            })

    return result


# ═══════════════════════════════════════════════════════════════
#  目标位置解析
# ═══════════════════════════════════════════════════════════════

# 4 种指令的正则模式
_PATTERN_MOVE_TO = re.compile(r"移动至\s*\((\d+),\s*(\d+)\)")
_PATTERN_ATTACK = re.compile(r"主动攻击\s*(.+)")
_PATTERN_PUSH_TOWER = re.compile(r"^推塔$")
_PATTERN_WAIT = re.compile(r"等待\s*\((.+)\)")


def _get_target_position(
    task_text: str,
    frame_entities: List[Dict],
    agent_camp: str = "ally",
) -> Optional[Tuple[int, int]]:
    """从任务文本中解析目标位置。

    Args:
        task_text: 子任务文本（4 种指令之一）
        frame_entities: 帧实体列表
        agent_camp: Agent 阵营

    Returns:
        目标网格坐标 (x, z)，或 None
    """
    task_text = task_text.strip()

    # 移动至(z,x) → 直接解析坐标
    m = _PATTERN_MOVE_TO.match(task_text)
    if m:
        return (int(m.group(1)), int(m.group(2)))

    # 主动攻击{target} → 从帧实体中查找目标
    m = _PATTERN_ATTACK.match(task_text)
    if m:
        target_name = m.group(1).strip()
        return _find_entity_position(target_name, frame_entities)

    # 推塔 → 查找最近的敌方塔
    if _PATTERN_PUSH_TOWER.match(task_text):
        enemy_camp = "enemy" if agent_camp == "ally" else "ally"
        return _find_nearest_enemy_tower(frame_entities, enemy_camp)

    # 等待(condition) → 尝试解析条件中的实体/位置
    m = _PATTERN_WAIT.match(task_text)
    if m:
        condition = m.group(1)
        # 尝试从条件中提取坐标
        coord_match = re.search(r"\((\d+),\s*(\d+)\)", condition)
        if coord_match:
            return (int(coord_match.group(1)), int(coord_match.group(2)))
        # 尝试从条件中提取实体名
        for entity in frame_entities:
            if entity["name"] in condition:
                return tuple(entity["pos"])
        return None

    return None


def _find_entity_position(
    target_name: str,
    frame_entities: List[Dict],
) -> Optional[Tuple[int, int]]:
    """在帧实体列表中查找指定名称的实体位置。

    支持模糊匹配（子串匹配），优先精确匹配。

    Args:
        target_name: 目标实体名称
        frame_entities: 帧实体列表

    Returns:
        实体网格坐标，或 None
    """
    # 精确匹配
    for entity in frame_entities:
        if entity["name"] == target_name and entity.get("alive", True):
            return tuple(entity["pos"])

    # 子串匹配（最长匹配优先）
    matches = []
    for entity in frame_entities:
        if (target_name in entity["name"] or entity["name"] in target_name) and entity.get("alive", True):
            matches.append(entity)
    if matches:
        best = max(matches, key=lambda e: len(e["name"]))
        return tuple(best["pos"])

    return None


def _find_nearest_enemy_tower(
    frame_entities: List[Dict],
    enemy_camp: str = "enemy",
) -> Optional[Tuple[int, int]]:
    """查找最近的存活敌方塔位置。

    Args:
        frame_entities: 帧实体列表
        enemy_camp: 敌方阵营标识

    Returns:
        最近敌方塔的网格坐标，或 None
    """
    towers = [
        e for e in frame_entities
        if e["camp"] == enemy_camp
        and e["entity_type"] == "building"
        and e.get("alive", True)
    ]
    if not towers:
        return None
    # 返回第一个存活的敌方塔（通常是外塔）
    return tuple(towers[0]["pos"])


# ═══════════════════════════════════════════════════════════════
#  附近实体扫描
# ═══════════════════════════════════════════════════════════════

def _scan_nearby(
    center_pos: Tuple[int, int],
    frame_entities: List[Dict],
    exclude_name: Optional[str] = None,
    distance_threshold: float = 5.0,
    max_count: int = 5,
) -> List[Dict]:
    """扫描指定位置附近的所有实体（欧氏距离）。

    自 SyncPlan Pipeline v1 起：
      - 距离度量改为 **欧氏距离** ``sqrt(dx^2 + dy^2)``；
      - 默认阈值 ``distance_threshold`` 改为 ``5.0``（含边界，``<=``）。

    Args:
        center_pos: 中心网格坐标 (x, z)
        frame_entities: 帧实体列表
        exclude_name: 要排除的实体名称（如 Agent 自身）
        distance_threshold: 欧氏距离阈值（默认 5.0，含边界）
        max_count: 最大返回数量（默认 5）

    Returns:
        附近实体列表，每个实体包含 name, camp, pos, dist（float），hp_pct（可选）
    """
    nearby = []
    for entity in frame_entities:
        # 排除指定实体
        if exclude_name and entity["name"] == exclude_name:
            continue
        # 排除已死亡实体
        if not entity.get("alive", True):
            continue

        entity_pos = tuple(entity["pos"])
        dist = _euclidean_distance(center_pos, entity_pos)
        if dist <= distance_threshold:
            info = {
                "name": entity["name"],
                "camp": entity["camp"],
                "pos": list(entity["pos"]),
                "dist": dist,
            }
            # 仅英雄和建筑有 hp_pct
            if "hp_pct" in entity:
                info["hp_pct"] = entity["hp_pct"]
            nearby.append(info)

    # 按距离排序，取最近的 max_count 个
    nearby.sort(key=lambda x: x["dist"])
    return nearby[:max_count]


# ═══════════════════════════════════════════════════════════════
#  核心函数：计算任务附近实体
# ═══════════════════════════════════════════════════════════════

def compute_nearby_entities(
    task_text: str,
    task_status: str,
    agent_name: str,
    frame_entities: List[Dict],
    agent_pos: Optional[Tuple[int, int]],
    distance_threshold: float = 5.0,
) -> Dict:
    """计算单个子任务的附近实体信息。

    为指定子任务计算：
    1. agent_nearby: Agent 附近的实体（排除 Agent 自身）
    2. target_nearby: 任务目标附近的实体

    Args:
        task_text: 子任务文本
        task_status: 任务状态 ("executing" / "pending")
        agent_name: Agent 名称
        frame_entities: 帧实体列表
        agent_pos: Agent 网格坐标 (x, z)，可能为 None
        distance_threshold: 欧氏距离阈值（默认 5.0 格，由 SyncPlan Pipeline 统一）

    Returns:
        {
            "task": str,
            "status": str,
            "agent_nearby": [...],
            "target_nearby": [...]
        }
    """
    result = {
        "task": task_text,
        "status": task_status,
        "agent_nearby": [],
        "target_nearby": [],
    }

    # 计算 Agent 附近实体
    if agent_pos is not None:
        result["agent_nearby"] = _scan_nearby(
            center_pos=agent_pos,
            frame_entities=frame_entities,
            exclude_name=agent_name,
            distance_threshold=distance_threshold,
        )

    # 计算目标附近实体
    target_pos = _get_target_position(task_text, frame_entities)
    if target_pos is not None:
        result["target_nearby"] = _scan_nearby(
            center_pos=target_pos,
            frame_entities=frame_entities,
            exclude_name=None,  # 目标附近不排除任何实体
            distance_threshold=distance_threshold,
        )

    return result
