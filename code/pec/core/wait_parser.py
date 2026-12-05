"""
Wait 指令解析器 — Overcooked 5 类指令版

将 LLM 输出的 wait_agents(...) / wait_entity(...) 文本解析为结构化对象，
支持 & / | 逻辑组合。

数据类:
    - WaitAgents: 等待其他 Agent 的某条指令 start / done
    - WaitEntity: 等待实体属性变化
    - WaitCompound: 逻辑组合（AND / OR）

解析入口:
    - parse_wait(text) -> WaitAgents | WaitEntity | WaitCompound | None

格式硬约束:
    - 所有指令名 / 参数（除坐标数值与 @序号）一律小写
    - 参数之间不允许任何空格
    - 设施 entity 必须形如 <type>(x,y)
    - wait_agents 第三参数为 <instruction_text>@<1-based-index>
"""

import logging
import re
from dataclasses import dataclass
from typing import Any, List, Literal, Optional, Tuple, Union

logger = logging.getLogger(__name__)

# ================================================================
# 常量定义
# ================================================================

# 支持的事件类型
VALID_EVENT_TYPES = {"start", "done"}

# 支持的比较运算符
VALID_OPERATORS = {"eq", "ne", "lt", "lte", "le", "gt", "gte", "ge"}

# 仅允许的 agent 名称
VALID_AGENT_NAMES = {"player1", "player2"}

# Overcooked 设施类型（resolve_entity 由 adapter 在运行期最终校验）
VALID_FACILITY_TYPES = {
    "pot", "onion_dispenser", "dish_dispenser", "serving", "counter",
}

# entity 解析正则：<type>(x,y)，type 仅允许小写字母与下划线
_ENTITY_FACILITY_RE = re.compile(r"^([a-z_]+)\((\d+),(\d+)\)$")

# 逻辑组合最大条件数
MAX_COMPOUND_CONDITIONS = 4


# ================================================================
# 数据类定义
# ================================================================


@dataclass
class WaitAgents:
    """等待其他 Agent 的某条指令 start / done。"""
    agent_name: str
    event_type: Literal["start", "done"]
    instruction_text: str
    instruction_index: int  # 1-based 在目标 agent chain 中的位置序号

    def __str__(self) -> str:
        return (
            f"wait_agents({self.agent_name},{self.event_type},"
            f"{self.instruction_text}@{self.instruction_index})"
        )


@dataclass
class WaitEntity:
    """等待实体属性变化。entity_name 形如 'pot(3,1)' / 'player1'。"""
    entity_name: str
    attribute: str
    operator: str
    target_value: Any

    def __str__(self) -> str:
        return (
            f"wait_entity({self.entity_name},{self.attribute},"
            f"{self.operator},{self.target_value})"
        )


@dataclass
class WaitCompound:
    """逻辑组合条件（AND / OR）。"""
    mode: Literal["and", "or"]
    conditions: List[Union[WaitAgents, WaitEntity]]

    def __str__(self) -> str:
        sep = " & " if self.mode == "and" else " | "
        return sep.join(str(c) for c in self.conditions)


# ================================================================
# 解析异常
# ================================================================


class WaitParseError(Exception):
    """Wait 指令解析失败。"""
    pass


class WaitValidationError(Exception):
    """Wait 指令静态校验失败。"""
    pass


# ================================================================
# 内部辅助函数
# ================================================================


def _check_no_inner_whitespace(text: str) -> None:
    """
    校验括号内任何位置都不允许出现空白字符（空格 / 制表符 / 全角空格）。

    Args:
        text: 完整指令文本

    Raises:
        WaitParseError: 出现空白字符
    """
    # 允许 & / | 组合的外层 " & " / " | " 两侧空格 —— 但是组合分割已经在外层完成。
    # 此处针对单条指令文本（已剥离组合连接符）做严格校验。
    for ch in text:
        if ch.isspace():
            raise WaitParseError(
                f"指令参数禁止包含空白字符: '{text}' 中出现 '{repr(ch)}'"
            )


def _extract_parenthesized_args(text: str, prefix: str) -> str:
    """
    从 'prefix(...)' 格式中提取最外层括号内的原始内容。

    Args:
        text: 完整文本（应当已经去除组合分割并通过空格校验）
        prefix: 前缀，如 "wait_agents"

    Returns:
        括号内的原始字符串（保留嵌套括号）

    Raises:
        WaitParseError: 格式不匹配
    """
    if not text.startswith(prefix + "("):
        raise WaitParseError(f"文本不以 '{prefix}(' 开头: {text}")

    if not text.endswith(")"):
        raise WaitParseError(f"文本不以 ')' 结尾: {text}")

    start = len(prefix)
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "(":
            depth += 1
        elif text[i] == ")":
            depth -= 1
            if depth == 0:
                if i != len(text) - 1:
                    raise WaitParseError(f"'{prefix}(...)' 后存在多余字符: {text}")
                return text[start + 1:i]

    raise WaitParseError(f"括号不匹配: {text}")


def _split_top_level_commas(inner: str) -> List[str]:
    """
    按顶层（depth=0）逗号分割，保留嵌套括号内的逗号。

    Args:
        inner: 括号内字符串

    Returns:
        各段字符串列表（不去空格，因为禁止空格）
    """
    parts: List[str] = []
    depth = 0
    cur_start = 0
    for i, ch in enumerate(inner):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth < 0:
                raise WaitParseError(f"括号不匹配: {inner}")
        elif ch == "," and depth == 0:
            parts.append(inner[cur_start:i])
            cur_start = i + 1
    parts.append(inner[cur_start:])
    if depth != 0:
        raise WaitParseError(f"括号不匹配: {inner}")
    return parts


def _convert_target_value(value_str: str) -> Any:
    """
    将字符串形式的 target_value 自动转换为对应的 Python 类型。

    转换规则:
        - "true" / "false" → bool
        - 包含小数点的数字 → float
        - 纯整数 → int
        - 其他 → 保持原字符串
    """
    lower = value_str.lower()

    if lower == "true":
        return True
    if lower == "false":
        return False

    if "." in value_str:
        try:
            return float(value_str)
        except ValueError:
            pass

    try:
        return int(value_str)
    except ValueError:
        pass

    return value_str


def _detect_compound_separator(text: str) -> Optional[Tuple[str, str]]:
    """
    检测顶层（depth=0）是否包含 ' & ' 或 ' | '。

    Args:
        text: 完整 task 文本

    Returns:
        (separator, mode) 如 (" & ", "and")；如不包含返回 None

    Raises:
        WaitValidationError: 同时混用 & 与 |
    """
    depth = 0
    has_and = False
    has_or = False

    for i in range(len(text) - 2):
        ch = text[i]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif depth == 0:
            if text[i:i + 3] == " & ":
                has_and = True
            elif text[i:i + 3] == " | ":
                has_or = True

    if has_and and has_or:
        raise WaitValidationError(f"不允许混用 '&' 和 '|' 连接符: {text}")

    if has_and:
        return " & ", "and"
    if has_or:
        return " | ", "or"
    return None


def _split_compound_parts(text: str, separator: str) -> List[str]:
    """
    按顶层连接符分割组合表达式。

    Args:
        text: 完整 task 文本
        separator: 连接符，如 " & " 或 " | "

    Returns:
        分割后的各部分列表（每段已 strip）
    """
    parts: List[str] = []
    depth = 0
    cur_start = 0
    sep_len = len(separator)

    i = 0
    while i < len(text):
        ch = text[i]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif depth == 0 and text[i:i + sep_len] == separator:
            parts.append(text[cur_start:i].strip())
            cur_start = i + sep_len
            i += sep_len
            continue
        i += 1

    remaining = text[cur_start:].strip()
    if remaining:
        parts.append(remaining)
    return parts


# ================================================================
# 解析函数
# ================================================================


def _validate_entity_string(entity: str) -> None:
    """
    校验 wait_entity 的 entity 字段格式。

    允许:
        - facility 形式: <type>(x,y)，type ∈ VALID_FACILITY_TYPES（最终设施存在性由 adapter 校验）
        - player 形式: player1 / player2

    Raises:
        WaitParseError: 格式非法
    """
    if entity in VALID_AGENT_NAMES:
        return
    m = _ENTITY_FACILITY_RE.match(entity)
    if m is None:
        raise WaitParseError(
            f"wait_entity 的 entity 必须形如 '<type>(x,y)' 或 'player1/player2'，实际为: '{entity}'"
        )
    facility_type = m.group(1)
    if facility_type not in VALID_FACILITY_TYPES:
        raise WaitParseError(
            f"wait_entity 的 facility 类型 '{facility_type}' 不在允许集合 {sorted(VALID_FACILITY_TYPES)} 中"
        )


def parse_wait_agents(
    text: str,
    valid_agents: Optional[List[str]] = None,
) -> WaitAgents:
    """
    解析 wait_agents(<agent_name>,<event_type>,<instruction_text>@<index>) 格式。

    示例:
        wait_agents(player2,done,move_to(1,1)@1)
        wait_agents(player1,start,interact(pot(3,1))@3)

    Args:
        text: 原始文本
        valid_agents: 可选的合法 agent 名称列表（默认 = VALID_AGENT_NAMES）

    Returns:
        WaitAgents 对象

    Raises:
        WaitParseError / WaitValidationError
    """
    _check_no_inner_whitespace(text)
    inner = _extract_parenthesized_args(text, "wait_agents")

    parts = _split_top_level_commas(inner)
    if len(parts) != 3:
        raise WaitParseError(
            f"wait_agents 需要 3 个参数 (agent_name,event_type,instruction_ref)，"
            f"实际得到 {len(parts)} 个: '{inner}'"
        )
    agent_name, event_type, instruction_ref = parts

    # ---- agent_name ----
    allowed_agents = set(valid_agents) if valid_agents is not None else VALID_AGENT_NAMES
    if agent_name not in allowed_agents:
        raise WaitValidationError(
            f"wait_agents 的 agent_name '{agent_name}' 不在合法集合 {sorted(allowed_agents)} 中"
        )

    # ---- event_type ----
    if event_type not in VALID_EVENT_TYPES:
        raise WaitValidationError(
            f"wait_agents 的 event_type 必须是 {sorted(VALID_EVENT_TYPES)}，实际为 '{event_type}'"
        )

    # ---- instruction_ref：拆分 @ ----
    if "@" not in instruction_ref:
        raise WaitValidationError(
            f"wait_agents 的 instruction_ref 必须形如 '<指令文本>@<1-based序号>'，"
            f"缺少 '@': '{instruction_ref}'"
        )
    at_pos = instruction_ref.rfind("@")
    instruction_text = instruction_ref[:at_pos]
    index_str = instruction_ref[at_pos + 1:]

    if not instruction_text:
        raise WaitValidationError(
            f"wait_agents 的 instruction_text 不能为空: '{instruction_ref}'"
        )

    if not index_str.isdigit():
        raise WaitValidationError(
            f"wait_agents 的 @ 后必须是 1-based 正整数，实际为 '{index_str}'"
        )
    instruction_index = int(index_str)
    if instruction_index < 1:
        raise WaitValidationError(
            f"wait_agents 的 instruction_index 必须 >= 1，实际为 {instruction_index}"
        )

    return WaitAgents(
        agent_name=agent_name,
        event_type=event_type,
        instruction_text=instruction_text,
        instruction_index=instruction_index,
    )


def parse_wait_entity(text: str) -> WaitEntity:
    """
    解析 wait_entity(<entity>,<attribute>,<operator>,<target_value>) 格式。

    示例:
        wait_entity(pot(3,1),cooked,eq,true)
        wait_entity(player2,has_onion,eq,true)

    Raises:
        WaitParseError / WaitValidationError
    """
    _check_no_inner_whitespace(text)
    inner = _extract_parenthesized_args(text, "wait_entity")

    parts = _split_top_level_commas(inner)
    if len(parts) != 4:
        raise WaitParseError(
            f"wait_entity 需要 4 个参数 (entity,attribute,operator,target_value)，"
            f"实际得到 {len(parts)} 个: '{inner}'"
        )
    entity, attribute, operator, target_value_str = parts

    _validate_entity_string(entity)

    if not attribute:
        raise WaitValidationError("wait_entity 的 attribute 不能为空")

    if operator not in VALID_OPERATORS:
        raise WaitValidationError(
            f"wait_entity 的 operator '{operator}' 不在 {sorted(VALID_OPERATORS)} 中"
        )

    target_value = _convert_target_value(target_value_str)

    return WaitEntity(
        entity_name=entity,
        attribute=attribute,
        operator=operator,
        target_value=target_value,
    )


def parse_wait_compound(
    text: str,
    valid_agents: Optional[List[str]] = None,
) -> WaitCompound:
    """
    解析包含 ' & ' / ' | ' 顶层连接符的组合 wait 表达式。
    """
    sep_info = _detect_compound_separator(text)
    if sep_info is None:
        raise WaitParseError(f"文本中未检测到顶层逻辑连接符 '&' 或 '|': {text}")

    separator, mode = sep_info
    parts = _split_compound_parts(text, separator)

    if len(parts) > MAX_COMPOUND_CONDITIONS:
        logger.warning(
            "[WaitParser] 组合条件数 %d 超过上限 %d，截断为前 %d 个",
            len(parts), MAX_COMPOUND_CONDITIONS, MAX_COMPOUND_CONDITIONS,
        )
        parts = parts[:MAX_COMPOUND_CONDITIONS]
    if len(parts) < 2:
        raise WaitParseError(f"组合 wait 至少需要 2 个条件，实际得到 {len(parts)} 个: {text}")

    conditions: List[Union[WaitAgents, WaitEntity]] = []
    for part in parts:
        if part.startswith("wait_agents("):
            conditions.append(parse_wait_agents(part, valid_agents))
        elif part.startswith("wait_entity("):
            conditions.append(parse_wait_entity(part))
        else:
            raise WaitParseError(
                f"组合 wait 子条件必须以 'wait_agents(' 或 'wait_entity(' 开头，实际为: '{part}'"
            )

    return WaitCompound(mode=mode, conditions=conditions)


def parse_wait(
    text: str,
    valid_agents: Optional[List[str]] = None,
) -> Optional[Union[WaitAgents, WaitEntity, WaitCompound]]:
    """
    统一解析入口。

    识别顺序:
        1. 顶层包含 ' & ' 或 ' | ' → parse_wait_compound
        2. 以 "wait_agents(" 开头 → parse_wait_agents
        3. 以 "wait_entity(" 开头 → parse_wait_entity
        4. 其他 → 返回 None（非 wait 指令）

    本函数对解析失败情况会向上抛出异常（不再做 legacy 降级）。
    """
    if not text or not isinstance(text, str):
        return None

    text = text.strip()

    sep_info = _detect_compound_separator(text)
    if sep_info is not None:
        return parse_wait_compound(text, valid_agents)

    if text.startswith("wait_agents("):
        return parse_wait_agents(text, valid_agents)

    if text.startswith("wait_entity("):
        return parse_wait_entity(text)

    return None
