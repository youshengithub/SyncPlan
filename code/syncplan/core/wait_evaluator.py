"""
Wait 条件评估器（Overcooked 5 类指令版）

评估函数:
    - evaluate_wait_agents: 按 (agent_name, event_type, instruction_text, instruction_index)
      四元组从 agent.task_events 中精确匹配
    - evaluate_wait_entity: 通过 adapter.resolve_entity / query_entity_attribute 查询实体属性
    - evaluate_wait_compound: 逻辑组合（AND / OR）
    - evaluate_wait: 统一入口
"""

import logging
from typing import Any, List, Optional, Union

from .wait_parser import WaitAgents, WaitCompound, WaitEntity

logger = logging.getLogger(__name__)

# ================================================================
# 比较运算
# ================================================================

OPERATOR_MAP = {
    "eq": lambda a, b: a == b,
    "ne": lambda a, b: a != b,
    "lt": lambda a, b: a < b,
    "lte": lambda a, b: a <= b,
    "le": lambda a, b: a <= b,
    "gt": lambda a, b: a > b,
    "gte": lambda a, b: a >= b,
    "ge": lambda a, b: a >= b,
}


def _compare(current_value: Any, operator: str, target_value: Any) -> bool:
    """执行比较运算，类型不齐时尽量做对齐转换。"""
    op_func = OPERATOR_MAP.get(operator)
    if op_func is None:
        logger.warning(f"[WaitEval] 未知运算符: {operator}")
        return False

    try:
        if isinstance(target_value, bool):
            current_value = bool(current_value)
        elif isinstance(target_value, float) and isinstance(current_value, (int, float)):
            current_value = float(current_value)
        return op_func(current_value, target_value)
    except (TypeError, ValueError) as e:
        logger.warning(
            f"[WaitEval] 比较失败: {current_value} {operator} {target_value} → {e}"
        )
        return False


# ================================================================
# 评估函数
# ================================================================


def evaluate_wait_agents(
    parsed: WaitAgents,
    all_agents: List[Any],
) -> bool:
    """
    评估 wait_agents 条件：在目标 agent 的 task_events 中按
    (event_type, instruction_text, instruction_index) 三元组严格精确匹配。
    """
    target_agent = None
    for agent in all_agents:
        if agent.name == parsed.agent_name:
            target_agent = agent
            break

    if target_agent is None:
        logger.warning(
            f"[WaitEval] wait_agents 目标 agent '{parsed.agent_name}' 未找到"
        )
        return False

    event = target_agent.get_task_event(
        event_type=parsed.event_type,
        instruction_text=parsed.instruction_text,
        instruction_index=parsed.instruction_index,
    )

    if event is not None:
        logger.debug(
            f"[WaitEval] wait_agents 命中: {parsed.agent_name} "
            f"{parsed.event_type} '{parsed.instruction_text}'@{parsed.instruction_index} "
            f"at step {event.get('step')}"
        )
        return True

    return False


def evaluate_wait_entity(
    parsed: WaitEntity,
    ctx: Any,
    adapter: Any,
) -> bool:
    """
    评估 wait_entity 条件：调用 adapter.resolve_entity / query_entity_attribute。

    Args:
        parsed: WaitEntity
        ctx: 环境状态对象（state dict 或封装上下文，由 adapter 决定）
        adapter: 提供 resolve_entity / query_entity_attribute 的适配器
    """
    if ctx is None:
        logger.warning("[WaitEval] state/ctx 为 None，无法评估 wait_entity")
        return False
    if adapter is None:
        logger.warning("[WaitEval] adapter 为 None，无法评估 wait_entity")
        return False

    try:
        kind, info = adapter.resolve_entity(parsed.entity_name, ctx)
        if kind is None:
            logger.debug(
                f"[WaitEval] wait_entity 实体未解析: '{parsed.entity_name}'"
            )
            return False

        current_value = adapter.query_entity_attribute(
            kind, info, parsed.attribute, ctx
        )
        if current_value is None:
            logger.debug(
                f"[WaitEval] wait_entity 属性返回 None: "
                f"{parsed.entity_name}.{parsed.attribute}"
            )
            return False

        result = _compare(current_value, parsed.operator, parsed.target_value)
        logger.debug(
            f"[WaitEval] wait_entity: {parsed.entity_name}.{parsed.attribute}"
            f" = {current_value} {parsed.operator} {parsed.target_value} → {result}"
        )
        return result

    except Exception as e:
        logger.warning(f"[WaitEval] wait_entity 评估异常: {parsed} → {e}")
        return False


def evaluate_wait_compound(
    parsed: WaitCompound,
    all_agents: List[Any],
    ctx: Any,
    adapter: Any,
) -> bool:
    """评估组合 wait 条件（AND / OR）。"""
    results = []
    for condition in parsed.conditions:
        if isinstance(condition, WaitAgents):
            results.append(evaluate_wait_agents(condition, all_agents))
        elif isinstance(condition, WaitEntity):
            results.append(evaluate_wait_entity(condition, ctx, adapter))
        else:
            logger.warning(f"[WaitEval] 未知条件类型: {type(condition)}")
            results.append(False)

    final = all(results) if parsed.mode == "and" else any(results)
    logger.debug(
        f"[WaitEval] wait_compound ({parsed.mode}): results={results} → {final}"
    )
    return final


def evaluate_wait(
    parsed: Union[WaitAgents, WaitEntity, WaitCompound],
    all_agents: List[Any],
    ctx: Any = None,
    adapter: Any = None,
) -> bool:
    """统一评估入口。"""
    if isinstance(parsed, WaitAgents):
        return evaluate_wait_agents(parsed, all_agents)
    if isinstance(parsed, WaitEntity):
        return evaluate_wait_entity(parsed, ctx, adapter)
    if isinstance(parsed, WaitCompound):
        return evaluate_wait_compound(parsed, all_agents, ctx, adapter)
    logger.warning(f"[WaitEval] 未知的 Wait 类型: {type(parsed)}")
    return False
