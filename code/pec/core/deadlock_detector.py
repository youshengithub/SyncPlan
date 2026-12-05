"""
Wait 死锁检测器（与 director 与蒸馏 pipeline 共享同一份实现）

提供两个独立判定器：

    1) WaitDeadlockDetector
       计数器式：连续 N 步「全员卡 wait 且无人 done」即视为死锁。

    2) StructuredWaitDeadlockDetector
       图论式：基于 wait_agents 引用关系构建有向依赖图，存在环即死锁。

两者各自独立、互不依赖，由调用方决定何时触发。

用法示例：

    from core.deadlock_detector import (
        WaitDeadlockDetector,
        StructuredWaitDeadlockDetector,
    )

    counter_det = WaitDeadlockDetector(threshold=30)
    structured_det = StructuredWaitDeadlockDetector()

    if counter_det.update(all_in_wait=True, no_progress=True):
        # 触发兜底
        ...

    if structured_det.check({"player1": wa1, "player2": wa2}):
        # 触发兜底
        ...
"""

import logging
from typing import Dict, Iterable, List, Optional, Set

from .wait_parser import WaitAgents, WaitCompound

logger = logging.getLogger(__name__)


# ================================================================
# 计数器式死锁检测器
# ================================================================


class WaitDeadlockDetector:
    """
    计数器式：连续 `threshold` 步「全员都在 wait 且无人 done」 → 死锁。

    调用约定：
        每个游戏步调用一次 update(all_in_wait, no_progress)：
            - all_in_wait: 当前帧所有 chained agent 的当前指令是否都是 wait 类
            - no_progress: 当前帧是否「无任何 wait 满足 / 没有任何 chain 推进」

        只有 (all_in_wait and no_progress) 才计数累加，
        其他情况立即清零计数。

        返回 True 表示「死锁已确认」。

    Attributes:
        threshold: 触发阈值（步数）。需求默认值为 30。
    """

    def __init__(self, threshold: int = 30):
        if threshold <= 0:
            raise ValueError(f"threshold must be > 0, got {threshold}")
        self.threshold = threshold
        self._counter = 0

    @property
    def counter(self) -> int:
        return self._counter

    def reset(self) -> None:
        self._counter = 0

    def update(self, all_in_wait: bool, no_progress: bool) -> bool:
        """
        Args:
            all_in_wait: 是否所有 chained agent 都处于 wait
            no_progress: 是否完全没有进展（无 wait 满足、无 chain 推进）

        Returns:
            是否检测到死锁（counter >= threshold）
        """
        if all_in_wait and no_progress:
            self._counter += 1
            logger.debug(
                "[WaitDeadlock] counter=%d / %d",
                self._counter, self.threshold,
            )
            if self._counter >= self.threshold:
                logger.warning(
                    "[WaitDeadlock] Deadlock detected after %d steps (threshold=%d)",
                    self._counter, self.threshold,
                )
                return True
        else:
            if self._counter > 0:
                logger.debug("[WaitDeadlock] Reset counter (had %d)", self._counter)
            self._counter = 0
        return False


# ================================================================
# 结构化死锁检测器（依赖图环检测）
# ================================================================


class StructuredWaitDeadlockDetector:
    """
    图论式：把「agent X 当前指令是 wait_agents(target=Y, ...)」当作 X→Y 的有向边，
    若图中存在环，则视为结构化死锁。

    支持组合 wait（' & ' / ' | '）：把所有内部 WaitAgents 子条件的 target
    都加入依赖集合。
    """

    def check(self, agent_wait_map: Dict[str, object]) -> bool:
        """
        Args:
            agent_wait_map: {agent_name: WaitAgents | WaitCompound}
                只包含「当前指令是 wait_agents / wait_compound 且至少含一条 wait_agents」
                的 agent；其余 agent 不应出现在 map 中。

        Returns:
            是否检测到环
        """
        graph: Dict[str, Set[str]] = {}
        for agent_name, parsed in agent_wait_map.items():
            deps = self._extract_deps(parsed)
            if deps:
                graph[agent_name] = deps

        if len(graph) < 2:
            return False

        cycle_nodes = self._find_cycle(graph)
        if cycle_nodes:
            logger.warning(
                "[StructuredWaitDeadlock] Cycle detected among agents: %s",
                sorted(cycle_nodes),
            )
            return True
        return False

    @staticmethod
    def _extract_deps(parsed: object) -> Set[str]:
        deps: Set[str] = set()
        if isinstance(parsed, WaitAgents):
            deps.add(parsed.agent_name)
        elif isinstance(parsed, WaitCompound):
            for cond in parsed.conditions:
                if isinstance(cond, WaitAgents):
                    deps.add(cond.agent_name)
        return deps

    @staticmethod
    def _find_cycle(graph: Dict[str, Set[str]]) -> Optional[List[str]]:
        """
        DFS 寻找有向图中的环，返回环上节点列表（任意一个），找不到返回 None。
        """
        WHITE, GRAY, BLACK = 0, 1, 2
        color: Dict[str, int] = {n: WHITE for n in graph}
        # 把叶子节点也纳入 color（用于查询时不 KeyError）
        for nbrs in graph.values():
            for nb in nbrs:
                color.setdefault(nb, WHITE)

        path: List[str] = []
        cycle_holder: List[Optional[List[str]]] = [None]

        def dfs(node: str) -> bool:
            color[node] = GRAY
            path.append(node)
            for nb in graph.get(node, ()):
                if color.get(nb, WHITE) == GRAY:
                    # 找到环
                    if nb in path:
                        idx = path.index(nb)
                        cycle_holder[0] = list(path[idx:])
                    else:
                        cycle_holder[0] = list(path)
                    return True
                if color.get(nb, WHITE) == WHITE and dfs(nb):
                    return True
            path.pop()
            color[node] = BLACK
            return False

        for node in list(graph.keys()):
            if color.get(node, WHITE) == WHITE:
                if dfs(node):
                    return cycle_holder[0]
        return None
