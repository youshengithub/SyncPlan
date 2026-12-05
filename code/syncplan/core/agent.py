"""
SyncPlan Agent — Per-Agent State & Subtask Chain Management

Each agent maintains its own:
    - subtask_chain: ordered list of high-level sub-goals
    - current_task: the active subtask (chain[0])
    - execution_log: full history of what this agent did
    - chain lifecycle: create / pop / break / complete events
"""
import json
import logging
import time
from typing import List, Dict, Any, Optional

logger = logging.getLogger(__name__)


class SyncPlanAgent:
    """
    Represents a single agent within the SyncPlan Director framework.

    Each agent owns its subtask chain and execution history independently.
    The Director coordinates multiple SyncPlanAgent instances.

    Attributes:
        agent_idx: 0-based agent index.
        name: Human-readable name (e.g. "Player 1").
        subtask_chain: Ordered list of high-level sub-goals.
        current_task: Description of the current subtask (= chain[0]).
        chain_id: ID of the active chain (e.g. "C001").
        execution_log: Per-step execution records for this agent.
        chain_history: All chain lifecycle events for this agent.
    """

    def __init__(self, agent_idx: int, name: str):
        self.agent_idx = agent_idx
        self.name = name

        # ── Subtask Chain State ──
        self.subtask_chain: List[str] = []
        self.entity_chain: List[str] = []  # CDI: entity associated with each subtask
        self.current_task: str = ""
        self.chain_id: str = ""
        self._chain_id_counter = 0

        # ── Execution Log ──
        # Each entry: {step, action, subtask, chain_id, task_done, fv, correction_type, flags}
        self.execution_log: List[Dict[str, Any]] = []

        # ── Chain Lifecycle History ──
        # Each entry: {event, step, chain_id, ...details}
        self.chain_history: List[Dict[str, Any]] = []

        # ── Statistics ──
        self.total_subtasks_completed = 0
        self.total_chains_created = 0
        self.total_chains_broken = 0

        # ── CDI (Chain Disruption Index) ──
        self.cdi: float = 0.0  # Accumulated disruption score

        # ── Task Events（供 wait_agents 查询）──
        # 每条记录: {event_type, instruction_text, instruction_index, step, timestamp}
        self.task_events: List[Dict[str, Any]] = []
        self._max_task_events = 100  # 超过此数量自动清理最早的事件

    # ================================================================
    # Public API
    # ================================================================

    def reset(self):
        """Reset all state for a new episode."""
        self.subtask_chain = []
        self.entity_chain = []
        self.current_task = ""
        self.chain_id = ""
        self._chain_id_counter = 0
        self.execution_log = []
        self.chain_history = []
        self.total_subtasks_completed = 0
        self.total_chains_created = 0
        self.total_chains_broken = 0
        self.cdi = 0.0
        self.task_events = []

    @property
    def has_chain(self) -> bool:
        """Whether this agent has an active subtask chain."""
        return len(self.subtask_chain) > 0

    @property
    def current_subtask(self) -> Optional[str]:
        """The current (first) subtask in the chain, or None."""
        return self.subtask_chain[0] if self.subtask_chain else None

    @property
    def remaining_subtasks(self) -> int:
        """Number of subtasks remaining in the chain."""
        return len(self.subtask_chain)

    @property
    def chain_snapshot(self) -> Dict[str, Any]:
        """Get a snapshot of the current chain state (for logging)."""
        return {
            "chain_id": self.chain_id,
            "current_subtask": self.current_subtask,
            "subtask_chain": list(self.subtask_chain),
            "entity_chain": list(self.entity_chain),
            "remaining": self.remaining_subtasks,
        }

    # ================================================================
    # Chain Management
    # ================================================================

    def create_chain(self, step: int, subtasks: List[str], source: str = "infer", entities: List[str] = None) -> str:
        """
        Create a new subtask chain for this agent.

        Args:
            step: Current game step.
            subtasks: List of high-level sub-goals.
            source: "infer" (Module 1) or "correct" (Module 3).
            entities: Optional list of entity names associated with each subtask (for CDI).

        Returns:
            The new chain_id.
        """
        self._chain_id_counter += 1
        old_chain_id = self.chain_id
        new_chain_id = f"A{self.agent_idx}C{self._chain_id_counter:03d}"

        self.subtask_chain = list(subtasks)
        self.entity_chain = list(entities) if entities else []
        self.chain_id = new_chain_id
        self.current_task = subtasks[0] if subtasks else ""
        self.total_chains_created += 1

        event = {
            "event": "create",
            "agent": self.agent_idx,
            "agent_name": self.name,
            "step": step,
            "chain_id": new_chain_id,
            "source": source,
            "subtasks": list(subtasks),
            "predecessor": old_chain_id or None,
        }
        self.chain_history.append(event)
        logger.info(
            f"[{self.name}] Chain {new_chain_id} created (source={source}, "
            f"{len(subtasks)} subtasks): {subtasks}"
        )
        return new_chain_id

    def complete_subtask(self, step: int) -> Optional[str]:
        """
        Mark the current subtask as complete and pop it from the chain.

        Args:
            step: Current game step.

        Returns:
            The completed subtask string, or None if chain was empty.
        """
        print(f"[DEBUG] complete_subtask called for {self.name}, chain before pop: {self.subtask_chain}")
        if not self.subtask_chain:
            print(f"[DEBUG] {self.name} has empty chain, returning None")
            return None

        completed = self.subtask_chain.pop(0)
        print(f"[DEBUG] {self.name} popped '{completed}', chain after pop: {self.subtask_chain}")
        if self.entity_chain:
            self.entity_chain.pop(0)
        self.total_subtasks_completed += 1

        event = {
            "event": "subtask_done",
            "agent": self.agent_idx,
            "agent_name": self.name,
            "step": step,
            "chain_id": self.chain_id,
            "subtask": completed,
            "remaining": len(self.subtask_chain),
        }
        self.chain_history.append(event)

        # Update current task
        if self.subtask_chain:
            self.current_task = self.subtask_chain[0]
            print(f"[DEBUG] {self.name} next task: '{self.current_task}' ({len(self.subtask_chain)} remaining)")
            logger.info(
                f"[{self.name}] Subtask done: '{completed}' → next: '{self.current_task}' "
                f"({len(self.subtask_chain)} remaining)"
            )
        else:
            self.current_task = "all subtasks completed"
            print(f"[DEBUG] {self.name} chain COMPLETE! Setting current_task to 'all subtasks completed'")
            chain_done_event = {
                "event": "chain_complete",
                "agent": self.agent_idx,
                "agent_name": self.name,
                "step": step,
                "chain_id": self.chain_id,
            }
            self.chain_history.append(chain_done_event)
            logger.info(f"[{self.name}] Chain {self.chain_id} COMPLETED!")

        return completed

    def break_chain(self, step: int, reason: str = "infeasible"):
        """
        Break the current chain (triggered by FV=0 or loop detection).

        Args:
            step: Current game step.
            reason: Why the chain broke.
        """
        if not self.chain_id:
            return

        self.total_chains_broken += 1
        event = {
            "event": "break",
            "agent": self.agent_idx,
            "agent_name": self.name,
            "step": step,
            "chain_id": self.chain_id,
            "reason": reason,
            "remaining_subtasks": list(self.subtask_chain),
        }
        self.chain_history.append(event)
        logger.info(
            f"[{self.name}] Chain {self.chain_id} BROKEN at step {step}: {reason}"
        )

    def update_task_from_llm(self, task_str: str):
        """Update current_task label from LLM output (without chain change)."""
        if task_str:
            self.current_task = task_str

    # ================================================================
    # Execution Logging
    # ================================================================

    def record_step(self, step: int, action: str, fv: int,
                    task_done: bool = False, correction_type: str = "normal",
                    flags: List[str] = None):
        """
        Record this agent's execution for one step.

        Args:
            step: Game step number.
            action: The action taken.
            fv: Feasibility value (1 or 0) for this agent.
            task_done: Whether the current subtask was marked done.
            correction_type: "normal", "replan", or "terminate".
            flags: Any flags/warnings for this step.
        """
        record = {
            "step": step,
            "action": action,
            "subtask": self.current_subtask or self.current_task,
            "chain_id": self.chain_id,
            "fv": fv,
            "task_done": task_done,
            "correction_type": correction_type,
            "flags": flags or [],
        }
        self.execution_log.append(record)

    # ================================================================
    # Prompt Formatting
    # ================================================================

    def format_chain_status(self) -> str:
        """Format this agent's subtask chain for inclusion in prompts."""
        lines = [f"**{self.name}**:"]
        if self.subtask_chain:
            lines.append(f"  - Current subtask: {self.subtask_chain[0]}")
            remaining = len(self.subtask_chain) - 1
            if remaining > 0:
                lines.append(f"  - ({remaining} more subtasks remaining in chain)")
        else:
            lines.append(f"  - no subtask chain (needs re-planning)")
        return "\n".join(lines)

    # ================================================================
    # Serialization
    # ================================================================

    def get_summary(self) -> Dict[str, Any]:
        """Get a summary of this agent's performance."""
        return {
            "agent_idx": self.agent_idx,
            "name": self.name,
            "total_chains_created": self.total_chains_created,
            "total_chains_broken": self.total_chains_broken,
            "total_subtasks_completed": self.total_subtasks_completed,
            "chain_survival_rate": (
                (self.total_chains_created - self.total_chains_broken) /
                self.total_chains_created
                if self.total_chains_created > 0 else 0
            ),
            "total_steps": len(self.execution_log),
            "final_chain": self.chain_snapshot,
        }

    def get_chain_history_jsonl(self) -> List[str]:
        """Get chain history as list of JSON strings (for file output)."""
        return [json.dumps(e, ensure_ascii=False) for e in self.chain_history]

    def get_execution_log_jsonl(self) -> List[str]:
        """Get execution log as list of JSON strings (for file output)."""
        return [json.dumps(e, ensure_ascii=False) for e in self.execution_log]

    # ================================================================
    # Task Event Recording（供 wait_agents 规则判断查询）
    # ================================================================

    def record_event(
        self,
        event_type: str,
        instruction_text: str,
        instruction_index: int = 0,
        step: int = 0,
    ):
        """
        记录任务事件（指令 start / done）。

        Args:
            event_type: 事件类型，"start" 或 "done"
            instruction_text: 指令原文（如 "move_to(1,1)" / "interact(pot(3,1))"）
            instruction_index: 该指令在所属 chain 中的 1-based 序号
            step: 当前游戏步
        """
        event = {
            "event_type": event_type,
            "instruction_text": instruction_text,
            "instruction_index": instruction_index,
            "step": step,
            "timestamp": time.time(),
        }
        self.task_events.append(event)
        logger.debug(
            f"[{self.name}] Event recorded: {event_type} '{instruction_text}'@{instruction_index} at step {step}"
        )

        # 自动清理：超过上限时移除最早的事件
        if len(self.task_events) > self._max_task_events:
            removed = len(self.task_events) - self._max_task_events
            self.task_events = self.task_events[removed:]
            logger.debug(f"[{self.name}] Cleaned {removed} old task events")

    def get_task_event(
        self,
        event_type: str,
        instruction_text: str,
        instruction_index: int,
    ) -> Optional[Dict[str, Any]]:
        """
        查询是否存在 (event_type, instruction_text, instruction_index) 三元组完全匹配的事件。

        严格精确匹配（==），不再做任何模糊匹配。

        Returns:
            匹配的事件记录，或 None
        """
        for event in reversed(self.task_events):
            if (
                event["event_type"] == event_type
                and event["instruction_text"] == instruction_text
                and event["instruction_index"] == instruction_index
            ):
                return event
        return None

    def get_all_events(self) -> List[Dict[str, Any]]:
        """获取该 agent 的所有任务事件（供跨 agent 查询）。"""
        return list(self.task_events)

    def __repr__(self):
        chain_str = f"chain={self.chain_id}[{self.remaining_subtasks}]" if self.has_chain else "no-chain"
        return f"SyncPlanAgent({self.name}, {chain_str}, task='{self.current_task}')"
