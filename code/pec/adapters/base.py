"""
Environment Adapter Base Class
Defines the interface that each environment must implement.
"""
from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional, Tuple
from fuzzywuzzy import process


class EnvAdapter(ABC):
    """
    Abstract base class for environment adapters.

    Each environment implements a subclass that handles:
    1. Converting raw environment state → LLM-readable text
    2. Parsing LLM output → environment actions
    3. Formatting available actions for prompts
    4. Providing default/fallback actions
    5. CDI (Chain Disruption Index) support: entity tracking for chain validity
    6. Task Completion: classify tasks and check completion by rules
    """

    def __init__(self, config: dict):
        self.config = config
        self.num_agents = config.get("num_agents", 2)
        self.agent_names = config.get("agent_names", [f"Agent {i}" for i in range(self.num_agents)])
        self._prev_entity_states: Dict[str, Any] = {}
        # For frame rendering: snapshots before and after compute_disruption
        self._render_prev_entities: Dict[str, Any] = {}
        self._render_curr_entities: Dict[str, Any] = {}

    # ── Task Completion Interface ──

    def classify_task(self, task: str) -> str:
        """
        Classify a subtask into a standard category for completion checking.

        Categories are environment-specific:
            Overcooked: "move", "interact", "wait"
            HOK:        "move", "attack", "push_tower", "wait"

        The key contract:
            - "wait" → completion can ONLY be judged by LLM
            - all other types → completion judged by RULES first, LLM as fallback

        Override in subclass. Default: "wait" (safest — always uses LLM).

        Args:
            task: The subtask description string.

        Returns:
            Task category string.
        """
        return "wait"

    def check_task_completion(
        self,
        agent_idx: int,
        task: str,
        task_type: str,
        state: Any,
        action: str = "",
    ) -> Tuple[bool, str]:
        """
        Check if a task is completed using environment-specific rules.

        This is ONLY called for non-"wait" tasks (move, interact, attack, etc.).
        For "wait" tasks, the Director uses LLM done tags directly.

        Args:
            agent_idx: Index of the agent (0-based).
            task: The subtask description string.
            task_type: Result of classify_task() (e.g., "move", "interact").
            state: Current environment state (type varies by environment).
            action: The action the agent just took this step.

        Returns:
            (is_done, method): is_done=True if task completed, method describes how.
        """
        return False, "no_rule"

    # ── CDI (Chain Disruption Index) Interface ──

    def get_entity_states(self, state: Any) -> Dict[str, Any]:
        """
        Return a snapshot of all tracked entity states.
        Key = entity name (e.g., "Pot", "Onion Dispenser 1"), Value = hashable state.
        Override in subclass. Default: empty (CDI disabled).
        """
        return {}

    def extract_task_entity(self, task_text: str) -> Optional[str]:
        """
        Extract the associated entity name from a subtask description.
        e.g., "put onion into Pot" → "Pot"
        Override in subclass. Default: None (CDI disabled).
        """
        return None

    def extract_action_entity(self, action_text: str) -> Optional[str]:
        """
        Extract the entity associated with an agent's action.
        e.g., "put onion into Pot" → "Pot"
              "pick up onion from Onion Dispenser 1" → "Onion Dispenser 1"
        Override in subclass. By default, reuses extract_task_entity.
        """
        return self.extract_task_entity(action_text)

    def compute_disruption(self, state: Any, last_actions: List[str] = None) -> Dict[str, bool]:
        """
        Compare current entity states with previous snapshot.
        Returns dict of {entity_name: True if changed UNEXPECTEDLY}.
        
        Entities that were touched by last_actions are EXCLUDED —
        their changes are expected consequences of agent actions, not external disruptions.
        """
        curr = self.get_entity_states(state)

        # Save snapshots for frame rendering (before updating _prev)
        self._render_prev_entities = dict(self._prev_entity_states)
        self._render_curr_entities = dict(curr)

        # Collect entities that agents just interacted with (expected changes)
        expected_entities = set()
        if last_actions:
            for action in last_actions:
                entity = self.extract_action_entity(action)
                if entity:
                    expected_entities.add(entity)

        changed = {}
        for entity, curr_val in curr.items():
            prev_val = self._prev_entity_states.get(entity)
            if entity in expected_entities:
                changed[entity] = False  # Expected change, skip
            else:
                changed[entity] = (prev_val is not None and prev_val != curr_val)
        self._prev_entity_states = curr
        return changed

    @abstractmethod
    def state_to_text(self, state: Any, available_actions: List[List[str]], env_string: str) -> str:
        """
        Convert environment state to LLM-readable text description.

        Args:
            state: Raw environment state (type varies by environment).
            available_actions: Per-agent available action lists.
            env_string: Text rendering from environment's render().

        Returns:
            Formatted state description string.
        """
        pass

    @abstractmethod
    def parse_actions(self, parsed_response: Dict[str, Any], available_actions: List[List[str]]) -> List[str]:
        """
        Extract per-agent actions from parsed LLM response.

        Args:
            parsed_response: Dict from IPCResponseParser.parse().
            available_actions: Per-agent available action lists.

        Returns:
            List of action strings, one per agent.
        """
        pass

    def format_available_actions(self, available_actions: List[List[str]]) -> str:
        """
        Format available actions for inclusion in prompts.

        Default implementation; subclasses can override.
        """
        lines = []
        for i in range(self.num_agents):
            name = self.agent_names[i] if i < len(self.agent_names) else f"Agent {i}"
            if i < len(available_actions):
                actions_str = ", ".join(available_actions[i])
                lines.append(f"{name}: [{actions_str}]")
        return "\n".join(lines)

    def get_default_actions(self, available_actions: List[List[str]]) -> List[str]:
        """
        Return safe default actions (stay/noop) for all agents.

        Default: pick the first available action for each agent.
        """
        defaults = []
        for i in range(self.num_agents):
            if i < len(available_actions) and available_actions[i]:
                defaults.append(available_actions[i][0])  # First is usually "stay"
            else:
                defaults.append("stay")
        return defaults

    @staticmethod
    def fuzzy_match_action(raw_action: str, candidates: List[str]) -> str:
        """
        Match a raw action string to the closest candidate using fuzzy matching.

        Args:
            raw_action: Raw action text from LLM.
            candidates: List of valid action strings.

        Returns:
            Best matching action from candidates.
        """
        if not raw_action or not candidates:
            return candidates[0] if candidates else "stay"

        raw_lower = raw_action.strip().lower()

        # 1. Exact substring match
        for candidate in candidates:
            if raw_lower in candidate.lower():
                return candidate

        # 2. Reverse substring match
        for candidate in candidates:
            if candidate.lower() in raw_lower:
                return candidate

        # 3. Fuzzy match
        best, score = process.extractOne(raw_lower, candidates)
        return best
