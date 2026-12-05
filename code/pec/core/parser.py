"""
IPC Response Parser
Extracts structured fields from LLM output using XML-like tags or JSON.
"""
import re
import json
from typing import Dict, Any, List, Optional


class IPCResponseParser:
    """
    Parses LLM responses that use XML-like tags or JSON for structured output.

    Supports two output modes:
    1. Tags mode (default):
        <player1_task> fetch onion </player1_task>
        <player2_action> move to (1, 1) </player2_action>
    
    2. JSON mode:
        {
          "Player1": [{"command": "move to (1, 1)"}],
          "Player2": [{"command": "pick up plate"}]
        }
    """

    def __init__(
        self,
        output_fields: List[str] = None,
        output_mode: str = "tags",
        agent_names: List[str] = None,
    ):
        """
        Args:
            output_fields: List of field names to extract (e.g., ["player1_action", "feasibility"]).
                           If None, extracts all tags found.
            output_mode: "tags" (XML-like tags) or "json" (JSON object).
            agent_names: Custom agent names (e.g., ["吕布", "李白", ...]).
                        Used in JSON mode to map agent names to actions.
        """
        self.output_fields = output_fields or []
        self.output_mode = output_mode
        self.agent_names = agent_names or []
        
        # General regex: match <tag> content </tag>
        self._tag_pattern = re.compile(
            r"<(\w+)>\s*(.*?)\s*</\1>", re.DOTALL | re.IGNORECASE
        )

    def parse(self, response: str) -> Dict[str, Any]:
        """
        Parse LLM response into a structured dict.

        Args:
            response: Raw LLM response string.

        Returns:
            Dict mapping field names to extracted values.
            
            Tags mode:
            {
                "player1_action": "move to (1, 1)",
                "player2_action": "pick up plate",
                "feasibility": [1, 1],
                ...
            }
            
            JSON mode:
            {
                "player1_action": "move to (1, 1)",  # Extracted from JSON and normalized
                "player2_action": "pick up plate",
                "json_raw": {...}  # Original JSON for reference
            }
        """
        if not response or not isinstance(response, str):
            return {}

        if self.output_mode == "json":
            return self._parse_json_mode(response)
        else:
            return self._parse_tags_mode(response)

    def _parse_tags_mode(self, response: str) -> Dict[str, Any]:
        """Parse XML-like tags mode (original behavior)."""
        result = {}
        for match in self._tag_pattern.finditer(response):
            tag = match.group(1).lower()
            value = match.group(2).strip()
            result[tag] = self._parse_value(tag, value)
        return result

    def _parse_json_mode(self, response: str) -> Dict[str, Any]:
        """
        Parse JSON mode output.
        
        Expected JSON format:
        {
          "AgentName1": [{"command": "action1"}],
          "AgentName2": [{"command": "action2"}],
          ...
        }
        
        Converts to normalized dict:
        {
          "player1_action": "action1",
          "player2_action": "action2",
          "json_raw": {...}
        }
        """
        # Extract JSON from response (handle markdown code blocks)
        json_str = self._extract_json_str(response)
        if not json_str:
            return {}

        try:
            json_obj = json.loads(json_str)
        except json.JSONDecodeError:
            return {}

        if not isinstance(json_obj, dict):
            return {}

        result = {"json_raw": json_obj}

        # Map agent names to player{i}_action format
        for i, agent_name in enumerate(self.agent_names):
            if agent_name in json_obj:
                task_list = json_obj[agent_name]
                if isinstance(task_list, list) and len(task_list) > 0:
                    # Extract first task's command
                    task = task_list[0]
                    if isinstance(task, dict) and "command" in task:
                        action = task["command"]
                    elif isinstance(task, str):
                        action = task
                    else:
                        action = str(task)
                    
                    result[f"player{i + 1}_action"] = action.strip()
        
        return result

    def _extract_json_str(self, response: str) -> Optional[str]:
        """
        Extract JSON string from LLM response.
        Handles markdown code blocks: ```json ... ```
        """
        # Try to find JSON in markdown code block
        json_match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', response, re.DOTALL)
        if json_match:
            return json_match.group(1)
        
        # Try to find raw JSON object
        json_match = re.search(r'\{.*\}', response, re.DOTALL)
        if json_match:
            return json_match.group(0)
        
        return None

    def _parse_value(self, tag: str, value: str) -> Any:
        """Type-aware parsing for known fields."""
        if tag == "feasibility":
            return self._parse_feasibility(value)
        elif tag == "viable":
            return self._parse_bool(value)
        elif tag == "constraints":
            return value  # Keep as descriptive text
        elif "chain" in tag:
            return self._parse_chain(value)  # Parse subtask chain as list
        elif "entities" in tag:
            return self._parse_chain(value)  # Same format as chain: JSON array of strings
        elif "done" in tag:
            return self._parse_done(value)  # Parse subtask completion flag
        elif "action" in tag:
            return value  # Keep as action string
        elif "task" in tag:
            return value  # Keep as task description
        elif tag == "reasoning":
            return value
        else:
            return value

    @staticmethod
    def _parse_done(value: str) -> Any:
        """Parse a subtask-done field. Could be a single bool or part of a vector."""
        v = value.strip().lower()
        if v in ("1", "true", "yes", "done"):
            return True
        elif v in ("0", "false", "no", "not done", "not_done"):
            return False
        # Try parsing as int
        try:
            return int(v) == 1
        except ValueError:
            return False

    @staticmethod
    def _parse_chain(value: str) -> list:
        """
        Parse an action chain from various formats:
        - JSON array: ["move to (1,1)", "pick up onion", ...]
        - Numbered list: 1. move to (1,1)  2. pick up onion
        - Bullet list: - move to (1,1)  - pick up onion
        """
        # Try JSON array first
        try:
            parsed = json.loads(value)
            if isinstance(parsed, list):
                return [str(x).strip() for x in parsed if str(x).strip()]
        except (json.JSONDecodeError, ValueError):
            pass

        # Try to find a JSON array embedded in text
        array_match = re.search(r'\[([^\]]+)\]', value)
        if array_match:
            try:
                parsed = json.loads('[' + array_match.group(1) + ']')
                if isinstance(parsed, list):
                    return [str(x).strip() for x in parsed if str(x).strip()]
            except (json.JSONDecodeError, ValueError):
                pass

        # Try numbered list: 1. action  or  1) action
        numbered = re.findall(r'(?:^|\n)\s*\d+[\.\)]\s*(.+)', value)
        if numbered:
            return [a.strip().rstrip('.') for a in numbered if a.strip()]

        # Try bullet list: - action  or  * action
        bullets = re.findall(r'(?:^|\n)\s*[\-\*]\s*(.+)', value)
        if bullets:
            return [a.strip().rstrip('.') for a in bullets if a.strip()]

        # Try comma-separated (but protect parenthesized content like wait_agents(...))
        if ',' in value:
            parts = IPCResponseParser._smart_split_chain(value)
            if parts and len(parts) > 1:
                return [p for p in parts if p and len(p) > 2]

        # Fallback: treat whole value as single action
        if value.strip():
            return [value.strip()]
        return []

    @staticmethod
    def _smart_split_chain(value: str) -> List[str]:
        """
        智能分割任务链文本，保护括号内的逗号不被拆分。

        例如:
            'wait_agents(韩信, start, 主动攻击{吕布}), 推塔'
            → ['wait_agents(韩信, start, 主动攻击{吕布})', '推塔']
        """
        parts = []
        depth = 0  # 括号深度
        current_start = 0

        for i, ch in enumerate(value):
            if ch in ('(', '['):
                depth += 1
            elif ch in (')', ']'):
                depth -= 1
            elif ch == ',' and depth == 0:
                part = value[current_start:i].strip().strip('"').strip("'")
                if part:
                    parts.append(part)
                current_start = i + 1

        # 最后一部分
        remaining = value[current_start:].strip().strip('"').strip("'")
        if remaining:
            parts.append(remaining)

        return parts

    @staticmethod
    def _parse_feasibility(value: str) -> List[int]:
        """
        Parse feasibility vector from various formats:
        - "[1, 0, 1]"
        - "P1: 1, P2: 0"
        - "1 1 0"
        - "true false true"
        """
        # Try JSON array first
        try:
            parsed = json.loads(value)
            if isinstance(parsed, list):
                return [int(x) for x in parsed]
        except (json.JSONDecodeError, ValueError):
            pass

        # Try extracting digits
        digits = re.findall(r'\b([01])\b', value)
        if digits:
            return [int(d) for d in digits]

        # Try true/false
        bools = re.findall(r'\b(true|false)\b', value, re.IGNORECASE)
        if bools:
            return [1 if b.lower() == "true" else 0 for b in bools]

        # Fallback: all feasible
        return []

    @staticmethod
    def _parse_bool(value: str) -> bool:
        """Parse boolean from various formats."""
        return value.lower().strip() in ("true", "yes", "1", "viable")

    def extract_action(self, response: str, agent_idx: int) -> Optional[str]:
        """
        Convenience method: extract a specific agent's action.

        Args:
            response: Raw LLM response.
            agent_idx: 0-based agent index.

        Returns:
            Action string or None.
        """
        parsed = self.parse(response)
        key = f"player{agent_idx + 1}_action"
        return parsed.get(key)

    # ================================================================
    # Overcooked SFT Distillation: dual-chain JSON parsing
    # ================================================================

    @classmethod
    def parse_dual_chain(cls, text: str) -> "tuple[List[str], List[str]]":
        """
        解析 Gemini 一次输出的双 player chain JSON 对象：

            {"player1_chain": ["move_to(1,1)", ...], "player2_chain": [...]}

        - 复用现有 ``json ... `` 容错框架剥离 markdown 包装
        - 顶层必须是 JSON 对象（非数组），否则抛 ValueError
        - 必须存在 player1_chain / player2_chain 两个键，且各自为字符串列表

        Returns:
            (player1_chain, player2_chain): 两个 List[str]

        Raises:
            ValueError: 解析失败 / 顶层非对象 / 缺键 / 元素类型非法
        """
        if not text or not isinstance(text, str):
            raise ValueError("parse_dual_chain: empty or non-string input")

        json_str = cls._extract_dual_chain_json_str(text)
        if json_str is None:
            raise ValueError("parse_dual_chain: no JSON object found in response")

        try:
            obj = json.loads(json_str)
        except json.JSONDecodeError as e:
            raise ValueError(f"parse_dual_chain: invalid JSON: {e}") from e

        if not isinstance(obj, dict):
            raise ValueError(
                f"parse_dual_chain: top-level must be JSON object (not array), got {type(obj).__name__}"
            )

        if "player1_chain" not in obj or "player2_chain" not in obj:
            raise ValueError(
                "parse_dual_chain: missing 'player1_chain' or 'player2_chain' key"
            )

        c1 = obj["player1_chain"]
        c2 = obj["player2_chain"]
        if not isinstance(c1, list) or not isinstance(c2, list):
            raise ValueError("parse_dual_chain: chains must be JSON arrays")

        for v in c1 + c2:
            if not isinstance(v, str):
                raise ValueError(
                    f"parse_dual_chain: chain element must be string, got {type(v).__name__}"
                )

        return c1, c2

    @staticmethod
    def _extract_dual_chain_json_str(text: str) -> Optional[str]:
        """
        从 LLM 响应中抽取顶层 JSON 对象字符串：

            1. 匹配 ```json ... ``` 代码块（仅当代码块内容是 JSON 对象时接受）
            2. 否则直接 strip 后看非空白的首字符是否为 '{'，是则取从首个 '{' 到末尾 '}' 的子串

        若顶层是数组（首字符为 '['），返回 None（由调用方报错）。
        """
        # 1) markdown 代码块
        m = re.search(r'```(?:json)?\s*([\s\S]*?)```', text)
        if m:
            inner = m.group(1).strip()
            if inner.startswith("{") and inner.endswith("}"):
                return inner
            # 代码块内不是对象 → 落到下面继续看裸文本
        # 2) 裸文本：首字符必须是 '{'
        stripped = text.strip()
        if not stripped.startswith("{"):
            return None
        first = stripped.find("{")
        last = stripped.rfind("}")
        if first != -1 and last != -1 and last > first:
            return stripped[first:last + 1]
        return None
