"""
Wait 判断方式配置

支持三种判断模式:
    - rule: 纯规则判断（默认），零幻觉、高性能
    - llm: 纯 LLM 判断，每帧调用 Call 3
    - dual: 同时执行规则和 LLM，以 primary 为准，记录差异

配置优先级: per_type[具体类型] > mode（全局）
"""

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, Literal, Optional

logger = logging.getLogger(__name__)

# 合法的判断模式
VALID_MODES = {"rule", "llm", "dual"}

# 合法的 wait 类型标识
VALID_WAIT_TYPES = {"wait_agents", "wait_entity", "wait_compound", "legacy_wait"}


@dataclass
class DualConfig:
    """dual 模式专用配置"""
    primary: Literal["rule", "llm"] = "rule"
    log_diff: bool = True


@dataclass
class WaitJudgeConfig:
    """
    Wait 指令判断方式配置。

    Attributes:
        mode: 全局判断模式，默认 "rule"
        per_type: 按指令类型独立配置（覆盖全局 mode）
        dual: dual 模式专用配置
        timeout_frames: wait 超时帧数，默认 300（约 60 秒）
    """
    mode: Literal["rule", "llm", "dual"] = "rule"
    per_type: Dict[str, str] = field(default_factory=dict)
    dual: DualConfig = field(default_factory=DualConfig)
    timeout_frames: int = 300

    def get_mode(self, task_type: str) -> str:
        """
        获取指定 wait 类型的判断模式。

        优先级: per_type[task_type] > mode（全局）
        特殊规则: legacy_wait 始终返回 "llm"

        Args:
            task_type: wait 类型标识，如 "wait_agents", "wait_entity", "wait_compound", "legacy_wait"

        Returns:
            判断模式字符串: "rule" | "llm" | "dual"
        """
        # legacy_wait 始终使用 LLM 判断
        if task_type == "legacy_wait":
            return "llm"

        # per_type 优先于全局 mode
        if task_type in self.per_type:
            mode = self.per_type[task_type]
            if mode in VALID_MODES:
                return mode
            else:
                logger.warning(f"[WaitConfig] per_type 中 '{task_type}' 的模式 '{mode}' 无效，回退到全局模式 '{self.mode}'")

        return self.mode

    @classmethod
    def from_dict(cls, config_dict: Optional[Dict[str, Any]] = None) -> "WaitJudgeConfig":
        """
        从字典（通常来自 YAML 配置）创建配置实例。

        Args:
            config_dict: 配置字典，如:
                {
                    "mode": "rule",
                    "timeout_frames": 300,
                    "per_type": {"legacy_wait": "llm"},
                    "dual": {"primary": "rule", "log_diff": true}
                }

        Returns:
            WaitJudgeConfig 实例
        """
        if not config_dict:
            logger.info("[WaitConfig] 未提供 wait_judge 配置，使用默认值 (mode=rule)")
            return cls()

        mode = config_dict.get("mode", "rule")
        if mode not in VALID_MODES:
            logger.warning(f"[WaitConfig] 全局模式 '{mode}' 无效，回退到 'rule'")
            mode = "rule"

        per_type = config_dict.get("per_type", {})
        timeout_frames = config_dict.get("timeout_frames", 300)

        # 解析 dual 子配置
        dual_dict = config_dict.get("dual", {})
        dual_primary = dual_dict.get("primary", "rule")
        if dual_primary not in ("rule", "llm"):
            logger.warning(f"[WaitConfig] dual.primary '{dual_primary}' 无效，回退到 'rule'")
            dual_primary = "rule"
        dual_log_diff = dual_dict.get("log_diff", True)
        dual = DualConfig(primary=dual_primary, log_diff=dual_log_diff)

        config = cls(
            mode=mode,
            per_type=per_type,
            dual=dual,
            timeout_frames=timeout_frames,
        )
        logger.info(f"[WaitConfig] 已加载配置: mode={mode}, timeout_frames={timeout_frames}, per_type={per_type}")
        return config

    def __repr__(self) -> str:
        return (
            f"WaitJudgeConfig(mode='{self.mode}', timeout_frames={self.timeout_frames}, "
            f"per_type={self.per_type}, dual={self.dual})"
        )
