"""
LLM 客户端：调用 Gemini 官方 OpenAI 兼容 endpoint（D36 / D39 / D40）。

- 仅读取 SyncPlan/configs/overcooked.yaml 的 3 个字段：model_name / api_key / api_base_url
- 与 core/director.py::_create_client 构造方式一致：
    OpenAI(api_key=cfg["api_key"], base_url=cfg["api_base_url"])
- 不引用 llm_planner 任何代码
- 采样参数：temperature=0.9, max_tokens=2048
- 失败重试 3 次（needs 8.6）
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional

import yaml
from openai import OpenAI

logger = logging.getLogger(__name__)


# ================================================================
# 配置加载
# ================================================================


@dataclass
class LLMConfig:
    model_name: str
    api_key: str
    api_base_url: str

    @staticmethod
    def from_yaml(path: str) -> "LLMConfig":
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        for k in ("model_name", "api_key", "api_base_url"):
            if k not in data:
                raise KeyError(f"LLM config '{path}' missing required key: {k}")
        return LLMConfig(
            model_name=data["model_name"],
            api_key=data["api_key"],
            api_base_url=data["api_base_url"],
        )


def default_config_path() -> str:
    """SyncPlan/configs/overcooked.yaml 的默认绝对路径（相对本文件 core/ 向上 1 级）。"""
    here = os.path.dirname(os.path.abspath(__file__))
    # this file is at SyncPlan/core/llm_client.py
    # SyncPlan root = ../  -> configs/overcooked.yaml
    syncplan_root = os.path.abspath(os.path.join(here, ".."))
    return os.path.join(syncplan_root, "configs", "overcooked.yaml")


# ================================================================
# 客户端
# ================================================================


class GeminiOpenAIClient:
    """
    线程安全包装：内部持有 OpenAI 客户端。每次 chat 调用都是独立的 HTTP 请求，
    无共享可变状态，可以直接被 ThreadPoolExecutor 并发调用。
    """

    DEFAULT_TEMPERATURE = 0.9
    DEFAULT_MAX_TOKENS = 8192
    DEFAULT_MAX_RETRIES = 3
    DEFAULT_RETRY_BACKOFF = 2.0  # seconds

    def __init__(
        self,
        config: Optional[LLMConfig] = None,
        config_path: Optional[str] = None,
        temperature: float = DEFAULT_TEMPERATURE,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        max_retries: int = DEFAULT_MAX_RETRIES,
    ):
        if config is None:
            config = LLMConfig.from_yaml(config_path or default_config_path())
        self.config = config
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.max_retries = max_retries
        self._client = OpenAI(
            api_key=config.api_key,
            base_url=config.api_base_url,
        )

    @property
    def model_name(self) -> str:
        return self.config.model_name

    def chat(self, system_prompt: str, user_input: str) -> str:
        """
        发起 chat completion，返回 raw response 字符串。
        失败时最多重试 self.max_retries 次；全部失败则抛出最后一次的异常。
        """
        last_err: Optional[Exception] = None
        # 关闭 gemini-3 / 2.5-flash 系列的隐式 thinking token：
        # OpenAI 兼容端点接受 extra_body={"reasoning_effort": "none"}，
        # 否则 thinking token 会吃掉 max_tokens 预算导致回复被截断。
        # 注意：gemini-2.5-pro 强制 thinking 模式，传 reasoning_effort=none
        # 会被服务端拒绝（"Budget 0 is invalid"），故 pro 系列不传该字段，
        # 让模型用默认 thinking budget。
        # 注意：本地 vLLM（localhost）不支持 reasoning_effort 参数，跳过。
        model_lower = self.config.model_name.lower()
        is_pro = "pro" in model_lower
        is_local = "localhost" in self.config.api_base_url or "127.0.0.1" in self.config.api_base_url
        extra_body: Dict[str, Any] = {}
        if not is_pro and not is_local:
            extra_body["reasoning_effort"] = "none"
        for attempt in range(1, self.max_retries + 1):
            try:
                resp = self._client.chat.completions.create(
                    model=self.config.model_name,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_input},
                    ],
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                    extra_body=extra_body,
                )
                content = resp.choices[0].message.content or ""
                return content
            except Exception as e:  # noqa: BLE001
                last_err = e
                logger.warning(
                    "[GeminiClient] chat failed (attempt %d/%d): %s",
                    attempt, self.max_retries, e,
                )
                if attempt < self.max_retries:
                    time.sleep(self.DEFAULT_RETRY_BACKOFF * attempt)
        assert last_err is not None
        raise last_err
