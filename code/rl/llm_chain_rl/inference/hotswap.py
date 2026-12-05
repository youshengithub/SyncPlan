"""LoRA 热加载客户端抽象（需求 2.3 / 6.6）。

调用 vLLM 的 ``POST /v1/load_lora_adapter`` 接口（或等价 SDK 调用）将
新 LoRA adapter 滚动上线，期间不重启 vLLM 进程。

本期仅交付**抽象基类**与**滚动上线骨架**，具体 HTTP 调用为占位。
"""

from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Optional

from .endpoints import EndpointSpec, read_endpoints

_logger = logging.getLogger(__name__)


@dataclass
class HotSwapResult:
    base_url: str
    success: bool
    error: Optional[str] = None
    latency_ms: float = 0.0


class HotSwapClient(ABC):
    """对单个 vLLM endpoint 执行 LoRA 热加载。"""

    @abstractmethod
    def load_lora(self, base_url: str, lora_name: str, lora_path: str) -> None:
        """触发热加载；失败时抛异常。

        预期实现（占位）::

            POST {base_url}/v1/load_lora_adapter
            Content-Type: application/json
            { "lora_name": "...", "lora_path": "..." }
        """
        raise NotImplementedError("请提供具体的 HTTP 调用实现")

    @abstractmethod
    def list_adapters(self, base_url: str) -> List[str]:
        """列出已加载 adapter（用于幂等判定）。"""
        raise NotImplementedError("请提供具体的 HTTP 调用实现")


class _NotImplementedHotSwapClient(HotSwapClient):
    """占位实现：调用即抛 NotImplementedError。"""

    def load_lora(  # pragma: no cover
        self, base_url: str, lora_name: str, lora_path: str
    ) -> None:
        raise NotImplementedError(
            "请在部署时提供具体的 HotSwapClient 实现（基于 vLLM 的 /v1/load_lora_adapter）"
        )

    def list_adapters(self, base_url: str) -> List[str]:  # pragma: no cover
        raise NotImplementedError("请在部署时提供具体的 HotSwapClient 实现")


# ---------------------------------------------------------------------
# vLLM 真实实现（需求 6）
# ---------------------------------------------------------------------


class VLLMHotSwapClient(HotSwapClient):
    """基于 vLLM HTTP API 的 LoRA 热加载客户端。

    调用 vLLM 的 ``POST /v1/load_lora_adapter`` 接口将新 LoRA adapter
    加载到推理服务中，无需重启 vLLM 进程。

    重试策略：最多 3 次，指数退避（1s, 2s, 4s）。
    """

    def __init__(
        self,
        *,
        max_retries: int = 3,
        base_backoff_s: float = 1.0,
        timeout_s: float = 30.0,
    ) -> None:
        self._max_retries = max_retries
        self._base_backoff_s = base_backoff_s
        self._timeout_s = timeout_s

        try:
            import requests as _requests
            self._requests = _requests
        except ImportError as exc:
            raise ImportError(
                "VLLMHotSwapClient 需要 requests 库，请安装: pip install requests"
            ) from exc

    def load_lora(self, base_url: str, lora_name: str, lora_path: str) -> None:
        """调用 vLLM POST /v1/load_lora_adapter 加载新 LoRA adapter。

        Args:
            base_url: vLLM 服务基础 URL（如 http://29.77.192.17:8000）
            lora_name: adapter 名称（如 "iter_1"）
            lora_path: adapter 权重路径（共享盘上的绝对路径）
        """
        url = f"{base_url.rstrip('/')}/v1/load_lora_adapter"
        payload = {
            "lora_name": lora_name,
            "lora_path": lora_path,
        }
        _logger.info(
            "[VLLMHotSwap] 准备加载 LoRA: base_url=%s url=%s lora_name=%s lora_path=%s retries=%d timeout=%.1fs",
            base_url, url, lora_name, lora_path, self._max_retries, self._timeout_s,
        )

        last_exc: Optional[Exception] = None
        for attempt in range(self._max_retries):
            attempt_t0 = time.time()
            try:
                _logger.info(
                    "[VLLMHotSwap] POST load_lora_adapter attempt=%d/%d payload=%s",
                    attempt + 1, self._max_retries, payload,
                )
                resp = self._requests.post(
                    url, json=payload, timeout=self._timeout_s
                )
                latency_ms = (time.time() - attempt_t0) * 1000
                _logger.info(
                    "[VLLMHotSwap] load_lora_adapter 响应 attempt=%d/%d http=%d latency_ms=%.1f body=%s",
                    attempt + 1, self._max_retries, resp.status_code, latency_ms, resp.text[:500],
                )
                if resp.status_code == 200:
                    _logger.info(
                        "[VLLMHotSwap] 加载成功 base_url=%s lora_name=%s lora_path=%s latency_ms=%.1f",
                        base_url, lora_name, lora_path, latency_ms,
                    )
                    return
                elif resp.status_code == 409:
                    # adapter 已存在（幂等），视为成功
                    _logger.info(
                        "[VLLMHotSwap] adapter 已存在（幂等） base_url=%s lora_name=%s lora_path=%s latency_ms=%.1f",
                        base_url, lora_name, lora_path, latency_ms,
                    )
                    return
                else:
                    last_exc = RuntimeError(
                        f"vLLM 返回 HTTP {resp.status_code}: {resp.text[:500]}"
                    )
            except self._requests.exceptions.Timeout:
                last_exc = TimeoutError(
                    f"vLLM 热加载超时 ({self._timeout_s}s) base_url={base_url}"
                )
            except self._requests.exceptions.ConnectionError as exc:
                last_exc = ConnectionError(
                    f"vLLM 不可达 base_url={base_url}: {exc}"
                )
            except Exception as exc:
                last_exc = exc

            # 指数退避
            if attempt < self._max_retries - 1:
                backoff = self._base_backoff_s * (2 ** attempt)
                _logger.warning(
                    "[VLLMHotSwap] 加载失败 attempt=%d/%d, %.1fs 后重试: %s",
                    attempt + 1, self._max_retries, backoff, last_exc,
                )
                time.sleep(backoff)

        _logger.error(
            "[VLLMHotSwap] 加载最终失败 base_url=%s lora_name=%s lora_path=%s error=%s",
            base_url, lora_name, lora_path, last_exc,
        )
        raise RuntimeError(
            f"vLLM 热加载失败（已重试 {self._max_retries} 次）: {last_exc}"
        )

    def list_adapters(self, base_url: str) -> List[str]:
        """通过 GET /v1/models 获取已加载的 adapter 列表。"""
        url = f"{base_url.rstrip('/')}/v1/models"
        try:
            resp = self._requests.get(url, timeout=10.0)
            resp.raise_for_status()
            data = resp.json()
        except Exception as exc:
            _logger.warning(
                "[VLLMHotSwap] 获取 adapter 列表失败 base_url=%s: %s",
                base_url, exc,
            )
            return []

        # vLLM /v1/models 返回格式: {"data": [{"id": "model_name", ...}, ...]}
        adapters: List[str] = []
        for model_info in data.get("data", []):
            model_id = model_info.get("id", "")
            if model_id:
                adapters.append(model_id)
        return adapters

    def unload_lora(self, base_url: str, lora_name: str) -> bool:
        """卸载指定 adapter（如果 vLLM 支持）。

        Args:
            base_url: vLLM 服务基础 URL
            lora_name: 要卸载的 adapter 名称

        Returns:
            是否成功卸载
        """
        url = f"{base_url.rstrip('/')}/v1/unload_lora_adapter"
        payload = {"lora_name": lora_name}
        _logger.info(
            "[VLLMHotSwap] 准备卸载 LoRA: base_url=%s url=%s lora_name=%s",
            base_url, url, lora_name,
        )
        try:
            t0 = time.time()
            resp = self._requests.post(url, json=payload, timeout=10.0)
            latency_ms = (time.time() - t0) * 1000
            if resp.status_code == 200:
                _logger.info(
                    "[VLLMHotSwap] 卸载成功 base_url=%s lora_name=%s latency_ms=%.1f body=%s",
                    base_url, lora_name, latency_ms, resp.text[:500],
                )
                return True
            else:
                _logger.warning(
                    "[VLLMHotSwap] 卸载失败 base_url=%s lora_name=%s HTTP %d latency_ms=%.1f body=%s",
                    base_url, lora_name, resp.status_code, latency_ms, resp.text[:500],
                )
                return False
        except Exception as exc:
            _logger.warning(
                "[VLLMHotSwap] 卸载异常 base_url=%s lora_name=%s: %s", base_url, lora_name, exc
            )
            return False


# ---------------------------------------------------------------------
# 滚动热更骨架
# ---------------------------------------------------------------------


def rolling_hotswap(
    *,
    lora_name: str,
    lora_path: str,
    client: Optional[HotSwapClient] = None,
    endpoints: Optional[List[EndpointSpec]] = None,
    min_online_ratio: float = 0.5,
    sleep_between_s: float = 1.0,
) -> List[HotSwapResult]:
    """对所有 endpoint 滚动加载新 LoRA adapter。

    需求 2.3 要求：滚动期间至少有一半 endpoint 在线 → 通过分批触发实现。
    本期"分批"为最朴素实现：逐个调用，调用前后短暂 sleep，由具体
    HotSwapClient 失败抛异常时判定该 endpoint 临时下线（实际下线由
    EndpointPublisher 统计）。

    Returns:
        每个 endpoint 的 HotSwapResult 列表。
    """
    eps = endpoints if endpoints is not None else read_endpoints()
    if not eps:
        _logger.warning("[rolling_hotswap] 无可用 endpoint，跳过")
        return []

    cli: HotSwapClient = client or _NotImplementedHotSwapClient()
    results: List[HotSwapResult] = []

    # 控制每轮最多下线比例（最简版本：单点串行，等价于 1/N 下线率，
    # 当 N>=2 时天然满足 min_online_ratio>=0.5）。
    _ = min_online_ratio  # TODO(hot-swap): 真正分批控制留给后续实现

    _logger.info(
        "[rolling_hotswap] 开始滚动热更: endpoints=%d lora_name=%s lora_path=%s min_online_ratio=%.2f sleep_between_s=%.1f",
        len(eps), lora_name, lora_path, min_online_ratio, sleep_between_s,
    )
    for idx, ep in enumerate(eps, start=1):
        t0 = time.time()
        _logger.info(
            "[rolling_hotswap] endpoint %d/%d 开始: base_url=%s lora_name=%s lora_path=%s",
            idx, len(eps), ep.base_url, lora_name, lora_path,
        )
        try:
            before = cli.list_adapters(ep.base_url)
            _logger.info(
                "[rolling_hotswap] endpoint %d/%d load 前 adapters=%s",
                idx, len(eps), before,
            )
        except Exception as exc:  # noqa: BLE001
            _logger.warning(
                "[rolling_hotswap] endpoint %d/%d load 前 list_adapters 失败: %s",
                idx, len(eps), exc,
            )
        try:
            cli.load_lora(ep.base_url, lora_name, lora_path)
            after = cli.list_adapters(ep.base_url)
            latency_ms = (time.time() - t0) * 1000
            _logger.info(
                "[rolling_hotswap] endpoint %d/%d 成功: base_url=%s latency_ms=%.1f load后adapters=%s",
                idx, len(eps), ep.base_url, latency_ms, after,
            )
            results.append(
                HotSwapResult(
                    base_url=ep.base_url, success=True,
                    latency_ms=latency_ms,
                )
            )
        except Exception as exc:
            latency_ms = (time.time() - t0) * 1000
            _logger.error(
                "[rolling_hotswap] endpoint %d/%d 失败: base_url=%s latency_ms=%.1f error=%s",
                idx, len(eps), ep.base_url, latency_ms, exc,
            )
            results.append(
                HotSwapResult(
                    base_url=ep.base_url,
                    success=False,
                    error=f"{type(exc).__name__}: {exc}",
                    latency_ms=latency_ms,
                )
            )
        if sleep_between_s > 0:
            _logger.info("[rolling_hotswap] sleep %.1fs 后继续下一个 endpoint", sleep_between_s)
            time.sleep(sleep_between_s)

    n_ok = sum(1 for r in results if r.success)
    _logger.info(
        "[rolling_hotswap] 完成: success=%d/%d lora_name=%s lora_path=%s results=%s",
        n_ok, len(results), lora_name, lora_path, results,
    )
    return results
