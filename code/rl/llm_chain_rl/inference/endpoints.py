"""Inference Server endpoint 发现与单 publisher 模式骨架。

设计要点（需求 2）：
- ``inference_endpoints.json`` **由唯一 publisher 进程原子写出**，避免多
  写者竞态；所有 worker 只读。
- ``EndpointProber`` 抽象探活逻辑，``EndpointPublisher`` 抽象上下线判定。
- 本期具体探活/判定为 ``NotImplementedError`` 占位。
"""

from __future__ import annotations

import json
import logging
import time
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from ..config import settings as _settings
from ..utils.atomic import atomic_write_json
from ..utils.paths import endpoints_file as _endpoints_file_path

_logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------


@dataclass
class EndpointSpec:
    """一个 Inference Server 实例的元信息。"""

    base_url: str
    served_model_name: str = "trained_model"
    host: str = ""
    port: int = 0
    gpu: str = ""
    # publisher 写入时填充的运行时统计
    healthy: bool = True
    consecutive_failures: int = 0
    last_probe_at: float = 0.0


@dataclass
class EndpointsFilePayload:
    """``inference_endpoints.json`` 的顶层 schema。"""

    version: int = 1
    updated_at: float = 0.0
    endpoints: List[EndpointSpec] = field(default_factory=list)


# ---------------------------------------------------------------------
# 探活接口
# ---------------------------------------------------------------------


class EndpointProber(ABC):
    """对单个 endpoint 执行健康探活。

    实现者应：
    - 通过 GET ``{base_url}/health`` 或 ``/v1/models`` 校验存活；
    - 对短时网络抖动具备一定容忍（例如内部小重试），但不要在此层做长重试，
      上下线判定由 ``EndpointPublisher`` 统计连续失败次数。
    """

    @abstractmethod
    def probe(self, ep: EndpointSpec) -> bool:
        """返回 True 表示健康。"""
        raise NotImplementedError("EndpointProber.probe 待实现")


class _NotImplementedProber(EndpointProber):
    """占位实现：直接抛 NotImplementedError，提示部署时替换为真实实现。"""

    def probe(self, ep: EndpointSpec) -> bool:  # pragma: no cover
        raise NotImplementedError(
            "请在部署时提供具体的 EndpointProber 实现（如基于 requests 的 GET /health）"
        )


class HTTPEndpointProber(EndpointProber):
    """基于 HTTP 的真实探活实现（需求 7）。

    通过 GET ``{base_url}/health`` 检查 vLLM 实例是否存活。
    内部做 1 次小重试以容忍短时网络抖动。
    """

    def __init__(self, timeout_s: float = 2.0, retries: int = 1) -> None:
        self._timeout_s = timeout_s
        self._retries = retries

    def probe(self, ep: EndpointSpec) -> bool:
        """返回 True 表示健康。"""
        import requests as _requests

        url = f"{ep.base_url}/health"
        last_exc: Optional[Exception] = None

        for attempt in range(self._retries + 1):
            try:
                resp = _requests.get(url, timeout=self._timeout_s)
                if resp.status_code == 200:
                    return True
                # 非 200 也尝试 /v1/models 作为备选
                if attempt == 0:
                    models_url = f"{ep.base_url}/v1/models"
                    resp2 = _requests.get(models_url, timeout=self._timeout_s)
                    if resp2.status_code == 200:
                        return True
                return False
            except Exception as exc:
                last_exc = exc
                if attempt < self._retries:
                    time.sleep(0.5)

        _logger.debug(
            "[HTTPEndpointProber] probe 失败 base_url=%s: %s",
            ep.base_url, last_exc,
        )
        return False


# ---------------------------------------------------------------------
# Publisher（单进程原子写出）
# ---------------------------------------------------------------------


class EndpointPublisher:
    """单 publisher 模式的 endpoint 发现服务。

    职责：
    - 周期性使用 ``EndpointProber`` 探活注册的 endpoints；
    - 当某个 endpoint 连续失败超过 ``failure_threshold`` 次 → 下线；
    - 原子写出 ``inference_endpoints.json``。

    本期方法 ``run_forever`` / ``tick`` 仅给出薄壳，实际探活循环里的
    上下线策略可由实现方进一步扩展。
    """

    def __init__(
        self,
        endpoints: Iterable[EndpointSpec],
        *,
        prober: Optional[EndpointProber] = None,
        endpoints_file: Optional[Path] = None,
        probe_interval_s: Optional[float] = None,
        failure_threshold: Optional[int] = None,
    ) -> None:
        self._endpoints: Dict[str, EndpointSpec] = {
            ep.base_url: ep for ep in endpoints
        }
        self._prober: EndpointProber = prober or _NotImplementedProber()
        self._endpoints_file: Path = (
            Path(endpoints_file) if endpoints_file else _endpoints_file_path()
        )
        self._probe_interval_s: float = (
            probe_interval_s
            if probe_interval_s is not None
            else _settings.ENDPOINT_HEALTH_PROBE_INTERVAL_S
        )
        self._failure_threshold: int = (
            failure_threshold
            if failure_threshold is not None
            else _settings.ENDPOINT_HEALTH_FAILURE_THRESHOLD
        )

    # ------------------------------------------------------------------
    # 显式 CRUD（供后续接入注册接口）
    # ------------------------------------------------------------------

    def register(self, ep: EndpointSpec) -> None:
        self._endpoints[ep.base_url] = ep

    def unregister(self, base_url: str) -> None:
        self._endpoints.pop(base_url, None)

    # ------------------------------------------------------------------
    # 探活循环
    # ------------------------------------------------------------------

    def tick(self) -> None:
        """执行一次探活并刷新文件。"""
        now = time.time()
        for ep in list(self._endpoints.values()):
            try:
                ok = bool(self._prober.probe(ep))
            except NotImplementedError:
                # 占位实现：默认全部标记为健康，并 warn 一次
                _logger.warning(
                    "[EndpointPublisher] 使用占位 prober，所有 endpoint 默认 healthy"
                )
                ok = True
            except Exception as exc:
                _logger.warning(
                    "[EndpointPublisher] probe 抛异常 base_url=%s: %s",
                    ep.base_url, exc,
                )
                ok = False

            ep.last_probe_at = now
            if ok:
                ep.consecutive_failures = 0
                ep.healthy = True
            else:
                ep.consecutive_failures += 1
                if ep.consecutive_failures >= self._failure_threshold:
                    ep.healthy = False

        self._flush()

    def run_forever(self) -> None:  # pragma: no cover - 长循环
        _logger.info(
            "[EndpointPublisher] start polling, interval=%.1fs file=%s",
            self._probe_interval_s, self._endpoints_file,
        )
        while True:
            try:
                self.tick()
            except Exception as exc:
                _logger.exception("[EndpointPublisher] tick error: %s", exc)
            time.sleep(self._probe_interval_s)

    # ------------------------------------------------------------------
    # 落盘
    # ------------------------------------------------------------------

    def _flush(self) -> None:
        payload = EndpointsFilePayload(
            updated_at=time.time(),
            endpoints=[ep for ep in self._endpoints.values() if ep.healthy],
        )
        atomic_write_json(self._endpoints_file, _payload_to_dict(payload))


# ---------------------------------------------------------------------
# 客户端（worker 侧只读）
# ---------------------------------------------------------------------


def read_endpoints(
    endpoints_file: Optional[Path] = None,
) -> List[EndpointSpec]:
    """worker 侧读取健康 endpoints。文件不存在时返回空列表。"""
    p = Path(endpoints_file) if endpoints_file else _endpoints_file_path()
    if not p.is_file():
        return []
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except Exception as exc:
        _logger.warning("[read_endpoints] 解析失败 file=%s: %s", p, exc)
        return []

    out: List[EndpointSpec] = []
    for item in raw.get("endpoints", []):
        if not isinstance(item, dict):
            continue
        try:
            out.append(EndpointSpec(**item))
        except TypeError:
            # 兼容未来字段扩展，过滤未知字段
            allowed = EndpointSpec.__dataclass_fields__.keys()  # type: ignore[attr-defined]
            out.append(EndpointSpec(**{k: v for k, v in item.items() if k in allowed}))
    return out


def _payload_to_dict(payload: EndpointsFilePayload) -> dict:
    return {
        "version": payload.version,
        "updated_at": payload.updated_at,
        "endpoints": [asdict(ep) for ep in payload.endpoints],
    }
