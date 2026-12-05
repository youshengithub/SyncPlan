"""Rollout Launcher 抽象接口（需求 3.2）。

本期只定义方法签名（``launch / wait / cancel``）并提供
``NotImplementedError`` 占位实现，真实拉起方式（SSH / 本地 / k8s 等）
留待后续实现。

进程生命周期约定：
- ``launch(spec)`` 立刻返回一个 ``LaunchHandle``，**不阻塞等待 worker 完成**；
- ``wait(handle, timeout)`` 阻塞等待 worker 自然结束或超时；
- ``cancel(handle)`` 主动中止；
- worker 必须在 ``episode_dir`` 写出 ``done.flag`` / ``failed.flag`` +
  ``failure_reason.txt``，本仓库消费侧仅依赖文件存在性而非进程退出码。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class RolloutSpec:
    """单次 rollout 的拉起规范。"""

    run_id: str
    iteration: int
    episode_id: str
    episode_dir: str
    fixed_match: Dict[str, Any] = field(default_factory=dict)
    gpu: str = ""
    inference_endpoints_file: str = ""
    env: Dict[str, str] = field(default_factory=dict)


@dataclass
class LaunchHandle:
    """``launch`` 返回的句柄；具体实现可携带 SSH 进程 / k8s job id 等。"""

    spec: RolloutSpec
    backend_data: Dict[str, Any] = field(default_factory=dict)


class LauncherBackend(ABC):
    """对底层拉起方式（SSH / local / k8s）的抽象。"""

    @abstractmethod
    def launch(self, spec: RolloutSpec) -> LaunchHandle:
        raise NotImplementedError

    @abstractmethod
    def wait(self, handle: LaunchHandle, timeout: Optional[float] = None) -> int:
        """阻塞等待，返回退出码（0 = 进程正常退出，非 0 = 拉起失败）。

        约定：本仓库的"业务成功/失败"判定**不依赖**此处退出码，仅依赖
        worker 写出的 ``done.flag`` / ``failed.flag``；本接口的退出码仅
        用于 launcher 自身运维监控。
        """
        raise NotImplementedError

    @abstractmethod
    def cancel(self, handle: LaunchHandle) -> None:
        raise NotImplementedError


class RolloutLauncher:
    """高层 launcher：批量拉起 / 收集结果。

    本类不持有具体实现，所有外部动作通过 ``LauncherBackend`` 委托。
    """

    def __init__(self, backend: Optional[LauncherBackend] = None) -> None:
        self._backend: LauncherBackend = backend or _NotImplementedBackend()
        self._handles: List[LaunchHandle] = []

    def launch_many(self, specs: List[RolloutSpec]) -> List[LaunchHandle]:
        out: List[LaunchHandle] = []
        for s in specs:
            h = self._backend.launch(s)
            out.append(h)
            self._handles.append(h)
        return out

    def cancel_all(self) -> None:
        for h in self._handles:
            try:
                self._backend.cancel(h)
            except NotImplementedError:
                pass
            except Exception:
                pass


class _NotImplementedBackend(LauncherBackend):
    """占位 backend：所有方法直接抛 NotImplementedError。

    部署时由具体实现（如 ``SSHLauncherBackend``）替换。
    """

    def launch(self, spec: RolloutSpec) -> LaunchHandle:  # pragma: no cover
        raise NotImplementedError(
            "请提供具体的 LauncherBackend 实现（如基于 SSH 的远程拉起）"
        )

    def wait(  # pragma: no cover
        self, handle: LaunchHandle, timeout: Optional[float] = None
    ) -> int:
        raise NotImplementedError("请提供具体的 LauncherBackend 实现")

    def cancel(self, handle: LaunchHandle) -> None:  # pragma: no cover
        raise NotImplementedError("请提供具体的 LauncherBackend 实现")
