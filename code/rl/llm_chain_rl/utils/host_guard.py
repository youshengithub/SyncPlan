"""Hostname 校验钩子（warn-only）。

需求 8.2 规定：本期 hook 默认放行，仅在不在白名单或命中黑名单时打印
warning。具体白名单内容由运维方在部署时通过环境变量
``LLM_CHAIN_RL_HOSTNAME_WHITELIST`` / ``LLM_CHAIN_RL_HOSTNAME_BLACKLIST``
（逗号分隔）提供。
"""

from __future__ import annotations

import logging
import socket
from typing import List, Optional

from ..config import settings as _settings

_logger = logging.getLogger(__name__)


def current_hostname() -> str:
    return socket.gethostname()


def check_hostname_or_warn(
    *,
    whitelist: Optional[List[str]] = None,
    blacklist: Optional[List[str]] = None,
    hostname: Optional[str] = None,
) -> bool:
    """校验当前节点是否允许运行 worker / trainer。

    返回 True 表示放行；False 表示**理论上**应阻止运行，但本期 warn-only
    所以调用方应仅做记录，不强制中止流程。

    TODO(host-guard): 待运维方提供实际白名单后，将此函数改为强制阻止。
    """
    host = hostname or current_hostname()
    wl = whitelist if whitelist is not None else _settings.HOSTNAME_WHITELIST
    bl = blacklist if blacklist is not None else _settings.HOSTNAME_BLACKLIST

    if bl and host in bl:
        _logger.warning(
            "[host_guard] hostname=%s 命中黑名单（warn-only，未阻止运行）", host,
        )
        return False

    if wl and host not in wl:
        _logger.warning(
            "[host_guard] hostname=%s 不在白名单 %s 中（warn-only，未阻止运行）",
            host, wl,
        )
        return False

    return True


def assert_shared_disk_available() -> None:
    """共享盘必须可用，否则立即失败（需求 8.4）。"""
    import os

    root = _settings.SHARED_ROOT
    if not os.path.isdir(root) or not os.access(root, os.R_OK | os.W_OK):
        raise RuntimeError(
            f"[host_guard] 共享盘不可用: {root}（需要可读可写）。"
            "请运维方挂载 /path/to/workspace 后再启动本进程。"
        )
