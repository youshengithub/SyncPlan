"""GPU Plan 解析与节点注册（需求 3）。

解析 gpu_plan 配置字符串，生成节点列表供 Orchestrator 使用。

格式：``"<host>:<gpu_range>,<host>:<gpu_range>,..."``
示例：``"29.77.192.17:0-7,29.77.193.174:0-7,29.77.213.174:0-7,29.77.192.90:0-7"``

特殊值：
- 空字符串 → 使用默认四节点配置
- ``"localhost:0-7"`` → 单节点调试模式

节点自动注册：
- Worker Agent 启动时调用 ``register_node()`` 将自身信息写入共享盘注册文件
- Orchestrator 通过 ``get_registered_nodes()`` 读取已注册节点列表
- 注册文件路径：``<SHARED_ROOT>/node_registry.json``
- 只需配置 ``MASTER_NODE``（主节点 IP），其他节点启动 Agent 后自动注册
"""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

_logger = logging.getLogger(__name__)

# 默认四节点配置（fallback，当注册文件不存在时使用）
DEFAULT_GPU_PLAN = (
    "29.77.192.17:0-7,"
    "29.77.193.174:0-7,"
    "29.77.213.174:0-7,"
    "29.77.192.90:0-7"
)

# Worker Agent 默认端口
DEFAULT_AGENT_PORT = 8090

# 节点注册文件名
NODE_REGISTRY_FILENAME = "node_registry.json"

# 节点心跳超时（秒）：超过此时间未更新心跳的节点视为离线
NODE_HEARTBEAT_TIMEOUT_S = 300  # 5 分钟


@dataclass
class NodeSlot:
    """一个 Worker Agent 节点的配置。"""
    host: str
    port: int = DEFAULT_AGENT_PORT
    gpu_ids: List[int] = field(default_factory=list)

    @property
    def base_url(self) -> str:
        """Agent HTTP 基础 URL。"""
        return f"http://{self.host}:{self.port}"

    @property
    def gpu_count(self) -> int:
        return len(self.gpu_ids)

    def __repr__(self) -> str:
        gpu_str = _format_gpu_range(self.gpu_ids)
        return f"NodeSlot(host={self.host!r}, port={self.port}, gpus={gpu_str})"


def parse_gpu_range(range_str: str) -> List[int]:
    """解析 GPU 范围字符串。

    支持格式：
    - "0-7" → [0,1,2,3,4,5,6,7]
    - "0,1,2,3" → [0,1,2,3]
    - "0-3,6-7" → [0,1,2,3,6,7]
    """
    ids: List[int] = []
    for part in range_str.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start_str, end_str = part.split("-", 1)
            start, end = int(start_str.strip()), int(end_str.strip())
            ids.extend(range(start, end + 1))
        else:
            ids.append(int(part))
    return sorted(set(ids))


def _format_gpu_range(gpu_ids: List[int]) -> str:
    """将 GPU ID 列表格式化为紧凑字符串（用于日志）。"""
    if not gpu_ids:
        return "[]"
    sorted_ids = sorted(gpu_ids)
    if sorted_ids == list(range(sorted_ids[0], sorted_ids[-1] + 1)):
        return f"{sorted_ids[0]}-{sorted_ids[-1]}"
    return ",".join(str(i) for i in sorted_ids)


def parse_gpu_plan(
    plan_str: Optional[str] = None,
    *,
    default_port: int = DEFAULT_AGENT_PORT,
) -> List[NodeSlot]:
    """解析 gpu_plan 配置字符串为节点列表。

    Args:
        plan_str: GPU plan 字符串。为空或 None 时使用默认四节点配置。
        default_port: Agent 默认端口。

    Returns:
        解析后的 NodeSlot 列表。

    Raises:
        ValueError: 格式不合法时抛出。
    """
    if not plan_str or not plan_str.strip():
        plan_str = DEFAULT_GPU_PLAN
        _logger.info("[gpu_plan] 使用默认配置: %s", plan_str)

    nodes: List[NodeSlot] = []

    # 按逗号分割，但需要处理 gpu_range 中也有逗号的情况
    # 格式约定：节点之间用逗号分隔，每个节点格式为 host:gpu_range
    # 由于 gpu_range 中也可能有逗号（如 "0,1,2"），我们约定：
    # - 如果 host 部分包含 "." 或是 "localhost"，则认为是新节点的开始
    # 更简单的方案：先按空格分割（如果有），否则按逗号分割后检测是否是 IP
    entries = _split_plan_entries(plan_str.strip())

    for entry in entries:
        entry = entry.strip()
        if not entry:
            continue

        # 解析 host:gpu_range 或 host:port:gpu_range
        parts = entry.split(":")
        if len(parts) == 2:
            host = parts[0].strip()
            gpu_range_str = parts[1].strip()
            port = default_port
        elif len(parts) == 3:
            host = parts[0].strip()
            port = int(parts[1].strip())
            gpu_range_str = parts[2].strip()
        else:
            raise ValueError(
                f"无法解析 gpu_plan 条目: {entry!r}，"
                f"期望格式为 'host:gpu_range' 或 'host:port:gpu_range'"
            )

        gpu_ids = parse_gpu_range(gpu_range_str)
        if not gpu_ids:
            _logger.warning("[gpu_plan] 节点 %s 无有效 GPU ID，跳过", host)
            continue

        nodes.append(NodeSlot(host=host, port=port, gpu_ids=gpu_ids))

    if not nodes:
        raise ValueError(f"gpu_plan 解析结果为空: {plan_str!r}")

    _logger.info("[gpu_plan] 解析完成: %d 个节点, 总计 %d GPU",
                 len(nodes), sum(n.gpu_count for n in nodes))
    for node in nodes:
        _logger.debug("[gpu_plan]   %s", node)

    return nodes


def _split_plan_entries(plan_str: str) -> List[str]:
    """智能分割 gpu_plan 字符串为各节点条目。

    策略：按逗号分割后，将连续的非 IP 开头的部分合并到前一个条目。
    简化实现：假设 gpu_range 使用 '-' 格式（如 0-7），不使用逗号。
    如果用户使用逗号分隔 GPU（如 "host:0,1,2"），需要用分号分隔节点。
    """
    # 优先尝试分号分隔
    if ";" in plan_str:
        return plan_str.split(";")

    # 按逗号分割，检测每个部分是否像一个新节点（包含字母或 IP 格式）
    raw_parts = plan_str.split(",")
    entries: List[str] = []
    current = ""

    for part in raw_parts:
        part = part.strip()
        if not part:
            continue
        # 判断是否是新节点的开始：包含 "." 或是 "localhost" 或包含字母
        if _looks_like_node_start(part):
            if current:
                entries.append(current)
            current = part
        else:
            # 是前一个节点的 GPU 范围的一部分
            if current:
                current += "," + part
            else:
                current = part

    if current:
        entries.append(current)

    return entries


def _looks_like_node_start(s: str) -> bool:
    """判断字符串是否像一个新节点条目的开始。"""
    # 包含 ":" 且 ":" 前面是 IP 或 hostname
    if ":" not in s:
        return False
    host_part = s.split(":")[0].strip()
    # IP 地址格式
    if "." in host_part:
        return True
    # localhost
    if host_part.lower() in ("localhost", "127.0.0.1"):
        return True
    # 包含字母（hostname）
    if any(c.isalpha() for c in host_part):
        return True
    return False


def is_single_node_debug(nodes: List[NodeSlot]) -> bool:
    """判断是否为单节点调试模式。"""
    if len(nodes) != 1:
        return False
    host = nodes[0].host.lower()
    return host in ("localhost", "127.0.0.1", "0.0.0.0")


# =====================================================================
# 节点自动注册机制
# =====================================================================


@dataclass
class RegisteredNode:
    """已注册节点的信息。"""
    host: str
    port: int = DEFAULT_AGENT_PORT
    gpu_ids: List[int] = field(default_factory=list)
    hostname: str = ""
    registered_at: float = 0.0
    last_heartbeat: float = 0.0


def _get_registry_path(shared_root: Optional[str] = None) -> Path:
    """获取节点注册文件路径。"""
    if shared_root is None:
        shared_root = os.environ.get(
            "LLM_CHAIN_RL_SHARED_ROOT",
            "/path/to/workspace",
        )
    return Path(shared_root) / NODE_REGISTRY_FILENAME


def _load_registry(registry_path: Path) -> Dict[str, RegisteredNode]:
    """加载注册文件，返回 {host: RegisteredNode} 字典。"""
    if not registry_path.is_file():
        return {}
    try:
        data = json.loads(registry_path.read_text(encoding="utf-8"))
        nodes = {}
        for entry in data.get("nodes", []):
            node = RegisteredNode(
                host=entry["host"],
                port=entry.get("port", DEFAULT_AGENT_PORT),
                gpu_ids=entry.get("gpu_ids", []),
                hostname=entry.get("hostname", ""),
                registered_at=entry.get("registered_at", 0.0),
                last_heartbeat=entry.get("last_heartbeat", 0.0),
            )
            nodes[node.host] = node
        return nodes
    except Exception as exc:
        _logger.warning("[gpu_plan] 加载注册文件失败 %s: %s", registry_path, exc)
        return {}


def _save_registry(registry_path: Path, nodes: Dict[str, RegisteredNode]) -> None:
    """原子写入注册文件。"""
    data = {
        "version": 1,
        "updated_at": time.time(),
        "nodes": [asdict(n) for n in nodes.values()],
    }
    # 原子写：先写临时文件再 rename
    tmp_path = registry_path.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_path.rename(registry_path)


def register_node(
    host: str,
    gpu_ids: List[int],
    port: int = DEFAULT_AGENT_PORT,
    hostname: str = "",
    shared_root: Optional[str] = None,
) -> None:
    """Worker Agent 启动时调用：将自身注册到共享盘注册文件。

    Args:
        host: 本节点 IP 地址
        gpu_ids: 可用 GPU ID 列表
        port: Agent HTTP 端口
        hostname: 主机名（可选，用于日志）
        shared_root: 共享盘根路径
    """
    registry_path = _get_registry_path(shared_root)
    registry_path.parent.mkdir(parents=True, exist_ok=True)

    now = time.time()
    nodes = _load_registry(registry_path)

    # 更新或新增
    if host in nodes:
        nodes[host].port = port
        nodes[host].gpu_ids = gpu_ids
        nodes[host].hostname = hostname or nodes[host].hostname
        nodes[host].last_heartbeat = now
        _logger.info("[gpu_plan] 节点已注册（更新心跳）: %s:%d gpus=%s", host, port, gpu_ids)
    else:
        nodes[host] = RegisteredNode(
            host=host,
            port=port,
            gpu_ids=gpu_ids,
            hostname=hostname,
            registered_at=now,
            last_heartbeat=now,
        )
        _logger.info("[gpu_plan] 新节点注册: %s:%d gpus=%s", host, port, gpu_ids)

    _save_registry(registry_path, nodes)


def unregister_node(
    host: str,
    shared_root: Optional[str] = None,
) -> None:
    """Worker Agent 停止时调用：从注册文件中移除自身。"""
    registry_path = _get_registry_path(shared_root)
    if not registry_path.is_file():
        return

    nodes = _load_registry(registry_path)
    if host in nodes:
        del nodes[host]
        _save_registry(registry_path, nodes)
        _logger.info("[gpu_plan] 节点注销: %s", host)


def heartbeat_node(
    host: str,
    shared_root: Optional[str] = None,
) -> None:
    """Worker Agent 定期调用：更新心跳时间戳。"""
    registry_path = _get_registry_path(shared_root)
    if not registry_path.is_file():
        return

    nodes = _load_registry(registry_path)
    if host in nodes:
        nodes[host].last_heartbeat = time.time()
        _save_registry(registry_path, nodes)


def get_registered_nodes(
    shared_root: Optional[str] = None,
    *,
    include_offline: bool = False,
    master_node: Optional[str] = None,
) -> List[NodeSlot]:
    """Orchestrator 调用：获取已注册的在线节点列表。

    Args:
        shared_root: 共享盘根路径
        include_offline: 是否包含离线节点（心跳超时的）
        master_node: 主节点 IP，如果指定则确保主节点排在第一位

    Returns:
        NodeSlot 列表，主节点在前。
    """
    registry_path = _get_registry_path(shared_root)
    nodes = _load_registry(registry_path)

    if not nodes:
        _logger.warning("[gpu_plan] 注册文件为空或不存在: %s", registry_path)
        return []

    now = time.time()
    result: List[NodeSlot] = []
    expired_hosts: List[str] = []

    for reg_node in nodes.values():
        # 检查心跳是否超时
        if now - reg_node.last_heartbeat > NODE_HEARTBEAT_TIMEOUT_S:
            _logger.warning(
                "[gpu_plan] 节点 %s 心跳超时 (%.0fs ago)，将从注册文件中移除",
                reg_node.host, now - reg_node.last_heartbeat,
            )
            expired_hosts.append(reg_node.host)
            if include_offline:
                result.append(NodeSlot(
                    host=reg_node.host,
                    port=reg_node.port,
                    gpu_ids=reg_node.gpu_ids,
                ))
            continue

        result.append(NodeSlot(
            host=reg_node.host,
            port=reg_node.port,
            gpu_ids=reg_node.gpu_ids,
        ))

    # 从注册文件中删除心跳超时的节点
    if expired_hosts:
        for host in expired_hosts:
            del nodes[host]
        _save_registry(registry_path, nodes)
        _logger.info(
            "[gpu_plan] 已清理 %d 个超时节点: %s",
            len(expired_hosts), expired_hosts,
        )

    # 确保主节点排在第一位
    if master_node:
        result.sort(key=lambda n: (0 if n.host == master_node else 1))

    _logger.info(
        "[gpu_plan] 已注册节点: %d 个在线 (共 %d GPU)",
        len(result), sum(n.gpu_count for n in result),
    )
    return result
