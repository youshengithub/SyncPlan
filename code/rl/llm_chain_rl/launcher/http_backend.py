"""HTTP Launcher Backend（需求 2）。

基于 HTTP 的 LauncherBackend 实现，Orchestrator 通过网络向各节点的
Worker Agent 下发任务，替代原有的 SSH 方案。

功能：
- launch(spec) → 向目标 Agent 发送 POST /tasks/submit
- wait(handle, timeout) → 轮询 GET /tasks/{task_id}/status
- cancel(handle) → 发送 POST /tasks/{task_id}/cancel
- launch_many → 并发提交（线程池）
- 节点探活 → GET /health
"""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import requests

from ..config.gpu_plan import NodeSlot, parse_gpu_plan
from .launcher import LaunchHandle, LauncherBackend, RolloutLauncher, RolloutSpec

_logger = logging.getLogger(__name__)

# HTTP 超时配置
_SUBMIT_TIMEOUT_S = 10.0
_STATUS_TIMEOUT_S = 5.0
_CANCEL_TIMEOUT_S = 5.0
_HEALTH_TIMEOUT_S = 5.0

# 轮询间隔
_POLL_INTERVAL_S = 5.0

# 连续失败阈值
_MAX_CONSECUTIVE_FAILURES = 3


class HTTPLauncherBackend(LauncherBackend):
    """基于 HTTP 的 LauncherBackend，向 Worker Agent 下发任务。"""

    def __init__(
        self,
        nodes: Optional[List[NodeSlot]] = None,
        gpu_plan: Optional[str] = None,
        *,
        max_workers: int = 8,
    ) -> None:
        """初始化。

        Args:
            nodes: 预解析的节点列表。
            gpu_plan: GPU plan 字符串（与 nodes 二选一）。
            max_workers: 并发提交的线程池大小。
        """
        if nodes is not None:
            self._nodes = nodes
        elif gpu_plan is not None:
            self._nodes = parse_gpu_plan(gpu_plan)
        else:
            self._nodes = parse_gpu_plan(None)  # 使用默认配置

        self._executor = ThreadPoolExecutor(max_workers=max_workers)
        self._session = requests.Session()
        # 预留 token 认证接口
        # self._session.headers["Authorization"] = "Bearer <token>"

    @property
    def nodes(self) -> List[NodeSlot]:
        return self._nodes

    # ------------------------------------------------------------------
    # LauncherBackend 接口实现
    # ------------------------------------------------------------------

    def launch(self, spec: RolloutSpec) -> LaunchHandle:
        """向目标 Agent 发送 POST /tasks/submit。"""
        # 从 spec 中确定目标节点
        target_node = self._select_node_for_spec(spec)
        if target_node is None:
            raise RuntimeError(
                f"无法为 episode={spec.episode_id} 找到可用节点"
            )

        url = f"{target_node.base_url}/tasks/submit"
        payload = {
            "run_id": spec.run_id,
            "iteration": spec.iteration,
            "episode_id": spec.episode_id,
            "episode_dir": spec.episode_dir,
            "fixed_match": spec.fixed_match,
            "gpu": spec.gpu,
            "inference_endpoints_file": spec.inference_endpoints_file,
            "env": spec.env,
        }

        try:
            resp = self._session.post(url, json=payload, timeout=_SUBMIT_TIMEOUT_S)
            resp.raise_for_status()
            data = resp.json()
        except requests.exceptions.ConnectionError as exc:
            raise RuntimeError(
                f"Agent 不可达 {target_node.host}:{target_node.port}: {exc}"
            )
        except requests.exceptions.Timeout:
            raise RuntimeError(
                f"Agent 响应超时 {target_node.host}:{target_node.port}"
            )
        except requests.exceptions.HTTPError as exc:
            raise RuntimeError(
                f"Agent 返回错误 {target_node.host}:{target_node.port}: "
                f"status={exc.response.status_code} body={exc.response.text[:200]}"
            )

        task_id = data.get("task_id", "")
        handle = LaunchHandle(
            spec=spec,
            backend_data={
                "task_id": task_id,
                "node_host": target_node.host,
                "node_port": target_node.port,
                "node_base_url": target_node.base_url,
                "status": data.get("status", ""),
                "gpu_assigned": data.get("gpu_assigned", ""),
            },
        )
        _logger.info(
            "[HTTPLauncher] 提交成功 task_id=%s node=%s gpu=%s episode=%s",
            task_id, target_node.host, data.get("gpu_assigned", "?"),
            spec.episode_id,
        )
        return handle

    def wait(self, handle: LaunchHandle, timeout: Optional[float] = None) -> int:
        """轮询 Agent 的 GET /tasks/{task_id}/status 直到完成或超时。"""
        task_id = handle.backend_data.get("task_id", "")
        base_url = handle.backend_data.get("node_base_url", "")
        if not task_id or not base_url:
            return -1

        url = f"{base_url}/tasks/{task_id}/status"
        deadline = time.time() + (timeout if timeout else 3600 * 6)  # 默认 6h
        consecutive_failures = 0

        while time.time() < deadline:
            try:
                resp = self._session.get(url, timeout=_STATUS_TIMEOUT_S)
                resp.raise_for_status()
                data = resp.json()
                consecutive_failures = 0
            except Exception as exc:
                consecutive_failures += 1
                _logger.warning(
                    "[HTTPLauncher] 轮询失败 task=%s (%d/%d): %s",
                    task_id, consecutive_failures, _MAX_CONSECUTIVE_FAILURES, exc,
                )
                if consecutive_failures >= _MAX_CONSECUTIVE_FAILURES:
                    _logger.error(
                        "[HTTPLauncher] 连续 %d 次轮询失败，判定任务异常",
                        _MAX_CONSECUTIVE_FAILURES,
                    )
                    return -1
                time.sleep(_POLL_INTERVAL_S)
                continue

            status = data.get("status", "")
            if status == "done":
                return 0
            elif status in ("failed", "cancelled"):
                _logger.warning(
                    "[HTTPLauncher] 任务终态 task=%s status=%s error=%s",
                    task_id, status, data.get("error", ""),
                )
                return 1

            time.sleep(_POLL_INTERVAL_S)

        _logger.warning("[HTTPLauncher] 等待超时 task=%s", task_id)
        return -2  # 超时

    def cancel(self, handle: LaunchHandle) -> None:
        """向 Agent 发送 POST /tasks/{task_id}/cancel。"""
        task_id = handle.backend_data.get("task_id", "")
        base_url = handle.backend_data.get("node_base_url", "")
        if not task_id or not base_url:
            return

        url = f"{base_url}/tasks/{task_id}/cancel"
        try:
            resp = self._session.post(url, timeout=_CANCEL_TIMEOUT_S)
            resp.raise_for_status()
            _logger.info("[HTTPLauncher] 取消成功 task=%s", task_id)
        except Exception as exc:
            _logger.warning("[HTTPLauncher] 取消失败 task=%s: %s", task_id, exc)

    # ------------------------------------------------------------------
    # 扩展方法
    # ------------------------------------------------------------------

    def launch_many(self, specs: List[RolloutSpec]) -> List[LaunchHandle]:
        """并发向多个 Agent 提交任务。"""
        handles: List[LaunchHandle] = []
        futures = {}

        for spec in specs:
            future = self._executor.submit(self.launch, spec)
            futures[future] = spec

        for future in as_completed(futures):
            spec = futures[future]
            try:
                handle = future.result()
                handles.append(handle)
            except Exception as exc:
                _logger.error(
                    "[HTTPLauncher] 提交失败 episode=%s: %s",
                    spec.episode_id, exc,
                )

        return handles

    def health_check_all(self) -> Dict[str, bool]:
        """对所有节点执行 GET /health 探活。

        Returns:
            {host: is_healthy} 字典。
        """
        results: Dict[str, bool] = {}

        def _check(node: NodeSlot) -> tuple:
            url = f"{node.base_url}/health"
            try:
                resp = self._session.get(url, timeout=_HEALTH_TIMEOUT_S)
                return (node.host, resp.status_code == 200)
            except Exception:
                return (node.host, False)

        futures = {
            self._executor.submit(_check, node): node
            for node in self._nodes
        }
        for future in as_completed(futures):
            host, healthy = future.result()
            results[host] = healthy
            if not healthy:
                _logger.warning("[HTTPLauncher] 节点不健康: %s", host)

        return results

    def health_check_all_detailed(self) -> List[Dict[str, Any]]:
        """对所有节点执行 GET /health，返回完整健康信息。

        Returns:
            节点健康详情列表，每项包含 host/port/healthy 及 HealthResponse 字段。
        """
        results: List[Dict[str, Any]] = []

        def _check_detailed(node: NodeSlot) -> Dict[str, Any]:
            url = f"{node.base_url}/health"
            info: Dict[str, Any] = {
                "host": node.host,
                "port": node.port,
                "healthy": False,
                "gpu_ids": node.gpu_ids,
                "gpu_available": 0,
                "gpu_total": node.gpu_count,
                "tasks_running": 0,
                "tasks_total": 0,
                "shared_disk_free_gb": 0.0,
                "uptime_s": 0.0,
                "hostname": "",
            }
            try:
                resp = self._session.get(url, timeout=_HEALTH_TIMEOUT_S)
                if resp.status_code == 200:
                    data = resp.json()
                    info["healthy"] = True
                    info["gpu_available"] = data.get("gpu_available", 0)
                    info["gpu_total"] = data.get("gpu_total", node.gpu_count)
                    info["tasks_running"] = data.get("tasks_running", 0)
                    info["tasks_total"] = data.get("tasks_total", 0)
                    info["shared_disk_free_gb"] = data.get("shared_disk_free_gb", 0.0)
                    info["uptime_s"] = data.get("uptime_s", 0.0)
                    info["hostname"] = data.get("hostname", "")
            except Exception:
                pass
            return info

        futures = {
            self._executor.submit(_check_detailed, node): node
            for node in self._nodes
        }
        for future in as_completed(futures):
            results.append(future.result())

        return results

    def get_healthy_nodes(self) -> List[NodeSlot]:
        """返回健康的节点列表。"""
        health = self.health_check_all()
        return [n for n in self._nodes if health.get(n.host, False)]

    # ------------------------------------------------------------------
    # 内部方法
    # ------------------------------------------------------------------

    def _select_node_for_spec(self, spec: RolloutSpec) -> Optional[NodeSlot]:
        """根据 spec 中的信息选择目标节点。

        策略：
        1. 如果 spec.env 中有 TARGET_HOST，直接使用
        2. 否则轮询选择（简单 round-robin 基于 episode_id hash）
        """
        target_host = spec.env.get("TARGET_HOST", "")
        if target_host:
            for node in self._nodes:
                if node.host == target_host:
                    return node

        # 基于 episode_id 的 hash 分配
        if not self._nodes:
            return None
        idx = hash(spec.episode_id) % len(self._nodes)
        return self._nodes[idx]


# ---------------------------------------------------------------------
# 辅助函数：构造 RolloutSpec 列表
# ---------------------------------------------------------------------


def build_rollout_specs(
    *,
    run_id: str,
    iteration: int,
    episodes_per_iter: int,
    nodes: List[NodeSlot],
    episode_dir_template: str = "",
    inference_endpoints_file: str = "",
    fixed_match: Optional[Dict[str, Any]] = None,
) -> List[RolloutSpec]:
    """根据 gpu_plan 将 episode 均匀分配到各节点上。

    分配策略：
    - 按节点轮转（round-robin by node）：episode 0 → 节点0, episode 1 → 节点1, ...
    - 每个节点内部按 GPU slot 轮转
    - 确保即使只有少量 episode 也能均匀分布到各节点

    Args:
        run_id: 运行 ID
        iteration: 当前迭代
        episodes_per_iter: 每轮 episode 数
        nodes: 节点列表
        episode_dir_template: episode 目录模板，支持 {run_id}/{iteration}/{episode_id}
        inference_endpoints_file: 推理端点文件路径
        fixed_match: 固定匹配配置

    Returns:
        RolloutSpec 列表
    """
    if not episode_dir_template:
        from ..config import settings as _settings
        shared_root = _settings.SHARED_ROOT
        episode_dir_template = (
            f"{shared_root}/runs/{run_id}/iter_{iteration:04d}"
            "/episodes/{episode_id}"
        )

    # 按节点轮转分配（round-robin by node），确保 episode 均匀分布到各节点
    if not nodes:
        _logger.warning("[build_rollout_specs] 无可用节点")
        return []

    # 每个节点维护一个 GPU slot 计数器
    node_gpu_counters = {node.host: 0 for node in nodes}

    specs: List[RolloutSpec] = []
    for ep_idx in range(episodes_per_iter):
        # 按节点轮转：episode 0 → node[0], episode 1 → node[1], ...
        node_idx = ep_idx % len(nodes)
        node = nodes[node_idx]

        # 在该节点内按 GPU slot 轮转
        gpu_idx = node_gpu_counters[node.host] % len(node.gpu_ids)
        gpu_id = node.gpu_ids[gpu_idx]
        node_gpu_counters[node.host] += 1

        episode_id = f"ep_{iteration:04d}_{ep_idx:04d}"
        episode_dir = episode_dir_template.format(
            run_id=run_id,
            iteration=iteration,
            episode_id=episode_id,
        )

        spec = RolloutSpec(
            run_id=run_id,
            iteration=iteration,
            episode_id=episode_id,
            episode_dir=episode_dir,
            fixed_match=fixed_match or {},
            gpu=str(gpu_id),
            inference_endpoints_file=inference_endpoints_file,
            env={"TARGET_HOST": node.host},
        )
        specs.append(spec)

    _logger.info(
        "[build_rollout_specs] 生成 %d 个 RolloutSpec，分配到 %d 个节点",
        len(specs), len(nodes),
    )
    return specs
