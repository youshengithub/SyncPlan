"""Publisher CLI 入口（需求 7）。

支持 ``python -m llm_chain_rl.inference`` 启动 endpoint 发现长循环服务。

用法：
    # 方式1：手动指定 endpoints
    python -m llm_chain_rl.inference \
        --endpoints "http://29.77.192.17:8000,http://29.77.193.174:8000,http://29.77.213.174:8000,http://29.77.192.90:8000" \
        --probe-interval 10 \
        --failure-threshold 3 \
        --endpoints-file /path/to/workspace/inference_endpoints.json

    # 方式2：从 node_registry.json 自动发现（推荐）
    python -m llm_chain_rl.inference \
        --from-registry \
        --probe-interval 10 \
        --failure-threshold 3 \
        --endpoints-file /path/to/workspace/inference_endpoints.json
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import List, Optional

from .endpoints import (
    EndpointPublisher,
    EndpointSpec,
    HTTPEndpointProber,
)

_logger = logging.getLogger(__name__)

# 默认四节点 vLLM 推理端点（端口 8000）
DEFAULT_ENDPOINTS = [
    "http://29.77.192.17:8000",
    "http://29.77.193.174:8000",
    "http://29.77.213.174:8000",
    "http://29.77.192.90:8000",
]

# 默认 vLLM 推理服务端口
DEFAULT_VLLM_PORT = 8000


def _load_endpoints_from_registry(
    shared_root: Optional[str] = None,
    vllm_port: int = DEFAULT_VLLM_PORT,
) -> List[EndpointSpec]:
    """从 node_registry.json 自动读取已注册节点，构造 vLLM endpoint 列表。

    只返回心跳未超时的在线节点。
    """
    if shared_root is None:
        shared_root = os.environ.get(
            "LLM_CHAIN_RL_SHARED_ROOT",
            "/path/to/workspace",
        )

    registry_path = Path(shared_root) / "node_registry.json"
    if not registry_path.is_file():
        _logger.warning("[Publisher] node_registry.json 不存在: %s", registry_path)
        return []

    try:
        data = json.loads(registry_path.read_text(encoding="utf-8"))
    except Exception as exc:
        _logger.error("[Publisher] 读取 node_registry.json 失败: %s", exc)
        return []

    now = time.time()
    # 心跳超时阈值（与 gpu_plan.py 保持一致：5 分钟）
    heartbeat_timeout_s = 300

    specs: List[EndpointSpec] = []
    for entry in data.get("nodes", []):
        host = entry.get("host", "")
        if not host:
            continue

        # 检查心跳是否超时
        last_heartbeat = entry.get("last_heartbeat", 0.0)
        if now - last_heartbeat > heartbeat_timeout_s:
            _logger.warning(
                "[Publisher] 节点 %s 心跳超时 (%.0fs ago)，跳过",
                host, now - last_heartbeat,
            )
            continue

        base_url = f"http://{host}:{vllm_port}"
        specs.append(EndpointSpec(
            base_url=base_url,
            served_model_name="trained_model",
            host=host,
            port=vllm_port,
        ))

    _logger.info(
        "[Publisher] 从 node_registry.json 发现 %d 个在线节点", len(specs)
    )
    return specs


def main(argv: Optional[List[str]] = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(levelname)s %(name)s: %(message)s",
    )

    parser = argparse.ArgumentParser(
        description="LLM Chain RL Inference Endpoint Publisher"
    )
    parser.add_argument(
        "--endpoints",
        default=None,
        help="逗号分隔的 vLLM endpoint URL 列表（与 --from-registry 二选一）",
    )
    parser.add_argument(
        "--from-registry",
        action="store_true",
        default=False,
        help="从 node_registry.json 自动发现 endpoints（推荐，与 --endpoints 二选一）",
    )
    parser.add_argument(
        "--shared-root",
        default=None,
        help="共享盘根路径（默认使用环境变量 LLM_CHAIN_RL_SHARED_ROOT 或 /path/to/workspace）",
    )
    parser.add_argument(
        "--vllm-port",
        type=int,
        default=DEFAULT_VLLM_PORT,
        help=f"vLLM 推理服务端口（默认 {DEFAULT_VLLM_PORT}，仅 --from-registry 模式使用）",
    )
    parser.add_argument(
        "--probe-interval",
        type=float,
        default=10.0,
        help="探活间隔（秒，默认 10）",
    )
    parser.add_argument(
        "--failure-threshold",
        type=int,
        default=3,
        help="连续失败多少次后下线（默认 3）",
    )
    parser.add_argument(
        "--probe-timeout",
        type=float,
        default=2.0,
        help="单次探活 HTTP 超时（秒，默认 2）",
    )
    parser.add_argument(
        "--endpoints-file",
        default=None,
        help="输出的 inference_endpoints.json 路径（默认使用 settings 中的路径）",
    )
    parser.add_argument(
        "--model-name",
        default="trained_model",
        help="served_model_name（默认 trained_model）",
    )

    args = parser.parse_args(argv)

    # 解析 endpoint 列表：优先 --from-registry，其次 --endpoints，最后使用默认值
    if args.from_registry:
        endpoint_specs = _load_endpoints_from_registry(
            shared_root=args.shared_root,
            vllm_port=args.vllm_port,
        )
        if not endpoint_specs:
            _logger.error(
                "[Publisher] --from-registry 模式未发现任何在线节点，"
                "请确认 Worker Agent 已启动并完成注册"
            )
            return 1
    elif args.endpoints:
        endpoint_specs = _parse_endpoints_str(args.endpoints)
    else:
        # 未指定任何参数，使用默认 endpoints
        endpoint_specs = _parse_endpoints_str(",".join(DEFAULT_ENDPOINTS))

    if not endpoint_specs:
        _logger.error("未提供有效的 endpoint URL")
        return 1

    # 设置 model name
    for ep in endpoint_specs:
        ep.served_model_name = args.model_name

    _logger.info(
        "[Publisher] 启动: %d 个 endpoint, interval=%.1fs, threshold=%d",
        len(endpoint_specs), args.probe_interval, args.failure_threshold,
    )
    for ep in endpoint_specs:
        _logger.info("[Publisher]   %s", ep.base_url)

    # 构造 prober 和 publisher
    prober = HTTPEndpointProber(timeout_s=args.probe_timeout)
    endpoints_file = Path(args.endpoints_file) if args.endpoints_file else None

    publisher = EndpointPublisher(
        endpoint_specs,
        prober=prober,
        endpoints_file=endpoints_file,
        probe_interval_s=args.probe_interval,
        failure_threshold=args.failure_threshold,
    )

    # 启动长循环
    try:
        publisher.run_forever()
    except KeyboardInterrupt:
        _logger.info("[Publisher] 收到中断信号，退出")
        return 0

    return 0


if __name__ == "__main__":
    sys.exit(main())
