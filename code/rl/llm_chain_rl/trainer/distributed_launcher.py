"""多机分布式训练启动器。

通过 HTTP Worker Agent 接口在多台机器上启动 accelerate launch + DeepSpeed ZeRO-2 训练。
Orchestrator 向各节点的 Worker Agent 发送启动请求，无需 SSH 免密登录。
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from pathlib import Path
from typing import Dict, List, Optional

import httpx

from .grpo import GRPOConfig

_logger = logging.getLogger(__name__)

# DeepSpeed ZeRO-2 配置（内嵌，避免依赖外部文件）
_DS_ZERO2_CONFIG = {
    "bf16": {"enabled": True},
    "zero_optimization": {
        "stage": 2,
        "offload_optimizer": {"device": "none"},
        "allgather_partitions": True,
        "allgather_bucket_size": 5e8,
        "overlap_comm": True,
        "reduce_scatter": True,
        "reduce_bucket_size": 5e8,
        "contiguous_gradients": True,
    },
    "gradient_accumulation_steps": "auto",
    "gradient_clipping": "auto",
    "train_batch_size": "auto",
    "train_micro_batch_size_per_gpu": "auto",
    "wall_clock_breakdown": False,
}


def _build_train_args(cfg: GRPOConfig) -> List[str]:
    """构建训练命令行参数列表。"""
    train_args = [
        "--data", cfg.data_path,
        "--output", cfg.output_dir,
        "--model", cfg.model_path,
        "--lr", str(cfg.lr),
        "--epochs", str(cfg.epochs),
        "--batch-size", str(cfg.batch_size),
        "--max-len", str(cfg.max_len),
        "--lora-rank", str(cfg.lora_rank),
        "--lora-alpha", str(cfg.lora_alpha),
        "--lora-target", cfg.lora_target,
        "--kl-beta", str(cfg.kl_beta),
        "--clip-eps", str(cfg.clip_eps),
        "--min-group-size", str(cfg.min_group_size),
        "--grad-accum", str(cfg.grad_accum_steps),
        "--max-grad-norm", str(cfg.max_grad_norm),
        "--seed", str(cfg.seed),
    ]
    if cfg.init_adapter_path:
        train_args.extend(["--init-adapter", cfg.init_adapter_path])
    return train_args


def _write_diagnosis_report(
    cfg: GRPOConfig,
    nodes: List[str],
    train_id: str,
    train_env: dict,
    gpus_per_node: int,
    master_port: int,
    agent_port: int,
    failed_nodes: List[str],
    error_details: Dict[str, str],
) -> str:
    """训练失败时写入诊断报告文件，方便事后排查。

    Returns:
        诊断报告文件路径
    """
    diag_dir = Path(cfg.output_dir) / ".train_launch"
    diag_dir.mkdir(parents=True, exist_ok=True)
    diag_file = diag_dir / f"train_diagnosis_{train_id}.txt"

    train_args = _build_train_args(cfg)

    lines = [
        "=" * 70,
        "训练失败诊断报告",
        "=" * 70,
        f"时间: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"训练 ID: {train_id}",
        f"节点列表: {nodes}",
        f"失败节点: {failed_nodes}",
        f"GPU/节点: {gpus_per_node}",
        f"Master: {nodes[0]}:{master_port}",
        f"CUDA_VISIBLE_DEVICES: {train_env.get('CUDA_VISIBLE_DEVICES', '(not set)')}",
        "",
        "--- 模型与数据 ---",
        f"model_path: {cfg.model_path}",
        f"data_path: {cfg.data_path}",
        f"output_dir: {cfg.output_dir}",
        f"init_adapter_path: {cfg.init_adapter_path}",
        "",
        "--- 启动命令 (每台节点执行) ---",
        f"python3 -m accelerate.commands.launch \\",
        f"  --num_machines {len(nodes)} \\",
        f"  --num_processes {len(nodes) * gpus_per_node} \\",
        f"  --main_process_ip {nodes[0]} \\",
        f"  --main_process_port {master_port} \\",
        f"  --machine_rank <RANK> \\",
        f"  --mixed_precision bf16 \\",
        f"  --use_deepspeed \\",
        f"  --deepspeed_multinode_launcher standard \\",
        f"  --deepspeed_config_file {cfg.output_dir}/.train_launch/ds_zero2.json \\",
        f"  -m llm_chain_rl.train_grpo \\",
        f"  {' '.join(train_args)}",
        "",
        "--- 各节点错误详情 ---",
    ]

    for node_ip, error_msg in error_details.items():
        lines.append(f"\n{'─' * 50}")
        lines.append(f"节点: {node_ip}")
        lines.append(f"{'─' * 50}")
        lines.append(error_msg if error_msg else "(无错误信息)")

    # 提示日志文件位置
    lines.append(f"\n{'=' * 70}")
    lines.append("各节点详细日志文件位于:")
    for node_ip in nodes:
        lines.append(
            f"  {node_ip}: {cfg.output_dir}/.train_launch/train_{train_id}_rank*_{node_ip}.log"
        )
    lines.append("(日志文件在各节点本地的共享盘路径下)")
    lines.append("=" * 70)

    content = "\n".join(lines)
    diag_file.write_text(content, encoding="utf-8")
    _logger.info("训练诊断报告已写入: %s", diag_file)
    return str(diag_file)


def launch_distributed_train(
    cfg: GRPOConfig,
    nodes: List[str],
    gpus_per_node: int = 8,
    master_port: int = 29500,
    agent_port: int = 8090,
    timeout: int = 3600,
    poll_interval: float = 10.0,
    train_gpu_ids: str = "",
) -> int:
    """通过 HTTP 通知各节点的 Worker Agent 启动分布式训练。

    无需 SSH 免密登录。每台节点需已运行 Worker Agent HTTP 服务。
    Orchestrator 向每台节点的 /train/launch 接口发送启动请求，
    然后轮询 /train/{train_id}/status 等待所有节点完成。

    Args:
        cfg: GRPO 训练配置
        nodes: 训练节点 IP 列表，第一个为 master
        gpus_per_node: 每台机器使用的 GPU 数
        master_port: 主节点通信端口
        agent_port: Worker Agent HTTP 服务端口
        timeout: 训练超时时间（秒）
        poll_interval: 轮询间隔（秒）
        train_gpu_ids: 训练使用的 GPU ID（逗号分隔，如 "4,5,6,7"）。
                       为空则使用全部 GPU。

    Returns:
        0 表示成功，非 0 表示失败
    """
    num_machines = len(nodes)
    master_ip = nodes[0]

    # 如果指定了 train_gpu_ids，覆盖 gpus_per_node
    train_env: dict = {}
    if train_gpu_ids:
        gpu_list = [g.strip() for g in train_gpu_ids.split(",") if g.strip()]
        gpus_per_node = len(gpu_list)
        train_env["CUDA_VISIBLE_DEVICES"] = ",".join(gpu_list)
        _logger.info("训练指定 GPU: %s (共 %d 张)", train_env["CUDA_VISIBLE_DEVICES"], gpus_per_node)

    num_processes = num_machines * gpus_per_node

    _logger.info(
        "HTTP 启动分布式训练: %d 机 x %d GPU = %d 进程, master=%s:%d",
        num_machines, gpus_per_node, num_processes, master_ip, master_port,
    )

    # 创建工作目录，写 DeepSpeed 配置到共享盘
    work_dir = Path(cfg.output_dir) / ".train_launch"
    work_dir.mkdir(parents=True, exist_ok=True)

    ds_config_path = str(work_dir / "ds_zero2.json")
    with open(ds_config_path, "w", encoding="utf-8") as f:
        json.dump(_DS_ZERO2_CONFIG, f, indent=2)

    # 构建训练参数
    train_args = _build_train_args(cfg)

    # 生成唯一训练 ID
    train_id = hashlib.md5(
        f"{cfg.output_dir}_{time.time()}".encode()
    ).hexdigest()[:12]

    _logger.info("训练 ID: %s", train_id)

    # 向每台节点发送启动请求
    launched_nodes: List[str] = []
    failed_launch: List[str] = []

    with httpx.Client(timeout=30.0) as client:
        for rank, node_ip in enumerate(nodes):
            url = f"http://{node_ip}:{agent_port}/train/launch"
            payload = {
                "train_id": train_id,
                "num_machines": num_machines,
                "num_processes": num_processes,
                "machine_rank": rank,
                "main_process_ip": master_ip,
                "main_process_port": master_port,
                "ds_config_path": ds_config_path,
                "train_module": "llm_chain_rl.train_grpo",
                "train_args": train_args,
                "env": train_env,
            }

            try:
                resp = client.post(url, json=payload)
                if resp.status_code == 200:
                    data = resp.json()
                    _logger.info(
                        "[rank %d] 节点 %s 启动成功: pid=%s status=%s",
                        rank, node_ip, data.get("pid"), data.get("status"),
                    )
                    launched_nodes.append(node_ip)
                else:
                    _logger.error(
                        "[rank %d] 节点 %s 启动失败: HTTP %d - %s",
                        rank, node_ip, resp.status_code, resp.text,
                    )
                    failed_launch.append(node_ip)
            except Exception as exc:
                _logger.error(
                    "[rank %d] 节点 %s 请求异常: %s", rank, node_ip, exc,
                )
                failed_launch.append(node_ip)

    if failed_launch:
        _logger.error(
            "部分节点启动失败 (%d/%d): %s，取消已启动的训练...",
            len(failed_launch), num_machines, failed_launch,
        )
        # 取消已启动的节点
        _cancel_train_on_nodes(launched_nodes, train_id, agent_port)
        return 1

    # 轮询等待所有节点完成
    _logger.info("所有 %d 个节点已启动，开始轮询状态...", num_machines)
    return _poll_train_status(
        nodes=nodes,
        train_id=train_id,
        agent_port=agent_port,
        timeout=timeout,
        poll_interval=poll_interval,
        cfg=cfg,
        train_env=train_env,
        gpus_per_node=gpus_per_node,
        master_port=master_port,
    )


def _poll_train_status(
    nodes: List[str],
    train_id: str,
    agent_port: int,
    timeout: int,
    poll_interval: float,
    cfg: Optional[GRPOConfig] = None,
    train_env: Optional[dict] = None,
    gpus_per_node: int = 8,
    master_port: int = 29500,
) -> int:
    """轮询所有节点的训练状态，直到全部完成或超时。"""
    deadline = time.time() + timeout
    completed: set = set()
    failed_nodes: List[str] = []
    error_details: Dict[str, str] = {}  # 节点 -> 错误详情

    with httpx.Client(timeout=15.0) as client:
        while time.time() < deadline:
            time.sleep(poll_interval)

            all_done = True
            for node_ip in nodes:
                if node_ip in completed:
                    continue

                url = f"http://{node_ip}:{agent_port}/train/{train_id}/status"
                try:
                    resp = client.get(url)
                    if resp.status_code != 200:
                        _logger.warning(
                            "节点 %s 状态查询失败: HTTP %d", node_ip, resp.status_code,
                        )
                        all_done = False
                        continue

                    data = resp.json()
                    status = data.get("status", "")

                    if status == "done":
                        _logger.info(
                            "节点 %s 训练完成 (%.1fs)",
                            node_ip, data.get("elapsed_s", 0),
                        )
                        completed.add(node_ip)
                    elif status == "failed":
                        error_msg = data.get("error", "")
                        _logger.error(
                            "节点 %s 训练失败: %s", node_ip, error_msg,
                        )
                        completed.add(node_ip)
                        failed_nodes.append(node_ip)
                        error_details[node_ip] = error_msg
                    elif status in ("running", "pending"):
                        all_done = False
                    else:
                        all_done = False

                except Exception as exc:
                    _logger.warning("节点 %s 状态查询异常: %s", node_ip, exc)
                    all_done = False

            if all_done or len(completed) == len(nodes):
                break

    # 超时检查
    not_completed = set(nodes) - completed
    if not_completed:
        _logger.error(
            "训练超时 (%ds)，以下节点未完成: %s", timeout, list(not_completed),
        )
        for node_ip in not_completed:
            error_details[node_ip] = f"训练超时 ({timeout}s)"
        # 取消超时节点
        _cancel_train_on_nodes(list(not_completed), train_id, agent_port)
        failed_nodes.extend(list(not_completed))

    if failed_nodes:
        _logger.error("训练失败节点: %s", failed_nodes)
        # 写入诊断报告
        if cfg:
            _write_diagnosis_report(
                cfg=cfg,
                nodes=nodes,
                train_id=train_id,
                train_env=train_env or {},
                gpus_per_node=gpus_per_node,
                master_port=master_port,
                agent_port=agent_port,
                failed_nodes=failed_nodes,
                error_details=error_details,
            )
        return 1

    _logger.info("HTTP 分布式训练全部完成")
    return 0


def _cancel_train_on_nodes(
    nodes: List[str], train_id: str, agent_port: int,
) -> None:
    """向指定节点发送取消训练请求。"""
    with httpx.Client(timeout=10.0) as client:
        for node_ip in nodes:
            url = f"http://{node_ip}:{agent_port}/train/{train_id}/cancel"
            try:
                resp = client.post(url)
                _logger.info(
                    "取消节点 %s 训练: HTTP %d", node_ip, resp.status_code,
                )
            except Exception as exc:
                _logger.warning("取消节点 %s 训练失败: %s", node_ip, exc)
