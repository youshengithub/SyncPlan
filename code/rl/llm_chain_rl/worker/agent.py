"""Worker Agent HTTP 服务端（需求 1）。

每台 GPU 节点运行一个常驻 Worker Agent HTTP 服务，Orchestrator 通过网络
远程下发和管理 rollout 任务。

功能：
- POST /tasks/submit：接收 RolloutSpec JSON，分配 GPU，异步启动 rollout 子进程
- GET /tasks/{task_id}/status：返回任务状态及元信息
- POST /tasks/{task_id}/cancel：终止对应子进程
- GET /health：返回节点状态
"""

from __future__ import annotations

import argparse
import asyncio
import enum
import logging
import os
import shutil
import signal
import subprocess
import sys
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from ..config import settings as _settings
from ..config.gpu_plan import register_node, unregister_node, heartbeat_node

_logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------
# 数据模型
# ---------------------------------------------------------------------


class TaskStatus(str, enum.Enum):
    PENDING = "pending"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    CANCELLED = "cancelled"


class SubmitRequest(BaseModel):
    """POST /tasks/submit 请求体，对应 RolloutSpec。"""
    run_id: str
    iteration: int
    episode_id: str
    episode_dir: str
    fixed_match: Dict[str, Any] = {}
    gpu: str = ""  # 指定使用的 GPU id（如 "0"），为空则由 Agent 自动分配
    inference_endpoints_file: str = ""
    env: Dict[str, str] = {}


class SubmitResponse(BaseModel):
    task_id: str
    status: str
    gpu_assigned: str
    message: str = ""


class TaskStatusResponse(BaseModel):
    task_id: str
    status: str
    pid: Optional[int] = None
    gpu_assigned: str = ""
    episode_dir: str = ""
    elapsed_s: float = 0.0
    error: str = ""
    created_at: float = 0.0
    started_at: float = 0.0
    finished_at: float = 0.0


class HealthResponse(BaseModel):
    hostname: str
    gpu_ids: List[int]
    gpu_available: int
    gpu_total: int
    tasks_running: int
    tasks_total: int
    shared_disk_free_gb: float
    uptime_s: float


# --- 分布式训练相关模型 ---

class TrainLaunchRequest(BaseModel):
    """POST /train/launch 请求体。"""
    train_id: str  # 唯一训练标识（由 orchestrator 生成）
    num_machines: int
    num_processes: int
    machine_rank: int  # 本节点的 rank
    main_process_ip: str
    main_process_port: int = 29500
    ds_config_path: str  # 共享盘上的 DeepSpeed 配置文件路径
    train_module: str = "llm_chain_rl.train_grpo"  # 训练模块
    train_args: List[str] = []  # 训练参数列表
    env: Dict[str, str] = {}  # 额外环境变量


class TrainLaunchResponse(BaseModel):
    train_id: str
    status: str
    pid: Optional[int] = None
    message: str = ""


class TrainStatusResponse(BaseModel):
    train_id: str
    status: str  # pending / running / done / failed
    pid: Optional[int] = None
    returncode: Optional[int] = None
    elapsed_s: float = 0.0
    error: str = ""


# ---------------------------------------------------------------------
# 任务管理器
# ---------------------------------------------------------------------


@dataclass
class TaskRecord:
    """内部任务记录。"""
    task_id: str
    spec: Dict[str, Any]
    status: TaskStatus = TaskStatus.PENDING
    gpu_assigned: str = ""
    pid: Optional[int] = None
    process: Optional[subprocess.Popen] = None
    created_at: float = field(default_factory=time.time)
    started_at: float = 0.0
    finished_at: float = 0.0
    error: str = ""


class GPUPool:
    """本地 GPU 资源池（保留用于训练等需要 GPU 的场景）。"""

    def __init__(self, gpu_ids: List[int]):
        self._all_gpus: List[int] = list(gpu_ids)
        self._available: Set[int] = set(gpu_ids)
        self._lock = asyncio.Lock()

    @property
    def total(self) -> int:
        return len(self._all_gpus)

    @property
    def available(self) -> int:
        return len(self._available)

    async def acquire(self, preferred: Optional[int] = None) -> Optional[int]:
        """获取一个可用 GPU，返回 gpu_id；无可用则返回 None。"""
        async with self._lock:
            if preferred is not None and preferred in self._available:
                self._available.discard(preferred)
                return preferred
            if self._available:
                gpu_id = min(self._available)
                self._available.discard(gpu_id)
                return gpu_id
            return None

    async def release(self, gpu_id: int) -> None:
        """释放 GPU。"""
        async with self._lock:
            if gpu_id in self._all_gpus:
                self._available.add(gpu_id)


class ConcurrencyPool:
    """并发控制池：限制同时运行的 rollout 任务数量。

    v103 游戏模拟器不需要 GPU，只需连接 vLLM 推理服务，
    因此用并发数（而非 GPU 独占）来控制资源。
    """

    def __init__(self, max_concurrent: int = 80):
        self._max_concurrent = max_concurrent
        self._running = 0
        self._lock = asyncio.Lock()

    @property
    def max_concurrent(self) -> int:
        return self._max_concurrent

    @property
    def available(self) -> int:
        return self._max_concurrent - self._running

    @property
    def running(self) -> int:
        return self._running

    async def acquire(self) -> bool:
        """尝试获取一个并发槽位，成功返回 True。"""
        async with self._lock:
            if self._running < self._max_concurrent:
                self._running += 1
                return True
            return False

    async def release(self) -> None:
        """释放一个并发槽位。"""
        async with self._lock:
            if self._running > 0:
                self._running -= 1


class TaskManager:
    """管理所有任务的生命周期。"""

    def __init__(self, gpu_pool: GPUPool, shared_root: str = "", max_concurrent: int = 80):
        self._gpu_pool = gpu_pool
        self._concurrency_pool = ConcurrencyPool(max_concurrent)
        self._tasks: Dict[str, TaskRecord] = {}
        self._shared_root = shared_root
        self._monitor_task: Optional[asyncio.Task] = None

    @property
    def gpu_pool(self) -> GPUPool:
        return self._gpu_pool

    @property
    def concurrency_pool(self) -> ConcurrencyPool:
        return self._concurrency_pool

    @property
    def tasks(self) -> Dict[str, TaskRecord]:
        return self._tasks

    def running_count(self) -> int:
        return sum(1 for t in self._tasks.values() if t.status == TaskStatus.RUNNING)

    async def submit(self, spec: Dict[str, Any]) -> TaskRecord:
        """提交任务：检查并发限制，异步启动子进程。

        v103 游戏模拟器不需要 GPU，只需连接 vLLM 推理服务，
        因此使用并发数控制而非 GPU 独占。
        """
        # 检查并发限制
        acquired = await self._concurrency_pool.acquire()
        if not acquired:
            raise ResourceExhaustedError(
                f"已达最大并发数 {self._concurrency_pool.max_concurrent}，无法接受新任务"
            )

        # gpu 字段仅作为逻辑标识（用于日志/追踪），不做独占控制
        gpu_label = spec.get("gpu", "")

        task_id = str(uuid.uuid4())[:12]
        record = TaskRecord(
            task_id=task_id,
            spec=spec,
            status=TaskStatus.RUNNING,
            gpu_assigned=gpu_label,  # 仅作标识，不独占
            started_at=time.time(),
        )
        self._tasks[task_id] = record

        # 异步启动 rollout 子进程
        try:
            await self._start_process(record)
        except Exception as exc:
            record.status = TaskStatus.FAILED
            record.error = str(exc)
            record.finished_at = time.time()
            await self._concurrency_pool.release()
            _logger.error("[TaskManager] 启动子进程失败 task=%s: %s", task_id, exc)

        return record

    async def _start_process(self, record: TaskRecord) -> None:
        """启动 rollout 子进程。

        v103 不需要 GPU，不设置 CUDA_VISIBLE_DEVICES。
        """
        spec = record.spec
        episode_dir = spec.get("episode_dir", "")

        # 确保 episode_dir 存在
        Path(episode_dir).mkdir(parents=True, exist_ok=True)

        # 构造环境变量（不设置 CUDA_VISIBLE_DEVICES，v103 不需要 GPU）
        env = os.environ.copy()
        env.pop("CUDA_VISIBLE_DEVICES", None)  # 确保不限制 GPU
        env["LLM_CHAIN_RL_EPISODE_DIR"] = episode_dir
        env["LLM_CHAIN_RL_RUN_ID"] = spec.get("run_id", "")
        env["LLM_CHAIN_RL_ITERATION"] = str(spec.get("iteration", 0))
        env["LLM_CHAIN_RL_EPISODE_ID"] = spec.get("episode_id", "")

        # 从 config.yaml/settings 注入 rollout 默认配置；显式环境变量仍优先。
        env.setdefault("LLM_CHAIN_RL_ROLLOUT_MODULE", _settings.ROLLOUT_MODULE)
        env.setdefault("LLM_CHAIN_RL_ABS_GRPO_PATH", _settings.ABS_GRPO_PATH)
        env.setdefault("LLM_PLANNER_PYTHON", _settings.LLM_PLANNER_PYTHON)
        env.setdefault("LLM_CHAIN_RL_ABS_DIR", _settings.ABS_GRPO_ABS_DIR)
        env.setdefault("LLM_CHAIN_RL_ABS_GRPO_EVENTS", str(_settings.ABS_GRPO_EVENTS))
        env.setdefault("LLM_CHAIN_RL_ABS_GRPO_GENERATIONS", str(_settings.ABS_GRPO_GENERATIONS))
        env.setdefault("LLM_CHAIN_RL_RANDOM_START_MIN", str(_settings.ABS_GRPO_RANDOM_START_MIN))
        env.setdefault("LLM_CHAIN_RL_RANDOM_START_MAX", str(_settings.ABS_GRPO_RANDOM_START_MAX))
        env.setdefault("LLM_CHAIN_RL_EVENT_WAIT_FRAMES", str(_settings.ABS_GRPO_EVENT_WAIT_FRAMES))
        env.setdefault("LLM_CHAIN_RL_ROLLOUT_MAX_EVENT_FRAMES", str(_settings.ABS_GRPO_ROLLOUT_MAX_EVENT_FRAMES))
        env.setdefault("LLM_CHAIN_RL_PROXY_PORT_BASE", str(_settings.ABS_GRPO_PROXY_PORT_BASE))
        env.setdefault("LLM_CHAIN_RL_ALLOWED_EVENT_TYPES", _settings.ABS_GRPO_ALLOWED_EVENT_TYPES)
        env.setdefault("LLM_CHAIN_RL_SERVER_IP", _settings.ABS_GRPO_SERVER_IP)
        env.setdefault("LLM_CHAIN_RL_LLM_URL", _settings.ABS_GRPO_LLM_URL)
        env.setdefault("RULE_GEN_LLM_MODEL", _settings.RULE_GEN_LLM_MODEL)
        env.setdefault("RULE_GEN_LLM_TEMPERATURE", str(_settings.RULE_GEN_LLM_TEMPERATURE))
        env.setdefault("RULE_GEN_LLM_MAX_TOKENS", str(_settings.RULE_GEN_LLM_MAX_TOKENS))

        if spec.get("inference_endpoints_file"):
            env["LLM_CHAIN_RL_ENDPOINTS_FILE"] = spec["inference_endpoints_file"]

        # 合并用户自定义环境变量
        user_env = spec.get("env", {})
        if isinstance(user_env, dict):
            env.update(user_env)

        # 构造 rollout 命令
        # 通过环境变量选择 rollout 模块：
        #   LLM_CHAIN_RL_ROLLOUT_MODULE=llm_chain_rl.worker.rollout_real  (真实游戏，默认)
        #   LLM_CHAIN_RL_ROLLOUT_MODULE=llm_chain_rl.worker.rollout_stub  (管线测试)
        rollout_module = env.get("LLM_CHAIN_RL_ROLLOUT_MODULE", _settings.ROLLOUT_MODULE)
        cmd = [
            sys.executable, "-m", rollout_module,
            "--episode-dir", episode_dir,
            "--run-id", spec.get("run_id", ""),
            "--iteration", str(spec.get("iteration", 0)),
            "--episode-id", spec.get("episode_id", ""),
        ]

        _logger.info(
            "[TaskManager] 启动 rollout task=%s episode_dir=%s (concurrent=%d/%d)",
            record.task_id, episode_dir,
            self._concurrency_pool.running, self._concurrency_pool.max_concurrent,
        )

        process = subprocess.Popen(
            cmd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            preexec_fn=os.setsid,  # 新进程组，便于 kill
        )
        record.process = process
        record.pid = process.pid

    async def get_status(self, task_id: str) -> Optional[TaskRecord]:
        record = self._tasks.get(task_id)
        if record is None:
            return None
        # 如果任务还在运行，检查进程状态和 flag 文件
        if record.status == TaskStatus.RUNNING:
            await self._check_task_completion(record)
        return record

    async def cancel(self, task_id: str) -> Optional[TaskRecord]:
        record = self._tasks.get(task_id)
        if record is None:
            return None
        if record.status not in (TaskStatus.RUNNING, TaskStatus.PENDING):
            return record

        # 发送 SIGTERM
        if record.process and record.process.poll() is None:
            try:
                os.killpg(os.getpgid(record.process.pid), signal.SIGTERM)
                # 等待 5 秒
                try:
                    record.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    # 强制 SIGKILL
                    os.killpg(os.getpgid(record.process.pid), signal.SIGKILL)
                    record.process.wait(timeout=3)
            except (ProcessLookupError, OSError) as exc:
                _logger.warning("[TaskManager] kill 进程失败 task=%s: %s", task_id, exc)

        record.status = TaskStatus.CANCELLED
        record.finished_at = time.time()

        # 释放并发槽位
        await self._concurrency_pool.release()

        return record

    async def _check_task_completion(self, record: TaskRecord) -> None:
        """检查任务是否完成（通过进程退出码 + flag 文件）。"""
        # 检查进程是否已退出
        if record.process and record.process.poll() is not None:
            episode_dir = Path(record.spec.get("episode_dir", ""))
            done_flag = episode_dir / "done.flag"
            failed_flag = episode_dir / "failed.flag"

            if done_flag.is_file():
                record.status = TaskStatus.DONE
            elif failed_flag.is_file():
                record.status = TaskStatus.FAILED
                # 尝试读取失败原因
                reason_file = episode_dir / "failure_reason.txt"
                if reason_file.is_file():
                    try:
                        record.error = reason_file.read_text(encoding="utf-8").strip()[:500]
                    except Exception:
                        pass
            else:
                # 进程退出但没有 flag → 视为失败
                rc = record.process.returncode
                record.status = TaskStatus.FAILED
                record.error = f"进程退出码={rc}，但未写出 done.flag/failed.flag"

            record.finished_at = time.time()
            # 释放并发槽位
            await self._concurrency_pool.release()
        else:
            # 进程仍在运行，也检查 flag 文件（子进程可能已写出 flag 但尚未退出）
            episode_dir = Path(record.spec.get("episode_dir", ""))
            done_flag = episode_dir / "done.flag"
            failed_flag = episode_dir / "failed.flag"
            if done_flag.is_file():
                record.status = TaskStatus.DONE
                record.finished_at = time.time()
                await self._concurrency_pool.release()
            elif failed_flag.is_file():
                record.status = TaskStatus.FAILED
                record.finished_at = time.time()
                reason_file = episode_dir / "failure_reason.txt"
                if reason_file.is_file():
                    try:
                        record.error = reason_file.read_text(encoding="utf-8").strip()[:500]
                    except Exception:
                        pass
                await self._concurrency_pool.release()

    async def monitor_loop(self, interval: float = 5.0) -> None:
        """后台监控循环：定期检查所有运行中任务的状态。"""
        while True:
            try:
                running_tasks = [
                    t for t in self._tasks.values()
                    if t.status == TaskStatus.RUNNING
                ]
                for record in running_tasks:
                    await self._check_task_completion(record)
            except Exception as exc:
                _logger.warning("[TaskManager] monitor_loop error: %s", exc)
            await asyncio.sleep(interval)

    async def graceful_shutdown(self, timeout: float = 30.0) -> None:
        """优雅关闭：等待运行中任务完成或超时后强制终止。"""
        running = [t for t in self._tasks.values() if t.status == TaskStatus.RUNNING]
        if not running:
            return

        _logger.info("[TaskManager] 等待 %d 个运行中任务完成（超时 %.0fs）...", len(running), timeout)
        deadline = time.time() + timeout

        while time.time() < deadline:
            still_running = [
                t for t in self._tasks.values()
                if t.status == TaskStatus.RUNNING and t.process and t.process.poll() is None
            ]
            if not still_running:
                break
            await asyncio.sleep(1.0)

        # 超时后强制终止
        for record in self._tasks.values():
            if record.status == TaskStatus.RUNNING and record.process and record.process.poll() is None:
                _logger.warning("[TaskManager] 强制终止 task=%s pid=%s", record.task_id, record.pid)
                try:
                    os.killpg(os.getpgid(record.process.pid), signal.SIGKILL)
                except (ProcessLookupError, OSError):
                    pass


class ResourceExhaustedError(Exception):
    pass


# ---------------------------------------------------------------------
# 训练进程管理器
# ---------------------------------------------------------------------


@dataclass
class TrainRecord:
    """训练任务记录。"""
    train_id: str
    machine_rank: int
    status: TaskStatus = TaskStatus.PENDING
    pid: Optional[int] = None
    process: Optional[subprocess.Popen] = None
    returncode: Optional[int] = None
    started_at: float = 0.0
    finished_at: float = 0.0
    error: str = ""
    log_file: str = ""
    _log_fh: Any = field(default=None, repr=False)


class TrainManager:
    """管理本节点上的分布式训练进程。"""

    def __init__(self):
        self._records: Dict[str, TrainRecord] = {}

    def get(self, train_id: str) -> Optional[TrainRecord]:
        record = self._records.get(train_id)
        if record and record.status == TaskStatus.RUNNING:
            self._check_completion(record)
        return record

    def launch(self, req: TrainLaunchRequest) -> TrainRecord:
        """启动 accelerate launch 训练进程。"""
        # 如果已有同 train_id 的任务，先检查状态
        if req.train_id in self._records:
            existing = self._records[req.train_id]
            if existing.status == TaskStatus.RUNNING:
                return existing  # 已在运行，幂等返回

        record = TrainRecord(
            train_id=req.train_id,
            machine_rank=req.machine_rank,
        )
        self._records[req.train_id] = record

        try:
            self._start_train_process(record, req)
        except Exception as exc:
            record.status = TaskStatus.FAILED
            record.error = str(exc)
            record.finished_at = time.time()
            _logger.error("[TrainManager] 启动训练进程失败 train_id=%s: %s", req.train_id, exc)

        return record

    def _start_train_process(self, record: TrainRecord, req: TrainLaunchRequest) -> None:
        """构造并启动 accelerate launch 命令。"""
        cmd = [
            sys.executable, "-m", "accelerate.commands.launch",
            "--num_machines", str(req.num_machines),
            "--num_processes", str(req.num_processes),
            "--main_process_ip", req.main_process_ip,
            "--main_process_port", str(req.main_process_port),
            "--machine_rank", str(req.machine_rank),
            "--mixed_precision", "bf16",
            "--use_deepspeed",
            "--deepspeed_multinode_launcher", "standard",
            "--deepspeed_config_file", req.ds_config_path,
            "-m", req.train_module,
        ] + req.train_args

        env = os.environ.copy()
        env["ACCELERATE_USE_DEEPSPEED"] = "true"
        # 启用 PyTorch Elastic traceback，方便诊断崩溃原因
        env["TORCH_SHOW_CPP_STACKTRACES"] = "1"
        env["TORCHELASTIC_ERROR_FILE"] = "/tmp/torchelastic_error_{}.json".format(req.train_id)
        # 合并用户自定义环境变量（可能包含 CUDA_VISIBLE_DEVICES 指定训练 GPU）
        if req.env:
            env.update(req.env)
        # 如果请求中未指定 CUDA_VISIBLE_DEVICES，则移除限制让 accelerate/deepspeed 管理
        if "CUDA_VISIBLE_DEVICES" not in (req.env or {}):
            env.pop("CUDA_VISIBLE_DEVICES", None)

        _logger.info(
            "[TrainManager] 启动训练 train_id=%s rank=%d cmd=%s",
            req.train_id, req.machine_rank, " ".join(cmd),
        )

        # 将训练进程输出写到日志文件，方便事后诊断
        log_dir = Path(self._get_train_log_dir(req))
        log_dir.mkdir(parents=True, exist_ok=True)
        import socket
        hostname = socket.gethostname()
        log_file = log_dir / f"train_{req.train_id}_rank{req.machine_rank}_{hostname}.log"
        record.log_file = str(log_file)

        # 写入启动信息头
        with open(log_file, "w", encoding="utf-8") as f:
            f.write(f"=== 训练进程日志 ===\n")
            f.write(f"train_id: {req.train_id}\n")
            f.write(f"machine_rank: {req.machine_rank}\n")
            f.write(f"hostname: {hostname}\n")
            f.write(f"started_at: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"cmd: {' '.join(cmd)}\n")
            cuda_devs = env.get('CUDA_VISIBLE_DEVICES', '(not set)')
            f.write(f"CUDA_VISIBLE_DEVICES: {cuda_devs}\n")
            f.write(f"{'=' * 60}\n\n")

        record._log_fh = open(log_file, "a", encoding="utf-8")

        process = subprocess.Popen(
            cmd,
            env=env,
            stdout=record._log_fh,
            stderr=subprocess.STDOUT,
            preexec_fn=os.setsid,
        )
        record.process = process
        record.pid = process.pid
        record.status = TaskStatus.RUNNING
        record.started_at = time.time()

    def _get_train_log_dir(self, req: TrainLaunchRequest) -> str:
        """从训练参数中提取 output_dir，用于存放训练日志。"""
        # 从 train_args 中找 --output 参数
        args = req.train_args
        for i, arg in enumerate(args):
            if arg == "--output" and i + 1 < len(args):
                return str(Path(args[i + 1]) / ".train_launch")
        # fallback: 使用 /tmp
        return f"/tmp/train_logs/{req.train_id}"

    def _check_completion(self, record: TrainRecord) -> None:
        """检查训练进程是否已退出。"""
        if record.process and record.process.poll() is not None:
            record.returncode = record.process.returncode
            record.finished_at = time.time()

            # 关闭日志文件句柄
            if record._log_fh:
                try:
                    record._log_fh.close()
                except Exception:
                    pass
                record._log_fh = None

            if record.returncode == 0:
                record.status = TaskStatus.DONE
            else:
                record.status = TaskStatus.FAILED
                # 从日志文件中读取最后 30 行作为错误信息
                try:
                    log_file = getattr(record, 'log_file', '')
                    if log_file and Path(log_file).is_file():
                        with open(log_file, "r", encoding="utf-8") as f:
                            lines = f.readlines()
                        record.error = "".join(lines[-30:])  # 最后 30 行
                    else:
                        record.error = f"进程退出码={record.returncode}"
                except Exception:
                    record.error = f"进程退出码={record.returncode}"

    def cancel(self, train_id: str) -> Optional[TrainRecord]:
        """取消训练进程。"""
        record = self._records.get(train_id)
        if record is None:
            return None
        if record.status != TaskStatus.RUNNING:
            return record
        if record.process and record.process.poll() is None:
            try:
                os.killpg(os.getpgid(record.process.pid), signal.SIGTERM)
                try:
                    record.process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(os.getpgid(record.process.pid), signal.SIGKILL)
                    record.process.wait(timeout=5)
            except (ProcessLookupError, OSError) as exc:
                _logger.warning("[TrainManager] kill 训练进程失败: %s", exc)
        record.status = TaskStatus.CANCELLED
        record.finished_at = time.time()
        return record


# ---------------------------------------------------------------------
# FastAPI 应用
# ---------------------------------------------------------------------

_start_time: float = time.time()
_task_manager: Optional[TaskManager] = None
_train_manager: Optional[TrainManager] = None
_gpu_ids: List[int] = []
_shared_root: str = ""
_agent_port: int = 8090

app = FastAPI(title="LLM Chain RL Worker Agent", version="1.0.0")


@app.on_event("startup")
async def _startup():
    global _task_manager, _train_manager
    if _task_manager is None:
        # 由 CLI 入口设置，此处为 fallback
        _task_manager = TaskManager(GPUPool(_gpu_ids or [0]))
    if _train_manager is None:
        _train_manager = TrainManager()
    # 启动后台监控
    asyncio.create_task(_task_manager.monitor_loop())
    # 启动节点注册和心跳
    asyncio.create_task(_node_register_and_heartbeat())


@app.post("/tasks/submit", response_model=SubmitResponse)
async def submit_task(req: SubmitRequest):
    """接收 RolloutSpec，分配 GPU，异步启动 rollout 子进程。"""
    assert _task_manager is not None

    try:
        record = await _task_manager.submit(req.model_dump())
    except ResourceExhaustedError as exc:
        raise HTTPException(status_code=503, detail=str(exc))

    return SubmitResponse(
        task_id=record.task_id,
        status=record.status.value,
        gpu_assigned=record.gpu_assigned,
        message="accepted" if record.status == TaskStatus.RUNNING else record.error,
    )


@app.get("/tasks/{task_id}/status", response_model=TaskStatusResponse)
async def get_task_status(task_id: str):
    """查询任务状态。"""
    assert _task_manager is not None

    record = await _task_manager.get_status(task_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"task {task_id} not found")

    elapsed = 0.0
    if record.started_at > 0:
        end = record.finished_at if record.finished_at > 0 else time.time()
        elapsed = end - record.started_at

    return TaskStatusResponse(
        task_id=record.task_id,
        status=record.status.value,
        pid=record.pid,
        gpu_assigned=record.gpu_assigned,
        episode_dir=record.spec.get("episode_dir", ""),
        elapsed_s=round(elapsed, 2),
        error=record.error,
        created_at=record.created_at,
        started_at=record.started_at,
        finished_at=record.finished_at,
    )


@app.post("/tasks/{task_id}/cancel")
async def cancel_task(task_id: str):
    """取消任务。"""
    assert _task_manager is not None

    record = await _task_manager.cancel(task_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"task {task_id} not found")

    return {"task_id": task_id, "status": record.status.value, "message": "cancelled"}


# ---------------------------------------------------------------------
# 分布式训练接口
# ---------------------------------------------------------------------


@app.post("/train/launch", response_model=TrainLaunchResponse)
async def train_launch(req: TrainLaunchRequest):
    """接收训练启动请求，启动本节点的 accelerate 训练进程。"""
    assert _train_manager is not None

    record = _train_manager.launch(req)
    return TrainLaunchResponse(
        train_id=record.train_id,
        status=record.status.value,
        pid=record.pid,
        message="launched" if record.status == TaskStatus.RUNNING else record.error,
    )


@app.get("/train/{train_id}/status", response_model=TrainStatusResponse)
async def train_status(train_id: str):
    """查询训练任务状态。"""
    assert _train_manager is not None

    record = _train_manager.get(train_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"train {train_id} not found")

    elapsed = 0.0
    if record.started_at > 0:
        end = record.finished_at if record.finished_at > 0 else time.time()
        elapsed = end - record.started_at

    return TrainStatusResponse(
        train_id=record.train_id,
        status=record.status.value,
        pid=record.pid,
        returncode=record.returncode,
        elapsed_s=round(elapsed, 2),
        error=record.error,
    )


@app.post("/train/{train_id}/cancel")
async def train_cancel(train_id: str):
    """取消训练任务。"""
    assert _train_manager is not None

    record = _train_manager.cancel(train_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"train {train_id} not found")

    return {"train_id": train_id, "status": record.status.value, "message": "cancelled"}


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """返回节点健康状态。"""
    assert _task_manager is not None
    import socket

    # 计算共享盘可用空间
    shared_disk_free_gb = 0.0
    try:
        if _shared_root and Path(_shared_root).is_dir():
            usage = shutil.disk_usage(_shared_root)
            shared_disk_free_gb = round(usage.free / (1024 ** 3), 2)
    except Exception:
        pass

    return HealthResponse(
        hostname=socket.gethostname(),
        gpu_ids=_gpu_ids,
        gpu_available=_task_manager.concurrency_pool.available,
        gpu_total=_task_manager.concurrency_pool.max_concurrent,
        tasks_running=_task_manager.running_count(),
        tasks_total=len(_task_manager.tasks),
        shared_disk_free_gb=shared_disk_free_gb,
        uptime_s=round(time.time() - _start_time, 2),
    )


# ---------------------------------------------------------------------
# CLI 入口
# ---------------------------------------------------------------------


def _parse_gpu_ids(gpu_ids_str: str) -> List[int]:
    """解析 GPU ID 字符串，如 '0,1,2,3,4,5,6,7' 或 '0-7'。"""
    ids: List[int] = []
    for part in gpu_ids_str.split(","):
        part = part.strip()
        if "-" in part:
            start, end = part.split("-", 1)
            ids.extend(range(int(start), int(end) + 1))
        else:
            ids.append(int(part))
    return sorted(set(ids))


def main(argv: Optional[List[str]] = None) -> None:
    """CLI 入口点。"""
    import uvicorn

    parser = argparse.ArgumentParser(description="LLM Chain RL Worker Agent")
    parser.add_argument("--port", type=int, default=8090, help="监听端口（默认 8090）")
    parser.add_argument("--host", default="0.0.0.0", help="监听地址（默认 0.0.0.0）")
    parser.add_argument(
        "--gpu-ids", default="0,1,2,3,4,5,6,7",
        help="可用 GPU ID 列表，如 '0,1,2,3,4,5,6,7' 或 '0-7'（默认 0-7）",
    )
    parser.add_argument(
        "--shared-root", default="",
        help="共享盘根路径（用于健康检查报告磁盘空间）",
    )
    parser.add_argument(
        "--max-concurrent", type=int, default=80,
        help="最大并发 rollout 任务数（v103 不需要 GPU，默认 80）",
    )
    parser.add_argument("--log-level", default="INFO", help="日志级别")

    args = parser.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="[%(asctime)s] %(levelname)s %(name)s: %(message)s",
    )

    global _gpu_ids, _task_manager, _train_manager, _shared_root, _start_time, _agent_port
    _start_time = time.time()
    _gpu_ids = _parse_gpu_ids(args.gpu_ids)
    _agent_port = args.port
    _shared_root = args.shared_root or os.environ.get(
        "LLM_CHAIN_RL_SHARED_ROOT", "/path/to/workspace"
    )
    _task_manager = TaskManager(
        GPUPool(_gpu_ids),
        shared_root=_shared_root,
        max_concurrent=args.max_concurrent,
    )
    _train_manager = TrainManager()

    _logger.info(
        "[WorkerAgent] 启动 host=%s port=%d gpu_ids=%s max_concurrent=%d shared_root=%s",
        args.host, args.port, _gpu_ids, args.max_concurrent, _shared_root,
    )

    # 注册优雅关闭
    loop = asyncio.new_event_loop()

    def _shutdown_handler(signum, frame):
        _logger.warning("[WorkerAgent] 收到信号 %s，开始优雅关闭...", signum)
        loop.create_task(_task_manager.graceful_shutdown(timeout=30.0))
        # uvicorn 会自行处理 shutdown

    signal.signal(signal.SIGTERM, _shutdown_handler)
    signal.signal(signal.SIGINT, _shutdown_handler)

    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        log_level=args.log_level.lower(),
    )


# ---------------------------------------------------------------------
# 节点注册与心跳
# ---------------------------------------------------------------------

# 心跳间隔（秒）
_HEARTBEAT_INTERVAL_S = 60

# 本机 IP 缓存
_local_ip: str = ""


def _get_local_ip() -> str:
    """获取本机 IP 地址（用于注册）。

    优先通过 UDP 连接内网地址探测出口 IP（不实际发送数据），
    设置超时避免在无外网环境下阻塞。
    """
    global _local_ip
    if _local_ip:
        return _local_ip

    import socket
    from ..config.settings import MASTER_NODE

    # 尝试的目标地址列表：优先内网主节点，再尝试内网网关，最后外网
    targets = []
    if MASTER_NODE:
        targets.append((MASTER_NODE, 8090))
    targets.extend([
        ("10.0.0.1", 80),      # 常见内网网关
        ("8.8.8.8", 80),       # 外网 fallback
    ])

    for target_host, target_port in targets:
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.settimeout(2)  # 2秒超时，避免阻塞
            s.connect((target_host, target_port))
            _local_ip = s.getsockname()[0]
            s.close()
            # 排除 127.x.x.x
            if not _local_ip.startswith("127."):
                return _local_ip
        except Exception:
            continue

    # 所有方式都失败，使用 hostname 解析
    try:
        _local_ip = socket.gethostbyname(socket.gethostname())
    except Exception:
        _local_ip = "127.0.0.1"

    return _local_ip


async def _node_register_and_heartbeat() -> None:
    """后台任务：启动时注册节点，然后定期发送心跳。"""
    import socket

    # 等待一小段时间确保服务完全启动
    await asyncio.sleep(2)

    local_ip = _get_local_ip()
    hostname = socket.gethostname()

    _logger.info("[WorkerAgent] 节点注册: ip=%s hostname=%s gpus=%s", local_ip, hostname, _gpu_ids)

    # 执行注册
    try:
        register_node(
            host=local_ip,
            gpu_ids=_gpu_ids,
            port=_agent_port,
            hostname=hostname,
            shared_root=_shared_root,
        )
    except Exception as exc:
        _logger.error("[WorkerAgent] 节点注册失败: %s", exc)

    # 定期心跳
    while True:
        await asyncio.sleep(_HEARTBEAT_INTERVAL_S)
        try:
            heartbeat_node(host=local_ip, shared_root=_shared_root)
        except Exception as exc:
            _logger.warning("[WorkerAgent] 心跳更新失败: %s", exc)


if __name__ == "__main__":
    main()
