"""Orchestrator state machine main loop (Requirement 7).

State transitions per iteration:

    INIT -> ROLLOUT -> REWARD -> TRAIN -> HOTSWAP -> INIT (next iter)

Each stage writes ``state.json`` to the shared disk, supports stage-level
retry up to ``ORCH_STAGE_MAX_RETRIES``, and exits to ``FAILED`` terminal
state on exhaustion. SIGINT/SIGTERM triggers graceful stop; ``--resume``
re-enters from the saved ``state.json``.

External actions (rollout launch, hotswap HTTP, endpoint probe) are
delegated to abstract interfaces; this loop only orchestrates them.
"""

from __future__ import annotations

import argparse
import enum
import json
import logging
import os
import signal
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from ..config import settings as _settings
from ..config.gpu_plan import NodeSlot, parse_gpu_plan, get_registered_nodes
from ..inference.endpoints import EndpointPublisher
from ..inference.hotswap import HotSwapClient, VLLMHotSwapClient, rolling_hotswap
from ..launcher.http_backend import HTTPLauncherBackend, build_rollout_specs
from ..launcher.launcher import LauncherBackend, RolloutLauncher, RolloutSpec
from ..reward.runner import run_reward_phase
from ..trainer.to_grpo_dataset import convert as _convert_to_grpo
from ..trainer.grpo import GRPOConfig
from ..trainer.distributed_launcher import launch_distributed_train
from ..utils.atomic import atomic_write_json, atomic_write_text
from ..utils.host_guard import assert_shared_disk_available, check_hostname_or_warn
from ..utils.paths import (
    checkpoints_dir,
    endpoints_file,
    iter_dir,
    latest_flag,
    manifest_file,
    reward_dir,
    run_dir,
    state_file,
    tb_dir,
)
from .iteration import (
    init_iteration,
    is_ready_for_reward,
    scan_episode_flags,
)

_logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------
# State
# ---------------------------------------------------------------------


class Stage(str, enum.Enum):
    INIT = "INIT"
    ROLLOUT = "ROLLOUT"
    REWARD = "REWARD"
    TRAIN = "TRAIN"
    HOTSWAP = "HOTSWAP"
    DONE = "DONE"
    FAILED = "FAILED"


@dataclass
class IterState:
    run_id: str = ""
    iteration: int = 0
    stage: str = Stage.INIT.value
    stage_attempt: int = 0
    started_at: float = 0.0
    updated_at: float = 0.0
    metrics: Dict[str, Any] = field(default_factory=dict)
    last_error: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _save_state(run_id: str, k: int, st: IterState) -> None:
    st.updated_at = time.time()
    atomic_write_json(state_file(run_id, k), st.to_dict())


def _load_state(run_id: str, k: int) -> Optional[IterState]:
    p = state_file(run_id, k)
    if not p.is_file():
        return None
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
        return IterState(**{k_: v for k_, v in raw.items()
                            if k_ in IterState.__dataclass_fields__})
    except Exception as exc:
        _logger.warning("[orchestrator] load_state failed: %s", exc)
        return None


# ---------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------


@dataclass
class OrchestratorConfig:
    run_id: str
    total_iters: int = 1
    episodes_per_iter: int = 80
    gpu_plan: str = ""
    config_path: Optional[str] = None
    resume: bool = False
    actor_checkpoint: str = "/path/to/workspace/runs/sftv3_merged_qwen25_7b"
    fixed_match_cfg_path: Optional[str] = None
    base_model_path: str = "/path/to/models/Qwen2.5-7B-Instruct"
    lora_init_path: str = "/path/to/workspace/runs/sftv3_merged_qwen25_7b"
    skip_to_train: str = ""  # 指定已有的 grpo_data.jsonl 路径，跳过 rollout+reward 直接训练


class Orchestrator:
    """状态机驱动 ``rollout -> reward -> train -> hotswap`` 闭环。"""

    def __init__(
        self,
        cfg: OrchestratorConfig,
        *,
        launcher: Optional[RolloutLauncher] = None,
        launcher_backend: Optional[LauncherBackend] = None,
        hotswap_client: Optional[HotSwapClient] = None,
        endpoint_publisher: Optional[EndpointPublisher] = None,
    ) -> None:
        self.cfg = cfg
        self._stop = False

        self._launcher = launcher or RolloutLauncher(backend=launcher_backend)
        self._hotswap = hotswap_client
        self._publisher = endpoint_publisher

        # signal handlers
        signal.signal(signal.SIGINT, self._on_signal)
        signal.signal(signal.SIGTERM, self._on_signal)

    # --- signal -------------------------------------------------------

    def _on_signal(self, signum, frame) -> None:  # pragma: no cover
        _logger.warning("[orchestrator] received signal %s, requesting stop", signum)
        self._stop = True

    # --- main loop ----------------------------------------------------

    def run(self) -> int:
        check_hostname_or_warn()
        try:
            assert_shared_disk_available()
        except RuntimeError as exc:
            _logger.error("%s", exc)
            return 2

        for k in range(self.cfg.total_iters):
            if self._stop:
                _logger.warning("[orchestrator] graceful stop before iter=%d", k)
                return 130

            st = self._init_state(k)
            try:
                self._run_iteration(k, st)
            except _StageFailed as exc:
                st.stage = Stage.FAILED.value
                st.last_error = str(exc)
                _save_state(self.cfg.run_id, k, st)
                _logger.error("[orchestrator] iter=%d FAILED: %s", k, exc)
                return 3
        return 0

    # --- helpers ------------------------------------------------------

    def _init_state(self, k: int) -> IterState:
        if self.cfg.resume:
            existing = _load_state(self.cfg.run_id, k)
            if existing is not None:
                _logger.info("[orchestrator] resume iter=%d from stage=%s",
                             k, existing.stage)
                return existing
        st = IterState(
            run_id=self.cfg.run_id,
            iteration=k,
            stage=Stage.INIT.value,
            started_at=time.time(),
        )
        _save_state(self.cfg.run_id, k, st)
        return st

    def _run_iteration(self, k: int, st: IterState) -> None:
        # Record node health at iteration start
        self._record_node_health(k, "iter_start")

        # INIT
        self._with_retry(k, st, Stage.INIT, lambda: self._stage_init(k, st))

        # --skip-to-train 模式：跳过 rollout 和 reward，直接用已有数据训练
        if self.cfg.skip_to_train:
            _logger.info(
                "[orchestrator] --skip-to-train 模式: 跳过 ROLLOUT/REWARD，"
                "直接使用数据 %s", self.cfg.skip_to_train,
            )
            # 将指定的数据文件复制/链接到当前 iter 的 reward 目录
            self._prepare_skip_to_train_data(k)
        else:
            # ROLLOUT
            self._with_retry(k, st, Stage.ROLLOUT, lambda: self._stage_rollout(k, st))
            # REWARD
            self._with_retry(k, st, Stage.REWARD, lambda: self._stage_reward(k, st))

        # TRAIN
        self._with_retry(k, st, Stage.TRAIN, lambda: self._stage_train(k, st))
        # HOTSWAP
        self._with_retry(k, st, Stage.HOTSWAP, lambda: self._stage_hotswap(k, st))

        st.stage = Stage.DONE.value
        _save_state(self.cfg.run_id, k, st)
        self._write_manifest(k, st)

        # Record node health at iteration end
        self._record_node_health(k, "iter_end")

    def _with_retry(
        self,
        k: int,
        st: IterState,
        stage: Stage,
        fn: Callable[[], None],
    ) -> None:
        max_retries = _settings.ORCH_STAGE_MAX_RETRIES
        st.stage = stage.value
        st.stage_attempt = 0
        _save_state(self.cfg.run_id, k, st)

        last_exc: Optional[BaseException] = None
        for attempt in range(max_retries + 1):
            if self._stop:
                raise _StageFailed(f"stop requested at stage={stage.value}")
            st.stage_attempt = attempt
            _save_state(self.cfg.run_id, k, st)
            try:
                fn()
                return
            except Exception as exc:
                last_exc = exc
                _logger.warning(
                    "[orchestrator] iter=%d stage=%s attempt=%d failed: %s",
                    k, stage.value, attempt, exc,
                )
                st.last_error = f"{type(exc).__name__}: {exc}"
                _save_state(self.cfg.run_id, k, st)
        raise _StageFailed(
            f"stage={stage.value} exceeded retries ({max_retries+1}); "
            f"last_error={last_exc}"
        )

    # ------------------------------------------------------------------
    # Stages
    # ------------------------------------------------------------------

    def _stage_init(self, k: int, st: IterState) -> None:
        fixed_match: Dict[str, Any] = {}
        if self.cfg.fixed_match_cfg_path:
            try:
                fixed_match = json.loads(
                    Path(self.cfg.fixed_match_cfg_path).read_text(encoding="utf-8")
                )
            except Exception as exc:
                _logger.warning("[orchestrator] load fixed_match cfg failed: %s", exc)
                fixed_match = {}
        init_iteration(
            self.cfg.run_id, k,
            fixed_match_cfg=fixed_match,
            actor_checkpoint=self.cfg.actor_checkpoint,
        )

    def _stage_rollout(self, k: int, st: IterState) -> None:
        # 构造 RolloutSpec 列表并通过 HTTPLauncherBackend 下发
        nodes = self._get_healthy_nodes()
        if not nodes:
            raise _StageFailed("无可用健康节点，无法执行 rollout")

        # 获取推理端点文件路径
        ep_file = str(endpoints_file())

        specs = build_rollout_specs(
            run_id=self.cfg.run_id,
            iteration=k,
            episodes_per_iter=self.cfg.episodes_per_iter,
            nodes=nodes,
            inference_endpoints_file=ep_file,
            fixed_match=None,
        )

        if not specs:
            return

        # 一次性全部提交，Worker Agent 内部排队（每个 GPU 串行执行多个 episode）
        _logger.info(
            "[orchestrator] rollout 一次性提交 %d 个 episode 到 %d 个节点",
            len(specs), len(nodes),
        )

        try:
            handles = self._launcher.launch_many(specs)
            st.metrics["rollout_submitted"] = len(handles)
        except NotImplementedError:
            _logger.warning(
                "[orchestrator] LauncherBackend not implemented; "
                "falling back to polling episodes/ for externally-launched workers."
            )
        except Exception as exc:
            _logger.warning(
                "[orchestrator] launch_many 部分失败: %s", exc
            )

        # 轮询直到满足 reward 条件 / 超过失败配额
        deadline = time.time() + _settings.ROLLOUT_TIMEOUT_S  # 默认 2400s (40min)
        poll_interval = 30.0
        ready = False
        while time.time() < deadline:
            if self._stop:
                raise _StageFailed("stop requested during ROLLOUT")
            if is_ready_for_reward(self.cfg.run_id, k):
                ready = True
                break
            time.sleep(poll_interval)

        flags = scan_episode_flags(self.cfg.run_id, k)
        st.metrics["rollout_done"] = len(flags["done"])
        st.metrics["rollout_failed"] = len(flags["failed"])
        st.metrics["rollout_in_progress"] = len(flags["in_progress"])

        # 超时后检查：如果没有任何 episode 完成，则报错
        if not ready and len(flags["done"]) == 0:
            raise RuntimeError(
                f"ROLLOUT 超时 ({_settings.ROLLOUT_TIMEOUT_S}s) 且无 episode 完成 "
                f"(done={len(flags['done'])}, failed={len(flags['failed'])}, "
                f"in_progress={len(flags['in_progress'])}). "
                f"请检查 Worker Agent 是否正常运行。"
            )

    def _stage_reward(self, k: int, st: IterState) -> None:
        abs_grpo_summary = self._try_collect_abs_grpo_dataset(k)
        if abs_grpo_summary is not None:
            summary = abs_grpo_summary
        else:
            summary = run_reward_phase(
                iter_dir(self.cfg.run_id, k),
                tb_log_dir=tb_dir(self.cfg.run_id),
                iteration_index=k,
            )
        st.metrics["reward_avg"] = summary.get("avg_total", 0.0)
        st.metrics["reward_n_records"] = summary.get("n_records", 0)
        st.metrics["reward_n_failures"] = summary.get("n_failures", 0)
        st.metrics["reward_components_mean"] = summary.get("components_mean", {})

        # 安全检查：如果 reward 记录数为 0，说明 trajectory 加载异常
        n_records = summary.get("n_records", 0)
        if n_records == 0:
            raise RuntimeError(
                "REWARD 阶段产出 0 条有效记录，可能 episodes 数据未就绪。"
                "请确认 rollout 是否正常完成。"
            )

        # 汇总击杀率统计
        kill_stats = self._collect_kill_stats(k)
        if kill_stats:
            st.metrics["kill_rate"] = kill_stats["kill_rate"]
            st.metrics["kill_stats"] = kill_stats

    def _try_collect_abs_grpo_dataset(self, k: int) -> Optional[Dict[str, Any]]:
        """Aggregate episode-level grpo_data.jsonl files produced by rollout_abs_grpo.

        Returns None when no abs-grpo outputs exist, so the legacy reward runner
        path remains unchanged.
        """
        episode_root = iter_dir(self.cfg.run_id, k) / "episodes"
        files = sorted(episode_root.glob("*/grpo_data.jsonl"))
        if not files:
            return None

        rdir = reward_dir(self.cfg.run_id, k)
        rdir.mkdir(parents=True, exist_ok=True)
        dataset_path = rdir / "grpo_data.jsonl"
        records_path = rdir / "reward_records.jsonl"
        summary_path = rdir / "summary.json"

        n_rows = 0
        reward_sum = 0.0
        with open(dataset_path, "w", encoding="utf-8") as out_fp, \
             open(records_path, "w", encoding="utf-8") as rec_fp:
            for src in files:
                episode_id = src.parent.name
                for line in src.read_text(encoding="utf-8").splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    out_fp.write(json.dumps(row, ensure_ascii=False) + "\n")
                    reward = float(row.get("reward", 0.0) or 0.0)
                    reward_sum += reward
                    n_rows += 1
                    rec_fp.write(json.dumps({
                        "episode_id": episode_id,
                        "event_id": row.get("group_id", ""),
                        "frame_no": 0,
                        "prompt": row.get("prompt", ""),
                        "response": row.get("response", ""),
                        "total": reward,
                        "components": {},
                        "meta": {"group_id": row.get("group_id", ""), "source": "abs-grpo"},
                        "chain": {},
                        "subtask_outcomes": [],
                        "schema_valid": True,
                        "schema_errors": [],
                    }, ensure_ascii=False) + "\n")

        summary = {
            "iter_dir": str(iter_dir(self.cfg.run_id, k)),
            "backend": "abs-grpo",
            "source_files": [str(p) for p in files],
            "n_records": n_rows,
            "n_failures": 0,
            "avg_total": (reward_sum / n_rows) if n_rows else 0.0,
            "components_mean": {},
            "dataset_path": str(dataset_path),
        }
        atomic_write_json(summary_path, summary)
        _logger.info(
            "[orchestrator] abs-grpo dataset aggregated: files=%d rows=%d -> %s",
            len(files), n_rows, dataset_path,
        )
        return summary

    def _stage_train(self, k: int, st: IterState) -> None:
        records_path = reward_dir(self.cfg.run_id, k) / "reward_records.jsonl"
        dataset_path = reward_dir(self.cfg.run_id, k) / "grpo_data.jsonl"

        # 如果 reward 阶段已经产出 grpo_data.jsonl（如 abs-grpo rollout），直接使用。
        # --skip-to-train 模式同样走这里，避免重复转换。
        if dataset_path.is_file():
            n = sum(1 for _ in open(dataset_path, encoding="utf-8"))
            _logger.info("[orchestrator] 使用已有 grpo_data.jsonl (%d 行): %s", n, dataset_path)
        else:
            if not records_path.is_file():
                raise FileNotFoundError(f"missing reward records: {records_path}")
            n = _convert_to_grpo(records_path, dataset_path)
        st.metrics["dataset_rows"] = n

        out_dir = checkpoints_dir(self.cfg.run_id, k + 1)

        # 查找上一轮 adapter 路径，在其基础上继续训练
        init_adapter = ""
        _logger.info("[orchestrator][train-init] iter=%d output_dir=%s", k, out_dir)
        if k > 0:
            prev_adapter_dir = checkpoints_dir(self.cfg.run_id, k)
            prev_config = prev_adapter_dir / "adapter_config.json"
            _logger.info(
                "[orchestrator][train-init] iter=%d 检查上一轮 adapter: dir=%s exists=%s adapter_config=%s",
                k, prev_adapter_dir, prev_adapter_dir.is_dir(), prev_config.is_file(),
            )
            if prev_adapter_dir.is_dir() and prev_config.is_file():
                init_adapter = str(prev_adapter_dir)
                _logger.info("[orchestrator][train-init] ✅ 使用上一轮 adapter 继续训练: %s", init_adapter)
            else:
                _logger.warning(
                    "[orchestrator][train-init] ⚠️ 未找到可用上一轮 adapter，本轮将新建 LoRA: dir=%s adapter_config_exists=%s",
                    prev_adapter_dir, prev_config.is_file(),
                )
        else:
            # 第 0 轮：优先使用 actor_checkpoint（如果是 LoRA adapter），否则用 lora_init_path
            _logger.info(
                "[orchestrator][train-init] iter=0 检查初始 adapter 候选: actor_checkpoint=%s lora_init_path=%s",
                self.cfg.actor_checkpoint, self.cfg.lora_init_path,
            )
            for candidate in [self.cfg.actor_checkpoint, self.cfg.lora_init_path]:
                if candidate:
                    cpath = Path(candidate)
                    cconfig = cpath / "adapter_config.json"
                    _logger.info(
                        "[orchestrator][train-init] 检查初始候选: path=%s exists=%s adapter_config=%s",
                        cpath, cpath.is_dir(), cconfig.is_file(),
                    )
                    if cpath.is_dir() and cconfig.is_file():
                        init_adapter = str(cpath)
                        _logger.info("[orchestrator][train-init] ✅ 使用初始 adapter 继续训练: %s", init_adapter)
                        break
            if not init_adapter:
                _logger.warning("[orchestrator][train-init] ⚠️ 未找到初始 adapter，第 0 轮将新建 LoRA")

        # model_path 必须是完整的 base model（非 LoRA adapter）
        # 优先使用 train_model_path（本地路径，加载更快），否则回退到 lora_init_path / base_model_path
        train_model_path = _settings.TRAIN_MODEL_PATH
        if not train_model_path or not Path(train_model_path).is_dir():
            train_model_path = self.cfg.lora_init_path
        if not train_model_path or not Path(train_model_path).is_dir():
            train_model_path = self.cfg.base_model_path
        # 确保不会误用 LoRA adapter 目录作为 model_path
        if Path(train_model_path).is_dir() and (Path(train_model_path) / "adapter_config.json").is_file():
            _logger.warning(
                "[orchestrator] train_model_path=%s 是 LoRA adapter 而非完整模型，回退到 base_model_path",
                train_model_path,
            )
            train_model_path = self.cfg.base_model_path
        _logger.info("[orchestrator] 训练 model_path=%s", train_model_path)
        _logger.info("[orchestrator][train-init] 最终传给训练器的 init_adapter_path=%s", init_adapter or "<none>")

        cfg = GRPOConfig(
            model_path=train_model_path,
            data_path=str(dataset_path),
            output_dir=str(out_dir),
            init_adapter_path=init_adapter,
        )

        # 获取训练节点列表（从 gpu_plan 中提取唯一 IP）
        train_nodes = self._get_train_nodes()

        # 统一通过 HTTP Worker Agent 启动训练（无论单机还是多机）。
        # 原因：直接在 orchestrator 进程中调用 train() 时，
        # CUDA_VISIBLE_DEVICES 无法生效（CUDA context 已在 rollout 阶段初始化），
        # 必须通过 Worker Agent 启动子进程才能正确限制 GPU。
        _logger.info(
            "[orchestrator] 启动分布式训练: %d 节点 %s",
            len(train_nodes), train_nodes,
        )
        rc = launch_distributed_train(
            cfg=cfg,
            nodes=train_nodes,
            gpus_per_node=_settings.TRAIN_GPUS_PER_NODE,
            master_port=_settings.TRAIN_MASTER_PORT,
            agent_port=_settings.WORKER_AGENT_PORT,
            timeout=_settings.TRAIN_TIMEOUT_S,
            train_gpu_ids=_settings.TRAIN_GPU_IDS,
        )

        if rc != 0:
            raise RuntimeError(f"GRPO trainer exited rc={rc}")

        st.metrics["train_nodes"] = len(train_nodes)
        st.metrics["train_init_adapter"] = init_adapter
        st.metrics["train_output_adapter"] = str(out_dir)
        _logger.info(
            "[orchestrator][train] 训练完成: output_adapter=%s adapter_config=%s init_adapter=%s",
            out_dir, (out_dir / "adapter_config.json").is_file(), init_adapter or "<none>",
        )

        # 写 latest.flag 触发 hotswap
        flag_path = out_dir / "latest.flag"
        atomic_write_text(flag_path, f"finished_at={time.time()}\n")

    def _get_train_nodes(self) -> List[str]:
        """获取训练节点 IP 列表。

        优先从共享盘节点注册文件中读取（Worker Agent 自动注册），
        如果注册文件为空则 fallback 到 GPU_PLAN 配置。
        主节点始终排在第一位。
        """
        master = _settings.MASTER_NODE

        # 优先使用节点自动注册
        registered = get_registered_nodes(
            shared_root=_settings.SHARED_ROOT,
            master_node=master,
        )
        if registered:
            unique_ips = []
            seen = set()
            for node in registered:
                if node.host not in seen:
                    seen.add(node.host)
                    unique_ips.append(node.host)
            _logger.info(
                "[orchestrator] 从注册文件获取 %d 个训练节点: %s",
                len(unique_ips), unique_ips,
            )
            return unique_ips

        # Fallback: 从 GPU_PLAN 解析
        _logger.warning("[orchestrator] 注册文件为空，fallback 到 GPU_PLAN 配置")
        gpu_plan = self.cfg.gpu_plan or _settings.GPU_PLAN
        nodes = parse_gpu_plan(gpu_plan)
        seen = set()
        unique_ips = []
        for node in nodes:
            ip = node.host
            if ip not in seen:
                seen.add(ip)
                unique_ips.append(ip)
        # 确保主节点在第一位
        if master in unique_ips:
            unique_ips.remove(master)
            unique_ips.insert(0, master)
        return unique_ips

    def _prepare_skip_to_train_data(self, k: int) -> None:
        """--skip-to-train 模式下，将指定的数据文件准备到当前 iter 的 reward 目录。"""
        import shutil
        src = Path(self.cfg.skip_to_train)
        if not src.is_file():
            raise FileNotFoundError(
                f"--skip-to-train 指定的文件不存在: {src}"
            )

        # 确定目标路径
        rdir = reward_dir(self.cfg.run_id, k)
        rdir.mkdir(parents=True, exist_ok=True)

        # 如果指定的是 grpo_data.jsonl，直接复制到 reward 目录
        dst_grpo = rdir / "grpo_data.jsonl"
        dst_records = rdir / "reward_records.jsonl"

        if src.name == "grpo_data.jsonl":
            shutil.copy2(str(src), str(dst_grpo))
            # 同时创建一个空的 reward_records.jsonl（_stage_train 需要它存在）
            if not dst_records.is_file():
                # 从 grpo_data.jsonl 生成一个 dummy reward_records.jsonl
                # 实际上 _stage_train 会调用 _convert_to_grpo，所以我们需要 reward_records
                # 但如果已经有 grpo_data.jsonl，可以跳过转换
                dst_records.touch()
            _logger.info("[orchestrator] 已复制 grpo_data.jsonl -> %s", dst_grpo)
        elif src.name == "reward_records.jsonl":
            shutil.copy2(str(src), str(dst_records))
            _logger.info("[orchestrator] 已复制 reward_records.jsonl -> %s", dst_records)
        else:
            # 不确定文件类型，按 grpo_data.jsonl 处理
            shutil.copy2(str(src), str(dst_grpo))
            if not dst_records.is_file():
                dst_records.touch()
            _logger.info("[orchestrator] 已复制数据文件 -> %s", dst_grpo)

    def _stage_hotswap(self, k: int, st: IterState) -> None:
        flag = latest_flag(self.cfg.run_id, k + 1)
        _logger.info("[orchestrator][hotswap] iter=%d 检查 latest.flag: %s exists=%s", k, flag, flag.is_file())
        if not flag.is_file():
            _logger.warning("[orchestrator] no latest.flag at %s, skip hotswap", flag)
            return
        adapter_path = str(flag.parent)
        adapter_config = Path(adapter_path) / "adapter_config.json"
        adapter_model = Path(adapter_path) / "adapter_model.safetensors"
        _logger.info(
            "[orchestrator][hotswap] 准备热更 LoRA: lora_name=%s lora_path=%s adapter_config=%s adapter_model=%s",
            f"iter_{k+1}", adapter_path, adapter_config.is_file(), adapter_model.is_file(),
        )
        if self._hotswap is None:
            _logger.warning(
                "[orchestrator] HotSwapClient not provided; "
                "skipping rolling_hotswap (placeholder)."
            )
            return
        results = rolling_hotswap(
            lora_name=f"iter_{k+1}",
            lora_path=adapter_path,
            client=self._hotswap,
        )
        n_ok = sum(1 for r in results if r.success)
        st.metrics["hotswap_ok"] = n_ok
        st.metrics["hotswap_total"] = len(results)
        st.metrics["hotswap_lora_path"] = adapter_path
        st.metrics["hotswap_results"] = [asdict(r) for r in results]
        _logger.info(
            "[orchestrator][hotswap] 完成: success=%d/%d lora_name=%s lora_path=%s results=%s",
            n_ok, len(results), f"iter_{k+1}", adapter_path, results,
        )

    def _collect_kill_stats(self, k: int) -> Optional[Dict[str, Any]]:
        """汇总本轮迭代所有 episode 的击杀率统计。"""
        ep_root = iter_dir(self.cfg.run_id, k) / "episodes"
        if not ep_root.is_dir():
            return None

        total_killed = 0
        total_events = 0
        by_event_type: Dict[str, Dict[str, int]] = {}

        for ep_dir in ep_root.iterdir():
            if not ep_dir.is_dir():
                continue
            kill_file = ep_dir / "kill_stats.json"
            if not kill_file.is_file():
                continue
            try:
                raw = json.loads(kill_file.read_text(encoding="utf-8"))
                total_killed += raw.get("killed", 0)
                total_events += raw.get("total", 0)
                for et, et_stats in raw.get("by_event_type", {}).items():
                    if et not in by_event_type:
                        by_event_type[et] = {"killed": 0, "total": 0}
                    by_event_type[et]["killed"] += et_stats.get("killed", 0)
                    by_event_type[et]["total"] += et_stats.get("total", 0)
            except (json.JSONDecodeError, OSError, KeyError):
                continue

        if total_events == 0:
            return None

        by_event_type_with_rate = {}
        for et, stats in by_event_type.items():
            rate = stats["killed"] / stats["total"] if stats["total"] > 0 else 0.0
            by_event_type_with_rate[et] = {
                "killed": stats["killed"],
                "total": stats["total"],
                "rate": round(rate, 4),
            }

        return {
            "killed": total_killed,
            "total": total_events,
            "kill_rate": round(total_killed / total_events, 4),
            "by_event_type": by_event_type_with_rate,
        }

    def _get_healthy_nodes(self) -> List[NodeSlot]:
        """获取健康节点列表（通过 HTTPLauncherBackend 探活）。"""
        backend = self._launcher._backend
        if isinstance(backend, HTTPLauncherBackend):
            healthy = backend.get_healthy_nodes()
            if healthy:
                return healthy
            # 探活全部失败时，降级使用全部节点（可能是 Agent 尚未启动）
            _logger.warning(
                "[orchestrator] 所有节点探活失败，降级使用全部配置节点"
            )
            return backend.nodes
        # 非 HTTP backend，使用 gpu_plan 解析
        gpu_plan = self.cfg.gpu_plan or _settings.GPU_PLAN
        return parse_gpu_plan(gpu_plan)

    def _record_node_health(self, k: int, event: str) -> None:
        """Record node health snapshot to node_health.jsonl."""
        backend = self._launcher._backend
        if not isinstance(backend, HTTPLauncherBackend):
            return
        try:
            node_info = backend.health_check_all_detailed()
            record = {
                "ts": time.time(),
                "iteration": k,
                "event": event,
                "nodes": node_info,
            }
            health_file = run_dir(self.cfg.run_id) / "node_health.jsonl"
            health_file.parent.mkdir(parents=True, exist_ok=True)
            with open(health_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            _logger.info(
                "[orchestrator] recorded node health: event=%s iter=%d nodes=%d",
                event, k, len(node_info),
            )
        except Exception as exc:
            _logger.warning("[orchestrator] failed to record node health: %s", exc)

    def _write_manifest(self, k: int, st: IterState) -> None:
        m = {
            "run_id": self.cfg.run_id,
            "iteration": k,
            "actor_checkpoint": self.cfg.actor_checkpoint,
            "metrics": st.metrics,
            "settings": {
                "reward_calculator_class": _settings.REWARD_CALCULATOR_CLASS,
                "chain_generator_backend": _settings.CHAIN_GENERATOR_BACKEND,
                "min_completed_episodes": _settings.MIN_COMPLETED_EPISODES,
                "failure_quota": _settings.FAILURE_QUOTA,
                "gpu_plan": self.cfg.gpu_plan,
            },
            "finished_at": time.time(),
        }
        atomic_write_json(manifest_file(self.cfg.run_id, k), m)


class _StageFailed(RuntimeError):
    pass


# ---------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------


def _build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="llm_chain_rl Orchestrator main loop."
    )
    p.add_argument("--run-id", required=True)
    p.add_argument("--total-iters", type=int, default=1)
    p.add_argument("--episodes-per-iter", type=int, default=8)
    p.add_argument("--gpu-plan", default="")
    p.add_argument("--config", default=None)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--actor-checkpoint", default="")
    p.add_argument("--fixed-match-cfg", default=None)
    p.add_argument(
        "--skip-to-train", default="",
        help="指定已有的 grpo_data.jsonl 路径，跳过 rollout+reward 直接测试训练",
    )
    return p


def main(argv: Optional[List[str]] = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(levelname)s %(name)s: %(message)s",
    )
    args = _build_argparser().parse_args(argv)
    cfg = OrchestratorConfig(
        run_id=args.run_id,
        total_iters=args.total_iters,
        episodes_per_iter=args.episodes_per_iter,
        gpu_plan=args.gpu_plan or _settings.GPU_PLAN,
        config_path=args.config,
        resume=args.resume,
        actor_checkpoint=args.actor_checkpoint or _settings.LORA_INIT_PATH,
        fixed_match_cfg_path=args.fixed_match_cfg,
        base_model_path=_settings.BASE_MODEL_PATH,
        lora_init_path=_settings.LORA_INIT_PATH,
        skip_to_train=args.skip_to_train,
    )

    # 自动构造 HTTPLauncherBackend：
    # - 未显式传 --gpu-plan 时，优先从 node_registry.json 读取 host/port/gpu_ids；
    #   这样 Worker Agent 使用 8091 等非默认端口时无需手动写 host:port:gpu_range。
    # - 显式传 --gpu-plan 时尊重命令行配置。
    registered_nodes = []
    if not args.gpu_plan:
        registered_nodes = get_registered_nodes(
            shared_root=_settings.SHARED_ROOT,
            master_node=_settings.MASTER_NODE,
        )
    if registered_nodes:
        http_backend = HTTPLauncherBackend(nodes=registered_nodes)
    else:
        http_backend = HTTPLauncherBackend(gpu_plan=cfg.gpu_plan)
    launcher = RolloutLauncher(backend=http_backend)

    # 自动构造 VLLMHotSwapClient
    hotswap_client = VLLMHotSwapClient()

    orch = Orchestrator(
        cfg,
        launcher=launcher,
        hotswap_client=hotswap_client,
    )
    return orch.run()


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
