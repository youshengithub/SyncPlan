#!/usr/bin/env python3
"""单机循环 rollout + 训练（不依赖 Worker Agent / Orchestrator / node_registry）。

每轮迭代:
  1. python -m llm_chain_rl.collect --backend abs-grpo ...   →  grpo_data.jsonl
  2. python -m llm_chain_rl.train_grpo ...                   →  LoRA adapter
  3. (可选) hotswap: 把新 adapter 推到 vLLM /v1/load_lora_adapter
  4. 产出 dashboard 兼容文件（state.json / manifest.json / episodes / reward）

用法:
  python3 scripts/single_node_loop.py --run-id mytest --total-iters 10
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
import urllib.request
import urllib.error
from datetime import datetime
from pathlib import Path
from typing import List, Optional


# ---------------------------------------------------------------------------
# 默认值（与 config.yaml / 之前 sh 脚本对齐）
# ---------------------------------------------------------------------------
DEFAULTS = {
    # 通用
    "run_root": "/path/to/workspace/runs/single_node_loop",
    "total_iters": 10,
    # rollout (abs-grpo)
    "abs_dir": "/path/to/workspace/abs_for_test",
    "events": 10,
    "generations": 10,
    "event_workers": 1,
    "llm_url": "http://127.0.0.1:8000/v1",
    "llm_model": "rl_adapter",
    "loop_model": "loop_decision_4b_lora",
    "allowed_event_types": "Gank,AttackDragon,PushTower,InvadeJungle_Level1",
    "event_db_csv": "",
    "event_db_min_quality": 0.0,
    "seed": "42",
    "proxy_port_base": 25900,
    "event_wait_frames": 3000,
    "rollout_max_event_frames": 1800,
    "random_start_min": 1,
    "random_start_max": 12000,
    "rollout_timeout": 7200,
    "temperature": 0.7,
    "max_tokens": 4096,
    "loop_temperature": None,   # None=不注入，loop 用 llm_runtime.py 固定 0.1；设 0 全链路 greedy
    "debug_mode": "off",
    "script_target": "on",
    "planner_python": "python3",
    # train
    "base_model": "/path/to/workspace/models/Qwen3.5-9B",
    "initial_adapter": "/path/to/workspace/models/qwen3_5-9B_lora_eventGate",
    "train_gpus": "0,1,2,3,4,5,6,7",
    "epochs": 1,
    "batch_size": 1,
    "grad_accum": 8,
    "lr": 5e-5,
    "lora_rank": 16,
    "lora_alpha": 32,
    "kl_beta": 0.0,
    "clip_eps": 0.2,
    "max_len": 4096,
    "min_group_size": 2,
    "train_master_port": 29500,
    # hotswap
    "hotswap_timeout": 120,
}


# ---------------------------------------------------------------------------
# 日志
# ---------------------------------------------------------------------------
class Logger:
    def __init__(self, log_path: Path):
        self.log_path = log_path
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self.fp = open(log_path, "a", encoding="utf-8")

    def __call__(self, msg: str = ""):
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{ts}] {msg}"
        print(line, flush=True)
        self.fp.write(line + "\n")
        self.fp.flush()

    def close(self):
        try:
            self.fp.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# 命令行解析
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="单机循环 rollout + 训练",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    g = p.add_argument_group("通用")
    g.add_argument("--run-id", default=f"single_{datetime.now().strftime('%y%m%d_%H%M%S')}")
    g.add_argument("--total-iters", type=int, default=DEFAULTS["total_iters"])
    g.add_argument("--run-root", default=DEFAULTS["run_root"])
    g.add_argument("--start-iter", type=int, default=0)
    g.add_argument("--no-skip-done", dest="skip_done", action="store_false")
    g.set_defaults(skip_done=True)
    g.add_argument("--only-collect", action="store_true")
    g.add_argument("--only-train", action="store_true")
    g.add_argument("--init-from-prev", action="store_true",
                   help="每轮训练用上一轮 adapter 作为 init-adapter（链式）")
    g.add_argument("--initial-adapter", default=DEFAULTS["initial_adapter"],
                   help="第 0 轮 init-adapter 路径（默认 eventGate SFT LoRA）")

    g = p.add_argument_group("Hotswap")
    g.add_argument("--hotswap", action="store_true", help="训练完把新 adapter 推到 vLLM")
    g.add_argument("--hotswap-name", default="", help="vLLM 上 LoRA 名（默认与 --model 同名）")
    g.add_argument("--hotswap-base-url", default="", help="vLLM 基础地址（默认从 --llm-url 推导）")
    g.add_argument("--hotswap-timeout", type=int, default=DEFAULTS["hotswap_timeout"])

    g = p.add_argument_group("Rollout (abs-grpo)")
    g.add_argument("--abs-dir", default=DEFAULTS["abs_dir"])
    g.add_argument("--events", type=int, default=DEFAULTS["events"])
    g.add_argument("--generations", type=int, default=DEFAULTS["generations"])
    g.add_argument("--event-workers", type=int, default=DEFAULTS["event_workers"])
    g.add_argument("--llm-url", default=DEFAULTS["llm_url"])
    g.add_argument("--model", default=DEFAULTS["llm_model"])
    g.add_argument("--loop-model", default=DEFAULTS["loop_model"],
                   help="loop（冻结模型）在 vLLM 上的 LoRA 名；event_gate 用 --model")
    g.add_argument("--allowed-event-types", default=DEFAULTS["allowed_event_types"])
    g.add_argument("--event-db-csv", default=DEFAULTS["event_db_csv"],
                   help="事件数据库 CSV 路径；设置后跳过 probe，直接采样库中标注事件")
    g.add_argument("--seed", default=DEFAULTS["seed"],
                   help="透传给 grpo_abs_rollout.py 的随机种子；留空表示不设种子")
    g.add_argument("--proxy-port-base", type=int, default=DEFAULTS["proxy_port_base"])
    g.add_argument("--event-wait-frames", type=int, default=DEFAULTS["event_wait_frames"])
    g.add_argument("--rollout-max-event-frames", type=int, default=DEFAULTS["rollout_max_event_frames"])
    g.add_argument("--random-start-min", type=int, default=DEFAULTS["random_start_min"])
    g.add_argument("--random-start-max", type=int, default=DEFAULTS["random_start_max"])
    g.add_argument("--rollout-timeout", type=int, default=DEFAULTS["rollout_timeout"])
    g.add_argument("--temperature", type=float, default=DEFAULTS["temperature"])
    g.add_argument("--max-tokens", type=int, default=DEFAULTS["max_tokens"])
    g.add_argument("--loop-temperature", type=float, default=DEFAULTS["loop_temperature"],
                   help="loop 采样温度。默认不设置（loop 用 llm_runtime.py 固定 0.1）；设 0 可全链路 greedy")
    g.add_argument("--debug-mode", choices=["normal", "detail", "off"], default=DEFAULTS["debug_mode"])
    g.add_argument("--script-target", choices=["on", "off"], default=DEFAULTS["script_target"],
                   help="敌方剧本控制: on=下发敌方指令(剧本模式), off=跳过(真实模式)")
    g.add_argument("--planner-python", default=DEFAULTS["planner_python"])

    g = p.add_argument_group("Train")
    g.add_argument("--base-model", default=DEFAULTS["base_model"])
    g.add_argument("--train-gpus", default=DEFAULTS["train_gpus"])
    g.add_argument("--epochs", type=int, default=DEFAULTS["epochs"])
    g.add_argument("--batch-size", type=int, default=DEFAULTS["batch_size"])
    g.add_argument("--grad-accum", type=int, default=DEFAULTS["grad_accum"])
    g.add_argument("--lr", type=float, default=DEFAULTS["lr"])
    g.add_argument("--lora-rank", type=int, default=DEFAULTS["lora_rank"])
    g.add_argument("--lora-alpha", type=int, default=DEFAULTS["lora_alpha"])
    g.add_argument("--kl-beta", type=float, default=DEFAULTS["kl_beta"])
    g.add_argument("--clip-eps", type=float, default=DEFAULTS["clip_eps"])
    g.add_argument("--max-len", type=int, default=DEFAULTS["max_len"])
    g.add_argument("--min-group-size", type=int, default=DEFAULTS["min_group_size"])
    g.add_argument("--ds-config", default="", help="DeepSpeed 配置（默认 configs/ds_zero2.json）")
    g.add_argument("--train-master-port", type=int, default=DEFAULTS["train_master_port"])
    g.add_argument("--force-single-proc", action="store_true",
                   help="强制 python -m 单进程（即使多卡也只用 1 卡）")
    g.add_argument("--full-tune", action="store_true",
                   help="全参数微调模式：跳过 LoRA，直接训练并保存完整模型（转发给 train_grpo.py --full-tune）")

    return p.parse_args()


# ---------------------------------------------------------------------------
# 子进程：把 stdout/stderr 同步打到 log 文件 + 控制台
# ---------------------------------------------------------------------------
def run_streaming(cmd: List[str], log_path: Path, env: Optional[dict] = None,
                  cwd: Optional[Path] = None, log: Optional[Logger] = None) -> int:
    """运行子进程，stdout/stderr 同步打到 log_path 和当前进程 stdout。返回 exit code。"""
    if log:
        log(f"$ {' '.join(shlex.quote(c) for c in cmd)}")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w", encoding="utf-8") as fout:
        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            env=env, cwd=str(cwd) if cwd else None, bufsize=1,
            universal_newlines=True,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            fout.write(line)
        proc.wait()
        return proc.returncode


# ---------------------------------------------------------------------------
# Hotswap
# ---------------------------------------------------------------------------
def _http_post_json(url: str, payload: dict, timeout: int):
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=body, headers={"Content-Type": "application/json"}, method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", errors="replace") if e.fp else ""
    except Exception as e:
        return 0, str(e)


def hotswap_lora(base_url: str, lora_name: str, lora_path: str, timeout: int, log: Logger) -> bool:
    load_url = base_url.rstrip("/") + "/v1/load_lora_adapter" if base_url else ""
    unload_url = base_url.rstrip("/") + "/v1/unload_lora_adapter" if base_url else ""
    log("[hotswap] ============================================================")
    log("[hotswap] 准备推送 LoRA 到 vLLM")
    log(f"[hotswap] base_url={base_url or '<empty>'}")
    log(f"[hotswap] lora_name={lora_name}")
    log(f"[hotswap] lora_path={lora_path}")
    log(f"[hotswap] timeout={timeout}s")
    if not base_url:
        log("[hotswap] FAILED: base_url 为空，无法调用 vLLM hotswap 接口")
        return False
    adapter_config = Path(lora_path) / "adapter_config.json"
    adapter_model = Path(lora_path) / "adapter_model.safetensors"
    log(f"[hotswap] adapter_config exists={adapter_config.is_file()} path={adapter_config}")
    log(f"[hotswap] adapter_model   exists={adapter_model.is_file()} path={adapter_model}")

    log(f"[hotswap] POST unload url={unload_url} payload={{'lora_name': {lora_name!r}}}")
    code, body = _http_post_json(
        unload_url,
        {"lora_name": lora_name}, timeout,
    )
    log(f"[hotswap] unload http={code} body={body[:500]}")

    log(f"[hotswap] POST load url={load_url} payload={{'lora_name': {lora_name!r}, 'lora_path': {lora_path!r}}}")
    t0 = time.time()
    code, body = _http_post_json(
        load_url,
        {"lora_name": lora_name, "lora_path": lora_path}, timeout,
    )
    latency_ms = (time.time() - t0) * 1000
    if code == 200:
        log(f"[hotswap] load OK http={code} latency_ms={latency_ms:.1f} body={body[:500]}")
        log(f"[hotswap] 已请求 vLLM 使用新 LoRA: name={lora_name} path={lora_path}")
        log("[hotswap] ============================================================")
        return True
    log(f"[hotswap] load FAILED http={code} latency_ms={latency_ms:.1f} body={body[:1000]}")
    log("[hotswap] ============================================================")
    return False


# ---------------------------------------------------------------------------
# Dashboard 兼容文件输出
# ---------------------------------------------------------------------------
def emit_dashboard_files(
    iter_dir: Path,
    iteration: int,
    stage: str,                  # ROLLOUT / DONE / FAILED
    started_at: float,
    finished_at: float,
    data_path: Path,
    summary_json: Path,
    adapter_dir: Path,
):
    """让 `python -m llm_chain_rl.dashboard --log-dir <RUN_DIR>` 直接可视化。"""
    iter_dir.mkdir(parents=True, exist_ok=True)

    summary = {}
    if summary_json.is_file():
        try:
            summary = json.loads(summary_json.read_text())
        except Exception:
            summary = {}

    n_rows = int(summary.get("n_rows", 0))
    n_events = int(summary.get("n_events", 0))
    success_rate = float(summary.get("success_rate", 0.0))
    avg_reward = float(summary.get("avg_reward", 0.0))
    by_event = summary.get("by_event_type", {}) or {}

    # 1) state.json
    state = {
        "iteration": iteration,
        "stage": stage,
        "started_at": started_at,
        "updated_at": finished_at,
        "stage_attempt": 1,
        "last_error": "",
        "metrics": {
            "reward_avg": avg_reward,
            "kill_rate": success_rate,
            "n_rows": n_rows,
            "n_events": n_events,
        },
    }
    (iter_dir / "state.json").write_text(json.dumps(state, ensure_ascii=False, indent=2))

    # 2) manifest.json
    manifest = {
        "iteration": iteration,
        "data_path": str(data_path),
        "adapter_path": str(adapter_dir),
        "summary": summary,
    }
    (iter_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))

    # 3) episodes/ep0/kill_stats.json
    if n_rows > 0:
        ep_dir = iter_dir / "episodes" / "ep0"
        ep_dir.mkdir(parents=True, exist_ok=True)
        by_event_killed = {
            et: {
                "killed": int(round(v.get("success_rate", 0.0) * v.get("n", 0))),
                "total": int(v.get("n", 0)),
            }
            for et, v in by_event.items()
        }
        kill_stats = {
            "killed": int(round(success_rate * n_rows)),
            "total": n_rows,
            "by_event_type": by_event_killed,
        }
        (ep_dir / "kill_stats.json").write_text(json.dumps(kill_stats, ensure_ascii=False, indent=2))

    # 4) reward/reward_records.jsonl  ← 从 grpo_data.jsonl 提取 reward
    if data_path.is_file():
        rdir = iter_dir / "reward"
        rdir.mkdir(parents=True, exist_ok=True)
        out = rdir / "reward_records.jsonl"
        with open(data_path, "r", encoding="utf-8") as fin, open(out, "w", encoding="utf-8") as fout:
            for line in fin:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                fout.write(json.dumps({
                    "total": float(rec.get("reward", 0.0)),
                    "group_id": rec.get("group_id", ""),
                }, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# 各阶段命令构造
# ---------------------------------------------------------------------------
def build_collect_cmd(args, data_path: Path, work_dir: Path) -> List[str]:
    cmd = [
        sys.executable, "-m", "llm_chain_rl.collect",
        "--backend", "abs-grpo",
        "--abs-dir", args.abs_dir,
        "--output", str(data_path),
        "--games", str(args.events),
        "--workers", str(args.generations),
        "--event-workers", str(args.event_workers),
        "--llm-url", args.llm_url,
        "--model", args.model,
        "--loop-model", args.loop_model,
        "--allowed-event-types", args.allowed_event_types,
    ]
    if args.event_db_csv:
        cmd += ["--event-db-csv", args.event_db_csv]
    if str(args.seed).strip():
        cmd += ["--seed", str(args.seed).strip()]
    cmd += [
        "--proxy-port-base", str(args.proxy_port_base),
        "--event-wait-frames", str(args.event_wait_frames),
        "--rollout-max-event-frames", str(args.rollout_max_event_frames),
        "--random-start-min", str(args.random_start_min),
        "--random-start-max", str(args.random_start_max),
        "--temperature", str(args.temperature),
        "--max-tokens", str(args.max_tokens),
        "--debug-mode", args.debug_mode,
        "--script-target", args.script_target,
        "--timeout", str(args.rollout_timeout),
        "--planner-python", args.planner_python,
        "--work-dir", str(work_dir),
    ]
    if getattr(args, "loop_temperature", None) is not None:
        cmd += ["--loop-temperature", str(args.loop_temperature)]
    return cmd


def build_train_cmd(args, data_path: Path, adapter_dir: Path,
                    init_adapter: str, project_root: Path) -> tuple[List[str], dict]:
    """构造训练命令：根据 GPU 数自动选 单进程 / accelerate+DeepSpeed 多进程。"""
    train_args = [
        "--data", str(data_path),
        "--output", str(adapter_dir),
        "--model", args.base_model,
        "--lr", str(args.lr),
        "--epochs", str(args.epochs),
        "--batch-size", str(args.batch_size),
        "--grad-accum", str(args.grad_accum),
        "--max-len", str(args.max_len),
        "--lora-rank", str(args.lora_rank),
        "--lora-alpha", str(args.lora_alpha),
        "--kl-beta", str(args.kl_beta),
        "--clip-eps", str(args.clip_eps),
        "--min-group-size", str(args.min_group_size),
    ]
    if init_adapter:
        train_args += ["--init-adapter", init_adapter]
    if args.full_tune:
        train_args += ["--full-tune"]

    num_gpus = len([x for x in args.train_gpus.split(",") if x.strip()])
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = args.train_gpus
    # 默认打开训练详细日志：把每条 prompt/response/reward 都打印到
    # <adapter_output_dir>/train_log_detail.log，方便人工核对训练数据。
    env.setdefault("TRAIN_VERBOSE", "1")

    if args.force_single_proc or num_gpus <= 1:
        cmd = [sys.executable, "-m", "llm_chain_rl.train_grpo"] + train_args
        return cmd, env

    ds_cfg = args.ds_config or str(project_root / "configs" / "ds_zero2.json")
    if not Path(ds_cfg).is_file():
        raise FileNotFoundError(f"ds_config 不存在: {ds_cfg}")
    env["ACCELERATE_USE_DEEPSPEED"] = "true"
    cmd = [
        sys.executable, "-m", "accelerate.commands.launch",
        "--num_machines", "1",
        "--num_processes", str(num_gpus),
        "--main_process_port", str(args.train_master_port),
        "--mixed_precision", "bf16",
        "--use_deepspeed",
        "--deepspeed_config_file", ds_cfg,
        "-m", "llm_chain_rl.train_grpo",
    ] + train_args
    return cmd, env


# ---------------------------------------------------------------------------
# 一轮迭代
# ---------------------------------------------------------------------------
def append_summary_csv(csv_path: Path, iter_name: str, summary: dict):
    new_file = not csv_path.is_file()
    with open(csv_path, "a", encoding="utf-8") as f:
        if new_file:
            f.write("iter,success_rate,avg_reward,n_rows,n_events\n")
        f.write("{},{},{},{},{}\n".format(
            iter_name,
            summary.get("success_rate", 0.0),
            summary.get("avg_reward", 0.0),
            summary.get("n_rows", 0),
            summary.get("n_events", 0),
        ))


def fmt_summary(summary: dict) -> str:
    by = summary.get("by_event_type", {}) or {}
    parts = [
        "{}={}/{}({}sr {}r)".format(
            k, int(v["n"] * v["success_rate"] + 0.5), v["n"],
            v["success_rate"], v["avg_reward"])
        for k, v in by.items()
    ]
    return "success_rate={} avg_reward={} n_rows={} | {}".format(
        summary.get("success_rate", 0.0),
        summary.get("avg_reward", 0.0),
        summary.get("n_rows", 0),
        " ".join(parts),
    )


def run_iteration(args, i: int, run_dir: Path, project_root: Path,
                  prev_adapter: str, log: Logger) -> tuple[bool, str]:
    """跑一轮迭代。返回 (success, new_prev_adapter)。"""
    iter_name = f"iter_{i:04d}"
    iter_dir = run_dir / iter_name
    data_path = iter_dir / "grpo_data.jsonl"
    adapter_dir = iter_dir / "adapter"
    work_dir = iter_dir / "collect_workdir"
    collect_log = iter_dir / "collect.log"
    train_log_path = iter_dir / "train.log"
    summary_json = data_path.with_suffix(data_path.suffix + ".summary.json")
    done_flag = iter_dir / ".iter_done"
    iter_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()

    log("")
    log(f"########## {iter_name} ({i}/{args.total_iters}) ##########")

    if done_flag.is_file() and args.skip_done:
        log(f"[skip] {iter_name} 已完成（{done_flag} 存在）")
        emit_dashboard_files(iter_dir, i, "DONE", started, time.time(),
                             data_path, summary_json, adapter_dir)
        return True, str(adapter_dir) if adapter_dir.is_dir() else prev_adapter

    # ---- 1. Rollout ----
    if not args.only_train:
        log(f"[collect] 开始数据采集 → {data_path}")
        if data_path.is_file():
            data_path.unlink()
        work_dir.mkdir(parents=True, exist_ok=True)

        rc = run_streaming(build_collect_cmd(args, data_path, work_dir),
                           collect_log, log=log)
        if rc != 0:
            log(f"[collect] FAILED rc={rc}，跳过本轮")
            emit_dashboard_files(iter_dir, i, "FAILED", started, time.time(),
                                 data_path, summary_json, adapter_dir)
            return False, prev_adapter
        if not (data_path.is_file() and data_path.stat().st_size > 0):
            log(f"[collect] 输出为空 {data_path}")
            emit_dashboard_files(iter_dir, i, "FAILED", started, time.time(),
                                 data_path, summary_json, adapter_dir)
            return False, prev_adapter

        n_lines = sum(1 for _ in open(data_path))
        log(f"[collect] 完成: {data_path} ({n_lines} records)")

        # 抽 summary
        if summary_json.is_file():
            try:
                summary = json.loads(summary_json.read_text())
                log(f"[rollout-summary] {iter_name} {fmt_summary(summary)}")
                append_summary_csv(run_dir / "rollout_summary.csv", iter_name, summary)
            except Exception as e:
                log(f"[rollout-summary] 解析失败: {e}")

        # 训练前 dashboard 影子文件
        emit_dashboard_files(iter_dir, i, "ROLLOUT", started, time.time(),
                             data_path, summary_json, adapter_dir)

    if args.only_collect:
        emit_dashboard_files(iter_dir, i, "DONE", started, time.time(),
                             data_path, summary_json, adapter_dir)
        done_flag.touch()
        log(f"[only-collect] {iter_name} 完成")
        return True, prev_adapter

    # ---- 2. Train ----
    if not (data_path.is_file() and data_path.stat().st_size > 0):
        log(f"[train] 数据不存在或为空 {data_path}，跳过")
        emit_dashboard_files(iter_dir, i, "FAILED", started, time.time(),
                             data_path, summary_json, adapter_dir)
        return False, prev_adapter

    init_adapter = ""
    log(f"[train-init] init_from_prev={args.init_from_prev} prev_adapter={prev_adapter or '<none>'}")
    if args.init_from_prev:
        if prev_adapter and Path(prev_adapter).is_dir():
            adapter_config = Path(prev_adapter) / "adapter_config.json"
            if adapter_config.is_file():
                log(f"[train-init] ✅ 本轮将在上一轮 LoRA 基础上继续训练: {prev_adapter}")
                log(f"[train-init] adapter_config={adapter_config}")
                init_adapter = prev_adapter
            else:
                log(f"[train-init] ⚠️ prev_adapter 存在但缺少 adapter_config.json，回退为新建 LoRA: {prev_adapter}")
        else:
            log("[train-init] ⚠️ init_from_prev=True 但 prev_adapter 不存在，本轮将新建 LoRA")
    elif prev_adapter:
        log(f"[train-init] init_from_prev=False，忽略 prev_adapter={prev_adapter}")
    else:
        log("[train-init] 无 init_adapter，本轮将新建 LoRA")

    log(f"[train] 开始 GRPO 训练 → {adapter_dir}")
    try:
        cmd, env = build_train_cmd(args, data_path, adapter_dir,
                                   init_adapter, project_root)
    except FileNotFoundError as e:
        log(f"[train] FAILED: {e}")
        emit_dashboard_files(iter_dir, i, "FAILED", started, time.time(),
                             data_path, summary_json, adapter_dir)
        return False, prev_adapter
    log(f"[train-init] 传给训练进程的 init_adapter={init_adapter or '<none>'}")
    log(f"[train-init] 训练输出 adapter_dir={adapter_dir}")

    num_gpus = len([x for x in args.train_gpus.split(",") if x.strip()])
    if args.force_single_proc or num_gpus <= 1:
        log(f"[train] 单进程模式 NUM_GPUS={num_gpus}")
    else:
        log(f"[train] 多卡模式 NUM_GPUS={num_gpus} master_port={args.train_master_port}")

    rc = run_streaming(cmd, train_log_path, env=env, cwd=project_root, log=log)
    if rc != 0:
        log(f"[train] FAILED rc={rc}")
        emit_dashboard_files(iter_dir, i, "FAILED", started, time.time(),
                             data_path, summary_json, adapter_dir)
        return False, prev_adapter

    new_prev = prev_adapter
    if adapter_dir.is_dir():
        new_prev = str(adapter_dir)
        log(f"[train] 完成: {adapter_dir}")
        log(f"[train] 输出校验 adapter_config={(adapter_dir / 'adapter_config.json').is_file()} path={adapter_dir / 'adapter_config.json'}")
        log(f"[train] 输出校验 adapter_model={(adapter_dir / 'adapter_model.safetensors').is_file()} path={adapter_dir / 'adapter_model.safetensors'}")
        log(f"[train] 下一轮 prev_adapter 将更新为: {new_prev}")
    else:
        log(f"[train] WARNING: 未生成 adapter 目录 {adapter_dir}")

    # ---- 3. Hotswap ----
    if args.hotswap and adapter_dir.is_dir():
        name = args.hotswap_name or args.model
        base_url = args.hotswap_base_url or args.llm_url.rstrip("/").removesuffix("/v1")
        log(f"[hotswap] 本轮训练完成，准备热更: iter={iter_name} base_url={base_url or '<empty>'} name={name} adapter={adapter_dir}")
        if not hotswap_lora(base_url, name, str(adapter_dir),
                            args.hotswap_timeout, log):
            log("[hotswap] 推送失败：下一轮 collect 仍会用旧权重")
        else:
            log("[hotswap] 推送成功：下一轮 collect 应使用新权重")
    elif args.hotswap:
        log(f"[hotswap] 已开启但 adapter_dir 不存在，跳过: {adapter_dir}")
    else:
        log("[hotswap] 未开启，跳过")

    emit_dashboard_files(iter_dir, i, "DONE", started, time.time(),
                         data_path, summary_json, adapter_dir)
    done_flag.touch()
    log(f"########## {iter_name} done ##########")
    return True, new_prev


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main():
    args = parse_args()

    project_root = Path(__file__).resolve().parent.parent
    os.chdir(project_root)

    run_dir = Path(args.run_root) / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    log = Logger(run_dir / "loop.log")

    log("==================== single_node_loop (py) ====================")
    log(f"RUN_ID         = {args.run_id}")
    log(f"TOTAL_ITERS    = {args.total_iters}")
    log(f"START_ITER     = {args.start_iter}")
    log(f"RUN_DIR        = {run_dir}")
    log(f"ABS_DIR        = {args.abs_dir}")
    log(f"LLM_URL        = {args.llm_url}")
    log(f"LLM_MODEL      = {args.model}")
    log(f"EVENTS×GEN     = {args.events} × {args.generations} (event_workers={args.event_workers})")
    log(f"BASE_MODEL     = {args.base_model}")
    log(f"TRAIN_GPUS     = {args.train_gpus}")
    log(f"INIT_FROM_PREV = {args.init_from_prev}")
    log(f"INITIAL_ADAPTER= {args.initial_adapter or '<none>'}")
    log(f"SCRIPT_TARGET  = {args.script_target}")
    log(f"HOTSWAP        = {args.hotswap} (name={args.hotswap_name or args.model})")
    log(f"HOTSWAP_BASE   = {args.hotswap_base_url or '<auto-from-llm-url>'}")
    log(f"PROJECT_ROOT   = {project_root}")
    log("===============================================================")

    prev_adapter = args.initial_adapter
    try:
        for i in range(args.start_iter, args.total_iters):
            ok, prev_adapter = run_iteration(args, i, run_dir, project_root,
                                             prev_adapter, log)
            # 失败也继续下一轮（与原 sh 行为一致）
            del ok
    except KeyboardInterrupt:
        log("[main] KeyboardInterrupt，提前退出")

    log("")
    log("==================== single_node_loop 完成 ====================")
    log(f"RUN_DIR = {run_dir}")
    log(f"最新 adapter = {prev_adapter or '<none>'}")
    log.close()


if __name__ == "__main__":
    main()
