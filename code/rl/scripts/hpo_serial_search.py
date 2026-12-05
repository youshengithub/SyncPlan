#!/usr/bin/env python3
"""串行 Hyperopt 超参搜索：只搜索 single_node_loop.py 已暴露的参数。

============================================================================
使用命令（cd 到 llm_chain_rl 仓库根目录后执行，所有参数均有默认值）：

    python3 scripts/hpo_serial_search.py

想改搜索次数 / 迭代轮数等再加参数即可，例如：

    python3 scripts/hpo_serial_search.py --max-evals 30 --total-iters 10

依赖：pip install hyperopt
============================================================================

第一阶段搜索空间（5 个参数）：
    lr           loguniform(1e-6, 1e-3)
    grad_accum   choice [1, 2, 4, 8]
    kl_beta      choice [0, 1e-3, 3e-3, 1e-2, 3e-2]
    generations  choice [4, 6, 8]
    events       choice [128, 256]

目标函数：trial 目录下 rollout_summary.csv 最后 --tail-iters 轮的
avg_reward 均值（--objective 可切到 success_rate），hyperopt 最小化 -score。

记录文件（边搜索边写，中断也不丢已完成的 trial）：
    {run_root}/{run_prefix}_trials.jsonl  每个 trial 完成立即追加一行
    {run_root}/{run_prefix}_best.json     每次刷新最优后立即更新

vLLM 生命周期：
    - 传 --vllm-cmd 时：每个 trial 开始前都停掉旧实例、启动一个全新的
      vLLM 并等待 /health 就绪，trial 间完全独立（新实例天然从
      --vllm-cmd 里注册的初始 adapter 出发）。
    - 不传 --vllm-cmd 时：假设 vLLM 已在外部常驻，trial 间通过 hotswap
      重置 rl_adapter 回 --initial-adapter 保证独立。
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib import error as urlerror
from urllib import request as urlrequest

REPO_ROOT = Path(__file__).resolve().parent.parent
LOOP_SCRIPT = REPO_ROOT / "scripts" / "single_node_loop.py"

# 默认配置（都可用命令行参数覆盖）
DEFAULT_VLLM_CMD = (
    "CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 vllm serve /path/to/workspace/models/Qwen3.5-9B "
    "--served-model-name qwen3.5-9b --port 8000 --tensor-parallel-size 8 "
    "--max-model-len 19684 --max-num-seqs 256 --gpu-memory-utilization 0.5 "
    "--dtype bfloat16 --trust-remote-code --enable-lora --max-lora-rank 64 "
    "--max-loras 2 --max-cpu-loras 4 --disable-custom-all-reduce "
    "--lora-modules rl_adapter=/path/to/workspace/models/qwen3_5-9B_lora_eventGate "
    "loop_decision_4b_lora=/path/to/workspace/models/qwen3_5-9B_lora_loop "
    "--chat-template /path/to/workspace/models/qwen3_5_nothink_clean.jinja"
)
DEFAULT_BASE_MODEL = "/path/to/workspace/models/Qwen3.5-9B"
DEFAULT_INITIAL_ADAPTER = "/path/to/workspace/models/qwen3_5-9B_lora_eventGate"
DEFAULT_EVENT_DB_CSV = "/path/to/workspace/rl_train_datasets/train_table_117.csv"


# ---------------------------------------------------------------------------
# vLLM：启动一次 + 等待就绪 + 结束清理；trial 间仅 hotswap 重置 adapter
# ---------------------------------------------------------------------------

def _api_base(llm_url: str) -> str:
    return llm_url.rstrip("/").removesuffix("/v1")


def _make_rstate(seed: str):
    """构造 hyperopt 的 rstate。

    新版 hyperopt 直接调 rstate.integers()，要求 numpy Generator；
    老 numpy (<1.17) 没有 default_rng，退化到 RandomState。
    """
    if not str(seed).strip():
        return None
    import numpy as np
    if hasattr(np.random, "default_rng"):
        return np.random.default_rng(int(seed))
    return np.random.RandomState(int(seed))


def start_vllm(args: argparse.Namespace, log_path: Path) -> subprocess.Popen:
    """启动 vLLM（整个搜索过程只启动一次），返回进程句柄。"""
    env = os.environ.copy()
    env["VLLM_ALLOW_RUNTIME_LORA_UPDATING"] = "true"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_fp = open(log_path, "a", encoding="utf-8")
    proc = subprocess.Popen(
        args.vllm_cmd, shell=True, env=env,
        stdout=log_fp, stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    print(f"[hpo] vLLM 启动中 pid={proc.pid} log={log_path}", flush=True)
    return proc


def wait_vllm_ready(args: argparse.Namespace, proc: Optional[subprocess.Popen]) -> None:
    """轮询 /health 直到 vLLM 就绪；进程提前退出或超时则报错。"""
    url = _api_base(args.llm_url) + "/health"
    deadline = time.time() + args.vllm_wait_timeout
    t0 = time.time()
    while time.time() < deadline:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"vLLM 进程已退出 rc={proc.returncode}，请检查 vllm 日志")
        try:
            with urlrequest.urlopen(url, timeout=5) as resp:
                if resp.status == 200:
                    print(f"[hpo] vLLM 就绪 ({time.time() - t0:.1f}s)", flush=True)
                    return
        except (urlerror.URLError, OSError):
            pass
        time.sleep(5)
    raise TimeoutError(f"等待 vLLM 就绪超时（{args.vllm_wait_timeout}s）: {url}")


def stop_vllm(proc: Optional[subprocess.Popen]) -> None:
    if proc is None or proc.poll() is not None:
        return
    print(f"[hpo] 停止 vLLM pid={proc.pid}", flush=True)
    import signal

    def _kill(sig: int) -> None:
        try:
            os.killpg(proc.pid, sig)  # start_new_session=True，整组一起杀
        except (ProcessLookupError, PermissionError):
            proc.send_signal(sig)

    _kill(signal.SIGTERM)
    try:
        proc.wait(timeout=60)
    except subprocess.TimeoutExpired:
        _kill(signal.SIGKILL)
        proc.wait(timeout=30)


def _post_json(url: str, payload: Dict[str, Any], timeout: float) -> str:
    req = urlrequest.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urlrequest.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def reset_adapter(args: argparse.Namespace) -> None:
    """把 vLLM 上的 rl_adapter 重置回初始 adapter，让下个 trial 从头开始。"""
    base = _api_base(args.llm_url)
    _post_json(
        f"{base}/v1/unload_lora_adapter",
        {"lora_name": args.lora_name},
        timeout=args.hotswap_timeout,
    )
    _post_json(
        f"{base}/v1/load_lora_adapter",
        {"lora_name": args.lora_name, "lora_path": args.initial_adapter},
        timeout=args.hotswap_timeout,
    )
    time.sleep(args.reset_sleep)


# ---------------------------------------------------------------------------
# 目标函数
# ---------------------------------------------------------------------------

def evaluate_run(run_dir: Path, tail_iters: int) -> Optional[Dict[str, float]]:
    """从 rollout_summary.csv 读最后 tail_iters 轮，算 mean success_rate / avg_reward。"""
    csv_path = run_dir / "rollout_summary.csv"
    if not csv_path.is_file():
        return None
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if (r.get("iter") or "").strip()]
    if not rows:
        return None
    tail = rows[-tail_iters:]
    success = [float(r.get("success_rate") or 0.0) for r in tail]
    reward = [float(r.get("avg_reward") or 0.0) for r in tail]
    n_rows = sum(int(float(r.get("n_rows") or 0)) for r in tail)
    return {
        "success_rate": sum(success) / len(success),
        "avg_reward": sum(reward) / len(reward),
        "n_rows": float(n_rows),
        "n_iters_used": float(len(tail)),
    }


def build_loop_cmd(args: argparse.Namespace, run_id: str, params: Dict[str, Any]) -> List[str]:
    return [
        sys.executable, str(LOOP_SCRIPT),
        "--run-id", run_id,
        "--total-iters", str(args.total_iters),
        "--events", str(params["events"]),
        "--generations", str(params["generations"]),
        "--base-model", args.base_model,
        "--initial-adapter", args.initial_adapter,
        "--llm-url", args.llm_url,
        "--model", args.lora_name,
        "--lr", str(params["lr"]),
        "--grad-accum", str(params["grad_accum"]),
        "--kl-beta", str(params["kl_beta"]),
        "--temperature", str(args.temperature),
        "--max-tokens", str(args.max_tokens),
        "--event-workers", str(args.event_workers),
        "--event-db-csv", args.event_db_csv,
        "--seed", str(args.seed),
        "--train-gpus", args.train_gpus,
        "--run-root", str(args.run_root),
        "--init-from-prev",
        "--hotswap",
    ]


def main() -> None:
    ap = argparse.ArgumentParser(description="串行 Hyperopt 搜索 single_node_loop 超参")
    ap.add_argument("--max-evals", type=int, default=20, help="搜索 trial 数（串行执行）")
    ap.add_argument("--total-iters", type=int, default=10, help="每个 trial 内部跑的迭代轮数")
    ap.add_argument("--tail-iters", type=int, default=5, help="目标函数取最后 N 轮均值")
    ap.add_argument("--objective", choices=["avg_reward", "success_rate"], default="avg_reward",
                    help="目标指标：avg_reward（默认，训练真正优化的量）或 success_rate")
    ap.add_argument("--run-prefix", default="hpo", help="trial run-id 前缀")
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--temperature", type=float, default=0.7, help="固定 rollout 温度，不参与搜索")
    ap.add_argument("--hotswap-timeout", type=float, default=120.0)
    ap.add_argument("--reset-sleep", type=float, default=3.0,
                    help="重置 adapter 后等待秒数，再开始下一个 trial")
    # vLLM 托管（可选）
    ap.add_argument("--vllm-cmd", default=DEFAULT_VLLM_CMD,
                    help="完整 vllm serve 命令；默认启动本地 8 卡实例，传空串则假设外部已常驻")
    ap.add_argument("--vllm-wait-timeout", type=float, default=1800.0,
                    help="等待 vLLM /health 就绪的最长秒数")
    ap.add_argument("--keep-vllm", action="store_true",
                    help="搜索结束后不停止由本脚本启动的 vLLM")
    # 固定透传（与当前线上命令一致，不参与搜索）
    # 注意：--events 已移入搜索空间 hp.choice("events", [128, 256])，不再是固定参数
    ap.add_argument("--event-workers", type=int, default=32)
    ap.add_argument("--seed", default="42")
    ap.add_argument("--train-gpus", default="0,1,2,3,4,5,6,7")
    ap.add_argument("--llm-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--lora-name", default="rl_adapter")
    ap.add_argument("--run-root", default="/path/to/workspace/runs/single_node_loop")
    ap.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    ap.add_argument("--initial-adapter", default=DEFAULT_INITIAL_ADAPTER)
    ap.add_argument("--event-db-csv", default=DEFAULT_EVENT_DB_CSV)
    args = ap.parse_args()

    try:
        from hyperopt import STATUS_OK, Trials, fmin, hp, tpe
    except ImportError:
        print("[hpo] 缺少依赖，请先安装：pip install hyperopt", file=sys.stderr)
        sys.exit(1)

    run_root = Path(args.run_root)
    run_root.mkdir(parents=True, exist_ok=True)
    trials_log = run_root / f"{args.run_prefix}_trials.jsonl"
    summary_path = run_root / f"{args.run_prefix}_best.json"

    # vLLM：每个 trial 都停掉旧进程、启动一个全新实例并等待就绪，
    # 保证 trial 间完全独立（新实例从 --vllm-cmd 注册的初始 adapter 出发）。
    vllm_log = run_root / f"{args.run_prefix}_vllm.log"
    vllm_state: Dict[str, Optional[subprocess.Popen]] = {"proc": None}

    def restart_vllm() -> None:
        if not args.vllm_cmd:
            return  # 外部常驻 vLLM，不托管生命周期
        stop_vllm(vllm_state["proc"])
        vllm_state["proc"] = start_vllm(args, vllm_log)
        wait_vllm_ready(args, vllm_state["proc"])

    if not args.vllm_cmd:
        wait_vllm_ready(args, None)  # 仅确认外部 vLLM 已就绪

    space = {
        "lr": hp.loguniform("lr", math.log(1e-6), math.log(1e-5)),
        "grad_accum": hp.choice("grad_accum", [4]),
        "kl_beta": hp.choice("kl_beta", [1e-3]),
        "generations": hp.choice("generations", [8]),
        "events": hp.choice("events", [128, 256]),
    }

    trials = Trials()
    counter = {"tid": 0, "best_loss": float("inf")}

    def objective(params: Dict[str, Any]) -> Dict[str, Any]:
        tid = counter["tid"]
        counter["tid"] += 1
        run_id = f"{args.run_prefix}_t{tid:03d}"
        run_dir = run_root / run_id
        print(f"\n[hpo] ===== trial {tid} / {args.max_evals - 1} -> {run_id} =====", flush=True)
        print(f"[hpo] params: {json.dumps(params, ensure_ascii=False)}", flush=True)

        # 每个 trial 先重启一个全新 vLLM（停掉旧实例 -> 启动 -> 等待就绪）
        record: Dict[str, Any] = {"tid": tid, "run_id": run_id, "params": params}
        if args.vllm_cmd:
            try:
                restart_vllm()
                record["vllm_restarted"] = True
            except Exception as exc:  # noqa: BLE001
                record["vllm_restarted"] = False
                record["error"] = repr(exc)
                record["status"] = "failed"
                record["loss"] = 1.0
                with trials_log.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
                print(f"[hpo] trial {tid} aborted: vLLM 启动失败 {exc!r}", flush=True)
                return {"loss": 1.0, "status": STATUS_OK}

        cmd = build_loop_cmd(args, run_id, params)
        t0 = time.time()
        returncode = -1
        try:
            returncode = subprocess.run(cmd, cwd=str(REPO_ROOT), check=False).returncode
        except Exception as exc:  # noqa: BLE001
            record["error"] = repr(exc)
        record["returncode"] = returncode
        record["elapsed_sec"] = round(time.time() - t0, 1)

        # 外部常驻 vLLM 时才需要 hotswap 重置 adapter；
        # 自托管模式下每个 trial 的 vLLM 都是全新实例，天然从初始 adapter 出发
        if not args.vllm_cmd:
            try:
                reset_adapter(args)
                record["adapter_reset"] = True
            except Exception as exc:  # noqa: BLE001
                record["adapter_reset"] = False
                record["reset_error"] = repr(exc)
                print(f"[hpo] WARN: adapter 重置失败: {exc!r}", flush=True)

        metrics = evaluate_run(run_dir, args.tail_iters)
        if metrics is None or returncode != 0:
            loss = 1.0  # 失败 trial 给最差分，让 TPE 学会避开
            record["status"] = "failed"
        else:
            record["status"] = "ok"
            record.update(metrics)
            loss = -metrics[args.objective]
        record["loss"] = loss

        # 每个 trial 完成立即落盘：明细追加一行，刷新最优时同步更新 best.json
        with trials_log.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        if loss < counter["best_loss"]:
            counter["best_loss"] = loss
            summary_path.write_text(json.dumps({
                "best_params": params,
                "best_loss": loss,
                "objective": args.objective,
                "best_run_id": run_id,
                "avg_reward": record.get("avg_reward"),
                "success_rate": record.get("success_rate"),
                "n_trials_done": counter["tid"],
                "trials_log": str(trials_log),
            }, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"[hpo] new best: loss={loss:.6f} params={json.dumps(params)}", flush=True)
        print(f"[hpo] trial {tid} done: status={record['status']} loss={loss:.6f} "
              f"avg_reward={record.get('avg_reward')} success_rate={record.get('success_rate')}",
              flush=True)
        return {"loss": loss, "status": STATUS_OK}

    try:
        best = fmin(
            fn=objective,
            space=space,
            algo=tpe.suggest,
            max_evals=args.max_evals,
            trials=trials,
            rstate=_make_rstate(args.seed),
            show_progressbar=False,
        )
    finally:
        if not args.keep_vllm:
            stop_vllm(vllm_state["proc"])

    if trials.trials:
        from hyperopt import space_eval

        best_params = space_eval(space, best)  # choice 参数从索引还原成真实取值
        best_loss = min(t["result"]["loss"] for t in trials.trials)
        summary = {
            "best_params": best_params,
            "best_loss": best_loss,
            "objective": args.objective,
            "n_trials_done": counter["tid"],
            "trials_log": str(trials_log),
        }
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print("\n[hpo] ===== 搜索完成 =====", flush=True)
        print(f"[hpo] best params: {json.dumps(best_params, ensure_ascii=False)}", flush=True)
        print(f"[hpo] best loss  : {best_loss:.6f} (objective={args.objective})", flush=True)
    else:
        print("\n[hpo] 搜索结束但没有任何完成的 trial", flush=True)
    print(f"[hpo] 明细: {trials_log}", flush=True)
    print(f"[hpo] 汇总: {summary_path}", flush=True)


if __name__ == "__main__":
    main()
