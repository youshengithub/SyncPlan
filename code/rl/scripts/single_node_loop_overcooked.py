#!/usr/bin/env python3
"""单机循环 rollout + 训练（Overcooked SyncPlan Director 版本）。

每轮迭代:
  1. python3 experiments/batch_rollout_grpo.py ...  →  grpo_data.jsonl
  2. python -m llm_chain_rl.train_grpo ...          →  LoRA adapter
  3. (可选) hotswap: 把新 adapter 推到 vLLM

与 HoK 版本（single_node_loop.py）的唯一区别：
  - 第 1 步调用 batch_rollout_grpo.py 而非 llm_chain_rl.collect
  - 其余训练/hotswap 逻辑完全相同，不修改 llm_chain_rl 任何代码

用法示例:

  # ── 示例 1：LoRA 微调模式（默认）──────────────────────────────────────
  # vLLM 加载基座模型 + LoRA adapter，每轮 hotswap 新 adapter
  cd /path/to/workspace/llm_chain_rl
  CUDA_VISIBLE_DEVICES=0,1,2,3 python3 scripts/single_node_loop_overcooked.py \\
      --run-id overcooked_lora_test \\
      --total-iters 30 \\
      --seeds 5 --rollouts-per-seed 4 --workers 4 \\
      --layout symmetric_room \\
      --base-model /path/to/workspace/models/Qwen2.5-7B-Instruct \\
      --train-gpus 0,1 \\
      --vllm-gpus 2,3 \\
      --vllm-port 8081 \\
      --prune-top-k 5

  # ── 示例 2：全量微调模式（full-tune）──────────────────────────────────
  # 每轮在上一轮 merged 模型基础上继续全量微调，vLLM 重新加载新模型
  cd /path/to/workspace/llm_chain_rl
  CUDA_VISIBLE_DEVICES=0,1,2,3 python3 scripts/single_node_loop_overcooked.py \\
      --run-id overcooked_full_tune_test \\
      --total-iters 30 \\
      --seeds 5 --rollouts-per-seed 4 --workers 4 \\
      --layout symmetric_room \\
      --base-model /path/to/workspace/models/Qwen2.5-7B-Instruct \\
      --train-gpus 0,1 \\
      --vllm-gpus 2,3 \\
      --vllm-port 8081 \\
      --full-tune \\
      --prune-top-k 5

  # ── 示例 3：全量微调 + 已有 vLLM 服务（外部启动）─────────────────────
  # 先手动启动 vLLM（不带 --enable-lora），脚本检测到后直接使用
  CUDA_VISIBLE_DEVICES=2,3 vllm serve /path/to/workspace/models/Qwen2.5-7B-Instruct \\
      --served-model-name qwen2.5-7b \\
      --tensor-parallel-size 2 \\
      --port 8081 --max-model-len 9684 \\
      --gpu-memory-utilization 0.9 --dtype bfloat16 &

  CUDA_VISIBLE_DEVICES=0,1 python3 scripts/single_node_loop_overcooked.py \\
      --run-id overcooked_full_tune_ext \\
      --total-iters 30 \\
      --base-model /path/to/workspace/models/Qwen2.5-7B-Instruct \\
      --train-gpus 0,1 \\
      --vllm-port 8081 \\
      --full-tune

  # ── 示例 4：LoRA 模式 + 断点续跑 ─────────────────────────────────────
  # 已有 run 目录，从第 10 轮继续（自动检测已完成轮次）
  python3 scripts/single_node_loop_overcooked.py \\
      --run-id overcooked_lora_test \\
      --total-iters 50 \\
      --base-model /path/to/workspace/models/Qwen2.5-7B-Instruct \\
      --train-gpus 0,1 --vllm-gpus 2,3
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import signal
import subprocess
import sys
import time
import urllib.request
import urllib.error
from datetime import datetime
from pathlib import Path
from typing import List, Optional

# batch_rollout_grpo.py 的路径
OVERCOOKED_DIR = Path(__file__).resolve().parent.parent.parent / "Adaptive-ToM" / "overcooked"
BATCH_ROLLOUT_SCRIPT = OVERCOOKED_DIR / "experiments" / "batch_rollout_grpo.py"

# ============================================================
# 默认值
# ============================================================
DEFAULTS = {
    # 通用
    "run_root":    "/tmp/overcooked_rl_runs",
    "total_iters": 10,
    # Overcooked rollout
    "seeds":            5,
    "rollouts_per_seed": 4,
    "workers":         4,
    "layout":          "",  # 空字符串表示随机选择布局
    "dynamic_events":  False,
    "horizon":         100,
    "model_name":      "models/gemini-2.5-flash",
    "rollout_timeout": 1800,
    "reward_config":   str(OVERCOOKED_DIR / "experiments" / "overcooked_reward_config.yaml"),
    "zero_shot":       False,
    "use_training_instruction": True,   # 默认与 SFT 训练保持一致
    "env_fragments":   str(OVERCOOKED_DIR / "../../SyncPlan/prompts/overcooked/env_fragments_state_only.yaml"),
    "temperature":     0.9,             # LLM 采样温度，GRPO rollout 建议 0.7~1.0
    # 训练
    "base_model":        "/path/to/workspace/models/sftv3_merged_qwen25_7b",
    "train_gpus":        "0,1,2,3",
    "epochs":            1,
    "batch_size":        1,
    "grad_accum":        1,
    "lr":                5e-6,
    "lora_rank":         16,
    "lora_alpha":        32,
    "kl_beta":           0.05,
    "clip_eps":          0.2,
    "max_len":           4096,
    "min_group_size":    2,
    "train_master_port": 29500,
    # hotswap
    "hotswap_timeout": 120,
}


# ============================================================
# 日志
# ============================================================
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


# ============================================================
# 命令行解析
# ============================================================
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="单机循环 rollout + 训练（Overcooked 版）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    g = p.add_argument_group("通用")
    g.add_argument("--run-id", default=f"overcooked_{datetime.now().strftime('%y%m%d_%H%M%S')}")
    g.add_argument("--total-iters",  type=int, default=DEFAULTS["total_iters"])
    g.add_argument("--run-root",     default=DEFAULTS["run_root"])
    g.add_argument("--start-iter",   type=int, default=0)
    g.add_argument("--no-skip-done", dest="skip_done", action="store_false")
    g.set_defaults(skip_done=True)
    g.add_argument("--only-collect", action="store_true", help="只跑 rollout，不训练")
    g.add_argument("--only-train",   action="store_true", help="只训练，不跑 rollout")
    g.add_argument("--init-from-prev", action="store_true",
                   help="每轮训练用上一轮 adapter 作为 init-adapter（链式）")
    g.add_argument("--initial-adapter", default="", help="第 0 轮 init-adapter 路径")

    g = p.add_argument_group("Hotswap")
    g.add_argument("--hotswap",          action="store_true")
    g.add_argument("--hotswap-name",     default="")
    g.add_argument("--hotswap-base-url", default="")
    g.add_argument("--hotswap-timeout",  type=int, default=DEFAULTS["hotswap_timeout"])

    g = p.add_argument_group("Overcooked Rollout")
    g.add_argument("--seeds",          type=int, default=DEFAULTS["seeds"],
                   help="随机种子数量")
    g.add_argument("--rollouts-per-seed", type=int, default=DEFAULTS["rollouts_per_seed"],
                   help="每个种子运行的局数")
    g.add_argument("--workers",        type=int, default=DEFAULTS["workers"],
                   help="并发数（syncplan_director 调 LLM，不宜过高）")
    g.add_argument("--layout",         default=DEFAULTS["layout"],
                   help="布局名称（symmetric_room / simple / random0 等）")
    g.add_argument("--dynamic-events", action="store_true",
                   help="启用动态事件")
    g.add_argument("--horizon",        type=int, default=DEFAULTS["horizon"])
    g.add_argument("--model-name",     default=DEFAULTS["model_name"],
                   help="LLM 模型名称（传给 overcooked main.py）")
    g.add_argument("--rollout-timeout", type=int, default=DEFAULTS["rollout_timeout"],
                   help="单局超时秒数")
    g.add_argument("--reward-config",  default=DEFAULTS["reward_config"],
                   help="自定义 reward 配置文件路径（YAML）")
    g.add_argument("--zero-shot",      action="store_true",
                   help="使用 zero-shot system prompt")
    g.add_argument("--use-training-instruction", action="store_true",
                   default=DEFAULTS["use_training_instruction"],
                   help="使用 training_instruction 字段作为 system prompt，与 SFT 训练保持一致（推荐）")
    g.add_argument("--env-fragments",  default=DEFAULTS["env_fragments"],
                   help="env_fragments.yaml 路径")
    g.add_argument("--temperature",    type=float, default=DEFAULTS["temperature"],
                   help="LLM 采样温度（默认 0.9）。GRPO rollout 时建议 0.7~1.0 以产生足够多样性。")

    g = p.add_argument_group("Train")
    g.add_argument("--base-model",       default=DEFAULTS["base_model"])
    g.add_argument("--train-gpus",       default=DEFAULTS["train_gpus"])
    g.add_argument("--epochs",           type=int,   default=DEFAULTS["epochs"])
    g.add_argument("--batch-size",       type=int,   default=DEFAULTS["batch_size"])
    g.add_argument("--grad-accum",       type=int,   default=DEFAULTS["grad_accum"])
    g.add_argument("--lr",               type=float, default=DEFAULTS["lr"])
    g.add_argument("--lora-rank",        type=int,   default=DEFAULTS["lora_rank"])
    g.add_argument("--lora-alpha",       type=int,   default=DEFAULTS["lora_alpha"])
    g.add_argument("--kl-beta",          type=float, default=DEFAULTS["kl_beta"])
    g.add_argument("--clip-eps",         type=float, default=DEFAULTS["clip_eps"])
    g.add_argument("--max-len",          type=int,   default=DEFAULTS["max_len"])
    g.add_argument("--min-group-size",   type=int,   default=DEFAULTS["min_group_size"])
    g.add_argument("--ds-config",        default="",
                   help="DeepSpeed 配置（默认 configs/ds_zero2.json）")
    g.add_argument("--train-master-port", type=int,  default=DEFAULTS["train_master_port"])
    g.add_argument("--force-single-proc", action="store_true")
    g.add_argument("--full-tune", action="store_true",
                   help="全参数微调模式：跳过 LoRA，直接训练并保存完整模型")
    g.add_argument("--prune-top-k", type=int, default=3,
                   help="滚动剪枝时保留的最优 adapter 数量（0 表示不剪枝）")

    g = p.add_argument_group("Full-Tune vLLM")
    g.add_argument("--vllm-port", type=int, default=8081,
                   help="full-tune 模式下 vLLM 服务端口")
    g.add_argument("--vllm-gpus", default="",
                   help="full-tune 模式下 vLLM 使用的 GPU（如 '1,2,3,4'），默认不设置 CUDA_VISIBLE_DEVICES")
    g.add_argument("--vllm-served-model-name", default="",
                   help="vLLM --served-model-name，默认与 --hotswap-name 相同（rl_adapter）")
    g.add_argument("--vllm-tensor-parallel", type=int, default=1,
                   help="vLLM --tensor-parallel-size")
    g.add_argument("--vllm-max-model-len", type=int, default=9684,
                   help="vLLM --max-model-len")
    g.add_argument("--vllm-max-num-seqs", type=int, default=128,
                   help="vLLM --max-num-seqs")
    g.add_argument("--vllm-gpu-mem-util", type=float, default=0.9,
                   help="vLLM --gpu-memory-utilization")
    g.add_argument("--vllm-startup-timeout", type=int, default=300,
                   help="等待 vLLM 就绪的最长秒数")

    return p.parse_args()


# ============================================================
# Full-Tune 模式：vLLM 重启逻辑
# ============================================================
def _kill_port(port: int, log: Optional[Logger] = None):
    """Kill 占用指定端口的所有进程。"""
    try:
        result = subprocess.run(
            ["lsof", "-ti", f"tcp:{port}"],
            capture_output=True, text=True,
        )
        pids = result.stdout.strip().split()
        for pid in pids:
            if pid:
                try:
                    os.kill(int(pid), signal.SIGTERM)
                    if log:
                        log(f"[vllm] kill PID={pid} (port={port})")
                except ProcessLookupError:
                    pass
        if pids:
            time.sleep(3)  # 等待进程退出
            # 再强制 kill 残留
            for pid in pids:
                if pid:
                    try:
                        os.kill(int(pid), signal.SIGKILL)
                    except ProcessLookupError:
                        pass
    except FileNotFoundError:
        # lsof 不存在，尝试 fuser
        try:
            subprocess.run(["fuser", "-k", f"{port}/tcp"], check=False)
        except FileNotFoundError:
            if log:
                log(f"[vllm] 警告：无法找到 lsof/fuser，无法 kill 端口 {port}")


def _wait_vllm_ready(port: int, timeout: int, log: Optional[Logger] = None) -> bool:
    """轮询 /health 直到就绪或超时，返回是否成功。"""
    url = f"http://localhost:{port}/health"
    deadline = time.time() + timeout
    if log:
        log(f"[vllm] 等待 vLLM 就绪 port={port} timeout={timeout}s ...")
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=5) as resp:
                if resp.status == 200:
                    if log:
                        log(f"[vllm] vLLM 已就绪 port={port}")
                    return True
        except Exception:
            pass
        time.sleep(5)
    if log:
        log(f"[vllm] 等待超时 port={port}")
    return False


def _is_vllm_running(port: int) -> bool:
    """检查 vLLM 是否已在运行（/health 返回 200）。"""
    try:
        with urllib.request.urlopen(f"http://localhost:{port}/health", timeout=5) as resp:
            return resp.status == 200
    except Exception:
        return False


def start_vllm_for_full_tune(model_path: str, args, log: Logger,
                              log_path: Optional[Path] = None) -> bool:
    """
    启动 vLLM 服务（full-tune 模式专用）。
    参考命令：
      CUDA_VISIBLE_DEVICES=1,2,3,4 vllm serve <model_path> \\
          --served-model-name <name> --tensor-parallel-size 1 \\
          --port <port> --max-model-len 9684 --max-num-seqs 128 \\
          --gpu-memory-utilization 0.9 --dtype bfloat16 \\
          --trust-remote-code --enable-lora \\
          --max-lora-rank 64 --max-loras 2 --max-cpu-loras 4 \\
          --disable-custom-all-reduce \\
          --lora-modules rl_adapter=<lora_path>
    full-tune 模式下不需要 --enable-lora，直接加载完整模型。
    """
    port = args.vllm_port
    served_name = args.vllm_served_model_name or args.hotswap_name or "rl_adapter"
    tp = args.vllm_tensor_parallel
    max_model_len = args.vllm_max_model_len
    max_num_seqs = args.vllm_max_num_seqs
    gpu_mem_util = args.vllm_gpu_mem_util

    cmd = [
        "vllm", "serve", model_path,
        "--served-model-name", served_name,
        "--tensor-parallel-size", str(tp),
        "--port", str(port),
        "--max-model-len", str(max_model_len),
        "--max-num-seqs", str(max_num_seqs),
        "--gpu-memory-utilization", str(gpu_mem_util),
        "--dtype", "bfloat16",
        "--trust-remote-code",
        "--disable-custom-all-reduce",
    ]

    env = os.environ.copy()
    if args.vllm_gpus:
        env["CUDA_VISIBLE_DEVICES"] = args.vllm_gpus

    log(f"[vllm] 启动 vLLM: port={port} model={model_path}")
    log(f"[vllm] $ CUDA_VISIBLE_DEVICES={args.vllm_gpus or '<inherit>'} {' '.join(shlex.quote(c) for c in cmd)}")

    if log_path is None:
        log_path = Path("/tmp") / f"vllm_full_tune_port{port}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    with open(log_path, "w", encoding="utf-8") as fout:
        proc = subprocess.Popen(
            cmd, stdout=fout, stderr=fout,
            env=env, start_new_session=True,
        )
    log(f"[vllm] 已在后台启动 PID={proc.pid} log={log_path}")

    return _wait_vllm_ready(port, args.vllm_startup_timeout, log)


def restart_vllm_for_full_tune(model_path: str, args, log: Logger,
                                log_path: Optional[Path] = None) -> bool:
    """
    停止旧 vLLM 进程，用新模型路径重新启动。
    在 full-tune 每轮训练完成后调用。
    """
    port = args.vllm_port
    log(f"[vllm] 准备重启 vLLM（full-tune 新模型）: port={port} model={model_path}")
    _kill_port(port, log)
    time.sleep(2)
    return start_vllm_for_full_tune(model_path, args, log, log_path)


# ============================================================
# 子进程：流式输出到 log 文件 + 控制台
# ============================================================
def run_streaming(cmd: List[str], log_path: Path, env: Optional[dict] = None,
                  cwd: Optional[Path] = None, log: Optional[Logger] = None) -> int:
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


# ============================================================
# Hotswap（与 HoK 版本完全相同）
# ============================================================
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


def hotswap_lora(base_url: str, lora_name: str, lora_path: str,
                 timeout: int, log: Logger) -> bool:
    load_url = base_url.rstrip("/") + "/v1/load_lora_adapter" if base_url else ""
    unload_url = base_url.rstrip("/") + "/v1/unload_lora_adapter" if base_url else ""
    log("[hotswap] ============================================================")
    log(f"[hotswap] 准备推送 LoRA 到 vLLM")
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


# ============================================================
# Dashboard 兼容文件（与 HoK 版本相同）
# ============================================================
def emit_dashboard_files(
    iter_dir: Path, iteration: int, stage: str,
    started_at: float, finished_at: float,
    data_path: Path, adapter_dir: Path,
):
    iter_dir.mkdir(parents=True, exist_ok=True)
    state = {
        "iteration": iteration, "stage": stage,
        "started_at": started_at, "updated_at": finished_at,
        "stage_attempt": 1, "last_error": "",
        "metrics": {},
    }
    (iter_dir / "state.json").write_text(json.dumps(state, ensure_ascii=False, indent=2))
    manifest = {
        "iteration": iteration,
        "data_path": str(data_path),
        "adapter_path": str(adapter_dir),
    }
    (iter_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))

    # reward_records.jsonl（从 grpo_data.jsonl 提取 reward，供 dashboard 可视化）
    if data_path.is_file():
        rdir = iter_dir / "reward"
        rdir.mkdir(parents=True, exist_ok=True)
        out = rdir / "reward_records.jsonl"
        with open(data_path, "r", encoding="utf-8") as fin, \
             open(out, "w", encoding="utf-8") as fout:
            for line in fin:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                fout.write(json.dumps({
                    "total":    float(rec.get("reward", 0.0)),
                    "group_id": rec.get("group_id", ""),
                }, ensure_ascii=False) + "\n")


# ============================================================
# 构建 Overcooked rollout 命令
# ============================================================
def build_collect_cmd(args, data_path: Path, exp_name: str) -> List[str]:
    """
    构建 batch_rollout_grpo.py 的调用命令。
    与 HoK 的 build_collect_cmd 对应，但调用 overcooked 脚本。
    """
    cmd = [
        sys.executable, str(BATCH_ROLLOUT_SCRIPT),
        "--seeds",          str(args.seeds),
        "--rollouts-per-seed", str(args.rollouts_per_seed),
        "--workers",       str(args.workers),
        "--layout",       args.layout,
        "--horizon",      str(args.horizon),
        "--exp-name",     exp_name,
        "--model-name",   args.model_name,
        "--output",       str(data_path),
        "--timeout",      str(args.rollout_timeout),
    ]
    if args.dynamic_events:
        cmd.append("--dynamic-events")
    if args.reward_config:
        cmd += ["--reward-config", args.reward_config]
    if args.zero_shot:
        cmd.append("--zero-shot")
    if getattr(args, "use_training_instruction", False):
        cmd.append("--use-training-instruction")
    if args.env_fragments:
        cmd += ["--env-fragments", args.env_fragments]
    temperature = getattr(args, "temperature", 0.9)
    cmd += ["--temperature", str(temperature)]
    return cmd


# ============================================================
# 构建训练命令（与 HoK 版本完全相同）
# ============================================================
def build_train_cmd(args, data_path: Path, adapter_dir: Path,
                    init_adapter: str, project_root: Path):
    train_args = [
        "--data",         str(data_path),
        "--output",       str(adapter_dir),
        "--model",        args.base_model,
        "--lr",           str(args.lr),
        "--epochs",       str(args.epochs),
        "--batch-size",   str(args.batch_size),
        "--grad-accum",   str(args.grad_accum),
        "--max-len",      str(args.max_len),
        "--lora-rank",    str(args.lora_rank),
        "--lora-alpha",   str(args.lora_alpha),
        "--kl-beta",      str(args.kl_beta),
        "--clip-eps",     str(args.clip_eps),
        "--min-group-size", str(args.min_group_size),
    ]
    if getattr(args, "full_tune", False):
        train_args.append("--full-tune")
    if init_adapter:
        train_args += ["--init-adapter", init_adapter]
    if getattr(args, "use_trl", False):
        train_args.append("--use-trl")

    num_gpus = len([x for x in args.train_gpus.split(",") if x.strip()])
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = args.train_gpus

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


# ============================================================
# Top-K adapter 剪枝（节约磁盘空间）
# ============================================================
def prune_adapters(run_dir: Path, top_k: int = 3, log: Optional[Logger] = None,
                   protected: Optional[str] = None):
    """
    扫描 run_dir 下所有已完成 iter 的 adapter，按指标排序后只保留 top_k。
    排序优先级：TAR（降序）> AED（升序，越小越好）> actionsteps（升序）。
    只删除 adapter/ 子目录，保留 grpo_data.jsonl / collect.log / train.log 等其他文件。
    """
    import shutil

    def _read_metrics(iter_dir: Path):
        """从 reward_records.jsonl 读取 TAR / AED / actionsteps，返回 dict 或 None。"""
        rr = iter_dir / "reward_records.jsonl"
        if not rr.is_file():
            # 尝试从 grpo_data.jsonl 提取
            rr = iter_dir / "grpo_data.jsonl"
        if not rr.is_file():
            return None
        try:
            records = []
            with open(rr, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        records.append(json.loads(line))
            if not records:
                return None
            n = len(records)
            # task_completion 是 0~1 的浮点数，>0.5 视为成功
            successes = sum(1 for r in records if float(r.get("task_completion", 0)) > 0.5)
            tar = successes / n if n > 0 else 0.0
            aed_vals = [r.get("completion_steps") for r in records
                        if float(r.get("task_completion", 0)) > 0.5
                        and r.get("completion_steps") is not None]
            aed = sum(aed_vals) / len(aed_vals) if aed_vals else float("inf")
            step_vals = [r.get("movement_steps") for r in records
                         if r.get("movement_steps") is not None]
            action_steps = sum(step_vals) / len(step_vals) if step_vals else float("inf")
            return {"tar": tar, "aed": aed, "action_steps": action_steps}
        except Exception:
            return None

    # 收集所有有 adapter 目录且已完成的 iter
    candidates = []
    for iter_dir in sorted(run_dir.iterdir()):
        if not iter_dir.is_dir():
            continue
        if not (iter_dir / ".iter_done").is_file():
            continue
        adapter_dir = iter_dir / "adapter"
        if not adapter_dir.is_dir():
            continue
        # full-tune 输出目录有 config.json；lora 输出目录有 adapter_config.json
        # 两者都视为有效，均纳入剪枝候选
        metrics = _read_metrics(iter_dir)
        if metrics is None:
            # 无法读取指标，给最低优先级
            metrics = {"tar": -1.0, "aed": float("inf"), "action_steps": float("inf")}
        candidates.append((iter_dir, adapter_dir, metrics))

    if len(candidates) <= top_k:
        return  # 不足 top_k，无需删除

    # 排序：TAR 降序，AED 升序，actionsteps 升序
    candidates.sort(key=lambda x: (-x[2]["tar"], x[2]["aed"], x[2]["action_steps"]))

    keep = set(str(c[1]) for c in candidates[:top_k])

    # 强制保留最新一轮（iter 编号最大）的 adapter，避免删掉当前轮导致 init_from_prev 失效
    latest_adapter = max(candidates, key=lambda x: x[0].name)[1]
    keep.add(str(latest_adapter))

    # full-tune 模式：额外保护当前 vLLM 正在加载的模型目录
    if protected:
        keep.add(str(protected))

    for iter_dir, adapter_dir, metrics in candidates[top_k:]:
        if str(adapter_dir) not in keep:
            try:
                shutil.rmtree(str(adapter_dir))
                msg = (f"[prune] 删除 adapter {adapter_dir.parent.name}/adapter  "
                       f"TAR={metrics['tar']:.3f} AED={metrics['aed']:.1f} "
                       f"steps={metrics['action_steps']:.1f}")
                if log:
                    log(msg)
                else:
                    print(msg, flush=True)
            except Exception as e:
                if log:
                    log(f"[prune] 删除失败 {adapter_dir}: {e}")


# ============================================================
# 每轮统计摘要
# ============================================================
def _print_iter_stats(reward_records_path: Path, iter_name: str, log: Logger):
    """读取 reward_records.jsonl，打印本轮关键指标的均值统计。"""
    if not reward_records_path.is_file():
        return
    try:
        records = []
        with open(reward_records_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        if not records:
            return

        # 按 run_dir 去重（每局只取第一条样本，避免同一局多个 LLM 调用重复计算）
        seen = {}
        for r in records:
            rd = r.get("run_dir", "")
            if rd not in seen:
                seen[rd] = r
        games = list(seen.values())
        n = len(games)

        def mean(key):
            vals = [g[key] for g in games if key in g and g[key] is not None]
            return sum(vals) / len(vals) if vals else 0.0

        task_rate    = mean("task_completion") * 100   # 达成率 %
        avg_reward   = mean("reward")
        avg_score    = mean("score")
        avg_steps    = mean("completion_steps")
        avg_movement = mean("movement_steps")
        avg_replan   = mean("replan_count")
        avg_deadlock = mean("deadlock_count")
        avg_llm      = mean("llm_call_count")

        log(f"[stats] ===== {iter_name} 本轮统计（共 {n} 局）=====")
        log(f"[stats]   达成率       : {task_rate:.1f}%")
        log(f"[stats]   平均 reward  : {avg_reward:.4f}")
        log(f"[stats]   平均得分     : {avg_score:.1f}")
        log(f"[stats]   平均完成步数 : {avg_steps:.1f}  (movement={avg_movement:.1f})")
        log(f"[stats]   平均重规划   : {avg_replan:.2f}  deadlock={avg_deadlock:.2f}  llm_calls={avg_llm:.2f}")

        # reward 分量
        r_task  = mean("r_task")
        r_eff   = mean("r_efficiency")
        r_prog  = mean("r_progress")
        r_repl  = mean("r_replan")
        log(f"[stats]   reward 分量  : task={r_task:.3f}  eff={r_eff:.3f}  prog={r_prog:.3f}  replan={r_repl:.3f}")
        log(f"[stats] {'=' * 50}")
    except Exception as e:
        log(f"[stats] 统计失败: {e}")


# ============================================================
# 一轮迭代
# ============================================================
def run_iteration(args, i: int, run_dir: Path, project_root: Path,
                  prev_adapter: str, log: Logger):
    iter_name  = f"iter_{i:04d}"
    iter_dir   = run_dir / iter_name
    data_path  = iter_dir / "grpo_data.jsonl"
    adapter_dir = iter_dir / "adapter"
    collect_log = iter_dir / "collect.log"
    train_log   = iter_dir / "train.log"
    done_flag   = iter_dir / ".iter_done"
    iter_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()

    log("")
    log(f"########## {iter_name} ({i}/{args.total_iters}) ##########")

    if done_flag.is_file() and args.skip_done:
        log(f"[skip] {iter_name} 已完成")
        emit_dashboard_files(iter_dir, i, "DONE", started, time.time(),
                             data_path, adapter_dir)
        return True, str(adapter_dir) if adapter_dir.is_dir() else prev_adapter

    # ---- 1. Rollout（Overcooked）----
    if not args.only_train:
        exp_name = f"{args.run_id}_{iter_name}"
        log(f"[collect] 开始 Overcooked rollout → {data_path}")
        if data_path.is_file():
            data_path.unlink()

        rc = run_streaming(
            build_collect_cmd(args, data_path, exp_name),
            collect_log, log=log,
            cwd=OVERCOOKED_DIR,
        )
        if rc != 0:
            log(f"[collect] FAILED rc={rc}，跳过本轮")
            emit_dashboard_files(iter_dir, i, "FAILED", started, time.time(),
                                 data_path, adapter_dir)
            return False, prev_adapter

        if not (data_path.is_file() and data_path.stat().st_size > 0):
            log(f"[collect] 输出为空 {data_path}")
            emit_dashboard_files(iter_dir, i, "FAILED", started, time.time(),
                                 data_path, adapter_dir)
            return False, prev_adapter

        n_lines = sum(1 for _ in open(data_path))
        log(f"[collect] 完成: {data_path} ({n_lines} records)")

        # ---- 打印每轮统计摘要 ----
        reward_records_path = data_path.parent / "reward_records.jsonl"
        _print_iter_stats(reward_records_path, iter_name, log)

        emit_dashboard_files(iter_dir, i, "ROLLOUT", started, time.time(),
                             data_path, adapter_dir)

    if args.only_collect:
        emit_dashboard_files(iter_dir, i, "DONE", started, time.time(),
                             data_path, adapter_dir)
        done_flag.touch()
        log(f"[only-collect] {iter_name} 完成")
        return True, prev_adapter

    # ---- 2. Train（与 HoK 完全相同）----
    if not (data_path.is_file() and data_path.stat().st_size > 0):
        log(f"[train] 数据不存在或为空，跳过")
        emit_dashboard_files(iter_dir, i, "FAILED", started, time.time(),
                             data_path, adapter_dir)
        return False, prev_adapter

    init_adapter = ""
    log(f"[train-init] init_from_prev={args.init_from_prev} full_tune={getattr(args, 'full_tune', False)} prev_adapter={prev_adapter or '<none>'}")
    if getattr(args, "full_tune", False):
        if args.init_from_prev and prev_adapter and Path(prev_adapter).is_dir():
            # full-tune 链式模式：把上一轮完整模型作为本轮的基础模型
            if (Path(prev_adapter) / "config.json").is_file():
                log(f"[train-init] full-tune 链式模式：本轮基础模型 → 上一轮输出: {prev_adapter}")
                args.base_model = prev_adapter
            else:
                log(f"[train-init] full-tune 链式模式：prev_adapter 缺少 config.json，仍使用原始 base_model: {args.base_model}")
        else:
            log(f"[train-init] full-tune 模式：从 base_model 开始训练: {args.base_model}")
    elif args.init_from_prev:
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
                             data_path, adapter_dir)
        return False, prev_adapter
    log(f"[train-init] 传给训练进程的 init_adapter={init_adapter or '<none>'}")
    log(f"[train-init] 训练输出 adapter_dir={adapter_dir}")

    rc = run_streaming(cmd, train_log, env=env, cwd=project_root, log=log)
    if rc != 0:
        log(f"[train] FAILED rc={rc}")
        emit_dashboard_files(iter_dir, i, "FAILED", started, time.time(),
                             data_path, adapter_dir)
        return False, prev_adapter

    new_prev = prev_adapter
    if adapter_dir.is_dir():
        new_prev = str(adapter_dir)
        log(f"[train] 完成: {adapter_dir}")
        if getattr(args, "full_tune", False):
            # full-tune 保存的是完整模型，无 adapter_config.json
            log(f"[train] full-tune 输出校验 config.json={(adapter_dir / 'config.json').is_file()} path={adapter_dir / 'config.json'}")
        else:
            log(f"[train] 输出校验 adapter_config={(adapter_dir / 'adapter_config.json').is_file()} path={adapter_dir / 'adapter_config.json'}")
            log(f"[train] 输出校验 adapter_model={(adapter_dir / 'adapter_model.safetensors').is_file()} path={adapter_dir / 'adapter_model.safetensors'}")
        log(f"[train] 下一轮 prev_adapter 将更新为: {new_prev}")
    else:
        log(f"[train] WARNING: 未生成输出目录 {adapter_dir}")

    # ---- 3. Hotswap / vLLM 重启（可选）----
    if getattr(args, "full_tune", False):
        # full-tune 模式：重启 vLLM 加载新模型（hotswap 不适用）
        if adapter_dir.is_dir() and (adapter_dir / "config.json").is_file():
            vllm_log = iter_dir / "vllm_restart.log"
            ok = restart_vllm_for_full_tune(str(adapter_dir), args, log, vllm_log)
            if ok:
                log(f"[vllm] 重启成功，下一轮 rollout 将使用新模型: {adapter_dir}")
            else:
                log(f"[vllm] 重启失败或超时，请检查日志: {vllm_log}")
        else:
            log(f"[vllm] full-tune 输出目录不存在或缺少 config.json，跳过 vLLM 重启: {adapter_dir}")
    elif args.hotswap and adapter_dir.is_dir():
        # lora 名固定用 rl_adapter（与 vLLM 启动时 --lora-modules 保持一致）
        name = args.hotswap_name or "rl_adapter"
        # base_url 优先用参数，否则从 model_name 中解析（去掉 /v1#xxx 部分）
        if args.hotswap_base_url:
            base_url = args.hotswap_base_url
        else:
            # model_name 格式: http://localhost:PORT/v1#lora_name
            base_url = args.model_name.split("/v1")[0] if "/v1" in args.model_name else ""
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
                         data_path, adapter_dir)
    done_flag.touch()
    log(f"########## {iter_name} done ##########")

    # 滚动剪枝：只保留 top-k adapter（TAR > AED > actionsteps）
    # full-tune 模式下 new_prev 是当前 vLLM 正在加载的模型目录，必须额外保护
    if args.prune_top_k > 0:
        prune_adapters(run_dir, top_k=args.prune_top_k, log=log,
                       protected=new_prev if getattr(args, 'full_tune', False) else None)

    return True, new_prev


# ============================================================
# main
# ============================================================
def main():
    args = parse_args()

    project_root = Path(__file__).resolve().parent.parent
    os.chdir(project_root)

    run_dir = Path(args.run_root) / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    log = Logger(run_dir / "loop.log")

    log("============================================================")
    log("单机循环 rollout + 训练（Overcooked SyncPlan Director 版）")
    log("============================================================")
    log(f"RUN_ID         = {args.run_id}")
    log(f"TOTAL_ITERS    = {args.total_iters}")
    log(f"START_ITER     = {args.start_iter}")
    log(f"RUN_DIR        = {run_dir}")
    log(f"LAYOUT         = {args.layout}  DYNAMIC={args.dynamic_events}")
    log(f"SEEDS×ROLLOUTS×WORKERS = {args.seeds} × {args.rollouts_per_seed} × {args.workers} (total={args.seeds * args.rollouts_per_seed} games)")
    log(f"TEMPERATURE    = {args.temperature}")
    log(f"MODEL_NAME     = {args.model_name}")
    log(f"BASE_MODEL     = {args.base_model}")
    log(f"TRAIN_GPUS     = {args.train_gpus}")
    log(f"INIT_FROM_PREV = {args.init_from_prev}")
    log(f"FULL_TUNE      = {getattr(args, 'full_tune', False)}")
    log(f"INITIAL_ADAPTER= {args.initial_adapter or '<none>'}")
    if getattr(args, 'full_tune', False):
        log(f"VLLM_PORT      = {args.vllm_port}")
        log(f"VLLM_GPUS      = {args.vllm_gpus or '<inherit>'}")
        log(f"VLLM_TP        = {args.vllm_tensor_parallel}")
        log(f"VLLM_SERVED    = {args.vllm_served_model_name or args.hotswap_name or 'rl_adapter'}")
    log(f"HOTSWAP        = {args.hotswap}")
    log(f"HOTSWAP_NAME   = {args.hotswap_name or 'rl_adapter'}")
    log(f"HOTSWAP_BASE   = {args.hotswap_base_url or '<auto-from-model-name>'}")
    log(f"BATCH_ROLLOUT  = {BATCH_ROLLOUT_SCRIPT}")
    log("============================================================")

    # full-tune 模式：自动推导 model_name（若用户未显式指定 vLLM 地址）
    if getattr(args, 'full_tune', False):
        served_name = args.vllm_served_model_name or args.hotswap_name or "rl_adapter"
        auto_model_name = f"http://localhost:{args.vllm_port}/v1#{served_name}"
        if args.model_name == DEFAULTS["model_name"]:
            # 用户未改动默认值，自动覆盖为 vLLM 地址
            log(f"[vllm] full-tune 模式：自动设置 model_name={auto_model_name}")
            args.model_name = auto_model_name
        else:
            log(f"[vllm] full-tune 模式：使用用户指定的 model_name={args.model_name}")
            log(f"[vllm]   （请确认与 vllm-port={args.vllm_port} served-name={served_name} 一致）")

    # full-tune 模式：启动前检查 vLLM 是否已在运行，没有则启动
    if getattr(args, 'full_tune', False):
        port = args.vllm_port
        if _is_vllm_running(port):
            log(f"[vllm] vLLM 已在运行 port={port}，跳过启动")
        else:
            log(f"[vllm] vLLM 未运行 port={port}，使用 base_model 启动...")
            vllm_init_log = run_dir / "vllm_init.log"
            ok = start_vllm_for_full_tune(args.base_model, args, log, vllm_init_log)
            if not ok:
                log(f"[vllm] 初始 vLLM 启动失败，请检查日志: {vllm_init_log}")
                log("[vllm] 继续运行（rollout 可能失败）")

    prev_adapter = args.initial_adapter
    try:
        for i in range(args.start_iter, args.total_iters):
            ok, prev_adapter = run_iteration(
                args, i, run_dir, project_root, prev_adapter, log
            )
            del ok
    except KeyboardInterrupt:
        log("[main] KeyboardInterrupt，提前退出")

    log("")
    log("============================================================")
    log(f"RUN_DIR = {run_dir}")
    log(f"最新 adapter = {prev_adapter or '<none>'}")
    log.close()


if __name__ == "__main__":
    main()
