#!/usr/bin/env python3
"""
extract_best_lora_v2.py
=======================
基于「实际 rollout 评测」选择每个模型最优的 RL LoRA adapter。

流程（单文件三阶段）:
  Stage 1: 预筛选
    - 扫描 /path/to/workspace/rl_runs，对每个模型解析 worker.log
    - 保留训练 TAR >= 80% 且 iter 数 >= 20 的所有候选 iter（不设上限）

  Stage 2: 实测评测（基于 vLLM hotswap，7 模型并行）
    - 每个模型独占一张 GPU（GPU 0-6），GPU 7 空闲
    - 对每个候选 LoRA：调用 /v1/load_lora_adapter 热加载
    - 评测配置（每个候选 228 局）:
        layouts     = ["random0", "random1", "symmetric_room"]
        intensities = ["non_dynamic", "dynamic_p03", "dynamic_p05", "dynamic_p10"]
        runs        = 19  per (layout, intensity)
    - 解析 common_metrics.yaml 计算实测 TAR / score
    - 评完一个 LoRA 立即 unload

  Stage 3: 选最优 + 复制
    - 每个模型选实测 TAR 最高的 LoRA -> /path/to/workspace/models/<output_name>

用法:
  # 完整流程（启动 vllm + 评测 + 复制）
  python extract_best_lora_v2.py

  # 只看预筛选结果
  python extract_best_lora_v2.py --only-prefilter

  # 跳过 vllm 启动（vllm 已经手动起好了）
  python extract_best_lora_v2.py --skip-vllm-start

  # 只处理部分模型
  python extract_best_lora_v2.py --models qwen25_3b,qwen25_7b
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Optional

import yaml  # PyYAML
import requests


# ============================================================
# 默认配置
# ============================================================
DEFAULT_RL_RUNS_DIR = "/path/to/workspace/rl_runs"
DEFAULT_OUTPUT_DIR  = "/path/to/workspace/models"
WORKDIR_OVERCOOKED  = "/path/to/workspace/Adaptive-ToM/overcooked"
MAIN_PY             = os.path.join(WORKDIR_OVERCOOKED, "main.py")
ENV_FRAGMENTS       = "/path/to/workspace/SyncPlan/prompts/overcooked/env_fragments_state_only.yaml"

# 中间结果输出目录
WORK_OUT_DIR = "/path/to/workspace/llm_chain_rl/scripts/lora_eval_outputs"

# 调试日志根目录（共享盘）：每次运行会在下面建带时间戳的子目录
DEBUG_LOG_ROOT = "/path/to/workspace/lora_eval_debug_logs"

# 全局调试日志目录（main 启动时设置）
DEBUG_LOG_DIR: Optional[str] = None
VLLM_LOG_DIR: Optional[str] = None  # 由 DEBUG_LOG_DIR 派生
MAIN_RUN_LOG_DIR: Optional[str] = None  # 由 DEBUG_LOG_DIR 派生（每个 main.py 调用的 stdout/stderr）
HOTSWAP_LOG_PATH: Optional[str] = None  # 全局 hotswap 请求日志

VLLM_PID_FILE = "/tmp/vllm_lora_eval.pids"
GPU_MEM_UTIL = "0.9"

# 调试模式：True 时每个模型只跑 1 个候选 1 局，便于快速暴露错误
DEBUG_FIRST_ONLY = False
# 失败时把 main.py stderr 尾部多少行打印到主日志
MAIN_FAIL_STDERR_TAIL = 40

# 评测参数（按用户需求）
TRAIN_TAR_THRESHOLD = 80.0          # Stage1 预筛选阈值
MIN_ITERS           = 20            # 实验目录最少轮数
TOP_K_PER_RUNDIR    = 20            # 每个实验目录最多保留 TAR 最高的 K 个 iter (0=不限)
EVAL_LAYOUTS        = ["random0", "random1", "symmetric_room"]
EVAL_INTENSITIES    = [             # name, dynamic, prob
    ("non_dynamic",  False, 0.00),
    ("dynamic_p01",  True,  0.01),
    ("dynamic_p03",  True,  0.03),
    ("dynamic_p05",  True,  0.05),
    ("dynamic_p10",  True,  0.10),
]
RUNS_PER_CFG        = 19            # 每个 (layout, intensity) 的局数
HORIZON             = 100
EVENT_COOLDOWN      = 10
ROLLOUT_WORKERS     = 8             # 单模型内部并发 main.py 进程数

# ============================================================
# 模型注册表
#   key = rl_runs 目录后缀, base_model = vLLM 加载的基模
#   gpu_id = 该模型独占的 GPU（共 7 个，GPU 7 空闲）
#   port   = vLLM 监听端口
#   output = 最终复制到 /path/to/workspace/models/<output> 目录名
# ============================================================
MODELS = [
    {"key": "qwen25_0.5b", "base": "Qwen2.5-0.5B-Instruct",
     "gpu": 0, "port": 8101, "output": "Qwen2.5-0.5B-Instruct_rl_best_lora"},
    {"key": "qwen25_1.5b", "base": "Qwen2.5-1.5B-Instruct",
     "gpu": 1, "port": 8102, "output": "Qwen2.5-1.5B-Instruct_rl_best_lora"},
    {"key": "qwen25_3b",   "base": "Qwen2.5-3B-Instruct",
     "gpu": 2, "port": 8103, "output": "Qwen2.5-3B-Instruct_rl_best_lora"},
    {"key": "qwen25_7b",   "base": "Qwen2.5-7B-Instruct",
     "gpu": 3, "port": 8104, "output": "Qwen2.5-7B-Instruct_rl_best_lora"},
    {"key": "llama32_1b",  "base": "Llama-3.2-1B-Instruct",
     "gpu": 4, "port": 8105, "output": "Llama-3.2-1B-Instruct_rl_best_lora"},
    {"key": "llama32_3b",  "base": "Llama-3.2-3B-Instruct",
     "gpu": 5, "port": 8106, "output": "Llama-3.2-3B-Instruct_rl_best_lora"},
    {"key": "llama31_8b",  "base": "Llama-3.1-8B-Instruct",
     "gpu": 6, "port": 8107, "output": "Llama-3.1-8B-Instruct_rl_best_lora"},
]
MODEL_BASE_DIR = "/path/to/workspace/models"


# ============================================================
# 日志小工具
# ============================================================
_MAIN_LOG_FP = None  # 主日志文件句柄


def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    if _MAIN_LOG_FP is not None:
        try:
            _MAIN_LOG_FP.write(line + "\n")
            _MAIN_LOG_FP.flush()
        except Exception:
            pass


def _setup_debug_dirs() -> None:
    """创建本次运行的调试日志目录树（共享盘）"""
    global DEBUG_LOG_DIR, VLLM_LOG_DIR, MAIN_RUN_LOG_DIR, HOTSWAP_LOG_PATH, _MAIN_LOG_FP
    ts = time.strftime("%Y%m%d_%H%M%S")
    DEBUG_LOG_DIR = os.path.join(DEBUG_LOG_ROOT, f"run_{ts}")
    VLLM_LOG_DIR = os.path.join(DEBUG_LOG_DIR, "vllm")
    MAIN_RUN_LOG_DIR = os.path.join(DEBUG_LOG_DIR, "main_runs")
    HOTSWAP_LOG_PATH = os.path.join(DEBUG_LOG_DIR, "hotswap.log")
    os.makedirs(VLLM_LOG_DIR, exist_ok=True)
    os.makedirs(MAIN_RUN_LOG_DIR, exist_ok=True)
    # 主日志（屏幕输出 mirror 到此文件）
    _MAIN_LOG_FP = open(os.path.join(DEBUG_LOG_DIR, "main.log"), "a")
    # 同时把入口路径也打印
    log(f"[DEBUG] 调试日志根目录: {DEBUG_LOG_DIR}")
    log(f"[DEBUG]   vLLM 日志:      {VLLM_LOG_DIR}")
    log(f"[DEBUG]   main.py 日志:   {MAIN_RUN_LOG_DIR}")
    log(f"[DEBUG]   hotswap 日志:   {HOTSWAP_LOG_PATH}")


# ============================================================
# Stage 1: 预筛选
# ============================================================
ITER_HEADER_RE = re.compile(r"===== (iter_\d+) 本轮统计")
TAR_RE          = re.compile(r"达成率\s*:\s*([\d.]+)%")


def parse_worker_log(log_path: Path) -> dict[str, float]:
    """返回 {iter_name: train_tar_percent}"""
    results: dict[str, float] = {}
    current_iter: Optional[str] = None
    try:
        with open(log_path, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                m_iter = ITER_HEADER_RE.search(line)
                if m_iter:
                    current_iter = m_iter.group(1)
                    continue
                if current_iter:
                    m_tar = TAR_RE.search(line)
                    if m_tar:
                        results[current_iter] = float(m_tar.group(1))
                        current_iter = None
    except Exception as exc:
        log(f"  [WARN] 读取 {log_path} 失败: {exc}")
    return results


def prefilter_candidates(
    rl_runs_dir: Path,
    target_keys: list[str],
    threshold: float,
    min_iters: int,
    top_k_per_rundir: int = 0,
) -> dict[str, list[dict]]:
    """
    返回 {model_key: [{"run_dir": Path, "iter": str, "train_tar": float, "adapter": Path}, ...]}
    """
    candidates: dict[str, list[dict]] = {k: [] for k in target_keys}

    if not rl_runs_dir.exists():
        log(f"[ERROR] rl_runs 目录不存在: {rl_runs_dir}")
        sys.exit(1)

    run_dirs = sorted([d for d in rl_runs_dir.iterdir() if d.is_dir()])
    log(f"[Stage1] 共 {len(run_dirs)} 个实验目录")

    for run_dir in run_dirs:
        dir_name = run_dir.name
        matched = None
        for k in target_keys:
            if dir_name.endswith(f"_{k}"):
                matched = k
                break
        if matched is None:
            continue

        log_path = run_dir / "worker.log"
        if not log_path.exists():
            continue

        iter_tars = parse_worker_log(log_path)
        if len(iter_tars) < min_iters:
            log(f"  [SKIP] {dir_name}: 仅 {len(iter_tars)} 轮 (<{min_iters})")
            continue

        # 1) 先按 threshold 过滤、且 adapter 目录必须存在
        passed: list[dict] = []
        for iter_name, tar in iter_tars.items():
            if tar < threshold:
                continue
            adapter = run_dir / iter_name / "adapter"
            if not adapter.exists():
                continue
            passed.append({
                "run_dir":   run_dir,
                "iter":      iter_name,
                "train_tar": tar,
                "adapter":   adapter,
            })
        # 2) 再按 train_tar 降序取 Top-K（同分时 iter 名靠后者优先，倾向更晚的 iter）
        passed.sort(key=lambda c: (-c["train_tar"], c["iter"]), reverse=False)
        # 上面 sort 后等价于：train_tar 降序，train_tar 相同时 iter 名升序
        # 改为：train_tar 相同时取 iter 更靠后的（一般效果更稳定）
        passed.sort(key=lambda c: (-c["train_tar"], -int(re.search(r"\d+", c["iter"]).group())))
        total_passed = len(passed)
        if top_k_per_rundir and top_k_per_rundir > 0:
            passed = passed[:top_k_per_rundir]
        candidates[matched].extend(passed)
        if total_passed > len(passed):
            log(f"  [SCAN] {dir_name}: 共 {len(iter_tars)} 轮，TAR>={threshold}% 有 {total_passed} 个，"
                f"取 Top-{top_k_per_rundir} -> 保留 {len(passed)}")
        else:
            log(f"  [SCAN] {dir_name}: 共 {len(iter_tars)} 轮，保留 {len(passed)} 个 TAR>={threshold}% 候选")

    log("\n[Stage1] 预筛选汇总:")
    for k in target_keys:
        log(f"  {k:14s}: {len(candidates[k])} 个候选")
    return candidates


# ============================================================
# Stage 2a: 启动 vLLM 服务
# ============================================================
def vllm_health(port: int) -> bool:
    try:
        r = requests.get(f"http://localhost:{port}/health", timeout=2.0)
        return r.status_code == 200
    except Exception:
        return False


def start_vllm_for_model(m: dict) -> int:
    """启动单个 vLLM 服务，返回 pid"""
    assert VLLM_LOG_DIR is not None
    os.makedirs(VLLM_LOG_DIR, exist_ok=True)
    base_path = os.path.join(MODEL_BASE_DIR, m["base"])
    log_file = os.path.join(VLLM_LOG_DIR, f"vllm_{m['key']}_gpu{m['gpu']}_port{m['port']}.log")

    cmd = [
        "vllm", "serve", base_path,
        "--served-model-name", f"eval_{m['key']}",
        "--tensor-parallel-size", "1",
        "--port", str(m["port"]),
        "--max-model-len", "9684",
        "--max-num-seqs", "128",
        "--gpu-memory-utilization", GPU_MEM_UTIL,
        "--dtype", "bfloat16",
        "--trust-remote-code",
        "--enable-lora",
        "--max-lora-rank", "64",
        "--max-loras", "2",
        "--max-cpu-loras", "4",
        "--disable-custom-all-reduce",
    ]

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(m["gpu"])
    env["VLLM_ALLOW_RUNTIME_LORA_UPDATING"] = "true"

    log(f"  [vLLM] 启动 {m['key']} on GPU{m['gpu']}:{m['port']}  log={log_file}")
    f_out = open(log_file, "w")
    proc = subprocess.Popen(cmd, env=env, stdout=f_out, stderr=subprocess.STDOUT,
                            preexec_fn=os.setsid)
    with open(VLLM_PID_FILE, "a") as pf:
        pf.write(f"{proc.pid}\n")
    return proc.pid


def stop_all_vllm() -> None:
    log("[vLLM] 停止所有评测 vLLM 服务...")
    if os.path.exists(VLLM_PID_FILE):
        with open(VLLM_PID_FILE) as pf:
            for line in pf:
                pid = line.strip()
                if not pid:
                    continue
                try:
                    os.killpg(os.getpgid(int(pid)), signal.SIGTERM)
                except Exception:
                    pass
        os.remove(VLLM_PID_FILE)
    # 兜底：按端口 kill
    for m in MODELS:
        try:
            out = subprocess.check_output(["lsof", "-ti", f"tcp:{m['port']}"],
                                          stderr=subprocess.DEVNULL).decode().strip()
            for pid in out.splitlines():
                try:
                    os.kill(int(pid), signal.SIGKILL)
                except Exception:
                    pass
        except Exception:
            pass


def wait_vllm_ready(models: list[dict], timeout_s: int = 600) -> None:
    log(f"[vLLM] 等待 {len(models)} 个服务就绪 (timeout={timeout_s}s)...")
    deadline = time.time() + timeout_s
    pending = {m["key"]: m for m in models}
    while pending and time.time() < deadline:
        ready_keys = [k for k, m in pending.items() if vllm_health(m["port"])]
        for k in ready_keys:
            log(f"  [vLLM] {k} on port {pending[k]['port']} READY")
            pending.pop(k)
        if pending:
            time.sleep(5)
    if pending:
        log(f"[vLLM][ERROR] 超时未就绪: {list(pending.keys())}")
        raise RuntimeError(f"vLLM 启动超时: {list(pending.keys())}")


# ============================================================
# Stage 2b: hotswap LoRA + 跑评测
# ============================================================
def _hotswap_log_write(line: str) -> None:
    if HOTSWAP_LOG_PATH is None:
        return
    try:
        with open(HOTSWAP_LOG_PATH, "a") as f:
            f.write(f"[{time.strftime('%H:%M:%S')}] {line}\n")
    except Exception:
        pass


def hotswap_load(base_url: str, lora_name: str, lora_path: str,
                 retries: int = 3) -> None:
    url = f"{base_url.rstrip('/')}/v1/load_lora_adapter"
    payload = {"lora_name": lora_name, "lora_path": lora_path}
    last_exc = None
    for i in range(retries):
        try:
            r = requests.post(url, json=payload, timeout=120)
            _hotswap_log_write(
                f"LOAD url={url} name={lora_name} path={lora_path} "
                f"-> status={r.status_code} body={r.text[:300]!r}"
            )
            if r.status_code in (200, 409):
                return
            last_exc = RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
        except Exception as e:
            _hotswap_log_write(
                f"LOAD url={url} name={lora_name} path={lora_path} "
                f"-> EXCEPTION {type(e).__name__}: {e}"
            )
            last_exc = e
        time.sleep(3 * (i + 1))
    raise RuntimeError(f"hotswap load 失败: {last_exc}")


def hotswap_unload(base_url: str, lora_name: str) -> None:
    url = f"{base_url.rstrip('/')}/v1/unload_lora_adapter"
    try:
        r = requests.post(url, json={"lora_name": lora_name}, timeout=30)
        _hotswap_log_write(f"UNLOAD url={url} name={lora_name} -> status={r.status_code}")
    except Exception as e:
        _hotswap_log_write(f"UNLOAD url={url} name={lora_name} -> EXCEPTION {e}")
        log(f"  [WARN] unload {lora_name} 失败: {e}")


def get_run_dir(model_key: str, cand_iter: str, layout: str,
                intensity: str, run_id: int) -> str:
    """评测产物目录（必须与 build_main_cmd 中的 --model_name / --exp_name 保持一致）"""
    exp = f"loraeval_{model_key}_{cand_iter}_{layout}_{intensity}"
    # 注意：build_main_cmd 中 --model_name 传的是 f"eval_{model_key}"
    # main.py 的 save_path = results/<exp>/<p1>_vs_<p2>_<model_name>/<pid>/
    return os.path.join(
        WORKDIR_OVERCOOKED, "results", exp,
        f"syncplan_director_vs_syncplan_director_eval_{model_key}",
        str(run_id),
    )


def is_run_done(run_dir: str) -> bool:
    return os.path.exists(os.path.join(run_dir, "common_metrics.yaml"))


def build_main_cmd(model_key: str, cand_iter: str, port: int,
                   layout: str, intensity_name: str,
                   dynamic: bool, prob: float, run_id: int) -> list[str]:
    exp = f"loraeval_{model_key}_{cand_iter}_{layout}_{intensity_name}"
    cmd = [
        sys.executable, MAIN_PY,
        "--player1_type",     "syncplan_director",
        "--player2_type",     "syncplan_director",
        "--layout_name",      layout,
        "--model_name",       f"eval_{model_key}",
        "--exp_name",          exp,
        "--pid",              str(run_id),
        "--seed",             str(run_id),
        "--horizon",          str(HORIZON),
        "--syncplan_model_name",   "rl_adapter",
        "--syncplan_api_key",      "EMPTY",
        "--syncplan_api_base_url", f"http://localhost:{port}/v1",
        "--env_fragments",    ENV_FRAGMENTS,
    ]
    if dynamic:
        cmd += [
            "--dynamic_events",
            "--event_probability", str(prob),
            "--event_cooldown",    str(EVENT_COOLDOWN),
            "--event_replan",
            "--event_replan_max_retries", "10",
        ]
    return cmd


def _main_run_log_path(model_key: str, cand_iter: str, layout: str,
                       intensity: str, run_id: int, kind: str) -> str:
    """kind in {'cmd','stdout','stderr','meta'}"""
    assert MAIN_RUN_LOG_DIR is not None
    sub = os.path.join(MAIN_RUN_LOG_DIR, model_key, cand_iter)
    os.makedirs(sub, exist_ok=True)
    return os.path.join(sub, f"{layout}_{intensity}_run{run_id}.{kind}.log")


def run_one_main(cmd: list[str], run_dir: str,
                 model_key: str, cand_iter: str,
                 layout: str, intensity: str, run_id: int,
                 timeout_s: int = 600) -> tuple[bool, str]:
    """运行一局 main.py，返回 (是否成功, 失败原因摘要)。stdout/stderr 全部落盘。"""
    if is_run_done(run_dir):
        return True, "already_done"

    cmd_log = _main_run_log_path(model_key, cand_iter, layout, intensity, run_id, "cmd")
    out_log = _main_run_log_path(model_key, cand_iter, layout, intensity, run_id, "stdout")
    err_log = _main_run_log_path(model_key, cand_iter, layout, intensity, run_id, "stderr")
    meta_log = _main_run_log_path(model_key, cand_iter, layout, intensity, run_id, "meta")

    # 写命令
    try:
        with open(cmd_log, "w") as f:
            f.write("CWD: " + WORKDIR_OVERCOOKED + "\n\n")
            f.write(" \\\n  ".join(cmd) + "\n")
    except Exception:
        pass

    reason = ""
    try:
        with open(out_log, "w") as fo, open(err_log, "w") as fe:
            proc = subprocess.run(
                cmd,
                cwd=WORKDIR_OVERCOOKED,
                stdout=fo,
                stderr=fe,
                timeout=timeout_s,
            )
        rc = proc.returncode
        done = is_run_done(run_dir)
        with open(meta_log, "w") as f:
            f.write(f"returncode: {rc}\n")
            f.write(f"is_run_done: {done}\n")
            f.write(f"run_dir: {run_dir}\n")
        ok = (rc == 0 and done)
        if not ok:
            reason = f"rc={rc} done={done}"
        return ok, reason
    except subprocess.TimeoutExpired:
        with open(meta_log, "w") as f:
            f.write(f"TIMEOUT after {timeout_s}s\n")
            f.write(f"run_dir: {run_dir}\n")
        return False, "timeout"
    except Exception as e:
        with open(meta_log, "w") as f:
            f.write(f"EXCEPTION {type(e).__name__}: {e}\n")
        return False, f"exc:{type(e).__name__}"


def _stderr_tail(model_key: str, cand_iter: str, layout: str,
                 intensity: str, run_id: int, n: int = MAIN_FAIL_STDERR_TAIL) -> str:
    err_log = _main_run_log_path(model_key, cand_iter, layout, intensity, run_id, "stderr")
    if not os.path.exists(err_log):
        return ""
    try:
        with open(err_log, "r", errors="replace") as f:
            lines = f.readlines()
        return "".join(lines[-n:])
    except Exception:
        return ""


def collect_metrics(run_dir: str) -> Optional[dict]:
    """读取 common_metrics.yaml"""
    fp = os.path.join(run_dir, "common_metrics.yaml")
    if not os.path.exists(fp):
        return None
    try:
        with open(fp) as f:
            return yaml.safe_load(f)
    except Exception:
        return None


def evaluate_one_lora(model: dict, cand: dict) -> dict:
    """
    评测单个候选 LoRA：跑 layouts × intensities × runs 局，返回汇总指标。
    返回结构:
      {
        "iter": "iter_0123",
        "train_tar": 87.0,
        "test_tar": 0.92,         # 全部局 task_completion 均值
        "test_score_mean": 18.3,
        "test_aed_mean": 78.4,
        "n_total": 228, "n_done": 228,
        "per_cfg": {layout: {intensity: {tar, score, n}}}
      }
    """
    base_url = f"http://localhost:{model['port']}"
    lora_name = f"cand_{cand['iter']}"
    lora_path = str(cand["adapter"])

    log(f"    [{model['key']}] hotswap -> {cand['iter']} (train_tar={cand['train_tar']:.1f}%)")
    try:
        hotswap_load(base_url, lora_name, lora_path)
    except Exception as e:
        log(f"    [{model['key']}] hotswap 失败 {cand['iter']}: {e}")
        return {
            "iter": cand["iter"], "train_tar": cand["train_tar"],
            "test_tar": -1.0, "error": str(e),
            "n_total": 0, "n_done": 0,
        }

    # vLLM 默认会以 lora_name 作为模型名提供服务（served-model-name 不再生效）
    # 因此 main.py 应当把 syncplan_model_name 设为 lora_name
    # —— 这里通过命令构造时传入
    per_cfg: dict = {}
    completions: list[int] = []
    scores: list[float] = []
    aeds: list[float] = []
    n_total = 0
    n_done = 0

    # 准备所有任务
    tasks = []
    for layout in EVAL_LAYOUTS:
        for inten_name, dyn, prob in EVAL_INTENSITIES:
            for rid in range(RUNS_PER_CFG):
                run_dir = get_run_dir(model["key"], cand["iter"], layout, inten_name, rid)
                cmd = build_main_cmd(
                    model["key"], cand["iter"], model["port"],
                    layout, inten_name, dyn, prob, rid,
                )
                # 关键：将 syncplan_model_name 替换为本次 hotswap 的 lora_name
                # （main.py 通过 --syncplan_model_name 指定调用模型）
                idx = cmd.index("--syncplan_model_name")
                cmd[idx + 1] = lora_name
                tasks.append((layout, inten_name, rid, run_dir, cmd))
                n_total += 1

    # 调试模式：每个候选只跑第 1 局
    if DEBUG_FIRST_ONLY and tasks:
        log(f"    [{model['key']}] [DEBUG_FIRST_ONLY] 仅跑 1/{len(tasks)} 局")
        tasks = tasks[:1]
        n_total = 1

    fail_summary: dict[str, int] = {}
    fail_first_example: Optional[tuple] = None  # (layout, inten, rid, reason)

    # 并发执行
    def _runner(t):
        layout, inten_name, rid, run_dir, cmd = t
        ok, reason = run_one_main(
            cmd, run_dir,
            model["key"], cand["iter"], layout, inten_name, rid,
        )
        return layout, inten_name, rid, run_dir, ok, reason

    with ThreadPoolExecutor(max_workers=ROLLOUT_WORKERS) as pool:
        futures = [pool.submit(_runner, t) for t in tasks]
        for fu in as_completed(futures):
            layout, inten_name, rid, run_dir, ok, reason = fu.result()
            if not ok:
                fail_summary[reason] = fail_summary.get(reason, 0) + 1
                if fail_first_example is None:
                    fail_first_example = (layout, inten_name, rid, reason)
            if ok:
                m = collect_metrics(run_dir)
                if m:
                    n_done += 1
                    tc = float(m.get("task_completion", 0))
                    sc = float(m.get("score", 0))
                    aed = float(m.get("completion_steps", HORIZON))
                    completions.append(tc)
                    scores.append(sc)
                    aeds.append(aed)
                    bucket = per_cfg.setdefault(layout, {}).setdefault(inten_name,
                                {"tc_sum": 0.0, "score_sum": 0.0, "n": 0})
                    bucket["tc_sum"]    += tc
                    bucket["score_sum"] += sc
                    bucket["n"]         += 1

    test_tar       = sum(completions) / len(completions) if completions else 0.0
    test_score_avg = sum(scores) / len(scores) if scores else 0.0
    test_aed_avg   = sum(aeds) / len(aeds) if aeds else 0.0

    # 整理 per_cfg 为可读结构
    per_cfg_pretty: dict = {}
    for layout, im in per_cfg.items():
        per_cfg_pretty[layout] = {}
        for inten, b in im.items():
            n = b["n"]
            per_cfg_pretty[layout][inten] = {
                "tar":   b["tc_sum"] / n if n else 0.0,
                "score": b["score_sum"] / n if n else 0.0,
                "n":     n,
            }

    log(f"    [{model['key']}] {cand['iter']} done: "
        f"test_tar={test_tar*100:.1f}%  score={test_score_avg:.1f}  "
        f"aed={test_aed_avg:.1f}  ({n_done}/{n_total})")

    if n_done == 0 and n_total > 0:
        # 全部失败：打印失败原因汇总并附 stderr 尾部，方便定位
        log(f"    [{model['key']}] {cand['iter']} 全部失败！原因汇总: {fail_summary}")
        if fail_first_example is not None:
            l, it, rid, rsn = fail_first_example
            tail = _stderr_tail(model["key"], cand["iter"], l, it, rid)
            log(f"    [{model['key']}] {cand['iter']} 首个失败 ({l}/{it}/run{rid} reason={rsn}) "
                f"stderr 尾部 {MAIN_FAIL_STDERR_TAIL} 行:")
            for line in tail.splitlines():
                log(f"      | {line}")

    # 卸载（释放显存槽位）
    hotswap_unload(base_url, lora_name)

    return {
        "iter":            cand["iter"],
        "train_tar":       cand["train_tar"],
        "adapter":         str(cand["adapter"]),
        "run_dir_root":    str(cand["run_dir"]),
        "test_tar":        test_tar,
        "test_score_mean": test_score_avg,
        "test_aed_mean":   test_aed_avg,
        "n_total":         n_total,
        "n_done":          n_done,
        "per_cfg":         per_cfg_pretty,
    }


def evaluate_model(model: dict, cands: list[dict]) -> list[dict]:
    """串行评测一个模型的所有候选（同一 GPU 上 hotswap 切换）"""
    log(f"\n[Stage2] {model['key']}: 共 {len(cands)} 个候选，开始评测")
    results = []
    for i, c in enumerate(cands, 1):
        log(f"  [{model['key']}] ({i}/{len(cands)}) iter={c['iter']}")
        try:
            r = evaluate_one_lora(model, c)
        except Exception as e:
            log(f"  [{model['key']}] iter={c['iter']} 评测异常: {e}")
            r = {"iter": c["iter"], "train_tar": c["train_tar"],
                 "test_tar": -1.0, "error": str(e),
                 "n_total": 0, "n_done": 0}
        results.append(r)
        # 每跑完一个 iter 就落盘一次（防中断）
        out_fp = os.path.join(WORK_OUT_DIR, f"eval_{model['key']}.json")
        with open(out_fp, "w") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
    log(f"[Stage2] {model['key']} 全部 {len(cands)} 候选评测完成")
    return results


# ============================================================
# 评测总览导出（CSV + Markdown）
# ============================================================
def write_eval_overview(all_eval: dict[str, list[dict]], out_dir: str) -> None:
    """把每个 LoRA 的评测效果导出为可读总览文件。

    生成两个文件：
      - eval_overview.csv : 一行一条候选 (model, iter, train_tar, test_tar, score, aed, n_done/n_total)
      - eval_overview.md  : 按模型分组的 Markdown 表格，按 test_tar 降序
    """
    rows: list[dict] = []
    for model_key, results in all_eval.items():
        for r in results:
            rows.append({
                "model":     model_key,
                "iter":      r.get("iter", ""),
                "train_tar": round(r.get("train_tar", 0.0), 2),
                "test_tar":  round(r.get("test_tar", 0.0) * 100, 2)
                              if r.get("test_tar", -1) >= 0 else -1,
                "score":     round(r.get("test_score_mean", 0.0), 3),
                "aed":       round(r.get("test_aed_mean", 0.0), 2),
                "n_done":    r.get("n_done", 0),
                "n_total":   r.get("n_total", 0),
                "error":     r.get("error", ""),
                "adapter":   r.get("adapter", ""),
            })

    # ---- CSV：所有模型扁平表 ----
    csv_fp = os.path.join(out_dir, "eval_overview.csv")
    fieldnames = ["model", "iter", "train_tar", "test_tar", "score",
                  "aed", "n_done", "n_total", "error", "adapter"]
    with open(csv_fp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in sorted(rows, key=lambda x: (x["model"], -x["test_tar"])):
            w.writerow(row)
    log(f"[Overview] CSV 已写入: {csv_fp}  ({len(rows)} 行)")

    # ---- Markdown：每模型一张表，按 test_tar 降序 ----
    md_fp = os.path.join(out_dir, "eval_overview.md")
    with open(md_fp, "w") as f:
        f.write("# LoRA 评测总览\n\n")
        f.write(f"- 评测配置：layouts={EVAL_LAYOUTS}, "
                f"intensities={[x[0] for x in EVAL_INTENSITIES]}, "
                f"runs/cfg={RUNS_PER_CFG}\n")
        f.write(f"- 单候选总局数：{len(EVAL_LAYOUTS) * len(EVAL_INTENSITIES) * RUNS_PER_CFG}\n\n")

        for model_key in sorted(all_eval.keys()):
            results = all_eval[model_key]
            if not results:
                f.write(f"## {model_key} (无结果)\n\n")
                continue
            valid = [r for r in results if r.get("n_done", 0) > 0
                     and r.get("test_tar", -1) >= 0]
            valid.sort(key=lambda r: (-r["test_tar"], -r["test_score_mean"],
                                      r["test_aed_mean"]))
            failed = [r for r in results if r not in valid]

            f.write(f"## {model_key}  (有效 {len(valid)} / 总 {len(results)})\n\n")
            f.write("| iter | train_tar(%) | test_tar(%) | score | aed | done/total |\n")
            f.write("|------|-------------:|------------:|------:|----:|-----------:|\n")
            for r in valid:
                f.write(f"| {r['iter']} | {r['train_tar']:.1f} | "
                        f"{r['test_tar']*100:.1f} | "
                        f"{r['test_score_mean']:.2f} | "
                        f"{r['test_aed_mean']:.1f} | "
                        f"{r['n_done']}/{r['n_total']} |\n")
            if failed:
                f.write(f"\n_失败/异常候选：{len(failed)} 个 → "
                        f"{[r.get('iter','?') for r in failed]}_\n")
            f.write("\n")
    log(f"[Overview] Markdown 已写入: {md_fp}")


# ============================================================
# Stage 3: 选最优 + 复制
# ============================================================
def pick_best_and_copy(model: dict, eval_results: list[dict],
                       output_dir: Path, dry_run: bool) -> Optional[dict]:
    valid = [r for r in eval_results if r.get("n_done", 0) > 0 and r.get("test_tar", -1) >= 0]
    if not valid:
        log(f"[Stage3][MISS] {model['key']}: 无有效评测结果")
        return None

    # 主指标：实测 TAR；次指标：score；再次：完成步数（越小越好）
    valid.sort(key=lambda r: (-r["test_tar"], -r["test_score_mean"], r["test_aed_mean"]))
    best = valid[0]

    src = Path(best["adapter"])
    dst = output_dir / model["output"]
    log(f"\n[Stage3][BEST] {model['key']}")
    log(f"  iter           = {best['iter']}")
    log(f"  train_tar      = {best['train_tar']:.1f}%")
    log(f"  test_tar       = {best['test_tar']*100:.1f}%")
    log(f"  test_score     = {best['test_score_mean']:.2f}")
    log(f"  test_aed       = {best['test_aed_mean']:.1f}")
    log(f"  n_done/n_total = {best['n_done']}/{best['n_total']}")
    log(f"  src            = {src}")
    log(f"  dst            = {dst}")

    if dry_run:
        log(f"  [DRY-RUN] 跳过复制")
    else:
        if dst.exists():
            shutil.rmtree(dst)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src, dst)
        log(f"  [DONE] 已复制")

    return {"model": model["key"], "best": best, "src": str(src), "dst": str(dst)}


# ============================================================
# 主函数
# ============================================================
def main() -> None:
    parser = argparse.ArgumentParser(
        description="基于实际 rollout 评测选择每个模型最优的 RL LoRA",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--rl-runs-dir", default=DEFAULT_RL_RUNS_DIR)
    parser.add_argument("--output-dir",  default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--models", default=None,
                        help="只处理指定模型，逗号分隔，例如: qwen25_3b,llama31_8b")
    parser.add_argument("--threshold", type=float, default=TRAIN_TAR_THRESHOLD,
                        help=f"训练 TAR 预筛选阈值 (默认 {TRAIN_TAR_THRESHOLD})")
    parser.add_argument("--min-iters", type=int, default=MIN_ITERS,
                        help=f"实验目录最少轮数 (默认 {MIN_ITERS})")
    parser.add_argument("--top-k-per-rundir", type=int, default=TOP_K_PER_RUNDIR,
                        help=f"每个实验目录最多保留 TAR 最高的 K 个 iter (默认 {TOP_K_PER_RUNDIR}, 0=不限)")
    parser.add_argument("--only-prefilter", action="store_true",
                        help="只跑 Stage1 预筛选并打印")
    parser.add_argument("--skip-vllm-start", action="store_true",
                        help="不启动 vLLM（假设已外部启动好）")
    parser.add_argument("--skip-vllm-stop", action="store_true",
                        help="跑完不停止 vLLM（方便复用）")
    parser.add_argument("--dry-run", action="store_true",
                        help="不实际复制最终 adapter")
    parser.add_argument("--debug-first-only", action="store_true",
                        help="调试模式：每个候选只跑 1 局，便于快速暴露 main.py 错误")
    parser.add_argument("--max-cands-per-model", type=int, default=0,
                        help="每个模型最多评测的候选数（0=不限），调试用")
    args = parser.parse_args()

    global DEBUG_FIRST_ONLY
    DEBUG_FIRST_ONLY = bool(args.debug_first_only)

    os.makedirs(WORK_OUT_DIR, exist_ok=True)
    _setup_debug_dirs()

    # 选定目标模型
    if args.models:
        keys = [k.strip() for k in args.models.split(",") if k.strip()]
        target_models = [m for m in MODELS if m["key"] in keys]
        unknown = [k for k in keys if k not in [m["key"] for m in MODELS]]
        if unknown:
            log(f"[WARN] 未知模型 key: {unknown}")
    else:
        target_models = list(MODELS)
    target_keys = [m["key"] for m in target_models]

    log("=" * 70)
    log("  Extract Best LoRA v2 (基于实际 rollout 评测)")
    log("=" * 70)
    log(f"  rl_runs_dir       : {args.rl_runs_dir}")
    log(f"  output_dir        : {args.output_dir}")
    log(f"  目标模型           : {target_keys}")
    log(f"  训练TAR阈值        : {args.threshold}%")
    log(f"  最少轮数           : {args.min_iters}")
    log(f"  每实验Top-K        : {args.top_k_per_rundir if args.top_k_per_rundir > 0 else '不限'}")
    log(f"  评测 layouts      : {EVAL_LAYOUTS}")
    log(f"  评测 intensities  : {[x[0] for x in EVAL_INTENSITIES]}")
    log(f"  每配置局数         : {RUNS_PER_CFG}  (单候选共 "
        f"{len(EVAL_LAYOUTS)*len(EVAL_INTENSITIES)*RUNS_PER_CFG} 局)")
    log("=" * 70)

    # ---------- Stage 1 ----------
    candidates = prefilter_candidates(
        Path(args.rl_runs_dir), target_keys,
        threshold=args.threshold, min_iters=args.min_iters,
        top_k_per_rundir=args.top_k_per_rundir,
    )

    # 落盘候选清单
    cand_fp = os.path.join(WORK_OUT_DIR, "candidates.json")
    with open(cand_fp, "w") as f:
        json.dump({
            k: [{"run_dir": str(c["run_dir"]), "iter": c["iter"],
                 "train_tar": c["train_tar"], "adapter": str(c["adapter"])}
                for c in cs]
            for k, cs in candidates.items()
        }, f, indent=2, ensure_ascii=False)
    log(f"\n[Stage1] 候选清单已写入: {cand_fp}")

    if args.only_prefilter:
        log("[Stage1] --only-prefilter 已指定，退出")
        return

    # 过滤无候选的模型
    runnable_models = [m for m in target_models if candidates[m["key"]]]
    if not runnable_models:
        log("[ERROR] 没有任何模型有候选 LoRA，退出")
        sys.exit(1)
    skipped = [m["key"] for m in target_models if not candidates[m["key"]]]
    if skipped:
        log(f"[WARN] 以下模型无候选，跳过评测: {skipped}")

    # 调试用：限制每个模型的候选数
    if args.max_cands_per_model and args.max_cands_per_model > 0:
        for k in list(candidates.keys()):
            if len(candidates[k]) > args.max_cands_per_model:
                log(f"  [DEBUG] {k}: 候选数 {len(candidates[k])} -> 截取前 {args.max_cands_per_model}")
                candidates[k] = candidates[k][:args.max_cands_per_model]

    # ---------- Stage 2a: 启动 vLLM ----------
    if not args.skip_vllm_start:
        log("\n[Stage2a] 清理旧 vLLM 进程...")
        stop_all_vllm()
        time.sleep(2)
        log("[Stage2a] 启动 vLLM 服务（每模型一张 GPU）...")
        # 清空 PID 文件
        if os.path.exists(VLLM_PID_FILE):
            os.remove(VLLM_PID_FILE)
        for m in runnable_models:
            start_vllm_for_model(m)
            time.sleep(3)
        wait_vllm_ready(runnable_models, timeout_s=900)
    else:
        log("[Stage2a] --skip-vllm-start 已指定，假设 vLLM 已就绪")
        for m in runnable_models:
            if not vllm_health(m["port"]):
                log(f"[ERROR] vLLM port {m['port']} ({m['key']}) 不可达")
                sys.exit(1)

    # ---------- Stage 2b: 并行评测 7 模型 ----------
    log("\n[Stage2b] 并行评测各模型的所有候选...")
    all_eval: dict[str, list[dict]] = {}
    try:
        with ThreadPoolExecutor(max_workers=len(runnable_models)) as pool:
            futures = {
                pool.submit(evaluate_model, m, candidates[m["key"]]): m
                for m in runnable_models
            }
            for fu in as_completed(futures):
                m = futures[fu]
                try:
                    all_eval[m["key"]] = fu.result()
                except Exception as e:
                    log(f"[Stage2b][ERROR] {m['key']} 评测整体失败: {e}")
                    all_eval[m["key"]] = []
    finally:
        if not args.skip_vllm_stop:
            stop_all_vllm()

    # 汇总落盘
    summary_fp = os.path.join(WORK_OUT_DIR, "eval_summary.json")
    with open(summary_fp, "w") as f:
        json.dump(all_eval, f, indent=2, ensure_ascii=False)
    log(f"[Stage2b] 评测汇总已写入: {summary_fp}")

    # 生成可读总览（CSV + Markdown）
    write_eval_overview(all_eval, WORK_OUT_DIR)

    # ---------- Stage 3: 选最优 + 复制 ----------
    log("\n" + "=" * 70)
    log("  Stage 3: 选取每个模型实测最优 LoRA")
    log("=" * 70)
    final_picks = []
    for m in runnable_models:
        result = pick_best_and_copy(
            m, all_eval.get(m["key"], []),
            Path(args.output_dir), dry_run=args.dry_run,
        )
        if result:
            final_picks.append(result)

    pick_fp = os.path.join(WORK_OUT_DIR, "final_picks.json")
    with open(pick_fp, "w") as f:
        json.dump(final_picks, f, indent=2, ensure_ascii=False)
    log(f"\n[DONE] 最终选择已写入: {pick_fp}")
    log(f"[DONE] 成功 {len(final_picks)}/{len(runnable_models)} 个模型")


if __name__ == "__main__":
    main()
