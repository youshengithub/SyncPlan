#!/usr/bin/env python3
"""多模型并行 RL 训练循环。

同时对 7 个模型并行执行 rollout → train → hotswap 循环，每个模型独占一张 GPU。
支持 overcooked 和 hok 两种游戏环境，通过 --game 参数切换。

用法示例（overcooked）:
  python3 scripts/multi_model_rl_loop.py --game overcooked --total-iters 20  --seeds 20 --rollouts-per-seed 20 --hotswap --init-from-prev --dynamic-events

用法示例（hok）:
  python3 scripts/multi_model_rl_loop.py \\
      --game hok \\
      --total-iters 20 \\
      --abs-dir /path/to/abs \\
      --events 10 --generations 10
"""
from __future__ import annotations

import argparse
import copy
import os
import signal
import sys
import threading
import time
import urllib.request
import urllib.error
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

# ============================================================
# 路径常量
# ============================================================
SCRIPTS_DIR   = Path(__file__).resolve().parent
PROJECT_ROOT  = SCRIPTS_DIR.parent
OVERCOOKED_VLLM_SCRIPT = (
    PROJECT_ROOT.parent / "Adaptive-ToM" / "overcooked" / "start_vllm_servers.sh"
)
HOK_VLLM_SCRIPT = SCRIPTS_DIR / "start_vllm_servers_hok.sh"
MODELS_BASE   = Path("/path/to/workspace/models")

# vLLM 启动脚本生成的资产 manifest（包含每个模型的 merged 路径和 dummy_lora 路径）
# 由 prepare_vllm_assets.py 写入，shell 启动脚本和本脚本共享读取
OVERCOOKED_MANIFEST = Path("/tmp/vllm_overcooked_assets.json")
HOK_MANIFEST        = Path("/tmp/vllm_hok_assets.json")


def _load_assets_manifest(game: str) -> Dict[str, Dict[str, str]]:
    """读取 vLLM 启动脚本生成的 manifest，返回 {model_id: {merged, dummy_lora, ...}}。

    若 manifest 不存在（例如使用 lora 模式启动），返回空 dict，调用方将回退到原始 base_model。
    """
    import json
    manifest_path = OVERCOOKED_MANIFEST if game == "overcooked" else HOK_MANIFEST
    if not manifest_path.is_file():
        return {}
    try:
        with open(manifest_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return {entry["model_id"]: entry for entry in data.get("models", [])}
    except Exception as e:
        print(f"[WARN] 读取 manifest 失败 {manifest_path}: {e}", flush=True)
        return {}

# ============================================================
# 模型配置表（7 个模型，GPU 0-6，端口 8001-8007）
# ============================================================
MODEL_CONFIGS: List[Dict] = [
    {
        "model_id":        "qwen25_0.5b",
        "gpu_id":          0,
        "port":            8001,
        "base_model":      str(MODELS_BASE / "Qwen2.5-0.5B-Instruct"),
        "overcooked_lora": str(MODELS_BASE / "overcooked_qwen25_0.5b_lora_v1"),
        "hok_lora":        str(MODELS_BASE / "hok_qwen25_0.5b_lora_v1"),
        "served_name_overcooked": "overcooked_qwen25_0.5b",
        "served_name_hok":        "hok_qwen25_0.5b",
    },
    {
        "model_id":        "qwen25_1.5b",
        "gpu_id":          1,
        "port":            8002,
        "base_model":      str(MODELS_BASE / "Qwen2.5-1.5B-Instruct"),
        "overcooked_lora": str(MODELS_BASE / "overcooked_qwen25_1.5b_lora_v1"),
        "hok_lora":        str(MODELS_BASE / "hok_qwen25_1.5b_lora_v1"),  # 待补充
        "served_name_overcooked": "overcooked_qwen25_1.5b",
        "served_name_hok":        "hok_qwen25_1.5b",
    },
    {
        "model_id":        "qwen25_3b",
        "gpu_id":          2,
        "port":            8003,
        "base_model":      str(MODELS_BASE / "Qwen2.5-3B-Instruct"),
        "overcooked_lora": str(MODELS_BASE / "overcooked_qwen25_3b_lora_v1"),
        "hok_lora":        str(MODELS_BASE / "hok_qwen25_3b_lora_v1"),
        "served_name_overcooked": "overcooked_qwen25_3b",
        "served_name_hok":        "hok_qwen25_3b",
    },
    {
        "model_id":        "qwen25_7b",
        "gpu_id":          3,
        "port":            8004,
        "base_model":      str(MODELS_BASE / "Qwen2.5-7B-Instruct"),
        "overcooked_lora": str(MODELS_BASE / "overcooked_qwen25_7b_lora_v1"),
        "hok_lora":        str(MODELS_BASE / "hok_qwen25_7b_lora_v1"),
        "served_name_overcooked": "overcooked_qwen25_7b",
        "served_name_hok":        "hok_qwen25_7b",
    },
    {
        "model_id":        "llama32_1b",
        "gpu_id":          4,
        "port":            8005,
        "base_model":      str(MODELS_BASE / "Llama-3.2-1B-Instruct"),
        "overcooked_lora": str(MODELS_BASE / "overcooked_llama32_1b_lora_v1"),
        "hok_lora":        str(MODELS_BASE / "hok_llama32_1b_lora_v1"),
        "served_name_overcooked": "overcooked_llama32_1b",
        "served_name_hok":        "hok_llama32_1b",
    },
    {
        "model_id":        "llama32_3b",
        "gpu_id":          5,
        "port":            8006,
        "base_model":      str(MODELS_BASE / "Llama-3.2-3B-Instruct"),
        "overcooked_lora": str(MODELS_BASE / "overcooked_llama32_3b_lora_v1"),
        "hok_lora":        str(MODELS_BASE / "hok_llama32_3b_lora_v1"),
        "served_name_overcooked": "overcooked_llama32_3b",
        "served_name_hok":        "hok_llama32_3b",
    },
    {
        "model_id":        "llama31_8b",
        "gpu_id":          6,
        "port":            8007,
        "base_model":      str(MODELS_BASE / "Llama-3.1-8B-Instruct"),
        "overcooked_lora": str(MODELS_BASE / "overcooked_llama31_8b_lora_v1"),
        "hok_lora":        str(MODELS_BASE / "hok_llama31_8b_lora_v1"),
        "served_name_overcooked": "overcooked_llama31_8b",
        "served_name_hok":        "hok_llama31_8b",
    },
    {
        "model_id":        "qwen25_3b_base",
        "gpu_id":          7,
        "port":            8008,
        "base_model":      str(MODELS_BASE / "Qwen2.5-3B"),
        "overcooked_lora": str(MODELS_BASE / "overcooked_qwen25_3b_base_lora_v1"),
        "hok_lora":        "",
        "served_name_overcooked": "overcooked_qwen25_3b_base",
        "served_name_hok":        "",
    },
]

# ============================================================
# 全局停止标志（Ctrl+C 时设置）
# ============================================================
_stop_event = threading.Event()

# ============================================================
# 主进程日志（线程安全）
# ============================================================
_print_lock = threading.Lock()
_main_log_fp = None  # 主进程日志文件句柄，在 main() 中初始化


def main_log(msg: str):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] [MAIN] {msg}"
    with _print_lock:
        print(line, flush=True)
        if _main_log_fp is not None:
            try:
                _main_log_fp.write(line + "\n")
                _main_log_fp.flush()
            except Exception:
                pass


# ============================================================
# vLLM 健康检测
# ============================================================
def check_health(port: int, timeout: int = 5) -> bool:
    """检测指定端口的 vLLM 服务是否健康。"""
    try:
        url = f"http://localhost:{port}/health"
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return resp.status == 200
    except Exception:
        return False


def wait_for_health(port: int, max_wait: int = 120) -> bool:
    """轮询等待服务就绪，超时返回 False。"""
    elapsed = 0
    while elapsed < max_wait:
        if check_health(port):
            return True
        time.sleep(5)
        elapsed += 5
    return False


def ensure_vllm_running(game: str, active_configs: List[Dict]) -> List[Dict]:
    """
    检测所有模型对应端口的 vLLM 服务是否健康。
    若有任意端口未就绪，则调用对应启动脚本启动全部服务。
    返回最终就绪的模型配置列表（超时的模型会被移除）。
    """
    main_log("检测 vLLM 服务状态...")
    all_healthy = all(check_health(cfg["port"]) for cfg in active_configs)

    if all_healthy:
        main_log("所有 vLLM 服务已就绪，跳过启动步骤。")
        return active_configs

    # 有服务未就绪，启动对应脚本
    if game == "overcooked":
        script = str(OVERCOOKED_VLLM_SCRIPT)
    else:
        script = str(HOK_VLLM_SCRIPT)

    main_log(f"检测到部分 vLLM 服务未运行，调用启动脚本: {script}")
    if not Path(script).is_file():
        main_log(f"[ERROR] 启动脚本不存在: {script}，跳过自动启动。")
    else:
        # RL 训练时设置较小的显存占用比（0.5），为训练留出空间
        # 同时开启运行时 LoRA 热换支持（hotswap 需要）
        env = os.environ.copy()
        env.setdefault("VLLM_GPU_MEM_UTIL", "0.50")
        env["VLLM_ALLOW_RUNTIME_LORA_UPDATING"] = "true"
        ret = subprocess.run(["bash", script, "start"], check=False, env=env)
        if ret.returncode != 0:
            main_log(f"[WARN] 启动脚本返回非零退出码: {ret.returncode}")

    # 等待各端口就绪
    main_log("等待所有 vLLM 服务就绪（最长 120 秒）...")
    ready_configs = []
    for cfg in active_configs:
        port = cfg["port"]
        main_log(f"  等待 port={port} ({cfg['model_id']})...")
        if wait_for_health(port, max_wait=120):
            main_log(f"  port={port} OK")
            ready_configs.append(cfg)
        else:
            main_log(f"  [WARN] port={port} ({cfg['model_id']}) 超时未就绪，跳过该模型训练。")

    return ready_configs


# ============================================================
# CLI 参数解析
# ============================================================
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="多模型并行 RL 训练循环（overcooked / hok）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # ---- 通用 ----
    g = p.add_argument_group("通用")
    g.add_argument("--game", choices=["overcooked", "hok"], default="overcooked",
                   help="游戏环境类型")
    g.add_argument("--models", nargs="+", default=None,
                   help="指定模型 ID 子集（如 qwen25_7b llama31_8b），默认全部 7 个")
    g.add_argument("--run-id",
                   default=f"multi_rl_{datetime.now().strftime('%y%m%d_%H%M%S')}")
    g.add_argument("--total-iters", type=int, default=10)
    g.add_argument("--run-root", default="/path/to/workspace/rl_runs")
    g.add_argument("--start-iter", type=int, default=0)
    g.add_argument("--no-skip-done", dest="skip_done", action="store_false")
    g.set_defaults(skip_done=True)
    g.add_argument("--only-collect", action="store_true",
                   help="只跑 rollout，不训练")
    g.add_argument("--only-train",   action="store_true",
                   help="只训练，不跑 rollout")
    g.add_argument("--init-from-prev", action="store_true",
                   help="每轮训练用上一轮 adapter 作为 init-adapter（链式）")

    # ---- Hotswap ----
    g = p.add_argument_group("Hotswap")
    g.add_argument("--hotswap", action="store_true",
                   help="训练完把新 adapter 推到 vLLM（每个模型推到各自端口）")
    g.add_argument("--hotswap-timeout", type=int, default=120)

    # ---- 训练通用 ----
    g = p.add_argument_group("Train（通用，所有模型共享）")
    g.add_argument("--epochs",         type=int,   default=1)
    g.add_argument("--batch-size",     type=int,   default=4)
    g.add_argument("--grad-accum",     type=int,   default=2)
    g.add_argument("--lr",             type=float, default=1e-6)
    g.add_argument("--lora-rank",      type=int,   default=16)
    g.add_argument("--lora-alpha",     type=int,   default=32)
    g.add_argument("--kl-beta",        type=float, default=0.05)
    g.add_argument("--clip-eps",       type=float, default=0.2)
    g.add_argument("--max-len",        type=int,   default=4096)
    g.add_argument("--min-group-size", type=int,   default=2)
    g.add_argument("--ds-config",      default="")
    g.add_argument("--use-trl", action="store_true", default=False,
                   help="使用 TRL GRPOTrainer（需要 pip install trl>=0.12.0）")
    # 每个模型的 train_master_port = 29500 + gpu_id，此处不暴露，自动计算

    # ---- Overcooked 专属 ----
    g = p.add_argument_group("Overcooked Rollout（--game overcooked 时生效）")
    g.add_argument("--seeds",             type=int, default=5)
    g.add_argument("--rollouts-per-seed", type=int, default=4)
    g.add_argument("--workers",           type=int, default=4)
    g.add_argument("--layout",            default="['random0', 'random1', 'symmetric_room']")
    g.add_argument("--dynamic-events",    action="store_true")
    g.add_argument("--horizon",           type=int, default=100)
    g.add_argument("--rollout-timeout",   type=int, default=1800)
    g.add_argument("--reward-config",     default=str(
        PROJECT_ROOT.parent / "Adaptive-ToM" / "overcooked" / "experiments" / "overcooked_reward_config.yaml"
    ))
    g.add_argument("--zero-shot",         action="store_true")
    g.add_argument("--use-training-instruction", action="store_true", default=True,
                   help="使用 training_instruction 字段作为 system prompt，与 SFT 训练保持一致（推荐）")
    g.add_argument("--env-fragments",     default="")
    g.add_argument("--rollout-temperature", type=float, default=0.9,
                   dest="temperature",
                   help="Overcooked rollout LLM 采样温度（默认 0.9）。GRPO 时建议 0.7~1.0 以产生足够多样性。")

    # ---- HoK 专属 ----
    g = p.add_argument_group("HoK Rollout（--game hok 时生效）")
    g.add_argument("--abs-dir",                  default="")
    g.add_argument("--events",                   type=int,   default=10)
    g.add_argument("--generations",              type=int,   default=10)
    g.add_argument("--event-workers",            type=int,   default=1)
    g.add_argument("--allowed-event-types",      default="Gank")
    g.add_argument("--proxy-port-base",          type=int,   default=25900)
    g.add_argument("--event-wait-frames",        type=int,   default=3000)
    g.add_argument("--rollout-max-event-frames", type=int,   default=900)
    g.add_argument("--random-start-min",         type=int,   default=1)
    g.add_argument("--random-start-max",         type=int,   default=12000)
    g.add_argument("--hok-rollout-timeout",      type=int,   default=7200,
                   dest="rollout_timeout_hok")
    g.add_argument("--temperature",              type=float, default=0.7)
    g.add_argument("--max-tokens",               type=int,   default=4096)
    g.add_argument("--debug-mode",
                   choices=["normal", "detail", "off"], default="off")
    g.add_argument("--script-target",
                   choices=["on", "off"], default="on")
    g.add_argument("--planner-python", default="python3")

    return p.parse_args()


# ============================================================
# 动态 import loop 模块
# ============================================================
def _import_loop_module(game: str):
    """根据游戏类型动态 import 对应 loop 脚本，返回模块对象。"""
    import importlib.util

    if game == "overcooked":
        script_path = SCRIPTS_DIR / "single_node_loop_overcooked.py"
        module_name = "single_node_loop_overcooked"
    else:
        script_path = SCRIPTS_DIR / "single_node_loop.py"
        module_name = "single_node_loop"

    spec = importlib.util.spec_from_file_location(module_name, str(script_path))
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ============================================================
# 确保 base_model 是 merged 模型（base + SFT LoRA 合并）
# ============================================================


# ============================================================
# 为单个模型构造 args 对象
# ============================================================
def _build_model_args(
    base_args: argparse.Namespace,
    cfg: Dict,
    run_root: Path,
    run_id: str,
    game: str,
    loop_mod,
) -> argparse.Namespace:
    """
    基于全局 args 克隆出一份针对单个模型的 args，
    注入模型专属字段（port、base_model、train_gpus、train_master_port 等）。
    """
    args = copy.copy(base_args)

    # 运行目录
    args.run_id   = f"{run_id}_{cfg['model_id']}"
    args.run_root = str(run_root)

    # 初始 adapter（SFT LoRA）
    lora_key = f"{game}_lora"
    lora_path = cfg.get(lora_key, "")

    # 模型路径解析：优先用 vLLM 启动脚本生成的 manifest 中的 merged 路径
    # 这样训练侧基模 = vLLM 推理侧基模 = SFT 合并模型，KL 锚点正确
    # 若 manifest 不存在（lora 模式启动），回退到原始 base + initial_adapter=SFT_LoRA
    manifest = _load_assets_manifest(game)
    entry = manifest.get(cfg["model_id"])
    if entry and entry.get("merged") and Path(entry["merged"]).is_dir():
        # merged 模式：训练直接从 merged 基模开始，无需加载 SFT LoRA 作为初始 adapter
        args.base_model = entry["merged"]
        args.initial_adapter = ""
        main_log(f"[{cfg['model_id']}] 使用 manifest 中的 merged 基模: {Path(args.base_model).name}")
    else:
        # lora 模式（兼容）：base + SFT_LoRA 作为起点
        args.base_model = cfg["base_model"]
        if lora_path and Path(lora_path).is_dir():
            args.initial_adapter = lora_path
        else:
            args.initial_adapter = ""
        main_log(f"[{cfg['model_id']}] 使用原始 base_model（lora 模式）: {Path(args.base_model).name}")

    # 单卡训练：train_gpus = 该模型的 GPU ID
    args.train_gpus        = str(cfg["gpu_id"])
    args.train_master_port = 29500 + cfg["gpu_id"]
    args.force_single_proc = True  # 单卡强制单进程，避免 DeepSpeed 端口冲突

    # Hotswap 配置：推到该模型对应的 vLLM 端口
    # vLLM 启动时 lora-modules 固定命名为 rl_adapter，此处保持一致
    if base_args.hotswap:
        args.hotswap          = True
        args.hotswap_base_url = f"http://localhost:{cfg['port']}"
        args.hotswap_name     = "rl_adapter"
        args.hotswap_timeout  = base_args.hotswap_timeout
    else:
        args.hotswap = False

    # overcooked 专属：model_name 指向该模型的 vLLM 服务
    # vLLM 启动时 lora-modules 固定命名为 rl_adapter，此处保持一致
    if game == "overcooked":
        args.model_name = f"http://localhost:{cfg['port']}/v1#rl_adapter"
        # rollout_timeout 字段名对齐
        args.rollout_timeout = base_args.rollout_timeout

    # hok 专属：llm_url 指向该模型的 vLLM 服务
    # vLLM 启动时 lora-modules 固定命名为 rl_adapter，此处保持一致
    if game == "hok":
        args.llm_url = f"http://localhost:{cfg['port']}/v1"
        args.model   = "rl_adapter"
        args.rollout_timeout = base_args.rollout_timeout_hok

    return args


# ============================================================
# 单模型训练循环
# ============================================================
def train_one_model(
    base_args: argparse.Namespace,
    cfg: Dict,
    run_root: Path,
    run_id: str,
    game: str,
    result_dict: Dict,
):
    """
    在独立线程中运行单个模型的完整 RL 训练循环。
    结果写入 result_dict[model_id]。
    """
    model_id = cfg["model_id"]
    success_count = 0
    fail_count    = 0
    latest_adapter = ""

    # 每个模型独立日志文件
    model_run_dir = run_root / f"{run_id}_{model_id}"
    model_run_dir.mkdir(parents=True, exist_ok=True)
    worker_log_path = model_run_dir / "worker.log"

    # 重定向该线程内子进程的输出到独立日志
    # （run_streaming 会写到 iter_dir/collect.log 和 iter_dir/train.log，
    #   此处额外记录线程级别的摘要日志）
    import io

    class ModelLogger:
        def __init__(self, path: Path):
            path.parent.mkdir(parents=True, exist_ok=True)
            self.fp = open(path, "a", encoding="utf-8")

        def __call__(self, msg: str = ""):
            ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            line = f"[{ts}] [{model_id}] {msg}"
            # 写到独立日志，不混入主进程 stdout
            self.fp.write(line + "\n")
            self.fp.flush()
            # 同时通过主进程锁打印到 stdout（带模型前缀）
            with _print_lock:
                print(line, flush=True)

        def close(self):
            try:
                self.fp.close()
            except Exception:
                pass

    log = ModelLogger(worker_log_path)

    try:
        # 动态 import loop 模块（每个线程独立 import，避免共享状态）
        loop_mod = _import_loop_module(game)
        run_iteration = loop_mod.run_iteration

        # 构造该模型专属的 args
        args = _build_model_args(base_args, cfg, run_root, run_id, game, loop_mod)

        log(f"===== 开始训练循环 =====")
        log(f"base_model     = {args.base_model}")
        log(f"train_gpus     = {args.train_gpus}")
        log(f"master_port    = {args.train_master_port}")
        log(f"initial_adapter= {args.initial_adapter or '<无，从 base model 开始>'}")
        log(f"hotswap        = {args.hotswap}")
        log(f"run_dir        = {model_run_dir}")

        model_run_dir.mkdir(parents=True, exist_ok=True)
        prev_adapter = args.initial_adapter

        for i in range(args.start_iter, args.total_iters):
            if _stop_event.is_set():
                log(f"[stop] 收到停止信号，在 iter={i} 前退出")
                break
            try:
                ok, prev_adapter = run_iteration(
                    args, i, model_run_dir, PROJECT_ROOT, prev_adapter, log
                )
                if ok:
                    success_count += 1
                    latest_adapter = prev_adapter
                    main_log(f"[{model_id}] iter={i:04d}  status=OK")
                else:
                    fail_count += 1
                    main_log(f"[{model_id}] iter={i:04d}  status=FAIL")
            except Exception as e:
                fail_count += 1
                log(f"[ERROR] iter={i} 异常: {e}")
                main_log(f"[{model_id}] iter={i:04d}  status=ERROR  err={e}")

        log(f"===== 训练循环结束  success={success_count}  fail={fail_count} =====")

    except Exception as e:
        log(f"[FATAL] 训练循环崩溃: {e}")
        main_log(f"[{model_id}] FATAL: {e}")
    finally:
        log.close()

    result_dict[model_id] = {
        "success": success_count,
        "fail":    fail_count,
        "latest_adapter": latest_adapter,
    }


# ============================================================
# 打印启动信息
# ============================================================
def print_startup_info(game: str, active_configs: List[Dict]):
    main_log("=" * 60)
    main_log(f"多模型并行 RL 训练循环  game={game}  模型数={len(active_configs)}")
    main_log("=" * 60)
    for cfg in active_configs:
        lora_key  = f"{game}_lora"
        lora_path = cfg.get(lora_key, "")
        lora_info = lora_path if (lora_path and Path(lora_path).is_dir()) else "无，将从 base model 开始"
        main_log(
            f"  model={cfg['model_id']:<14}  GPU={cfg['gpu_id']}  "
            f"port={cfg['port']}  base={Path(cfg['base_model']).name}  "
            f"lora={lora_info}"
        )
    main_log("=" * 60)


# ============================================================
# 打印汇总表
# ============================================================
def print_summary(result_dict: Dict):
    main_log("")
    main_log("=" * 60)
    main_log("训练汇总")
    main_log("=" * 60)
    main_log(f"  {'模型':<16} {'成功':>6} {'失败':>6}  最新 adapter")
    main_log(f"  {'-'*16} {'-'*6} {'-'*6}  {'-'*40}")
    for model_id, res in result_dict.items():
        adapter = res.get("latest_adapter") or "<none>"
        main_log(
            f"  {model_id:<16} {res['success']:>6} {res['fail']:>6}  {adapter}"
        )
    main_log("=" * 60)


# ============================================================
# 信号处理
# ============================================================
def _handle_signal(signum, frame):
    main_log(f"收到信号 {signum}，设置停止标志，等待当前轮次完成后退出...")
    _stop_event.set()


# ============================================================
# main
# ============================================================
def main():
    args = parse_args()

    # 过滤模型子集
    if args.models:
        active_configs = [c for c in MODEL_CONFIGS if c["model_id"] in args.models]
        unknown = set(args.models) - {c["model_id"] for c in MODEL_CONFIGS}
        if unknown:
            print(f"[WARN] 未知模型 ID: {unknown}，已忽略。", flush=True)
    else:
        active_configs = list(MODEL_CONFIGS)

    if not active_configs:
        print("[ERROR] 没有有效的模型配置，退出。", flush=True)
        sys.exit(1)

    run_root = Path(args.run_root)
    run_root.mkdir(parents=True, exist_ok=True)

    # 初始化主进程日志文件（写到共享盘，方便远程排查）
    global _main_log_fp
    main_log_path = run_root / f"{args.run_id}_main.log"
    try:
        _main_log_fp = open(main_log_path, "a", encoding="utf-8")
        print(f"[INFO] 主进程日志: {main_log_path}", flush=True)
    except Exception as e:
        print(f"[WARN] 无法创建主进程日志文件 {main_log_path}: {e}", flush=True)

    # 注：merged 模型 + dummy LoRA 的资产准备由 vLLM 启动脚本（start_vllm_servers*.sh）
    # 通过调用 prepare_vllm_assets.py 完成，本脚本只负责读取 manifest 来获取路径，
    # 不再在此处做任何 merge 操作。

    # 打印启动信息
    print_startup_info(args.game, active_configs)

    # 注册信号处理
    signal.signal(signal.SIGINT,  _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    # 检测并启动 vLLM 服务
    active_configs = ensure_vllm_running(args.game, active_configs)
    if not active_configs:
        main_log("[ERROR] 没有就绪的 vLLM 服务，退出。")
        sys.exit(1)

    # 并行启动所有模型的训练循环
    result_dict: Dict = {}
    main_log(f"启动 {len(active_configs)} 个模型的并行训练循环...")

    with ThreadPoolExecutor(max_workers=len(active_configs)) as executor:
        futures = {
            executor.submit(
                train_one_model,
                args, cfg, run_root, args.run_id, args.game, result_dict
            ): cfg["model_id"]
            for cfg in active_configs
        }
        try:
            for future in as_completed(futures):
                model_id = futures[future]
                try:
                    future.result()
                except Exception as e:
                    main_log(f"[{model_id}] 线程异常: {e}")
        except KeyboardInterrupt:
            main_log("KeyboardInterrupt，设置停止标志...")
            _stop_event.set()

    # 打印汇总
    print_summary(result_dict)
    main_log("所有模型训练循环已完成。")

    # 关闭主进程日志文件
    if _main_log_fp is not None:
        try:
            _main_log_fp.close()
        except Exception:
            pass


if __name__ == "__main__":
    main()
