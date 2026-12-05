#!/usr/bin/env python3
"""准备 vLLM 启动所需资产：merged 基模 + dummy LoRA。

该脚本只在远程 GPU 机器上由 shell 启动脚本调用一次，做两件事：
  1. base_model + SFT_LoRA → merged 模型（保存在 {base}_merged）
  2. 在 merged 模型上新建一个全零 LoRA 作为 vLLM 启动时 rl_adapter 的占位
     （PEFT 默认 B 矩阵全零，新建即满足；保存在 {base}_dummy_lora）

输出：把每个模型的 merged_path 和 dummy_lora_path 写入 manifest JSON 文件，
供 shell 脚本读取以构造 vLLM 启动参数。

幂等：若 merged 路径或 dummy LoRA 已存在则跳过。

用法：
  python3 prepare_vllm_assets.py \
      --game overcooked \
      --manifest /tmp/vllm_overcooked_assets.json \
      [--lora-rank 16] [--force]
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
from pathlib import Path
from typing import Dict, List

# ============================================================
# 与 multi_model_rl_loop.py 保持一致的模型配置
# ============================================================
MODEL_BASE = "/path/to/workspace/models"

MODEL_CONFIGS: List[Dict] = [
    {"model_id": "qwen25_0.5b", "base_model": f"{MODEL_BASE}/Qwen2.5-0.5B-Instruct",
     "overcooked_lora": f"{MODEL_BASE}/overcooked_qwen25_0.5b_lora_v1",
     "hok_lora":        f"{MODEL_BASE}/hok_qwen25_0.5b_lora_v1"},
    {"model_id": "qwen25_1.5b", "base_model": f"{MODEL_BASE}/Qwen2.5-1.5B-Instruct",
     "overcooked_lora": f"{MODEL_BASE}/overcooked_qwen25_1.5b_lora_v1",
     "hok_lora":        f"{MODEL_BASE}/hok_qwen25_1.5b_lora_v1"},
    {"model_id": "qwen25_3b",   "base_model": f"{MODEL_BASE}/Qwen2.5-3B-Instruct",
     "overcooked_lora": f"{MODEL_BASE}/overcooked_qwen25_3b_lora_v1",
     "hok_lora":        f"{MODEL_BASE}/hok_qwen25_3b_lora_v1"},
    {"model_id": "qwen25_7b",   "base_model": f"{MODEL_BASE}/Qwen2.5-7B-Instruct",
     "overcooked_lora": f"{MODEL_BASE}/overcooked_qwen25_7b_lora_v1",
     "hok_lora":        f"{MODEL_BASE}/hok_qwen25_7b_lora_v1"},
    {"model_id": "llama32_1b",  "base_model": f"{MODEL_BASE}/Llama-3.2-1B-Instruct",
     "overcooked_lora": f"{MODEL_BASE}/overcooked_llama32_1b_lora_v1",
     "hok_lora":        f"{MODEL_BASE}/hok_llama32_1b_lora_v1"},
    {"model_id": "llama32_3b",  "base_model": f"{MODEL_BASE}/Llama-3.2-3B-Instruct",
     "overcooked_lora": f"{MODEL_BASE}/overcooked_llama32_3b_lora_v1",
     "hok_lora":        f"{MODEL_BASE}/hok_llama32_3b_lora_v1"},
    {"model_id": "llama31_8b",  "base_model": f"{MODEL_BASE}/Llama-3.1-8B-Instruct",
     "overcooked_lora": f"{MODEL_BASE}/overcooked_llama31_8b_lora_v1",
     "hok_lora":        f"{MODEL_BASE}/hok_llama31_8b_lora_v1"},
    {"model_id": "qwen25_3b_base", "base_model": f"{MODEL_BASE}/Qwen2.5-3B",
     "overcooked_lora": f"{MODEL_BASE}/overcooked_qwen25_3b_base_lora_v1",
     "hok_lora":        ""},
]


def log(msg: str) -> None:
    print(f"[prepare_vllm_assets] {msg}", flush=True)


def merge_base_and_lora(base_model: str, lora_path: str, merged_path: Path) -> None:
    """把 base + SFT_LoRA 合并保存到 merged_path（CPU 执行，不占 GPU）。"""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    log(f"  merge: {base_model} + {Path(lora_path).name} → {merged_path}")
    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch.bfloat16,
        device_map="cpu",
        trust_remote_code=True,
    )
    model = PeftModel.from_pretrained(model, lora_path, device_map="cpu")
    model = model.merge_and_unload()

    merged_path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(merged_path))
    tokenizer.save_pretrained(str(merged_path))

    del model, tokenizer
    gc.collect()
    log(f"  merge 完成: {merged_path}")


def create_dummy_lora(merged_path: str, dummy_path: Path, rank: int = 16) -> None:
    """在 merged 模型上新建一个全零 LoRA（PEFT 默认 B=0 即全零），保存到 dummy_path。

    数学严格等价：merged + dummy(B=0) = merged，第一轮 rollout = SFT 推理。
    """
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    log(f"  dummy_lora: 在 {Path(merged_path).name} 上新建零 LoRA (rank={rank}) → {dummy_path}")

    # 根据模型架构选择 target_modules（与 SFT 保持一致：q/k/v/o + gate/up/down）
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj",
                      "gate_proj", "up_proj", "down_proj"]

    tokenizer = AutoTokenizer.from_pretrained(merged_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        merged_path,
        torch_dtype=torch.bfloat16,
        device_map="cpu",
        trust_remote_code=True,
    )
    lora_cfg = LoraConfig(
        r=rank,
        lora_alpha=rank * 2,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_modules,
    )
    peft_model = get_peft_model(model, lora_cfg)
    # PEFT 默认初始化已保证 lora_B 全零；此处显式再清零一次以防万一
    with torch.no_grad():
        for name, param in peft_model.named_parameters():
            if "lora_B" in name:
                param.zero_()

    dummy_path.mkdir(parents=True, exist_ok=True)
    peft_model.save_pretrained(str(dummy_path))
    tokenizer.save_pretrained(str(dummy_path))

    del peft_model, model, tokenizer
    gc.collect()
    log(f"  dummy_lora 完成: {dummy_path}")


def prepare_one(cfg: Dict, game: str, lora_rank: int, force: bool) -> Dict:
    """为一个模型准备资产，返回 {model_id, base, sft_lora, merged, dummy_lora}。"""
    model_id = cfg["model_id"]
    base_model = cfg["base_model"]
    sft_lora = cfg.get(f"{game}_lora", "")

    base_path = Path(base_model)
    merged_path = base_path.parent / f"{base_path.name}_merged_{game}"
    dummy_path  = base_path.parent / f"{base_path.name}_dummy_lora_{game}"

    # 没有 SFT LoRA：跳过 merge，直接用 base + 在 base 上建 dummy
    if not sft_lora or not Path(sft_lora).is_dir():
        log(f"[{model_id}] 无 SFT LoRA，使用 base 作为 merged")
        merged_for_dummy = base_model
        merged_out = base_model
    else:
        merged_for_dummy = str(merged_path)
        merged_out = str(merged_path)
        if force or not (merged_path / "config.json").is_file():
            merge_base_and_lora(base_model, sft_lora, merged_path)
        else:
            log(f"[{model_id}] merged 已存在，跳过: {merged_path}")

    # 创建 dummy LoRA
    if force or not (dummy_path / "adapter_config.json").is_file():
        create_dummy_lora(merged_for_dummy, dummy_path, rank=lora_rank)
    else:
        log(f"[{model_id}] dummy_lora 已存在，跳过: {dummy_path}")

    return {
        "model_id": model_id,
        "base": base_model,
        "sft_lora": sft_lora,
        "merged": merged_out,
        "dummy_lora": str(dummy_path),
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--game", choices=["overcooked", "hok"], required=True)
    p.add_argument("--manifest", required=True,
                   help="输出 manifest JSON 路径（供 shell 启动脚本读取）")
    p.add_argument("--models", nargs="*", default=None,
                   help="只处理指定 model_id（默认全部）")
    p.add_argument("--lora-rank", type=int, default=16,
                   help="dummy LoRA 的 rank（默认 16，足够小）")
    p.add_argument("--force", action="store_true",
                   help="强制重新生成（即使已存在）")
    return p.parse_args()


def main() -> int:
    args = parse_args()

    if args.models:
        active = [c for c in MODEL_CONFIGS if c["model_id"] in args.models]
    else:
        active = list(MODEL_CONFIGS)

    if not active:
        log("[ERROR] 没有有效的模型配置")
        return 1

    log(f"准备资产 game={args.game}  模型数={len(active)}  force={args.force}")

    manifest = {"game": args.game, "models": []}
    for cfg in active:
        try:
            entry = prepare_one(cfg, args.game, args.lora_rank, args.force)
            manifest["models"].append(entry)
        except Exception as e:
            log(f"[{cfg['model_id']}] [ERROR] {e}")
            return 2

    manifest_path = Path(args.manifest)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    log(f"manifest 已写入: {manifest_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
