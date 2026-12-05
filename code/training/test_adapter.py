#!/usr/bin/env python3
"""
test_adapter.py — 用 syncplan 的真实执行器检验 LoRA adapter 的 chain 生成质量。

设计：
  - 完全复用 syncplan/run_distill.py 的 _run_one_episode（环境随机化、build_input、
    EpisodeRunner 解析执行、失败分类全部原样），只把 GeminiOpenAIClient
    换成本地 Qwen2.5-7B(+LoRA) 客户端，接口保持一致（.chat(system, user) / .model_name）。
  - 四个测试组：
      base | forced_coordination   基座模型，未见 layout
      base | simple                基座模型，训练见过的 layout
      lora | forced_coordination   adapter，未见 layout
      lora | simple                adapter，训练见过的 layout
  - 每组 N 个 episode，seed 从 90000 起（训练数据用的是 42+episode_id，完全不相交）。
  - prompt 用训练时的短 instruction（与 SFT 数据一致，不加 few-shot）。

用法：
  CUDA_VISIBLE_DEVICES=1 .venv/bin/python test_adapter.py --episodes 25
"""

import argparse
import json
import os
import sys
import time
from collections import Counter

SYNCPLAN_ROOT = "/path/to/workspace/syncplan"
if SYNCPLAN_ROOT not in sys.path:
    sys.path.insert(0, SYNCPLAN_ROOT)

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

from run_distill import _run_one_episode  # noqa: E402

MODEL_DIR = "/path/to/workspace/models/Qwen2.5-7B-Instruct"
ADAPTER_DIR = "/path/to/workspace/runs/overcooked_qwen25_7b_lora_v1"
RESULTS_JSON = "/path/to/workspace/lora_train/adapter_test_results.json"
SEED_BASE = 90000

# 与 SFT 训练数据中的 instruction 字段逐字一致（run_distill.py 中的 sft_instruction）
SFT_INSTRUCTION = (
    "You are a planner for the cooperative cooking game **Overcooked**. "
    "Two players (player1, player2) share one kitchen and must work together "
    "to cook **one** onion soup and deliver it. The episode ends the moment "
    "the first soup is served."
)


class LocalLLMClient:
    """GeminiOpenAIClient 的本地替身：同样的 .chat(system, user) / .model_name 接口。"""

    def __init__(self, model, tokenizer, model_name, temperature=0.9, top_p=0.95, max_new_tokens=512):
        self.model = model
        self.tokenizer = tokenizer
        self._model_name = model_name
        self.temperature = temperature
        self.top_p = top_p
        self.max_new_tokens = max_new_tokens
        self.calls = 0
        self.total_gen_tokens = 0

    @property
    def model_name(self):
        return self._model_name

    def chat(self, system_prompt: str, user_input: str) -> str:
        self.calls += 1
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_input},
        ]
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(text, return_tensors="pt").to(self.model.device)
        prompt_len = inputs["input_ids"].shape[1]
        with torch.no_grad():
            out = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                temperature=self.temperature,
                top_p=self.top_p,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        new_tokens = out[0][prompt_len:]
        self.total_gen_tokens += new_tokens.shape[0]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True)


def run_condition(client, layout, episodes, horizon):
    rows = []
    for i in range(episodes):
        seed = SEED_BASE + i
        t0 = time.time()
        r = _run_one_episode(
            layout=layout,
            episode_id=i,
            seed=seed,
            horizon=horizon,
            max_wait_steps=100,
            llm_client=client,
            llm_system_prompt=SFT_INSTRUCTION,
            sft_instruction=SFT_INSTRUCTION,
        )
        dt = time.time() - t0
        if r["success"]:
            s = r["sample"]
            rows.append({
                "seed": seed, "success": True, "score": s["meta"]["score"],
                "fail_stage": None, "sec": round(dt, 1),
            })
            print(f"[{client.model_name}][{layout}] ep{i} seed={seed} OK "
                  f"score={s['meta']['score']} ({dt:.1f}s)", flush=True)
        else:
            fr = r["fail_record"]
            rows.append({
                "seed": seed, "success": False, "score": 0,
                "fail_stage": fr.get("fail_stage"),
                "fail_reason": str(fr.get("fail_reason"))[:150],
                "sec": round(dt, 1),
            })
            print(f"[{client.model_name}][{layout}] ep{i} seed={seed} FAIL "
                  f"stage={fr.get('fail_stage')} reason={str(fr.get('fail_reason'))[:90]} "
                  f"({dt:.1f}s)", flush=True)

    n = len(rows)
    ns = sum(1 for r in rows if r["success"])
    scores = [r["score"] for r in rows if r["success"]]
    stages = Counter(r["fail_stage"] for r in rows if not r["success"])
    return {
        "episodes": n,
        "success": ns,
        "success_rate": round(ns / n, 3),
        "delivered": sum(1 for s in scores if s and s > 0),
        "mean_score_success": round(sum(scores) / len(scores), 2) if scores else None,
        "mean_score_all": round(sum(r["score"] for r in rows) / n, 2),
        "fail_stages": dict(stages),
        "rows": rows,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=25)
    ap.add_argument("--horizon", type=int, default=100)
    ap.add_argument("--smoke", action="store_true", help="只跑 1 个 episode 验证链路")
    args = ap.parse_args()

    episodes = 1 if args.smoke else args.episodes

    print("=== loading tokenizer ===", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    print("=== loading base model (bf16, sdpa) ===", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR, torch_dtype=torch.bfloat16,
        attn_implementation="sdpa", device_map="cuda",
    )
    model.eval()
    print("=== base model loaded ===", flush=True)

    layouts = ["forced_coordination", "simple"]
    all_results = {}

    # ---- 条件 1/2：基座模型（无 adapter）----
    client = LocalLLMClient(model, tok, model_name="qwen25-7b-base")
    for layout in layouts:
        print(f"\n########## BASE model | layout={layout} ##########", flush=True)
        all_results[f"base|{layout}"] = run_condition(client, layout, episodes, args.horizon)

    # ---- 条件 3/4：加载 LoRA adapter ----
    print("\n=== loading LoRA adapter ===", flush=True)
    model = PeftModel.from_pretrained(model, ADAPTER_DIR)
    model.eval()
    client = LocalLLMClient(model, tok, model_name="qwen25-7b-lora")
    for layout in layouts:
        print(f"\n########## LORA model | layout={layout} ##########", flush=True)
        all_results[f"lora|{layout}"] = run_condition(client, layout, episodes, args.horizon)

    # ---- 汇总 ----
    print("\n\n================= 汇总 =================", flush=True)
    header = f"{'condition':28s} {'succ':>6s} {'rate':>6s} {'deliv':>6s} {'mean':>7s}   fail_stages"
    print(header, flush=True)
    print("-" * len(header), flush=True)
    for key, res in all_results.items():
        print(f"{key:28s} {res['success']:>3d}/{res['episodes']:<2d} "
              f"{res['success_rate']:>6.1%} {res['delivered']:>6d} "
              f"{(res['mean_score_all'] or 0):>7.2f}   {res['fail_stages']}", flush=True)

    with open(RESULTS_JSON, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    print(f"\nresults written to {RESULTS_JSON}", flush=True)
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
