#!/usr/bin/env python3
"""
test_adapter_seen.py — 只测 LoRA adapter 在训练见过的 4 个 layout 上的成功率。

训练数据覆盖的 layout（各 ~1000-1400 条）：
  simple(1424) / symmetric_room(1240) / random0(1205) / random1(1070)

与 test_adapter.py 完全同源：复用 syncplan 的 _run_one_episode，同样的
seed 起点（90000）、horizon=100、同一份 LoRA adapter，保证 4 个 layout
之间的数字可直接横向比较。

用法：
  CUDA_VISIBLE_DEVICES=1 .venv/bin/python test_adapter_seen.py --episodes 25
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
ADAPTER_DIR = os.environ.get("ADAPTER_DIR", "/path/to/workspace/runs/overcooked_qwen25_7b_lora_v1")
RESULTS_JSON = os.environ.get("RESULTS_JSON", "/path/to/workspace/lora_train/adapter_test_seen_layouts.json")
SEED_BASE = 90000

# 训练数据覆盖的 4 个 layout（含样本数，仅作注释参考）
LAYOUTS = ["simple", "symmetric_room", "random0", "random1"]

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
    args = ap.parse_args()

    print("=== loading tokenizer ===", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    print("=== loading base model (bf16, sdpa) ===", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR, torch_dtype=torch.bfloat16,
        attn_implementation="sdpa", device_map="cuda",
    )
    print("=== loading LoRA adapter ===", flush=True)
    model = PeftModel.from_pretrained(model, ADAPTER_DIR)
    model.eval()
    client = LocalLLMClient(model, tok, model_name="qwen25-7b-lora")

    all_results = {}
    for layout in LAYOUTS:
        print(f"\n########## LORA | layout={layout} (训练见过) ##########", flush=True)
        all_results[f"lora|{layout}"] = run_condition(client, layout, args.episodes, args.horizon)

    # ---- 汇总 ----
    print("\n\n================= 汇总：LoRA adapter @ 训练见过的 layout =================", flush=True)
    header = f"{'layout':22s} {'succ':>8s} {'rate':>7s} {'deliv':>6s} {'mean_succ':>10s} {'mean_all':>9s}   fail_stages"
    print(header, flush=True)
    print("-" * len(header), flush=True)
    for layout in LAYOUTS:
        res = all_results[f"lora|{layout}"]
        print(f"{layout:22s} {res['success']:>3d}/{res['episodes']:<4d} "
              f"{res['success_rate']:>6.1%} {res['delivered']:>6d} "
              f"{(res['mean_score_success'] or 0):>10.2f} {res['mean_score_all']:>9.2f}   "
              f"{res['fail_stages']}", flush=True)

    with open(RESULTS_JSON, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    print(f"\nresults written to {RESULTS_JSON}", flush=True)
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
