#!/usr/bin/env python3
"""
EIA Training Data Constructor (v3 — environment-driven labels)
===============================================================
Reads ``eia_raw_data.jsonl`` from collected experiment runs and converts them
into a single ``.pt`` file that ``train.py`` can consume directly.

Pipeline:
    raw JSONL  →  per-agent split  →  env-driven label  →  clean  →  pad  →  .pt

**KEY CHANGE (v3)**: Label Y is now based on ENVIRONMENT STATE CHANGES, not
LLM chain changes.  This eliminates the "LLM spontaneous replan" noise.

**KEY CHANGE (v4)**: Label Y is based on DYNAMIC EVENTS from
``dynamic_events.yaml``.  Only when a random event (drop_item, teleport,
scatter_pot, pot_reset, etc.) occurs AND the chain actually changes, Y=1.
This is the most precise labeling strategy.

**KEY CHANGE (v5)**: Label Y is based on DYNAMIC EVENTS + CRITICAL ITEM
IMPACT.  Y=1 only when a dynamic event occurs AND one of the following:
  (a) An item inside the Pot moved (scatter_pot / pot_reset)
  (b) An item held by a player teleported while the player stayed still
This eliminates false positives from events that don't actually affect plans.

Label logic (v4 — dynamic-events-driven):
    For each agent, we check if a random dynamic event occurred at this step:
    1. Load dynamic_events.yaml from the run directory
    2. Build step → [events] mapping
    3. Y=1 only if: (a) chain actually changed (not pure pop), AND
                     (b) a dynamic event occurred at this step, AND
                     (c) D is not near-zero.
    Fallback: if dynamic_events.yaml is missing, fall back to v2 logic.

Label logic (v3 — environment-driven):
    For each agent, we check if the environment change (D) is "task-relevant":
    1. Parse state_text to extract structured env state (Pot, Counters, Holdings)
    2. Compare prev vs curr state_text to detect KEY ENVIRONMENT EVENTS:
       - Pot state change (onion added, cooking started, soup ready)
       - Counter item appeared/disappeared
       - Another agent's held item changed (collaborative signal)
    3. Y=1 only if: (a) chain actually changed (not pure pop), AND
                     (b) a key environment event occurred that is relevant
                         to this agent's current tasks.
    Fallback: if state_text parsing fails, fall back to v2 logic.

Data cleaning steps (enabled by default):
    1. Filter Y=1 with D≈0:  Remove positive samples where entity state delta
       is near-zero — these are LLM-spontaneous replans, not environment-driven.
    2. Deduplicate conflicting labels:  When identical (E,S,D) inputs map to
       both Y=0 and Y=1 across episodes, remove ALL conflicting samples to
       eliminate label noise.

Usage:
    python construct_data.py <experiment_dir>
    python construct_data.py <experiment_dir> --L_max 16 --N_max 20 --M 2
    python construct_data.py <experiment_dir> --no_clean   # skip cleaning
    python construct_data.py <experiment_dir> --label_mode v2  # use old label logic
    python construct_data.py <experiment_dir> --label_mode v4  # use dynamic events label

The <experiment_dir> should contain numbered sub-folders (1/, 2/, ...) each
with an ``eia_raw_data.jsonl``.  The output ``.pt`` file and a human-readable
summary are written back into <experiment_dir>.

Output .pt format (compatible with train.py):
    {
        'E':             Tensor (N_samples, L_max, N_max),  # Task-Entity Dependency, {0,1}
        'S':             Tensor (N_samples, N_max, M),      # Previous frame entity state, [0,1]
        'D':             Tensor (N_samples, N_max, M),      # Entity state delta, [0,1]
        'Y':             Tensor (N_samples,),               # Labels, {0, 1}
        'chain_length':  int,                               # L_max (for fixed-dim compat)
        'num_entities':  int,                               # N_max (for fixed-dim compat)
        'chain_lengths': Tensor (N_samples,),               # per-sample real chain length
        'num_entities_real': Tensor (N_samples,),           # per-sample real entity count
        'metadata': {                                        # provenance info
            'source_dir': str,
            'num_episodes': int,
            'samples_per_episode': dict,
            'L_max': int, 'N_max': int, 'M': int,
        }
    }
"""

import argparse
import json
import os
import re
import sys
from collections import Counter, defaultdict
from hashlib import md5
from pathlib import Path

import numpy as np
import torch
import yaml


def parse_args():
    parser = argparse.ArgumentParser(
        description="Construct EIA training data (.pt) from experiment JSONL files"
    )
    parser.add_argument(
        "experiment_dir",
        type=str,
        help="Path to experiment directory containing numbered run folders "
             "(e.g. .../syncplan_director_vs_syncplan_director_qwen3.5-397b-a17b)",
    )
    parser.add_argument("--L_max", type=int, default=8,
                        help="Max chain length for padding (default: 8)")
    parser.add_argument("--N_max", type=int, default=64,
                        help="Max number of entities for padding (default: 64)")
    parser.add_argument("--M", type=int, default=2,
                        help="Number of entity attributes (default: 2)")
    parser.add_argument("--output", type=str, default="eia_train_data.pt",
                        help="Output filename (saved inside experiment_dir)")
    parser.add_argument("--skip_no_change", action="store_true", default=False,
                        help="Skip steps where D is all-zero (no entity change)")
    parser.add_argument("--balance", action="store_true", default=False,
                        help="Downsample majority class for 1:1 balance")
    # ── Data cleaning flags (enabled by default) ──
    parser.add_argument("--no_clean", action="store_true", default=False,
                        help="Disable ALL data cleaning steps")
    parser.add_argument("--filter_zero_D_y1", type=float, default=1e-4,
                        help="Filter Y=1 samples with D_norm below this threshold (0=disable)")
    parser.add_argument("--remove_conflicts", action="store_true", default=True,
                        help="Remove samples where identical (E,S,D) has conflicting Y labels")
    parser.add_argument("--remove_coarse_conflicts", action="store_true", default=True,
                        help="Remove samples where (E, D_quantized) are same but Y differs (coarse-grain noise)")
    parser.add_argument("--coarse_D_precision", type=int, default=2,
                        help="Decimal precision for D quantization in coarse conflict detection (default: 2 → 0.01)")
    parser.add_argument("--label_mode", type=str, default="v3",
                        choices=["v2", "v3", "v4", "v5", "v1_hok"],
                        help="Label mode: v2=chain-change based, v3=environment-driven (state_text), "
                             "v4=dynamic-events-driven (dynamic_events.yaml), "
                             "v5=dynamic-events + critical item impact, "
                             "v1_hok=LLM distillation for HoK (default: v3)")
    parser.add_argument("--env", type=str, default="overcooked",
                        choices=["overcooked", "hok"],
                        help="Environment type (default: overcooked)")
    parser.add_argument("--model_type", type=str, default="classic",
                        choices=["classic", "neural"],
                        help="Model type for HoK: 'classic' (merged E + features) or 'neural' (per-agent E) (default: classic)")
    parser.add_argument("--K_max", type=int, default=5,
                        help="Max number of agents for neural mode padding (default: 5)")
    parser.add_argument("--filter_d_norm_threshold", type=float, default=0.0,
                        help="Optional: filter samples with D_norm below threshold (0=disable)")
    parser.add_argument("--export_audit", type=str, default=None,
                        help="Export audit file (CSV/JSON) for label quality check")
    return parser.parse_args()


def load_steps_from_jsonl(jsonl_path: str) -> list:
    """Load all 'step' records from a single eia_raw_data.jsonl file."""
    steps = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                print(f"  [WARN] Skipping malformed JSON at line {line_num} in {jsonl_path}")
                continue
            if rec.get("type") == "step":
                steps.append(rec)
    return steps


# ═══════════════════════════════════════════════════════════════════════
# HoK Environment Support
# ═══════════════════════════════════════════════════════════════════════

def load_hok_jsonl(jsonl_path: str) -> list:
    """Load all records from a HoK EIA JSONL file (flat format, no run folders)."""
    steps = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                print(f"  [WARN] Skipping malformed JSON at line {line_num}")
                continue
            if rec.get("type") == "step":
                steps.append(rec)
    return steps


def process_hok_step(rec: dict, L_max: int, N_max: int, M: int,
                     model_type: str = "classic", K_max: int = 5) -> list:
    """Process a single HoK step record into training samples.

    HoK JSONL format (from collect_hok_eia.py v5):
        - S_prev: (N, M) matrix
        - S_curr: (N, M) matrix
        - D: (N, M) matrix
        - E: list of E-rows (variable length, merged)
        - per_agent_E: {agent_name: [[row1], [row2], ...]}  (per-agent E matrices)
        - chain_prev: {hero: [tasks]}
        - chain_curr: {hero: [tasks]}
        - llm_label: "CONTINUE" / "REPLAN" / "SUCCESS" / "FAIL"
        - label: 0 / 1 / 2 / 3

    v1_hok label mode: directly use the llm_label field.
    Supports two model types:
        - classic: merged E matrix + hand-crafted features
        - neural: per-agent E matrices (K_max, L_max, N_max) + agent_mask

    Returns:
        List of sample dicts (always 1 sample per frame — whole-team prediction)
    """
    from eia.e_matrix_utils import build_hok_E_row

    # Extract matrices
    S_raw = rec.get("S_prev", [])
    D_raw = rec.get("D", [])
    E_raw = rec.get("E", [])
    per_agent_E_raw = rec.get("per_agent_E", {})
    chain_prev = rec.get("chain_prev", {})
    llm_label = rec.get("llm_label", "CONTINUE")
    label = rec.get("label", 0)

    if not S_raw or not D_raw:
        return []

    n = len(S_raw)  # Should be 41 for HoK (expanded)
    m = len(S_raw[0]) if S_raw else 15  # Should be 15 for HoK (expanded)

    # Compute D norm
    D_norm = _compute_D_norm(D_raw)

    # Build S and D tensors
    S_tensor = torch.tensor(S_raw, dtype=torch.float32)
    D_tensor = torch.tensor(D_raw, dtype=torch.float32)
    S_padded = pad_2d(S_tensor, N_max, M)
    D_padded = pad_2d(D_tensor, N_max, M)

    # v1_hok label: directly use LLM label (四元标签: 0/1/2/3)
    Y = float(label)
    _LABEL_NAMES = {0: "continue", 1: "replan", 2: "success", 3: "fail"}
    label_reason = f"llm_{_LABEL_NAMES.get(label, 'unknown')}"

    event_id = rec.get("event_id", "unknown")
    event_index = rec.get("event_index", 0)

    if model_type == "neural":
        # ── 神经网络模式：保存 per-agent E 矩阵列表 ──
        # 构建 (K_max, L_max, N_max) 的 E 张量 + agent_mask
        E_list = torch.zeros(K_max, L_max, N_max, dtype=torch.float32)
        agent_mask = torch.zeros(K_max, dtype=torch.float32)
        chain_lengths = torch.zeros(K_max, dtype=torch.long)

        # 优先使用 per_agent_E（v5 格式），否则从 chain_prev 重建
        if per_agent_E_raw:
            agent_names = sorted(per_agent_E_raw.keys())
        else:
            agent_names = sorted(chain_prev.keys())

        for k, agent_name in enumerate(agent_names[:K_max]):
            if per_agent_E_raw and agent_name in per_agent_E_raw:
                agent_rows = per_agent_E_raw[agent_name]
            else:
                # 从 chain_prev 重建
                tasks = chain_prev.get(agent_name, [])
                agent_rows = []
                for task in tasks:
                    row = build_hok_E_row(task, n_entities=n, agent_name=agent_name)
                    agent_rows.append(row)
                if not agent_rows:
                    agent_rows = [[0.0] * n]

            w = len(agent_rows)
            if w > L_max:
                half = L_max // 2
                agent_rows = agent_rows[:half] + agent_rows[-(L_max - half):]
                w = L_max

            E_agent = torch.tensor(agent_rows, dtype=torch.float32)
            E_agent_padded = pad_2d(E_agent, L_max, N_max)
            E_list[k] = E_agent_padded
            agent_mask[k] = 1.0
            chain_lengths[k] = w

        return [{
            'E_list': E_list,           # (K_max, L_max, N_max)
            'S_padded': S_padded,       # (N_max, M)
            'D_padded': D_padded,       # (N_max, M)
            'Y': Y,
            'agent_mask': agent_mask,   # (K_max,)
            'chain_lengths': chain_lengths,  # (K_max,)
            'n': n,
            'D_norm': D_norm,
            'episode': event_id,
            'step': event_index,
            'label_reason': label_reason,
        }]

    else:
        # ── 经典 ML 模式：合并 E 矩阵 + 手工特征 ──
        # Rebuild E-matrix from chain_prev using shared e_matrix_utils
        e_rows = []
        for agent_name, tasks in chain_prev.items():
            for task in tasks:
                row = build_hok_E_row(task, n_entities=n, agent_name=agent_name)
                e_rows.append(row)

    if not e_rows:
        # Fallback: use E from JSONL if chain_prev is empty
        e_rows = E_raw if E_raw else [[0.0] * n]

    w = len(e_rows)
    # Clamp to L_max
    if w > L_max:
        half = L_max // 2
        e_rows = e_rows[:half] + e_rows[-(L_max - half):]
        w = L_max

    E_tensor = torch.tensor(e_rows, dtype=torch.float32)
    E_padded = pad_2d(E_tensor, L_max, N_max)

    return [{
        'E_padded': E_padded,
        'S_padded': S_padded,
        'D_padded': D_padded,
        'Y': Y,
        'w': w,
        'n': n,
        'is_pop': False,
        'D_norm': D_norm,
        'episode': event_id,
        'step': event_index,
        'agent': list(chain_prev.keys())[0] if chain_prev else 'unknown',
        'old_chain': list(chain_prev.values())[0] if chain_prev else [],
        'new_chain': list(rec.get("chain_curr", {}).values())[0] if rec.get("chain_curr") else [],
        'label_reason': label_reason,
    }]


def main_hok(args):
    """Main processing loop for HoK environment (flat JSONL input).

    Supports two model types:
        - classic: merged E matrix + hand-crafted features → XGBoost/LightGBM/RF
        - neural: per-agent E matrices → EIAMultiAgent neural network
    """
    exp_dir = Path(args.experiment_dir).resolve()
    L_max = args.L_max
    N_max = args.N_max
    M = args.M
    K_max = args.K_max
    model_type = args.model_type
    do_clean = not args.no_clean

    print("=" * 65)
    print(f"  EIA Training Data Constructor — HoK (v5 四元标签 + 双模型)")
    print("=" * 65)
    print(f"  Source:      {exp_dir}")
    print(f"  L_max:      {L_max}")
    print(f"  N_max:      {N_max}")
    print(f"  M:          {M}")
    print(f"  K_max:      {K_max}")
    print(f"  Model type: {model_type}")
    print(f"  Label:      v1_hok (LLM distillation, 4-class)")
    print(f"  Clean:      {'ON' if do_clean else 'OFF'}")
    print("=" * 65)

    # --- Discover JSONL files ---
    # HoK uses flat JSONL files (not numbered run folders)
    jsonl_files = []
    if exp_dir.is_file() and exp_dir.suffix == '.jsonl':
        # Direct JSONL file path
        jsonl_files = [exp_dir]
        exp_dir = exp_dir.parent
    else:
        # Search for JSONL files in directory
        jsonl_files = sorted(exp_dir.glob("*.jsonl"))
        if not jsonl_files:
            # Also check numbered subdirs
            run_dirs = sorted(
                [d for d in exp_dir.iterdir() if d.is_dir() and d.name.isdigit()],
                key=lambda d: int(d.name),
            )
            for rd in run_dirs:
                jsonl_files.extend(sorted(rd.glob("*.jsonl")))

    if not jsonl_files:
        print(f"ERROR: No JSONL files found in {exp_dir}")
        sys.exit(1)

    print(f"\n  Found {len(jsonl_files)} JSONL file(s)")

    # --- Load all steps ---
    all_samples = []
    chain_length_counter = Counter()

    for jsonl_path in jsonl_files:
        steps = load_hok_jsonl(str(jsonl_path))
        count_before = len(all_samples)

        for rec in steps:
            samples = process_hok_step(rec, L_max, N_max, M,
                                       model_type=model_type, K_max=K_max)
            for s in samples:
                all_samples.append(s)
                if model_type == "classic":
                    chain_length_counter[s['w']] += 1

        count_new = len(all_samples) - count_before
        _LABEL_NAMES = {0.0: "CONTINUE", 1.0: "REPLAN", 2.0: "SUCCESS", 3.0: "FAIL"}
        label_counts = Counter(_LABEL_NAMES.get(s['Y'], 'UNK') for s in all_samples[count_before:])
        print(f"  {jsonl_path.name}: {count_new} samples ({dict(label_counts)})")

    if not all_samples:
        print("ERROR: No valid step records found!")
        sys.exit(1)

    total_raw = len(all_samples)
    label_dist = Counter(s['Y'] for s in all_samples)
    print(f"\n  Raw samples:     {total_raw}")
    print(f"  CONTINUE (Y=0): {label_dist.get(0.0, 0)} ({label_dist.get(0.0, 0) / max(total_raw, 1):.1%})")
    print(f"  REPLAN (Y=1):   {label_dist.get(1.0, 0)} ({label_dist.get(1.0, 0) / max(total_raw, 1):.1%})")
    print(f"  SUCCESS (Y=2):  {label_dist.get(2.0, 0)} ({label_dist.get(2.0, 0) / max(total_raw, 1):.1%})")
    print(f"  FAIL (Y=3):     {label_dist.get(3.0, 0)} ({label_dist.get(3.0, 0) / max(total_raw, 1):.1%})")

    # --- Optional: filter by D_norm threshold ---
    filtered_d_norm = 0
    if args.filter_d_norm_threshold > 0:
        threshold = args.filter_d_norm_threshold
        before = len(all_samples)
        all_samples = [s for s in all_samples if s['D_norm'] >= threshold]
        filtered_d_norm = before - len(all_samples)
        print(f"\n  🧹 Filter D_norm < {threshold}: removed {filtered_d_norm} samples")

    # --- Data cleaning: filter Y=1 with D≈0 ---
    filtered_y1_zero_D = 0
    if do_clean and args.filter_zero_D_y1 > 0:
        threshold = args.filter_zero_D_y1
        before = len(all_samples)
        all_samples = [
            s for s in all_samples
            if not (s['Y'] == 1.0 and s['D_norm'] < threshold)
        ]
        filtered_y1_zero_D = before - len(all_samples)
        if filtered_y1_zero_D > 0:
            print(f"  🧹 Filter Y=1 with D_norm < {threshold}: removed {filtered_y1_zero_D}")

    # --- Data cleaning: remove conflicts (classic mode only) ---
    removed_conflicts = 0
    if do_clean and args.remove_conflicts and model_type == "classic":
        input_to_samples = defaultdict(list)
        for i, s in enumerate(all_samples):
            key_bytes = (s['E_padded'].numpy().tobytes()
                         + s['S_padded'].numpy().tobytes()
                         + s['D_padded'].numpy().tobytes())
            key = md5(key_bytes).hexdigest()
            input_to_samples[key].append(i)

        conflict_indices = set()
        for key, indices in input_to_samples.items():
            ys = set(all_samples[idx]['Y'] for idx in indices)
            if len(ys) > 1:
                conflict_indices.update(indices)

        before = len(all_samples)
        all_samples = [s for i, s in enumerate(all_samples) if i not in conflict_indices]
        removed_conflicts = before - len(all_samples)
        if removed_conflicts > 0:
            print(f"  🧹 Remove label conflicts: removed {removed_conflicts}")

    # --- Build tensors ---
    if not all_samples:
        print("ERROR: No samples remaining after cleaning!")
        sys.exit(1)

    if model_type == "neural":
        # ── 神经网络模式：保存 per-agent E 矩阵列表 ──
        all_E_list = torch.stack([s['E_list'] for s in all_samples])       # (N, K_max, L_max, N_max)
        all_S = torch.stack([s['S_padded'] for s in all_samples])          # (N, N_max, M)
        all_D = torch.stack([s['D_padded'] for s in all_samples])          # (N, N_max, M)
        all_Y = torch.tensor([s['Y'] for s in all_samples], dtype=torch.long)  # (N,) 四分类整数标签
        all_agent_mask = torch.stack([s['agent_mask'] for s in all_samples])  # (N, K_max)
        all_chain_lengths = torch.stack([s['chain_lengths'] for s in all_samples])  # (N, K_max)
        num_entities_real = torch.tensor([s['n'] for s in all_samples], dtype=torch.long)

        total = len(all_Y)
        label_dist_final = Counter(all_Y.tolist())
        print(f"\n  Final samples:   {total}")
        for lbl in [0, 1, 2, 3]:
            cnt = label_dist_final.get(lbl, 0)
            print(f"  Y={lbl}: {cnt} ({cnt / max(total, 1):.1%})")

        output_path = exp_dir / args.output
        data_dict = {
            "E": all_E_list,
            "S": all_S,
            "D": all_D,
            "Y": all_Y,
            "agent_mask": all_agent_mask,
            "chain_lengths": all_chain_lengths,
            "num_entities_real": num_entities_real,
            "metadata": {
                "source_dir": str(exp_dir),
                "env": "hok",
                "model_type": "neural",
                "num_classes": 4,
                "L_max": L_max,
                "N_max": N_max,
                "M": M,
                "K_max": K_max,
                "total_samples": total,
                "label_distribution": dict(label_dist_final),
                "raw_samples": total_raw,
                "cleaning_enabled": do_clean,
                "label_mode": "v1_hok",
            },
        }
        torch.save(data_dict, str(output_path))
        print(f"\n  ✅ Saved: {output_path}")
        print(f"     E: {all_E_list.shape}, S: {all_S.shape}, D: {all_D.shape}, Y: {all_Y.shape}")
        print(f"     agent_mask: {all_agent_mask.shape}, chain_lengths: {all_chain_lengths.shape}")

    else:
        # ── 经典 ML 模式：合并 E 矩阵 + 手工特征 ──
        all_E = torch.stack([s['E_padded'] for s in all_samples])
        all_S = torch.stack([s['S_padded'] for s in all_samples])
        all_D = torch.stack([s['D_padded'] for s in all_samples])
        all_Y = torch.tensor([s['Y'] for s in all_samples], dtype=torch.float32)
        chain_lengths_t = torch.tensor([s['w'] for s in all_samples], dtype=torch.long)
        num_entities_real = torch.tensor([s['n'] for s in all_samples], dtype=torch.long)

        E, S, D, Y = all_E, all_S, all_D, all_Y
        total = len(Y)
        label_dist_final = Counter(Y.tolist())
        print(f"\n  Final samples:   {total}")
        for lbl in [0.0, 1.0, 2.0, 3.0]:
            cnt = label_dist_final.get(lbl, 0)
            print(f"  Y={int(lbl)}: {cnt} ({cnt / max(total, 1):.1%})")

        # --- Optional: balance ---
        if args.balance:
            # 对四分类做平衡采样
            label_counts = Counter(Y.tolist())
            if len(label_counts) > 1:
                minority = min(label_counts.values())
                keep_indices = []
                torch.manual_seed(42)
                for lbl, cnt in label_counts.items():
                    lbl_idx = (Y == lbl).nonzero(as_tuple=True)[0]
                    if cnt > minority:
                        lbl_idx = lbl_idx[torch.randperm(len(lbl_idx))[:minority]]
                    keep_indices.append(lbl_idx)
                keep_idx = torch.cat(keep_indices)
                keep_idx = keep_idx[torch.argsort(keep_idx)]
                E, S, D, Y = E[keep_idx], S[keep_idx], D[keep_idx], Y[keep_idx]
                chain_lengths_t = chain_lengths_t[keep_idx]
                num_entities_real = num_entities_real[keep_idx]
                print(f"  After balancing: {len(Y)} samples")

        output_path = exp_dir / args.output
        data_dict = {
            "E": E,
            "S": S,
            "D": D,
            "Y": Y,
            "chain_length": L_max,
            "num_entities": N_max,
            "chain_lengths": chain_lengths_t,
            "num_entities_real": num_entities_real,
            "metadata": {
                "source_dir": str(exp_dir),
                "env": "hok",
                "model_type": "classic",
                "num_classes": 4,
                "L_max": L_max,
                "N_max": N_max,
                "M": M,
                "total_samples": len(Y),
                "label_distribution": dict(Counter(Y.tolist())),
                "raw_samples": total_raw,
                "filtered_d_norm": filtered_d_norm,
                "filtered_y1_zero_D": filtered_y1_zero_D,
                "removed_conflicts": removed_conflicts,
                "balanced": args.balance,
                "cleaning_enabled": do_clean,
                "label_mode": "v1_hok",
                "E_rebuilt_from_tasks": True,
            },
        }
        torch.save(data_dict, str(output_path))
        print(f"\n  ✅ Saved: {output_path}")
        print(f"     E: {E.shape}, S: {S.shape}, D: {D.shape}, Y: {Y.shape}")

    # --- Export audit file if requested ---
    if args.export_audit:
        audit_path = Path(args.export_audit)
        audit_data = []
        for s in all_samples[:1000]:  # Limit to 1000 for readability
            audit_data.append({
                "event_id": s.get('episode', ''),
                "step": s.get('step', 0),
                "agent": s.get('agent', ''),
                "Y": s['Y'],
                "D_norm": round(s['D_norm'], 4),
                "label_reason": s.get('label_reason', ''),
                "chain_length": s['w'],
            })
        with open(audit_path, "w", encoding="utf-8") as f:
            json.dump(audit_data, f, ensure_ascii=False, indent=2)
        print(f"  📝 Audit file: {audit_path} ({len(audit_data)} samples)")

    # --- Print train.py command ---
    print(f"\n  To train:")
    print(f"    cd /path/to/workspace/SyncPlan/eia")
    print(f"    python train.py --data {output_path} --L_max {L_max} --N_max {N_max} --M {M}")
    print()


def _is_agent_pure_pop(old_chain: list, new_chain: list) -> bool:
    """Check if a single agent's chain change is just task completion (pure pop).

    Returns True if new_chain is a strict suffix of old_chain:
        old = [A, B, C, D], new = [B, C, D]  →  True (popped A)
        old = [A, B, C], new = [X, B, C]     →  False (strategy change)
    """
    if old_chain == new_chain:
        return False  # not a change at all
    for k in range(1, len(old_chain) + 1):
        if old_chain[k:] == new_chain:
            return True
    return False


def pad_2d(tensor_2d: torch.Tensor, target_rows: int, target_cols: int) -> torch.Tensor:
    """Pad a 2D tensor to (target_rows, target_cols) with zeros."""
    r, c = tensor_2d.shape
    padded = torch.zeros(target_rows, target_cols)
    padded[:r, :c] = tensor_2d
    return padded


def _facility_to_entity_indices(facility: str) -> list:
    """Map facility name → EIA entity indices. Same logic as eia_manager.py."""
    fl = facility.lower()
    if "pot" in fl:
        return [0, 1, 2]
    if "onion" in fl:
        return [0, 1, 2]
    if "plate" in fl or "dish" in fl:
        return [3]
    if "serv" in fl:
        return [3]
    if "counter" in fl:
        return [0, 1, 2, 3]
    return []


def _extract_task_entity(task_text: str) -> str:
    """Extract facility name from task text. Same logic as OvercookedAdapter.

    增强版：补充了 wait/move/stay 等任务类型的实体映射：
      - 'wait for cooking to complete' → Pot（等待锅烹饪完成）
      - 'wait for partner to load soup' / 'wait for soup' → Pot（等待装汤，涉及锅和盘子）
      - 'wait for Player X to load soup' → Pot
      - 'load soup onto plate' → Pot（装汤操作涉及锅）
      - 'move to (x, y)' → None（通用移动，无法确定目标设施）
      - 'stay' → None（原地等待，不涉及特定设施）
    """
    if not task_text:
        return None
    tl = task_text.lower()

    # 精确匹配已知设施名
    known = [
        "Onion Dispenser 1", "Onion Dispenser 2",
        "Plate Dispenser 1", "Plate Dispenser 2",
        "Kitchen Counter 1", "Kitchen Counter 2",
        "Kitchen Counter 3", "Kitchen Counter 4",
        "Shared Counter 1", "Shared Counter 2", "Shared Counter 3",
        "Serving Area", "Pot",
    ]
    matches = [n for n in known if n.lower() in tl]
    if matches:
        return max(matches, key=len)

    # ── 补充：wait/cooking/soup 相关任务 → Pot ──
    # 'wait for cooking to complete' → 等待锅烹饪，关注 Pot
    if 'cooking' in tl:
        return "Pot"
    # 'load soup onto plate' → 装汤操作，涉及 Pot
    if 'load soup' in tl or 'soup' in tl:
        return "Pot"

    # ── 通用关键词匹配 ──
    if "pot" in tl:
        return "Pot"
    if "serving" in tl or "deliver" in tl:
        return "Serving Area"
    if "plate" in tl:
        return "Plate Dispenser"
    if "onion" in tl or "dispenser" in tl:
        return "Onion Dispenser"
    if "counter" in tl:
        return "Counter"

    # 'move to (x, y)' / 'stay' 等无法映射到设施的任务 → None
    return None


def _agent_name_to_entity_index(agent_name: str) -> int:
    """Map agent name to entity index. Chef=4, Assistant=5."""
    if not agent_name:
        return -1
    al = agent_name.lower()
    if 'player 1' in al or 'chef' in al or 'player1' in al:
        return 4  # Chef
    if 'player 2' in al or 'assistant' in al or 'player2' in al:
        return 5  # Assistant
    return -1


def _get_other_agent_index(agent_name: str) -> int:
    """获取对方 agent 的 entity index。"""
    my_idx = _agent_name_to_entity_index(agent_name)
    if my_idx == 4:
        return 5  # 我是 Chef，对方是 Assistant
    if my_idx == 5:
        return 4  # 我是 Assistant，对方是 Chef
    return -1


def _is_collaborative_task(task_text: str) -> bool:
    """判断任务是否涉及协作/等待对方 agent。

    精确匹配协作关键词（避免误判）：
    - 'wait for partner' / 'wait for player' → 明确等待对方
    - 'coordinate' / 'other player' / 'teammate' → 明确协作
    - 'help' / 'assist' → 需要对方帮助
    - 'pass to' / 'hand to' → 传递物品给对方
    - 'together' / '一起' → 共同完成

    注意：以下不算协作任务：
    - 'wait for cooking to complete' → 等待锅烹饪，不涉及对方 agent
    - 'wait for soup to be loaded' → 等待装汤完成，不一定需要对方
    """
    if not task_text:
        return False
    tl = task_text.lower()
    collab_keywords = [
        # 明确等待对方 agent 的关键词
        'wait for partner', 'wait for player',
        'wait for other',
        # 明确提到对方 agent
        'coordinate', 'other player', 'partner', 'teammate',
        'player 1', 'player 2', 'chef', 'assistant',
        # 需要对方帮助/传递
        'help', 'assist', 'pass to', 'hand to', 'together',
        # 中文关键词
        '等待对方', '协调', '配合', '传递', '一起',
    ]
    return any(kw in tl for kw in collab_keywords)


def _rebuild_E_row(task_text: str, n_entities: int = 6,
                   agent_name: str = None) -> list:
    """Build a single E row from task text. Returns list of float (length n_entities).

    方案 A+B：
      A) 标记自身 agent 的 entity 列 = 1（"这是我的任务"）
      B) 如果任务文本涉及协作/等待，额外标记对方 agent 的 entity 列 = 1

    这样模型可以利用 S/D 中 agent 位置信息来判断：
      - 自己的位置变化是否影响自己的任务
      - 对方的位置变化是否影响需要协作的任务
    """
    row = [0.0] * n_entities
    facility = _extract_task_entity(task_text)
    if facility:
        for idx in _facility_to_entity_indices(facility):
            if idx < n_entities:
                row[idx] = 1.0

    # 方案 A：标记自身 agent
    if agent_name:
        my_idx = _agent_name_to_entity_index(agent_name)
        if 0 <= my_idx < n_entities:
            row[my_idx] = 1.0

    # 方案 B：如果任务涉及协作，标记对方 agent
    if agent_name and _is_collaborative_task(task_text):
        other_idx = _get_other_agent_index(agent_name)
        if 0 <= other_idx < n_entities:
            row[other_idx] = 1.0

    return row


def _compute_D_norm(D_raw: list) -> float:
    """Compute L2 norm of D matrix (list of lists)."""
    total = 0.0
    for row in D_raw:
        for v in row:
            total += v * v
    return total ** 0.5


# ═══════════════════════════════════════════════════════════════════════
# v4 标签逻辑：基于 dynamic_events.yaml 的随机事件
# ═══════════════════════════════════════════════════════════════════════

def load_dynamic_events(run_dir: Path) -> dict:
    """从 run_dir/dynamic_events.yaml 加载随机事件，返回 step → [events] 映射。

    每个 event 是一个 dict，包含 'type', 'step', 'details' 字段。
    事件类型包括：
        - drop_item:        玩家手中物品掉落
        - teleport_onions:  洋葱被随机传送
        - teleport_player:  玩家被随机传送
        - scatter_pot:      锅中洋葱被打散飞出
        - teleport_plate:   盘子被随机传送
        - pot_reset:        锅被重置（内容消失）

    Returns:
        dict: {step_number: [event1, event2, ...]}，如果文件不存在则返回空 dict
    """
    events_path = run_dir / "dynamic_events.yaml"
    if not events_path.exists():
        return {}

    try:
        with open(events_path, "r", encoding="utf-8") as f:
            # 使用 FullLoader 以支持 !!python/tuple 等 Python 特有标签
            events_list = yaml.full_load(f)
    except Exception as e:
        print(f"  [WARN] Failed to load {events_path}: {e}")
        return {}

    if not events_list or not isinstance(events_list, list):
        return {}

    step_to_events = defaultdict(list)
    for event in events_list:
        step = event.get("step")
        if step is not None:
            step_to_events[step].append(event)

    return dict(step_to_events)


def _is_dynamic_event_relevant_to_agent(events: list, agent_name: str,
                                         old_chain: list) -> bool:
    """判断 dynamic_events.yaml 中的随机事件是否与该 agent 的当前任务链相关。

    核心逻辑：
    - scatter_pot / pot_reset → 如果 agent 的任务涉及 pot/cooking/soup
    - drop_item → 如果是自己掉的物品，或者掉的物品与自己的任务相关
    - teleport_player → 如果是自己被传送
    - teleport_onions / teleport_plate → 如果 agent 的任务涉及对应物品

    保守策略：只要有随机事件发生，大概率都需要 replan，所以默认返回 True。
    """
    if not events:
        return False

    # 保守策略：任何随机事件都可能影响所有 agent 的计划
    # 因为随机事件本质上是不可预测的环境干扰，几乎总是需要重新规划
    return True


def _compute_v4_label(agent_name: str, old_chain: list, new_chain: list,
                      dynamic_events: list, D_norm: float) -> tuple:
    """计算 v4 标签：基于 dynamic_events.yaml 随机事件。

    标签逻辑：
        1. chain 没变 → Y=0
        2. 纯 pop（正常任务完成）→ Y=0
        3. chain 变了但 D=0 → Y=0（LLM 自发 replan）
        4. 该 step 有随机事件发生 + chain 变了（非 pure pop）→ Y=1
        5. 该 step 没有随机事件但 chain 变了 → Y=0（LLM 自发 replan，无外部干扰）

    Args:
        agent_name: agent 名称（如 'Player 1'）
        old_chain: 该 agent 的旧任务链
        new_chain: 该 agent 的新任务链
        dynamic_events: 该 step 的随机事件列表（来自 dynamic_events.yaml）
        D_norm: D 矩阵的 L2 范数

    Returns:
        (Y, label_reason): Y 为 0.0 或 1.0，label_reason 为字符串
    """
    # 1. chain 没变 → Y=0
    if old_chain == new_chain:
        return 0.0, 'no_change'

    # 2. 纯 pop（正常任务完成）→ Y=0
    if _is_agent_pure_pop(old_chain, new_chain):
        return 0.0, 'pure_pop'

    # 3. chain 变了，但 D=0（环境完全没变）→ Y=0
    if D_norm < 1e-4:
        return 0.0, 'llm_spontaneous_zero_D'

    # 4. 检查该 step 是否有随机事件
    if dynamic_events and len(dynamic_events) > 0:
        # 有随机事件发生，检查是否与该 agent 相关
        if _is_dynamic_event_relevant_to_agent(dynamic_events, agent_name, old_chain):
            event_types = [e.get('type', 'unknown') for e in dynamic_events]
            return 1.0, f"dynamic_event:{event_types}"
        else:
            event_types = [e.get('type', 'unknown') for e in dynamic_events]
            return 0.0, f"dynamic_event_irrelevant:{event_types}"

    # 5. 没有随机事件但 chain 变了 → Y=0（LLM 自发 replan）
    return 0.0, 'llm_spontaneous_no_dynamic_event'


# ═══════════════════════════════════════════════════════════════════════
# v5 标签逻辑：基于 dynamic_events + 物品实际影响判断
# ═══════════════════════════════════════════════════════════════════════
# 核心思想：不是所有动态事件都需要 replan，只有以下两种情况才需要：
#   1. 锅内的物品被移走了（scatter_pot / pot_reset 事件）
#   2. 玩家手里的物品被瞬移了（drop_item 事件，或 D 矩阵中检测到）
#
# 判断方式：双重检测
#   方式 A：直接从 dynamic_events 的事件类型判断（最可靠）
#     - scatter_pot → 锅内物品被散射
#     - pot_reset → 锅被重置
#     - drop_item → 玩家手里的物品掉落
#   方式 B：从 S/D 矩阵检测（补充检测，处理事件类型未覆盖的情况）
#     - 物品在锅位置且 D 中有位移
#     - 物品与玩家重合且 D 中物品有位移但玩家没动
# ═══════════════════════════════════════════════════════════════════════

# symmetric_room 布局常量
_V5_POT_POS_NORM = (2.0 / 4.0, 0.0 / 3.0)  # Pot at (2,0), normalized: (0.5, 0.0)
_V5_POS_TOLERANCE = 0.01  # 归一化坐标的容差


def _is_item_at_pot(sx: float, sy: float) -> bool:
    """判断物品是否在锅的位置（归一化坐标）。"""
    return (abs(sx - _V5_POT_POS_NORM[0]) < _V5_POS_TOLERANCE and
            abs(sy - _V5_POT_POS_NORM[1]) < _V5_POS_TOLERANCE)


def _is_item_held_by_player(item_sx: float, item_sy: float,
                             player_sx: float, player_sy: float) -> bool:
    """判断物品是否被玩家持有（位置重合）。"""
    return (abs(item_sx - player_sx) < _V5_POS_TOLERANCE and
            abs(item_sy - player_sy) < _V5_POS_TOLERANCE)


def _compute_v5_label(agent_name: str, old_chain: list, new_chain: list,
                      dynamic_events: list, D_norm: float,
                      S_raw: list, D_raw: list) -> tuple:
    """计算 v5 标签：基于 dynamic_events + 物品实际影响判断。

    v5 标签逻辑（比 v4 更精准）：
        1. chain 没变 → Y=0
        2. 纯 pop（正常任务完成）→ Y=0
        3. 没有随机事件 → Y=0（LLM 自发 replan）
        4. 有随机事件，双重检测是否真正影响了关键物品：
           方式 A（事件类型检测）：
             - scatter_pot / pot_reset → 锅内物品受影响 → Y=1
             - drop_item → 玩家手里的物品掉落 → Y=1
           方式 B（S/D 矩阵检测，补充）：
             - 物品在锅位置且 D 中有位移 → Y=1
             - 物品与玩家重合且 D 中物品有位移但玩家没动 → Y=1
           都不满足 → Y=0

    实体索引：
        0=Onion1, 1=Onion2, 2=Onion3, 3=Plate, 4=Chef, 5=Assistant
    S_raw: (n, 2) 上一帧归一化位置
    D_raw: (n, 2) 帧间变化量（绝对值）

    Args:
        agent_name: agent 名称
        old_chain: 旧任务链
        new_chain: 新任务链
        dynamic_events: 该 step 的随机事件列表
        D_norm: D 矩阵的 L2 范数
        S_raw: S_prev 矩阵（list of lists），上一帧实体位置
        D_raw: D 矩阵（list of lists），帧间变化量

    Returns:
        (Y, label_reason)
    """
    # 1. chain 没变 → Y=0
    if old_chain == new_chain:
        return 0.0, 'no_change'

    # 2. 纯 pop（正常任务完成）→ Y=0
    if _is_agent_pure_pop(old_chain, new_chain):
        return 0.0, 'pure_pop'

    # 3. 没有随机事件 → Y=0（LLM 自发 replan）
    if not dynamic_events or len(dynamic_events) == 0:
        return 0.0, 'llm_spontaneous_no_dynamic_event'

    # 4. 有随机事件，双重检测
    event_types = [e.get('type', 'unknown') for e in dynamic_events]
    n_entities = min(len(S_raw), 6)

    # ══════════════════════════════════════════════════════════
    # 方式 A：直接从事件类型判断（最可靠，不依赖 D 矩阵）
    # ══════════════════════════════════════════════════════════
    for ev in dynamic_events:
        ev_type = ev.get('type', '')
        details = ev.get('details', {})

        # A1: scatter_pot → 锅内物品被散射出来
        if ev_type == 'scatter_pot':
            scattered = details.get('scattered', 0)
            pot_pos = details.get('pot_pos', None)
            return 1.0, f"v5_pot_item_moved:{event_types}|scatter_pot(scattered={scattered})"

        # A2: pot_reset → 锅被重置（物品清空）
        if ev_type == 'pot_reset':
            return 1.0, f"v5_pot_item_moved:{event_types}|pot_reset"

        # A3: drop_item → 玩家手里的物品掉落
        if ev_type == 'drop_item':
            drop_agent = details.get('agent', -1)
            item = details.get('item', 'unknown')
            # 判断是否与当前 agent 相关
            # agent 字段: 0=Player 1, 1=Player 2
            agent_idx = _agent_name_to_entity_index(agent_name)
            drop_agent_idx = 4 + drop_agent if isinstance(drop_agent, int) else -1
            # drop_item 影响被 drop 的玩家（手里东西掉了）
            if drop_agent_idx == agent_idx:
                return 1.0, f"v5_held_item_teleported:{event_types}|drop_item(agent={drop_agent},item={item})"

    # ══════════════════════════════════════════════════════════
    # 方式 B：从 S/D 矩阵检测（补充检测）
    # ══════════════════════════════════════════════════════════
    item_indices = list(range(min(4, n_entities)))  # [0, 1, 2, 3]
    chef_idx = 4 if n_entities > 4 else -1
    asst_idx = 5 if n_entities > 5 else -1

    # B1: 锅内的物品位置变了
    for i in item_indices:
        sx, sy = S_raw[i][0], S_raw[i][1]
        dx, dy = D_raw[i][0], D_raw[i][1]
        d_mag = (dx**2 + dy**2) ** 0.5
        if _is_item_at_pot(sx, sy) and d_mag > _V5_POS_TOLERANCE:
            entity_name = ['Onion1', 'Onion2', 'Onion3', 'Plate'][i]
            return 1.0, f"v5_pot_item_moved:{event_types}|D_detect({entity_name},d={d_mag:.3f})"

    # B2: 玩家手里的物品位置变了但玩家没移动
    for player_idx in [chef_idx, asst_idx]:
        if player_idx < 0 or player_idx >= n_entities:
            continue
        player_sx, player_sy = S_raw[player_idx][0], S_raw[player_idx][1]
        player_dx, player_dy = D_raw[player_idx][0], D_raw[player_idx][1]
        player_d_mag = (player_dx**2 + player_dy**2) ** 0.5
        player_name = 'Chef' if player_idx == 4 else 'Assistant'
        player_static = player_d_mag < _V5_POS_TOLERANCE

        for i in item_indices:
            sx, sy = S_raw[i][0], S_raw[i][1]
            dx, dy = D_raw[i][0], D_raw[i][1]
            d_mag = (dx**2 + dy**2) ** 0.5
            if (_is_item_held_by_player(sx, sy, player_sx, player_sy)
                    and d_mag > _V5_POS_TOLERANCE and player_static):
                entity_name = ['Onion1', 'Onion2', 'Onion3', 'Plate'][i]
                return 1.0, f"v5_held_item_teleported:{event_types}|D_detect({entity_name}@{player_name},d={d_mag:.3f})"

    # 有动态事件但不满足上述条件 → Y=0
    return 0.0, f"v5_event_no_critical_impact:{event_types}"


# ═══════════════════════════════════════════════════════════════════════
# v3 标签逻辑：基于环境状态变化，而非 LLM chain 变化
# ═══════════════════════════════════════════════════════════════════════

def _parse_env_state_from_text(state_text: str) -> dict:
    """从 state_text 中解析出结构化的环境状态。

    返回:
        {
            'pot_state': str,          # 'empty' | '1/3' | '2/3' | 'cooking_N' | 'ready'
            'pot_onions': int,         # 锅中洋葱数量 0-3
            'pot_cooking': bool,       # 是否正在烹饪
            'pot_ready': bool,         # 汤是否做好
            'counter_items': dict,     # {counter_name: item_name}
            'player_holdings': dict,   # {player_name: item_or_none}
            'player_positions': dict,  # {player_name: (x, y)}
            'phase': str,              # 'fetching' | 'cooking' | 'plating' | 'delivery'
        }
    """
    state = {
        'pot_state': 'empty',
        'pot_onions': 0,
        'pot_cooking': False,
        'pot_ready': False,
        'counter_items': {},
        'player_holdings': {},
        'player_positions': {},
        'phase': 'unknown',
    }

    if not state_text:
        return state

    # ── 解析 Pot 状态 ──
    # "Pot at (2, 0): EMPTY (needs 3 onions)"
    # "Pot at (2, 0): 1/3 onions (needs 2 more)"
    # "Pot at (2, 0): 2/3 onions (needs 1 more)"
    # "Pot at (2, 0): cooking (N steps remaining)"
    # "Pot at (2, 0): soup READY!"
    pot_match = re.search(r'Pot at \([^)]+\):\s*(.+?)\n', state_text)
    if pot_match:
        pot_str = pot_match.group(1).strip()
        if 'EMPTY' in pot_str:
            state['pot_state'] = 'empty'
            state['pot_onions'] = 0
        elif 'READY' in pot_str:
            state['pot_state'] = 'ready'
            state['pot_onions'] = 3
            state['pot_ready'] = True
        elif 'cooking' in pot_str.lower():
            state['pot_state'] = 'cooking'
            state['pot_onions'] = 3
            state['pot_cooking'] = True
            # 提取剩余步数
            remain_match = re.search(r'(\d+)\s*steps? remaining', pot_str)
            if remain_match:
                state['pot_state'] = f'cooking_{remain_match.group(1)}'
        else:
            # "1/3 onions" 或 "2/3 onions"
            onion_match = re.search(r'(\d+)/3', pot_str)
            if onion_match:
                n = int(onion_match.group(1))
                state['pot_onions'] = n
                state['pot_state'] = f'{n}/3'

    # ── 解析 Counter 物品 ──
    # "Kitchen Counter 1: has an onion"
    # "Kitchen Counter 2: has an onion"
    # "All Kitchen Counters: empty"
    counter_pattern = re.compile(r'((?:Kitchen|Shared) Counter \d+):\s*has\s+(.+?)\n')
    for m in counter_pattern.finditer(state_text):
        counter_name = m.group(1)
        item = m.group(2).strip()
        state['counter_items'][counter_name] = item

    # ── 解析玩家状态 ──
    # "**Player 1**:\n- Position: (1, 1)\n...\n- Holding: an onion"
    player_blocks = re.findall(
        r'\*\*(Player \d+)\*\*:\s*\n((?:- .+\n)+)',
        state_text
    )
    for player_name, block in player_blocks:
        # 位置
        pos_match = re.search(r'Position:\s*\((\d+),\s*(\d+)\)', block)
        if pos_match:
            state['player_positions'][player_name] = (
                int(pos_match.group(1)), int(pos_match.group(2))
            )
        # 持有物品
        hold_match = re.search(r'Holding:\s*(.+)', block)
        if hold_match:
            holding = hold_match.group(1).strip()
            if holding == 'nothing':
                state['player_holdings'][player_name] = None
            else:
                state['player_holdings'][player_name] = holding

    # ── 解析阶段 ──
    if 'Phase 1: FETCHING' in state_text:
        state['phase'] = 'fetching'
    elif 'Phase 2: COOKING' in state_text:
        state['phase'] = 'cooking'
    elif 'Phase 3: PLATING' in state_text:
        state['phase'] = 'plating'
    elif 'Phase 4: DELIVERY' in state_text:
        state['phase'] = 'delivery'

    return state


def _detect_key_env_events(prev_state: dict, curr_state: dict) -> list:
    """检测两步之间的关键环境事件。

    返回事件列表，每个事件是一个 (event_type, detail) 元组。
    事件类型：
        'pot_onion_added'    - 锅中洋葱数量增加
        'pot_cooking_started' - 锅开始烹饪（3个洋葱放满）
        'pot_ready'          - 汤做好了
        'pot_emptied'        - 锅被清空（汤被取走后重新开始）
        'counter_item_appeared' - Counter 上出现了新物品
        'counter_item_removed'  - Counter 上物品被取走
        'player_pickup'      - 某个玩家拿起了物品（从空手变为持有）
        'player_putdown'     - 某个玩家放下了物品（从持有变为空手）
        'player_item_changed' - 某个玩家持有物品类型变了（如洋葱→盘子）
        'phase_changed'      - 游戏阶段发生变化
    """
    events = []

    # ── Pot 状态变化 ──
    if prev_state['pot_onions'] < curr_state['pot_onions']:
        events.append(('pot_onion_added',
                       f"{prev_state['pot_onions']}→{curr_state['pot_onions']}"))

    if not prev_state['pot_cooking'] and curr_state['pot_cooking']:
        events.append(('pot_cooking_started', None))

    if not prev_state['pot_ready'] and curr_state['pot_ready']:
        events.append(('pot_ready', None))

    # 锅被清空：从有洋葱/烹饪/ready 变回 empty
    if prev_state['pot_onions'] > 0 and curr_state['pot_onions'] == 0:
        events.append(('pot_emptied',
                       f"{prev_state['pot_state']}→empty"))

    # ── Counter 物品变化 ──
    prev_counters = prev_state['counter_items']
    curr_counters = curr_state['counter_items']
    all_counter_names = set(prev_counters.keys()) | set(curr_counters.keys())
    for cname in all_counter_names:
        prev_item = prev_counters.get(cname)
        curr_item = curr_counters.get(cname)
        if prev_item is None and curr_item is not None:
            events.append(('counter_item_appeared', f"{cname}: {curr_item}"))
        elif prev_item is not None and curr_item is None:
            events.append(('counter_item_removed', f"{cname}: {prev_item}"))

    # ── 玩家持有物品变化 ──
    all_players = set(prev_state['player_holdings'].keys()) | \
                  set(curr_state['player_holdings'].keys())
    for pname in all_players:
        prev_hold = prev_state['player_holdings'].get(pname)
        curr_hold = curr_state['player_holdings'].get(pname)
        if prev_hold != curr_hold:
            if prev_hold is None and curr_hold is not None:
                events.append(('player_pickup', f"{pname}: {curr_hold}"))
            elif prev_hold is not None and curr_hold is None:
                events.append(('player_putdown', f"{pname}: was {prev_hold}"))
            else:
                events.append(('player_item_changed',
                               f"{pname}: {prev_hold}→{curr_hold}"))

    # ── 阶段变化 ──
    if (prev_state['phase'] != 'unknown' and curr_state['phase'] != 'unknown'
            and prev_state['phase'] != curr_state['phase']):
        events.append(('phase_changed',
                       f"{prev_state['phase']}→{curr_state['phase']}"))

    return events


def _is_event_relevant_to_agent(events: list, agent_name: str,
                                 old_chain: list) -> bool:
    """判断环境事件是否与该 agent 的当前任务链相关。

    核心逻辑：
    - 如果发生了 phase_changed，对所有 agent 都相关
    - 如果发生了 pot 相关事件，检查 agent 的任务链是否涉及 Pot
    - 如果发生了 counter 相关事件，检查 agent 的任务链是否涉及 Counter
    - 如果**另一个** agent 的持有物品变化了，这可能影响协作
    - 如果是自己的 pickup/putdown，这是正常的任务执行，不算外部环境变化
    """
    if not events:
        return False

    # 将任务链文本合并为一个字符串，方便关键词匹配
    chain_text = ' '.join(old_chain).lower() if old_chain else ''

    for event_type, detail in events:
        # 阶段变化 → 对所有 agent 都相关
        if event_type == 'phase_changed':
            return True

        # Pot 相关事件
        if event_type in ('pot_onion_added', 'pot_cooking_started',
                          'pot_ready', 'pot_emptied'):
            # 如果 agent 的任务涉及 pot、cooking、soup、plate、deliver
            pot_keywords = ['pot', 'cooking', 'cook', 'soup', 'plate',
                           'deliver', 'load', 'wait for cooking']
            if any(kw in chain_text for kw in pot_keywords):
                return True
            # pot_ready 和 pot_cooking_started 对所有人都重要
            # 因为它意味着需要重新分配任务
            if event_type in ('pot_ready', 'pot_cooking_started'):
                return True

        # Counter 物品变化
        if event_type in ('counter_item_appeared', 'counter_item_removed'):
            if 'counter' in chain_text or 'pick up' in chain_text:
                return True

        # 另一个 agent 的持有物品变化（协作信号）
        if event_type in ('player_pickup', 'player_putdown',
                          'player_item_changed'):
            if detail and agent_name not in detail:
                # 另一个 agent 的变化
                # 如果另一个 agent 拿起了洋葱/盘子，可能影响当前 agent 的任务
                return True

    return False


def _compute_v3_label(agent_name: str, old_chain: list, new_chain: list,
                      prev_env_state: dict, curr_env_state: dict,
                      D_norm: float) -> tuple:
    """计算 v3 标签。

    返回: (Y, label_reason)
        Y: 0.0 或 1.0
        label_reason: 字符串，解释标签原因（用于调试）
    """
    # 1. chain 没变 → Y=0
    if old_chain == new_chain:
        return 0.0, 'no_change'

    # 2. 纯 pop（正常任务完成）→ Y=0
    if _is_agent_pure_pop(old_chain, new_chain):
        return 0.0, 'pure_pop'

    # 3. chain 变了，但 D=0（环境完全没变）→ Y=0（LLM 自发 replan）
    if D_norm < 1e-4:
        return 0.0, 'llm_spontaneous_zero_D'

    # 4. 检测关键环境事件
    events = _detect_key_env_events(prev_env_state, curr_env_state)

    if not events:
        # 没有检测到关键环境事件，但 D 不为零
        # 这意味着只有位置变化（agent 在走路），没有实质性的环境状态变化
        # → Y=0（LLM 自发 replan，只是恰好 agent 在移动）
        return 0.0, 'llm_spontaneous_no_key_event'

    # 5. 有关键环境事件，检查是否与该 agent 的任务相关
    if _is_event_relevant_to_agent(events, agent_name, old_chain):
        return 1.0, f'env_driven:{[e[0] for e in events]}'
    else:
        # 环境变了，但与该 agent 的任务无关
        return 0.0, f'env_change_irrelevant:{[e[0] for e in events]}'


def process_step_per_agent(rec: dict, L_max: int, N_max: int, M: int,
                          label_mode: str = "v3",
                          prev_state_text: str = None,
                          dynamic_events_for_step: list = None):
    """
    Split a single step record into PER-AGENT samples.

    KEY CHANGE (v2): E matrix is REBUILT from task text in old_chains.
    KEY CHANGE (v3): Label Y is based on ENVIRONMENT STATE CHANGES,
    not just LLM chain changes.
    KEY CHANGE (v4): Label Y is based on dynamic_events.yaml random events.

    Each agent gets its own (E, S, D, Y) sample where:
      - E is rebuilt from THAT agent's old_chain tasks
      - S, D are shared (same environment state for all agents)
      - Y is based on environment-driven replan need (v3/v4) or chain change (v2)

    Args:
        rec: Step record from JSONL.
        L_max, N_max, M: Padding dimensions.
        label_mode: 'v2' (chain-change), 'v3' (state_text env-driven),
                    'v4' (dynamic_events.yaml driven), or 'v5' (dynamic-events + critical item impact).
        prev_state_text: state_text from the PREVIOUS step (for v3 label).
        dynamic_events_for_step: 该 step 的随机事件列表 (for v4 label).

    Returns:
        List of dicts with keys:
            E_padded, S_padded, D_padded, Y, w, n, is_pop, D_norm,
            episode, step, agent, old_chain, new_chain, label_reason
        Empty list if the step should be skipped entirely.
    """
    E_raw_full = rec.get("E", [])
    n = len(E_raw_full[0]) if E_raw_full else 6  # entity count from raw data

    old_chains = rec.get("old_chains", {})
    new_chains = rec.get("new_chains", {})

    # --- S, D are shared across agents ---
    S_raw = rec["S_prev"]
    D_raw = rec["D"]
    D_norm = _compute_D_norm(D_raw)

    S_tensor = torch.tensor(S_raw, dtype=torch.float32)
    D_tensor = torch.tensor(D_raw, dtype=torch.float32)
    S_padded = pad_2d(S_tensor, N_max, M)
    D_padded = pad_2d(D_tensor, N_max, M)

    ep_id = rec.get("episode_id", -1)
    step = rec.get("step", -1)

    # --- v3: 解析环境状态 ---
    curr_env_state = None
    prev_env_state = None
    if label_mode == "v3":
        curr_state_text = rec.get("state_text", "")
        curr_env_state = _parse_env_state_from_text(curr_state_text)
        if prev_state_text:
            prev_env_state = _parse_env_state_from_text(prev_state_text)

    # --- Build per-agent E from task text (REBUILT, not from JSONL E rows) ---
    results = []

    for agent_name in sorted(old_chains.keys()):
        old_chain = old_chains.get(agent_name, [])
        new_chain = new_chains.get(agent_name, [])

        if len(old_chain) == 0:
            continue

        # Rebuild E rows from task text (with agent info: 方案A+B)
        E_agent_rebuilt = [_rebuild_E_row(task, n, agent_name=agent_name)
                          for task in old_chain]

        w = len(E_agent_rebuilt)
        if w == 0:
            continue

        # Clamp to L_max (keep first half + last half)
        if w > L_max:
            half = L_max // 2
            E_agent_rebuilt = E_agent_rebuilt[:half] + E_agent_rebuilt[-(L_max - half):]
            w = L_max

        E_tensor = torch.tensor(E_agent_rebuilt, dtype=torch.float32)
        E_padded = pad_2d(E_tensor, L_max, N_max)

        # --- Per-agent label ---
        is_pop = False
        label_reason = ''

        if label_mode == "v5" and dynamic_events_for_step is not None:
            # v5: 基于 dynamic_events + 物品实际影响判断的标签
            Y, label_reason = _compute_v5_label(
                agent_name, old_chain, new_chain,
                dynamic_events_for_step, D_norm,
                S_raw, D_raw
            )
            if label_reason == 'pure_pop':
                is_pop = True
        elif label_mode == "v4" and dynamic_events_for_step is not None:
            # v4: 基于 dynamic_events.yaml 随机事件的标签
            Y, label_reason = _compute_v4_label(
                agent_name, old_chain, new_chain,
                dynamic_events_for_step, D_norm
            )
            if label_reason == 'pure_pop':
                is_pop = True
        elif label_mode == "v3" and prev_env_state is not None and curr_env_state is not None:
            # v3: 基于环境状态变化的标签
            Y, label_reason = _compute_v3_label(
                agent_name, old_chain, new_chain,
                prev_env_state, curr_env_state, D_norm
            )
            if label_reason == 'pure_pop':
                is_pop = True
        else:
            # v2 fallback: 基于 chain 变化的标签
            if old_chain != new_chain:
                if _is_agent_pure_pop(old_chain, new_chain):
                    Y = 0.0
                    is_pop = True
                    label_reason = 'pure_pop'
                else:
                    Y = 1.0
                    label_reason = 'chain_changed_v2'
            else:
                Y = 0.0
                label_reason = 'no_change'

        results.append({
            'E_padded': E_padded,
            'S_padded': S_padded,
            'D_padded': D_padded,
            'Y': Y,
            'w': w,
            'n': n,
            'is_pop': is_pop,
            'D_norm': D_norm,
            'episode': ep_id,
            'step': step,
            'agent': agent_name,
            'old_chain': old_chain,
            'new_chain': new_chain,
            'label_reason': label_reason,
        })

    return results


def main():
    args = parse_args()

    # Route to HoK processing if --env hok or --label_mode v1_hok
    if args.env == "hok" or args.label_mode == "v1_hok":
        main_hok(args)
        return

    exp_dir = Path(args.experiment_dir).resolve()

    if not exp_dir.is_dir():
        print(f"ERROR: {exp_dir} is not a directory")
        sys.exit(1)

    L_max = args.L_max
    N_max = args.N_max
    M = args.M

    do_clean = not args.no_clean

    label_mode = args.label_mode

    print("=" * 65)
    print(f"  EIA Training Data Constructor v3 (Per-Agent + Env-Driven Labels)")
    print("=" * 65)
    print(f"  Source:    {exp_dir}")
    print(f"  L_max:    {L_max}")
    print(f"  N_max:    {N_max}")
    print(f"  M:        {M}")
    print(f"  Mode:     PER-AGENT (each agent = 1 sample per step)")
    label_desc = {'v2': 'chain-change', 'v3': 'env-driven (state_text)', 'v4': 'dynamic-events (yaml)', 'v5': 'dynamic-events + critical item impact'}
    print(f"  Labels:   {label_mode} ({label_desc.get(label_mode, 'unknown')})")
    print(f"  Clean:    {'ON' if do_clean else 'OFF'}")
    if do_clean:
        print(f"    filter_zero_D_y1:  D_norm < {args.filter_zero_D_y1}")
        print(f"    remove_conflicts:  {args.remove_conflicts}")
        print(f"    remove_coarse_conflicts: {args.remove_coarse_conflicts} (D precision={args.coarse_D_precision})")
    print(f"  Other:    skip_no_change={args.skip_no_change}, balance={args.balance}")
    print("=" * 65)

    # --- Discover run folders ---
    run_dirs = sorted(
        [d for d in exp_dir.iterdir() if d.is_dir() and d.name.isdigit()],
        key=lambda d: int(d.name),
    )
    if not run_dirs:
        print(f"ERROR: No numbered run folders found in {exp_dir}")
        sys.exit(1)

    print(f"\n  Found {len(run_dirs)} run folders: "
          f"{[d.name for d in run_dirs[:5]]}{'...' if len(run_dirs) > 5 else ''}")

    # --- Load all steps into sample dicts ---
    all_samples = []
    skipped_no_change = 0
    pure_pop_count = 0
    chain_length_counter = Counter()

    for run_dir in run_dirs:
        jsonl_path = run_dir / "eia_raw_data.jsonl"
        if not jsonl_path.exists():
            print(f"  [WARN] {jsonl_path} not found, skipping")
            continue

        steps = load_steps_from_jsonl(str(jsonl_path))
        ep_count_before = len(all_samples)

        # v3: 需要追踪上一步的 state_text
        prev_state_text_for_ep = None

        # v4/v5: 加载 dynamic_events.yaml
        step_to_dynamic_events = {}
        if label_mode in ("v4", "v5"):
            step_to_dynamic_events = load_dynamic_events(run_dir)
            if step_to_dynamic_events:
                total_events = sum(len(v) for v in step_to_dynamic_events.values())
                print(f"    Loaded {total_events} dynamic events from "
                      f"{len(step_to_dynamic_events)} steps")
            else:
                print(f"    [WARN] No dynamic_events.yaml found in {run_dir.name}, "
                      f"falling back to v2 labels")

        for rec in steps:
            # Optional: skip steps with zero delta
            if args.skip_no_change:
                D_raw = rec.get("D", [])
                if all(all(abs(v) < 1e-6 for v in row) for row in D_raw):
                    skipped_no_change += 1
                    # 即使跳过，也要更新 prev_state_text
                    prev_state_text_for_ep = rec.get("state_text", "")
                    continue

            # v4: 获取该 step 的随机事件
            step_num = rec.get("step", -1)
            dynamic_events_for_step = step_to_dynamic_events.get(step_num, [])

            # Per-agent split
            agent_samples = process_step_per_agent(
                rec, L_max, N_max, M,
                label_mode=label_mode,
                prev_state_text=prev_state_text_for_ep,
                dynamic_events_for_step=dynamic_events_for_step,
            )
            for s in agent_samples:
                all_samples.append(s)
                chain_length_counter[s['w']] += 1
                if s['is_pop']:
                    pure_pop_count += 1

            # 更新 prev_state_text
            prev_state_text_for_ep = rec.get("state_text", "")

        ep_new = len(all_samples) - ep_count_before
        ep_pos = sum(1 for s in all_samples[ep_count_before:] if s['Y'] == 1.0)
        ep_neg = sum(1 for s in all_samples[ep_count_before:] if s['Y'] == 0.0)
        print(f"  Episode {run_dir.name}: {ep_new} samples (pos={ep_pos}, neg={ep_neg})")

    if not all_samples:
        print("ERROR: No valid step records found!")
        sys.exit(1)

    total_raw = len(all_samples)
    n_pos_raw = sum(1 for s in all_samples if s['Y'] == 1.0)
    n_neg_raw = sum(1 for s in all_samples if s['Y'] == 0.0)

    print(f"\n  Raw samples:     {total_raw}")
    print(f"  Positive (Y=1):  {n_pos_raw} ({n_pos_raw / total_raw:.1%})")
    print(f"  Negative (Y=0):  {n_neg_raw} ({n_neg_raw / total_raw:.1%})")
    if pure_pop_count > 0:
        print(f"  Pure-pop relabeled (chains_changed→Y=0): {pure_pop_count}")

    # v3: 打印标签原因分布
    if label_mode in ("v3", "v4"):
        reason_counter = Counter(s.get('label_reason', 'unknown') for s in all_samples)
        print(f"\n  Label reason distribution ({label_mode}):")
        for reason, cnt in reason_counter.most_common():
            y_val = 1 if reason.startswith(('env_driven', 'dynamic_event:', 'v5_pot_item_moved', 'v5_held_item_teleported')) else 0
            print(f"    {reason:<45s}  count={cnt:>5d}  Y={y_val}")

    # Chain length distribution
    print(f"\n  Chain length distribution:")
    for cl in sorted(chain_length_counter.keys()):
        cnt = chain_length_counter[cl]
        truncated = " (truncated→{})".format(L_max) if cl > L_max else ""
        print(f"    w={cl}: {cnt} samples{truncated}")

    # ═══════════════════════════════════════════════════════════════
    # DATA CLEANING STEP 1: Filter Y=1 with D≈0
    # ═══════════════════════════════════════════════════════════════
    filtered_y1_zero_D = 0
    if do_clean and args.filter_zero_D_y1 > 0:
        threshold = args.filter_zero_D_y1
        before = len(all_samples)
        all_samples = [
            s for s in all_samples
            if not (s['Y'] == 1.0 and s['D_norm'] < threshold)
        ]
        filtered_y1_zero_D = before - len(all_samples)
        print(f"\n  🧹 Clean 1 — Filter Y=1 with D_norm < {threshold}:")
        print(f"     Removed: {filtered_y1_zero_D} samples")
        print(f"     Remaining: {len(all_samples)}")

    # ═══════════════════════════════════════════════════════════════
    # DATA CLEANING STEP 2: Remove conflicting labels
    # ═══════════════════════════════════════════════════════════════
    removed_conflicts = 0
    if do_clean and args.remove_conflicts:
        # Hash (E, S, D) → collect Y values
        input_to_samples = defaultdict(list)
        for i, s in enumerate(all_samples):
            key_bytes = (s['E_padded'].numpy().tobytes()
                         + s['S_padded'].numpy().tobytes()
                         + s['D_padded'].numpy().tobytes())
            key = md5(key_bytes).hexdigest()
            input_to_samples[key].append(i)

        # Find keys with conflicting Y
        conflict_keys = set()
        for key, indices in input_to_samples.items():
            ys = set(all_samples[idx]['Y'] for idx in indices)
            if len(ys) > 1:
                conflict_keys.add(key)

        # Remove all samples from conflicting groups
        conflict_indices = set()
        for key in conflict_keys:
            conflict_indices.update(input_to_samples[key])

        before = len(all_samples)
        all_samples = [s for i, s in enumerate(all_samples) if i not in conflict_indices]
        removed_conflicts = before - len(all_samples)

        n_unique = len(input_to_samples) - len(conflict_keys)
        print(f"\n  🧹 Clean 2 — Remove label conflicts:")
        print(f"     Unique (E,S,D) fingerprints: {len(input_to_samples)}")
        print(f"     Conflicting fingerprints: {len(conflict_keys)}")
        print(f"     Removed: {removed_conflicts} samples ({len(conflict_indices)} conflict + duplicates)")
        print(f"     Remaining: {len(all_samples)}")

    # ═══════════════════════════════════════════════════════════════
    # DATA CLEANING STEP 3: Remove coarse-grain conflicting labels
    # ═══════════════════════════════════════════════════════════════
    # 粗粒度冲突：E 完全相同 + D 量化后相同，但 Y 不同。
    # 这些样本的 S 不同，但模型看到几乎相同的 (E, D) 却得到矛盾标签，
    # 会严重干扰训练收敛。直接删除所有冲突组中的样本。
    removed_coarse_conflicts = 0
    if do_clean and args.remove_coarse_conflicts:
        coarse_to_samples = defaultdict(list)
        d_precision = args.coarse_D_precision
        for i, s in enumerate(all_samples):
            E_bytes = s['E_padded'].numpy().tobytes()
            D_quantized = np.round(s['D_padded'].numpy(), d_precision)
            key = md5(E_bytes + D_quantized.tobytes()).hexdigest()
            coarse_to_samples[key].append(i)

        # 找出 Y 标签冲突的粗粒度组
        coarse_conflict_keys = set()
        for key, indices in coarse_to_samples.items():
            ys = set(all_samples[idx]['Y'] for idx in indices)
            if len(ys) > 1:
                coarse_conflict_keys.add(key)

        # 删除所有冲突组中的样本
        coarse_conflict_indices = set()
        for key in coarse_conflict_keys:
            coarse_conflict_indices.update(coarse_to_samples[key])

        before = len(all_samples)
        all_samples = [s for i, s in enumerate(all_samples) if i not in coarse_conflict_indices]
        removed_coarse_conflicts = before - len(all_samples)

        print(f"\n  🧹 Clean 3 — Remove coarse-grain conflicts (E + D_quantized@{d_precision}dp):")
        print(f"     Unique (E, D_q) fingerprints: {len(coarse_to_samples)}")
        print(f"     Conflicting groups: {len(coarse_conflict_keys)}")
        print(f"     Removed: {removed_coarse_conflicts} samples")
        print(f"     Remaining: {len(all_samples)}")

    # --- Build tensors from cleaned samples ---
    all_E = torch.stack([s['E_padded'] for s in all_samples])
    all_S = torch.stack([s['S_padded'] for s in all_samples])
    all_D = torch.stack([s['D_padded'] for s in all_samples])
    all_Y = torch.tensor([s['Y'] for s in all_samples], dtype=torch.float32)
    chain_lengths = torch.tensor([s['w'] for s in all_samples], dtype=torch.long)
    num_entities_real = torch.tensor([s['n'] for s in all_samples], dtype=torch.long)

    E, S, D, Y = all_E, all_S, all_D, all_Y

    total = len(Y)
    n_pos = int((Y == 1).sum().item())
    n_neg = int((Y == 0).sum().item())

    print(f"\n  Final samples:   {total}")
    print(f"  Positive (Y=1):  {n_pos} ({n_pos / total:.1%})")
    print(f"  Negative (Y=0):  {n_neg} ({n_neg / total:.1%})")
    print(f"  Total removed:   {total_raw - total} "
          f"(zero_D_y1={filtered_y1_zero_D}, conflicts={removed_conflicts}, "
          f"coarse_conflicts={removed_coarse_conflicts}, "
          f"no_change={skipped_no_change})")

    # --- Optional: balance positive/negative ---
    if args.balance and n_pos > 0 and n_neg > 0:
        minority = min(n_pos, n_neg)
        pos_idx = (Y == 1).nonzero(as_tuple=True)[0]
        neg_idx = (Y == 0).nonzero(as_tuple=True)[0]

        torch.manual_seed(42)
        if n_pos > n_neg:
            pos_idx = pos_idx[torch.randperm(len(pos_idx))[:minority]]
        else:
            neg_idx = neg_idx[torch.randperm(len(neg_idx))[:minority]]

        keep_idx = torch.cat([pos_idx, neg_idx])
        keep_idx = keep_idx[torch.argsort(keep_idx)]

        E = E[keep_idx]
        S = S[keep_idx]
        D = D[keep_idx]
        Y = Y[keep_idx]
        chain_lengths = chain_lengths[keep_idx]
        num_entities_real = num_entities_real[keep_idx]

        n_pos_new = int((Y == 1).sum().item())
        n_neg_new = int((Y == 0).sum().item())
        print(f"\n  After balancing: {len(Y)} samples "
              f"(pos={n_pos_new}, neg={n_neg_new})")

    # --- Save .pt ---
    output_path = exp_dir / args.output
    data_dict = {
        "E": E,
        "S": S,
        "D": D,
        "Y": Y,
        "chain_length": L_max,
        "num_entities": N_max,
        "chain_lengths": chain_lengths,
        "num_entities_real": num_entities_real,
        "metadata": {
            "source_dir": str(exp_dir),
            "num_episodes": len(run_dirs),
            "L_max": L_max,
            "N_max": N_max,
            "M": M,
            "total_samples": len(Y),
            "positive_samples": int((Y == 1).sum().item()),
            "negative_samples": int((Y == 0).sum().item()),
            "raw_samples": total_raw,
            "filtered_y1_zero_D": filtered_y1_zero_D,
            "removed_conflicts": removed_conflicts,
            "removed_coarse_conflicts": removed_coarse_conflicts,
            "pure_pop_relabeled": pure_pop_count,
            "balanced": args.balance,
            "skip_no_change": args.skip_no_change,
            "cleaning_enabled": do_clean,
            "E_rebuilt_from_tasks": True,
            "label_mode": label_mode,
        },
    }
    torch.save(data_dict, str(output_path))
    print(f"\n  ✅ Saved: {output_path}")
    print(f"     E: {E.shape}, S: {S.shape}, D: {D.shape}, Y: {Y.shape}")

    # --- Save human-readable summary ---
    summary_path = exp_dir / args.output.replace(".pt", "_summary.txt")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(f"EIA Training Data Summary (v3 — label_mode={label_mode})\n")
        f.write("=" * 55 + "\n")
        f.write(f"Source:              {exp_dir}\n")
        f.write(f"Output:              {output_path}\n")
        f.write(f"L_max:               {L_max}\n")
        f.write(f"N_max:               {N_max}\n")
        f.write(f"M:                   {M}\n")
        f.write(f"Raw samples:         {total_raw}\n")
        f.write(f"Final samples:       {len(Y)}\n")
        f.write(f"Positive (Y=1):      {int((Y == 1).sum().item())}\n")
        f.write(f"Negative (Y=0):      {int((Y == 0).sum().item())}\n")
        f.write(f"Filtered Y=1 D≈0:   {filtered_y1_zero_D}\n")
        f.write(f"Removed conflicts:   {removed_conflicts}\n")
        f.write(f"Removed coarse:      {removed_coarse_conflicts}\n")
        f.write(f"Pure-pop relabeled:  {pure_pop_count}\n")
        f.write(f"Balanced:            {args.balance}\n")
        f.write(f"Skip no-change:      {args.skip_no_change}\n")
        f.write(f"E rebuilt from tasks: True\n")
        f.write(f"\nChain length distribution:\n")
        for cl in sorted(chain_length_counter.keys()):
            f.write(f"  w={cl}: {chain_length_counter[cl]}\n")
        f.write(f"\nTensor shapes:\n")
        f.write(f"  E: {list(E.shape)}\n")
        f.write(f"  S: {list(S.shape)}\n")
        f.write(f"  D: {list(D.shape)}\n")
        f.write(f"  Y: {list(Y.shape)}\n")
    print(f"  📝 Summary: {summary_path}")

    # --- Print train.py command ---
    print(f"\n  To train:")
    print(f"    cd /path/to/workspace/SyncPlan/eia")
    print(f"    python train.py --data {output_path} --L_max {L_max} --N_max {N_max} --M {M} --save {exp_dir / 'eia_model.pt'}")
    print()


if __name__ == "__main__":
    main()
