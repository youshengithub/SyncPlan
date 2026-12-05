#!/usr/bin/env python3
"""Temporary trainer for SyncPlan Pipeline pkl outputs.

Reads ``syncplan_output/*.pkl`` directly and trains ``eia.model.EIAMultiAgent``.
This script is intentionally self-contained and does not require converting to
``construct_data.py``'s older .pt format first.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, Subset, WeightedRandomSampler

# Make ``from eia.model`` work when the script is launched directly.
SYNCPLAN_ROOT = Path(__file__).resolve().parents[2]
if str(SYNCPLAN_ROOT) not in sys.path:
    sys.path.insert(0, str(SYNCPLAN_ROOT))

from eia.model import EIAMultiAgent  # noqa: E402


class SyncPlanPklFrameDataset(Dataset):
    """Flatten event-level pkl files into frame-level samples."""

    def __init__(self, pkl_dir: str, *, max_samples: int = 0) -> None:
        self.pkl_dir = Path(pkl_dir)
        if not self.pkl_dir.is_dir():
            raise NotADirectoryError(str(self.pkl_dir))
        self.samples: List[Dict[str, Any]] = []
        self._load(max_samples=max_samples)

    def _load(self, *, max_samples: int = 0) -> None:
        pkl_files = sorted(self.pkl_dir.glob("*.pkl"))
        for pkl_path in pkl_files:
            with open(pkl_path, "rb") as f:
                payload = pickle.load(f)
            agent_mask = np.asarray(payload["agent_mask"], dtype=np.float32)
            chain_lengths = np.asarray(payload["chain_lengths"], dtype=np.int64)
            meta = dict(payload.get("meta", {}) or {})
            for frame in payload.get("frames", []) or []:
                label = int(frame["label"])
                if label not in (0, 1, 2):
                    continue
                self.samples.append({
                    "E": np.asarray(frame["E"], dtype=np.float32),
                    "S": np.asarray(frame["S"], dtype=np.float32),
                    "D": np.asarray(frame["D"], dtype=np.float32),
                    "agent_mask": agent_mask,
                    "chain_lengths": chain_lengths,
                    "Y": label,
                    "meta": {
                        "pkl": pkl_path.name,
                        "frame_id": int(frame.get("frame_id", 0)),
                        "timeslice_idx": int(frame.get("timeslice_idx", 0)),
                        "top_label": int(payload.get("label", 0)),
                        "end_reason": meta.get("end_reason", ""),
                        "best_c": meta.get("best_c"),
                    },
                })
                if max_samples and len(self.samples) >= max_samples:
                    return
        if not self.samples:
            raise RuntimeError(f"no frame samples loaded from {self.pkl_dir}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        s = self.samples[idx]
        return (
            torch.from_numpy(s["E"]),
            torch.from_numpy(s["S"]),
            torch.from_numpy(s["D"]),
            torch.from_numpy(s["agent_mask"]),
            torch.from_numpy(s["chain_lengths"]),
            torch.tensor(s["Y"], dtype=torch.long),
        )

    @property
    def labels(self) -> List[int]:
        return [int(s["Y"]) for s in self.samples]


class Metrics:
    @staticmethod
    def from_logits(logits: torch.Tensor, labels: torch.Tensor, num_classes: int) -> Dict[str, Any]:
        preds = logits.argmax(dim=1)
        correct = int((preds == labels).sum().item())
        total = int(labels.numel())
        confusion = torch.zeros(num_classes, num_classes, dtype=torch.long)
        for y, p in zip(labels.cpu().tolist(), preds.cpu().tolist()):
            confusion[int(y), int(p)] += 1

        per_class: Dict[str, Dict[str, Any]] = {}
        precisions: List[float] = []
        recalls: List[float] = []
        f1s: List[float] = []
        supports: List[int] = []
        for c in range(num_classes):
            support = int(confusion[c, :].sum().item())  # row sum (true=c)
            tp = int(confusion[c, c].item())
            pred_pos = int(confusion[:, c].sum().item())  # col sum (pred=c)
            recall = (tp / support) if support else 0.0       # = per-class accuracy
            precision = (tp / pred_pos) if pred_pos else 0.0
            f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
            per_class[str(c)] = {
                "support": support,
                "pred_count": pred_pos,
                "tp": tp,
                "accuracy": recall if support else None,
                "precision": precision if pred_pos else None,
                "recall": recall if support else None,
                "f1": f1 if (precision + recall) else None,
            }
            precisions.append(precision)
            recalls.append(recall)
            f1s.append(f1)
            supports.append(support)

        # Macro: simple mean across classes (ignores support).
        macro = {
            "precision": float(np.mean(precisions)) if precisions else 0.0,
            "recall": float(np.mean(recalls)) if recalls else 0.0,
            "f1": float(np.mean(f1s)) if f1s else 0.0,
        }
        # Weighted: weighted by support (i.e., the natural distribution).
        total_sup = sum(supports)
        if total_sup:
            weighted = {
                "precision": float(sum(p * s for p, s in zip(precisions, supports)) / total_sup),
                "recall": float(sum(r * s for r, s in zip(recalls, supports)) / total_sup),
                "f1": float(sum(f * s for f, s in zip(f1s, supports)) / total_sup),
            }
        else:
            weighted = {"precision": 0.0, "recall": 0.0, "f1": 0.0}

        return {
            "accuracy": correct / total if total else 0.0,
            "correct": correct,
            "total": total,
            "confusion": confusion.tolist(),
            "per_class": per_class,
            "macro": macro,
            "weighted": weighted,
        }


def format_confusion(confusion: List[List[int]], num_classes: int = 3) -> str:
    """Pretty-print a confusion matrix (rows=true, cols=pred)."""
    header = "             " + "".join(f"pred={c:<8d}" for c in range(num_classes))
    lines = [header]
    for r in range(num_classes):
        row = f"  true={r:<2d}     " + "".join(f"{int(confusion[r][c]):<13d}" for c in range(num_classes))
        lines.append(row)
    return "\n".join(lines)


def format_per_class(metrics: Dict[str, Any], num_classes: int = 3) -> str:
    """Pretty-print per-class precision/recall/f1 + macro/weighted."""
    lines = [
        f"  {'class':<10s}{'support':>9s}{'acc':>9s}"
        f"{'precision':>12s}{'recall':>10s}{'f1':>9s}"
    ]
    pc = metrics["per_class"]
    for c in range(num_classes):
        e = pc[str(c)]
        sup = e.get("support") or 0
        acc = e.get("accuracy")
        prec = e.get("precision")
        rec = e.get("recall")
        f1 = e.get("f1")
        lines.append(
            f"  label={c:<4d}{sup:>9d}"
            f"{(f'{acc:.4f}' if acc is not None else '   nan'):>9s}"
            f"{(f'{prec:.4f}' if prec is not None else '   nan'):>12s}"
            f"{(f'{rec:.4f}' if rec is not None else '   nan'):>10s}"
            f"{(f'{f1:.4f}' if f1 is not None else '   nan'):>9s}"
        )
    macro = metrics.get("macro", {})
    weighted = metrics.get("weighted", {})
    lines.append(
        f"  {'macro':<10s}{'':>9s}{'':>9s}"
        f"{macro.get('precision', 0.0):>12.4f}"
        f"{macro.get('recall', 0.0):>10.4f}"
        f"{macro.get('f1', 0.0):>9.4f}"
    )
    lines.append(
        f"  {'weighted':<10s}{'':>9s}{'':>9s}"
        f"{weighted.get('precision', 0.0):>12.4f}"
        f"{weighted.get('recall', 0.0):>10.4f}"
        f"{weighted.get('f1', 0.0):>9.4f}"
    )
    return "\n".join(lines)


def format_epoch_per_class(metrics: Dict[str, Any], num_classes: int = 3) -> str:
    """Compact one-liner for per-epoch logging: '[0]=acc(sup) [1]=... macro_f1=...'"""
    pc = metrics["per_class"]
    chunks = []
    for c in range(num_classes):
        e = pc[str(c)]
        sup = e.get("support") or 0
        acc = e.get("accuracy")
        chunks.append(f"[{c}]={(acc if acc is not None else 0.0):.3f}({sup})")
    macro_f1 = metrics.get("macro", {}).get("f1", 0.0)
    return " ".join(chunks) + f" macro_f1={macro_f1:.3f}"


# ═══════════════════════════════════════════════════════════════
#  Data quality assessment (run before training)
# ═══════════════════════════════════════════════════════════════

def _stats_of_tensor(arr: np.ndarray) -> Dict[str, Any]:
    """Compute basic stats over a numpy array (any shape)."""
    flat = arr.reshape(-1).astype(np.float64)
    n = int(flat.size)
    nan_cnt = int(np.isnan(flat).sum())
    inf_cnt = int(np.isinf(flat).sum())
    finite = flat[np.isfinite(flat)]
    if finite.size == 0:
        return {
            "shape": list(arr.shape),
            "n": n, "nan": nan_cnt, "inf": inf_cnt,
            "mean": None, "std": None, "min": None, "max": None,
            "abs_mean": None, "frac_zero": None,
        }
    return {
        "shape": list(arr.shape),
        "n": n,
        "nan": nan_cnt,
        "inf": inf_cnt,
        "mean": float(finite.mean()),
        "std": float(finite.std()),
        "min": float(finite.min()),
        "max": float(finite.max()),
        "abs_mean": float(np.abs(finite).mean()),
        "frac_zero": float((finite == 0).sum()) / max(1, finite.size),
    }


def assess_data_quality(
    base_dataset: "SyncPlanPklFrameDataset",
    train_idx: Sequence[int],
    train_labels: Sequence[int],
    *,
    num_classes: int = 3,
    sample_per_class: int = 500,
    seed: int = 42,
) -> Dict[str, Any]:
    """Inspect tensor stats per class on the training set.

    Returns a dict with global stats and per-class centroids/separability.
    Also detects NaN/Inf, all-zero samples, and rough class-centroid distances.
    """
    rng = random.Random(seed)
    by_label: Dict[int, List[int]] = defaultdict(list)
    for idx, y in zip(train_idx, train_labels):
        by_label[int(y)].append(int(idx))

    chosen: Dict[int, List[int]] = {}
    for c in range(num_classes):
        pool = list(by_label.get(c, []))
        rng.shuffle(pool)
        chosen[c] = pool[: max(1, sample_per_class)] if pool else []

    # Collect raw tensors per class.
    samples_by_class: Dict[int, Dict[str, List[np.ndarray]]] = {
        c: {"E": [], "S": [], "D": []} for c in range(num_classes)
    }
    issues: Dict[str, int] = {"nan_samples": 0, "inf_samples": 0, "all_zero_samples": 0}
    for c, idxs in chosen.items():
        for i in idxs:
            sample = base_dataset.samples[i]
            for k in ("E", "S", "D"):
                arr = sample[k]
                samples_by_class[c][k].append(arr)
                if np.isnan(arr).any():
                    issues["nan_samples"] += 1
                if np.isinf(arr).any():
                    issues["inf_samples"] += 1
                if not np.any(arr):
                    issues["all_zero_samples"] += 1

    # Global per-tensor stats and per-class centroids.
    global_stats: Dict[str, Dict[str, Any]] = {}
    per_class_centroids: Dict[str, Dict[int, np.ndarray]] = {"E": {}, "S": {}, "D": {}}
    per_class_stats: Dict[str, Dict[int, Dict[str, Any]]] = {"E": {}, "S": {}, "D": {}}
    for k in ("E", "S", "D"):
        all_arrs: List[np.ndarray] = []
        for c in range(num_classes):
            arrs = samples_by_class[c][k]
            if not arrs:
                continue
            stacked = np.stack(arrs, axis=0)  # (N, ...)
            per_class_stats[k][c] = _stats_of_tensor(stacked)
            per_class_centroids[k][c] = stacked.mean(axis=0)
            all_arrs.extend(arrs)
        if all_arrs:
            global_stacked = np.stack(all_arrs, axis=0)
            global_stats[k] = _stats_of_tensor(global_stacked)
        else:
            global_stats[k] = {}

    # Pairwise centroid L2 distances per tensor; normalize by global std.
    separability: Dict[str, Dict[str, float]] = {}
    for k in ("E", "S", "D"):
        gstd = (global_stats.get(k, {}).get("std") or 0.0) + 1e-9
        pair_dists: Dict[str, float] = {}
        for c1 in range(num_classes):
            if c1 not in per_class_centroids[k]:
                continue
            for c2 in range(c1 + 1, num_classes):
                if c2 not in per_class_centroids[k]:
                    continue
                diff = per_class_centroids[k][c1] - per_class_centroids[k][c2]
                # Use per-feature L2 norm divided by global std → "effect size"-like score.
                d = float(np.sqrt((diff ** 2).mean()) / gstd)
                pair_dists[f"{c1}-{c2}"] = d
        separability[k] = pair_dists

    # Sample counts taken
    counts_taken = {str(c): len(chosen[c]) for c in range(num_classes)}

    return {
        "sample_per_class_target": sample_per_class,
        "sample_counts_taken": counts_taken,
        "issues": issues,
        "global_stats": global_stats,
        "per_class_stats": per_class_stats,
        "centroid_separability": separability,
    }


def print_data_quality_report(report: Dict[str, Any], num_classes: int = 3) -> None:
    """Pretty-print the data quality report."""
    print("-" * 72)
    print("Data quality assessment (training set)")
    print("-" * 72)
    print(f"  sample target / class: {report['sample_per_class_target']}")
    print(f"  samples taken / class: {report['sample_counts_taken']}")
    issues = report.get("issues", {})
    flag = ""
    if any(v > 0 for v in issues.values()):
        flag = "  <<< ATTENTION"
    print(f"  issues:                {issues}{flag}")

    # Global stats per tensor
    print("\n  Global per-tensor stats (over all sampled frames):")
    print(f"    {'tensor':<6s}{'shape':<22s}{'mean':>11s}{'std':>11s}"
          f"{'min':>11s}{'max':>11s}{'abs_mean':>11s}{'%zero':>8s}")
    for k in ("E", "S", "D"):
        g = report["global_stats"].get(k, {})
        if not g:
            continue
        print(
            f"    {k:<6s}{str(g.get('shape', '')):<22s}"
            f"{g.get('mean', 0.0):>11.4f}{g.get('std', 0.0):>11.4f}"
            f"{g.get('min', 0.0):>11.4f}{g.get('max', 0.0):>11.4f}"
            f"{g.get('abs_mean', 0.0):>11.4f}"
            f"{(g.get('frac_zero') or 0.0) * 100:>7.2f}%"
        )

    # Per-class stats per tensor
    print("\n  Per-class tensor stats (mean / std / abs_mean):")
    for k in ("E", "S", "D"):
        print(f"    [{k}]")
        for c in range(num_classes):
            s = report["per_class_stats"][k].get(c)
            if not s:
                continue
            print(
                f"        class={c}  mean={s.get('mean', 0.0):>9.4f}  "
                f"std={s.get('std', 0.0):>9.4f}  abs_mean={s.get('abs_mean', 0.0):>9.4f}  "
                f"frac_zero={(s.get('frac_zero') or 0.0) * 100:>5.2f}%"
            )

    # Separability
    print("\n  Class-centroid separability (L2 of mean-diff / global_std, "
          "higher → easier to separate):")
    for k in ("E", "S", "D"):
        pairs = report["centroid_separability"].get(k, {})
        if not pairs:
            continue
        chunks = ", ".join(f"{p}={d:.4f}" for p, d in sorted(pairs.items()))
        print(f"    [{k}]  {chunks}")

    # Heuristic verdict
    verdicts: List[str] = []
    if issues.get("nan_samples", 0) > 0:
        verdicts.append("FOUND NaN in samples — fix before training!")
    if issues.get("inf_samples", 0) > 0:
        verdicts.append("FOUND Inf in samples — fix before training!")
    weak_seps: List[str] = []
    for k in ("E", "S", "D"):
        pairs = report["centroid_separability"].get(k, {})
        for p, d in pairs.items():
            if d < 0.05:
                weak_seps.append(f"[{k}] class pair {p}: separability={d:.4f} (very low)")
    if weak_seps:
        verdicts.append(
            "Low centroid separability detected — features may not carry enough signal:\n      "
            + "\n      ".join(weak_seps)
        )
    if not verdicts:
        verdicts.append("No obvious red flags. Proceed to training.")
    print("\n  Verdict:")
    for v in verdicts:
        print(f"    - {v}")
    print("-" * 72)


# ═══════════════════════════════════════════════════════════════
#  Multi-GPU helpers
# ═══════════════════════════════════════════════════════════════

def setup_device_and_parallel(
    requested: str,
) -> Tuple[torch.device, List[int]]:
    """Resolve the compute device and visible GPU list.

    ``CUDA_VISIBLE_DEVICES`` is automatically respected by torch — when set,
    ``torch.cuda.device_count()`` only reports masked-in GPUs and they are
    indexed 0..count-1 inside the process.

    Returns (device, gpu_ids).
    ``gpu_ids`` is the list of *intra-process* device indices to use with
    ``nn.DataParallel(device_ids=...)``. Empty list when running on CPU.
    """
    if requested == "cpu":
        return torch.device("cpu"), []
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda but torch.cuda.is_available() is False")
    elif requested == "auto":
        if not torch.cuda.is_available():
            return torch.device("cpu"), []

    n = torch.cuda.device_count()
    if n == 0:
        return torch.device("cpu"), []
    gpu_ids = list(range(n))
    return torch.device("cuda:0"), gpu_ids


def maybe_data_parallel(model: nn.Module, gpu_ids: Sequence[int]) -> nn.Module:
    """Wrap with DataParallel iff using >1 GPU."""
    if len(gpu_ids) > 1:
        return nn.DataParallel(model, device_ids=list(gpu_ids))
    return model


def unwrap(model: nn.Module) -> nn.Module:
    """Return the underlying module if wrapped by DataParallel."""
    return model.module if isinstance(model, nn.DataParallel) else model


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train EIAMultiAgent from SyncPlan pkl directory")
    p.add_argument("--pkl-dir", required=True, help="syncplan_output directory containing *.pkl")
    p.add_argument("--output-dir", required=True, help="directory to save checkpoint and metrics")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--val-ratio", type=float, default=0.2)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument(
        "--balance-strategy",
        choices=["none", "weighted_sampler", "oversample", "undersample"],
        default="weighted_sampler",
        help=(
            "How to balance the training set (validation set keeps original distribution). "
            "weighted_sampler: per-batch class-balanced sampling without data loss (recommended). "
            "oversample: physically duplicate minority classes to majority count. "
            "undersample: physically subsample majority classes to minority count. "
            "none: no balancing, just shuffle."
        ),
    )
    p.add_argument(
        "--class-weights",
        choices=["auto", "none", "auto_smart"],
        default="auto_smart",
        help=(
            "Class weights for CrossEntropyLoss. "
            "auto_smart: enable only when balance-strategy=none (avoid double correction). "
            "auto: always inverse-frequency. none: never."
        ),
    )
    p.add_argument("--max-samples", type=int, default=0, help="debug only; 0 means all samples")
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument(
        "--quality-sample-per-class",
        type=int,
        default=500,
        help="how many training samples to inspect per class for the data quality "
             "report (0 to skip)",
    )
    return p.parse_args()


def stratified_split(labels: Sequence[int], val_ratio: float, seed: int) -> Tuple[List[int], List[int]]:
    by_label: Dict[int, List[int]] = defaultdict(list)
    for i, y in enumerate(labels):
        by_label[int(y)].append(i)
    rng = random.Random(seed)
    train_idx: List[int] = []
    val_idx: List[int] = []
    for _, idxs in sorted(by_label.items()):
        rng.shuffle(idxs)
        n_val = int(round(len(idxs) * val_ratio))
        if len(idxs) > 1:
            n_val = min(max(1, n_val), len(idxs) - 1)
        else:
            n_val = 0
        val_idx.extend(idxs[:n_val])
        train_idx.extend(idxs[n_val:])
    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    return train_idx, val_idx


def compute_class_weights(labels: Sequence[int], num_classes: int) -> torch.Tensor:
    counts = Counter(int(x) for x in labels)
    total = sum(counts.values())
    weights = []
    for c in range(num_classes):
        cnt = max(1, counts.get(c, 0))
        weights.append(total / (num_classes * cnt))
    return torch.tensor(weights, dtype=torch.float32)


def build_balanced_train_loader(
    full_dataset: Dataset,
    train_idx: Sequence[int],
    train_labels: Sequence[int],
    *,
    strategy: str,
    batch_size: int,
    num_workers: int,
    seed: int,
) -> Tuple[DataLoader, Dict[str, Any]]:
    """Build a training DataLoader with the requested balance strategy.

    Returns (loader, info). ``info`` reports what was actually done so the
    caller can log it.
    """
    rng = random.Random(seed)
    train_idx = list(train_idx)
    train_labels = list(int(y) for y in train_labels)
    counts = Counter(train_labels)
    info: Dict[str, Any] = {
        "strategy": strategy,
        "raw_counts": dict(counts),
    }

    if strategy == "none":
        loader = DataLoader(
            Subset(full_dataset, train_idx),
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
        )
        info["effective_size"] = len(train_idx)
        return loader, info

    if strategy == "weighted_sampler":
        # per-sample weight = 1 / class_count, num_samples = len(train_idx)
        class_w = {c: 1.0 / max(1, counts.get(c, 0)) for c in counts}
        sample_weights = torch.tensor(
            [class_w[y] for y in train_labels], dtype=torch.double
        )
        gen = torch.Generator()
        gen.manual_seed(seed)
        sampler = WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(train_idx),
            replacement=True,
            generator=gen,
        )
        loader = DataLoader(
            Subset(full_dataset, train_idx),
            batch_size=batch_size,
            sampler=sampler,
            num_workers=num_workers,
        )
        info["effective_size"] = len(train_idx)
        info["expected_per_class_per_epoch"] = {
            str(c): len(train_idx) / len(counts) for c in counts
        }
        return loader, info

    if strategy == "oversample":
        max_cnt = max(counts.values())
        by_label: Dict[int, List[int]] = defaultdict(list)
        for idx, y in zip(train_idx, train_labels):
            by_label[y].append(idx)
        new_idx: List[int] = []
        for y, idxs in by_label.items():
            if not idxs:
                continue
            need = max_cnt
            # full repeats + remainder
            full_rep = need // len(idxs)
            remainder = need - full_rep * len(idxs)
            new_idx.extend(idxs * full_rep)
            shuffled = list(idxs)
            rng.shuffle(shuffled)
            new_idx.extend(shuffled[:remainder])
        rng.shuffle(new_idx)
        loader = DataLoader(
            Subset(full_dataset, new_idx),
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
        )
        info["effective_size"] = len(new_idx)
        info["per_class_after"] = {str(c): max_cnt for c in counts}
        return loader, info

    if strategy == "undersample":
        min_cnt = min(counts.values())
        by_label_full: Dict[int, List[int]] = defaultdict(list)
        for idx, y in zip(train_idx, train_labels):
            by_label_full[y].append(idx)
        new_idx = []
        for y, idxs in by_label_full.items():
            shuffled = list(idxs)
            rng.shuffle(shuffled)
            new_idx.extend(shuffled[:min_cnt])
        rng.shuffle(new_idx)
        loader = DataLoader(
            Subset(full_dataset, new_idx),
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
        )
        info["effective_size"] = len(new_idx)
        info["per_class_after"] = {str(c): min_cnt for c in counts}
        return loader, info

    raise ValueError(f"unknown balance strategy: {strategy}")


def run_epoch(model, loader, criterion, optimizer, device, *, train: bool) -> Dict[str, Any]:
    model.train(train)
    total_loss = 0.0
    total_n = 0
    logits_all = []
    labels_all = []
    for batch in loader:
        E, S, D, agent_mask, chain_lengths, Y = [x.to(device) for x in batch]
        if train:
            optimizer.zero_grad(set_to_none=True)
        logits = model(E, S, D, agent_mask, chain_lengths, num_entities=70)
        loss = criterion(logits, Y)
        if train:
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        total_loss += float(loss.item()) * int(Y.numel())
        total_n += int(Y.numel())
        logits_all.append(logits.detach().cpu())
        labels_all.append(Y.detach().cpu())
    logits_cat = torch.cat(logits_all, dim=0)
    labels_cat = torch.cat(labels_all, dim=0)
    metrics = Metrics.from_logits(logits_cat, labels_cat, num_classes=3)
    metrics["loss"] = total_loss / max(total_n, 1)
    return metrics


def main() -> int:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device, gpu_ids = setup_device_and_parallel(args.device)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset = SyncPlanPklFrameDataset(args.pkl_dir, max_samples=args.max_samples)
    labels = dataset.labels
    label_dist = Counter(labels)
    train_idx, val_idx = stratified_split(labels, args.val_ratio, args.seed)
    train_labels = [labels[i] for i in train_idx]
    val_labels = [labels[i] for i in val_idx]
    train_dist = Counter(train_labels)
    val_dist = Counter(val_labels)
    val_ds = Subset(dataset, val_idx)

    # Build training loader according to balance strategy.
    train_loader, balance_info = build_balanced_train_loader(
        dataset,
        train_idx,
        train_labels,
        strategy=args.balance_strategy,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers,
    )

    # Resolve class-weight policy.
    if args.class_weights == "auto":
        cw_enabled = True
    elif args.class_weights == "none":
        cw_enabled = False
    else:  # auto_smart: only use class weight when no sampler-side balancing.
        cw_enabled = (args.balance_strategy == "none")

    class_weights = None
    if cw_enabled:
        # Always compute weights from the *original* (pre-balance) train distribution
        # so they reflect the true imbalance.
        class_weights = compute_class_weights(train_labels, 3).to(device)

    model = EIAMultiAgent(L_max=10, N_max=70, M=16, K_max=10, num_classes=3,
                          dropout=args.dropout).to(device)
    # Wrap with DataParallel if >1 GPU is visible.
    model = maybe_data_parallel(model, gpu_ids)

    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(
        unwrap(model).parameters(), lr=args.lr, weight_decay=args.weight_decay
    )

    print("=" * 72)
    print("Temporary SyncPlan EIA training")
    print("=" * 72)
    print(f"pkl_dir:        {args.pkl_dir}")
    print(f"output_dir:     {out_dir}")
    print(f"device:         {device}")
    if gpu_ids:
        cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES", "(unset)")
        gpu_names = [torch.cuda.get_device_name(i) for i in gpu_ids]
        print(f"CUDA_VISIBLE_DEVICES: {cuda_visible}")
        print(f"gpu_count:      {len(gpu_ids)}  ids(intra-proc)={gpu_ids}")
        for i, name in zip(gpu_ids, gpu_names):
            print(f"  gpu[{i}]:      {name}")
        print(f"data_parallel:  {len(gpu_ids) > 1}")
    print(f"samples(total): {len(dataset)}")
    print(f"labels(total):  {dict(label_dist)}")
    print(f"val_size:       {len(val_ds)}  dist={dict(val_dist)}")
    print(f"train_raw:      {len(train_idx)}  dist={dict(train_dist)}")
    print(f"balance:        strategy={args.balance_strategy} "
          f"effective_size={balance_info.get('effective_size')}")
    if "per_class_after" in balance_info:
        print(f"                per_class_after={balance_info['per_class_after']}")
    if "expected_per_class_per_epoch" in balance_info:
        print(f"                expected_per_class_per_epoch="
              f"{balance_info['expected_per_class_per_epoch']}")
    print(f"class_weight:   {class_weights.detach().cpu().tolist() if class_weights is not None else 'none'}")

    # ── Data quality assessment ──
    quality_report: Dict[str, Any] = {}
    if args.quality_sample_per_class > 0:
        quality_report = assess_data_quality(
            dataset,
            train_idx,
            train_labels,
            num_classes=3,
            sample_per_class=args.quality_sample_per_class,
            seed=args.seed,
        )
        print_data_quality_report(quality_report, num_classes=3)

    best_state = None
    best_val_loss = float("inf")
    best_epoch = 0
    bad_epochs = 0
    history: List[Dict[str, Any]] = []

    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(model, train_loader, criterion, optimizer, device, train=True)
        with torch.no_grad():
            val_metrics = run_epoch(model, val_loader, criterion, optimizer, device, train=False)
        record = {"epoch": epoch, "train": train_metrics, "val": val_metrics}
        history.append(record)

        is_best = val_metrics["loss"] < best_val_loss
        marker = " ★" if is_best else ""
        print(
            f"epoch={epoch:03d} "
            f"train_loss={train_metrics['loss']:.4f} train_acc={train_metrics['accuracy']:.4f} "
            f"| val_loss={val_metrics['loss']:.4f} val_acc={val_metrics['accuracy']:.4f}"
            f"{marker}"
        )
        print(f"          train per-class: {format_epoch_per_class(train_metrics)}")
        print(f"          val   per-class: {format_epoch_per_class(val_metrics)}")

        if is_best:
            best_val_loss = float(val_metrics["loss"])
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in unwrap(model).state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print(f"early_stop epoch={epoch} best_epoch={best_epoch}")
                break

    if best_state is not None:
        unwrap(model).load_state_dict(best_state)
    model.to(device)
    with torch.no_grad():
        final_val = run_epoch(model, val_loader, criterion, optimizer, device, train=False)

    ckpt_path = out_dir / "syncplan_eia_temp_model.pt"
    torch.save({
        "model_state_dict": unwrap(model).state_dict(),
        "model_config": {"L_max": 10, "N_max": 70, "M": 16, "K_max": 10, "num_classes": 3,
                         "dropout": args.dropout},
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "final_val": final_val,
        "label_distribution": dict(label_dist),
    }, ckpt_path)

    metrics_path = out_dir / "syncplan_eia_temp_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump({
            "args": vars(args),
            "label_distribution": dict(label_dist),
            "train_distribution": dict(train_dist),
            "val_distribution": dict(val_dist),
            "balance_info": balance_info,
            "class_weights": class_weights.detach().cpu().tolist() if class_weights is not None else None,
            "train_size_raw": len(train_idx),
            "train_size_effective": balance_info.get("effective_size"),
            "val_size": len(val_ds),
            "gpu_ids": gpu_ids,
            "data_parallel": len(gpu_ids) > 1,
            "quality_report": quality_report,
            "best_epoch": best_epoch,
            "best_val_loss": best_val_loss,
            "final_val": final_val,
            "history": history,
        }, f, ensure_ascii=False, indent=2)

    print("=" * 72)
    print(f"saved_model:  {ckpt_path}")
    print(f"saved_metric: {metrics_path}")
    print(f"best_epoch:   {best_epoch}  best_val_loss={best_val_loss:.4f}")
    print("-" * 72)
    print(f"Final validation (best checkpoint, val keeps natural distribution):")
    print(f"  loss={final_val['loss']:.4f}  acc={final_val['accuracy']:.4f}  "
          f"correct={final_val['correct']}/{final_val['total']}")
    print(f"  macro    : precision={final_val['macro']['precision']:.4f} "
          f"recall={final_val['macro']['recall']:.4f} f1={final_val['macro']['f1']:.4f}")
    print(f"  weighted : precision={final_val['weighted']['precision']:.4f} "
          f"recall={final_val['weighted']['recall']:.4f} f1={final_val['weighted']['f1']:.4f}")
    print("-" * 72)
    print("Confusion matrix (rows=true, cols=pred):")
    print(format_confusion(final_val["confusion"], num_classes=3))
    print("-" * 72)
    print("Per-class metrics:")
    print(format_per_class(final_val, num_classes=3))
    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
