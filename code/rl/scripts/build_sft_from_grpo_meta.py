from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

_logger = logging.getLogger(__name__)


PromptKey = str
BestRow = Tuple[float, int, Dict[str, Any]]


def iter_grpo_files(root: Path, run_prefixes: Iterable[str]) -> Iterable[Path]:
    """遍历指定 run 前缀下带 meta 的 grpo_data.jsonl 文件。"""
    prefixes = tuple(run_prefixes)
    seen: set[Path] = set()
    for run_dir in sorted(root.iterdir()):
        if not run_dir.is_dir():
            continue
        if prefixes and not run_dir.name.startswith(prefixes):
            continue

        iter_dirs = [p for p in sorted(run_dir.iterdir()) if p.is_dir() and p.name.startswith("iter_")]
        candidate_paths = [iter_dir / "iter_0000" / "grpo_data.jsonl" for iter_dir in iter_dirs]
        if not candidate_paths:
            candidate_paths = sorted(run_dir.rglob("grpo_data.jsonl"))

        for path in candidate_paths:
            meta_path = path.with_name(path.name + ".meta.jsonl")
            if not path.is_file() or not meta_path.is_file():
                continue
            resolved = path.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            yield path


def load_json_line(line: str, path: Path, line_no: int) -> Optional[Dict[str, Any]]:
    line = line.strip()
    if not line:
        return None
    try:
        obj = json.loads(line)
    except json.JSONDecodeError as exc:
        _logger.warning("跳过非法 JSON: %s:%d %s", path, line_no, exc)
        return None
    if not isinstance(obj, dict):
        _logger.warning("跳过非 dict JSON: %s:%d", path, line_no)
        return None
    return obj


def is_success(meta: Dict[str, Any]) -> bool:
    components = meta.get("components") or {}
    if isinstance(components, dict):
        try:
            if float(components.get("success", 0.0) or 0.0) >= 1.0:
                return True
        except (TypeError, ValueError):
            pass
    return str(meta.get("end_reason", "")) == "success"


def split_prompt(prompt_raw: str) -> Tuple[str, str]:
    """将 GRPO prompt 的 messages JSON 字符串拆成 alpaca 的 instruction/input。"""
    try:
        messages = json.loads(prompt_raw)
    except json.JSONDecodeError:
        return "", prompt_raw

    if not isinstance(messages, list):
        return "", prompt_raw

    system_parts: List[str] = []
    user_parts: List[str] = []
    other_parts: List[str] = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role", ""))
        content = str(msg.get("content", "") or "")
        if role == "system":
            system_parts.append(content)
        elif role == "user":
            user_parts.append(content)
        elif content:
            other_parts.append(content)

    instruction = "\n\n".join(part for part in system_parts if part)
    input_text = "\n\n".join(part for part in user_parts + other_parts if part)
    if not instruction and not input_text:
        input_text = prompt_raw
    return instruction, input_text


def build_dataset(
    input_root: Path,
    run_prefixes: Iterable[str],
    progress_every: int = 25,
    max_samples: int = 10000,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    best_by_prompt: Dict[PromptKey, BestRow] = {}
    stats = {
        "files": 0,
        "rows": 0,
        "success_rows": 0,
        "bad_rows": 0,
        "early_stopped": False,
    }

    for data_path in iter_grpo_files(input_root, run_prefixes):
        meta_path = data_path.with_name(data_path.name + ".meta.jsonl")
        stats["files"] += 1
        if progress_every > 0 and (stats["files"] == 1 or stats["files"] % progress_every == 0):
            print(
                f"[progress] files={stats['files']} rows={stats['rows']} "
                f"success_rows={stats['success_rows']} unique_prompts={len(best_by_prompt)} "
                f"current={data_path}",
                flush=True,
            )
        with open(data_path, "r", encoding="utf-8") as fd, open(meta_path, "r", encoding="utf-8") as fm:
            for line_no, (data_line, meta_line) in enumerate(zip(fd, fm), start=1):
                stats["rows"] += 1
                data = load_json_line(data_line, data_path, line_no)
                meta = load_json_line(meta_line, meta_path, line_no)
                if data is None or meta is None:
                    stats["bad_rows"] += 1
                    continue
                if not is_success(meta):
                    continue

                prompt_raw = str(data.get("prompt", "") or "")
                response = str(data.get("response", "") or "")
                if not prompt_raw or not response:
                    stats["bad_rows"] += 1
                    continue

                try:
                    reward = float(data.get("reward", 0.0) or 0.0)
                except (TypeError, ValueError):
                    reward = 0.0

                stats["success_rows"] += 1
                old = best_by_prompt.get(prompt_raw)
                if old is None or reward > old[0]:
                    best_by_prompt[prompt_raw] = (reward, stats["success_rows"], data)
                    if max_samples > 0 and len(best_by_prompt) >= max_samples:
                        stats["early_stopped"] = True
                        break

            if stats["early_stopped"]:
                break

    rows: List[Dict[str, Any]] = []
    for prompt_raw, (reward, _rank, data) in sorted(best_by_prompt.items(), key=lambda item: item[1][1]):
        instruction, input_text = split_prompt(prompt_raw)
        rows.append({
            "instruction": instruction,
            "input": input_text,
            "output": str(data.get("response", "") or ""),
        })

    stats["unique_prompts"] = len(rows)
    return rows, stats


def write_dataset(rows: List[Dict[str, Any]], output_dir: Path, dataset_name: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    data_file = output_dir / f"{dataset_name}.json"
    info_file = output_dir / "dataset_info.json"

    with open(data_file, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)

    info = {
        dataset_name: {
            "file_name": data_file.name,
            "formatting": "alpaca",
            "columns": {
                "prompt": "input",
                "response": "output",
                "system": "instruction",
            },
        }
    }
    with open(info_file, "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)
        f.write("\n")


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="从 grpo_data.jsonl + grpo_data.jsonl.meta.jsonl 合成成功样本 SFT 数据集。"
    )
    parser.add_argument(
        "--input-root",
        default=Path("/path/to/workspace/rl_runs"),
        type=Path,
        help="RL runs 根目录。",
    )
    parser.add_argument(
        "--output-dir",
        default=Path("/path/to/workspace/datasets/overcooked_rl"),
        type=Path,
        help="输出数据集目录。",
    )
    parser.add_argument("--dataset-name", default="overcooked_rl")
    parser.add_argument(
        "--run-prefix",
        action="append",
        default=None,
        help="只收集指定 run 目录前缀，可重复传入。默认只收集最近一天 multi_rl_260626_。",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=25,
        help="每处理多少个 grpo 文件打印一次进度；设为 0 可关闭。",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=10000,
        help="最多保留多少条唯一 prompt 的成功样本；设为 0 表示不限制。",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    args = build_argparser().parse_args(argv)
    run_prefixes = args.run_prefix or ["multi_rl_260626_"]
    rows, stats = build_dataset(args.input_root, run_prefixes, args.progress_every, args.max_samples)
    write_dataset(rows, args.output_dir, args.dataset_name)
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    print(f"wrote {len(rows)} rows -> {args.output_dir / (args.dataset_name + '.json')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())