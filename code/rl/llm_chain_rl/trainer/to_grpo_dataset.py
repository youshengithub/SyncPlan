"""``reward_records.jsonl`` -> 自研 GRPO 训练数据集 converter.

Output schema: prompt / response / reward / group_id.
Supports jsonl output (default).

GRPO group rule: ``f"{event_type}_{frame_bucket}"`` (跨局合并).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

_logger = logging.getLogger(__name__)

_FRAME_BUCKET_SIZE = 1000


def compute_group_id(record: Dict[str, Any]) -> str:
    """基于 event_type + frame_bucket 构建 group_id（跨局合并）。

    分组策略：同一事件类型（event_type）、同一帧区间（frame_bucket）的
    多次 rollout 归为一组（不区分 match_id），确保即使 episodes 较少时
    也能产生有效的 GRPO 分组。

    字段来源优先级：
    - event_type: meta.event_type > event_id > "unknown"
    - frame_no: frame_no > meta.frame_no > 0
    """
    meta = record.get("meta") or {}
    if not isinstance(meta, dict):
        meta = {}

    # 1. 提取 event_type
    event_type = str(meta.get("event_type", "") or "")
    if not event_type:
        event_type = str(record.get("event_id", "") or "unknown")

    # 2. 提取 frame_no 并计算 bucket
    try:
        frame_no = int(record.get("frame_no", 0) or 0)
    except (TypeError, ValueError):
        try:
            frame_no = int(meta.get("frame_no", 0) or 0)
        except (TypeError, ValueError):
            frame_no = 0
    bucket = frame_no // _FRAME_BUCKET_SIZE

    return f"{event_type}_{bucket}"


def iter_records(jsonl_path: Path) -> Iterator[Dict[str, Any]]:
    with open(jsonl_path, "r", encoding="utf-8") as fp:
        for line_no, line in enumerate(fp, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                _logger.warning(
                    "[to_grpo_dataset] skip invalid JSON line=%d: %s",
                    line_no, exc,
                )


def transform_record(record: Dict[str, Any]) -> Dict[str, Any]:
    """将单条 reward_record 转为自研 GRPO 训练格式。"""
    return {
        "prompt": str(record.get("prompt", "") or ""),
        "response": str(record.get("response", "") or ""),
        "reward": float(record.get("total", 0.0) or 0.0),
        "group_id": compute_group_id(record),
    }


def convert(jsonl_path: Path, out_path: Path) -> int:
    """转换 reward_records.jsonl 为 grpo_data.jsonl。

    Returns:
        写入的行数。
    """
    rows = [transform_record(r) for r in iter_records(jsonl_path)]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fp:
        for r in rows:
            fp.write(json.dumps(r, ensure_ascii=False) + "\n")
    _logger.info(
        "[to_grpo_dataset] convert done: %d rows -> %s",
        len(rows), out_path,
    )
    return len(rows)


def _build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Convert reward_records.jsonl to GRPO training dataset."
    )
    p.add_argument("--input", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    return p


def main(argv: Optional[List[str]] = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(levelname)s %(name)s: %(message)s",
    )
    args = _build_argparser().parse_args(argv)
    n = convert(args.input, args.output)
    print(f"wrote {n} rows -> {args.output}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
