"""Tests for to_grpo_dataset converter."""

import json
from pathlib import Path

import pytest

from llm_chain_rl.trainer import to_grpo_dataset


def _write_records(tmp_path: Path, records):
    path = tmp_path / "reward_records.jsonl"
    with open(path, "w", encoding="utf-8") as fp:
        for r in records:
            fp.write(json.dumps(r, ensure_ascii=False) + "\n")
    return path


_SAMPLE = [
    {
        "episode_id": "ep_1",
        "event_id": "Gank",
        "frame_no": 250,
        "prompt": "P1",
        "response": "R1",
        "total": 0.0,
        "components": {},
        "meta": {"event_type": "Gank", "note": "stub"},
    },
    {
        "episode_id": "ep_1",
        "event_id": "Gank",
        "frame_no": 1500,
        "prompt": "P2",
        "response": "R2",
        "total": 1.5,
        "components": {"comp": 1.5},
        "meta": {"event_type": "Gank"},
    },
    {
        "episode_id": "ep_2",
        "event_id": "Push",
        "frame_no": 0,
        "prompt": "P3",
        "response": "R3",
        "total": -0.25,
        "components": {},
        "meta": {},
    },
]


def test_compute_group_id_uses_event_type_and_frame_bucket():
    gid_a = to_grpo_dataset.compute_group_id(_SAMPLE[0])
    gid_b = to_grpo_dataset.compute_group_id(_SAMPLE[1])
    gid_c = to_grpo_dataset.compute_group_id(_SAMPLE[2])
    assert gid_a == "ep_1_Gank_0"
    assert gid_b == "ep_1_Gank_1"
    # event_type missing -> falls back to event_id
    assert gid_c == "ep_2_Push_0"


def test_transform_record_schema():
    r = to_grpo_dataset.transform_record(_SAMPLE[0])
    assert set(r.keys()) == {"prompt", "response", "reward", "group_id"}
    assert r["prompt"] == "P1"
    assert r["response"] == "R1"
    assert r["reward"] == 0.0
    assert isinstance(r["group_id"], str)


def test_transform_record_prompt_is_plain_string():
    """Prompt should remain a plain string, not chat-formatted list."""
    r = to_grpo_dataset.transform_record(_SAMPLE[0])
    assert isinstance(r["prompt"], str)
    assert r["prompt"] == "P1"


def test_convert_round_trip(tmp_path):
    src = _write_records(tmp_path, _SAMPLE)
    dst = tmp_path / "grpo_data.jsonl"
    n = to_grpo_dataset.convert(src, dst)
    assert n == 3
    rows = [json.loads(line) for line in dst.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 3
    for row in rows:
        assert set(row.keys()) == {"prompt", "response", "reward", "group_id"}
    assert rows[0]["reward"] == 0.0
    assert rows[1]["reward"] == 1.5
    assert rows[2]["reward"] == -0.25


def test_convert_skips_invalid_jsonl_lines(tmp_path):
    path = tmp_path / "reward_records.jsonl"
    with open(path, "w", encoding="utf-8") as fp:
        fp.write(json.dumps(_SAMPLE[0]) + "\n")
        fp.write("not a json line\n")
        fp.write(json.dumps(_SAMPLE[1]) + "\n")
    dst = tmp_path / "grpo_data.jsonl"
    n = to_grpo_dataset.convert(path, dst)
    assert n == 2
