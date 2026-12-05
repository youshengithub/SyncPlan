#!/usr/bin/env python3
"""
将 overcooked distill 产出的 jsonl 转换为 LLaMA-Factory alpaca 格式数据集。
- 合并 simple + symmetric_room 两个布局的数据
- instruction 只保留开头简短介绍（模仿 hok 数据集风格）
- 输出 overcooked.json + dataset_info.json 到目标目录
"""
import json
import os
import argparse

# 精简后的 instruction（只保留开头两段，去掉完整指令集说明和示例）
SHORT_INSTRUCTION = (
    "Overcooked (胡闹厨房)\n\n"
    "You are a planner for the cooperative cooking game **Overcooked**. "
    "Two players (player1, player2) share one kitchen and must work together "
    "to cook **one** onion soup and deliver it. "
    "The episode ends the moment the first soup is served.\n\n"
    "Your job is to output **two action chains** (one per player) using only "
    "the 5 atomic instructions defined below. The chains will be executed in "
    "lockstep by a real environment, so every instruction must be syntactically "
    "and semantically correct."
)

DATASET_INFO = {
    "overcooked_sft": {
        "file_name": "overcooked.json",
        "formatting": "alpaca",
        "columns": {
            "prompt": "input",
            "response": "output",
            "system": "instruction"
        }
    }
}


def load_jsonl(path):
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def convert(records):
    out = []
    for r in records:
        out.append({
            "instruction": SHORT_INSTRUCTION,
            "input": r["input"],
            "output": r["output"],
        })
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True,
                        help="sft3k 运行目录，如 .../sft3k_20260603_094541")
    parser.add_argument("--output-dir", required=True,
                        help="输出目录，如 /path/to/workspace/datasets/overcooked")
    args = parser.parse_args()

    layouts = ["simple", "symmetric_room"]
    all_records = []
    for layout in layouts:
        path = os.path.join(args.run_dir, layout, f"{layout}.jsonl")
        if not os.path.exists(path):
            print(f"[WARN] 找不到文件: {path}，跳过")
            continue
        records = load_jsonl(path)
        print(f"[INFO] {layout}: {len(records)} 条")
        all_records.extend(records)

    print(f"[INFO] 合并后总计: {len(all_records)} 条")

    converted = convert(all_records)

    os.makedirs(args.output_dir, exist_ok=True)

    out_json = os.path.join(args.output_dir, "overcooked.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(converted, f, ensure_ascii=False, indent=2)
    print(f"[INFO] 已写入: {out_json}")

    info_path = os.path.join(args.output_dir, "dataset_info.json")
    with open(info_path, "w", encoding="utf-8") as f:
        json.dump(DATASET_INFO, f, ensure_ascii=False, indent=2)
    print(f"[INFO] 已写入: {info_path}")

    # 验证
    loaded = json.load(open(out_json))
    print(f"[验证] 总条数: {len(loaded)}")
    print(f"[验证] 字段: {list(loaded[0].keys())}")
    print(f"[验证] instruction 前100字: {loaded[0]['instruction'][:100]}")
    print(f"[验证] input 前100字: {loaded[0]['input'][:100]}")
    print(f"[验证] output 前100字: {loaded[0]['output'][:100]}")


if __name__ == "__main__":
    main()
