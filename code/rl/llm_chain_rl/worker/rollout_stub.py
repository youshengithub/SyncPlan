"""Rollout 占位脚本（用于管线连通性测试）。

真实部署时，此脚本应替换为调用 llm_planner 的 rollout 入口。
当前行为：
- 在 episode_dir 下写出 done.flag（模拟成功完成）
- 可通过环境变量 LLM_CHAIN_RL_ROLLOUT_STUB_FAIL=1 模拟失败
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description="Rollout stub for pipeline testing")
    parser.add_argument("--episode-dir", required=True)
    parser.add_argument("--run-id", default="")
    parser.add_argument("--iteration", type=int, default=0)
    parser.add_argument("--episode-id", default="")
    parser.add_argument("--sleep", type=float, default=2.0, help="模拟执行耗时（秒）")
    args = parser.parse_args(argv)

    episode_dir = Path(args.episode_dir)
    episode_dir.mkdir(parents=True, exist_ok=True)

    print(f"[rollout_stub] 开始执行 episode_id={args.episode_id} "
          f"iteration={args.iteration} gpu={os.environ.get('CUDA_VISIBLE_DEVICES', '?')}")

    # 模拟执行耗时
    time.sleep(args.sleep)

    # 检查是否模拟失败
    should_fail = os.environ.get("LLM_CHAIN_RL_ROLLOUT_STUB_FAIL", "0") == "1"

    if should_fail:
        (episode_dir / "failed.flag").write_text("1", encoding="utf-8")
        (episode_dir / "failure_reason.txt").write_text(
            "rollout_stub: 模拟失败（LLM_CHAIN_RL_ROLLOUT_STUB_FAIL=1）",
            encoding="utf-8",
        )
        print("[rollout_stub] 模拟失败完成")
        sys.exit(1)
    else:
        (episode_dir / "done.flag").write_text("1", encoding="utf-8")
        # 写出占位 _actions.json
        import json
        actions = {
            "episode_id": args.episode_id,
            "run_id": args.run_id,
            "iteration": args.iteration,
            "frame_no": 0,
            "actions": [],
            "stub": True,
        }
        (episode_dir / "_actions.json").write_text(
            json.dumps(actions, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print("[rollout_stub] 模拟成功完成")
        sys.exit(0)


if __name__ == "__main__":
    main()
