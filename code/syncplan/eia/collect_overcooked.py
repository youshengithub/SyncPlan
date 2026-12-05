#!/usr/bin/env python3
"""
EIA Data Collection — Overcooked
==================================
Collects EIA training data by invoking Adaptive-ToM ``main.py`` per episode.
Supports parallel execution via ``--workers N``.

Usage:
    cd /path/to/workspace/SyncPlan/eia

    # 4 parallel workers, 100 episodes
    python collect_overcooked.py --num_episodes 100 --workers 4

    # Sequential with custom experiment name
    python collect_overcooked.py --num_episodes 10 --exp_name eia_v4
"""

import os
import subprocess
import time

from collect_base import EIACollectorBase

# ── Paths ──
ADAPTIVE_TOM_ROOT = "/path/to/workspace/Adaptive-ToM/overcooked"
PYTHON = "/path/to/workspace/anaconda3/envs/adaptive-tom/bin/python"
MAIN_PY = os.path.join(ADAPTIVE_TOM_ROOT, "main.py")


class OvercookedCollector(EIACollectorBase):
    ENV_NAME = "Overcooked"

    # ── Environment-specific CLI args ──

    def add_env_args(self, parser):
        # Game
        parser.add_argument("--horizon", type=int, default=80,
                            help="Max steps per episode (default: 80)")
        parser.add_argument("--cook_time", type=int, default=20,
                            help="Cook time for soup")
        parser.add_argument("--use_counter", action="store_true", default=True,
                            help="Use counters in prompts")

        # Termination
        parser.add_argument("--use_score_of_fixed_horizon", action="store_true",
                            default=False,
                            help="Run full horizon instead of stopping on first score")

        # Dynamic events
        parser.add_argument("--dynamic_events", action="store_true", default=True,
                            help="Enable dynamic events (default: True)")
        parser.add_argument("--no_dynamic_events", action="store_true", default=False,
                            help="Disable dynamic events")
        parser.add_argument("--event_probability", type=float, default=0.5,
                            help="Per-step event probability (default: 0.5)")
        parser.add_argument("--event_cooldown", type=int, default=0)

        # Entity limits
        parser.add_argument("--fixed_entities", action="store_true", default=True,
                            help="Enable fixed entity count limits (default: True)")
        parser.add_argument("--no_fixed_entities", action="store_true", default=False,
                            help="Disable fixed entity count limits")
        parser.add_argument("--max_onions", type=int, default=3)
        parser.add_argument("--max_dishes", type=int, default=1)

    def post_parse_args(self, args):
        if args.no_dynamic_events:
            args.dynamic_events = False
        if args.no_fixed_entities:
            args.fixed_entities = False

    # ── Env-specific config printing ──

    def _print_env_config(self, args):
        print(f"  Horizon:     {args.horizon}")
        print(f"  Stop mode:   {'fixed horizon' if args.use_score_of_fixed_horizon else 'stop on first score'}")
        print(f"  Events:      {'ON' if args.dynamic_events else 'OFF'}"
              f"  (prob={args.event_probability}, cooldown={args.event_cooldown})")
        if args.fixed_entities:
            print(f"  Entities:    fixed (onions={args.max_onions}, dishes={args.max_dishes})")

    # ── Core: result dir & run episode ──

    def get_result_dir(self, args):
        return os.path.join(
            ADAPTIVE_TOM_ROOT, "results", args.exp_name,
            f"syncplan_director_vs_syncplan_director_{args.model_name}",
        )

    def run_episode(self, args_dict, pid):
        """Run a single Overcooked episode via subprocess."""
        # Reconstruct namespace from dict (for ProcessPoolExecutor pickling)
        class Args:
            pass
        args = Args()
        for k, v in args_dict.items():
            setattr(args, k, v)

        run_dir = os.path.join(self.get_result_dir(args), str(pid))

        cmd = self._build_cmd(args, pid)

        t0 = time.time()
        try:
            proc = subprocess.run(
                cmd,
                cwd=ADAPTIVE_TOM_ROOT,
                timeout=args.timeout,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
            )
            elapsed = time.time() - t0

            os.makedirs(run_dir, exist_ok=True)
            with open(os.path.join(run_dir, "subprocess_output.log"), "wb") as f:
                f.write(proc.stdout or b"")

            return {
                "pid": pid,
                "returncode": proc.returncode,
                "score": self.read_score(run_dir),
                "done": self.read_game_end(run_dir),
                "eia_steps": self.count_eia_steps(run_dir),
                "elapsed_seconds": round(elapsed, 1),
            }

        except subprocess.TimeoutExpired:
            return {
                "pid": pid, "returncode": -1,
                "score": 0, "done": False, "eia_steps": 0,
                "elapsed_seconds": round(time.time() - t0, 1),
                "error": "timeout",
            }
        except Exception as e:
            return {
                "pid": pid, "returncode": -1,
                "score": 0, "done": False, "eia_steps": 0,
                "elapsed_seconds": round(time.time() - t0, 1),
                "error": str(e),
            }

    def _build_cmd(self, args, pid):
        """Build the command list for one main.py invocation."""
        cmd = [
            PYTHON, MAIN_PY,
            "--pid", str(pid),
            "--exp_name", args.exp_name,
            "--model_name", args.model_name,
            "--horizon", str(args.horizon),
            "--cook_time", str(args.cook_time),
            "--event_cooldown", str(args.event_cooldown),
            "--event_probability", str(args.event_probability),
            "--eia_data_collection",
        ]

        if args.use_counter:
            cmd.append("--use_counter")
        if args.use_score_of_fixed_horizon:
            cmd.append("--use_score_of_fixed_horizon")
        if args.dynamic_events:
            cmd.append("--dynamic_events")
        if args.fixed_entities:
            cmd += ["--fixed_entities",
                    "--max_onions", str(args.max_onions),
                    "--max_dishes", str(args.max_dishes)]
        return cmd


if __name__ == "__main__":
    OvercookedCollector().main()
