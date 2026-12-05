"""llm_chain_rl: Fixed-match GRPO training pipeline (skeleton).

This package contains:
- config/   : global settings & shared-disk path conventions
- reward/   : RewardCalculator interface contract & stub
- trajectory/ : TrajectoryLoader skeleton (consumer side)
- launcher/ : RolloutLauncher abstract interfaces
- inference/: vLLM endpoint publisher / hot-swap clients
- trainer/  : veRL GRPO thin wrapper & dataset converter
- orchestrator/: state-machine main loop
- utils/    : shared-disk paths, hostname guard
"""

__version__ = "0.1.0"
