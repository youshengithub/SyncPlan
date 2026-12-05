"""模块 B: GRPO 训练 CLI 入口。

用法（单机）:
    python -m llm_chain_rl.train_grpo \
        --data grpo_data.jsonl \
        --output /path/to/workspace/runs/adapters/iter_1

    # 指定 GPU:
    CUDA_VISIBLE_DEVICES=4,5,6,7 python -m llm_chain_rl.train_grpo ...

用法（多机 DeepSpeed ZeRO-2）:
    accelerate launch \
        --num_machines 4 --num_processes 32 \
        --main_process_ip 29.77.192.17 --main_process_port 29500 \
        --machine_rank 0 --mixed_precision bf16 \
        --use_deepspeed --deepspeed_config_file configs/ds_zero2.json \
        -m llm_chain_rl.train_grpo \
        --data grpo_data.jsonl --output /mnt/.../adapters/iter_1
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from typing import List, Optional

from .trainer.grpo import GRPOConfig, train as _train_custom

logging.basicConfig(
    level=logging.INFO,
    format="[train_grpo] %(asctime)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="GRPO 训练: grpo_data.jsonl → LoRA adapter")
    parser.add_argument("--data", required=True, help="grpo_data.jsonl 路径")
    parser.add_argument("--output", required=True, help="adapter 输出目录（共享盘）")
    parser.add_argument(
        "--model",
        default="/path/to/workspace/runs/sftv3_merged_qwen25_7b",
        help="base model 路径",
    )
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=4, help="per-GPU batch size")
    parser.add_argument("--max-len", type=int, default=4096)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument(
        "--lora-target",
        default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
    )
    parser.add_argument("--kl-beta", type=float, default=0.0)
    parser.add_argument("--clip-eps", type=float, default=0.2)
    parser.add_argument("--entropy-coef", type=float, default=0.001, help="entropy bonus 系数，防止 entropy collapse")
    parser.add_argument("--min-group-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--init-adapter",
        default=None,
        help="上一轮 adapter 路径，指定后在其基础上继续训练（为空则从零训新 LoRA）",
    )
    parser.add_argument(
        "--gpus",
        default=None,
        help="单机训练时使用的 GPU（设置 CUDA_VISIBLE_DEVICES）。"
             "多机模式下由 accelerate 管理，此参数被忽略。",
    )
    parser.add_argument(
        "--full-tune",
        action="store_true",
        default=False,
        help="全参数微调模式：跳过 LoRA，直接训练并保存完整模型（适合已有全量模型的迭代训练）",
    )
    parser.add_argument(
        "--use-trl",
        action="store_true",
        default=True,
        help="使用 TRL GRPOTrainer 替代自定义训练器（需要 pip install trl>=0.12.0）",
    )
    args = parser.parse_args(argv)

    # 设置 GPU（仅单机模式生效；多机模式由 accelerate 管理）
    # 检测是否由 accelerate launch 启动（会设置 LOCAL_RANK 环境变量）
    is_distributed = "LOCAL_RANK" in os.environ or "ACCELERATE_USE_DEEPSPEED" in os.environ
    if not is_distributed and args.gpus:
        if "CUDA_VISIBLE_DEVICES" not in os.environ:
            os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus

    cfg = GRPOConfig(
        model_path=args.model,
        data_path=args.data,
        output_dir=args.output,
        init_adapter_path=args.init_adapter or "",
        lr=args.lr,
        epochs=args.epochs,
        batch_size=args.batch_size,
        max_len=args.max_len,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_target=args.lora_target,
        kl_beta=args.kl_beta,
        clip_eps=args.clip_eps,
        entropy_coef=args.entropy_coef,
        min_group_size=args.min_group_size,
        grad_accum_steps=args.grad_accum,
        max_grad_norm=args.max_grad_norm,
        seed=args.seed,
        full_tune=args.full_tune,
    )

    if args.use_trl:
        from .trainer.grpo_trl import train as _train_trl
        return _train_trl(cfg)
    else:
        return _train_custom(cfg)


if __name__ == "__main__":
    sys.exit(main())
