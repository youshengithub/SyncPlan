"""Offline GRPO 训练核心算法。

不依赖 veRL/TRL，使用 transformers + peft + accelerate + deepspeed 实现。

核心思路:
- 加载 base model + LoRA adapter（单份模型）
- ref model 通过 disable_adapter_layers 实现（无额外显存）
- 按 group_id 分组计算 GRPO advantage
- PPO-clip + KL penalty 做 policy gradient 更新
- 只保存 LoRA adapter
- 支持多机多卡 DeepSpeed ZeRO-2 训练
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, DistributedSampler

_logger = logging.getLogger(__name__)

# 匹配完整的 '<think>...</think>'块（含内部换行），以及无闭合标签的畸形残留
# （例如生成被截断在</think> 之前）。用于在数据集抽取阶段清洗 response文本，
# 而不是整条丢弃样本——因为 decision/execution 等信号仍然真实有效，只是多带了
# 一段模型残余的空thinking 前缀，直接清洗掉即可安全用于监督训练。
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)
_THINK_UNCLOSED_RE = re.compile(r"<think>.*", re.DOTALL)


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------


@dataclass
class GRPOConfig:
    model_path: str = "/path/to/workspace/runs/sftv3_merged_qwen25_7b"
    data_path: str = ""
    output_dir: str = ""
    init_adapter_path: str = ""  # 上一轮 adapter 路径，为空则从零训练新 LoRA
    lr: float = 5e-5
    epochs: int = 1
    batch_size: int = 2  # per GPU（减小以避免 OOM，配合 grad_accum 保持有效 batch size）
    max_len: int = 4096
    lora_rank: int = 32
    lora_alpha: int = 64
    lora_target: str = "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj"
    full_tune: bool = False  # True 时跳过 LoRA，直接全参数微调并保存完整模型
    kl_beta: float = 0.02
    clip_eps: float = 0.2
    entropy_coef: float = 0.001  # entropy bonus 系数，防止 entropy collapse
    min_group_size: int = 2
    warmup_ratio: float = 0.03
    grad_accum_steps: int = 4  # 配合 batch_size=2，有效 batch size = 2*2 = 4
    max_grad_norm: float = 1.0
    seed: int = 42


@dataclass
class GRPOSample:
    prompt: str = ""
    response: str = ""
    reward: float = 0.0
    advantage: float = 0.0
    group_id: str = ""
    meta: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# 数据集
# ---------------------------------------------------------------------------


class GRPODataset(Dataset):
    """GRPO 训练数据集，预计算 advantage。"""

    def __init__(self, samples: List[GRPOSample], tokenizer, max_len: int):
        # ── 清洗 response 中泄漏的 '<think>...</think>' 块 ──
        # 根因：Qwen3.5 base 残余的 thinking 倾向，SFT/GRPO 后偶发吐出一段
        # 空 '<think>\n\n</think>\n\n' 再接正常 JSON。这段前缀对 decision/
        # execution 等信号没有影响（判定逻辑不依赖它），直接从监督文本里
        # 清洗掉即可安全训练，无需整条丢弃样本（reward 本身仍然有效）。
        # 奖励侧已在 grpo_abs_rollout._compute_reward 中补上think-leak 惩罚，
        # 从下一轮采集起会给这个行为明确的负梯度；这里的清洗只是保证"当前
        # 这批已采集数据"里 supervised span 不含 '<think>'，避免污染监督文本
        # 本身，同时不阻塞训练管线。
        n_cleaned = 0
        for s in samples:
            resp = s.response or ""
            if "<think>" not in resp:
                continue
            new_resp = _THINK_BLOCK_RE.sub("", resp)
            if "<think>" in new_resp:
                # 无闭合标签的畸形残留（例如生成被截断），丢弃到 <think> 之前
                new_resp = _THINK_UNCLOSED_RE.sub("", new_resp)
            s.response = new_resp.lstrip()
            n_cleaned += 1
        if n_cleaned:
            _logger.warning(
                "[GRPODataset] 已清洗 %d/%d 条 response 中泄漏的 '<think>' 块"
                "（保留样本参与训练，仅剔除该无意义前缀；奖励函数已补上对应惩罚，"
                "下一轮采集起会产生真正的负梯度信号）",
                n_cleaned, len(samples),
            )
        self.samples = samples
        self.tokenizer = tokenizer
        self.max_len = max_len
        self._verify_prompt_template(tokenizer)

    @staticmethod
    def _verify_prompt_template(tokenizer) -> None:
        """一次性自检：prompt 渲染（add_generation_prompt=True）必须以
        '<|im_start|>assistant\\n' 结尾且不得携带 <think> 注入。

        背景：qwen3 官方模板在 generation prompt 后会追加 '<think>\\n'，
        而 vLLM 推理端使用 nothink-clean 模板不追加——若训练侧误用官方模板，
        prompt 分布即与推理失配（实测一轮训练后 100% 输出 think 前缀，
        成功率 56%→6%）。response 区间已由本类手工拼接保证干净，
        这里守住 prompt 一侧即可。
        """
        probe = [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}]
        try:
            text = tokenizer.apply_chat_template(probe, add_generation_prompt=True, tokenize=False)
        except Exception as exc:
            raise AssertionError(f"chat template 自检失败：无法渲染探测 prompt: {exc}")
        tail = text.rsplit("<|im_start|>", 1)[-1]
        assert text.endswith("<|im_start|>assistant\n"), (
            "chat template 自检失败：prompt 未以 '<|im_start|>assistant\\n' 结尾，"
            f"实际结尾={text[-40:]!r}。请确认 tokenizer 使用 nothink-clean 模板。"
        )
        assert "<think>" not in tail, (
            "chat template 自检失败：generation prompt 中检测到 '<think>' 注入，"
            "与推理端 nothink 模板不一致。请改用 qwen3_5_nothink_clean 模板。"
        )

    @staticmethod
    def _to_tensor_1d(ids):
        """新版 transformers 的 apply_chat_template 可能返回 BatchEncoding，统一转 1D tensor。"""
        if hasattr(ids, "input_ids"):
            ids = ids.input_ids
        if not isinstance(ids, torch.Tensor):
            ids = torch.tensor(ids, dtype=torch.long)
        return ids.squeeze(0)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        s = self.samples[idx]

        # ── 使用 chat template 正确格式化，与推理时 vLLM 的 token 序列保持一致 ──
        # prompt 字段是 json.dumps(messages)，解析为 messages 列表
        try:
            messages = json.loads(s.prompt)
        except (json.JSONDecodeError, TypeError):
            # prompt 必须是 JSON messages 格式，否则直接报错退出，避免静默使用错误训练格式
            messages = None

        if messages and isinstance(messages, list) and hasattr(self.tokenizer, "apply_chat_template"):
            # 用 chat template 格式化 prompt 部分（不含 assistant 回复）
            prompt_ids = self._to_tensor_1d(self.tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,  # 添加 assistant 起始标记
                tokenize=True,
                return_tensors="pt",
            ))

            # 完整序列 = prompt 渲染 + 直接 tokenize 的 response + 结束标记。
            # 不能用 apply_chat_template(messages + [assistant]) 渲染整段：
            # qwen3_5_nothink_clean.jinja 在渲染最后一条 assistant 消息时会注入
            # "<think>\n\n</think>\n\n" 空思考块，而推理侧（add_generation_prompt=True）
            # 不注入——这会让模型学到"assistant\n 后必须先输出 <think>"，导致训练/
            # 推理分布失配（实测训一轮后 100% 输出 think 前缀，成功率 56%→6%）。
            # 这里改为手工拼接，保证监督区间恰好是 response 原文，
            # 与 vLLM 推理时的生成条件逐字一致。
            response_ids = self.tokenizer(
                s.response + "<|im_end|>",
                add_special_tokens=False,
                return_tensors="pt",
            )["input_ids"][0]
            full_ids = torch.cat([prompt_ids, response_ids], dim=0)

            # 不变量断言：监督区间（response span）必须是 response 原文 + <|im_end|>，
            # 不得混入 think 等模板注入内容；prompt 前缀必须逐 token 一致。
            assert response_ids.numel() > 0, f"[GRPODataset] 样本 idx={idx} response 为空"
            assert torch.equal(full_ids[: prompt_ids.shape[0]], prompt_ids), (
                f"[GRPODataset] 样本 idx={idx} prompt 前缀被污染"
            )
            _span_text = self.tokenizer.decode(response_ids)
            assert "<think>" not in _span_text, (
                f"[GRPODataset] 样本 idx={idx} 监督区间检测到 '<think>' 注入: {_span_text[:60]!r}"
            )

            prompt_len = prompt_ids.shape[0]
            if prompt_len >= self.max_len:
                raise ValueError(
                    f"[GRPODataset] 样本 idx={idx} 的 prompt 长度 {prompt_len} >= max_len {self.max_len}，"
                    f"截断后不会留下任何 response token。请增大 max_len 或缩短 prompt。"
                    f"\n  group_id={s.group_id}"
                )

            # 截断到 max_len，但必须保留至少一个 response token
            if full_ids.shape[0] > self.max_len:
                full_ids = full_ids[:self.max_len]

            if full_ids.shape[0] <= prompt_len:
                raise ValueError(
                    f"[GRPODataset] 样本 idx={idx} 的完整序列截断后没有 response token。"
                    f"请增大 max_len 或缩短 prompt/response。"
                    f"\n  group_id={s.group_id}"
                )

            input_ids = full_ids
            attention_mask = torch.ones_like(input_ids)
        else:
            raise ValueError(
                f"[GRPODataset] 样本 idx={idx} 的 prompt 不是合法的 JSON messages 格式，"
                f"无法使用 chat template 格式化。请检查 grpo_data.jsonl 中的数据。"
                f"\n  group_id={s.group_id}"
                f"\n  prompt[:200]={s.prompt[:200]}"
            )

        # response mask: 只对 response 部分计算 loss
        response_mask = torch.zeros_like(input_ids, dtype=torch.float32)
        response_mask[prompt_len:] = 1.0

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "response_mask": response_mask,
            "advantage": torch.tensor(s.advantage, dtype=torch.float32),
            "reward": torch.tensor(s.reward, dtype=torch.float32),
            "pad_token_id": int(self.tokenizer.pad_token_id or 0),
        }


def collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
    """动态 padding collate。"""
    max_len = max(item["input_ids"].shape[0] for item in batch)
    pad_token_id = int(batch[0].get("pad_token_id", 0))

    input_ids = []
    attention_mask = []
    response_mask = []
    advantages = []
    rewards = []

    for item in batch:
        seq_len = item["input_ids"].shape[0]
        pad_len = max_len - seq_len

        # 左 padding（causal LM 通常右 padding，但 policy gradient 只看 response 部分）
        input_ids.append(F.pad(item["input_ids"], (pad_len, 0), value=pad_token_id))
        attention_mask.append(F.pad(item["attention_mask"], (pad_len, 0), value=0))
        response_mask.append(F.pad(item["response_mask"], (pad_len, 0), value=0.0))
        advantages.append(item["advantage"])
        rewards.append(item["reward"])

    return {
        "input_ids": torch.stack(input_ids),
        "attention_mask": torch.stack(attention_mask),
        "response_mask": torch.stack(response_mask),
        "advantages": torch.stack(advantages),
        "rewards": torch.stack(rewards),
    }


# ---------------------------------------------------------------------------
# 核心算法
# ---------------------------------------------------------------------------


def load_data(data_path: str, min_group_size: int) -> List[GRPOSample]:
    """加载 grpo_data.jsonl 并计算 advantage。

    分组策略：
    - group_size >= min_group_size（至少2）的组：使用组内 (reward - mean) / std 计算 advantage
    - group_size < min_group_size 的组：使用全局 reward 统计量计算 advantage（兜底）
    - 如果所有组都是 size=1（即每个 prompt 只有 1 个 response），
      则全部使用全局归一化，等价于 REINFORCE 风格的 advantage
    """
    records: List[Dict[str, Any]] = []
    with open(data_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    _logger.info("加载 %d 条记录", len(records))

    if not records:
        return []

    # min_group_size 至少为 2，否则单样本组的 std=0 导致 advantage=0
    min_group_size = max(min_group_size, 2)

    # 按 group_id 分组
    groups: Dict[str, List[int]] = {}
    for i, rec in enumerate(records):
        gid = rec.get("group_id", "default")
        groups.setdefault(gid, []).append(i)

    # 预计算全局 reward 统计量（用于小组兜底）
    all_rewards = [rec["reward"] for rec in records]
    global_mean = sum(all_rewards) / len(all_rewards)
    global_std = (sum((r - global_mean) ** 2 for r in all_rewards) / len(all_rewards)) ** 0.5
    global_std = max(global_std, 1e-8)

    # 计算 GRPO advantage
    samples: List[GRPOSample] = []
    normal_groups = 0
    fallback_groups = 0
    skipped_all_neg = 0   # 全负样本组（无正向信号）
    skipped_zero_std = 0  # std=0 组（无梯度信号）

    for gid, indices in groups.items():
        if len(indices) >= min_group_size:
            # 正常组：组内归一化
            rewards = [records[i]["reward"] for i in indices]
            mean_r = sum(rewards) / len(rewards)
            std_r = (sum((r - mean_r) ** 2 for r in rewards) / len(rewards)) ** 0.5

            # 过滤 1：std=0（组内 reward 完全相同，advantage 全为 0，无梯度信号）
            if std_r < 1e-6:
                skipped_zero_std += 1
                continue

            # 过滤 2：全负样本（所有 reward <= 0，advantage 均为负，只会强化错误行为）
            if all(r <= 0 for r in rewards):
                skipped_all_neg += 1
                continue

            normal_groups += 1
            for i in indices:
                rec = records[i]
                advantage = (rec["reward"] - mean_r) / std_r
                samples.append(GRPOSample(
                    prompt=rec.get("prompt", ""),
                    response=rec.get("response", ""),
                    reward=rec["reward"],
                    advantage=advantage,
                    group_id=gid,
                    meta=rec.get("meta", {}),
                ))
        else:
            # 小组兜底：使用全局 reward 统计量计算 advantage
            fallback_groups += 1
            for i in indices:
                rec = records[i]
                advantage = (rec["reward"] - global_mean) / global_std
                samples.append(GRPOSample(
                    prompt=rec.get("prompt", ""),
                    response=rec.get("response", ""),
                    reward=rec["reward"],
                    advantage=advantage,
                    group_id=gid,
                    meta=rec.get("meta", {}),
                ))

    _logger.info(
        "有效样本: %d (正常组: %d, 全局兜底组: %d, 总 group: %d | 跳过: 全负=%d, std=0=%d)",
        len(samples), normal_groups, fallback_groups, len(groups),
        skipped_all_neg, skipped_zero_std,
    )

    # 如果全部走兜底（所有 group size < min_group_size），给出提示
    if normal_groups == 0 and fallback_groups > 0:
        _logger.warning(
            "所有 %d 个 group 的 size < %d，全部使用全局归一化计算 advantage "
            "(REINFORCE 风格)。建议增加 rollout 时的 num_generations 以获得更好的 GRPO 效果。",
            len(groups), min_group_size,
        )

    if skipped_zero_std > 0:
        _logger.warning(
            "[过滤] std=0 的 group 共 %d 个被跳过。"
            "原因：组内所有 response 的 reward 完全相同，advantage 全为 0，"
            "policy_loss=0，只有 KL 惩罚在更新梯度，会把模型拉向 ref 而无任何正向学习信号。",
            skipped_zero_std,
        )
    if skipped_all_neg > 0:
        _logger.warning(
            "[过滤] 全负样本的 group 共 %d 个被跳过。"
            "原因：组内所有 reward <= 0，归一化后 advantage 全为负值，"
            "模型会被惩罚所有行为（包括相对较好的那个），等价于强化错误行为、抑制正确探索。",
            skipped_all_neg,
        )
    if skipped_all_neg > 0 or skipped_zero_std > 0:
        total_skipped = skipped_all_neg + skipped_zero_std
        skip_ratio = total_skipped / max(len(groups), 1) * 100
        _logger.warning(
            "[过滤汇总] 共跳过 %d / %d 个 group（%.1f%%）。"
            "若跳过比例持续 > 50%%，建议检查 reward 函数设计或增加 rollout 多样性（num_generations）。",
            total_skipped, len(groups), skip_ratio,
        )

    return samples


def compute_log_probs(
    model,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    response_mask: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """计算 response 部分每个 token 的 log probability（per-token 级别）。

    Returns:
        token_log_probs: (batch_size, seq_len-1) 每个 token 的 log prob（非 response 位置为 0）
        shift_mask: (batch_size, seq_len-1) response token 的 mask
    """
    # 混合精度由 accelerator 管理，不再手动 autocast
    # use_cache=False 是 gradient_checkpointing 的必要条件
    outputs = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    logits = outputs.logits

    # shift: logits[:-1] 预测 input_ids[1:]
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = input_ids[:, 1:].contiguous()
    shift_mask = response_mask[:, 1:].contiguous()

    # per-token log prob
    log_probs = F.log_softmax(shift_logits, dim=-1)
    token_log_probs = log_probs.gather(2, shift_labels.unsqueeze(-1)).squeeze(-1)

    # 只保留 response 部分的 log prob
    token_log_probs = token_log_probs * shift_mask

    return token_log_probs, shift_mask


def compute_logp_and_entropy(
    model,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    response_mask: torch.Tensor,
    *,
    clamp_topk: int = 20,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """计算 per-token log probs 并同时返回策略熵指标（仅用于监控，不参与梯度）。

    返回四项：
      - token_log_probs:           (B, T-1)  per-token log prob，保留梯度，非 response 位置为 0
      - shift_mask:                (B, T-1)  response token mask
      - per_sample_entropy_full:   (B,)  full-vocab token-level entropy, ``H = -Σ p log p``
      - per_sample_entropy_clamp:  (B,)  AEnt 钳制熵（top-k 重归一化后算熵）
        参考: Han Shen, "On Entropy Control in LLM-RL Algorithms", ICLR 2026.
        在 LLM-RL 中 vocab 巨大且最优解稀疏，全词表熵敏感度低；
        clamped 熵能更灵敏反映 entropy collapse。
    """
    outputs = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    logits = outputs.logits

    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = input_ids[:, 1:].contiguous()
    shift_mask = response_mask[:, 1:].contiguous()
    denom = shift_mask.sum(dim=-1).clamp(min=1).float()

    log_probs = F.log_softmax(shift_logits, dim=-1)  # [B, T-1, V]
    token_log_probs = log_probs.gather(2, shift_labels.unsqueeze(-1)).squeeze(-1)
    # 只保留 response 部分的 log prob（保留梯度）
    token_log_probs_masked = token_log_probs * shift_mask

    # entropy 计算不需要梯度，避免显存浪费
    with torch.no_grad():
        lp_d = log_probs.detach()
        probs_d = lp_d.exp()
        # full entropy
        token_entropy = -(probs_d * lp_d).sum(dim=-1)  # [B, T-1]
        per_sample_entropy_full = (token_entropy * shift_mask).sum(dim=-1) / denom

        # clamped entropy (AEnt): 取 top-k logits 重归一化再算熵
        topk_lp, _ = lp_d.topk(clamp_topk, dim=-1)            # [B, T-1, K]
        renorm_lp = topk_lp - torch.logsumexp(topk_lp, dim=-1, keepdim=True)
        renorm_p = renorm_lp.exp()
        token_clamp_ent = -(renorm_p * renorm_lp).sum(dim=-1)  # [B, T-1]
        per_sample_entropy_clamp = (token_clamp_ent * shift_mask).sum(dim=-1) / denom

    return token_log_probs_masked, shift_mask, per_sample_entropy_full, per_sample_entropy_clamp


class TrainLogger:
    """训练日志记录器：终端打印 + jsonl 文件。仅在主进程使用。"""

    def __init__(self, log_path: Path):
        self.log_path = log_path
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        # 清空旧日志
        if self.log_path.exists():
            self.log_path.unlink()

    def log_step(self, metrics: Dict[str, Any]) -> None:
        step = metrics.get("step", 0)
        total = metrics.get("total_steps", 0)
        loss = metrics.get("loss", 0.0)
        ploss = metrics.get("policy_loss", 0.0)
        kl = metrics.get("kl_loss", 0.0)
        lr = metrics.get("lr", 0.0)
        r_mean = metrics.get("reward_mean", 0.0)
        elapsed = metrics.get("elapsed_s", 0.0)

        # 终端打印
        print(
            f"[step {step}/{total}] "
            f"loss={loss:.4f} policy={ploss:.4f} kl={kl:.4f} "
            f"lr={lr:.2e} reward_avg={r_mean:.3f} | {elapsed:.1f}s/step"
        )

        # 写 jsonl
        metrics["timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(metrics, ensure_ascii=False) + "\n")


def train(cfg: GRPOConfig) -> int:
    """执行 GRPO 训练主循环（支持多机 DeepSpeed ZeRO-2）。

    Returns:
        0 表示成功，非 0 表示失败。
    """
    from accelerate import Accelerator
    from accelerate.utils import set_seed
    from peft import LoraConfig, get_peft_model, TaskType
    from transformers import AutoModelForCausalLM, AutoTokenizer

    # --- 0. 初始化 Accelerator ---
    accelerator = Accelerator(
        gradient_accumulation_steps=cfg.grad_accum_steps,
        mixed_precision="bf16",
    )
    is_main = accelerator.is_main_process

    set_seed(cfg.seed)

    output_dir = Path(cfg.output_dir)
    if is_main:
        output_dir.mkdir(parents=True, exist_ok=True)
    # 等待主进程创建目录
    accelerator.wait_for_everyone()

    logger = TrainLogger(output_dir / "train_log.jsonl") if is_main else None

    # 保存配置（仅主进程）
    if is_main:
        with open(output_dir / "config.json", "w") as f:
            json.dump(vars(cfg), f, indent=2, ensure_ascii=False)

    # --- 1. 加载模型 + LoRA ---
    if is_main:
        _logger.info("加载模型: %s", cfg.model_path)
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # 不使用 device_map="auto"，由 accelerator/deepspeed 管理设备分配
    model = AutoModelForCausalLM.from_pretrained(
        cfg.model_path,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    )

    # 加载已有 adapter 或新建 LoRA（full_tune=True 时跳过所有 LoRA 逻辑）
    loaded_existing_adapter = False
    if cfg.full_tune:
        if is_main:
            _logger.info("[full-tune] full_tune=True，跳过 LoRA，直接全参数微调")
        # full-tune 模式：所有参数均可训练，无需 LoRA
    else:
        if cfg.init_adapter_path:
            init_adapter = Path(cfg.init_adapter_path)
            adapter_config = init_adapter / "adapter_config.json"
            if is_main:
                _logger.info("[lora-train] 请求在已有 LoRA 基础上继续训练: %s", init_adapter)
                _logger.info(
                    "[lora-train] init_adapter exists=%s adapter_config=%s path=%s",
                    init_adapter.is_dir(), adapter_config.is_file(), adapter_config,
                )
            if init_adapter.is_dir() and adapter_config.is_file():
                from peft import PeftModel
                if is_main:
                    _logger.info("[lora-train] >>> 正在加载已有 adapter 继续训练: %s", init_adapter)
                model = PeftModel.from_pretrained(
                    model, str(init_adapter), is_trainable=True
                )
                loaded_existing_adapter = True
                if is_main:
                    _logger.info("[lora-train] <<< 已加载上一轮/初始 LoRA adapter，后续训练会在此基础上更新: %s", init_adapter)
                    try:
                        active_adapters = getattr(model, "active_adapters", None)
                        if callable(active_adapters):
                            active_adapters = active_adapters()
                        _logger.info("[lora-train] active_adapters=%s", active_adapters)
                    except Exception as exc:  # noqa: BLE001
                        _logger.warning("[lora-train] 读取 active_adapters 失败: %s", exc)
            elif is_main:
                _logger.warning(
                    "[lora-train] init_adapter_path 不可用，将回退到新建 LoRA: path=%s exists=%s adapter_config=%s",
                    init_adapter, init_adapter.is_dir(), adapter_config.is_file(),
                )

        if not loaded_existing_adapter:
            if is_main:
                _logger.info(
                    "[lora-train] 新建 LoRA adapter: r=%s alpha=%s target=%s",
                    cfg.lora_rank, cfg.lora_alpha, cfg.lora_target,
                )
            lora_config = LoraConfig(
                r=cfg.lora_rank,
                lora_alpha=cfg.lora_alpha,
                target_modules=cfg.lora_target.split(","),
                task_type=TaskType.CAUSAL_LM,
                bias="none",
            )
            model = get_peft_model(model, lora_config)

    # 启用 gradient checkpointing 减少激活值显存占用（用计算换显存）
    model.gradient_checkpointing_enable()
    # LoRA + gradient checkpointing 需要确保输入有梯度
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    if is_main:
        _logger.info("已启用 gradient checkpointing")

    if is_main:
        if cfg.full_tune:
            # 普通 AutoModelForCausalLM 没有 print_trainable_parameters()（PEFT 模型才有），
            # full-tune 时所有参数默认可训练，手动统计打印。
            _total_params = sum(p.numel() for p in model.parameters())
            _trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            _logger.info(
                "[full-tune] trainable params: %d || all params: %d || trainable%%: %.4f",
                _trainable_params, _total_params,
                100 * _trainable_params / _total_params if _total_params else 0.0,
            )
        else:
            model.print_trainable_parameters()

    # --- 2. 加载数据 ---
    samples = load_data(cfg.data_path, cfg.min_group_size)
    if not samples:
        _logger.error("无有效训练样本")
        return 1

    dataset = GRPODataset(samples, tokenizer, cfg.max_len)

    # 数据量检查：如果样本数 < batch_size，则降低 batch_size 并关闭 drop_last
    effective_batch_size = cfg.batch_size
    use_drop_last = True
    num_gpus = int(os.environ.get("WORLD_SIZE", "1"))
    min_samples_needed = effective_batch_size * num_gpus
    if len(dataset) < min_samples_needed:
        if is_main:
            _logger.warning(
                "样本数 (%d) < batch_size(%d) x GPUs(%d) = %d，"
                "自动调整 batch_size=1, drop_last=False",
                len(dataset), effective_batch_size, num_gpus, min_samples_needed,
            )
        effective_batch_size = max(1, len(dataset) // num_gpus)
        if effective_batch_size == 0:
            effective_batch_size = 1
        use_drop_last = False

    dataloader = DataLoader(
        dataset,
        batch_size=effective_batch_size,
        shuffle=False,  # 不 shuffle，由 DistributedSampler 管理；且需要保证 old_log_probs 顺序一致
        collate_fn=collate_fn,
        drop_last=use_drop_last,
        num_workers=0,
    )

    # --- 3. 优化器 ---
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.lr,
        weight_decay=0.01,
    )

    # --- 4. 用 accelerator 包装 ---
    # 先 prepare，再计算 total_steps（prepare 后 dataloader 被 DistributedSampler 分片）
    model, optimizer, dataloader = accelerator.prepare(
        model, optimizer, dataloader
    )

    # prepare 后 len(dataloader) 反映每个 GPU 实际的 batch 数
    total_steps = len(dataloader) * cfg.epochs // cfg.grad_accum_steps
    total_steps = max(total_steps, 1)
    warmup_steps = int(total_steps * cfg.warmup_ratio)

    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(warmup_steps, 1)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # --- 5. 训练前: 计算 old_log_probs (用于 PPO ratio, per-token 级别) ---
    # 注意：dataloader 已设置 shuffle=False，保证遍历顺序一致
    if is_main:
        _logger.info("预计算 old log_probs... (dataloader batches=%d)", len(dataloader))
    model.eval()
    old_log_probs_all: List[Optional[torch.Tensor]] = []
    with torch.no_grad():
        for batch in dataloader:
            if batch is None:
                old_log_probs_all.append(None)
                continue
            old_token_lp, _ = compute_log_probs(
                model, batch["input_ids"], batch["attention_mask"], batch["response_mask"]
            )
            old_log_probs_all.append(old_token_lp.detach().clone())

    if not any(x is not None for x in old_log_probs_all):
        if is_main:
            _logger.error(
                "数据量过少 (%d 条)，无法形成有效 batch (batch_size=%d, GPUs=%d)。"
                "请增加 episodes-per-iter 或减少 GPU 数量。",
                len(dataset), effective_batch_size, accelerator.num_processes,
            )
        return 1

    if is_main:
        _logger.info("old log_probs 计算完成 (%d batches)", len(old_log_probs_all))

    # --- 6. 训练循环 ---
    if is_main:
        _logger.info("开始训练: %d steps, %d epochs, %d GPUs",
                     total_steps, cfg.epochs, accelerator.num_processes)
    model.train()
    global_step = 0

    grad_accum = cfg.grad_accum_steps
    for epoch in range(cfg.epochs):
        for batch_idx, batch in enumerate(dataloader):
            if batch is None:
                continue
            step_start = time.time()

            advantages = batch["advantages"]
            old_lp = old_log_probs_all[batch_idx]
            if old_lp is None:
                continue

            # 手动管理 gradient accumulation（不使用 accelerator.accumulate，
            # 因为 DeepSpeed ZeRO-2 gradient partitioning 与 no_sync 不兼容）

            # ⚠️ 关键：PPO/GRPO 的 log prob 计算必须在 eval 模式下进行（关闭 dropout）
            # 否则 train() 模式下 dropout 会随机改变 logits，导致 token_lp 和 old_lp
            # 不可比，token_ratio = exp(token_lp - old_lp) 会爆炸，KL 也会爆炸。
            # gradient_checkpointing 在 eval 模式下仍然有效（它不依赖 train/eval 状态）。
            model.eval()

            # Forward with LoRA (actor) — per-token log probs + 策略熵监控
            token_lp, shift_mask, ent_full_b, ent_clamp_b = compute_logp_and_entropy(
                model, batch["input_ids"], batch["attention_mask"], batch["response_mask"]
            )

            # Forward without LoRA (ref)
            # 注意：对于 DeepSpeed 包装的模型，需要通过 unwrap 访问 peft 方法
            unwrapped = accelerator.unwrap_model(model)
            unwrapped.disable_adapter_layers()
            with torch.no_grad():
                ref_token_lp, _ = compute_log_probs(
                    model, batch["input_ids"], batch["attention_mask"], batch["response_mask"]
                )
            unwrapped.enable_adapter_layers()

            # forward 完成后切回 train 模式，确保 BatchNorm 等统计量正常更新
            model.train()

            # --- Per-token PPO-clip loss ---
            # token_lp, old_lp, ref_token_lp 都是 (B, T-1)，非 response 位置为 0
            # ratio 在非 response 位置 = exp(0-0) = 1，但会被 shift_mask 过滤
            token_ratio = torch.exp(token_lp - old_lp)  # (B, T-1)
            # advantages 是 per-sample (B,)，扩展到 per-token
            adv_expanded = advantages.unsqueeze(-1)  # (B, 1)
            surr1 = token_ratio * adv_expanded
            surr2 = torch.clamp(token_ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * adv_expanded
            # 只对 response token 计算 loss，取所有 response token 的平均
            token_policy_loss = -torch.min(surr1, surr2)
            total_response_tokens = shift_mask.sum().clamp(min=1)
            policy_loss = (token_policy_loss * shift_mask).sum() / total_response_tokens

            # --- Per-token KL penalty ---
            # 使用 MSE 近似 KL: 0.5 * (log_p - log_ref)^2
            # 相比于 exp() 估计器，MSE 近似的梯度是线性的，能彻底避免 KL 爆炸和梯度爆炸
            token_log_ratio_kl = token_lp - ref_token_lp  # (B, T-1)
            token_kl = 0.5 * torch.pow(token_log_ratio_kl, 2)
            kl_loss = (token_kl * shift_mask).sum() / total_response_tokens

            # Entropy bonus: 最大化策略熵，防止 entropy collapse
            # 使用 clamped entropy（top-k 重归一化），对 collapse 更敏感
            entropy_bonus = -ent_clamp_b.mean()  # 负号：最小化负熵 = 最大化熵

            # Total loss（除以 grad_accum 做平均）
            loss = (policy_loss + cfg.kl_beta * kl_loss + cfg.entropy_coef * entropy_bonus) / grad_accum
            accelerator.backward(loss)

            # 每 grad_accum 步执行一次 optimizer step
            is_accum_step = (batch_idx + 1) % grad_accum == 0 or (batch_idx + 1) == len(dataloader)
            if is_accum_step:
                # accelerator.clip_grad_norm_ 在 Accelerate（含 DeepSpeed 集成）下
                # 都会返回裁剪前的梯度全局范数（Tensor），可直接 .item()。
                _gn = accelerator.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                try:
                    grad_norm_val = float(_gn) if _gn is not None else 0.0
                except (TypeError, ValueError):
                    grad_norm_val = 0.0
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

                # 日志记录（仅主进程）
                if is_main and logger is not None:
                    actual_loss = loss.item() * grad_accum  # 还原真实 loss
                    with torch.no_grad():
                        # clip fraction: 在 response token 中被 clip 的比例
                        response_ratios = token_ratio[shift_mask.bool()]
                        clip_frac = ((response_ratios - 1.0).abs() > cfg.clip_eps).float().mean().item() if response_ratios.numel() > 0 else 0.0
                        ratio_mean = response_ratios.mean().item() if response_ratios.numel() > 0 else 1.0

                    step_time = time.time() - step_start

                    logger.log_step({
                        "step": global_step,
                        "total_steps": total_steps,
                        "epoch": epoch,
                        "loss": actual_loss,
                        "policy_loss": policy_loss.item(),
                        "kl_loss": kl_loss.item(),
                        "lr": scheduler.get_last_lr()[0],
                        "reward_mean": batch["rewards"].mean().item(),
                        "reward_std": batch["rewards"].std(correction=0).item(),
                        "advantage_mean": advantages.mean().item(),
                        "advantage_std": advantages.std(correction=0).item(),
                        "clip_fraction": clip_frac,
                        "grad_norm": grad_norm_val,
                        # 策略熵监控（参考 ICLR 2026 "On Entropy Control in LLM-RL Algorithms"）
                        # entropy_mean: 全词表 token-level 熵；clamped_entropy_mean: top-20 重归一化熵
                        "entropy_mean": ent_full_b.mean().item(),
                        "clamped_entropy_mean": ent_clamp_b.mean().item(),
                        "entropy_bonus": entropy_bonus.item(),
                        "elapsed_s": step_time,
                        "ratio_mean": ratio_mean,
                        "num_gpus": accelerator.num_processes,
                    })

    # --- 7. 保存模型（仅主进程） ---
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        unwrapped = accelerator.unwrap_model(model)
        unwrapped.save_pretrained(cfg.output_dir)
        tokenizer.save_pretrained(cfg.output_dir)
        if cfg.full_tune:
            _logger.info("[full-tune] 完整模型已保存到: %s", cfg.output_dir)
        else:
            adapter_config = Path(cfg.output_dir) / "adapter_config.json"
            adapter_model = Path(cfg.output_dir) / "adapter_model.safetensors"
            _logger.info(
                "[lora-train] adapter 保存完成: dir=%s adapter_config=%s adapter_model=%s",
                cfg.output_dir, adapter_config.is_file(), adapter_model.is_file(),
            )
        _logger.info("训练完成!")

    accelerator.wait_for_everyone()
    return 0
