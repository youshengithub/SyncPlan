"""基于 TRL GRPOTrainer 的离线 GRPO 训练（适配 TRL 1.5.x）。

核心思路：
- 数据按 group_id 分组，同一组的多个 (response, reward) 对应同一个 prompt 的多次生成
- 覆盖 _generate_and_score_completions，直接使用离线数据，跳过在线生成
- TRL 的 num_generations = 每组的 response 数量
- advantage 由 TRL 内部的 scale_rewards 机制计算（组内归一化）

依赖：pip install "trl>=0.12.0"
"""

from __future__ import annotations

import json
import logging
import os
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

# ---------------------------------------------------------------------------
# Mock vllm.sampling_params.GuidedDecodingParams，解决 TRL 1.5.x 与 vLLM 0.19 不兼容问题
# 我们不使用在线生成，所以 mock 掉即可
# ---------------------------------------------------------------------------
import sys
from unittest.mock import MagicMock

try:
    import vllm.sampling_params as _vllm_sp
    if not hasattr(_vllm_sp, "GuidedDecodingParams"):
        _vllm_sp.GuidedDecodingParams = MagicMock()
except ImportError:
    pass  # vllm 未安装，不需要 mock

_logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Verbose 详细日志：受环境变量 TRAIN_VERBOSE 控制
#   TRAIN_VERBOSE=1 / true / yes / on  →  打开
# 详细日志会写入 <output_dir>/train_log_detail.log，记录数据加载、组裁剪、
# tokenize、每个 batch 的 prompt/response 文本、token 长度、reward、advantage、
# old/ref logps 统计等，方便人工检查训练数据是否正确。
# ---------------------------------------------------------------------------

def _is_verbose() -> bool:
    val = os.environ.get("TRAIN_VERBOSE", "").strip().lower()
    return val in ("1", "true", "yes", "on", "y")


_verbose_logger: Optional[logging.Logger] = None


def _get_verbose_logger() -> Optional[logging.Logger]:
    """返回独立的 verbose logger（仅当 TRAIN_VERBOSE 打开时）。"""
    if not _is_verbose():
        return None
    return _verbose_logger


def _setup_verbose_logger(output_dir: str) -> Optional[logging.Logger]:
    """在 output_dir 下创建 train_log_detail.log，用于写详细数据/训练流水。

    - 仅在 TRAIN_VERBOSE 打开时生效；否则返回 None。
    - 不会向 root / stdout 传播，避免污染常规 train.log。
    """
    global _verbose_logger
    if not _is_verbose():
        return None

    if _verbose_logger is not None:
        return _verbose_logger

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    log_path = Path(output_dir) / "train_log_detail.log"

    lg = logging.getLogger("grpo_trl.verbose")
    lg.setLevel(logging.DEBUG)
    lg.propagate = False  # 不污染 root / train.log

    # 清掉之前可能残留的 handler（同一 python 进程内多次调用 train() 时）
    for h in list(lg.handlers):
        lg.removeHandler(h)

    fh = logging.FileHandler(str(log_path), mode="a", encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
    lg.addHandler(fh)

    _verbose_logger = lg
    lg.info("=" * 80)
    lg.info("TRAIN_VERBOSE 已开启，详细日志写入: %s", log_path)
    lg.info("=" * 80)
    _logger.info("TRAIN_VERBOSE=1，详细日志将写入 %s", log_path)
    return lg


def _vlog(msg: str, *args) -> None:
    """verbose 日志快捷调用：未开启时是 no-op。"""
    lg = _get_verbose_logger()
    if lg is not None:
        lg.info(msg, *args)


def _truncate_for_log(s: str) -> str:
    """把多行文本压成单行（换行替换为字面'\\n'），不做截断，方便整条grep/复制。"""
    if s is None:
        return "<None>"
    return s.replace("\n", "\\n")

# ---------------------------------------------------------------------------
# 数据加载：按 group_id 分组，返回 (prompt, [responses], [rewards]) 列表
# ---------------------------------------------------------------------------

def load_data_for_trl(data_path: str, min_group_size: int = 2) -> List[Dict[str, Any]]:
    """加载 grpo_data.jsonl，按 group_id 分组，过滤无效组。

    返回格式：每条记录对应一个 group，包含：
        - prompt: str
        - responses: List[str]   （同一 prompt 的多个 response）
        - rewards: List[float]   （对应的 reward）

    过滤规则（与 grpo.py 一致）：
        - std=0 的组（组内 reward 完全相同）→ 跳过
        - 全负样本组（所有 reward <= 0）→ 跳过
        - 组内样本数 < min_group_size → 跳过
    """
    records: List[Dict[str, Any]] = []
    with open(data_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    _logger.info("加载 %d 条记录", len(records))
    _vlog("[load_data] 数据文件: %s", data_path)
    _vlog("[load_data] 原始记录数: %d", len(records))
    if not records:
        return []

    # 按 group_id 分组
    groups: Dict[str, List[Dict]] = defaultdict(list)
    for rec in records:
        gid = rec.get("group_id", "default")
        groups[gid].append(rec)

    _vlog("[load_data] 分组数: %d, min_group_size=%d", len(groups), min_group_size)

    samples: List[Dict[str, Any]] = []
    skipped_zero_std = 0
    skipped_all_neg = 0
    skipped_small = 0

    for gid, recs in groups.items():
        if len(recs) < min_group_size:
            skipped_small += 1
            _vlog("  [skip] group=%s size=%d < min_group_size=%d", gid, len(recs), min_group_size)
            continue

        rewards = [float(r["reward"]) for r in recs]
        mean_r = sum(rewards) / len(rewards)
        std_r = (sum((r - mean_r) ** 2 for r in rewards) / len(rewards)) ** 0.5

        if std_r < 1e-3: #过滤掉 方差过小的组
            skipped_zero_std += 1
            _vlog("  [skip] group=%s std=0 mean=%.4f rewards=%s", gid, mean_r, rewards)
            continue
        if all(r <= 0 for r in rewards):
            skipped_all_neg += 1
            _vlog("  [skip] group=%s all<=0 rewards=%s", gid, rewards)
            continue

        samples.append({
            "prompt":    recs[0].get("prompt", ""),
            "responses": [r.get("response", "") for r in recs],
            "rewards":   rewards,
        })
        _vlog(
            "  [keep] group=%s size=%d mean=%.4f std=%.4f min=%.4f max=%.4f rewards=%s",
            gid, len(recs), mean_r, std_r, min(rewards), max(rewards), rewards,
        )

    _logger.info(
        "有效组: %d / %d (跳过: size<min=%d, std=0=%d, 全负=%d)",
        len(samples), len(groups), skipped_small, skipped_zero_std, skipped_all_neg,
    )
    _vlog(
        "[load_data] 最终: kept=%d skipped(size<min)=%d skipped(std=0)=%d skipped(all<=0)=%d",
        len(samples), skipped_small, skipped_zero_std, skipped_all_neg,
    )
    return samples


def choose_optimal_num_generations(
    group_sizes: List[int],
    min_num_generations: int = 2,
) -> Dict[str, Any]:
    """为 TRL 选择统一裁剪尺寸，最大化保留下来的训练样本数。

    目标函数：
        retained_rows(k) = k * count(size >= k)

    含义：若统一裁到 k，则所有 size >= k 的 group 都可参与训练，
    且每个 group 保留 k 条 response。我们选择 retained_rows 最大的 k。

    tie-break：
        1) retained_rows 更大优先
        2) k 更大优先（同样样本量下尽量少裁剪，保留更强组内比较信号）
        3) retained_groups 更多优先
    """
    if not group_sizes:
        raise ValueError("group_sizes 不能为空")

    cleaned_sizes = sorted(int(s) for s in group_sizes if int(s) > 0)
    if not cleaned_sizes:
        raise ValueError("group_sizes 中没有正整数")

    min_num_generations = max(int(min_num_generations), 2)
    candidate_sizes = sorted({s for s in cleaned_sizes if s >= min_num_generations})
    if not candidate_sizes:
        return {
            "num_generations": min_num_generations,
            "retained_groups": 0,
            "retained_rows": 0,
            "total_groups": len(cleaned_sizes),
            "total_rows": sum(cleaned_sizes),
            "group_size_min": min(cleaned_sizes),
            "group_size_max": max(cleaned_sizes),
            "candidates": [],
        }

    candidates: List[Dict[str, int]] = []
    best: Optional[Dict[str, int]] = None
    for k in candidate_sizes:
        retained_groups = sum(1 for size in cleaned_sizes if size >= k)
        retained_rows = k * retained_groups
        cand = {
            "num_generations": k,
            "retained_groups": retained_groups,
            "retained_rows": retained_rows,
        }
        candidates.append(cand)
        if (
            best is None
            or cand["retained_rows"] > best["retained_rows"]
            or (
                cand["retained_rows"] == best["retained_rows"]
                and cand["num_generations"] > best["num_generations"]
            )
            or (
                cand["retained_rows"] == best["retained_rows"]
                and cand["num_generations"] == best["num_generations"]
                and cand["retained_groups"] > best["retained_groups"]
            )
        ):
            best = cand

    assert best is not None
    return {
        **best,
        "total_groups": len(cleaned_sizes),
        "total_rows": sum(cleaned_sizes),
        "group_size_min": min(cleaned_sizes),
        "group_size_max": max(cleaned_sizes),
        "candidates": candidates,
    }


def flatten_to_trl_dataset(samples: List[Dict[str, Any]], num_generations: int) -> List[Dict[str, Any]]:
    """将分组数据统一为固定大小，裁剪到 num_generations。

    对于超过 num_generations 的组，保留高分样本和低分样本的混合子集，
    避免只取 top-k 后丢掉低分对照，削弱 GRPO 组内 advantage 信号；
    对于不足的组，跳过。
    """
    _vlog("[flatten] num_generations=%d, 输入组数=%d", num_generations, len(samples))
    result = []
    n_skipped = 0
    n_truncated = 0
    n_kept = 0
    for idx, s in enumerate(samples):
        responses = s["responses"]
        rewards = s["rewards"]
        if len(responses) < num_generations:
            n_skipped += 1
            _vlog("  [flatten skip] idx=%d size=%d < %d", idx, len(responses), num_generations)
            continue  # 跳过不足的组
        if len(responses) == num_generations:
            result.append({
                "prompt":    s["prompt"],
                # 序列化成 JSON 字符串，避免 HuggingFace Dataset collate 把 List[str]
                # 展开成多列，导致 prompt 与 responses/rewards 之间发生错位
                "responses": json.dumps(responses, ensure_ascii=False),
                "rewards":   json.dumps(rewards),
            })
            n_kept += 1
            _vlog("  [flatten keep] idx=%d rewards=%s", idx, rewards)
        else:
            # 保留高分 + 低分混合样本，而不是只取 top-k。
            # GRPO 依赖同组内好/坏 response 的相对差异；只取最高分会降低 reward 方差，
            # 甚至把某些组裁成全同分，导致 advantage 信号接近 0。
            high_count = (num_generations + 1) // 2
            low_count = num_generations - high_count
            high_indices = sorted(range(len(rewards)), key=lambda i: rewards[i], reverse=True)
            low_indices = sorted(range(len(rewards)), key=lambda i: rewards[i])

            indices = []
            for i in high_indices[:high_count] + low_indices[:low_count]:
                if i not in indices:
                    indices.append(i)

            # 如果高低分集合有重叠，则按高分顺序补齐，保证 TRL 看到固定 num_generations。
            for i in high_indices:
                if len(indices) >= num_generations:
                    break
                if i not in indices:
                    indices.append(i)

            indices = indices[:num_generations]
            kept_rewards = [rewards[i] for i in indices]
            result.append({
                "prompt":    s["prompt"],
                "responses": json.dumps([responses[i] for i in indices], ensure_ascii=False),
                "rewards":   json.dumps(kept_rewards),
            })
            n_truncated += 1
            _vlog(
                "  [flatten truncate] idx=%d orig_size=%d -> %d, strategy=top_bottom_mix, kept rewards=%s (orig=%s)",
                idx, len(responses), num_generations, kept_rewards, rewards,
            )
    _vlog(
        "[flatten] 输出组数=%d (kept=%d truncated=%d skipped=%d)",
        len(result), n_kept, n_truncated, n_skipped,
    )
    return result


# ---------------------------------------------------------------------------
# 离线 GRPOTrainer（子类化 TRL 1.5.x）
# ---------------------------------------------------------------------------

def _build_offline_trainer_class(num_generations: int, max_prompt_length: int):
    """动态构建 OfflineGRPOTrainer 类（延迟 import TRL）。

    max_prompt_length: TRL>=0.28 的 GRPOConfig 已移除 max_prompt_length 字段，
    这里改为在 trainer 实例上单独保存该值，供 _generate_and_score_completions
    手动截断 prompt 使用（不再依赖 self.args.max_prompt_length）。
    """
    from trl import GRPOTrainer
    from trl.trainer.utils import pad as trl_pad
    class OfflineGRPOTrainer(GRPOTrainer):
        """覆盖 _generate_and_score_completions，直接使用离线数据。

        Dataset 中每条记录包含：
            - prompt: str
            - responses: List[str]  （长度 = num_generations）
            - rewards: List[float]  （长度 = num_generations）

        我们展开这些数据，tokenize 后构造 TRL 期望的返回格式。
        TRL 内部的 compute_loss 会用 advantages 来计算 GRPO loss。
        """

        _offline_max_prompt_length = max_prompt_length

        def _get_train_sampler(self, dataset=None):
            """离线数据使用标准 sampler，让 Trainer 的 num_train_epochs 正常生效。

            这里的 dataset row 已经是一个完整 group（同一个 prompt 的多条 response/reward），
            不能再使用 TRL 在线生成场景的 RepeatSampler，否则会把同一个 group 重复塞进
            generation batch，造成 epoch、batch 和 group 的对应关系混乱。
            """
            from torch.utils.data import RandomSampler, SequentialSampler
            if dataset is None:
                dataset = self.train_dataset
            if self.shuffle_dataset:
                return RandomSampler(dataset)
            return SequentialSampler(dataset)

        def get_train_dataloader(self):
            """训练 dataloader 按 group 取 batch，而不是按 TRL 在线 generation window 取 batch。"""
            return self._get_dataloader(
                dataset=self.train_dataset,
                description="Training",
                batch_size=self._train_batch_size,
                sampler_fn=self._get_train_sampler,
                is_training=True,
            )

        def _prepare_inputs(self, generation_batch: dict[str, torch.Tensor | Any]) -> dict[str, torch.Tensor | Any]:
            """离线训练每个 dataloader batch 直接展开并打分，不使用 TRL 的生成缓存/切片。"""
            return self._generate_and_score_completions(generation_batch)

        def _generate_and_score_completions(
            self, inputs: list[dict[str, Any]]
        ) -> dict[str, torch.Tensor | Any]:
            device = self.accelerator.device
            mode = "train" if self.model.training else "eval"

            # 计数 verbose batch调用次数（仅用于日志可读性）
            if not hasattr(self, "_offline_step_counter"):
                self._offline_step_counter = 0
            self._offline_step_counter += 1
            step_id = self._offline_step_counter

            _vlog(
                "\n========== [_generate_and_score_completions] step=%d mode=%s batch_groups=%d ==========",
                step_id, mode, len(inputs),
            )

            # inputs 是一个 batch，每条是一个 group
            # 展开：每个 group 有 num_generations 个 response
            prompt_ids_list: List[torch.Tensor] = []
            completion_ids_list: List[torch.Tensor] = []
            rewards_raw: List[float] = []

            for g_idx, item in enumerate(inputs):
                prompt_str = item["prompt"]
                try:
                    messages = json.loads(prompt_str)
                except (json.JSONDecodeError, TypeError):
                    raise ValueError(f"prompt 必须是 JSON messages 格式: {prompt_str[:100]}")

                # 使用 chat template 格式化 prompt
                # 注意：当前 transformers 版本的 tokenizer 是
                # TokenizersBackend，apply_chat_template(tokenize=True) 返回的是
                # BatchEncoding（dict-like），不是普通 list——必须取
                # ["input_ids"] 才能拿到 token id 列表，否则后面
                # torch.tensor(p_ids) 会报 "Could not infer dtype of
                # tokenizers.Encoding"。
                p_ids = self.processing_class.apply_chat_template(
                    messages,
                    add_generation_prompt=True,
                    tokenize=True,
                )
                if not isinstance(p_ids, list):
                    p_ids = p_ids["input_ids"]

                # responses / rewards 在 Dataset 里以 JSON 字符串存储，避免 collate 展开 list 导致错位
                responses_list = json.loads(item["responses"]) if isinstance(item["responses"], str) else item["responses"]
                rewards_list   = json.loads(item["rewards"])   if isinstance(item["rewards"],   str) else item["rewards"]

                # 详细日志：group header + prompt 文本
                if _is_verbose():
                    _vlog(
                        "  ---- group %d/%d ----  prompt_tokens=%d  responses=%d",
                        g_idx, len(inputs), len(p_ids), len(responses_list),
                    )
                    try:
                        prompt_text = self.processing_class.apply_chat_template(
                            messages, add_generation_prompt=True, tokenize=False,
                        )
                    except Exception:  # noqa: BLE001
                        prompt_text = json.dumps(messages, ensure_ascii=False)
                    _vlog("    [prompt] %s", _truncate_for_log(prompt_text))

                for r_idx, (resp, rew) in enumerate(zip(responses_list, rewards_list)):
                    # 不能用 apply_chat_template(messages + [assistant]) 渲染整段再切片：
                    # qwen3_5 chat template 在渲染最后一条 assistant 消息时会注入
                    # "<think>\n\n</think>\n\n" 空思考块，而 prompt 渲染
                    # （add_generation_prompt=True）不注入——导致 f_ids 的前
                    # len(p_ids) 段与 p_ids 本身不一致，切片 f_ids[len(p_ids):]
                    # 会截出空/错位的 completion（"截断或格式化后 completion 为空"）。
                    # 这里改为直接 tokenize response 原文 + <|im_end|>，与训练侧
                    # grpo.py 的做法保持一致，且与 vLLM 推理时的生成条件逐字一致。
                    c_ids = self.processing_class(
                        resp + "<|im_end|>",
                        add_special_tokens=False,
                    )["input_ids"]

                    if len(c_ids) == 0:
                        raise ValueError("截断或格式化后 completion 为空，请检查数据或 chat_template。")

                    prompt_ids_list.append(torch.tensor(p_ids))
                    completion_ids_list.append(torch.tensor(c_ids))
                    rewards_raw.append(float(rew))

                    _vlog(
                        "      [resp %d] tokens=%d reward=%.4f text=%s",
                        r_idx, len(c_ids), float(rew), _truncate_for_log(resp),
                    )

            pad_id = int(self.processing_class.pad_token_id or 0)

            # --- 截断（TRL pad 函数不带截断功能，需要先手动截断）---
            max_p = self._offline_max_prompt_length
            max_c = self.args.max_completion_length
            orig_p_lens = [len(p) for p in prompt_ids_list]
            orig_c_lens = [len(c) for c in completion_ids_list]
            prompt_ids_list = [p[-max_p:] for p in prompt_ids_list]      # 左截断
            completion_ids_list = [c[:max_c] for c in completion_ids_list]  # 右截断
            for c in completion_ids_list:
                if len(c) == 0:
                    raise ValueError("completion 被 max_completion_length 截断为空，请增大 max_completion_length。")

            if _is_verbose():
                p_truncated = sum(1 for o, n in zip(orig_p_lens, [len(p) for p in prompt_ids_list]) if o != n)
                c_truncated = sum(1 for o, n in zip(orig_c_lens, [len(c) for c in completion_ids_list]) if o != n)
                _vlog(
                    "[truncate] max_prompt=%d max_completion=%d  prompt被截断=%d  completion被截断=%d",
                    max_p, max_c, p_truncated, c_truncated,
                )
                _vlog(
                    "[truncate] prompt_lens(原始)=min/max/avg %d/%d/%.1f  completion_lens(原始)=min/max/avg %d/%d/%.1f",
                    min(orig_p_lens), max(orig_p_lens), sum(orig_p_lens) / len(orig_p_lens),
                    min(orig_c_lens), max(orig_c_lens), sum(orig_c_lens) / len(orig_c_lens),
                )

            # --- 用 TRL 原生 pad 函数对齐官方实现 ---
            prompt_mask_list     = [torch.ones_like(p, dtype=torch.long) for p in prompt_ids_list]
            completion_mask_list = [torch.ones_like(c, dtype=torch.long) for c in completion_ids_list]
            prompt_ids      = trl_pad(prompt_ids_list,     padding_value=pad_id, padding_side="left").to(device)
            prompt_mask     = trl_pad(prompt_mask_list,    padding_value=0,      padding_side="left").to(device)
            completion_ids  = trl_pad(completion_ids_list, padding_value=pad_id, padding_side="right").to(device)
            completion_mask = trl_pad(completion_mask_list,padding_value=0,      padding_side="right").to(device)

            _vlog(
                "[pad] prompt_ids.shape=%s  completion_ids.shape=%s  pad_id=%d",
                tuple(prompt_ids.shape), tuple(completion_ids.shape), pad_id,
            )

            # --- 组内归一化计算 advantage（与 TRL scale_rewards="group" 完全等价的向量化写法）---
            rewards_tensor = torch.tensor(rewards_raw, dtype=torch.float32, device=device)
            grouped = rewards_tensor.view(-1, num_generations)
            mean_g  = grouped.mean(dim=1, keepdim=True)
            std_g   = grouped.std(dim=1, keepdim=True)
            advantages = ((grouped - mean_g) / (std_g + 1e-4)).flatten()

            if _is_verbose():
                _vlog(
                    "[advantage] rewards 各组 mean=%s\n           std=%s",
                    mean_g.flatten().tolist(), std_g.flatten().tolist(),
                )
                _vlog(
                    "[advantage] advantages: min=%.4f max=%.4f mean=%.4f std=%.4f  values=%s",
                    advantages.min().item(), advantages.max().item(),
                    advantages.mean().item(), advantages.std().item(),
                    advantages.tolist(),
                )

            # --- 记录指标 ---
            self._metrics[mode]["offline_reward"].append(rewards_tensor.mean().item())
            self._metrics[mode]["offline_reward_std"].append(rewards_tensor.std().item())

            # --- 计算 old_per_token_logps 和 ref_per_token_logps ---
            # 直接复用 TRL 自带的 _get_per_token_logps_and_entropies：
            #   - 自动 shift 一位
            #   - 自动 logits / temperature（与 compute_loss 中保持一致，否则 ratio 会错）
            #   - 自动用 logits_to_keep kwarg 省显存
            #   - 自动按 batch_size 分块
            prompt_completion_ids = torch.cat([prompt_ids, completion_ids], dim=1)
            attention_mask_full   = torch.cat([prompt_mask, completion_mask], dim=1)
            logits_to_keep = completion_ids.size(1)

            # 分块大小：取 num_generations 的整数倍，避免跨 group 切分
            ref_mini_batch_size = max(num_generations, self.args.per_device_train_batch_size * num_generations)

            unwrapped = self.accelerator.unwrap_model(self.model)

            # 切到 eval 模式以禁用 dropout（lora_dropout=0 时无影响，但更安全）
            was_training = self.model.training
            self.model.eval()
            try:
                # 因 gradient_checkpointing=True 触发的 "None of the inputs have requires_grad=True" 警告
                with torch.no_grad():
                    # old_per_token_logps：当前策略（含 LoRA adapter），用于 PPO clip ratio
                    old_per_token_logps, _ = self._get_per_token_logps_and_entropies(
                        self.model,
                        prompt_completion_ids,
                        attention_mask_full,
                        logits_to_keep,
                        batch_size=ref_mini_batch_size,
                        compute_entropy=False,
                    )
                    old_per_token_logps = old_per_token_logps.detach()

                    # ref_per_token_logps：参考策略（禁用 LoRA adapter）
                    ref_per_token_logps = None
                    if self.args.beta != 0.0:
                        if hasattr(unwrapped, "peft_config"):
                            with unwrapped.disable_adapter():
                                ref_per_token_logps, _ = self._get_per_token_logps_and_entropies(
                                    self.model,
                                    prompt_completion_ids,
                                    attention_mask_full,
                                    logits_to_keep,
                                    batch_size=ref_mini_batch_size,
                                    compute_entropy=False,
                                )
                                ref_per_token_logps = ref_per_token_logps.detach()
                        else:
                            # 非 LoRA：没有独立 ref model，退化为 old（KL=0）
                            ref_per_token_logps = old_per_token_logps
            finally:
                if was_training:
                    self.model.train()

            # num_items_in_batch：TRL compute_loss 直接读这个字段做 normalizer
            #   normalizer = inputs["num_items_in_batch"] / self.accelerator.num_processes
            # 语义：全卡 gather 后的 completion token 总数（参考 TRL 源码注释：
            # "= num_items_in_batch, required for the DAPO loss"）。
            # 必须是 0-dim scalar tensor —— split_tensor_dict 对 ndim==0 有专门分支，
            # 不切片，整份复制，所以不会有问题。
            local_completion_tokens = completion_mask.sum()
            agg = self.accelerator.gather(local_completion_tokens.unsqueeze(0))
            num_items_in_batch = agg.sum()  # 0-dim, 全卡总和

            output = {
                "prompt_ids":           prompt_ids,
                "prompt_mask":          prompt_mask,
                "completion_ids":       completion_ids,
                "completion_mask":      completion_mask,
                "advantages":           advantages,
                "old_per_token_logps":  old_per_token_logps,  # 让 PPO clip ratio 生效
                "num_items_in_batch":   num_items_in_batch,
            }
            if ref_per_token_logps is not None:
                output["ref_per_token_logps"] = ref_per_token_logps

            if _is_verbose():
                # old / ref logps 统计
                masked = old_per_token_logps * completion_mask.float()
                token_count = completion_mask.sum().item()
                if token_count > 0:
                    avg_old = masked.sum().item() / token_count
                else:
                    avg_old = float("nan")
                _vlog(
                    "[logps] old_per_token_logps shape=%s  avg(masked)=%.4f  min=%.4f max=%.4f",
                    tuple(old_per_token_logps.shape), avg_old,
                    old_per_token_logps.min().item(), old_per_token_logps.max().item(),
                )
                if ref_per_token_logps is not None:
                    masked_ref = ref_per_token_logps * completion_mask.float()
                    avg_ref = masked_ref.sum().item() / token_count if token_count > 0 else float("nan")
                    _vlog(
                        "[logps] ref_per_token_logps shape=%s  avg(masked)=%.4f",
                        tuple(ref_per_token_logps.shape), avg_ref,
                    )
                _vlog(
                    "[output] num_items_in_batch=%s  completion_tokens(local)=%d",
                    num_items_in_batch.item(), completion_mask.sum().item(),
                )
                _vlog("========== step=%d 返回 output keys=%s ==========\n",
                      step_id, list(output.keys()))

            return output

    return OfflineGRPOTrainer


# ---------------------------------------------------------------------------
# 训练入口
# ---------------------------------------------------------------------------

def _log_cfg(cfg) -> None:
    """把 cfg 里的字段格式化打印到日志，方便复盘训练参数。"""
    try:
        items = vars(cfg)
    except TypeError:
        # 有些 cfg 实现了 __slots__，vars() 会失败，退化处理
        items = {k: getattr(cfg, k) for k in dir(cfg) if not k.startswith("_")}

    _logger.info("=" * 60)
    _logger.info("训练配置 (cfg):")
    for k in sorted(items.keys()):
        v = items[k]
        # 跳过函数 / 模块等不可序列化字段
        if callable(v) or k.startswith("_"):
            continue
        _logger.info("  %-25s = %s", k, v)
    _logger.info("=" * 60)


def train(cfg) -> int:
    """执行基于 TRL 的 GRPO 训练。"""
    # 越早初始化 verbose logger 越好（在打印任何 _vlog 之前）
    _setup_verbose_logger(cfg.output_dir)
    _vlog("[train] 启动训练，output_dir=%s", cfg.output_dir)

    try:
        from trl import GRPOConfig as TRLGRPOConfig
        import trl
        _logger.info("使用 TRL %s GRPOTrainer 进行训练", trl.__version__)
        _vlog("[train] TRL version = %s", trl.__version__)
    except ImportError:
        _logger.error("未找到 TRL，请先安装: pip install \"trl>=0.12.0\"")
        return 1

    from peft import LoraConfig, TaskType, PeftModel
    from transformers import AutoTokenizer
    from datasets import Dataset

    from ..utils.model_loading import copy_processor_assets, is_multimodal_model, load_pretrained_model

    # --- 打印训练配置 ---
    _log_cfg(cfg)
    if _is_verbose():
        try:
            items = vars(cfg)
        except TypeError:
            items = {k: getattr(cfg, k) for k in dir(cfg) if not k.startswith("_")}
        _vlog("[cfg] 训练配置完整转储：")
        for k in sorted(items.keys()):
            v = items[k]
            if callable(v) or k.startswith("_"):
                continue
            _vlog("  %-30s = %s", k, v)

    # 同步把 cfg 序列化保存到 output_dir（和老的 grpo.py 行为对齐）
    output_dir_pre = Path(cfg.output_dir)
    output_dir_pre.mkdir(parents=True, exist_ok=True)
    try:
        with open(output_dir_pre / "config.json", "w", encoding="utf-8") as f:
            json.dump(
                {k: v for k, v in vars(cfg).items() if not callable(v) and not k.startswith("_")},
                f, indent=2, ensure_ascii=False, default=str,
            )
    except Exception as e:  # noqa: BLE001
        _logger.warning("保存 cfg 到 config.json 失败: %s", e)

    # --- 加载数据（按 group 分组）---
    raw_samples = load_data_for_trl(cfg.data_path, cfg.min_group_size)
    if not raw_samples:
        _logger.error("无有效训练样本")
        return 1

    # 确定 num_generations：自动选择“总保留样本数最大”的统一裁剪尺寸（至少 2）
    group_sizes = [len(s["responses"]) for s in raw_samples]
    size_plan = choose_optimal_num_generations(group_sizes, min_num_generations=2)
    num_generations = int(size_plan["num_generations"])
    candidate_desc = ", ".join(
        f"{c['num_generations']}->{c['retained_groups']}组/{c['retained_rows']}条"
        for c in size_plan["candidates"]
    )
    _logger.info(
        "自动选择 num_generations=%d（组大小范围: %d~%d；保留组数: %d/%d；保留样本: %d/%d）",
        num_generations,
        size_plan["group_size_min"],
        size_plan["group_size_max"],
        size_plan["retained_groups"],
        size_plan["total_groups"],
        size_plan["retained_rows"],
        size_plan["total_rows"],
    )
    _logger.info("num_generations 候选利用率：%s", candidate_desc)
    _vlog("[group-size-plan] %s", candidate_desc)

    # 统一 group 大小
    samples = flatten_to_trl_dataset(raw_samples, num_generations)
    if not samples:
        _logger.error("统一 group 大小后无有效样本")
        return 1
    _logger.info("有效组数: %d，每组 %d 个 response", len(samples), num_generations)

    # --- 加载 tokenizer ---
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # --- 加载模型 ---
    _logger.info("[lora-train] 加载 base model: %s", cfg.model_path)
    _vlog("[lora-train] base_model=%s", cfg.model_path)
    # load_pretrained_model 会自动探测多模态模型（含vision_config）并改用
    # AutoModelForImageTextToText加载，避免保存时丢失 vision 结构
    model = load_pretrained_model(
        cfg.model_path,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    _logger.info("[lora-train] base model 加载完成: %s", cfg.model_path)
    _vlog("[lora-train] base model loaded")

    # --- LoRA / full-tune ---
    if cfg.full_tune:
        _logger.info("[full-tune] full_tune=True，跳过 LoRA，直接全参数微调")
        _vlog("[full-tune] full_tune=True, skip LoRA")
        # 普通 AutoModelForCausalLM 没有 print_trainable_parameters()（那是 PEFT 模型才有的方法），
        # 全参数微调时所有参数默认都是可训练的，这里手动统计并打印，效果等价。
        _total_params = sum(p.numel() for p in model.parameters())
        _trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        _logger.info(
            "[full-tune] trainable params: %d || all params: %d || trainable%%: %.4f",
            _trainable_params, _total_params,
            100 * _trainable_params / _total_params if _total_params else 0.0,
        )
        _vlog("[full-tune] trainable=%d all=%d", _trainable_params, _total_params)
    else:
        init_adapter_path = Path(cfg.init_adapter_path) if cfg.init_adapter_path else None
        if init_adapter_path is not None:
            _logger.info("[lora-train] 请求在已有 LoRA 基础上继续训练: %s", init_adapter_path)
            _vlog("[lora-train] requested init_adapter_path=%s", init_adapter_path)
        else:
            _logger.info("[lora-train] 未提供 init_adapter_path，将新建 LoRA adapter")
            _vlog("[lora-train] no init_adapter_path, create fresh LoRA")

        if init_adapter_path is not None and init_adapter_path.is_dir():
            adapter_config_path = init_adapter_path / "adapter_config.json"
            if not adapter_config_path.is_file():
                _logger.warning(
                    "[lora-train] init_adapter_path 存在但缺少 adapter_config.json，将回退到新建 LoRA: %s",
                    init_adapter_path,
                )
                _vlog("[lora-train] init adapter missing adapter_config.json: %s", adapter_config_path)
                init_adapter_path = None

        if init_adapter_path is not None and init_adapter_path.is_dir():
            _logger.info("[lora-train] >>> 正在加载已有 adapter 继续训练: %s", init_adapter_path)
            _vlog("[lora-train] >>> PeftModel.from_pretrained path=%s is_trainable=True", init_adapter_path)
            model = PeftModel.from_pretrained(model, str(init_adapter_path), is_trainable=True)
            _logger.info("[lora-train] <<< 已加载上一轮/初始 LoRA adapter，后续训练会在此基础上更新: %s", init_adapter_path)
            _vlog("[lora-train] <<< init adapter loaded: %s", init_adapter_path)
            try:
                active_adapters = getattr(model, "active_adapters", None)
                if callable(active_adapters):
                    active_adapters = active_adapters()
                _logger.info("[lora-train] active_adapters=%s", active_adapters)
                _vlog("[lora-train] active_adapters=%s", active_adapters)
            except Exception as exc:  # noqa: BLE001
                _logger.warning("[lora-train] 读取 active_adapters 失败: %s", exc)
            model.print_trainable_parameters()
        else:
            from peft import get_peft_model
            _logger.info(
                "[lora-train] 新建 LoRA adapter: r=%s alpha=%s target=%s",
                cfg.lora_rank, cfg.lora_alpha, cfg.lora_target,
            )
            _vlog(
                "[lora-train] create fresh LoRA r=%s alpha=%s target=%s",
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
            model.print_trainable_parameters()

    # --- 构造 HuggingFace Dataset ---
    dataset = Dataset.from_list(samples)

    # --- TRL GRPOConfig ---
    # TRL 约束：generation_batch_size 必须同时能被 (1) num_generations 整除，
    # 且能被 (2) global_batch_size = per_device_train_batch_size × num_processes ×
    # grad_accum_steps 整除。
    # 旧实现里generation_batch_size = num_generations * cfg.batch_size 完全没有乘
    # num_processes（多卡 world_size），单卡时凑巧成立，一到多卡（例如本例4 卡）
    # 只要 num_generations 不是 world_size 的整数倍（如数据组大小=5，4卡时 4∤5）就会在
    # TRLGRPOConfig.__post_init__ 里直接抛 ValueError。
    # 这里显式把 num_generations 和 global_batch_size 相乘，同时满足两个整除约束，
    # 与卡数/组大小的具体取值无关，不再需要每次因数据组大小变化去调 GPU 数或 batch_size。
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    global_batch_size = cfg.batch_size * world_size * cfg.grad_accum_steps
    generation_batch_size = num_generations * global_batch_size
    # dataset 每行是一个 prompt group（内含 num_generations 个 response），
    # 每次 generation step 需要消耗 global_batch_size 个 prompt group；
    # 若数据不够，缩小到 dataset 能凑出的最大规模（至少保留 1 组）。
    groups_per_step = global_batch_size
    if len(dataset) < groups_per_step:
        effective_prompt_groups = max(len(dataset), 1)
        generation_batch_size = num_generations * effective_prompt_groups
        _logger.warning(
            "dataset 组数(%d) < 单次 generation 需要的 prompt 组数(%d = batch_size×world_size×grad_accum)，"
            "自动缩小 generation_batch_size 为 %d；多卡场景下建议保证采集数据的 prompt 组数 "
            "≥ world_size×grad_accum_steps，否则可能退化为等效单卡/单进程行为",
            len(dataset), groups_per_step, generation_batch_size,
        )
    _logger.info(
        "generation_batch_size=%d (num_generations=%d × batch_size=%d × world_size=%d × grad_accum=%d)",
        generation_batch_size, num_generations, cfg.batch_size, world_size, cfg.grad_accum_steps,
    )

    trl_config = TRLGRPOConfig(
        output_dir=cfg.output_dir,
        num_train_epochs=cfg.epochs,    # 传给 RepeatSampler 的 repeat_count，控制总训练轮数
        num_iterations=1,               # 固定为 1，避免 TRL 内部重复训练逻辑干扰
        per_device_train_batch_size=cfg.batch_size,
        gradient_accumulation_steps=cfg.grad_accum_steps,
        learning_rate=cfg.lr,
        max_completion_length=cfg.max_len,
        # 注意：TRL>=0.28（含 1.5.x）的 GRPOConfig 已移除 max_prompt_length 字段，
        # prompt 截断改为在 OfflineGRPOTrainer 内部单独处理，
        # 见 _build_offline_trainer_class 的 max_prompt_length 参数。
        num_generations=num_generations,        # 裁剪后的统一 group size
        generation_batch_size=generation_batch_size,  # 显式指定，确保整除
        beta=cfg.kl_beta,
        epsilon=cfg.clip_eps,
        max_grad_norm=cfg.max_grad_norm,
        lr_scheduler_type="constant",
        loss_type="grpo", 
        seed=cfg.seed,
        bf16=True,
        gradient_checkpointing=True,            # 用计算换显存，减少 OOM 风险
        logging_steps=1,
        save_strategy="no",
        report_to="none",
        use_vllm=False,
        dataloader_num_workers=0,               # 离线数据不需要多进程预取
        dataloader_pin_memory=True,             # pin memory 加速 CPU->GPU 传输
    )

    # --- 打印 TRL 实际生效的关键参数 ---
    _logger.info("-" * 60)
    _logger.info("TRL GRPOConfig 关键参数:")
    _vlog("-" * 60)
    _vlog("[trl_config] TRL GRPOConfig 关键参数:")
    _logger.info("  %-30s = %s", "max_prompt_length(offline)", cfg.max_len)
    _vlog("  %-30s = %s", "max_prompt_length(offline)", cfg.max_len)
    for k in [
        "output_dir", "num_train_epochs", "per_device_train_batch_size",
        "gradient_accumulation_steps", "learning_rate",
        "max_completion_length", "num_generations", "generation_batch_size",
        "beta", "epsilon", "epsilon_high", "max_grad_norm", "seed", "bf16",
        "gradient_checkpointing", "logging_steps", "use_vllm",
        # 以下是 TRL 内部默认值，对训练行为有显著影响，显式打印便于排查
        "num_iterations", "loss_type", "scale_rewards",
        "mask_truncated_completions", "sync_ref_model",
        "warmup_ratio", "lr_scheduler_type", "weight_decay",
        "dataloader_num_workers", "dataloader_pin_memory",
        "save_strategy", "report_to",
    ]:
        if hasattr(trl_config, k):
            _logger.info("  %-30s = %s", k, getattr(trl_config, k))
            _vlog("  %-30s = %s", k, getattr(trl_config, k))
    _logger.info("-" * 60)
    _vlog("-" * 60)

    # --- 构建 OfflineGRPOTrainer ---
    OfflineGRPOTrainer = _build_offline_trainer_class(num_generations, cfg.max_len)

    # reward_funcs 占位：本训练流程使用 **离线 GRPO**，reward / advantage 已在 rollout
    # 阶段预先算好并写入数据集，由我们重写的 _generate_and_score_completions 直接读取使用，
    # TRL 内部不应该再回调任何在线 reward 函数。
    #
    # 但 TRL 的 GRPOTrainer.__init__ 强制要求传入 reward_funcs，所以这里塞一个"陷阱函数"：
    #   - 正常情况下永远不会被调用
    #   - 一旦被调用，说明 offline override 失效（例如升级 TRL 后接口变了），
    #     此时立刻报错并终止进程，避免用全 0 reward 静默地训练出错误模型。
    def dummy_reward_fn(prompts, completions, **kwargs):  # noqa: ARG001
        msg = (
            "[grpo_trl] FATAL: dummy_reward_fn 被 TRL 调用了！\n"
            "这意味着离线 reward override (_generate_and_score_completions) 没有生效，\n"
            "继续训练会用全 0 reward 污染模型。请检查 TRL 版本与 _build_offline_trainer_class 的兼容性。"
        )
        _logger.error(msg)
        # 直接终止，避免静默错误
        raise RuntimeError(msg)

    # --- 兼容 TRL 0.19.x 与新版 transformers 的版本错配 ---
    # TRL 0.19 的 GRPOTrainer.__init__ 会执行 model.warnings_issued["estimate_tokens"] = True
    # （用于抑制 transformers 的 FLOPs 估算警告 "Could not estimate the number of tokens..."）。
    # warnings_issued 是 transformers 4.x PreTrainedModel.__init__ 设置的实例属性，
    # 但在 transformers v5 中已被移除（改用 logger.warning_once），导致这里沿
    # PeftModel -> LoraModel -> Qwen3_5ForConditionalGeneration 的 __getattr__ 委托链
    # 一路查找失败，抛 AttributeError: ... has no attribute 'warnings_issued'。
    # 这里兜底补一个空 dict：设在 PeftModel 实例 __dict__ 上即可被正常属性查找命中，
    # 不影响训练行为（该 dict 仅用于警告去重）。TRL 新版已删除该 workaround，
    # 升级 TRL 后这段兼容代码可移除。
    if not hasattr(model, "warnings_issued"):
        model.warnings_issued = {}

    trainer = OfflineGRPOTrainer(
        model=model,
        args=trl_config,
        train_dataset=dataset,
        reward_funcs=dummy_reward_fn,
        processing_class=tokenizer,
    )

    # --- 训练 ---
    _logger.info("开始 TRL GRPO 训练...")
    _vlog("[train] >>>>>>>>>> 开始 trainer.train() <<<<<<<<<<")
    trainer.train()
    _vlog("[train] >>>>>>>>>> trainer.train() 返回 <<<<<<<<<<")

    # --- 保存模型 ---
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if cfg.full_tune:
        _logger.info("[full-tune] 保存完整模型到 %s", output_dir)
        _vlog("[full-tune] saving full model to %s", output_dir)
    else:
        _logger.info("[lora-train] 保存训练后的 LoRA adapter 到 %s", output_dir)
        _vlog("[lora-train] saving adapter to %s", output_dir)

    accelerator = trainer.accelerator
    if accelerator.is_main_process:
        unwrapped = accelerator.unwrap_model(trainer.model)
        unwrapped.save_pretrained(str(output_dir))
        tokenizer.save_pretrained(str(output_dir))
        # 多模态模型（含vision_config）需要额外把image/video processor配置文件
        # 从源模型目录拷贝过去，否则 vLLM/AutoProcessor 加载 checkpoint 时会报
        # "Can't load image processor for ..."（tokenizer.save_pretrained不会写这些文件）
        if is_multimodal_model(cfg.model_path):
            copy_processor_assets(cfg.model_path, str(output_dir))
        if cfg.full_tune:
            _logger.info("[full-tune] 完整模型已保存到: %s", output_dir)
            _vlog("[full-tune] full model saved to %s", output_dir)
        else:
            adapter_config = output_dir / "adapter_config.json"
            adapter_model = output_dir / "adapter_model.safetensors"
            _logger.info(
                "[lora-train] adapter 保存完成: dir=%s adapter_config=%s adapter_model=%s",
                output_dir, adapter_config.is_file(), adapter_model.is_file(),
            )
            _vlog(
                "[lora-train] adapter saved dir=%s adapter_config_exists=%s adapter_model_exists=%s",
                output_dir, adapter_config.is_file(), adapter_model.is_file(),
            )
        _logger.info("训练完成!")
        _vlog("[train] 模型已保存到 %s", output_dir)

    accelerator.wait_for_everyone()
    return 0