"""
验证 grpo_trl.py 当前最终版的离线 GRPO batch/epoch 行为。

真实训练逻辑：
  - dataset row = 1 个 group（同一个 prompt 的 num_generations 条 response/reward）
  - DataLoader batch_size = PER_DEVICE_BS，单位是 group
  - _prepare_inputs 直接把 batch 内每个 group 展开成 num_generations 条 response
  - num_train_epochs 由 Transformers Trainer 正常控制

期望：
  - 每个 epoch 内，每个 group 恰好出现 1 次
  - 训练总次数 = NUM_EPOCHS 次
  - batch 内 group 不会被 RepeatSampler 重复灌满
"""

from collections import Counter
from math import ceil
from torch.utils.data import DataLoader, RandomSampler, SequentialSampler

NUM_GROUPS = 9
PER_DEVICE_BS = 2
NUM_GENERATIONS = 8
NUM_EPOCHS = 3
GRAD_ACCUM = 4
SHUFFLE = False
SEED = 42


def collate_identity(items):
    return items


def make_dataloader(epoch: int):
    data = list(range(NUM_GROUPS))
    if SHUFFLE:
        import torch
        generator = torch.Generator()
        generator.manual_seed(SEED + epoch)
        sampler = RandomSampler(data, generator=generator)
    else:
        sampler = SequentialSampler(data)
    return DataLoader(
        data,
        batch_size=PER_DEVICE_BS,
        sampler=sampler,
        drop_last=False,
        collate_fn=collate_identity,
    )


def main():
    all_seen = []
    print("=" * 70)
    print("最终版：标准 DataLoader + 标准 num_train_epochs")
    print("=" * 70)
    print(f"  NUM_GROUPS       = {NUM_GROUPS}")
    print(f"  PER_DEVICE_BS    = {PER_DEVICE_BS}  (单位：group)")
    print(f"  NUM_GENERATIONS  = {NUM_GENERATIONS}  (每个 group 内 response 数)")
    print(f"  NUM_EPOCHS       = {NUM_EPOCHS}")
    print(f"  GRAD_ACCUM       = {GRAD_ACCUM}")
    print(f"  len(dataloader)  = {ceil(NUM_GROUPS / PER_DEVICE_BS)} steps / epoch")
    print()

    for epoch in range(NUM_EPOCHS):
        loader = make_dataloader(epoch)
        epoch_seen = []
        print(f"epoch {epoch}:")
        for step, batch_groups in enumerate(loader):
            expanded_response_rows = len(batch_groups) * NUM_GENERATIONS
            epoch_seen.extend(batch_groups)
            all_seen.extend(batch_groups)
            print(
                f"  step {step}: groups={batch_groups} "
                f"unique_groups={len(set(batch_groups))} "
                f"expanded_rows={expanded_response_rows}"
            )

        cnt = Counter(epoch_seen)
        ok_once = all(v == 1 for v in cnt.values()) and len(cnt) == NUM_GROUPS
        print(f"  覆盖: {'✅ 每个 group 恰好一次' if ok_once else '❌ 覆盖异常'}")
        print()

    total_cnt = Counter(all_seen)
    print("=" * 70)
    print("总计")
    print("=" * 70)
    print(f"  每个 group 出现次数: {dict(sorted(total_cnt.items()))}")
    ok_total = all(total_cnt[i] == NUM_EPOCHS for i in range(NUM_GROUPS))
    print(f"  结论: {'✅ 每个 group 总训练次数 = NUM_EPOCHS' if ok_total else '❌ 总训练次数异常'}")
    print(f"  optimizer steps 约为: {(ceil(NUM_GROUPS / PER_DEVICE_BS) * NUM_EPOCHS) // GRAD_ACCUM}")


if __name__ == "__main__":
    main()
