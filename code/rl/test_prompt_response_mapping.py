"""
测试 prompt-response 对应关系是否正确。

模拟完整的数据流：
  1. Dataset 构建（JSON 序列化 responses/rewards）
  2. RepeatSampler（repeat_count=1, batch_size=8）
  3. DataLoader collate
  4. _generate_and_score_completions 展开逻辑

验证：每个 response 对应的 prompt 必须与原始数据一致。
"""

import json
from collections import defaultdict
from torch.utils.data import DataLoader, Dataset
from trl.trainer.utils import RepeatSampler

# ============================================================
# 构造模拟数据：3 种 layout，每种 2~3 个 group，每组 4 个 response
# ============================================================
NUM_GENERATIONS = 4
GENERATION_BATCH_SIZE = 8

LAYOUTS = ["symmetric_room", "random0", "random1"]
GROUPS = []
for layout in LAYOUTS:
    for seed in range(3):
        group_id = f"{layout}_seed{seed}"
        prompt_msg = [
            {"role": "system", "content": "You are a planner for Overcooked."},
            {"role": "user",   "content": f"Layout: {layout}\nSeed: {seed}\nPlan the actions."},
        ]
        responses = [f"[{layout}] response_{i}_seed{seed}" for i in range(NUM_GENERATIONS)]
        rewards   = [0.1 * (i + 1) for i in range(NUM_GENERATIONS)]
        GROUPS.append({
            "group_id":  group_id,
            "layout":    layout,
            "prompt":    json.dumps(prompt_msg, ensure_ascii=False),
            "responses": json.dumps(responses),   # JSON 序列化，避免 collate 展开
            "rewards":   json.dumps(rewards),
        })

print(f"总 group 数: {len(GROUPS)}")
for g in GROUPS:
    print(f"  {g['group_id']}")

# ============================================================
# 构建 Dataset
# ============================================================
class SimpleDataset(Dataset):
    def __init__(self, data): self.data = data
    def __len__(self): return len(self.data)
    def __getitem__(self, idx): return self.data[idx]

dataset = SimpleDataset(GROUPS)

# ============================================================
# 构建 DataLoader（模拟 TRL 的配置）
# ============================================================
def collate_fn(batch):
    """把 list of dict 转成 dict of list（模拟 HuggingFace Dataset 的 collate）"""
    result = defaultdict(list)
    for item in batch:
        for k, v in item.items():
            result[k].append(v)
    return dict(result)

sampler = RepeatSampler(
    data_source=dataset,
    mini_repeat_count=1,
    batch_size=GENERATION_BATCH_SIZE,
    repeat_count=1,
    shuffle=False,
    seed=42,
)

# DataLoader batch_size = per_device_train_batch_size * steps_per_generation
# 这里简化：per_device_bs=1, steps_per_gen=GENERATION_BATCH_SIZE
dl_batch_size = GENERATION_BATCH_SIZE
dataloader = DataLoader(dataset, batch_size=dl_batch_size, sampler=sampler, collate_fn=collate_fn)

print(f"\nDataLoader len = {len(dataloader)}")

# ============================================================
# 模拟 _generate_and_score_completions 的展开逻辑
# ============================================================
print("\n" + "="*70)
print("验证 prompt-response 对应关系")
print("="*70)

all_ok = True
total_pairs = 0
error_pairs = 0

for batch_idx, inputs in enumerate(dataloader):
    batch_size = len(inputs["group_id"])
    print(f"\n--- Batch {batch_idx} (size={batch_size}) ---")

    # 展开：每个 group 有 NUM_GENERATIONS 个 response
    expanded_pairs = []  # (group_id, layout, prompt_layout, response_text, reward)

    for g_idx in range(batch_size):
        group_id  = inputs["group_id"][g_idx]
        layout    = inputs["layout"][g_idx]
        prompt_str = inputs["prompt"][g_idx]
        responses = json.loads(inputs["responses"][g_idx])
        rewards   = json.loads(inputs["rewards"][g_idx])

        # 从 prompt 中提取 layout（模拟 tokenizer 处理前的验证）
        messages = json.loads(prompt_str)
        user_content = messages[1]["content"]  # user message
        prompt_layout = user_content.split("\n")[0].replace("Layout: ", "")

        for r_idx, (resp, rew) in enumerate(zip(responses, rewards)):
            # 验证：response 中的 layout 标记 == prompt 中的 layout
            resp_layout = resp.split("]")[0].replace("[", "")
            ok = (resp_layout == layout == prompt_layout)
            expanded_pairs.append({
                "group_id":     group_id,
                "layout":       layout,
                "prompt_layout": prompt_layout,
                "resp_layout":  resp_layout,
                "response":     resp,
                "reward":       rew,
                "ok":           ok,
            })
            total_pairs += 1
            if not ok:
                error_pairs += 1
                all_ok = False

    # 打印 batch 内的对应关系
    for p in expanded_pairs:
        flag = "✅" if p["ok"] else "❌ 错误！"
        print(f"  {flag} group={p['group_id']:<30} prompt_layout={p['prompt_layout']:<15} "
              f"resp_layout={p['resp_layout']:<15} reward={p['reward']:.1f}  resp={p['response']}")

# ============================================================
# 汇总
# ============================================================
print("\n" + "="*70)
print("汇总结果")
print("="*70)
print(f"  总 (prompt, response) 对数: {total_pairs}")
print(f"  正确对数: {total_pairs - error_pairs}")
print(f"  错误对数: {error_pairs}")
if all_ok:
    print("\n✅ 所有 prompt-response 对应关系正确！")
else:
    print(f"\n❌ 发现 {error_pairs} 个错误的 prompt-response 对应关系！")

# ============================================================
# 额外验证：shuffle=True 时对应关系是否仍然正确
# ============================================================
print("\n" + "="*70)
print("验证 shuffle=True 时的对应关系")
print("="*70)

sampler_shuffle = RepeatSampler(
    data_source=dataset,
    mini_repeat_count=1,
    batch_size=GENERATION_BATCH_SIZE,
    repeat_count=1,
    shuffle=True,
    seed=42,
)
dataloader_shuffle = DataLoader(dataset, batch_size=dl_batch_size, sampler=sampler_shuffle, collate_fn=collate_fn)

all_ok_shuffle = True
error_shuffle = 0
total_shuffle = 0

for batch_idx, inputs in enumerate(dataloader_shuffle):
    batch_size = len(inputs["group_id"])
    for g_idx in range(batch_size):
        group_id   = inputs["group_id"][g_idx]
        layout     = inputs["layout"][g_idx]
        prompt_str = inputs["prompt"][g_idx]
        responses  = json.loads(inputs["responses"][g_idx])
        rewards    = json.loads(inputs["rewards"][g_idx])

        messages = json.loads(prompt_str)
        user_content = messages[1]["content"]
        prompt_layout = user_content.split("\n")[0].replace("Layout: ", "")

        for resp, rew in zip(responses, rewards):
            resp_layout = resp.split("]")[0].replace("[", "")
            ok = (resp_layout == layout == prompt_layout)
            total_shuffle += 1
            if not ok:
                error_shuffle += 1
                all_ok_shuffle = False
                print(f"  ❌ group={group_id} prompt_layout={prompt_layout} resp_layout={resp_layout}")

if all_ok_shuffle:
    print(f"  ✅ shuffle=True 时所有 {total_shuffle} 对 prompt-response 对应关系正确！")
else:
    print(f"  ❌ shuffle=True 时发现 {error_shuffle} 个错误！")
