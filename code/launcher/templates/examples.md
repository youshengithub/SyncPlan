# 投递命令样例

> 假设当前默认节点拓扑：`gpu2`~`gpu8`（共 7 节点，master=`gpu4`）
> 启动器根目录：`/path/to/dist_launcher`

---

## ── 原有 HoK VLA SFT 样例 ──────────────────────────────────────────────

## 1. Qwen3.5-4B + LoRA + 4 节点

```bash
bash scripts/submit_job.sh \
     templates/qwen3_5-4B_lora_4nodes_template.yaml \
     --wandb-project hok_vla_sft \
     --wandb-name qwen35_4b_lora_v1
```

---

## 2. 强制 socket fallback（排查 RDMA 问题）

```bash
bash scripts/submit_job.sh \
     templates/qwen3_5-4B_lora_4nodes_template.yaml \
     --force-socket
```

---

## 3. 离线 W&B（无外网）

```bash
bash scripts/submit_job.sh \
     templates/qwen3_5-4B_lora_4nodes_template.yaml \
     --wandb-mode offline
```

---

## ── Overcooked SFT 系列 ─────────────────────────────────────────────────

> 所有 overcooked 模板共用：
> - `dataset_dir`: `/path/to/data/sft_dataset/overcooked`
> - `dataset`: `overcooked_simple,overcooked_symmetric_room`
> - 模型路径: `/path/to/models/<ModelName>`

---

## 4. Qwen2.5-0.5B + LoRA（单机冒烟 → 多节点）

```bash
# 单机冒烟
bash scripts/submit_job.sh templates/overcooked_qwen25_0.5b_lora.yaml \
     --nnodes 1 --nodes gpu4 \
     --wandb-project overcooked_sft \
     --wandb-name qwen25_0.5b_lora_smoke

# 正式训练（4 节点）
bash scripts/submit_job.sh templates/overcooked_qwen25_0.5b_lora.yaml \
     --nnodes 4 \
     --wandb-project overcooked_sft \
     --wandb-name qwen25_0.5b_lora_v1
```

---

## 5. Qwen2.5-1.5B + LoRA

```bash
# 单机冒烟
bash scripts/submit_job.sh templates/overcooked_qwen25_1.5b_lora.yaml \
     --nnodes 1 --nodes gpu4 \
     --wandb-project overcooked_sft \
     --wandb-name qwen25_1.5b_lora_smoke

# 正式训练（4 节点）
bash scripts/submit_job.sh templates/overcooked_qwen25_1.5b_lora.yaml \
     --nnodes 4 \
     --wandb-project overcooked_sft \
     --wandb-name qwen25_1.5b_lora_v1
```

---

## 6. Qwen2.5-3B + LoRA

```bash
# 单机冒烟
bash scripts/submit_job.sh templates/overcooked_qwen25_3b_lora.yaml \
     --nnodes 1 --nodes gpu4 \
     --wandb-project overcooked_sft \
     --wandb-name qwen25_3b_lora_smoke

# 正式训练（4 节点）
bash scripts/submit_job.sh templates/overcooked_qwen25_3b_lora.yaml \
     --nnodes 4 \
     --wandb-project overcooked_sft \
     --wandb-name qwen25_3b_lora_v1
```

---

## 7. Qwen2.5-7B + LoRA

```bash
# 单机冒烟
bash scripts/submit_job.sh templates/overcooked_qwen25_7b_lora.yaml \
     --nnodes 1 --nodes gpu4 \
     --wandb-project overcooked_sft \
     --wandb-name qwen25_7b_lora_smoke

# 正式训练（4 节点）
bash scripts/submit_job.sh templates/overcooked_qwen25_7b_lora.yaml \
     --nnodes 4 \
     --wandb-project overcooked_sft \
     --wandb-name qwen25_7b_lora_v1
```

---

## 8. Qwen2.5-14B + LoRA（建议 ≥2 节点）

```bash
# 单机冒烟
bash scripts/submit_job.sh templates/overcooked_qwen25_14b_lora.yaml \
     --nnodes 1 --nodes gpu4 \
     --wandb-project overcooked_sft \
     --wandb-name qwen25_14b_lora_smoke

# 正式训练（4 节点）
bash scripts/submit_job.sh templates/overcooked_qwen25_14b_lora.yaml \
     --nnodes 4 \
     --wandb-project overcooked_sft \
     --wandb-name qwen25_14b_lora_v1
```

---

## 9. Qwen2.5-32B + LoRA（强烈建议 ≥4 节点 + ZeRO-3）

```bash
# 单机冒烟（显存紧张，建议先跑 1 step 验证）
bash scripts/submit_job.sh templates/overcooked_qwen25_32b_lora.yaml \
     --nnodes 1 --nodes gpu4 \
     --wandb-project overcooked_sft \
     --wandb-name qwen25_32b_lora_smoke

# 正式训练（4 节点，ZeRO-3 分片）
bash scripts/submit_job.sh templates/overcooked_qwen25_32b_lora.yaml \
     --nnodes 4 \
     --wandb-project overcooked_sft \
     --wandb-name qwen25_32b_lora_v1

# 全量 7 节点（最大吞吐）
bash scripts/submit_job.sh templates/overcooked_qwen25_32b_lora.yaml \
     --nnodes 7 \
     --wandb-project overcooked_sft \
     --wandb-name qwen25_32b_lora_7nodes_v1
```

---

## 10. Llama-3.2-1B + LoRA

```bash
# 单机冒烟
bash scripts/submit_job.sh templates/overcooked_llama32_1b_lora.yaml \
     --nnodes 1 --nodes gpu4 \
     --wandb-project overcooked_sft \
     --wandb-name llama32_1b_lora_smoke

# 正式训练（4 节点）
bash scripts/submit_job.sh templates/overcooked_llama32_1b_lora.yaml \
     --nnodes 4 \
     --wandb-project overcooked_sft \
     --wandb-name llama32_1b_lora_v1
```

---

## 11. Llama-3.2-3B + LoRA

```bash
# 单机冒烟
bash scripts/submit_job.sh templates/overcooked_llama32_3b_lora.yaml \
     --nnodes 1 --nodes gpu4 \
     --wandb-project overcooked_sft \
     --wandb-name llama32_3b_lora_smoke

# 正式训练（4 节点）
bash scripts/submit_job.sh templates/overcooked_llama32_3b_lora.yaml \
     --nnodes 4 \
     --wandb-project overcooked_sft \
     --wandb-name llama32_3b_lora_v1
```

---

## 12. Llama-3.1-8B + LoRA

```bash
# 单机冒烟
bash scripts/submit_job.sh templates/overcooked_llama31_8b_lora.yaml \
     --nnodes 1 --nodes gpu4 \
     --wandb-project overcooked_sft \
     --wandb-name llama31_8b_lora_smoke

# 正式训练（4 节点）
bash scripts/submit_job.sh templates/overcooked_llama31_8b_lora.yaml \
     --nnodes 4 \
     --wandb-project overcooked_sft \
     --wandb-name llama31_8b_lora_v1
```

---

## ── 通用技巧 ────────────────────────────────────────────────────────────

### 精选子集节点（不改 nodes.json）

```bash
bash scripts/submit_job.sh templates/overcooked_qwen25_7b_lora.yaml \
     --nodes gpu2,gpu3,gpu4,gpu5 \
     --wandb-name qwen25_7b_lora_4nodes_custom
```

### 追加额外环境变量（如大模型 NCCL 调优）

```bash
bash scripts/submit_job.sh templates/overcooked_qwen25_32b_lora.yaml \
     --nnodes 4 \
     --extra-env "TORCH_NCCL_AVOID_RECORD_STREAMS=1,NCCL_DEBUG=WARN" \
     --wandb-name qwen25_32b_lora_nccl_tuned
```

### 跟踪训练日志

```bash
# 查看 master 节点日志
bash scripts/tail_log.sh <job_id>

# 查看指定节点日志
bash scripts/tail_log.sh <job_id> gpu3
```

### 停止任务

```bash
bash scripts/stop_job.sh <job_id>
```

---

## ── HoK SFT 系列 ────────────────────────────────────────────────────────

> 所有 hok 模板共用：
> - `dataset_dir`: `/path/to/data/sft_dataset/hok`
> - `dataset`: `hok_sft`
> - 模型路径: `/path/to/models/<ModelName>`

---

## 13. Qwen2.5-0.5B + LoRA（HoK）

```bash
# 单机冒烟
bash scripts/submit_job.sh templates/hok_qwen25_0.5b_lora.yaml \
     --nnodes 1 --nodes gpu4 \
     --wandb-project hok_sft \
     --wandb-name qwen25_0.5b_lora_smoke

# 正式训练（4 节点）
bash scripts/submit_job.sh templates/hok_qwen25_0.5b_lora.yaml \
     --nnodes 4 \
     --wandb-project hok_sft \
     --wandb-name qwen25_0.5b_lora_v1
```

---

## 14. Qwen2.5-1.5B + LoRA（HoK）

```bash
# 单机冒烟
bash scripts/submit_job.sh templates/hok_qwen25_1.5b_lora.yaml \
     --nnodes 1 --nodes gpu4 \
     --wandb-project hok_sft \
     --wandb-name qwen25_1.5b_lora_smoke

# 正式训练（4 节点）
bash scripts/submit_job.sh templates/hok_qwen25_1.5b_lora.yaml \
     --nnodes 4 \
     --wandb-project hok_sft \
     --wandb-name qwen25_1.5b_lora_v1
```

---

## 15. Qwen2.5-3B + LoRA（HoK）

```bash
# 单机冒烟
bash scripts/submit_job.sh templates/hok_qwen25_3b_lora.yaml \
     --nnodes 1 --nodes gpu4 \
     --wandb-project hok_sft \
     --wandb-name qwen25_3b_lora_smoke

# 正式训练（4 节点）
bash scripts/submit_job.sh templates/hok_qwen25_3b_lora.yaml \
     --nnodes 4 \
     --wandb-project hok_sft \
     --wandb-name qwen25_3b_lora_v1
```

---

## 16. Qwen2.5-7B + LoRA（HoK）

```bash
# 单机冒烟
bash scripts/submit_job.sh templates/hok_qwen25_7b_lora.yaml \
     --nnodes 1 --nodes gpu4 \
     --wandb-project hok_sft \
     --wandb-name qwen25_7b_lora_smoke

# 正式训练（4 节点）
bash scripts/submit_job.sh templates/hok_qwen25_7b_lora.yaml \
     --nnodes 4 \
     --wandb-project hok_sft \
     --wandb-name qwen25_7b_lora_v1
```

---

## 17. Qwen2.5-14B + LoRA（HoK，建议 ≥2 节点）

```bash
# 单机冒烟
bash scripts/submit_job.sh templates/hok_qwen25_14b_lora.yaml \
     --nnodes 1 --nodes gpu4 \
     --wandb-project hok_sft \
     --wandb-name qwen25_14b_lora_smoke

# 正式训练（4 节点）
bash scripts/submit_job.sh templates/hok_qwen25_14b_lora.yaml \
     --nnodes 4 \
     --wandb-project hok_sft \
     --wandb-name qwen25_14b_lora_v1
```

---

## 18. Qwen2.5-32B + LoRA（HoK，强烈建议 ≥4 节点）

```bash
# 单机冒烟（显存紧张，建议先跑 1 step 验证）
bash scripts/submit_job.sh templates/hok_qwen25_32b_lora.yaml \
     --nnodes 1 --nodes gpu4 \
     --wandb-project hok_sft \
     --wandb-name qwen25_32b_lora_smoke

# 正式训练（4 节点）
bash scripts/submit_job.sh templates/hok_qwen25_32b_lora.yaml \
     --nnodes 4 \
     --wandb-project hok_sft \
     --wandb-name qwen25_32b_lora_v1

# 全量 7 节点（最大吞吐）
bash scripts/submit_job.sh templates/hok_qwen25_32b_lora.yaml \
     --nnodes 7 \
     --wandb-project hok_sft \
     --wandb-name qwen25_32b_lora_7nodes_v1
```

---

## 19. Llama-3.2-1B + LoRA（HoK）

```bash
# 单机冒烟
bash scripts/submit_job.sh templates/hok_llama32_1b_lora.yaml \
     --nnodes 1 --nodes gpu4 \
     --wandb-project hok_sft \
     --wandb-name llama32_1b_lora_smoke

# 正式训练（4 节点）
bash scripts/submit_job.sh templates/hok_llama32_1b_lora.yaml \
     --nnodes 4 \
     --wandb-project hok_sft \
     --wandb-name llama32_1b_lora_v1
```

---

## 20. Llama-3.2-3B + LoRA（HoK）

```bash
# 单机冒烟
bash scripts/submit_job.sh templates/hok_llama32_3b_lora.yaml \
     --nnodes 1 --nodes gpu4 \
     --wandb-project hok_sft \
     --wandb-name llama32_3b_lora_smoke

# 正式训练（4 节点）
bash scripts/submit_job.sh templates/hok_llama32_3b_lora.yaml \
     --nnodes 4 \
     --wandb-project hok_sft \
     --wandb-name llama32_3b_lora_v1
```

---

## 21. Llama-3.1-8B + LoRA（HoK）

```bash
# 单机冒烟
bash scripts/submit_job.sh templates/hok_llama31_8b_lora.yaml \
     --nnodes 1 --nodes gpu4 \
     --wandb-project hok_sft \
     --wandb-name llama31_8b_lora_smoke

# 正式训练（4 节点）
bash scripts/submit_job.sh templates/hok_llama31_8b_lora.yaml \
     --nnodes 4 \
     --wandb-project hok_sft \
     --wandb-name llama31_8b_lora_v1
```
