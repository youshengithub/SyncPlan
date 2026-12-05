# SyncPlan — 代码

**[English](README.md) · [中文](README.zh-CN.md)**

**SyncPlan: Long-Horizon LLM Coordination with Explicit Synchronization and Adaptive Correction**（AAAI 2027）的参考实现。

**论文：** [arXiv:2608.01652](https://arxiv.org/abs/2608.01652) · **项目主页：** [`../docs/index.html`](../docs/index.html)

用 LLM 搭起来的多智能体流程，往往能顺畅跑几步然后崩掉：每个智能体只看自己那点局部上下文，小的偏差不断累积，
等到计划明显跑偏时已经来不及修。SyncPlan 把共享状态显式化。一个中心协调器在单次规划调用里生成每个智能体的
动作链；执行期间用显式的等待原语和死锁检测维护智能体之间、智能体与环境之间的依赖；一个轻量的计划失效检测器
持续观察剩余计划，一旦假设被推翻就触发重规划。协调器随后先做监督微调，再用带有密集任务进度和结果级执行反馈的
规划导向 RL 训练。

## 目录说明

| 目录 | 内容 |
| --- | --- |
| `syncplan/` | 协调器本体：执行循环、动作链解析、死锁检测、等待评估、Overcooked 适配层、提示词模板，以及 SFT 数据采集入口 `run_distill.py`。 |
| `rl/` | `llm_chain_rl`：GRPO 管线——带 LoRA 热切换的 vLLM 推理、rollout/reward/train 编排器、reward 接口（桩实现与六分量实现）、Gradio 看板。 |
| `training/` | LLaMA-Factory 的 LoRA SFT 脚本、训练配置、论文所用 4939 条 SFT 样本，以及适配器评测脚本。 |
| `launcher/` | 面向"多机共享同一文件系统"场景的 LLaMA-Factory 分布式训练启动器。 |

## 环境要求

- Python 3.10+
- `syncplan/`：`pip install -r syncplan/requirements.txt`，纯 CPU，但需要一个 OpenAI 兼容的 LLM 服务
- `syncplan/` 的 EIA 与绘图工具（可选）：`pip install -r syncplan/requirements-optional.txt`
- `syncplan/` 数据采集（可选）：`pip install gym==0.26.2`，另需 Adaptive-ToM 代码库里的 `overcooked_ai_py`
  与轻量适配层 `overcooked_env`；用 `OVERCOOKED_ROOT` 指向同时包含两者的目录。
- `rl/`：`pip install -r rl/requirements.txt`，需要 GPU、CUDA 12.x、vLLM 与 DeepSpeed
- `training/`：执行 `./install.sh` 用 `uv` 建一个装了 LLaMA-Factory 的虚拟环境

## 配置

`syncplan/configs/overcooked.yaml` 指向 LLM 服务，关键三项：

```yaml
model_name: "gemini/gemini-3.5-flash"
api_key: ""                              # 填你自己的 key
api_base_url: "http://localhost:8000/v1"
```

`api_key` 故意留空：仓库不附带任何凭据。

## 流程

### 1. 采集 SFT 数据

```bash
cd syncplan
python run_distill.py --layout symmetric_room --num_episodes 3000 --output_dir ../runs/sft
```

`--layout` 取 `simple`、`symmetric_room`、`forced_coordination` 之一。脚本跑对局，只保留动作链通过校验的样本，
输出 sharegpt 格式的 JSONL。用同一个 `--output_dir` 重跑会断点续采，只补差额。

> 这一步依赖 Overcooked 模拟器。`training/data/overcooked_sft.jsonl` 已包含论文所用 4939 条样本，
> 只想训练的话可以直接跳到第 2 步。

### 2. LoRA 监督微调

```bash
cd training
./install.sh                 # 首次执行，建 .venv
./train.sh                   # GPU=0 ./train.sh 可换卡
```

`data/overcooked_sft.jsonl`（4939 条）就是 SFT 数据集，超参在
`overcooked_qwen25_7b_lora_4card.yaml`：LoRA r=32、α=64、dropout 0.05、lr 1e-4 cosine、batch 2 × accum 8、3 个 epoch。

### 3. 规划导向的强化学习

```bash
cd rl
pip install -r requirements.txt && pip install -e .
# 改 config.yaml：shared_root / base_model_path / lora_init_path / 端口
python3 -m llm_chain_rl.inference           # 带 --enable-lora 的 vLLM 服务
python3 -m llm_chain_rl.orchestrator.main   # rollout → reward → train → 热切换 闭环
```

`llm_chain_rl.reward.real_calculator` 实现了论文用的六分量奖励（完成度、效率、死锁、重规划频率、态势、格式合规），
权重在 `RewardHyperParams` 里。`calculator.py` 中的桩实现返回全零，只用于打通整条管线。

### 4. 评测

```bash
bash syncplan/eia/offline_evaluator/run.sh <experiment_dir> [--max_episodes N]
```

逐步评估每个智能体的动作链可行性，并把结果转成可训练的张量。

## 路径

所有与集群相关的路径已替换为 `/path/to/...`。跑任何涉及模型、权重、共享存储的步骤之前，先全局搜索这个字符串
并改成你自己的路径。

## 说明与局限

- `real_calculator.py` 的奖励权重是论文报告结果所用的那一组；换环境或换动作空间请重新调。
- `rl/` 要求 vLLM 开启 `--enable-lora`，显存需同时容纳基座模型与适配器。
- `launcher/` 假设节点间 SSH 可达且共享文件系统，这两点都跟具体集群有关。
- 代码在 Linux 上开发，Overcooked 适配层与启动脚本依赖 POSIX shell。

## 引用

```bibtex
@inproceedings{you2027syncplan,
  title     = {SyncPlan: Long-Horizon LLM Coordination with Explicit Synchronization and Adaptive Correction},
  author    = {You, Shen and Zhu, Xiaoming and Weng, Weining and Mei, Hefei and Wang, Weixuan and Li, Zhongshen
               and Li, Zeji and Wang, Ye-Wen and Liao, Zijun and Zhuo, Juchao and Wei, Yang and Qiu, Fuhao
               and Li, Siqin and Lian, Zhenjie and Gong, Danei and Ji, Junkai and Li, Xiangtao and Lin, Qiuzhen
               and Wang, Liang and Wong, Ka-Chun},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## 许可证

MIT，见 [LICENSE](LICENSE)。
