# SyncPlan — Code

**[English](README.md) · [中文](README.zh-CN.md)**

Reference implementation for **SyncPlan: Long-Horizon LLM Coordination with Explicit Synchronization and Adaptive
Correction** (AAAI 2027).

**Paper:** [arXiv:2608.01652](https://arxiv.org/abs/2608.01652) · **Project page:** [`../docs/index.html`](../docs/index.html)

An LLM multi-agent pipeline usually works for a few steps and then falls apart: each agent conditions on its own
local context, small deviations accumulate, and by the time the plan is visibly wrong it is too late to repair it.
SyncPlan makes the shared state explicit. A centralised coordinator emits per-agent action chains in a single
planning call; during execution, explicit wait primitives and deadlock detection enforce inter-agent and
agent–environment dependencies; a lightweight Plan Staleness Detector watches the remaining plan and triggers
replanning when its assumptions are invalidated. The coordinator is then trained with supervised fine-tuning
followed by planning-oriented RL with dense task progress and outcome-level execution feedback.

## Contents

| Directory | What it is |
| --- | --- |
| `syncplan/` | The coordinator: execution loop, chain parser, deadlock detector, wait evaluator, Overcooked adapter, prompt templates, and `run_distill.py`, the SFT data collection entry. |
| `rl/` | `llm_chain_rl`: the GRPO pipeline — vLLM inference with LoRA hot-swap, rollout/reward/train orchestrator, reward interfaces (stub plus the six-component implementation), and a Gradio dashboard. |
| `training/` | LLaMA-Factory LoRA SFT scripts, training config, the 4.9 K-sample SFT set used for the reported runs, and adapter evaluation scripts. |
| `launcher/` | A distributed launcher that drives LLaMA-Factory training across machines sharing one filesystem. |

## Requirements

- Python 3.10+
- `syncplan/`: `pip install -r syncplan/requirements.txt` — CPU only, but needs an OpenAI-compatible LLM endpoint
- `syncplan/` EIA and figure tooling (optional): `pip install -r syncplan/requirements-optional.txt`
- `syncplan/` data collection (optional): `pip install gym==0.26.2`, plus `overcooked_ai_py` and the thin
  `overcooked_env` adapter that ship with the Adaptive-ToM codebase. Point `OVERCOOKED_ROOT` at the directory
  that contains both packages.
- `rl/`: `pip install -r rl/requirements.txt` — GPU, CUDA 12.x, vLLM and DeepSpeed
- `training/`: `./install.sh` builds a `uv` virtualenv with LLaMA-Factory

## Configuration

`syncplan/configs/overcooked.yaml` points at the LLM endpoint. Three fields matter:

```yaml
model_name: "gemini/gemini-3.5-flash"
api_key: ""                              # set your own key
api_base_url: "http://localhost:8000/v1"
```

`api_key` ships empty on purpose: no credentials are distributed with this repository.

## Pipeline

### 1. Collect SFT data

```bash
cd syncplan
python run_distill.py --layout symmetric_room --num_episodes 3000 --output_dir ../runs/sft
```

`--layout` is one of `simple`, `symmetric_room`, `forced_coordination`. The script runs episodes, keeps only those
whose action chains pass validation, and writes sharegpt-format JSONL. Re-running with the same `--output_dir`
resumes and only fills the shortfall.

> This step needs the Overcooked simulator. `training/data/overcooked_sft.jsonl` already contains the 4,939
> samples used for the reported runs, so if you only want to train you can skip straight to step 2.

### 2. LoRA supervised fine-tuning

```bash
cd training
./install.sh                 # one-off, builds .venv
./train.sh                   # GPU=0 ./train.sh to pick another device
```

`data/overcooked_sft.jsonl` (4,939 samples) is the SFT set and
`overcooked_qwen25_7b_lora_4card.yaml` holds the hyper-parameters — LoRA r=32, α=64, dropout 0.05, lr 1e-4 cosine,
batch 2 × accum 8, 3 epochs.

### 3. Planning-oriented RL

```bash
cd rl
pip install -r requirements.txt && pip install -e .
# edit config.yaml: shared_root, base_model_path, lora_init_path, ports
python3 -m llm_chain_rl.inference           # vLLM server with --enable-lora
python3 -m llm_chain_rl.orchestrator.main   # rollout → reward → train → hot-swap loop
```

`llm_chain_rl.reward.real_calculator` implements the six-component reward used in the paper (completion,
efficiency, deadlock, replan frequency, tactical advantage, schema compliance); weights live in
`RewardHyperParams`. The stub in `calculator.py` returns zeros and only exercises the pipeline end to end.

### 4. Evaluation

```bash
bash syncplan/eia/offline_evaluator/run.sh <experiment_dir> [--max_episodes N]
```

Scores each step's per-agent chain for feasibility and converts the result into training-ready tensors.

## Paths

Every cluster-specific path has been replaced with `/path/to/...`. Search for that string and point it at your own
filesystem before running anything that touches models, checkpoints or shared storage.

## Notes and limitations

- Reward weights in `real_calculator.py` are the ones used for the reported runs; retune them if you change the
  environment or the action space.
- `rl/` expects vLLM with `--enable-lora`, so it needs enough GPU memory for the base model plus adapters.
- `launcher/` assumes SSH reachability between nodes and a shared filesystem; both are environment-specific.
- The code was developed on Linux; the Overcooked adapter and launcher scripts assume a POSIX shell.

## Citation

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

## License

MIT — see [LICENSE](LICENSE).
