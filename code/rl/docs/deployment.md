# 部署文档 — 在 GPU 集群上跑通 llm_chain_rl

> 本期为骨架版：完整闭环依赖若干占位接口（详见 [`interfaces.md`](interfaces.md)），
> 这些占位需要后续填充才能"真正跑通"，本文档将明确标注。
>
> 相关需求：需求 12。

## 0. 总览

```
[node1 主节点 29.77.192.17]         [node2/3/4 Worker 节点]
Orchestrator + Worker Agent          Worker Agent + Inference Server
    │                                    │
    ├── HTTP POST /tasks/submit ────────►│  接收 rollout 任务
    ├── HTTP GET  /tasks/{id}/status ───►│  查询任务状态
    └── HTTP POST /tasks/{id}/cancel ──►│  取消任务

共享盘: /path/to/workspace/（所有节点可读写）
```

闭环：Rollout → Reward → Train → HotSwap → Rollout ...

### 节点配置

| 节点            | IP            | 角色                                    | GPU    |
| --------------- | ------------- | --------------------------------------- | ------ |
| node1（主节点） | 29.77.192.17  | Orchestrator + Worker Agent + Inference | 8×H20 |
| node2           | 29.77.193.174 | Worker Agent + Inference Server         | 8×H20 |
| node3           | 29.77.213.174 | Worker Agent + Inference Server         | 8×H20 |
| node4           | 29.77.192.90  | Worker Agent + Inference Server         | 8×H20 |

### 模型路径

| 项目                      | 路径                                                                      | 说明                                          |
| ------------------------- | ------------------------------------------------------------------------- | --------------------------------------------- |
| Base 模型                 | `/path/to/models/Qwen2.5-7B-Instruct`                     | 原始预训练模型                                |
| 合并模型（训练用）        | `/path/to/workspace/runs/sftv3_merged_qwen25_7b`            | LoRA 合并后的完整模型，作为 GRPO 训练初始权重 |
| 预训练 LoRA（仅推理热更） | `/path/to/workspace/runs/sftv3_lora_qwen25_7b_rule_based_full` | vLLM`--enable-lora` 推理用                  |
| RL 训练输出               | `/path/to/workspace/runs/<run_id>/`                         | 训练产物目录                                  |
| 共享数据盘                | `/path/to/workspace`                                        | 所有节点可读写                                |

> **重要**：自研 GRPO 训练使用 LoRA（peft）方式，基于合并模型添加 LoRA adapter 进行训练，训练产物为 LoRA adapter 目录。

## 1. 环境要求

| 项       | 要求                                                |
| -------- | --------------------------------------------------- |
| 共享盘根 | `/path/to/workspace/`，所有节点可读写 |
| GPU 机型 | 每台 8× H20                                        |
| Python   | 3.10+                                               |
| CUDA     | 12.x（与 vLLM / torch pin 版本一致）                |
| 系统包   | gcc, git, rsync, tmux/systemd                       |

> 本期未填项：hostname 白名单（详见 [`interfaces.md`](interfaces.md) 第 8 节），需运维提供实际值后填入 `LLM_CHAIN_RL_HOSTNAME_WHITELIST`。

## 2. 代码同步

### 2.1 自动部署（推荐）

使用共享盘上的部署脚本一键部署所有代码和依赖：

```bash
python3 /path/to/workspace/deploy_planner.py
```

该脚本会自动完成：

- 克隆/更新 4 个 Git 仓库到 `/path/to/workspace/`：
  - `llm_planner`（sean 分支）
  - `llm_chain_rl`（master 分支）
  - `IPC`（master 分支）
  - `Full_rule_generate`（master 分支）— RuleGeneratePlanner 所需的规则生成模块
- 解压 AI Manager 和 Simulator
- 编译 protobuf
- 安装 Python 依赖（含 `fuzzywuzzy`、`python-Levenshtein`）
- 启动 AI Manager

### 2.2 手动同步（仅同步代码到共享盘）

由用户在每次部署前手动执行（Orchestrator 不自动同步代码）：

```bash
SHARED_ROOT=/path/to/workspace
rsync -av --delete \
  /path/to/workspace/llm_chain_rl/ \
  ${SHARED_ROOT}/code/llm_chain_rl/

rsync -av --delete \
  /path/to/workspace/llm_planner/ \
  ${SHARED_ROOT}/code/llm_planner/
```

## 3. Python 环境安装

```bash
SHARED_ROOT=/path/to/workspace
cd ${SHARED_ROOT}/code/llm_chain_rl
pip install -r requirements.txt
pip install -e .

# flash-attn 需要单独安装（编译安装，需要 CUDA 环境）
pip install flash-attn --no-build-isolation

# RuleGeneratePlanner 模式所需的额外依赖
pip install fuzzywuzzy python-Levenshtein

pip install torch==2.4.0 --index-url https://download.pytorch.org/whl/cu121 --force-reinstall --no-deps
```

> **版本约束说明**：
>
> - `requirements.txt` 已钉死关键依赖版本
> - transformers 必须为 4.45.2（高版本与 vllm 0.6.3 不兼容） #pip install transformers==4.45.2, vllm==0.6.3
> - flash-attn 为 Qwen2.5 模型必需依赖
> - `fuzzywuzzy` + `python-Levenshtein`：`config_ipc.py` 加载时需要，缺失会导致回退到原版 Planner（日志提示 `No module named 'fuzzywuzzy', using original Planner`）

## 4. Worker Agent 启动（每台节点）

**必须在 Orchestrator 启动前，在所有节点上启动 Worker Agent。**

Worker Agent 启动后会**自动注册**到共享盘的 `node_registry.json` 文件中，Orchestrator 会自动发现所有已注册的节点。因此**你只需要配置主节点 IP**（`MASTER_NODE`），无需手动维护节点列表。

```bash
# 在每台节点上执行（node1/node2/node3/node4）
cd /path/to/workspace/llm_chain_rl/

# 方式一：使用启动脚本
# 默认 rollout_real：调用 auto_generate_v103.py 跑整局采样。
bash scripts/start_worker_agent.sh 8090 0,1,2,3,4,5,6,7 80

# 如需使用 abs-grpo rollout：从已有 abs 池随机采事件、多 generation rollout，直接产出 grpo_data.jsonl。
# 推荐把 rollout_module / abs_grpo_* / rule_gen_llm_* 写入 config.yaml；环境变量仍可覆盖。
# bash scripts/start_worker_agent.sh 8091 0,1,2,3,4,5,6,7 80

# 方式二：直接运行
nohup python3 -m llm_chain_rl.worker.agent \
    --port 8090 \
    --gpu-ids 0,1,2,3,4,5,6,7 \
    --max-concurrent 80 \
    --shared-root /path/to/workspace \
    > /path/to/workspace/logs/worker_agent_$(hostname).log 2>&1 &
```

验证 Agent 是否正常运行：

```bash
curl http://localhost:8090/health
# 应返回 JSON：{"hostname":"...","gpu_available":8,...}
```

验证节点注册是否成功：

```bash
cat /path/to/workspace/node_registry.json
# 应显示所有已启动 Agent 的节点信息
```

### 节点管理说明

| 操作         | 方式                                                |
| ------------ | --------------------------------------------------- |
| 添加节点     | 在新节点上启动 Worker Agent，自动注册               |
| 移除节点     | 停止该节点的 Worker Agent，5 分钟后心跳超时自动下线 |
| 查看在线节点 | `cat ${SHARED_ROOT}/node_registry.json`           |
| 设置主节点   | `export LLM_CHAIN_RL_MASTER_NODE=<主节点IP>`      |

```

## 5. Inference Server 启动（每台节点）

```bash
# 在每台节点上启动 vLLM 推理服务  
bash /path/to/workspace/llm_chain_rl/scripts/start_inference_server.sh
or


export VLLM_ALLOW_RUNTIME_LORA_UPDATING=true 
CUDA_VISIBLE_DEVICES=0,1,2,3 vllm serve "/path/to/workspace/models/Qwen2.5-7B-Instruct"   --served-model-name "qwen2.5-7b"   --tensor-parallel-size 4   --port 8000   --max-model-len 9684   --max-num-seqs 128   --gpu-memory-utilization 0.9   --dtype bfloat16   --trust-remote-code   --enable-lora   --max-lora-rank 64   --max-loras 2   --max-cpu-loras 4   --disable-custom-all-reduce   --lora-modules rl_adapter=/path/to/workspace/models/sftv3_lora_qwen25_7b_rule_based_full   --chat-template /path/to/workspace/models/sftv3_lora_qwen25_7b_rule_based_full/chat_template.jinja
```

`inference_endpoints.json` 路径：`${SHARED_ROOT}/inference_endpoints.json`。

热加载由 `VLLMHotSwapClient` 自动调用 `POST /v1/load_lora_adapter` 接口完成。

## 6. Endpoint Publisher 启动

启动顺序：**Worker Agent → Inference Server → EndpointPublisher → Orchestrator**。

```bash
# 在主节点（node1）启动 publisher 长循环服务
# 方式1（推荐）：从 node_registry.json 自动发现 endpoints
python3 -m llm_chain_rl.inference \
    --from-registry \
    --endpoints-file /path/to/workspace/inference_endpoints.json \
    --probe-interval 10

# 方式2：手动指定 endpoints
python -m llm_chain_rl.inference \
    --endpoints "http://29.77.192.17:8000,http://29.77.193.174:8000,http://29.77.213.174:8000,http://29.77.192.90:8000" \
    --endpoints-file /path/to/workspace/inference_endpoints.json \
    --probe-interval 10
```

> **说明**：`--from-registry` 模式会自动读取共享盘上的 `node_registry.json`（由 Worker Agent 心跳维护），
> 提取所有在线节点 IP，以默认端口 8000 构造 vLLM endpoint URL。无需手动维护 IP 列表。
> 可通过 `--vllm-port` 指定非默认的 vLLM 端口。

Publisher 会周期性探活所有 vLLM 实例的 `/health` 端点，自动维护健康端点列表。

## 6.1 Single Node Loop（单机闭环训练）

单机模式下，一个脚本完成 Collect → Train → HotSwap 的完整循环：

```bash
bash scripts/single_node_loop.sh \
    --run-id rl_v14 --total-iters 100 \
    --hotswap \
    --init-from-prev \
    --initial-adapter  /path/to/workspace/runs/single_node_loop/rl_v5/iter_0001/adapter \
    --events 40 --generations 10 \
    --event-workers 10 \
    --epochs 1 --batch-size 1 --grad-accum 2 \
    --run-root /path/to/workspace/runs
    #--script-target off #
    #-debug-mode off
```

**关键参数说明：**

| 参数                | 默认值  | 说明                                                          |
| ------------------- | ------- | ------------------------------------------------------------- |
| `--events`        | 10      | 每轮采集的事件组数（不同 prompt）                             |
| `--generations`   | 10      | 每个事件并行生成的 chain 数（同 prompt 不同 response）        |
| `--event-workers` | 1       | 同时并发跑多少个事件 worker（每个 worker 串行 probe+rollout） |
| `--kl-beta`       | 0.05    | KL 惩罚系数（使用 Schulman k3 estimator，保证 KL≥0）         |
| `--clip-eps`      | 0.2     | PPO clip 范围                                                 |
| `--lr`            | 5e-6    | 学习率（cosine 衰减）                                         |
| `--train-gpus`    | 4,5,6,7 | 训练用 GPU                                                    |

**速度估算（以 Gank 事件为例）：**

| 配置                         | 数据量 | Collect 耗时 | Train 耗时 | 单轮总计 |
| ---------------------------- | ------ | ------------ | ---------- | -------- |
| events=10, gen=40, workers=1 | 400 条 | ~17 分钟     | ~4 分钟    | ~21 分钟 |
| events=40, gen=10, workers=1 | 400 条 | ~55 分钟     | ~4 分钟    | ~60 分钟 |
| events=40, gen=10, workers=4 | 400 条 | ~15 分钟     | ~4 分钟    | ~19 分钟 |

> **提示**：增加 `--event-workers` 可以显著加速 collect 阶段（线性加速），但需要确保
> 端口不冲突（每个 worker 占用 proxy-port-base + worker_id × 100 的端口段）。
> 推荐 `--event-workers 4`，兼顾速度和系统资源。

## 7. Orchestrator 启动（仅主节点）

### 7.1 正常闭环：Rollout → Reward → Train → HotSwap

```bash
# 方式一：使用启动脚本（推荐；会从 node_registry.json 自动读取 host/port/gpu_ids）
bash scripts/start_orchestrator.sh \
    --run-id 06011042 \
    --episodes-per-iter 1 \
    --total-iters 10

# 方式二：直接运行（同样会优先读取 node_registry.json）
cd /path/to/workspace/llm_chain_rl

python3 -m llm_chain_rl.orchestrator.main \
    --run-id my_grpo_run \
    --total-iters 10 \
    --episodes-per-iter 32 \
    --actor-checkpoint /path/to/workspace/runs/sftv3_merged_qwen25_7b
```

结束：

```bash
bash scripts/stop_training.sh --force
```

### 7.2 仅训练：跳过 Rollout / Reward，直接使用已有 `grpo_data.jsonl`

```bash
# 方式一：使用启动脚本
bash scripts/start_orchestrator.sh \
    --run-id test_train_only \
    --total-iters 1 \
    --skip-to-train /path/to/workspace/runs/05282135/iter_0000/reward/grpo_data.jsonl

# 方式二：直接运行
cd /path/to/workspace/llm_chain_rl

python3 -m llm_chain_rl.orchestrator.main \
    --run-id test_train_only \
    --total-iters 1 \
    --skip-to-train /path/to/workspace/runs/05282135/iter_0000/reward/grpo_data.jsonl
```

> **注意**：不再需要手动指定 `--gpu-plan`。`scripts/start_orchestrator.sh` 会自动从共享盘的 `node_registry.json` 中读取已注册节点的 `host`、`port` 与 `gpu_ids`，生成 `host:port:gpu_range` 格式的 GPU Plan。你只需确保各节点的 Worker Agent 已启动并注册成功。
>
> 如需指定主节点 IP（默认为 `29.77.192.17`）：
>
> ```bash
> export LLM_CHAIN_RL_MASTER_NODE=29.77.192.17
> ```

Orchestrator 会自动：

1. 通过 `HTTPLauncherBackend` 向各节点 Worker Agent 下发 rollout 任务
2. 轮询任务状态直到满足 reward 条件
3. 执行 reward 计算 → GRPO 训练 → LoRA 热加载
4. 循环进入下一个 iteration

中断后恢复：

```bash
python -m llm_chain_rl.orchestrator.main \
  --run-id my_grpo_run \
  --total-iters 10 \
  --resume
```

### 环境变量配置

| 环境变量                                 | 默认值                                                         | 说明                                        |
| ---------------------------------------- | -------------------------------------------------------------- | ------------------------------------------- |
| `LLM_CHAIN_RL_SHARED_ROOT`             | `/path/to/workspace`                             | 共享盘根路径                                |
| `LLM_CHAIN_RL_MASTER_NODE`             | `29.77.192.17`                                               | **主节点 IP（只需设置这一个）**       |
| `LLM_CHAIN_RL_GPU_PLAN`                | 四节点全 GPU                                                   | GPU plan 配置（fallback，优先使用自动注册） |
| `LLM_CHAIN_RL_BASE_MODEL_PATH`         | `/path/to/models/Qwen2.5-7B-Instruct`          | Base 模型路径                               |
| `LLM_CHAIN_RL_LORA_INIT_PATH`          | `/path/to/workspace/runs/sftv3_merged_qwen25_7b` | 训练用合并模型路径                          |
| `LLM_CHAIN_RL_WORKER_AGENT_PORT`       | `8090`                                                       | Worker Agent 端口                           |
| `LLM_CHAIN_RL_REWARD_CALCULATOR_CLASS` | `...StubRewardCalculator`                                    | Reward 计算器类                             |

## 8. Trainer 启动

通常由 Orchestrator 自动触发；如需手动跑：

```bash
SHARED_ROOT=/path/to/workspace
RUN_ID=my_grpo_run
K=0

# 方式一：使用 train_grpo CLI（自研离线 GRPO）
python -m llm_chain_rl.train_grpo \
  --data ${SHARED_ROOT}/runs/${RUN_ID}/iter_$(printf '%04d' $K)/reward/grpo_data.jsonl \
  --output ${SHARED_ROOT}/runs/${RUN_ID}/checkpoints/iter_$((K+1))/ \
  --model /path/to/workspace/runs/sftv3_merged_qwen25_7b \
  --gpus 4,5,6,7

# 方式二：先转换数据，再训练
llm-chain-rl-to-grpo \
  --input ${SHARED_ROOT}/runs/${RUN_ID}/iter_$(printf '%04d' $K)/reward/reward_records.jsonl \
  --output ${SHARED_ROOT}/runs/${RUN_ID}/iter_$(printf '%04d' $K)/reward/grpo_data.jsonl

python -m llm_chain_rl.train_grpo \
  --data ${SHARED_ROOT}/runs/${RUN_ID}/iter_$(printf '%04d' $K)/reward/grpo_data.jsonl \
  --output ${SHARED_ROOT}/runs/${RUN_ID}/checkpoints/iter_$((K+1))/
```

训练超参（可通过命令行覆盖）：

- `--lr 5e-6`：学习率
- `--epochs 1`：训练轮数
- `--batch-size 4`：per-GPU batch size
- `--lora-rank 16`：LoRA rank
- `--kl-beta 0.05`：KL penalty 系数
- `--clip-eps 0.2`：PPO clip epsilon

完成后在 `--output` 目录写出 LoRA adapter 和 `train_log.jsonl`。
Orchestrator 会在训练成功后写出 `latest.flag` 触发 HOTSWAP 阶段。

## 9. 热更流程

1. Trainer 在 `runs/<RUN_ID>/checkpoints/iter_<K+1>/` 写出 LoRA adapter 与 `latest.flag`。
2. Orchestrator HOTSWAP 阶段通过 `VLLMHotSwapClient` 调用各 endpoint 的 `POST /v1/load_lora_adapter`。
3. 每个 endpoint 加载完成后短暂 sleep（保证 publisher 探活到健康状态）。
4. 全部完成后进入下一 iteration。

## 10. 目录布局表

```
<SHARED_ROOT>/
├── inference_endpoints.json       # 单 publisher 原子写
├── code/
│   ├── llm_planner/
│   └── llm_chain_rl/
└── runs/<RUN_ID>/
    ├── tb/                         # 共用 TensorBoard 根
    └── iter_<K>/
        ├── iter_meta.json          # init 时由 Orchestrator 写
        ├── state.json              # 状态机当前阶段
        ├── manifest.json           # iteration 完成时写
        ├── episodes/<EP_ID>/
        │   ├── _actions.json       # ★ Worker 产出物（含 extra_info.llm_raw）
        │   ├── events/*.pkl
        │   ├── chains/*.json
        │   ├── done.flag           # ★ 业务成功标志
        │   ├── failed.flag         # ★ 业务失败标志
        │   └── failure_reason.txt
        ├── reward/
        │   ├── reward_records.jsonl
        │   ├── reward_failures.jsonl
        │   ├── summary.json
        │   └── grpo_data.jsonl     # to_grpo_dataset 转换产物
        └── checkpoints/
            ├── (LoRA adapter 文件)
            └── latest.flag         # 训练完成标志
```

> ★ 标记的产物由 Worker 端在 llm_planner 流程中写出，本仓库仅消费。Worker 端需保证原子写。

## 11. 常见问题排查起点

| 现象                                                                        | 排查起点                                                                                                   |
| --------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------- |
| Orchestrator 启动即报"共享盘不可用"                                         | 检查`/path/to/workspace` 挂载与权限                                                          |
| Worker Agent 不可达                                                         | 确认 Agent 已启动：`curl http://<ip>:8090/health`                                                        |
| Inference Server 拉起失败                                                   | `CUDA_VISIBLE_DEVICES` 与 vLLM `--gpu-memory-utilization`；查看 vLLM 日志中 OOM / max_num_seqs 报错    |
| `read_endpoints` 永远空                                                   | EndpointPublisher 未启动；检查`python -m llm_chain_rl.inference` 是否运行                                |
| ROLLOUT 阶段一直轮询不进入 REWARD                                           | Worker 未写`done.flag`；检查 Agent 日志确认 rollout 子进程是否正常执行                                   |
| Reward 全为 0                                                               | 使用 StubRewardCalculator 时的预期行为；切换为`RealRewardCalculator` 后会变化                            |
| GRPO OOM                                                                    | 减小`--batch-size`、减少 `--max-len`、减少 GPU 数量使 device_map 分配更多显存                          |
| LoRA 热更超时                                                               | vLLM 启动是否带`--enable-lora`；`--max-loras` 是否充足                                                 |
| Worker 拒绝运行（hostname 校验）                                            | 检查`LLM_CHAIN_RL_HOSTNAME_WHITELIST`；本期为 warn-only                                                  |
| GRPO 训练无有效样本                                                         | 检查 reward_records.jsonl 中 group_size >= min_group_size 的分组数量                                       |
| `ModuleNotFoundError: flash_attn`                                         | 执行`pip install flash-attn --no-build-isolation`                                                        |
| transformers`AttributeError` / tokenizer 异常                             | transformers 版本过高，需降级到 4.45.2                                                                     |
| `No module named 'fuzzywuzzy', using original Planner`                    | 执行`pip install fuzzywuzzy python-Levenshtein`；缺失时会回退到原版 Planner 而非 RuleGeneratePlanner     |
| collect 进度显示 simulator 数量异常（如`4 simulator 运行中` 但只跑 1 局） | 有残留的 simulator 进程：先执行`pkill -f sgame_simulator_repeated && pkill -f proxy.py`，再重新运行      |
| `grpo_data.jsonl` 中 prompt/response 为空                                 | 确认`llm_planner` 代码已更新（`_write_llm_io` 方法）；确认 `llm_io.jsonl` 文件存在于 v103 输出目录中 |

## 12. 独立数据采集（collect）

除了通过 Orchestrator 自动采集外，也可以独立运行 `collect` 命令手动采集数据：

```bash
# 采集前务必清理残留进程
pkill -f sgame_simulator_repeated
pkill -f proxy.py
rm -rf /tmp/collect_workdir

# 运行采集（10 局，10 并发）
python3 -m llm_chain_rl.collect \
    --games 10 \
    --workers 10 \
    --output /tmp/collect_workdir/grpo_data.jsonl \
    --v103-path /path/to/workspace/llm_planner/auto_generate_v103.py \
    --simulator-dir /path/to/workspace/ai_simulator_repeated_20260122_11020117 \
--llm-url http://localhost:8000/v1 \
    --timeout 2400 \
    --work-dir /tmp/collect_workdir
```

参数说明：

- `--games`：总局数
- `--workers`：并发 worker 数（建议与 games 一致）
- `--output`：输出 `grpo_data.jsonl` 路径
- `--v103-path`：`auto_generate_v103.py` 脚本路径
- `--simulator-dir`：Simulator 目录
- `--llm-url`：vLLM 推理服务地址
- `--timeout`：超时秒数
- `--work-dir`：工作目录（存放中间文件）

> **注意**：运行前必须先清理残留的 simulator 和 proxy 进程，否则 `_count_simulators()` 会统计到旧进程，导致进度显示异常。`rm` 命令不要用 `&` 放后台，确保同步删除完成后再启动。

采集流程：

1. 调用 `auto_generate_v103.py` 跑 N 局游戏
2. 收集 `actions.json` + `llm_io.jsonl`
3. 转换为 events/chains（复用 rollout_real 逻辑）
4. 计算 reward（使用 RealRewardCalculator）
5. 输出 `grpo_data.jsonl`

## 13. 已实现模块清单

| 模块                      | 状态      | 说明                                 |
| ------------------------- | --------- | ------------------------------------ |
| Worker Agent HTTP 服务    | ✅ 已实现 | FastAPI 应用，管理 rollout 子进程    |
| HTTPLauncherBackend       | ✅ 已实现 | Orchestrator 通过 HTTP 下发任务      |
| GPU Plan 解析             | ✅ 已实现 | 解析节点配置，支持多节点/单节点调试  |
| RealRewardCalculator      | ✅ 已实现 | 六分量加权和奖励计算                 |
| TrajectoryLoader 字段映射 | ✅ 已实现 | 解析 chain/outcomes/acd/phi          |
| VLLMHotSwapClient         | ✅ 已实现 | 调用 vLLM LoRA 热加载 API            |
| HTTPEndpointProber        | ✅ 已实现 | 探活 vLLM /health 端点               |
| Publisher CLI             | ✅ 已实现 | `python -m llm_chain_rl.inference` |
| compute_group_id 优化     | ✅ 已实现 | event_type + frame_bucket + match_id |

### 切换为真实 Reward 计算器

```bash
export LLM_CHAIN_RL_REWARD_CALCULATOR_CLASS=llm_chain_rl.reward.real_calculator.RealRewardCalculator
```

或保持 stub 模式验证管线连通性（reward 全 0）：

```bash
export LLM_CHAIN_RL_REWARD_CALCULATOR_CLASS=llm_chain_rl.reward.calculator.StubRewardCalculator
```

## 14. 快速启动指南（端到端）

```bash
# === 步骤 1：在所有 4 台节点上启动 Worker Agent ===
# (在 node1/node2/node3/node4 分别执行)
cd /path/to/workspace/code/llm_chain_rl
bash scripts/start_worker_agent.sh

# === 步骤 2：在所有 4 台节点上启动 vLLM 推理服务 ===
bash scripts/start_inference_server.sh

# === 步骤 3：在主节点启动 Endpoint Publisher（自动从 node_registry.json 发现节点）===
python -m llm_chain_rl.inference --from-registry

# === 步骤 4：在主节点启动 Orchestrator ===
bash scripts/start_orchestrator.sh --run-id grpo_v1 --total-iters 10
```

## 15. 实际运行示例（2026-05-22 单节点验证通过）

以下是在单节点 `29.77.192.17`（8×H20）上成功完成 10 轮 GRPO 训练的完整流程记录。

### 15.1 环境准备

```bash
# 安装核心依赖（版本严格匹配）
pip install torch==2.4.0
pip install transformers==4.45.2
pip install peft==0.13.2
pip install accelerate==1.0.1
pip install vllm==0.6.3
pip install flash-attn --no-build-isolation

# RuleGeneratePlanner 依赖
pip install fuzzywuzzy python-Levenshtein

# 安装项目（editable mode，代码修改即时生效）
cd /path/to/workspace/llm_chain_rl
pip install -e .
```

### 15.2 模型准备（LoRA 合并为完整模型）

自研 GRPO 训练基于合并模型添加 LoRA adapter，需要将 SFT LoRA adapter 合并到 base model 作为训练初始权重：

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base_path = "/path/to/models/Qwen2.5-7B-Instruct"
lora_path = "/path/to/workspace/runs/sftv3_lora_qwen25_7b_rule_based_full"
output_path = "/path/to/workspace/runs/sftv3_merged_qwen25_7b"

# 加载并合并
base_model = AutoModelForCausalLM.from_pretrained(base_path, torch_dtype="auto")
model = PeftModel.from_pretrained(base_model, lora_path)
merged = model.merge_and_unload()

# 保存合并模型和 tokenizer
merged.save_pretrained(output_path)
tokenizer = AutoTokenizer.from_pretrained(base_path)
tokenizer.save_pretrained(output_path)
```

> 合并后需确认 `tokenizer_config.json` 中包含 `chat_template` 字段（从 base model 的 tokenizer_config.json 复制）。

### 15.3 启动训练

```bash
cd /path/to/workspace

# 使用 nohup 后台运行，日志输出到文件
nohup /usr/bin/python3 -u -m llm_chain_rl.orchestrator.main \
  --run-id my_grpo_run \
  --total-iters 10 \
  --gpu-plan "29.77.192.17:0-7" \
  > /tmp/orch_run.log 2>&1 &

echo "PID=$!"
```

关键参数说明：

- `--run-id my_grpo_run`：运行标识，数据落盘路径为 `/path/to/workspace/runs/my_grpo_run/`
- `--total-iters 10`：总训练迭代数
- `--gpu-plan "29.77.192.17:0-7"`：单节点 8 GPU（多节点用逗号分隔）
- `--actor-checkpoint` 默认值已指向合并模型（可通过命令行覆盖）

### 15.4 监控进度

```bash
# 查看各迭代状态
for i in $(seq 0 9); do
  f="/path/to/workspace/runs/my_grpo_run/iter_$(printf '%04d' $i)/state.json"
  if [ -f "$f" ]; then
    echo "iter_$i: $(python3 -c "import json; d=json.load(open('$f')); print(d['stage'], d.get('last_error',''))")"
  fi
done

# 查看 orchestrator 进程
ps aux | grep "llm_chain_rl.orchestrator.main" | grep -v grep

# 实时查看训练日志（迭代 K 的日志在 iter_000{K+1}/checkpoints/train_log.jsonl）
tail -f /path/to/workspace/runs/my_grpo_run/iter_0001/checkpoints/train_log.jsonl

# 查看训练进度（最后几步的 loss）
tail -3 /path/to/workspace/runs/my_grpo_run/iter_0001/checkpoints/train_log.jsonl | python3 -c "
import sys, json
for line in sys.stdin:
    d = json.loads(line)
    print(f\"step {d['step']}/{d['total_steps']} loss={d['loss']:.4f} kl={d['kl_loss']:.4f}\")
"
```

### 15.5 运行结果

```
iter_0: DONE
iter_1: DONE
iter_2: DONE
iter_3: DONE
iter_4: DONE
iter_5: DONE
iter_6: DONE
iter_7: DONE
iter_8: DONE
iter_9: DONE
```

每迭代耗时约 5-6 分钟：

- ROLLOUT + REWARD: ~35 秒（8 个 episode）
- TRAIN: ~3.5 分钟（30 步 GRPO，batch_size=8）
- HOTSWAP: ~几秒

总计 10 迭代约 55 分钟完成。

### 15.6 查看 TensorBoard 指标

```bash
# 启动 TensorBoard（远程访问需端口转发）
tensorboard --logdir /path/to/workspace/runs/my_grpo_run/tb --port 6006 --bind_all

# 或通过命令行读取指标
python3 -c "
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
ea = EventAccumulator('/path/to/workspace/runs/my_grpo_run/tb')
ea.Reload()
for tag in sorted(ea.Tags().get('scalars', []))[:10]:
    events = ea.Scalars(tag)
    print(f'{tag}: first={events[0].value:.4f}, last={events[-1].value:.4f}')
"
```

### 15.7 自研 GRPO 训练参数

以下为 `llm_chain_rl/trainer/grpo.py` 中的默认超参（可通过 `train_grpo.py` CLI 覆盖）：

```yaml
# 模型 & LoRA
model_path: /path/to/workspace/runs/sftv3_merged_qwen25_7b
lora_rank: 16
lora_alpha: 32
lora_target: q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj

# 训练
lr: 5e-6
epochs: 1
batch_size: 4         # per-GPU
max_len: 4096
grad_accum_steps: 1
max_grad_norm: 1.0

# GRPO 算法
kl_beta: 0.05         # KL penalty 系数
clip_eps: 0.2         # PPO clip epsilon
min_group_size: 2     # 少于此数的 group 将被跳过

# GPU
gpus: 4,5,6,7         # 通过 CUDA_VISIBLE_DEVICES 控制
```

> **Batch size 约束**：数据集中有效样本数（group_size >= min_group_size 的样本总数）需大于 batch_size，否则 DataLoader 会因 drop_last=True 而无数据可训练。

## 16. ==Dashb==oard 可视化面板

==Dashb==oard 基于 Gradio 构建，提供训练过程的实时可视化监控，包括 Reward 趋势、击杀率（Kill Rate）分析、迭代详情等。

### 16.1 启动命令

```bash
python3 -m llm_chain_rl.dashboard --log-dir /path/to/workspace/rl_runs/  <训练运行目录>
```

/path/to/workspace/anaconda3/envs/planner/bin/python -m llm_chain_rl.dashboard --log-dir /path/to/workspace/runs/rl_v15 --port 7861

### 16.2 参数说明

| 参数             | 必选 | 默认值   | 说明                                     |
| ---------------- | ---- | -------- | ---------------------------------------- |
| `--log-dir`    | ✅   | —       | 训练运行目录路径（即`runs/<RUN_ID>/`） |
| `--port`       | ❌   | `7860` | Web 服务端口                             |
| `--share`      | ❌   | —       | 创建 Gradio 公共链接（可外网访问）       |
| `--no-browser` | ❌   | —       | 不自动打开浏览器                         |

### 16.3 使用示例

```bash
# 基本启动（自动打开浏览器）
sudo python3 -m llm_chain_rl.dashboard \
    --log-dir /path/to/workspace/runs/my_grpo_run

# 指定端口 + 不自动打开浏览器（适合服务器环境）
python3 -m llm_chain_rl.dashboard \
    --log-dir /path/to/workspace/runs/my_grpo_run \
    --port 8080 \
    --no-browser

# 生成公共链接（可从外部网络访问）
python3 -m llm_chain_rl.dashboard \
    --log-dir /path/to/workspace/runs/my_grpo_run \
    --share
```

启动后访问 `http://<机器IP>:7860` 即可查看面板。

### 16.4 面板功能

| Tab 页                     | 内容                                                                                      |
| -------------------------- | ----------------------------------------------------------------------------------------- |
| **Reward Analysis**  | Reward 趋势图 + 击杀率（Kill Rate）摘要卡片 + 击杀率趋势折线图 + 按事件类型的击杀率柱状图 |
| **Training Metrics** | 训练 loss、KL loss、梯度范数等 TensorBoard 指标                                           |
| **Iteration Detail** | 选择具体迭代查看 state/metrics、episode 列表                                              |

> **击杀率数据来源**：Rollout 阶段完成后，Worker 从 `action_execution_log.txt` 中解析事件结束原因（`target_killed` vs 其他），自动统计击杀率并写入 `state.json`。==Dashb==oard 读取后渲染为可视化图表。
