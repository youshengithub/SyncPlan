# dist_launcher · 跨机器分布式训练启动器

> 解决"工作机无 GPU、与 GPU 机网络不互通、仅共享文件系统"场景下的多机分布式训练拉起问题。
> 训练框架：LLaMA-Factory（`llamafactory-cli train <yaml>`）
> 启动器根目录：`/path/to/dist_launcher/`

---

## 目录结构

```
dist_launcher/
├── README.md                  本文件
├── nodes.json                 节点拓扑与 NCCL 网络配置（用户编辑）
├── .wandb_key                 W&B API Key（chmod 600，不入版本库）
├── .gitignore                 屏蔽 .wandb_key / 运行期产物
├── burn.disabled              （可选）总开关：存在则所有节点禁用占卡
├── scripts/                   启动器脚本
│   ├── init_dirs.sh             首次部署初始化
│   ├── lib/
│   │   ├── common.sh             公共常量与原子写工具
│   │   ├── nodes.sh              nodes.json 加载/校验
│   │   └── network_probe.sh      网卡 / RDMA 探测与 NCCL 决策
│   ├── check_network.sh         手动网络诊断
│   ├── submit_job.sh            工作机：投递任务
│   ├── agent.sh                 GPU 机：常驻 agent
│   ├── watch_status.sh          工作机：查看节点心跳与最近任务状态
│   ├── list_jobs.sh             工作机：列出全部任务
│   ├── tail_log.sh              工作机：tail -F 训练日志
│   ├── stop_job.sh              工作机：停止任务
│   └── archive_jobs.sh          归档 7 天前的任务（手动或定时）
├── jobs/                      工作机投递的任务 JSON
├── status/                    心跳 / pid / done / error / netinfo / netchoice
├── logs/                      agent 与训练日志
├── stop/                      停止信号标记
├── templates/                 训练 YAML 样板与投递命令样例
└── archive/                   归档：archive/<YYYYMM>/
```

---

## 默认 4 节点拓扑

| 节点名 | rank | IP             | 角色          |
|--------|------|----------------|---------------|
| `gpu1` | 0    | `29.231.83.18` | **master**    |
| `gpu2` | 1    | `29.231.85.38` |               |
| `gpu3` | 2    | `29.231.85.47` |               |
| `gpu4` | 3    | `29.231.85.8`  |               |

> `master_addr = 29.231.83.18`、`master_port = 29500`。
> 修改拓扑只需要改 [`nodes.json`](nodes.json)，不需要改任何脚本。

---

## 网卡与 RDMA 布局

每台 GPU 机（已实测）具备的网络资源：

**以太网卡：**

| 网卡 | 网段 | MTU | 用途 |
|------|------|-----|------|
| `bond1` | `29.231.x.x/21` | 1500 | 业务/管理网，PyTorch rendezvous（MASTER_ADDR）、NCCL bootstrap |
| `bond2`/`bond3`/`bond4`/`bond5` | `26.49.x.x/28` | 4200（jumbo） | 高速 socket 网（mlx5 的 bond 聚合，仅作 socket fallback） |

**InfiniBand HCA：** `mlx5_0 ~ mlx5_7`（全部 ACTIVE / LinkUp）

| HCA | 速率 | 类型 |
|-----|------|------|
| `mlx5_0`/`mlx5_1`/`mlx5_6`/`mlx5_7` | **200 Gb/s** | 4X HDR |
| `mlx5_2`/`mlx5_3`/`mlx5_4`/`mlx5_5` | **400 Gb/s** | 4X NDR |

单节点聚合带宽 ≈ **2.4 Tbps**。

**NCCL 通信策略：**
1. **控制面**：`bond1`（与 MASTER_ADDR 同网段）
2. **数据面（默认）**：RDMA 走 `mlx5_*` 全部 8 张 HCA（`NCCL_IB_HCA=mlx5`）
3. **fallback**：HCA 全部不可用 / `libibverbs.so.1` 缺失时，自动降级为多 socket（`NCCL_SOCKET_IFNAME=bond2,bond3,bond4,bond5`）

### ⚠️ 必装：`libibverbs` 用户态库

NCCL 调用 RDMA 需要 `libibverbs.so.1`。先在每台 GPU 机上验证：

```bash
python3 -c "import ctypes; ctypes.CDLL('libibverbs.so.1')"
```

报错则安装：

```bash
# CentOS / TencentOS / RHEL
yum install -y libibverbs librdmacm rdma-core
# Ubuntu / Debian
apt-get install -y libibverbs1 librdmacm1 ibverbs-providers rdma-core ibverbs-utils
```

任何一个 GPU 节点缺这个库，都会拖整个 NCCL 集群降级到 socket（性能从 2.4 Tbps 跳水到 ≤100 Gbps）。

---

## 首次部署

### 0) 在工作机执行一次初始化（幂等）

```bash
bash /path/to/dist_launcher/scripts/init_dirs.sh
```

会创建子目录、默认 `nodes.json`、空的 `.wandb_key`、`.gitignore`。

### 1) 写入 W&B API Key

```bash
echo -n 'wandb_v1_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx' \
    > /path/to/dist_launcher/.wandb_key
chmod 600 /path/to/dist_launcher/.wandb_key
```

> 🚨 `.wandb_key` **绝对不能提交到 git**，本目录的 `.gitignore` 已自动屏蔽。

### 2) 在每台 GPU 机做网络前置检查

```bash
bash /path/to/dist_launcher/scripts/check_network.sh gpu1
```

期望最后一行看到：`🎉 RDMA 可用：libibverbs OK + 8 张 ACTIVE HCA`。如显示 `⚠️ RDMA 不可用`，按上面"必装"小节安装依赖。

### 3) 在每台 GPU 机起常驻 agent（建议 tmux 持久化）

```bash
# gpu1
tmux new -s dist_agent
bash /path/to/dist_launcher/scripts/agent.sh gpu1
# 然后 Ctrl+b d 离开 tmux

# gpu2 / gpu3 / gpu4 同理
```

agent 会：
- 校验 `nodes.json` → 加载本节点 rank
- 探测网卡 / HCA / libibverbs，写入 `status/<node>.netinfo`
- 在 `logs/<node>.agent.log` 持续输出
- 没有训练任务时拉起占卡进程（`gpu_burn_insist.py`）
- 每 10s 写心跳

---

## 日常工作流

```bash
# 1) 投递任务（在工作机）
bash scripts/submit_job.sh templates/qwen3_5-4B_lora_4nodes_template.yaml \
     --wandb-name qwen35_4b_lora_v1

# 2) 监控全部节点状态
bash scripts/watch_status.sh
# 或循环刷新：
watch -n5 'bash scripts/watch_status.sh'

# 3) 跟训练日志（默认 master = gpu1）
bash scripts/tail_log.sh job_20260511_150337
# 看其它节点：
bash scripts/tail_log.sh job_20260511_150337 gpu3

# 4) 停止任务
bash scripts/stop_job.sh job_20260511_150337

# 5) 列出任务
bash scripts/list_jobs.sh

# 6) 归档（建议每周跑一次）
bash scripts/archive_jobs.sh --dry-run --days 7
bash scripts/archive_jobs.sh --days 7
```

---

## 各脚本用法详表

### `submit_job.sh`

```
用法：bash submit_job.sh <yaml_path> [选项]

选项：
  --nnodes N                   本次训练节点数（默认 nodes.json 总节点数）
  --nodes name1,name2,...      精选子集（按传入顺序重新编号 rank=0..N-1）
  --wandb-project X            （默认 hok_vla_sft）
  --wandb-name Y               （默认 <yaml_stem>__<timestamp>）
  --wandb-mode online|offline|disabled    （默认 online）
  --force-socket               强制 NCCL 走 socket fallback
  --force-ib                   强制 NCCL 走 RDMA / IB
  --extra-env "K1=V1,K2=V2"    追加任意环境变量
  -y                           跳过交互确认（CI 友好）
```

### `agent.sh`

```
用法：bash agent.sh <node_name>
（推荐 tmux 持久化）
```

### `watch_status.sh` / `list_jobs.sh` / `tail_log.sh` / `stop_job.sh`

```
bash watch_status.sh                    # 一次性输出
bash list_jobs.sh                       # 全部任务的逐节点状态
bash tail_log.sh <job_id> [<node_name>] # tail -F 单节点训练日志
bash stop_job.sh <job_id>               # 投递停止信号（幂等）
```

### `archive_jobs.sh`

```
bash archive_jobs.sh                # 默认 7 天阈值
bash archive_jobs.sh --dry-run      # 仅打印将归档的文件
bash archive_jobs.sh --days 14      # 自定义阈值
```

### `check_network.sh`

```
bash check_network.sh                # 无参数：通用诊断
bash check_network.sh <node_name>    # 同时跑一次 probe_network 写入 netinfo
```

---

## Smoke Test（端到端）

> 假设 4 节点已上线、`.wandb_key` 已写入。

```bash
# 1) 复制样板，改 model_name_or_path / dataset / output_dir
cp templates/qwen3_5-4B_lora_4nodes_template.yaml /tmp/smoke_test.yaml
vi /tmp/smoke_test.yaml

# 2) 投递（offline 不上传 W&B，避免污染线上 project）
bash scripts/submit_job.sh /tmp/smoke_test.yaml \
     --wandb-name smoke_$(date +%H%M%S) \
     --wandb-mode offline

# 3) 监控
bash scripts/watch_status.sh
# 看 4 个节点 LAST_JOB 都变成 running 后再 tail：
bash scripts/tail_log.sh <打印出的 job_id>

# 4) 训练完成后核对：
ls /path/to/dist_launcher/status/
# 期望：每个节点都有 .done 文件，exit_code=0
```

---

## 扩容到 5 节点

假设要新增 `gpu5 = 29.231.85.99`：

**Step 1**：`nodes.json` 在 `nodes` 数组追加，并把 `version` +1：

```diff
 {
-  "version": 1,
+  "version": 2,
   "master_addr": "29.231.83.18",
   ...
   "nodes": [
     {"name": "gpu1", "rank": 0, "ip": "29.231.83.18"},
     {"name": "gpu2", "rank": 1, "ip": "29.231.85.38"},
     {"name": "gpu3", "rank": 2, "ip": "29.231.85.47"},
-    {"name": "gpu4", "rank": 3, "ip": "29.231.85.8"}
+    {"name": "gpu4", "rank": 3, "ip": "29.231.85.8"},
+    {"name": "gpu5", "rank": 4, "ip": "29.231.85.99"}
   ]
 }
```

**Step 2**：在 `gpu5` 上启动 agent：

```bash
ssh root@29.231.85.99
tmux new -s dist_agent
bash /path/to/dist_launcher/scripts/agent.sh gpu5
```

**Step 3**：投递使用 5 节点的任务：

```bash
bash scripts/submit_job.sh /tmp/your_yaml.yaml --nnodes 5
```

> 已运行的其它节点 agent 会在下一轮检测到 `version` 变化并热重载，**不需要重启**。

---

## 缩容到 3 节点

**Step 1**：在要下线的节点（例如 `gpu4`）上 `Ctrl+C` 退出 `agent.sh`。
（agent 会自动停掉占卡进程并清理本节点 PID 文件。）

**Step 2**：从 `nodes.json` 删除对应记录，`version` +1。

**Step 3**：投递缩容任务：

```bash
bash scripts/submit_job.sh /tmp/your_yaml.yaml --nnodes 3
```

也可以保留 `nodes.json` 不动，临时用 `--nodes gpu1,gpu2,gpu3` 精选：

```bash
bash scripts/submit_job.sh /tmp/your_yaml.yaml --nodes gpu1,gpu2,gpu3
```

---

## 扩容常见陷阱

- 新节点必须与现有节点**网络互通**（NCCL 通信，不是 SSH）；
- 新节点必须能访问相同的共享存储路径（`/path/to/workspace/...`）；
- 新节点的 Python / CUDA / torch / llamafactory 版本必须与现有节点**严格一致**；
- 新节点的 `bond1` 网卡必须同名存在（否则要在 `nodes.json` 调整 `gloo_ifname` / `nccl_socket_ifname`）；
- 训练 YAML 中节点数相关的超参（`gradient_accumulation_steps` / `per_device_train_batch_size`）需要重新评估，因为有效 batch size 会随节点数线性变化。

---

## 常见故障与排查

| 现象 | 原因 | 排查命令 / 修复 |
|------|------|---------------|
| `[CRITICAL] libibverbs.so.1 未安装` 出现在 agent 日志 | RDMA 用户态库缺失 | `python3 -c "import ctypes; ctypes.CDLL('libibverbs.so.1')"` 验证；按上面"必装"小节安装 |
| 训练日志开头看到 `NCCL_STRATEGY=SOCKET` 但你期望 RDMA | HCA 未 ACTIVE 或 libibverbs 缺失 | 跑 `bash scripts/check_network.sh <node>` 看 ACTIVE HCA 数量与 libibverbs 状态 |
| `watch_status` 看到某节点 `(never)` 心跳 | agent 未起 / 已退出 | 在该节点 `tmux a -t dist_agent` 看是否还在；不在则重启 `agent.sh` |
| `watch_status` 看到 `⚠️ stale 100s+` | agent 假死或共享存储抖动 | 看 `logs/<node>.agent.log` 末尾；必要时 kill 后重启 agent |
| `error` 文件写入"网卡名 X 在本机不存在" | `nodes.json` 里的 `gloo_ifname` / `nccl_socket_ifname` 与本机不符 | `ip -o link show` 确认网卡名；改 `nodes.json` |
| 训练 `exit_code=127`（command not found） | GPU 机环境里没有 `llamafactory-cli` | 在该节点激活对应 conda env；考虑在 agent 启动前先 `source activate xxx` |
| W&B 上传失败（`wandb: ERROR ...`） | 网络出口受限 / key 错误 | 用 `--wandb-mode offline` 离线训练，再 `wandb sync` 回放；或在 `.wandb_key` 写入正确 key |
| NCCL 报 `connect: timeout` | 跨节点端口不通 / `MASTER_PORT` 占用 | `nc -zv 29.231.83.18 29500` 检测；改 `nodes.json` 的 `master_port` |
| 占卡进程没拉起 | `burn.disabled` 存在 / 脚本路径错 | 看 `status/<node>.burn.error`；删除 `burn.disabled` 或修复 `BURN_SCRIPT` |

---

## 关键设计点

- **不依赖网络互通**：工作机与 GPU 机仅通过共享目录文件通信；
- **原子写**：所有共享目录写入采用 `tmp + mv` 原子模式，避免 NFS 弱一致性带来的半成品；
- **PID 文件去重**：同节点同 job 不会重复拉起；agent 退出会清理 PID；
- **拓扑热重载**：`nodes.json` 的 `version` 字段递增即可让 agent 在下轮轮询时重新加载，无需重启；
- **占卡互斥**：训练拉起前自动 SIGTERM/SIGKILL 占卡，训练结束后自动重新拉起；
- **W&B 软降级**：`.wandb_key` 缺失时自动 `WANDB_MODE=offline`，不阻断训练；
- **NCCL 智能决策**：默认 RDMA 为主路径，HCA 不可用 / libibverbs 缺失自动降级 socket，且在日志显著位置警告。
