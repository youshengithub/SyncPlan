# llm_chain_rl

基于固定对局多次 Rollout 的 LLM Chain GRPO 强化学习管线（**骨架版**）。

## 项目定位

本仓库与 [`llm_planner`](../llm_planner/) 解耦，独立承载：

- **Inference Server**（vLLM `--enable-lora`）部署入口
- **Rollout / Reward / Train / HotSwap** 闭环 Orchestrator
- `RewardCalculator` **接口契约 + Stub 实现**（具体公式待用户后续填充）
- 与 **veRL GRPO** 的薄壳对接

> ⚠️ 本期边界（务必先读 `docs/`）：
>
> 1. **本期范围仅限本仓库**，不修改 `llm_planner`；
> 2. 所有"未实现"接口一律以抽象基类 / `NotImplementedError` / TODO 占位交付；
> 3. 开发机零运行：所有训练/推理负载必须在 GPU 集群上执行，产物落于共享盘 `/path/to/workspace/`。

## 文档入口

| 文档 | 用途 |
| ---- | ---- |
| [`docs/interfaces.md`](docs/interfaces.md) | 本期所有占位接口的输入输出契约、调用方清单、后续实现提示 |
| [`docs/deployment.md`](docs/deployment.md) | 在 GPU 集群上从零部署、热更、排查的完整步骤 |

## 安装

```bash
pip install -r requirements.txt
pip install -e .
```

## 目录结构

```
llm_chain_rl/
├── llm_chain_rl/        # Python 包
│   ├── config/          # 全局配置
│   ├── reward/          # RewardCalculator 接口 + Stub
│   ├── trajectory/      # TrajectoryLoader 骨架
│   ├── launcher/        # RolloutLauncher 抽象
│   ├── inference/       # Endpoint 发现 + LoRA 热加载
│   ├── trainer/         # veRL GRPO 薄壳
│   ├── orchestrator/    # 状态机主循环
│   └── utils/           # 共享盘路径、hostname 校验
├── scripts/             # shell 启动脚本
├── tests/               # 最小核心通路单测
└── docs/                # 接口与部署文档
```

## 运行

详见 [`docs/deployment.md`](docs/deployment.md)。
