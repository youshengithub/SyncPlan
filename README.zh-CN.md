# SyncPlan

**[English](README.md) · [中文](README.zh-CN.md)**

**SyncPlan: Long-Horizon LLM Coordination with Explicit Synchronization and Adaptive Correction** 的论文源、参考实现与 4K 讲解。

由 LLM 调用搭起来的多智能体流水线，通常能跑几步然后崩掉：每个 agent 只依据自己的局部上下文做条件，小偏差不断累积，
等到计划明显错了的时候已经来不及修。SyncPlan 把共享状态显式化 —— agent 在行动前先就共享状态达成一致，每个都保留一个
可以回到的同步点，当子任务偏离时由纠偏步骤修改剩余计划。

**会议：** AAAI 2027（已接收） · **代码：** [`code/`](code/README.md) · **项目主页：** [`docs/zh.html`](docs/zh.html) ·
**论文：** [arXiv:2608.01652](https://arxiv.org/abs/2608.01652) ·
**视频：** [中文讲解 4K](docs/media/syncplan-zh.mp4) · [English narration 4K](docs/media/syncplan-en.mp4)

## 文件

```
arxiv.tex, references.bib, aaai2027.sty, aaai2027.bst   论文源
figures/                                                图
docs/                                                   项目主页、编译素材、两支讲解视频
code/                                                   参考实现（见 code/README.md）
```
