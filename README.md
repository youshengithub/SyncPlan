# SyncPlan

**[English](README.md) · [中文](README.zh-CN.md)**

Paper source, reference implementation and 4K explainers for **SyncPlan: Long-Horizon LLM Coordination with Explicit Synchronization and
Adaptive Correction**.

A multi-agent pipeline built from LLM calls usually works for a few steps and then falls apart: each agent
conditions on its own local context, small deviations accumulate, and by the time the plan is visibly wrong it is
too late to repair it. SyncPlan makes the shared state explicit — the agents agree on it before acting, each keeps
a synchronisation point it can return to, and a correction step revises the remaining plan when a subtask drifts.

**Venue:** AAAI 2027 (accepted) · **Code:** [`code/`](code/README.md) · **Project page:** [`docs/index.html`](docs/index.html) ·
**Paper:** [arXiv:2608.01652](https://arxiv.org/abs/2608.01652) ·
**Video:** [中文讲解 4K](docs/media/syncplan-zh.mp4) · [English narration 4K](docs/media/syncplan-en.mp4)

## Files

```
arxiv.tex, references.bib, aaai2027.sty, aaai2027.bst   the paper source
figures/                                                figures
docs/                                                   project page, compiled assets, both explainers
code/                                                   reference implementation (see code/README.md)
```
