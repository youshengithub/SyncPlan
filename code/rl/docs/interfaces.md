# 接口文档 — 本期占位接口与字段契约

> 本文档列出本期 `llm_chain_rl` 仓库交付的所有未实现 / Stub / TODO 占位接口，
> 含输入输出契约、调用方清单与"后续实现提示"。
>
> 代码与文档保持一致：每次新增/修改占位接口都需要同步更新本文件。
>
> 相关需求：需求 11。

## 速查表

| # | 名称 | 文件位置 | 实现状态 |
| - | ---- | -------- | -------- |
| 1 | `RewardCalculator` / `StubRewardCalculator` | `llm_chain_rl/reward/calculator.py` | Stub（返回全零） |
| 2 | `PlanTrajectory` / `RewardResult` | `llm_chain_rl/reward/types.py` | 数据契约（已固化） |
| 3 | `TrajectoryLoader._parse_*` | `llm_chain_rl/trajectory/loader.py` | `NotImplementedError` |
| 4 | `RolloutLauncher` / `LauncherBackend` | `llm_chain_rl/launcher/launcher.py` | `_NotImplementedBackend` 占位 |
| 5 | `HotSwapClient` | `llm_chain_rl/inference/hotswap.py` | `_NotImplementedHotSwapClient` 占位 |
| 6 | `EndpointProber` / `EndpointPublisher` | `llm_chain_rl/inference/endpoints.py` | Prober 占位，Publisher 骨架 |
| 7 | `to_grpo_dataset.compute_group_id` | `llm_chain_rl/trainer/to_grpo_dataset.py` | 已实现（event_type + frame_bucket + match_id） |
| 8 | hostname 白名单钩子 | `llm_chain_rl/utils/host_guard.py` | warn-only 默认放行 |

---

## 1. `RewardCalculator` / `StubRewardCalculator`

**文件**：`llm_chain_rl/reward/calculator.py`
**类型**：抽象基类 + Stub 实现

### 接口签名

```python
class RewardCalculator(ABC):
    @abstractmethod
    def compute(self, traj: PlanTrajectory) -> RewardResult: ...

class StubRewardCalculator(RewardCalculator):
    def compute(self, traj: PlanTrajectory) -> RewardResult:
        # total=0.0, components={}, meta={"note": "stub, ..."}
        ...
```

### 预期行为

- **无副作用**：不写盘、不发请求；所有 IO 由 `reward/runner.py` 处理。
- **异常透传**：实现内部异常应原样抛出，由 `runner.py` 捕获并写入 `reward/reward_failures.jsonl`，不阻塞其他条目。
- **幂等**：同一 `traj` 多次调用应返回等价的 `RewardResult`（允许 meta 中包含调用时间等可变字段，但 `total` 与 `components` 必须确定）。

### 调用方 / 被调用方

- **调用方**：`reward/runner.py::run_reward_phase`
- **被依赖类**：`reward/types.py` 中的 `PlanTrajectory` / `RewardResult`
- **工厂入口**：`reward/factory.py::build_reward_calculator(qualified_class_name)`，根据配置项 `REWARD_CALCULATOR_CLASS` 切换实现。

### 后续实现提示

- 公式版本（六分量加权和）见需求文档"Reward 模块实现说明"。
- 超参（`λ_*`、`Φ_ref`、`d_ref`、`K_ref`、`t_max` 查找表）应通过实现类自身构造参数 / YAML 加载获得；本仓库不在 settings 中暴露公式专用超参。
- `meta` 中建议包含 `calculator_version` / `formula_hash` 便于复现。

---

## 2. `PlanTrajectory` / `RewardResult` 字段语义

**文件**：`llm_chain_rl/reward/types.py`

### `PlanTrajectory`

| 字段 | 类型 | 含义 |
| ---- | ---- | ---- |
| `episode_id` | str | 该 plan 所属 episode |
| `event_id` | str | 该 plan 对应事件标识 |
| `frame_no` | int | plan 起点帧号 |
| `prompt` | str | 喂给 LLM 的原始 prompt |
| `response` | str | LLM 原始 response |
| `chain` | `Dict[hero_name, List[Subtask]]` | LLM 输出的链 |
| `subtask_outcomes` | `List[SubtaskOutcome]` | 每个子任务的执行结果 |
| `acd_events` | `List[ACDEvent]` | ACD/重规划相对时间戳列表 |
| `phi_features_start` / `phi_features_end` | `Dict[str, Any]` | plan 起止状态特征原始值 |
| `schema_valid` / `schema_errors` | bool / list | LLM 输出 JSON schema 校验结果 |
| `extra` | dict | 自由扩展位 |

> 本期 `TrajectoryLoader` 仅填充 `episode_id / event_id / frame_no`，其余字段保留默认值。

### `RewardResult`

| 字段 | 类型 | 含义 |
| ---- | ---- | ---- |
| `total` | float | 标量总 reward（GRPO 直接消费） |
| `components` | `Dict[str, float]` | 各分量明细，TensorBoard 用 |
| `meta` | `Dict[str, Any]` | 辅助信息 |

---

## 3. `TrajectoryLoader._parse_*`

**文件**：`llm_chain_rl/trajectory/loader.py`
**类型**：Stub + `NotImplementedError`

### 接口签名

```python
def _parse_chain(self, chain_path: Path) -> Dict[str, List[Subtask]]: ...
def _parse_subtask_outcomes(self, event_payload: Any) -> List[SubtaskOutcome]: ...
def _parse_acd_events(self, event_payload: Any) -> List[ACDEvent]: ...
def _parse_phi_features(self, event_payload: Any) -> Dict[str, Any]: ...
```

### 预期行为

- 输入：扫描到的 `chains/*.json` 与事件 `events/*.pkl` 反序列化结果。
- 输出：填充 `PlanTrajectory` 的对应字段。
- **错误处理**：单条解析失败应抛异常，由 `_iter_episode` 捕获并 warn，跳过该轨迹（不阻塞其他）。
- **不要在 Loader 中做语义判断**：不计算 reward 分量，不做 schema 校验。

### 调用方

- `TrajectoryLoader.__iter__` -> `_iter_episode` -> `_build_trajectory_from_episode`

### 后续实现提示

- 需要参考 `llm_planner` 侧实际产出物 schema（特别是 `_actions.json` 的扩展字段）。
- 字段不存在时建议保留默认值并 warn，不抛异常（避免对 `llm_planner` 产生硬依赖）。

---

## 4. `RolloutLauncher` / `LauncherBackend`

**文件**：`llm_chain_rl/launcher/launcher.py`

### 接口签名

```python
class LauncherBackend(ABC):
    def launch(self, spec: RolloutSpec) -> LaunchHandle: ...
    def wait(self, handle: LaunchHandle, timeout: Optional[float] = None) -> int: ...
    def cancel(self, handle: LaunchHandle) -> None: ...
```

### 进程生命周期约定

1. `launch(spec)` 立刻返回 `LaunchHandle`，**不阻塞** worker 完成。
2. worker 必须把所有产物（`_actions.json` / `events/*.pkl` / `chains/*.json` / `done.flag` / `failed.flag` / `failure_reason.txt`）原子写入 `spec.episode_dir`。
3. **业务成败判定**仅依赖 flag 文件；`wait()` 的退出码仅供 launcher 自身运维使用。
4. `cancel(handle)` 应是幂等的：重复调用不抛异常。

### 调用方

- `orchestrator/main.py::Orchestrator._stage_rollout` 通过 `RolloutLauncher.launch_many` 批量调度。

### 后续实现提示

- 推荐实现：`SSHLauncherBackend`（依赖 `paramiko` 或 `subprocess(['ssh', ...])`）。
- SSH key 路径与 hostname 白名单需结合 `utils/host_guard.py` 一并配置。
- 远端 worker 启动命令应当透传 `run_id / iteration / episode_id / inference_endpoints_file / fixed_match`，建议通过环境变量或命令行参数。

---

## 5. `HotSwapClient`

**文件**：`llm_chain_rl/inference/hotswap.py`

### 接口签名

```python
class HotSwapClient(ABC):
    def load_lora(self, base_url: str, lora_name: str, lora_path: str) -> None: ...
    def list_adapters(self, base_url: str) -> List[str]: ...
```

### 预期行为

- `load_lora`：调用 `POST {base_url}/v1/load_lora_adapter`，body 含 `lora_name / lora_path`。
- 失败抛异常，调用方 `rolling_hotswap` 会按 endpoint 单独记录 `HotSwapResult.success=False`。
- 重试与超时：建议在实现内部对单 endpoint 加 1-2 次轻量重试；过多重试由上层滚动调度负责。
- 成功判定：vLLM 返回 200 即视为成功；可选地随后调用 `list_adapters` 验证 adapter 已生效。

### 调用方

- `inference/hotswap.py::rolling_hotswap`
- 由 `orchestrator/main.py::Orchestrator._stage_hotswap` 在 `latest.flag` 出现后触发。

### 后续实现提示

- vLLM 启动必须带 `--enable-lora`（见 `scripts/start_inference_server.sh`），并配置足够的 `--max-loras`。
- 若同名 LoRA 已加载，需先 `unload_lora_adapter`；建议在 `load_lora` 内部判断幂等。

---

## 6. `EndpointProber` / `EndpointPublisher`

**文件**：`llm_chain_rl/inference/endpoints.py`

### `EndpointProber`

```python
class EndpointProber(ABC):
    def probe(self, ep: EndpointSpec) -> bool: ...
```

- **预期实现**：HTTP GET `{base_url}/health` 或 `/v1/models`，2xx → True。
- 内部建议有 1-2 秒短超时；不在此层做长重试。

### `EndpointPublisher`

- **单 publisher 模式**：仅由集中进程持有；多写者会引发竞态。
- 探活频率：默认 `LLM_CHAIN_RL_ENDPOINT_HEALTH_PROBE_INTERVAL_S=10`。
- 上下线阈值：`LLM_CHAIN_RL_ENDPOINT_HEALTH_FAILURE_THRESHOLD=3` 次连续失败 → 下线。
- 原子写路径：`<SHARED_ROOT>/inference_endpoints.json`（`utils.paths.endpoints_file()`）。

### 调用方

- worker 端只读：`inference/endpoints.py::read_endpoints`。
- publisher 端：独立进程长循环 `EndpointPublisher.run_forever`。

### 后续实现提示

- 部署时 publisher 需先于 worker 启动，否则首次 `read_endpoints` 返回空列表。
- 启动顺序：`Inference Server * N` → `EndpointPublisher` → `Orchestrator` → `Worker`。

---

## 7. `to_grpo_dataset.compute_group_id`

**文件**：`llm_chain_rl/trainer/to_grpo_dataset.py`

### 当前规则

```python
group_id = f"{match_id}_{event_type}_{frame_no // 1000}"
```

- `event_type` 取自 `record.meta.event_type`，缺省退化到 `record.event_id`，再缺省为 `"unknown"`。
- `match_id` 取自 `record.meta.match_id`，缺省退化到 `record.meta.episode_id` / `record.episode_id`。
- frame_bucket 大小固定为 `_FRAME_BUCKET_SIZE = 1000`，**不可调**（待真正规则确定后整体替换）。

### 后续实现提示

- 真实规则可能需要：
  - 同一 `(prompt_hash, sampling_temperature)` 视为一组；
  - 或依据固定对局帧窗口分桶；
  - 或人工指定 group 切分文件。
- 替换时建议保持函数签名 `compute_group_id(record: Dict[str, Any]) -> str` 不变，单元测试 `tests/test_to_grpo_dataset.py::test_compute_group_id_uses_event_type_and_frame_bucket` 需要相应更新。

---

## 8. hostname 白名单校验钩子

**文件**：`llm_chain_rl/utils/host_guard.py`
**函数**：`check_hostname_or_warn`

### 当前行为

- warn-only：白名单为空时默认放行；不在白名单 / 命中黑名单时仅打印 warning。
- 配置项：环境变量 `LLM_CHAIN_RL_HOSTNAME_WHITELIST` / `LLM_CHAIN_RL_HOSTNAME_BLACKLIST`（逗号分隔）。

### 调用方

- `orchestrator/main.py::Orchestrator.run` 启动时调用一次。

### 后续实现提示

- 待运维方提供实际白名单（如 `gpu-h20-001,gpu-h20-002,...`）后，将函数改为强制阻止：返回 False 时直接 `raise RuntimeError`。
- 同时建议在 worker 进程入口（远端拉起后第一行代码）也调用一次本钩子。
