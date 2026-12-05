"""
Adaptive-ToM Director (chain-based, distillation-aligned)

设计理念（与蒸馏完全一致）：
    - 每局 1 次 LLM 调用（成功后不再调用）
    - chain 由 LLM 一次性生成，由 core.chain_executor 内部模块逐帧推进
    - 失败处理：LLM/解析/校验/运行期任意失败 → 重新生成 chain（无限重试）
    - 软闸：单局累计 max_llm_calls_per_episode=20 次后所有 player stay
    - 复用 core/chain_executor.py 的 PlayerRuntime / _decide_step_for_player /
      validate_chain / A* —— 不重复实现

对外接口：
    AdaptiveToMDirector — 替代旧 SyncPlanDirector
    SyncPlanDirectorWrapper  — 与旧版完全兼容（main.py 无需修改使用方式）
"""
from __future__ import annotations

import json
import logging
import os
import re
import time
from typing import Any, Dict, List, Optional, Set, Tuple

from openai import OpenAI

from core.agent import SyncPlanAgent
from core.chain_executor import (
    DIRECTION_VECTORS,
    INTERACT_ACTION,
    STAY_ACTION,
    PlayerRuntime,
    StepDecision,
    _decide_step_for_player,
    validate_chain,
    validate_chain_all_errors,
)
from core.deadlock_detector import (
    StructuredWaitDeadlockDetector,
    WaitDeadlockDetector,
)
from core.input_builder import build_input
from core.metrics import SyncPlanMetrics
from core.parser import SyncPlanResponseParser
from core.wait_parser import (
    WaitAgents,
    WaitCompound,
    WaitParseError,
    WaitValidationError,
    parse_wait,
)

logger = logging.getLogger(__name__)


# ================================================================
# 指令 → entity_chain 元素 解析（用于可视化 + 后期局面检测器接入）
# ================================================================

_INTERACT_RE = re.compile(r"^interact\(([a-z_]+\(\d+,\d+\))\)$")
_WAIT_ENTITY_RE = re.compile(r"wait_entity\(\s*([a-z_]+\(\d+,\d+\))")


def _instruction_to_entity(instr: str) -> str:
    """从一条指令里抽出"主体实体名"，没有则返回空串。

    供 agent.entity_chain 占位填充，后期局面检测器可替换为更丰富的实体追踪。
    """
    if not isinstance(instr, str):
        return ""
    m = _INTERACT_RE.match(instr)
    if m:
        return m.group(1)
    m = _WAIT_ENTITY_RE.search(instr)
    if m:
        return m.group(1)
    return ""


# ================================================================
# 主 Director
# ================================================================


class AdaptiveToMDirector:

    DEFAULT_MAX_LLM_CALLS_PER_EPISODE = 20
    DEFAULT_MAX_WAIT_STEPS = 100

    def __init__(
        self,
        config: dict,
        adapter,
        llm_client: Optional[OpenAI] = None,
        model_name: Optional[str] = None,
        temperature: float = 0.9,
        save_path: Optional[str] = None,
        rollout_mode: bool = False,
    ):
        self.config = config
        self.adapter = adapter
        self.temperature = temperature
        self.model_name = model_name or config.get("model_name", "deepseek-v3")
        self.num_agents = config.get("num_agents", 2)
        self.save_path = save_path
        
        # Zero shot mode配置
        self.zero_shot_mode = config.get("zero_shot_mode", False)
        # rollout_mode=True 时，RUNTIME_FAIL 直接结束本局（不重生成 chain），用于 GRPO 数据采集
        self.rollout_mode = rollout_mode or config.get("rollout_mode", False)

        # LLM client
        if llm_client is not None:
            self.client = llm_client
        else:
            self.client = OpenAI(
                api_key=config.get("api_key", ""),
                base_url=config.get("api_base_url", ""),
            )

        # 软闸 + 等待超时
        self.max_llm_calls_per_episode = int(
            config.get("max_llm_calls_per_episode", self.DEFAULT_MAX_LLM_CALLS_PER_EPISODE)
        )
        self.max_wait_steps = int(config.get("max_wait_steps", self.DEFAULT_MAX_WAIT_STEPS))

        # Layout / system prompt
        self.layout_name = (
            config.get("env_params", {}).get("layout_name")
            or config.get("layout_name")
            or "symmetric_room"
        )
        self.system_prompt = self._load_system_prompt()

        # Agents（使用 chain_executor 期望的简单构造：name = player1/player2）
        self.agents: List[SyncPlanAgent] = [
            SyncPlanAgent(agent_idx=0, name="player1"),
            SyncPlanAgent(agent_idx=1, name="player2"),
        ]

        # 让 main.py 可视化访问 adapter._render_prev_entities/_curr_entities 不报错
        if not hasattr(self.adapter, "_render_prev_entities"):
            self.adapter._render_prev_entities = {}
        if not hasattr(self.adapter, "_render_curr_entities"):
            self.adapter._render_curr_entities = {}

        # Metrics
        self.metrics_calc = SyncPlanMetrics(num_agents=self.num_agents)

        # Episode state（reset 中初始化）
        self.env = None
        self._walkable: Set[Tuple[int, int]] = set()
        self._facility_positions: Dict[str, Set[Tuple[int, int]]] = {}
        self._runtimes: List[Optional[PlayerRuntime]] = [None, None]
        self._prev_state: Optional[Dict[str, Any]] = None
        self._llm_calls_this_episode = 0
        self._chain_exhausted_log_done = False
        self._softgate_warned = False

        # 死锁检测
        self._wait_dl_threshold = config.get("wait_deadlock_threshold", 30)
        self._counter_dl = WaitDeadlockDetector(threshold=self._wait_dl_threshold)
        self._struct_dl = StructuredWaitDeadlockDetector()

        # 同步消融：None/full | wo_wait_agents | wo_wait_entity | wo_both | wo_deadlock
        self.sync_ablation = config.get("sync_ablation", None)


        # 持久化字段（main.py 直接读）
        self.step_history: List[Dict[str, Any]] = []
        self.llm_call_log: List[Dict[str, Any]] = []
        self.current_score: float = 0.0
        self._replan_count = 0   # 每次重新生成 chain 都计 1
        self._deadlock_count = 0
        self._last_call_latency = 0.0
        # 事件触发重规划结果：("success"|"failed", actual_retries)，由 force_replan 写入
        self._pending_replan_result: Optional[Tuple[str, int]] = None

        # 实时日志文件
        self._llm_log_file: Optional[str] = None
        self._step_log_file: Optional[str] = None
        self._step_log_file_jsonl: Optional[str] = None
        self._chain_log_file_jsonl: Optional[str] = None
        self._metrics_log_file: Optional[str] = None
        self._init_log_files()

    # ------------------------------------------------------------------
    # 环境绑定（必须）
    # ------------------------------------------------------------------

    def bind_env(self, env):
        """注入 env 引用，提取 walkable / facilities（一次性）。"""
        self.env = env
        # 用实际环境的 layout_name 覆盖 config 中的固定值（config 永远是 symmetric_room）
        self.layout_name = getattr(env.mdp, "layout_name", self.layout_name)
        self._walkable = set(tuple(p) for p in env.mdp.get_valid_player_positions())
        self._facility_positions = self._extract_facility_positions(env)

    @staticmethod
    def _extract_facility_positions(env) -> Dict[str, Set[Tuple[int, int]]]:
        out: Dict[str, Set[Tuple[int, int]]] = {
            "pot": set(), "onion_dispenser": set(), "dish_dispenser": set(),
            "serving": set(), "counter": set(),
        }
        terrain = env.mdp.terrain_mtx
        for y, row in enumerate(terrain):
            for x, ch in enumerate(row):
                if ch == "P":
                    out["pot"].add((x, y))
                elif ch == "O":
                    out["onion_dispenser"].add((x, y))
                elif ch == "D":
                    out["dish_dispenser"].add((x, y))
                elif ch == "S":
                    out["serving"].add((x, y))
                elif ch == "X":
                    out["counter"].add((x, y))
        return out

    # ------------------------------------------------------------------
    # Episode 生命周期
    # ------------------------------------------------------------------

    def reset(self):
        """每局开始前调用。"""
        for agent in self.agents:
            agent.reset()
        self._runtimes = [None, None]
        self._prev_state = None
        self._llm_calls_this_episode = 0
        self._chain_exhausted_log_done = False
        self._softgate_warned = False
        self._counter_dl.reset()
        self._struct_dl = StructuredWaitDeadlockDetector()
        self.step_history = []
        self.llm_call_log = []
        self.current_score = 0.0
        self._replan_count = 0
        self._deadlock_count = 0
        self._last_call_latency = 0.0
        self._pending_replan_result = None

        if hasattr(self.adapter, "reset_history"):
            self.adapter.reset_history()
        # 重置可视化 entity dict
        self.adapter._render_prev_entities = {}
        self.adapter._render_curr_entities = {}

        self._init_log_files()

    def update_score(self, score: float):
        self.current_score = float(score)

    # ------------------------------------------------------------------
    # 主入口：每帧调用
    # ------------------------------------------------------------------

    def act(
        self,
        step: int,
        state: Any,
        available_actions: List[List[str]] = None,
        env_string: str = "",
    ) -> Tuple[List[str], Dict]:
        """返回 (actions_str_list, info_dict)。

        actions_str: ['up'/'down'/'left'/'right'/'interact'/'stay', ...]
        """
        flags: List[str] = []

        if self.env is None:
            raise RuntimeError(
                "AdaptiveToMDirector.act() called before bind_env(env). "
                "Please call director.bind_env(env) once after env is created."
            )

        # 注入 _mdp 让 adapter.resolve_entity 能查 terrain
        if isinstance(state, dict) and "_mdp" not in state:
            state["_mdp"] = self.env.mdp

        # ── (1) 用 prev/curr 推进 done（move_to / face / interact）──
        if step > 1 and self._prev_state is not None and self._has_runtimes():
            self._advance_done_via_prev_curr(self._prev_state, state, step, flags)

        # ── (2) 若 chain 未生成 / 已耗尽 → 触发 LLM 生成 ──
        need_gen = not self._has_runtimes() or self._all_runtimes_exhausted()
        if need_gen and not self._soft_gate_hit():
            ok = self._generate_chains_with_retry(step, flags)
            if not ok:
                # 软闸命中
                return self._stay_actions(step, flags, reason="soft_gate")

        # 软闸命中后兜底
        if self._soft_gate_hit():
            return self._stay_actions(step, flags, reason="soft_gate")

        # ── (3) 决策本帧动作（含运行期失败重试）──
        decisions = self._decide_with_runtime_retry(state, step, flags)
        if decisions is None:
            return self._stay_actions(step, flags, reason="soft_gate")

        # ── (4) wait advance / wait timeout / 死锁 ──
        decisions = self._handle_wait_and_deadlock(decisions, state, step, flags)
        if decisions is None:
            return self._stay_actions(step, flags, reason="soft_gate")

        # ── (5) start 事件（每条指令首次进入时记录一次）──
        for rt in self._runtimes:
            if rt is None or not rt.has_more:
                continue
            if rt.cursor not in rt.started_indices:
                rt.agent.record_event(
                    event_type="start",
                    instruction_text=rt.current,
                    instruction_index=rt.cursor + 1,
                    step=step,
                )
                rt.started_indices.add(rt.cursor)

        # ── (6) 转字符串 + 落账 step_history ──
        actions_str = [self._action_to_name(d.action) for d in decisions]
        # 同时计算 env 描述串（供 wrapper 喂给 main.py）
        actions_env_str = self._actions_to_env_strings([d.action for d in decisions])
        self._record_step(step, decisions, actions_str, flags)

        # ── (7) 保存 prev_state ──
        self._prev_state = state

        return actions_str, {"actions_env_str": actions_env_str}

    # ------------------------------------------------------------------
    # 步骤辅助
    # ------------------------------------------------------------------

    def _has_runtimes(self) -> bool:
        return self._runtimes[0] is not None and self._runtimes[1] is not None

    def _all_runtimes_exhausted(self) -> bool:
        return all(rt is not None and not rt.has_more for rt in self._runtimes)

    def _soft_gate_hit(self) -> bool:
        if self._llm_calls_this_episode >= self.max_llm_calls_per_episode:
            if not self._softgate_warned:
                logger.warning(
                    f"[Director] LLM call soft-gate hit "
                    f"({self._llm_calls_this_episode}/{self.max_llm_calls_per_episode}). "
                    f"All players will return 'stay' for the rest of the episode."
                )
                self._softgate_warned = True
            return True
        return False

    def _stay_actions(self, step: int, flags: List[str], reason: str) -> Tuple[List[str], Dict]:
        actions = ["stay", "stay"]
        flags.append(f"[STAY_FALLBACK] reason={reason}")
        # env 描述串：'stay at (x,y)'
        env_strs = self._actions_to_env_strings([STAY_ACTION, STAY_ACTION])
        # 仍然需要落账 step_history 一条简化记录
        rec = {
            "step": step,
            "actions": actions,
            "low_level_actions": [str(STAY_ACTION), str(STAY_ACTION)],
            "parsed": {},
            "response": f"[stay-fallback:{reason}]",
            "latency": 0.0,
            "input_tokens": 0,
            "output_tokens": 0,
            "flags": flags,
            "chains": {
                f"agent_{a.agent_idx}": a.chain_snapshot for a in self.agents
            },
            "correction_type": "normal",
        }
        self.step_history.append(rec)
        self._flush_step_record(rec)
        return actions, {"actions_env_str": env_strs}

    # ------------------------------------------------------------------
    # done 推进（move_to / face / interact）
    # ------------------------------------------------------------------

    def _advance_done_via_prev_curr(
        self, prev_state: Any, curr_state: Any, step: int, flags: List[str]
    ):
        for rt in self._runtimes:
            if rt is None or not rt.has_more:
                continue
            instr = rt.current
            if instr is None:
                continue
            # wait 由 act 内 evaluate_wait 自处理（advance/is_wait），跳过
            if (instr.startswith("wait_entity(") or instr.startswith("wait_agents(")
                    or " & " in instr or " | " in instr):
                continue
            try:
                done = self.adapter.check_task_completion(
                    instr, prev_state, curr_state, agent_idx=rt.agent.agent_idx,
                )
            except Exception as e:  # noqa: BLE001
                logger.warning(
                    f"[Director] check_task_completion error for {rt.agent.name} "
                    f"on '{instr}': {e}"
                )
                done = False
            if done:
                rt.agent.record_event(
                    event_type="done",
                    instruction_text=instr,
                    instruction_index=rt.cursor + 1,
                    step=step,
                )
                rt.cursor += 1
                self._sync_agent_pop(rt.agent)
                flags.append(f"[DONE] {rt.agent.name}: '{instr}'")

    @staticmethod
    def _sync_agent_pop(agent: SyncPlanAgent):
        """让 agent.subtask_chain 与 PlayerRuntime.cursor 同步：弹出已完成那条。"""
        if agent.subtask_chain:
            agent.subtask_chain.pop(0)
        if agent.entity_chain:
            agent.entity_chain.pop(0)
        if agent.subtask_chain:
            agent.current_task = agent.subtask_chain[0]

    # ------------------------------------------------------------------
    # 决策 + 运行期失败重试
    # ------------------------------------------------------------------

    def _decide_with_runtime_retry(
        self, state: Any, step: int, flags: List[str]
    ) -> Optional[List[StepDecision]]:
        """决策本帧动作；任意 player.fail_reason → 重生成 chain 并重新决策。"""
        for _attempt in range(self.max_llm_calls_per_episode + 1):
            rt1, rt2 = self._runtimes[0], self._runtimes[1]
            d1 = _decide_step_for_player(
                rt1, rt2, state, self.adapter, self._walkable, self.agents, step,
                sync_ablation=self.sync_ablation,
            )
            d2 = _decide_step_for_player(
                rt2, rt1, state, self.adapter, self._walkable, self.agents, step,
                sync_ablation=self.sync_ablation,
            )
            if d1.fail_reason is None and d2.fail_reason is None:
                return [d1, d2]

            # 运行期失败
            reasons = []
            if d1.fail_reason:
                reasons.append(f"player1: {d1.fail_reason}")
            if d2.fail_reason:
                reasons.append(f"player2: {d2.fail_reason}")
            fail_str = ' | '.join(reasons)
            flags.append(f"[RUNTIME_FAIL] {fail_str}")
            logger.info(f"[Director] runtime fail: {reasons}")

            if self.rollout_mode:
                # rollout 模式：直接结束本局，在最后一条 log 上打 runtime_fail 标记
                if self.llm_call_log:
                    last_entry = self.llm_call_log[-1]
                    last_entry["runtime_fail"] = True
                    last_entry["runtime_fail_reason"] = fail_str
                    self._flush_llm_log()
                return None

            # 正式运行：重生成 chain
            for agent in self.agents:
                agent.break_chain(step, reason="runtime_fail")
            ok = self._generate_chains_with_retry(step, flags, current_state=state)
            if not ok:
                return None
        return None

    # ------------------------------------------------------------------
    # wait + 死锁
    # ------------------------------------------------------------------

    def _handle_wait_and_deadlock(
        self, decisions: List[StepDecision], state: Any, step: int, flags: List[str]
    ) -> Optional[List[StepDecision]]:
        # wait_steps / wait_timeout
        need_regen_reason: Optional[str] = None
        for rt, d in zip(self._runtimes, decisions):
            if rt is None or not rt.has_more:
                continue
            if d.is_wait and not d.advance:
                rt.wait_steps += 1
                if rt.wait_steps > self.max_wait_steps:
                    need_regen_reason = (
                        f"{rt.agent.name} wait_steps>{self.max_wait_steps} on '{rt.current}'"
                    )
                    flags.append(f"[WAIT_TIMEOUT] {need_regen_reason}")
                    break
            else:
                rt.wait_steps = 0

        if need_regen_reason:
            for agent in self.agents:
                agent.break_chain(step, reason="wait_timeout")
            ok = self._generate_chains_with_retry(step, flags, current_state=state)
            if not ok:
                return None
            return self._decide_with_runtime_retry(state, step, flags)

        # wait advance：cursor++ 并落 done 事件
        for rt, d in zip(self._runtimes, decisions):
            if rt is None or not rt.has_more:
                continue
            if d.advance and d.is_wait:
                rt.agent.record_event(
                    event_type="done",
                    instruction_text=rt.current,
                    instruction_index=rt.cursor + 1,
                    step=step,
                )
                rt.cursor += 1
                self._sync_agent_pop(rt.agent)
                flags.append(f"[DONE] {rt.agent.name}: '{rt.chain[rt.cursor - 1]}'")

        # 计数器死锁
        chained = [r for r in self._runtimes if r is not None and r.has_more]
        all_in_wait = bool(chained) and all(
            decisions[r.agent.agent_idx].is_wait for r in chained
        )
        no_progress = all_in_wait and not any(
            decisions[r.agent.agent_idx].advance for r in chained
        )
        if (self.sync_ablation != "wo_deadlock"
                and self._counter_dl.update(all_in_wait, no_progress)):
            self._deadlock_count += 1
            flags.append("[DEADLOCK] counter-style wait deadlock → regen")
            for agent in self.agents:
                agent.break_chain(step, reason="counter_deadlock")
            self._counter_dl.reset()

            if self.rollout_mode:
                # rollout 模式：死锁直接结束本局，复用 runtime_fail 标记
                fail_str = "counter_deadlock"
                if self.llm_call_log:
                    last_entry = self.llm_call_log[-1]
                    last_entry["runtime_fail"] = True
                    last_entry["runtime_fail_reason"] = fail_str
                    self._flush_llm_log()
                logger.info(f"[Director] rollout_mode deadlock fail: {fail_str}")
                return None

            ok = self._generate_chains_with_retry(step, flags, current_state=state)
            if not ok:
                return None
            return self._decide_with_runtime_retry(state, step, flags)

        # 结构化死锁
        wait_map: Dict[str, Any] = {}
        for rt, d in zip(self._runtimes, decisions):
            if rt is None or not rt.has_more:
                continue
            if d.is_wait and not d.advance:
                instr = rt.current
                if instr and "wait_agents(" in instr:
                    try:
                        parsed_w = parse_wait(instr, valid_agents=["player1", "player2"])
                        if isinstance(parsed_w, (WaitAgents, WaitCompound)):
                            wait_map[rt.agent.name] = parsed_w
                    except (WaitParseError, WaitValidationError):
                        pass
        if (self.sync_ablation != "wo_deadlock"
                and self._struct_dl.check(wait_map)):
            self._deadlock_count += 1
            flags.append("[DEADLOCK] structured wait_agents cycle → regen")
            for agent in self.agents:
                agent.break_chain(step, reason="struct_deadlock")
            self._struct_dl = StructuredWaitDeadlockDetector()

            if self.rollout_mode:
                # rollout 模式：死锁直接结束本局，复用 runtime_fail 标记
                fail_str = "struct_deadlock"
                if self.llm_call_log:
                    last_entry = self.llm_call_log[-1]
                    last_entry["runtime_fail"] = True
                    last_entry["runtime_fail_reason"] = fail_str
                    self._flush_llm_log()
                logger.info(f"[Director] rollout_mode deadlock fail: {fail_str}")
                return None

            ok = self._generate_chains_with_retry(step, flags, current_state=state)
            if not ok:
                return None
            return self._decide_with_runtime_retry(state, step, flags)

        return decisions

    # ------------------------------------------------------------------
    # LLM chain 生成（无限重试 + 软闸）
    # ------------------------------------------------------------------

    def _generate_chains_with_retry(
        self, step: int, flags: List[str], current_state: Any = None
    ) -> bool:
        """循环调用 LLM 直到生成出合法 chain；超过软闸返回 False。"""
        if step > 1:
            self._replan_count += 1

        while True:
            if self._soft_gate_hit():
                return False
            self._llm_calls_this_episode += 1

            t0 = time.time()
            response_text = ""
            usage = {"input_tokens": 0, "output_tokens": 0}
            err: Optional[str] = None
            try:
                user_input = build_input(self.env, self.layout_name)
                messages = [
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": user_input},
                ]
                completion = self._call_llm_raw(messages)
                response_text = completion["text"]
                usage = completion["usage"]
            except Exception as e:  # noqa: BLE001
                err = f"llm_api_error: {e}"
                # 429/限流退避：避免无退避自旋重试进一步放大限流
                _es = str(e).lower()
                if any(k in _es for k in ("429", "too many", "rate", "limit", "overloaded")):
                    _delay = 2.0 + 1.5 * (self._llm_calls_this_episode % 4)
                    time.sleep(min(_delay, 6.0))

            self._last_call_latency = time.time() - t0

            c1: List[str] = []
            c2: List[str] = []
            if err is None:
                try:
                    c1, c2 = SyncPlanResponseParser.parse_dual_chain(response_text)
                except (ValueError, KeyError) as e:
                    err = f"parse_error: {e}"

            # validate_errors 用于 reward 计算（逐条统计成功/失败数）
            validate_errors: Optional[List[str]] = None
            validate_total_p1: int = 0
            validate_total_p2: int = 0

            if err is None:
                # 先用快速校验决定是否重试（遇到第一个错误即停）
                err1 = validate_chain(
                    c1, c2, "player1", "player2", self._walkable, self._facility_positions,
                )
                if err1:
                    err = f"validate_p1: {err1}"
                else:
                    err2 = validate_chain(
                        c2, c1, "player2", "player1", self._walkable, self._facility_positions,
                    )
                    if err2:
                        err = f"validate_p2: {err2}"

                if err:
                    # 只要有任何校验失败，统一做逐条完整校验，收集所有错误供 reward 计算
                    errs_p1, total_p1 = validate_chain_all_errors(
                        c1, c2, "player1", "player2", self._walkable, self._facility_positions,
                    )
                    errs_p2, total_p2 = validate_chain_all_errors(
                        c2, c1, "player2", "player1", self._walkable, self._facility_positions,
                    )
                    validate_errors = errs_p1 + errs_p2
                    validate_total_p1 = total_p1
                    validate_total_p2 = total_p2

            log_entry = {
                "step": step,
                "module": "infer",
                "attempt": self._llm_calls_this_episode,
                "prompt": [
                    {"role": "system", "content": self.system_prompt + "..."},
                    {"role": "user", "content": user_input},
                ],
                "response": response_text,
                "input_tokens": usage["input_tokens"],
                "output_tokens": usage["output_tokens"],
                "latency": round(self._last_call_latency, 2),
                "retries": 0,
                "flags": [] if err is None else [f"[CHAIN_GEN_FAIL] {err}"],
                "error": err,
                # 逐条校验结果（仅 validate_p1/p2 时存在，供 reward 计算使用）
                "validate_errors": validate_errors,
                "validate_total_p1": validate_total_p1 if validate_errors is not None else None,
                "validate_total_p2": validate_total_p2 if validate_errors is not None else None,
                # 是否被动态事件 replan 替换（True 时该样本不应作为训练数据）
                "superseded_by_event_replan": False,
            }
            self.llm_call_log.append(log_entry)
            self._flush_llm_log()

            if err is None:
                # 成功：建 runtime + 同步 agent.chain
                ent1 = [_instruction_to_entity(s) for s in c1]
                ent2 = [_instruction_to_entity(s) for s in c2]
                self.agents[0].create_chain(step, c1, source="infer", entities=ent1)
                self.agents[1].create_chain(step, c2, source="infer", entities=ent2)
                self._runtimes[0] = PlayerRuntime(agent=self.agents[0], chain=c1)
                self._runtimes[1] = PlayerRuntime(agent=self.agents[1], chain=c2)
                flags.append(
                    f"[CHAIN_GEN_OK] attempt={self._llm_calls_this_episode}, "
                    f"|p1|={len(c1)}, |p2|={len(c2)}"
                )
                logger.info(
                    f"[Director] chain generated (attempt {self._llm_calls_this_episode}): "
                    f"|p1|={len(c1)} |p2|={len(c2)}"
                )
                return True

            # 失败 → 继续重试
            logger.warning(
                f"[Director] chain gen attempt {self._llm_calls_this_episode} failed: {err}"
            )

    def _call_llm_raw(self, messages: list) -> Dict[str, Any]:
        model_lower = self.model_name.lower()
        is_pro = "pro" in model_lower
        # 本地 vLLM（localhost/127.0.0.1）不支持 reasoning_effort，跳过
        base_url = getattr(self.client, "base_url", "") or ""
        is_local = "localhost" in str(base_url) or "127.0.0.1" in str(base_url)
        extra_body = {} if (is_pro or is_local) else {"reasoning_effort": "none"}

        print(
            f"[_call_llm_raw] model={self.model_name}  base_url={base_url}"
            f"  is_local={is_local}  extra_body={extra_body}",
            flush=True,
        )
        logger.info(
            "[Director._call_llm_raw] model=%s  base_url=%s  is_local=%s  extra_body=%s",
            self.model_name, base_url, is_local, extra_body,
        )
        logger.debug(
            "[Director._call_llm_raw] messages=%s",
            json.dumps(messages, ensure_ascii=False)[:500],
        )

        t0 = time.time()
        try:
            completion = self.client.chat.completions.create(
                messages=messages,
                model=self.model_name,
                temperature=self.temperature,
                max_tokens=getattr(self, "max_tokens", 2048),
                extra_body=extra_body,
            )
        except Exception as e:
            print(f"[_call_llm_raw] ERROR: {e}", flush=True)
            raise
        latency = time.time() - t0
        text = completion.choices[0].message.content or ""
        usage = {"input_tokens": 0, "output_tokens": 0}
        if hasattr(completion, "usage") and completion.usage:
            usage["input_tokens"] = getattr(completion.usage, "prompt_tokens", 0)
            usage["output_tokens"] = getattr(completion.usage, "completion_tokens", 0)

        print(
            f"[_call_llm_raw] OK  latency={latency:.2f}s"
            f"  in={usage['input_tokens']}  out={usage['output_tokens']}"
            f"  system={self.system_prompt}, user={messages[-1]['content']}  response_head={text}",
            flush=True,
        )
        logger.info(
            "[Director._call_llm_raw] OK  latency=%.2fs  in=%d  out=%d  response_head=%s",
            latency, usage["input_tokens"], usage["output_tokens"], text,
        )
        return {"text": text, "usage": usage}

    # ------------------------------------------------------------------
    # action 对象 → 字符串名（main.py 期望的）
    # ------------------------------------------------------------------

    @staticmethod
    def _action_to_name(action) -> str:
        """Action.STAY / Action.INTERACT / Direction.* → 'stay'/'interact'/'up' 等。"""
        if action is INTERACT_ACTION or action == INTERACT_ACTION:
            return "interact"
        if action is STAY_ACTION or action == STAY_ACTION:
            return "stay"
        # 方向：先尝试字符串
        if isinstance(action, str) and action in DIRECTION_VECTORS:
            return action
        # 尝试反查 (dx,dy)
        try:
            tup = tuple(action)
            for name, vec in DIRECTION_VECTORS.items():
                if tup == vec:
                    return name
        except Exception:
            pass
        # 退化处理
        s = str(action).lower()
        for name in DIRECTION_VECTORS:
            if name in s:
                return name
        if "interact" in s:
            return "interact"
        return "stay"

    def _actions_to_env_strings(self, actions: List[Any]) -> List[str]:
        """将 Action 对象 反查 env.to_mdp_action[i] 字典 得到 main.py 期望的描述串。

        如果特定 player 在当前状态下不能执行该动作（例如走不过去），
        都退化为 'stay at <pos>'。
        """
        out: List[str] = []
        if self.env is None:
            # 没有 env，只能返回裸 'stay'（不会被 main.py 接受，但此处不可能发生）
            return ["stay"] * len(actions)
        # 刷新 to_mdp_action 表（必须：state 变了，表也要变）
        try:
            self.env.get_avaliabe_actions()
        except Exception:  # noqa: BLE001
            pass
        for i, action in enumerate(actions):
            mapping = self.env.to_mdp_action[i]
            # 反查：val == action 的 key
            chosen: Optional[str] = None
            for desc, mapped in mapping.items():
                if mapped is action or mapped == action:
                    chosen = desc
                    break
            if chosen is None:
                # 退化：找 'stay at ...'
                for desc, mapped in mapping.items():
                    if mapped is STAY_ACTION or mapped == STAY_ACTION:
                        chosen = desc
                        break
            if chosen is None:
                chosen = "stay"
            out.append(chosen)
        return out

    # ------------------------------------------------------------------
    # 落账与持久化
    # ------------------------------------------------------------------

    def _record_step(
        self,
        step: int,
        decisions: List[StepDecision],
        actions_str: List[str],
        flags: List[str],
    ):
        rec = {
            "step": step,
            "actions": actions_str,
            "low_level_actions": [str(d.action) for d in decisions],
            "parsed": {},
            "response": "[chain-driven]",
            "latency": self._last_call_latency,
            "input_tokens": 0,
            "output_tokens": 0,
            "flags": flags,
            "chains": {
                f"agent_{a.agent_idx}": a.chain_snapshot for a in self.agents
            },
        }
        self.step_history.append(rec)
        self._flush_step_record(rec)
        self._save_step_metrics(step)

    def _init_log_files(self):
        if not self.save_path:
            return
        os.makedirs(self.save_path, exist_ok=True)
        self._llm_log_file = os.path.join(self.save_path, "llm_call_log.yaml")
        self._step_log_file = os.path.join(self.save_path, "syncplan_step_history.yaml")
        self._step_log_file_jsonl = os.path.join(self.save_path, "syncplan_step_history.jsonl")
        self._chain_log_file_jsonl = os.path.join(self.save_path, "chain_log.jsonl")
        self._metrics_log_file = os.path.join(self.save_path, "metrics_per_step.jsonl")
        for f in (
            self._llm_log_file, self._step_log_file, self._step_log_file_jsonl,
            self._chain_log_file_jsonl, self._metrics_log_file,
        ):
            try:
                with open(f, "w") as fh:
                    fh.write("")
            except Exception:  # noqa: BLE001
                pass

    def _flush_step_record(self, rec: Dict[str, Any]):
        if self._step_log_file:
            try:
                import yaml as _yaml
                with open(self._step_log_file, "w", encoding="utf-8") as f:
                    _yaml.dump(self.step_history, f, default_flow_style=False, allow_unicode=True)
            except Exception as e:  # noqa: BLE001
                logger.warning(f"[Director] failed to write step yaml: {e}")
        if self._step_log_file_jsonl:
            try:
                with open(self._step_log_file_jsonl, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
            except Exception:
                pass

    def _flush_llm_log(self):
        if not self._llm_log_file:
            return
        try:
            import yaml as _yaml
            with open(self._llm_log_file, "w", encoding="utf-8") as f:
                _yaml.dump(self.llm_call_log, f, default_flow_style=False, allow_unicode=True)
        except Exception as e:  # noqa: BLE001
            logger.warning(f"[Director] failed to write llm log: {e}")

    def _save_step_metrics(self, step: int):
        if not self._metrics_log_file:
            return
        try:
            total_latency = sum(r.get("latency", 0.0) for r in self.step_history)
            record = {
                "step": step,
                "replan_count": self._replan_count,
                "deadlock_count": self._deadlock_count,
                "llm_call_count": len(self.llm_call_log),
                "cumulative_latency": round(total_latency, 2),
                "avg_latency": round(total_latency / step, 2) if step > 0 else 0,
            }
            with open(self._metrics_log_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        except Exception as e:  # noqa: BLE001
            logger.warning(f"[Director] failed to write step metrics: {e}")

    # ------------------------------------------------------------------
    # 事件触发重规划（Event-Triggered Replan）
    # ------------------------------------------------------------------

    def force_replan(
        self,
        event_type: str,
        max_retries: int = 3,
        step: int = 0,
    ) -> bool:
        """事件触发重规划：重置 _runtimes 并重新生成任务链，支持有限次重试。

        Args:
            event_type: 触发重规划的事件类型（用于日志）
            max_retries: 最大重试次数（默认 3）
            step: 当前步数（用于日志）

        Returns:
            True  — 重规划成功（_runtimes 已更新为新链）
            False — 全部重试失败（_runtimes 保持原状，回退到旧任务链）
        """
        # 软闸已触发，直接跳过
        if self._soft_gate_hit():
            logger.info(
                f"[EVENT_REPLAN] step={step} soft_gate_hit, skip force_replan"
            )
            self._pending_replan_result = ("failed", 0)
            return False

        # 保存当前 _runtimes 快照，失败时回退
        saved_runtimes = list(self._runtimes)

        last_err: str = ""
        for attempt in range(1, max_retries + 1):
            # 软闸在重试过程中触发，立即停止
            if self._soft_gate_hit():
                logger.warning(
                    f"[EVENT_REPLAN] step={step} soft_gate_hit during retry {attempt}/{max_retries}, "
                    f"fallback to existing chain"
                )
                self._runtimes = saved_runtimes
                self._pending_replan_result = ("failed", attempt - 1)
                return False

            # 重置 runtimes，强制重新生成
            self._runtimes = [None, None]
            flags_tmp: List[str] = []

            try:
                ok = self._generate_chains_with_retry(step, flags_tmp)
            except Exception as e:  # noqa: BLE001
                ok = False
                last_err = f"exception: {e}"

            if ok:
                actual_retries = attempt - 1  # 第1次尝试成功则 retries=0
                self._pending_replan_result = ("success", actual_retries)
                logger.info(
                    f"[EVENT_REPLAN] step={step} event={event_type} "
                    f"replan succeeded on attempt {attempt}/{max_retries}"
                )
                # 标记被本次动态事件 replan 直接打断的上一条成功链
                # 本次 replan 共产生了 attempt 条新记录（含失败重试），排除它们
                # 只标记最近一条：它是被外部扰动直接打断的那条链，reward 信号无效
                # 更早的成功链（如死锁 replan 产生的）已经执行完毕，不受本次事件影响
                for entry in reversed(self.llm_call_log[:-attempt]):
                    if entry.get("error") is None and not entry.get("superseded_by_event_replan", False):
                        entry["superseded_by_event_replan"] = True
                        logger.info(
                            f"[EVENT_REPLAN] marked log_entry step={entry.get('step')} "
                            f"attempt={entry.get('attempt')} as superseded_by_event_replan"
                        )
                        break
                self._flush_llm_log()
                return True

            # 本次失败，提取原因
            fail_flags = [f for f in flags_tmp if "FAIL" in f or "error" in f.lower()]
            last_err = fail_flags[0] if fail_flags else "unknown"

            if attempt < max_retries:
                print(
                    f"⚠️  [EVENT_REPLAN] retry {attempt}/{max_retries} "
                    f"step={step} reason={last_err}",
                    flush=True,
                )
                logger.warning(
                    f"[EVENT_REPLAN] retry {attempt}/{max_retries} step={step} reason={last_err}"
                )

        # 全部重试失败：回退到旧任务链
        self._runtimes = saved_runtimes
        self._pending_replan_result = ("failed", max_retries)
        print(
            f"❌ [EVENT_REPLAN] all retries exhausted step={step}, fallback to existing chain",
            flush=True,
        )
        logger.error(
            f"[EVENT_REPLAN] all retries exhausted step={step} event={event_type}, "
            f"fallback to existing chain. last_err={last_err}"
        )
        return False

    # ------------------------------------------------------------------
    # main.py 收尾使用
    # ------------------------------------------------------------------

    def get_episode_metrics(
        self,
        score: float = 0,
        event_completed: bool = False,
        task_chain_details: Optional[List[Any]] = None,
        completion_steps: int = 0,
        movement_steps: int = 0,
        completion_time: float = 0.0,
        events_triggered: int = 0,
        events_affected_steps: int = 0,
        event_replan_count: Optional[int] = None,
        event_replan_success_count: Optional[int] = None,
        event_replan_fail_count: Optional[int] = None,
        **_kwargs,
    ) -> Dict[str, Any]:
        return self.metrics_calc.compute_episode_metrics(
            replan_count=self._replan_count,
            total_steps=len(self.step_history),
            event_completed=event_completed,
            deadlock_count=self._deadlock_count,
            llm_call_count=len(self.llm_call_log),
            task_chain_details=task_chain_details,
            completion_steps=completion_steps,
            movement_steps=movement_steps,
            completion_time=completion_time,
            events_triggered=events_triggered,
            events_affected_steps=events_affected_steps,
            event_replan_count=event_replan_count,
            event_replan_success_count=event_replan_success_count,
            event_replan_fail_count=event_replan_fail_count,
        )

    def save_agent_logs(self):
        if not self.save_path:
            return
        for agent in self.agents:
            exec_path = os.path.join(self.save_path, f"agent_{agent.agent_idx}_execution.jsonl")
            with open(exec_path, "w", encoding="utf-8") as f:
                for line in agent.get_execution_log_jsonl():
                    f.write(line + "\n")
            chain_path = os.path.join(self.save_path, f"agent_{agent.agent_idx}_chains.jsonl")
            with open(chain_path, "w", encoding="utf-8") as f:
                for line in agent.get_chain_history_jsonl():
                    f.write(line + "\n")
            summary_path = os.path.join(self.save_path, f"agent_{agent.agent_idx}_summary.json")
            with open(summary_path, "w", encoding="utf-8") as f:
                json.dump(agent.get_summary(), f, indent=2, ensure_ascii=False)

    # eia_collector 占位（旧 main.py 写过 syncplan_director.eia_collector，新方案不再支持 EIA）
    @property
    def eia_collector(self):
        return None

    # ------------------------------------------------------------------
    # System prompt 加载（与蒸馏一致）
    # ------------------------------------------------------------------

    def _load_system_prompt(self) -> str:
        env_name = self.config.get("env_name", "overcooked")
        syncplan_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        
        # 优先使用配置中指定的env_fragments路径
        env_fragments_path = self.config.get("env_fragments_path")
        if not env_fragments_path:
            # 如果没有指定，使用默认路径
            env_fragments_path = os.path.join(syncplan_root, "prompts", env_name, "env_fragments.yaml")
        
        if os.path.exists(env_fragments_path):
            try:
                import yaml as _yaml
                with open(env_fragments_path, "r", encoding="utf-8") as f:
                    data = _yaml.safe_load(f) or {}
                
                # 优先使用 training_instruction（与 SFT 训练时的 system prompt 一致）
                ti = data.get("training_instruction", "").strip()
                if ti:
                    logger.info(
                        "[Director._load_system_prompt] using training_instruction "
                        "(%d chars) instead of distill_system_prompt_base", len(ti)
                    )
                    return ti

                # 获取zero_shot_mode配置，默认为false（使用few shot）
                if self.zero_shot_mode:
                    # Zero shot模式：仅使用基础prompt
                    sp = data.get("distill_system_prompt_base", "")
                else:
                    # Few shot模式：基础prompt + 示例
                    base_prompt = data.get("distill_system_prompt_base", "")
                    few_shot_examples = data.get("few_shot_examples", "")
                    
                    # 将基础prompt中的"Output the JSON object now."替换为few shot示例
                    if base_prompt and few_shot_examples:
                        sp = base_prompt.replace("Output the JSON object now.", few_shot_examples + "\n\n  Output the JSON object now.")
                    else:
                        sp = base_prompt
                
                if sp:
                    return sp
            except Exception as e:  # noqa: BLE001
                logger.warning(f"[Director] failed to load env_fragments from {env_fragments_path}: {e}")
        else:
            logger.warning(f"[Director] env_fragments file not found: {env_fragments_path}")
        
        return "You are a centralized Director coordinating a cooperative multi-agent team."



# ================================================================
# Wrapper：把 Director 伪装成两个 agent 给 main.py 用
# ================================================================


class SyncPlanDirectorWrapper:
    """与旧 wrapper 接口完全兼容。

    机制：
      - player_id=0 的 act() 触发 Director 计算两个玩家的动作
      - player_id=1 的 act() 取缓存
      - 每帧 Director 只跑一次
    """

    _director: Optional[AdaptiveToMDirector] = None
    _cached_actions: Dict[int, str] = {}
    _cached_step: int = -1

    def __init__(
        self,
        player_id: int,
        director: Optional[AdaptiveToMDirector] = None,
        save_path: Optional[str] = None,
        debug_mode: bool = False,
        **_kwargs,
    ):
        self.player_id = player_id
        self.save_path = save_path
        self.debug_mode = debug_mode
        if player_id == 0 and director is not None:
            SyncPlanDirectorWrapper._director = director
            SyncPlanDirectorWrapper._cached_actions = {}
            SyncPlanDirectorWrapper._cached_step = -1

    def act(self, step: int, state: Any, av_action: list, env_string: str) -> str:
        if step != SyncPlanDirectorWrapper._cached_step:
            assert SyncPlanDirectorWrapper._director is not None, "Director not initialized"
            _, info = SyncPlanDirectorWrapper._director.act(
                step=step,
                state=state,
                available_actions=av_action,
                env_string=env_string,
            )
            env_strs = info.get("actions_env_str") or ["stay", "stay"]
            SyncPlanDirectorWrapper._cached_actions = {i: a for i, a in enumerate(env_strs)}
            SyncPlanDirectorWrapper._cached_step = step
        return SyncPlanDirectorWrapper._cached_actions.get(self.player_id, "stay")

    def update_memory(self, ego_info, partner_info):
        pass

    def save_string(self, step, title, string, save_in_shared_file=False):
        if self.debug_mode or not self.save_path:
            return
        if string is None:
            return
        if save_in_shared_file:
            file_path = os.path.join(self.save_path, "public_log.txt")
        else:
            file_path = os.path.join(self.save_path, "syncplan_director_log.txt")
        with open(file_path, "a") as f:
            if step:
                f.write(f"==== time {step} ====\n")
            if title:
                f.write(f"==== {title} ====\n")
            if string:
                f.write(f"{string}\n")
            f.write("\n")

    def get_episode_metrics(self, **kwargs):
        if self.player_id == 0 and SyncPlanDirectorWrapper._director:
            return SyncPlanDirectorWrapper._director.get_episode_metrics(**kwargs)
        return {}

    def reset(self):
        if self.player_id == 0 and SyncPlanDirectorWrapper._director:
            SyncPlanDirectorWrapper._director.reset()
            SyncPlanDirectorWrapper._cached_actions = {}
            SyncPlanDirectorWrapper._cached_step = -1
