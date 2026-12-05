"""Load RL training run data for visualization.

Supports both:
- Orchestrator runs: state.json + manifest.json + reward_records.jsonl (rich)
- single_node_loop runs: state.json + grpo_data.jsonl + grpo_data.jsonl.meta.jsonl + train.log
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class IterData:
    iteration: int
    stage: str
    started_at: float = 0.0
    updated_at: float = 0.0
    duration_s: float = 0.0
    stage_attempt: int = 0
    last_error: str = ""
    metrics: Dict[str, Any] = field(default_factory=dict)
    manifest: Dict[str, Any] = field(default_factory=dict)
    reward_records: List[Dict[str, Any]] = field(default_factory=list)
    kill_stats: Optional[Dict[str, Any]] = None
    # --- single_node_loop 额外字段 ---
    grpo_samples: List[Dict[str, Any]] = field(default_factory=list)
    meta_records: List[Dict[str, Any]] = field(default_factory=list)
    train_steps: List[Dict[str, Any]] = field(default_factory=list)
    # --- 分析指标（由 _compute_rollout_analytics 计算）---
    rollout_analytics: Optional[Dict[str, Any]] = None


@dataclass
class NodeHealthRecord:
    host: str
    port: int = 8090
    healthy: bool = False
    gpu_ids: List[int] = field(default_factory=list)
    gpu_available: int = 0
    gpu_total: int = 0
    tasks_running: int = 0
    tasks_total: int = 0
    shared_disk_free_gb: float = 0.0
    uptime_s: float = 0.0
    hostname: str = ""


@dataclass
class NodeHealthSnapshot:
    ts: float = 0.0
    iteration: int = 0
    event: str = ""
    nodes: List[NodeHealthRecord] = field(default_factory=list)


@dataclass
class RunData:
    log_dir: Path
    run_id: str = ""
    actor_checkpoint: str = ""
    gpu_plan: str = ""
    iterations: List[IterData] = field(default_factory=list)
    tb_scalars: Dict[str, List[tuple]] = field(default_factory=dict)
    node_health: List[NodeHealthSnapshot] = field(default_factory=list)


# ---------------------------------------------------------------------------
# 解析 train.log (文本格式) → 结构化 step metrics
#
# 兼容两种格式：
#   1) 旧 single_node_loop 文本格式：
#      [step 5/100] loss=0.123 policy=0.04 kl=1e-4 lr=1e-6 reward_avg=0.5 | 2.3s/step
#   2) TRL GRPOTrainer 的 dict 格式（每行一个 Python dict repr，单引号）：
#      {'loss': -0.0131, 'grad_norm': 0.20, 'learning_rate': 1e-06,
#       'kl': 2.4e-4, 'entropy': 0.036, 'epoch': 0.07,
#       'offline_reward': 0.08, 'offline_reward_std': 0.014,
#       'clip_ratio/low_mean': 0.0, 'clip_ratio/high_mean': 0.0,
#       'clip_ratio/region_mean': 0.0, ...}
# ---------------------------------------------------------------------------
_TRAIN_STEP_RE = re.compile(
    r"\[step\s+(\d+)/(\d+)\]\s+"
    r"loss=([\-\d.]+)\s+"
    r"policy=([\-\d.]+)\s+"
    r"kl=([\-\d.]+)\s+"
    r"lr=([\-\d.eE+]+)\s+"
    r"reward_avg=([\-\d.]+)"
    r"(?:\s+\|\s+([\d.]+)s/step)?"
)

# 识别 TRL 行：以 `{'` 开头，且包含 'loss' 和 'epoch' 关键字
_TRL_LINE_RE = re.compile(r"^\s*\{'.*'loss'.*'epoch'.*\}\s*$")
# 从 tqdm 行提取总步数：" 7%|▋   | 1/14 [00:15<03:23, 15.63s/it]"
_TQDM_TOTAL_RE = re.compile(r"\|\s*\d+\s*/\s*(\d+)\s*\[")


def _parse_trl_dict_line(line: str) -> Optional[Dict[str, Any]]:
    """把 TRL 输出的一行 dict repr 解析为 python dict。

    使用 ast.literal_eval（安全，不会执行任意代码）。
    解析失败返回 None。
    """
    import ast
    line = line.strip()
    if not (line.startswith("{") and line.endswith("}")):
        return None
    try:
        d = ast.literal_eval(line)
        if isinstance(d, dict):
            return d
    except (ValueError, SyntaxError):
        return None
    return None


def _normalize_trl_entry(d: Dict[str, Any]) -> Dict[str, Any]:
    """把 TRL 字段名映射成 dashboard 通用字段名。

    映射规则：
      learning_rate            -> lr
      kl                       -> kl_loss
      offline_reward           -> reward_mean
      offline_reward_std       -> reward_std
      entropy                  -> entropy_mean
      clip_ratio/region_mean   -> clip_fraction (该指标=被裁剪占比)
    其他字段（loss, grad_norm, epoch 等）保持原名。
    TRL 不输出 policy_loss / advantage_mean / ratio_mean，
    dashboard 取不到时会自动留空（图上是 0 或断线）。
    """
    out: Dict[str, Any] = {}
    # 直接保留的字段
    for k in ("loss", "grad_norm", "epoch"):
        if k in d:
            try:
                out[k] = float(d[k])
            except (TypeError, ValueError):
                pass
    # 重命名
    rename = {
        "learning_rate": "lr",
        "kl": "kl_loss",
        "offline_reward": "reward_mean",
        "offline_reward_std": "reward_std",
        "entropy": "entropy_mean",
        "clip_ratio/region_mean": "clip_fraction",
    }
    for src, dst in rename.items():
        if src in d:
            try:
                out[dst] = float(d[src])
            except (TypeError, ValueError):
                pass
    return out


def _parse_train_log_text(log_path: Path) -> List[Dict[str, Any]]:
    """Parse train.log into step dicts.

    自动识别两种格式：
    - 旧 single_node_loop `[step ...]` 行 → 老正则
    - TRL GRPOTrainer 的 `{'loss': ..., 'epoch': ...}` 行 → ast.literal_eval
    两种格式可以混用（同文件中同时出现也没问题）。
    """
    if not log_path.is_file():
        return []

    entries: List[Dict[str, Any]] = []
    trl_step = 0           # TRL 没有显式 step，按出现顺序累加
    trl_total_steps = 0    # 从 tqdm 行抓到的总步数

    with open(log_path, "r", encoding="utf-8") as f:
        for line in f:
            # 1) 老格式
            m = _TRAIN_STEP_RE.search(line)
            if m:
                entry = {
                    "step": int(m.group(1)),
                    "total_steps": int(m.group(2)),
                    "loss": float(m.group(3)),
                    "policy_loss": float(m.group(4)),
                    "kl_loss": float(m.group(5)),
                    "lr": float(m.group(6)),
                    "reward_mean": float(m.group(7)),
                }
                if m.group(8):
                    entry["elapsed_s"] = float(m.group(8))
                entries.append(entry)
                continue

            # 2) tqdm 行 → 抓 total_steps（取最后一次出现的最大值）
            tqdm_m = _TQDM_TOTAL_RE.search(line)
            if tqdm_m:
                try:
                    trl_total_steps = max(trl_total_steps, int(tqdm_m.group(1)))
                except ValueError:
                    pass

            # 3) TRL dict 行
            stripped = line.strip()
            if stripped.startswith("{") and stripped.endswith("}") and "'loss'" in stripped:
                d = _parse_trl_dict_line(stripped)
                if d is None:
                    continue
                norm = _normalize_trl_entry(d)
                if not norm:
                    continue
                trl_step += 1
                norm["step"] = trl_step
                if trl_total_steps:
                    norm["total_steps"] = trl_total_steps
                entries.append(norm)

    # 如果 TRL 模式下事后才知道 total_steps，回填给前面没有 total_steps 的 entry
    if trl_total_steps:
        for e in entries:
            e.setdefault("total_steps", trl_total_steps)

    return entries


# ---------------------------------------------------------------------------
# 加载单轮迭代
# ---------------------------------------------------------------------------

def _load_jsonl(path: Path, max_lines: int = 0) -> List[Dict[str, Any]]:
    """Load a jsonl file. max_lines=0 means no limit."""
    if not path.is_file():
        return []
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
            if max_lines and len(records) >= max_lines:
                break
    return records


def _build_reward_records_from_grpo(
    grpo_samples: List[Dict[str, Any]],
    meta_records: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Merge grpo_data.jsonl + meta.jsonl into rich reward_records for dashboard display."""
    records = []
    for i, sample in enumerate(grpo_samples):
        meta = meta_records[i] if i < len(meta_records) else {}
        comp = meta.get("components", {})
        rec = {
            "total": sample.get("reward", 0.0),
            "group_id": sample.get("group_id", ""),
            "prompt": sample.get("prompt", ""),
            "response": sample.get("response", ""),
            # 从 meta 中补充字段
            "event_type": meta.get("event_type", ""),
            "event_target": meta.get("event_target", ""),
            "end_reason": meta.get("end_reason", ""),
            "generation_id": meta.get("generation_id", 0),
            "event_start_frame": meta.get("event_start_frame", 0),
            "abs_file": meta.get("abs_file", ""),
            "components": {
                "success": comp.get("success", 0.0),
                "completion": comp.get("completion_rate", 0.0),
                "timeout": comp.get("timeout_ratio", 0.0),
                "empty_chain": comp.get("empty_chain", 0.0),
                "chain_len": comp.get("chain_len", 0),
            },
        }
        records.append(rec)
    return records


def load_rollout_detail(iter_dir: Path, group_id: str, generation_id: int) -> Optional[Dict[str, Any]]:
    """按需加载单条 rollout 的执行细节。

    扫描 collect_workdir/abs_grpo_tmp/rollout_*.json，
    找到 (group_id, generation_id) 匹配的文件并返回其中的
    chain_summary, subtask_outcomes, event 等字段。
    """
    workdir = iter_dir / "collect_workdir" / "abs_grpo_tmp"
    if not workdir.is_dir():
        return None

    # 扫描所有 rollout json 文件
    for rollout_json in workdir.glob("rollout_*.json"):
        try:
            with open(rollout_json, "r", encoding="utf-8") as f:
                data = json.load(f)
            if data.get("group_id") == group_id and data.get("generation_id") == generation_id:
                return data
        except (json.JSONDecodeError, OSError, KeyError):
            continue
    return None


_ROLLOUT_GID_RE = re.compile(r'"group_id"\s*:\s*"([^"]+)"')
_ROLLOUT_GEN_RE = re.compile(r'"generation_id"\s*:\s*(\d+)')


def build_rollout_index(iter_dir: Path) -> Dict[str, Path]:
    """建立 (group_id, generation_id) → rollout json path 的索引。

    返回 dict, key = f"{group_id}|{generation_id}", value = file path.
    使用 regex 快速提取 key 字段，避免全量 json 解析（NFS 上 500 个文件 ~2s vs ~35s）。
    """
    workdir = iter_dir / "collect_workdir" / "abs_grpo_tmp"
    if not workdir.is_dir():
        return {}

    index: Dict[str, Path] = {}
    for rollout_json in workdir.glob("rollout_*.json"):
        try:
            # 只读前 512 字节获取 group_id 和 generation_id
            with open(rollout_json, "r", encoding="utf-8") as f:
                head = f.read(512)
            m_gid = _ROLLOUT_GID_RE.search(head)
            m_gen = _ROLLOUT_GEN_RE.search(head)
            if m_gid and m_gen:
                key = f"{m_gid.group(1)}|{m_gen.group(1)}"
                index[key] = rollout_json
        except OSError:
            continue
    return index


def load_rollout_detail_fast(rollout_path: Path) -> Optional[Dict[str, Any]]:
    """直接从 rollout json 路径加载执行细节（配合索引使用）。"""
    try:
        with open(rollout_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return None


# ---------------------------------------------------------------------------
# 事件视频文件发现
# ---------------------------------------------------------------------------

def find_event_videos(iter_dir: Path, group_id: str, generation_id: int) -> List[Path]:
    """在 rollout 的 replays/events/videos/ 下查找事件视频 mp4 文件。

    视频目录结构:
      collect_workdir/abs_grpo_tmp/replays/rollout_{tag}/events/videos/{stem}/hero_XXX.mp4

    通过 rollout tag (从 rollout json 文件名解析) 定位对应的 replays 目录，
    然后在 videos/ 子目录中递归搜索 .mp4 文件。

    Args:
        iter_dir: 迭代目录 (iter_XXXX)
        group_id: group_id
        generation_id: generation_id

    Returns:
        按文件名排序的 mp4 文件路径列表
    """
    workdir = iter_dir / "collect_workdir" / "abs_grpo_tmp"
    if not workdir.is_dir():
        return []

    replays_base = workdir / "replays"
    if not replays_base.is_dir():
        return []

    # 策略 1: 通过 rollout index 找到 rollout json，从文件名中提取 tag，
    # 然后在对应的 replays/rollout_{tag}/events/videos/ 下搜索
    # rollout json 文件名格式: rollout_{tag}.json, tag 格式: w{worker}_g{gen}_{hash}
    for rollout_json in workdir.glob("rollout_*.json"):
        try:
            with open(rollout_json, "r", encoding="utf-8") as f:
                head = f.read(512)
            m_gid = _ROLLOUT_GID_RE.search(head)
            m_gen = _ROLLOUT_GEN_RE.search(head)
            if m_gid and m_gen:
                if m_gid.group(1) == group_id and int(m_gen.group(1)) == generation_id:
                    # 找到匹配的 rollout，提取 tag
                    tag = rollout_json.stem.replace("rollout_", "")  # e.g. "w0_g9_75cfb9"
                    replay_dir = replays_base / f"rollout_{tag}" / "events" / "videos"
                    if replay_dir.is_dir():
                        videos = sorted(replay_dir.rglob("*.mp4"))
                        if videos:
                            return videos
        except OSError:
            continue

    # 策略 2: 暴力搜索所有 replays/rollout_*/events/videos/ 下的 mp4
    # (fallback，较慢但可靠)
    all_videos = sorted(replays_base.rglob("events/videos/**/*.mp4"))
    return all_videos[:20] if all_videos else []  # 限制返回数量，避免太多


def find_event_videos_by_tag(iter_dir: Path, rollout_tag: str) -> List[Path]:
    """通过 rollout tag 直接查找事件视频（快速版本）。

    Args:
        iter_dir: 迭代目录
        rollout_tag: rollout 标签 (如 "w0_g9_75cfb9")

    Returns:
        mp4 文件路径列表
    """
    replay_dir = (iter_dir / "collect_workdir" / "abs_grpo_tmp" /
                  "replays" / f"rollout_{rollout_tag}" / "events" / "videos")
    if not replay_dir.is_dir():
        return []
    return sorted(replay_dir.rglob("*.mp4"))


def _compute_rollout_analytics(
    grpo_samples: List[Dict[str, Any]],
    meta_records: List[Dict[str, Any]],
    overcooked_records: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """从 grpo_data.jsonl + meta.jsonl 计算 rollout 分析指标。

    移植自 analyze_rl_v3_rewards.py，计算以下维度：
    - reward: 分布统计 (mean, median, std, min, max, pct_positive/negative/zero)
    - components: success_rate, avg_completion_rate, avg_timeout_ratio, empty_chain_rate,
                  avg_chain_len, end_reasons, event_types
    - response: empty_response_rate, json_parseable_rate, avg_response_len
    - group: n_groups, avg_group_size, avg_intra_group_std, groups_with_zero_variance_pct
    支持 overcooked 格式：通过 overcooked_records (reward_records.jsonl) 中的 task_completion 计算成功率。
    """
    import statistics
    from collections import defaultdict

    result: Dict[str, Any] = {}

    # ── 1. Reward 分布 ──
    rewards = [s.get("reward", 0.0) for s in grpo_samples]
    if rewards:
        result["reward"] = {
            "count": len(rewards),
            "mean": statistics.mean(rewards),
            "median": statistics.median(rewards),
            "std": statistics.stdev(rewards) if len(rewards) > 1 else 0.0,
            "min": min(rewards),
            "max": max(rewards),
            "pct_positive": sum(1 for r in rewards if r > 0) / len(rewards) * 100,
            "pct_negative": sum(1 for r in rewards if r < 0) / len(rewards) * 100,
            "pct_zero": sum(1 for r in rewards if r == 0) / len(rewards) * 100,
        }
    else:
        result["reward"] = {}

    # ── 2. Components 分析 ──
    if meta_records:
        success_count = 0
        completion_rates = []
        timeout_ratios = []
        empty_chain_count = 0
        chain_lens = []
        end_reasons: Dict[str, int] = defaultdict(int)
        event_types: Dict[str, int] = defaultdict(int)

        for m in meta_records:
            comp = m.get("components", {})
            success_count += 1 if comp.get("success", 0) > 0 else 0
            completion_rates.append(comp.get("completion_rate", 0.0))
            timeout_ratios.append(comp.get("timeout_ratio", 0.0))
            empty_chain_count += 1 if comp.get("empty_chain", 0) > 0 else 0
            chain_lens.append(comp.get("chain_len", 0))
            end_reasons[m.get("end_reason", "unknown")] += 1
            event_types[m.get("event_type", "unknown")] += 1

        n = len(meta_records)
        result["components"] = {
            "success_rate": success_count / n * 100,
            "avg_completion_rate": statistics.mean(completion_rates) if completion_rates else 0,
            "avg_timeout_ratio": statistics.mean(timeout_ratios) if timeout_ratios else 0,
            "empty_chain_rate": empty_chain_count / n * 100,
            "avg_chain_len": statistics.mean(chain_lens) if chain_lens else 0,
            "end_reasons": dict(end_reasons),
            "event_types": dict(event_types),
        }
    elif overcooked_records:
        # ── overcooked 格式：从 reward_records.jsonl 计算成功率 ──
        # task_completion=1 表示成功，同时提取 reward 分量均值
        success_count = sum(1 for r in overcooked_records if r.get("task_completion", 0) == 1)
        n = len(overcooked_records)
        avg_score = statistics.mean([r.get("score", 0) for r in overcooked_records]) if overcooked_records else 0
        avg_steps = statistics.mean([r.get("completion_steps", 0) for r in overcooked_records]) if overcooked_records else 0
        avg_replan = statistics.mean([r.get("replan_count", 0) for r in overcooked_records]) if overcooked_records else 0
        # reward 分量均值
        comp_keys = ["r_task", "r_efficiency", "r_progress", "r_replan", "r_schema"]
        reward_components = {
            k: statistics.mean([r.get(k, 0.0) for r in overcooked_records])
            for k in comp_keys
        }
        result["components"] = {
            "success_rate": success_count / n * 100 if n > 0 else 0,
            "avg_score": avg_score,
            "avg_completion_steps": avg_steps,
            "avg_replan_count": avg_replan,
            "reward_components": reward_components,
            # 兼容 hok 字段（置 0，避免 KeyError）
            "avg_completion_rate": 0,
            "avg_timeout_ratio": 0,
            "empty_chain_rate": 0,
            "avg_chain_len": 0,
            "end_reasons": {},
            "event_types": {},
        }
    else:
        result["components"] = {}

    # ── 3. Response 质量 ──
    responses = [s.get("response", "") for s in grpo_samples]
    if responses:
        empty_count = 0
        json_parseable_count = 0
        total_len = 0

        for resp in responses:
            if not resp or not resp.strip() or resp.strip() == "{}":
                empty_count += 1
                continue
            total_len += len(resp)
            try:
                parsed = json.loads(resp)
                if isinstance(parsed, dict):
                    json_parseable_count += 1
            except (json.JSONDecodeError, TypeError):
                pass

        n = len(responses)
        result["response"] = {
            "empty_response_rate": empty_count / n * 100,
            "json_parseable_rate": json_parseable_count / n * 100,
            "avg_response_len": total_len / max(n - empty_count, 1),
        }
    else:
        result["response"] = {}

    # ── 4. GRPO Group 方差 ──
    group_ids = [s.get("group_id", "") for s in grpo_samples]
    if rewards and group_ids:
        groups: Dict[str, list] = defaultdict(list)
        for r, g in zip(rewards, group_ids):
            groups[g].append(r)

        intra_group_stds = []
        all_same_count = 0
        for g, rs in groups.items():
            if len(rs) > 1:
                std = statistics.stdev(rs)
                intra_group_stds.append(std)
                if std == 0:
                    all_same_count += 1

        result["group"] = {
            "n_groups": len(groups),
            "avg_group_size": len(rewards) / len(groups) if groups else 0,
            "avg_intra_group_std": statistics.mean(intra_group_stds) if intra_group_stds else 0,
            "groups_with_zero_variance_pct": all_same_count / len(groups) * 100 if groups else 0,
        }
    else:
        result["group"] = {}

    # ── 5. 按 chain 数量 / 游戏时间 / 人均链长 的成功率 ──
    # 人数 = response 中 list-value 的 key 个数（即 chain_summary 的 hero 数）
    # success = end_reason 包含 'target_killed'
    # 时间分箱：每 2 分钟（按 ~15 fps）
    # 人均链长 = chain_len / n_heroes，分箱粒度 1.0
    by_chain_count: Dict[int, Dict[str, int]] = defaultdict(lambda: {"success": 0, "total": 0})
    by_time_bin: Dict[int, Dict[str, int]] = defaultdict(lambda: {"success": 0, "total": 0})
    by_avg_len: Dict[float, Dict[str, int]] = defaultdict(lambda: {"success": 0, "total": 0})
    avg_len_pairs: List[tuple] = []  # (avg_chain_per_hero, success_int) 用于 Pearson
    _FPS = 15
    _BIN_MIN = 2     # 时间每 2 分钟一段
    _AVG_LEN_BIN = 0.5  # 人均链长每 0.5 一箱（更细粒度，方便看出趋势）

    n_pairs = min(len(grpo_samples), len(meta_records))
    for i in range(n_pairs):
        sample = grpo_samples[i]
        meta = meta_records[i]

        # 解析 response 数 hero
        n_heroes = 0
        try:
            r = json.loads(sample.get("response", ""))
            if isinstance(r, dict):
                n_heroes = sum(1 for k, v in r.items() if isinstance(v, list))
        except (json.JSONDecodeError, TypeError):
            n_heroes = 0

        # success: end_reason 含 target_killed
        end_reason = meta.get("end_reason", "") or ""
        is_succ = "target_killed" in end_reason
        succ_int = 1 if is_succ else 0

        by_chain_count[n_heroes]["total"] += 1
        if is_succ:
            by_chain_count[n_heroes]["success"] += 1

        # 时间分箱
        frame = meta.get("event_start_frame", 0) or 0
        time_min = frame / _FPS / 60
        bin_start = int(time_min // _BIN_MIN) * _BIN_MIN
        by_time_bin[bin_start]["total"] += 1
        if is_succ:
            by_time_bin[bin_start]["success"] += 1

        # 人均链长（chain_len / n_heroes）
        comp = meta.get("components", {}) or {}
        cl = comp.get("chain_len", 0) or 0
        if n_heroes > 0:
            avg_len = cl / n_heroes
            len_bin = round(int(avg_len // _AVG_LEN_BIN) * _AVG_LEN_BIN, 2)
            by_avg_len[len_bin]["total"] += 1
            if is_succ:
                by_avg_len[len_bin]["success"] += 1
            avg_len_pairs.append((avg_len, succ_int))

    # 转成 sorted dict + rate
    def _add_rate(d: Dict) -> Dict[Any, Dict[str, Any]]:
        out = {}
        for k in sorted(d.keys()):
            v = d[k]
            rate = v["success"] / v["total"] * 100 if v["total"] > 0 else 0.0
            out[k] = {"success": v["success"], "total": v["total"], "rate": rate}
        return out

    result["by_chain_count"] = _add_rate(by_chain_count)
    result["by_time_bin"] = {
        "bin_minutes": _BIN_MIN,
        "data": _add_rate(by_time_bin),
    }

    # ── 人均链长 vs 成功率（含 Pearson 相关系数）──
    pearson = 0.0
    if len(avg_len_pairs) >= 2:
        xs = [p[0] for p in avg_len_pairs]
        ys = [p[1] for p in avg_len_pairs]
        mean_x = sum(xs) / len(xs)
        mean_y = sum(ys) / len(ys)
        num = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
        den_x = sum((x - mean_x) ** 2 for x in xs) ** 0.5
        den_y = sum((y - mean_y) ** 2 for y in ys) ** 0.5
        pearson = num / (den_x * den_y) if (den_x > 0 and den_y > 0) else 0.0

    result["by_avg_chain_len"] = {
        "bin_size": _AVG_LEN_BIN,
        "data": _add_rate(by_avg_len),
        "pearson_corr": pearson,
        "n_samples": len(avg_len_pairs),
        "mean": (sum(p[0] for p in avg_len_pairs) / len(avg_len_pairs)) if avg_len_pairs else 0.0,
    }

    return result


def _build_kill_stats_from_meta(meta_records: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """从 meta.jsonl 计算击杀率统计。"""
    if not meta_records:
        return None

    total = len(meta_records)
    by_event_type: Dict[str, Dict[str, int]] = {}

    killed = 0
    for m in meta_records:
        comp = m.get("components", {})
        success = comp.get("success", 0.0)
        if success > 0:
            killed += 1
        et = m.get("event_type", "unknown")
        if et not in by_event_type:
            by_event_type[et] = {"killed": 0, "total": 0}
        by_event_type[et]["total"] += 1
        if success > 0:
            by_event_type[et]["killed"] += 1

    by_event_type_with_rate = {}
    for et, stats in by_event_type.items():
        rate = stats["killed"] / stats["total"] if stats["total"] > 0 else 0.0
        by_event_type_with_rate[et] = {
            "killed": stats["killed"],
            "total": stats["total"],
            "rate": round(rate, 4),
        }

    return {
        "killed": killed,
        "total": total,
        "kill_rate": round(killed / total, 4) if total > 0 else 0.0,
        "by_event_type": by_event_type_with_rate,
    }


def load_iteration(iter_dir: Path) -> Optional[IterData]:
    """Load a single iteration's data from its directory."""
    state_file = iter_dir / "state.json"
    if not state_file.is_file():
        return None

    with open(state_file) as f:
        state = json.load(f)

    it = IterData(
        iteration=state.get("iteration", 0),
        stage=state.get("stage", "UNKNOWN"),
        started_at=state.get("started_at", 0.0),
        updated_at=state.get("updated_at", 0.0),
        stage_attempt=state.get("stage_attempt", 0),
        last_error=state.get("last_error", ""),
        metrics=state.get("metrics", {}),
    )
    if it.started_at and it.updated_at:
        it.duration_s = it.updated_at - it.started_at

    # Load manifest
    manifest_file = iter_dir / "manifest.json"
    if manifest_file.is_file():
        with open(manifest_file) as f:
            it.manifest = json.load(f)

    # --- 1. 尝试加载原版 reward_records.jsonl (orchestrator 格式) ---
    records_file = iter_dir / "reward" / "reward_records.jsonl"
    if records_file.is_file():
        it.reward_records = _load_jsonl(records_file)

    # --- 1b. overcooked 格式：reward_records.jsonl 直接在 iter_dir 下 ---
    overcooked_records_file = iter_dir / "reward_records.jsonl"
    if overcooked_records_file.is_file() and not it.reward_records:
        it.reward_records = _load_jsonl(overcooked_records_file)

    # --- 2. 加载 grpo_data.jsonl + meta.jsonl (single_node_loop 格式) ---
    grpo_file = iter_dir / "grpo_data.jsonl"
    meta_file = iter_dir / "grpo_data.jsonl.meta.jsonl"

    if grpo_file.is_file():
        it.grpo_samples = _load_jsonl(grpo_file)
    if meta_file.is_file():
        it.meta_records = _load_jsonl(meta_file)

    # 如果 reward_records 太简陋（只有 total+group_id），用 grpo+meta 合成更丰富的版本
    if it.reward_records:
        has_rich_records = any(
            "components" in r and len(r.get("components", {})) > 0
            for r in it.reward_records[:5]
        )
        if not has_rich_records and it.grpo_samples:
            # reward_records 数据太简陋，用 grpo+meta 重建
            it.reward_records = _build_reward_records_from_grpo(
                it.grpo_samples, it.meta_records
            )
    elif it.grpo_samples:
        # 没有 reward_records，从 grpo+meta 构建
        it.reward_records = _build_reward_records_from_grpo(
            it.grpo_samples, it.meta_records
        )

    # --- 3. Kill stats ---
    it.kill_stats = _load_kill_stats(iter_dir)
    if it.kill_stats is None and it.meta_records:
        # 从 meta 计算 kill stats
        it.kill_stats = _build_kill_stats_from_meta(it.meta_records)

    # --- 4. Rollout Analytics ---
    # overcooked 格式：reward_records.jsonl 直接在 iter_dir 下，含 task_completion 等字段
    overcooked_rr_file = iter_dir / "reward_records.jsonl"
    overcooked_records = _load_jsonl(overcooked_rr_file) if overcooked_rr_file.is_file() else []
    if it.grpo_samples:
        it.rollout_analytics = _compute_rollout_analytics(
            it.grpo_samples, it.meta_records, overcooked_records
        )

    # --- 5. 解析 train.log (文本格式) ---
    train_log = iter_dir / "train.log"
    if train_log.is_file():
        it.train_steps = _parse_train_log_text(train_log)

    # train_log.jsonl (结构化格式，优先)
    train_log_jsonl = iter_dir / "train_log.jsonl"
    if train_log_jsonl.is_file():
        it.train_steps = _load_jsonl(train_log_jsonl)

    return it


def _load_kill_stats(iter_dir: Path) -> Optional[Dict[str, Any]]:
    """从 iteration 的 episodes 目录中汇总所有 episode 的击杀率统计。"""
    episodes_root = iter_dir / "episodes"
    if not episodes_root.is_dir():
        return None

    total_killed = 0
    total_events = 0
    by_event_type: Dict[str, Dict[str, int]] = {}

    for ep_dir in episodes_root.iterdir():
        if not ep_dir.is_dir():
            continue
        kill_file = ep_dir / "kill_stats.json"
        if not kill_file.is_file():
            continue
        try:
            with open(kill_file, encoding="utf-8") as f:
                stats = json.load(f)
            total_killed += stats.get("killed", 0)
            total_events += stats.get("total", 0)
            for et, et_stats in stats.get("by_event_type", {}).items():
                if et not in by_event_type:
                    by_event_type[et] = {"killed": 0, "total": 0}
                by_event_type[et]["killed"] += et_stats.get("killed", 0)
                by_event_type[et]["total"] += et_stats.get("total", 0)
        except (json.JSONDecodeError, OSError, KeyError):
            continue

    if total_events == 0:
        return None

    by_event_type_with_rate = {}
    for et, stats in by_event_type.items():
        rate = stats["killed"] / stats["total"] if stats["total"] > 0 else 0.0
        by_event_type_with_rate[et] = {
            "killed": stats["killed"],
            "total": stats["total"],
            "rate": round(rate, 4),
        }

    return {
        "killed": total_killed,
        "total": total_events,
        "kill_rate": round(total_killed / total_events, 4),
        "by_event_type": by_event_type_with_rate,
    }


def load_tensorboard(tb_dir: Path) -> Dict[str, List[tuple]]:
    """Load TensorBoard scalar events. Returns {tag: [(step, value), ...]}."""
    if not tb_dir.is_dir():
        return {}

    event_files = list(tb_dir.glob("events.out.tfevents.*"))
    if not event_files:
        return {}

    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        ea = EventAccumulator(str(tb_dir))
        ea.Reload()
        tags = ea.Tags().get("scalars", [])
        scalars = {}
        for tag in tags:
            events = ea.Scalars(tag)
            scalars[tag] = [(e.step, e.value) for e in events]
        return scalars
    except Exception:
        return {}


def parse_train_log_jsonl(log_path: Path) -> Dict[str, List[tuple]]:
    """Parse step metrics from train_log.jsonl (produced by trainer/grpo.py)."""
    if not log_path.is_file():
        return {}

    metrics: Dict[str, List[tuple]] = {}

    with open(log_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            step = entry.get("step")
            if step is None:
                continue
            for key, val in entry.items():
                if key in ("step", "total_steps", "epoch", "timestamp"):
                    continue
                if isinstance(val, (int, float)):
                    metrics.setdefault(key, []).append((step, val))
    return metrics


def load_node_health(log_dir: Path) -> List[NodeHealthSnapshot]:
    """Load node health snapshots from node_health.jsonl."""
    health_file = log_dir / "node_health.jsonl"
    if not health_file.is_file():
        return []

    snapshots: List[NodeHealthSnapshot] = []
    with open(health_file, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                raw = json.loads(line)
                nodes = []
                for n in raw.get("nodes", []):
                    nodes.append(NodeHealthRecord(
                        host=n.get("host", ""),
                        port=n.get("port", 8090),
                        healthy=n.get("healthy", False),
                        gpu_ids=n.get("gpu_ids", []),
                        gpu_available=n.get("gpu_available", 0),
                        gpu_total=n.get("gpu_total", 0),
                        tasks_running=n.get("tasks_running", 0),
                        tasks_total=n.get("tasks_total", 0),
                        shared_disk_free_gb=n.get("shared_disk_free_gb", 0.0),
                        uptime_s=n.get("uptime_s", 0.0),
                        hostname=n.get("hostname", ""),
                    ))
                snapshots.append(NodeHealthSnapshot(
                    ts=raw.get("ts", 0.0),
                    iteration=raw.get("iteration", 0),
                    event=raw.get("event", ""),
                    nodes=nodes,
                ))
            except (json.JSONDecodeError, KeyError):
                pass
    return snapshots


def _collect_train_scalars_from_iters(iterations: List[IterData]) -> Dict[str, List[tuple]]:
    """从各轮迭代的 train_steps 中汇总 scalars，跨轮连续编号 step。"""
    scalars: Dict[str, List[tuple]] = {}
    global_step_offset = 0

    for it in iterations:
        if not it.train_steps:
            continue
        for entry in it.train_steps:
            local_step = entry.get("step", 0)
            global_step = global_step_offset + local_step
            for key in ("loss", "policy_loss", "kl_loss", "lr", "reward_mean",
                        "clip_fraction", "grad_norm", "ratio_mean",
                        "advantage_mean", "advantage_std", "reward_std",
                        "entropy_mean", "epoch",
                        "elapsed_s"):
                if key in entry:
                    scalars.setdefault(key, []).append((global_step, entry[key]))
        # 下一轮的 offset
        if it.train_steps:
            max_step = max(e.get("total_steps", e.get("step", 0)) for e in it.train_steps)
            global_step_offset += max_step

    return scalars


def load_run(log_dir: Path) -> RunData:
    """Load a complete run from its log directory."""
    log_dir = Path(log_dir)
    run = RunData(log_dir=log_dir)

    # Scan iteration directories
    iter_dirs = sorted(log_dir.glob("iter_*"))
    for iter_dir in iter_dirs:
        if not iter_dir.is_dir():
            continue
        it = load_iteration(iter_dir)
        if it is not None:
            run.iterations.append(it)

    # Extract run metadata from first manifest
    if run.iterations:
        first_manifest = None
        for it in run.iterations:
            if it.manifest:
                first_manifest = it.manifest
                break
        if first_manifest:
            run.run_id = first_manifest.get("run_id", "")
            run.actor_checkpoint = first_manifest.get("actor_checkpoint", "")
            settings = first_manifest.get("settings", {})
            run.gpu_plan = settings.get("gpu_plan", "")
        else:
            # Fallback: 用目录名作为 run_id
            run.run_id = log_dir.name

    # If no run_id yet, use dir name
    if not run.run_id:
        run.run_id = log_dir.name

    # Load TensorBoard data
    tb_dir = log_dir / "tb"
    run.tb_scalars = load_tensorboard(tb_dir)

    # If no TB data, try train_log.jsonl in iter sub-dirs.
    # 历史上有过 checkpoints/ 命名，目前 trainer 输出在 adapter/，两者都尝试。
    # 多 iter 合并时 step 全局累加，避免 X 轴重叠。
    if not run.tb_scalars:
        candidate_subdirs = ("adapter", "checkpoints", ".")
        cum_offset = 0
        for iter_dir in iter_dirs:
            iter_metrics = None
            for sub in candidate_subdirs:
                log_file = (iter_dir / sub / "train_log.jsonl") if sub != "." else (iter_dir / "train_log.jsonl")
                if log_file.is_file():
                    iter_metrics = parse_train_log_jsonl(log_file)
                    break
            if not iter_metrics:
                continue
            local_max = 0
            for key, vals in iter_metrics.items():
                shifted = [(s + cum_offset, v) for s, v in vals]
                run.tb_scalars.setdefault(key, []).extend(shifted)
                if vals:
                    local_max = max(local_max, max(s for s, _ in vals))
            cum_offset += local_max + 1

    # If still no data, collect from parsed train.log text in each iteration
    if not run.tb_scalars:
        run.tb_scalars = _collect_train_scalars_from_iters(run.iterations)

    # Load node health data
    run.node_health = load_node_health(log_dir)

    return run


# ---------------------------------------------------------------------
# 多 Run 发现
# ---------------------------------------------------------------------

def _is_run_dir(path: Path) -> bool:
    """判断一个目录是否是 run 目录（含 iter_* 子目录）。"""
    if not path.is_dir():
        return False
    return any(path.glob("iter_*"))


def discover_runs(root: Path) -> List[Path]:
    """发现 root 下的所有 run 目录，按最近修改时间倒序排列（最新的排前面）。"""
    root = Path(root)
    if _is_run_dir(root):
        return [root]

    runs = []
    if root.is_dir():
        for child in root.iterdir():
            if child.is_dir() and _is_run_dir(child):
                runs.append(child)

    def _run_mtime(p: Path) -> float:
        # 取 run 目录中几个常见状态文件 + 目录本身的最新 mtime，避免 rglob 全量遍历的开销
        candidates: List[float] = []
        for name in ("state.json", "manifest.json", "train.log",
                     "grpo_data.jsonl", "reward_records.jsonl"):
            f = p / name
            try:
                if f.exists():
                    candidates.append(f.stat().st_mtime)
            except Exception:
                pass
        try:
            candidates.append(p.stat().st_mtime)
        except Exception:
            pass
        return max(candidates) if candidates else 0.0

    runs.sort(key=_run_mtime, reverse=True)
    return runs


def load_run_list(root: Path) -> List[Tuple[str, Path]]:
    """返回 [(run_id/目录名, path), ...] 供 UI Dropdown 使用。"""
    paths = discover_runs(root)
    result = []
    for p in paths:
        run_id = p.name
        for iter_d in sorted(p.glob("iter_*")):
            state_f = iter_d / "state.json"
            if state_f.is_file():
                try:
                    with open(state_f) as f:
                        state = json.load(f)
                    rid = state.get("run_id", "")
                    if rid:
                        run_id = rid
                except (json.JSONDecodeError, OSError):
                    pass
                break
        result.append((run_id, p))
    return result
