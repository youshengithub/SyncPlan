"""Global settings & shared-disk path conventions.

所有运行时产物路径均以 ``SHARED_ROOT`` 为根；本期开发机零运行，
任何写到本地 ``/path/to/workspace`` 的产物都视为配置错误。

字段含义参见 ``docs/interfaces.md`` 与 ``docs/deployment.md``。
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

_logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------
# 配置文件加载
# ---------------------------------------------------------------------

# 配置文件查找路径（按优先级从高到低）
_CONFIG_FILE_NAME = "config.yaml"


def _find_config_file() -> Optional[Path]:
    """按优先级查找配置文件。

    查找顺序：
    1. 环境变量 LLM_CHAIN_RL_CONFIG 指定的路径
    2. 当前工作目录下的 config.yaml
    3. 项目根目录下的 config.yaml（本文件向上两级）
    4. 共享盘 ${SHARED_ROOT}/config.yaml
    """
    # 1. 环境变量指定
    env_path = os.environ.get("LLM_CHAIN_RL_CONFIG")
    if env_path:
        p = Path(env_path)
        if p.is_file():
            return p
        _logger.warning("[settings] LLM_CHAIN_RL_CONFIG 指定的文件不存在: %s", env_path)

    # 2. 当前工作目录
    cwd_config = Path.cwd() / _CONFIG_FILE_NAME
    if cwd_config.is_file():
        return cwd_config

    # 3. 项目根目录（本文件在 llm_chain_rl/config/settings.py，向上两级）
    project_root = Path(__file__).resolve().parent.parent.parent
    project_config = project_root / _CONFIG_FILE_NAME
    if project_config.is_file():
        return project_config

    # 4. 共享盘
    shared_root = os.environ.get("LLM_CHAIN_RL_SHARED_ROOT", "/path/to/workspace")
    shared_config = Path(shared_root) / _CONFIG_FILE_NAME
    if shared_config.is_file():
        return shared_config

    return None


def _load_yaml_config(config_path: Optional[Path] = None) -> Dict[str, Any]:
    """加载 YAML 配置文件，返回字典。找不到文件则返回空字典。"""
    if config_path is None:
        config_path = _find_config_file()

    if config_path is None:
        return {}

    try:
        import yaml
        with open(config_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        _logger.info("[settings] 已加载配置文件: %s", config_path)
        return data
    except ImportError:
        _logger.warning(
            "[settings] 未安装 PyYAML，无法加载配置文件 %s。"
            "请执行: pip install pyyaml",
            config_path,
        )
        return {}
    except Exception as exc:
        _logger.warning("[settings] 加载配置文件失败 %s: %s", config_path, exc)
        return {}


# 模块加载时读取配置文件（仅读取一次）
_yaml_config: Dict[str, Any] = _load_yaml_config()


def _get_config(
    env_key: str,
    yaml_key: str,
    default: Any,
    cast_type: type = str,
) -> Any:
    """获取配置值，优先级：环境变量 > YAML 配置文件 > 默认值。

    Args:
        env_key: 环境变量名
        yaml_key: YAML 配置文件中的 key
        default: 默认值
        cast_type: 类型转换函数（str, int, float）
    """
    # 1. 环境变量优先
    env_val = os.environ.get(env_key)
    if env_val is not None:
        try:
            return cast_type(env_val)
        except (ValueError, TypeError):
            return env_val

    # 2. YAML 配置文件
    if yaml_key in _yaml_config:
        val = _yaml_config[yaml_key]
        if val is not None:
            try:
                return cast_type(val)
            except (ValueError, TypeError):
                return val

    # 3. 默认值
    return default

# ---------------------------------------------------------------------
# 共享盘根路径
# ---------------------------------------------------------------------

# 共享盘根；可通过环境变量或配置文件覆盖
SHARED_ROOT: str = _get_config(
    "LLM_CHAIN_RL_SHARED_ROOT", "shared_root",
    "/path/to/workspace",
)

# 运行 ID 模板下的 run 目录：<SHARED_ROOT>/runs/<run_id>
RUN_ROOT_TEMPLATE: str = _get_config(
    "LLM_CHAIN_RL_RUN_ROOT_TEMPLATE", "run_root_template",
    "{shared_root}/runs/{run_id}",
)

# 共享盘上代码副本根（部署时由用户 rsync/cp 同步过去）
CODE_ROOT: str = _get_config(
    "LLM_CHAIN_RL_CODE_ROOT", "code_root",
    "{shared_root}/code".format(shared_root=SHARED_ROOT),
)

# 共享盘剩余空间阈值（GB），低于此值时拒绝启动新 rollout
# TODO: 本期仅作为接口预留，runner.py 中的具体清理策略未实现
SHARED_DISK_FREE_GB_THRESHOLD: float = _get_config(
    "LLM_CHAIN_RL_SHARED_DISK_FREE_GB_THRESHOLD", "shared_disk_free_gb_threshold",
    100.0, float,
)


# ---------------------------------------------------------------------
# Chain 生成后端选择（需求 1）
# ---------------------------------------------------------------------

# 取值："rule" | "llm"
# 注意：本期不在 llm_planner 侧实现切换逻辑；该字段仅作为本仓库下游模块
# 与文档之间的契约占位（见 docs/interfaces.md 中"Chain 生成接口"条目）。
CHAIN_GENERATOR_BACKEND: str = _get_config(
    "LLM_CHAIN_RL_CHAIN_GENERATOR_BACKEND", "chain_generator_backend",
    "rule",
)

LLM_CHAIN_API_BASE_URL: str = _get_config(
    "LLM_CHAIN_API_BASE_URL", "llm_chain_api_base_url",
    "",
)
LLM_CHAIN_API_MODEL: str = _get_config("LLM_CHAIN_API_MODEL", "llm_chain_api_model", "trained_model")
LLM_CHAIN_API_API_KEY: str = _get_config("LLM_CHAIN_API_API_KEY", "llm_chain_api_api_key", "EMPTY")
LLM_CHAIN_API_TIMEOUT_S: float = _get_config("LLM_CHAIN_API_TIMEOUT_S", "llm_chain_api_timeout_s", 30.0, float)
LLM_CHAIN_API_MAX_RETRIES: int = _get_config("LLM_CHAIN_API_MAX_RETRIES", "llm_chain_api_max_retries", 3, int)


# ---------------------------------------------------------------------
# Rollout 配置
# ---------------------------------------------------------------------

ROLLOUT_MODULE: str = _get_config(
    "LLM_CHAIN_RL_ROLLOUT_MODULE", "rollout_module",
    "llm_chain_rl.worker.rollout_real",
)

# abs-grpo rollout 配置（仅 rollout_module=llm_chain_rl.worker.rollout_abs_grpo 时使用）
ABS_GRPO_PATH: str = _get_config(
    "LLM_CHAIN_RL_ABS_GRPO_PATH", "abs_grpo_path",
    "/path/to/workspace/llm_planner/grpo_abs_rollout.py",
)
LLM_PLANNER_PYTHON: str = _get_config(
    "LLM_PLANNER_PYTHON", "llm_planner_python",
    "/path/to/workspace/anaconda3/envs/planner/bin/python",
)
ABS_GRPO_ABS_DIR: str = _get_config(
    "LLM_CHAIN_RL_ABS_DIR", "abs_grpo_abs_dir", "",
)
ABS_GRPO_EVENTS: int = _get_config(
    "LLM_CHAIN_RL_ABS_GRPO_EVENTS", "abs_grpo_events", 1, int,
)
ABS_GRPO_GENERATIONS: int = _get_config(
    "LLM_CHAIN_RL_ABS_GRPO_GENERATIONS", "abs_grpo_generations", 4, int,
)
ABS_GRPO_RANDOM_START_MIN: int = _get_config(
    "LLM_CHAIN_RL_RANDOM_START_MIN", "abs_grpo_random_start_min", 1, int,
)
ABS_GRPO_RANDOM_START_MAX: int = _get_config(
    "LLM_CHAIN_RL_RANDOM_START_MAX", "abs_grpo_random_start_max", 12000, int,
)
ABS_GRPO_EVENT_WAIT_FRAMES: int = _get_config(
    "LLM_CHAIN_RL_EVENT_WAIT_FRAMES", "abs_grpo_event_wait_frames", 3000, int,
)
ABS_GRPO_ROLLOUT_MAX_EVENT_FRAMES: int = _get_config(
    "LLM_CHAIN_RL_ROLLOUT_MAX_EVENT_FRAMES", "abs_grpo_rollout_max_event_frames", 900, int,
)
ABS_GRPO_PROXY_PORT_BASE: int = _get_config(
    "LLM_CHAIN_RL_PROXY_PORT_BASE", "abs_grpo_proxy_port_base", 25700, int,
)
ABS_GRPO_ALLOWED_EVENT_TYPES: str = _get_config(
    "LLM_CHAIN_RL_ALLOWED_EVENT_TYPES", "abs_grpo_allowed_event_types", "Gank",
)
ABS_GRPO_SERVER_IP: str = _get_config(
    "LLM_CHAIN_RL_SERVER_IP", "abs_grpo_server_ip", "",
)
ABS_GRPO_LLM_URL: str = _get_config(
    "LLM_CHAIN_RL_LLM_URL", "abs_grpo_llm_url", "http://127.0.0.1:8000/v1",
)
RULE_GEN_LLM_MODEL: str = _get_config(
    "RULE_GEN_LLM_MODEL", "rule_gen_llm_model", "rl_adapter",
)
RULE_GEN_LLM_TEMPERATURE: float = _get_config(
    "RULE_GEN_LLM_TEMPERATURE", "rule_gen_llm_temperature", 0.7, float,
)
RULE_GEN_LLM_MAX_TOKENS: int = _get_config(
    "RULE_GEN_LLM_MAX_TOKENS", "rule_gen_llm_max_tokens", 4096, int,
)


# ---------------------------------------------------------------------
# Reward 配置（需求 4）
# ---------------------------------------------------------------------

# Reward 计算器全限定类名
REWARD_CALCULATOR_CLASS: str = _get_config(
    "LLM_CHAIN_RL_REWARD_CALCULATOR_CLASS", "reward_calculator_class",
    "llm_chain_rl.reward.real_calculator.RealRewardCalculator",
)


# ---------------------------------------------------------------------
# Inference Server / Endpoint 发现（需求 2）
# ---------------------------------------------------------------------

# Endpoint 发现文件：单 publisher 模式原子写出
ENDPOINTS_FILE_NAME: str = "inference_endpoints.json"

# 健康检查阈值
ENDPOINT_HEALTH_PROBE_INTERVAL_S: float = _get_config(
    "LLM_CHAIN_RL_ENDPOINT_HEALTH_PROBE_INTERVAL_S", "endpoint_health_probe_interval_s",
    10.0, float,
)
ENDPOINT_HEALTH_FAILURE_THRESHOLD: int = _get_config(
    "LLM_CHAIN_RL_ENDPOINT_HEALTH_FAILURE_THRESHOLD", "endpoint_health_failure_threshold",
    3, int,
)


# ---------------------------------------------------------------------
# Orchestrator 控制
# ---------------------------------------------------------------------

ORCH_STAGE_MAX_RETRIES: int = _get_config("LLM_CHAIN_RL_ORCH_STAGE_MAX_RETRIES", "orch_stage_max_retries", 2, int)
MIN_COMPLETED_EPISODES: int = _get_config("LLM_CHAIN_RL_MIN_COMPLETED_EPISODES", "min_completed_episodes", 80, int)
FAILURE_QUOTA: int = _get_config("LLM_CHAIN_RL_FAILURE_QUOTA", "failure_quota", 4, int)
ROLLOUT_TIMEOUT_S: int = _get_config("LLM_CHAIN_RL_ROLLOUT_TIMEOUT_S", "rollout_timeout_s", 2400, int)


# ---------------------------------------------------------------------
# 模型路径配置
# ---------------------------------------------------------------------

# Base 模型路径（Qwen2.5-7B-Instruct）
BASE_MODEL_PATH: str = _get_config(
    "LLM_CHAIN_RL_BASE_MODEL_PATH", "base_model_path",
    "/path/to/models/Qwen2.5-7B-Instruct",
)

# 预训练合并模型路径（SFT LoRA merged with base, 作为 RL 训练初始权重）
LORA_INIT_PATH: str = _get_config(
    "LLM_CHAIN_RL_LORA_INIT_PATH", "lora_init_path",
    "/path/to/workspace/runs/sftv3_merged_qwen25_7b",
)

# 训练时使用的模型本地路径（各节点本地磁盘上的 merged 模型副本，加载更快）
# 为空则回退到 LORA_INIT_PATH
TRAIN_MODEL_PATH: str = _get_config(
    "LLM_CHAIN_RL_TRAIN_MODEL_PATH", "train_model_path",
    "/path/to/workspace/models/sftv3_merged_qwen25_7b",
)

# GRPO 训练输出根目录
GRPO_OUTPUT_ROOT: str = _get_config(
    "LLM_CHAIN_RL_GRPO_OUTPUT_ROOT", "grpo_output_root",
    "/path/to/workspace/runs/",
)

# ---------------------------------------------------------------------
# Worker Agent / GPU Plan 配置
# ---------------------------------------------------------------------

# Worker Agent 默认端口
WORKER_AGENT_PORT: int = _get_config("LLM_CHAIN_RL_WORKER_AGENT_PORT", "worker_agent_port", 8090, int)

# 主节点 IP（Orchestrator 运行的节点）
# 其他节点启动 Worker Agent 后会自动注册到共享盘
MASTER_NODE: str = _get_config("LLM_CHAIN_RL_MASTER_NODE", "master_node", "29.77.192.17")

# GPU Plan 配置字符串（仅作为 fallback，优先使用节点自动注册）
GPU_PLAN: str = _get_config(
    "LLM_CHAIN_RL_GPU_PLAN", "gpu_plan",
    "29.77.192.17:0-7,29.77.193.174:0-7,29.77.213.174:0-7,29.77.192.90:0-7",
)

# vLLM 推理服务端口（每台节点）
INFERENCE_SERVER_PORT: int = _get_config("LLM_CHAIN_RL_INFERENCE_SERVER_PORT", "inference_server_port", 8000, int)

# 分布式训练配置
TRAIN_GPUS_PER_NODE: int = _get_config("LLM_CHAIN_RL_TRAIN_GPUS_PER_NODE", "train_gpus_per_node", 8, int)
TRAIN_MASTER_PORT: int = _get_config("LLM_CHAIN_RL_TRAIN_MASTER_PORT", "train_master_port", 29500, int)
TRAIN_TIMEOUT_S: int = _get_config("LLM_CHAIN_RL_TRAIN_TIMEOUT_S", "train_timeout_s", 3600, int)
# 训练使用的 GPU ID 列表（逗号分隔，如 "4,5,6,7"）。为空则使用全部 GPU。
TRAIN_GPU_IDS: str = _get_config("LLM_CHAIN_RL_TRAIN_GPU_IDS", "train_gpu_ids", "", str)

# ---------------------------------------------------------------------
# Hostname 校验钩子（需求 8.2）
# ---------------------------------------------------------------------

# 白名单为空 → warn-only 默认放行（本期 hook 行为）。
# 部署时由运维人员填入实际可运行 GPU 节点 hostname。
HOSTNAME_WHITELIST: List[str] = list(
    filter(None, os.environ.get("LLM_CHAIN_RL_HOSTNAME_WHITELIST", "").split(","))
)
HOSTNAME_BLACKLIST: List[str] = list(
    filter(None, os.environ.get("LLM_CHAIN_RL_HOSTNAME_BLACKLIST", "").split(","))
)


# ---------------------------------------------------------------------
# 配置打包（供 orchestrator/CLI 注入与 dump）
# ---------------------------------------------------------------------


@dataclass
class Settings:
    """运行时配置快照，便于 orchestrator 在 iter_meta.json 中持久化。"""

    shared_root: str = SHARED_ROOT
    run_root_template: str = RUN_ROOT_TEMPLATE
    code_root: str = CODE_ROOT

    chain_generator_backend: str = CHAIN_GENERATOR_BACKEND
    llm_chain_api_base_url: str = LLM_CHAIN_API_BASE_URL
    llm_chain_api_model: str = LLM_CHAIN_API_MODEL
    llm_chain_api_max_retries: int = LLM_CHAIN_API_MAX_RETRIES

    rollout_module: str = ROLLOUT_MODULE
    abs_grpo_path: str = ABS_GRPO_PATH
    llm_planner_python: str = LLM_PLANNER_PYTHON
    abs_grpo_abs_dir: str = ABS_GRPO_ABS_DIR
    abs_grpo_events: int = ABS_GRPO_EVENTS
    abs_grpo_generations: int = ABS_GRPO_GENERATIONS
    abs_grpo_llm_url: str = ABS_GRPO_LLM_URL
    rule_gen_llm_model: str = RULE_GEN_LLM_MODEL

    reward_calculator_class: str = REWARD_CALCULATOR_CLASS

    endpoints_file_name: str = ENDPOINTS_FILE_NAME
    endpoint_health_probe_interval_s: float = ENDPOINT_HEALTH_PROBE_INTERVAL_S
    endpoint_health_failure_threshold: int = ENDPOINT_HEALTH_FAILURE_THRESHOLD

    orch_stage_max_retries: int = ORCH_STAGE_MAX_RETRIES
    min_completed_episodes: int = MIN_COMPLETED_EPISODES
    failure_quota: int = FAILURE_QUOTA
    rollout_timeout_s: int = ROLLOUT_TIMEOUT_S
    shared_disk_free_gb_threshold: float = SHARED_DISK_FREE_GB_THRESHOLD

    hostname_whitelist: List[str] = field(default_factory=lambda: list(HOSTNAME_WHITELIST))
    hostname_blacklist: List[str] = field(default_factory=lambda: list(HOSTNAME_BLACKLIST))

    base_model_path: str = BASE_MODEL_PATH
    lora_init_path: str = LORA_INIT_PATH
    train_model_path: str = TRAIN_MODEL_PATH
    grpo_output_root: str = GRPO_OUTPUT_ROOT
    worker_agent_port: int = WORKER_AGENT_PORT
    master_node: str = MASTER_NODE
    gpu_plan: str = GPU_PLAN
    inference_server_port: int = INFERENCE_SERVER_PORT
    train_gpus_per_node: int = TRAIN_GPUS_PER_NODE
    train_master_port: int = TRAIN_MASTER_PORT
    train_timeout_s: int = TRAIN_TIMEOUT_S
    train_gpu_ids: str = TRAIN_GPU_IDS


def load_settings(config_path: Optional[str] = None) -> Settings:
    """加载配置。

    配置优先级（从高到低）：
    1. 环境变量（如 LLM_CHAIN_RL_MASTER_NODE=xxx）
    2. YAML 配置文件中的值
    3. 代码中的默认值

    配置文件查找顺序：
    1. config_path 参数指定
    2. 环境变量 LLM_CHAIN_RL_CONFIG 指定
    3. 当前工作目录下的 config.yaml
    4. 项目根目录下的 config.yaml
    5. 共享盘 ${SHARED_ROOT}/config.yaml

    Args:
        config_path: 显式指定配置文件路径（可选）
    """
    global _yaml_config

    # 如果显式指定了配置文件路径，重新加载
    if config_path:
        p = Path(config_path)
        if p.is_file():
            _yaml_config = _load_yaml_config(p)
        else:
            _logger.warning("[settings] 指定的配置文件不存在: %s", config_path)

    # 模块级常量已在导入时通过 _get_config() 生效
    return Settings()
