"""Reward Calculator 工厂。

按配置项 ``REWARD_CALCULATOR_CLASS`` 动态加载实现类。
当用户后续提供真实公式实现时，仅需设置该配置值即可生效，
无需修改上下游（轨迹采集 / runner / dataset 转换）。
"""

from __future__ import annotations

import importlib
from typing import Optional

from ..config import settings as _settings
from .calculator import RewardCalculator


def build_reward_calculator(
    qualified_class_name: Optional[str] = None,
    reward_config_path: Optional[str] = None,
) -> RewardCalculator:
    """根据全限定类名构造 RewardCalculator 实例。

    Args:
        qualified_class_name: 形如 ``"pkg.mod.ClassName"`` 的全限定名；
            为 None 时回退到 ``settings.REWARD_CALCULATOR_CLASS``。
        reward_config_path: reward 超参数 YAML 配置文件路径；
            为 None 时由 RewardHyperParams.load() 自动查找。

    Raises:
        TypeError: 加载到的类不是 ``RewardCalculator`` 子类。
        ImportError / AttributeError: 模块或类名错误。
    """
    name = qualified_class_name or _settings.REWARD_CALCULATOR_CLASS
    if not name:
        raise ValueError("REWARD_CALCULATOR_CLASS 未配置")

    module_path, _, class_name = name.rpartition(".")
    if not module_path:
        raise ValueError(f"REWARD_CALCULATOR_CLASS 必须是全限定名，收到: {name!r}")

    module = importlib.import_module(module_path)
    cls = getattr(module, class_name)
    if not isinstance(cls, type) or not issubclass(cls, RewardCalculator):
        raise TypeError(
            f"{name} 必须是 llm_chain_rl.reward.calculator.RewardCalculator 的子类"
        )

    # 如果是 RealRewardCalculator，传入从 YAML 加载的超参
    from .real_calculator import RealRewardCalculator, RewardHyperParams
    if issubclass(cls, RealRewardCalculator):
        params = RewardHyperParams.load(reward_config_path)
        return cls(params=params)

    return cls()
