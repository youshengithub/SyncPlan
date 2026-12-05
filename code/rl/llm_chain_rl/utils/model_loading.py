"""模型加载工具：自动识别多模态模型，避免加载/保存时退化丢失 vision 结构。

背景：Qwen3.5-9B 等模型是多模态（VL）模型，完整结构为
``Qwen3_5ForConditionalGeneration`` + ``Qwen3_5Config``（含 ``vision_config``）。
用 ``AutoModelForCausalLM.from_pretrained()`` 加载这类 checkpoint 时，transformers
会自动解析为纯文本子模块 ``Qwen3_5ForCausalLM`` + ``Qwen3_5TextConfig``，丢失
``vision_config``。训练后保存的checkpoint 因此无法被 vLLM 加载（vLLM 只注册了
``Qwen3_5ForConditionalGeneration`` 架构，没有对应的纯文本架构）。

这里统一做一次``AutoConfig`` 探测：如果 config 里有 ``vision_config``，说明是
多模态模型，改用 ``AutoModelForImageTextToText`` 加载以保留完整结构；否则保持
原有的 ``AutoModelForCausalLM`` 行为，不影响纯文本模型的训练流程。
"""

from __future__ import annotations

import logging
import shutil
from pathlib import Path

import torch

_logger = logging.getLogger(__name__)

# 多模态模型才有的 image/video processor 配置文件。tokenizer.save_pretrained()
# 不会写出这些文件，需要在保存 checkpoint 时额外从源模型目录拷贝过去，否则
# AutoProcessor/AutoImageProcessor 在输出目录里找不到 preprocessor_config.json，
# 报"Can't load image processor for ..." 的错误。
_PROCESSOR_ASSET_FILES = (
    "preprocessor_config.json",
    "video_preprocessor_config.json",
)


def is_multimodal_model(model_path: str, *, trust_remote_code: bool = True) -> bool:
    """通过 ``vision_config`` 是否存在判断 ``model_path`` 是否为多模态模型。"""
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(model_path, trust_remote_code=trust_remote_code)
    return getattr(config, "vision_config", None) is not None


def copy_processor_assets(src_model_path: str, dst_dir: str) -> None:
    """把多模态模型的 image/video processor 配置文件从源目录拷贝到输出目录。

    ``tokenizer.save_pretrained()`` 只会写出 tokenizer 相关文件，不包含
    ``preprocessor_config.json`` / ``video_preprocessor_config.json``，训练/合并
    保存 checkpoint 后如果缺这些文件，vLLM/AutoProcessor 加载时会报
    "Can't load image processor for ..."。这里直接从原始 base model 目录复制过去
    （这些文件只描述图像/视频预处理逻辑，不依赖具体训练权重，跨 checkpoint 通用）。
    """
    src = Path(src_model_path)
    dst = Path(dst_dir)
    for fname in _PROCESSOR_ASSET_FILES:
        src_file = src / fname
        if src_file.is_file():
            shutil.copy2(src_file, dst / fname)
            _logger.info("[copy_processor_assets] 已复制 %s -> %s", src_file, dst / fname)


def load_pretrained_model(
    model_path: str,
    *,
    torch_dtype: torch.dtype = torch.bfloat16,
    trust_remote_code: bool = True,
):
    """按需选择 ``AutoModelForImageTextToText`` 或 ``AutoModelForCausalLM`` 加载模型。

    通过 ``AutoConfig`` 探测 ``vision_config`` 是否存在来判断模型是否为多模态模型，
    避免多模态模型被错误加载为纯文本子模块（丢失 vision 权重和config）。
    """
    from transformers import AutoConfig, AutoModelForCausalLM

    config = AutoConfig.from_pretrained(model_path, trust_remote_code=trust_remote_code)
    if getattr(config, "vision_config", None) is not None:
        from transformers import AutoModelForImageTextToText

        _logger.info(
            "[load_pretrained_model] 检测到 vision_config，按多模态模型加载: %s (AutoModelForImageTextToText)",
            model_path,
        )
        return AutoModelForImageTextToText.from_pretrained(
            model_path,
            torch_dtype=torch_dtype,
            trust_remote_code=trust_remote_code,
        )

    _logger.info(
        "[load_pretrained_model] 未检测到 vision_config，按纯文本模型加载: %s (AutoModelForCausalLM)",
        model_path,
    )
    return AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch_dtype,
        trust_remote_code=trust_remote_code,
    )
