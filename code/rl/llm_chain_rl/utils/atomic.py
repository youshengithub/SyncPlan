"""共享盘原子写工具。

多 writer/reader 并发场景下，必须以"先写临时文件 + os.replace"的方式
原子落盘，避免读取到半截文件。
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Union

PathLike = Union[str, os.PathLike]


def atomic_write_text(path: PathLike, text: str, *, encoding: str = "utf-8") -> None:
    """原子写文本文件。"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".tmp_", dir=str(p.parent))
    try:
        with os.fdopen(fd, "w", encoding=encoding) as fp:
            fp.write(text)
            fp.flush()
            os.fsync(fp.fileno())
        os.replace(tmp, p)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def atomic_write_json(path: PathLike, obj: Any, *, indent: int = 2) -> None:
    atomic_write_text(path, json.dumps(obj, ensure_ascii=False, indent=indent))


def append_jsonl(path: PathLike, obj: Any) -> None:
    """追加一行 JSONL。

    本函数不保证多 writer 互斥；本期所有 reward 产物为单 writer 顺序写。
    """
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(obj, ensure_ascii=False) + "\n"
    with open(p, "a", encoding="utf-8") as fp:
        fp.write(line)
