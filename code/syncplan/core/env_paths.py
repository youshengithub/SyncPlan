"""Locate the Overcooked environment packages and expose them on ``sys.path``.

The simulator itself is not part of this repository. Data collection needs two
external packages — ``overcooked_env`` (a thin adapter) and ``overcooked_ai_py``
— which live in the codebase the experiments were run with. Resolution order:

1. ``OVERCOOKED_ROOT``: directory holding ``overcooked_env/`` (and usually
   ``overcooked_ai_py/``), or the parent that holds an ``overcooked/`` subdir.
2. ``WORKSPACE_ROOT`` + ``Adaptive-ToM`` / ``adaptive-tom``.
3. ``../Adaptive-ToM`` / ``../adaptive-tom`` relative to this package.

Callers decide whether a missing simulator is fatal, so nothing is raised here.
"""

from __future__ import annotations

import os
import sys


def _iter_candidates():
    here = os.path.dirname(os.path.abspath(__file__))
    package_root = os.path.dirname(here)  # .../syncplan

    explicit = os.environ.get("OVERCOOKED_ROOT", "").strip()
    if explicit:
        yield explicit

    workspace = os.environ.get("WORKSPACE_ROOT", "").strip()
    for name in ("Adaptive-ToM", "adaptive-tom"):
        if workspace:
            yield os.path.join(workspace, name)
        yield os.path.abspath(os.path.join(package_root, "..", name))


def _has_overcooked_env(path):
    return os.path.isdir(os.path.join(path, "overcooked_env"))


def ensure_overcooked_on_path():
    """Put the Overcooked root (and its ``overcooked/`` dir) on ``sys.path``.

    Returns the directory that provided ``overcooked_env``, or ``None`` when no
    candidate matched.
    """
    for candidate in _iter_candidates():
        if not os.path.isdir(candidate):
            continue
        nested = os.path.join(candidate, "overcooked")
        for path in (candidate, nested):
            if os.path.isdir(path) and path not in sys.path:
                sys.path.insert(0, path)
        if _has_overcooked_env(candidate) or _has_overcooked_env(nested):
            return candidate
    return None
