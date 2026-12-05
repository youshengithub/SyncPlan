"""
State Extractor Base Class
===========================
Abstract base class for extracting entity state matrices from game environments.
Used by EIA (Environment Impact Assessor) model — the model itself is environment-
agnostic; this adapter translates environment-specific state dicts into the
standardised (n × m) numerical matrices that EIA consumes.

Each environment subclass only needs to implement:
    1. _extract_raw_matrix(state) → np.ndarray  (n, m)
    2. entity_names  (property)
    3. n_entities / m_attributes  (properties)

The base class provides:
    - Frame diff computation  D = |S_curr − S_prev|
    - Previous-frame memory management
    - pretty_print() for visual inspection
"""

import numpy as np
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, Tuple, List


class StateBase(ABC):
    """
    Abstract base class for environment state extractors.

    Maintains an internal memory of the previous frame's state matrix so that
    it can compute the frame difference D = |S_curr − S_prev| each step.

    Lifecycle:
        1. reset()  — call at episode start to clear memory
        2. extract(state) → (S_prev, D)  — call each step
           - First call after reset: S_prev == S_curr, D == zeros
    """

    def __init__(self):
        self._prev_matrix: Optional[np.ndarray] = None
        self._step_count: int = 0

    # ── Properties (subclass must define) ─────────────────

    @property
    @abstractmethod
    def n_entities(self) -> int:
        """Number of tracked entities (n)."""
        ...

    @property
    @abstractmethod
    def m_attributes(self) -> int:
        """Number of attributes per entity (m)."""
        ...

    @property
    @abstractmethod
    def entity_names(self) -> List[str]:
        """Ordered list of entity names, length == n_entities."""
        ...

    @property
    @abstractmethod
    def attribute_names(self) -> List[str]:
        """Ordered list of attribute names, length == m_attributes."""
        ...

    # ── Core abstract method ──────────────────────────────

    @abstractmethod
    def _extract_raw_matrix(self, state: Any) -> np.ndarray:
        """
        Build the (n, m) normalised state matrix from environment state.

        All values should be in [0, 1].  How to normalise is up to the
        subclass (e.g. divide positions by map dimensions).

        Args:
            state: Environment-specific state dict.

        Returns:
            np.ndarray of shape (n_entities, m_attributes), dtype float32.
        """
        ...

    # ── Public API ────────────────────────────────────────

    def reset(self) -> None:
        """Clear frame memory.  Call at the start of each episode."""
        self._prev_matrix = None
        self._step_count = 0

    def extract(self, state: Any) -> Tuple[np.ndarray, np.ndarray]:
        """
        Extract state matrix and compute frame diff.

        Args:
            state: Current environment state.

        Returns:
            S_prev : (n, m) ndarray — previous frame state matrix.
                     On the very first call, equals current frame.
            D      : (n, m) ndarray — |S_curr − S_prev|, the frame diff.
                     On the very first call, all zeros.
        """
        S_curr = self._extract_raw_matrix(state)
        assert S_curr.shape == (self.n_entities, self.m_attributes), (
            f"Expected shape ({self.n_entities}, {self.m_attributes}), "
            f"got {S_curr.shape}"
        )

        if self._prev_matrix is None:
            # First frame after reset: no diff available
            self._prev_matrix = S_curr.copy()
            self._step_count += 1
            return S_curr.copy(), np.zeros_like(S_curr)

        S_prev = self._prev_matrix.copy()
        D = np.abs(S_curr - S_prev)

        # Advance memory
        self._prev_matrix = S_curr.copy()
        self._step_count += 1

        return S_prev, D

    @property
    def step_count(self) -> int:
        """Number of frames processed since last reset()."""
        return self._step_count

    # ── Pretty-print for inspection ───────────────────────

    def pretty_print(self, S: np.ndarray, D: np.ndarray, title: str = "") -> str:
        """
        Format S and D as a human-readable table string.

        Args:
            S: (n, m) state matrix (previous frame).
            D: (n, m) frame diff matrix.
            title: Optional header.

        Returns:
            Multi-line formatted string.
        """
        names = self.entity_names
        attrs = self.attribute_names
        n, m = S.shape

        lines = []
        if title:
            lines.append(f"{'=' * 64}")
            lines.append(f"  {title}")
            lines.append(f"{'=' * 64}")

        # ── S table ──
        lines.append("")
        lines.append("  S (Previous Frame State Matrix)")
        lines.append(f"  {'─' * 56}")
        header = f"  {'Entity':<12}" + "".join(f"  {a:>10}" for a in attrs)
        lines.append(header)
        lines.append(f"  {'─' * 56}")
        for i in range(n):
            row = f"  {names[i]:<12}"
            for j in range(m):
                row += f"  {S[i, j]:>10.4f}"
            lines.append(row)

        # ── D table ──
        lines.append("")
        lines.append("  D (Frame Diff = |S_curr − S_prev|)")
        lines.append(f"  {'─' * 56}")
        header_d = f"  {'Entity':<12}" + "".join(f"  {'Δ'+a:>10}" for a in attrs)
        lines.append(header_d)
        lines.append(f"  {'─' * 56}")
        for i in range(n):
            row = f"  {names[i]:<12}"
            for j in range(m):
                row += f"  {D[i, j]:>10.4f}"
            moved = any(D[i, j] > 1e-6 for j in range(m))
            if moved:
                row += "  ← changed"
            lines.append(row)

        lines.append("")
        return "\n".join(lines)
