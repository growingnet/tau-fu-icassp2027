"""Low-rank bilinear attention student."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from tau_fu.data import attention_logits
from tau_fu.types import FloatArray


@dataclass
class Student:
    """A single-head query/key bilinear model with ``P = W_Q W_K^T``."""

    w_q: FloatArray
    w_k: FloatArray

    @property
    def rank(self) -> int:
        return self.w_q.shape[1]

    @property
    def embedding_dim(self) -> int:
        return self.w_q.shape[0]

    @property
    def p_matrix(self) -> FloatArray:
        return self.w_q @ self.w_k.T

    def logits(self, x: FloatArray) -> FloatArray:
        return attention_logits(x, self.p_matrix)

    def copy(self) -> Student:
        return Student(w_q=self.w_q.copy(), w_k=self.w_k.copy())


def make_student(
    *,
    embedding_dim: int,
    rank: int,
    rng: np.random.Generator,
    init_scale: float = 0.05,
) -> Student:
    """Initialize a low-rank student."""

    w_q = rng.normal(scale=init_scale, size=(embedding_dim, rank))
    w_k = rng.normal(scale=init_scale, size=(embedding_dim, rank))
    return Student(w_q=w_q, w_k=w_k)


def factorize_p_matrix(p_matrix: FloatArray, rank: int) -> Student:
    """Return query/key factors for the best rank-limited Frobenius approximation."""

    u, singular_values, vh = np.linalg.svd(p_matrix, full_matrices=False)
    selected = singular_values[:rank]
    sqrt_s = np.sqrt(selected)
    w_q = u[:, :rank] * sqrt_s[np.newaxis, :]
    w_k = vh[:rank, :].T * sqrt_s[np.newaxis, :]
    return Student(w_q=w_q, w_k=w_k)


def energy_rank(
    p_matrix: FloatArray,
    *,
    threshold: float,
    max_rank: int,
    min_rank: int = 1,
) -> int:
    """Smallest rank whose squared singular values reach an energy threshold."""

    if not 0.0 < threshold <= 1.0:
        msg = f"threshold must be in (0, 1], got {threshold}."
        raise ValueError(msg)
    if min_rank < 1:
        msg = f"min_rank must be positive, got {min_rank}."
        raise ValueError(msg)
    if max_rank < min_rank:
        msg = f"max_rank must be at least min_rank, got {max_rank} < {min_rank}."
        raise ValueError(msg)

    singular_values = np.linalg.svd(p_matrix, compute_uv=False)
    energy = singular_values * singular_values
    total = float(np.sum(energy))
    if total == 0.0:
        return min_rank
    cumulative = np.cumsum(energy) / total
    selected_rank = int(np.searchsorted(cumulative, threshold, side="left") + 1)
    return min(max(selected_rank, min_rank), max_rank)


def append_rank_update(
    student: Student,
    delta_p: FloatArray,
    added_rank: int,
    *,
    scale: float = 1.0,
) -> Student:
    """Append a rank-limited update without changing existing query/key columns."""

    if scale < 0.0:
        msg = f"Append scale must be non-negative, got {scale}."
        raise ValueError(msg)
    u, singular_values, vh = np.linalg.svd(delta_p, full_matrices=False)
    selected = singular_values[:added_rank]
    sqrt_s = np.sqrt(scale * selected)
    new_q = u[:, :added_rank] * sqrt_s[np.newaxis, :]
    new_k = vh[:added_rank, :].T * sqrt_s[np.newaxis, :]
    return Student(
        w_q=np.concatenate([student.w_q, new_q], axis=1),
        w_k=np.concatenate([student.w_k, new_k], axis=1),
    )


def append_random_columns(
    student: Student,
    added_rank: int,
    *,
    rng: np.random.Generator,
    init_scale: float = 0.05,
) -> Student:
    """Append random query/key columns."""

    new_q = rng.normal(scale=init_scale, size=(student.embedding_dim, added_rank))
    new_k = rng.normal(scale=init_scale, size=(student.embedding_dim, added_rank))
    return Student(
        w_q=np.concatenate([student.w_q, new_q], axis=1),
        w_k=np.concatenate([student.w_k, new_k], axis=1),
    )
