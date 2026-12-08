"""Metrics for the controlled low-rank experiments."""

import numpy as np

from tau_fu.model import Student
from tau_fu.types import FloatArray


def relative_frobenius_error(estimate: FloatArray, target: FloatArray) -> float:
    """Return ``||estimate - target||_F / ||target||_F``."""

    denom = float(np.linalg.norm(target, ord="fro"))
    if denom == 0.0:
        msg = "Target Frobenius norm is zero."
        raise ValueError(msg)
    return float(np.linalg.norm(estimate - target, ord="fro") / denom)


def subspace_alignment(estimate: FloatArray, target: FloatArray, rank: int) -> float:
    """Mean squared singular-subspace cosine for left and right spaces."""

    if rank <= 0:
        msg = f"Alignment rank must be positive, got {rank}."
        raise ValueError(msg)
    u_est, _, vh_est = np.linalg.svd(estimate, full_matrices=False)
    u_target, _, vh_target = np.linalg.svd(target, full_matrices=False)
    left_overlap = u_est[:, :rank].T @ u_target[:, :rank]
    right_overlap = vh_est[:rank, :] @ vh_target[:rank, :].T
    left_score = float(np.sum(left_overlap * left_overlap) / rank)
    right_score = float(np.sum(right_overlap * right_overlap) / rank)
    return 0.5 * (left_score + right_score)


def effective_rank(p_matrix: FloatArray, *, tolerance: float = 1e-8) -> int:
    """Numerical matrix rank from singular values."""

    singular_values = np.linalg.svd(p_matrix, compute_uv=False)
    if singular_values.size == 0:
        return 0
    threshold = tolerance * float(singular_values[0])
    return int(np.sum(singular_values > threshold))


def student_rank_error(student: Student, p_star: FloatArray) -> float:
    """Relative error of the student's represented bilinear matrix."""

    return relative_frobenius_error(student.p_matrix, p_star)
