"""TAU-FU statistics and linear solvers."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from tau_fu.losses import target_from_student
from tau_fu.model import Student
from tau_fu.types import FloatArray


@dataclass(frozen=True)
class TauFuStats:
    """Sufficient statistics for the synthetic TAU-FU normal equation."""

    c_matrix: FloatArray
    s_matrices: FloatArray


@dataclass(frozen=True)
class SoftmaxFisherStats:
    """Statistics for a KL-local-quadratic TAU-FU solve.

    The right-hand side is the same bilinear logit-gradient statistic ``C`` as
    standard TAU-FU. The operator uses a row-softmax Fisher matrix at the
    provided probabilities instead of the unweighted Frobenius geometry.
    """

    c_matrix: FloatArray
    x: FloatArray
    probabilities: FloatArray
    temperature: float


@dataclass(frozen=True)
class CgResult:
    """Result of a matrix-free conjugate gradient solve."""

    delta_p: FloatArray
    iterations: int
    relative_residual: float
    residual_history: list[float]


def compute_stats(student: Student, x: FloatArray, target_logits: FloatArray) -> TauFuStats:
    """Accumulate ``C`` and per-sample ``S = X^T X`` matrices."""

    target = target_from_student(student, x, target_logits)
    return compute_stats_from_logit_target(x, target)


def compute_stats_from_logit_target(x: FloatArray, target: FloatArray) -> TauFuStats:
    """Accumulate TAU-FU statistics from an explicit logit-space target."""

    c_matrix = np.einsum("nse,nst,ntf->ef", x, target, x, optimize=True) / x.shape[0]
    s_matrices = np.einsum("nse,nsf->nef", x, x, optimize=True)
    return TauFuStats(c_matrix=c_matrix, s_matrices=s_matrices)


def compute_softmax_fisher_stats(
    *,
    x: FloatArray,
    target: FloatArray,
    probabilities: FloatArray,
    temperature: float = 1.0,
) -> SoftmaxFisherStats:
    """Accumulate the right-hand side for a probability-weighted Fisher solve."""

    c_matrix = np.einsum("nse,nst,ntf->ef", x, target, x, optimize=True) / x.shape[0]
    return SoftmaxFisherStats(
        c_matrix=c_matrix,
        x=x,
        probabilities=probabilities,
        temperature=temperature,
    )


def h_operator(y_matrix: FloatArray, s_matrices: FloatArray, ridge: float) -> FloatArray:
    """Apply ``H(Y) + ridge * Y`` without materializing the Kronecker matrix."""

    return (
        np.einsum("nea,ab,nbf->ef", s_matrices, y_matrix, s_matrices, optimize=True)
        / s_matrices.shape[0]
        + ridge * y_matrix
    )


def h_operator_trace(stats: TauFuStats) -> float:
    """Return the exact trace of the unregularized TAU-FU ``H_0`` operator."""

    sample_traces = np.trace(stats.s_matrices, axis1=1, axis2=2)
    return float(np.mean(sample_traces * sample_traces))


def h_operator_diagonal(stats: TauFuStats, ridge: float) -> FloatArray:
    """Return the exact diagonal of ``H_0 + ridge * I`` in matrix shape."""

    s_diagonal = np.diagonal(stats.s_matrices, axis1=1, axis2=2)
    return (
        np.einsum("ne,nf->ef", s_diagonal, s_diagonal, optimize=True) / stats.s_matrices.shape[0]
        + ridge
    )


def softmax_fisher_h_operator(
    y_matrix: FloatArray,
    stats: SoftmaxFisherStats,
    ridge: float,
) -> FloatArray:
    """Apply the row-softmax Fisher/KL local quadratic operator."""

    delta_logits = np.einsum("nse,ef,ntf->nst", stats.x, y_matrix, stats.x, optimize=True)
    row_mean = np.sum(stats.probabilities * delta_logits, axis=-1, keepdims=True)
    weighted_delta = stats.probabilities * (delta_logits - row_mean) / (stats.temperature**2)
    return (
        np.einsum("nse,nst,ntf->ef", stats.x, weighted_delta, stats.x, optimize=True)
        / stats.x.shape[0]
        + ridge * y_matrix
    )


def softmax_fisher_operator_trace(stats: SoftmaxFisherStats) -> float:
    """Return the exact trace of the unregularized row-softmax Fisher operator."""

    token_gram = np.einsum("nse,nte->nst", stats.x, stats.x, optimize=True)
    token_norm_sq = np.diagonal(token_gram, axis1=1, axis2=2)
    fisher_diag_term = np.einsum(
        "nsi,nii->ns",
        stats.probabilities,
        token_gram,
        optimize=True,
    )
    fisher_rank_one_term = np.einsum(
        "nsi,nsj,nij->ns",
        stats.probabilities,
        stats.probabilities,
        token_gram,
        optimize=True,
    )
    row_trace = token_norm_sq * (fisher_diag_term - fisher_rank_one_term)
    return float(np.mean(np.sum(row_trace, axis=1)) / (stats.temperature**2))


def solve_explicit(stats: TauFuStats, ridge: float) -> FloatArray:
    """Solve the TAU-FU normal equation by materializing ``H``."""

    embedding_dim = stats.c_matrix.shape[0]
    h_matrix = np.zeros((embedding_dim * embedding_dim, embedding_dim * embedding_dim))
    for s_matrix in stats.s_matrices:
        h_matrix += np.kron(s_matrix, s_matrix)
    h_matrix /= stats.s_matrices.shape[0]
    h_matrix += ridge * np.eye(embedding_dim * embedding_dim)
    rhs = stats.c_matrix.reshape(-1, order="F")
    solution = np.linalg.solve(h_matrix, rhs)
    return solution.reshape((embedding_dim, embedding_dim), order="F")


def _solve_cg_matrix(
    *,
    rhs: FloatArray,
    matvec: Callable[[FloatArray], FloatArray],
    preconditioner: Callable[[FloatArray], FloatArray] | None = None,
    tolerance: float = 1e-8,
    max_iterations: int | None = None,
) -> CgResult:
    """Solve an SPD matrix equation with matrix-free conjugate gradient."""

    if max_iterations is None:
        max_iterations = 10 * rhs.size

    x_matrix = np.zeros_like(rhs)
    residual = rhs - matvec(x_matrix)
    if preconditioner is None:
        preconditioned_residual = residual.copy()
    else:
        preconditioned_residual = preconditioner(residual)
    direction = preconditioned_residual.copy()
    rhs_norm = float(np.linalg.norm(rhs, ord="fro"))
    if rhs_norm == 0.0:
        return CgResult(
            delta_p=x_matrix,
            iterations=0,
            relative_residual=0.0,
            residual_history=[0.0],
        )

    residual_sq = float(np.sum(residual * residual))
    residual_preconditioned_dot = float(np.sum(residual * preconditioned_residual))
    residual_history = [np.sqrt(residual_sq) / rhs_norm]

    for iteration in range(1, max_iterations + 1):
        matrix_direction = matvec(direction)
        denom = float(np.sum(direction * matrix_direction))
        if denom <= 0.0:
            msg = "CG encountered a non-positive curvature direction."
            raise RuntimeError(msg)
        step = residual_preconditioned_dot / denom
        x_matrix = x_matrix + step * direction
        residual = residual - step * matrix_direction
        new_residual_sq = float(np.sum(residual * residual))
        relative_residual = np.sqrt(new_residual_sq) / rhs_norm
        residual_history.append(relative_residual)
        if relative_residual <= tolerance:
            return CgResult(
                delta_p=x_matrix,
                iterations=iteration,
                relative_residual=relative_residual,
                residual_history=residual_history,
            )
        if preconditioner is None:
            new_preconditioned_residual = residual.copy()
        else:
            new_preconditioned_residual = preconditioner(residual)
        new_residual_preconditioned_dot = float(np.sum(residual * new_preconditioned_residual))
        beta = new_residual_preconditioned_dot / residual_preconditioned_dot
        direction = new_preconditioned_residual + beta * direction
        residual_sq = new_residual_sq
        residual_preconditioned_dot = new_residual_preconditioned_dot

    return CgResult(
        delta_p=x_matrix,
        iterations=max_iterations,
        relative_residual=residual_history[-1],
        residual_history=residual_history,
    )


def solve_cg(
    stats: TauFuStats,
    ridge: float,
    *,
    preconditioner: str = "none",
    tolerance: float = 1e-8,
    max_iterations: int | None = None,
) -> CgResult:
    """Solve the TAU-FU normal equation with matrix-free conjugate gradient."""

    preconditioner_fn: Callable[[FloatArray], FloatArray] | None
    if preconditioner == "none":
        preconditioner_fn = None
    elif preconditioner == "diagonal":
        diagonal = h_operator_diagonal(stats, ridge)

        def apply_diagonal_preconditioner(residual: FloatArray) -> FloatArray:
            return residual / diagonal

        preconditioner_fn = apply_diagonal_preconditioner
    else:
        msg = f"Unknown preconditioner {preconditioner!r}; expected 'none' or 'diagonal'."
        raise ValueError(msg)
    return _solve_cg_matrix(
        rhs=stats.c_matrix,
        matvec=lambda y_matrix: h_operator(y_matrix, stats.s_matrices, ridge),
        preconditioner=preconditioner_fn,
        tolerance=tolerance,
        max_iterations=max_iterations,
    )


def solve_softmax_fisher_cg(
    stats: SoftmaxFisherStats,
    ridge: float,
    *,
    tolerance: float = 1e-8,
    max_iterations: int | None = None,
) -> CgResult:
    """Solve the Fisher-weighted softmax/KL TAU-FU equation with CG."""

    return _solve_cg_matrix(
        rhs=stats.c_matrix,
        matvec=lambda y_matrix: softmax_fisher_h_operator(y_matrix, stats, ridge),
        tolerance=tolerance,
        max_iterations=max_iterations,
    )


def solve_hybrid_fisher_cg(
    *,
    stats: TauFuStats,
    fisher_stats: SoftmaxFisherStats,
    fisher_weight: float,
    ridge: float,
    tolerance: float = 1e-8,
    max_iterations: int | None = None,
) -> CgResult:
    """Solve an interpolated TAU-FU/Fisher equation.

    The operator is ``H_0 + fisher_weight * H_F + ridge * I``. The right-hand
    side stays the original functional-gradient statistic ``C``.
    """

    if fisher_weight < 0.0:
        msg = f"fisher_weight must be non-negative, got {fisher_weight}."
        raise ValueError(msg)
    return _solve_cg_matrix(
        rhs=stats.c_matrix,
        matvec=lambda y_matrix: (
            h_operator(y_matrix, stats.s_matrices, 0.0)
            + fisher_weight * softmax_fisher_h_operator(y_matrix, fisher_stats, 0.0)
            + ridge * y_matrix
        ),
        tolerance=tolerance,
        max_iterations=max_iterations,
    )


def optimal_nonnegative_step(
    *,
    student: Student,
    x: FloatArray,
    target_logits: FloatArray,
    delta_p: FloatArray,
) -> float:
    """Best non-negative scalar along an additive ``P`` direction for squared logits."""

    target = target_from_student(student, x, target_logits)
    delta_logits = np.einsum("nse,ef,ntf->nst", x, delta_p, x, optimize=True)
    numerator = float(np.sum(target * delta_logits))
    denominator = float(np.sum(delta_logits * delta_logits))
    if denominator == 0.0:
        return 0.0
    return max(0.0, numerator / denominator)
