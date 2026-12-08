"""GPU/CPU Torch pilot implementation of the TAU-FU normal equation.

This module mirrors the matrix-free operators from ``tau_fu.solvers`` using
``torch`` tensors so the pilot harness can compare GPU and CPU runs without
rewriting the NumPy reference. Iterative solves are tolerance-approximate; the
dense path solves an exactly materialised normal equation only for the small
``embedding_dim <= 128`` pilot regime.

CG scalar reductions (RHS norm, residual squared norms, ``denom``) are
accumulated in ``float64`` regardless of the matrix dtype so the RHS cannot
underflow or overflow at extreme finite scales. Matrix-tensor dtype is
preserved; only the scalar inner products are promoted. This is tiny mixed
precision scalar arithmetic and is *not* a float64 matvec.

Conventions
-----------
``x`` has shape ``[n, sequence_length, embedding_dim]`` (matching the NumPy
synthetic data). The per-sample Gram matrix is ``S_i = X_i^T X_i`` of shape
``[e, e]``. The unregularised bilinear operator is

    H_0(Y) = (1 / n) sum_i X_i^T (X_i Y X_i^T) X_i
           = (1 / n) sum_i S_i Y S_i.

The right-hand side statistic ``C`` is ``(1 / n) sum_i X_i^T target_i X_i``.

The column-major vec convention from ``tau_fu.solvers.solve_explicit`` is
followed explicitly for the dense path: ``c_matrix.t().contiguous().view(-1)``
is row-major on the transpose, which is element-isomorphic to NumPy's
``c_matrix.reshape(-1, order="F")``. The solution is reshaped back with
``flat.view(e, e).t().contiguous()`` to mirror
``solution.reshape((e, e), order="F")``.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from torch import Tensor


_FLOAT_DTYPES: tuple[torch.dtype, ...] = (torch.float32, torch.float64)
_MAX_DENSE_EMBEDDING = 128
_MAX_TRACE_CHUNK = 16


@dataclass(frozen=True)
class TorchCgResult:
    """Result of a matrix-free conjugate gradient solve on Torch tensors.

    Attributes:
        delta_p: Approximate solution with shape ``[embedding_dim, embedding_dim]``.
        iterations: Number of CG iterations actually executed.
        relative_residual: Last recursive ``||r||_F / ||b||_F`` estimate,
            reported separately from the independently checked true residual.
        true_relative_residual: True ``||b - H(delta_p)||_F / ||b||_F`` computed
            by a full ``h_operator_torch`` evaluation. Always populated.
        converged: ``True`` iff ``status == "converged"``.
        status: One of ``"converged"``, ``"iteration_limit"``, ``"time_limit"``,
            or ``"breakdown"``.
    """

    delta_p: Tensor
    iterations: int
    relative_residual: float
    true_relative_residual: float
    converged: bool
    status: str


def _validate_int_positive(value: int, *, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        msg = f"{name} must be an int; got {type(value).__name__}."
        raise ValueError(msg)
    if value <= 0:
        msg = f"{name} must be positive; got {value}."
        raise ValueError(msg)


def _validate_float_finite_positive(value: float, *, name: str) -> None:
    if not math.isfinite(value):
        msg = f"{name} must be finite; got {value}."
        raise ValueError(msg)
    if value <= 0.0:
        msg = f"{name} must be positive; got {value}."
        raise ValueError(msg)


def _validate_x_full(x: Tensor) -> None:
    if x.ndim != 3:
        msg = f"x must be 3D [n, sequence_length, embedding_dim]; got shape {tuple(x.shape)}."
        raise ValueError(msg)
    n, sequence_length, embedding_dim = x.shape
    if n == 0 or sequence_length == 0 or embedding_dim == 0:
        msg = f"x dimensions must be positive; got shape {tuple(x.shape)}."
        raise ValueError(msg)
    if x.dtype not in _FLOAT_DTYPES:
        msg = f"x must be float32 or float64; got {x.dtype}."
        raise ValueError(msg)
    if not torch.isfinite(x).all():
        msg = "x contains non-finite values."
        raise ValueError(msg)


def _validate_target_full(target: Tensor, *, x: Tensor) -> None:
    if target.ndim != 3:
        msg = (
            "target must be 3D [n, sequence_length, sequence_length]; "
            f"got shape {tuple(target.shape)}."
        )
        raise ValueError(msg)
    n, sequence_length, _ = x.shape
    if target.shape[0] != n:
        msg = f"target first dim {target.shape[0]} must match x sample count {n}."
        raise ValueError(msg)
    if target.shape[1] != sequence_length or target.shape[2] != sequence_length:
        msg = (
            f"target must be [n, sequence_length, sequence_length] = "
            f"[{n}, {sequence_length}, {sequence_length}]; got shape "
            f"{tuple(target.shape)}."
        )
        raise ValueError(msg)
    if target.dtype != x.dtype:
        msg = f"target dtype {target.dtype} must match x dtype {x.dtype}."
        raise ValueError(msg)
    if target.device != x.device:
        msg = f"target device {target.device} must match x device {x.device}."
        raise ValueError(msg)
    if not torch.isfinite(target).all():
        msg = "target contains non-finite values."
        raise ValueError(msg)


def _validate_c_matrix(c_matrix: Tensor, *, x: Tensor) -> None:
    embedding_dim = x.shape[2]
    if (
        c_matrix.ndim != 2
        or c_matrix.shape[0] != embedding_dim
        or c_matrix.shape[1] != embedding_dim
    ):
        msg = (
            f"c_matrix must be [embedding_dim, embedding_dim] = "
            f"[{embedding_dim}, {embedding_dim}]; got shape {tuple(c_matrix.shape)}."
        )
        raise ValueError(msg)
    if c_matrix.dtype != x.dtype:
        msg = f"c_matrix dtype {c_matrix.dtype} must match x dtype {x.dtype}."
        raise ValueError(msg)
    if c_matrix.device != x.device:
        msg = f"c_matrix device {c_matrix.device} must match x device {x.device}."
        raise ValueError(msg)
    if not torch.isfinite(c_matrix).all():
        msg = "c_matrix contains non-finite values."
        raise ValueError(msg)


def _validate_y_matrix(y_matrix: Tensor, *, x: Tensor) -> None:
    embedding_dim = x.shape[2]
    if (
        y_matrix.ndim != 2
        or y_matrix.shape[0] != embedding_dim
        or y_matrix.shape[1] != embedding_dim
    ):
        msg = (
            f"y_matrix must be [embedding_dim, embedding_dim] = "
            f"[{embedding_dim}, {embedding_dim}]; got shape {tuple(y_matrix.shape)}."
        )
        raise ValueError(msg)
    if y_matrix.dtype != x.dtype:
        msg = f"y_matrix dtype {y_matrix.dtype} must match x dtype {x.dtype}."
        raise ValueError(msg)
    if y_matrix.device != x.device:
        msg = f"y_matrix device {y_matrix.device} must match x device {x.device}."
        raise ValueError(msg)
    if not torch.isfinite(y_matrix).all():
        msg = "y_matrix contains non-finite values."
        raise ValueError(msg)


def _synchronize_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _flatten_col_major(matrix: Tensor) -> Tensor:
    return matrix.t().contiguous().view(-1)


def _unflatten_col_major(flat: Tensor, embedding_dim: int) -> Tensor:
    return flat.view(embedding_dim, embedding_dim).t().contiguous()


def _h_operator_unchecked(
    y_matrix: Tensor,
    x: Tensor,
    ridge: float,
    *,
    chunk_size: int,
) -> Tensor:
    """Chunked matvec shared by validated public ``h_operator_torch`` and CG."""

    n, _, embedding_dim = x.shape
    accumulator = torch.zeros((embedding_dim, embedding_dim), dtype=x.dtype, device=x.device)
    with torch.inference_mode():
        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            chunk_x = x[start:end]
            inner = torch.einsum("cse,ef,ctf->cst", chunk_x, y_matrix, chunk_x)
            accumulator.add_(torch.einsum("cse,cst,ctf->ef", chunk_x, inner, chunk_x))
        accumulator.div_(n)
        accumulator.add_(ridge * y_matrix)
    return accumulator


def _frobenius_sq_fp64(tensor: Tensor) -> float:
    """Squared Frobenius norm of ``tensor`` accumulated in float64.

    Promote before multiplication to avoid FP32 reduction underflow/overflow.
    Matrix-vector products and the solution retain their original dtype.
    """

    promoted = tensor.to(dtype=torch.float64)
    return float(torch.sum(promoted * promoted))


def _inner_product_fp64(a: Tensor, b: Tensor) -> float:
    """Frobenius inner product of two tensors accumulated in float64."""

    promoted_a = a.to(dtype=torch.float64)
    promoted_b = b.to(dtype=torch.float64)
    return float(torch.sum(promoted_a * promoted_b))


def compute_c_matrix(x: Tensor, target: Tensor, *, chunk_size: int = 16) -> Tensor:
    """Compute ``C = (1/n) sum_i X_i^T target_i X_i`` as a Torch tensor."""

    _validate_x_full(x)
    _validate_target_full(target, x=x)
    _validate_int_positive(chunk_size, name="chunk_size")

    n, _, embedding_dim = x.shape
    accumulator = torch.zeros((embedding_dim, embedding_dim), dtype=x.dtype, device=x.device)
    with torch.inference_mode():
        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            chunk_x = x[start:end]
            chunk_target = target[start:end]
            accumulator.add_(torch.einsum("cse,cst,ctf->ef", chunk_x, chunk_target, chunk_x))
    return accumulator / n


def trace_normalized_ridge(x: Tensor, coefficient: float = 1e-6) -> float:
    """Return ``mean_i ||X_i||_F^4 / e^2 * coefficient`` as a Python float.

    The accumulator is promoted to ``float64`` regardless of ``x.dtype``. The
    *final* result is validated: if ``mean_i ||X_i||_F^4 / e^2 * coefficient``
    is zero or non-finite (underflow, overflow, or a degenerate all-zero ``x``),
    raise so the caller cannot silently inject an unregularised solve.
    """

    _validate_x_full(x)
    _validate_float_finite_positive(coefficient, name="coefficient")

    embedding_dim = x.shape[2]
    with torch.inference_mode():
        promoted = x.to(dtype=torch.float64)
        accumulator = torch.zeros((), dtype=torch.float64, device=x.device)
        for start in range(0, promoted.shape[0], _MAX_TRACE_CHUNK):
            chunk = promoted[start : start + _MAX_TRACE_CHUNK]
            traces = torch.einsum("cse,cse->c", chunk, chunk)
            accumulator = accumulator + torch.sum(traces * traces)
        mean_fourth = (accumulator / promoted.shape[0]).item()
    result = mean_fourth * coefficient / (embedding_dim * embedding_dim)
    if not math.isfinite(result) or result <= 0.0:
        msg = (
            "Final computed ridge is non-finite or non-positive "
            f"(mean_fourth={mean_fourth}, coefficient={coefficient}); "
            "x is degenerate or coefficient causes overflow/underflow."
        )
        raise ValueError(msg)
    return result


def h_operator_torch(
    y_matrix: Tensor,
    x: Tensor,
    ridge: float,
    *,
    chunk_size: int = 16,
) -> Tensor:
    """Apply ``H(Y) = (1/n) sum_i X_i^T (X_i Y X_i^T) X_i + ridge * Y``."""

    _validate_x_full(x)
    _validate_float_finite_positive(ridge, name="ridge")
    _validate_y_matrix(y_matrix, x=x)
    _validate_int_positive(chunk_size, name="chunk_size")

    return _h_operator_unchecked(y_matrix, x, ridge, chunk_size=chunk_size)


def build_dense_gram_torch(x: Tensor, ridge: float) -> Tensor:
    """Materialise the column-major Hessian.

    Returns ``H = (1 / n) sum_i kron(S_i, S_i) + ridge * I`` with
    ``S_i = X_i^T X_i``. Pilot-only: ``embedding_dim`` is capped at 128 to keep
    the dense ``[e**2, e**2]`` allocation tractable. The accumulator updates
    are in-place, but each per-sample ``torch.kron`` call still allocates one
    full ``[e**2, e**2]`` temporary that is added into the accumulator, so this
    is not a single-buffer implementation.
    """

    _validate_x_full(x)
    _validate_float_finite_positive(ridge, name="ridge")

    n, _, embedding_dim = x.shape
    if embedding_dim > _MAX_DENSE_EMBEDDING:
        msg = (
            f"Dense Gram materialisation is pilot-only; embedding_dim must be "
            f"<= {_MAX_DENSE_EMBEDDING}, got {embedding_dim}."
        )
        raise ValueError(msg)
    e2 = embedding_dim * embedding_dim
    h_matrix = torch.zeros((e2, e2), dtype=x.dtype, device=x.device)
    with torch.inference_mode():
        for sample_index in range(n):
            s_matrix = torch.einsum("se,sf->ef", x[sample_index], x[sample_index])
            h_matrix.add_(torch.kron(s_matrix, s_matrix))
        h_matrix.div_(n)
        h_matrix.diagonal().add_(ridge)
    return h_matrix


def solve_dense_torch(x: Tensor, c_matrix: Tensor, ridge: float) -> Tensor:
    """Solve the dense TAU-FU equation by Cholesky and reshape back to ``[e, e]``."""

    _validate_x_full(x)
    _validate_float_finite_positive(ridge, name="ridge")
    _validate_c_matrix(c_matrix, x=x)

    embedding_dim = x.shape[2]
    h_matrix = build_dense_gram_torch(x, ridge)
    rhs = _flatten_col_major(c_matrix)
    with torch.inference_mode():
        factor = torch.linalg.cholesky(h_matrix)
        flat = torch.cholesky_solve(rhs.unsqueeze(-1), factor).squeeze(-1)
    return _unflatten_col_major(flat, embedding_dim)


def solve_cg_torch(
    x: Tensor,
    c_matrix: Tensor,
    ridge: float,
    *,
    tolerance: float = 1e-4,
    max_iterations: int = 1000,
    max_seconds: float = 120.0,
    chunk_size: int = 16,
) -> TorchCgResult:
    """Solve the matrix-free TAU-FU equation with unpreconditioned CG.

    Scalar reductions (RHS norm, residual squared norms, ``denom``) are always
    accumulated in ``float64`` even when the matrix tensors are ``float32``;
    this avoids underflow or overflow on small or large finite right-hand sides
    that would otherwise yield ``0.0`` or ``inf`` RHS norms and false-zero or
    non-converged exits. The matrix dtype itself is untouched; only the scalar
    inner products are promoted.

    The time budget is enforced cooperatively (checked before each iteration)
    and CUDA dispatch is synchronised at entry so the cap measures compute.
    When the iterative residual dips below ``tolerance`` the true residual is
    recomputed via ``_h_operator_unchecked``; if it is still above tolerance,
    the residual is replaced with the true value and CG restarts.
    ``relative_residual`` always reports the *last recursive* estimate;
    ``true_relative_residual`` is a freshly computed norm of ``b - H(delta_p)``.
    The ``converged`` flag is only ``True`` if the final freshly computed true
    residual is finite and below ``tolerance``.
    """

    _validate_x_full(x)
    _validate_float_finite_positive(ridge, name="ridge")
    _validate_float_finite_positive(tolerance, name="tolerance")
    _validate_int_positive(max_iterations, name="max_iterations")
    _validate_float_finite_positive(max_seconds, name="max_seconds")
    _validate_int_positive(chunk_size, name="chunk_size")
    _validate_c_matrix(c_matrix, x=x)

    embedding_dim = x.shape[2]
    delta_p = torch.zeros((embedding_dim, embedding_dim), dtype=x.dtype, device=x.device)
    rhs_norm_sq = _frobenius_sq_fp64(c_matrix)
    if rhs_norm_sq == 0.0:
        if torch.count_nonzero(c_matrix).item() != 0:
            raise ValueError("RHS squared norm underflow; rescale the nonzero right-hand side")
        return TorchCgResult(
            delta_p=delta_p,
            iterations=0,
            relative_residual=0.0,
            true_relative_residual=0.0,
            converged=True,
            status="converged",
        )
    if not math.isfinite(rhs_norm_sq) or rhs_norm_sq < 0.0:
        msg = f"RHS squared norm is non-finite or negative ({rhs_norm_sq}); cannot proceed."
        raise ValueError(msg)
    _synchronize_device(x.device)
    deadline = time.monotonic() + max_seconds

    with torch.inference_mode():
        residual = c_matrix.clone()
        residual_sq = rhs_norm_sq
        relative_residual = 1.0
        preconditioned_dot = residual_sq
        direction = residual.clone()

        iterations_used = 0
        converged = False
        status = "iteration_limit"
        last_relative = relative_residual
        in_loop_true_residual_sq: float | None = None

        for iteration in range(1, max_iterations + 1):
            if time.monotonic() >= deadline:
                status = "time_limit"
                iterations_used = iteration - 1
                break

            iterations_used = iteration
            matrix_direction = _h_operator_unchecked(direction, x, ridge, chunk_size=chunk_size)
            denom = _inner_product_fp64(direction, matrix_direction)
            if denom <= 0.0 or not math.isfinite(denom):
                status = "breakdown"
                break

            step = preconditioned_dot / denom
            delta_p.add_(step * direction)
            residual.subtract_(step * matrix_direction)
            residual_sq = _frobenius_sq_fp64(residual)
            relative_residual = math.sqrt(residual_sq / rhs_norm_sq)
            last_relative = relative_residual

            if relative_residual <= tolerance:
                true_residual = c_matrix - _h_operator_unchecked(
                    delta_p, x, ridge, chunk_size=chunk_size
                )
                true_residual_sq = _frobenius_sq_fp64(true_residual)
                true_relative = math.sqrt(true_residual_sq / rhs_norm_sq)
                if math.isfinite(true_relative) and true_relative <= tolerance:
                    in_loop_true_residual_sq = true_residual_sq
                    converged = True
                    status = "converged"
                    break
                residual = true_residual
                residual_sq = true_residual_sq
                relative_residual = true_relative
                preconditioned_dot = residual_sq
                direction = residual.clone()
                continue

            new_preconditioned_dot = residual_sq
            beta = new_preconditioned_dot / preconditioned_dot
            direction = residual + beta * direction
            preconditioned_dot = new_preconditioned_dot

        if in_loop_true_residual_sq is None:
            final_residual = c_matrix - _h_operator_unchecked(
                delta_p, x, ridge, chunk_size=chunk_size
            )
            true_residual_sq = _frobenius_sq_fp64(final_residual)
        else:
            true_residual_sq = in_loop_true_residual_sq
        true_relative_residual = math.sqrt(true_residual_sq / rhs_norm_sq)

        if status == "converged" and (
            not math.isfinite(true_relative_residual) or true_relative_residual > tolerance
        ):
            converged = False
            status = "iteration_limit"

    return TorchCgResult(
        delta_p=delta_p,
        iterations=iterations_used,
        relative_residual=last_relative,
        true_relative_residual=true_relative_residual,
        converged=converged,
        status=status,
    )
