"""Tests for the GPU/CPU Torch TAU-FU pilot solver in ``tau_fu.gpu_solvers``."""

from __future__ import annotations

import dataclasses
import math
import time

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import tau_fu.gpu_solvers as gpu_solvers  # noqa: E402
from tau_fu.gpu_solvers import (  # noqa: E402
    _MAX_DENSE_EMBEDDING,
    TorchCgResult,
    build_dense_gram_torch,
    compute_c_matrix,
    h_operator_torch,
    solve_cg_torch,
    solve_dense_torch,
    trace_normalized_ridge,
)
from tau_fu.solvers import (  # noqa: E402
    compute_stats_from_logit_target,
    h_operator,
    solve_explicit,
)


def _make_x(rng: np.random.Generator, *, n: int, s: int, e: int) -> np.ndarray:
    return rng.normal(scale=1.0 / math.sqrt(e), size=(n, s, e)).astype(np.float64)


def _make_target(rng: np.random.Generator, *, n: int, s: int, symmetric: bool) -> np.ndarray:
    raw = rng.normal(size=(n, s, s))
    if symmetric:
        raw = 0.5 * (raw + raw.transpose(0, 2, 1))
    return raw.astype(np.float64)


def _torch(x: np.ndarray) -> torch.Tensor:
    return torch.as_tensor(x, dtype=torch.float64)


def test_compute_c_matrix_matches_numpy_reference() -> None:
    rng = np.random.default_rng(0)
    n, s, e = 5, 4, 3
    x = _make_x(rng, n=n, s=s, e=e)
    target = _make_target(rng, n=n, s=s, symmetric=True)

    expected = compute_stats_from_logit_target(x, target).c_matrix
    actual = compute_c_matrix(_torch(x), _torch(target)).cpu().numpy()

    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
    assert actual.shape == (e, e)


def test_compute_c_matrix_handles_nonsymmetric_target() -> None:
    rng = np.random.default_rng(1)
    n, s, e = 4, 3, 3
    x = _make_x(rng, n=n, s=s, e=e)
    target = _make_target(rng, n=n, s=s, symmetric=False)
    assert not np.allclose(target, target.transpose(0, 2, 1))

    expected = compute_stats_from_logit_target(x, target).c_matrix
    actual = compute_c_matrix(_torch(x), _torch(target)).cpu().numpy()

    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("chunk_size", [1, 2, 3, 16])
def test_compute_c_matrix_chunk_sizes_handle_remainders(chunk_size: int) -> None:
    rng = np.random.default_rng(2)
    n, s, e = 7, 3, 4
    x = _make_x(rng, n=n, s=s, e=e)
    target = _make_target(rng, n=n, s=s, symmetric=False)

    expected = compute_stats_from_logit_target(x, target).c_matrix
    actual = compute_c_matrix(_torch(x), _torch(target), chunk_size=chunk_size).cpu().numpy()

    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


def test_trace_normalized_ridge_matches_numpy_mean_of_spectral_squares() -> None:
    rng = np.random.default_rng(3)
    n, s, e = 6, 4, 5
    x = _make_x(rng, n=n, s=s, e=e)
    coefficient = 1e-6

    s_matrices = np.einsum("nse,nsf->nef", x, x, optimize=True)
    sample_traces = np.trace(s_matrices, axis1=1, axis2=2)
    expected = float(np.mean(sample_traces * sample_traces)) / (e * e) * coefficient

    actual = trace_normalized_ridge(_torch(x), coefficient=coefficient)
    assert math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-18)


def test_trace_normalized_ridge_uses_float64_accumulation() -> None:
    rng = np.random.default_rng(4)
    n, s, e = 3, 2, 2
    x = rng.normal(scale=1.0 / math.sqrt(e), size=(n, s, e)).astype(np.float32)
    coefficient = 1e-3

    expected = trace_normalized_ridge(
        torch.as_tensor(x, dtype=torch.float64), coefficient=coefficient
    )
    actual_fp32 = trace_normalized_ridge(torch.as_tensor(x), coefficient=coefficient)
    assert math.isclose(actual_fp32, expected, rel_tol=1e-4, abs_tol=1e-12)
    assert isinstance(actual_fp32, float)


def test_trace_normalized_ridge_rejects_degenerate_all_zero_input() -> None:
    x = torch.zeros(2, 2, 2, dtype=torch.float64)
    with pytest.raises(ValueError):
        trace_normalized_ridge(x, coefficient=1e-6)


def test_trace_normalized_ridge_rejects_non_positive_coefficient() -> None:
    x = _torch(_make_x(np.random.default_rng(5), n=2, s=2, e=2))
    with pytest.raises(ValueError):
        trace_normalized_ridge(x, coefficient=0.0)
    with pytest.raises(ValueError):
        trace_normalized_ridge(x, coefficient=-1.0)
    with pytest.raises(ValueError):
        trace_normalized_ridge(x, coefficient=float("nan"))
    with pytest.raises(ValueError):
        trace_normalized_ridge(x, coefficient=float("inf"))


def test_trace_normalized_ridge_rejects_overflow_in_final_value() -> None:
    """Final value overflows when ``||X_i||_F^4`` is near the FP64 max."""

    x = torch.zeros(1, 1, 1, dtype=torch.float64)
    x[0, 0, 0] = 1e160  # squared is 1e320, overflows FP64
    with pytest.raises(ValueError):
        trace_normalized_ridge(x, coefficient=1.0)


def test_trace_normalized_ridge_rejects_underflow_in_final_value() -> None:
    """Final value underflows to zero when ``||X_i||_F^4 * coefficient`` falls
    below the FP64 smallest subnormal.
    """

    x = torch.full((1, 1, 1), 1e-8, dtype=torch.float64)
    with pytest.raises(ValueError):
        trace_normalized_ridge(x, coefficient=1e-300)


def test_h_operator_torch_matches_numpy_h_operator() -> None:
    rng = np.random.default_rng(5)
    n, s, e = 6, 4, 5
    x = _make_x(rng, n=n, s=s, e=e)
    y_matrix = rng.normal(size=(e, e))
    ridge = 1e-6

    s_matrices = np.einsum("nse,nsf->nef", x, x, optimize=True)
    expected = h_operator(y_matrix, s_matrices, ridge)
    actual = h_operator_torch(_torch(y_matrix), _torch(x), ridge).cpu().numpy()

    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("chunk_size", [1, 2, 3, 16])
def test_h_operator_torch_chunk_sizes_handle_remainders(chunk_size: int) -> None:
    rng = np.random.default_rng(6)
    n, s, e = 7, 3, 4
    x = _make_x(rng, n=n, s=s, e=e)
    y_matrix = rng.normal(size=(e, e))
    ridge = 1e-5

    s_matrices = np.einsum("nse,nsf->nef", x, x, optimize=True)
    expected = h_operator(y_matrix, s_matrices, ridge)
    actual = (
        h_operator_torch(_torch(y_matrix), _torch(x), ridge, chunk_size=chunk_size).cpu().numpy()
    )

    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


def test_h_operator_torch_output_has_no_grad() -> None:
    rng = np.random.default_rng(7)
    n, s, e = 3, 2, 2
    x = _make_x(rng, n=n, s=s, e=e)
    y = _torch(rng.normal(size=(e, e))).requires_grad_(True)
    out = h_operator_torch(y, _torch(x), 1e-6)
    assert not out.requires_grad


def test_h_operator_torch_rejects_zero_dimension_x() -> None:
    x = torch.zeros(0, 2, 2, dtype=torch.float64)
    y = torch.zeros(2, 2, dtype=torch.float64)
    with pytest.raises(ValueError):
        h_operator_torch(y, x, 1e-6)


def test_build_dense_gram_torch_matches_numpy_kron_reference() -> None:
    rng = np.random.default_rng(9)
    n, s, e = 4, 3, 3
    x = _make_x(rng, n=n, s=s, e=e)
    ridge = 1e-6

    s_matrices = np.einsum("nse,nsf->nef", x, x, optimize=True)
    h_matrix = np.zeros((e * e, e * e))
    for s_matrix in s_matrices:
        h_matrix += np.kron(s_matrix, s_matrix)
    h_matrix /= n
    h_matrix += ridge * np.eye(e * e)

    actual = build_dense_gram_torch(_torch(x), ridge).cpu().numpy()

    np.testing.assert_allclose(actual, h_matrix, rtol=1e-12, atol=1e-12)
    assert actual.shape == (e * e, e * e)


def test_build_dense_gram_torch_rejects_embedding_above_pilot_cap() -> None:
    rng = np.random.default_rng(10)
    e = _MAX_DENSE_EMBEDDING + 1
    x = _make_x(rng, n=2, s=2, e=e)
    with pytest.raises(ValueError):
        build_dense_gram_torch(_torch(x), 1e-6)


def test_solve_dense_torch_matches_numpy_solve_explicit() -> None:
    rng = np.random.default_rng(11)
    n, s, e = 5, 3, 4
    x = _make_x(rng, n=n, s=s, e=e)
    target = _make_target(rng, n=n, s=s, symmetric=False)
    ridge = 1e-6
    stats = compute_stats_from_logit_target(x, target)

    expected = solve_explicit(stats, ridge)
    actual = solve_dense_torch(_torch(x), _torch(stats.c_matrix), ridge).cpu().numpy()

    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12)


def test_solve_dense_torch_matches_cholesky_applied_to_nonsymmetric_c_matrix() -> None:
    """The column-major vec isomorphism must hold for a non-symmetric RHS."""

    rng = np.random.default_rng(12)
    n, s, e = 4, 3, 3
    x = _make_x(rng, n=n, s=s, e=e)
    target = _make_target(rng, n=n, s=s, symmetric=False)
    ridge = 1e-6
    stats = compute_stats_from_logit_target(x, target)
    c_matrix = stats.c_matrix

    actual = solve_dense_torch(_torch(x), _torch(c_matrix), ridge).cpu().numpy()
    s_matrices = np.einsum("nse,nsf->nef", x, x, optimize=True)
    h_matrix = np.zeros((e * e, e * e))
    for s_matrix in s_matrices:
        h_matrix += np.kron(s_matrix, s_matrix)
    h_matrix /= n
    h_matrix += ridge * np.eye(e * e)
    rhs = c_matrix.T.reshape(-1)
    flat = np.linalg.solve(h_matrix, rhs)
    expected = flat.reshape(e, e).T

    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12)


def test_solve_cg_torch_matches_numpy_solve_cg() -> None:
    rng = np.random.default_rng(13)
    n, s, e = 6, 3, 4
    x = _make_x(rng, n=n, s=s, e=e)
    target = _make_target(rng, n=n, s=s, symmetric=True)
    ridge = 1e-6
    stats = compute_stats_from_logit_target(x, target)

    expected = solve_explicit(stats, ridge)
    actual = solve_cg_torch(
        _torch(x),
        _torch(stats.c_matrix),
        ridge,
        tolerance=1e-10,
        max_iterations=10 * e * e,
    )

    np.testing.assert_allclose(actual.delta_p.cpu().numpy(), expected, rtol=1e-7, atol=1e-10)
    assert actual.converged
    assert actual.status == "converged"
    assert actual.true_relative_residual <= 1e-10
    assert actual.relative_residual <= 1e-10


def test_solve_cg_torch_handles_nonsymmetric_rhs() -> None:
    rng = np.random.default_rng(14)
    n, s, e = 4, 3, 3
    x = _make_x(rng, n=n, s=s, e=e)
    target = _make_target(rng, n=n, s=s, symmetric=False)
    ridge = 1e-6
    stats = compute_stats_from_logit_target(x, target)
    c_matrix = stats.c_matrix
    assert not np.allclose(c_matrix, c_matrix.T)

    expected = solve_explicit(stats, ridge)
    actual = solve_cg_torch(
        _torch(x),
        _torch(c_matrix),
        ridge,
        tolerance=1e-9,
        max_iterations=10 * e * e,
    )
    np.testing.assert_allclose(actual.delta_p.cpu().numpy(), expected, rtol=1e-6, atol=1e-9)
    assert actual.converged


def test_solve_cg_torch_zero_rhs_returns_zero_solution() -> None:
    rng = np.random.default_rng(15)
    n, s, e = 3, 2, 2
    x = _make_x(rng, n=n, s=s, e=e)
    c_matrix = np.zeros((e, e), dtype=np.float64)

    actual = solve_cg_torch(_torch(x), _torch(c_matrix), 1e-6)

    np.testing.assert_allclose(actual.delta_p.cpu().numpy(), 0.0, atol=0.0)
    assert actual.iterations == 0
    assert actual.converged
    assert actual.status == "converged"
    assert actual.relative_residual == 0.0
    assert actual.true_relative_residual == 0.0


def test_solve_cg_torch_iteration_cap_with_independent_true_residual() -> None:
    rng = np.random.default_rng(16)
    n, s, e = 5, 3, 4
    x = _make_x(rng, n=n, s=s, e=e)
    target = _make_target(rng, n=n, s=s, symmetric=True)
    ridge = 1e-8
    stats = compute_stats_from_logit_target(x, target)
    c_matrix = stats.c_matrix
    c_norm = float(np.linalg.norm(c_matrix, ord="fro"))

    actual = solve_cg_torch(
        _torch(x),
        _torch(c_matrix),
        ridge,
        tolerance=1e-12,
        max_iterations=2,
        max_seconds=600.0,
    )

    assert actual.iterations == 2
    assert not actual.converged
    assert actual.status == "iteration_limit"

    s_matrices_np = np.einsum("nse,nsf->nef", x, x, optimize=True)
    independent = c_matrix - h_operator(actual.delta_p.cpu().numpy(), s_matrices_np, ridge)
    c_norm = float(np.linalg.norm(c_matrix, ord="fro"))
    independent_true = float(np.linalg.norm(independent, ord="fro") / c_norm)
    assert math.isclose(
        actual.true_relative_residual, independent_true, rel_tol=1e-10, abs_tol=1e-12
    )


def test_solve_cg_torch_time_cap_with_independent_true_residual() -> None:
    rng = np.random.default_rng(17)
    n, s, e = 64, 8, 16
    x = _make_x(rng, n=n, s=s, e=e)
    target = _make_target(rng, n=n, s=s, symmetric=True)
    ridge = 1e-10
    stats = compute_stats_from_logit_target(x, target)
    c_matrix = stats.c_matrix

    start = time.monotonic()
    actual = solve_cg_torch(
        _torch(x),
        _torch(c_matrix),
        ridge,
        tolerance=1e-14,
        max_iterations=10_000_000,
        max_seconds=1e-4,
    )
    elapsed = time.monotonic() - start

    assert elapsed < 5.0
    assert not actual.converged
    assert actual.status == "time_limit"

    s_matrices_np = np.einsum("nse,nsf->nef", x, x, optimize=True)
    independent = c_matrix - h_operator(actual.delta_p.cpu().numpy(), s_matrices_np, ridge)
    c_norm = float(np.linalg.norm(c_matrix, ord="fro"))
    independent_true = float(np.linalg.norm(independent, ord="fro") / c_norm)
    assert math.isclose(
        actual.true_relative_residual, independent_true, rel_tol=1e-10, abs_tol=1e-12
    )


def test_solve_cg_torch_converged_flag_implies_true_residual_below_tolerance() -> None:
    rng = np.random.default_rng(18)
    n, s, e = 4, 3, 3
    x = _make_x(rng, n=n, s=s, e=e)
    target = _make_target(rng, n=n, s=s, symmetric=True)
    ridge = 1e-6
    stats = compute_stats_from_logit_target(x, target)
    c_torch = _torch(stats.c_matrix)

    actual = solve_cg_torch(
        _torch(x),
        c_torch,
        ridge,
        tolerance=1e-8,
        max_iterations=10 * e * e,
    )
    if actual.converged:
        assert actual.true_relative_residual <= 1e-8
    expected = solve_explicit(stats, ridge)
    np.testing.assert_allclose(actual.delta_p.cpu().numpy(), expected, rtol=1e-5, atol=1e-8)


def test_solve_cg_torch_fp32_converges_with_appropriate_tolerance() -> None:
    rng = np.random.default_rng(19)
    n, s, e = 4, 3, 3
    x = _torch(_make_x(rng, n=n, s=s, e=e)).to(torch.float32)
    target = torch.as_tensor(_make_target(rng, n=n, s=s, symmetric=True), dtype=torch.float32)
    c_matrix = compute_c_matrix(x, target)
    ridge = 1e-4

    actual = solve_cg_torch(
        x,
        c_matrix,
        ridge,
        tolerance=1e-3,
        max_iterations=10 * e * e,
    )
    assert actual.converged
    assert actual.status == "converged"
    assert actual.true_relative_residual <= 1e-3


def test_solve_cg_torch_breakdown_status_via_controlled_matvec(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Patch the internal matvec so the first direction returns zero, forcing
    ``denom = d . A d = 0`` and the ``breakdown`` branch.
    """

    rng = np.random.default_rng(20)
    n, s, e = 3, 2, 2
    x = _make_x(rng, n=n, s=s, e=e)
    target = _make_target(rng, n=n, s=s, symmetric=True)
    ridge = 1e-6
    stats = compute_stats_from_logit_target(x, target)

    real = gpu_solvers._h_operator_unchecked
    state = {"calls": 0}

    def patched(
        y: torch.Tensor, x_inner: torch.Tensor, ridge_inner: float, *, chunk_size: int
    ) -> torch.Tensor:
        state["calls"] += 1
        if state["calls"] == 1:
            return torch.zeros_like(y)
        return real(y, x_inner, ridge_inner, chunk_size=chunk_size)

    monkeypatch.setattr(gpu_solvers, "_h_operator_unchecked", patched)

    actual = solve_cg_torch(
        _torch(x),
        _torch(stats.c_matrix),
        ridge,
        tolerance=1e-12,
        max_iterations=200,
        max_seconds=10.0,
    )
    assert actual.status == "breakdown"
    assert not actual.converged
    assert state["calls"] >= 1


def test_solve_cg_torch_restarts_when_true_residual_exceeds_tolerance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Perturb the matvec slightly so the iterative residual crosses the
    tolerance threshold before the true residual does, exercising the
    check-and-restart branch.
    """

    rng = np.random.default_rng(21)
    n, s, e = 4, 3, 3
    x = _make_x(rng, n=n, s=s, e=e)
    target = _make_target(rng, n=n, s=s, symmetric=True)
    ridge = 1e-6
    stats = compute_stats_from_logit_target(x, target)

    real = gpu_solvers._h_operator_unchecked

    def patched(
        y: torch.Tensor, x_inner: torch.Tensor, ridge_inner: float, *, chunk_size: int
    ) -> torch.Tensor:
        return real(y, x_inner, ridge_inner, chunk_size=chunk_size) + 5e-2 * y

    monkeypatch.setattr(gpu_solvers, "_h_operator_unchecked", patched)

    actual = solve_cg_torch(
        _torch(x),
        _torch(stats.c_matrix),
        ridge,
        tolerance=1e-3,
        max_iterations=10 * e * e,
        max_seconds=30.0,
    )
    assert actual.converged
    assert actual.status == "converged"
    assert actual.iterations >= 2
    assert actual.true_relative_residual <= 1e-3


def test_solve_cg_torch_torchcgresult_is_frozen() -> None:
    result = TorchCgResult(
        delta_p=torch.zeros(1),
        iterations=0,
        relative_residual=0.0,
        true_relative_residual=0.0,
        converged=True,
        status="converged",
    )
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(result, "iterations", 1)  # noqa: B010  # type: ignore[arg-type]


def test_solve_cg_torch_rejects_invalid_float_caps() -> None:
    rng = np.random.default_rng(22)
    x = _make_x(rng, n=2, s=2, e=2)
    c = np.zeros((2, 2))
    for tolerance_value in (0.0, -1.0, float("nan")):
        with pytest.raises(ValueError):
            solve_cg_torch(_torch(x), _torch(c), 1e-6, tolerance=tolerance_value)
    for max_seconds_value in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            solve_cg_torch(_torch(x), _torch(c), 1e-6, max_seconds=max_seconds_value)


def test_solve_cg_torch_rejects_invalid_int_caps() -> None:
    rng = np.random.default_rng(23)
    x = _make_x(rng, n=2, s=2, e=2)
    c = np.zeros((2, 2))
    for max_iterations_value in (0, -1, True):  # noqa: FBT003
        with pytest.raises(ValueError):
            solve_cg_torch(_torch(x), _torch(c), 1e-6, max_iterations=max_iterations_value)
    for chunk_size_value in (0, True):  # noqa: FBT003
        with pytest.raises(ValueError):
            solve_cg_torch(_torch(x), _torch(c), 1e-6, chunk_size=chunk_size_value)


def test_solve_cg_torch_rejects_non_positive_ridge() -> None:
    rng = np.random.default_rng(23)
    x = _make_x(rng, n=2, s=2, e=2)
    c = np.zeros((2, 2))
    with pytest.raises(ValueError):
        solve_cg_torch(_torch(x), _torch(c), 0.0)
    with pytest.raises(ValueError):
        solve_cg_torch(_torch(x), _torch(c), -1.0)
    with pytest.raises(ValueError):
        solve_cg_torch(_torch(x), _torch(c), float("nan"))


def test_solve_cg_torch_rejects_non_finite_inputs() -> None:
    rng = np.random.default_rng(24)
    x = _make_x(rng, n=2, s=2, e=2)
    c = np.zeros((2, 2))
    bad_x = _torch(x).clone()
    bad_x[0, 0, 0] = float("nan")
    with pytest.raises(ValueError):
        solve_cg_torch(bad_x, _torch(c), 1e-6)


def test_solve_cg_torch_rejects_dtype_mismatch() -> None:
    rng = np.random.default_rng(25)
    x = _make_x(rng, n=2, s=2, e=2)
    c = np.zeros((2, 2), dtype=np.float32)
    with pytest.raises(ValueError):
        solve_cg_torch(_torch(x), torch.as_tensor(c), 1e-6)


def test_h_operator_torch_rejects_mismatched_embedding_dims() -> None:
    rng = np.random.default_rng(26)
    x = _make_x(rng, n=2, s=2, e=3)
    y = np.zeros((2, 2))
    with pytest.raises(ValueError):
        h_operator_torch(_torch(y), _torch(x), 1e-6)


def test_compute_c_matrix_rejects_mismatched_sample_counts() -> None:
    rng = np.random.default_rng(27)
    x = _make_x(rng, n=3, s=2, e=2)
    target = np.zeros((2, 2, 2))
    with pytest.raises(ValueError):
        compute_c_matrix(_torch(x), _torch(target))


def test_compute_c_matrix_rejects_sequence_length_mismatch() -> None:
    rng = np.random.default_rng(28)
    x = _make_x(rng, n=2, s=3, e=2)
    target = np.zeros((2, 2, 2))
    with pytest.raises(ValueError):
        compute_c_matrix(_torch(x), _torch(target))


def test_compute_c_matrix_rejects_non_floating_dtype() -> None:
    rng = np.random.default_rng(29)
    x = _make_x(rng, n=2, s=2, e=2)
    target_np = np.zeros((2, 2, 2), dtype=np.int64)
    with pytest.raises(ValueError):
        compute_c_matrix(_torch(x), torch.as_tensor(target_np))


@pytest.mark.parametrize("scale", [1e-30, 1e30])
def test_solve_cg_torch_scale_invariance_identity_x_fp32(scale: float) -> None:
    """``x = identity [1, e, e]`` and ``ridge = 1`` make ``H(Y) = 2Y`` exactly,
    so the closed-form solution is ``C / 2``. Verify FP32 cannot hide the RHS
    norm via underflow (``scale=1e-30``) or overflow (``scale=1e30``).
    """

    e = 4
    x = torch.eye(e, dtype=torch.float32).unsqueeze(0)
    c = scale * torch.ones(e, e, dtype=torch.float32)
    c[0, 1] = 2.0 * scale  # nonsymmetric

    result = solve_cg_torch(
        x,
        c,
        ridge=1.0,
        tolerance=1e-5,
        max_iterations=10 * e * e,
    )
    expected = c / 2.0
    assert math.isfinite(result.true_relative_residual)
    rel_error = (
        torch.linalg.norm((result.delta_p - expected).double(), ord="fro")
        / torch.linalg.norm(expected.double(), ord="fro")
    ).item()
    assert result.converged
    assert result.status == "converged"
    assert rel_error < 1e-3


def test_unrepresentable_fp64_rhs_norm_is_not_treated_as_zero() -> None:
    x = torch.eye(2, dtype=torch.float64).unsqueeze(0)
    rhs = torch.full((2, 2), 1e-200, dtype=torch.float64)
    with pytest.raises(ValueError, match="underflow"):
        solve_cg_torch(x, rhs, ridge=1.0)


def test_solve_cg_torch_does_not_shortcut_false_zero_for_fp32_underflow() -> None:
    """Regression: FP32 norm of ``1e-30 * ones`` underflows to zero; the
    float64 inner-product path must still recognise a nonzero RHS.
    """

    e = 4
    x = torch.eye(e, dtype=torch.float32).unsqueeze(0)
    c = 1e-30 * torch.ones(e, e, dtype=torch.float32)
    assert float(torch.linalg.norm(c, ord="fro")) == 0.0  # FP32 underflow
    result = solve_cg_torch(
        x,
        c,
        ridge=1.0,
        tolerance=1e-6,
        max_iterations=100,
    )
    assert result.iterations > 0
    assert result.status == "converged"
    assert result.true_relative_residual <= 1e-6


def test_solve_cg_torch_handles_fp32_overflow_in_rhs_norm() -> None:
    """Regression: FP32 norm of ``1e30 * ones`` overflows to inf; the float64
    inner-product path must still solve normally.
    """

    e = 4
    x = torch.eye(e, dtype=torch.float32).unsqueeze(0)
    c = 1e30 * torch.ones(e, e, dtype=torch.float32)
    c[0, 1] = 2e30  # nonsymmetric
    assert float(torch.linalg.norm(c, ord="fro")) == float("inf")  # FP32 overflow
    result = solve_cg_torch(
        x,
        c,
        ridge=1.0,
        tolerance=1e-5,
        max_iterations=10 * e * e,
    )
    assert math.isfinite(result.true_relative_residual)
    assert result.converged
    expected = c / 2.0
    rel_error = (
        torch.linalg.norm(result.delta_p - expected, ord="fro")
        / torch.linalg.norm(expected, ord="fro")
    ).item()
    assert rel_error < 1e-3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_solve_cg_torch_cuda_parity_with_cpu() -> None:
    rng = np.random.default_rng(30)
    n, s, e = 4, 3, 3
    x_np = _make_x(rng, n=n, s=s, e=e)
    target_np = _make_target(rng, n=n, s=s, symmetric=True)
    stats = compute_stats_from_logit_target(x_np, target_np)
    c_torch = _torch(stats.c_matrix)
    ridge = 1e-6

    cpu_result = solve_cg_torch(
        _torch(x_np),
        c_torch,
        ridge,
        tolerance=1e-10,
        max_iterations=10 * e * e,
    )
    cuda_result = solve_cg_torch(
        torch.as_tensor(x_np, device="cuda"),
        c_torch.to("cuda"),
        ridge,
        tolerance=1e-10,
        max_iterations=10 * e * e,
    )

    np.testing.assert_allclose(
        cuda_result.delta_p.cpu().numpy(),
        cpu_result.delta_p.cpu().numpy(),
        rtol=1e-9,
        atol=1e-12,
    )
