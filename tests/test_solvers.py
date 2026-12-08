import numpy as np

from tau_fu.data import (
    make_synthetic_attention_data,
    make_synthetic_softmax_attention_data,
    row_softmax,
)
from tau_fu.losses import kl_target_from_student
from tau_fu.metrics import relative_frobenius_error
from tau_fu.model import factorize_p_matrix, make_student
from tau_fu.solvers import (
    compute_softmax_fisher_stats,
    compute_stats,
    compute_stats_from_logit_target,
    h_operator,
    h_operator_diagonal,
    h_operator_trace,
    optimal_nonnegative_step,
    softmax_fisher_h_operator,
    softmax_fisher_operator_trace,
    solve_cg,
    solve_explicit,
    solve_hybrid_fisher_cg,
    solve_softmax_fisher_cg,
)


def test_explicit_solver_recovers_teacher_update() -> None:
    rng = np.random.default_rng(4)
    data = make_synthetic_attention_data(
        seed=4,
        train_size=800,
        test_size=200,
        sequence_length=5,
        embedding_dim=6,
        teacher_rank=3,
    )
    student = make_student(embedding_dim=6, rank=1, rng=rng)
    stats = compute_stats(student, data.x_train, data.logits_train)

    delta_p = solve_explicit(stats, ridge=1e-10)
    recovered = student.p_matrix + delta_p

    assert relative_frobenius_error(recovered, data.p_star) < 1e-5


def test_cg_solver_matches_explicit_solver() -> None:
    rng = np.random.default_rng(5)
    data = make_synthetic_attention_data(
        seed=5,
        train_size=400,
        test_size=100,
        sequence_length=5,
        embedding_dim=7,
        teacher_rank=3,
    )
    student = make_student(embedding_dim=7, rank=1, rng=rng)
    stats = compute_stats(student, data.x_train, data.logits_train)

    explicit = solve_explicit(stats, ridge=1e-6)
    cg = solve_cg(stats, ridge=1e-6, tolerance=1e-10)

    np.testing.assert_allclose(cg.delta_p, explicit, rtol=1e-6, atol=1e-8)
    assert cg.relative_residual < 1e-10


def test_diagonal_preconditioned_cg_solves_normal_equation() -> None:
    data = make_synthetic_attention_data(
        seed=31,
        train_size=128,
        test_size=64,
        sequence_length=4,
        embedding_dim=8,
        teacher_rank=3,
    )
    student = factorize_p_matrix(data.p_star, rank=1)
    stats = compute_stats(student, data.x_train, data.logits_train)

    diagonal = h_operator_diagonal(stats, ridge=1e-6)
    result = solve_cg(stats, ridge=1e-6, preconditioner="diagonal", tolerance=1e-9)
    residual = stats.c_matrix - h_operator(result.delta_p, stats.s_matrices, ridge=1e-6)
    relative_residual = np.linalg.norm(residual, ord="fro") / np.linalg.norm(
        stats.c_matrix,
        ord="fro",
    )

    assert np.all(diagonal > 0.0)
    assert result.iterations > 0
    assert relative_residual < 1e-8


def test_optimal_nonnegative_step_reduces_loss_direction() -> None:
    rng = np.random.default_rng(6)
    data = make_synthetic_attention_data(
        seed=6,
        train_size=300,
        test_size=100,
        sequence_length=4,
        embedding_dim=6,
        teacher_rank=3,
    )
    student = make_student(embedding_dim=6, rank=1, rng=rng)
    stats = compute_stats(student, data.x_train, data.logits_train)
    delta_p = solve_explicit(stats, ridge=1e-8)
    step = optimal_nonnegative_step(
        student=student,
        x=data.x_train,
        target_logits=data.logits_train,
        delta_p=delta_p,
    )
    grown = factorize_p_matrix(student.p_matrix + step * delta_p, rank=3)

    assert step > 0.0
    assert relative_frobenius_error(grown.p_matrix, data.p_star) < 1e-3


def test_softmax_fisher_cg_solves_weighted_normal_equation() -> None:
    rng = np.random.default_rng(7)
    data = make_synthetic_softmax_attention_data(
        seed=7,
        train_size=128,
        test_size=64,
        sequence_length=4,
        embedding_dim=6,
        teacher_rank=3,
        teacher_scale=4.0,
    )
    student = make_student(embedding_dim=6, rank=1, rng=rng)
    target = kl_target_from_student(student, data.x_train, data.probs_train)
    stats = compute_softmax_fisher_stats(
        x=data.x_train,
        target=target,
        probabilities=row_softmax(student.logits(data.x_train)),
    )

    result = solve_softmax_fisher_cg(stats, ridge=1e-5, tolerance=1e-9)
    residual = stats.c_matrix - softmax_fisher_h_operator(result.delta_p, stats, ridge=1e-5)
    relative_residual = np.linalg.norm(residual, ord="fro") / np.linalg.norm(
        stats.c_matrix,
        ord="fro",
    )

    assert result.iterations > 0
    assert relative_residual < 1e-8


def test_hybrid_fisher_cg_solves_interpolated_equation() -> None:
    rng = np.random.default_rng(8)
    data = make_synthetic_softmax_attention_data(
        seed=8,
        train_size=128,
        test_size=64,
        sequence_length=4,
        embedding_dim=6,
        teacher_rank=3,
        teacher_scale=5.0,
    )
    student = make_student(embedding_dim=6, rank=1, rng=rng)
    target = kl_target_from_student(student, data.x_train, data.probs_train)
    stats = compute_stats_from_logit_target(data.x_train, target)
    fisher_stats = compute_softmax_fisher_stats(
        x=data.x_train,
        target=target,
        probabilities=data.probs_train,
    )
    fisher_weight = 3.0

    result = solve_hybrid_fisher_cg(
        stats=stats,
        fisher_stats=fisher_stats,
        fisher_weight=fisher_weight,
        ridge=1e-5,
        tolerance=1e-9,
    )
    residual = stats.c_matrix - (
        h_operator(result.delta_p, stats.s_matrices, ridge=0.0)
        + fisher_weight * softmax_fisher_h_operator(result.delta_p, fisher_stats, ridge=0.0)
        + 1e-5 * result.delta_p
    )
    relative_residual = np.linalg.norm(residual, ord="fro") / np.linalg.norm(
        stats.c_matrix,
        ord="fro",
    )

    assert result.iterations > 0
    assert relative_residual < 1e-8


def test_operator_trace_helpers_match_basis_materialization() -> None:
    data = make_synthetic_softmax_attention_data(
        seed=12,
        train_size=32,
        test_size=16,
        sequence_length=3,
        embedding_dim=4,
        teacher_rank=2,
        teacher_scale=3.0,
    )
    student = make_student(embedding_dim=4, rank=1, rng=np.random.default_rng(12))
    target = kl_target_from_student(student, data.x_train, data.probs_train)
    stats = compute_stats_from_logit_target(data.x_train, target)
    fisher_stats = compute_softmax_fisher_stats(
        x=data.x_train,
        target=target,
        probabilities=data.probs_train,
    )

    h_trace = 0.0
    fisher_trace = 0.0
    for row in range(data.p_star.shape[0]):
        for col in range(data.p_star.shape[1]):
            basis = np.zeros_like(data.p_star)
            basis[row, col] = 1.0
            h_trace += h_operator(basis, stats.s_matrices, ridge=0.0)[row, col]
            fisher_trace += softmax_fisher_h_operator(basis, fisher_stats, ridge=0.0)[row, col]

    assert np.isclose(h_operator_trace(stats), h_trace)
    assert np.isclose(softmax_fisher_operator_trace(fisher_stats), fisher_trace)
