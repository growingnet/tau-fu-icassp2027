"""Rebuttal baselines and full-phase timing experiments for ICASSP 2027.

Implements:
1. Gesmundo & Maile function-preserving expansion followed by factor-space Adam
   (both global and append-only constraints) on squared-logit and softmax/KL tasks.
2. Separate-factor TINY baselines (exact zero-partial at (0, 0), one-sided
   linear least squares, and 1-step alternating linear least squares).
3. Full-phase timing breakdowns (statistics accumulation, solve, and SVD
   realization) on CPU (NumPy) and GPU (PyTorch CUDA).
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from typing import Literal, cast

import numpy as np

from tau_fu.data import (
    make_synthetic_attention_data,
    make_synthetic_softmax_attention_data,
)
from tau_fu.losses import (
    kl_parameter_gradients,
    kl_target_from_student,
    parameter_gradients,
    student_kl_loss,
    student_loss,
    target_from_student,
)
from tau_fu.metrics import effective_rank, relative_frobenius_error, subspace_alignment
from tau_fu.model import (
    Student,
    append_rank_update,
    factorize_p_matrix,
    make_student,
)
from tau_fu.results import ExperimentRecord
from tau_fu.solvers import (
    compute_softmax_fisher_stats,
    compute_stats_from_logit_target,
    h_operator_trace,
    optimal_nonnegative_step,
    softmax_fisher_operator_trace,
    solve_cg,
    solve_explicit,
    solve_hybrid_fisher_cg,
)
from tau_fu.training import adam_step, make_adam_state, train_student, train_student_kl
from tau_fu.types import FloatArray

TaskType = Literal["squared_logit", "softmax_kl"]
ExpansionMode = Literal["global", "append"]

SOFTMAX_STEP_GRID: tuple[float, ...] = (
    0.0,
    0.125,
    0.25,
    0.5,
    1.0,
    2.0,
    4.0,
    8.0,
    16.0,
    32.0,
    64.0,
    128.0,
    256.0,
    512.0,
    1024.0,
    2048.0,
    4096.0,
)
TRACE_HYBRID_LAMBDAS: tuple[float, ...] = (
    0.01,
    0.03,
    0.1,
    0.3,
    1.0,
    3.0,
    10.0,
    30.0,
    100.0,
    300.0,
)
FIXED_TRACE_HYBRID_LAMBDA: float = 1.0


@dataclass(frozen=True)
class RebuttalCpuConfig:
    """Configuration for Package 1 CPU baselines and timing experiments."""

    seed: int = 0
    embedding_dim: int = 24
    teacher_rank: int = 8
    initial_rank: int = 1
    final_rank: int = 8
    sequence_length: int = 8
    train_size: int = 4096
    test_size: int = 2048
    stats_size_softmax: int = 512
    pretrain_steps_sq: int = 300
    pretrain_steps_kl: int = 500
    batch_size: int = 128
    pretrain_learning_rate: float = 3e-2
    random_init_scale: float = 0.05
    ridge_sq: float = 1e-8
    ridge_kl: float = 1e-6
    teacher_scale_kl: float = 5.0
    temperature: float = 1.0
    gesmundo_learning_rates: tuple[float, ...] = (3e-3, 1e-2, 3e-2)
    gesmundo_checkpoints: tuple[int, ...] = (0, 10, 25, 50, 100, 200, 400, 800, 1600)
    run_squared: bool = True


def expand_function_preserving(
    student: Student,
    added_rank: int,
    *,
    rng: np.random.Generator,
    scale: float | None = None,
) -> Student:
    """Expand ``W_Q, W_K`` without altering ``P = W_Q W_K^T`` (Gesmundo & Maile style).

    New columns in ``W_Q`` are initialized with small Gaussian noise and new
    columns in ``W_K`` are exact zeros so ``U_Q U_K^T = 0`` while breaking the
    ``(0, 0)`` bilinear saddle point for subsequent gradient descent.
    """

    if added_rank <= 0:
        msg = f"added_rank must be positive, got {added_rank}."
        raise ValueError(msg)
    if scale is None:
        rms = float(np.linalg.norm(student.w_q) / math.sqrt(max(student.w_q.size, 1)))
        scale = rms if rms > 1e-12 else 0.05
    new_q = rng.normal(scale=scale, size=(student.embedding_dim, added_rank))
    new_k = np.zeros((student.embedding_dim, added_rank), dtype=np.float64)
    return Student(
        w_q=np.concatenate([student.w_q.copy(), new_q], axis=1),
        w_k=np.concatenate([student.w_k.copy(), new_k], axis=1),
    )


def tiny_separate_zero(student: Student, added_rank: int) -> Student:
    """Append zero columns ``(0, 0)`` where first-order bilinear partials vanish."""

    if added_rank <= 0:
        msg = f"added_rank must be positive, got {added_rank}."
        raise ValueError(msg)
    zeros = np.zeros((student.embedding_dim, added_rank), dtype=np.float64)
    return Student(
        w_q=np.concatenate([student.w_q.copy(), zeros], axis=1),
        w_k=np.concatenate([student.w_k.copy(), zeros.copy()], axis=1),
    )


def solve_linear_tiny_left(
    x: FloatArray,
    target: FloatArray,
    u_k: FloatArray,
    ridge: float,
) -> FloatArray:
    """Solve linear TINY least squares for ``U_Q`` with fixed ``U_K``.

    Minimizes ``(1/n) sum_i ||T_i - X_i U_Q (X_i U_K)^T||_F^2 + ridge ||U_Q||_F^2``.
    """

    n, _, embedding_dim = x.shape
    added_rank = u_k.shape[1]
    z = x @ u_k  # [n, s, k]
    c_u_k = np.einsum("nse,nst,ntk->ek", x, target, z, optimize=True) / n
    gram = np.einsum("nti,ntj,nsk,nsl->ikjl", z, z, x, x, optimize=True) / n
    system = gram.reshape(added_rank * embedding_dim, added_rank * embedding_dim)
    system = system + ridge * np.eye(added_rank * embedding_dim, dtype=np.float64)
    rhs = c_u_k.T.reshape(-1)
    sol = np.linalg.solve(system, rhs)
    return sol.reshape(added_rank, embedding_dim).T


def solve_linear_tiny_right(
    x: FloatArray,
    target: FloatArray,
    u_q: FloatArray,
    ridge: float,
) -> FloatArray:
    """Solve linear TINY least squares for ``U_K`` with fixed ``U_Q``."""

    return solve_linear_tiny_left(x, np.swapaxes(target, -1, -2), u_q, ridge)


def _column_orthonormal(embedding_dim: int, rank: int, rng: np.random.Generator) -> FloatArray:
    raw = rng.normal(size=(embedding_dim, rank))
    q_mat, _ = np.linalg.qr(raw)
    return q_mat[:, :rank]


def _normalize_columns(matrix: FloatArray) -> FloatArray:
    norms = np.linalg.norm(matrix, axis=0, keepdims=True)
    safe = np.where(norms > 1e-12, norms, 1.0)
    return matrix / safe


def _append_explicit_factors(student: Student, u_q: FloatArray, u_k: FloatArray) -> Student:
    return Student(
        w_q=np.concatenate([student.w_q, u_q], axis=1),
        w_k=np.concatenate([student.w_k, u_k], axis=1),
    )


def _best_softmax_append_factors(
    *,
    student: Student,
    u_q: FloatArray,
    u_k: FloatArray,
    x_calib: FloatArray,
    probs_calib: FloatArray,
    temperature: float,
) -> tuple[Student, float]:
    best_step = 0.0
    best_student = _append_explicit_factors(student, np.zeros_like(u_q), np.zeros_like(u_k))
    best_loss = student_kl_loss(best_student, x_calib, probs_calib, temperature=temperature)
    for step in SOFTMAX_STEP_GRID[1:]:
        root = math.sqrt(step)
        candidate = _append_explicit_factors(student, root * u_q, root * u_k)
        loss = student_kl_loss(candidate, x_calib, probs_calib, temperature=temperature)
        if loss < best_loss:
            best_step = step
            best_student = candidate
            best_loss = loss
    return best_student, best_step


def _best_softmax_global_step(
    *,
    student: Student,
    delta_p: FloatArray,
    rank: int,
    x_calib: FloatArray,
    probs_calib: FloatArray,
    temperature: float,
) -> tuple[Student, float]:
    best_step = 0.0
    best_student = factorize_p_matrix(student.p_matrix, rank)
    best_loss = student_kl_loss(best_student, x_calib, probs_calib, temperature=temperature)
    for step in SOFTMAX_STEP_GRID[1:]:
        candidate = factorize_p_matrix(student.p_matrix + step * delta_p, rank)
        loss = student_kl_loss(candidate, x_calib, probs_calib, temperature=temperature)
        if loss < best_loss:
            best_step = step
            best_student = candidate
            best_loss = loss
    return best_student, best_step


def _best_softmax_append_step(
    *,
    student: Student,
    delta_p: FloatArray,
    added_rank: int,
    x_calib: FloatArray,
    probs_calib: FloatArray,
    temperature: float,
) -> tuple[Student, float]:
    best_step = 0.0
    best_student = append_rank_update(student, delta_p, added_rank, scale=0.0)
    best_loss = student_kl_loss(best_student, x_calib, probs_calib, temperature=temperature)
    for step in SOFTMAX_STEP_GRID[1:]:
        candidate = append_rank_update(student, delta_p, added_rank, scale=step)
        loss = student_kl_loss(candidate, x_calib, probs_calib, temperature=temperature)
        if loss < best_loss:
            best_step = step
            best_student = candidate
            best_loss = loss
    return best_student, best_step


def _eval_task_loss(
    *,
    task: TaskType,
    student: Student,
    x: FloatArray,
    target_data: FloatArray,
    temperature: float,
) -> float:
    if task == "squared_logit":
        return student_loss(student, x, target_data)
    return student_kl_loss(student, x, target_data, temperature=temperature)


def train_gesmundo_trajectory(
    *,
    task: TaskType,
    mode: ExpansionMode,
    pretrained: Student,
    added_rank: int,
    x_train: FloatArray,
    target_train: FloatArray,
    x_test: FloatArray,
    target_test: FloatArray,
    p_star: FloatArray,
    teacher_rank: int,
    train_before: float,
    test_before: float,
    batch_size: int,
    learning_rates: tuple[float, ...],
    checkpoints: tuple[int, ...],
    seed: int,
    temperature: float = 1.0,
) -> tuple[float, list[dict[str, float | int]]]:
    """Run Gesmundo-style function-preserving expansion + factor-space Adam.

    Selects the learning rate on final training loss (never test loss), then
    returns ``(best_lr, checkpoint_rows)`` for the winning trajectory.
    """

    ordered_checkpoints = sorted(set(checkpoints))
    max_step = ordered_checkpoints[-1]
    old_rank = pretrained.rank
    alignment_rank = min(old_rank + added_rank, teacher_rank)

    best_lr = learning_rates[0]
    best_train_final = float("inf")
    best_rows: list[dict[str, float | int]] = []

    for lr in learning_rates:
        run_rng = np.random.default_rng(seed * 1009 + 17)
        expanded = expand_function_preserving(pretrained, added_rank, rng=run_rng)
        state = make_adam_state(expanded)
        n_samples = x_train.shape[0]
        rows: list[dict[str, float | int]] = []
        cumulative_seconds = 0.0

        def _snapshot(
            step_idx: int,
            elapsed: float,
            cur_student: Student,
            rows_out: list[dict[str, float | int]],
        ) -> None:
            tr_after = _eval_task_loss(
                task=task,
                student=cur_student,
                x=x_train,
                target_data=target_train,
                temperature=temperature,
            )
            te_after = _eval_task_loss(
                task=task,
                student=cur_student,
                x=x_test,
                target_data=target_test,
                temperature=temperature,
            )
            rows_out.append(
                {
                    "step": step_idx,
                    "window_evaluations": step_idx * batch_size,
                    "elapsed_seconds": elapsed,
                    "train_loss_ratio": tr_after / train_before,
                    "test_loss_ratio": te_after / test_before,
                    "relative_p_error": relative_frobenius_error(cur_student.p_matrix, p_star),
                    "subspace_alignment": subspace_alignment(
                        cur_student.p_matrix, p_star, alignment_rank
                    ),
                    "effective_rank": effective_rank(cur_student.p_matrix),
                }
            )

        if 0 in ordered_checkpoints:
            _snapshot(0, 0.0, expanded, rows)

        step_start = time.perf_counter()
        for step_idx in range(1, max_step + 1):
            batch_idx = run_rng.integers(0, n_samples, size=batch_size)
            if task == "squared_logit":
                grad_q, grad_k = parameter_gradients(
                    expanded, x_train[batch_idx], target_train[batch_idx]
                )
            else:
                grad_q, grad_k = kl_parameter_gradients(
                    expanded,
                    x_train[batch_idx],
                    target_train[batch_idx],
                    temperature=temperature,
                )
            if mode == "append":
                grad_q[:, :old_rank] = 0.0
                grad_k[:, :old_rank] = 0.0
            adam_step(expanded, state, grad_q, grad_k, learning_rate=lr)
            if step_idx in ordered_checkpoints:
                cumulative_seconds += time.perf_counter() - step_start
                _snapshot(step_idx, cumulative_seconds, expanded, rows)
                step_start = time.perf_counter()

        final_train_ratio = float(rows[-1]["train_loss_ratio"])
        if final_train_ratio < best_train_final:
            best_train_final = final_train_ratio
            best_lr = lr
            best_rows = rows

    return best_lr, best_rows


def _make_cpu_record(
    *,
    task: TaskType,
    method: str,
    seed: int,
    config: RebuttalCpuConfig,
    student: Student,
    p_star: FloatArray,
    x_train: FloatArray,
    target_train: FloatArray,
    x_test: FloatArray,
    target_test: FloatArray,
    train_before: float,
    test_before: float,
    stats_seconds: float,
    solve_seconds: float,
    realization_seconds: float,
    extra_metrics: dict[str, int | float | str | bool | None] | None = None,
) -> ExperimentRecord:
    alignment_rank = min(student.rank, config.teacher_rank)
    train_after = _eval_task_loss(
        task=task,
        student=student,
        x=x_train,
        target_data=target_train,
        temperature=config.temperature,
    )
    test_after = _eval_task_loss(
        task=task,
        student=student,
        x=x_test,
        target_data=target_test,
        temperature=config.temperature,
    )
    total_growth = stats_seconds + solve_seconds + realization_seconds
    metrics: dict[str, int | float | str | bool | None] = {
        "task": task,
        "train_loss_before": train_before,
        "train_loss_after": train_after,
        "test_loss_before": test_before,
        "test_loss_after": test_after,
        "train_loss_ratio": train_after / train_before,
        "test_loss_ratio": test_after / test_before,
        "relative_p_error": relative_frobenius_error(student.p_matrix, p_star),
        "subspace_alignment": subspace_alignment(student.p_matrix, p_star, alignment_rank),
        "effective_rank": effective_rank(student.p_matrix),
        "stats_seconds": stats_seconds,
        "solve_seconds": solve_seconds,
        "realization_seconds": realization_seconds,
        "total_growth_seconds": total_growth,
    }
    if extra_metrics is not None:
        metrics.update(extra_metrics)
    return ExperimentRecord(
        experiment=f"rebuttal_baselines_{task}",
        method=method,
        seed=seed,
        config=cast("dict[str, int | float | str | bool | None]", asdict(config)),
        metrics=metrics,
    )


def run_rebuttal_cpu_seed(config: RebuttalCpuConfig) -> list[ExperimentRecord]:
    """Run all Package 1 baselines and timing breakdowns for one seed on CPU."""

    records: list[ExperimentRecord] = []
    added_rank = config.final_rank - config.initial_rank
    if added_rank <= 0:
        msg = "final_rank must exceed initial_rank."
        raise ValueError(msg)

    # ------------------------------------------------------------------
    # Task 1: Squared-logit recovery
    # ------------------------------------------------------------------
    if config.run_squared:
        rng_sq = np.random.default_rng(config.seed)
        data_sq = make_synthetic_attention_data(
            seed=config.seed,
            train_size=config.train_size,
            test_size=config.test_size,
            sequence_length=config.sequence_length,
            embedding_dim=config.embedding_dim,
            teacher_rank=config.teacher_rank,
        )
        init_sq = make_student(
            embedding_dim=config.embedding_dim,
            rank=config.initial_rank,
            rng=rng_sq,
            init_scale=config.random_init_scale,
        )
        pre_sq = train_student(
            init_sq,
            data_sq.x_train,
            data_sq.logits_train,
            steps=config.pretrain_steps_sq,
            batch_size=config.batch_size,
            learning_rate=config.pretrain_learning_rate,
            rng=rng_sq,
        )
        tr_before_sq = student_loss(pre_sq, data_sq.x_train, data_sq.logits_train)
        te_before_sq = student_loss(pre_sq, data_sq.x_test, data_sq.logits_test)

        # Statistics accumulation (shared timing)
        t0 = time.perf_counter()
        target_sq = target_from_student(pre_sq, data_sq.x_train, data_sq.logits_train)
        stats_sq = compute_stats_from_logit_target(data_sq.x_train, target_sq)
        stats_sec_sq = time.perf_counter() - t0

        # Gradient-C append
        t0 = time.perf_counter()
        grad_step_sq = optimal_nonnegative_step(
            student=pre_sq,
            x=data_sq.x_train,
            target_logits=data_sq.logits_train,
            delta_p=stats_sq.c_matrix,
        )
        grad_sq = append_rank_update(pre_sq, stats_sq.c_matrix, added_rank, scale=grad_step_sq)
        real_sec = time.perf_counter() - t0
        records.append(
            _make_cpu_record(
                task="squared_logit",
                method="gradient_c_append",
                seed=config.seed,
                config=config,
                student=grad_sq,
                p_star=data_sq.p_star,
                x_train=data_sq.x_train,
                target_train=data_sq.logits_train,
                x_test=data_sq.x_test,
                target_test=data_sq.logits_test,
                train_before=tr_before_sq,
                test_before=te_before_sq,
                stats_seconds=stats_sec_sq,
                solve_seconds=0.0,
                realization_seconds=real_sec,
            )
        )

        # Separate-factor TINY baselines
        t0 = time.perf_counter()
        tiny_zero_sq = tiny_separate_zero(pre_sq, added_rank)
        real_sec = time.perf_counter() - t0
        records.append(
            _make_cpu_record(
                task="squared_logit",
                method="tiny_separate_zero",
                seed=config.seed,
                config=config,
                student=tiny_zero_sq,
                p_star=data_sq.p_star,
                x_train=data_sq.x_train,
                target_train=data_sq.logits_train,
                x_test=data_sq.x_test,
                target_test=data_sq.logits_test,
                train_before=tr_before_sq,
                test_before=te_before_sq,
                stats_seconds=0.0,
                solve_seconds=0.0,
                realization_seconds=real_sec,
            )
        )

        t0 = time.perf_counter()
        u_k_rand = _column_orthonormal(
            config.embedding_dim, added_rank, np.random.default_rng(config.seed + 101)
        )
        u_q_ls = solve_linear_tiny_left(data_sq.x_train, target_sq, u_k_rand, config.ridge_sq)
        solve_sec = time.perf_counter() - t0
        t0 = time.perf_counter()
        tiny_1_sq = _append_explicit_factors(pre_sq, u_q_ls, u_k_rand)
        real_sec = time.perf_counter() - t0
        records.append(
            _make_cpu_record(
                task="squared_logit",
                method="tiny_one_sided_ls",
                seed=config.seed,
                config=config,
                student=tiny_1_sq,
                p_star=data_sq.p_star,
                x_train=data_sq.x_train,
                target_train=data_sq.logits_train,
                x_test=data_sq.x_test,
                target_test=data_sq.logits_test,
                train_before=tr_before_sq,
                test_before=te_before_sq,
                stats_seconds=0.0,
                solve_seconds=solve_sec,
                realization_seconds=real_sec,
            )
        )

        t0 = time.perf_counter()
        u_q_norm = _normalize_columns(u_q_ls)
        u_k_alt = solve_linear_tiny_right(data_sq.x_train, target_sq, u_q_norm, config.ridge_sq)
        alt_solve_sec = solve_sec + (time.perf_counter() - t0)
        t0 = time.perf_counter()
        tiny_alt_sq = _append_explicit_factors(pre_sq, u_q_norm, u_k_alt)
        real_sec = time.perf_counter() - t0
        records.append(
            _make_cpu_record(
                task="squared_logit",
                method="tiny_alternating_1step",
                seed=config.seed,
                config=config,
                student=tiny_alt_sq,
                p_star=data_sq.p_star,
                x_train=data_sq.x_train,
                target_train=data_sq.logits_train,
                x_test=data_sq.x_test,
                target_test=data_sq.logits_test,
                train_before=tr_before_sq,
                test_before=te_before_sq,
                stats_seconds=0.0,
                solve_seconds=alt_solve_sec,
                realization_seconds=real_sec,
            )
        )

        # TAU-FU dense + CG global + CG append
        if config.embedding_dim <= 32:
            t0 = time.perf_counter()
            delta_dense_sq = solve_explicit(stats_sq, config.ridge_sq)
            solve_dense_sec = time.perf_counter() - t0
            t0 = time.perf_counter()
            dense_global_sq = factorize_p_matrix(
                pre_sq.p_matrix + delta_dense_sq, config.final_rank
            )
            real_sec = time.perf_counter() - t0
            records.append(
                _make_cpu_record(
                    task="squared_logit",
                    method="tau_fu_dense_global",
                    seed=config.seed,
                    config=config,
                    student=dense_global_sq,
                    p_star=data_sq.p_star,
                    x_train=data_sq.x_train,
                    target_train=data_sq.logits_train,
                    x_test=data_sq.x_test,
                    target_test=data_sq.logits_test,
                    train_before=tr_before_sq,
                    test_before=te_before_sq,
                    stats_seconds=stats_sec_sq,
                    solve_seconds=solve_dense_sec,
                    realization_seconds=real_sec,
                )
            )

        t0 = time.perf_counter()
        cg_sq = solve_cg(stats_sq, config.ridge_sq, tolerance=1e-8)
        solve_cg_sec = time.perf_counter() - t0

        t0 = time.perf_counter()
        cg_global_sq = factorize_p_matrix(pre_sq.p_matrix + cg_sq.delta_p, config.final_rank)
        real_sec = time.perf_counter() - t0
        records.append(
            _make_cpu_record(
                task="squared_logit",
                method="tau_fu_cg_global",
                seed=config.seed,
                config=config,
                student=cg_global_sq,
                p_star=data_sq.p_star,
                x_train=data_sq.x_train,
                target_train=data_sq.logits_train,
                x_test=data_sq.x_test,
                target_test=data_sq.logits_test,
                train_before=tr_before_sq,
                test_before=te_before_sq,
                stats_seconds=stats_sec_sq,
                solve_seconds=solve_cg_sec,
                realization_seconds=real_sec,
                extra_metrics={
                    "cg_iterations": cg_sq.iterations,
                    "cg_relative_residual": cg_sq.relative_residual,
                },
            )
        )

        t0 = time.perf_counter()
        cg_step_sq = optimal_nonnegative_step(
            student=pre_sq,
            x=data_sq.x_train,
            target_logits=data_sq.logits_train,
            delta_p=cg_sq.delta_p,
        )
        cg_append_sq = append_rank_update(pre_sq, cg_sq.delta_p, added_rank, scale=cg_step_sq)
        real_sec = time.perf_counter() - t0
        records.append(
            _make_cpu_record(
                task="squared_logit",
                method="tau_fu_cg_append",
                seed=config.seed,
                config=config,
                student=cg_append_sq,
                p_star=data_sq.p_star,
                x_train=data_sq.x_train,
                target_train=data_sq.logits_train,
                x_test=data_sq.x_test,
                target_test=data_sq.logits_test,
                train_before=tr_before_sq,
                test_before=te_before_sq,
                stats_seconds=stats_sec_sq,
                solve_seconds=solve_cg_sec,
                realization_seconds=real_sec,
                extra_metrics={
                    "cg_iterations": cg_sq.iterations,
                    "cg_relative_residual": cg_sq.relative_residual,
                },
            )
        )

        # Gesmundo & Maile trajectories (global & append)
        for mode in ("global", "append"):
            best_lr, traj_rows = train_gesmundo_trajectory(
                task="squared_logit",
                mode=mode,
                pretrained=pre_sq,
                added_rank=added_rank,
                x_train=data_sq.x_train,
                target_train=data_sq.logits_train,
                x_test=data_sq.x_test,
                target_test=data_sq.logits_test,
                p_star=data_sq.p_star,
                teacher_rank=config.teacher_rank,
                train_before=tr_before_sq,
                test_before=te_before_sq,
                batch_size=config.batch_size,
                learning_rates=config.gesmundo_learning_rates,
                checkpoints=config.gesmundo_checkpoints,
                seed=config.seed,
            )
            for row in traj_rows:
                step_val = int(row["step"])
                records.append(
                    ExperimentRecord(
                        experiment="rebuttal_baselines_squared_logit_traj",
                        method=f"gesmundo_{mode}_adam",
                        seed=config.seed,
                        config=cast("dict[str, int | float | str | bool | None]", asdict(config)),
                        metrics={
                            "task": "squared_logit",
                            "mode": mode,
                            "selected_lr": best_lr,
                            **row,
                            "total_growth_seconds": float(row["elapsed_seconds"]),
                            "is_final_checkpoint": step_val == max(config.gesmundo_checkpoints),
                        },
                    )
                )

    # ------------------------------------------------------------------
    # Task 2: Softmax / KL distillation
    # ------------------------------------------------------------------
    rng_kl = np.random.default_rng(config.seed)
    data_kl = make_synthetic_softmax_attention_data(
        seed=config.seed,
        train_size=config.train_size,
        test_size=config.test_size,
        sequence_length=config.sequence_length,
        embedding_dim=config.embedding_dim,
        teacher_rank=config.teacher_rank,
        teacher_scale=config.teacher_scale_kl,
        temperature=config.temperature,
    )
    init_kl = make_student(
        embedding_dim=config.embedding_dim,
        rank=config.initial_rank,
        rng=rng_kl,
        init_scale=config.random_init_scale,
    )
    pre_kl = train_student_kl(
        init_kl,
        data_kl.x_train,
        data_kl.probs_train,
        steps=config.pretrain_steps_kl,
        batch_size=config.batch_size,
        learning_rate=config.pretrain_learning_rate,
        rng=rng_kl,
        temperature=config.temperature,
    )
    tr_before_kl = student_kl_loss(
        pre_kl, data_kl.x_train, data_kl.probs_train, temperature=config.temperature
    )
    te_before_kl = student_kl_loss(
        pre_kl, data_kl.x_test, data_kl.probs_test, temperature=config.temperature
    )
    stats_idx = rng_kl.choice(config.train_size, size=config.stats_size_softmax, replace=False)
    remaining_mask = np.ones(config.train_size, dtype=bool)
    remaining_mask[stats_idx] = False
    remaining_idx = np.flatnonzero(remaining_mask)
    if remaining_idx.size > 0:
        val_size = min(config.stats_size_softmax, remaining_idx.size)
        val_idx = rng_kl.choice(remaining_idx, size=val_size, replace=False)
        selected_by = "heldout_train_val_kl"
    else:
        val_idx = stats_idx
        selected_by = "in_sample_calib_kl"
    x_calib = data_kl.x_train[stats_idx]
    probs_calib = data_kl.probs_train[stats_idx]
    x_val_select = data_kl.x_train[val_idx]
    probs_val_select = data_kl.probs_train[val_idx]
    selection_meta: dict[str, int | float | str | bool | None] = {
        "selected_by": selected_by,
        "val_size": int(val_idx.size),
    }

    t0 = time.perf_counter()
    target_kl = kl_target_from_student(pre_kl, x_calib, probs_calib, temperature=config.temperature)
    stats_kl = compute_stats_from_logit_target(x_calib, target_kl)
    fisher_stats = compute_softmax_fisher_stats(
        x=x_calib,
        target=target_kl,
        probabilities=probs_calib,
        temperature=config.temperature,
    )
    stats_sec_kl = time.perf_counter() - t0

    # Gradient-C append
    t0 = time.perf_counter()
    grad_kl, grad_step_kl = _best_softmax_append_step(
        student=pre_kl,
        delta_p=stats_kl.c_matrix,
        added_rank=added_rank,
        x_calib=x_val_select,
        probs_calib=probs_val_select,
        temperature=config.temperature,
    )
    real_sec = time.perf_counter() - t0
    records.append(
        _make_cpu_record(
            task="softmax_kl",
            method="gradient_c_append",
            seed=config.seed,
            config=config,
            student=grad_kl,
            p_star=data_kl.p_star,
            x_train=data_kl.x_train,
            target_train=data_kl.probs_train,
            x_test=data_kl.x_test,
            target_test=data_kl.probs_test,
            train_before=tr_before_kl,
            test_before=te_before_kl,
            stats_seconds=stats_sec_kl,
            solve_seconds=0.0,
            realization_seconds=real_sec,
            extra_metrics={"line_step": grad_step_kl, **selection_meta},
        )
    )

    # Separate-factor TINY on softmax/KL
    t0 = time.perf_counter()
    tiny_zero_kl = tiny_separate_zero(pre_kl, added_rank)
    real_sec = time.perf_counter() - t0
    records.append(
        _make_cpu_record(
            task="softmax_kl",
            method="tiny_separate_zero",
            seed=config.seed,
            config=config,
            student=tiny_zero_kl,
            p_star=data_kl.p_star,
            x_train=data_kl.x_train,
            target_train=data_kl.probs_train,
            x_test=data_kl.x_test,
            target_test=data_kl.probs_test,
            train_before=tr_before_kl,
            test_before=te_before_kl,
            stats_seconds=0.0,
            solve_seconds=0.0,
            realization_seconds=real_sec,
        )
    )

    t0 = time.perf_counter()
    u_k_rand_kl = _column_orthonormal(
        config.embedding_dim, added_rank, np.random.default_rng(config.seed + 202)
    )
    u_q_ls_kl = solve_linear_tiny_left(x_calib, target_kl, u_k_rand_kl, config.ridge_kl)
    solve_sec = time.perf_counter() - t0
    t0 = time.perf_counter()
    tiny_1_kl, tiny_1_step = _best_softmax_append_factors(
        student=pre_kl,
        u_q=u_q_ls_kl,
        u_k=u_k_rand_kl,
        x_calib=x_val_select,
        probs_calib=probs_val_select,
        temperature=config.temperature,
    )
    real_sec = time.perf_counter() - t0
    records.append(
        _make_cpu_record(
            task="softmax_kl",
            method="tiny_one_sided_ls",
            seed=config.seed,
            config=config,
            student=tiny_1_kl,
            p_star=data_kl.p_star,
            x_train=data_kl.x_train,
            target_train=data_kl.probs_train,
            x_test=data_kl.x_test,
            target_test=data_kl.probs_test,
            train_before=tr_before_kl,
            test_before=te_before_kl,
            stats_seconds=0.0,
            solve_seconds=solve_sec,
            realization_seconds=real_sec,
            extra_metrics={"line_step": tiny_1_step, **selection_meta},
        )
    )

    t0 = time.perf_counter()
    u_q_norm_kl = _normalize_columns(u_q_ls_kl)
    u_k_alt_kl = solve_linear_tiny_right(x_calib, target_kl, u_q_norm_kl, config.ridge_kl)
    alt_solve_sec = solve_sec + (time.perf_counter() - t0)
    t0 = time.perf_counter()
    tiny_alt_kl, tiny_alt_step = _best_softmax_append_factors(
        student=pre_kl,
        u_q=u_q_norm_kl,
        u_k=u_k_alt_kl,
        x_calib=x_val_select,
        probs_calib=probs_val_select,
        temperature=config.temperature,
    )
    real_sec = time.perf_counter() - t0
    records.append(
        _make_cpu_record(
            task="softmax_kl",
            method="tiny_alternating_1step",
            seed=config.seed,
            config=config,
            student=tiny_alt_kl,
            p_star=data_kl.p_star,
            x_train=data_kl.x_train,
            target_train=data_kl.probs_train,
            x_test=data_kl.x_test,
            target_test=data_kl.probs_test,
            train_before=tr_before_kl,
            test_before=te_before_kl,
            stats_seconds=0.0,
            solve_seconds=alt_solve_sec,
            realization_seconds=real_sec,
            extra_metrics={"line_step": tiny_alt_step, **selection_meta},
        )
    )

    # TAU-FU CG global & append on softmax/KL
    t0 = time.perf_counter()
    cg_kl = solve_cg(stats_kl, config.ridge_kl, tolerance=1e-8)
    solve_cg_kl_sec = time.perf_counter() - t0

    t0 = time.perf_counter()
    cg_global_kl, cg_global_step_kl = _best_softmax_global_step(
        student=pre_kl,
        delta_p=cg_kl.delta_p,
        rank=config.final_rank,
        x_calib=x_val_select,
        probs_calib=probs_val_select,
        temperature=config.temperature,
    )
    real_sec = time.perf_counter() - t0
    records.append(
        _make_cpu_record(
            task="softmax_kl",
            method="tau_fu_cg_global",
            seed=config.seed,
            config=config,
            student=cg_global_kl,
            p_star=data_kl.p_star,
            x_train=data_kl.x_train,
            target_train=data_kl.probs_train,
            x_test=data_kl.x_test,
            target_test=data_kl.probs_test,
            train_before=tr_before_kl,
            test_before=te_before_kl,
            stats_seconds=stats_sec_kl,
            solve_seconds=solve_cg_kl_sec,
            realization_seconds=real_sec,
            extra_metrics={
                "line_step": cg_global_step_kl,
                "cg_iterations": cg_kl.iterations,
                **selection_meta,
            },
        )
    )

    t0 = time.perf_counter()
    cg_append_kl, cg_append_step_kl = _best_softmax_append_step(
        student=pre_kl,
        delta_p=cg_kl.delta_p,
        added_rank=added_rank,
        x_calib=x_val_select,
        probs_calib=probs_val_select,
        temperature=config.temperature,
    )
    real_sec = time.perf_counter() - t0
    records.append(
        _make_cpu_record(
            task="softmax_kl",
            method="tau_fu_cg_append",
            seed=config.seed,
            config=config,
            student=cg_append_kl,
            p_star=data_kl.p_star,
            x_train=data_kl.x_train,
            target_train=data_kl.probs_train,
            x_test=data_kl.x_test,
            target_test=data_kl.probs_test,
            train_before=tr_before_kl,
            test_before=te_before_kl,
            stats_seconds=stats_sec_kl,
            solve_seconds=solve_cg_kl_sec,
            realization_seconds=real_sec,
            extra_metrics={
                "line_step": cg_append_step_kl,
                "cg_iterations": cg_kl.iterations,
                **selection_meta,
            },
        )
    )

    # Hybrid Fisher CG global (trace-normalized lambda selection on disjoint held-out split)
    h0_tr = h_operator_trace(stats_kl)
    fisher_tr = softmax_fisher_operator_trace(fisher_stats)
    weight_scale = h0_tr / fisher_tr if fisher_tr > 0.0 else 0.0

    best_hyb_student = pre_kl
    best_hyb_val = float("inf")
    best_hyb_lambda = TRACE_HYBRID_LAMBDAS[0]
    best_hyb_step = 0.0
    hyb_solve_total = 0.0
    hyb_real_total = 0.0
    fixed_hyb_student: Student | None = None
    fixed_hyb_step = 0.0
    fixed_hyb_solve_sec = 0.0
    fixed_hyb_real_sec = 0.0
    for lam in TRACE_HYBRID_LAMBDAS:
        t0 = time.perf_counter()
        hyb_res = solve_hybrid_fisher_cg(
            stats=stats_kl,
            fisher_stats=fisher_stats,
            fisher_weight=lam * weight_scale,
            ridge=config.ridge_kl,
            tolerance=1e-8,
        )
        lam_solve_sec = time.perf_counter() - t0
        hyb_solve_total += lam_solve_sec
        t0 = time.perf_counter()
        cand_student, cand_step = _best_softmax_global_step(
            student=pre_kl,
            delta_p=hyb_res.delta_p,
            rank=config.final_rank,
            x_calib=x_val_select,
            probs_calib=probs_val_select,
            temperature=config.temperature,
        )
        cand_loss = student_kl_loss(
            cand_student, x_val_select, probs_val_select, temperature=config.temperature
        )
        lam_real_sec = time.perf_counter() - t0
        hyb_real_total += lam_real_sec
        if lam == FIXED_TRACE_HYBRID_LAMBDA:
            fixed_hyb_student = cand_student
            fixed_hyb_step = cand_step
            fixed_hyb_solve_sec = lam_solve_sec
            fixed_hyb_real_sec = lam_real_sec
        if cand_loss < best_hyb_val:
            best_hyb_val = cand_loss
            best_hyb_student = cand_student
            best_hyb_lambda = lam
            best_hyb_step = cand_step

    if fixed_hyb_student is not None:
        records.append(
            _make_cpu_record(
                task="softmax_kl",
                method="hybrid_cg_global_fixed_lambda",
                seed=config.seed,
                config=config,
                student=fixed_hyb_student,
                p_star=data_kl.p_star,
                x_train=data_kl.x_train,
                target_train=data_kl.probs_train,
                x_test=data_kl.x_test,
                target_test=data_kl.probs_test,
                train_before=tr_before_kl,
                test_before=te_before_kl,
                stats_seconds=stats_sec_kl,
                solve_seconds=fixed_hyb_solve_sec,
                realization_seconds=fixed_hyb_real_sec,
                extra_metrics={
                    "selected_lambda": FIXED_TRACE_HYBRID_LAMBDA,
                    "line_step": fixed_hyb_step,
                    **selection_meta,
                },
            )
        )

    records.append(
        _make_cpu_record(
            task="softmax_kl",
            method="hybrid_cg_global",
            seed=config.seed,
            config=config,
            student=best_hyb_student,
            p_star=data_kl.p_star,
            x_train=data_kl.x_train,
            target_train=data_kl.probs_train,
            x_test=data_kl.x_test,
            target_test=data_kl.probs_test,
            train_before=tr_before_kl,
            test_before=te_before_kl,
            stats_seconds=stats_sec_kl,
            solve_seconds=hyb_solve_total,
            realization_seconds=hyb_real_total,
            extra_metrics={
                "selected_lambda": best_hyb_lambda,
                "line_step": best_hyb_step,
                **selection_meta,
            },
        )
    )

    # Gesmundo & Maile trajectories on softmax/KL (global & append)
    for mode in ("global", "append"):
        best_lr, traj_rows = train_gesmundo_trajectory(
            task="softmax_kl",
            mode=mode,
            pretrained=pre_kl,
            added_rank=added_rank,
            x_train=data_kl.x_train,
            target_train=data_kl.probs_train,
            x_test=data_kl.x_test,
            target_test=data_kl.probs_test,
            p_star=data_kl.p_star,
            teacher_rank=config.teacher_rank,
            train_before=tr_before_kl,
            test_before=te_before_kl,
            batch_size=config.batch_size,
            learning_rates=config.gesmundo_learning_rates,
            checkpoints=config.gesmundo_checkpoints,
            seed=config.seed,
            temperature=config.temperature,
        )
        for row in traj_rows:
            step_val = int(row["step"])
            records.append(
                ExperimentRecord(
                    experiment="rebuttal_baselines_softmax_kl_traj",
                    method=f"gesmundo_{mode}_adam",
                    seed=config.seed,
                    config=cast("dict[str, int | float | str | bool | None]", asdict(config)),
                    metrics={
                        "task": "softmax_kl",
                        "mode": mode,
                        "selected_lr": best_lr,
                        **row,
                        "total_growth_seconds": float(row["elapsed_seconds"]),
                        "is_final_checkpoint": step_val == max(config.gesmundo_checkpoints),
                    },
                )
            )

    return records


def run_rebuttal_gpu_width_suite(
    *,
    seeds: list[int],
    device: str = "cuda",
) -> list[ExperimentRecord]:
    """Full-phase timing breakdown (stats + solve + SVD) on Torch CPU/CUDA.

    Covers ``e in {64, 128}`` (both dense and CG) plus ``e = 512`` at
    ``(n=4096, s=8)`` (rank boundary ``ns^2 = e^2``) and ``(n=256, s=64)``
    (oversampled ``ns^2 = 4 e^2``).
    """

    import torch

    from tau_fu.gpu_solvers import (
        compute_c_matrix,
        solve_cg_torch,
        solve_dense_torch,
    )

    torch_device = torch.device(device)
    if torch_device.type == "cuda" and not torch.cuda.is_available():
        msg = "CUDA is unavailable for gpu-width suite."
        raise RuntimeError(msg)

    cases: tuple[tuple[str, int, int, int, bool], ...] = (
        ("e64_n4096_s8", 64, 4096, 8, True),
        ("e128_n4096_s8", 128, 4096, 8, True),
        ("e512_n4096_s8", 512, 4096, 8, False),
        ("e512_n256_s64", 512, 256, 64, False),
    )

    def _sync() -> None:
        if torch_device.type == "cuda":
            torch.cuda.synchronize(torch_device)

    records: list[ExperimentRecord] = []
    previous_precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        with torch.inference_mode():
            if torch_device.type == "cuda":
                for warmup_dtype in (torch.float64, torch.float32):
                    x_w = torch.randn(16, 8, 16, device=torch_device, dtype=warmup_dtype)
                    t_w = torch.randn(16, 8, 8, device=torch_device, dtype=warmup_dtype)
                    c_w = compute_c_matrix(x_w, t_w, chunk_size=8)
                    _ = solve_dense_torch(x_w, c_w, 1e-4)
                    _ = solve_cg_torch(x_w, c_w, 1e-4, tolerance=1e-4, max_iterations=10)
                _sync()
            for seed in seeds:
                for case_name, emb_dim, n_train, seq_len, include_dense in cases:
                    dtype = torch.float64 if emb_dim <= 128 else torch.float32
                    dtype_name = "float64" if emb_dim <= 128 else "float32"
                    tol = 1e-8 if emb_dim <= 128 else 1e-4
                    ridge = 1e-8
                    data = make_synthetic_attention_data(
                        seed=seed,
                        train_size=n_train,
                        test_size=512,
                        sequence_length=seq_len,
                        embedding_dim=emb_dim,
                        teacher_rank=8,
                    )
                    rng = np.random.default_rng(seed)
                    init = make_student(embedding_dim=emb_dim, rank=1, rng=rng)
                    pre = train_student(
                        init,
                        data.x_train,
                        data.logits_train,
                        steps=300,
                        batch_size=128,
                        learning_rate=3e-2,
                        rng=rng,
                    )
                    te_before = student_loss(pre, data.x_test, data.logits_test)
                    target = target_from_student(pre, data.x_train, data.logits_train)
                    x_t = torch.as_tensor(data.x_train, dtype=dtype, device=torch_device)
                    target_t = torch.as_tensor(target, dtype=dtype, device=torch_device)

                    _sync()
                    t0 = time.perf_counter()
                    c_mat = compute_c_matrix(x_t, target_t, chunk_size=16)
                    _sync()
                    stats_sec = time.perf_counter() - t0

                    if include_dense:
                        _sync()
                        t0 = time.perf_counter()
                        delta_dense = solve_dense_torch(x_t, c_mat, ridge)
                        _sync()
                        dense_solve_sec = time.perf_counter() - t0
                        t0 = time.perf_counter()
                        dense_cpu = delta_dense.detach().cpu().to(torch.float64).numpy()
                        grown_dense = factorize_p_matrix(pre.p_matrix + dense_cpu, 8)
                        real_dense_sec = time.perf_counter() - t0
                        te_after = student_loss(grown_dense, data.x_test, data.logits_test)
                        records.append(
                            ExperimentRecord(
                                experiment="rebuttal_timing_gpu_width",
                                method="tau_fu_dense_global",
                                seed=seed,
                                config={
                                    "case": case_name,
                                    "embedding_dim": emb_dim,
                                    "train_size": n_train,
                                    "sequence_length": seq_len,
                                    "dtype": dtype_name,
                                    "device": torch_device.type,
                                },
                                metrics={
                                    "test_loss_ratio": te_after / te_before,
                                    "relative_p_error": relative_frobenius_error(
                                        grown_dense.p_matrix, data.p_star
                                    ),
                                    "stats_seconds": stats_sec,
                                    "solve_seconds": dense_solve_sec,
                                    "realization_seconds": real_dense_sec,
                                    "total_growth_seconds": (
                                        stats_sec + dense_solve_sec + real_dense_sec
                                    ),
                                    "cg_iterations": None,
                                    "cg_true_relative_residual": None,
                                },
                            )
                        )

                    _sync()
                    t0 = time.perf_counter()
                    cg_res = solve_cg_torch(
                        x_t,
                        c_mat,
                        ridge,
                        tolerance=tol,
                        max_iterations=2000,
                        max_seconds=300.0,
                        chunk_size=16,
                    )
                    _sync()
                    cg_solve_sec = time.perf_counter() - t0

                    t0 = time.perf_counter()
                    cg_cpu = cg_res.delta_p.detach().cpu().to(torch.float64).numpy()
                    grown_cg = factorize_p_matrix(pre.p_matrix + cg_cpu, 8)
                    real_cg_sec = time.perf_counter() - t0
                    te_after_cg = student_loss(grown_cg, data.x_test, data.logits_test)
                    records.append(
                        ExperimentRecord(
                            experiment="rebuttal_timing_gpu_width",
                            method="tau_fu_cg_global",
                            seed=seed,
                            config={
                                "case": case_name,
                                "embedding_dim": emb_dim,
                                "train_size": n_train,
                                "sequence_length": seq_len,
                                "dtype": dtype_name,
                                "device": torch_device.type,
                            },
                            metrics={
                                "test_loss_ratio": te_after_cg / te_before,
                                "relative_p_error": relative_frobenius_error(
                                    grown_cg.p_matrix, data.p_star
                                ),
                                "stats_seconds": stats_sec,
                                "solve_seconds": cg_solve_sec,
                                "realization_seconds": real_cg_sec,
                                "total_growth_seconds": stats_sec + cg_solve_sec + real_cg_sec,
                                "cg_iterations": cg_res.iterations,
                                "cg_true_relative_residual": cg_res.true_relative_residual,
                            },
                        )
                    )
    finally:
        torch.set_float32_matmul_precision(previous_precision)
    return records
