"""Experiment entry points for synthetic low-rank attention recovery."""

from __future__ import annotations

import argparse
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import cast

import numpy as np

from tau_fu.data import (
    make_synthetic_attention_data,
    make_synthetic_retrieval_attention_data,
    make_synthetic_softmax_attention_data,
    row_softmax,
)
from tau_fu.losses import kl_target_from_student, student_kl_loss, student_loss
from tau_fu.metrics import effective_rank, relative_frobenius_error, subspace_alignment
from tau_fu.model import (
    Student,
    append_rank_update,
    energy_rank,
    factorize_p_matrix,
    make_student,
)
from tau_fu.results import ExperimentRecord, append_jsonl, write_csv
from tau_fu.solvers import (
    compute_softmax_fisher_stats,
    compute_stats,
    compute_stats_from_logit_target,
    h_operator_trace,
    optimal_nonnegative_step,
    softmax_fisher_operator_trace,
    solve_cg,
    solve_explicit,
    solve_hybrid_fisher_cg,
    solve_softmax_fisher_cg,
)
from tau_fu.training import train_student, train_student_kl
from tau_fu.types import FloatArray, IntArray

HYBRID_FISHER_LAMBDAS = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0)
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


@dataclass(frozen=True)
class RecoveryConfig:
    """Config for one-shot low-rank recovery after training a small student."""

    seed: int = 0
    train_size: int = 4096
    test_size: int = 2048
    sequence_length: int = 8
    embedding_dim: int = 24
    teacher_rank: int = 8
    initial_rank: int = 1
    final_rank: int = 8
    ridge: float = 1e-8
    stats_size: int | None = None
    pretrain_steps: int = 300
    finetune_steps: int = 500
    batch_size: int = 128
    learning_rate: float = 3e-2
    finetune_learning_rate: float = 3e-3
    random_init_scale: float = 0.05
    output_dir: str = "results"


@dataclass(frozen=True)
class SoftmaxRecoveryConfig:
    """Config for softmax attention distillation after training a small student."""

    seed: int = 0
    train_size: int = 4096
    test_size: int = 2048
    sequence_length: int = 8
    embedding_dim: int = 24
    teacher_rank: int = 8
    initial_rank: int = 1
    final_rank: int = 8
    ridge: float = 1e-6
    stats_size: int | None = 512
    pretrain_steps: int = 500
    batch_size: int = 128
    learning_rate: float = 3e-2
    random_init_scale: float = 0.05
    teacher_scale: float = 5.0
    temperature: float = 1.0
    fisher_source: str = "teacher"
    fisher_blend: float = 0.5
    hybrid_lambda_normalization: str = "none"
    include_hybrid_append: bool = False
    include_finetune: bool = False
    include_auto_rank: bool = False
    finetune_steps: int = 100
    finetune_learning_rate: float = 3e-3
    output_dir: str = "results"


@dataclass(frozen=True)
class RetrievalConfig:
    """Config for direct attention-label retrieval experiments."""

    seed: int = 0
    train_size: int = 1024
    test_size: int = 512
    sequence_length: int = 8
    embedding_dim: int = 16
    initial_rank: int = 1
    final_rank: int = 16
    ridge: float = 1e-6
    stats_size: int | None = 512
    pretrain_steps: int = 200
    finetune_steps: int = 100
    batch_size: int = 128
    learning_rate: float = 3e-2
    finetune_learning_rate: float = 3e-3
    random_init_scale: float = 0.05
    temperature: float = 1.0
    noise_scale: float = 0.05
    target_smoothing: float = 0.02
    output_dir: str = "results"


def _split_stats_and_val_indices(
    train_size: int,
    stats_size: int | None,
    rng: np.random.Generator,
) -> tuple[IntArray, IntArray, str]:
    """Return disjoint ``(stats_indices, val_indices, label)`` when ``stats_size < train_size``."""

    if stats_size is None or stats_size >= train_size:
        all_indices = np.arange(train_size)
        return all_indices, all_indices, "in_sample_full_train_kl"
    stats_indices = rng.choice(train_size, size=stats_size, replace=False)
    remaining_mask = np.ones(train_size, dtype=bool)
    remaining_mask[stats_indices] = False
    remaining_indices = np.flatnonzero(remaining_mask)
    val_size = min(stats_size, int(remaining_indices.size))
    val_indices = rng.choice(remaining_indices, size=val_size, replace=False)
    return stats_indices, val_indices, "heldout_train_val_kl"


def _append_explicit_factors(student: Student, u_q: FloatArray, u_k: FloatArray) -> Student:
    return Student(
        w_q=np.concatenate([student.w_q, u_q], axis=1),
        w_k=np.concatenate([student.w_k, u_k], axis=1),
    )


def _sample_aligned_random_factors(
    *,
    embedding_dim: int,
    added_rank: int,
    init_scale: float,
    c_matrix: FloatArray,
    rng: np.random.Generator,
) -> tuple[FloatArray, FloatArray]:
    raw_q = rng.normal(scale=init_scale, size=(embedding_dim, added_rank))
    raw_k = rng.normal(scale=init_scale, size=(embedding_dim, added_rank))
    if float(np.sum(c_matrix * (raw_q @ raw_k.T))) < 0.0:
        raw_k = -raw_k
    return raw_q, raw_k


def _calibrated_random_append_squared(
    *,
    student: Student,
    added_rank: int,
    init_scale: float,
    c_matrix: FloatArray,
    x_calib: FloatArray,
    target_logits_calib: FloatArray,
    rng: np.random.Generator,
) -> tuple[Student, float]:
    raw_q, raw_k = _sample_aligned_random_factors(
        embedding_dim=student.embedding_dim,
        added_rank=added_rank,
        init_scale=init_scale,
        c_matrix=c_matrix,
        rng=rng,
    )
    step = optimal_nonnegative_step(
        student=student,
        x=x_calib,
        target_logits=target_logits_calib,
        delta_p=raw_q @ raw_k.T,
    )
    if step > 0.0:
        root = math.sqrt(step)
        return _append_explicit_factors(student, root * raw_q, root * raw_k), step
    return _append_explicit_factors(student, raw_q, np.zeros_like(raw_k)), 0.0


def _calibrated_random_append_softmax(
    *,
    student: Student,
    added_rank: int,
    init_scale: float,
    c_matrix: FloatArray,
    x_val: FloatArray,
    target_probs_val: FloatArray,
    temperature: float,
    step_grid: tuple[float, ...],
    rng: np.random.Generator,
) -> tuple[Student, float, float]:
    raw_q, raw_k = _sample_aligned_random_factors(
        embedding_dim=student.embedding_dim,
        added_rank=added_rank,
        init_scale=init_scale,
        c_matrix=c_matrix,
        rng=rng,
    )
    best_step = 0.0
    best_student = _append_explicit_factors(student, raw_q, np.zeros_like(raw_k))
    best_loss = student_kl_loss(best_student, x_val, target_probs_val, temperature=temperature)
    for step in step_grid:
        if step <= 0.0:
            continue
        root = math.sqrt(step)
        candidate = _append_explicit_factors(student, root * raw_q, root * raw_k)
        loss = student_kl_loss(candidate, x_val, target_probs_val, temperature=temperature)
        if loss < best_loss:
            best_step = step
            best_student = candidate
            best_loss = loss
    return best_student, best_step, best_loss


def _record_metrics(
    *,
    method: str,
    seed: int,
    config: RecoveryConfig,
    student: Student,
    p_star: np.ndarray,
    train_loss_before: float,
    train_loss_after: float,
    test_loss_before: float,
    test_loss_after: float,
    elapsed_seconds: float,
    extra_metrics: dict[str, int | float | str | bool | None] | None = None,
) -> ExperimentRecord:
    alignment_rank = min(student.rank, config.teacher_rank)
    metrics: dict[str, int | float | str | bool | None] = {
        "train_loss_before": train_loss_before,
        "train_loss_after": train_loss_after,
        "test_loss_before": test_loss_before,
        "test_loss_after": test_loss_after,
        "train_loss_ratio": train_loss_after / train_loss_before,
        "test_loss_ratio": test_loss_after / test_loss_before,
        "relative_p_error": relative_frobenius_error(student.p_matrix, p_star),
        "subspace_alignment": subspace_alignment(student.p_matrix, p_star, alignment_rank),
        "subspace_alignment_rank": alignment_rank,
        "effective_rank": effective_rank(student.p_matrix),
        "elapsed_seconds": elapsed_seconds,
    }
    if extra_metrics is not None:
        metrics.update(extra_metrics)
    return ExperimentRecord(
        experiment="low_rank_recovery",
        method=method,
        seed=seed,
        config=cast("dict[str, int | float | str | bool | None]", asdict(config)),
        metrics=metrics,
    )


def run_low_rank_recovery(config: RecoveryConfig) -> list[ExperimentRecord]:
    """Run one-shot recovery baselines from the same pre-trained rank-1 student."""

    rng = np.random.default_rng(config.seed)
    data = make_synthetic_attention_data(
        seed=config.seed,
        train_size=config.train_size,
        test_size=config.test_size,
        sequence_length=config.sequence_length,
        embedding_dim=config.embedding_dim,
        teacher_rank=config.teacher_rank,
    )
    initial = make_student(
        embedding_dim=config.embedding_dim,
        rank=config.initial_rank,
        rng=rng,
        init_scale=config.random_init_scale,
    )
    pretrained = train_student(
        initial,
        data.x_train,
        data.logits_train,
        steps=config.pretrain_steps,
        batch_size=config.batch_size,
        learning_rate=config.learning_rate,
        rng=rng,
    )
    train_before = student_loss(pretrained, data.x_train, data.logits_train)
    test_before = student_loss(pretrained, data.x_test, data.logits_test)
    added_rank = config.final_rank - config.initial_rank
    if added_rank <= 0:
        msg = "final_rank must be larger than initial_rank."
        raise ValueError(msg)

    records: list[ExperimentRecord] = []

    def evaluate(
        method: str,
        grown: Student,
        start_time: float,
        extra_metrics: dict[str, int | float | str | bool | None] | None = None,
        *,
        finetune: bool = False,
    ) -> None:
        train_after = student_loss(grown, data.x_train, data.logits_train)
        test_after = student_loss(grown, data.x_test, data.logits_test)
        records.append(
            _record_metrics(
                method=method,
                seed=config.seed,
                config=config,
                student=grown,
                p_star=data.p_star,
                train_loss_before=train_before,
                train_loss_after=train_after,
                test_loss_before=test_before,
                test_loss_after=test_after,
                elapsed_seconds=time.perf_counter() - start_time,
                extra_metrics=extra_metrics,
            )
        )
        if finetune:
            finetuned = train_student(
                grown,
                data.x_train,
                data.logits_train,
                steps=config.finetune_steps,
                batch_size=config.batch_size,
                learning_rate=config.finetune_learning_rate,
                rng=rng,
            )
            records.append(
                _record_metrics(
                    method=f"{method}_finetuned",
                    seed=config.seed,
                    config=config,
                    student=finetuned,
                    p_star=data.p_star,
                    train_loss_before=train_before,
                    train_loss_after=student_loss(finetuned, data.x_train, data.logits_train),
                    test_loss_before=test_before,
                    test_loss_after=student_loss(finetuned, data.x_test, data.logits_test),
                    elapsed_seconds=time.perf_counter() - start_time,
                    extra_metrics=extra_metrics,
                )
            )

    start = time.perf_counter()
    evaluate("fixed_initial", pretrained, start)

    start = time.perf_counter()
    fixed_final_init = make_student(
        embedding_dim=config.embedding_dim,
        rank=config.final_rank,
        rng=rng,
        init_scale=config.random_init_scale,
    )
    fixed_final = train_student(
        fixed_final_init,
        data.x_train,
        data.logits_train,
        steps=config.pretrain_steps + config.finetune_steps,
        batch_size=config.batch_size,
        learning_rate=config.learning_rate,
        rng=rng,
    )
    evaluate("fixed_final_trained", fixed_final, start)

    start = time.perf_counter()
    fixed_final = factorize_p_matrix(data.p_star, config.final_rank)
    evaluate("oracle_rank_svd", fixed_final, start)

    if config.stats_size is None or config.stats_size >= config.train_size:
        stats_indices = np.arange(config.train_size)
    else:
        stats_indices = rng.choice(config.train_size, size=config.stats_size, replace=False)
    stats = compute_stats(
        pretrained,
        data.x_train[stats_indices],
        data.logits_train[stats_indices],
    )
    stats_metrics: dict[str, int | float | str | bool | None] = {
        "stats_size": int(stats_indices.size),
        "stats_fraction": float(stats_indices.size / config.train_size),
    }

    start = time.perf_counter()
    random_grown, random_step = _calibrated_random_append_squared(
        student=pretrained,
        added_rank=added_rank,
        init_scale=config.random_init_scale,
        c_matrix=stats.c_matrix,
        x_calib=data.x_train[stats_indices],
        target_logits_calib=data.logits_train[stats_indices],
        rng=rng,
    )
    evaluate(
        "random_append",
        random_grown,
        start,
        {"line_step": random_step, **stats_metrics},
        finetune=True,
    )

    start = time.perf_counter()
    gradient_step = optimal_nonnegative_step(
        student=pretrained,
        x=data.x_train[stats_indices],
        target_logits=data.logits_train[stats_indices],
        delta_p=stats.c_matrix,
    )
    grad_grown = append_rank_update(pretrained, stats.c_matrix, added_rank, scale=gradient_step)
    evaluate(
        "gradient_c_append",
        grad_grown,
        start,
        {"line_step": gradient_step, **stats_metrics},
        finetune=True,
    )

    start = time.perf_counter()
    delta_explicit = solve_explicit(stats, config.ridge)
    explicit_global = factorize_p_matrix(pretrained.p_matrix + delta_explicit, config.final_rank)
    evaluate(
        "tau_fu_explicit_global",
        explicit_global,
        start,
        stats_metrics,
        finetune=True,
    )

    start = time.perf_counter()
    explicit_step = optimal_nonnegative_step(
        student=pretrained,
        x=data.x_train[stats_indices],
        target_logits=data.logits_train[stats_indices],
        delta_p=delta_explicit,
    )
    explicit_append = append_rank_update(
        pretrained,
        delta_explicit,
        added_rank,
        scale=explicit_step,
    )
    evaluate(
        "tau_fu_explicit_append",
        explicit_append,
        start,
        {"line_step": explicit_step, **stats_metrics},
        finetune=True,
    )

    start = time.perf_counter()
    cg_result = solve_cg(stats, config.ridge, tolerance=1e-8)
    cg_global = factorize_p_matrix(pretrained.p_matrix + cg_result.delta_p, config.final_rank)
    evaluate(
        "tau_fu_cg_global",
        cg_global,
        start,
        {
            "cg_iterations": cg_result.iterations,
            "cg_relative_residual": cg_result.relative_residual,
            **stats_metrics,
        },
        finetune=True,
    )

    start = time.perf_counter()
    cg_step = optimal_nonnegative_step(
        student=pretrained,
        x=data.x_train[stats_indices],
        target_logits=data.logits_train[stats_indices],
        delta_p=cg_result.delta_p,
    )
    cg_append = append_rank_update(pretrained, cg_result.delta_p, added_rank, scale=cg_step)
    evaluate(
        "tau_fu_cg_append",
        cg_append,
        start,
        {
            "line_step": cg_step,
            "cg_iterations": cg_result.iterations,
            "cg_relative_residual": cg_result.relative_residual,
            **stats_metrics,
        },
        finetune=True,
    )

    return records


def _record_softmax_metrics(
    *,
    method: str,
    seed: int,
    config: SoftmaxRecoveryConfig,
    student: Student,
    p_star: np.ndarray,
    train_loss_before: float,
    train_loss_after: float,
    test_loss_before: float,
    test_loss_after: float,
    elapsed_seconds: float,
    extra_metrics: dict[str, int | float | str | bool | None] | None = None,
) -> ExperimentRecord:
    alignment_rank = min(student.rank, config.teacher_rank)
    metrics: dict[str, int | float | str | bool | None] = {
        "train_kl_before": train_loss_before,
        "train_kl_after": train_loss_after,
        "test_kl_before": test_loss_before,
        "test_kl_after": test_loss_after,
        "train_kl_ratio": train_loss_after / train_loss_before,
        "test_kl_ratio": test_loss_after / test_loss_before,
        "relative_p_error": relative_frobenius_error(student.p_matrix, p_star),
        "subspace_alignment": subspace_alignment(student.p_matrix, p_star, alignment_rank),
        "subspace_alignment_rank": alignment_rank,
        "effective_rank": effective_rank(student.p_matrix),
        "elapsed_seconds": elapsed_seconds,
    }
    if extra_metrics is not None:
        metrics.update(extra_metrics)
    return ExperimentRecord(
        experiment="softmax_recovery",
        method=method,
        seed=seed,
        config=cast("dict[str, int | float | str | bool | None]", asdict(config)),
        metrics=metrics,
    )


def _best_softmax_global_step(
    *,
    student: Student,
    delta_p: np.ndarray,
    rank: int,
    x: np.ndarray,
    target_probs: np.ndarray,
    temperature: float,
    step_grid: tuple[float, ...],
) -> tuple[Student, float, float]:
    best_step = step_grid[0]
    best_student = factorize_p_matrix(student.p_matrix + best_step * delta_p, rank)
    best_loss = student_kl_loss(best_student, x, target_probs, temperature=temperature)
    for step in step_grid[1:]:
        candidate = factorize_p_matrix(student.p_matrix + step * delta_p, rank)
        loss = student_kl_loss(candidate, x, target_probs, temperature=temperature)
        if loss < best_loss:
            best_step = step
            best_student = candidate
            best_loss = loss
    return best_student, best_step, best_loss


def _best_softmax_append_step(
    *,
    student: Student,
    delta_p: np.ndarray,
    added_rank: int,
    x: np.ndarray,
    target_probs: np.ndarray,
    temperature: float,
    step_grid: tuple[float, ...],
) -> tuple[Student, float, float]:
    best_step = step_grid[0]
    best_student = append_rank_update(student, delta_p, added_rank, scale=best_step)
    best_loss = student_kl_loss(best_student, x, target_probs, temperature=temperature)
    for step in step_grid[1:]:
        candidate = append_rank_update(student, delta_p, added_rank, scale=step)
        loss = student_kl_loss(candidate, x, target_probs, temperature=temperature)
        if loss < best_loss:
            best_step = step
            best_student = candidate
            best_loss = loss
    return best_student, best_step, best_loss


def _fisher_probabilities(
    *,
    config: SoftmaxRecoveryConfig,
    student: Student,
    x: np.ndarray,
    teacher_probs: np.ndarray,
) -> tuple[np.ndarray, str]:
    """Select which probabilities define the softmax Fisher geometry."""

    source = config.fisher_source
    if source == "teacher":
        return teacher_probs, source
    student_probs = row_softmax(student.logits(x), temperature=config.temperature)
    if source == "student":
        return student_probs, source
    if source == "blend":
        if not 0.0 <= config.fisher_blend <= 1.0:
            msg = f"fisher_blend must be in [0, 1], got {config.fisher_blend}."
            raise ValueError(msg)
        blend = (1.0 - config.fisher_blend) * student_probs + config.fisher_blend * teacher_probs
        return blend, f"blend_{config.fisher_blend:g}"
    msg = f"Unknown fisher_source {source!r}; expected 'teacher', 'student', or 'blend'."
    raise ValueError(msg)


def _hybrid_weight_scale(
    *,
    normalization: str,
    h0_trace: float,
    fisher_trace: float,
) -> float:
    """Return the multiplier applied to the user-facing Fisher interpolation value."""

    if normalization == "none":
        return 1.0
    if normalization == "trace":
        if fisher_trace <= 0.0:
            return 0.0
        return h0_trace / fisher_trace
    msg = f"Unknown hybrid_lambda_normalization {normalization!r}; expected 'none' or 'trace'."
    raise ValueError(msg)


def run_softmax_recovery(config: SoftmaxRecoveryConfig) -> list[ExperimentRecord]:
    """Run a softmax/KL distillation recovery experiment."""

    rng = np.random.default_rng(config.seed)
    data = make_synthetic_softmax_attention_data(
        seed=config.seed,
        train_size=config.train_size,
        test_size=config.test_size,
        sequence_length=config.sequence_length,
        embedding_dim=config.embedding_dim,
        teacher_rank=config.teacher_rank,
        teacher_scale=config.teacher_scale,
        temperature=config.temperature,
    )
    initial = make_student(
        embedding_dim=config.embedding_dim,
        rank=config.initial_rank,
        rng=rng,
        init_scale=config.random_init_scale,
    )
    pretrained = train_student_kl(
        initial,
        data.x_train,
        data.probs_train,
        steps=config.pretrain_steps,
        batch_size=config.batch_size,
        learning_rate=config.learning_rate,
        rng=rng,
        temperature=config.temperature,
    )
    train_before = student_kl_loss(
        pretrained,
        data.x_train,
        data.probs_train,
        temperature=config.temperature,
    )
    test_before = student_kl_loss(
        pretrained,
        data.x_test,
        data.probs_test,
        temperature=config.temperature,
    )
    added_rank = config.final_rank - config.initial_rank
    if added_rank <= 0:
        msg = "final_rank must be larger than initial_rank."
        raise ValueError(msg)
    stats_indices, val_indices, val_split_label = _split_stats_and_val_indices(
        config.train_size, config.stats_size, rng
    )
    x_val = data.x_train[val_indices]
    probs_val = data.probs_train[val_indices]
    stats_target = kl_target_from_student(
        pretrained,
        data.x_train[stats_indices],
        data.probs_train[stats_indices],
        temperature=config.temperature,
    )
    stats = compute_stats_from_logit_target(data.x_train[stats_indices], stats_target)
    fisher_probs, fisher_source = _fisher_probabilities(
        config=config,
        student=pretrained,
        x=data.x_train[stats_indices],
        teacher_probs=data.probs_train[stats_indices],
    )
    fisher_stats = compute_softmax_fisher_stats(
        x=data.x_train[stats_indices],
        target=stats_target,
        probabilities=fisher_probs,
        temperature=config.temperature,
    )
    h0_trace = h_operator_trace(stats)
    fisher_trace = softmax_fisher_operator_trace(fisher_stats)
    hybrid_weight_scale = _hybrid_weight_scale(
        normalization=config.hybrid_lambda_normalization,
        h0_trace=h0_trace,
        fisher_trace=fisher_trace,
    )
    stats_metrics: dict[str, int | float | str | bool | None] = {
        "stats_size": int(stats_indices.size),
        "val_size": int(val_indices.size),
        "selected_by": val_split_label,
        "stats_fraction": float(stats_indices.size / config.train_size),
        "fisher_source": fisher_source,
        "h0_operator_trace": h0_trace,
        "fisher_operator_trace": fisher_trace,
        "hybrid_lambda_normalization": config.hybrid_lambda_normalization,
        "hybrid_weight_scale": hybrid_weight_scale,
    }
    step_grid = SOFTMAX_STEP_GRID
    records: list[ExperimentRecord] = []

    def evaluate(
        method: str,
        grown: Student,
        start_time: float,
        extra_metrics: dict[str, int | float | str | bool | None] | None = None,
        *,
        finetune: bool = False,
    ) -> None:
        train_after = student_kl_loss(
            grown,
            data.x_train,
            data.probs_train,
            temperature=config.temperature,
        )
        test_after = student_kl_loss(
            grown,
            data.x_test,
            data.probs_test,
            temperature=config.temperature,
        )
        records.append(
            _record_softmax_metrics(
                method=method,
                seed=config.seed,
                config=config,
                student=grown,
                p_star=data.p_star,
                train_loss_before=train_before,
                train_loss_after=train_after,
                test_loss_before=test_before,
                test_loss_after=test_after,
                elapsed_seconds=time.perf_counter() - start_time,
                extra_metrics=extra_metrics,
            )
        )
        if finetune:
            finetuned = train_student_kl(
                grown,
                data.x_train,
                data.probs_train,
                steps=config.finetune_steps,
                batch_size=config.batch_size,
                learning_rate=config.finetune_learning_rate,
                rng=rng,
                temperature=config.temperature,
            )
            finetuned_train = student_kl_loss(
                finetuned,
                data.x_train,
                data.probs_train,
                temperature=config.temperature,
            )
            finetuned_test = student_kl_loss(
                finetuned,
                data.x_test,
                data.probs_test,
                temperature=config.temperature,
            )
            records.append(
                _record_softmax_metrics(
                    method=f"{method}_finetuned",
                    seed=config.seed,
                    config=config,
                    student=finetuned,
                    p_star=data.p_star,
                    train_loss_before=train_before,
                    train_loss_after=finetuned_train,
                    test_loss_before=test_before,
                    test_loss_after=finetuned_test,
                    elapsed_seconds=time.perf_counter() - start_time,
                    extra_metrics={
                        "finetune_steps": config.finetune_steps,
                        "finetune_learning_rate": config.finetune_learning_rate,
                        **(extra_metrics or {}),
                    },
                )
            )

    def evaluate_auto_rank(
        *,
        method_prefix: str,
        delta_p: np.ndarray,
        start_time: float,
        extra_metrics: dict[str, int | float | str | bool | None],
    ) -> None:
        if not config.include_auto_rank:
            return
        max_rank = min(config.final_rank, config.embedding_dim)
        min_rank = min(max(config.initial_rank + 1, 1), max_rank)
        max_added_rank = max_rank - config.initial_rank
        for threshold in (0.95, 0.99):
            selected_added_rank = energy_rank(
                delta_p,
                threshold=threshold,
                min_rank=1,
                max_rank=max_added_rank,
            )
            selected_rank = min(max(config.initial_rank + selected_added_rank, min_rank), max_rank)
            auto_student, auto_step, auto_val_loss = _best_softmax_global_step(
                student=pretrained,
                delta_p=delta_p,
                rank=selected_rank,
                x=x_val,
                target_probs=probs_val,
                temperature=config.temperature,
                step_grid=step_grid,
            )
            threshold_name = int(round(100.0 * threshold))
            evaluate(
                f"{method_prefix}_auto_energy_{threshold_name}_grid",
                auto_student,
                start_time,
                {
                    "line_step": auto_step,
                    "line_train_kl": auto_val_loss,
                    "line_val_kl": auto_val_loss,
                    "energy_threshold": threshold,
                    "selected_rank": selected_rank,
                    "selected_added_rank": selected_added_rank,
                    "max_rank": max_rank,
                    "rank_selection_matrix": "delta_p",
                    **extra_metrics,
                },
                finetune=config.include_finetune,
            )

    start = time.perf_counter()
    evaluate("fixed_initial", pretrained, start, finetune=config.include_finetune)

    start = time.perf_counter()
    random_grown, random_step, random_val_loss = _calibrated_random_append_softmax(
        student=pretrained,
        added_rank=added_rank,
        init_scale=config.random_init_scale,
        c_matrix=stats.c_matrix,
        x_val=x_val,
        target_probs_val=probs_val,
        temperature=config.temperature,
        step_grid=step_grid,
        rng=rng,
    )
    evaluate(
        "random_append",
        random_grown,
        start,
        {
            "line_step": random_step,
            "line_train_kl": random_val_loss,
            "line_val_kl": random_val_loss,
            **stats_metrics,
        },
        finetune=config.include_finetune,
    )

    start = time.perf_counter()
    grad_grown, grad_step, grad_val_loss = _best_softmax_append_step(
        student=pretrained,
        delta_p=stats.c_matrix,
        added_rank=added_rank,
        x=x_val,
        target_probs=probs_val,
        temperature=config.temperature,
        step_grid=step_grid,
    )
    evaluate(
        "gradient_c_append_grid",
        grad_grown,
        start,
        {
            "line_step": grad_step,
            "line_train_kl": grad_val_loss,
            "line_val_kl": grad_val_loss,
            **stats_metrics,
        },
        finetune=config.include_finetune,
    )

    start = time.perf_counter()
    delta_explicit = solve_explicit(stats, config.ridge)
    explicit_global, explicit_global_step, explicit_global_val_loss = _best_softmax_global_step(
        student=pretrained,
        delta_p=delta_explicit,
        rank=config.final_rank,
        x=x_val,
        target_probs=probs_val,
        temperature=config.temperature,
        step_grid=step_grid,
    )
    evaluate(
        "tau_fu_explicit_global_grid",
        explicit_global,
        start,
        {
            "line_step": explicit_global_step,
            "line_train_kl": explicit_global_val_loss,
            "line_val_kl": explicit_global_val_loss,
            **stats_metrics,
        },
        finetune=config.include_finetune,
    )
    evaluate_auto_rank(
        method_prefix="tau_fu_explicit_global",
        delta_p=delta_explicit,
        start_time=start,
        extra_metrics=stats_metrics,
    )

    start = time.perf_counter()
    explicit_append, explicit_append_step, explicit_append_val_loss = _best_softmax_append_step(
        student=pretrained,
        delta_p=delta_explicit,
        added_rank=added_rank,
        x=x_val,
        target_probs=probs_val,
        temperature=config.temperature,
        step_grid=step_grid,
    )
    evaluate(
        "tau_fu_explicit_append_grid",
        explicit_append,
        start,
        {
            "line_step": explicit_append_step,
            "line_train_kl": explicit_append_val_loss,
            "line_val_kl": explicit_append_val_loss,
            **stats_metrics,
        },
        finetune=config.include_finetune,
    )

    start = time.perf_counter()
    cg_result = solve_cg(stats, config.ridge, tolerance=1e-8)
    cg_global, cg_global_step, cg_global_val_loss = _best_softmax_global_step(
        student=pretrained,
        delta_p=cg_result.delta_p,
        rank=config.final_rank,
        x=x_val,
        target_probs=probs_val,
        temperature=config.temperature,
        step_grid=step_grid,
    )
    evaluate(
        "tau_fu_cg_global_grid",
        cg_global,
        start,
        {
            "line_step": cg_global_step,
            "line_train_kl": cg_global_val_loss,
            "line_val_kl": cg_global_val_loss,
            "cg_iterations": cg_result.iterations,
            "cg_relative_residual": cg_result.relative_residual,
            **stats_metrics,
        },
        finetune=config.include_finetune,
    )

    start = time.perf_counter()
    fisher_result = solve_softmax_fisher_cg(fisher_stats, config.ridge, tolerance=1e-8)
    fisher_global, fisher_global_step, fisher_global_val_loss = _best_softmax_global_step(
        student=pretrained,
        delta_p=fisher_result.delta_p,
        rank=config.final_rank,
        x=x_val,
        target_probs=probs_val,
        temperature=config.temperature,
        step_grid=step_grid,
    )
    evaluate(
        "tau_fu_target_fisher_global_grid",
        fisher_global,
        start,
        {
            "line_step": fisher_global_step,
            "line_train_kl": fisher_global_val_loss,
            "line_val_kl": fisher_global_val_loss,
            "cg_iterations": fisher_result.iterations,
            "cg_relative_residual": fisher_result.relative_residual,
            "geometry": f"{fisher_source}_softmax_fisher",
            **stats_metrics,
        },
        finetune=config.include_finetune,
    )

    fixed_hybrid_lambda = 1.0 if config.hybrid_lambda_normalization == "trace" else 3.0
    fixed_hybrid_student: Student | None = None
    fixed_hybrid_metrics: dict[str, int | float | str | bool | None] | None = None
    best_hybrid_student: Student | None = None
    best_hybrid_delta_p: np.ndarray | None = None
    best_hybrid_metrics: dict[str, int | float | str | bool | None] | None = None
    best_hybrid_val_loss = float("inf")
    best_hybrid_append_student: Student | None = None
    best_hybrid_append_metrics: dict[str, int | float | str | bool | None] | None = None
    best_hybrid_append_val_loss = float("inf")
    best_hybrid_start = time.perf_counter()
    for fisher_weight in HYBRID_FISHER_LAMBDAS:
        effective_fisher_weight = fisher_weight * hybrid_weight_scale
        start = time.perf_counter()
        hybrid_result = solve_hybrid_fisher_cg(
            stats=stats,
            fisher_stats=fisher_stats,
            fisher_weight=effective_fisher_weight,
            ridge=config.ridge,
            tolerance=1e-8,
        )
        hybrid_global, hybrid_step, hybrid_val_loss = _best_softmax_global_step(
            student=pretrained,
            delta_p=hybrid_result.delta_p,
            rank=config.final_rank,
            x=x_val,
            target_probs=probs_val,
            temperature=config.temperature,
            step_grid=step_grid,
        )
        hybrid_metrics: dict[str, int | float | str | bool | None] = {
            "line_step": hybrid_step,
            "line_train_kl": hybrid_val_loss,
            "line_val_kl": hybrid_val_loss,
            "cg_iterations": hybrid_result.iterations,
            "cg_relative_residual": hybrid_result.relative_residual,
            "geometry": f"h0_plus_{fisher_source}_softmax_fisher",
            "fisher_lambda": fisher_weight,
            "effective_fisher_weight": effective_fisher_weight,
            **stats_metrics,
        }
        evaluate(
            "tau_fu_hybrid_fisher_global_grid",
            hybrid_global,
            start,
            hybrid_metrics,
        )
        if fisher_weight == fixed_hybrid_lambda:
            fixed_hybrid_student = hybrid_global
            fixed_hybrid_metrics = {
                "selected_by": f"fixed_lambda_{fixed_hybrid_lambda:g}",
                **hybrid_metrics,
            }
        if hybrid_val_loss < best_hybrid_val_loss:
            best_hybrid_val_loss = hybrid_val_loss
            best_hybrid_student = hybrid_global
            best_hybrid_delta_p = hybrid_result.delta_p
            best_hybrid_metrics = hybrid_metrics

        if config.include_hybrid_append:
            hybrid_append, hybrid_append_step, hybrid_append_val_loss = _best_softmax_append_step(
                student=pretrained,
                delta_p=hybrid_result.delta_p,
                added_rank=added_rank,
                x=x_val,
                target_probs=probs_val,
                temperature=config.temperature,
                step_grid=step_grid,
            )
            evaluate(
                "tau_fu_hybrid_fisher_append_grid",
                hybrid_append,
                start,
                {
                    "append_line_step": hybrid_append_step,
                    "append_line_train_kl": hybrid_append_val_loss,
                    "append_line_val_kl": hybrid_append_val_loss,
                    **hybrid_metrics,
                },
            )
            if hybrid_append_val_loss < best_hybrid_append_val_loss:
                best_hybrid_append_val_loss = hybrid_append_val_loss
                best_hybrid_append_student = hybrid_append
                best_hybrid_append_metrics = {
                    "append_line_step": hybrid_append_step,
                    "append_line_train_kl": hybrid_append_val_loss,
                    "append_line_val_kl": hybrid_append_val_loss,
                    **hybrid_metrics,
                }

    if best_hybrid_student is None or best_hybrid_delta_p is None or best_hybrid_metrics is None:
        msg = "Hybrid Fisher sweep did not produce any candidate."
        raise RuntimeError(msg)
    if fixed_hybrid_student is not None and fixed_hybrid_metrics is not None:
        evaluate(
            "tau_fu_hybrid_fisher_fixed_lambda_global_grid",
            fixed_hybrid_student,
            best_hybrid_start,
            fixed_hybrid_metrics,
            finetune=config.include_finetune,
        )
    evaluate(
        "tau_fu_hybrid_fisher_best_global_grid",
        best_hybrid_student,
        best_hybrid_start,
        best_hybrid_metrics,
        finetune=config.include_finetune,
    )
    evaluate_auto_rank(
        method_prefix="tau_fu_hybrid_fisher_global",
        delta_p=best_hybrid_delta_p,
        start_time=best_hybrid_start,
        extra_metrics=best_hybrid_metrics,
    )
    if config.include_hybrid_append:
        if best_hybrid_append_student is None or best_hybrid_append_metrics is None:
            msg = "Hybrid Fisher append sweep did not produce any candidate."
            raise RuntimeError(msg)
        evaluate(
            "tau_fu_hybrid_fisher_best_append_grid",
            best_hybrid_append_student,
            best_hybrid_start,
            best_hybrid_append_metrics,
            finetune=config.include_finetune,
        )

    return records


def _record_retrieval_metrics(
    *,
    method: str,
    seed: int,
    config: RetrievalConfig,
    student: Student,
    train_loss_before: float,
    train_loss_after: float,
    test_loss_before: float,
    test_loss_after: float,
    train_accuracy_before: float,
    train_accuracy_after: float,
    test_accuracy_before: float,
    test_accuracy_after: float,
    elapsed_seconds: float,
    extra_metrics: dict[str, int | float | str | bool | None] | None = None,
) -> ExperimentRecord:
    metrics: dict[str, int | float | str | bool | None] = {
        "train_kl_before": train_loss_before,
        "train_kl_after": train_loss_after,
        "test_kl_before": test_loss_before,
        "test_kl_after": test_loss_after,
        "train_kl_ratio": train_loss_after / train_loss_before,
        "test_kl_ratio": test_loss_after / test_loss_before,
        "train_query_top1_before": train_accuracy_before,
        "train_query_top1_after": train_accuracy_after,
        "test_query_top1_before": test_accuracy_before,
        "test_query_top1_after": test_accuracy_after,
        "test_query_top1_gain": test_accuracy_after - test_accuracy_before,
        "effective_rank": effective_rank(student.p_matrix),
        "elapsed_seconds": elapsed_seconds,
    }
    if extra_metrics is not None:
        metrics.update(extra_metrics)
    return ExperimentRecord(
        experiment="retrieval_attention",
        method=method,
        seed=seed,
        config=cast("dict[str, int | float | str | bool | None]", asdict(config)),
        metrics=metrics,
    )


def _retrieval_query_top1_accuracy(
    *,
    student: Student,
    x: np.ndarray,
    assignments: IntArray,
    temperature: float,
) -> float:
    """Top-1 matching-key accuracy over query rows in the retrieval toy task."""

    query_count = assignments.shape[1]
    probs = row_softmax(student.logits(x), temperature=temperature)
    key_probs = probs[:, :query_count, query_count:]
    predicted_keys = np.argmax(key_probs, axis=-1)
    return float(np.mean(predicted_keys == assignments))


def run_retrieval_attention(config: RetrievalConfig) -> list[ExperimentRecord]:
    """Run direct query/key retrieval attention-label growth experiments."""

    rng = np.random.default_rng(config.seed)
    data = make_synthetic_retrieval_attention_data(
        seed=config.seed,
        train_size=config.train_size,
        test_size=config.test_size,
        sequence_length=config.sequence_length,
        embedding_dim=config.embedding_dim,
        noise_scale=config.noise_scale,
        target_smoothing=config.target_smoothing,
    )
    initial = make_student(
        embedding_dim=config.embedding_dim,
        rank=config.initial_rank,
        rng=rng,
        init_scale=config.random_init_scale,
    )
    pretrained = train_student_kl(
        initial,
        data.x_train,
        data.probs_train,
        steps=config.pretrain_steps,
        batch_size=config.batch_size,
        learning_rate=config.learning_rate,
        rng=rng,
        temperature=config.temperature,
    )
    train_before = student_kl_loss(
        pretrained,
        data.x_train,
        data.probs_train,
        temperature=config.temperature,
    )
    test_before = student_kl_loss(
        pretrained,
        data.x_test,
        data.probs_test,
        temperature=config.temperature,
    )
    train_accuracy_before = _retrieval_query_top1_accuracy(
        student=pretrained,
        x=data.x_train,
        assignments=data.assignments_train,
        temperature=config.temperature,
    )
    test_accuracy_before = _retrieval_query_top1_accuracy(
        student=pretrained,
        x=data.x_test,
        assignments=data.assignments_test,
        temperature=config.temperature,
    )
    added_rank = config.final_rank - config.initial_rank
    if added_rank <= 0:
        msg = "final_rank must be larger than initial_rank."
        raise ValueError(msg)
    stats_indices, val_indices, val_split_label = _split_stats_and_val_indices(
        config.train_size, config.stats_size, rng
    )
    x_val = data.x_train[val_indices]
    probs_val = data.probs_train[val_indices]

    stats_target = kl_target_from_student(
        pretrained,
        data.x_train[stats_indices],
        data.probs_train[stats_indices],
        temperature=config.temperature,
    )
    stats = compute_stats_from_logit_target(data.x_train[stats_indices], stats_target)
    fisher_stats = compute_softmax_fisher_stats(
        x=data.x_train[stats_indices],
        target=stats_target,
        probabilities=data.probs_train[stats_indices],
        temperature=config.temperature,
    )
    h0_trace = h_operator_trace(stats)
    fisher_trace = softmax_fisher_operator_trace(fisher_stats)
    hybrid_weight_scale = _hybrid_weight_scale(
        normalization="trace",
        h0_trace=h0_trace,
        fisher_trace=fisher_trace,
    )
    stats_metrics: dict[str, int | float | str | bool | None] = {
        "stats_size": int(stats_indices.size),
        "val_size": int(val_indices.size),
        "selected_by": val_split_label,
        "stats_fraction": float(stats_indices.size / config.train_size),
        "fisher_source": "target_attention",
        "h0_operator_trace": h0_trace,
        "fisher_operator_trace": fisher_trace,
        "hybrid_lambda_normalization": "trace",
        "hybrid_weight_scale": hybrid_weight_scale,
    }
    step_grid = SOFTMAX_STEP_GRID
    records: list[ExperimentRecord] = []

    def evaluate(
        method: str,
        grown: Student,
        start_time: float,
        extra_metrics: dict[str, int | float | str | bool | None] | None = None,
        *,
        finetune: bool = False,
    ) -> None:
        train_after = student_kl_loss(
            grown,
            data.x_train,
            data.probs_train,
            temperature=config.temperature,
        )
        test_after = student_kl_loss(
            grown,
            data.x_test,
            data.probs_test,
            temperature=config.temperature,
        )
        train_accuracy_after = _retrieval_query_top1_accuracy(
            student=grown,
            x=data.x_train,
            assignments=data.assignments_train,
            temperature=config.temperature,
        )
        test_accuracy_after = _retrieval_query_top1_accuracy(
            student=grown,
            x=data.x_test,
            assignments=data.assignments_test,
            temperature=config.temperature,
        )
        records.append(
            _record_retrieval_metrics(
                method=method,
                seed=config.seed,
                config=config,
                student=grown,
                train_loss_before=train_before,
                train_loss_after=train_after,
                test_loss_before=test_before,
                test_loss_after=test_after,
                train_accuracy_before=train_accuracy_before,
                train_accuracy_after=train_accuracy_after,
                test_accuracy_before=test_accuracy_before,
                test_accuracy_after=test_accuracy_after,
                elapsed_seconds=time.perf_counter() - start_time,
                extra_metrics=extra_metrics,
            )
        )
        if finetune:
            finetuned = train_student_kl(
                grown,
                data.x_train,
                data.probs_train,
                steps=config.finetune_steps,
                batch_size=config.batch_size,
                learning_rate=config.finetune_learning_rate,
                rng=rng,
                temperature=config.temperature,
            )
            records.append(
                _record_retrieval_metrics(
                    method=f"{method}_finetuned",
                    seed=config.seed,
                    config=config,
                    student=finetuned,
                    train_loss_before=train_before,
                    train_loss_after=student_kl_loss(
                        finetuned,
                        data.x_train,
                        data.probs_train,
                        temperature=config.temperature,
                    ),
                    test_loss_before=test_before,
                    test_loss_after=student_kl_loss(
                        finetuned,
                        data.x_test,
                        data.probs_test,
                        temperature=config.temperature,
                    ),
                    train_accuracy_before=train_accuracy_before,
                    train_accuracy_after=_retrieval_query_top1_accuracy(
                        student=finetuned,
                        x=data.x_train,
                        assignments=data.assignments_train,
                        temperature=config.temperature,
                    ),
                    test_accuracy_before=test_accuracy_before,
                    test_accuracy_after=_retrieval_query_top1_accuracy(
                        student=finetuned,
                        x=data.x_test,
                        assignments=data.assignments_test,
                        temperature=config.temperature,
                    ),
                    elapsed_seconds=time.perf_counter() - start_time,
                    extra_metrics={
                        "finetune_steps": config.finetune_steps,
                        "finetune_learning_rate": config.finetune_learning_rate,
                        **(extra_metrics or {}),
                    },
                )
            )

    start = time.perf_counter()
    evaluate("fixed_initial", pretrained, start, finetune=True)

    start = time.perf_counter()
    random_grown, random_step, random_val_loss = _calibrated_random_append_softmax(
        student=pretrained,
        added_rank=added_rank,
        init_scale=config.random_init_scale,
        c_matrix=stats.c_matrix,
        x_val=x_val,
        target_probs_val=probs_val,
        temperature=config.temperature,
        step_grid=step_grid,
        rng=rng,
    )
    evaluate(
        "random_append",
        random_grown,
        start,
        {
            "line_step": random_step,
            "line_train_kl": random_val_loss,
            "line_val_kl": random_val_loss,
            **stats_metrics,
        },
        finetune=True,
    )

    start = time.perf_counter()
    grad_grown, grad_step, grad_val_loss = _best_softmax_append_step(
        student=pretrained,
        delta_p=stats.c_matrix,
        added_rank=added_rank,
        x=x_val,
        target_probs=probs_val,
        temperature=config.temperature,
        step_grid=step_grid,
    )
    evaluate(
        "gradient_c_append_grid",
        grad_grown,
        start,
        {
            "line_step": grad_step,
            "line_train_kl": grad_val_loss,
            "line_val_kl": grad_val_loss,
            **stats_metrics,
        },
        finetune=True,
    )

    start = time.perf_counter()
    tau_result = solve_cg(stats, config.ridge, tolerance=1e-8)
    tau_global, tau_step, tau_val_loss = _best_softmax_global_step(
        student=pretrained,
        delta_p=tau_result.delta_p,
        rank=config.final_rank,
        x=x_val,
        target_probs=probs_val,
        temperature=config.temperature,
        step_grid=step_grid,
    )
    evaluate(
        "tau_fu_cg_global_grid",
        tau_global,
        start,
        {
            "line_step": tau_step,
            "line_train_kl": tau_val_loss,
            "line_val_kl": tau_val_loss,
            "cg_iterations": tau_result.iterations,
            "cg_relative_residual": tau_result.relative_residual,
            **stats_metrics,
        },
        finetune=True,
    )

    start = time.perf_counter()
    fisher_result = solve_softmax_fisher_cg(fisher_stats, config.ridge, tolerance=1e-8)
    fisher_global, fisher_step, fisher_val_loss = _best_softmax_global_step(
        student=pretrained,
        delta_p=fisher_result.delta_p,
        rank=config.final_rank,
        x=x_val,
        target_probs=probs_val,
        temperature=config.temperature,
        step_grid=step_grid,
    )
    evaluate(
        "tau_fu_target_fisher_global_grid",
        fisher_global,
        start,
        {
            "line_step": fisher_step,
            "line_train_kl": fisher_val_loss,
            "line_val_kl": fisher_val_loss,
            "cg_iterations": fisher_result.iterations,
            "cg_relative_residual": fisher_result.relative_residual,
            "geometry": "target_attention_softmax_fisher",
            **stats_metrics,
        },
        finetune=True,
    )

    fixed_hybrid_lambda = 1.0
    fixed_hybrid_student: Student | None = None
    fixed_hybrid_metrics: dict[str, int | float | str | bool | None] | None = None
    best_hybrid_student: Student | None = None
    best_hybrid_metrics: dict[str, int | float | str | bool | None] | None = None
    best_hybrid_val_loss = float("inf")
    best_hybrid_start = time.perf_counter()
    for fisher_weight in HYBRID_FISHER_LAMBDAS:
        effective_fisher_weight = fisher_weight * hybrid_weight_scale
        start = time.perf_counter()
        hybrid_result = solve_hybrid_fisher_cg(
            stats=stats,
            fisher_stats=fisher_stats,
            fisher_weight=effective_fisher_weight,
            ridge=config.ridge,
            tolerance=1e-8,
        )
        hybrid_global, hybrid_step, hybrid_val_loss = _best_softmax_global_step(
            student=pretrained,
            delta_p=hybrid_result.delta_p,
            rank=config.final_rank,
            x=x_val,
            target_probs=probs_val,
            temperature=config.temperature,
            step_grid=step_grid,
        )
        hybrid_metrics: dict[str, int | float | str | bool | None] = {
            "line_step": hybrid_step,
            "line_train_kl": hybrid_val_loss,
            "line_val_kl": hybrid_val_loss,
            "cg_iterations": hybrid_result.iterations,
            "cg_relative_residual": hybrid_result.relative_residual,
            "geometry": "h0_plus_target_attention_softmax_fisher",
            "fisher_lambda": fisher_weight,
            "effective_fisher_weight": effective_fisher_weight,
            **stats_metrics,
        }
        evaluate(
            "tau_fu_hybrid_fisher_global_grid",
            hybrid_global,
            start,
            hybrid_metrics,
        )
        if fisher_weight == fixed_hybrid_lambda:
            fixed_hybrid_student = hybrid_global
            fixed_hybrid_metrics = {
                "selected_by": f"fixed_lambda_{fixed_hybrid_lambda:g}",
                **hybrid_metrics,
            }
        if hybrid_val_loss < best_hybrid_val_loss:
            best_hybrid_val_loss = hybrid_val_loss
            best_hybrid_student = hybrid_global
            best_hybrid_metrics = hybrid_metrics

    if best_hybrid_student is None or best_hybrid_metrics is None:
        msg = "Hybrid Fisher sweep did not produce any candidate."
        raise RuntimeError(msg)
    if fixed_hybrid_student is not None and fixed_hybrid_metrics is not None:
        evaluate(
            "tau_fu_hybrid_fisher_fixed_lambda_global_grid",
            fixed_hybrid_student,
            best_hybrid_start,
            fixed_hybrid_metrics,
            finetune=True,
        )
    evaluate(
        "tau_fu_hybrid_fisher_best_global_grid",
        best_hybrid_student,
        best_hybrid_start,
        best_hybrid_metrics,
        finetune=True,
    )

    return records


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--train-size", type=int, default=4096)
    parser.add_argument("--test-size", type=int, default=2048)
    parser.add_argument("--embedding-dim", type=int, default=24)
    parser.add_argument("--sequence-length", type=int, default=8)
    parser.add_argument("--teacher-rank", type=int, default=8)
    parser.add_argument("--initial-rank", type=int, default=1)
    parser.add_argument("--final-rank", type=int, default=8)
    parser.add_argument("--ridge", type=float, default=1e-8)
    parser.add_argument("--stats-size", type=int, default=None)
    parser.add_argument("--pretrain-steps", type=int, default=300)
    parser.add_argument("--finetune-steps", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=3e-2)
    parser.add_argument("--finetune-learning-rate", type=float, default=3e-3)
    parser.add_argument("--output-dir", type=str, default="results")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    all_records: list[ExperimentRecord] = []
    output_dir = Path(args.output_dir)
    jsonl_path = output_dir / "experiments.jsonl"
    jsonl_path.unlink(missing_ok=True)
    for seed in args.seeds:
        config = RecoveryConfig(
            seed=seed,
            train_size=args.train_size,
            test_size=args.test_size,
            sequence_length=args.sequence_length,
            embedding_dim=args.embedding_dim,
            teacher_rank=args.teacher_rank,
            initial_rank=args.initial_rank,
            final_rank=args.final_rank,
            ridge=args.ridge,
            stats_size=args.stats_size,
            pretrain_steps=args.pretrain_steps,
            finetune_steps=args.finetune_steps,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            finetune_learning_rate=args.finetune_learning_rate,
            output_dir=args.output_dir,
        )
        records = run_low_rank_recovery(config)
        for record in records:
            append_jsonl(jsonl_path, record)
            append_jsonl(Path("results") / "experiments.jsonl", record)
        all_records.extend(records)
    write_csv(output_dir / "experiments_latest.csv", all_records)


if __name__ == "__main__":
    main()
