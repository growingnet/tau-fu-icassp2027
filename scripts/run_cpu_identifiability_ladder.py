"""Stage 1 CPU identifiability ladder at the paper squared-logit protocol.

Invokes existing NumPy APIs only. Does not call ``run_low_rank_recovery``
(that would run Gradient-C, append, and finetune). Does not write
``results/experiments.jsonl``. Local-only; no GPU stack.
"""

from __future__ import annotations

import argparse
import math
import sys
import threading
import time
from pathlib import Path
from typing import TextIO

import numpy as np

from tau_fu.data import make_synthetic_attention_data
from tau_fu.experiments import RecoveryConfig
from tau_fu.losses import student_loss
from tau_fu.metrics import relative_frobenius_error, subspace_alignment
from tau_fu.model import Student, factorize_p_matrix, make_student
from tau_fu.results import ExperimentRecord, append_jsonl, write_csv
from tau_fu.solvers import compute_stats, h_operator, solve_cg, solve_explicit
from tau_fu.training import train_student
from tau_fu.types import FloatArray

PAPER_RIDGE = 1e-8
CG_TOLERANCE = 1e-8
RESIDUAL_OK = 1e-6
RHO_RECOVERED = 1e-3
RELATIVE_P_RECOVERED = 1e-3
RELATIVE_P_VS_BASELINE = 0.1
INCREMENT_RELATIVE_RECOVERED = 0.5
HEARTBEAT_SECONDS = 60.0
ETA_WARN_SECONDS = 8.0 * 60.0
WIDTH_BUDGET_SECONDS = 10.0 * 60.0
STAGE1_WIDTHS = (64, 96, 128)


class _Heartbeat:
    """Print elapsed time and an 8-minute live ETA without interrupting solves."""

    def __init__(self, stream: TextIO) -> None:
        self._stream = stream
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self.embedding_dim = 0
        self.seed = 0
        self.phase = "idle"
        self.width_started = time.perf_counter()
        self.phase_started = self.width_started
        self.prior_width_seconds: dict[int, float] = {}
        self._warned_8min = False
        self._thread = threading.Thread(target=self._loop, name="ladder-heartbeat", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)

    def begin_width(self, embedding_dim: int, seed: int) -> None:
        with self._lock:
            self.embedding_dim = embedding_dim
            self.seed = seed
            self.phase = "start"
            self.width_started = time.perf_counter()
            self.phase_started = self.width_started
            self._warned_8min = False

    def set_phase(self, phase: str) -> None:
        with self._lock:
            self.phase = phase
            self.phase_started = time.perf_counter()
        self._log(f"phase={phase}")

    def finish_width(self, embedding_dim: int, elapsed: float) -> None:
        with self._lock:
            self.prior_width_seconds[embedding_dim] = elapsed
            self.phase = "idle"

    def _snapshot(self) -> tuple[int, int, str, float, float, bool, dict[int, float]]:
        with self._lock:
            now = time.perf_counter()
            return (
                self.embedding_dim,
                self.seed,
                self.phase,
                now - self.width_started,
                now - self.phase_started,
                self._warned_8min,
                dict(self.prior_width_seconds),
            )

    def _mark_warned(self) -> None:
        with self._lock:
            self._warned_8min = True

    def _loop(self) -> None:
        while not self._stop.wait(HEARTBEAT_SECONDS):
            embedding_dim, seed, phase, width_elapsed, phase_elapsed, warned, prior = (
                self._snapshot()
            )
            if phase in {"idle", "start"}:
                continue
            self._emit(
                f"[heartbeat] e={embedding_dim} seed={seed} phase={phase} "
                f"width_elapsed={width_elapsed:.1f}s phase_elapsed={phase_elapsed:.1f}s"
            )
            if width_elapsed >= ETA_WARN_SECONDS and not warned:
                self._mark_warned()
                eta = _live_eta(embedding_dim, phase, width_elapsed, phase_elapsed, prior)
                self._emit(
                    f"[ETA] e={embedding_dim} seed={seed} still running at "
                    f"{width_elapsed / 60.0:.1f} min (phase={phase}). {eta} "
                    f"10-min budget remaining: "
                    f"{max(0.0, WIDTH_BUDGET_SECONDS - width_elapsed):.0f}s."
                )

    def _log(self, message: str) -> None:
        embedding_dim, seed, _, width_elapsed, _, _, _ = self._snapshot()
        self._emit(f"[e={embedding_dim} seed={seed} t={width_elapsed:.1f}s] {message}")

    def _emit(self, message: str) -> None:
        print(message, file=self._stream, flush=True)


def _live_eta(
    embedding_dim: int,
    phase: str,
    width_elapsed: float,
    phase_elapsed: float,
    prior_width_seconds: dict[int, float],
) -> str:
    if phase == "pretrain":
        remaining = max(0.0, (WIDTH_BUDGET_SECONDS - width_elapsed))
        return (
            f"Pretrain (300 Adam steps) is still running after {phase_elapsed:.0f}s; "
            f"do not skip recovery metrics. Crude leftover wall budget {remaining:.0f}s."
        )
    if phase == "explicit" and 64 in prior_width_seconds:
        scale = (embedding_dim / 64.0) ** 4
        guess = prior_width_seconds[64] * scale
        return (
            f"Explicit Gram assembly scales ~e^4 vs e=64 wall "
            f"({prior_width_seconds[64]:.0f}s); crude width ETA {guess:.0f}s "
            f"(already {width_elapsed:.0f}s)."
        )
    if phase == "cg" and prior_width_seconds:
        ref_e, ref_t = max(prior_width_seconds.items())
        scale = (embedding_dim / ref_e) ** 2
        guess = ref_t * scale
        return (
            f"CG matvec scales ~n e^2 vs e={ref_e} wall ({ref_t:.0f}s); "
            f"iteration count unknown. Crude width ETA {guess:.0f}s "
            f"(already {width_elapsed:.0f}s)."
        )
    return f"No intra-solve progress from {phase}; elapsed {width_elapsed:.0f}s."


def _finite(value: float) -> bool:
    return math.isfinite(value)


def increment_errors(
    delta_p: FloatArray, p_star: FloatArray, p_student: FloatArray
) -> tuple[float, float]:
    target_increment = p_star - p_student
    denom = float(np.linalg.norm(target_increment, ord="fro"))
    if denom == 0.0:
        msg = "Teacher-student increment has zero Frobenius norm."
        raise ValueError(msg)
    increment_error = float(np.linalg.norm(delta_p - target_increment, ord="fro"))
    return increment_error, increment_error / denom


def verified_relative_residual(
    delta_p: FloatArray,
    stats_c: FloatArray,
    stats_s: FloatArray,
    ridge: float,
) -> float:
    rhs_norm = float(np.linalg.norm(stats_c, ord="fro"))
    residual = stats_c - h_operator(delta_p, stats_s, ridge)
    residual_norm = float(np.linalg.norm(residual, ord="fro"))
    if rhs_norm == 0.0:
        return residual_norm
    return residual_norm / rhs_norm


def recovery_verdict(
    *,
    run_status: str,
    residual_ok: bool,
    rho: float,
    relative_p_error: float,
    relative_p_error_baseline: float,
    increment_relative_error: float | None,
) -> str | None:
    if run_status in {"iteration_limit", "time_limit", "oom"}:
        return "solver_cap"
    if run_status != "success" or not residual_ok:
        return None
    increment_ok = (
        increment_relative_error is None or increment_relative_error < INCREMENT_RELATIVE_RECOVERED
    )
    if (
        rho <= RHO_RECOVERED
        and relative_p_error <= RELATIVE_P_RECOVERED
        and relative_p_error < RELATIVE_P_VS_BASELINE * relative_p_error_baseline
        and increment_ok
    ):
        return "recovered"
    return "residual_only"


def _evaluate_student(
    *,
    config: RecoveryConfig,
    method: str,
    student: Student,
    p_star: FloatArray,
    x_train: FloatArray,
    logits_train: FloatArray,
    x_test: FloatArray,
    logits_test: FloatArray,
    train_before: float,
    test_before: float,
    elapsed_seconds: float,
    extra: dict[str, int | float | str | bool | None],
    relative_p_error_baseline: float | None,
) -> ExperimentRecord:
    train_after = student_loss(student, x_train, logits_train)
    test_after = student_loss(student, x_test, logits_test)
    rho = test_after / test_before
    relative_p = relative_frobenius_error(student.p_matrix, p_star)
    run_status = str(extra.get("run_status", "success"))
    residual = extra.get("verified_relative_residual")
    residual_ok = residual is None or (isinstance(residual, float) and residual <= RESIDUAL_OK)
    increment_rel = extra.get("increment_relative_error")
    increment_rel_f = increment_rel if isinstance(increment_rel, float) else None
    if method == "fixed_initial":
        verdict: str | None = None
    elif method == "oracle_rank_svd":
        verdict = (
            "recovered"
            if rho <= RHO_RECOVERED and relative_p <= RELATIVE_P_RECOVERED
            else "residual_only"
        )
    else:
        baseline = (
            relative_p_error_baseline if relative_p_error_baseline is not None else relative_p
        )
        verdict = recovery_verdict(
            run_status=run_status,
            residual_ok=bool(residual_ok),
            rho=rho,
            relative_p_error=relative_p,
            relative_p_error_baseline=baseline,
            increment_relative_error=increment_rel_f,
        )
    metrics: dict[str, int | float | str | bool | None] = {
        "run_status": run_status,
        "failed_phase": extra.get("failed_phase"),
        "error": extra.get("error"),
        "train_loss_before": train_before,
        "train_loss_after": train_after,
        "test_loss_before": test_before,
        "test_loss_after": test_after,
        "test_loss_ratio": rho,
        "relative_p_error": relative_p,
        "subspace_alignment": subspace_alignment(
            student.p_matrix, p_star, min(student.rank, config.teacher_rank)
        ),
        "increment_error": extra.get("increment_error"),
        "increment_relative_error": increment_rel_f
        if increment_rel_f is not None
        else extra.get("increment_relative_error"),
        "cg_iterations": extra.get("cg_iterations"),
        "cg_relative_residual": extra.get("cg_relative_residual"),
        "verified_relative_residual": residual
        if isinstance(residual, float)
        else extra.get("verified_relative_residual"),
        "actual_ridge": config.ridge,
        "solve_seconds": extra.get("solve_seconds"),
        "pretrain_seconds": extra.get("pretrain_seconds"),
        "realization_seconds": extra.get("realization_seconds"),
        "growth_seconds": elapsed_seconds,
        "dense_gram_bytes_theoretical": extra.get("dense_gram_bytes_theoretical"),
        "recovery_verdict": verdict,
    }
    for key in (
        "failed_phase",
        "error",
        "increment_error",
        "increment_relative_error",
        "cg_iterations",
        "cg_relative_residual",
        "verified_relative_residual",
        "solve_seconds",
        "pretrain_seconds",
        "realization_seconds",
        "run_status",
        "dense_gram_bytes_theoretical",
    ):
        extra.pop(key, None)
    metrics.update(extra)
    if not all(
        (not isinstance(value, float) or _finite(value))
        for value in metrics.values()
        if value is not None
    ):
        metrics["run_status"] = "numerical_error"
        if metrics["recovery_verdict"] not in {"solver_cap"}:
            metrics["recovery_verdict"] = None
    return ExperimentRecord(
        experiment="cpu_identifiability_ladder",
        method=method,
        seed=config.seed,
        config={
            "stage": 1,
            "case": "cpu_identifiability_ladder",
            "embedding_dim": config.embedding_dim,
            "dtype": "float64",
            "tolerance": CG_TOLERANCE,
            "ridge": config.ridge,
            "ridge_mode": "paper",
            "seed": config.seed,
            "train_size": config.train_size,
            "test_size": config.test_size,
            "sequence_length": config.sequence_length,
            "teacher_rank": config.teacher_rank,
            "initial_rank": config.initial_rank,
            "final_rank": config.final_rank,
            "pretrain_steps": config.pretrain_steps,
            "device": "cpu",
            "include_dense": config.embedding_dim <= 128,
            "protocol": "paper_squared_logit",
        },
        metrics=metrics,
    )


def _score_delta(
    *,
    config: RecoveryConfig,
    method: str,
    pretrained: Student,
    p_star: FloatArray,
    delta_p: FloatArray,
    stats_c: FloatArray,
    stats_s: FloatArray,
    x_train: FloatArray,
    logits_train: FloatArray,
    x_test: FloatArray,
    logits_test: FloatArray,
    train_before: float,
    test_before: float,
    relative_p_error_baseline: float,
    pretrain_seconds: float,
    solve_seconds: float,
    run_status: str,
    extra: dict[str, int | float | str | bool | None],
) -> ExperimentRecord:
    realize_started = time.perf_counter()
    grown = factorize_p_matrix(pretrained.p_matrix + delta_p, config.final_rank)
    realization_seconds = time.perf_counter() - realize_started
    increment_error, increment_rel = increment_errors(delta_p, p_star, pretrained.p_matrix)
    residual = verified_relative_residual(delta_p, stats_c, stats_s, config.ridge)
    extra = {
        **extra,
        "run_status": run_status,
        "increment_error": increment_error,
        "increment_relative_error": increment_rel,
        "verified_relative_residual": residual,
        "pretrain_seconds": pretrain_seconds,
        "solve_seconds": solve_seconds,
        "realization_seconds": realization_seconds,
        "dense_gram_bytes_theoretical": int(config.embedding_dim) ** 4 * 8,
    }
    return _evaluate_student(
        config=config,
        method=method,
        student=grown,
        p_star=p_star,
        x_train=x_train,
        logits_train=logits_train,
        x_test=x_test,
        logits_test=logits_test,
        train_before=train_before,
        test_before=test_before,
        elapsed_seconds=solve_seconds + realization_seconds,
        extra=extra,
        relative_p_error_baseline=relative_p_error_baseline,
    )


def run_one_width(
    *,
    config: RecoveryConfig,
    heartbeat: _Heartbeat,
    include_explicit: bool,
) -> list[ExperimentRecord]:
    heartbeat.set_phase("data")
    rng = np.random.default_rng(config.seed)
    data = make_synthetic_attention_data(
        seed=config.seed,
        train_size=config.train_size,
        test_size=config.test_size,
        sequence_length=config.sequence_length,
        embedding_dim=config.embedding_dim,
        teacher_rank=config.teacher_rank,
    )
    if data.x_train.dtype != np.float64:
        msg = f"Expected CPU float64 tokens, got {data.x_train.dtype}."
        raise TypeError(msg)

    heartbeat.set_phase("pretrain")
    pretrain_started = time.perf_counter()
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
    pretrain_seconds = time.perf_counter() - pretrain_started
    train_before = student_loss(pretrained, data.x_train, data.logits_train)
    test_before = student_loss(pretrained, data.x_test, data.logits_test)

    records: list[ExperimentRecord] = []
    baseline_started = time.perf_counter()
    increment_error, increment_rel = increment_errors(
        np.zeros_like(pretrained.p_matrix),
        data.p_star,
        pretrained.p_matrix,
    )
    fixed = _evaluate_student(
        config=config,
        method="fixed_initial",
        student=pretrained,
        p_star=data.p_star,
        x_train=data.x_train,
        logits_train=data.logits_train,
        x_test=data.x_test,
        logits_test=data.logits_test,
        train_before=train_before,
        test_before=test_before,
        elapsed_seconds=time.perf_counter() - baseline_started,
        extra={
            "run_status": "success",
            "increment_error": increment_error,
            "increment_relative_error": increment_rel,
            "verified_relative_residual": None,
            "pretrain_seconds": pretrain_seconds,
            "solve_seconds": 0.0,
            "realization_seconds": 0.0,
        },
        relative_p_error_baseline=None,
    )
    records.append(fixed)
    baseline_metric = fixed.metrics["relative_p_error"]
    if not isinstance(baseline_metric, (int, float)):
        msg = "fixed_initial relative_p_error must be numeric."
        raise TypeError(msg)
    relative_p_error_baseline = float(baseline_metric)

    heartbeat.set_phase("oracle")
    oracle_started = time.perf_counter()
    oracle = factorize_p_matrix(data.p_star, config.final_rank)
    records.append(
        _evaluate_student(
            config=config,
            method="oracle_rank_svd",
            student=oracle,
            p_star=data.p_star,
            x_train=data.x_train,
            logits_train=data.logits_train,
            x_test=data.x_test,
            logits_test=data.logits_test,
            train_before=train_before,
            test_before=test_before,
            elapsed_seconds=time.perf_counter() - oracle_started,
            extra={
                "run_status": "success",
                "increment_error": None,
                "increment_relative_error": None,
                "verified_relative_residual": None,
                "pretrain_seconds": pretrain_seconds,
                "solve_seconds": 0.0,
                "realization_seconds": time.perf_counter() - oracle_started,
            },
            relative_p_error_baseline=relative_p_error_baseline,
        )
    )

    heartbeat.set_phase("stats")
    stats = compute_stats(pretrained, data.x_train, data.logits_train)
    shared = {
        "config": config,
        "pretrained": pretrained,
        "p_star": data.p_star,
        "stats_c": stats.c_matrix,
        "stats_s": stats.s_matrices,
        "x_train": data.x_train,
        "logits_train": data.logits_train,
        "x_test": data.x_test,
        "logits_test": data.logits_test,
        "train_before": train_before,
        "test_before": test_before,
        "relative_p_error_baseline": relative_p_error_baseline,
        "pretrain_seconds": pretrain_seconds,
    }

    if include_explicit:
        heartbeat.set_phase("explicit")
        try:
            solve_started = time.perf_counter()
            delta_explicit = solve_explicit(stats, config.ridge)
            solve_seconds = time.perf_counter() - solve_started
            records.append(
                _score_delta(
                    method="tau_fu_explicit_global",
                    delta_p=delta_explicit,
                    solve_seconds=solve_seconds,
                    run_status="success",
                    extra={},
                    **shared,
                )
            )
        except MemoryError as error:
            records.append(
                _failed_solver_record(
                    config=config,
                    method="tau_fu_explicit_global",
                    run_status="oom",
                    failed_phase="explicit",
                    error=str(error) or "MemoryError",
                    pretrain_seconds=pretrain_seconds,
                    relative_p_error_baseline=relative_p_error_baseline,
                    train_before=train_before,
                    test_before=test_before,
                    student=pretrained,
                    p_star=data.p_star,
                    x_train=data.x_train,
                    logits_train=data.logits_train,
                    x_test=data.x_test,
                    logits_test=data.logits_test,
                )
            )

    heartbeat.set_phase("cg")
    max_iterations = 10 * config.embedding_dim * config.embedding_dim
    try:
        solve_started = time.perf_counter()
        cg_result = solve_cg(
            stats,
            config.ridge,
            tolerance=CG_TOLERANCE,
            max_iterations=max_iterations,
        )
        solve_seconds = time.perf_counter() - solve_started
        hit_cap = (
            cg_result.iterations >= max_iterations and cg_result.relative_residual > CG_TOLERANCE
        )
        run_status = "iteration_limit" if hit_cap else "success"
        records.append(
            _score_delta(
                method="tau_fu_cg_global",
                delta_p=cg_result.delta_p,
                solve_seconds=solve_seconds,
                run_status=run_status,
                extra={
                    "cg_iterations": cg_result.iterations,
                    "cg_relative_residual": cg_result.relative_residual,
                },
                **shared,
            )
        )
    except MemoryError as error:
        records.append(
            _failed_solver_record(
                config=config,
                method="tau_fu_cg_global",
                run_status="oom",
                failed_phase="cg",
                error=str(error) or "MemoryError",
                pretrain_seconds=pretrain_seconds,
                relative_p_error_baseline=relative_p_error_baseline,
                train_before=train_before,
                test_before=test_before,
                student=pretrained,
                p_star=data.p_star,
                x_train=data.x_train,
                logits_train=data.logits_train,
                x_test=data.x_test,
                logits_test=data.logits_test,
            )
        )
    return records


def _failed_solver_record(
    *,
    config: RecoveryConfig,
    method: str,
    run_status: str,
    failed_phase: str,
    error: str,
    pretrain_seconds: float,
    relative_p_error_baseline: float,
    train_before: float,
    test_before: float,
    student: Student,
    p_star: FloatArray,
    x_train: FloatArray,
    logits_train: FloatArray,
    x_test: FloatArray,
    logits_test: FloatArray,
) -> ExperimentRecord:
    return _evaluate_student(
        config=config,
        method=method,
        student=student,
        p_star=p_star,
        x_train=x_train,
        logits_train=logits_train,
        x_test=x_test,
        logits_test=logits_test,
        train_before=train_before,
        test_before=test_before,
        elapsed_seconds=0.0,
        extra={
            "run_status": run_status,
            "failed_phase": failed_phase,
            "error": error,
            "increment_error": None,
            "increment_relative_error": None,
            "verified_relative_residual": None,
            "pretrain_seconds": pretrain_seconds,
            "solve_seconds": None,
            "realization_seconds": None,
            "dense_gram_bytes_theoretical": int(config.embedding_dim) ** 4 * 8,
        },
        relative_p_error_baseline=relative_p_error_baseline,
    )


def _fmt(value: object) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.3e}"
    return str(value)


def print_width_table(records: list[ExperimentRecord], *, wall_seconds: float) -> None:
    if not records:
        return
    embedding_dim = records[0].config["embedding_dim"]
    seed = records[0].seed
    print(
        f"\n### Stage 1 e={embedding_dim} seed={seed}  (width wall {wall_seconds:.1f}s)\n",
        flush=True,
    )
    print(
        "| method | ρ | relative_p_error | increment_relative_error | "
        "verified residual | CG iters | solve_s | recovery_verdict | run_status |",
        flush=True,
    )
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |", flush=True)
    for record in records:
        metrics = record.metrics
        print(
            f"| `{record.method}` | {_fmt(metrics.get('test_loss_ratio'))} | "
            f"{_fmt(metrics.get('relative_p_error'))} | "
            f"{_fmt(metrics.get('increment_relative_error'))} | "
            f"{_fmt(metrics.get('verified_relative_residual'))} | "
            f"{_fmt(metrics.get('cg_iterations'))} | "
            f"{_fmt(metrics.get('solve_seconds'))} | "
            f"{_fmt(metrics.get('recovery_verdict'))} | "
            f"{_fmt(metrics.get('run_status'))} |",
            flush=True,
        )
    print(flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--widths", type=int, nargs="+", default=list(STAGE1_WIDTHS))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--train-size", type=int, default=4096)
    parser.add_argument("--test-size", type=int, default=2048)
    parser.add_argument("--sequence-length", type=int, default=8)
    parser.add_argument("--ridge", type=float, default=PAPER_RIDGE)
    parser.add_argument("--pretrain-steps", type=int, default=300)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    stamp = time.strftime("%Y%m%d_%H%M%S")
    output_dir = args.output_dir or Path("results") / f"run_cpu_identifiability_ladder_{stamp}"
    output_dir.mkdir(parents=True, exist_ok=False)
    jsonl_path = output_dir / "experiments.jsonl"
    csv_path = output_dir / "experiments_latest.csv"
    print(f"Writing Stage 1 ladder to {output_dir}", flush=True)

    heartbeat = _Heartbeat(sys.stdout)
    heartbeat.start()
    all_records: list[ExperimentRecord] = []
    try:
        for embedding_dim in args.widths:
            for seed in args.seeds:
                heartbeat.begin_width(embedding_dim, seed)
                width_started = time.perf_counter()
                config = RecoveryConfig(
                    seed=seed,
                    train_size=args.train_size,
                    test_size=args.test_size,
                    sequence_length=args.sequence_length,
                    embedding_dim=embedding_dim,
                    ridge=args.ridge,
                    pretrain_steps=args.pretrain_steps,
                    output_dir=str(output_dir),
                )
                print(
                    f"\n== width e={embedding_dim} seed={seed} "
                    f"n={config.train_size} s={config.sequence_length} "
                    f"ridge={config.ridge} pretrain={config.pretrain_steps} ==",
                    flush=True,
                )
                records = run_one_width(
                    config=config,
                    heartbeat=heartbeat,
                    include_explicit=embedding_dim <= 128,
                )
                wall = time.perf_counter() - width_started
                heartbeat.finish_width(embedding_dim, wall)
                for record in records:
                    append_jsonl(jsonl_path, record)
                    all_records.append(record)
                write_csv(csv_path, all_records)
                print_width_table(records, wall_seconds=wall)
                pretrain = next(
                    (
                        record.metrics.get("pretrain_seconds")
                        for record in records
                        if record.metrics.get("pretrain_seconds") is not None
                    ),
                    None,
                )
                if isinstance(pretrain, float) and pretrain > 0.5 * wall:
                    print(
                        f"Note: pretrain dominated this width ({pretrain:.1f}s of {wall:.1f}s). "
                        "Recovery metrics were still recorded.",
                        flush=True,
                    )
                if wall > WIDTH_BUDGET_SECONDS:
                    print(
                        f"[ETA] e={embedding_dim} seed={seed} exceeded the 10-min target "
                        f"({wall:.1f}s).",
                        flush=True,
                    )
    finally:
        heartbeat.stop()
        if all_records:
            write_csv(csv_path, all_records)
    print(f"Done. {len(all_records)} records in {output_dir}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
