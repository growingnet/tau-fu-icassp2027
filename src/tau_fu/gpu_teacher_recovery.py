"""Stage 3 CG-only paper-protocol teacher recovery at storage-hard width.

This is an upper-limit ablation of the bilinear solve: paper squared-logit
protocol, matrix-free CG, ridged, stated dtype. It is not a Transformer-training
result and not a dense-Gram replay. Dense materialisation is refused; ``e=512``
FP32 is the honest storage-hard point.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from tau_fu.data import make_synthetic_attention_data
from tau_fu.gpu_solvers import compute_c_matrix, h_operator_torch, solve_cg_torch
from tau_fu.losses import student_loss, target_from_student
from tau_fu.metrics import relative_frobenius_error, subspace_alignment
from tau_fu.model import Student, factorize_p_matrix, make_student
from tau_fu.results import ExperimentRecord, JsonScalar, append_jsonl, write_csv
from tau_fu.training import train_student
from tau_fu.types import FloatArray

PAPER_RIDGE = 1e-8
PAPER_TRAIN_SIZE = 4096
PAPER_TEST_SIZE = 2048
PAPER_SEQUENCE_LENGTH = 8
STORAGE_HARD_EMBEDDING = 512
CG_TOLERANCE_FP32 = 1e-4
RESIDUAL_OK_FP32 = 1e-3
RESIDUAL_OK_FP64 = 1e-6
RHO_RECOVERED = 1e-3
RELATIVE_P_RECOVERED = 1e-3
RELATIVE_P_VS_BASELINE = 0.1
INCREMENT_RELATIVE_RECOVERED = 0.5
ALLOWED_METHODS = ("fixed_initial", "oracle_rank_svd", "tau_fu_cg_global")


@dataclass(frozen=True)
class TeacherRecoveryConfig:
    """Paper-protocol knobs for one CG-only teacher-recovery job."""

    output_dir: Path
    device: str = "cuda"
    seed: int = 0
    train_size: int = PAPER_TRAIN_SIZE
    test_size: int = PAPER_TEST_SIZE
    sequence_length: int = PAPER_SEQUENCE_LENGTH
    embedding_dim: int = STORAGE_HARD_EMBEDDING
    teacher_rank: int = 8
    initial_rank: int = 1
    final_rank: int = 8
    ridge: float = PAPER_RIDGE
    ridge_mode: str = "paper"
    pretrain_steps: int = 300
    batch_size: int = 128
    learning_rate: float = 3e-2
    random_init_scale: float = 0.05
    dtype: str = "float32"
    tolerance: float = CG_TOLERANCE_FP32
    chunk_size: int = 16
    max_iterations: int = 2000
    max_seconds: float = 900.0
    include_dense: bool = False
    protocol: str = "paper_squared_logit"

    def __post_init__(self) -> None:
        if self.include_dense:
            msg = (
                "Stage 3 is CG-only; dense Gram materialisation is refused "
                f"(embedding_dim={self.embedding_dim})."
            )
            raise ValueError(msg)
        if self.device not in {"cpu", "cuda"}:
            raise ValueError("device must be cpu or cuda")
        if self.ridge_mode != "paper":
            raise ValueError("ridge_mode must be 'paper'; do not switch to trace_normalized")
        if self.protocol != "paper_squared_logit":
            raise ValueError("protocol must be paper_squared_logit; softmax is off")
        if self.dtype != "float32":
            raise ValueError("Stage 3 states dtype float32")
        for name in (
            "train_size",
            "test_size",
            "sequence_length",
            "embedding_dim",
            "teacher_rank",
            "initial_rank",
            "final_rank",
            "pretrain_steps",
            "batch_size",
            "chunk_size",
            "max_iterations",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        for name in ("ridge", "tolerance", "max_seconds", "learning_rate", "random_init_scale"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")


@dataclass(frozen=True)
class TeacherRecoveryResult:
    """Durable measurements and exit status for one Stage 3 job."""

    records: list[ExperimentRecord]
    output_dir: Path
    exit_code: int

    @property
    def jsonl_path(self) -> Path:
        """Return the per-method JSONL trace path."""
        return self.output_dir / "experiments.jsonl"

    @property
    def csv_path(self) -> Path:
        """Return the flat CSV trace path."""
        return self.output_dir / "experiments_latest.csv"


def refuse_dense_materialisation(embedding_dim: int) -> None:
    """Refuse the dense Gram on this path. ``e=512`` is storage-hard."""

    msg = (
        f"Dense Gram materialisation is refused at embedding_dim={embedding_dim}. "
        "e=512 FP32 is the honest storage-hard point (256 GiB); this path is CG-only."
    )
    raise ValueError(msg)


def increment_errors(
    delta_p: FloatArray, p_star: FloatArray, p_student: FloatArray
) -> tuple[float, float]:
    """Return ``‖ΔP − (P* − P_student)‖_F`` and the relative increment error."""

    target_increment = p_star - p_student
    denom = float(np.linalg.norm(target_increment, ord="fro"))
    if denom == 0.0:
        msg = "Teacher-student increment has zero Frobenius norm."
        raise ValueError(msg)
    increment_error = float(np.linalg.norm(delta_p - target_increment, ord="fro"))
    return increment_error, increment_error / denom


def recovery_verdict(
    *,
    run_status: str,
    residual_ok: bool,
    rho: float,
    relative_p_error: float,
    relative_p_error_baseline: float,
    increment_relative_error: float | None,
) -> str | None:
    """Score teacher identifiability. Distinct from ``run_status``."""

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


def estimate_cg_compute_seconds(embedding_dim: int, *, assumed_iterations: int = 40) -> float:
    """Bound CG wall from Stage 1 e=128 CPU times and ``n·O(s e²)`` matvecs.

    Stage 1 seed-0 CG (CPU float64, n=4096, s=8): e=128 → 14.23 s / 19 it.
    Dominant matvec is ``X Y X^T`` at ``n·O(s e²)``. This is not job 598968.
    """

    stage1_e = 128
    stage1_seconds = 14.23
    stage1_iterations = 19
    seconds_per_iter = stage1_seconds / stage1_iterations
    width_scale = (embedding_dim / stage1_e) ** 2
    return seconds_per_iter * width_scale * assumed_iterations


def _torch_dtype(name: str) -> torch.dtype:
    if name == "float32":
        return torch.float32
    msg = f"Unsupported dtype {name}"
    raise ValueError(msg)


def _element_size(dtype_name: str) -> int:
    return torch.empty((), dtype=_torch_dtype(dtype_name)).element_size()


def _residual_ok_cut(dtype_name: str) -> float:
    return RESIDUAL_OK_FP32 if dtype_name == "float32" else RESIDUAL_OK_FP64


def _finite(value: float) -> bool:
    return math.isfinite(value)


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@contextmanager
def _timed(metrics: dict[str, JsonScalar], name: str, device: torch.device) -> Iterator[None]:
    _synchronize(device)
    started = time.perf_counter()
    try:
        yield
    finally:
        _synchronize(device)
        metrics[name] = time.perf_counter() - started


def _capture_memory(metrics: dict[str, JsonScalar], device: torch.device) -> None:
    metrics["peak_memory_allocated_bytes"] = (
        int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None
    )
    metrics["peak_memory_reserved_bytes"] = (
        int(torch.cuda.max_memory_reserved(device)) if device.type == "cuda" else None
    )


def _cg_run_status(status: str) -> str:
    if status == "converged":
        return "success"
    if status in {"iteration_limit", "time_limit"}:
        return status
    return "numerical_error"


def _record_config(
    config: TeacherRecoveryConfig, *, device_info: dict[str, JsonScalar]
) -> dict[str, JsonScalar]:
    return {
        "stage": 3,
        "case": "gpu_teacher_recovery",
        "embedding_dim": config.embedding_dim,
        "dtype": config.dtype,
        "tolerance": config.tolerance,
        "ridge": config.ridge,
        "ridge_mode": config.ridge_mode,
        "seed": config.seed,
        "train_size": config.train_size,
        "test_size": config.test_size,
        "sequence_length": config.sequence_length,
        "teacher_rank": config.teacher_rank,
        "initial_rank": config.initial_rank,
        "final_rank": config.final_rank,
        "pretrain_steps": config.pretrain_steps,
        "device": config.device,
        "include_dense": False,
        "protocol": config.protocol,
        "chunk_size": config.chunk_size,
        "max_iterations": config.max_iterations,
        "max_seconds": config.max_seconds,
        **device_info,
    }


def _evaluate_student(
    *,
    config: TeacherRecoveryConfig,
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
    extra: dict[str, JsonScalar],
    relative_p_error_baseline: float | None,
    device_info: dict[str, JsonScalar],
) -> ExperimentRecord:
    train_after = student_loss(student, x_train, logits_train)
    test_after = student_loss(student, x_test, logits_test)
    rho = test_after / test_before
    relative_p = relative_frobenius_error(student.p_matrix, p_star)
    run_status = str(extra.get("run_status", "success"))
    residual = extra.get("verified_relative_residual")
    residual_cut = _residual_ok_cut(config.dtype)
    residual_ok = residual is None or (isinstance(residual, float) and residual <= residual_cut)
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
    metrics: dict[str, JsonScalar] = {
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
        "increment_relative_error": increment_rel_f,
        "cg_iterations": extra.get("cg_iterations"),
        "cg_relative_residual": extra.get("cg_relative_residual"),
        "cg_true_relative_residual": extra.get("cg_true_relative_residual"),
        "verified_relative_residual": residual if isinstance(residual, float) else None,
        "actual_ridge": config.ridge,
        "solve_seconds": extra.get("solve_seconds"),
        "pretrain_seconds": extra.get("pretrain_seconds"),
        "realization_seconds": extra.get("realization_seconds"),
        "growth_seconds": elapsed_seconds,
        "dense_gram_bytes_theoretical": extra.get("dense_gram_bytes_theoretical"),
        "peak_memory_allocated_bytes": extra.get("peak_memory_allocated_bytes"),
        "peak_memory_reserved_bytes": extra.get("peak_memory_reserved_bytes"),
        "recovery_verdict": verdict,
    }
    if not all(
        (not isinstance(value, float) or _finite(value))
        for value in metrics.values()
        if value is not None
    ):
        metrics["run_status"] = "numerical_error"
        if metrics["recovery_verdict"] != "solver_cap":
            metrics["recovery_verdict"] = None
    return ExperimentRecord(
        experiment="gpu_teacher_recovery",
        method=method,
        seed=config.seed,
        config=_record_config(config, device_info=device_info),
        metrics=metrics,
    )


def _verified_relative_residual_torch(
    delta: torch.Tensor,
    c_matrix: torch.Tensor,
    x: torch.Tensor,
    ridge: float,
    chunk_size: int,
) -> float:
    residual = c_matrix - h_operator_torch(delta, x, ridge, chunk_size=chunk_size)
    rhs_norm_sq = float(torch.sum(c_matrix.to(dtype=torch.float64) ** 2))
    residual_norm_sq = float(torch.sum(residual.to(dtype=torch.float64) ** 2))
    if rhs_norm_sq == 0.0:
        return math.sqrt(residual_norm_sq)
    return math.sqrt(residual_norm_sq / rhs_norm_sq)


def run_gpu_teacher_recovery(config: TeacherRecoveryConfig) -> TeacherRecoveryResult:
    """Run fixed_initial, oracle SVD, and matrix-free CG at the paper protocol."""

    if config.include_dense:
        refuse_dense_materialisation(config.embedding_dim)
    device = torch.device(config.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required; check the prepared vision environment")

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)

    device_info: dict[str, JsonScalar] = {
        "device": device.type,
        "torch_version": str(torch.__version__),
        "cuda_version": torch.version.cuda,
        "device_name": None,
        "total_vram_bytes": None,
    }
    if device.type == "cuda":
        properties = torch.cuda.get_device_properties(device)
        device_info.update(device_name=properties.name, total_vram_bytes=properties.total_memory)

    print(
        "Stage 3 compute ETA (not queue wait; not job 598968): "
        f"e={config.embedding_dim} n={config.train_size} s={config.sequence_length} "
        f"FP32 CG-only. Stage 1 e=128 CPU f64 was 14.23s/19it; matvec scales "
        f"n·O(s e²) so e=512 is 16× that width term. CPU-equivalent "
        f"~{estimate_cg_compute_seconds(config.embedding_dim, assumed_iterations=40):.0f}s "
        "at 40 it; GPU FP32 should be faster. Conservative ceiling ~15 min if "
        "iterations grow like e. PENDING ≠ compute.",
        flush=True,
    )

    records: list[ExperimentRecord] = []
    previous_precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    exit_code = 0
    try:
        rng = np.random.default_rng(config.seed)
        data = make_synthetic_attention_data(
            seed=config.seed,
            train_size=config.train_size,
            test_size=config.test_size,
            sequence_length=config.sequence_length,
            embedding_dim=config.embedding_dim,
            teacher_rank=config.teacher_rank,
        )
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

        increment_error, increment_rel = increment_errors(
            np.zeros_like(pretrained.p_matrix),
            data.p_star,
            pretrained.p_matrix,
        )
        gram_bytes = int(config.embedding_dim) ** 4 * _element_size(config.dtype)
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
            elapsed_seconds=0.0,
            extra={
                "run_status": "success",
                "increment_error": increment_error,
                "increment_relative_error": increment_rel,
                "verified_relative_residual": None,
                "pretrain_seconds": pretrain_seconds,
                "solve_seconds": 0.0,
                "realization_seconds": 0.0,
                "dense_gram_bytes_theoretical": gram_bytes,
            },
            relative_p_error_baseline=None,
            device_info=device_info,
        )
        records.append(fixed)
        append_jsonl(output_dir / "experiments.jsonl", fixed)
        baseline_metric = fixed.metrics["relative_p_error"]
        if not isinstance(baseline_metric, (int, float)):
            msg = "fixed_initial relative_p_error must be numeric."
            raise TypeError(msg)
        relative_p_error_baseline = float(baseline_metric)

        oracle_started = time.perf_counter()
        oracle = factorize_p_matrix(data.p_star, config.final_rank)
        oracle_seconds = time.perf_counter() - oracle_started
        oracle_record = _evaluate_student(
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
            elapsed_seconds=oracle_seconds,
            extra={
                "run_status": "success",
                "increment_error": None,
                "increment_relative_error": None,
                "verified_relative_residual": None,
                "pretrain_seconds": pretrain_seconds,
                "solve_seconds": 0.0,
                "realization_seconds": oracle_seconds,
                "dense_gram_bytes_theoretical": gram_bytes,
            },
            relative_p_error_baseline=relative_p_error_baseline,
            device_info=device_info,
        )
        records.append(oracle_record)
        append_jsonl(output_dir / "experiments.jsonl", oracle_record)

        cg_record = _solve_cg_method(
            config=config,
            device=device,
            pretrained=pretrained,
            data_p_star=data.p_star,
            x_train=data.x_train,
            logits_train=data.logits_train,
            x_test=data.x_test,
            logits_test=data.logits_test,
            train_before=train_before,
            test_before=test_before,
            pretrain_seconds=pretrain_seconds,
            relative_p_error_baseline=relative_p_error_baseline,
            gram_bytes=gram_bytes,
            device_info=device_info,
        )
        records.append(cg_record)
        append_jsonl(output_dir / "experiments.jsonl", cg_record)
        run_status = cg_record.metrics.get("run_status")
        if run_status in {"oom", "numerical_error"}:
            exit_code = 1
    finally:
        torch.set_float32_matmul_precision(previous_precision)
        if records:
            write_csv(output_dir / "experiments_latest.csv", records)
            _print_table(records)
    return TeacherRecoveryResult(records, output_dir, exit_code)


def _solve_cg_method(
    *,
    config: TeacherRecoveryConfig,
    device: torch.device,
    pretrained: Student,
    data_p_star: FloatArray,
    x_train: FloatArray,
    logits_train: FloatArray,
    x_test: FloatArray,
    logits_test: FloatArray,
    train_before: float,
    test_before: float,
    pretrain_seconds: float,
    relative_p_error_baseline: float,
    gram_bytes: int,
    device_info: dict[str, JsonScalar],
) -> ExperimentRecord:
    extra: dict[str, JsonScalar] = {
        "pretrain_seconds": pretrain_seconds,
        "dense_gram_bytes_theoretical": gram_bytes,
        "peak_memory_allocated_bytes": None,
        "peak_memory_reserved_bytes": None,
    }
    phase = "transfer"
    try:
        if device.type == "cuda":
            torch.cuda.empty_cache()
        target = target_from_student(pretrained, x_train, logits_train)
        dtype = _torch_dtype(config.dtype)
        x = torch.as_tensor(x_train, dtype=dtype, device=device)
        target_t = torch.as_tensor(target, dtype=dtype, device=device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        phase = "statistics"
        with _timed(extra, "statistics_seconds", device):
            c_matrix = compute_c_matrix(x, target_t, chunk_size=config.chunk_size)
        extra["actual_ridge"] = config.ridge
        phase = "solve"
        with _timed(extra, "solve_seconds", device):
            cg_result = solve_cg_torch(
                x,
                c_matrix,
                config.ridge,
                tolerance=config.tolerance,
                max_iterations=config.max_iterations,
                max_seconds=config.max_seconds,
                chunk_size=config.chunk_size,
            )
        extra.update(
            cg_iterations=cg_result.iterations,
            cg_relative_residual=cg_result.relative_residual,
            cg_true_relative_residual=cg_result.true_relative_residual,
            run_status=_cg_run_status(cg_result.status),
        )
        phase = "residual"
        extra["verified_relative_residual"] = _verified_relative_residual_torch(
            cg_result.delta_p, c_matrix, x, config.ridge, config.chunk_size
        )
        phase = "realization"
        realize_started = time.perf_counter()
        delta_cpu = cg_result.delta_p.detach().to(device="cpu", dtype=torch.float64).numpy()
        grown = factorize_p_matrix(pretrained.p_matrix + delta_cpu, config.final_rank)
        extra["realization_seconds"] = time.perf_counter() - realize_started
        increment_error, increment_rel = increment_errors(
            delta_cpu, data_p_star, pretrained.p_matrix
        )
        extra["increment_error"] = increment_error
        extra["increment_relative_error"] = increment_rel
        solve_seconds = extra.get("solve_seconds")
        realization_seconds = extra.get("realization_seconds")
        growth = 0.0
        if isinstance(solve_seconds, float):
            growth += solve_seconds
        if isinstance(realization_seconds, float):
            growth += realization_seconds
        _capture_memory(extra, device)
        return _evaluate_student(
            config=config,
            method="tau_fu_cg_global",
            student=grown,
            p_star=data_p_star,
            x_train=x_train,
            logits_train=logits_train,
            x_test=x_test,
            logits_test=logits_test,
            train_before=train_before,
            test_before=test_before,
            elapsed_seconds=growth,
            extra=extra,
            relative_p_error_baseline=relative_p_error_baseline,
            device_info=device_info,
        )
    except torch.cuda.OutOfMemoryError as exc:
        extra.update(run_status="oom", failed_phase=phase, error=str(exc) or "OOM")
        extra["recovery_verdict"] = "solver_cap"
        _capture_memory(extra, device)
    except (RuntimeError, ValueError, FloatingPointError) as exc:
        extra.update(
            run_status="numerical_error",
            failed_phase=phase,
            error=str(exc),
        )
        _capture_memory(extra, device)
    return _evaluate_student(
        config=config,
        method="tau_fu_cg_global",
        student=pretrained,
        p_star=data_p_star,
        x_train=x_train,
        logits_train=logits_train,
        x_test=x_test,
        logits_test=logits_test,
        train_before=train_before,
        test_before=test_before,
        elapsed_seconds=0.0,
        extra=extra,
        relative_p_error_baseline=relative_p_error_baseline,
        device_info=device_info,
    )


def _fmt(value: object) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.3e}"
    return str(value)


def _print_table(records: list[ExperimentRecord]) -> None:
    print(
        "\n### Stage 3 paper-protocol CG-only (ceiling ablation, not a headline)\n",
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


def main(argv: list[str] | None = None) -> int:
    """Parse the Stage 3 CLI and return a process exit code."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--train-size", type=int, default=PAPER_TRAIN_SIZE)
    parser.add_argument("--test-size", type=int, default=PAPER_TEST_SIZE)
    parser.add_argument("--sequence-length", type=int, default=PAPER_SEQUENCE_LENGTH)
    parser.add_argument("--embedding-dim", type=int, default=STORAGE_HARD_EMBEDDING)
    parser.add_argument("--teacher-rank", type=int, default=8)
    parser.add_argument("--initial-rank", type=int, default=1)
    parser.add_argument("--final-rank", type=int, default=8)
    parser.add_argument("--ridge", type=float, default=PAPER_RIDGE)
    parser.add_argument("--pretrain-steps", type=int, default=300)
    parser.add_argument("--chunk-size", type=int, default=16)
    parser.add_argument("--max-iterations", type=int, default=2000)
    parser.add_argument("--max-seconds", type=float, default=900.0)
    parser.add_argument("--tolerance", type=float, default=CG_TOLERANCE_FP32)
    arguments = parser.parse_args(argv)
    if arguments.embedding_dim >= STORAGE_HARD_EMBEDDING and arguments.sequence_length != 8:
        print("Refusing to silently switch s away from the paper protocol.", flush=True)
        return 2
    try:
        result = run_gpu_teacher_recovery(TeacherRecoveryConfig(**vars(arguments)))
    except (ValueError, RuntimeError, OSError) as exc:
        print(json.dumps({"event": "teacher_recovery_aborted", "error": str(exc)}))
        return 2
    print(
        json.dumps(
            {
                "event": "teacher_recovery_complete",
                "output_dir": str(result.output_dir),
                "records": len(result.records),
                "exit_code": result.exit_code,
            }
        )
    )
    return result.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
