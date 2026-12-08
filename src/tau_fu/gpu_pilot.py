"""Three correctness-gated cases, not a scaling sweep or a training benchmark.

Growth timing starts with resident tokens and a fixed logit target, and includes
statistics, the solve, and rank realization. Transfers and validation are timed
separately. CUDA peaks cover statistics through realization, including resident
inputs; CPU runs report no GPU memory measurements.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from tau_fu.data import SyntheticAttentionData, make_synthetic_attention_data
from tau_fu.gpu_solvers import (
    compute_c_matrix,
    h_operator_torch,
    solve_cg_torch,
    solve_dense_torch,
    trace_normalized_ridge,
)
from tau_fu.losses import target_from_student
from tau_fu.model import Student, make_student
from tau_fu.results import ExperimentRecord, JsonScalar, append_jsonl, write_csv


@dataclass(frozen=True)
class PilotConfig:
    """Fixed-seed pilot dimensions and cooperative CG budgets."""

    output_dir: Path = Path("results/run_gpu_cg_pilot")
    device: str = "cuda"
    seed: int = 0
    train_size: int = 128
    sequence_length: int = 128
    test_size: int = 32
    small_dim: int = 32
    overlap_dim: int = 64
    large_dim: int = 512
    ridge_coefficient: float = 1e-6
    chunk_size: int = 16
    max_iterations: int = 1000
    max_seconds: float = 120.0

    def __post_init__(self) -> None:
        if self.device not in {"cpu", "cuda"}:
            raise ValueError("device must be cpu or cuda")
        for name in (
            "train_size",
            "sequence_length",
            "test_size",
            "small_dim",
            "overlap_dim",
            "large_dim",
            "chunk_size",
            "max_iterations",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if not 1 < self.small_dim < self.overlap_dim < self.large_dim <= 512:
            raise ValueError("Require 1 < small_dim < overlap_dim < large_dim <= 512")
        if self.overlap_dim > 128:
            raise ValueError("Dense overlap_dim must not exceed 128 in the pilot")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        for name in ("ridge_coefficient", "max_seconds"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")


@dataclass(frozen=True)
class PilotResult:
    """Durable measurements and exit status; failures stop subsequent cases."""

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


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@contextmanager
def _timed(metrics: dict[str, JsonScalar], name: str, device: torch.device) -> Iterator[None]:
    _synchronize(device)
    start = time.perf_counter()
    try:
        yield
    finally:
        _synchronize(device)
        metrics[name] = time.perf_counter() - start


def _capture_memory(metrics: dict[str, JsonScalar], device: torch.device) -> None:
    metrics["peak_memory_allocated_bytes"] = (
        int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None
    )
    metrics["peak_memory_reserved_bytes"] = (
        int(torch.cuda.max_memory_reserved(device)) if device.type == "cuda" else None
    )


def _factorize_p_matrix_torch(
    p_matrix: torch.Tensor, rank: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Realize the same truncated-SVD product as model.factorize_p_matrix."""
    left, values, right = torch.linalg.svd(p_matrix, full_matrices=False)
    roots = values[:rank].sqrt()
    return left[:, :rank] * roots, right[:rank].T * roots


@torch.inference_mode()
def _measure(
    config: PilotConfig,
    case: str,
    embedding_dim: int,
    dtype: torch.dtype,
    tolerance: float,
    method: str,
    data: SyntheticAttentionData,
    student: Student,
    device_info: dict[str, JsonScalar],
) -> tuple[ExperimentRecord, np.ndarray | None, float | None]:
    device = torch.device(config.device)
    metadata: dict[str, JsonScalar] = {
        **asdict(config),
        "output_dir": str(config.output_dir),
        **device_info,
        "case": case,
        "embedding_dim": embedding_dim,
        "dtype": str(dtype).removeprefix("torch."),
        "tolerance": tolerance,
        "cg_scalar_dtype": "float64" if method == "cg" else None,
        "tf32_enabled": False,
        "initial_rank": 1,
        "final_rank": min(8, embedding_dim),
        "memory_scope": "statistics_solve_realization",
        "timing_scope": "resident tokens and fixed logit target through rank realization",
    }
    metrics: dict[str, JsonScalar] = {
        "status": "success",
        "peak_memory_allocated_bytes": None,
        "peak_memory_reserved_bytes": None,
        "cg_iterations": None,
        "cg_relative_residual": None,
        "cg_true_relative_residual": None,
        "dense_agreement": None,
        "loss_fidelity_abs": None,
        "heldout_loss_before": None,
        "heldout_loss_after": None,
        "realization_device": device.type,
        "realization_dtype": metadata["dtype"],
        "dense_gram_bytes_theoretical": embedding_dim**4
        * torch.empty((), dtype=dtype).element_size(),
    }
    delta_cpu: np.ndarray | None = None
    loss_after: float | None = None
    growth_finished = False
    phase = "transfer"
    try:
        if device.type == "cuda":
            torch.cuda.empty_cache()
        target = target_from_student(student, data.x_train, data.logits_train)
        with _timed(metrics, "transfer_seconds", device):
            x = torch.as_tensor(data.x_train, dtype=dtype, device=device)
            target_t = torch.as_tensor(target, dtype=dtype, device=device)
            p_before = torch.as_tensor(student.p_matrix, dtype=dtype, device=device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        growth_started = time.perf_counter()
        phase = "statistics"
        with _timed(metrics, "statistics_seconds", device):
            c_matrix = compute_c_matrix(x, target_t, chunk_size=config.chunk_size)
            ridge = trace_normalized_ridge(x, config.ridge_coefficient)
        metrics["actual_ridge"] = ridge
        phase = "solve"
        with _timed(metrics, "solve_seconds", device):
            if method == "dense":
                delta = solve_dense_torch(x, c_matrix, ridge)
            else:
                result = solve_cg_torch(
                    x,
                    c_matrix,
                    ridge,
                    tolerance=tolerance,
                    max_iterations=config.max_iterations,
                    max_seconds=config.max_seconds,
                    chunk_size=config.chunk_size,
                )
                delta = result.delta_p
                metrics.update(
                    cg_iterations=result.iterations,
                    cg_relative_residual=result.relative_residual,
                    cg_true_relative_residual=result.true_relative_residual,
                    cg_status_raw=result.status,
                )
                if not result.converged or result.status != "converged":
                    metrics["status"] = {
                        "iteration_limit": "solver_cap",
                        "time_limit": "time_limit",
                    }.get(result.status, "numerical_error")
                if metrics["status"] == "success" and (
                    not math.isfinite(result.true_relative_residual)
                    or result.true_relative_residual > tolerance
                ):
                    metrics["status"] = "numerical_error"
        if metrics["status"] == "success":
            phase = "realization"
            with _timed(metrics, "realization_seconds", device):
                query, key = _factorize_p_matrix_torch(p_before + delta, min(8, embedding_dim))
            metrics["growth_seconds"] = time.perf_counter() - growth_started
            _capture_memory(metrics, device)
            growth_finished = True
            phase = "validation"
            with _timed(metrics, "validation_seconds", device):
                residual = c_matrix - h_operator_torch(
                    delta, x, ridge, chunk_size=config.chunk_size
                )
                rhs_norm = float(torch.linalg.vector_norm(c_matrix, dtype=torch.float64))
                residual_norm = float(torch.linalg.vector_norm(residual, dtype=torch.float64))
                relative = residual_norm / rhs_norm if rhs_norm > 0 else residual_norm
                metrics["verified_relative_residual"] = relative
                if not math.isfinite(relative) or relative > tolerance:
                    raise ValueError("Independent residual verification failed")
                test_x = torch.as_tensor(data.x_test, dtype=dtype, device=device)
                test_target = torch.as_tensor(data.logits_test, dtype=dtype, device=device)
                before_error = test_x @ p_before @ test_x.mT - test_target
                after_error = (test_x @ query) @ (test_x @ key).mT - test_target
                loss_before = float(0.5 * before_error.double().square().sum(dim=(-1, -2)).mean())
                loss_after = float(0.5 * after_error.double().square().sum(dim=(-1, -2)).mean())
                metrics.update(heldout_loss_before=loss_before, heldout_loss_after=loss_after)
                if not math.isfinite(loss_after) or loss_before <= 0 or loss_after > loss_before:
                    raise ValueError("Growth did not improve the nonzero held-out loss")
            phase = "download"
            with _timed(metrics, "download_seconds", device):
                delta_cpu = delta.to(device="cpu", dtype=torch.float64).numpy().copy()
            teacher_delta = data.p_star - student.p_matrix
            metrics["teacher_delta_recovery"] = float(
                np.linalg.norm(delta_cpu - teacher_delta) / np.linalg.norm(teacher_delta)
            )
    except torch.cuda.OutOfMemoryError as exc:
        metrics.update(status="oom", failed_phase=phase, error=str(exc))
    except (RuntimeError, ValueError, FloatingPointError) as exc:
        metrics.update(status="numerical_error", failed_phase=phase, error=str(exc))
    finally:
        if not growth_finished:
            _capture_memory(metrics, device)
    for key_name, value in metrics.items():
        if isinstance(value, float) and not math.isfinite(value):
            metrics[key_name] = None
            if metrics["status"] == "success":
                metrics["status"] = "numerical_error"
    return (
        ExperimentRecord("gpu_cg_pilot", method, config.seed, metadata, metrics),
        delta_cpu,
        loss_after,
    )


def run_gpu_cg_pilot(config: PilotConfig) -> PilotResult:
    """Run at most three cases, flushing each result and stopping on any failure."""
    device = torch.device(config.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; CPU smoke runs require explicit --device cpu")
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
    records: list[ExperimentRecord] = []
    previous_precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    cases = (
        ("fp64_reference", config.small_dim, torch.float64, 1e-10, True),
        ("fp32_overlap", config.overlap_dim, torch.float32, 1e-4, True),
        ("fp32_large", config.large_dim, torch.float32, 1e-4, False),
    )
    try:
        with torch.inference_mode(), torch.autocast(device_type=device.type, enabled=False):
            # Initialize kernels outside measured phases; no random warmup state.
            if device.type == "cuda":
                warm_matrix = torch.eye(4, dtype=torch.float64, device=device)
                torch.linalg.cholesky(warm_matrix)
                _factorize_p_matrix_torch(warm_matrix, 2)
                _synchronize(device)
                del warm_matrix
            for label, dimension, dtype, tolerance, include_dense in cases:
                data = make_synthetic_attention_data(
                    seed=config.seed,
                    train_size=config.train_size,
                    test_size=config.test_size,
                    sequence_length=config.sequence_length,
                    embedding_dim=dimension,
                    teacher_rank=min(8, dimension),
                )
                student = make_student(
                    embedding_dim=dimension,
                    rank=1,
                    rng=np.random.default_rng(config.seed + 1),
                )
                dense_delta: np.ndarray | None = None
                dense_loss: float | None = None
                for method in ("dense", "cg") if include_dense else ("cg",):
                    record, delta_cpu, loss = _measure(
                        config,
                        label,
                        dimension,
                        dtype,
                        tolerance,
                        method,
                        data,
                        student,
                        device_info,
                    )
                    if method == "dense":
                        dense_delta, dense_loss = delta_cpu, loss
                    elif include_dense and record.metrics["status"] == "success":
                        assert (
                            delta_cpu is not None
                            and dense_delta is not None
                            and dense_loss is not None
                        )
                        reference_norm = float(np.linalg.norm(dense_delta))
                        agreement = float(np.linalg.norm(delta_cpu - dense_delta)) / max(
                            reference_norm, np.finfo(float).tiny
                        )
                        baseline = record.metrics["heldout_loss_before"]
                        assert isinstance(baseline, float) and loss is not None
                        fidelity = abs(loss - dense_loss) / baseline
                        record.metrics.update(dense_agreement=agreement, loss_fidelity_abs=fidelity)
                        if (
                            agreement > (1e-8 if dtype == torch.float64 else 1e-3)
                            or fidelity > 1e-3
                        ):
                            record.metrics.update(
                                status="numerical_error", error="Dense/CG fidelity gate failed"
                            )
                    records.append(record)
                    append_jsonl(output_dir / "experiments.jsonl", record)
                    if record.metrics["status"] != "success":
                        return PilotResult(records, output_dir, 1)
    finally:
        torch.set_float32_matmul_precision(previous_precision)
        write_csv(output_dir / "experiments_latest.csv", records)
    return PilotResult(records, output_dir, 0)


def main(argv: list[str] | None = None) -> int:
    """Parse the bounded pilot CLI and return a process exit code."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--output-dir", type=Path, default=Path("results/run_gpu_cg_pilot"))
    for flag, default in (
        ("small-dim", 32),
        ("overlap-dim", 64),
        ("large-dim", 512),
        ("sequence-length", 128),
        ("test-size", 32),
        ("seed", 0),
        ("chunk-size", 16),
        ("max-iterations", 1000),
    ):
        parser.add_argument(f"--{flag}", type=int, default=default)
    parser.add_argument("--stats-size", dest="train_size", type=int, default=128)
    parser.add_argument("--ridge-coefficient", type=float, default=1e-6)
    parser.add_argument("--max-seconds", type=float, default=120.0)
    arguments = parser.parse_args(argv)
    try:
        result = run_gpu_cg_pilot(PilotConfig(**vars(arguments)))
    except (ValueError, RuntimeError, OSError) as exc:
        print(json.dumps({"event": "pilot_aborted", "error": str(exc)}))
        return 2
    print(
        json.dumps(
            {
                "event": "pilot_complete",
                "output_dir": str(result.output_dir),
                "records": len(result.records),
                "exit_code": result.exit_code,
            }
        )
    )
    return result.exit_code
