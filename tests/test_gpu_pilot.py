"""Numerical and failure-path checks for the bounded pilot."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from tau_fu import gpu_pilot
from tau_fu.gpu_pilot import PilotConfig, _factorize_p_matrix_torch, run_gpu_cg_pilot
from tau_fu.model import factorize_p_matrix


def _tiny_config(tmp_path: Path) -> PilotConfig:
    return PilotConfig(
        device="cpu",
        output_dir=tmp_path / "pilot",
        small_dim=4,
        overlap_dim=6,
        large_dim=8,
        train_size=16,
        sequence_length=8,
        test_size=8,
    )


@pytest.mark.parametrize(
    "updates",
    [
        {"device": "tpu"},
        {"small_dim": 0},
        {"overlap_dim": 129},
        {"large_dim": 513},
        {"small_dim": 64, "overlap_dim": 32},
        {"chunk_size": 0},
        {"max_iterations": 0},
        {"max_seconds": float("nan")},
        {"max_seconds": float("inf")},
        {"ridge_coefficient": 0.0},
        {"train_size": 0},
        {"seed": -1},
    ],
)
def test_invalid_config(updates: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        PilotConfig(**updates)


def test_real_cpu_pilot(tmp_path: Path) -> None:
    result = run_gpu_cg_pilot(_tiny_config(tmp_path))
    assert result.exit_code == 0
    assert len(result.records) == 5
    assert [(r.config["case"], r.method) for r in result.records] == [
        ("fp64_reference", "dense"),
        ("fp64_reference", "cg"),
        ("fp32_overlap", "dense"),
        ("fp32_overlap", "cg"),
        ("fp32_large", "cg"),
    ]
    for record in result.records:
        metrics = record.metrics
        assert metrics["status"] == "success"
        assert metrics["peak_memory_allocated_bytes"] is None
        assert metrics["peak_memory_reserved_bytes"] is None
        assert metrics["realization_device"] == "cpu"
        assert record.config["tf32_enabled"] is False
        assert isinstance(metrics["heldout_loss_after"], float)
        assert isinstance(metrics["heldout_loss_before"], float)
        assert metrics["heldout_loss_after"] < metrics["heldout_loss_before"]
        if record.method == "cg":
            assert record.config["cg_scalar_dtype"] == "float64"
            residual, tolerance = metrics["cg_true_relative_residual"], record.config["tolerance"]
            assert isinstance(residual, float) and isinstance(tolerance, float)
            assert residual <= tolerance
            if record.config["case"] != "fp32_large":
                assert isinstance(metrics["dense_agreement"], float)
                assert metrics["dense_agreement"] <= (1e-8 if tolerance == 1e-10 else 1e-3)
    rows = [json.loads(line) for line in result.jsonl_path.read_text().splitlines()]
    assert len(rows) == 5
    assert result.csv_path.is_file()
    assert "NaN" not in result.jsonl_path.read_text()


def test_output_protection(tmp_path: Path) -> None:
    config = _tiny_config(tmp_path)
    config.output_dir.mkdir()
    sentinel = config.output_dir / "keep.txt"
    sentinel.write_text("keep", encoding="utf-8")
    with pytest.raises(FileExistsError):
        run_gpu_cg_pilot(config)
    assert sentinel.read_text() == "keep"


def test_cuda_missing_fails_before_creating_outputs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    config = replace(_tiny_config(tmp_path), device="cuda")
    with pytest.raises(RuntimeError, match="CUDA"):
        run_gpu_cg_pilot(config)
    assert not config.output_dir.exists()


@pytest.mark.parametrize("failure", ["disagreement", "cap", "nonfinite"])
def test_numerical_failure_stops_before_next_case(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, failure: str
) -> None:
    real_cg = gpu_pilot.solve_cg_torch

    def bad_cg(*args: Any, **kwargs: Any) -> Any:
        result = real_cg(*args, **kwargs)
        if failure == "cap":
            return replace(result, converged=False, status="iteration_limit")
        if failure == "nonfinite":
            return replace(result, true_relative_residual=float("nan"))
        return replace(result, delta_p=result.delta_p + 1.0)

    monkeypatch.setattr(gpu_pilot, "solve_cg_torch", bad_cg)
    result = run_gpu_cg_pilot(_tiny_config(tmp_path))
    assert result.exit_code == 1
    assert len(result.records) == 2
    assert all(r.config["case"] == "fp64_reference" for r in result.records)
    assert result.records[-1].metrics["status"] != "success"
    assert "NaN" not in result.jsonl_path.read_text()


@pytest.mark.parametrize("function_name", ["solve_dense_torch", "compute_c_matrix"])
def test_oom_at_any_phase_is_recorded_and_stops(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, function_name: str
) -> None:
    def fail(*args: Any, **kwargs: Any) -> Any:
        raise torch.cuda.OutOfMemoryError("simulated OOM")

    monkeypatch.setattr(gpu_pilot, function_name, fail)
    result = run_gpu_cg_pilot(_tiny_config(tmp_path))
    assert result.exit_code == 1
    assert len(result.records) == 1
    assert result.records[0].metrics["status"] == "oom"
    assert result.csv_path.is_file()


def test_realization_matches_numpy_product_not_svd_signs() -> None:
    matrix = np.random.default_rng(0).normal(size=(12, 12))
    expected = factorize_p_matrix(matrix, 4).p_matrix
    query, key = _factorize_p_matrix_torch(torch.from_numpy(matrix), 4)
    np.testing.assert_allclose((query @ key.T).numpy(), expected, rtol=1e-10, atol=1e-10)


def test_seeding_is_independent_of_python_hash_seed(tmp_path: Path) -> None:
    baseline_losses = []
    for hash_seed in ("1", "2"):
        output = tmp_path / hash_seed
        environment = {**os.environ, "PYTHONHASHSEED": hash_seed, "OMP_NUM_THREADS": "1"}
        completed = subprocess.run(
            [
                sys.executable,
                "scripts/run_gpu_cg_pilot.py",
                "--device",
                "cpu",
                "--small-dim",
                "4",
                "--overlap-dim",
                "6",
                "--large-dim",
                "8",
                "--stats-size",
                "16",
                "--sequence-length",
                "8",
                "--test-size",
                "8",
                "--output-dir",
                str(output),
            ],
            env=environment,
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
        assert completed.returncode == 0, completed.stdout + completed.stderr
        rows = [
            json.loads(line) for line in (output / "experiments.jsonl").read_text().splitlines()
        ]
        baseline_losses.append([row["metrics"]["heldout_loss_before"] for row in rows])
    assert baseline_losses[0] == baseline_losses[1]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_pilot_covers_growth_memory_and_realization(tmp_path: Path) -> None:
    result = run_gpu_cg_pilot(replace(_tiny_config(tmp_path), device="cuda"))
    assert result.exit_code == 0
    for record in result.records:
        assert record.metrics["realization_device"] == "cuda"
        assert isinstance(record.metrics["peak_memory_allocated_bytes"], int)
        assert record.metrics["peak_memory_allocated_bytes"] > 0
        assert record.config["memory_scope"] == "statistics_solve_realization"
