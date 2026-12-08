"""Stage 3 CG-only paper-protocol teacher recovery: gates and metric taxonomy."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from tau_fu.gpu_teacher_recovery import (
    TeacherRecoveryConfig,
    increment_errors,
    recovery_verdict,
    refuse_dense_materialisation,
    run_gpu_teacher_recovery,
)


def _tiny_config(tmp_path: Path, **updates: Any) -> TeacherRecoveryConfig:
    kwargs: dict[str, Any] = {
        "output_dir": tmp_path / "gpu_teacher_recovery",
        "device": "cpu",
        "seed": 0,
        "train_size": 32,
        "test_size": 16,
        "sequence_length": 8,
        "embedding_dim": 8,
        "teacher_rank": 4,
        "initial_rank": 1,
        "final_rank": 4,
        "ridge": 1e-8,
        "pretrain_steps": 5,
        "max_iterations": 200,
        "max_seconds": 30.0,
    }
    kwargs.update(updates)
    return TeacherRecoveryConfig(**kwargs)


def test_dense_materialisation_is_refused_at_storage_hard_width() -> None:
    with pytest.raises(ValueError, match="storage-hard"):
        refuse_dense_materialisation(512)


def test_storage_hard_config_refuses_dense_flag(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="dense"):
        TeacherRecoveryConfig(
            output_dir=tmp_path / "denied",
            embedding_dim=512,
            include_dense=True,
        )


def test_module_does_not_import_dense_solvers() -> None:
    import tau_fu.gpu_teacher_recovery as module

    source = Path(module.__file__).read_text(encoding="utf-8")
    assert "solve_dense_torch" not in source
    assert "build_dense_gram_torch" not in source
    assert not hasattr(module, "solve_dense_torch")
    assert not hasattr(module, "build_dense_gram_torch")


def test_tiny_run_never_calls_dense_solvers(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def boom(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("dense Gram must not be used on the Stage 3 path")

    monkeypatch.setattr("tau_fu.gpu_solvers.solve_dense_torch", boom)
    monkeypatch.setattr("tau_fu.gpu_solvers.build_dense_gram_torch", boom)
    result = run_gpu_teacher_recovery(_tiny_config(tmp_path))
    assert result.exit_code == 0
    assert [record.method for record in result.records] == [
        "fixed_initial",
        "oracle_rank_svd",
        "tau_fu_cg_global",
    ]


def test_metric_fields_are_not_aliases() -> None:
    residual = 1e-8
    increment = 0.8
    relative_p = 0.7
    rho = 0.95
    assert residual != increment != relative_p != rho
    verdict = recovery_verdict(
        run_status="success",
        residual_ok=True,
        rho=rho,
        relative_p_error=relative_p,
        relative_p_error_baseline=0.8,
        increment_relative_error=increment,
    )
    assert verdict == "residual_only"
    assert (
        recovery_verdict(
            run_status="iteration_limit",
            residual_ok=False,
            rho=1e-8,
            relative_p_error=1e-8,
            relative_p_error_baseline=0.8,
            increment_relative_error=1e-8,
        )
        == "solver_cap"
    )
    assert (
        recovery_verdict(
            run_status="success",
            residual_ok=True,
            rho=1e-6,
            relative_p_error=1e-6,
            relative_p_error_baseline=0.8,
            increment_relative_error=0.01,
        )
        == "recovered"
    )


def test_increment_error_is_not_realized_p_error() -> None:
    p_star = np.eye(4, dtype=np.float64)
    p_student = 0.25 * np.eye(4, dtype=np.float64)
    delta = p_star - p_student
    increment_error, increment_rel = increment_errors(delta, p_star, p_student)
    realized_rel = float(np.linalg.norm((p_student + delta) - p_star) / np.linalg.norm(p_star))
    assert increment_rel < 1e-12
    assert increment_error < 1e-12
    assert realized_rel < 1e-12
    wrong_delta = np.zeros_like(p_star)
    _err, wrong_rel = increment_errors(wrong_delta, p_star, p_student)
    realized_wrong = float(
        np.linalg.norm((p_student + wrong_delta) - p_star) / np.linalg.norm(p_star)
    )
    assert wrong_rel == pytest.approx(1.0)
    assert realized_wrong == pytest.approx(0.75)
    assert wrong_rel != realized_wrong


def test_tiny_cpu_run_keeps_run_status_and_recovery_verdict_separate(
    tmp_path: Path,
) -> None:
    central = Path("results/experiments.jsonl")
    before = central.read_text(encoding="utf-8") if central.exists() else None
    result = run_gpu_teacher_recovery(_tiny_config(tmp_path))
    assert result.exit_code == 0
    names = {record.method for record in result.records}
    assert names == {"fixed_initial", "oracle_rank_svd", "tau_fu_cg_global"}
    for record in result.records:
        metrics = record.metrics
        assert "run_status" in metrics
        assert "recovery_verdict" in metrics
        assert "test_loss_ratio" in metrics
        assert "relative_p_error" in metrics
        assert "increment_relative_error" in metrics
        assert metrics["run_status"] != metrics["recovery_verdict"] or record.method != (
            "tau_fu_cg_global"
        )
        if record.method == "fixed_initial":
            assert metrics["recovery_verdict"] is None
            assert metrics["test_loss_ratio"] == pytest.approx(1.0)
            assert metrics["verified_relative_residual"] is None
        if record.method == "oracle_rank_svd":
            assert metrics["recovery_verdict"] == "recovered"
            assert metrics["verified_relative_residual"] is None
        if record.method == "tau_fu_cg_global":
            assert metrics["run_status"] in {
                "success",
                "iteration_limit",
                "time_limit",
                "oom",
                "numerical_error",
            }
            assert metrics["recovery_verdict"] in {
                "recovered",
                "residual_only",
                "solver_cap",
                None,
            }
            residual = metrics["verified_relative_residual"]
            increment = metrics["increment_relative_error"]
            relative_p = metrics["relative_p_error"]
            rho = metrics["test_loss_ratio"]
            assert residual is None or increment is None or residual != increment
            assert increment is None or relative_p is None or increment != relative_p
            assert rho is None or relative_p is None or rho != relative_p
            assert record.config["include_dense"] is False
            assert record.config["ridge_mode"] == "paper"
            assert record.config["protocol"] == "paper_squared_logit"
            assert record.config["stage"] == 3
    rows = [json.loads(line) for line in result.jsonl_path.read_text().splitlines()]
    assert len(rows) == 3
    assert result.csv_path.is_file()
    assert "NaN" not in result.jsonl_path.read_text()
    if before is None:
        assert not central.exists()
    else:
        assert central.read_text(encoding="utf-8") == before


def test_output_dir_is_not_clobbered(tmp_path: Path) -> None:
    config = _tiny_config(tmp_path)
    config.output_dir.mkdir()
    sentinel = config.output_dir / "keep.txt"
    sentinel.write_text("keep", encoding="utf-8")
    with pytest.raises(FileExistsError):
        run_gpu_teacher_recovery(config)
    assert sentinel.read_text(encoding="utf-8") == "keep"


def test_cuda_missing_fails_before_creating_outputs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    config = _tiny_config(tmp_path, device="cuda")
    with pytest.raises(RuntimeError, match="CUDA"):
        run_gpu_teacher_recovery(config)
    assert not config.output_dir.exists()


def test_paper_protocol_defaults() -> None:
    config = TeacherRecoveryConfig(output_dir=Path("unused"))
    assert config.train_size == 4096
    assert config.test_size == 2048
    assert config.sequence_length == 8
    assert config.embedding_dim == 512
    assert config.ridge == 1e-8
    assert config.ridge_mode == "paper"
    assert config.pretrain_steps == 300
    assert config.include_dense is False
    assert config.dtype == "float32"
    assert config.seed == 0
    assert config.protocol == "paper_squared_logit"
