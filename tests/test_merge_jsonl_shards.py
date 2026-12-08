from pathlib import Path

import pytest

from tau_fu.results import ExperimentRecord, append_jsonl, merge_jsonl_shards


def _write_job(parent: Path, shard_index: int, method: str, seed: int) -> None:
    record = ExperimentRecord(
        experiment="softmax_recovery",
        method=method,
        seed=seed,
        config={
            "teacher_scale": 5.0,
            "temperature": 1.0,
            "sequence_length": 8,
            "embedding_dim": 24,
            "teacher_rank": 8,
            "stats_size": 512,
            "fisher_source": "teacher",
            "hybrid_lambda_normalization": "none",
        },
        metrics={"ok": 1},
    )
    append_jsonl(parent / f"shard_{shard_index:02d}" / "experiments.jsonl", record)


def test_merge_jsonl_shards_concatenates_and_writes_csv(tmp_path: Path) -> None:
    parent = tmp_path / "run_020"
    _write_job(parent, 0, "a", 0)
    _write_job(parent, 1, "b", 1)
    count = merge_jsonl_shards(parent, expected_shard_count=2, expected_job_count=2)
    lines = (parent / "experiments.jsonl").read_text(encoding="utf-8").splitlines()
    assert count == 2
    assert len(lines) == 2
    assert (parent / "experiments_latest.csv").exists()


def test_merge_jsonl_shards_is_failure_closed_on_missing_shard(tmp_path: Path) -> None:
    parent = tmp_path / "run_020"
    _write_job(parent, 0, "a", 0)
    with pytest.raises((FileNotFoundError, ValueError)):
        merge_jsonl_shards(parent, expected_shard_count=2, expected_job_count=2)
    assert not (parent / "experiments.jsonl").exists()


def test_merge_jsonl_shards_stringifies_missing_shard_paths(tmp_path: Path) -> None:
    parent = tmp_path / "run_020"
    _write_job(parent, 0, "a", 0)
    missing = parent / "shard_01" / "experiments.jsonl"
    with pytest.raises(FileNotFoundError) as exc_info:
        merge_jsonl_shards(parent, expected_shard_count=2, expected_job_count=2)
    message = str(exc_info.value)
    assert str(missing) in message
    assert "PosixPath" not in message
    assert "WindowsPath" not in message


def test_merge_jsonl_shards_is_failure_closed_on_short_job_count(tmp_path: Path) -> None:
    parent = tmp_path / "run_020"
    _write_job(parent, 0, "a", 0)
    _write_job(parent, 1, "b", 1)
    with pytest.raises(ValueError, match="job"):
        merge_jsonl_shards(parent, expected_shard_count=2, expected_job_count=3480)
    assert not (parent / "experiments.jsonl").exists()


def test_merge_jsonl_shards_does_not_leave_parent_outputs_if_csv_write_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    parent = tmp_path / "run_020"
    _write_job(parent, 0, "a", 0)
    _write_job(parent, 1, "b", 1)

    def boom(_path: Path, _records: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr("tau_fu.results.write_csv", boom)
    with pytest.raises(OSError, match="disk full"):
        merge_jsonl_shards(parent, expected_shard_count=2, expected_job_count=2)
    assert not (parent / "experiments.jsonl").exists()
    assert not (parent / "experiments_latest.csv").exists()


def test_merge_jsonl_shards_keeps_existing_parent_outputs_if_csv_write_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    parent = tmp_path / "run_020"
    _write_job(parent, 0, "a", 0)
    _write_job(parent, 1, "b", 1)
    merge_jsonl_shards(parent, expected_shard_count=2, expected_job_count=2)
    original_jsonl = (parent / "experiments.jsonl").read_text(encoding="utf-8")
    original_csv = (parent / "experiments_latest.csv").read_text(encoding="utf-8")
    _write_job(parent, 0, "c", 2)

    def boom(_path: Path, _records: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr("tau_fu.results.write_csv", boom)
    with pytest.raises(OSError, match="disk full"):
        merge_jsonl_shards(parent, expected_shard_count=2)
    assert (parent / "experiments.jsonl").read_text(encoding="utf-8") == original_jsonl
    assert (parent / "experiments_latest.csv").read_text(encoding="utf-8") == original_csv
