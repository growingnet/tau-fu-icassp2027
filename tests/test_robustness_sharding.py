from pathlib import Path

from tau_fu.robustness_sweep import (
    PROFILES,
    _iter_jobs,
    _profile_specs,
    _shard_jobs,
    build_robustness_parser,
    prepare_run_jsonl,
    resolve_shard,
    robustness_output_dir,
)


def test_overnight_job_count_is_packed_not_full_factorial() -> None:
    """Packed overnight: 58 unique specs × 10 seeds × 3 Fisher sources × 2 norms = 3480."""
    profile = PROFILES["overnight"]
    specs = _profile_specs(profile, full_factorial=False)
    jobs = _iter_jobs(
        specs,
        seeds=profile.seeds,
        fisher_sources=("teacher", "student", "blend"),
        normalizations=("none", "trace"),
    )
    assert len(specs) == 58
    assert len(jobs) == 3480


def test_shard_jobs_partitions_without_overlap() -> None:
    jobs = [(index, 0, "teacher", "none") for index in range(10)]
    shard0 = _shard_jobs(jobs, shard_index=0, shard_count=4)
    shard1 = _shard_jobs(jobs, shard_index=1, shard_count=4)
    shard2 = _shard_jobs(jobs, shard_index=2, shard_count=4)
    shard3 = _shard_jobs(jobs, shard_index=3, shard_count=4)
    assert [job[0] for job in shard0] == [0, 4, 8]
    assert [job[0] for job in shard1] == [1, 5, 9]
    assert not set(shard0) & set(shard1)
    union = shard0 + shard1 + shard2 + shard3
    assert sorted(union) == sorted(jobs)
    assert len(union) == len(jobs)


def test_robustness_parser_shard_defaults_are_none() -> None:
    parser = build_robustness_parser()
    args = parser.parse_args([])
    assert args.shard_index is None
    assert args.shard_count is None


def test_resolve_shard_fills_from_slurm_env() -> None:
    index, count = resolve_shard(
        None, None, {"SLURM_ARRAY_TASK_ID": "7", "SLURM_ARRAY_TASK_COUNT": "32"}
    )
    assert (index, count) == (7, 32)


def test_resolve_shard_without_slurm_defaults_to_unsharded() -> None:
    assert resolve_shard(None, None, {}) == (0, 1)


def test_resolve_shard_explicit_values_win_over_slurm() -> None:
    index, count = resolve_shard(1, 4, {"SLURM_ARRAY_TASK_ID": "7", "SLURM_ARRAY_TASK_COUNT": "32"})
    assert (index, count) == (1, 4)


def test_sharded_output_dir_uses_two_digit_index(tmp_path: Path) -> None:
    output = robustness_output_dir("overnight", shard_index=3, shard_count=32)
    assert output == Path("results/run_020_softmax_robustness_overnight/shard_03")


def test_unsharded_output_dir_keeps_profile_root() -> None:
    output = robustness_output_dir("overnight", shard_index=0, shard_count=1)
    assert output == Path("results/run_020_softmax_robustness_overnight")


def test_prepare_run_jsonl_unlinks_only_output_dir_jsonl(tmp_path: Path) -> None:
    parent = tmp_path / "run"
    shard = parent / "shard_03"
    shard.mkdir(parents=True)
    parent_jsonl = parent / "experiments.jsonl"
    shard_jsonl = shard / "experiments.jsonl"
    parent_jsonl.write_text("{}\n")
    shard_jsonl.write_text("{}\n")

    result = prepare_run_jsonl(shard)

    assert result == shard_jsonl
    assert not shard_jsonl.exists()
    assert parent_jsonl.exists()
