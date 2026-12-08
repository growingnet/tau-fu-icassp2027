from pathlib import Path

from tau_fu.results import central_run_jsonl_paths, cg_scalability_csv_paths, robustness_csv_path


def test_robustness_csv_path_prefers_overnight(tmp_path: Path) -> None:
    overnight = tmp_path / "run_020_softmax_robustness_overnight" / "experiments_latest.csv"
    smoke = tmp_path / "run_020_softmax_robustness_smoke" / "experiments_latest.csv"
    overnight.parent.mkdir(parents=True)
    smoke.parent.mkdir(parents=True)
    overnight.write_text("overnight\n", encoding="utf-8")
    smoke.write_text("smoke\n", encoding="utf-8")
    assert robustness_csv_path(tmp_path) == overnight


def test_robustness_csv_path_falls_back_to_smoke(tmp_path: Path) -> None:
    smoke = tmp_path / "run_020_softmax_robustness_smoke" / "experiments_latest.csv"
    smoke.parent.mkdir(parents=True)
    smoke.write_text("smoke\n", encoding="utf-8")
    assert robustness_csv_path(tmp_path) == smoke


def test_central_jsonl_skips_overnight_merge_and_shards(tmp_path: Path) -> None:
    smoke = tmp_path / "run_020_softmax_robustness_smoke" / "experiments.jsonl"
    overnight = tmp_path / "run_020_softmax_robustness_overnight" / "experiments.jsonl"
    shard = tmp_path / "run_020_softmax_robustness_overnight" / "shard_00" / "experiments.jsonl"
    recovery = tmp_path / "run_005_recovery_full_stats" / "experiments.jsonl"
    for path in (smoke, overnight, shard, recovery):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}\n", encoding="utf-8")
    paths = central_run_jsonl_paths(tmp_path)
    assert recovery in paths
    assert smoke in paths
    assert overnight not in paths
    assert shard not in paths


def test_cg_scalability_csv_paths_include_canonical_and_wide(tmp_path: Path) -> None:
    canonical = tmp_path / "run_025_cg_scalability" / "experiments_latest.csv"
    wide = tmp_path / "run_025_cg_scalability_wide" / "experiments_latest.csv"
    canonical.parent.mkdir(parents=True)
    wide.parent.mkdir(parents=True)
    canonical.write_text("canonical\n", encoding="utf-8")
    assert cg_scalability_csv_paths(tmp_path) == [canonical]
    wide.write_text("wide\n", encoding="utf-8")
    assert cg_scalability_csv_paths(tmp_path) == [canonical, wide]


def test_summarize_and_plot_scripts_read_overnight_robustness() -> None:
    summarize = Path("scripts/summarize_results.py").read_text(encoding="utf-8")
    plot = Path("scripts/plot_paper_results.py").read_text(encoding="utf-8")
    assert "run_020_softmax_robustness_overnight" in summarize
    assert "run_020_softmax_robustness_overnight" in plot
    assert "run_030_vit_cifar10" in summarize
    assert "run_032_vit_cifar10_k_budget" in summarize
