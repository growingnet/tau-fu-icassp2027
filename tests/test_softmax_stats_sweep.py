from pathlib import Path

from tau_fu.softmax_stats_sweep import STATS_SIZES, stats_config, stats_output_dir


def test_softmax_stats_suite_matches_summarize_paths() -> None:
    assert STATS_SIZES == (64, 128, 256, 512, 1024)
    for stats_size in STATS_SIZES:
        output_dir = stats_output_dir(stats_size)
        assert output_dir == Path(f"results/run_014_softmax_stats_{stats_size}")
        config = stats_config(stats_size=stats_size, seed=0)
        assert config.teacher_scale == 5.0
        assert config.stats_size == stats_size
        assert config.output_dir == str(output_dir)
