"""Softmax/KL stats-size sweep used by summarize_results and paper plots."""

from __future__ import annotations

from pathlib import Path

from tau_fu.experiments import SoftmaxRecoveryConfig

STATS_SIZES = (64, 128, 256, 512, 1024)


def stats_output_dir(stats_size: int) -> Path:
    return Path(f"results/run_014_softmax_stats_{stats_size}")


def stats_config(*, stats_size: int, seed: int) -> SoftmaxRecoveryConfig:
    output_dir = stats_output_dir(stats_size)
    return SoftmaxRecoveryConfig(
        seed=seed,
        teacher_scale=5.0,
        stats_size=stats_size,
        output_dir=str(output_dir),
    )
