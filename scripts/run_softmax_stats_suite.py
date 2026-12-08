"""Run softmax/KL stats-size recovery experiments used by the paper."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from tau_fu.experiments import run_softmax_recovery
from tau_fu.results import ExperimentRecord, append_jsonl, write_csv
from tau_fu.softmax_stats_sweep import STATS_SIZES, stats_config, stats_output_dir


def _run_stats_size(stats_size: int, seeds: Sequence[int]) -> None:
    records: list[ExperimentRecord] = []
    output_dir = stats_output_dir(stats_size)
    jsonl_path = output_dir / "experiments.jsonl"
    jsonl_path.unlink(missing_ok=True)

    for seed in seeds:
        config = stats_config(stats_size=stats_size, seed=seed)
        seed_records = run_softmax_recovery(config)
        for record in seed_records:
            append_jsonl(jsonl_path, record)
        records.extend(seed_records)

    write_csv(output_dir / "experiments_latest.csv", records)
    print(f"wrote {len(records)} records to {output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    args = parser.parse_args()

    for stats_size in STATS_SIZES:
        _run_stats_size(stats_size, args.seeds)


if __name__ == "__main__":
    main()
