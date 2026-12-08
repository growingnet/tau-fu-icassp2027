"""Run canonical softmax/KL recovery experiments used by the paper."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from tau_fu.experiments import SoftmaxRecoveryConfig, run_softmax_recovery
from tau_fu.results import ExperimentRecord, append_jsonl, write_csv


@dataclass(frozen=True)
class SoftmaxRunSpec:
    teacher_scale: float
    output_dir: Path


CANONICAL_RUNS = (
    SoftmaxRunSpec(
        teacher_scale=5.0,
        output_dir=Path("results/run_012_softmax_scale5_extra_wide_grid"),
    ),
    SoftmaxRunSpec(
        teacher_scale=10.0,
        output_dir=Path("results/run_013_softmax_scale10_extra_wide_grid"),
    ),
)


def _run_spec(spec: SoftmaxRunSpec, seeds: Sequence[int]) -> None:
    records: list[ExperimentRecord] = []
    jsonl_path = spec.output_dir / "experiments.jsonl"
    jsonl_path.unlink(missing_ok=True)

    for seed in seeds:
        config = SoftmaxRecoveryConfig(
            seed=seed,
            output_dir=str(spec.output_dir),
            teacher_scale=spec.teacher_scale,
        )
        seed_records = run_softmax_recovery(config)
        for record in seed_records:
            append_jsonl(jsonl_path, record)
        records.extend(seed_records)

    write_csv(spec.output_dir / "experiments_latest.csv", records)
    print(f"wrote {len(records)} records to {spec.output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    args = parser.parse_args()

    for spec in CANONICAL_RUNS:
        _run_spec(spec, args.seeds)


if __name__ == "__main__":
    main()
