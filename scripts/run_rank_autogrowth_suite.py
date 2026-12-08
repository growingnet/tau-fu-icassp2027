"""Run softmax/KL rank-budget and automatic growth-size experiments."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from tau_fu.experiments import SoftmaxRecoveryConfig, run_softmax_recovery
from tau_fu.results import ExperimentRecord, append_jsonl, write_csv


@dataclass(frozen=True)
class RankRunSpec:
    """One rank-budget run group."""

    teacher_scale: float
    output_dir: Path


def _run_spec(
    *,
    spec: RankRunSpec,
    seeds: Sequence[int],
    final_ranks: Sequence[int],
    train_size: int,
    test_size: int,
    pretrain_steps: int,
) -> None:
    records: list[ExperimentRecord] = []
    jsonl_path = spec.output_dir / "experiments.jsonl"
    jsonl_path.unlink(missing_ok=True)

    for final_rank in final_ranks:
        for seed in seeds:
            config = SoftmaxRecoveryConfig(
                seed=seed,
                train_size=train_size,
                test_size=test_size,
                teacher_rank=8,
                final_rank=final_rank,
                stats_size=min(512, train_size),
                pretrain_steps=pretrain_steps,
                teacher_scale=spec.teacher_scale,
                hybrid_lambda_normalization="trace",
                include_auto_rank=True,
                output_dir=str(spec.output_dir),
            )
            seed_records = run_softmax_recovery(config)
            for record in seed_records:
                append_jsonl(jsonl_path, record)
            records.extend(seed_records)

    write_csv(spec.output_dir / "experiments_latest.csv", records)
    print(f"wrote {len(records)} records to {spec.output_dir}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--final-ranks", type=int, nargs="+", default=[2, 4, 6, 8, 12, 16])
    parser.add_argument("--train-size", type=int, default=1024)
    parser.add_argument("--test-size", type=int, default=512)
    parser.add_argument("--pretrain-steps", type=int, default=150)
    parser.add_argument("--output-prefix", type=Path, default=Path("results"))
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    specs = [
        RankRunSpec(
            teacher_scale=5.0,
            output_dir=args.output_prefix / "run_023_softmax_rank_autogrowth_scale5",
        ),
        RankRunSpec(
            teacher_scale=10.0,
            output_dir=args.output_prefix / "run_024_softmax_rank_autogrowth_scale10",
        ),
    ]
    for spec in specs:
        _run_spec(
            spec=spec,
            seeds=args.seeds,
            final_ranks=args.final_ranks,
            train_size=args.train_size,
            test_size=args.test_size,
            pretrain_steps=args.pretrain_steps,
        )


if __name__ == "__main__":
    main()
