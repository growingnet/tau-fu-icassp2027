"""Run post-growth fine-tuning and append-only hybrid softmax experiments."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from tau_fu.experiments import SoftmaxRecoveryConfig, run_softmax_recovery
from tau_fu.results import ExperimentRecord, append_jsonl, write_csv


@dataclass(frozen=True)
class FinetuneRunSpec:
    """One fine-tuning/append softmax configuration."""

    teacher_scale: float
    output_dir: Path


def _run_spec(
    *,
    spec: FinetuneRunSpec,
    seeds: Sequence[int],
    train_size: int,
    test_size: int,
    pretrain_steps: int,
    finetune_steps: int,
) -> list[ExperimentRecord]:
    records: list[ExperimentRecord] = []
    jsonl_path = spec.output_dir / "experiments.jsonl"
    jsonl_path.unlink(missing_ok=True)

    for seed in seeds:
        config = SoftmaxRecoveryConfig(
            seed=seed,
            train_size=train_size,
            test_size=test_size,
            teacher_scale=spec.teacher_scale,
            pretrain_steps=pretrain_steps,
            stats_size=min(512, train_size),
            include_hybrid_append=True,
            include_finetune=True,
            finetune_steps=finetune_steps,
            hybrid_lambda_normalization="trace",
            output_dir=str(spec.output_dir),
        )
        seed_records = run_softmax_recovery(config)
        for record in seed_records:
            append_jsonl(jsonl_path, record)
        records.extend(seed_records)

    write_csv(spec.output_dir / "experiments_latest.csv", records)
    print(f"wrote {len(records)} records to {spec.output_dir}")
    return records


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--train-size", type=int, default=1024)
    parser.add_argument("--test-size", type=int, default=512)
    parser.add_argument("--pretrain-steps", type=int, default=150)
    parser.add_argument("--finetune-steps", type=int, default=120)
    parser.add_argument("--output-prefix", type=Path, default=Path("results"))
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    specs = [
        FinetuneRunSpec(
            teacher_scale=5.0,
            output_dir=args.output_prefix / "run_021_softmax_finetune_append_scale5",
        ),
        FinetuneRunSpec(
            teacher_scale=10.0,
            output_dir=args.output_prefix / "run_022_softmax_finetune_append_scale10",
        ),
    ]
    for spec in specs:
        _run_spec(
            spec=spec,
            seeds=args.seeds,
            train_size=args.train_size,
            test_size=args.test_size,
            pretrain_steps=args.pretrain_steps,
            finetune_steps=args.finetune_steps,
        )


if __name__ == "__main__":
    main()
