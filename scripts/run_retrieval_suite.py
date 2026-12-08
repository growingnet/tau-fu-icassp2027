"""Run direct query/key retrieval attention-label growth experiments."""

from __future__ import annotations

import argparse
from pathlib import Path

from tau_fu.experiments import RetrievalConfig, run_retrieval_attention
from tau_fu.results import ExperimentRecord, append_jsonl, write_csv


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--train-size", type=int, default=1024)
    parser.add_argument("--test-size", type=int, default=512)
    parser.add_argument("--sequence-length", type=int, default=8)
    parser.add_argument("--embedding-dim", type=int, default=16)
    parser.add_argument("--initial-rank", type=int, default=1)
    parser.add_argument("--final-rank", type=int, default=16)
    parser.add_argument("--stats-size", type=int, default=512)
    parser.add_argument("--pretrain-steps", type=int, default=200)
    parser.add_argument("--finetune-steps", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=3e-2)
    parser.add_argument("--finetune-learning-rate", type=float, default=3e-3)
    parser.add_argument("--noise-scale", type=float, default=0.05)
    parser.add_argument("--target-smoothing", type=float, default=0.02)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("results/run_026_retrieval_attention")
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    jsonl_path = args.output_dir / "experiments.jsonl"
    jsonl_path.unlink(missing_ok=True)
    records: list[ExperimentRecord] = []

    for seed in args.seeds:
        print(f"retrieval seed={seed}", flush=True)
        config = RetrievalConfig(
            seed=seed,
            train_size=args.train_size,
            test_size=args.test_size,
            sequence_length=args.sequence_length,
            embedding_dim=args.embedding_dim,
            initial_rank=args.initial_rank,
            final_rank=args.final_rank,
            stats_size=args.stats_size,
            pretrain_steps=args.pretrain_steps,
            finetune_steps=args.finetune_steps,
            learning_rate=args.learning_rate,
            finetune_learning_rate=args.finetune_learning_rate,
            noise_scale=args.noise_scale,
            target_smoothing=args.target_smoothing,
            output_dir=str(args.output_dir),
        )
        seed_records = run_retrieval_attention(config)
        for record in seed_records:
            append_jsonl(jsonl_path, record)
        records.extend(seed_records)

    write_csv(args.output_dir / "experiments_latest.csv", records)
    print(f"wrote {len(records)} records to {args.output_dir}")


if __name__ == "__main__":
    main()
