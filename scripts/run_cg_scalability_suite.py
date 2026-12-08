"""Benchmark matrix-free CG scalability and diagonal preconditioning."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from tau_fu.data import make_synthetic_attention_data
from tau_fu.model import make_student
from tau_fu.results import ExperimentRecord, append_jsonl, write_csv
from tau_fu.solvers import compute_stats, h_operator_diagonal, solve_cg
from tau_fu.training import train_student
from tau_fu.wandb_run import finish_wandb, log_record, start_wandb


def _run_one(
    *,
    seed: int,
    embedding_dim: int,
    stats_size: int,
    sequence_length: int,
    teacher_rank: int,
    ridge: float,
    preconditioner: str,
) -> ExperimentRecord:
    rng = np.random.default_rng(seed)
    data = make_synthetic_attention_data(
        seed=seed,
        train_size=stats_size,
        test_size=128,
        sequence_length=sequence_length,
        embedding_dim=embedding_dim,
        teacher_rank=min(teacher_rank, embedding_dim),
    )
    initial = make_student(embedding_dim=embedding_dim, rank=1, rng=rng)
    pretrained = train_student(
        initial,
        data.x_train,
        data.logits_train,
        steps=80,
        batch_size=min(128, stats_size),
        learning_rate=3e-2,
        rng=rng,
    )
    stats = compute_stats(pretrained, data.x_train, data.logits_train)
    diagonal = h_operator_diagonal(stats, ridge)

    start = time.perf_counter()
    result = solve_cg(
        stats,
        ridge=ridge,
        preconditioner=preconditioner,
        tolerance=1e-8,
        max_iterations=20 * embedding_dim * embedding_dim,
    )
    elapsed = time.perf_counter() - start
    return ExperimentRecord(
        experiment="cg_scalability",
        method=f"cg_{preconditioner}",
        seed=seed,
        config={
            "embedding_dim": embedding_dim,
            "stats_size": stats_size,
            "sequence_length": sequence_length,
            "teacher_rank": min(teacher_rank, embedding_dim),
            "ridge": ridge,
            "preconditioner": preconditioner,
        },
        metrics={
            "iterations": result.iterations,
            "relative_residual": result.relative_residual,
            "elapsed_seconds": elapsed,
            "diagonal_min": float(np.min(diagonal)),
            "diagonal_max": float(np.max(diagonal)),
            "diagonal_condition_proxy": float(np.max(diagonal) / np.min(diagonal)),
        },
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--embedding-dims", type=int, nargs="+", default=[8, 16, 24, 32, 48])
    parser.add_argument("--stats-size", type=int, default=512)
    parser.add_argument("--sequence-length", type=int, default=8)
    parser.add_argument("--teacher-rank", type=int, default=8)
    parser.add_argument("--ridge", type=float, default=1e-8)
    parser.add_argument("--output-dir", type=Path, default=Path("results/run_025_cg_scalability"))
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--wandb-project", default="tau-fu")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    jsonl_path = args.output_dir / "experiments.jsonl"
    jsonl_path.unlink(missing_ok=True)
    run = start_wandb(
        enabled=args.wandb,
        project=args.wandb_project,
        config={
            "embedding_dims": ",".join(str(dim) for dim in args.embedding_dims),
            "seeds": ",".join(str(seed) for seed in args.seeds),
            "stats_size": args.stats_size,
            "output_dir": str(args.output_dir),
        },
        name=args.output_dir.name,
        group="cg_scalability",
    )
    records: list[ExperimentRecord] = []
    for embedding_dim in args.embedding_dims:
        for seed in args.seeds:
            for preconditioner in ("none", "diagonal"):
                print(
                    f"e={embedding_dim} seed={seed} preconditioner={preconditioner}",
                    flush=True,
                )
                record = _run_one(
                    seed=seed,
                    embedding_dim=embedding_dim,
                    stats_size=args.stats_size,
                    sequence_length=args.sequence_length,
                    teacher_rank=args.teacher_rank,
                    ridge=args.ridge,
                    preconditioner=preconditioner,
                )
                append_jsonl(jsonl_path, record)
                records.append(record)
                log_record(
                    run,
                    experiment=record.experiment,
                    method=record.method,
                    seed=record.seed,
                    metrics=record.metrics,
                )
    write_csv(args.output_dir / "experiments_latest.csv", records)
    finish_wandb(run)
    print(f"wrote {len(records)} records to {args.output_dir}")


if __name__ == "__main__":
    main()
