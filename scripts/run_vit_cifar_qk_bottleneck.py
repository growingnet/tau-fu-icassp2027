"""Train CIFAR-10 TinyViT after k=1 pretrain; freeze trunk, train Q/K and head."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from tau_fu.results import ExperimentRecord, append_jsonl, write_csv
from tau_fu.robustness_sweep import prepare_run_jsonl
from tau_fu.vit_experiments import (
    K_BUDGET_CHECKPOINTS,
    QK_BOTTLENECK_OUTPUT_DIR,
    QK_BOTTLENECK_RANKS,
    cifar_qk_bottleneck_config,
    run_k_budget_diagnostic,
)
from tau_fu.wandb_run import finish_wandb, log_record, start_wandb


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--root", type=Path, default=Path.home() / "datasets")
    parser.add_argument("--output-dir", type=Path, default=Path(QK_BOTTLENECK_OUTPUT_DIR))
    parser.add_argument(
        "--checkpoints",
        type=int,
        nargs="+",
        default=list(K_BUDGET_CHECKPOINTS),
    )
    parser.add_argument("--ranks", type=int, nargs="+", default=list(QK_BOTTLENECK_RANKS))
    parser.add_argument("--pretrain-steps", type=int, default=None)
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--wandb-project", default="tau-fu")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    output_dir = args.output_dir
    jsonl_path = prepare_run_jsonl(output_dir)
    run = start_wandb(
        enabled=args.wandb,
        project=args.wandb_project,
        config={
            "output_dir": str(output_dir),
            "seeds": ",".join(str(seed) for seed in args.seeds),
            "checkpoints": ",".join(str(step) for step in args.checkpoints),
            "freeze_non_qk": True,
            "keep_head_trainable": True,
            "ranks": ",".join(str(rank) for rank in args.ranks),
        },
        name=output_dir.name,
        group="vit_qk_bottleneck",
    )
    records: list[ExperimentRecord] = []
    for seed in args.seeds:
        print(f"vit_cifar10_qk_bottleneck seed={seed}", flush=True)
        config = cifar_qk_bottleneck_config(seed=seed, data_root=args.root, output_dir=output_dir)
        if args.pretrain_steps is not None:
            config = replace(config, pretrain_steps=args.pretrain_steps)
        seed_records = run_k_budget_diagnostic(
            config,
            ranks=tuple(args.ranks),
            checkpoints=tuple(args.checkpoints),
        )
        for record in seed_records:
            append_jsonl(jsonl_path, record)
            log_record(
                run,
                experiment=record.experiment,
                method=record.method,
                seed=record.seed,
                metrics=record.metrics,
            )
        records.extend(seed_records)
    write_csv(output_dir / "experiments_latest.csv", records)
    finish_wandb(run)
    print(f"wrote {len(records)} records to {output_dir}")


if __name__ == "__main__":
    main()
