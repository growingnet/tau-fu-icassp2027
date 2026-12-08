"""Run Stage A tiny-ViT growth on CIFAR-10."""

from __future__ import annotations

import argparse
from pathlib import Path

from tau_fu.results import ExperimentRecord, append_jsonl, write_csv
from tau_fu.robustness_sweep import prepare_run_jsonl
from tau_fu.vit_experiments import cifar_suite_config, run_vision_growth


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--root", type=Path, default=Path.home() / "datasets")
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    first = cifar_suite_config(seed=args.seeds[0], data_root=args.root, output_dir=args.output_dir)
    output_dir = Path(first.output_dir)
    jsonl_path = prepare_run_jsonl(output_dir)
    records: list[ExperimentRecord] = []
    for seed in args.seeds:
        print(f"vit_cifar10 seed={seed}", flush=True)
        config = cifar_suite_config(seed=seed, data_root=args.root, output_dir=output_dir)
        seed_records = run_vision_growth(config)
        for record in seed_records:
            append_jsonl(jsonl_path, record)
        records.extend(seed_records)
    write_csv(output_dir / "experiments_latest.csv", records)
    print(f"wrote {len(records)} records to {output_dir}")


if __name__ == "__main__":
    main()
