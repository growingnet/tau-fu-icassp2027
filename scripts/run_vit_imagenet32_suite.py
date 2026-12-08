"""Run Stage B tiny-ViT growth on ImageNet-32 / 100 classes."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from tau_fu.results import ExperimentRecord, append_jsonl, write_csv
from tau_fu.robustness_sweep import prepare_run_jsonl
from tau_fu.vit_experiments import (
    DEFAULT_IMAGENET_ROOT,
    DEFAULT_STAGE_A_DIR,
    imagenet32_suite_config,
    run_vision_growth,
    stage_a_k_gate_is_positive,
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument(
        "--imagenet-root",
        type=Path,
        default=Path(os.environ.get("IMAGENET_ROOT", DEFAULT_IMAGENET_ROOT)),
    )
    parser.add_argument("--stage-a-dir", type=Path, default=DEFAULT_STAGE_A_DIR)
    parser.add_argument("--force-stage-b", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if not args.force_stage_b and not stage_a_k_gate_is_positive(args.stage_a_dir):
        raise SystemExit(
            f"Stage A k-gate was negative in {args.stage_a_dir}; "
            "refusing Stage B. Pass --force-stage-b to override."
        )
    first = imagenet32_suite_config(
        seed=args.seeds[0],
        data_root=args.imagenet_root,
        output_dir=args.output_dir,
    )
    output_dir = Path(first.output_dir)
    jsonl_path = prepare_run_jsonl(output_dir)
    records: list[ExperimentRecord] = []
    for seed in args.seeds:
        print(f"vit_imagenet32 seed={seed}", flush=True)
        config = imagenet32_suite_config(
            seed=seed,
            data_root=args.imagenet_root,
            output_dir=output_dir,
        )
        seed_records = run_vision_growth(config)
        for record in seed_records:
            append_jsonl(jsonl_path, record)
        records.extend(seed_records)
    write_csv(output_dir / "experiments_latest.csv", records)
    print(f"wrote {len(records)} records to {output_dir}")


if __name__ == "__main__":
    main()
