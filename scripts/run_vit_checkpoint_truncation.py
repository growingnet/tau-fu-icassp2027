#!/usr/bin/env python3
"""Run the 3-stage pretrained ViT-B/16 head-truncation & real-CE growth pilot."""

from __future__ import annotations

import argparse
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

from tau_fu.results import ExperimentRecord, append_jsonl, write_csv
from tau_fu.vit_checkpoint_truncation import (
    CheckpointTruncationConfig,
    run_checkpoint_truncation_pilot,
)


def _metric_float(record: ExperimentRecord, key: str) -> float:
    value = record.metrics[key]
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        msg = f"Expected numeric metric {key!r}, got {value!r}."
        raise TypeError(msg)
    return float(value)


def _optional_metric_floats(records: list[ExperimentRecord], key: str) -> list[float]:
    values: list[float] = []
    for record in records:
        value = record.metrics[key]
        if value is None:
            continue
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            msg = f"Expected numeric metric {key!r}, got {value!r}."
            raise TypeError(msg)
        values.append(float(value))
    return values


def _fmt_mean_std(values: list[float]) -> str:
    if not values:
        return "n/a"
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 1:
        return f"{arr[0]:.4f}"
    return f"{np.mean(arr):.4f} +/- {np.std(arr, ddof=1):.4f}"


def write_truncation_summary(output_dir: Path, records: list[ExperimentRecord]) -> None:
    """Write a readable markdown summary of screening and growth results."""

    lines: list[str] = ["# Pretrained ViT-B/16 Head-Truncation Pilot", ""]
    screen_rows = [r for r in records if r.experiment == "vit_truncation_screen"]
    if screen_rows:
        lines.extend(
            [
                "## Stage 1 Sensitivity Screen",
                "",
                "| Method | Layer | Head | Intact CE | Trunc CE | Delta CE |",
                "| --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in screen_rows:
            head = row.config.get("head_idx", "all")
            lines.append(
                f"| `{row.method}` | {row.config['layer_idx']} | {head} | "
                f"{_metric_float(row, 'intact_screen_ce'):.4f} | "
                f"{_metric_float(row, 'trunc_screen_ce'):.4f} | "
                f"{_metric_float(row, 'delta_screen_ce'):.4f} |"
            )
        lines.append("")

    growth_rows = [r for r in records if r.experiment != "vit_truncation_screen"]
    by_exp: dict[str, list[ExperimentRecord]] = defaultdict(list)
    for row in growth_rows:
        by_exp[row.experiment].append(row)

    for exp_name, exp_rows in by_exp.items():
        lines.extend(
            [
                f"## {exp_name}",
                "",
                (
                    f"Intact Val CE: {_metric_float(exp_rows[0], 'intact_val_ce'):.4f} "
                    f"(top-1 {_metric_float(exp_rows[0], 'intact_val_top1'):.4f}), "
                    f"Truncated Val CE: {_metric_float(exp_rows[0], 'trunc_val_ce'):.4f} "
                    f"(top-1 {_metric_float(exp_rows[0], 'trunc_val_top1'):.4f})"
                ),
                "",
                "| Method | Imm CE | Imm Recov | Align | Step100 CE | Step100 Top1 | Solve (s) |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        by_method: dict[str, list[ExperimentRecord]] = defaultdict(list)
        for row in exp_rows:
            by_method[row.method].append(row)
        for method, grp in by_method.items():
            imm_ce = _fmt_mean_std([_metric_float(r, "val_ce_immediate") for r in grp])
            imm_rec = _fmt_mean_std(_optional_metric_floats(grp, "ce_recovery_immediate"))
            align = _fmt_mean_std([_metric_float(r, "discarded_subspace_alignment") for r in grp])
            s100_ce = _fmt_mean_std([_metric_float(r, "val_ce_step100") for r in grp])
            s100_t1 = _fmt_mean_std([_metric_float(r, "val_top1_step100") for r in grp])
            solve_s = _fmt_mean_std([_metric_float(r, "solve_seconds") for r in grp])
            lines.append(
                f"| `{method}` | {imm_ce} | {imm_rec} | {align} | {s100_ce} | "
                f"{s100_t1} | {solve_s} |"
            )
        lines.append("")

    (output_dir / "vit_truncation_summary.md").write_text("\n".join(lines), encoding="utf-8")


def _flush_outputs(output_dir: Path, records: list[ExperimentRecord], message: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = output_dir / "experiments.jsonl"
    tmp_jsonl = output_dir / "experiments.jsonl.tmp"
    if tmp_jsonl.exists():
        tmp_jsonl.unlink()
    for record in records:
        append_jsonl(tmp_jsonl, record)
    tmp_jsonl.replace(jsonl_path)
    write_csv(output_dir / "experiments_latest.csv", records)
    write_truncation_summary(output_dir, records)
    print(f"[vit-trunc] {message} (records={len(records)})", flush=True)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for the ViT-B/16 checkpoint truncation pilot."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--imagenet-root",
        type=str,
        default=os.environ.get("IMAGENET_ROOT", ""),
        help="Path to ImageNet root containing train/ and val/.",
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--calib-images", type=int, default=256)
    parser.add_argument("--val-images", type=int, default=2000)
    parser.add_argument("--screen-images", type=int, default=128)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/run_vit_checkpoint_truncation"),
    )
    args = parser.parse_args(argv)

    if not args.imagenet_root:
        parser.error("--imagenet-root or IMAGENET_ROOT environment variable is required.")

    cfg = CheckpointTruncationConfig(
        imagenet_root=args.imagenet_root,
        device=args.device,
        seeds=tuple(args.seeds),
        calib_images=args.calib_images,
        val_images=args.val_images,
        screen_images=args.screen_images,
    )
    records = run_checkpoint_truncation_pilot(
        cfg,
        on_progress=lambda recs, msg: _flush_outputs(args.output_dir, recs, msg),
    )
    _flush_outputs(args.output_dir, records, "completed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
