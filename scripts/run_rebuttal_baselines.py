#!/usr/bin/env python3
"""Run Package 1 rebuttal baselines (Gesmundo-Maile, separate TINY, and full timings)."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from tau_fu.rebuttal_baselines import (
    RebuttalCpuConfig,
    run_rebuttal_cpu_seed,
    run_rebuttal_gpu_width_suite,
)
from tau_fu.results import ExperimentRecord, append_jsonl, write_csv


def _metric_float(record: ExperimentRecord, key: str) -> float:
    value = record.metrics[key]
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        msg = f"Expected numeric metric {key!r}, got {value!r}."
        raise TypeError(msg)
    return float(value)


def _metric_int(record: ExperimentRecord, key: str) -> int:
    value = record.metrics[key]
    if not isinstance(value, int) or isinstance(value, bool):
        msg = f"Expected integer metric {key!r}, got {value!r}."
        raise TypeError(msg)
    return value


def _cfg_int(record: ExperimentRecord, key: str) -> int:
    value = record.config[key]
    if not isinstance(value, int) or isinstance(value, bool):
        msg = f"Expected integer config {key!r}, got {value!r}."
        raise TypeError(msg)
    return value


def _cfg_float(record: ExperimentRecord, key: str) -> float:
    value = record.config[key]
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        msg = f"Expected numeric config {key!r}, got {value!r}."
        raise TypeError(msg)
    return float(value)


def _fmt_mean_std(values: list[float]) -> str:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 1:
        return f"{arr[0]:.3e}"
    return f"{np.mean(arr):.3e} +/- {np.std(arr, ddof=1):.3e}"


def write_summary(output_dir: Path, records: list[ExperimentRecord]) -> None:
    """Write a concise human-readable markdown summary inside ``output_dir``."""

    lines: list[str] = ["# Rebuttal Baselines & Timing Summary", ""]

    sq_rows = [r for r in records if r.experiment == "rebuttal_baselines_squared_logit"]
    if sq_rows:
        lines.extend(
            [
                "## One-Shot & Timing (squared_logit)",
                "",
                "| e | Method | Test Loss Ratio | Rel-P Error | Stats (s) | Solve (s) | "
                "SVD (s) | Total (s) |",
                "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        grouped_sq: dict[tuple[int, str], list[ExperimentRecord]] = defaultdict(list)
        for row in sq_rows:
            grouped_sq[(_cfg_int(row, "embedding_dim"), row.method)].append(row)
        for (emb_dim, method), grp in grouped_sq.items():
            ratio = _fmt_mean_std([_metric_float(r, "test_loss_ratio") for r in grp])
            rel_p = _fmt_mean_std([_metric_float(r, "relative_p_error") for r in grp])
            stats_s = _fmt_mean_std([_metric_float(r, "stats_seconds") for r in grp])
            solve_s = _fmt_mean_std([_metric_float(r, "solve_seconds") for r in grp])
            real_s = _fmt_mean_std([_metric_float(r, "realization_seconds") for r in grp])
            tot_s = _fmt_mean_std([_metric_float(r, "total_growth_seconds") for r in grp])
            lines.append(
                f"| {emb_dim} | `{method}` | {ratio} | {rel_p} | {stats_s} | {solve_s} | "
                f"{real_s} | {tot_s} |"
            )
        lines.append("")

    kl_rows = [r for r in records if r.experiment == "rebuttal_baselines_softmax_kl"]
    if kl_rows:
        lines.extend(
            [
                "## One-Shot & Timing (softmax_kl)",
                "",
                "| e | Scale | Method | Test Loss Ratio | Rel-P Error | Stats (s) | Solve (s) | "
                "SVD (s) | Total (s) |",
                "| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        grouped_kl: dict[tuple[int, float, str], list[ExperimentRecord]] = defaultdict(list)
        for row in kl_rows:
            key = (_cfg_int(row, "embedding_dim"), _cfg_float(row, "teacher_scale_kl"), row.method)
            grouped_kl[key].append(row)
        for (emb_dim, scale, method), grp in grouped_kl.items():
            ratio = _fmt_mean_std([_metric_float(r, "test_loss_ratio") for r in grp])
            rel_p = _fmt_mean_std([_metric_float(r, "relative_p_error") for r in grp])
            stats_s = _fmt_mean_std([_metric_float(r, "stats_seconds") for r in grp])
            solve_s = _fmt_mean_std([_metric_float(r, "solve_seconds") for r in grp])
            real_s = _fmt_mean_std([_metric_float(r, "realization_seconds") for r in grp])
            tot_s = _fmt_mean_std([_metric_float(r, "total_growth_seconds") for r in grp])
            lines.append(
                f"| {emb_dim} | {scale:g} | `{method}` | {ratio} | {rel_p} | {stats_s} | "
                f"{solve_s} | {real_s} | {tot_s} |"
            )
        lines.append("")

    sq_traj = [r for r in records if r.experiment == "rebuttal_baselines_squared_logit_traj"]
    if sq_traj:
        lines.extend(
            [
                "## Gesmundo-Maile Function-Preserving + Factor-Space Adam (squared_logit)",
                "",
                "| e | Method | Step | Window Evals | Test Loss Ratio | Rel-P Error | "
                "Elapsed (s) |",
                "| ---: | --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        grouped_sq_traj: dict[tuple[int, str, int], list[ExperimentRecord]] = defaultdict(list)
        for row in sq_traj:
            grouped_sq_traj[
                (_cfg_int(row, "embedding_dim"), row.method, _metric_int(row, "step"))
            ].append(row)
        for (emb_dim, method, step), grp in sorted(grouped_sq_traj.items()):
            evals = _metric_int(grp[0], "window_evaluations")
            ratio = _fmt_mean_std([_metric_float(r, "test_loss_ratio") for r in grp])
            rel_p = _fmt_mean_std([_metric_float(r, "relative_p_error") for r in grp])
            elap = _fmt_mean_std([_metric_float(r, "elapsed_seconds") for r in grp])
            lines.append(
                f"| {emb_dim} | `{method}` | {step} | {evals} | {ratio} | {rel_p} | {elap} |"
            )
        lines.append("")

    kl_traj = [r for r in records if r.experiment == "rebuttal_baselines_softmax_kl_traj"]
    if kl_traj:
        lines.extend(
            [
                "## Gesmundo-Maile Function-Preserving + Factor-Space Adam (softmax_kl)",
                "",
                "| e | Scale | Method | Step | Window Evals | Test Loss Ratio | Rel-P Error | "
                "Elapsed (s) |",
                "| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        grouped_kl_traj: dict[tuple[int, float, str, int], list[ExperimentRecord]] = defaultdict(
            list
        )
        for row in kl_traj:
            grouped_kl_traj[
                (
                    _cfg_int(row, "embedding_dim"),
                    _cfg_float(row, "teacher_scale_kl"),
                    row.method,
                    _metric_int(row, "step"),
                )
            ].append(row)
        for (emb_dim, scale, method, step), grp in sorted(grouped_kl_traj.items()):
            evals = _metric_int(grp[0], "window_evaluations")
            ratio = _fmt_mean_std([_metric_float(r, "test_loss_ratio") for r in grp])
            rel_p = _fmt_mean_std([_metric_float(r, "relative_p_error") for r in grp])
            elap = _fmt_mean_std([_metric_float(r, "elapsed_seconds") for r in grp])
            lines.append(
                f"| {emb_dim} | {scale:g} | `{method}` | {step} | {evals} | {ratio} | "
                f"{rel_p} | {elap} |"
            )
        lines.append("")

    gpu_records = [r for r in records if r.experiment == "rebuttal_timing_gpu_width"]
    if gpu_records:
        lines.extend(
            [
                "## GPU Width Ladder Timing Breakdown",
                "",
                "| Case | Method | Test Loss Ratio | Rel-P Error | Stats (s) | Solve (s) | "
                "SVD (s) | Total (s) |",
                "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        grouped_gpu: dict[tuple[str, str], list[ExperimentRecord]] = defaultdict(list)
        for row in gpu_records:
            grouped_gpu[(str(row.config["case"]), row.method)].append(row)
        for (case_name, method), grp in grouped_gpu.items():
            ratio = _fmt_mean_std([_metric_float(r, "test_loss_ratio") for r in grp])
            rel_p = _fmt_mean_std([_metric_float(r, "relative_p_error") for r in grp])
            stats_s = _fmt_mean_std([_metric_float(r, "stats_seconds") for r in grp])
            solve_s = _fmt_mean_std([_metric_float(r, "solve_seconds") for r in grp])
            real_s = _fmt_mean_std([_metric_float(r, "realization_seconds") for r in grp])
            tot_s = _fmt_mean_std([_metric_float(r, "total_growth_seconds") for r in grp])
            lines.append(
                f"| `{case_name}` | `{method}` | {ratio} | {rel_p} | {stats_s} | "
                f"{solve_s} | {real_s} | {tot_s} |"
            )
        lines.append("")

    (output_dir / "rebuttal_baselines_summary.md").write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for Package 1 rebuttal baselines."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--suite",
        choices=("cpu", "gpu-width", "smoke"),
        default="cpu",
        help="Which rebuttal suite to run.",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/run_rebuttal_baselines"),
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args(argv)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = args.output_dir / "experiments.jsonl"
    if jsonl_path.exists():
        jsonl_path.unlink()

    records: list[ExperimentRecord] = []
    if args.suite == "smoke":
        cfg = RebuttalCpuConfig(
            seed=args.seeds[0],
            train_size=256,
            test_size=128,
            stats_size_softmax=64,
            pretrain_steps_sq=40,
            pretrain_steps_kl=40,
            gesmundo_checkpoints=(0, 10, 25),
        )
        records.extend(run_rebuttal_cpu_seed(cfg))
    elif args.suite == "cpu":
        for seed in args.seeds:
            records.extend(
                run_rebuttal_cpu_seed(
                    RebuttalCpuConfig(
                        seed=seed, embedding_dim=24, teacher_scale_kl=5.0, run_squared=True
                    )
                )
            )
            records.extend(
                run_rebuttal_cpu_seed(
                    RebuttalCpuConfig(
                        seed=seed, embedding_dim=24, teacher_scale_kl=10.0, run_squared=False
                    )
                )
            )
            records.extend(
                run_rebuttal_cpu_seed(
                    RebuttalCpuConfig(
                        seed=seed, embedding_dim=64, teacher_scale_kl=5.0, run_squared=True
                    )
                )
            )
    else:
        records.extend(run_rebuttal_gpu_width_suite(seeds=args.seeds, device=args.device))

    for record in records:
        append_jsonl(jsonl_path, record)
    write_csv(args.output_dir / "experiments_latest.csv", records)
    write_summary(args.output_dir, records)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
