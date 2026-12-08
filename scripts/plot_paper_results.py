"""Generate Matplotlib figures from committed experiment CSV traces."""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast

import matplotlib

matplotlib.use("Agg", force=True)

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from tau_fu.data import make_synthetic_softmax_attention_data  # noqa: E402
from tau_fu.results import (  # noqa: E402
    OVERNIGHT_ROBUSTNESS_CSV,
    cg_scalability_csv_paths,
    robustness_csv_path,
)


@dataclass(frozen=True)
class Aggregate:
    mean: float
    std: float


@dataclass(frozen=True)
class PlotPalette:
    tau: str = "#b91c1c"
    tau_dark: str = "#7f1d1d"
    tau_light: str = "#ef4444"
    baseline: str = "#4b5563"
    fisher: str = "#2563eb"
    hybrid: str = "#059669"
    random: str = "#9ca3af"
    oracle: str = "#111827"
    grid: str = "#e5e7eb"


PALETTE = PlotPalette()
FIGSIZE_SINGLE = (5.6, 3.55)
FIGSIZE_TALL = (5.6, 5.45)
FIGSIZE_FISHER_STACK = (5.6, 8.0)
SAVE_DPI = 360


def _configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.labelsize": 8.5,
            "axes.titlesize": 9.5,
            "axes.titleweight": "bold",
            "legend.fontsize": 7.5,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": PALETTE.grid,
            "grid.linewidth": 0.7,
            "grid.alpha": 1.0,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def _mean_std(values: Sequence[float]) -> Aggregate:
    if not values:
        raise ValueError("cannot aggregate an empty value list")
    mean = sum(values) / len(values)
    if len(values) == 1:
        return Aggregate(mean=mean, std=0.0)
    variance = sum((value - mean) ** 2 for value in values) / (len(values) - 1)
    return Aggregate(mean=mean, std=math.sqrt(variance))


def _values_by_method(rows: Iterable[dict[str, str]], metric: str) -> dict[str, list[float]]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        value = row.get(metric, "")
        if value:
            grouped[row["method"]].append(float(value))
    return dict(grouped)


def _aggregate_by_method(rows: Iterable[dict[str, str]], metric: str) -> dict[str, Aggregate]:
    return {method: _mean_std(values) for method, values in _values_by_method(rows, metric).items()}


def _mean_metric_for_rows(rows: Iterable[dict[str, str]], metric: str) -> float:
    values = [float(row[metric]) for row in rows if row.get(metric, "")]
    return _mean_std(values).mean


def _mean_metric(results_dir: Path, run_name: str, metric: str, method: str) -> float:
    path = results_dir / run_name / "experiments_latest.csv"
    aggregates = _aggregate_by_method(_read_rows(path), metric)
    if method not in aggregates:
        raise KeyError(f"method {method!r} not found in {path}")
    return aggregates[method].mean


def _seed_offsets(count: int, width: float = 0.18) -> list[float]:
    if count <= 1:
        return [0.0] * count
    return np.linspace(-width / 2.0, width / 2.0, count).tolist()


def _set_log_ticks(ax: Axes, *, ymin: float, ymax: float) -> None:
    ax.set_yscale("log")
    ax.set_ylim(ymin, ymax)
    ax.grid(True, which="major", axis="y")
    ax.grid(True, which="minor", axis="y", linewidth=0.35, alpha=0.45)


def _save_figure(fig: Figure, output_dir: Path, stem: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / f"{stem}.png", dpi=SAVE_DPI, bbox_inches="tight")
    fig.savefig(output_dir / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_full_recovery(results_dir: Path, output_dir: Path) -> None:
    rows = _read_rows(results_dir / "run_005_recovery_full_stats" / "experiments_latest.csv")
    values_by_method = _values_by_method(rows, "metrics.test_loss_ratio")
    methods = [
        ("Random", "random_append", PALETTE.random),
        ("Gradient-C", "gradient_c_append", PALETTE.baseline),
        ("TAU-FU\nappend", "tau_fu_explicit_append", PALETTE.tau_light),
        ("TAU-FU\nglobal", "tau_fu_explicit_global", PALETTE.tau),
        ("TAU-FU\nCG", "tau_fu_cg_global", PALETTE.tau_dark),
    ]

    fig, ax = plt.subplots(figsize=FIGSIZE_SINGLE, layout="constrained")
    x = np.arange(len(methods), dtype=float)
    means = [max(_mean_std(values_by_method[method]).mean, 1e-15) for _, method, _ in methods]
    colors = [color for _, _, color in methods]

    ax.bar(x, means, width=0.68, color=colors, edgecolor="white", linewidth=0.8, zorder=2)
    for index, (_, method, color) in enumerate(methods):
        clipped = [max(value, 1e-15) for value in values_by_method[method]]
        offsets = _seed_offsets(len(clipped))
        ax.scatter(
            [x[index] + offset for offset in offsets],
            clipped,
            s=15,
            color="white",
            edgecolor=color,
            linewidth=0.9,
            zorder=3,
        )

    _set_log_ticks(ax, ymin=1e-15, ymax=2.0)
    ax.set_title("Rank-1 to rank-8 low-rank recovery")
    ax.set_ylabel("Immediate test loss ratio")
    ax.set_xticks(x)
    ax.set_xticklabels([label for label, _, _ in methods])
    ax.axhline(1.0, color="#6b7280", linestyle=":", linewidth=1.1)
    ax.text(
        0.02,
        0.93,
        "Dots: individual seeds",
        transform=ax.transAxes,
        color="#4b5563",
        fontsize=7.3,
    )
    _save_figure(fig, output_dir, "tau_fu_full_recovery")


def plot_rank_budget(results_dir: Path, output_dir: Path) -> None:
    final_ranks = [2, 4, 6, 8]
    methods = [
        ("Oracle SVD", "oracle_rank_svd", PALETTE.oracle, "--", "o"),
        ("Gradient-C", "gradient_c_append", PALETTE.baseline, ":", "^"),
        ("TAU-FU append", "tau_fu_explicit_append", PALETTE.tau_light, "-.", "D"),
        ("TAU-FU global", "tau_fu_explicit_global", PALETTE.tau, "-", "s"),
    ]

    fig, ax = plt.subplots(figsize=FIGSIZE_SINGLE, layout="constrained")
    for label, method, color, linestyle, marker in methods:
        means = [
            max(
                _mean_metric(
                    results_dir,
                    f"run_007_rank_{rank}",
                    "metrics.test_loss_ratio",
                    method,
                ),
                1e-15,
            )
            for rank in final_ranks
        ]
        ax.plot(
            final_ranks,
            means,
            label=label,
            color=color,
            linestyle=linestyle,
            marker=marker,
            markersize=4.8,
            linewidth=1.8,
        )

    _set_log_ticks(ax, ymin=1e-15, ymax=1.2)
    ax.set_title("Rank budget sweep")
    ax.set_xlabel("Final query/key rank")
    ax.set_ylabel("Immediate test loss ratio")
    ax.set_xticks(final_ranks)
    ax.legend(loc="lower left", frameon=False)
    _save_figure(fig, output_dir, "tau_fu_rank_budget")


def _plot_stats_panel(
    ax: Axes,
    *,
    title: str,
    stats_sizes: Sequence[int],
    results_dir: Path,
    run_pattern: str,
    metric: str,
    methods: Sequence[tuple[str, str, str, str]],
    ymin: float,
    ymax: float,
) -> None:
    for label, method, color, marker in methods:
        means = [
            max(
                _mean_metric(results_dir, run_pattern.format(size), metric, method),
                ymin,
            )
            for size in stats_sizes
        ]
        ax.plot(
            stats_sizes,
            means,
            label=label,
            color=color,
            marker=marker,
            markersize=4.6,
            linewidth=1.8,
        )
    ax.set_title(title)
    ax.set_xscale("log", base=2)
    ax.set_xticks(list(stats_sizes))
    ax.set_xticklabels([str(size) for size in stats_sizes])
    _set_log_ticks(ax, ymin=ymin, ymax=ymax)
    ax.legend(loc="best", frameon=False)


def plot_stats_sweeps(results_dir: Path, output_dir: Path) -> None:
    stats_sizes = [64, 128, 256, 512, 1024]
    fig, axes_obj = plt.subplots(2, 1, figsize=FIGSIZE_TALL, layout="constrained", sharex=True)
    axes = [cast(Axes, axis) for axis in np.ravel(axes_obj)]

    _plot_stats_panel(
        axes[0],
        title="Squared-logit recovery",
        stats_sizes=stats_sizes,
        results_dir=results_dir,
        run_pattern="run_006_stats_{}",
        metric="metrics.test_loss_ratio",
        methods=[
            ("Gradient-C", "gradient_c_append", PALETTE.baseline, "^"),
            ("TAU-FU global", "tau_fu_explicit_global", PALETTE.tau, "s"),
        ],
        ymin=1e-15,
        ymax=0.35,
    )
    _plot_stats_panel(
        axes[1],
        title="Softmax/KL distillation",
        stats_sizes=stats_sizes,
        results_dir=results_dir,
        run_pattern="run_014_softmax_stats_{}",
        metric="metrics.test_kl_ratio",
        methods=[
            ("Gradient-C", "gradient_c_append_grid", PALETTE.baseline, "^"),
            ("TAU-FU global", "tau_fu_explicit_global_grid", PALETTE.tau, "s"),
        ],
        ymin=0.035,
        ymax=0.30,
    )
    axes[0].set_ylabel("Test loss ratio")
    axes[1].set_ylabel("Test KL ratio")
    axes[1].set_xlabel("Samples used for growth statistics")
    _save_figure(fig, output_dir, "tau_fu_stats_sweep")


def plot_softmax_kl(results_dir: Path, output_dir: Path) -> None:
    runs = [
        ("Teacher logit\nscale = 5", "run_012_softmax_scale5_extra_wide_grid"),
        ("Teacher logit\nscale = 10", "run_013_softmax_scale10_extra_wide_grid"),
    ]
    methods = [
        ("Gradient-C", "gradient_c_append_grid", PALETTE.baseline),
        ("TAU-FU append", "tau_fu_explicit_append_grid", PALETTE.tau_light),
        ("TAU-FU global", "tau_fu_explicit_global_grid", PALETTE.tau),
        ("Target-Fisher", "tau_fu_target_fisher_global_grid", PALETTE.fisher),
        ("Hybrid best", "tau_fu_hybrid_fisher_best_global_grid", PALETTE.hybrid),
    ]

    fig, ax = plt.subplots(figsize=FIGSIZE_SINGLE, layout="constrained")
    group_x = np.arange(len(runs), dtype=float)
    bar_width = 0.15
    max_mean = 0.0

    for method_index, (label, method, color) in enumerate(methods):
        means: list[float] = []
        per_seed_values: list[list[float]] = []
        for _, run_name in runs:
            rows = _read_rows(results_dir / run_name / "experiments_latest.csv")
            values = _values_by_method(rows, "metrics.test_kl_ratio")[method]
            per_seed_values.append(values)
            mean = _mean_std(values).mean
            means.append(mean)
            max_mean = max(max_mean, mean)
        x = group_x + (method_index - (len(methods) - 1) / 2.0) * bar_width
        ax.bar(
            x,
            means,
            width=bar_width * 0.92,
            label=label,
            color=color,
            edgecolor="white",
            linewidth=0.8,
            zorder=2,
        )
        for group_index, values in enumerate(per_seed_values):
            offsets = _seed_offsets(len(values), width=bar_width * 0.45)
            ax.scatter(
                [x[group_index] + offset for offset in offsets],
                values,
                s=14,
                color="white",
                edgecolor=color,
                linewidth=0.8,
                zorder=3,
            )

    y_max = max(0.15, math.ceil(max_mean * 120.0) / 100.0)
    ax.set_ylim(0.0, y_max)
    ax.set_title("Softmax/KL attention distillation")
    ax.set_ylabel("Immediate test KL ratio")
    ax.set_xticks(group_x)
    ax.set_xticklabels([label for label, _ in runs])
    ax.grid(True, axis="y")
    ax.legend(loc="upper right", frameon=False)
    ax.text(
        0.02,
        0.91,
        "Random append is near 1.0 and omitted from this axis.",
        transform=ax.transAxes,
        color="#4b5563",
        fontsize=7.2,
    )
    _save_figure(fig, output_dir, "tau_fu_softmax_kl")


def plot_hybrid_fisher_sweep(results_dir: Path, output_dir: Path) -> None:
    runs = [
        ("scale 5", "run_012_softmax_scale5_extra_wide_grid", PALETTE.tau),
        ("scale 10", "run_013_softmax_scale10_extra_wide_grid", PALETTE.hybrid),
    ]
    fig, ax = plt.subplots(figsize=FIGSIZE_SINGLE, layout="constrained")

    for label, run_name, color in runs:
        rows = _read_rows(results_dir / run_name / "experiments_latest.csv")
        by_lambda: dict[float, list[dict[str, str]]] = defaultdict(list)
        for row in rows:
            if row["method"] == "tau_fu_hybrid_fisher_global_grid":
                by_lambda[float(row["metrics.fisher_lambda"])].append(row)
        lambdas = sorted(by_lambda)
        means = [
            _mean_metric_for_rows(by_lambda[fisher_lambda], "metrics.test_kl_ratio")
            for fisher_lambda in lambdas
        ]
        ax.plot(
            lambdas,
            means,
            label=f"hybrid {label}",
            color=color,
            marker="o",
            linewidth=1.8,
            markersize=4.6,
        )
        standard = _mean_metric(
            results_dir,
            run_name,
            "metrics.test_kl_ratio",
            "tau_fu_explicit_global_grid",
        )
        ax.axhline(standard, color=color, linestyle=":", linewidth=1.0, alpha=0.8)

    ax.set_xscale("log")
    ax.set_ylim(0.0, 0.10)
    ax.set_title("Hybrid Fisher interpolation")
    ax.set_xlabel(r"Fisher interpolation weight $\lambda$ in $H_0 + \lambda H_F$")
    ax.set_ylabel("Immediate test KL ratio")
    ax.grid(True, axis="both")
    ax.legend(loc="upper right", frameon=False)
    ax.text(
        0.02,
        0.92,
        "Dotted lines: standard TAU-FU global.",
        transform=ax.transAxes,
        color="#4b5563",
        fontsize=7.2,
    )
    _save_figure(fig, output_dir, "tau_fu_hybrid_fisher_sweep")


def _teacher_scale_statistics(teacher_scale: float) -> tuple[np.ndarray, np.ndarray]:
    max_probs: list[np.ndarray] = []
    entropies: list[np.ndarray] = []
    for seed in range(5):
        data = make_synthetic_softmax_attention_data(
            seed=seed,
            train_size=4096,
            test_size=1,
            sequence_length=8,
            embedding_dim=24,
            teacher_rank=8,
            teacher_scale=teacher_scale,
            temperature=1.0,
        )
        probs = data.probs_train.reshape(-1, data.probs_train.shape[-1])
        max_probs.append(np.max(probs, axis=-1))
        entropy = -np.sum(probs * np.log(np.clip(probs, 1e-300, 1.0)), axis=-1)
        entropies.append(entropy / math.log(probs.shape[-1]))
    return np.concatenate(max_probs), np.concatenate(entropies)


def plot_teacher_scale_distribution(output_dir: Path) -> None:
    fig, axes_obj = plt.subplots(1, 2, figsize=FIGSIZE_SINGLE, layout="constrained")
    axes = [cast(Axes, axis) for axis in np.ravel(axes_obj)]
    scales = [
        (5.0, PALETTE.tau),
        (10.0, PALETTE.hybrid),
    ]

    for teacher_scale, color in scales:
        max_probs, entropies = _teacher_scale_statistics(teacher_scale)
        label = f"scale {teacher_scale:g}"
        axes[0].hist(
            max_probs,
            bins=np.linspace(0.125, 1.0, 36).tolist(),
            histtype="step",
            density=True,
            linewidth=1.8,
            color=color,
            label=label,
        )
        axes[1].hist(
            entropies,
            bins=np.linspace(0.0, 1.0, 36).tolist(),
            histtype="step",
            density=True,
            linewidth=1.8,
            color=color,
            label=label,
        )

    axes[0].set_title("Teacher row max probability")
    axes[0].set_xlabel(r"$\max_j\,\mathrm{softmax}(L_*)_{ij}$")
    axes[0].set_ylabel("Density")
    axes[1].set_title("Teacher row normalized entropy")
    axes[1].set_xlabel(r"$H(a_i) / \log(s)$")
    axes[1].legend(loc="upper left", frameon=False)
    for ax in axes:
        ax.grid(True, axis="y")
    _save_figure(fig, output_dir, "tau_fu_teacher_scale_distribution")


def _fisher_hybrid_means(
    rows: Sequence[dict[str, str]],
    scale: float,
    sources: Sequence[str],
    normalizations: Sequence[str],
) -> dict[str, list[float]]:
    means_by_norm: dict[str, list[float]] = {}
    for normalization in normalizations:
        means_by_norm[normalization] = [
            _mean_metric_for_rows(
                [
                    row
                    for row in rows
                    if row["method"] == "tau_fu_hybrid_fisher_best_global_grid"
                    and float(row["config.teacher_scale"]) == scale
                    and row["config.fisher_source"] == source
                    and row["config.hybrid_lambda_normalization"] == normalization
                ],
                "metrics.test_kl_ratio",
            )
            for source in sources
        ]
    return means_by_norm


def _plot_fisher_source(
    rows: Sequence[dict[str, str]],
    output_dir: Path,
    *,
    stem: str,
    title: str,
    layout: Literal["vbar", "hbar"],
) -> None:
    sources = ["teacher", "blend", "student"]
    normalizations = ["none", "trace"]
    scale_values = sorted({float(row["config.teacher_scale"]) for row in rows})
    colors = {
        "none": PALETTE.fisher,
        "trace": PALETTE.hybrid,
    }
    sharex = layout == "vbar"
    sharey = layout == "hbar"
    fig, axes_obj = plt.subplots(
        len(scale_values),
        1,
        figsize=FIGSIZE_FISHER_STACK,
        layout="constrained",
        sharex=sharex,
        sharey=sharey,
    )
    axes = [cast(Axes, axis) for axis in np.ravel(axes_obj)]
    positions = np.arange(len(sources), dtype=float)
    bar_width = 0.36
    for ax, scale in zip(axes, scale_values, strict=True):
        ax.set_axisbelow(True)
        means_by_norm = _fisher_hybrid_means(rows, scale, sources, normalizations)
        for norm_index, normalization in enumerate(normalizations):
            offsets = positions + (norm_index - 0.5) * bar_width
            if layout == "vbar":
                ax.bar(
                    offsets,
                    means_by_norm[normalization],
                    width=bar_width * 0.9,
                    label=normalization,
                    color=colors[normalization],
                    edgecolor="white",
                    linewidth=0.8,
                    zorder=3,
                )
            else:
                ax.barh(
                    offsets,
                    means_by_norm[normalization],
                    height=bar_width * 0.9,
                    label=normalization,
                    color=colors[normalization],
                    edgecolor="white",
                    linewidth=0.8,
                    zorder=3,
                )
        tau_rows = [
            row
            for row in rows
            if row["method"] == "tau_fu_explicit_global_grid"
            and float(row["config.teacher_scale"]) == scale
        ]
        tau_mean = _mean_metric_for_rows(tau_rows, "metrics.test_kl_ratio")
        limit = 0.22 if scale <= 5.0 else 0.32
        if layout == "vbar":
            ax.axhline(tau_mean, color=PALETTE.tau, linestyle=":", linewidth=1.0, zorder=4)
            ax.set_xticks(positions)
            ax.set_xticklabels(sources)
            ax.set_ylim(0.0, limit)
            ax.grid(True, axis="y", which="major")
            ax.grid(False, axis="x")
        else:
            ax.axvline(tau_mean, color=PALETTE.tau, linestyle=":", linewidth=1.0, zorder=4)
            ax.set_yticks(positions)
            ax.set_yticklabels(sources)
            ax.set_xlim(0.0, limit)
            ax.grid(True, axis="x", which="major")
            ax.grid(False, axis="y")
        ax.set_title(f"scale {scale:g}")
    if layout == "hbar":
        axes[0].invert_yaxis()
    if layout == "vbar":
        axes[len(axes) // 2].set_ylabel("Immediate test KL ratio")
    else:
        axes[-1].set_xlabel("Immediate test KL ratio")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        title="lambda norm",
        loc="outside upper right",
        ncol=2,
        frameon=False,
    )
    fig.suptitle(title, fontweight="bold")
    _save_figure(fig, output_dir, stem)


def plot_fisher_source_smoke(results_dir: Path, output_dir: Path) -> None:
    path = robustness_csv_path(results_dir)
    if not path.exists():
        return
    overnight = path == results_dir / OVERNIGHT_ROBUSTNESS_CSV
    # Caption overnight vs smoke using run_020_softmax_robustness_overnight when present.

    rows = _read_rows(path)
    if overnight:
        _plot_fisher_source(
            rows,
            output_dir,
            stem="tau_fu_fisher_source_overnight",
            title="Fisher source and lambda normalization overnight",
            layout="vbar",
        )
        _plot_fisher_source(
            rows,
            output_dir,
            stem="tau_fu_fisher_source_overnight_hbar",
            title="Fisher source and lambda normalization overnight",
            layout="hbar",
        )
        return
    _plot_fisher_source(
        rows,
        output_dir,
        stem="tau_fu_fisher_source_smoke",
        title="Fisher source and lambda normalization smoke check",
        layout="vbar",
    )


def plot_finetune_append(results_dir: Path, output_dir: Path) -> None:
    runs = [
        ("scale 5", "run_021_softmax_finetune_append_scale5"),
        ("scale 10", "run_022_softmax_finetune_append_scale10"),
    ]
    if not all(
        (results_dir / run_name / "experiments_latest.csv").exists() for _, run_name in runs
    ):
        return

    methods = [
        ("No growth", "fixed_initial_finetuned", PALETTE.random),
        ("Gradient-C", "gradient_c_append_grid_finetuned", PALETTE.baseline),
        ("TAU-FU\nappend", "tau_fu_explicit_append_grid_finetuned", PALETTE.tau_light),
        ("TAU-FU\nglobal", "tau_fu_explicit_global_grid_finetuned", PALETTE.tau),
        ("Fisher", "tau_fu_target_fisher_global_grid_finetuned", PALETTE.fisher),
        ("Hybrid\nappend", "tau_fu_hybrid_fisher_best_append_grid_finetuned", "#10b981"),
        ("Hybrid\nglobal", "tau_fu_hybrid_fisher_best_global_grid_finetuned", PALETTE.hybrid),
    ]
    fig, axes_obj = plt.subplots(1, 2, figsize=FIGSIZE_SINGLE, layout="constrained", sharey=True)
    axes = [cast(Axes, axis) for axis in np.ravel(axes_obj)]
    for ax, (title, run_name) in zip(axes, runs, strict=True):
        rows = _read_rows(results_dir / run_name / "experiments_latest.csv")
        values_by_method = _values_by_method(rows, "metrics.test_kl_ratio")
        x = np.arange(len(methods), dtype=float)
        means = [max(_mean_std(values_by_method[method]).mean, 1e-9) for _, method, _ in methods]
        ax.bar(
            x,
            means,
            width=0.72,
            color=[color for _, _, color in methods],
            edgecolor="white",
            linewidth=0.8,
            zorder=3,
        )
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels([label for label, _, _ in methods], rotation=35, ha="right")
        ax.set_yscale("log")
        ax.set_axisbelow(True)
        ax.grid(False, which="both")
        ax.grid(True, axis="y", which="major", zorder=0)
    axes[0].set_ylabel("Test KL ratio after continuation")
    fig.suptitle("Post-growth fine-tuning", fontweight="bold")
    _save_figure(fig, output_dir, "tau_fu_finetune_append")


def plot_rank_autogrowth(results_dir: Path, output_dir: Path) -> None:
    runs = [
        ("scale 5", "run_023_softmax_rank_autogrowth_scale5"),
        ("scale 10", "run_024_softmax_rank_autogrowth_scale10"),
    ]
    if not all(
        (results_dir / run_name / "experiments_latest.csv").exists() for _, run_name in runs
    ):
        return

    fig, axes_obj = plt.subplots(2, 2, figsize=FIGSIZE_TALL, layout="constrained", sharex=True)
    axes = [cast(Axes, axis) for axis in np.ravel(axes_obj)]
    methods = [
        ("TAU-FU global", "tau_fu_explicit_global_grid", PALETTE.tau, "s"),
        ("Hybrid global", "tau_fu_hybrid_fisher_best_global_grid", PALETTE.hybrid, "o"),
        ("Hybrid auto 95", "tau_fu_hybrid_fisher_global_auto_energy_95_grid", "#10b981", "^"),
        ("Hybrid auto 99", "tau_fu_hybrid_fisher_global_auto_energy_99_grid", PALETTE.fisher, "D"),
    ]
    for column, (title, run_name) in enumerate(runs):
        rows = _read_rows(results_dir / run_name / "experiments_latest.csv")
        final_ranks = sorted({int(row["config.final_rank"]) for row in rows})
        loss_ax = axes[column]
        rank_ax = axes[column + 2]
        for label, method, color, marker in methods:
            means = []
            selected_ranks = []
            for final_rank in final_ranks:
                method_rows = [
                    row
                    for row in rows
                    if row["method"] == method and int(row["config.final_rank"]) == final_rank
                ]
                means.append(_mean_metric_for_rows(method_rows, "metrics.test_kl_ratio"))
                rank_values = [
                    float(row["metrics.selected_rank"])
                    for row in method_rows
                    if row.get("metrics.selected_rank", "")
                ]
                selected_ranks.append(
                    _mean_std(rank_values).mean if rank_values else float(final_rank)
                )
            loss_ax.plot(
                final_ranks,
                means,
                label=label,
                color=color,
                marker=marker,
                linewidth=1.7,
                markersize=4.4,
            )
            if "auto" in method:
                rank_ax.plot(
                    final_ranks,
                    selected_ranks,
                    label=label,
                    color=color,
                    marker=marker,
                    linewidth=1.7,
                    markersize=4.4,
                )
        loss_ax.set_title(title)
        loss_ax.set_yscale("log")
        loss_ax.grid(True, axis="both", which="both")
        rank_ax.grid(True, axis="both")
        rank_ax.set_xlabel("Maximum allowed final rank")
        rank_ax.set_ylabel("Selected final rank")
        rank_ax.set_xticks(final_ranks)
    axes[0].set_ylabel("Immediate test KL ratio")
    axes[2].set_ylabel("Selected final rank")
    axes[0].legend(loc="best", frameon=False)
    axes[2].legend(loc="best", frameon=False)
    fig.suptitle("Rank budget and automatic growth size", fontweight="bold")
    _save_figure(fig, output_dir, "tau_fu_rank_autogrowth")


def plot_cg_scalability(results_dir: Path, output_dir: Path) -> None:
    paths = cg_scalability_csv_paths(results_dir)
    if not paths:
        return

    rows: list[dict[str, str]] = []
    for path in paths:
        rows.extend(_read_rows(path))
    embedding_dims = sorted({int(row["config.embedding_dim"]) for row in rows})
    methods = [
        ("Plain CG", "cg_none", PALETTE.baseline, "o"),
        ("Diagonal PCG", "cg_diagonal", PALETTE.hybrid, "s"),
    ]
    fig, axes_obj = plt.subplots(1, 2, figsize=FIGSIZE_SINGLE, layout="constrained")
    axes = [cast(Axes, axis) for axis in np.ravel(axes_obj)]
    for label, method, color, marker in methods:
        iterations = []
        times = []
        for embedding_dim in embedding_dims:
            method_rows = [
                row
                for row in rows
                if row["method"] == method and int(row["config.embedding_dim"]) == embedding_dim
            ]
            iterations.append(_mean_metric_for_rows(method_rows, "metrics.iterations"))
            times.append(_mean_metric_for_rows(method_rows, "metrics.elapsed_seconds"))
        axes[0].plot(
            embedding_dims,
            iterations,
            label=label,
            color=color,
            marker=marker,
            linewidth=1.7,
            markersize=4.6,
        )
        axes[1].plot(
            embedding_dims,
            times,
            label=label,
            color=color,
            marker=marker,
            linewidth=1.7,
            markersize=4.6,
        )
    axes[0].set_ylabel("CG iterations")
    axes[1].set_ylabel("Solve time (s)")
    axes[1].set_yscale("log")
    for ax in axes:
        ax.set_xlabel("Embedding dimension")
        ax.grid(True, axis="both")
    axes[0].legend(loc="upper left", frameon=False)
    fig.suptitle("Matrix-free CG scalability", fontweight="bold")
    _save_figure(fig, output_dir, "tau_fu_cg_scalability")


def plot_retrieval_attention(results_dir: Path, output_dir: Path) -> None:
    path = results_dir / "run_026_retrieval_attention" / "experiments_latest.csv"
    if not path.exists():
        return

    rows = _read_rows(path)
    immediate_methods = [
        ("No growth", "fixed_initial", PALETTE.random),
        ("Random", "random_append", "#d1d5db"),
        ("Gradient-C", "gradient_c_append_grid", PALETTE.baseline),
        ("TAU-FU", "tau_fu_cg_global_grid", PALETTE.tau),
        ("Fisher", "tau_fu_target_fisher_global_grid", PALETTE.fisher),
        ("Hybrid", "tau_fu_hybrid_fisher_best_global_grid", PALETTE.hybrid),
    ]
    fig, axes_obj = plt.subplots(1, 2, figsize=FIGSIZE_SINGLE, layout="constrained")
    axes = [cast(Axes, axis) for axis in np.ravel(axes_obj)]

    values_by_method = _values_by_method(rows, "metrics.test_kl_ratio")
    x = np.arange(len(immediate_methods), dtype=float)
    kl_means = [
        max(_mean_std(values_by_method[method]).mean, 1e-9) for _, method, _ in immediate_methods
    ]
    axes[0].bar(
        x,
        kl_means,
        width=0.72,
        color=[color for _, _, color in immediate_methods],
        edgecolor="white",
        linewidth=0.8,
    )
    for index, (_, method, color) in enumerate(immediate_methods):
        values = [max(value, 1e-9) for value in values_by_method[method]]
        offsets = _seed_offsets(len(values), width=0.18)
        axes[0].scatter(
            [x[index] + offset for offset in offsets],
            values,
            s=13,
            color="white",
            edgecolor=color,
            linewidth=0.8,
            zorder=3,
        )
    axes[0].set_yscale("log")
    axes[0].set_ylabel("Immediate test KL ratio")
    axes[0].set_title("Direct attention labels")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([label for label, _, _ in immediate_methods], rotation=35, ha="right")
    axes[0].grid(True, axis="y", which="both")

    accuracy_by_method = _values_by_method(rows, "metrics.test_query_top1_after")
    accuracy_means = [
        _mean_std(accuracy_by_method[method]).mean for _, method, _ in immediate_methods
    ]
    axes[1].bar(
        x,
        accuracy_means,
        width=0.72,
        color=[color for _, _, color in immediate_methods],
        edgecolor="white",
        linewidth=0.8,
    )
    for index, (_, method, color) in enumerate(immediate_methods):
        values = accuracy_by_method[method]
        offsets = _seed_offsets(len(values), width=0.18)
        axes[1].scatter(
            [x[index] + offset for offset in offsets],
            values,
            s=13,
            color="white",
            edgecolor=color,
            linewidth=0.8,
            zorder=3,
        )
    axes[1].set_ylim(0.0, 1.02)
    axes[1].set_ylabel("Immediate test query top-1")
    axes[1].set_title("Retrieval accuracy")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([label for label, _, _ in immediate_methods], rotation=35, ha="right")
    axes[1].grid(True, axis="y")

    fig.suptitle("Synthetic query-key retrieval attention", fontweight="bold")
    _save_figure(fig, output_dir, "tau_fu_retrieval_attention")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("figures/generated"),
    )
    args = parser.parse_args()

    _configure_matplotlib()
    plot_full_recovery(args.results_dir, args.output_dir)
    plot_rank_budget(args.results_dir, args.output_dir)
    plot_stats_sweeps(args.results_dir, args.output_dir)
    plot_softmax_kl(args.results_dir, args.output_dir)
    plot_hybrid_fisher_sweep(args.results_dir, args.output_dir)
    plot_teacher_scale_distribution(args.output_dir)
    plot_fisher_source_smoke(args.results_dir, args.output_dir)
    plot_finetune_append(args.results_dir, args.output_dir)
    plot_rank_autogrowth(args.results_dir, args.output_dir)
    plot_cg_scalability(args.results_dir, args.output_dir)
    plot_retrieval_attention(args.results_dir, args.output_dir)


if __name__ == "__main__":
    main()
