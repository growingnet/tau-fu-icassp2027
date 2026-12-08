"""Plot CIFAR TinyViT k-budget vs Q/K+head bottleneck traces."""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg", force=True)

import matplotlib.pyplot as plt
import numpy as np

K_BUDGET_OUTPUT_DIR = "results/run_032_vit_cifar10_k_budget"
QK_BOTTLENECK_OUTPUT_DIR = "results/run_033_vit_cifar10_qk_bottleneck"
ATTENTION_ONLY_OUTPUT_DIR = "results/run_035_vit_cifar10_attention_only"
PROBE_FIGURE = "qk_bottleneck_val_acc"
PROBE_TABLE_CSV = "qk_bottleneck_val_acc.csv"


def _read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _float(row: dict[str, str], key: str) -> float:
    return float(row[key])


def _aggregate(
    rows: list[dict[str, str]],
) -> dict[tuple[int, int], tuple[float, float]]:
    buckets: dict[tuple[int, int], list[float]] = defaultdict(list)
    for row in rows:
        rank = int(float(row["metrics.rank"]))
        step = int(float(row["metrics.step"]))
        buckets[(rank, step)].append(_float(row, "metrics.val_top1"))
    out: dict[tuple[int, int], tuple[float, float]] = {}
    for key, values in buckets.items():
        mean = float(np.mean(values))
        std = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
        if not math.isfinite(std):
            std = 0.0
        out[key] = (mean, std)
    return out


def _write_table_csv(
    path: Path,
    *,
    free: dict[tuple[int, int], tuple[float, float]],
    probe: dict[tuple[int, int], tuple[float, float]],
    attention: dict[tuple[int, int], tuple[float, float]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["setting", "rank", "step", "val_top1_mean", "val_top1_std"])
        for setting, table in (
            ("free_mlp", free),
            ("qk_head_probe", probe),
            ("attention_only", attention),
        ):
            for (rank, step), (mean, std) in sorted(table.items()):
                writer.writerow([setting, rank, step, f"{mean:.6f}", f"{std:.6f}"])


def _plot_rank_curves(
    ax: plt.Axes,
    table: dict[tuple[int, int], tuple[float, float]],
    *,
    label_prefix: str,
    fill: bool,
) -> None:
    colors = {1: "#4b5563", 2: "#2563eb", 4: "#059669", 8: "#b91c1c", 16: "#7c3aed"}
    ranks = sorted({rank for rank, _step in table})
    for rank in ranks:
        steps = sorted(step for r, step in table if r == rank)
        means = [table[(rank, step)][0] for step in steps]
        stds = [table[(rank, step)][1] for step in steps]
        color = colors.get(rank, "#111827")
        ax.plot(
            steps,
            means,
            color=color,
            marker="o",
            linewidth=1.7,
            label=f"{label_prefix}$k={rank}$",
        )
        if fill:
            ax.fill_between(
                steps,
                np.asarray(means) - np.asarray(stds),
                np.asarray(means) + np.asarray(stds),
                color=color,
                alpha=0.15,
            )


def plot_qk_bottleneck(
    *,
    free_csv: Path,
    probe_csv: Path,
    output_dir: Path,
    attention_csv: Path | None = None,
) -> None:
    free = _aggregate(_read_rows(free_csv)) if free_csv.is_file() else {}
    probe = _aggregate(_read_rows(probe_csv)) if probe_csv.is_file() else {}
    attention_path = Path(attention_csv) if attention_csv is not None else Path()
    attention = _aggregate(_read_rows(attention_path)) if attention_path.is_file() else {}
    if not free and not probe and not attention:
        msg = "need at least one of the free-MLP, Q/K probe, or attention-only CSVs"
        raise FileNotFoundError(msg)

    n_axes = 2 if attention else 1
    fig, axes = plt.subplots(
        n_axes,
        1,
        figsize=(5.6, 3.2 * n_axes),
        layout="constrained",
        squeeze=False,
    )
    left = axes[0, 0]
    if probe:
        _plot_rank_curves(left, probe, label_prefix="probe ", fill=True)
    if free:
        for rank, style in ((1, "--"), (8, ":")):
            steps = sorted(step for r, step in free if r == rank)
            if not steps:
                continue
            means = [free[(rank, step)][0] for step in steps]
            left.plot(
                steps,
                means,
                color="#9ca3af",
                linestyle=style,
                linewidth=1.3,
                label=f"free MLP $k={rank}$",
            )
    left.set_xlabel("Steps after trunk freeze (probe) / from scratch (free MLP)")
    left.set_ylabel("Validation top-1")
    left.set_title("Frozen trunk / free MLP")
    left.legend(loc="lower right", frameon=False, fontsize=7.2)
    left.set_ylim(0.05, 0.55)
    if attention:
        right = axes[1, 0]
        _plot_rank_curves(right, attention, label_prefix="attn-only ", fill=True)
        right.set_xlabel("Training steps from scratch")
        right.set_ylabel("Validation top-1")
        right.set_title("Attention-only (MLP removed)")
        right.legend(loc="lower right", frameon=False, fontsize=6.6)
        right.set_ylim(0.05, 0.55)
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / f"{PROBE_FIGURE}.pdf")
    fig.savefig(output_dir / f"{PROBE_FIGURE}.png", dpi=360)
    plt.close(fig)
    _write_table_csv(
        output_dir / PROBE_TABLE_CSV,
        free=free,
        probe=probe,
        attention=attention,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--free-csv",
        type=Path,
        default=Path(K_BUDGET_OUTPUT_DIR) / "experiments_latest.csv",
    )
    parser.add_argument(
        "--probe-csv",
        type=Path,
        default=Path(QK_BOTTLENECK_OUTPUT_DIR) / "experiments_latest.csv",
    )
    parser.add_argument(
        "--attention-csv",
        type=Path,
        default=Path(ATTENTION_ONLY_OUTPUT_DIR) / "experiments_latest.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("figures/generated"),
    )
    args = parser.parse_args()
    plot_qk_bottleneck(
        free_csv=args.free_csv,
        probe_csv=args.probe_csv,
        attention_csv=args.attention_csv,
        output_dir=args.output_dir,
    )
    print(f"wrote {args.output_dir / PROBE_FIGURE}.pdf")


if __name__ == "__main__":
    main()
