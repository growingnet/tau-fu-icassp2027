"""Summarize TAU-FU experiment result directories."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from tau_fu.results import (
    OVERNIGHT_ROBUSTNESS_CSV,
    central_run_jsonl_paths,
    cg_scalability_csv_paths,
    robustness_csv_path,
)


@dataclass(frozen=True)
class Aggregate:
    mean: float
    std: float
    count: int


def _read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8") as file:
        return list(csv.DictReader(file))


def _mean_std(values: list[float]) -> Aggregate:
    count = len(values)
    mean = sum(values) / count
    if count <= 1:
        return Aggregate(mean=mean, std=0.0, count=count)
    variance = sum((value - mean) ** 2 for value in values) / (count - 1)
    return Aggregate(mean=mean, std=variance**0.5, count=count)


def _aggregate(
    rows: list[dict[str, str]],
    *,
    methods: list[str],
    metric: str,
) -> dict[str, Aggregate]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        method = row["method"]
        if method in methods and row[metric] != "":
            grouped[method].append(float(row[metric]))
    return {method: _mean_std(grouped[method]) for method in methods if grouped[method]}


def _format_aggregate(aggregate: Aggregate, precision: int = 3) -> str:
    return f"{aggregate.mean:.{precision}e} +/- {aggregate.std:.{precision}e}"


def _aggregate_filtered(
    rows: list[dict[str, str]],
    *,
    method: str,
    metric: str,
    filters: dict[str, str],
) -> Aggregate:
    values = [
        float(row[metric])
        for row in rows
        if row["method"] == method
        and row.get(metric, "")
        and all(row.get(key) == value for key, value in filters.items())
    ]
    return _mean_std(values)


def regenerate_central_jsonl(results_dir: Path) -> int:
    """Regenerate the central JSONL from all real run directories."""

    output_path = results_dir / "experiments.jsonl"
    run_jsonl_paths = central_run_jsonl_paths(results_dir)
    count = 0
    with output_path.open("w", encoding="utf-8") as output:
        for path in run_jsonl_paths:
            with path.open(encoding="utf-8") as input_file:
                for line in input_file:
                    record = json.loads(line)
                    output.write(json.dumps(record, sort_keys=True) + "\n")
                    count += 1
    return count


def write_summary(results_dir: Path) -> None:
    """Write the canonical Markdown summary."""

    lines: list[str] = [
        "# TAU-FU Synthetic Low-Rank Results",
        "",
        "Canonical runs use Gaussian token matrices, a rank-8 teacher bilinear form, ",
        "a rank-1 pretrained student, and 5 seeds unless noted otherwise.",
        "",
    ]

    full_rows = _read_rows(results_dir / "run_005_recovery_full_stats" / "experiments_latest.csv")
    full_methods = [
        "fixed_initial",
        "random_append",
        "gradient_c_append",
        "tau_fu_explicit_append",
        "tau_fu_explicit_global",
        "tau_fu_cg_global",
        "fixed_final_trained",
        "oracle_rank_svd",
    ]
    full_ratio = _aggregate(
        full_rows,
        methods=full_methods,
        metric="metrics.test_loss_ratio",
    )
    full_error = _aggregate(
        full_rows,
        methods=full_methods,
        metric="metrics.relative_p_error",
    )
    lines.extend(
        [
            "## Full Rank Recovery",
            "",
            "| Method | Test Loss Ratio | Relative P Error |",
            "| --- | ---: | ---: |",
        ]
    )
    for method in full_methods:
        lines.append(
            f"| `{method}` | {_format_aggregate(full_ratio[method])} | "
            f"{_format_aggregate(full_error[method])} |"
        )

    lines.extend(
        [
            "",
            "## Statistics Subset Sweep",
            "",
            "| Stats Size | Gradient-C Append | TAU-FU Append | TAU-FU Global | CG Global |",
            "| ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    subset_methods = [
        "gradient_c_append",
        "tau_fu_explicit_append",
        "tau_fu_explicit_global",
        "tau_fu_cg_global",
    ]
    for stats_size in [64, 128, 256, 512, 1024]:
        rows = _read_rows(results_dir / f"run_006_stats_{stats_size}" / "experiments_latest.csv")
        ratios = _aggregate(rows, methods=subset_methods, metric="metrics.test_loss_ratio")
        lines.append(
            f"| {stats_size} | {_format_aggregate(ratios['gradient_c_append'])} | "
            f"{_format_aggregate(ratios['tau_fu_explicit_append'])} | "
            f"{_format_aggregate(ratios['tau_fu_explicit_global'])} | "
            f"{_format_aggregate(ratios['tau_fu_cg_global'])} |"
        )

    lines.extend(
        [
            "",
            "## Rank Budget Sweep",
            "",
            "| Final Rank | Oracle SVD | Gradient-C Append | TAU-FU Append | TAU-FU Global |",
            "| ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    rank_methods = [
        "oracle_rank_svd",
        "gradient_c_append",
        "tau_fu_explicit_append",
        "tau_fu_explicit_global",
    ]
    for final_rank in [2, 4, 6, 8]:
        rows = _read_rows(results_dir / f"run_007_rank_{final_rank}" / "experiments_latest.csv")
        ratios = _aggregate(rows, methods=rank_methods, metric="metrics.test_loss_ratio")
        lines.append(
            f"| {final_rank} | {_format_aggregate(ratios['oracle_rank_svd'])} | "
            f"{_format_aggregate(ratios['gradient_c_append'])} | "
            f"{_format_aggregate(ratios['tau_fu_explicit_append'])} | "
            f"{_format_aggregate(ratios['tau_fu_explicit_global'])} |"
        )

    lines.extend(
        [
            "",
            "## Softmax/KL Distillation",
            "",
            "These runs use row-softmax teacher probabilities and grid line-search over ",
            "the proposed growth direction. The metric is immediate post-growth test KL ",
            "divided by the rank-1 pretrained student's test KL.",
            "",
        ]
    )
    softmax_rows_by_scale = [
        (scale, _read_rows(results_dir / run_name / "experiments_latest.csv"))
        for scale, run_name in [
            (5, "run_012_softmax_scale5_extra_wide_grid"),
            (10, "run_013_softmax_scale10_extra_wide_grid"),
        ]
    ]
    has_fixed_hybrid = any(
        any(row["method"] == "tau_fu_hybrid_fisher_fixed_lambda_global_grid" for row in rows)
        for _, rows in softmax_rows_by_scale
    )
    if has_fixed_hybrid:
        lines.extend(
            [
                "| Teacher Scale | Gradient-C Append | TAU-FU Global | Target-Fisher Global | "
                "Hybrid Fixed | Hybrid Best | Selected Hybrid Lambda |",
                "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        softmax_methods = [
            "gradient_c_append_grid",
            "tau_fu_explicit_global_grid",
            "tau_fu_target_fisher_global_grid",
            "tau_fu_hybrid_fisher_fixed_lambda_global_grid",
            "tau_fu_hybrid_fisher_best_global_grid",
        ]
    else:
        lines.extend(
            [
                "| Teacher Scale | Gradient-C Append | TAU-FU Global | Target-Fisher Global | "
                "Hybrid Best | Selected Hybrid Lambda |",
                "| ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        softmax_methods = [
            "gradient_c_append_grid",
            "tau_fu_explicit_global_grid",
            "tau_fu_target_fisher_global_grid",
            "tau_fu_hybrid_fisher_best_global_grid",
        ]
    for scale, rows in softmax_rows_by_scale:
        ratios = _aggregate(rows, methods=softmax_methods, metric="metrics.test_kl_ratio")
        selected_lambdas = [
            float(row["metrics.fisher_lambda"])
            for row in rows
            if row["method"] == "tau_fu_hybrid_fisher_best_global_grid"
        ]
        selected_lambda_summary = _format_aggregate(_mean_std(selected_lambdas), precision=1)
        if has_fixed_hybrid:
            lines.append(
                f"| {scale} | {_format_aggregate(ratios['gradient_c_append_grid'])} | "
                f"{_format_aggregate(ratios['tau_fu_explicit_global_grid'])} | "
                f"{_format_aggregate(ratios['tau_fu_target_fisher_global_grid'])} | "
                f"{_format_aggregate(ratios['tau_fu_hybrid_fisher_fixed_lambda_global_grid'])} | "
                f"{_format_aggregate(ratios['tau_fu_hybrid_fisher_best_global_grid'])} | "
                f"{selected_lambda_summary} |"
            )
        else:
            lines.append(
                f"| {scale} | {_format_aggregate(ratios['gradient_c_append_grid'])} | "
                f"{_format_aggregate(ratios['tau_fu_explicit_global_grid'])} | "
                f"{_format_aggregate(ratios['tau_fu_target_fisher_global_grid'])} | "
                f"{_format_aggregate(ratios['tau_fu_hybrid_fisher_best_global_grid'])} | "
                f"{selected_lambda_summary} |"
            )

    lines.extend(
        [
            "",
            "## Softmax/KL Statistics Subset Sweep",
            "",
            "Teacher scale is 5.",
            "",
            "| Stats Size | Gradient-C Append | TAU-FU Append | TAU-FU Global | CG Global |",
            "| ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for stats_size in [64, 128, 256, 512, 1024]:
        rows = _read_rows(
            results_dir / f"run_014_softmax_stats_{stats_size}" / "experiments_latest.csv"
        )
        stats_sweep_methods = [
            "gradient_c_append_grid",
            "tau_fu_explicit_append_grid",
            "tau_fu_explicit_global_grid",
            "tau_fu_cg_global_grid",
        ]
        ratios = _aggregate(rows, methods=stats_sweep_methods, metric="metrics.test_kl_ratio")
        lines.append(
            f"| {stats_size} | {_format_aggregate(ratios['gradient_c_append_grid'])} | "
            f"{_format_aggregate(ratios['tau_fu_explicit_append_grid'])} | "
            f"{_format_aggregate(ratios['tau_fu_explicit_global_grid'])} | "
            f"{_format_aggregate(ratios['tau_fu_cg_global_grid'])} |"
        )

    robustness_path = robustness_csv_path(results_dir)
    if robustness_path.exists():
        rows = _read_rows(robustness_path)
        overnight = robustness_path == results_dir / OVERNIGHT_ROBUSTNESS_CSV
        # Caption overnight vs smoke using run_020_softmax_robustness_overnight when present.
        if overnight:
            robustness_heading = "## Fisher Source and Lambda Normalization Overnight"
            robustness_caption = (
                "This is the packed overnight robustness sweep. It compares hybrid-best "
                "KL ratios across Fisher sources and raw vs trace-normalized lambda."
            )
        else:
            robustness_heading = "## Fisher Source and Lambda Normalization Smoke Check"
            robustness_caption = (
                "This is a small implementation sanity check for the robustness-suite code, "
                "not the final overnight robustness result. It uses one seed, a short "
                "pretraining budget, and compares hybrid-best KL ratios across Fisher sources "
                "and raw vs trace-normalized lambda."
            )
        lines.extend(
            [
                "",
                robustness_heading,
                "",
                robustness_caption,
                "",
                "| Scale | Fisher Source | Raw Lambda | Trace-Normalized Lambda |",
                "| ---: | --- | ---: | ---: |",
            ]
        )
        for scale in ["5.0", "10.0"]:
            for source in ["teacher", "blend", "student"]:
                raw = _aggregate_filtered(
                    rows,
                    method="tau_fu_hybrid_fisher_best_global_grid",
                    metric="metrics.test_kl_ratio",
                    filters={
                        "config.teacher_scale": scale,
                        "config.fisher_source": source,
                        "config.hybrid_lambda_normalization": "none",
                    },
                )
                normalized = _aggregate_filtered(
                    rows,
                    method="tau_fu_hybrid_fisher_best_global_grid",
                    metric="metrics.test_kl_ratio",
                    filters={
                        "config.teacher_scale": scale,
                        "config.fisher_source": source,
                        "config.hybrid_lambda_normalization": "trace",
                    },
                )
                lines.append(
                    f"| {float(scale):g} | {source} | {_format_aggregate(raw)} | "
                    f"{_format_aggregate(normalized)} |"
                )

    finetune_runs = [
        (5, results_dir / "run_021_softmax_finetune_append_scale5" / "experiments_latest.csv"),
        (10, results_dir / "run_022_softmax_finetune_append_scale10" / "experiments_latest.csv"),
    ]
    if all(path.exists() for _, path in finetune_runs):
        finetune_rows = [(scale, _read_rows(path)) for scale, path in finetune_runs]
        has_random_ft = any(
            any(row["method"] == "random_append_finetuned" for row in rows)
            for _, rows in finetune_rows
        )
        lines.extend(
            [
                "",
                "## Post-Growth Fine-Tuning and Append-Only Hybrid",
                "",
                "These runs continue training after growth. They use trace-normalized hybrid ",
                "lambda and include both global and append-only hybrid realizations.",
                "",
            ]
        )
        if has_random_ft:
            lines.extend(
                [
                    "| Scale | Random | Gradient-C | TAU-FU Append | TAU-FU Global | "
                    "Target-Fisher | Hybrid Append | Hybrid Global |",
                    "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
                ]
            )
            methods = [
                "random_append_finetuned",
                "gradient_c_append_grid_finetuned",
                "tau_fu_explicit_append_grid_finetuned",
                "tau_fu_explicit_global_grid_finetuned",
                "tau_fu_target_fisher_global_grid_finetuned",
                "tau_fu_hybrid_fisher_best_append_grid_finetuned",
                "tau_fu_hybrid_fisher_best_global_grid_finetuned",
            ]
        else:
            lines.extend(
                [
                    "| Scale | Gradient-C | TAU-FU Append | TAU-FU Global | Target-Fisher | "
                    "Hybrid Append | Hybrid Global |",
                    "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
                ]
            )
            methods = [
                "gradient_c_append_grid_finetuned",
                "tau_fu_explicit_append_grid_finetuned",
                "tau_fu_explicit_global_grid_finetuned",
                "tau_fu_target_fisher_global_grid_finetuned",
                "tau_fu_hybrid_fisher_best_append_grid_finetuned",
                "tau_fu_hybrid_fisher_best_global_grid_finetuned",
            ]
        for scale, rows in finetune_rows:
            ratios = _aggregate(rows, methods=methods, metric="metrics.test_kl_ratio")
            cells = " | ".join(_format_aggregate(ratios[m]) for m in methods)
            lines.append(f"| {scale} | {cells} |")

    rank_auto_runs = [
        (5, results_dir / "run_023_softmax_rank_autogrowth_scale5" / "experiments_latest.csv"),
        (10, results_dir / "run_024_softmax_rank_autogrowth_scale10" / "experiments_latest.csv"),
    ]
    if all(path.exists() for _, path in rank_auto_runs):
        lines.extend(
            [
                "",
                "## Softmax/KL Rank Budget and Automatic Growth Size",
                "",
                "These runs vary the maximum allowed final rank. Auto-rank methods choose ",
                "the added rank from the squared singular-value energy of `Delta P`.",
                "",
                "| Scale | Max Rank | TAU-FU Global | Hybrid Global | Hybrid Auto 95 | "
                "Selected 95 | Hybrid Auto 99 | Selected 99 |",
                "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for scale, path in rank_auto_runs:
            rows = _read_rows(path)
            final_ranks = sorted({int(row["config.final_rank"]) for row in rows})
            methods = [
                "tau_fu_explicit_global_grid",
                "tau_fu_hybrid_fisher_best_global_grid",
                "tau_fu_hybrid_fisher_global_auto_energy_95_grid",
                "tau_fu_hybrid_fisher_global_auto_energy_99_grid",
            ]
            for final_rank in final_ranks:
                rank_rows = [row for row in rows if int(row["config.final_rank"]) == final_rank]
                ratios = _aggregate(rank_rows, methods=methods, metric="metrics.test_kl_ratio")
                selected95 = _aggregate(
                    rank_rows,
                    methods=["tau_fu_hybrid_fisher_global_auto_energy_95_grid"],
                    metric="metrics.selected_rank",
                )
                selected99 = _aggregate(
                    rank_rows,
                    methods=["tau_fu_hybrid_fisher_global_auto_energy_99_grid"],
                    metric="metrics.selected_rank",
                )
                auto95_ratio = ratios["tau_fu_hybrid_fisher_global_auto_energy_95_grid"]
                auto99_ratio = ratios["tau_fu_hybrid_fisher_global_auto_energy_99_grid"]
                auto95_rank = selected95["tau_fu_hybrid_fisher_global_auto_energy_95_grid"]
                auto99_rank = selected99["tau_fu_hybrid_fisher_global_auto_energy_99_grid"]
                lines.append(
                    f"| {scale} | {final_rank} | "
                    f"{_format_aggregate(ratios['tau_fu_explicit_global_grid'])} | "
                    f"{_format_aggregate(ratios['tau_fu_hybrid_fisher_best_global_grid'])} | "
                    f"{_format_aggregate(auto95_ratio)} | "
                    f"{_format_aggregate(auto95_rank, precision=1)} | "
                    f"{_format_aggregate(auto99_ratio)} | "
                    f"{_format_aggregate(auto99_rank, precision=1)} |"
                )

    cg_paths = cg_scalability_csv_paths(results_dir)
    if cg_paths:
        rows: list[dict[str, str]] = []
        for path in cg_paths:
            rows.extend(_read_rows(path))
        lines.extend(
            [
                "",
                "## Matrix-Free CG Scalability",
                "",
                "| Embedding Dim | Plain Iter | Plain Time | Diagonal PCG Iter | "
                "Diagonal PCG Time |",
                "| ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for embedding_dim in sorted({int(row["config.embedding_dim"]) for row in rows}):
            dim_rows = [row for row in rows if int(row["config.embedding_dim"]) == embedding_dim]
            plain_iter = _aggregate(
                dim_rows,
                methods=["cg_none"],
                metric="metrics.iterations",
            )["cg_none"]
            plain_time = _aggregate(
                dim_rows,
                methods=["cg_none"],
                metric="metrics.elapsed_seconds",
            )["cg_none"]
            diag_iter = _aggregate(
                dim_rows,
                methods=["cg_diagonal"],
                metric="metrics.iterations",
            )["cg_diagonal"]
            diag_time = _aggregate(
                dim_rows,
                methods=["cg_diagonal"],
                metric="metrics.elapsed_seconds",
            )["cg_diagonal"]
            lines.append(
                f"| {embedding_dim} | {_format_aggregate(plain_iter, precision=1)} | "
                f"{_format_aggregate(plain_time, precision=3)} | "
                f"{_format_aggregate(diag_iter, precision=1)} | "
                f"{_format_aggregate(diag_time, precision=3)} |"
            )

    retrieval_path = results_dir / "run_026_retrieval_attention" / "experiments_latest.csv"
    if retrieval_path.exists():
        rows = _read_rows(retrieval_path)
        lines.extend(
            [
                "",
                "## Synthetic Query-Key Retrieval Attention",
                "",
                "This task uses direct attention labels rather than a low-rank teacher matrix.",
                "Each query token is a noisy copy of one key token, and the target attention",
                "row puts most of its mass on the matching key.",
                "",
                "| Method | Immediate Test KL Ratio | Immediate Query Top-1 | "
                "Finetuned Test KL Ratio | Finetuned Query Top-1 |",
                "| --- | ---: | ---: | ---: | ---: |",
            ]
        )
        retrieval_methods = [
            ("No growth", "fixed_initial", "fixed_initial_finetuned"),
            ("Random", "random_append", "random_append_finetuned"),
            ("Gradient-C", "gradient_c_append_grid", "gradient_c_append_grid_finetuned"),
            ("TAU-FU CG", "tau_fu_cg_global_grid", "tau_fu_cg_global_grid_finetuned"),
            (
                "Target-Fisher",
                "tau_fu_target_fisher_global_grid",
                "tau_fu_target_fisher_global_grid_finetuned",
            ),
            (
                "Hybrid",
                "tau_fu_hybrid_fisher_best_global_grid",
                "tau_fu_hybrid_fisher_best_global_grid_finetuned",
            ),
        ]
        immediate = _aggregate(
            rows,
            methods=[method for _, method, _ in retrieval_methods],
            metric="metrics.test_kl_ratio",
        )
        finetuned = _aggregate(
            rows,
            methods=[finetuned_method for _, _, finetuned_method in retrieval_methods],
            metric="metrics.test_kl_ratio",
        )
        immediate_accuracies = _aggregate(
            rows,
            methods=[method for _, method, _ in retrieval_methods],
            metric="metrics.test_query_top1_after",
        )
        accuracies = _aggregate(
            rows,
            methods=[finetuned_method for _, _, finetuned_method in retrieval_methods],
            metric="metrics.test_query_top1_after",
        )
        for label, method, finetuned_method in retrieval_methods:
            lines.append(
                f"| {label} | {_format_aggregate(immediate[method])} | "
                f"{_format_aggregate(immediate_accuracies[method], precision=3)} | "
                f"{_format_aggregate(finetuned[finetuned_method])} | "
                f"{_format_aggregate(accuracies[finetuned_method], precision=3)} |"
            )

    cifar_path = results_dir / "run_030_vit_cifar10" / "experiments_latest.csv"
    if cifar_path.exists():
        rows = _read_rows(cifar_path)
        initial = _aggregate(rows, methods=["fixed_initial"], metric="metrics.val_top1_before")
        trained = _aggregate(rows, methods=["fixed_final_trained"], metric="metrics.val_top1_after")
        gate_rows = [row for row in rows if row["method"] == "k_gate_indistinguishable"]
        lines.extend(
            [
                "",
                "## CIFAR-10 TinyViT k-gate (honest negative)",
                "",
                "Stage A trains a 1-block TinyViT on CIFAR-10 at k=1 versus a k=8",
                "reference. The directional k-gate is negative on every seed: k=8 does",
                "not improve validation CE by at least 2% relative over k=1, so growth",
                "ranking is not run.",
                "",
                "| Method | Val top-1 | n |",
                "| --- | ---: | ---: |",
                f"| k=1 pretrained | "
                f"{_format_aggregate(initial['fixed_initial'], precision=3)} | "
                f"{initial['fixed_initial'].count} |",
                f"| k=8 trained from scratch | "
                f"{_format_aggregate(trained['fixed_final_trained'], precision=3)} | "
                f"{trained['fixed_final_trained'].count} |",
                f"| k-gate indistinguishable seeds | "
                f"{len(gate_rows)} / {initial['fixed_initial'].count} | {len(gate_rows)} |",
            ]
        )

    k_budget_path = results_dir / "run_032_vit_cifar10_k_budget" / "experiments_latest.csv"
    if k_budget_path.exists():
        rows = _read_rows(k_budget_path)
        lines.extend(
            [
                "",
                "## CIFAR-10 TinyViT k-budget diagnostic",
                "",
                "Independent k=1 and k=8 models trained to 40k steps. At matched "
                "optimization steps,",
                "validation accuracy stays tied near 43%, so query/key rank is not the",
                "active bottleneck in this compact ViT.",
                "",
                "| Rank | Step | Val top-1 | Val CE |",
                "| ---: | ---: | ---: | ---: |",
            ]
        )
        for rank in (1, 8):
            for step in (0, 800, 4000, 16000, 40000):
                filtered = [
                    row
                    for row in rows
                    if row["method"] == f"fixed_rank_{rank}" and row["metrics.step"] == str(step)
                ]
                if not filtered:
                    continue
                top1 = _mean_std([float(row["metrics.val_top1"]) for row in filtered])
                ce = _mean_std([float(row["metrics.val_ce"]) for row in filtered])
                lines.append(
                    f"| {rank} | {step} | {_format_aggregate(top1, precision=3)} | "
                    f"{_format_aggregate(ce, precision=3)} |"
                )

    qk_bottleneck_path = (
        results_dir / "run_033_vit_cifar10_qk_bottleneck" / "experiments_latest.csv"
    )
    if qk_bottleneck_path.exists():
        rows = _read_rows(qk_bottleneck_path)
        lines.extend(
            [
                "",
                "## CIFAR-10 TinyViT Q/K-bottleneck isolation (honest negative)",
                "",
                "Fixed-rank k in {1, 2, 4, 8} with non-Q/K trunk frozen after pretraining; "
                "final 40k-step validation metrics remain flat across ranks.",
                "",
                "| Rank | Step | Val top-1 | Val CE |",
                "| ---: | ---: | ---: | ---: |",
            ]
        )
        for rank in sorted({int(row["metrics.rank"]) for row in rows if row.get("metrics.rank")}):
            filtered = [
                row
                for row in rows
                if row["method"] == f"fixed_rank_{rank}" and row["metrics.step"] == "40000"
            ]
            if not filtered:
                continue
            top1 = _mean_std([float(row["metrics.val_top1"]) for row in filtered])
            ce = _mean_std([float(row["metrics.val_ce"]) for row in filtered])
            lines.append(
                f"| {rank} | 40000 | {_format_aggregate(top1, precision=3)} | "
                f"{_format_aggregate(ce, precision=3)} |"
            )

    attn_only_path = results_dir / "run_035_vit_cifar10_attention_only" / "experiments_latest.csv"
    if attn_only_path.exists():
        rows = _read_rows(attn_only_path)
        lines.extend(
            [
                "",
                "## CIFAR-10 TinyViT attention-only isolation (honest negative)",
                "",
                "Fixed-rank k in {1, 2, 4, 8, 16} with MLP residual removed; "
                "final 40k-step validation top-1 does not improve above k=1.",
                "",
                "| Rank | Step | Val top-1 | Val CE |",
                "| ---: | ---: | ---: | ---: |",
            ]
        )
        for rank in sorted({int(row["metrics.rank"]) for row in rows if row.get("metrics.rank")}):
            filtered = [
                row
                for row in rows
                if row["method"] == f"fixed_rank_{rank}" and row["metrics.step"] == "40000"
            ]
            if not filtered:
                continue
            top1 = _mean_std([float(row["metrics.val_top1"]) for row in filtered])
            ce = _mean_std([float(row["metrics.val_ce"]) for row in filtered])
            lines.append(
                f"| {rank} | 40000 | {_format_aggregate(top1, precision=3)} | "
                f"{_format_aggregate(ce, precision=3)} |"
            )

    lines.extend(
        [
            "",
            "## Notes",
            "",
            "- `test_loss_ratio` is the immediate post-growth test loss divided by the ",
            "  rank-1 pretrained student's test loss.",
            "- Global TAU-FU refactorizes `P + Delta P` to the target rank. In the squared ",
            "  logit-matching setting, this recovers the teacher when the final rank reaches ",
            "  the teacher rank.",
            "- Append-only TAU-FU preserves old query/key columns. It is more optimizer-state ",
            "  friendly, but cannot generally recover a rank-r teacher with only r-1 new ",
            "  columns because `P_star - P_old` may have rank r+1.",
            "",
        ]
    )

    (results_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    count = regenerate_central_jsonl(args.results_dir)
    write_summary(args.results_dir)
    print(f"wrote central trace with {count} records")
    print(f"wrote {args.results_dir / 'summary.md'}")


if __name__ == "__main__":
    main()
