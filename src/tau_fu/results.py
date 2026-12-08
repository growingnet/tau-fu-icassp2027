"""Persistent experiment result logging."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

type JsonScalar = int | float | str | bool | None


@dataclass(frozen=True)
class ExperimentRecord:
    """One row in the central experiment trace."""

    experiment: str
    method: str
    seed: int
    config: dict[str, JsonScalar]
    metrics: dict[str, JsonScalar]


def append_jsonl(path: Path, record: ExperimentRecord) -> None:
    """Append a record to a JSONL file."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(asdict(record), sort_keys=True) + "\n")


def write_csv(path: Path, records: list[ExperimentRecord]) -> None:
    """Write records to a flat CSV for quick spreadsheet inspection."""

    path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    keys: set[str] = {"experiment", "method", "seed"}
    for record in records:
        row: dict[str, Any] = {
            "experiment": record.experiment,
            "method": record.method,
            "seed": record.seed,
        }
        row.update({f"config.{key}": value for key, value in record.config.items()})
        row.update({f"metrics.{key}": value for key, value in record.metrics.items()})
        keys.update(row)
        rows.append(row)

    ordered_keys = sorted(keys)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=ordered_keys)
        writer.writeheader()
        writer.writerows(rows)


ROBUSTNESS_JOB_CONFIG_KEYS = (
    "teacher_scale",
    "temperature",
    "sequence_length",
    "embedding_dim",
    "teacher_rank",
    "stats_size",
    "fisher_source",
    "hybrid_lambda_normalization",
)

OVERNIGHT_ROBUSTNESS_CSV = Path("run_020_softmax_robustness_overnight") / "experiments_latest.csv"
SMOKE_ROBUSTNESS_CSV = Path("run_020_softmax_robustness_smoke") / "experiments_latest.csv"
CG_SCALABILITY_CSV = Path("run_025_cg_scalability") / "experiments_latest.csv"
CG_SCALABILITY_WIDE_CSV = Path("run_025_cg_scalability_wide") / "experiments_latest.csv"


def robustness_csv_path(results_dir: Path) -> Path:
    overnight = results_dir / OVERNIGHT_ROBUSTNESS_CSV
    if overnight.exists():
        return overnight
    return results_dir / SMOKE_ROBUSTNESS_CSV


def cg_scalability_csv_paths(results_dir: Path) -> list[Path]:
    """Return canonical and wide CG traces when present (both, in that order)."""

    paths: list[Path] = []
    for relative in (CG_SCALABILITY_CSV, CG_SCALABILITY_WIDE_CSV):
        path = results_dir / relative
        if path.exists():
            paths.append(path)
    return paths


def central_run_jsonl_paths(results_dir: Path) -> list[Path]:
    """JSONL traces that belong in the compact central log.

    Overnight robustness is summarized from its merged CSV. Its JSONL (and
    per-shard JSONL) is too large to concatenate into ``experiments.jsonl``.
    """

    paths: list[Path] = []
    for path in sorted(results_dir.glob("run_*/experiments.jsonl")):
        if path.parent.name.endswith("_overnight"):
            continue
        paths.append(path)
    return paths


def record_from_mapping(payload: dict[str, Any]) -> ExperimentRecord:
    return ExperimentRecord(
        experiment=payload["experiment"],
        method=payload["method"],
        seed=payload["seed"],
        config=payload["config"],
        metrics=payload["metrics"],
    )


def robustness_job_key(record: ExperimentRecord) -> tuple[object, ...]:
    return (record.seed, *(record.config[key] for key in ROBUSTNESS_JOB_CONFIG_KEYS))


def merge_jsonl_shards(
    parent: Path,
    *,
    expected_shard_count: int,
    expected_job_count: int | None = None,
) -> int:
    shard_paths = [
        parent / f"shard_{index:02d}" / "experiments.jsonl" for index in range(expected_shard_count)
    ]
    missing = [path for path in shard_paths if not path.exists()]
    if missing:
        missing_paths = ", ".join(str(path) for path in missing)
        raise FileNotFoundError(f"missing shard files: {missing_paths}")

    records: list[ExperimentRecord] = []
    for path in shard_paths:
        with path.open(encoding="utf-8") as shard:
            for line in shard:
                if line.strip():
                    records.append(record_from_mapping(json.loads(line)))

    if expected_job_count is not None:
        job_count = len({robustness_job_key(record) for record in records})
        if job_count != expected_job_count:
            raise ValueError(f"expected {expected_job_count} jobs, found {job_count}")

    jsonl_output = parent / "experiments.jsonl"
    csv_output = parent / "experiments_latest.csv"
    jsonl_tmp = parent / "experiments.jsonl.tmp"
    csv_tmp = parent / "experiments_latest.csv.tmp"
    try:
        with jsonl_tmp.open("w", encoding="utf-8") as merged:
            for record in records:
                merged.write(json.dumps(asdict(record), sort_keys=True) + "\n")
        write_csv(csv_tmp, records)
        jsonl_tmp.replace(jsonl_output)
        csv_tmp.replace(csv_output)
    except Exception:
        jsonl_tmp.unlink(missing_ok=True)
        csv_tmp.unlink(missing_ok=True)
        raise
    return len(records)
