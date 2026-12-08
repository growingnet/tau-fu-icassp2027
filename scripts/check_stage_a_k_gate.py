#!/usr/bin/env python3
"""Fail-close Stage A k-gate using stdlib only (no torch / tau_fu)."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

DEFAULT_STAGE_A_DIR = Path("results/run_030_vit_cifar10")


def _flag_is_true(value: object) -> bool:
    if value is True:
        return True
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes"}
    return False


def _k_gate_flags_by_seed(stage_a_dir: Path) -> dict[int, bool]:
    jsonl_path = stage_a_dir / "experiments.jsonl"
    if jsonl_path.exists():
        flags: dict[int, bool] = {}
        with jsonl_path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                payload = json.loads(line)
                seed = payload.get("seed")
                metrics = payload.get("metrics")
                if not isinstance(metrics, dict):
                    continue
                flag = metrics.get("k_gate_positive")
                if not isinstance(seed, int) or flag is None:
                    continue
                flags[seed] = flags.get(seed, True) and _flag_is_true(flag)
        return flags
    csv_path = stage_a_dir / "experiments_latest.csv"
    if csv_path.exists():
        flags = {}
        with csv_path.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                seed_raw = row.get("seed")
                flag = row.get("metrics.k_gate_positive")
                if seed_raw is None or flag is None or flag == "":
                    continue
                try:
                    seed = int(seed_raw)
                except (TypeError, ValueError):
                    continue
                flags[seed] = flags.get(seed, True) and _flag_is_true(flag)
        return flags
    return {}


def stage_a_k_gate_is_positive(stage_a_dir: Path) -> bool:
    """Return whether every Stage A seed recorded a positive k-gate.

    Mixed seeds are fail-closed. Missing traces are also negative.
    """

    flags_by_seed = _k_gate_flags_by_seed(Path(stage_a_dir))
    if not flags_by_seed:
        return False
    return all(flags_by_seed.values())


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    stage_a_dir = Path(args[0]) if args else DEFAULT_STAGE_A_DIR
    if stage_a_k_gate_is_positive(stage_a_dir):
        print(f"Stage A k-gate is positive in {stage_a_dir}")
        return 0
    print(
        f"Stage A k-gate was negative or missing in {stage_a_dir}; "
        "refusing Stage B before uv sync. Inspect k_gate_positive for all seeds, "
        "or set FORCE_STAGE_B=1 to override.",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
