from __future__ import annotations

import ast
import csv
import json
import subprocess
import sys
from pathlib import Path

SCRIPT = Path("scripts/check_stage_a_k_gate.py")


def _run(stage_a_dir: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), str(stage_a_dir)],
        capture_output=True,
        text=True,
        check=False,
    )


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def test_check_script_uses_stdlib_only() -> None:
    tree = ast.parse(SCRIPT.read_text(encoding="utf-8"))
    imports: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.extend(alias.name.split(".", 1)[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            imports.append(node.module.split(".", 1)[0])
    blocked = {"torch", "tau_fu", "numpy", "torchvision"}
    assert blocked.isdisjoint(imports)
    assert "tau_fu.vit_experiments" not in SCRIPT.read_text(encoding="utf-8")


def test_missing_traces_are_negative(tmp_path: Path) -> None:
    result = _run(tmp_path / "missing")
    assert result.returncode != 0
    assert "negative" in result.stderr.lower() or "missing" in result.stderr.lower()


def test_all_seeds_positive_jsonl_exits_zero(tmp_path: Path) -> None:
    _write_jsonl(
        tmp_path / "experiments.jsonl",
        [
            {"seed": 0, "metrics": {"k_gate_positive": True}},
            {"seed": 1, "metrics": {"k_gate_positive": True}},
            {"seed": 2, "metrics": {"k_gate_positive": True}},
        ],
    )
    result = _run(tmp_path)
    assert result.returncode == 0


def test_mixed_seeds_are_fail_closed(tmp_path: Path) -> None:
    _write_jsonl(
        tmp_path / "experiments.jsonl",
        [
            {"seed": 0, "metrics": {"k_gate_positive": True}},
            {"seed": 1, "metrics": {"k_gate_positive": True}},
            {"seed": 2, "metrics": {"k_gate_positive": False}},
        ],
    )
    result = _run(tmp_path)
    assert result.returncode != 0
    assert "refusing Stage B" in result.stderr


def test_csv_fallback_all_seeds_positive(tmp_path: Path) -> None:
    csv_path = tmp_path / "experiments_latest.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["seed", "metrics.k_gate_positive"])
        writer.writeheader()
        writer.writerow({"seed": "0", "metrics.k_gate_positive": "true"})
        writer.writerow({"seed": "1", "metrics.k_gate_positive": "true"})
    result = _run(tmp_path)
    assert result.returncode == 0


def test_non_dict_metrics_do_not_crash_and_continue(tmp_path: Path) -> None:
    _write_jsonl(
        tmp_path / "experiments.jsonl",
        [
            {"seed": 0, "metrics": {"k_gate_positive": True}},
            {"seed": 1, "metrics": None},
            {"seed": 2, "metrics": ["not", "a", "dict"]},
            {"seed": 3, "metrics": {"k_gate_positive": True}},
        ],
    )
    result = _run(tmp_path)
    assert "AttributeError" not in result.stderr
    assert result.returncode == 0


def test_all_non_dict_metrics_are_negative(tmp_path: Path) -> None:
    _write_jsonl(
        tmp_path / "experiments.jsonl",
        [
            {"seed": 0, "metrics": None},
            {"seed": 1, "metrics": "missing"},
        ],
    )
    result = _run(tmp_path)
    assert result.returncode != 0
    assert "Traceback" not in result.stderr
    assert "negative" in result.stderr.lower() or "missing" in result.stderr.lower()


def test_csv_non_integer_seed_is_skipped_and_scan_continues(tmp_path: Path) -> None:
    csv_path = tmp_path / "experiments_latest.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["seed", "metrics.k_gate_positive"])
        writer.writeheader()
        writer.writerow({"seed": "not-an-int", "metrics.k_gate_positive": "true"})
        writer.writerow({"seed": "0", "metrics.k_gate_positive": "true"})
        writer.writerow({"seed": "1", "metrics.k_gate_positive": "true"})
    result = _run(tmp_path)
    assert "ValueError" not in result.stderr
    assert "Traceback" not in result.stderr
    assert result.returncode == 0


def test_csv_only_non_integer_seeds_are_negative(tmp_path: Path) -> None:
    csv_path = tmp_path / "experiments_latest.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["seed", "metrics.k_gate_positive"])
        writer.writeheader()
        writer.writerow({"seed": "abc", "metrics.k_gate_positive": "true"})
    result = _run(tmp_path)
    assert result.returncode != 0
    assert "Traceback" not in result.stderr
    assert "negative" in result.stderr.lower() or "missing" in result.stderr.lower()
