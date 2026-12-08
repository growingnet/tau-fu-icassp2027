"""Merge per-shard robustness JSONL files into a parent JSONL and CSV."""

from __future__ import annotations

import argparse
from pathlib import Path

from tau_fu.results import merge_jsonl_shards


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("--expected-shard-count", type=int, default=32)
    parser.add_argument("--expected-job-count", type=int, default=3480)
    args = parser.parse_args()
    count = merge_jsonl_shards(
        args.parent,
        expected_shard_count=args.expected_shard_count,
        expected_job_count=args.expected_job_count,
    )
    print(f"merged {count} records into {args.parent}")


if __name__ == "__main__":
    main()
