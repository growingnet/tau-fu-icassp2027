"""Softmax/KL robustness sweep profiles, job iteration, and Slurm sharding."""

from __future__ import annotations

import argparse
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import product
from pathlib import Path


@dataclass(frozen=True)
class SweepProfile:
    """Execution profile for a softmax robustness sweep."""

    train_size: int
    test_size: int
    pretrain_steps: int
    batch_size: int
    seeds: tuple[int, ...]
    teacher_scales: tuple[float, ...]
    temperatures: tuple[float, ...]
    sequence_lengths: tuple[int, ...]
    embedding_dims: tuple[int, ...]
    teacher_ranks: tuple[int, ...]
    stats_sizes: tuple[int, ...]


PROFILES: dict[str, SweepProfile] = {
    "smoke": SweepProfile(
        train_size=384,
        test_size=192,
        pretrain_steps=30,
        batch_size=64,
        seeds=(0,),
        teacher_scales=(5.0, 10.0),
        temperatures=(1.0,),
        sequence_lengths=(4,),
        embedding_dims=(12,),
        teacher_ranks=(4,),
        stats_sizes=(96,),
    ),
    "pilot": SweepProfile(
        train_size=1024,
        test_size=512,
        pretrain_steps=150,
        batch_size=128,
        seeds=(0, 1, 2),
        teacher_scales=(2.0, 5.0, 10.0, 20.0),
        temperatures=(0.5, 1.0, 2.0),
        sequence_lengths=(4, 8, 16),
        embedding_dims=(16, 24, 48),
        teacher_ranks=(4, 8, 16),
        stats_sizes=(128, 512),
    ),
    "overnight": SweepProfile(
        train_size=2048,
        test_size=1024,
        pretrain_steps=300,
        batch_size=128,
        seeds=tuple(range(10)),
        teacher_scales=(1.0, 2.0, 5.0, 10.0, 20.0),
        temperatures=(0.5, 1.0, 2.0),
        sequence_lengths=(4, 8, 16),
        embedding_dims=(16, 24, 48, 96),
        teacher_ranks=(4, 8, 16),
        stats_sizes=(128, 512, 1024),
    ),
}


@dataclass(frozen=True)
class SweepSpec:
    """One softmax robustness configuration before seeding/Fisher variants."""

    teacher_scale: float
    temperature: float
    sequence_length: int
    embedding_dim: int
    teacher_rank: int
    stats_size: int


def _unique_specs(specs: Iterable[SweepSpec]) -> list[SweepSpec]:
    return sorted(
        set(specs),
        key=lambda spec: (
            spec.teacher_scale,
            spec.temperature,
            spec.sequence_length,
            spec.embedding_dim,
            spec.teacher_rank,
            spec.stats_size,
        ),
    )


def _profile_specs(profile: SweepProfile, *, full_factorial: bool) -> list[SweepSpec]:
    if full_factorial:
        raw_specs = (
            SweepSpec(
                teacher_scale=teacher_scale,
                temperature=temperature,
                sequence_length=sequence_length,
                embedding_dim=embedding_dim,
                teacher_rank=teacher_rank,
                stats_size=stats_size,
            )
            for (
                teacher_scale,
                temperature,
                sequence_length,
                embedding_dim,
                teacher_rank,
                stats_size,
            ) in product(
                profile.teacher_scales,
                profile.temperatures,
                profile.sequence_lengths,
                profile.embedding_dims,
                profile.teacher_ranks,
                profile.stats_sizes,
            )
            if teacher_rank <= embedding_dim
        )
        return _unique_specs(raw_specs)

    baseline_scale = 5.0 if 5.0 in profile.teacher_scales else profile.teacher_scales[0]
    baseline_temperature = 1.0 if 1.0 in profile.temperatures else profile.temperatures[0]
    baseline_sequence = 8 if 8 in profile.sequence_lengths else profile.sequence_lengths[0]
    baseline_embedding = 24 if 24 in profile.embedding_dims else profile.embedding_dims[0]
    baseline_rank = 8 if 8 in profile.teacher_ranks else profile.teacher_ranks[0]
    baseline_stats = 512 if 512 in profile.stats_sizes else profile.stats_sizes[0]

    raw_specs: list[SweepSpec] = []
    for teacher_scale, temperature, sequence_length in product(
        profile.teacher_scales,
        profile.temperatures,
        profile.sequence_lengths,
    ):
        raw_specs.append(
            SweepSpec(
                teacher_scale=teacher_scale,
                temperature=temperature,
                sequence_length=sequence_length,
                embedding_dim=baseline_embedding,
                teacher_rank=min(baseline_rank, baseline_embedding),
                stats_size=baseline_stats,
            )
        )
    for embedding_dim, teacher_rank in product(profile.embedding_dims, profile.teacher_ranks):
        if teacher_rank <= embedding_dim:
            raw_specs.append(
                SweepSpec(
                    teacher_scale=baseline_scale,
                    temperature=baseline_temperature,
                    sequence_length=baseline_sequence,
                    embedding_dim=embedding_dim,
                    teacher_rank=teacher_rank,
                    stats_size=baseline_stats,
                )
            )
    for stats_size in profile.stats_sizes:
        raw_specs.append(
            SweepSpec(
                teacher_scale=baseline_scale,
                temperature=baseline_temperature,
                sequence_length=baseline_sequence,
                embedding_dim=baseline_embedding,
                teacher_rank=min(baseline_rank, baseline_embedding),
                stats_size=stats_size,
            )
        )
    return _unique_specs(raw_specs)


def _iter_jobs(
    specs: Sequence[SweepSpec],
    seeds: Sequence[int],
    fisher_sources: Sequence[str],
    normalizations: Sequence[str],
) -> list[tuple[SweepSpec, int, str, str]]:
    return [
        (spec, seed, fisher_source, normalization)
        for spec in specs
        for seed in seeds
        for fisher_source in fisher_sources
        for normalization in normalizations
    ]


def _shard_jobs[T](jobs: Sequence[T], *, shard_index: int, shard_count: int) -> list[T]:
    if shard_count < 1:
        raise ValueError(f"shard_count must be >= 1, got {shard_count}")
    if not 0 <= shard_index < shard_count:
        raise ValueError(f"shard_index must be in [0, {shard_count}), got {shard_index}")
    return [job for index, job in enumerate(jobs) if index % shard_count == shard_index]


def resolve_shard(
    shard_index: int | None,
    shard_count: int | None,
    environ: Mapping[str, str],
) -> tuple[int, int]:
    if shard_index is None:
        shard_index = int(environ["SLURM_ARRAY_TASK_ID"]) if "SLURM_ARRAY_TASK_ID" in environ else 0
    if shard_count is None:
        shard_count = (
            int(environ["SLURM_ARRAY_TASK_COUNT"]) if "SLURM_ARRAY_TASK_COUNT" in environ else 1
        )
    if shard_count < 1 or not 0 <= shard_index < shard_count:
        raise ValueError(f"invalid shard {shard_index}/{shard_count}")
    return shard_index, shard_count


def robustness_output_dir(
    profile: str,
    *,
    shard_index: int,
    shard_count: int,
    output_dir: Path | None = None,
) -> Path:
    base = output_dir or Path(f"results/run_020_softmax_robustness_{profile}")
    if shard_count > 1:
        return base / f"shard_{shard_index:02d}"
    return base


def prepare_run_jsonl(output_dir: Path) -> Path:
    jsonl_path = output_dir / "experiments.jsonl"
    jsonl_path.unlink(missing_ok=True)
    return jsonl_path


def build_robustness_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run softmax/KL robustness, normalized-lambda, and Fisher-source sweeps."
    )
    parser.add_argument("--profile", choices=sorted(PROFILES), default="smoke")
    parser.add_argument("--full-factorial", action="store_true")
    parser.add_argument("--seeds", type=int, nargs="*", default=None)
    parser.add_argument(
        "--fisher-sources",
        nargs="+",
        default=["teacher", "student", "blend"],
        choices=["teacher", "student", "blend"],
    )
    parser.add_argument(
        "--normalizations",
        nargs="+",
        default=["none", "trace"],
        choices=["none", "trace"],
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--shard-index", type=int, default=None)
    parser.add_argument("--shard-count", type=int, default=None)
    return parser
