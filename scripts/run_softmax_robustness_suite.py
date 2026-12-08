"""Run softmax/KL robustness, normalized-lambda, and Fisher-source sweeps."""

from __future__ import annotations

import os
from collections.abc import Sequence

from tau_fu.experiments import SoftmaxRecoveryConfig, run_softmax_recovery
from tau_fu.results import ExperimentRecord, append_jsonl, write_csv
from tau_fu.robustness_sweep import (
    PROFILES,
    _iter_jobs,
    _profile_specs,
    _shard_jobs,
    build_robustness_parser,
    prepare_run_jsonl,
    resolve_shard,
    robustness_output_dir,
)


def main() -> None:
    args = build_robustness_parser().parse_args()
    shard_index, shard_count = resolve_shard(args.shard_index, args.shard_count, os.environ)
    profile = PROFILES[args.profile]
    seeds: Sequence[int] = tuple(args.seeds) if args.seeds is not None else profile.seeds
    output_dir = robustness_output_dir(
        args.profile,
        shard_index=shard_index,
        shard_count=shard_count,
        output_dir=args.output_dir,
    )
    jsonl_path = prepare_run_jsonl(output_dir)

    specs = _profile_specs(profile, full_factorial=args.full_factorial)
    jobs = _iter_jobs(
        specs,
        seeds=seeds,
        fisher_sources=args.fisher_sources,
        normalizations=args.normalizations,
    )
    jobs = _shard_jobs(jobs, shard_index=shard_index, shard_count=shard_count)
    records: list[ExperimentRecord] = []
    total = len(jobs)
    for completed, (spec, seed, fisher_source, normalization) in enumerate(jobs, start=1):
        print(
            f"[{completed}/{total}] scale={spec.teacher_scale:g} "
            f"temp={spec.temperature:g} seq={spec.sequence_length} "
            f"e={spec.embedding_dim} rank={spec.teacher_rank} "
            f"stats={spec.stats_size} seed={seed} "
            f"fisher={fisher_source} norm={normalization}",
            flush=True,
        )
        config = SoftmaxRecoveryConfig(
            seed=seed,
            train_size=profile.train_size,
            test_size=profile.test_size,
            sequence_length=spec.sequence_length,
            embedding_dim=spec.embedding_dim,
            teacher_rank=spec.teacher_rank,
            final_rank=spec.teacher_rank,
            stats_size=min(spec.stats_size, profile.train_size),
            pretrain_steps=profile.pretrain_steps,
            batch_size=profile.batch_size,
            teacher_scale=spec.teacher_scale,
            temperature=spec.temperature,
            fisher_source=fisher_source,
            hybrid_lambda_normalization=normalization,
            output_dir=str(output_dir),
        )
        seed_records = run_softmax_recovery(config)
        for record in seed_records:
            append_jsonl(jsonl_path, record)
        records.extend(seed_records)

    write_csv(output_dir / "experiments_latest.csv", records)
    print(f"wrote {len(records)} records to {output_dir}")


if __name__ == "__main__":
    main()
