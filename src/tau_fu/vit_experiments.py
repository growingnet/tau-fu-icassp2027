"""Vision Transformer growth experiments on synthetic or real pixels."""

from __future__ import annotations

import csv
import json
import random
import time
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import cast

import numpy as np
import torch
from torch import nn

from tau_fu.data import attention_logits
from tau_fu.real_data import subset_indices
from tau_fu.results import ExperimentRecord, JsonScalar
from tau_fu.types import FloatArray
from tau_fu.vision_data import load_cifar10, load_imagefolder_splits
from tau_fu.vit import (
    Attention,
    TinyViT,
    copy_non_qk_weights,
    copy_qk_prefix,
    freeze_except_qk_and_head,
)
from tau_fu.vit_growth import attention_logit_target, grow_attention, patch_adam_after_growth

PRIMARY_METHODS = (
    "fixed_initial",
    "random_append",
    "gradient_c_append",
    "tau_fu_cg_global",
    "tau_fu_cg_append",
)

# Single-seed directional k-gate: positive when rank k' improves validation CE
# over k by at least K_GATE_RELATIVE_CE_EPS ((CE(k) - CE(k')) / CE(k) >= eps).
# Later suite scripts must honor the recorded k_gate_positive flag rather than
# rerun growth rankings when the gate is negative.
K_GATE_RELATIVE_CE_EPS = 0.02
K_BUDGET_CHECKPOINTS = (0, 800, 4000, 16000, 40000)
K_BUDGET_RANKS = (1, 8)
K_BUDGET_OUTPUT_DIR = "results/run_032_vit_cifar10_k_budget"
QK_BOTTLENECK_OUTPUT_DIR = "results/run_033_vit_cifar10_qk_bottleneck"
QK_BOTTLENECK_RANKS = (1, 2, 4, 8)
ATTENTION_ONLY_OUTPUT_DIR = "results/run_035_vit_cifar10_attention_only"
ATTENTION_ONLY_RANKS = (1, 2, 4, 8, 16)
DEFAULT_IMAGENET_ROOT = "data/imagenet"
DEFAULT_STAGE_A_DIR = Path("results/run_030_vit_cifar10")
_CIFAR_OUTPUT_DIR = "results/run_030_vit_cifar10"
_IMAGENET32_OUTPUT_DIR = "results/run_031_vit_imagenet32_100class"
_SUPPORTED_DATASETS = frozenset({"synthetic_pixels", "cifar10", "imagenet"})

_GLOBAL_GROWTH_METHODS = frozenset({"tau_fu_cg_global"})
_APPEND_GROWTH_METHODS = frozenset({"tau_fu_cg_append", "gradient_c_append", "random_append"})
_GROWTH_RANKING_METHODS = _GLOBAL_GROWTH_METHODS | _APPEND_GROWTH_METHODS


@dataclass(frozen=True)
class VisionRunConfig:
    """Config for a tiny ViT growth run on synthetic or real pixels."""

    seed: int = 0
    dataset: str = "synthetic_pixels"
    image_size: int = 8
    patch_size: int = 4
    num_classes: int = 2
    embed_dim: int = 8
    depth: int = 1
    mlp_ratio: float = 0.25
    initial_rank: int = 1
    final_rank: int = 3
    value_dim: int = 4
    pretrain_steps: int = 2
    finetune_steps: int = 2
    batch_size: int = 4
    stats_size: int = 8
    methods: tuple[str, ...] = ("tau_fu_cg_global",)
    output_dir: str = "results/run_030_vit_synthetic"
    ridge: float = 1e-6
    learning_rate: float = 1e-2
    finetune_learning_rate: float = 1e-3
    train_size: int = 32
    val_size: int = 16
    k_gate: bool = False
    used_classes: int | None = None
    sample_fraction: float | None = None
    sample_seed: int = 0
    data_root: str | None = None
    download: bool = False
    freeze_non_qk: bool = False
    attention_only: bool = False


def cifar_suite_config(
    seed: int,
    *,
    data_root: str | Path | None = None,
    output_dir: str | Path | None = None,
) -> VisionRunConfig:
    """Stage A: 1-block CIFAR-10 tiny ViT with k-gate and primary methods."""

    root = str(Path.home() / "datasets" if data_root is None else data_root)
    return VisionRunConfig(
        seed=seed,
        dataset="cifar10",
        image_size=32,
        patch_size=4,
        num_classes=10,
        embed_dim=32,
        depth=1,
        mlp_ratio=0.25,
        initial_rank=1,
        final_rank=8,
        value_dim=16,
        pretrain_steps=800,
        finetune_steps=400,
        batch_size=128,
        stats_size=512,
        methods=PRIMARY_METHODS,
        output_dir=str(output_dir) if output_dir is not None else _CIFAR_OUTPUT_DIR,
        k_gate=True,
        data_root=root,
        download=False,
        train_size=50_000,
        val_size=10_000,
    )


def cifar_qk_bottleneck_config(
    seed: int,
    *,
    data_root: str | Path | None = None,
    output_dir: str | Path | None = None,
) -> VisionRunConfig:
    """CIFAR-10 k-budget: pretrain k=1, freeze trunk, train Q/K and the head."""

    config = cifar_suite_config(seed=seed, data_root=data_root, output_dir=output_dir)
    return replace(
        config,
        output_dir=str(output_dir) if output_dir is not None else QK_BOTTLENECK_OUTPUT_DIR,
        k_gate=False,
        freeze_non_qk=True,
    )


def cifar_attention_only_config(
    seed: int,
    *,
    data_root: str | Path | None = None,
    output_dir: str | Path | None = None,
) -> VisionRunConfig:
    """CIFAR-10 k-budget with the MLP residual removed; all remaining maps free."""

    config = cifar_suite_config(seed=seed, data_root=data_root, output_dir=output_dir)
    return replace(
        config,
        output_dir=str(output_dir) if output_dir is not None else ATTENTION_ONLY_OUTPUT_DIR,
        k_gate=False,
        freeze_non_qk=False,
        attention_only=True,
    )


def imagenet32_suite_config(
    seed: int,
    *,
    data_root: str | Path | None = None,
    output_dir: str | Path | None = None,
) -> VisionRunConfig:
    """Stage B: ImageNet-32 / 100-class tiny ViT with k-gate and primary methods."""

    root = DEFAULT_IMAGENET_ROOT if data_root is None else str(data_root)
    return VisionRunConfig(
        seed=seed,
        dataset="imagenet",
        image_size=32,
        patch_size=4,
        num_classes=100,
        embed_dim=32,
        depth=1,
        mlp_ratio=0.25,
        initial_rank=1,
        final_rank=8,
        value_dim=16,
        pretrain_steps=800,
        finetune_steps=400,
        batch_size=128,
        stats_size=512,
        methods=PRIMARY_METHODS,
        output_dir=str(output_dir) if output_dir is not None else _IMAGENET32_OUTPUT_DIR,
        k_gate=True,
        used_classes=100,
        sample_fraction=0.1,
        sample_seed=0,
        data_root=root,
        download=False,
        train_size=13_000,
        val_size=5_000,
    )


def vision_device() -> torch.device:
    """Return CUDA, then MPS, else CPU so suite jobs use the allocated accelerator."""

    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def shuffle_paired_tensors(
    images: torch.Tensor,
    labels: torch.Tensor,
    *,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Permute images and labels together so class-sorted folders mix in training."""

    generator = torch.Generator()
    generator.manual_seed(seed)
    perm = torch.randperm(images.shape[0], generator=generator).to(device=images.device)
    return images[perm], labels[perm]


def stats_heldout_indices(
    labels: Sequence[int],
    *,
    stats_size: int,
    sample_seed: int,
) -> tuple[list[int], list[int]]:
    """Split train indices so stats and held-out both mix classes.

    ``stats_size`` is approximate: stratified rounding in ``subset_indices``
    can change the count by a few examples per class.
    """

    n_labels = len(labels)
    if stats_size >= n_labels:
        msg = "stats_size must be smaller than train_size so held-out train CE is distinct."
        raise ValueError(msg)
    fraction = stats_size / n_labels
    stats = subset_indices(
        labels,
        used_classes=None,
        sample_fraction=fraction,
        sample_seed=sample_seed,
    )
    if stats is None:
        msg = "stats subset requires a sample fraction."
        raise RuntimeError(msg)
    stats_set = set(stats)
    heldout = [index for index in range(n_labels) if index not in stats_set]
    rng = random.Random(sample_seed)
    shuffled_stats = list(stats)
    rng.shuffle(shuffled_stats)
    rng.shuffle(heldout)
    return shuffled_stats, heldout


def stage_a_k_gate_is_positive(stage_a_dir: Path) -> bool:
    """Return whether every Stage A seed recorded a positive k-gate.

    Mixed seeds are fail-closed: one negative seed refuses Stage B unless
    ``--force-stage-b`` is passed. Missing traces are also negative.
    """

    flags_by_seed = _k_gate_flags_by_seed(Path(stage_a_dir))
    if not flags_by_seed:
        return False
    return all(flags_by_seed.values())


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
                flag = payload.get("metrics", {}).get("k_gate_positive")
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
                seed = int(seed_raw)
                flags[seed] = flags.get(seed, True) and _flag_is_true(flag)
        return flags
    return {}


def _flag_is_true(value: object) -> bool:
    if value is True:
        return True
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes"}
    return False


def run_vision_growth(config: VisionRunConfig) -> list[ExperimentRecord]:
    """Pretrain a tiny ViT, optionally k-gate, then grow ``blocks[0].attn``."""

    if config.dataset not in _SUPPORTED_DATASETS:
        allowed = ", ".join(sorted(_SUPPORTED_DATASETS))
        msg = f"Unsupported dataset {config.dataset!r}; expected one of {allowed}."
        raise ValueError(msg)
    if config.final_rank <= config.initial_rank:
        msg = "final_rank must be larger than initial_rank."
        raise ValueError(msg)

    torch.manual_seed(config.seed)
    rng = np.random.default_rng(config.seed)
    device = vision_device()
    train_images, train_labels, val_images, val_labels = _load_split_tensors(config, rng)
    train_images, train_labels = shuffle_paired_tensors(
        train_images, train_labels, seed=config.seed
    )
    stats_index, heldout_index = stats_heldout_indices(
        [int(label) for label in train_labels.tolist()],
        stats_size=config.stats_size,
        sample_seed=config.seed,
    )
    stats_images = train_images[stats_index].to(device)
    stats_labels = train_labels[stats_index].to(device)
    heldout_images = train_images[heldout_index].to(device)
    heldout_labels = train_labels[heldout_index].to(device)
    train_images = train_images.to(device)
    train_labels = train_labels.to(device)
    val_images = val_images.to(device)
    val_labels = val_labels.to(device)

    model = _build_model(config, device=device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    _train_ce_steps(
        model,
        optimizer,
        train_images,
        train_labels,
        steps=config.pretrain_steps,
        batch_size=config.batch_size,
    )
    train_ce_before, train_top1_before = _eval_ce_top1(
        model, heldout_images, heldout_labels, batch_size=config.batch_size
    )
    val_ce_before, val_top1_before = _eval_ce_top1(
        model, val_images, val_labels, batch_size=config.batch_size
    )
    pretrained_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
    pretrained_opt_state = _clone_adam_state_by_name(model, optimizer)

    records: list[ExperimentRecord] = []
    k_gate_positive: bool | None = None
    if config.k_gate:
        k_gate_positive, gate_records = _run_k_gate(
            config,
            train_images=train_images,
            train_labels=train_labels,
            heldout_images=heldout_images,
            heldout_labels=heldout_labels,
            val_images=val_images,
            val_labels=val_labels,
            train_ce_before=train_ce_before,
            train_top1_before=train_top1_before,
            val_ce_before=val_ce_before,
            val_top1_before=val_top1_before,
            device=device,
        )
        records.extend(gate_records)
        if not k_gate_positive:
            return records

    for method in config.methods:
        skip_unfinetuned = bool(config.k_gate and method == "fixed_initial")
        if skip_unfinetuned and config.finetune_steps == 0:
            continue
        model, optimizer = _restore_pretrained(
            config, pretrained_state, pretrained_opt_state, device=device
        )
        start = time.perf_counter()
        record, optimizer = _grow_one_method(
            config,
            method=method,
            model=model,
            optimizer=optimizer,
            stats_images=stats_images,
            stats_labels=stats_labels,
            heldout_images=heldout_images,
            heldout_labels=heldout_labels,
            val_images=val_images,
            val_labels=val_labels,
            train_ce_before=train_ce_before,
            train_top1_before=train_top1_before,
            val_ce_before=val_ce_before,
            val_top1_before=val_top1_before,
            start=start,
            k_gate_positive=k_gate_positive,
        )
        if not skip_unfinetuned:
            records.append(record)
        if config.finetune_steps > 0:
            _train_ce_steps(
                model,
                optimizer,
                train_images,
                train_labels,
                steps=config.finetune_steps,
                batch_size=config.batch_size,
            )
            train_ce_after, train_top1_after = _eval_ce_top1(
                model, heldout_images, heldout_labels, batch_size=config.batch_size
            )
            val_ce_after, val_top1_after = _eval_ce_top1(
                model, val_images, val_labels, batch_size=config.batch_size
            )
            residual = record.metrics["logit_fit_residual"]
            line_step = record.metrics["line_step"]
            if not isinstance(residual, float):
                msg = "logit_fit_residual must be a float."
                raise TypeError(msg)
            if not isinstance(line_step, float):
                msg = "line_step must be a float."
                raise TypeError(msg)
            records.append(
                _vision_record(
                    config,
                    method=f"{method}_finetuned",
                    train_ce_before=train_ce_before,
                    train_ce_after=train_ce_after,
                    val_ce_before=val_ce_before,
                    val_ce_after=val_ce_after,
                    train_top1_before=train_top1_before,
                    train_top1_after=train_top1_after,
                    val_top1_before=val_top1_before,
                    val_top1_after=val_top1_after,
                    logit_fit_residual=residual,
                    line_step=line_step,
                    elapsed_seconds=time.perf_counter() - start,
                    k_gate_positive=k_gate_positive,
                )
            )
    return records


def _run_k_gate(
    config: VisionRunConfig,
    *,
    train_images: torch.Tensor,
    train_labels: torch.Tensor,
    heldout_images: torch.Tensor,
    heldout_labels: torch.Tensor,
    val_images: torch.Tensor,
    val_labels: torch.Tensor,
    train_ce_before: float,
    train_top1_before: float,
    val_ce_before: float,
    val_top1_before: float,
    device: torch.device,
) -> tuple[bool, list[ExperimentRecord]]:
    start = time.perf_counter()
    torch.manual_seed(config.seed)
    final_model = _build_model(config, rank=config.final_rank, device=device)
    final_optimizer = torch.optim.Adam(final_model.parameters(), lr=config.learning_rate)
    _train_ce_steps(
        final_model,
        final_optimizer,
        train_images,
        train_labels,
        steps=config.pretrain_steps,
        batch_size=config.batch_size,
    )
    train_ce_final, train_top1_final = _eval_ce_top1(
        final_model, heldout_images, heldout_labels, batch_size=config.batch_size
    )
    val_ce_final, val_top1_final = _eval_ce_top1(
        final_model, val_images, val_labels, batch_size=config.batch_size
    )
    k_gate_positive = _k_gate_is_positive(val_ce_before, val_ce_final)
    elapsed_seconds = time.perf_counter() - start
    records = [
        _vision_record(
            config,
            method="fixed_initial",
            train_ce_before=train_ce_before,
            train_ce_after=train_ce_before,
            val_ce_before=val_ce_before,
            val_ce_after=val_ce_before,
            train_top1_before=train_top1_before,
            train_top1_after=train_top1_before,
            val_top1_before=val_top1_before,
            val_top1_after=val_top1_before,
            logit_fit_residual=0.0,
            line_step=0.0,
            elapsed_seconds=elapsed_seconds,
            k_gate_positive=k_gate_positive,
        ),
        _vision_record(
            config,
            method="fixed_final_trained",
            train_ce_before=train_ce_before,
            train_ce_after=train_ce_final,
            val_ce_before=val_ce_before,
            val_ce_after=val_ce_final,
            train_top1_before=train_top1_before,
            train_top1_after=train_top1_final,
            val_top1_before=val_top1_before,
            val_top1_after=val_top1_final,
            logit_fit_residual=0.0,
            line_step=0.0,
            elapsed_seconds=elapsed_seconds,
            k_gate_positive=k_gate_positive,
        ),
    ]
    if k_gate_positive and config.finetune_steps > 0:
        _train_ce_steps(
            final_model,
            final_optimizer,
            train_images,
            train_labels,
            steps=config.finetune_steps,
            batch_size=config.batch_size,
        )
        ft_train_ce, ft_train_top1 = _eval_ce_top1(
            final_model, heldout_images, heldout_labels, batch_size=config.batch_size
        )
        ft_val_ce, ft_val_top1 = _eval_ce_top1(
            final_model, val_images, val_labels, batch_size=config.batch_size
        )
        records.append(
            _vision_record(
                config,
                method="fixed_final_trained_finetuned",
                train_ce_before=train_ce_before,
                train_ce_after=ft_train_ce,
                val_ce_before=val_ce_before,
                val_ce_after=ft_val_ce,
                train_top1_before=train_top1_before,
                train_top1_after=ft_train_top1,
                val_top1_before=val_top1_before,
                val_top1_after=ft_val_top1,
                logit_fit_residual=0.0,
                line_step=0.0,
                elapsed_seconds=time.perf_counter() - start,
                k_gate_positive=k_gate_positive,
            )
        )
    if not k_gate_positive:
        records.append(
            _vision_record(
                config,
                method="k_gate_indistinguishable",
                train_ce_before=train_ce_before,
                train_ce_after=train_ce_final,
                val_ce_before=val_ce_before,
                val_ce_after=val_ce_final,
                train_top1_before=train_top1_before,
                train_top1_after=train_top1_final,
                val_top1_before=val_top1_before,
                val_top1_after=val_top1_final,
                logit_fit_residual=0.0,
                line_step=0.0,
                elapsed_seconds=elapsed_seconds,
                k_gate_positive=False,
            )
        )
    return k_gate_positive, records


def run_k_budget_diagnostic(
    config: VisionRunConfig,
    *,
    ranks: Sequence[int] | None = None,
    checkpoints: Sequence[int] | None = None,
) -> list[ExperimentRecord]:
    """Train rank variants and log CE at budget checkpoints.

    With ``freeze_non_qk``, first pretrain a min-rank trunk for
    ``pretrain_steps``, then freeze patch/MLP/V/O/norms and keep the
    classifier plus query/key factors trainable.
    """

    resolved_ranks = tuple(K_BUDGET_RANKS if ranks is None else ranks)
    resolved_checkpoints = tuple(K_BUDGET_CHECKPOINTS if checkpoints is None else checkpoints)
    if len(resolved_ranks) < 2:
        msg = "k-budget diagnostic compares at least two ranks."
        raise ValueError(msg)
    if resolved_checkpoints[0] != 0:
        msg = "checkpoints must start at step 0."
        raise ValueError(msg)
    if any(
        later < earlier
        for earlier, later in zip(resolved_checkpoints, resolved_checkpoints[1:], strict=False)
    ):
        msg = "checkpoints must be nondecreasing."
        raise ValueError(msg)

    torch.manual_seed(config.seed)
    rng = np.random.default_rng(config.seed)
    device = vision_device()
    train_images, train_labels, val_images, val_labels = _load_split_tensors(config, rng)
    train_images, train_labels = shuffle_paired_tensors(
        train_images, train_labels, seed=config.seed
    )
    train_images = train_images.to(device)
    train_labels = train_labels.to(device)
    val_images = val_images.to(device)
    val_labels = val_labels.to(device)

    low_rank = min(resolved_ranks)
    high_rank = max(resolved_ranks)
    shared_trunk: TinyViT | None = None
    if config.freeze_non_qk:
        torch.manual_seed(config.seed)
        shared_trunk = _build_model(config, rank=low_rank, device=device)
        trunk_optimizer = torch.optim.Adam(shared_trunk.parameters(), lr=config.learning_rate)
        if config.pretrain_steps > 0:
            _train_ce_steps(
                shared_trunk,
                trunk_optimizer,
                train_images,
                train_labels,
                steps=config.pretrain_steps,
                batch_size=config.batch_size,
            )
    snapshots: dict[tuple[int, int], dict[str, float]] = {}
    trainable_counts: dict[int, int] = {}
    trainable_tensor_counts: dict[int, int] = {}
    for rank in resolved_ranks:
        torch.manual_seed(config.seed)
        model = _build_model(config, rank=rank, device=device)
        if config.freeze_non_qk:
            if shared_trunk is None:
                msg = "freeze_non_qk requires a shared trunk model."
                raise RuntimeError(msg)
            copy_non_qk_weights(shared_trunk, model)
            copy_qk_prefix(shared_trunk, model)
            freeze_except_qk_and_head(model)
        trainable = _trainable_parameters(model)
        trainable_counts[rank] = sum(parameter.numel() for parameter in trainable)
        trainable_tensor_counts[rank] = len(trainable)
        optimizer = torch.optim.Adam(trainable, lr=config.learning_rate)
        trained_steps = 0
        for checkpoint in resolved_checkpoints:
            if checkpoint > trained_steps:
                _train_ce_steps(
                    model,
                    optimizer,
                    train_images,
                    train_labels,
                    steps=checkpoint - trained_steps,
                    batch_size=config.batch_size,
                )
                trained_steps = checkpoint
            train_ce, train_top1 = _eval_ce_top1(
                model, train_images, train_labels, batch_size=config.batch_size
            )
            val_ce, val_top1 = _eval_ce_top1(
                model, val_images, val_labels, batch_size=config.batch_size
            )
            snapshots[(rank, checkpoint)] = {
                "train_ce": train_ce,
                "train_top1": train_top1,
                "val_ce": val_ce,
                "val_top1": val_top1,
            }
            print(
                f"k_budget seed={config.seed} rank={rank} step={checkpoint} "
                f"val_ce={val_ce:.4f} val_top1={val_top1:.4f}",
                flush=True,
            )

    payload = asdict(config)
    payload["methods"] = ",".join(config.methods)
    payload["k_budget_ranks"] = ",".join(str(rank) for rank in resolved_ranks)
    payload["k_budget_checkpoints"] = ",".join(str(step) for step in resolved_checkpoints)

    records: list[ExperimentRecord] = []
    for rank, checkpoint in (
        (rank, step) for rank in resolved_ranks for step in resolved_checkpoints
    ):
        metrics = snapshots[(rank, checkpoint)]
        low_ce = snapshots[(low_rank, checkpoint)]["val_ce"]
        high_ce = snapshots[(high_rank, checkpoint)]["val_ce"]
        relative_gap = abs(high_ce - low_ce) / low_ce if low_ce > 0.0 else float("nan")
        signed_improvement = (low_ce - high_ce) / low_ce if low_ce > 0.0 else float("nan")
        k_gate_helps = _k_gate_is_positive(low_ce, high_ce)
        k_gate_distinguishable = _k_gate_is_distinguishable(low_ce, high_ce)
        records.append(
            ExperimentRecord(
                experiment=f"{_experiment_name(config)}_k_budget",
                method=f"fixed_rank_{rank}",
                seed=config.seed,
                config=cast("dict[str, JsonScalar]", payload),
                metrics={
                    "rank": rank,
                    "step": checkpoint,
                    "train_ce": metrics["train_ce"],
                    "train_top1": metrics["train_top1"],
                    "val_ce": metrics["val_ce"],
                    "val_top1": metrics["val_top1"],
                    "relative_ce_gap": relative_gap,
                    "signed_relative_ce_improvement": signed_improvement,
                    "k_gate_helps": k_gate_helps,
                    "k_gate_distinguishable": k_gate_distinguishable,
                    "k_gate_would_pass": k_gate_helps,
                    "k_gate_relative_ce_eps": K_GATE_RELATIVE_CE_EPS,
                    "trainable_param_count": trainable_counts[rank],
                    "trainable_tensor_count": trainable_tensor_counts[rank],
                    "trunk_pretrain_steps": (config.pretrain_steps if config.freeze_non_qk else 0),
                    "head_trainable": config.freeze_non_qk,
                    "attention_only": config.attention_only,
                },
            )
        )
    return records


def _k_gate_is_distinguishable(val_ce_initial: float, val_ce_final: float) -> bool:
    """Return whether ``|CE(k') - CE(k)| / CE(k)`` meets ``K_GATE_RELATIVE_CE_EPS``."""

    if val_ce_initial <= 0.0:
        msg = "val CE at k=initial_rank must be positive."
        raise ValueError(msg)
    relative_gap = abs(val_ce_final - val_ce_initial) / val_ce_initial
    return relative_gap >= K_GATE_RELATIVE_CE_EPS


def _k_gate_is_positive(val_ce_initial: float, val_ce_final: float) -> bool:
    """Return whether higher rank ``k'`` directionally improves val CE over ``k``."""

    if val_ce_initial <= 0.0:
        msg = "val CE at k=initial_rank must be positive."
        raise ValueError(msg)
    relative_improvement = (val_ce_initial - val_ce_final) / val_ce_initial
    return relative_improvement >= K_GATE_RELATIVE_CE_EPS


def _build_model(
    config: VisionRunConfig,
    *,
    rank: int | None = None,
    device: torch.device | None = None,
) -> TinyViT:
    model = TinyViT(
        image_size=config.image_size,
        patch_size=config.patch_size,
        num_classes=config.num_classes,
        embed_dim=config.embed_dim,
        depth=config.depth,
        mlp_ratio=config.mlp_ratio,
        initial_rank=config.initial_rank if rank is None else rank,
        value_dim=config.value_dim,
        attention_only=config.attention_only,
    )
    if device is None:
        return model
    return model.to(device)


def _trainable_parameters(model: TinyViT) -> list[nn.Parameter]:
    return [parameter for parameter in model.parameters() if parameter.requires_grad]


def _clone_adam_state_by_name(
    model: TinyViT, optimizer: torch.optim.Adam
) -> dict[str, dict[str, object]]:
    id_to_name = {id(parameter): name for name, parameter in model.named_parameters()}
    cloned: dict[str, dict[str, object]] = {}
    for parameter, state in optimizer.state.items():
        name = id_to_name.get(id(parameter))
        if name is None:
            continue
        cloned[name] = _clone_optimizer_state(state)
    return cloned


def _clone_optimizer_state(
    state: dict[str, object], *, device: torch.device | None = None
) -> dict[str, object]:
    cloned: dict[str, object] = {}
    for key, value in state.items():
        if isinstance(value, torch.Tensor):
            tensor = value.detach().clone()
            cloned[key] = tensor if device is None else tensor.to(device)
        else:
            cloned[key] = value
    return cloned


def _restore_pretrained(
    config: VisionRunConfig,
    pretrained_state: dict[str, torch.Tensor],
    pretrained_opt_state: dict[str, dict[str, object]],
    *,
    device: torch.device | None = None,
) -> tuple[TinyViT, torch.optim.Adam]:
    resolved = device
    model = _build_model(config, device=resolved)
    model.load_state_dict(pretrained_state)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    named_params = dict(model.named_parameters())
    for name, state in pretrained_opt_state.items():
        optimizer.state[named_params[name]] = _clone_optimizer_state(state, device=resolved)
    return model, optimizer


def _synthetic_pixels(
    config: VisionRunConfig,
    *,
    size: int,
    rng: np.random.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    images = rng.integers(
        0, 256, size=(size, 3, config.image_size, config.image_size), dtype=np.uint8
    )
    labels = rng.integers(0, config.num_classes, size=(size,), dtype=np.int64)
    return torch.from_numpy(images).float() / 255.0, torch.from_numpy(labels)


def _train_ce_steps(
    model: TinyViT,
    optimizer: torch.optim.Adam,
    images: torch.Tensor,
    labels: torch.Tensor,
    *,
    steps: int,
    batch_size: int,
) -> None:
    model.train()
    n_images = images.shape[0]
    step_size = min(batch_size, n_images)
    perm = torch.randperm(n_images, device=images.device)
    for step in range(steps):
        start = (step * step_size) % n_images
        if start == 0 and step > 0:
            perm = torch.randperm(n_images, device=images.device)
        indices = perm[torch.arange(start, start + step_size, device=images.device) % n_images]
        optimizer.zero_grad()
        loss = nn.functional.cross_entropy(model(images[indices]), labels[indices])
        loss.backward()
        optimizer.step()


def _eval_ce_top1(
    model: TinyViT,
    images: torch.Tensor,
    labels: torch.Tensor,
    *,
    batch_size: int | None = None,
) -> tuple[float, float]:
    was_training = model.training
    model.eval()
    n_images = images.shape[0]
    step_size = n_images if batch_size is None else min(batch_size, n_images)
    total_loss = 0.0
    total_correct = 0.0
    try:
        with torch.no_grad():
            for start in range(0, n_images, step_size):
                batch_images = images[start : start + step_size]
                batch_labels = labels[start : start + step_size]
                logits = model(batch_images)
                total_loss += float(
                    nn.functional.cross_entropy(logits, batch_labels, reduction="sum")
                )
                total_correct += float((logits.argmax(dim=-1) == batch_labels).sum())
    finally:
        model.train(was_training)
    return total_loss / n_images, total_correct / n_images


def _grow_one_method(
    config: VisionRunConfig,
    *,
    method: str,
    model: TinyViT,
    optimizer: torch.optim.Adam,
    stats_images: torch.Tensor,
    stats_labels: torch.Tensor,
    heldout_images: torch.Tensor,
    heldout_labels: torch.Tensor,
    val_images: torch.Tensor,
    val_labels: torch.Tensor,
    train_ce_before: float,
    train_top1_before: float,
    val_ce_before: float,
    val_top1_before: float,
    start: float,
    k_gate_positive: bool | None,
) -> tuple[ExperimentRecord, torch.optim.Adam]:
    line_step = 0.0
    logit_fit_residual = 0.0
    if method in _GROWTH_RANKING_METHODS:
        attn = model.blocks[0].attn
        was_training = model.training
        model.eval()
        try:
            logits = model(stats_images)
            loss = nn.functional.cross_entropy(logits, stats_labels)
            target = np.asarray(attention_logit_target(attn, loss), dtype=np.float64)
            tokens = np.asarray(attn.last_tokens.detach().cpu().numpy(), dtype=np.float64)
            p_before = _p_matrix(attn)
            _new_q, _new_k, line_step = grow_attention(
                attn,
                method=method,
                final_rank=config.final_rank,
                ridge=config.ridge,
                model=model,
                labels=stats_labels,
                logits=logits,
                calibration_images=stats_images,
                calibration_labels=stats_labels,
                rng=np.random.default_rng(config.seed),
            )
            delta_p = _p_matrix(attn) - p_before
            fitted = attention_logits(tokens, delta_p)
            logit_fit_residual = _relative_frobenius(target, fitted)
        finally:
            model.train(was_training)

        if method in _APPEND_GROWTH_METHODS:
            optimizer = patch_adam_after_growth(
                optimizer,
                model,
                attn,
                mode="append",
                old_rank=config.initial_rank,
            )
        elif method in _GLOBAL_GROWTH_METHODS:
            optimizer = patch_adam_after_growth(optimizer, model, attn, mode="global")
    elif method != "fixed_initial":
        msg = f"Unknown vision method {method!r}."
        raise ValueError(msg)
    for group in optimizer.param_groups:
        group["lr"] = config.finetune_learning_rate

    train_ce_after, train_top1_after = _eval_ce_top1(
        model, heldout_images, heldout_labels, batch_size=config.batch_size
    )
    val_ce_after, val_top1_after = _eval_ce_top1(
        model, val_images, val_labels, batch_size=config.batch_size
    )
    record = _vision_record(
        config,
        method=method,
        train_ce_before=train_ce_before,
        train_ce_after=train_ce_after,
        val_ce_before=val_ce_before,
        val_ce_after=val_ce_after,
        train_top1_before=train_top1_before,
        train_top1_after=train_top1_after,
        val_top1_before=val_top1_before,
        val_top1_after=val_top1_after,
        logit_fit_residual=logit_fit_residual,
        line_step=line_step,
        elapsed_seconds=time.perf_counter() - start,
        k_gate_positive=k_gate_positive,
    )
    return record, optimizer


def _p_matrix(attn: Attention) -> FloatArray:
    weight_q = np.asarray(attn.w_q.detach().cpu().numpy(), dtype=np.float64)
    weight_k = np.asarray(attn.w_k.detach().cpu().numpy(), dtype=np.float64)
    return weight_q @ weight_k.T


def _relative_frobenius(target: FloatArray, fitted: FloatArray) -> float:
    denom = float(np.linalg.norm(target))
    if denom == 0.0:
        msg = "Target Frobenius norm is zero."
        raise ValueError(msg)
    return float(np.linalg.norm(target - fitted) / denom)


def _vision_record(
    config: VisionRunConfig,
    *,
    method: str,
    train_ce_before: float,
    train_ce_after: float,
    val_ce_before: float,
    val_ce_after: float,
    train_top1_before: float,
    train_top1_after: float,
    val_top1_before: float,
    val_top1_after: float,
    logit_fit_residual: float,
    line_step: float,
    elapsed_seconds: float,
    k_gate_positive: bool | None = None,
) -> ExperimentRecord:
    payload = asdict(config)
    payload["methods"] = ",".join(config.methods)
    metrics: dict[str, JsonScalar] = {
        "train_ce_before": train_ce_before,
        "train_ce_after": train_ce_after,
        "train_ce_ratio": train_ce_after / train_ce_before,
        "val_ce_before": val_ce_before,
        "val_ce_after": val_ce_after,
        "val_ce_ratio": val_ce_after / val_ce_before,
        "train_top1_before": train_top1_before,
        "train_top1_after": train_top1_after,
        "val_top1_before": val_top1_before,
        "val_top1_after": val_top1_after,
        "logit_fit_residual": logit_fit_residual,
        "line_step": line_step,
        "elapsed_seconds": elapsed_seconds,
    }
    if k_gate_positive is not None:
        metrics["k_gate_positive"] = k_gate_positive
    return ExperimentRecord(
        experiment=_experiment_name(config),
        method=method,
        seed=config.seed,
        config=cast("dict[str, JsonScalar]", payload),
        metrics=metrics,
    )


def _experiment_name(config: VisionRunConfig) -> str:
    if config.dataset == "imagenet":
        return f"vit_imagenet{config.image_size}"
    return f"vit_{config.dataset}"


def _load_split_tensors(
    config: VisionRunConfig,
    rng: np.random.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if config.dataset == "synthetic_pixels":
        train_images, train_labels = _synthetic_pixels(config, size=config.train_size, rng=rng)
        val_images, val_labels = _synthetic_pixels(config, size=config.val_size, rng=rng)
        return train_images, train_labels, val_images, val_labels
    if config.dataset == "cifar10":
        root = config.data_root if config.data_root is not None else str(Path.home() / "datasets")
        train_set, val_set = load_cifar10(root=root, download=config.download)
        train_images, train_labels = _dataset_to_tensors(train_set)
        val_images, val_labels = _dataset_to_tensors(val_set)
        return train_images, train_labels, val_images, val_labels
    if config.dataset == "imagenet":
        if config.data_root is None:
            msg = "imagenet requires data_root."
            raise ValueError(msg)
        if config.used_classes is None:
            msg = "imagenet requires used_classes."
            raise ValueError(msg)
        train_set, val_set = load_imagefolder_splits(
            config.data_root,
            image_size=config.image_size,
            used_classes=config.used_classes,
            sample_fraction=config.sample_fraction,
            sample_seed=config.sample_seed,
        )
        train_images, train_labels = _dataset_to_tensors(train_set)
        val_images, val_labels = _dataset_to_tensors(val_set)
        return train_images, train_labels, val_images, val_labels
    msg = f"Unsupported dataset {config.dataset!r}."
    raise ValueError(msg)


def _dataset_to_tensors(dataset: object) -> tuple[torch.Tensor, torch.Tensor]:
    images: list[torch.Tensor] = []
    labels: list[int] = []
    for image, label in cast(Iterable[tuple[torch.Tensor, int]], dataset):
        images.append(image)
        labels.append(int(label))
    return torch.stack(images), torch.tensor(labels, dtype=torch.int64)
