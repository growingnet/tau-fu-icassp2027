from pathlib import Path
from unittest.mock import patch

import pytest

pytest.importorskip("torch")

import numpy as np
import torch

from tau_fu.results import ExperimentRecord, append_jsonl, write_csv
from tau_fu.vit_experiments import (
    K_BUDGET_CHECKPOINTS,
    K_BUDGET_OUTPUT_DIR,
    K_BUDGET_RANKS,
    K_GATE_RELATIVE_CE_EPS,
    PRIMARY_METHODS,
    QK_BOTTLENECK_OUTPUT_DIR,
    QK_BOTTLENECK_RANKS,
    VisionRunConfig,
    _build_model,
    _clone_adam_state_by_name,
    _eval_ce_top1,
    _k_gate_is_positive,
    _restore_pretrained,
    _synthetic_pixels,
    _train_ce_steps,
    cifar_qk_bottleneck_config,
    cifar_suite_config,
    imagenet32_suite_config,
    run_k_budget_diagnostic,
    run_vision_growth,
    shuffle_paired_tensors,
    stage_a_k_gate_is_positive,
    stats_heldout_indices,
    vision_device,
)

_GROWTH_RANKING_METHODS = frozenset(
    {
        "random_append",
        "gradient_c_append",
        "tau_fu_cg_global",
        "tau_fu_cg_append",
    }
)


def test_vision_run_one_method_on_synthetic_pixels() -> None:
    config = VisionRunConfig(
        seed=0,
        dataset="synthetic_pixels",
        image_size=8,
        patch_size=4,
        num_classes=2,
        embed_dim=8,
        depth=1,
        mlp_ratio=0.25,
        initial_rank=1,
        final_rank=3,
        value_dim=4,
        pretrain_steps=2,
        finetune_steps=2,
        batch_size=4,
        stats_size=8,
        methods=("tau_fu_cg_global",),
        output_dir="results/run_030_vit_synthetic",
    )
    records = run_vision_growth(config)
    methods = {record.method for record in records}
    assert "tau_fu_cg_global" in methods
    assert records[0].experiment == "vit_synthetic_pixels"
    metrics = next(record.metrics for record in records if record.method == "tau_fu_cg_global")
    assert "train_ce_ratio" in metrics
    assert "logit_fit_residual" in metrics
    assert "line_step" in metrics
    assert "val_ce_ratio" in metrics


def test_primary_methods_exclude_hybrid_fisher() -> None:
    assert PRIMARY_METHODS == (
        "fixed_initial",
        "random_append",
        "gradient_c_append",
        "tau_fu_cg_global",
        "tau_fu_cg_append",
    )
    assert all("hybrid" not in method for method in PRIMARY_METHODS)


def test_k_gate_runs_before_growth_ranking() -> None:
    config = VisionRunConfig(
        seed=0,
        dataset="synthetic_pixels",
        image_size=8,
        patch_size=4,
        num_classes=2,
        embed_dim=8,
        depth=1,
        mlp_ratio=0.25,
        initial_rank=1,
        final_rank=3,
        value_dim=4,
        pretrain_steps=2,
        finetune_steps=0,
        batch_size=4,
        stats_size=8,
        methods=PRIMARY_METHODS,
        k_gate=True,
        output_dir="results/run_030_vit_synthetic",
    )
    records = run_vision_growth(config)
    methods = {record.method for record in records}
    assert "fixed_initial" in methods
    assert "fixed_final_trained" in methods
    assert "k_gate_indistinguishable" in {record.method for record in records} or any(
        record.metrics.get("k_gate_positive") is not None for record in records
    )
    gate_positive = any(record.metrics.get("k_gate_positive") is True for record in records)
    if gate_positive:
        assert methods >= _GROWTH_RANKING_METHODS
    else:
        assert methods.isdisjoint(_GROWTH_RANKING_METHODS)


def test_stats_size_must_leave_heldout_train() -> None:
    config = VisionRunConfig(
        seed=0,
        dataset="synthetic_pixels",
        stats_size=32,
        train_size=32,
        methods=("fixed_initial",),
        finetune_steps=0,
        k_gate=False,
    )
    with pytest.raises(ValueError, match="held-out"):
        run_vision_growth(config)


def test_cifar_suite_config_is_stage_a() -> None:
    config = cifar_suite_config(seed=0)
    assert config.dataset == "cifar10"
    assert config.depth == 1
    assert config.mlp_ratio < 1.0
    assert config.initial_rank == 1
    assert config.methods == PRIMARY_METHODS
    assert config.k_gate is True
    assert "hybrid" not in "".join(config.methods)
    assert Path(config.output_dir) == Path("results/run_030_vit_cifar10")
    assert config.num_classes == 10
    assert config.download is False
    assert config.data_root is not None
    assert Path(config.data_root) == Path.home() / "datasets"


def test_imagenet32_suite_config_is_stage_b() -> None:
    config = imagenet32_suite_config(seed=0)
    assert config.dataset == "imagenet"
    assert config.image_size == 32
    assert config.used_classes == 100
    assert config.sample_fraction == 0.1
    assert config.k_gate is True
    assert Path(config.output_dir) == Path("results/run_031_vit_imagenet32_100class")
    assert config.num_classes == 100
    assert config.num_classes == config.used_classes
    assert config.sample_seed == 0


def test_k_gate_keeps_fixed_initial_finetuned() -> None:
    config = VisionRunConfig(
        seed=0,
        dataset="synthetic_pixels",
        image_size=8,
        patch_size=4,
        num_classes=2,
        embed_dim=8,
        depth=1,
        mlp_ratio=0.25,
        initial_rank=1,
        final_rank=3,
        value_dim=4,
        pretrain_steps=2,
        finetune_steps=2,
        batch_size=4,
        stats_size=8,
        methods=PRIMARY_METHODS,
        k_gate=True,
        output_dir="results/run_030_vit_synthetic",
    )
    with patch("tau_fu.vit_experiments._k_gate_is_positive", return_value=True):
        records = run_vision_growth(config)
    methods = [record.method for record in records]
    assert methods.count("fixed_initial") == 1
    assert "fixed_initial_finetuned" in methods
    assert "k_gate_indistinguishable" not in methods
    assert set(methods) >= _GROWTH_RANKING_METHODS


def test_stats_heldout_indices_mix_classes() -> None:
    labels = [0] * 20 + [1] * 20
    stats, heldout = stats_heldout_indices(labels, stats_size=10, sample_seed=0)
    assert {labels[index] for index in stats} == {0, 1}
    assert {labels[index] for index in heldout} == {0, 1}
    assert set(stats).isdisjoint(heldout)
    assert set(stats) | set(heldout) == set(range(len(labels)))
    assert set(labels[:10]) == {0}


def test_k_gate_is_positive_at_eps_boundary() -> None:
    baseline = 1.0
    at_eps = baseline * (1.0 - K_GATE_RELATIVE_CE_EPS)
    inside_eps = baseline * (1.0 - K_GATE_RELATIVE_CE_EPS / 2.0)
    worse_ce = baseline * (1.0 + 2.0 * K_GATE_RELATIVE_CE_EPS)
    assert _k_gate_is_positive(baseline, at_eps) is True
    assert _k_gate_is_positive(baseline, inside_eps) is False
    assert _k_gate_is_positive(baseline, worse_ce) is False


def test_stage_a_k_gate_is_positive_reads_jsonl_and_csv(tmp_path: Path) -> None:
    missing = tmp_path / "missing"
    assert stage_a_k_gate_is_positive(missing) is False

    negative_dir = tmp_path / "negative"
    append_jsonl(
        negative_dir / "experiments.jsonl",
        ExperimentRecord(
            experiment="vit_cifar10",
            method="fixed_initial",
            seed=0,
            config={},
            metrics={"k_gate_positive": False},
        ),
    )
    assert stage_a_k_gate_is_positive(negative_dir) is False

    positive_dir = tmp_path / "positive"
    append_jsonl(
        positive_dir / "experiments.jsonl",
        ExperimentRecord(
            experiment="vit_cifar10",
            method="fixed_initial",
            seed=0,
            config={},
            metrics={"k_gate_positive": True},
        ),
    )
    assert stage_a_k_gate_is_positive(positive_dir) is True

    csv_dir = tmp_path / "csv_only"
    write_csv(
        csv_dir / "experiments_latest.csv",
        [
            ExperimentRecord(
                experiment="vit_cifar10",
                method="fixed_initial",
                seed=0,
                config={},
                metrics={"k_gate_positive": True},
            )
        ],
    )
    assert stage_a_k_gate_is_positive(csv_dir) is True


def test_restore_pretrained_adam_state_is_clone_not_alias() -> None:
    config = VisionRunConfig(
        seed=0,
        dataset="synthetic_pixels",
        image_size=8,
        patch_size=4,
        num_classes=2,
        embed_dim=8,
        depth=1,
        mlp_ratio=0.25,
        initial_rank=1,
        value_dim=4,
        pretrain_steps=1,
        batch_size=4,
        train_size=8,
        methods=("fixed_initial",),
        finetune_steps=0,
    )
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    images, labels = _synthetic_pixels(config, size=8, rng=rng)
    model = _build_model(config)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    _train_ce_steps(model, optimizer, images, labels, steps=1, batch_size=4)
    pretrained_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
    cloned = _clone_adam_state_by_name(model, optimizer)
    named = dict(model.named_parameters())
    restored_model, restored_opt = _restore_pretrained(config, pretrained_state, cloned)
    restored_named = dict(restored_model.named_parameters())
    compared = 0
    for name, parameter in named.items():
        if parameter not in optimizer.state:
            continue
        original_state = optimizer.state[parameter]
        restored_state = restored_opt.state[restored_named[name]]
        for key, value in original_state.items():
            if not isinstance(value, torch.Tensor):
                assert restored_state[key] == value
                continue
            torch.testing.assert_close(restored_state[key], value)
            assert restored_state[key] is not value
            compared += 1
    assert compared > 0


def test_imagenet_suite_script_requires_stage_a_gate_or_force() -> None:
    text = Path("scripts/run_vit_imagenet32_suite.py").read_text(encoding="utf-8")
    assert "--force-stage-b" in text
    assert "stage_a_k_gate_is_positive" in text


def test_shuffle_paired_tensors_mixes_class_sorted_labels() -> None:
    images = torch.arange(40, dtype=torch.float32).view(40, 1, 1, 1).expand(40, 3, 2, 2).clone()
    labels = torch.tensor([0] * 20 + [1] * 20)
    assert set(labels[:10].tolist()) == {0}
    shuffled_images, shuffled_labels = shuffle_paired_tensors(images, labels, seed=0)
    assert set(shuffled_labels[:10].tolist()) == {0, 1}
    assert set(shuffled_labels.tolist()) == {0, 1}
    restored = shuffled_images[:, 0, 0, 0].long()
    assert torch.equal(shuffled_labels, (restored >= 20).long())


def test_stage_a_k_gate_mixed_seeds_is_negative(tmp_path: Path) -> None:
    mixed_dir = tmp_path / "mixed"
    for seed, positive in ((0, True), (1, True), (2, False)):
        append_jsonl(
            mixed_dir / "experiments.jsonl",
            ExperimentRecord(
                experiment="vit_cifar10",
                method="fixed_final_trained",
                seed=seed,
                config={},
                metrics={"k_gate_positive": positive},
            ),
        )
    assert stage_a_k_gate_is_positive(mixed_dir) is False


def test_eval_ce_top1_batched_matches_full_forward() -> None:
    config = VisionRunConfig(
        seed=0,
        dataset="synthetic_pixels",
        image_size=8,
        patch_size=4,
        num_classes=2,
        embed_dim=8,
        depth=1,
        mlp_ratio=0.25,
        initial_rank=1,
        value_dim=4,
        train_size=16,
        methods=("fixed_initial",),
        finetune_steps=0,
    )
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    images, labels = _synthetic_pixels(config, size=16, rng=rng)
    model = _build_model(config)
    model.eval()
    full = _eval_ce_top1(model, images, labels)
    batched = _eval_ce_top1(model, images, labels, batch_size=5)
    assert batched[0] == pytest.approx(full[0], rel=1e-5, abs=1e-5)
    assert batched[1] == pytest.approx(full[1], rel=1e-5, abs=1e-5)


def test_restore_pretrained_places_model_on_vision_device() -> None:
    config = VisionRunConfig(
        seed=0,
        dataset="synthetic_pixels",
        image_size=8,
        patch_size=4,
        num_classes=2,
        embed_dim=8,
        depth=1,
        mlp_ratio=0.25,
        initial_rank=1,
        value_dim=4,
        pretrain_steps=1,
        batch_size=4,
        train_size=8,
        methods=("fixed_initial",),
        finetune_steps=0,
    )
    device = vision_device()
    if torch.cuda.is_available():
        expected = "cuda"
    elif torch.backends.mps.is_available():
        expected = "mps"
    else:
        expected = "cpu"
    assert device.type == expected
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    images, labels = _synthetic_pixels(config, size=8, rng=rng)
    images = images.to(device)
    labels = labels.to(device)
    model = _build_model(config, device=device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    _train_ce_steps(model, optimizer, images, labels, steps=1, batch_size=4)
    pretrained_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
    cloned = _clone_adam_state_by_name(model, optimizer)
    restored, _optimizer = _restore_pretrained(config, pretrained_state, cloned, device=device)
    assert next(restored.parameters()).device.type == device.type


def test_k_budget_defaults_match_stage_a_architecture() -> None:
    config = cifar_suite_config(seed=0)
    assert (config.initial_rank, config.final_rank) == K_BUDGET_RANKS
    assert K_BUDGET_CHECKPOINTS[1] == config.pretrain_steps
    assert K_BUDGET_CHECKPOINTS == (0, 800, 4000, 16000, 40000)
    assert Path(K_BUDGET_OUTPUT_DIR) == Path("results/run_032_vit_cifar10_k_budget")
    assert Path(K_BUDGET_OUTPUT_DIR) != Path(config.output_dir)


def test_attention_only_config_is_free_and_drops_mlp() -> None:
    from tau_fu.vit_experiments import (
        ATTENTION_ONLY_OUTPUT_DIR,
        ATTENTION_ONLY_RANKS,
        cifar_attention_only_config,
    )

    config = cifar_attention_only_config(seed=0)
    assert config.attention_only is True
    assert config.freeze_non_qk is False
    assert config.k_gate is False
    assert config.dataset == "cifar10"
    assert Path(config.output_dir) == Path(ATTENTION_ONLY_OUTPUT_DIR)
    assert ATTENTION_ONLY_RANKS == (1, 2, 4, 8, 16)
    assert config.embed_dim == 32
    assert config.pretrain_steps == 800
    model = _build_model(config, rank=4)
    names = {name for name, _param in model.named_parameters()}
    assert not any("mlp" in name for name in names)
    assert all(param.requires_grad for param in model.parameters())


def test_qk_bottleneck_config_freezes_non_qk() -> None:
    config = cifar_qk_bottleneck_config(seed=0)
    assert config.freeze_non_qk is True
    assert config.k_gate is False
    assert config.dataset == "cifar10"
    assert Path(config.output_dir) == Path(QK_BOTTLENECK_OUTPUT_DIR)
    assert (config.initial_rank, config.final_rank) == (1, 8)
    assert QK_BOTTLENECK_RANKS == (1, 2, 4, 8)


def test_k_budget_diagnostic_trains_ranks_independently(tmp_path: Path) -> None:
    config = VisionRunConfig(
        seed=0,
        dataset="synthetic_pixels",
        image_size=8,
        patch_size=4,
        num_classes=2,
        embed_dim=8,
        depth=1,
        mlp_ratio=0.25,
        initial_rank=1,
        final_rank=2,
        value_dim=4,
        pretrain_steps=2,
        finetune_steps=0,
        batch_size=4,
        stats_size=8,
        methods=("fixed_initial",),
        output_dir=str(tmp_path / "k_budget"),
        learning_rate=0.01,
        train_size=32,
        val_size=16,
    )
    records = run_k_budget_diagnostic(config, ranks=(1, 2), checkpoints=(0, 2))
    keys = set()
    for record in records:
        rank = record.metrics["rank"]
        step = record.metrics["step"]
        assert isinstance(rank, int)
        assert isinstance(step, int)
        keys.add((record.seed, rank, step))
    assert keys == {(0, 1, 0), (0, 1, 2), (0, 2, 0), (0, 2, 2)}
    assert all("tau_fu" not in record.method for record in records)
    assert all(record.experiment.endswith("_k_budget") for record in records)
    at_two = [record for record in records if record.metrics["step"] == 2]
    assert len(at_two) == 2
    gaps = {record.metrics["relative_ce_gap"] for record in at_two}
    assert len(gaps) == 1
    gap = next(iter(gaps))
    assert isinstance(gap, float)
    ce_by_rank: dict[int, float] = {}
    for record in at_two:
        rank = record.metrics["rank"]
        val_ce = record.metrics["val_ce"]
        assert isinstance(rank, int)
        assert isinstance(val_ce, float)
        ce_by_rank[rank] = val_ce
    expected = abs(ce_by_rank[2] - ce_by_rank[1]) / ce_by_rank[1]
    assert gap == pytest.approx(expected)
    would_pass = (ce_by_rank[1] - ce_by_rank[2]) / ce_by_rank[1] >= K_GATE_RELATIVE_CE_EPS
    assert all(record.metrics["k_gate_would_pass"] is would_pass for record in at_two)
    for record in records:
        assert "train_ce" in record.metrics
        assert "train_top1" in record.metrics
        assert "val_ce" in record.metrics
        assert "val_top1" in record.metrics
        assert record.config["learning_rate"] == pytest.approx(0.01)


def test_k_budget_freeze_non_qk_shares_frozen_features(tmp_path: Path) -> None:
    config = VisionRunConfig(
        seed=0,
        dataset="synthetic_pixels",
        image_size=8,
        patch_size=4,
        num_classes=2,
        embed_dim=8,
        depth=1,
        mlp_ratio=0.25,
        initial_rank=1,
        final_rank=2,
        value_dim=4,
        pretrain_steps=2,
        finetune_steps=0,
        batch_size=4,
        stats_size=8,
        methods=("fixed_initial",),
        output_dir=str(tmp_path / "k_budget_freeze"),
        learning_rate=0.01,
        train_size=32,
        val_size=16,
        freeze_non_qk=True,
    )
    records = run_k_budget_diagnostic(config, ranks=(1, 2), checkpoints=(0, 2))
    assert all(record.config["freeze_non_qk"] is True for record in records)
    assert {record.metrics["trainable_param_count"] for record in records} == {34, 50}
    assert {record.metrics["trainable_tensor_count"] for record in records} == {4}
    assert all(record.metrics["trunk_pretrain_steps"] == 2 for record in records)
    assert all(record.metrics["head_trainable"] is True for record in records)
    rank1 = [record for record in records if record.metrics["rank"] == 1]
    ce0 = next(record.metrics["val_ce"] for record in rank1 if record.metrics["step"] == 0)
    ce2 = next(record.metrics["val_ce"] for record in rank1 if record.metrics["step"] == 2)
    top0 = next(record.metrics["val_top1"] for record in rank1 if record.metrics["step"] == 0)
    top2 = next(record.metrics["val_top1"] for record in rank1 if record.metrics["step"] == 2)
    assert isinstance(ce0, float) and isinstance(ce2, float)
    assert isinstance(top0, float) and isinstance(top2, float)
    assert ce2 < ce0
    assert top2 > top0
