import pytest

pytest.importorskip("torch")
pytest.importorskip("torchvision")

import copy
from pathlib import Path
from typing import Any, cast

import torch
import torchvision
from PIL import Image

from tau_fu.vit_checkpoint_truncation import (
    CheckpointTruncationConfig,
    _apply_h0_plus_hf_tokens,
    _apply_h0_tokens,
    _apply_hf_tokens,
    _load_imagenet_splits_fast,
    collect_head_statistics,
    replace_block_with_factorized_mha,
    run_checkpoint_truncation_pilot,
    verify_factorized_equivalence,
)


def _tiny_torchvision_vit() -> torchvision.models.VisionTransformer:
    model = torchvision.models.VisionTransformer(
        image_size=16,
        patch_size=8,
        num_layers=2,
        num_heads=2,
        hidden_dim=16,
        mlp_dim=32,
        num_classes=4,
    )
    head_layer = cast("torch.nn.Linear", cast("Any", model.heads).head)
    torch.nn.init.normal_(head_layer.weight, std=0.1)
    return model


def test_factorized_mha_equivalence_and_truncation_growth_smoke() -> None:
    torch.manual_seed(0)
    base = _tiny_torchvision_vit()
    base.eval()
    images = torch.randn(8, 3, 16, 16)
    labels = torch.randint(0, 4, (8,))

    wrapped = copy.deepcopy(base)
    mha = replace_block_with_factorized_mha(wrapped, 0)
    diff = verify_factorized_equivalence(base, wrapped, images, atol=1e-5)
    assert diff <= 1e-5

    discarded = mha.truncate_head(0, 1)
    assert discarded.shape == (17, 17)

    cfg = CheckpointTruncationConfig(
        image_size=16,
        screen_images=8,
        calib_images=8,
        val_images=8,
        chunk_size=4,
        eval_batch_size=4,
        block_trunc_rank=1,
        block_grow_ranks=(4,),
        single_trunc_rank=1,
        single_grow_rank=4,
        finetune_steps=4,
        finetune_batch_size=4,
        seeds=(0,),
        sensitivity_threshold=-1.0,
        device="cpu",
    )
    progress_messages: list[str] = []
    records = run_checkpoint_truncation_pilot(
        cfg,
        model=base,
        screen_data=(images, labels),
        calib_splits={0: (images, labels)},
        val_data=(images, labels),
        on_progress=lambda _recs, msg: progress_messages.append(msg),
    )
    assert len(progress_messages) >= 3
    assert any(msg.startswith("stage1_done") for msg in progress_messages)
    assert any(r.method == "truncated_no_growth_finetuned" for r in records)
    assert any(r.method == "tau_fu_cg_global" for r in records)
    assert any(r.method == "hybrid_cg_global" for r in records)
    ft_ctrl = next(r for r in records if r.method == "truncated_no_growth_finetuned")
    ft_sec = ft_ctrl.metrics["finetune_seconds"]
    assert isinstance(ft_sec, float) and ft_sec > 0.0
    for rec in records:
        if rec.method in {"tau_fu_cg_global", "hybrid_cg_global"}:
            imm = rec.metrics["val_ce_immediate"]
            trunc = rec.metrics["trunc_val_ce"]
            assert isinstance(imm, float) and isinstance(trunc, float)
            assert imm <= trunc + 1e-5  # type: ignore[arg-type]
            assert "delta_val_ce_immediate" in rec.metrics
            assert "delta_val_ce_step100" in rec.metrics
            assert "cg_true_relative_residual" in rec.metrics
            assert "cg_converged" in rec.metrics


def test_apply_h0_plus_hf_matches_linear_combination() -> None:
    torch.manual_seed(1)
    x = torch.randn(4, 5, 6)
    y = torch.randn(6, 6)
    probs = torch.softmax(torch.randn(4, 5, 5), dim=-1)
    fused = _apply_h0_plus_hf_tokens(y, x, probs, lam_weight=0.7, chunk_size=2)
    separate = _apply_h0_tokens(y, x, chunk_size=2) + 0.7 * _apply_hf_tokens(
        y, x, probs, chunk_size=2
    )
    assert torch.allclose(fused, separate, atol=1e-5)


def test_load_imagenet_splits_fast(tmp_path: Path) -> None:
    wnids = ("n00000001", "n00000002", "n00000003")
    for split in ("train", "val"):
        for cid, wnid in enumerate(wnids):
            folder = tmp_path / split / wnid
            folder.mkdir(parents=True)
            for idx in range(2):
                img = Image.new("RGB", (32, 32), color=(cid * 60 + 20, idx * 80 + 10, 40))
                img.save(folder / f"img_{idx}.JPEG")

    screen_data, calib_splits, val_data = _load_imagenet_splits_fast(
        root=tmp_path,
        image_size=16,
        screen_images=4,
        calib_images=5,
        val_images=6,
        seeds=(0, 1),
        device=torch.device("cpu"),
    )
    assert screen_data[0].shape == (4, 3, 16, 16)
    assert screen_data[1].shape == (4,)
    assert set(calib_splits.keys()) == {0, 1}
    assert calib_splits[0][0].shape == (5, 3, 16, 16)
    assert val_data[0].shape == (6, 3, 16, 16)
    # 6 val images across 3 classes -> all 3 classes x 2 distinct images each (not all identical)
    assert sorted(val_data[1].tolist()) == [0, 0, 1, 1, 2, 2]
    for cid in range(3):
        idx0, idx1 = [i for i, lbl in enumerate(val_data[1].tolist()) if lbl == cid]
        assert not torch.equal(val_data[0][idx0], val_data[0][idx1])


def test_collect_head_statistics_restores_grad_flags_with_cpu_inputs() -> None:
    torch.manual_seed(2)
    base = _tiny_torchvision_vit()
    base.eval()
    mha = replace_block_with_factorized_mha(base, 1)
    images = torch.randn(4, 3, 16, 16)
    labels = torch.randint(0, 4, (4,))
    before_flags = [p.requires_grad for p in base.parameters()]
    x_aug, c_by_head, probs_by_head, _ = collect_head_statistics(
        model=base,
        mha=mha,
        head_indices=[0, 1],
        images=images,
        labels=labels,
        chunk_size=2,
    )
    after_flags = [p.requires_grad for p in base.parameters()]
    assert before_flags == after_flags
    assert x_aug.shape[0] == 4
    assert torch.isfinite(c_by_head[0]).all()
    assert float(torch.linalg.norm(c_by_head[0]).item()) > 0.0
    assert probs_by_head[1].shape[0] == 4
