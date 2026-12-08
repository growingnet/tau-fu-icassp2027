import pytest

pytest.importorskip("torch")

import torch

from tau_fu.vit import (
    TinyViT,
    copy_non_qk_weights,
    copy_qk_prefix,
    freeze_except_qk_and_head,
    freeze_non_qk,
)


def test_tiny_vit_forward_shape() -> None:
    model = TinyViT(
        image_size=32,
        patch_size=4,
        num_classes=10,
        embed_dim=32,
        depth=1,
        mlp_ratio=0.25,
        initial_rank=1,
        value_dim=16,
    )
    logits = model(torch.zeros(2, 3, 32, 32))
    assert logits.shape == (2, 10)
    assert len(model.blocks) == 1
    assert model.blocks[0].attn.w_q.shape == (32, 1)
    assert model.blocks[0].attn.w_k.shape == (32, 1)
    parameter_names = dict(model.named_parameters())
    assert "block_0.attn.w_q" in parameter_names
    assert "block_0.attn.w_o" in parameter_names


def test_attention_logits_are_unscaled_xpx() -> None:
    model = TinyViT(
        image_size=8,
        patch_size=4,
        num_classes=2,
        embed_dim=8,
        depth=1,
        mlp_ratio=0.25,
        initial_rank=2,
        value_dim=4,
    )
    _ = model(torch.zeros(1, 3, 8, 8))
    attn = model.blocks[0].attn
    tokens = attn.last_tokens
    p_matrix = attn.w_q @ attn.w_k.T
    expected = tokens @ p_matrix @ tokens.transpose(-1, -2)
    torch.testing.assert_close(attn.last_logits, expected)


def test_last_tokens_are_post_ln_and_require_grad() -> None:
    model = TinyViT(
        image_size=8,
        patch_size=4,
        num_classes=2,
        embed_dim=8,
        depth=1,
        mlp_ratio=0.25,
        initial_rank=1,
        value_dim=4,
    )
    images = torch.randn(1, 3, 8, 8)
    logits = model(images)
    attn = model.blocks[0].attn
    assert attn.last_tokens.requires_grad
    assert attn.last_logits.requires_grad
    assert logits.requires_grad
    patches = model.patch_embed(images).flatten(2).transpose(1, 2)
    cls_tokens = model.cls_token.expand(patches.shape[0], -1, -1)
    residual = torch.cat((cls_tokens, patches), dim=1) + model.pos_embed
    torch.testing.assert_close(attn.last_tokens, model.blocks[0].norm1(residual))


def test_freeze_non_qk_keeps_only_query_key_trainable() -> None:
    teacher = TinyViT(
        image_size=8,
        patch_size=4,
        num_classes=2,
        embed_dim=8,
        depth=1,
        mlp_ratio=0.25,
        initial_rank=2,
        value_dim=4,
    )
    student = TinyViT(
        image_size=8,
        patch_size=4,
        num_classes=2,
        embed_dim=8,
        depth=1,
        mlp_ratio=0.25,
        initial_rank=1,
        value_dim=4,
    )
    copy_non_qk_weights(teacher, student)
    freeze_non_qk(student)
    trainable = {name for name, param in student.named_parameters() if param.requires_grad}
    assert trainable == {"block_0.attn.w_q", "block_0.attn.w_k"}
    torch.testing.assert_close(student.blocks[0].attn.w_v, teacher.blocks[0].attn.w_v)
    assert isinstance(student.blocks[0].mlp, torch.nn.Sequential)
    assert isinstance(teacher.blocks[0].mlp, torch.nn.Sequential)
    torch.testing.assert_close(student.blocks[0].mlp[0].weight, teacher.blocks[0].mlp[0].weight)
    assert student.blocks[0].attn.w_q.shape != teacher.blocks[0].attn.w_q.shape


def test_freeze_except_qk_and_head_keeps_classifier_trainable() -> None:
    model = TinyViT(
        image_size=8,
        patch_size=4,
        num_classes=2,
        embed_dim=8,
        depth=1,
        mlp_ratio=0.25,
        initial_rank=2,
        value_dim=4,
    )
    freeze_except_qk_and_head(model)
    trainable = {name for name, param in model.named_parameters() if param.requires_grad}
    assert trainable == {
        "block_0.attn.w_q",
        "block_0.attn.w_k",
        "head.weight",
        "head.bias",
    }
    assert model.patch_embed.weight.requires_grad is False
    assert model.blocks[0].attn.w_v.requires_grad is False
    assert isinstance(model.blocks[0].mlp, torch.nn.Sequential)
    assert model.blocks[0].mlp[0].weight.requires_grad is False


def test_attention_only_block_has_no_mlp_parameters() -> None:
    model = TinyViT(
        image_size=8,
        patch_size=4,
        num_classes=2,
        embed_dim=8,
        depth=1,
        mlp_ratio=0.25,
        initial_rank=2,
        value_dim=4,
        attention_only=True,
    )
    names = {name for name, _param in model.named_parameters()}
    assert not any("mlp" in name for name in names)
    assert "block_0.attn.w_q" in names
    assert "block_0.attn.w_v" in names
    assert "block_0.attn.w_o" in names
    assert "patch_embed.weight" in names
    assert "head.weight" in names
    assert all(param.requires_grad for param in model.parameters())


def test_attention_only_forward_skips_mlp_residual() -> None:
    torch.manual_seed(0)
    model = TinyViT(
        image_size=8,
        patch_size=4,
        num_classes=2,
        embed_dim=8,
        depth=1,
        mlp_ratio=0.25,
        initial_rank=2,
        value_dim=4,
        attention_only=True,
    )
    images = torch.randn(2, 3, 8, 8)
    with torch.no_grad():
        patches = model.patch_embed(images).flatten(2).transpose(1, 2)
        cls_tokens = model.cls_token.expand(patches.shape[0], -1, -1)
        residual = torch.cat((cls_tokens, patches), dim=1) + model.pos_embed
        after_attn = residual + model.blocks[0].attn(model.blocks[0].norm1(residual))
        expected = model.head(model.norm(after_attn)[:, 0])
        actual = model(images)
    torch.testing.assert_close(actual, expected)


def test_copy_qk_prefix_keeps_pretrained_columns() -> None:
    source = TinyViT(
        image_size=8,
        patch_size=4,
        num_classes=2,
        embed_dim=8,
        depth=1,
        mlp_ratio=0.25,
        initial_rank=1,
        value_dim=4,
    )
    destination = TinyViT(
        image_size=8,
        patch_size=4,
        num_classes=2,
        embed_dim=8,
        depth=1,
        mlp_ratio=0.25,
        initial_rank=3,
        value_dim=4,
    )
    extra_q = destination.blocks[0].attn.w_q[:, 1:].detach().clone()
    copy_qk_prefix(source, destination)
    torch.testing.assert_close(destination.blocks[0].attn.w_q[:, :1], source.blocks[0].attn.w_q)
    torch.testing.assert_close(destination.blocks[0].attn.w_k[:, :1], source.blocks[0].attn.w_k)
    torch.testing.assert_close(destination.blocks[0].attn.w_q[:, 1:], extra_q)
