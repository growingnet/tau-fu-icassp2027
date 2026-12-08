import pytest

pytest.importorskip("torch")

import numpy as np
import torch
from torch import nn

from tau_fu.solvers import compute_stats_from_logit_target
from tau_fu.vit import Attention, TinyViT
from tau_fu.vit_growth import attention_logit_target, grow_attention, patch_adam_after_growth


def _tiny_model() -> TinyViT:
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
    # Zero CLS/pos make the CLS query identically 0, so Q/K get no CE gradient.
    nn.init.normal_(model.cls_token, std=0.02)
    nn.init.normal_(model.pos_embed, std=0.02)
    return model


def _grow(
    attn: Attention,
    *,
    model: TinyViT,
    images: torch.Tensor,
    labels: torch.Tensor,
    method: str,
    final_rank: int,
    ridge: float = 1e-6,
    logits: torch.Tensor | None = None,
    rng: np.random.Generator | None = None,
) -> tuple[nn.Parameter, nn.Parameter]:
    new_q, new_k, _line_step = grow_attention(
        attn,
        method=method,
        final_rank=final_rank,
        ridge=ridge,
        model=model,
        labels=labels,
        logits=model(images) if logits is None else logits,
        calibration_images=images,
        calibration_labels=labels,
        rng=rng,
    )
    return new_q, new_k


def test_attention_logit_target_matches_autograd() -> None:
    model = _tiny_model()
    images = torch.randn(2, 3, 8, 8)
    labels = torch.tensor([0, 1])
    logits = model(images)
    loss = nn.functional.cross_entropy(logits, labels)
    attn = model.blocks[0].attn
    target = attention_logit_target(attn, loss)
    expected = -torch.autograd.grad(loss, attn.last_logits, retain_graph=True)[0]
    torch.testing.assert_close(torch.as_tensor(target), expected.detach().cpu())


def test_grow_attention_replaces_parameters_and_returns_them() -> None:
    model = _tiny_model()
    images = torch.randn(2, 3, 8, 8)
    labels = torch.tensor([0, 1])
    logits = model(images)
    attn = model.blocks[0].attn
    old_q_id = id(attn.w_q)
    old_v_id = id(attn.w_v)
    old_o_id = id(attn.w_o)
    new_q, new_k = _grow(
        attn,
        model=model,
        images=images,
        labels=labels,
        method="tau_fu_cg_global",
        final_rank=4,
        logits=logits,
    )
    assert new_q.shape == (8, 4)
    assert new_k.shape == (8, 4)
    assert id(attn.w_q) == id(new_q)
    assert id(attn.w_k) == id(new_k)
    assert id(attn.w_q) != old_q_id
    assert attn.w_q.device == new_q.device
    assert attn.w_q.dtype == new_q.dtype
    assert id(attn.w_v) == old_v_id
    assert id(attn.w_o) == old_o_id
    assert attn.w_v.shape == (8, 4)
    assert attn.w_o.shape == (4, 8)


def test_adam_step_updates_new_query_key_after_global_rebuild() -> None:
    model = _tiny_model()
    images = torch.randn(2, 3, 8, 8)
    labels = torch.tensor([0, 1])
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    logits = model(images)
    attn = model.blocks[0].attn
    _grow(
        attn,
        model=model,
        images=images,
        labels=labels,
        method="tau_fu_cg_global",
        final_rank=3,
        logits=logits,
    )
    optimizer = patch_adam_after_growth(optimizer, model, attn, mode="global")
    before = attn.w_q.detach().clone()
    nn.functional.cross_entropy(model(images), labels).backward()
    optimizer.step()
    assert not torch.equal(attn.w_q.detach(), before)


def test_append_keeps_old_adam_moments() -> None:
    model = _tiny_model()
    images = torch.randn(2, 3, 8, 8)
    labels = torch.tensor([0, 1])
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    nn.functional.cross_entropy(model(images), labels).backward()
    optimizer.step()
    optimizer.zero_grad()
    attn = model.blocks[0].attn
    old_q = attn.w_q
    old_exp_avg = optimizer.state[old_q]["exp_avg"].detach().clone()
    logits = model(images)
    _grow(
        attn,
        model=model,
        images=images,
        labels=labels,
        method="tau_fu_cg_append",
        final_rank=3,
        logits=logits,
    )
    optimizer = patch_adam_after_growth(optimizer, model, attn, mode="append", old_rank=1)
    new_state = optimizer.state[attn.w_q]
    torch.testing.assert_close(new_state["exp_avg"][:, :1], old_exp_avg)
    assert torch.count_nonzero(new_state["exp_avg"][:, 1:]) == 0


def test_patch_adam_leaves_non_query_key_moments_untouched() -> None:
    model = _tiny_model()
    images = torch.randn(2, 3, 8, 8)
    labels = torch.tensor([0, 1])
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    nn.functional.cross_entropy(model(images), labels).backward()
    optimizer.step()
    optimizer.zero_grad()
    attn = model.blocks[0].attn
    value_moment = optimizer.state[attn.w_v]["exp_avg"].detach().clone()
    output_moment = optimizer.state[attn.w_o]["exp_avg"].detach().clone()
    ln_moment = optimizer.state[model.blocks[0].norm1.weight]["exp_avg"].detach().clone()
    named = dict(model.named_parameters())
    mlp_weight = named["block_0.mlp.0.weight"]
    mlp_moment = optimizer.state[mlp_weight]["exp_avg"].detach().clone()
    old_v_id = id(attn.w_v)
    logits = model(images)
    _grow(
        attn,
        model=model,
        images=images,
        labels=labels,
        method="tau_fu_cg_global",
        final_rank=3,
        logits=logits,
    )
    optimizer = patch_adam_after_growth(optimizer, model, attn, mode="global")
    assert id(attn.w_v) == old_v_id
    torch.testing.assert_close(optimizer.state[attn.w_v]["exp_avg"], value_moment)
    torch.testing.assert_close(optimizer.state[attn.w_o]["exp_avg"], output_moment)
    torch.testing.assert_close(optimizer.state[model.blocks[0].norm1.weight]["exp_avg"], ln_moment)
    torch.testing.assert_close(optimizer.state[mlp_weight]["exp_avg"], mlp_moment)


def test_random_append_changes_factors_without_requiring_loss_drop() -> None:
    torch.manual_seed(0)
    model = _tiny_model()
    images = torch.randn(2, 3, 8, 8)
    labels = torch.tensor([0, 1])
    model.eval()
    with torch.no_grad():
        before_ce = float(nn.functional.cross_entropy(model(images), labels))
    attn = model.blocks[0].attn
    old_q = attn.w_q.detach().clone()
    old_k = attn.w_k.detach().clone()
    _grow(
        attn,
        model=model,
        images=images,
        labels=labels,
        method="random_append",
        final_rank=3,
        rng=np.random.default_rng(0),
    )
    torch.testing.assert_close(attn.w_q[:, :1].detach(), old_q)
    torch.testing.assert_close(attn.w_k[:, :1].detach(), old_k)
    assert attn.w_q.shape == (8, 3)
    assert attn.w_k.shape == (8, 3)
    assert not torch.equal(attn.w_q.detach(), old_q)
    with torch.no_grad():
        after_ce = float(nn.functional.cross_entropy(model(images), labels))
    assert isinstance(before_ce, float)
    assert isinstance(after_ce, float)


def test_gradient_c_append_uses_c_as_delta_p() -> None:
    torch.manual_seed(1)
    model = _tiny_model()
    images = torch.randn(2, 3, 8, 8)
    labels = torch.tensor([0, 1])
    logits = model(images)
    attn = model.blocks[0].attn
    old_q = attn.w_q.detach().cpu().numpy().copy()
    old_k = attn.w_k.detach().cpu().numpy().copy()
    loss = nn.functional.cross_entropy(logits, labels)
    target = np.asarray(attention_logit_target(attn, loss), dtype=np.float64)
    tokens = np.asarray(attn.last_tokens.detach().cpu().numpy(), dtype=np.float64)
    stats = compute_stats_from_logit_target(tokens, target)
    _grow(
        attn,
        model=model,
        images=images,
        labels=labels,
        method="gradient_c_append",
        final_rank=3,
        logits=logits,
    )
    np.testing.assert_allclose(attn.w_q.detach().cpu().numpy()[:, :1], old_q, atol=1e-5)
    np.testing.assert_allclose(attn.w_k.detach().cpu().numpy()[:, :1], old_k, atol=1e-5)
    added_q = np.asarray(attn.w_q.detach().cpu().numpy()[:, 1:], dtype=np.float64)
    added_k = np.asarray(attn.w_k.detach().cpu().numpy()[:, 1:], dtype=np.float64)
    added_p = added_q @ added_k.T
    u_matrix, singular_values, vh = np.linalg.svd(stats.c_matrix, full_matrices=False)
    truncated = (u_matrix[:, :2] * singular_values[:2]) @ vh[:2, :]
    denom = float(np.sum(truncated * truncated))
    scale = 0.0 if denom == 0.0 else float(np.sum(added_p * truncated)) / denom
    np.testing.assert_allclose(added_p, scale * truncated, atol=1e-4)
    assert scale >= 0.0
