"""Pretrained ViT-B/16 head-truncation and real-CE growth pilot (Package 2).

Replaces a torchvision ``EncoderBlock.self_attention`` (``nn.MultiheadAttention``)
with ``FactorizedMHA``, preserving exact forward behavior in homogeneous augmented
coordinates ``X_aug = [X, 1]``, then screens layer/head truncation sensitivity and
evaluates one-shot TAU-FU, hybrid Student-Fisher TAU-FU, Gradient-C, and
Gesmundo-Maile baselines under real ImageNet cross-entropy.
"""

from __future__ import annotations

import copy
import math
import os
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import torch
from PIL import Image
from torch import Tensor, nn

from tau_fu.results import ExperimentRecord

GrowthTargetMode = Literal["block", "single_head"]
ConstraintMode = Literal["append", "global"]

STEP_SCALE_MULTIPLIERS: tuple[float, ...] = (
    0.0,
    0.125,
    0.25,
    0.5,
    1.0,
    2.0,
)
HYBRID_LAMBDA_REL_GRID: tuple[float, ...] = (0.25, 1.0)


@dataclass(frozen=True)
class CheckpointTruncationConfig:
    """Configuration for the 3-stage ViT-B/16 head-truncation pilot."""

    imagenet_root: str = ""
    weights_name: str = "ViT_B_16_Weights.IMAGENET1K_V1"
    image_size: int = 224
    screen_images: int = 128
    calib_images: int = 256
    val_images: int = 2000
    chunk_size: int = 64
    stats_batch_size: int = 16
    eval_batch_size: int = 64
    block_trunc_rank: int = 4
    block_grow_ranks: tuple[int, ...] = (16, 32)
    single_trunc_rank: int = 1
    single_grow_rank: int = 16
    ridge_rel: float = 1e-3
    cg_tolerance: float = 1e-3
    cg_max_iterations: int = 80
    cg_max_seconds: float = 120.0
    finetune_steps: int = 100
    finetune_batch_size: int = 32
    finetune_lr: float = 3e-4
    seeds: tuple[int, ...] = (0, 1, 2)
    sensitivity_threshold: float = 0.01
    device: str = "cuda"


def _augmented_tokens(x: Tensor) -> Tensor:
    ones = torch.ones((x.shape[0], x.shape[1], 1), dtype=x.dtype, device=x.device)
    return torch.cat([x, ones], dim=-1)


class FactorizedMHA(nn.Module):
    """Exact factorized replacement for ``nn.MultiheadAttention`` (self-attention).

    Absorbs ``d_head ** (-1/4)`` into both ``w_q_heads[h]`` and ``w_k_heads[h]``
    and appends a constant 1 feature to the input tokens so Q/K projections and
    biases are represented uniformly as ``P_h = W_Q,h W_K,h^T`` of shape
    ``[E + 1, E + 1]``. Value and output projections are copied verbatim.
    """

    def __init__(self, mha: nn.MultiheadAttention) -> None:
        super().__init__()
        if not mha.batch_first:
            msg = "FactorizedMHA requires batch_first=True."
            raise ValueError(msg)
        self.embed_dim = int(mha.embed_dim)
        self.num_heads = int(mha.num_heads)
        self.head_dim = self.embed_dim // self.num_heads
        self.aug_dim = self.embed_dim + 1
        self.capture_logits = False
        self.last_aug_tokens: Tensor | None = None
        self.last_logits: list[Tensor] = []

        in_w = mha.in_proj_weight.detach()
        in_b = (
            mha.in_proj_bias.detach()
            if mha.in_proj_bias is not None
            else torch.zeros(3 * self.embed_dim, dtype=in_w.dtype, device=in_w.device)
        )
        w_q_all, w_k_all, w_v_all = in_w.chunk(3, dim=0)
        b_q_all, b_k_all, b_v_all = in_b.chunk(3, dim=0)

        scale_root = self.head_dim**-0.25
        w_q_list: list[nn.Parameter] = []
        w_k_list: list[nn.Parameter] = []
        for head_idx in range(self.num_heads):
            sl = slice(head_idx * self.head_dim, (head_idx + 1) * self.head_dim)
            w_q_h = torch.cat([w_q_all[sl].T, b_q_all[sl].unsqueeze(0)], dim=0) * scale_root
            w_k_h = torch.cat([w_k_all[sl].T, b_k_all[sl].unsqueeze(0)], dim=0) * scale_root
            w_q_list.append(nn.Parameter(w_q_h.clone()))
            w_k_list.append(nn.Parameter(w_k_h.clone()))

        self.w_q_heads = nn.ParameterList(w_q_list)
        self.w_k_heads = nn.ParameterList(w_k_list)
        self.w_v = nn.Parameter(w_v_all.T.clone())
        self.b_v = nn.Parameter(b_v_all.clone())
        self.out_proj = copy.deepcopy(mha.out_proj)

    def head_p_matrix(self, head_idx: int) -> Tensor:
        """Return ``P_h = W_Q,h W_K,h^T`` on CPU/current device in float64."""

        w_q = self.w_q_heads[head_idx].detach().to(dtype=torch.float64)
        w_k = self.w_k_heads[head_idx].detach().to(dtype=torch.float64)
        return w_q @ w_k.T

    def set_head_factors(self, head_idx: int, w_q: Tensor, w_k: Tensor) -> None:
        """Replace one head's query/key Parameter tensors."""

        ref = self.w_q_heads[head_idx]
        self.w_q_heads[head_idx] = nn.Parameter(w_q.to(device=ref.device, dtype=ref.dtype).clone())
        self.w_k_heads[head_idx] = nn.Parameter(w_k.to(device=ref.device, dtype=ref.dtype).clone())

    def truncate_head(self, head_idx: int, rank: int) -> Tensor:
        """Truncate one head to ``rank`` via SVD of ``P_h``; return discarded piece."""

        p_orig = self.head_p_matrix(head_idx)
        w_q_t, w_k_t = svd_factorize_p_torch(p_orig, rank)
        self.set_head_factors(head_idx, w_q_t, w_k_t)
        p_trunc = w_q_t.to(torch.float64) @ w_k_t.to(torch.float64).T
        return p_orig - p_trunc

    def forward(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        need_weights: bool = False,
        **kwargs: object,
    ) -> tuple[Tensor, Tensor | None]:
        """Compute factorized multi-head self-attention matching ``nn.MultiheadAttention``."""

        del key, value, kwargs
        batch_size, seq_len, _ = query.shape
        x_aug = _augmented_tokens(query)
        v_all = torch.matmul(query, self.w_v) + self.b_v
        v_heads = v_all.view(batch_size, seq_len, self.num_heads, self.head_dim)

        if self.capture_logits:
            self.last_aug_tokens = x_aug.detach()
            self.last_logits = []

        head_ranks = {p.shape[1] for p in self.w_q_heads}
        if not self.capture_logits and len(head_ranks) == 1:
            w_q_stack = torch.stack(list(self.w_q_heads), dim=0)  # [H, D, r]
            w_k_stack = torch.stack(list(self.w_k_heads), dim=0)  # [H, D, r]
            x_bh = x_aug.unsqueeze(1)  # [B, 1, S, D]
            q_proj = torch.matmul(x_bh, w_q_stack)  # [B, H, S, r]
            k_proj = torch.matmul(x_bh, w_k_stack)  # [B, H, S, r]
            logits = torch.matmul(q_proj, k_proj.transpose(-1, -2))  # [B, H, S, S]
            attn = torch.softmax(logits, dim=-1)
            v_bh = v_heads.permute(0, 2, 1, 3)  # [B, H, S, head_dim]
            out_bh = torch.matmul(attn, v_bh)  # [B, H, S, head_dim]
            concat = out_bh.permute(0, 2, 1, 3).reshape(batch_size, seq_len, self.embed_dim)
            return self.out_proj(concat), None

        head_outputs: list[Tensor] = []
        for head_idx in range(self.num_heads):
            q_proj = torch.matmul(x_aug, self.w_q_heads[head_idx])
            k_proj = torch.matmul(x_aug, self.w_k_heads[head_idx])
            logits = torch.matmul(q_proj, k_proj.transpose(-1, -2))
            if self.capture_logits:
                if not logits.requires_grad:
                    logits = logits.requires_grad_(True)
                else:
                    logits.retain_grad()
                self.last_logits.append(logits)
            attn = torch.softmax(logits, dim=-1)
            head_outputs.append(torch.matmul(attn, v_heads[:, :, head_idx, :]))

        concat = torch.cat(head_outputs, dim=-1)
        out = self.out_proj(concat)
        if need_weights:
            return out, None
        return out, None


def svd_factorize_p_torch(p_matrix: Tensor, rank: int) -> tuple[Tensor, Tensor]:
    """Return ``(W_Q, W_K)`` of shape ``[aug_dim, rank]`` from truncated SVD."""

    u, singular_values, vh = torch.linalg.svd(p_matrix.to(dtype=torch.float64), full_matrices=False)
    sel_s = singular_values[:rank]
    root_s = torch.sqrt(torch.clamp(sel_s, min=0.0))
    w_q = u[:, :rank] * root_s.unsqueeze(0)
    w_k = vh[:rank, :].T * root_s.unsqueeze(0)
    return w_q, w_k


def svd_append_factors_torch(
    w_q_old: Tensor,
    w_k_old: Tensor,
    delta_p: Tensor,
    added_rank: int,
    *,
    scale: float,
) -> tuple[Tensor, Tensor]:
    """Append rank-``added_rank`` SVD factors of ``scale * delta_p`` to old columns."""

    u, singular_values, vh = torch.linalg.svd(delta_p.to(dtype=torch.float64), full_matrices=False)
    sel_s = singular_values[:added_rank]
    root_s = torch.sqrt(torch.clamp(scale * sel_s, min=0.0))
    u_q = (u[:, :added_rank] * root_s.unsqueeze(0)).to(device=w_q_old.device, dtype=w_q_old.dtype)
    u_k = (vh[:added_rank, :].T * root_s.unsqueeze(0)).to(
        device=w_k_old.device, dtype=w_k_old.dtype
    )
    return torch.cat([w_q_old.detach(), u_q], dim=1), torch.cat([w_k_old.detach(), u_k], dim=1)


def _encoder_layers(model: nn.Module) -> nn.ModuleList:
    any_model = cast("Any", model)
    return cast("nn.ModuleList", any_model.encoder.layers)


def replace_block_with_factorized_mha(model: nn.Module, layer_idx: int) -> FactorizedMHA:
    """Replace ``model.encoder.layers[layer_idx].self_attention`` in place."""

    block = cast("Any", _encoder_layers(model)[layer_idx])
    mha = block.self_attention
    if isinstance(mha, FactorizedMHA):
        return mha
    assert isinstance(mha, nn.MultiheadAttention)
    factorized = FactorizedMHA(mha).to(
        device=mha.in_proj_weight.device,
        dtype=mha.in_proj_weight.dtype,
    )
    block.self_attention = factorized
    return factorized


def verify_factorized_equivalence(
    orig_model: nn.Module,
    wrapped_model: nn.Module,
    sample_images: Tensor,
    *,
    atol: float = 1e-4,
) -> float:
    """Assert wrapped FactorizedMHA matches original ViT logits within ``atol``."""

    orig_model.eval()
    wrapped_model.eval()
    orig_dev = next(orig_model.parameters()).device
    wrap_dev = next(wrapped_model.parameters()).device
    with torch.no_grad():
        orig_logits = orig_model(sample_images.to(orig_dev))
        wrap_logits = wrapped_model(sample_images.to(wrap_dev)).to(orig_logits.device)
        max_diff = float(torch.max(torch.abs(orig_logits - wrap_logits)).item())
    if not math.isfinite(max_diff) or max_diff > atol:
        msg = f"FactorizedMHA equivalence failed: max_diff={max_diff} > atol={atol}."
        raise RuntimeError(msg)
    return max_diff


def evaluate_ce_and_top1(
    model: nn.Module,
    images: Tensor,
    labels: Tensor,
    *,
    batch_size: int = 64,
) -> tuple[float, float]:
    """Evaluate cross-entropy loss and top-1 accuracy on ``(images, labels)``."""

    was_training = model.training
    model.eval()
    model_device = next(model.parameters()).device
    total_ce = 0.0
    total_correct = 0
    total_count = images.shape[0]
    with torch.no_grad():
        for start in range(0, total_count, batch_size):
            end = min(start + batch_size, total_count)
            logits = model(images[start:end].to(model_device))
            batch_labels = labels[start:end].to(model_device)
            total_ce += float(
                nn.functional.cross_entropy(logits, batch_labels, reduction="sum").item()
            )
            preds = logits.argmax(dim=-1)
            total_correct += int((preds == batch_labels).sum().item())
    model.train(was_training)
    return total_ce / total_count, total_correct / total_count


def _inner_fp64(a: Tensor, b: Tensor) -> float:
    return float(torch.sum(a.to(torch.float64) * b.to(torch.float64)).item())


def solve_cg_operator_torch(
    *,
    rhs: Tensor,
    matvec: Callable[[Tensor], Tensor],
    tolerance: float = 1e-4,
    max_iterations: int = 150,
    max_seconds: float = 120.0,
) -> tuple[Tensor, int, float, bool]:
    """Solve an SPD linear system ``matvec(X) = rhs`` with FP64 scalar CG.

    Returns ``(delta_p, iterations_used, true_relative_residual, converged)``.
    """

    delta_p = torch.zeros_like(rhs)
    rhs_norm_sq = _inner_fp64(rhs, rhs)
    if not math.isfinite(rhs_norm_sq):
        return delta_p, 0, float("nan"), False
    if rhs_norm_sq == 0.0:
        return delta_p, 0, 0.0, True

    deadline = time.monotonic() + max_seconds
    residual = rhs.clone()
    residual_sq = rhs_norm_sq
    direction = residual.clone()
    iterations_used = 0

    with torch.no_grad():
        for iteration in range(1, max_iterations + 1):
            if time.monotonic() >= deadline:
                break
            iterations_used = iteration
            ap = matvec(direction)
            denom = _inner_fp64(direction, ap)
            if denom <= 0.0 or not math.isfinite(denom):
                break
            alpha = residual_sq / denom
            delta_p.add_(alpha * direction)
            residual.subtract_(alpha * ap)
            new_residual_sq = _inner_fp64(residual, residual)
            rel_res = math.sqrt(new_residual_sq / rhs_norm_sq)
            if rel_res <= tolerance:
                break
            beta = new_residual_sq / residual_sq
            direction = residual + beta * direction
            residual_sq = new_residual_sq

        true_res = rhs - matvec(delta_p)
        true_rel_res = math.sqrt(_inner_fp64(true_res, true_res) / rhs_norm_sq)
        converged = bool(math.isfinite(true_rel_res) and true_rel_res <= tolerance)

    return delta_p, iterations_used, true_rel_res, converged


def collect_head_statistics(
    *,
    model: nn.Module,
    mha: FactorizedMHA,
    head_indices: list[int],
    images: Tensor,
    labels: Tensor,
    chunk_size: int = 32,
) -> tuple[Tensor, dict[int, Tensor], dict[int, Tensor], float]:
    """Accumulate ``x_aug``, per-head ``C_h``, and truncated student softmax rows.

    Returns ``(x_aug_cpu, c_by_head, probs_by_head, stats_seconds)``.
    ``x_aug_cpu`` and ``probs_by_head[h]`` are stored on CPU or GPU depending on
    image device (here kept on ``images.device`` because ``N <= 256`` fits
    comfortably in GPU memory: ``256 * 197 * 769 * 4B ~ 155 MiB``).
    """

    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    n_samples = images.shape[0]
    aug_dim = mha.aug_dim

    c_by_head: dict[int, Tensor] = {
        h: torch.zeros((aug_dim, aug_dim), dtype=torch.float32, device=device) for h in head_indices
    }
    x_chunks: list[Tensor] = []
    prob_chunks: dict[int, list[Tensor]] = {h: [] for h in head_indices}

    prev_req_grad = [(param, param.requires_grad) for param in model.parameters()]
    for param, _ in prev_req_grad:
        param.requires_grad_(False)

    t0 = time.perf_counter()
    mha.capture_logits = True
    try:
        for start in range(0, n_samples, chunk_size):
            end = min(start + chunk_size, n_samples)
            batch_x = images[start:end].to(device)
            batch_y = labels[start:end].to(device)
            model.zero_grad(set_to_none=True)
            with torch.enable_grad():
                logits = model(batch_x)
                ce_sum = nn.functional.cross_entropy(logits, batch_y, reduction="sum")
                selected_logits = [mha.last_logits[h] for h in head_indices]
                grads = torch.autograd.grad(ce_sum, selected_logits, retain_graph=False)
            assert mha.last_aug_tokens is not None
            x_aug_batch = mha.last_aug_tokens.detach()
            x_chunks.append(x_aug_batch)
            for h_idx, grad_l in zip(head_indices, grads, strict=True):
                target_h = (-grad_l).detach()
                tmp = torch.matmul(target_h, x_aug_batch)
                c_by_head[h_idx].add_(
                    torch.matmul(x_aug_batch.reshape(-1, aug_dim).T, tmp.reshape(-1, aug_dim))
                )
                probs_h = torch.softmax(mha.last_logits[h_idx].detach(), dim=-1)
                prob_chunks[h_idx].append(probs_h)
            mha.last_logits = []
            mha.last_aug_tokens = None
    finally:
        mha.capture_logits = False
        model.zero_grad(set_to_none=True)
        for param, req in prev_req_grad:
            param.requires_grad_(req)
        model.train(was_training)

    for h_idx in head_indices:
        c_by_head[h_idx].div_(n_samples)

    x_aug_all = torch.cat(x_chunks, dim=0)
    probs_by_head = {h: torch.cat(prob_chunks[h], dim=0) for h in head_indices}
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    stats_seconds = time.perf_counter() - t0
    return x_aug_all, c_by_head, probs_by_head, stats_seconds


def _apply_h0_tokens(
    y_mat: Tensor,
    x_aug: Tensor,
    *,
    chunk_size: int,
) -> Tensor:
    n_samples, _, dim = x_aug.shape
    acc = torch.zeros_like(y_mat)
    with torch.no_grad():
        for start in range(0, n_samples, chunk_size):
            xb = x_aug[start : min(start + chunk_size, n_samples)]
            xy = torch.matmul(xb, y_mat)
            dl = torch.matmul(xy, xb.transpose(-1, -2))
            tmp = torch.matmul(dl, xb)
            acc.add_(torch.matmul(xb.reshape(-1, dim).T, tmp.reshape(-1, dim)))
    return acc / n_samples


def _apply_hf_tokens(
    y_mat: Tensor,
    x_aug: Tensor,
    probs: Tensor,
    *,
    chunk_size: int,
) -> Tensor:
    n_samples, _, dim = x_aug.shape
    acc = torch.zeros_like(y_mat)
    with torch.no_grad():
        for start in range(0, n_samples, chunk_size):
            end = min(start + chunk_size, n_samples)
            xb = x_aug[start:end]
            pb = probs[start:end]
            xy = torch.matmul(xb, y_mat)
            dl = torch.matmul(xy, xb.transpose(-1, -2))
            row_mean = torch.sum(pb * dl, dim=-1, keepdim=True)
            weighted = pb * (dl - row_mean)
            tmp = torch.matmul(weighted, xb)
            acc.add_(torch.matmul(xb.reshape(-1, dim).T, tmp.reshape(-1, dim)))
    return acc / n_samples


def _apply_h0_plus_hf_tokens(
    y_mat: Tensor,
    x_aug: Tensor,
    probs: Tensor,
    *,
    lam_weight: float,
    chunk_size: int,
) -> Tensor:
    n_samples, _, dim = x_aug.shape
    acc = torch.zeros_like(y_mat)
    with torch.no_grad():
        for start in range(0, n_samples, chunk_size):
            end = min(start + chunk_size, n_samples)
            xb = x_aug[start:end]
            pb = probs[start:end]
            xy = torch.matmul(xb, y_mat)
            dl = torch.matmul(xy, xb.transpose(-1, -2))
            row_mean = torch.sum(pb * dl, dim=-1, keepdim=True)
            combined = dl + lam_weight * pb * (dl - row_mean)
            tmp = torch.matmul(combined, xb)
            acc.add_(torch.matmul(xb.reshape(-1, dim).T, tmp.reshape(-1, dim)))
    return acc / n_samples


def _estimate_h0_and_hf_traces(
    x_aug: Tensor,
    probs: Tensor,
    *,
    chunk_size: int,
) -> tuple[float, float]:
    h0_tr, hf_map = _estimate_h0_and_hf_traces_batch(x_aug, {0: probs}, chunk_size=chunk_size)
    return h0_tr, hf_map[0]


def _estimate_h0_and_hf_traces_batch(
    x_aug: Tensor,
    probs_by_head: dict[int, Tensor],
    *,
    chunk_size: int,
) -> tuple[float, dict[int, float]]:
    n_samples = x_aug.shape[0]
    h0_sum = 0.0
    hf_sums: dict[int, float] = {h: 0.0 for h in probs_by_head}
    with torch.no_grad():
        for start in range(0, n_samples, chunk_size):
            end = min(start + chunk_size, n_samples)
            xb = x_aug[start:end].to(dtype=torch.float32)
            # Token Gram G_b = X_b X_b^T [B, S, S]
            gram = torch.matmul(xb, xb.transpose(-1, -2))
            tok_norm_sq = torch.diagonal(gram, dim1=-2, dim2=-1)
            sample_tr = tok_norm_sq.sum(dim=-1)
            h0_sum += float(torch.sum(sample_tr * sample_tr).item())

            tok_norm_col = tok_norm_sq.unsqueeze(-1)
            for h, probs_h in probs_by_head.items():
                pb = probs_h[start:end].to(dtype=torch.float32)
                f_diag = torch.matmul(pb, tok_norm_col).squeeze(-1)
                f_rank1 = torch.sum(pb * torch.matmul(pb, gram), dim=-1)
                hf_sums[h] += float(torch.sum(tok_norm_sq * (f_diag - f_rank1)).item())
    return h0_sum / n_samples, {h: val / n_samples for h, val in hf_sums.items()}


def _discarded_subspace_alignment(
    p_current: Tensor,
    p_trunc: Tensor,
    p_discarded: Tensor,
    *,
    rank: int,
) -> float:
    """Measure cosine overlap between ``p_current - p_trunc`` and ``p_discarded``."""

    recovered = (p_current - p_trunc).to(dtype=torch.float64)
    target = p_discarded.to(dtype=torch.float64)
    if float(torch.linalg.norm(recovered).item()) < 1e-12:
        return 0.0
    u_rec, _, vh_rec = torch.linalg.svd(recovered, full_matrices=False)
    u_tgt, _, vh_tgt = torch.linalg.svd(target, full_matrices=False)
    k = min(rank, u_rec.shape[1], u_tgt.shape[1])
    if k <= 0:
        return 0.0
    left_ov = u_rec[:, :k].T @ u_tgt[:, :k]
    right_ov = vh_rec[:k, :] @ vh_tgt[:k, :].T
    return 0.5 * (
        float(torch.sum(left_ov * left_ov).item()) / k
        + float(torch.sum(right_ov * right_ov).item()) / k
    )


def _mean_subspace_alignment(
    mha: FactorizedMHA,
    head_indices: list[int],
    p_trunc_map: dict[int, Tensor],
    p_discarded_map: dict[int, Tensor],
    added_rank: int,
) -> float:
    scores = [
        _discarded_subspace_alignment(
            mha.head_p_matrix(h),
            p_trunc_map[h],
            p_discarded_map[h],
            rank=added_rank,
        )
        for h in head_indices
    ]
    return float(sum(scores) / len(scores))


def _save_head_state(
    mha: FactorizedMHA, head_indices: list[int]
) -> dict[int, tuple[Tensor, Tensor]]:
    return {
        h: (mha.w_q_heads[h].detach().clone(), mha.w_k_heads[h].detach().clone())
        for h in head_indices
    }


def _restore_head_state(
    mha: FactorizedMHA,
    saved: dict[int, tuple[Tensor, Tensor]],
) -> None:
    for h, (w_q, w_k) in saved.items():
        mha.set_head_factors(h, w_q, w_k)


def _apply_scaled_step_to_heads(
    *,
    mha: FactorizedMHA,
    head_indices: list[int],
    base_state: dict[int, tuple[Tensor, Tensor]],
    delta_p_map: dict[int, Tensor],
    mode: ConstraintMode,
    target_rank: int,
    scale: float,
) -> None:
    for h in head_indices:
        w_q_old, w_k_old = base_state[h]
        old_rank = int(w_q_old.shape[1])
        delta_p = delta_p_map[h]
        if mode == "global":
            p_old = w_q_old.to(torch.float64) @ w_k_old.to(torch.float64).T
            new_q, new_k = svd_factorize_p_torch(
                p_old + scale * delta_p.to(torch.float64), target_rank
            )
        else:
            added = target_rank - old_rank
            new_q, new_k = svd_append_factors_torch(w_q_old, w_k_old, delta_p, added, scale=scale)
        mha.set_head_factors(h, new_q, new_k)


def _select_calib_step(
    *,
    model: nn.Module,
    mha: FactorizedMHA,
    head_indices: list[int],
    base_state: dict[int, tuple[Tensor, Tensor]],
    delta_p_map: dict[int, Tensor],
    x_aug: Tensor,
    c_by_head: dict[int, Tensor],
    calib_images: Tensor,
    calib_labels: Tensor,
    mode: ConstraintMode,
    target_rank: int,
    chunk_size: int,
    eval_batch_size: int,
) -> tuple[float, float]:
    # Compute Newton quadratic reference scale across grown heads
    num = 0.0
    den = 0.0
    for h in head_indices:
        dp = delta_p_map[h]
        num += _inner_fp64(c_by_head[h], dp)
        h_dp = _apply_h0_tokens(dp, x_aug, chunk_size=chunk_size)
        den += _inner_fp64(dp, h_dp)
    alpha0 = num / den if den > 1e-30 and num > 0.0 else 1.0
    alpha0 = min(max(alpha0, 1e-6), 1e4)

    best_scale = 0.0
    _restore_head_state(mha, base_state)
    best_ce, _ = evaluate_ce_and_top1(model, calib_images, calib_labels, batch_size=eval_batch_size)
    for mult in STEP_SCALE_MULTIPLIERS[1:]:
        cand_scale = alpha0 * mult
        _apply_scaled_step_to_heads(
            mha=mha,
            head_indices=head_indices,
            base_state=base_state,
            delta_p_map=delta_p_map,
            mode=mode,
            target_rank=target_rank,
            scale=cand_scale,
        )
        ce, _ = evaluate_ce_and_top1(model, calib_images, calib_labels, batch_size=eval_batch_size)
        if ce < best_ce:
            best_ce = ce
            best_scale = cand_scale

    _apply_scaled_step_to_heads(
        mha=mha,
        head_indices=head_indices,
        base_state=base_state,
        delta_p_map=delta_p_map,
        mode=mode,
        target_rank=target_rank,
        scale=best_scale,
    )
    return best_scale, best_ce


def _finetune_qk_heads(
    *,
    model: nn.Module,
    mha: FactorizedMHA,
    head_indices: list[int],
    old_rank: int,
    mode: ConstraintMode,
    calib_images: Tensor,
    calib_labels: Tensor,
    val_images: Tensor,
    val_labels: Tensor,
    steps: int,
    batch_size: int,
    lr: float,
    seed: int,
    eval_batch_size: int,
) -> tuple[float, float, float, float, float]:
    """Fine-tune only ``w_q_heads[h], w_k_heads[h]`` for ``h in head_indices``."""

    for param in model.parameters():
        param.requires_grad_(False)
    trainable: list[nn.Parameter] = []
    for h in head_indices:
        mha.w_q_heads[h].requires_grad_(True)
        mha.w_k_heads[h].requires_grad_(True)
        trainable.extend([mha.w_q_heads[h], mha.w_k_heads[h]])

    optimizer = torch.optim.Adam(trainable, lr=lr)
    rng = np.random.default_rng(seed + 7919)
    n_calib = calib_images.shape[0]
    model_device = next(model.parameters()).device

    val_ce_step25 = float("nan")
    val_ce_step50 = float("nan")
    t0 = time.perf_counter()
    model.eval()
    for step_idx in range(1, steps + 1):
        idx = torch.as_tensor(
            rng.integers(0, n_calib, size=min(batch_size, n_calib)),
            dtype=torch.long,
            device=calib_images.device,
        )
        optimizer.zero_grad(set_to_none=True)
        logits = model(calib_images[idx].to(model_device))
        loss = nn.functional.cross_entropy(logits, calib_labels[idx].to(model_device))
        loss.backward()
        if mode == "append":
            for p in trainable:
                if p.grad is not None:
                    p.grad[:, :old_rank].zero_()
        optimizer.step()
        if step_idx == min(25, steps):
            val_ce_step25, _ = evaluate_ce_and_top1(
                model, val_images, val_labels, batch_size=eval_batch_size
            )
        if step_idx == min(50, steps):
            val_ce_step50, _ = evaluate_ce_and_top1(
                model, val_images, val_labels, batch_size=eval_batch_size
            )
    if model_device.type == "cuda":
        torch.cuda.synchronize(model_device)
    finetune_seconds = time.perf_counter() - t0
    val_ce_final, val_top1_final = evaluate_ce_and_top1(
        model, val_images, val_labels, batch_size=eval_batch_size
    )
    return val_ce_step25, val_ce_step50, val_ce_final, val_top1_final, finetune_seconds


def _run_conditions_for_truncation(
    *,
    base_model: nn.Module,
    layer_idx: int,
    head_indices: list[int],
    target_mode: GrowthTargetMode,
    trunc_rank: int,
    grow_ranks: tuple[int, ...],
    calib_images: Tensor,
    calib_labels: Tensor,
    val_images: Tensor,
    val_labels: Tensor,
    intact_val_ce: float,
    intact_val_top1: float,
    config: CheckpointTruncationConfig,
    seed: int,
    all_records: list[ExperimentRecord],
    on_progress: Callable[[list[ExperimentRecord], str], None] | None = None,
) -> list[ExperimentRecord]:
    """Solve shared deltas once per truncation, then evaluate all ``grow_ranks``."""

    model = copy.deepcopy(base_model)
    model_device = next(model.parameters()).device
    mha = replace_block_with_factorized_mha(model, layer_idx)
    p_trunc_map: dict[int, Tensor] = {}
    p_discarded_map: dict[int, Tensor] = {}
    for h in head_indices:
        p_discarded_map[h] = mha.truncate_head(h, trunc_rank)
        p_trunc_map[h] = mha.head_p_matrix(h)

    trunc_state = _save_head_state(mha, head_indices)
    trunc_val_ce, trunc_val_top1 = evaluate_ce_and_top1(
        model, val_images, val_labels, batch_size=config.eval_batch_size
    )

    x_aug, c_by_head, probs_by_head, stats_seconds = collect_head_statistics(
        model=model,
        mha=mha,
        head_indices=head_indices,
        images=calib_images,
        labels=calib_labels,
        chunk_size=config.stats_batch_size,
    )

    # Pre-solve delta_P once per truncation for TAU-FU (Euclidean) and each Hybrid lambda
    t_solve_start = time.perf_counter()
    h0_tr, hf_tr_by_head = _estimate_h0_and_hf_traces_batch(
        x_aug, probs_by_head, chunk_size=config.chunk_size
    )
    mu_eff = config.ridge_rel * (h0_tr / max(mha.aug_dim * mha.aug_dim, 1))
    tau_fu_deltas: dict[int, Tensor] = {}
    tau_fu_cg_iters: list[int] = []
    tau_fu_cg_resids: list[float] = []
    tau_fu_cg_conv: list[bool] = []
    for h in head_indices:
        dp, iters, true_rel_res, converged = solve_cg_operator_torch(
            rhs=c_by_head[h],
            matvec=lambda y, mu=mu_eff: (
                _apply_h0_tokens(y, x_aug, chunk_size=config.chunk_size) + mu * y
            ),
            tolerance=config.cg_tolerance,
            max_iterations=config.cg_max_iterations,
            max_seconds=config.cg_max_seconds,
        )
        tau_fu_deltas[h] = dp
        tau_fu_cg_iters.append(iters)
        tau_fu_cg_resids.append(true_rel_res)
        tau_fu_cg_conv.append(converged)
    if model_device.type == "cuda":
        torch.cuda.synchronize(model_device)
    tau_fu_solve_seconds = time.perf_counter() - t_solve_start

    t_hyb_cg_start = time.perf_counter()
    hyb_deltas_by_lam: dict[float, dict[int, Tensor]] = {}
    hyb_cg_stats_by_lam: dict[float, tuple[float, float, bool]] = {}
    for lam_rel in HYBRID_LAMBDA_REL_GRID:
        cand_deltas: dict[int, Tensor] = {}
        lam_iters: list[int] = []
        lam_resids: list[float] = []
        lam_conv: list[bool] = []
        for h in head_indices:
            hf_tr = hf_tr_by_head[h]
            lam_eff = lam_rel * (h0_tr / max(hf_tr, 1e-12))
            probs_h = probs_by_head[h]
            dp, iters, true_rel_res, converged = solve_cg_operator_torch(
                rhs=c_by_head[h],
                matvec=lambda y, mu=mu_eff, lw=lam_eff, ph=probs_h: (
                    _apply_h0_plus_hf_tokens(
                        y,
                        x_aug,
                        ph,
                        lam_weight=lw,
                        chunk_size=config.chunk_size,
                    )
                    + mu * y
                ),
                tolerance=config.cg_tolerance,
                max_iterations=config.cg_max_iterations,
                max_seconds=config.cg_max_seconds,
            )
            cand_deltas[h] = dp
            lam_iters.append(iters)
            lam_resids.append(true_rel_res)
            lam_conv.append(converged)
        hyb_deltas_by_lam[lam_rel] = cand_deltas
        hyb_cg_stats_by_lam[lam_rel] = (
            float(sum(lam_iters) / len(lam_iters)),
            float(max(lam_resids)),
            bool(all(lam_conv)),
        )
    if model_device.type == "cuda":
        torch.cuda.synchronize(model_device)
    hyb_cg_seconds = time.perf_counter() - t_hyb_cg_start

    methods_spec: list[tuple[str, ConstraintMode, str]] = [
        ("truncated_no_growth", "append", "none"),
        ("truncated_no_growth_finetuned", "global", "none_finetuned"),
        ("gesmundo_append", "append", "gesmundo"),
        ("gesmundo_global", "global", "gesmundo"),
        ("gradient_c_append", "append", "gradient_c"),
        ("gradient_c_global", "global", "gradient_c"),
        ("tau_fu_cg_append", "append", "tau_fu"),
        ("tau_fu_cg_global", "global", "tau_fu"),
        ("hybrid_cg_global", "global", "hybrid"),
    ]

    cached_no_growth_ft: tuple[float, float, float, float, float] | None = None
    out_records: list[ExperimentRecord] = []
    for grow_rank in grow_ranks:
        added_rank = grow_rank - trunc_rank
        t_sel_start = time.perf_counter()
        best_hyb_calib_ce = float("inf")
        best_hyb_deltas: dict[int, Tensor] = {}
        best_hyb_lam = HYBRID_LAMBDA_REL_GRID[0]
        for lam_rel in HYBRID_LAMBDA_REL_GRID:
            cand_deltas = hyb_deltas_by_lam[lam_rel]
            _, cand_calib_ce = _select_calib_step(
                model=model,
                mha=mha,
                head_indices=head_indices,
                base_state=trunc_state,
                delta_p_map=cand_deltas,
                x_aug=x_aug,
                c_by_head=c_by_head,
                calib_images=calib_images,
                calib_labels=calib_labels,
                mode="global",
                target_rank=grow_rank,
                chunk_size=config.chunk_size,
                eval_batch_size=config.eval_batch_size,
            )
            if cand_calib_ce < best_hyb_calib_ce:
                best_hyb_calib_ce = cand_calib_ce
                best_hyb_deltas = cand_deltas
                best_hyb_lam = lam_rel
        if model_device.type == "cuda":
            torch.cuda.synchronize(model_device)
        hyb_solve_seconds = hyb_cg_seconds + (time.perf_counter() - t_sel_start)

        cond_records: list[ExperimentRecord] = []
        for method_name, c_mode, kind in methods_spec:
            _restore_head_state(mha, trunc_state)
            t_real = time.perf_counter()
            if kind in {"none", "none_finetuned"}:
                step_scale = 0.0
                solve_sec = 0.0
                st_sec = 0.0
            elif kind == "gesmundo":
                rng = np.random.default_rng(seed * 97 + (1 if c_mode == "append" else 2))
                for h in head_indices:
                    wq, wk = trunc_state[h]
                    rms = float(torch.linalg.norm(wq).item() / math.sqrt(max(wq.numel(), 1)))
                    noise = torch.as_tensor(
                        rng.normal(scale=max(rms, 1e-4), size=(mha.aug_dim, added_rank)),
                        dtype=wq.dtype,
                        device=wq.device,
                    )
                    zeros = torch.zeros((mha.aug_dim, added_rank), dtype=wk.dtype, device=wk.device)
                    mha.set_head_factors(
                        h, torch.cat([wq, noise], dim=1), torch.cat([wk, zeros], dim=1)
                    )
                step_scale = 0.0
                solve_sec = 0.0
                st_sec = 0.0
            elif kind == "gradient_c":
                step_scale, _ = _select_calib_step(
                    model=model,
                    mha=mha,
                    head_indices=head_indices,
                    base_state=trunc_state,
                    delta_p_map=c_by_head,
                    x_aug=x_aug,
                    c_by_head=c_by_head,
                    calib_images=calib_images,
                    calib_labels=calib_labels,
                    mode=c_mode,
                    target_rank=grow_rank,
                    chunk_size=config.chunk_size,
                    eval_batch_size=config.eval_batch_size,
                )
                solve_sec = 0.0
                st_sec = stats_seconds
            elif kind == "tau_fu":
                step_scale, _ = _select_calib_step(
                    model=model,
                    mha=mha,
                    head_indices=head_indices,
                    base_state=trunc_state,
                    delta_p_map=tau_fu_deltas,
                    x_aug=x_aug,
                    c_by_head=c_by_head,
                    calib_images=calib_images,
                    calib_labels=calib_labels,
                    mode=c_mode,
                    target_rank=grow_rank,
                    chunk_size=config.chunk_size,
                    eval_batch_size=config.eval_batch_size,
                )
                solve_sec = tau_fu_solve_seconds
                st_sec = stats_seconds
            else:
                step_scale, _ = _select_calib_step(
                    model=model,
                    mha=mha,
                    head_indices=head_indices,
                    base_state=trunc_state,
                    delta_p_map=best_hyb_deltas,
                    x_aug=x_aug,
                    c_by_head=c_by_head,
                    calib_images=calib_images,
                    calib_labels=calib_labels,
                    mode="global",
                    target_rank=grow_rank,
                    chunk_size=config.chunk_size,
                    eval_batch_size=config.eval_batch_size,
                )
                solve_sec = hyb_solve_seconds
                st_sec = stats_seconds
            real_sec = time.perf_counter() - t_real

            if kind in {"none", "none_finetuned"}:
                val_ce_imm, val_top1_imm = trunc_val_ce, trunc_val_top1
                align_imm = 0.0
            else:
                val_ce_imm, val_top1_imm = evaluate_ce_and_top1(
                    model, val_images, val_labels, batch_size=config.eval_batch_size
                )
                align_imm = _mean_subspace_alignment(
                    mha, head_indices, p_trunc_map, p_discarded_map, added_rank
                )

            if kind == "none":
                val_ce_25, val_ce_50, val_ce_100, val_top1_100, ft_sec = (
                    val_ce_imm,
                    val_ce_imm,
                    val_ce_imm,
                    val_top1_imm,
                    0.0,
                )
            elif kind == "none_finetuned":
                if cached_no_growth_ft is None:
                    cached_no_growth_ft = _finetune_qk_heads(
                        model=model,
                        mha=mha,
                        head_indices=head_indices,
                        old_rank=trunc_rank,
                        mode="global",
                        calib_images=calib_images,
                        calib_labels=calib_labels,
                        val_images=val_images,
                        val_labels=val_labels,
                        steps=config.finetune_steps,
                        batch_size=config.finetune_batch_size,
                        lr=config.finetune_lr,
                        seed=seed,
                        eval_batch_size=config.eval_batch_size,
                    )
                val_ce_25, val_ce_50, val_ce_100, val_top1_100, ft_sec = cached_no_growth_ft
            else:
                val_ce_25, val_ce_50, val_ce_100, val_top1_100, ft_sec = _finetune_qk_heads(
                    model=model,
                    mha=mha,
                    head_indices=head_indices,
                    old_rank=trunc_rank,
                    mode=c_mode,
                    calib_images=calib_images,
                    calib_labels=calib_labels,
                    val_images=val_images,
                    val_labels=val_labels,
                    steps=config.finetune_steps,
                    batch_size=config.finetune_batch_size,
                    lr=config.finetune_lr,
                    seed=seed,
                    eval_batch_size=config.eval_batch_size,
                )

            trunc_deficit = trunc_val_ce - intact_val_ce
            delta_imm = trunc_val_ce - val_ce_imm
            delta_100 = trunc_val_ce - val_ce_100
            ce_rec_imm = (
                delta_imm / trunc_deficit
                if trunc_deficit > 1e-6 and math.isfinite(delta_imm)
                else None
            )
            ce_rec_100 = (
                delta_100 / trunc_deficit
                if trunc_deficit > 1e-6 and math.isfinite(delta_100)
                else None
            )
            if kind == "tau_fu":
                cg_iters_val: float | None = float(sum(tau_fu_cg_iters) / len(tau_fu_cg_iters))
                cg_resid_val: float | None = float(max(tau_fu_cg_resids))
                cg_conv_val: bool | None = bool(all(tau_fu_cg_conv))
            elif kind == "hybrid":
                hyb_iters, hyb_resid, hyb_conv = hyb_cg_stats_by_lam[best_hyb_lam]
                cg_iters_val = hyb_iters
                cg_resid_val = hyb_resid
                cg_conv_val = hyb_conv
            else:
                cg_iters_val = None
                cg_resid_val = None
                cg_conv_val = None

            cond_records.append(
                ExperimentRecord(
                    experiment=f"vit_truncation_{target_mode}_r{trunc_rank}_to_r{grow_rank}",
                    method=method_name,
                    seed=seed,
                    config={
                        "target_mode": target_mode,
                        "layer_idx": layer_idx,
                        "num_grown_heads": len(head_indices),
                        "trunc_rank": trunc_rank,
                        "grow_rank": grow_rank,
                        **cast("dict[str, int | float | str | bool | None]", asdict(config)),
                    },
                    metrics={
                        "intact_val_ce": intact_val_ce,
                        "intact_val_top1": intact_val_top1,
                        "trunc_val_ce": trunc_val_ce,
                        "trunc_val_top1": trunc_val_top1,
                        "trunc_ce_deficit": trunc_deficit,
                        "val_ce_immediate": val_ce_imm,
                        "val_top1_immediate": val_top1_imm,
                        "delta_val_ce_immediate": delta_imm,
                        "ce_recovery_immediate": ce_rec_imm,
                        "discarded_subspace_alignment": align_imm,
                        "val_ce_step25": val_ce_25,
                        "val_ce_step50": val_ce_50,
                        "val_ce_step100": val_ce_100,
                        "val_top1_step100": val_top1_100,
                        "delta_val_ce_step100": delta_100,
                        "ce_recovery_step100": ce_rec_100,
                        "selected_step_scale": step_scale,
                        "selected_lambda_rel": best_hyb_lam if kind == "hybrid" else None,
                        "mean_cg_iterations": cg_iters_val,
                        "cg_true_relative_residual": cg_resid_val,
                        "cg_converged": cg_conv_val,
                        "stats_seconds": st_sec,
                        "solve_seconds": solve_sec,
                        "realization_seconds": real_sec,
                        "finetune_seconds": ft_sec,
                    },
                )
            )
        out_records.extend(cond_records)
        all_records.extend(cond_records)
        if on_progress is not None:
            on_progress(
                list(all_records),
                f"seed={seed} {target_mode} r{trunc_rank}->r{grow_rank} done",
            )

    return out_records


_IMAGE_EXTENSIONS: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def _load_imagenet_splits_fast(
    *,
    root: Path,
    image_size: int,
    screen_images: int,
    calib_images: int,
    val_images: int,
    seeds: tuple[int, ...],
    device: torch.device,
) -> tuple[tuple[Tensor, Tensor], dict[int, tuple[Tensor, Tensor]], tuple[Tensor, Tensor]]:
    """Load screen/calib/val subsets directly without walking all 1.28M files."""

    from torchvision import transforms

    del device

    train_dir = root / "train"
    val_dir = root / "val"
    train_classes = sorted(entry.name for entry in os.scandir(train_dir) if entry.is_dir())
    val_classes = sorted(entry.name for entry in os.scandir(val_dir) if entry.is_dir())
    if not train_classes or train_classes != val_classes:
        msg = "ImageNet root must contain matching non-empty train/ and val/ class directories."
        raise ValueError(msg)

    transform = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )

    files_cache: dict[tuple[Path, str], list[str]] = {}

    def _class_files(split_dir: Path, wnid: str) -> list[str]:
        key = (split_dir, wnid)
        cached = files_cache.get(key)
        if cached is not None:
            return cached
        class_dir = split_dir / wnid
        files = sorted(
            name for name in os.listdir(class_dir) if name.lower().endswith(_IMAGE_EXTENSIONS)
        )
        if not files:
            msg = f"No image files found under {class_dir}."
            raise ValueError(msg)
        files_cache[key] = files
        return files

    def _load_picks(split_dir: Path, picks: list[tuple[int, int]]) -> tuple[Tensor, Tensor]:
        imgs: list[Tensor] = []
        lbls: list[int] = []
        for class_idx, file_offset in picks:
            wnid = train_classes[class_idx]
            files = _class_files(split_dir, wnid)
            img_path = split_dir / wnid / files[file_offset % len(files)]
            with Image.open(img_path) as handle:
                tensor = cast("Tensor", transform(handle.convert("RGB")))
            imgs.append(tensor)
            lbls.append(class_idx)
        return torch.stack(imgs, dim=0), torch.tensor(lbls, dtype=torch.long)

    num_classes = len(train_classes)
    rng_val = np.random.default_rng(54321)
    class_order = rng_val.permutation(num_classes)
    val_offsets: dict[int, list[int]] = {}
    val_picks: list[tuple[int, int]] = []
    for idx in range(val_images):
        cid = int(class_order[idx % num_classes])
        offsets = val_offsets.get(cid)
        if offsets is None:
            n_files = len(_class_files(val_dir, train_classes[cid]))
            offsets = rng_val.permutation(n_files).tolist()
            val_offsets[cid] = offsets
        pass_idx = idx // num_classes
        val_picks.append((cid, int(offsets[pass_idx % len(offsets)])))
    val_data = _load_picks(val_dir, val_picks)

    rng_scr = np.random.default_rng(12345)
    scr_cids = rng_scr.choice(num_classes, size=screen_images, replace=screen_images > num_classes)
    scr_picks: list[tuple[int, int]] = []
    for cid_raw in scr_cids:
        cid = int(cid_raw)
        files = _class_files(train_dir, train_classes[cid])
        file_idx = int(rng_scr.integers(0, len(files)))
        scr_picks.append((cid, file_idx))
    screen_data = _load_picks(train_dir, scr_picks)

    calib_splits: dict[int, tuple[Tensor, Tensor]] = {}
    for seed in seeds:
        rng_c = np.random.default_rng(seed + 5000)
        c_cids = rng_c.choice(num_classes, size=calib_images, replace=calib_images > num_classes)
        picks: list[tuple[int, int]] = []
        for cid_raw in c_cids:
            cid = int(cid_raw)
            files = _class_files(train_dir, train_classes[cid])
            file_idx = int(rng_c.integers(1, len(files))) if len(files) > 1 else 0
            picks.append((cid, file_idx))
        calib_splits[seed] = _load_picks(train_dir, picks)

    return screen_data, calib_splits, val_data


def run_checkpoint_truncation_pilot(
    config: CheckpointTruncationConfig,
    *,
    model: nn.Module | None = None,
    screen_data: tuple[Tensor, Tensor] | None = None,
    calib_splits: dict[int, tuple[Tensor, Tensor]] | None = None,
    val_data: tuple[Tensor, Tensor] | None = None,
    on_progress: Callable[[list[ExperimentRecord], str], None] | None = None,
) -> list[ExperimentRecord]:
    """Run the 3-stage pretrained ViT-B/16 head-truncation & growth pilot."""

    device = torch.device(config.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        msg = "CUDA is required for GPU checkpoint truncation."
        raise RuntimeError(msg)

    if model is None:
        import torchvision

        weights = torchvision.models.ViT_B_16_Weights.IMAGENET1K_V1
        base_model = torchvision.models.vit_b_16(weights=weights).to(device)
    else:
        base_model = model.to(device)
    base_model.eval()

    if screen_data is None or calib_splits is None or val_data is None:
        screen_data, calib_splits, val_data = _load_imagenet_splits_fast(
            root=Path(config.imagenet_root),
            image_size=config.image_size,
            screen_images=config.screen_images,
            calib_images=config.calib_images,
            val_images=config.val_images,
            seeds=config.seeds,
            device=device,
        )

    screen_images, screen_labels = screen_data
    val_images, val_labels = val_data

    # Equivalence check on a wrapped copy
    probe_model = copy.deepcopy(base_model)
    replace_block_with_factorized_mha(probe_model, 0)
    verify_factorized_equivalence(base_model, probe_model, screen_images[:8])
    del probe_model

    intact_screen_ce, _ = evaluate_ce_and_top1(
        base_model, screen_images, screen_labels, batch_size=config.eval_batch_size
    )
    intact_val_ce, intact_val_top1 = evaluate_ce_and_top1(
        base_model, val_images, val_labels, batch_size=config.eval_batch_size
    )

    layers = _encoder_layers(base_model)
    num_layers = len(layers)
    first_attn = cast("Any", layers[0]).self_attention
    num_heads = int(first_attn.num_heads)

    # Stage 1: Screen layer-wide truncation (64 -> block_trunc_rank)
    records: list[ExperimentRecord] = []
    layer_deltas: list[tuple[float, int]] = []
    for layer_idx in range(num_layers):
        cand = copy.deepcopy(base_model)
        mha = replace_block_with_factorized_mha(cand, layer_idx)
        for h in range(num_heads):
            mha.truncate_head(h, config.block_trunc_rank)
        ce, top1 = evaluate_ce_and_top1(
            cand, screen_images, screen_labels, batch_size=config.eval_batch_size
        )
        del cand
        delta_ce = ce - intact_screen_ce
        layer_deltas.append((delta_ce, layer_idx))
        records.append(
            ExperimentRecord(
                experiment="vit_truncation_screen",
                method="block_truncate_screen",
                seed=0,
                config={"layer_idx": layer_idx, "trunc_rank": config.block_trunc_rank},
                metrics={
                    "intact_screen_ce": intact_screen_ce,
                    "trunc_screen_ce": ce,
                    "delta_screen_ce": delta_ce,
                    "trunc_screen_top1": top1,
                },
            )
        )

    layer_deltas.sort(reverse=True)
    best_block_delta, best_block_layer = layer_deltas[0]
    if best_block_delta < config.sensitivity_threshold:
        if on_progress is not None:
            on_progress(
                list(records),
                f"stage1_early_exit best_block_layer={best_block_layer} "
                f"delta_ce={best_block_delta:.4f}",
            )
        return records

    # Screen single-head truncation (64 -> single_trunc_rank) across top-2 layers
    best_single_delta = -float("inf")
    best_single_layer = best_block_layer
    best_single_head = 0
    for _, layer_idx in layer_deltas[: min(2, num_layers)]:
        for h in range(num_heads):
            cand = copy.deepcopy(base_model)
            mha = replace_block_with_factorized_mha(cand, layer_idx)
            mha.truncate_head(h, config.single_trunc_rank)
            ce, top1 = evaluate_ce_and_top1(
                cand, screen_images, screen_labels, batch_size=config.eval_batch_size
            )
            del cand
            delta_ce = ce - intact_screen_ce
            records.append(
                ExperimentRecord(
                    experiment="vit_truncation_screen",
                    method="single_head_truncate_screen",
                    seed=0,
                    config={
                        "layer_idx": layer_idx,
                        "head_idx": h,
                        "trunc_rank": config.single_trunc_rank,
                    },
                    metrics={
                        "intact_screen_ce": intact_screen_ce,
                        "trunc_screen_ce": ce,
                        "delta_screen_ce": delta_ce,
                        "trunc_screen_top1": top1,
                    },
                )
            )
            if delta_ce > best_single_delta:
                best_single_delta = delta_ce
                best_single_layer = layer_idx
                best_single_head = h

    if on_progress is not None:
        on_progress(
            list(records),
            f"stage1_done best_block_layer={best_block_layer} delta_ce={best_block_delta:.4f} "
            f"best_single=({best_single_layer},{best_single_head})",
        )
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Stage 2 & 3: Block truncation growth & single-head truncation growth
    for seed in config.seeds:
        calib_imgs, calib_lbls = calib_splits[seed]
        _run_conditions_for_truncation(
            base_model=base_model,
            layer_idx=best_block_layer,
            head_indices=list(range(num_heads)),
            target_mode="block",
            trunc_rank=config.block_trunc_rank,
            grow_ranks=config.block_grow_ranks,
            calib_images=calib_imgs,
            calib_labels=calib_lbls,
            val_images=val_images,
            val_labels=val_labels,
            intact_val_ce=intact_val_ce,
            intact_val_top1=intact_val_top1,
            config=config,
            seed=seed,
            all_records=records,
            on_progress=on_progress,
        )
        if device.type == "cuda":
            torch.cuda.empty_cache()
        _run_conditions_for_truncation(
            base_model=base_model,
            layer_idx=best_single_layer,
            head_indices=[best_single_head],
            target_mode="single_head",
            trunc_rank=config.single_trunc_rank,
            grow_ranks=(config.single_grow_rank,),
            calib_images=calib_imgs,
            calib_labels=calib_lbls,
            val_images=val_images,
            val_labels=val_labels,
            intact_val_ce=intact_val_ce,
            intact_val_top1=intact_val_top1,
            config=config,
            seed=seed,
            all_records=records,
            on_progress=on_progress,
        )
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return records
