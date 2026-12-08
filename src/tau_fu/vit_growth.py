"""Bridge TinyViT attention logits to NumPy TAU-FU solvers."""

from __future__ import annotations

import logging
import math

import numpy as np
import torch
from torch import nn

from tau_fu.model import (
    Student,
    append_rank_update,
    factorize_p_matrix,
)
from tau_fu.solvers import TauFuStats, compute_stats_from_logit_target, h_operator_trace, solve_cg
from tau_fu.types import FloatArray
from tau_fu.vit import Attention, TinyViT

logger = logging.getLogger(__name__)

STEP_GRID = (
    0.0,
    0.125,
    0.25,
    0.5,
    1.0,
    2.0,
    4.0,
    8.0,
    16.0,
    32.0,
    64.0,
    128.0,
    256.0,
    512.0,
    1024.0,
)

_MOMENT_KEYS = frozenset({"exp_avg", "exp_avg_sq", "max_exp_avg_sq"})
_GLOBAL_METHODS = frozenset({"tau_fu_cg_global"})
_APPEND_METHODS = frozenset({"tau_fu_cg_append", "gradient_c_append", "random_append"})


def attention_logit_target(attn: Attention, loss: torch.Tensor) -> np.ndarray:
    """Return ``T = -dL/d(attention logits)`` without detaching the graph first."""

    (gradient,) = torch.autograd.grad(loss, attn.last_logits, retain_graph=True)
    return (-gradient).detach().cpu().numpy()


def grow_attention(
    attn: Attention,
    *,
    method: str,
    final_rank: int,
    ridge: float,
    model: TinyViT,
    labels: torch.Tensor,
    logits: torch.Tensor,
    calibration_images: torch.Tensor,
    calibration_labels: torch.Tensor,
    rng: np.random.Generator | None = None,
) -> tuple[nn.Parameter, nn.Parameter, float]:
    """Grow query/key factors with NumPy TAU-FU and replace the Parameter objects.

    Returns the new query/key parameters and the selected line-search step
    (including calibration-tuned scaling for ``random_append``).
    """

    if method not in _GLOBAL_METHODS | _APPEND_METHODS:
        msg = f"Unknown growth method {method!r}."
        raise ValueError(msg)

    loss = nn.functional.cross_entropy(logits, labels)
    target = attention_logit_target(attn, loss)
    tokens = _to_float_array(attn.last_tokens)
    stats = compute_stats_from_logit_target(tokens, np.asarray(target, dtype=np.float64))
    _log_c_scale(stats)

    student = _student_from_attention(attn)
    added_rank = final_rank - student.rank
    if method in _APPEND_METHODS and added_rank <= 0:
        msg = f"final_rank must exceed the current rank, got {final_rank} <= {student.rank}."
        raise ValueError(msg)

    if method == "random_append":
        gen = np.random.default_rng() if rng is None else rng
        raw_q = gen.normal(scale=0.05, size=(student.embedding_dim, added_rank))
        raw_k = gen.normal(scale=0.05, size=(student.embedding_dim, added_rank))
        if float(np.sum(stats.c_matrix * (raw_q @ raw_k.T))) < 0.0:
            raw_k = -raw_k
        was_training = model.training
        model.eval()
        try:
            grown, step, calib_ce = _best_random_append_step(
                attn=attn,
                model=model,
                student=student,
                raw_q=raw_q,
                raw_k=raw_k,
                images=calibration_images,
                labels=calibration_labels,
            )
        finally:
            model.train(was_training)
        logger.info("Selected %s step=%s calibration_ce=%s", method, step, calib_ce)
        new_q, new_k = _replace_query_key(attn, grown)
        return new_q, new_k, float(step)

    if method == "gradient_c_append":
        delta_p = stats.c_matrix
    else:
        delta_p = solve_cg(stats, ridge, tolerance=1e-8).delta_p

    was_training = model.training
    model.eval()
    try:
        if method in _GLOBAL_METHODS:
            grown, step, calib_ce = _best_global_step(
                attn=attn,
                model=model,
                student=student,
                delta_p=delta_p,
                rank=final_rank,
                images=calibration_images,
                labels=calibration_labels,
            )
        else:
            grown, step, calib_ce = _best_append_step(
                attn=attn,
                model=model,
                student=student,
                delta_p=delta_p,
                added_rank=added_rank,
                images=calibration_images,
                labels=calibration_labels,
            )
    finally:
        model.train(was_training)
    logger.info("Selected %s step=%s calibration_ce=%s", method, step, calib_ce)
    new_q, new_k = _replace_query_key(attn, grown)
    return new_q, new_k, float(step)


def patch_adam_after_growth(
    optimizer: torch.optim.Adam,
    model: TinyViT,
    attn: Attention,
    *,
    mode: str,
    old_rank: int | None = None,
) -> torch.optim.Adam:
    """Rebind Q/K in Adam. Global resets Q/K moments; append keeps old columns."""

    if mode not in {"global", "append"}:
        msg = f"Unknown Adam patch mode {mode!r}; expected 'global' or 'append'."
        raise ValueError(msg)
    append_rank = 0
    if mode == "append":
        if old_rank is None:
            msg = "old_rank is required when patching Adam after append growth."
            raise ValueError(msg)
        append_rank = old_rank

    current_ids = {id(parameter) for parameter in model.parameters()}
    new_factors = (attn.w_q, attn.w_k)
    stale_index = 0
    for group in optimizer.param_groups:
        params: list[nn.Parameter] = group["params"]
        for index, param in enumerate(params):
            if id(param) in current_ids:
                continue
            if stale_index >= len(new_factors):
                msg = "Optimizer has more stale parameters than replaced query/key factors."
                raise RuntimeError(msg)
            new_param = new_factors[stale_index]
            params[index] = new_param
            old_state = optimizer.state.pop(param, None)
            if mode == "append" and old_state is not None:
                optimizer.state[new_param] = _expand_adam_state(
                    old_state,
                    new_param,
                    old_rank=append_rank,
                )
            stale_index += 1
    if stale_index != len(new_factors):
        msg = "Optimizer did not contain both replaced query/key factors."
        raise RuntimeError(msg)
    return optimizer


def _to_float_array(tensor: torch.Tensor) -> FloatArray:
    return np.asarray(tensor.detach().cpu().numpy(), dtype=np.float64)


def _student_from_attention(attn: Attention) -> Student:
    return Student(w_q=_to_float_array(attn.w_q), w_k=_to_float_array(attn.w_k))


def _replace_query_key(attn: Attention, student: Student) -> tuple[nn.Parameter, nn.Parameter]:
    device = attn.w_q.device
    dtype = attn.w_q.dtype
    w_q = nn.Parameter(torch.tensor(student.w_q, device=device, dtype=dtype))
    w_k = nn.Parameter(torch.tensor(student.w_k, device=device, dtype=dtype))
    attn.w_q = w_q
    attn.w_k = w_k
    return w_q, w_k


def _log_c_scale(stats: TauFuStats) -> None:
    frobenius = float(np.linalg.norm(stats.c_matrix, ord="fro"))
    trace_c = float(np.trace(stats.c_matrix))
    ratio = float("nan") if trace_c == 0.0 else frobenius / trace_c
    logger.info(
        "||C||_F=%s trace(C)=%s ||C||_F/trace(C)=%s H0_trace=%s",
        frobenius,
        trace_c,
        ratio,
        h_operator_trace(stats),
    )


def _calibration_ce(model: TinyViT, images: torch.Tensor, labels: torch.Tensor) -> float:
    with torch.no_grad():
        return float(nn.functional.cross_entropy(model(images), labels))


def _best_global_step(
    *,
    attn: Attention,
    model: TinyViT,
    student: Student,
    delta_p: FloatArray,
    rank: int,
    images: torch.Tensor,
    labels: torch.Tensor,
) -> tuple[Student, float, float]:
    best_step = STEP_GRID[0]
    best_student = factorize_p_matrix(student.p_matrix + best_step * delta_p, rank)
    _replace_query_key(attn, best_student)
    best_loss = _calibration_ce(model, images, labels)
    for step in STEP_GRID[1:]:
        candidate = factorize_p_matrix(student.p_matrix + step * delta_p, rank)
        _replace_query_key(attn, candidate)
        loss = _calibration_ce(model, images, labels)
        if loss < best_loss:
            best_step = step
            best_student = candidate
            best_loss = loss
    return best_student, best_step, best_loss


def _best_append_step(
    *,
    attn: Attention,
    model: TinyViT,
    student: Student,
    delta_p: FloatArray,
    added_rank: int,
    images: torch.Tensor,
    labels: torch.Tensor,
) -> tuple[Student, float, float]:
    best_step = STEP_GRID[0]
    best_student = append_rank_update(student, delta_p, added_rank, scale=best_step)
    _replace_query_key(attn, best_student)
    best_loss = _calibration_ce(model, images, labels)
    for step in STEP_GRID[1:]:
        candidate = append_rank_update(student, delta_p, added_rank, scale=step)
        _replace_query_key(attn, candidate)
        loss = _calibration_ce(model, images, labels)
        if loss < best_loss:
            best_step = step
            best_student = candidate
            best_loss = loss
    return best_student, best_step, best_loss


def _best_random_append_step(
    *,
    attn: Attention,
    model: TinyViT,
    student: Student,
    raw_q: FloatArray,
    raw_k: FloatArray,
    images: torch.Tensor,
    labels: torch.Tensor,
) -> tuple[Student, float, float]:
    best_step = 0.0
    best_student = Student(
        w_q=np.concatenate([student.w_q, raw_q], axis=1),
        w_k=np.concatenate([student.w_k, np.zeros_like(raw_k)], axis=1),
    )
    _replace_query_key(attn, best_student)
    best_loss = _calibration_ce(model, images, labels)
    for step in STEP_GRID:
        if step <= 0.0:
            continue
        root = math.sqrt(step)
        candidate = Student(
            w_q=np.concatenate([student.w_q, root * raw_q], axis=1),
            w_k=np.concatenate([student.w_k, root * raw_k], axis=1),
        )
        _replace_query_key(attn, candidate)
        loss = _calibration_ce(model, images, labels)
        if loss < best_loss:
            best_step = step
            best_student = candidate
            best_loss = loss
    return best_student, best_step, best_loss


def _expand_adam_state(
    old_state: dict[str, object],
    new_param: nn.Parameter,
    *,
    old_rank: int,
) -> dict[str, object]:
    expanded: dict[str, object] = {}
    for key, value in old_state.items():
        if key in _MOMENT_KEYS:
            if not isinstance(value, torch.Tensor):
                msg = f"Expected a tensor Adam moment for {key!r}."
                raise TypeError(msg)
            moment = torch.zeros_like(new_param)
            moment[:, :old_rank] = value
            expanded[key] = moment
        elif isinstance(value, torch.Tensor):
            expanded[key] = value.clone()
        else:
            expanded[key] = value
    return expanded
