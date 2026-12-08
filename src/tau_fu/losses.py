"""Losses and analytic gradients for the synthetic bilinear objective."""

import numpy as np

from tau_fu.data import row_softmax
from tau_fu.model import Student
from tau_fu.types import FloatArray


def mse_logits_loss(predicted: FloatArray, target: FloatArray) -> float:
    """Return ``0.5 * mean_sample(sum_entries((predicted - target)^2))``."""

    diff = predicted - target
    return float(0.5 * np.mean(np.sum(diff * diff, axis=(1, 2))))


def student_loss(student: Student, x: FloatArray, target_logits: FloatArray) -> float:
    """Evaluate the synthetic logit matching objective."""

    return mse_logits_loss(student.logits(x), target_logits)


def row_log_softmax(logits: FloatArray, *, temperature: float = 1.0) -> FloatArray:
    """Stable row-wise log-softmax over the last axis."""

    scaled = logits / temperature
    shifted = scaled - np.max(scaled, axis=-1, keepdims=True)
    log_normalizer = np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
    return shifted - log_normalizer


def kl_logits_loss(
    predicted_logits: FloatArray,
    target_probs: FloatArray,
    *,
    temperature: float = 1.0,
) -> float:
    """Mean sample KL from teacher row probabilities to student row probabilities."""

    target_log_probs = np.log(np.clip(target_probs, 1e-300, 1.0))
    predicted_log_probs = row_log_softmax(predicted_logits, temperature=temperature)
    kl = target_probs * (target_log_probs - predicted_log_probs)
    return float(np.mean(np.sum(kl, axis=(1, 2))))


def student_kl_loss(
    student: Student,
    x: FloatArray,
    target_probs: FloatArray,
    *,
    temperature: float = 1.0,
) -> float:
    """Evaluate the softmax-distillation objective."""

    return kl_logits_loss(student.logits(x), target_probs, temperature=temperature)


def p_gradient(student: Student, x: FloatArray, target_logits: FloatArray) -> FloatArray:
    """Gradient of the logit MSE objective with respect to ``P``."""

    logits = student.logits(x)
    residual = logits - target_logits
    return np.einsum("nse,nst,ntf->ef", x, residual, x, optimize=True) / x.shape[0]


def parameter_gradients(
    student: Student,
    x: FloatArray,
    target_logits: FloatArray,
) -> tuple[FloatArray, FloatArray]:
    """Gradients with respect to ``W_Q`` and ``W_K``."""

    grad_p = p_gradient(student, x, target_logits)
    return grad_p @ student.w_k, grad_p.T @ student.w_q


def target_from_student(student: Student, x: FloatArray, target_logits: FloatArray) -> FloatArray:
    """Negative gradient with respect to logits for the unnormalized MSE objective."""

    return target_logits - student.logits(x)


def kl_target_from_student(
    student: Student,
    x: FloatArray,
    target_probs: FloatArray,
    *,
    temperature: float = 1.0,
) -> FloatArray:
    """Negative gradient with respect to logits for row-softmax distillation."""

    predicted_probs = row_softmax(student.logits(x), temperature=temperature)
    return (target_probs - predicted_probs) / temperature


def kl_parameter_gradients(
    student: Student,
    x: FloatArray,
    target_probs: FloatArray,
    *,
    temperature: float = 1.0,
) -> tuple[FloatArray, FloatArray]:
    """Gradients of KL distillation with respect to ``W_Q`` and ``W_K``."""

    predicted_probs = row_softmax(student.logits(x), temperature=temperature)
    grad_logits = (predicted_probs - target_probs) / temperature
    grad_p = np.einsum("nse,nst,ntf->ef", x, grad_logits, x, optimize=True) / x.shape[0]
    return grad_p @ student.w_k, grad_p.T @ student.w_q
