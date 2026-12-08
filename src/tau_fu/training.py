"""Training utilities for the synthetic student."""

from dataclasses import dataclass

import numpy as np

from tau_fu.losses import kl_parameter_gradients, parameter_gradients
from tau_fu.model import Student
from tau_fu.types import FloatArray


@dataclass
class AdamState:
    """Adam optimizer state for the two student factor matrices."""

    m_q: FloatArray
    v_q: FloatArray
    m_k: FloatArray
    v_k: FloatArray
    step: int = 0


def make_adam_state(student: Student) -> AdamState:
    """Create a zero Adam state."""

    return AdamState(
        m_q=np.zeros_like(student.w_q),
        v_q=np.zeros_like(student.w_q),
        m_k=np.zeros_like(student.w_k),
        v_k=np.zeros_like(student.w_k),
    )


def adam_step(
    student: Student,
    state: AdamState,
    grad_q: FloatArray,
    grad_k: FloatArray,
    *,
    learning_rate: float,
    beta1: float = 0.9,
    beta2: float = 0.999,
    epsilon: float = 1e-8,
) -> None:
    """Update student parameters in place."""

    state.step += 1
    state.m_q = beta1 * state.m_q + (1.0 - beta1) * grad_q
    state.v_q = beta2 * state.v_q + (1.0 - beta2) * (grad_q * grad_q)
    state.m_k = beta1 * state.m_k + (1.0 - beta1) * grad_k
    state.v_k = beta2 * state.v_k + (1.0 - beta2) * (grad_k * grad_k)

    correction1 = 1.0 - beta1**state.step
    correction2 = 1.0 - beta2**state.step
    m_q_hat = state.m_q / correction1
    v_q_hat = state.v_q / correction2
    m_k_hat = state.m_k / correction1
    v_k_hat = state.v_k / correction2

    student.w_q -= learning_rate * m_q_hat / (np.sqrt(v_q_hat) + epsilon)
    student.w_k -= learning_rate * m_k_hat / (np.sqrt(v_k_hat) + epsilon)


def train_student(
    student: Student,
    x: FloatArray,
    target_logits: FloatArray,
    *,
    steps: int,
    batch_size: int,
    learning_rate: float,
    rng: np.random.Generator,
) -> Student:
    """Train a student with mini-batch Adam and return it."""

    trained = student.copy()
    state = make_adam_state(trained)
    sample_count = x.shape[0]
    for _ in range(steps):
        batch_indices = rng.integers(0, sample_count, size=batch_size)
        grad_q, grad_k = parameter_gradients(
            trained,
            x[batch_indices],
            target_logits[batch_indices],
        )
        adam_step(
            trained,
            state,
            grad_q,
            grad_k,
            learning_rate=learning_rate,
        )
    return trained


def train_student_kl(
    student: Student,
    x: FloatArray,
    target_probs: FloatArray,
    *,
    steps: int,
    batch_size: int,
    learning_rate: float,
    rng: np.random.Generator,
    temperature: float = 1.0,
) -> Student:
    """Train a student on row-softmax distillation with mini-batch Adam."""

    trained = student.copy()
    state = make_adam_state(trained)
    sample_count = x.shape[0]
    for _ in range(steps):
        batch_indices = rng.integers(0, sample_count, size=batch_size)
        grad_q, grad_k = kl_parameter_gradients(
            trained,
            x[batch_indices],
            target_probs[batch_indices],
            temperature=temperature,
        )
        adam_step(
            trained,
            state,
            grad_q,
            grad_k,
            learning_rate=learning_rate,
        )
    return trained
