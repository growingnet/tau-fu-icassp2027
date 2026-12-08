import numpy as np

from tau_fu.data import make_synthetic_attention_data, make_synthetic_softmax_attention_data
from tau_fu.losses import (
    kl_parameter_gradients,
    parameter_gradients,
    student_kl_loss,
    student_loss,
)
from tau_fu.model import make_student


def test_parameter_gradients_match_finite_differences() -> None:
    rng = np.random.default_rng(3)
    data = make_synthetic_attention_data(
        seed=3,
        train_size=16,
        test_size=8,
        sequence_length=4,
        embedding_dim=5,
        teacher_rank=2,
    )
    student = make_student(embedding_dim=5, rank=2, rng=rng)
    grad_q, grad_k = parameter_gradients(student, data.x_train, data.logits_train)

    epsilon = 1e-6
    q_index = (1, 0)
    original = student.w_q[q_index]
    student.w_q[q_index] = original + epsilon
    plus = student_loss(student, data.x_train, data.logits_train)
    student.w_q[q_index] = original - epsilon
    minus = student_loss(student, data.x_train, data.logits_train)
    student.w_q[q_index] = original
    numerical_q = (plus - minus) / (2.0 * epsilon)

    k_index = (2, 1)
    original = student.w_k[k_index]
    student.w_k[k_index] = original + epsilon
    plus = student_loss(student, data.x_train, data.logits_train)
    student.w_k[k_index] = original - epsilon
    minus = student_loss(student, data.x_train, data.logits_train)
    student.w_k[k_index] = original
    numerical_k = (plus - minus) / (2.0 * epsilon)

    assert np.isclose(grad_q[q_index], numerical_q, rtol=1e-5, atol=1e-7)
    assert np.isclose(grad_k[k_index], numerical_k, rtol=1e-5, atol=1e-7)


def test_kl_parameter_gradients_match_finite_differences() -> None:
    rng = np.random.default_rng(8)
    data = make_synthetic_softmax_attention_data(
        seed=8,
        train_size=16,
        test_size=8,
        sequence_length=4,
        embedding_dim=5,
        teacher_rank=2,
        teacher_scale=4.0,
        temperature=0.9,
    )
    student = make_student(embedding_dim=5, rank=2, rng=rng)
    grad_q, grad_k = kl_parameter_gradients(
        student,
        data.x_train,
        data.probs_train,
        temperature=0.9,
    )

    epsilon = 1e-6
    q_index = (1, 0)
    original = student.w_q[q_index]
    student.w_q[q_index] = original + epsilon
    plus = student_kl_loss(student, data.x_train, data.probs_train, temperature=0.9)
    student.w_q[q_index] = original - epsilon
    minus = student_kl_loss(student, data.x_train, data.probs_train, temperature=0.9)
    student.w_q[q_index] = original
    numerical_q = (plus - minus) / (2.0 * epsilon)

    k_index = (2, 1)
    original = student.w_k[k_index]
    student.w_k[k_index] = original + epsilon
    plus = student_kl_loss(student, data.x_train, data.probs_train, temperature=0.9)
    student.w_k[k_index] = original - epsilon
    minus = student_kl_loss(student, data.x_train, data.probs_train, temperature=0.9)
    student.w_k[k_index] = original
    numerical_k = (plus - minus) / (2.0 * epsilon)

    assert np.isclose(grad_q[q_index], numerical_q, rtol=1e-5, atol=1e-7)
    assert np.isclose(grad_k[k_index], numerical_k, rtol=1e-5, atol=1e-7)
