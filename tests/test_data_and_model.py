import numpy as np

from tau_fu.data import (
    attention_logits,
    make_low_rank_matrix,
    make_synthetic_retrieval_attention_data,
    row_softmax,
)
from tau_fu.model import append_rank_update, energy_rank, factorize_p_matrix


def test_low_rank_teacher_has_expected_rank() -> None:
    rng = np.random.default_rng(0)
    p_star = make_low_rank_matrix(embedding_dim=12, rank=4, rng=rng)

    assert np.linalg.matrix_rank(p_star, tol=1e-10) == 4


def test_attention_logits_match_direct_loop() -> None:
    rng = np.random.default_rng(1)
    x = rng.normal(size=(3, 4, 5))
    p_matrix = rng.normal(size=(5, 5))

    logits = attention_logits(x, p_matrix)
    expected = np.stack([sample @ p_matrix @ sample.T for sample in x])

    np.testing.assert_allclose(logits, expected)


def test_factorize_and_append_reconstruct_expected_matrix() -> None:
    rng = np.random.default_rng(2)
    p_matrix = make_low_rank_matrix(embedding_dim=10, rank=3, rng=rng)

    student = factorize_p_matrix(p_matrix, rank=3)
    np.testing.assert_allclose(student.p_matrix, p_matrix, atol=1e-10)

    delta = make_low_rank_matrix(embedding_dim=10, rank=2, rng=rng)
    grown = append_rank_update(student, delta, added_rank=2, scale=0.25)

    np.testing.assert_allclose(grown.p_matrix, p_matrix + 0.25 * delta, atol=1e-10)


def test_row_softmax_normalizes_rows() -> None:
    rng = np.random.default_rng(3)
    logits = rng.normal(size=(5, 4, 4))

    probs = row_softmax(logits, temperature=0.7)

    np.testing.assert_allclose(np.sum(probs, axis=-1), 1.0)
    assert np.all(probs > 0.0)


def test_synthetic_retrieval_attention_data_targets_matching_keys() -> None:
    sequence_length = 8
    query_count = sequence_length // 2
    data = make_synthetic_retrieval_attention_data(
        seed=4,
        train_size=16,
        test_size=8,
        sequence_length=sequence_length,
        embedding_dim=6,
        noise_scale=0.0,
        target_smoothing=0.05,
    )

    assert data.x_train.shape == (16, sequence_length, 6)
    assert data.probs_train.shape == (16, sequence_length, sequence_length)
    assert data.assignments_train.shape == (16, query_count)
    np.testing.assert_allclose(np.sum(data.probs_train, axis=-1), 1.0)

    query_targets = np.argmax(data.probs_train[:, :query_count, :], axis=-1)
    np.testing.assert_array_equal(query_targets, query_count + data.assignments_train)
    np.testing.assert_allclose(
        data.x_train[:, :query_count, :],
        data.x_train[np.arange(16)[:, np.newaxis], query_count + data.assignments_train, :],
    )


def test_energy_rank_uses_squared_singular_value_energy() -> None:
    matrix = np.diag([4.0, 2.0, 1.0, 0.5])

    assert energy_rank(matrix, threshold=0.80, min_rank=1, max_rank=4) == 2
    assert energy_rank(matrix, threshold=0.99, min_rank=1, max_rank=4) == 4
    assert energy_rank(matrix, threshold=0.99, min_rank=1, max_rank=3) == 3
    assert energy_rank(matrix, threshold=0.10, min_rank=2, max_rank=4) == 2
