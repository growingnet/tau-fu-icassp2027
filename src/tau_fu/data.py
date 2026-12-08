"""Synthetic low-rank attention data."""

from dataclasses import dataclass

import numpy as np

from tau_fu.types import FloatArray, IntArray


@dataclass(frozen=True)
class SyntheticAttentionData:
    """A fixed teacher-student attention-rank dataset."""

    x_train: FloatArray
    logits_train: FloatArray
    x_test: FloatArray
    logits_test: FloatArray
    p_star: FloatArray


@dataclass(frozen=True)
class SyntheticSoftmaxAttentionData(SyntheticAttentionData):
    """Low-rank teacher data with row-softmax attention probabilities."""

    probs_train: FloatArray
    probs_test: FloatArray


@dataclass(frozen=True)
class SyntheticRetrievalAttentionData:
    """Synthetic query/key retrieval data with directly specified attention labels."""

    x_train: FloatArray
    probs_train: FloatArray
    assignments_train: IntArray
    x_test: FloatArray
    probs_test: FloatArray
    assignments_test: IntArray


def make_low_rank_matrix(
    *,
    embedding_dim: int,
    rank: int,
    rng: np.random.Generator,
    scale: float = 1.0,
) -> FloatArray:
    """Create a rank-limited teacher bilinear form with controlled spectral scale."""

    left = rng.normal(size=(embedding_dim, rank))
    right = rng.normal(size=(embedding_dim, rank))
    p_star = left @ right.T
    frob = np.linalg.norm(p_star, ord="fro")
    if frob == 0.0:
        msg = "Degenerate zero teacher matrix."
        raise ValueError(msg)
    return (scale * np.sqrt(embedding_dim) / frob) * p_star


def attention_logits(x: FloatArray, p_matrix: FloatArray) -> FloatArray:
    """Compute X P X^T for each sample.

    Args:
        x: Token tensors with shape ``[n, sequence_length, embedding_dim]``.
        p_matrix: Bilinear attention matrix with shape ``[embedding_dim, embedding_dim]``.
    """

    return np.einsum("nse,ef,ntf->nst", x, p_matrix, x, optimize=True)


def row_softmax(logits: FloatArray, *, temperature: float = 1.0) -> FloatArray:
    """Stable row-wise softmax over the last axis."""

    scaled = logits / temperature
    shifted = scaled - np.max(scaled, axis=-1, keepdims=True)
    exp_values = np.exp(shifted)
    return exp_values / np.sum(exp_values, axis=-1, keepdims=True)


def make_synthetic_attention_data(
    *,
    seed: int,
    train_size: int,
    test_size: int,
    sequence_length: int,
    embedding_dim: int,
    teacher_rank: int,
    teacher_scale: float = 1.0,
    x_scale: float | None = None,
) -> SyntheticAttentionData:
    """Generate Gaussian-token data and logits from a low-rank teacher."""

    rng = np.random.default_rng(seed)
    if x_scale is None:
        x_scale = 1.0 / np.sqrt(embedding_dim)
    p_star = make_low_rank_matrix(
        embedding_dim=embedding_dim,
        rank=teacher_rank,
        rng=rng,
        scale=teacher_scale,
    )
    x_train = rng.normal(scale=x_scale, size=(train_size, sequence_length, embedding_dim))
    x_test = rng.normal(scale=x_scale, size=(test_size, sequence_length, embedding_dim))
    logits_train = attention_logits(x_train, p_star)
    logits_test = attention_logits(x_test, p_star)
    return SyntheticAttentionData(
        x_train=x_train,
        logits_train=logits_train,
        x_test=x_test,
        logits_test=logits_test,
        p_star=p_star,
    )


def make_synthetic_softmax_attention_data(
    *,
    seed: int,
    train_size: int,
    test_size: int,
    sequence_length: int,
    embedding_dim: int,
    teacher_rank: int,
    teacher_scale: float = 3.0,
    temperature: float = 1.0,
    x_scale: float | None = None,
) -> SyntheticSoftmaxAttentionData:
    """Generate low-rank teacher logits and row-softmax targets."""

    base = make_synthetic_attention_data(
        seed=seed,
        train_size=train_size,
        test_size=test_size,
        sequence_length=sequence_length,
        embedding_dim=embedding_dim,
        teacher_rank=teacher_rank,
        teacher_scale=teacher_scale,
        x_scale=x_scale,
    )
    return SyntheticSoftmaxAttentionData(
        x_train=base.x_train,
        logits_train=base.logits_train,
        x_test=base.x_test,
        logits_test=base.logits_test,
        p_star=base.p_star,
        probs_train=row_softmax(base.logits_train, temperature=temperature),
        probs_test=row_softmax(base.logits_test, temperature=temperature),
    )


def _make_retrieval_split(
    *,
    rng: np.random.Generator,
    sample_count: int,
    sequence_length: int,
    embedding_dim: int,
    noise_scale: float,
    target_smoothing: float,
) -> tuple[FloatArray, FloatArray, IntArray]:
    key_count = sequence_length // 2
    query_count = sequence_length - key_count
    keys = rng.normal(
        scale=1.0 / np.sqrt(embedding_dim),
        size=(sample_count, key_count, embedding_dim),
    )
    assignments = rng.integers(0, key_count, size=(sample_count, query_count))
    query_noise = rng.normal(
        scale=noise_scale / np.sqrt(embedding_dim),
        size=(sample_count, query_count, embedding_dim),
    )
    queries = (
        np.take_along_axis(
            keys,
            assignments[:, :, np.newaxis],
            axis=1,
        )
        + query_noise
    )
    x = np.concatenate([queries, keys], axis=1)

    probs = np.full(
        (sample_count, sequence_length, sequence_length),
        fill_value=1.0 / sequence_length,
    )
    off_target = target_smoothing / (sequence_length - 1)
    for query_index in range(query_count):
        probs[:, query_index, :] = off_target
        target_indices = query_count + assignments[:, query_index]
        probs[np.arange(sample_count), query_index, target_indices] = 1.0 - target_smoothing
    return x, probs, assignments


def make_synthetic_retrieval_attention_data(
    *,
    seed: int,
    train_size: int,
    test_size: int,
    sequence_length: int,
    embedding_dim: int,
    noise_scale: float = 0.05,
    target_smoothing: float = 0.02,
) -> SyntheticRetrievalAttentionData:
    """Generate attention labels for a query-to-matching-key retrieval task."""

    if sequence_length < 4:
        msg = "sequence_length must be at least 4 for retrieval data."
        raise ValueError(msg)
    if not 0.0 <= target_smoothing < 1.0:
        msg = f"target_smoothing must be in [0, 1), got {target_smoothing}."
        raise ValueError(msg)
    rng = np.random.default_rng(seed)
    x_train, probs_train, assignments_train = _make_retrieval_split(
        rng=rng,
        sample_count=train_size,
        sequence_length=sequence_length,
        embedding_dim=embedding_dim,
        noise_scale=noise_scale,
        target_smoothing=target_smoothing,
    )
    x_test, probs_test, assignments_test = _make_retrieval_split(
        rng=rng,
        sample_count=test_size,
        sequence_length=sequence_length,
        embedding_dim=embedding_dim,
        noise_scale=noise_scale,
        target_smoothing=target_smoothing,
    )
    return SyntheticRetrievalAttentionData(
        x_train=x_train,
        probs_train=probs_train,
        assignments_train=assignments_train,
        x_test=x_test,
        probs_test=probs_test,
        assignments_test=assignments_test,
    )
