"""Stratified class and sample subsetting for real image data."""

import random
from collections.abc import Sequence
from typing import overload


@overload
def subset_indices(
    targets: Sequence[int],
    *,
    used_classes: None,
    sample_fraction: None,
    sample_seed: int,
) -> None: ...


@overload
def subset_indices(
    targets: Sequence[int],
    *,
    used_classes: int,
    sample_fraction: float | None,
    sample_seed: int,
) -> list[int]: ...


@overload
def subset_indices(
    targets: Sequence[int],
    *,
    used_classes: int | None,
    sample_fraction: float,
    sample_seed: int,
) -> list[int]: ...


@overload
def subset_indices(
    targets: Sequence[int],
    *,
    used_classes: int | None,
    sample_fraction: float | None,
    sample_seed: int,
) -> list[int] | None: ...


def subset_indices(
    targets: Sequence[int],
    *,
    used_classes: int | None,
    sample_fraction: float | None,
    sample_seed: int,
) -> list[int] | None:
    if used_classes is None and sample_fraction is None:
        return None

    indices = [
        index for index, label in enumerate(targets) if used_classes is None or label < used_classes
    ]
    if sample_fraction is not None and sample_fraction != 1.0:
        rng = random.Random(sample_seed)
        by_class: dict[int, list[int]] = {}
        for index in indices:
            by_class.setdefault(targets[index], []).append(index)
        sampled: list[int] = []
        for label in sorted(by_class):
            class_indices = by_class[label]
            keep_count = max(1, round(len(class_indices) * sample_fraction))
            sampled.extend(rng.sample(class_indices, keep_count))
        indices = sampled
    return sorted(indices)
