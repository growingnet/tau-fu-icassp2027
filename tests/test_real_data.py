from tau_fu.real_data import subset_indices


def test_used_classes_keeps_prefix_labels() -> None:
    targets = [0, 1, 2, 0, 1, 2]
    keep = subset_indices(targets, used_classes=2, sample_fraction=None, sample_seed=0)
    assert keep == [0, 1, 3, 4]


def test_sample_fraction_is_stratified_and_seeded() -> None:
    targets = [0] * 10 + [1] * 10
    keep_a = subset_indices(targets, used_classes=None, sample_fraction=0.5, sample_seed=0)
    keep_b = subset_indices(targets, used_classes=None, sample_fraction=0.5, sample_seed=0)
    keep_c = subset_indices(targets, used_classes=None, sample_fraction=0.5, sample_seed=1)
    assert keep_a == keep_b
    assert keep_a != keep_c
    assert len([i for i in keep_a if targets[i] == 0]) == 5
    assert len([i for i in keep_a if targets[i] == 1]) == 5


def test_fraction_one_skips_sampling() -> None:
    targets = [0, 1, 0, 1]
    keep = subset_indices(targets, used_classes=None, sample_fraction=1.0, sample_seed=99)
    assert keep == [0, 1, 2, 3]


def test_neither_knob_returns_none() -> None:
    assert subset_indices([0, 1], used_classes=None, sample_fraction=None, sample_seed=0) is None


def test_used_classes_then_fraction_is_sorted() -> None:
    targets = [0] * 4 + [1] * 4 + [2] * 4
    keep = subset_indices(targets, used_classes=2, sample_fraction=0.5, sample_seed=0)
    assert keep == sorted(keep)
    assert all(targets[i] in {0, 1} for i in keep)
    assert len(keep) == 4
