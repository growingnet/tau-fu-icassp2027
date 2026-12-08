import inspect

import pytest

pytest.importorskip("torchvision")

from pathlib import Path

from PIL import Image
from torch.utils.data import Subset
from torchvision.datasets import ImageFolder

from tau_fu.vision_data import load_cifar10, load_imagefolder_splits

_CLASS_NAMES = ("n00", "n01", "n02")
_IMAGES_PER_CLASS = 4


def _write_tiny_png(path: Path) -> None:
    Image.new("RGB", (8, 8), color=(255, 0, 0)).save(path)


def _make_imagefolder_tree(root: Path) -> None:
    for split in ("train", "val"):
        split_dir = root / split
        for class_name in _CLASS_NAMES:
            class_dir = split_dir / class_name
            class_dir.mkdir(parents=True)
            for index in range(_IMAGES_PER_CLASS):
                _write_tiny_png(class_dir / f"{class_name}_{index}.png")
    (root / "val" / "valprep.sh").write_text("#!/bin/sh\n", encoding="utf-8")


def _imagefolder_classes(dataset: object) -> list[str]:
    current = dataset
    while isinstance(current, Subset):
        current = current.dataset
    classes = getattr(current, "classes", None)
    if classes is not None:
        return list(classes)
    inner = getattr(current, "dataset", None)
    inner_classes = getattr(inner, "classes", None)
    if inner_classes is not None:
        return list(inner_classes)
    msg = "could not find ImageFolder.classes on dataset or wrapped Subset"
    raise AssertionError(msg)


def _subset_labels(dataset: Subset) -> set[int]:
    folder = dataset.dataset
    assert isinstance(folder, ImageFolder)
    return {folder.targets[index] for index in dataset.indices}


def test_imagefolder_ignores_valprep_file_and_subsets(tmp_path: Path) -> None:
    _make_imagefolder_tree(tmp_path)
    train, val = load_imagefolder_splits(
        tmp_path,
        image_size=32,
        used_classes=2,
        sample_fraction=0.5,
        sample_seed=0,
    )
    assert train is not None
    # ImageFolder sees 3 class dirs; used_classes=2 keeps prefix wnids; valprep.sh is not a class
    assert _imagefolder_classes(val) == ["n00", "n01", "n02"] or set(_imagefolder_classes(val)) == {
        "n00",
        "n01",
        "n02",
    }
    assert _imagefolder_classes(train) == ["n00", "n01", "n02"]
    assert "valprep.sh" not in _imagefolder_classes(val)

    assert isinstance(train, Subset)
    assert isinstance(val, Subset)
    assert _subset_labels(train) <= {0, 1}
    assert _subset_labels(val) <= {0, 1}
    kept_train = {_imagefolder_classes(train)[label] for label in _subset_labels(train)}
    kept_val = {_imagefolder_classes(val)[label] for label in _subset_labels(val)}
    assert kept_train == {"n00", "n01"}
    assert kept_val == {"n00", "n01"}

    full_class_count = _IMAGES_PER_CLASS * 2
    assert len(val) == full_class_count
    assert len(train) == full_class_count // 2
    assert len(train) < len(val)

    train_unsampled, val_unsampled = load_imagefolder_splits(
        tmp_path,
        image_size=32,
        used_classes=2,
        sample_fraction=1.0,
        sample_seed=0,
    )
    assert len(val) == len(val_unsampled)
    assert len(train) < len(train_unsampled)


def test_cifar10_defaults_do_not_download(tmp_path: Path) -> None:
    signature = inspect.signature(load_cifar10)
    assert signature.parameters["download"].default is False
    assert Path(signature.parameters["root"].default) == Path.home() / "datasets"
    with pytest.raises(RuntimeError, match="not found"):
        load_cifar10(root=tmp_path, download=False)


def test_imagefolder_rejects_mismatched_train_val_classes(tmp_path: Path) -> None:
    for class_name in ("n00", "n01", "n02"):
        class_dir = tmp_path / "train" / class_name
        class_dir.mkdir(parents=True)
        _write_tiny_png(class_dir / f"{class_name}_0.png")
    for class_name in ("n00", "n01", "n03"):
        class_dir = tmp_path / "val" / class_name
        class_dir.mkdir(parents=True)
        _write_tiny_png(class_dir / f"{class_name}_0.png")
    with pytest.raises(ValueError, match="classes"):
        load_imagefolder_splits(
            tmp_path,
            image_size=32,
            used_classes=2,
            sample_fraction=None,
            sample_seed=0,
        )
