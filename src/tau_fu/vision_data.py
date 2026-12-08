"""ImageNet ImageFolder and CIFAR-10 loaders with the cluster subset contract."""

from pathlib import Path

import torchvision
from torch.utils.data import Subset

from tau_fu.real_data import subset_indices

# Stage B on the real ImageNet tree: used_classes=100, sample_fraction=0.1
# yields about 13k train / 5000 val. IMAGENET_ROOT is read by the suite script.

_DEFAULT_CIFAR_ROOT = Path.home() / "datasets"
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)
_CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
_CIFAR_STD = (0.2470, 0.2435, 0.2616)
_RESIZE_BY_CROP = {
    32: 37,
    64: 73,
    128: 146,
    224: 256,
}


def load_imagefolder_splits(
    root: Path | str,
    *,
    image_size: int,
    used_classes: int,
    sample_fraction: float | None,
    sample_seed: int,
) -> tuple[Subset, Subset]:
    root_path = Path(root)
    train_transform, val_transform = _imagenet_transforms(image_size)
    train_set = torchvision.datasets.ImageFolder(
        str(root_path / "train"),
        transform=train_transform,
    )
    val_set = torchvision.datasets.ImageFolder(
        str(root_path / "val"),
        transform=val_transform,
    )
    if list(train_set.classes) != list(val_set.classes):
        msg = (
            "train/val classes must match before subsetting; "
            f"got {train_set.classes!r} vs {val_set.classes!r}."
        )
        raise ValueError(msg)
    return (
        _maybe_subset(
            train_set,
            used_classes=used_classes,
            sample_fraction=sample_fraction,
            sample_seed=sample_seed,
        ),
        _maybe_subset(
            val_set,
            used_classes=used_classes,
            sample_fraction=None,
            sample_seed=sample_seed,
        ),
    )


def load_cifar10(
    *,
    root: Path | str = _DEFAULT_CIFAR_ROOT,
    download: bool = False,
) -> tuple[torchvision.datasets.CIFAR10, torchvision.datasets.CIFAR10]:
    train_transform, val_transform = _cifar_transforms()
    root_str = str(root)
    train_set = torchvision.datasets.CIFAR10(
        root_str,
        train=True,
        download=download,
        transform=train_transform,
    )
    val_set = torchvision.datasets.CIFAR10(
        root_str,
        train=False,
        download=download,
        transform=val_transform,
    )
    return train_set, val_set


def _imagenet_transforms(
    image_size: int,
) -> tuple[torchvision.transforms.Compose, torchvision.transforms.Compose]:
    try:
        resize_size = _RESIZE_BY_CROP[image_size]
    except KeyError:
        allowed = ", ".join(str(size) for size in sorted(_RESIZE_BY_CROP))
        msg = f"Unsupported image_size {image_size}; expected one of {allowed}."
        raise ValueError(msg) from None
    normalize = torchvision.transforms.Normalize(_IMAGENET_MEAN, _IMAGENET_STD)
    train_transform = torchvision.transforms.Compose(
        [
            torchvision.transforms.RandomResizedCrop(image_size),
            torchvision.transforms.RandomHorizontalFlip(),
            torchvision.transforms.ToTensor(),
            normalize,
        ]
    )
    val_transform = torchvision.transforms.Compose(
        [
            torchvision.transforms.Resize(resize_size),
            torchvision.transforms.CenterCrop(image_size),
            torchvision.transforms.ToTensor(),
            normalize,
        ]
    )
    return train_transform, val_transform


def _cifar_transforms() -> tuple[torchvision.transforms.Compose, torchvision.transforms.Compose]:
    normalize = torchvision.transforms.Normalize(_CIFAR_MEAN, _CIFAR_STD)
    train_transform = torchvision.transforms.Compose(
        [
            torchvision.transforms.RandomCrop(32, padding=4),
            torchvision.transforms.RandomHorizontalFlip(),
            torchvision.transforms.ToTensor(),
            normalize,
        ]
    )
    val_transform = torchvision.transforms.Compose(
        [
            torchvision.transforms.ToTensor(),
            normalize,
        ]
    )
    return train_transform, val_transform


def _maybe_subset(
    dataset: torchvision.datasets.ImageFolder,
    *,
    used_classes: int,
    sample_fraction: float | None,
    sample_seed: int,
) -> Subset:
    indices = subset_indices(
        dataset.targets,
        used_classes=used_classes,
        sample_fraction=sample_fraction,
        sample_seed=sample_seed,
    )
    return Subset(dataset, indices)
