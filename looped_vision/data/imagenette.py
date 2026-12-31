"""Imagenette (128x128, 10 classes) downloader, transforms, and curated sample selector."""

from __future__ import annotations

import os
import tarfile
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

from looped_vision.config import IMAGENETTE_CLASSES, IMAGENETTE_SYNSETS

IMAGENETTE_URL = "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz"
IMAGENETTE_MEAN = (0.485, 0.456, 0.406)
IMAGENETTE_STD = (0.229, 0.224, 0.225)


def download_imagenette(data_dir: str | Path) -> Path:
    """Download and extract imagenette2-160 if not already present."""
    root = Path(data_dir)
    root.mkdir(parents=True, exist_ok=True)
    extracted = root / "imagenette2-160"
    if (extracted / "train").is_dir() and (extracted / "val").is_dir():
        return extracted

    tgz_path = root / "imagenette2-160.tgz"
    if not tgz_path.exists():
        print(f"Downloading Imagenette from {IMAGENETTE_URL} -> {tgz_path}")
        urllib.request.urlretrieve(IMAGENETTE_URL, tgz_path)

    print(f"Extracting {tgz_path} -> {root}")
    with tarfile.open(tgz_path, "r:gz") as tar:
        tar.extractall(path=root)
    return extracted


def _make_transforms(image_size: int) -> tuple[transforms.Compose, transforms.Compose]:
    train_tf = transforms.Compose(
        [
            transforms.RandomResizedCrop(image_size, scale=(0.55, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENETTE_MEAN, IMAGENETTE_STD),
        ]
    )
    val_tf = transforms.Compose(
        [
            transforms.Resize(int(image_size * 1.125)),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENETTE_MEAN, IMAGENETTE_STD),
        ]
    )
    return train_tf, val_tf


def _ordered_image_folder(split_dir: Path, transform: transforms.Compose) -> datasets.ImageFolder:
    ds = datasets.ImageFolder(str(split_dir), transform=transform)
    # Ensure deterministic synset -> class index mapping
    expected = {syn: i for i, syn in enumerate(IMAGENETTE_SYNSETS)}
    if all(cls in expected for cls in ds.classes):
        remap = {ds.class_to_idx[syn]: expected[syn] for syn in IMAGENETTE_SYNSETS}
        ds.samples = [(p, remap[y]) for p, y in ds.samples]
        ds.targets = [remap[y] for y in ds.targets]
        ds.class_to_idx = expected
        ds.classes = IMAGENETTE_CLASSES
    return ds


class _RAMImageDataset(Dataset):
    """Pre-loads decoded RGB PIL images into RAM so repeated epochs avoid disk JPEG I/O."""

    def __init__(self, base_ds: datasets.ImageFolder, transform: transforms.Compose) -> None:
        self.transform = transform
        self.images: list[Image.Image] = []
        self.targets: list[int] = []
        for path, target in base_ds.samples:
            with Image.open(path) as img:
                self.images.append(img.convert("RGB"))
            self.targets.append(int(target))

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        return self.transform(self.images[idx]), self.targets[idx]


def build_imagenette_loaders(
    data_dir: str | Path,
    image_size: int = 128,
    batch_size: int = 128,
    num_workers: int = 4,
    max_train: int | None = None,
    max_val: int | None = None,
    seed: int = 42,
    cache_in_ram: bool = False,
) -> tuple[DataLoader, DataLoader, Dataset]:
    """Return (train_loader, val_loader, val_dataset)."""
    extracted = download_imagenette(data_dir)
    train_tf, val_tf = _make_transforms(image_size)
    train_folder = _ordered_image_folder(extracted / "train", train_tf)
    val_folder = _ordered_image_folder(extracted / "val", val_tf)

    if cache_in_ram:
        print(f"Caching Imagenette ({len(train_folder)} train, {len(val_folder)} val) in RAM...")
        train_ds: Dataset = _RAMImageDataset(train_folder, train_tf)
        val_ds: Dataset = _RAMImageDataset(val_folder, val_tf)
    else:
        train_ds = train_folder
        val_ds = val_folder

    rng = np.random.default_rng(seed)
    if max_train is not None and max_train < len(train_ds):
        idx = rng.choice(len(train_ds), size=max_train, replace=False).tolist()
        train_ds = Subset(train_ds, idx)
    if max_val is not None and max_val < len(val_ds):
        idx = rng.choice(len(val_ds), size=max_val, replace=False).tolist()
        val_ds = Subset(val_ds, idx)

    pin = torch.cuda.is_available()
    eff_workers = 0 if cache_in_ram else num_workers
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=eff_workers,
        pin_memory=pin,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=eff_workers,
        pin_memory=pin,
    )
    return train_loader, val_loader, val_ds


def select_curated_val_indices(val_ds: Dataset, num_samples: int = 12) -> list[int]:
    """Pick balanced, deterministic validation indices covering all 10 classes."""
    by_class: dict[int, list[int]] = {i: [] for i in range(len(IMAGENETTE_CLASSES))}
    for idx in range(len(val_ds)):
        _, label = val_ds[idx]
        if int(label) in by_class:
            by_class[int(label)].append(idx)

    chosen: list[int] = []
    round_idx = 0
    while len(chosen) < num_samples:
        added = False
        for c in range(len(IMAGENETTE_CLASSES)):
            items = by_class[c]
            if round_idx < len(items):
                # Pick a deterministic middle-ish item rather than always index 0
                pick = items[min(len(items) - 1, (round_idx * 37 + 11) % len(items))]
                if pick not in chosen:
                    chosen.append(pick)
                    added = True
                    if len(chosen) >= num_samples:
                        break
        if not added:
            break
        round_idx += 1
    return chosen


def save_curated_samples(
    val_ds: Dataset,
    output_dir: str | Path,
    num_samples: int = 12,
    thumb_size: int = 128,
) -> tuple[list[dict[str, Any]], torch.Tensor]:
    """Save clean thumbnail PNGs for selected val samples and return metadata + batch tensor."""
    out = Path(output_dir) / "samples"
    out.mkdir(parents=True, exist_ok=True)
    indices = select_curated_val_indices(val_ds, num_samples=num_samples)

    mean = torch.tensor(IMAGENETTE_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENETTE_STD).view(3, 1, 1)

    metas: list[dict[str, Any]] = []
    tensors: list[torch.Tensor] = []
    for i, ds_idx in enumerate(indices):
        img_t, label = val_ds[ds_idx]
        tensors.append(img_t)
        unnorm = (img_t * std + mean).clamp(0.0, 1.0)
        arr = (unnorm.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
        pil_img = Image.fromarray(arr).resize((thumb_size, thumb_size), Image.Resampling.BICUBIC)
        filename = f"sample_{i:02d}_{IMAGENETTE_CLASSES[int(label)].lower().replace(' ', '_')}.png"
        pil_img.save(out / filename, optimize=True)
        metas.append(
            {
                "id": f"sample_{i:02d}",
                "imageUrl": f"data/samples/{filename}",
                "trueLabel": int(label),
                "trueClass": IMAGENETTE_CLASSES[int(label)],
            }
        )
    return metas, torch.stack(tensors, dim=0)
