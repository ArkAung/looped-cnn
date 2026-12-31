"""Imagenette (128x128, 10 classes) downloader, GPU-fast uint8 tensor cache, and sample selector."""

from __future__ import annotations

import tarfile
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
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


def prepare_imagenette_batch(
    x: torch.Tensor,
    training: bool = False,
    image_size: int = 128,
) -> torch.Tensor:
    """Convert a uint8 (B, 3, H, W) RAM-cached batch into augmented normalized float32 on device.

    If `x` is already floating-point (e.g. from disk ImageFolder), returns it unchanged.
    """
    if x.dtype != torch.uint8:
        return x

    xf = x.float().div_(255.0)
    bsz, _, h, w = xf.shape

    if training:
        # 1. Vectorized per-image horizontal flip (p=0.5)
        flip_mask = torch.rand(bsz, device=xf.device) < 0.5
        if flip_mask.any():
            xf = xf.clone()
            xf[flip_mask] = torch.flip(xf[flip_mask], dims=[3])

        # 2. Vectorized random resized crop via affine_grid + grid_sample
        scale = torch.empty(bsz, device=xf.device).uniform_(0.72, 1.0)
        max_shift = 1.0 - scale
        tx = (torch.rand(bsz, device=xf.device) * 2.0 - 1.0) * max_shift
        ty = (torch.rand(bsz, device=xf.device) * 2.0 - 1.0) * max_shift

        theta = torch.zeros(bsz, 2, 3, device=xf.device, dtype=xf.dtype)
        theta[:, 0, 0] = scale
        theta[:, 1, 1] = scale
        theta[:, 0, 2] = tx
        theta[:, 1, 2] = ty
        grid = F.affine_grid(theta, size=(bsz, 3, image_size, image_size), align_corners=False)
        xf = F.grid_sample(xf, grid, mode="bilinear", padding_mode="border", align_corners=False)

        # 3. Vectorized brightness and contrast jitter
        brightness = torch.empty(bsz, 1, 1, 1, device=xf.device).uniform_(-0.16, 0.16)
        contrast = torch.empty(bsz, 1, 1, 1, device=xf.device).uniform_(0.84, 1.16)
        means = xf.mean(dim=(2, 3), keepdim=True)
        xf = ((xf - means) * contrast + means + brightness).clamp_(0.0, 1.0)
    else:
        if h > image_size and w > image_size:
            top = (h - image_size) // 2
            left = (w - image_size) // 2
            xf = xf[:, :, top : top + image_size, left : left + image_size]
        elif h != image_size or w != image_size:
            xf = F.interpolate(xf, size=(image_size, image_size), mode="bilinear", align_corners=False)

    mean = torch.tensor(IMAGENETTE_MEAN, device=xf.device, dtype=xf.dtype).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENETTE_STD, device=xf.device, dtype=xf.dtype).view(1, 3, 1, 1)
    return (xf - mean) / std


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


def _ordered_image_folder(split_dir: Path, transform: transforms.Compose | None) -> datasets.ImageFolder:
    ds = datasets.ImageFolder(str(split_dir), transform=transform)
    expected = {syn: i for i, syn in enumerate(IMAGENETTE_SYNSETS)}
    if all(cls in expected for cls in ds.classes):
        remap = {ds.class_to_idx[syn]: expected[syn] for syn in IMAGENETTE_SYNSETS}
        ds.samples = [(p, remap[y]) for p, y in ds.samples]
        ds.targets = [remap[y] for y in ds.targets]
        ds.class_to_idx = expected
        ds.classes = IMAGENETTE_CLASSES
    return ds


class _TensorRAMDataset(Dataset):
    """Stores pre-decoded uint8 (N, 3, H, W) tensor in RAM (optionally cached to a .pt file)."""

    def __init__(
        self,
        base_ds: datasets.ImageFolder,
        target_size: int,
        cache_file: Path | None = None,
    ) -> None:
        if cache_file is not None and cache_file.exists():
            blob = torch.load(cache_file, weights_only=True)
            self.images: torch.Tensor = blob["images"]
            self.targets: torch.Tensor = blob["targets"]
            return

        prep = transforms.Compose(
            [
                transforms.Resize(target_size),
                transforms.CenterCrop(target_size),
            ]
        )
        n = len(base_ds.samples)
        images = torch.empty((n, 3, target_size, target_size), dtype=torch.uint8)
        targets = torch.empty((n,), dtype=torch.long)
        for i, (path, target) in enumerate(base_ds.samples):
            with Image.open(path) as img:
                rgb = prep(img.convert("RGB"))
            arr = np.asarray(rgb, dtype=np.uint8)
            images[i] = torch.from_numpy(arr).permute(2, 0, 1).contiguous()
            targets[i] = int(target)

        self.images = images
        self.targets = targets
        if cache_file is not None:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"images": images, "targets": targets}, cache_file)

    def __len__(self) -> int:
        return int(self.images.shape[0])

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        return self.images[idx], int(self.targets[idx])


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
    if cache_in_ram:
        train_size = int(image_size * 1.125)
        cache_dir = Path(data_dir) / "tensor_cache"
        train_folder = _ordered_image_folder(extracted / "train", None)
        val_folder = _ordered_image_folder(extracted / "val", None)
        train_cache = cache_dir / f"train_{train_size}.pt"
        val_cache = cache_dir / f"val_{image_size}.pt"
        print(f"Loading Imagenette uint8 tensor cache (train={train_size}px, val={image_size}px)...")
        train_ds: Dataset = _TensorRAMDataset(train_folder, train_size, cache_file=train_cache)
        val_ds: Dataset = _TensorRAMDataset(val_folder, image_size, cache_file=val_cache)
        eff_workers = 0
    else:
        train_tf, val_tf = _make_transforms(image_size)
        train_ds = _ordered_image_folder(extracted / "train", train_tf)
        val_ds = _ordered_image_folder(extracted / "val", val_tf)
        eff_workers = num_workers

    rng = np.random.default_rng(seed)
    if max_train is not None and max_train < len(train_ds):
        idx = rng.choice(len(train_ds), size=max_train, replace=False).tolist()
        train_ds = Subset(train_ds, idx)
    if max_val is not None and max_val < len(val_ds):
        idx = rng.choice(len(val_ds), size=max_val, replace=False).tolist()
        val_ds = Subset(val_ds, idx)

    pin = torch.cuda.is_available()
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
    """Save clean thumbnail PNGs for selected val samples and return metadata + normalized tensor."""
    out = Path(output_dir) / "samples"
    out.mkdir(parents=True, exist_ok=True)
    indices = select_curated_val_indices(val_ds, num_samples=num_samples)

    mean = torch.tensor(IMAGENETTE_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENETTE_STD).view(3, 1, 1)

    metas: list[dict[str, Any]] = []
    raw_tensors: list[torch.Tensor] = []
    for i, ds_idx in enumerate(indices):
        img_t, label = val_ds[ds_idx]
        raw_tensors.append(img_t)
        if img_t.dtype == torch.uint8:
            arr = img_t.permute(1, 2, 0).numpy()
        else:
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
    batch = torch.stack(raw_tensors, dim=0)
    return metas, prepare_imagenette_batch(batch, training=False, image_size=thumb_size)
