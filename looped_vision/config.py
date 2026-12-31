"""Configuration dataclasses for Act 1 (Imagenette) and Act 2 (2D Mazes)."""

from __future__ import annotations

from dataclasses import dataclass, field


IMAGENETTE_CLASSES = [
    "tench",
    "English springer",
    "cassette player",
    "chain saw",
    "church",
    "French horn",
    "garbage truck",
    "gas pump",
    "golf ball",
    "parachute",
]

IMAGENETTE_SYNSETS = [
    "n01440764",
    "n02102040",
    "n02979186",
    "n03000684",
    "n03028079",
    "n03394916",
    "n03417042",
    "n03425413",
    "n03445777",
    "n03888257",
]


@dataclass
class Act1Config:
    data_dir: str = "./data"
    output_dir: str = "./site/public/data"
    image_size: int = 128
    num_classes: int = 10
    dim: int = 192
    num_heads: int = 6
    default_steps: int = 8
    eval_steps: list[int] = field(default_factory=lambda: list(range(1, 17)))
    epochs: int = 50
    batch_size: int = 128
    lr: float = 1.5e-3
    weight_decay: float = 0.05
    label_smoothing: float = 0.1
    seed: int = 42
    num_workers: int = 4
    num_samples: int = 12
    progressive_loss: bool = True
    device: str = "auto"
    amp: bool = True


@dataclass
class Act2Config:
    data_dir: str = "./data"
    output_dir: str = "./site/public/data"
    channels: int = 64
    num_heads: int = 4
    deep_depth: int = 20
    train_steps: int = 20
    train_sizes: list[int] = field(default_factory=lambda: [9, 13])
    train_count_per_size: int = 8000
    test_sizes: list[int] = field(default_factory=lambda: [9, 13, 19, 25, 31])
    test_count_per_size: int = 200
    eval_loop_budgets: list[int] = field(
        default_factory=lambda: [4, 8, 12, 16, 20, 28, 40, 60, 80, 100]
    )
    epochs_normal: int = 40
    epochs_looped: int = 60
    batch_size: int = 128
    lr: float = 1e-3
    weight_decay: float = 1e-4
    prog_weight: float = 0.5
    pos_class_weight: float = 1.0
    seed: int = 42
    num_workers: int = 2
    device: str = "auto"
    amp: bool = True
