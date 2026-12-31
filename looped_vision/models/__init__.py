"""Model architectures for Act 1 (natural vision) and Act 2 (2D maze reasoning)."""

from looped_vision.models.isotropic_cnn import IsotropicCNN
from looped_vision.models.pyramidal_cnn import PyramidalResNet
from looped_vision.models.vit import IsotropicViT
from looped_vision.models.maze_models import MazeDeepCNN, MazeLoopedCNN, MazeLoopedViT
from looped_vision.models.registry import (
    ACT1_MAIN_MODELS,
    ACT1_ABLATION_MODELS,
    build_act1_model,
    build_act2_model,
    count_params,
    estimate_flops,
)

__all__ = [
    "IsotropicCNN",
    "PyramidalResNet",
    "IsotropicViT",
    "MazeDeepCNN",
    "MazeLoopedCNN",
    "MazeLoopedViT",
    "ACT1_MAIN_MODELS",
    "ACT1_ABLATION_MODELS",
    "build_act1_model",
    "build_act2_model",
    "count_params",
    "estimate_flops",
]
