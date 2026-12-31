"""Model registry, parameter counting, and forward-pass FLOPs estimation."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from looped_vision.models.isotropic_cnn import IsotropicCNN
from looped_vision.models.pyramidal_cnn import PyramidalResNet
from looped_vision.models.vit import IsotropicViT
from looped_vision.models.maze_models import MazeDeepCNN, MazeLoopedCNN, MazeLoopedViT


ACT1_MAIN_MODELS: list[dict[str, Any]] = [
    {
        "id": "iso_cnn_shallow",
        "label": "Isotropic CNN (Shallow)",
        "family": "Isotropic CNN",
        "kind": "shallow",
        "steps": 1,
        "progressive_loss": False,
        "description": "1 ConvNeXt block, 1 step (parameter-matched baseline).",
    },
    {
        "id": "iso_cnn_deep",
        "label": "Isotropic CNN (Deep 8×)",
        "family": "Isotropic CNN",
        "kind": "deep",
        "steps": 8,
        "progressive_loss": False,
        "description": "8 distinct ConvNeXt blocks (FLOPs-matched baseline).",
    },
    {
        "id": "iso_cnn_looped_1x8",
        "label": "Looped CNN (1×8)",
        "family": "Isotropic CNN",
        "kind": "looped",
        "steps": 8,
        "progressive_loss": True,
        "description": "1 shared ConvNeXt block looped 8 times with input injection.",
    },
    {
        "id": "iso_cnn_looped_2x4",
        "label": "Looped Cell CNN (2×4)",
        "family": "Isotropic CNN",
        "kind": "looped",
        "steps": 8,
        "progressive_loss": True,
        "description": "2-block cell looped 4 times (8 effective layers, 2× cell capacity).",
    },
    {
        "id": "pyr_resnet_normal",
        "label": "Pyramidal ResNet (Normal)",
        "family": "Pyramidal ResNet",
        "kind": "deep",
        "steps": 12,
        "progressive_loss": False,
        "description": "3 spatial stages with 4 distinct blocks per stage (12 total).",
    },
    {
        "id": "pyr_resnet_looped",
        "label": "Per-Stage Looped ResNet",
        "family": "Pyramidal ResNet",
        "kind": "looped",
        "steps": 12,
        "progressive_loss": False,
        "description": "3 spatial stages sharing 1 block looped 4× inside each stage.",
    },
    {
        "id": "vit_deep",
        "label": "ViT (Deep 8×)",
        "family": "Isotropic ViT",
        "kind": "deep",
        "steps": 8,
        "progressive_loss": False,
        "description": "8 distinct Transformer blocks (patch 8, 256 tokens).",
    },
    {
        "id": "vit_looped",
        "label": "Looped ViT (1×8)",
        "family": "Isotropic ViT",
        "kind": "looped",
        "steps": 8,
        "progressive_loss": True,
        "description": "1 shared Transformer block looped 8× with x₀ injection.",
    },
]

ACT1_ABLATION_MODELS: list[dict[str, Any]] = [
    {
        "id": "abl_baseline_ln_inj_prog",
        "label": "Baseline Looped (LN + x₀ + Prog)",
        "group": "baseline",
        "progressive_loss": True,
        "description": "Reference recipe: LayerNorm2d, input injection, progressive loss.",
    },
    {
        "id": "abl_batchnorm_trap",
        "label": "Shared BatchNorm2d (Trap)",
        "group": "norm",
        "progressive_loss": True,
        "description": "Replaces LayerNorm2d with shared BatchNorm2d across iterations.",
    },
    {
        "id": "abl_no_input_injection",
        "label": "No Input Injection (No x₀)",
        "group": "injection",
        "progressive_loss": True,
        "description": "Removes stem feature recall x₀ from loop iterations.",
    },
    {
        "id": "abl_final_loss_only",
        "label": "Final-Step Loss Only",
        "group": "supervision",
        "progressive_loss": False,
        "description": "Supervises only t=T with no intermediate progressive supervision.",
    },
    {
        "id": "abl_step_embed",
        "label": "With Learned Step Embed",
        "group": "conditioning",
        "progressive_loss": True,
        "description": "Adds a learned step vector e_t at each loop iteration.",
    },
]


def build_act1_model(
    model_id: str,
    num_classes: int = 10,
    dim: int = 192,
    num_heads: int = 6,
    steps: int = 8,
) -> nn.Module:
    if model_id == "iso_cnn_shallow":
        return IsotropicCNN(num_classes=num_classes, dim=dim, mode="shallow", steps=1)
    if model_id == "iso_cnn_deep":
        return IsotropicCNN(num_classes=num_classes, dim=dim, mode="deep", steps=steps)
    if model_id in ("iso_cnn_looped_1x8", "abl_baseline_ln_inj_prog"):
        return IsotropicCNN(
            num_classes=num_classes,
            dim=dim,
            mode="looped",
            steps=steps,
            num_unique_blocks=1,
            norm_type="ln",
            use_input_injection=True,
            use_step_embed=False,
        )
    if model_id == "iso_cnn_looped_2x4":
        return IsotropicCNN(
            num_classes=num_classes,
            dim=dim,
            mode="looped",
            steps=steps,
            num_unique_blocks=2,
            norm_type="ln",
            use_input_injection=True,
        )
    if model_id == "iso_cnn_looped_stabilized":
        return IsotropicCNN(
            num_classes=num_classes,
            dim=dim,
            mode="looped",
            steps=steps,
            num_unique_blocks=1,
            norm_type="ln",
            use_input_injection=True,
            pre_norm_inject=True,
        )
    if model_id == "pyr_resnet_normal":
        c0 = max(32, dim // 3)
        c0 = (c0 // 8) * 8
        return PyramidalResNet(
            num_classes=num_classes,
            channels=(c0, c0 * 2, c0 * 4),
            blocks_per_stage=4,
            shared=False,
        )
    if model_id == "pyr_resnet_looped":
        c0 = max(32, dim // 3)
        c0 = (c0 // 8) * 8
        return PyramidalResNet(
            num_classes=num_classes,
            channels=(c0, c0 * 2, c0 * 4),
            blocks_per_stage=4,
            shared=True,
        )
    if model_id == "vit_deep":
        return IsotropicViT(num_classes=num_classes, dim=dim, num_heads=num_heads, mode="deep", steps=steps)
    if model_id == "vit_looped":
        return IsotropicViT(num_classes=num_classes, dim=dim, num_heads=num_heads, mode="looped", steps=steps)
    if model_id == "abl_batchnorm_trap":
        return IsotropicCNN(
            num_classes=num_classes,
            dim=dim,
            mode="looped",
            steps=steps,
            num_unique_blocks=1,
            norm_type="bn",
            use_input_injection=True,
        )
    if model_id == "abl_no_input_injection":
        return IsotropicCNN(
            num_classes=num_classes,
            dim=dim,
            mode="looped",
            steps=steps,
            num_unique_blocks=1,
            norm_type="ln",
            use_input_injection=False,
        )
    if model_id == "abl_final_loss_only":
        return IsotropicCNN(
            num_classes=num_classes,
            dim=dim,
            mode="looped",
            steps=steps,
            num_unique_blocks=1,
            norm_type="ln",
            use_input_injection=True,
        )
    if model_id == "abl_step_embed":
        return IsotropicCNN(
            num_classes=num_classes,
            dim=dim,
            mode="looped",
            steps=steps,
            num_unique_blocks=1,
            norm_type="ln",
            use_input_injection=True,
            use_step_embed=True,
            max_step_embeds=steps,
        )
    raise ValueError(f"Unknown Act 1 model_id: {model_id!r}")


def build_act2_model(
    model_id: str,
    channels: int = 64,
    num_heads: int = 4,
    deep_depth: int = 16,
    train_steps: int = 16,
) -> nn.Module:
    if model_id == "maze_cnn_normal":
        return MazeDeepCNN(channels=channels, depth=deep_depth, use_recall=True)
    if model_id == "maze_cnn_looped":
        return MazeLoopedCNN(channels=channels, default_steps=train_steps, use_recall=True)
    if model_id == "maze_vit_looped":
        return MazeLoopedViT(dim=channels, num_heads=num_heads, default_steps=train_steps)
    raise ValueError(f"Unknown Act 2 model_id: {model_id!r}")


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def estimate_flops(
    model: nn.Module,
    input_shape: tuple[int, ...] = (1, 3, 128, 128),
    steps: int | None = None,
) -> int:
    """Estimate forward-pass FLOPs (2 * MACs) via module forward hooks.

    Captures looped reuse accurately because hooks fire once per invocation.
    """
    total_macs = 0
    handles = []

    def conv_hook(mod: nn.Conv2d, inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
        nonlocal total_macs
        x = inp[0]
        bsz = x.shape[0]
        kh, kw = mod.kernel_size
        out_c, out_h, out_w = out.shape[1], out.shape[2], out.shape[3]
        macs = bsz * out_h * out_w * out_c * (mod.in_channels // mod.groups) * kh * kw
        total_macs += macs

    def linear_hook(mod: nn.Linear, inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
        nonlocal total_macs
        num_tokens = out.numel() // mod.out_features
        total_macs += num_tokens * mod.in_features * mod.out_features

    def mha_hook(
        mod: nn.MultiheadAttention, inp: tuple[torch.Tensor, ...], out: tuple[torch.Tensor, ...]
    ) -> None:
        nonlocal total_macs
        q = inp[0]
        if q.dim() == 3:
            bsz, seq, dim = q.shape
            # QKV projections + attn scores + attn*V + out projection
            total_macs += bsz * (3 * seq * dim * dim + 2 * seq * seq * dim + seq * dim * dim)

    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            handles.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, nn.Linear):
            handles.append(m.register_forward_hook(linear_hook))
        elif isinstance(m, nn.MultiheadAttention):
            handles.append(m.register_forward_hook(mha_hook))

    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    dummy = torch.zeros(input_shape, device=device)
    with torch.no_grad():
        if steps is not None:
            model(dummy, steps=steps)
        else:
            model(dummy)

    for h in handles:
        h.remove()
    if was_training:
        model.train()

    return int(2 * total_macs)
