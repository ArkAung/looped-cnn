"""Losses for Act 1 progressive supervision and Act 2 Bansal-style progressive recall training."""

from __future__ import annotations

import random
import torch
import torch.nn as nn
import torch.nn.functional as F


def act1_progressive_loss(
    step_logits: torch.Tensor,
    targets: torch.Tensor,
    label_smoothing: float = 0.1,
    final_weight: float = 0.65,
) -> torch.Tensor:
    """Weighted progressive cross-entropy across iterations t=1..T.

    Combines final-step loss with linearly increasing intermediate weights so early
    iterations remain anytime-readable while preserving strong final accuracy.
    """
    t_steps = step_logits.shape[0]
    if t_steps == 1:
        return F.cross_entropy(step_logits[0], targets, label_smoothing=label_smoothing)

    loss_final = F.cross_entropy(step_logits[-1], targets, label_smoothing=label_smoothing)
    weights = torch.arange(1, t_steps, device=step_logits.device, dtype=step_logits.dtype)
    weights = weights / weights.sum()
    loss_inter = sum(
        weights[i] * F.cross_entropy(step_logits[i], targets, label_smoothing=label_smoothing)
        for i in range(t_steps - 1)
    )
    return final_weight * loss_final + (1.0 - final_weight) * loss_inter


def maze_cross_entropy_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    pos_weight: float = 1.0,
) -> torch.Tensor:
    """Pixel-wise cross-entropy for (B, 2, H, W) maze path logits."""
    weight = torch.tensor([1.0, pos_weight], device=logits.device, dtype=logits.dtype)
    return F.cross_entropy(logits, targets, weight=weight)


def maze_progressive_recall_step(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    max_iters: int = 16,
    max_grad_iters: int = 8,
    prog_weight: float = 0.5,
    pos_weight: float = 1.0,
) -> torch.Tensor:
    """Hybrid progressive + full-unroll training loss (Bansal et al., 2022).

    With probability `prog_weight`, runs `n` detached warm-up iterations under torch.no_grad()
    before backpropagating through `k` additional iterations. This prevents the network
    from memorizing iteration index `t` and teaches a contractive/extrapolable update rule.
    """
    use_prog = prog_weight > 0.0 and random.random() < prog_weight
    if hasattr(model, "step") and hasattr(model, "stem") and hasattr(model, "head") and use_prog:
        n = random.randint(0, max(0, max_iters - 2))
        k = random.randint(1, min(max_grad_iters, max(1, max_iters - n)))

        with torch.no_grad():
            h = model.stem(x)
            for _ in range(n):
                h = model.step(h, x)
        h = h.detach()
        for _ in range(k):
            h = model.step(h, x)
        logits = model.head(h)
        return maze_cross_entropy_loss(logits, y, pos_weight=pos_weight)

    # For MazeLoopedViT (token space) or full-unroll step
    if not use_prog or not hasattr(model, "block"):
        logits = model(x, steps=max_iters)
        return maze_cross_entropy_loss(logits, y, pos_weight=pos_weight)

    # Progressive fallback for MazeLoopedViT
    n = random.randint(0, max(0, max_iters - 2))
    k = random.randint(1, min(max_grad_iters, max(1, max_iters - n)))
    from looped_vision.models.vit import build_2d_sincos_pos_embed

    b, _, height, width = x.shape
    with torch.no_grad():
        feat = model.stem(x)
        tokens = feat.flatten(2).transpose(1, 2)
        pos = build_2d_sincos_pos_embed(height, width, model.dim, x.device, tokens.dtype)
        x0 = tokens + pos
        h = x0
        for _ in range(n):
            h = model.block(h, x0=x0)
    h = h.detach()
    for _ in range(k):
        h = model.block(h, x0=x0)
    logits = model._to_logits(h, height, width)
    return maze_cross_entropy_loss(logits, y, pos_weight=pos_weight)
