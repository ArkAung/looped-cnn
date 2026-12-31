"""Act 2 models for 2D Maze Solving: Deep Unrolled CNN, Looped Recall CNN, and Looped ViT.

Input tensor convention: (B, 3, H, W)
  - Channel 0: wall mask (1.0 = open corridor, 0.0 = wall)
  - Channel 1: start cell (1.0 at start)
  - Channel 2: goal cell (1.0 at goal)

Output tensor: (B, 2, H, W) logits for [background, shortest-path].
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from looped_vision.models.blocks import TransformerLoopBlock, make_norm
from looped_vision.models.vit import build_2d_sincos_pos_embed


class MazeRecallBlock(nn.Module):
    """Deep Thinking residual block with raw-input recall (Schwarzschild et al., 2021)."""

    def __init__(self, channels: int = 64, use_recall: bool = True) -> None:
        super().__init__()
        self.use_recall = use_recall
        in_ch = channels + 3 if use_recall else channels
        self.proj = nn.Conv2d(in_ch, channels, kernel_size=3, padding=1)
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.norm1 = make_norm("gn", channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.norm2 = make_norm("gn", channels)

    def forward(self, h: torch.Tensor, x_raw: torch.Tensor) -> torch.Tensor:
        inp = torch.cat([h, x_raw], dim=1) if self.use_recall else h
        x = F.relu(self.proj(inp))
        out = F.relu(self.norm1(self.conv1(x)))
        out = self.norm2(self.conv2(out))
        return F.relu(h + out)


class MazeLoopedCNN(nn.Module):
    """Isotropic weight-shared CNN for algorithmic 2D maze solving with OOD test-time scaling."""

    def __init__(self, channels: int = 64, default_steps: int = 16, use_recall: bool = True) -> None:
        super().__init__()
        self.channels = channels
        self.default_steps = default_steps
        self.use_recall = use_recall

        self.stem = nn.Sequential(
            nn.Conv2d(3, channels, kernel_size=3, padding=1),
            make_norm("gn", channels),
            nn.ReLU(),
        )
        self.block = MazeRecallBlock(channels=channels, use_recall=use_recall)
        self.head = nn.Sequential(
            nn.Conv2d(channels, channels // 2, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(channels // 2, 2, kernel_size=1),
        )

    def step(self, h: torch.Tensor, x_raw: torch.Tensor) -> torch.Tensor:
        return self.block(h, x_raw)

    def forward(
        self,
        x: torch.Tensor,
        steps: int | None = None,
        return_trajectory: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, Any]]:
        total_steps = self.default_steps if steps is None else steps
        h = self.stem(x)

        if not return_trajectory:
            for _ in range(total_steps):
                h = self.step(h, x)
            return self.head(h)

        step_logits: list[torch.Tensor] = []
        rel_residuals: list[torch.Tensor] = []
        for _ in range(total_steps):
            h_prev = h
            h = self.step(h, x)
            step_logits.append(self.head(h))
            diff = (h - h_prev).flatten(1).norm(dim=1)
            denom = h.flatten(1).norm(dim=1).clamp_min(1e-6)
            rel_residuals.append(diff / denom)

        return step_logits[-1], {
            "step_logits": torch.stack(step_logits, dim=0),      # (T, B, 2, H, W)
            "rel_residuals": torch.stack(rel_residuals, dim=0),  # (T, B)
        }


class MazeDeepCNN(nn.Module):
    """Fixed-depth unrolled CNN baseline with `depth` distinct blocks (same FLOPs at T=depth)."""

    def __init__(self, channels: int = 64, depth: int = 16, use_recall: bool = True) -> None:
        super().__init__()
        self.channels = channels
        self.depth = depth
        self.default_steps = depth
        self.use_recall = use_recall

        self.stem = nn.Sequential(
            nn.Conv2d(3, channels, kernel_size=3, padding=1),
            make_norm("gn", channels),
            nn.ReLU(),
        )
        self.blocks = nn.ModuleList(
            [MazeRecallBlock(channels=channels, use_recall=use_recall) for _ in range(depth)]
        )
        self.head = nn.Sequential(
            nn.Conv2d(channels, channels // 2, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(channels // 2, 2, kernel_size=1),
        )

    def forward(
        self,
        x: torch.Tensor,
        steps: int | None = None,
        return_trajectory: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, Any]]:
        h = self.stem(x)
        if not return_trajectory:
            for blk in self.blocks:
                h = blk(h, x)
            return self.head(h)

        step_logits: list[torch.Tensor] = []
        rel_residuals: list[torch.Tensor] = []
        for blk in self.blocks:
            h_prev = h
            h = blk(h, x)
            step_logits.append(self.head(h))
            diff = (h - h_prev).flatten(1).norm(dim=1)
            denom = h.flatten(1).norm(dim=1).clamp_min(1e-6)
            rel_residuals.append(diff / denom)

        return step_logits[-1], {
            "step_logits": torch.stack(step_logits, dim=0),
            "rel_residuals": torch.stack(rel_residuals, dim=0),
        }


class MazeLoopedViT(nn.Module):
    """Looped Vision Transformer for 2D mazes with dynamic 2D sinusoidal embeddings.

    Contrasts global self-attention against local translation-equivariant convolutions
    when extrapolating to unseen maze sizes.
    """

    def __init__(
        self,
        dim: int = 64,
        num_heads: int = 4,
        default_steps: int = 16,
        mlp_ratio: float = 3.0,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.default_steps = default_steps
        self.stem = nn.Sequential(
            nn.Conv2d(3, dim, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.block = TransformerLoopBlock(
            dim=dim, num_heads=num_heads, mlp_ratio=mlp_ratio, use_input_injection=True
        )
        self.head = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, 2),
        )

    def _to_logits(self, h: torch.Tensor, height: int, width: int) -> torch.Tensor:
        out = self.head(h)  # (B, H*W, 2)
        return out.transpose(1, 2).reshape(h.shape[0], 2, height, width)

    def forward(
        self,
        x: torch.Tensor,
        steps: int | None = None,
        return_trajectory: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, Any]]:
        total_steps = self.default_steps if steps is None else steps
        b, _, height, width = x.shape
        feat = self.stem(x)  # (B, D, H, W)
        tokens = feat.flatten(2).transpose(1, 2)  # (B, H*W, D)
        pos = build_2d_sincos_pos_embed(height, width, self.dim, x.device, tokens.dtype)
        x0 = tokens + pos
        h = x0

        if not return_trajectory:
            for _ in range(total_steps):
                h = self.block(h, x0=x0)
            return self._to_logits(h, height, width)

        step_logits: list[torch.Tensor] = []
        rel_residuals: list[torch.Tensor] = []
        for _ in range(total_steps):
            h_prev = h
            h = self.block(h, x0=x0)
            step_logits.append(self._to_logits(h, height, width))
            diff = (h - h_prev).flatten(1).norm(dim=1)
            denom = h.flatten(1).norm(dim=1).clamp_min(1e-6)
            rel_residuals.append(diff / denom)

        return step_logits[-1], {
            "step_logits": torch.stack(step_logits, dim=0),
            "rel_residuals": torch.stack(rel_residuals, dim=0),
        }
