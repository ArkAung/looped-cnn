"""Pyramidal ResNet comparing standard stages vs. per-stage weight-shared looped stages."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from looped_vision.models.blocks import LayerNorm2d, ResNetStageBlock, make_norm


class PyramidalResNet(nn.Module):
    """3-stage pyramidal ResNet (32x32 -> 16x16 -> 8x8 for 128x128 inputs).

    When shared=True, each stage uses a SINGLE residual block looped `blocks_per_stage` times
    with GroupNorm and per-stage input injection (x0 recall).
    """

    def __init__(
        self,
        num_classes: int = 10,
        channels: tuple[int, ...] = (64, 128, 256),
        blocks_per_stage: int = 4,
        shared: bool = True,
        norm_type: str = "gn",
        use_input_injection: bool = True,
    ) -> None:
        super().__init__()
        self.channels = channels
        self.blocks_per_stage = blocks_per_stage
        self.shared = shared
        self.default_steps = blocks_per_stage * len(channels)
        self.mode = "looped" if shared else "deep"

        # Stem: 128x128 -> 32x32
        self.stem = nn.Sequential(
            nn.Conv2d(3, channels[0], kernel_size=5, stride=2, padding=2, bias=False),
            make_norm(norm_type, channels[0]),
            nn.GELU(),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        )

        self.downsamples = nn.ModuleList()
        self.stage_blocks = nn.ModuleList()
        for i, c in enumerate(channels):
            if i == 0:
                self.downsamples.append(nn.Identity())
            else:
                self.downsamples.append(
                    nn.Sequential(
                        nn.Conv2d(channels[i - 1], c, kernel_size=3, stride=2, padding=1, bias=False),
                        make_norm(norm_type, c),
                        nn.GELU(),
                    )
                )
            num_unique = 1 if shared else blocks_per_stage
            self.stage_blocks.append(
                nn.ModuleList(
                    [
                        ResNetStageBlock(
                            dim=c,
                            norm_type=norm_type,
                            use_input_injection=use_input_injection and shared,
                        )
                        for _ in range(num_unique)
                    ]
                )
            )

        self.head_norm = LayerNorm2d(channels[-1])
        self.head = nn.Linear(channels[-1], num_classes)

    def forward(
        self,
        x: torch.Tensor,
        steps: int | None = None,
        steps_per_stage: int | None = None,
        return_trajectory: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, Any]]:
        n_steps = self.blocks_per_stage if steps_per_stage is None else steps_per_stage
        if not self.shared:
            n_steps = self.blocks_per_stage

        h = self.stem(x)
        rel_residuals: list[torch.Tensor] = []
        stage_indices: list[int] = []

        for s_idx, (down, blocks) in enumerate(zip(self.downsamples, self.stage_blocks)):
            h = down(h)
            x0 = h
            for t in range(n_steps):
                h_prev = h
                blk = blocks[0] if self.shared else blocks[t]
                h = blk(h, x0=x0)
                if return_trajectory:
                    diff = (h - h_prev).flatten(1).norm(dim=1)
                    denom = h.flatten(1).norm(dim=1).clamp_min(1e-6)
                    rel_residuals.append(diff / denom)
                    stage_indices.append(s_idx)

        pooled = self.head_norm(h).mean(dim=(2, 3))
        logits = self.head(pooled)
        if not return_trajectory:
            return logits

        # Note: Pyramidal stages change channel dims, so step_logits uses final logits repeated for API compatibility
        return logits, {
            "step_logits": logits.unsqueeze(0),
            "rel_residuals": torch.stack(rel_residuals, dim=0),
            "stage_indices": stage_indices,
        }
