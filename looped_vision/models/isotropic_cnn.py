"""Isotropic ConvNeXt-style CNN supporting shallow, deep unrolled, and looped modes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from looped_vision.models.blocks import ConvNeXtLoopBlock, LayerNorm2d, make_norm


class IsotropicCNN(nn.Module):
    """Fixed-resolution residual CNN backbone mapping 128x128 -> 16x16 feature grid.

    Modes:
      - 'shallow': 1 unique block, 1 step (parameter-matched baseline)
      - 'deep': `steps` distinct blocks (FLOPs-matched baseline)
      - 'looped': `num_unique_blocks` shared blocks repeated to reach `steps` total steps
    """

    def __init__(
        self,
        num_classes: int = 10,
        dim: int = 192,
        mode: str = "looped",
        steps: int = 8,
        num_unique_blocks: int = 1,
        kernel_size: int = 5,
        mlp_ratio: float = 3.0,
        norm_type: str = "ln",
        use_input_injection: bool = True,
        pre_norm_inject: bool = False,
        use_step_embed: bool = False,
        max_step_embeds: int = 16,
    ) -> None:
        super().__init__()
        if mode not in ("shallow", "deep", "looped"):
            raise ValueError(f"Unsupported mode: {mode!r}")

        self.mode = mode
        self.default_steps = 1 if mode == "shallow" else steps
        self.num_unique_blocks = (
            1 if mode == "shallow" else (steps if mode == "deep" else num_unique_blocks)
        )
        self.norm_type = norm_type
        self.use_input_injection = use_input_injection and (mode != "shallow")
        self.pre_norm_inject = pre_norm_inject and self.use_input_injection
        self.use_step_embed = use_step_embed and (mode == "looped")
        self.dim = dim

        # Stem: 128x128 -> 64x64 -> 32x32 -> 16x16
        self.stem = nn.Sequential(
            nn.Conv2d(3, dim // 2, kernel_size=3, stride=2, padding=1),
            make_norm("ln" if norm_type != "bn" else "bn", dim // 2),
            nn.GELU(),
            nn.Conv2d(dim // 2, dim, kernel_size=3, stride=2, padding=1),
            make_norm("ln" if norm_type != "bn" else "bn", dim),
            nn.GELU(),
            nn.Conv2d(dim, dim, kernel_size=3, stride=2, padding=1),
            make_norm("ln" if norm_type != "bn" else "bn", dim),
            nn.GELU(),
        )

        self.blocks = nn.ModuleList(
            [
                ConvNeXtLoopBlock(
                    dim=dim,
                    kernel_size=kernel_size,
                    mlp_ratio=mlp_ratio,
                    norm_type=norm_type,
                    use_input_injection=self.use_input_injection,
                    pre_norm_inject=self.pre_norm_inject,
                )
                for _ in range(self.num_unique_blocks)
            ]
        )

        if self.use_step_embed:
            self.step_embeddings = nn.Embedding(max_step_embeds, dim)
            nn.init.normal_(self.step_embeddings.weight, std=0.02)
        else:
            self.step_embeddings = None

        self.head_norm = LayerNorm2d(dim)
        self.head = nn.Linear(dim, num_classes)

    def spatial_logits(self, h: torch.Tensor) -> torch.Tensor:
        """Apply head_norm and linear classifier to every (y, x) cell before pooling."""
        normed = self.head_norm(h).permute(0, 2, 3, 1)  # (B, H, W, C)
        return self.head(normed).permute(0, 3, 1, 2)    # (B, K, H, W)

    def _classify(self, h: torch.Tensor) -> torch.Tensor:
        pooled = self.head_norm(h).mean(dim=(2, 3))
        return self.head(pooled)

    def forward(
        self,
        x: torch.Tensor,
        steps: int | None = None,
        return_trajectory: bool = False,
        return_internals: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, Any]]:
        total_steps = self.default_steps if steps is None else steps
        if self.mode != "looped" and total_steps != self.default_steps:
            total_steps = self.default_steps

        x0 = self.stem(x)
        h = x0

        if not return_trajectory:
            for t in range(total_steps):
                blk = self.blocks[t % self.num_unique_blocks]
                s_emb = None
                if self.step_embeddings is not None:
                    idx = min(t, self.step_embeddings.num_embeddings - 1)
                    s_emb = self.step_embeddings.weight[idx]
                h = blk(h, x0=x0, step_emb=s_emb)
            return self._classify(h)

        step_logits: list[torch.Tensor] = []
        energy_maps: list[torch.Tensor] = []
        delta_maps: list[torch.Tensor] = []
        rel_residuals: list[torch.Tensor] = []
        feat_vecs: list[torch.Tensor] = []
        act_means: list[torch.Tensor] = []
        act_stds: list[torch.Tensor] = []
        substep_norms: list[dict[str, float]] = []
        raw_states: list[torch.Tensor] = []

        for t in range(total_steps):
            h_prev = h
            blk = self.blocks[t % self.num_unique_blocks]
            s_emb = None
            if self.step_embeddings is not None:
                idx = min(t, self.step_embeddings.num_embeddings - 1)
                s_emb = self.step_embeddings.weight[idx]
            if return_internals:
                h, s_norms = blk(h, x0=x0, step_emb=s_emb, return_substeps=True)
                substep_norms.append(s_norms)
                raw_states.append(h.detach().cpu())
            else:
                h = blk(h, x0=x0, step_emb=s_emb)

            logits_t = self._classify(h)
            step_logits.append(logits_t)

            # L2 spatial activation energy & edit delta maps: (B, H', W')
            energy_maps.append(h.norm(dim=1))
            delta_maps.append((h - h_prev).norm(dim=1))

            # Relative residual ||h_t - h_{t-1}||_2 / (||h_t||_2 + eps)
            diff_norm = (h - h_prev).flatten(1).norm(dim=1)
            h_norm = h.flatten(1).norm(dim=1).clamp_min(1e-6)
            rel_residuals.append(diff_norm / h_norm)

            # Pooled representation vector for cosine similarity & CKA
            feat_vecs.append(h.mean(dim=(2, 3)))

            # Activation statistics across batch & spatial dims (highlights BatchNorm drift)
            act_means.append(h.mean())
            act_stds.append(h.std(unbiased=False))

        final_vec = feat_vecs[-1]
        cos_to_final = torch.stack(
            [F.cosine_similarity(v, final_vec, dim=1) for v in feat_vecs], dim=0
        )

        traj: dict[str, Any] = {
            "step_logits": torch.stack(step_logits, dim=0),        # (T, B, K)
            "energy_maps": torch.stack(energy_maps, dim=0),        # (T, B, H', W')
            "delta_maps": torch.stack(delta_maps, dim=0),          # (T, B, H', W')
            "rel_residuals": torch.stack(rel_residuals, dim=0),    # (T, B)
            "feat_vecs": torch.stack(feat_vecs, dim=0),            # (T, B, C)
            "cos_to_final": cos_to_final,                          # (T, B)
            "act_means": torch.stack(act_means, dim=0),            # (T,)
            "act_stds": torch.stack(act_stds, dim=0),              # (T,)
        }
        if return_internals:
            traj["substep_norms"] = substep_norms
            traj["raw_states"] = torch.stack(raw_states, dim=0)    # (T, B, C, H', W')
        return step_logits[-1], traj
