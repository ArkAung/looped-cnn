"""Isotropic Vision Transformer comparing standard deep ViT vs. looped weight-shared ViT."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from looped_vision.models.blocks import TransformerLoopBlock


def build_2d_sincos_pos_embed(
    h: int, w: int, dim: int, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    """Create (1, H*W, dim) 2D sinusoidal positional embeddings."""
    half = dim // 2
    quarter = half // 2
    omega = torch.arange(quarter, device=device, dtype=torch.float32) / max(quarter, 1)
    omega = 1.0 / (10000.0 ** omega)

    grid_y = torch.arange(h, device=device, dtype=torch.float32)
    grid_x = torch.arange(w, device=device, dtype=torch.float32)
    yy, xx = torch.meshgrid(grid_y, grid_x, indexing="ij")

    out_y = yy.reshape(-1, 1) * omega.reshape(1, -1)
    out_x = xx.reshape(-1, 1) * omega.reshape(1, -1)
    emb = torch.cat([torch.sin(out_y), torch.cos(out_y), torch.sin(out_x), torch.cos(out_x)], dim=1)
    if emb.shape[1] < dim:
        emb = F.pad(emb, (0, dim - emb.shape[1]))
    return emb.unsqueeze(0).to(dtype=dtype)


class IsotropicViT(nn.Module):
    """Patch-based ViT (128x128, patch 8 -> 16x16 = 256 tokens) in deep or looped mode."""

    def __init__(
        self,
        num_classes: int = 10,
        dim: int = 192,
        num_heads: int = 6,
        patch_size: int = 8,
        mode: str = "looped",
        steps: int = 8,
        mlp_ratio: float = 3.0,
        use_input_injection: bool = True,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if mode not in ("deep", "looped"):
            raise ValueError(f"Unsupported mode: {mode!r}")

        self.mode = mode
        self.dim = dim
        self.patch_size = patch_size
        self.default_steps = steps
        self.num_unique_blocks = steps if mode == "deep" else 1
        self.use_input_injection = use_input_injection and (mode == "looped")

        self.patch_embed = nn.Conv2d(3, dim, kernel_size=patch_size, stride=patch_size)
        self.blocks = nn.ModuleList(
            [
                TransformerLoopBlock(
                    dim=dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    use_input_injection=self.use_input_injection,
                    dropout=dropout,
                )
                for _ in range(self.num_unique_blocks)
            ]
        )
        self.head_norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)

    def spatial_logits(self, h: torch.Tensor) -> torch.Tensor:
        """Apply head_norm and linear classifier to every token before mean pooling."""
        tok_logits = self.head(self.head_norm(h))  # (B, N, K)
        b, n, k = tok_logits.shape
        side = int(round(n ** 0.5))
        return tok_logits.transpose(1, 2).reshape(b, k, side, side)

    def _classify(self, h: torch.Tensor) -> torch.Tensor:
        return self.head(self.head_norm(h).mean(dim=1))

    def forward(
        self,
        x: torch.Tensor,
        steps: int | None = None,
        return_trajectory: bool = False,
        return_attn: bool = False,
        return_internals: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, Any]]:
        total_steps = self.default_steps if steps is None else steps
        if self.mode != "looped":
            total_steps = self.default_steps

        patches = self.patch_embed(x)  # (B, C, H', W')
        b, c, hp, wp = patches.shape
        tokens = patches.flatten(2).transpose(1, 2)  # (B, N, C)
        pos = build_2d_sincos_pos_embed(hp, wp, c, x.device, tokens.dtype)
        x0 = tokens + pos
        h = x0

        if not return_trajectory:
            for t in range(total_steps):
                blk = self.blocks[t % self.num_unique_blocks]
                h = blk(h, x0=x0)
            return self._classify(h)

        step_logits: list[torch.Tensor] = []
        energy_maps: list[torch.Tensor] = []
        delta_maps: list[torch.Tensor] = []
        rel_residuals: list[torch.Tensor] = []
        feat_vecs: list[torch.Tensor] = []
        attn_weights: list[torch.Tensor] = []
        substep_norms: list[dict[str, float]] = []
        raw_states: list[torch.Tensor] = []

        for t in range(total_steps):
            h_prev = h
            blk = self.blocks[t % self.num_unique_blocks]
            if return_attn or return_internals:
                h, attn_w, s_norms = blk(
                    h, x0=x0, return_attn=return_attn, return_substeps=return_internals
                )
                if return_attn and attn_w is not None:
                    attn_weights.append(attn_w.detach().cpu())
                if return_internals and s_norms is not None:
                    substep_norms.append(s_norms)
                    raw_states.append(h.detach().transpose(1, 2).reshape(b, c, hp, wp).cpu())
            else:
                h = blk(h, x0=x0)

            step_logits.append(self._classify(h))
            energy_maps.append(h.norm(dim=-1).view(b, hp, wp))
            delta_maps.append((h - h_prev).norm(dim=-1).view(b, hp, wp))
            diff = (h - h_prev).flatten(1).norm(dim=1)
            denom = h.flatten(1).norm(dim=1).clamp_min(1e-6)
            rel_residuals.append(diff / denom)
            feat_vecs.append(h.mean(dim=1))

        final_vec = feat_vecs[-1]
        cos_to_final = torch.stack(
            [F.cosine_similarity(v, final_vec, dim=1) for v in feat_vecs], dim=0
        )

        traj: dict[str, Any] = {
            "step_logits": torch.stack(step_logits, dim=0),
            "energy_maps": torch.stack(energy_maps, dim=0),
            "delta_maps": torch.stack(delta_maps, dim=0),
            "rel_residuals": torch.stack(rel_residuals, dim=0),
            "feat_vecs": torch.stack(feat_vecs, dim=0),
            "cos_to_final": cos_to_final,
        }
        if return_attn and attn_weights:
            traj["attn_weights"] = torch.stack(attn_weights, dim=0)  # (T, B, H, N, N)
        if return_internals:
            traj["substep_norms"] = substep_norms
            traj["raw_states"] = torch.stack(raw_states, dim=0)      # (T, B, C, H', W')
        return step_logits[-1], traj
