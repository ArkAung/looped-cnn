"""Reusable building blocks for isotropic, pyramidal, and transformer looped vision models."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class LayerNorm2d(nn.Module):
    """Channels-first LayerNorm for (B, C, H, W) tensors."""

    def __init__(self, num_channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=1, keepdim=True)
        var = (x - mean).pow(2).mean(dim=1, keepdim=True)
        x = (x - mean) / torch.sqrt(var + self.eps)
        return x * self.weight.view(1, -1, 1, 1) + self.bias.view(1, -1, 1, 1)


def make_norm(norm_type: str, num_channels: int) -> nn.Module:
    """Factory supporting LayerNorm2d ('ln'), GroupNorm ('gn'), and BatchNorm2d ('bn')."""
    if norm_type == "ln":
        return LayerNorm2d(num_channels)
    if norm_type == "gn":
        groups = 8 if num_channels % 8 == 0 else (4 if num_channels % 4 == 0 else 1)
        return nn.GroupNorm(groups, num_channels)
    if norm_type == "bn":
        return nn.BatchNorm2d(num_channels)
    raise ValueError(f"Unknown norm_type: {norm_type!r}. Expected 'ln', 'gn', or 'bn'.")


class ConvNeXtLoopBlock(nn.Module):
    """ConvNeXt-style residual block with optional input injection (x0 recall) and step embedding."""

    def __init__(
        self,
        dim: int,
        kernel_size: int = 5,
        mlp_ratio: float = 3.0,
        norm_type: str = "ln",
        use_input_injection: bool = True,
        pre_norm_inject: bool = False,
        layer_scale_init: float = 1e-2,
    ) -> None:
        super().__init__()
        self.use_input_injection = use_input_injection
        self.pre_norm_inject = pre_norm_inject
        self.norm_type = norm_type

        if use_input_injection:
            # Lightweight gated projection to inject initial stem features x0 back into h
            self.inject = nn.Conv2d(dim * 2, dim, kernel_size=1)
            if pre_norm_inject:
                self.inj_norm_h = LayerNorm2d(dim)
                self.inj_norm_x0 = LayerNorm2d(dim)
            else:
                self.inj_norm_h = None
                self.inj_norm_x0 = None
        else:
            self.inject = None
            self.inj_norm_h = None
            self.inj_norm_x0 = None

        padding = kernel_size // 2
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=kernel_size, padding=padding, groups=dim)
        self.norm = make_norm(norm_type, dim)
        hidden_dim = int(dim * mlp_ratio)
        self.pwconv1 = nn.Conv2d(dim, hidden_dim, kernel_size=1)
        self.act = nn.GELU()
        self.pwconv2 = nn.Conv2d(hidden_dim, dim, kernel_size=1)
        self.gamma = nn.Parameter(layer_scale_init * torch.ones(1, dim, 1, 1))

    def forward(
        self,
        h: torch.Tensor,
        x0: torch.Tensor | None = None,
        step_emb: torch.Tensor | None = None,
        return_substeps: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, float]]:
        residual = h
        x = h
        n_in = float(h.flatten(1).norm(dim=1).mean().item()) if return_substeps else 0.0
        if self.use_input_injection and x0 is not None and self.inject is not None:
            h_cat = self.inj_norm_h(h) if self.inj_norm_h is not None else h
            x0_cat = self.inj_norm_x0(x0) if self.inj_norm_x0 is not None else x0
            x = self.inject(torch.cat([h_cat, x0_cat], dim=1))
        n_inj = float(x.flatten(1).norm(dim=1).mean().item()) if return_substeps else 0.0
        if step_emb is not None:
            x = x + step_emb.view(1, -1, 1, 1)

        x = self.dwconv(x)
        n_dw = float(x.flatten(1).norm(dim=1).mean().item()) if return_substeps else 0.0
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.pwconv2(x)
        n_mlp = float(x.flatten(1).norm(dim=1).mean().item()) if return_substeps else 0.0
        delta = self.gamma * x
        out = residual + delta
        if not return_substeps:
            return out
        n_delta = float(delta.flatten(1).norm(dim=1).mean().item())
        return out, {
            "hIn": round(n_in, 3),
            "afterInject": round(n_inj, 3),
            "afterSpatial": round(n_dw, 3),
            "afterMlp": round(n_mlp, 3),
            "scaledDelta": round(n_delta, 3),
        }


class ResNetStageBlock(nn.Module):
    """3x3 residual block for pyramidal per-stage looped ResNets."""

    def __init__(
        self,
        dim: int,
        norm_type: str = "gn",
        use_input_injection: bool = True,
    ) -> None:
        super().__init__()
        self.use_input_injection = use_input_injection
        self.inject = nn.Conv2d(dim * 2, dim, kernel_size=1) if use_input_injection else None
        self.conv1 = nn.Conv2d(dim, dim, kernel_size=3, padding=1, bias=False)
        self.norm1 = make_norm(norm_type, dim)
        self.conv2 = nn.Conv2d(dim, dim, kernel_size=3, padding=1, bias=False)
        self.norm2 = make_norm(norm_type, dim)

    def forward(self, h: torch.Tensor, x0: torch.Tensor | None = None) -> torch.Tensor:
        residual = h
        x = h
        if self.use_input_injection and x0 is not None and self.inject is not None:
            x = self.inject(torch.cat([h, x0], dim=1))
        x = F.gelu(self.norm1(self.conv1(x)))
        x = self.norm2(self.conv2(x))
        return F.gelu(residual + x)


class TransformerLoopBlock(nn.Module):
    """Pre-LN Transformer block with optional x0 input injection and step embedding."""

    def __init__(
        self,
        dim: int,
        num_heads: int = 6,
        mlp_ratio: float = 3.0,
        use_input_injection: bool = True,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.use_input_injection = use_input_injection
        self.inject = nn.Linear(dim * 2, dim) if use_input_injection else None
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
            nn.Dropout(dropout),
        )
        self.gamma1 = nn.Parameter(1e-1 * torch.ones(dim))
        self.gamma2 = nn.Parameter(1e-1 * torch.ones(dim))

    def forward(
        self,
        h: torch.Tensor,
        x0: torch.Tensor | None = None,
        step_emb: torch.Tensor | None = None,
        return_attn: bool = False,
        return_substeps: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor | None, dict[str, float] | None]:
        x = h
        n_in = float(h.flatten(1).norm(dim=1).mean().item()) if return_substeps else 0.0
        if self.use_input_injection and x0 is not None and self.inject is not None:
            x = self.inject(torch.cat([h, x0], dim=-1))
        n_inj = float(x.flatten(1).norm(dim=1).mean().item()) if return_substeps else 0.0
        if step_emb is not None:
            x = x + step_emb.view(1, 1, -1)

        qkv = self.norm1(x)
        attn_out, attn_w = self.attn(
            qkv,
            qkv,
            qkv,
            need_weights=return_attn,
            average_attn_weights=False if return_attn else True,
        )
        n_attn = float(attn_out.flatten(1).norm(dim=1).mean().item()) if return_substeps else 0.0
        h = h + self.gamma1 * attn_out
        mlp_out = self.mlp(self.norm2(h))
        n_mlp = float(mlp_out.flatten(1).norm(dim=1).mean().item()) if return_substeps else 0.0
        delta2 = self.gamma2 * mlp_out
        h = h + delta2
        if not return_attn and not return_substeps:
            return h
        substeps = None
        if return_substeps:
            substeps = {
                "hIn": round(n_in, 3),
                "afterInject": round(n_inj, 3),
                "afterSpatial": round(n_attn, 3),
                "afterMlp": round(n_mlp, 3),
                "scaledDelta": round(float((self.gamma1 * attn_out + delta2).flatten(1).norm(dim=1).mean().item()), 3),
            }
        return h, attn_w, substeps
