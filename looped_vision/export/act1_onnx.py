"""Split ONNX export for Act 1 looped CNN and looped ViT (live in-browser interventions)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from looped_vision.export.onnx_export import _export_single
from looped_vision.models.isotropic_cnn import IsotropicCNN
from looped_vision.models.vit import IsotropicViT, build_2d_sincos_pos_embed


class _CNNStepWrapper(nn.Module):
    def __init__(self, model: IsotropicCNN) -> None:
        super().__init__()
        self.block = model.blocks[0]

    def forward(
        self,
        h: torch.Tensor,
        x0: torch.Tensor,
        recall_scale: torch.Tensor,
        gamma_scale: torch.Tensor,
    ) -> torch.Tensor:
        blk = self.block
        residual = h
        if blk.use_input_injection and blk.inject is not None:
            h_cat = blk.inj_norm_h(h) if blk.inj_norm_h is not None else h
            x0_in = x0 * recall_scale.view(1, 1, 1, 1)
            x0_cat = blk.inj_norm_x0(x0_in) if blk.inj_norm_x0 is not None else x0_in
            x = blk.inject(torch.cat([h_cat, x0_cat], dim=1))
        else:
            x = h
        x = blk.dwconv(x)
        x = blk.norm(x)
        x = blk.pwconv1(x)
        x = blk.act(x)
        x = blk.pwconv2(x)
        return residual + (gamma_scale.view(1, 1, 1, 1) * blk.gamma) * x


class _CNNHeadWrapper(nn.Module):
    def __init__(self, model: IsotropicCNN) -> None:
        super().__init__()
        self.head_norm = model.head_norm
        self.head = model.head

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        normed = self.head_norm(h).permute(0, 2, 3, 1)
        spatial_logits = self.head(normed).permute(0, 3, 1, 2)
        logits = spatial_logits.mean(dim=(2, 3))
        return logits, spatial_logits


class _ViTStemWrapper(nn.Module):
    def __init__(self, model: IsotropicViT, image_size: int = 128) -> None:
        super().__init__()
        self.patch_embed = model.patch_embed
        side = image_size // model.patch_size
        pos = build_2d_sincos_pos_embed(side, side, model.dim, torch.device("cpu"), torch.float32)
        self.register_buffer("pos_embed", pos)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        patches = self.patch_embed(x)
        tokens = patches.flatten(2).transpose(1, 2)
        return tokens + self.pos_embed


class _ViTStepWrapper(nn.Module):
    """Explicit QKV multi-head self-attention for clean opset-17 ONNX export."""

    def __init__(self, model: IsotropicViT) -> None:
        super().__init__()
        blk = model.blocks[0]
        self.dim = model.dim
        self.num_heads = blk.attn.num_heads
        self.head_dim = self.dim // self.num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.use_input_injection = blk.use_input_injection
        self.inject = blk.inject
        self.norm1 = blk.norm1
        self.in_proj_weight = nn.Parameter(blk.attn.in_proj_weight.detach().clone())
        self.in_proj_bias = nn.Parameter(blk.attn.in_proj_bias.detach().clone())
        self.out_proj = blk.attn.out_proj
        self.norm2 = blk.norm2
        self.mlp = blk.mlp
        self.gamma1 = blk.gamma1
        self.gamma2 = blk.gamma2

    def forward(
        self,
        h: torch.Tensor,
        x0: torch.Tensor,
        recall_scale: torch.Tensor,
        gamma_scale: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.use_input_injection and self.inject is not None:
            x = self.inject(torch.cat([h, x0 * recall_scale.view(1, 1, 1)], dim=-1))
        else:
            x = h

        qkv_in = self.norm1(x)
        b, n, c = qkv_in.shape
        qkv = F.linear(qkv_in, self.in_proj_weight, self.in_proj_bias)
        qkv = qkv.reshape(b, n, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)
        attn_out = torch.matmul(attn, v).transpose(1, 2).reshape(b, n, c)
        attn_out = self.out_proj(attn_out)

        gs = gamma_scale.view(1, 1, 1)
        h_mid = h + (gs * self.gamma1) * attn_out
        mlp_out = self.mlp(self.norm2(h_mid))
        h_next = h_mid + (gs * self.gamma2) * mlp_out
        attn_mean = attn.mean(dim=1)
        return h_next, attn_mean


class _ViTHeadWrapper(nn.Module):
    def __init__(self, model: IsotropicViT, side: int = 16) -> None:
        super().__init__()
        self.head_norm = model.head_norm
        self.head = model.head
        self.side = side

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        tok_logits = self.head(self.head_norm(h))  # (B, N, K)
        logits = tok_logits.mean(dim=1)
        spatial_logits = tok_logits.transpose(1, 2).reshape(tok_logits.shape[0], tok_logits.shape[2], self.side, self.side)
        return logits, spatial_logits


def export_act1_models_to_onnx(
    cnn_model: IsotropicCNN,
    vit_model: IsotropicViT,
    output_dir: str | Path,
    image_size: int = 128,
    opset_version: int = 17,
) -> dict[str, str]:
    """Export split (stem, step, head) ONNX modules for both looped CNN and looped ViT."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    cnn_cpu = cnn_model.eval().cpu()
    vit_cpu = vit_model.eval().cpu()

    side = image_size // vit_cpu.patch_size
    n_tok = side * side

    dummy_x = torch.zeros(1, 3, image_size, image_size, dtype=torch.float32)
    dummy_h_cnn = torch.zeros(1, cnn_cpu.dim, side, side, dtype=torch.float32)
    dummy_h_vit = torch.zeros(1, n_tok, vit_cpu.dim, dtype=torch.float32)
    dummy_s = torch.ones(1, dtype=torch.float32)

    paths = {
        "cnn_stem": out / "cnn_stem.onnx",
        "cnn_step": out / "cnn_step.onnx",
        "cnn_head": out / "cnn_head.onnx",
        "vit_stem": out / "vit_stem.onnx",
        "vit_step": out / "vit_step.onnx",
        "vit_head": out / "vit_head.onnx",
    }

    _export_single(
        cnn_cpu.stem,
        (dummy_x,),
        paths["cnn_stem"],
        input_names=["x"],
        output_names=["x0"],
        dynamic_axes={"x": {0: "batch"}, "x0": {0: "batch"}},
        opset_version=opset_version,
    )
    _export_single(
        _CNNStepWrapper(cnn_cpu),
        (dummy_h_cnn, dummy_h_cnn, dummy_s, dummy_s),
        paths["cnn_step"],
        input_names=["h", "x0", "recall_scale", "gamma_scale"],
        output_names=["h_next"],
        dynamic_axes={"h": {0: "batch"}, "x0": {0: "batch"}, "h_next": {0: "batch"}},
        opset_version=opset_version,
    )
    _export_single(
        _CNNHeadWrapper(cnn_cpu),
        (dummy_h_cnn,),
        paths["cnn_head"],
        input_names=["h"],
        output_names=["logits", "spatial_logits"],
        dynamic_axes={"h": {0: "batch"}, "logits": {0: "batch"}, "spatial_logits": {0: "batch"}},
        opset_version=opset_version,
    )

    _export_single(
        _ViTStemWrapper(vit_cpu, image_size=image_size),
        (dummy_x,),
        paths["vit_stem"],
        input_names=["x"],
        output_names=["x0"],
        dynamic_axes={"x": {0: "batch"}, "x0": {0: "batch"}},
        opset_version=opset_version,
    )
    _export_single(
        _ViTStepWrapper(vit_cpu),
        (dummy_h_vit, dummy_h_vit, dummy_s, dummy_s),
        paths["vit_step"],
        input_names=["h", "x0", "recall_scale", "gamma_scale"],
        output_names=["h_next", "attn_mean"],
        dynamic_axes={
            "h": {0: "batch"},
            "x0": {0: "batch"},
            "h_next": {0: "batch"},
            "attn_mean": {0: "batch"},
        },
        opset_version=opset_version,
    )
    _export_single(
        _ViTHeadWrapper(vit_cpu, side=side),
        (dummy_h_vit,),
        paths["vit_head"],
        input_names=["h"],
        output_names=["logits", "spatial_logits"],
        dynamic_axes={"h": {0: "batch"}, "logits": {0: "batch"}, "spatial_logits": {0: "batch"}},
        opset_version=opset_version,
    )

    return {k: str(v) for k, v in paths.items()}


def verify_act1_onnx(
    cnn_model: IsotropicCNN,
    vit_model: IsotropicViT,
    onnx_dir: str | Path,
    image_size: int = 128,
    steps: int = 8,
    atol: float = 1e-4,
) -> dict[str, Any]:
    """Verify ONNX Runtime parity against PyTorch for both split Act 1 looped models."""
    import onnxruntime as ort

    out = Path(onnx_dir)
    rng = np.random.default_rng(7)
    x_np = rng.standard_normal((1, 3, image_size, image_size)).astype(np.float32)
    x_t = torch.from_numpy(x_np)
    one = np.array([1.0], dtype=np.float32)

    cnn_cpu = cnn_model.eval().cpu()
    vit_cpu = vit_model.eval().cpu()
    with torch.no_grad():
        pt_cnn = cnn_cpu(x_t, steps=steps).numpy()
        pt_vit = vit_cpu(x_t, steps=steps).numpy()

    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC

    # CNN rollout
    s_cnn_stem = ort.InferenceSession(str(out / "cnn_stem.onnx"), sess_options=opts, providers=["CPUExecutionProvider"])
    s_cnn_step = ort.InferenceSession(str(out / "cnn_step.onnx"), sess_options=opts, providers=["CPUExecutionProvider"])
    s_cnn_head = ort.InferenceSession(str(out / "cnn_head.onnx"), sess_options=opts, providers=["CPUExecutionProvider"])
    x0_c = s_cnn_stem.run(None, {"x": x_np})[0]
    h_c = x0_c
    for _ in range(steps):
        h_c = s_cnn_step.run(None, {"h": h_c, "x0": x0_c, "recall_scale": one, "gamma_scale": one})[0]
    ort_cnn, _ = s_cnn_head.run(None, {"h": h_c})
    cnn_diff = float(np.max(np.abs(pt_cnn - ort_cnn)))

    # ViT rollout
    s_vit_stem = ort.InferenceSession(str(out / "vit_stem.onnx"), sess_options=opts, providers=["CPUExecutionProvider"])
    s_vit_step = ort.InferenceSession(str(out / "vit_step.onnx"), sess_options=opts, providers=["CPUExecutionProvider"])
    s_vit_head = ort.InferenceSession(str(out / "vit_head.onnx"), sess_options=opts, providers=["CPUExecutionProvider"])
    x0_v = s_vit_stem.run(None, {"x": x_np})[0]
    h_v = x0_v
    for _ in range(steps):
        h_v, _ = s_vit_step.run(None, {"h": h_v, "x0": x0_v, "recall_scale": one, "gamma_scale": one})
    ort_vit, _ = s_vit_head.run(None, {"h": h_v})
    vit_diff = float(np.max(np.abs(pt_vit - ort_vit)))

    if cnn_diff > atol or vit_diff > atol:
        raise AssertionError(f"Act 1 ONNX parity failed: cnn_diff={cnn_diff:.2e}, vit_diff={vit_diff:.2e} (atol={atol})")

    sizes_kb = {
        k: round((out / f"{k}.onnx").stat().st_size / 1024.0, 1)
        for k in ("cnn_stem", "cnn_step", "cnn_head", "vit_stem", "vit_step", "vit_head")
    }
    return {
        "maxDiffCnn": cnn_diff,
        "maxDiffVit": vit_diff,
        "sizesKB": sizes_kb,
    }
