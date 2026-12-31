#!/usr/bin/env python3
"""Train looped CNN & ViT and export v2 deep internals + split ONNX for live browser surgery.

Exports act1_internals.json:
  - filters: stem RGB filters, 5x5 loop depthwise kernels, injection balance, ViT patch filters
  - loopingMore: full validation sweep t=1..24 with:
      * accuracy, meanConfidence, meanEntropy, flipRate
      * HONEST dynamics: stateNorm, absDelta, relResidual, effectiveX0Share
      * flexible caliper transitionsGrid across caliperSteps=[1, 2, 4, 6, 8, 12, 16, 20, 24]
  - microscopeSamples: 8 curated images (prioritizing real Wrong@t1 -> Right@t8 flips) with:
      * energyMaps, deltaMaps (t=1..16)
      * spatialLogitTrue (16x16 per-patch true-class probability, t=1..16)
      * erfMaps (real gradient Effective Receptive Field at [1, 2, 4, 6, 8], 32x32)
      * 8 globally-normalized feature channels across [1, 2, 4, 6, 8, 12, 16]
      * substepNorms (hIn, afterInject, afterSpatial, afterMlp, scaledDelta)
      * ViT probability-mass-preserving 8x8 attnGrid8x8 + multi-hop rolloutGrid8x8 + 6-head maps
  - headStats (ViT): per-head mean attention distance & entropy across t=1..16
  - Split ONNX exports (cnn_stem/step/head.onnx, vit_stem/step/head.onnx) verified < 1e-4 parity
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from looped_vision.config import IMAGENETTE_CLASSES, Act1Config
from looped_vision.data.imagenette import (
    IMAGENETTE_MEAN,
    IMAGENETTE_STD,
    build_imagenette_loaders,
    prepare_imagenette_batch,
)
from looped_vision.export.act1_onnx import export_act1_models_to_onnx, verify_act1_onnx
from looped_vision.export.telemetry import update_meta, write_json
from looped_vision.models.registry import build_act1_model, count_params
from looped_vision.training.losses import act1_progressive_loss
from looped_vision.training.metrics import evaluate_act1_epoch


CHANNEL_STEPS = [1, 2, 4, 6, 8, 12, 16]
ATTN_STEPS = [1, 2, 4, 8, 12, 16]
HEAD_STEPS = [1, 4, 8, 16]
ERF_STEPS = [1, 2, 4, 6, 8]
CALIPER_STEPS = [1, 2, 4, 6, 8, 12, 16, 20, 24]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(arg: str) -> torch.device:
    if arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(arg)


def get_amp_dtype(device: torch.device, enabled: bool) -> torch.dtype | None:
    if not enabled or device.type != "cuda":
        return None
    major, _ = torch.cuda.get_device_capability(device)
    return torch.bfloat16 if major >= 8 else torch.float16


def train_looped_model(
    model_id: str,
    train_loader: torch.utils.data.DataLoader,
    val_loader: torch.utils.data.DataLoader,
    cfg: Act1Config,
    device: torch.device,
    epochs: int,
) -> tuple[nn.Module, float]:
    seed_everything(cfg.seed)
    model = build_act1_model(
        model_id,
        num_classes=cfg.num_classes,
        dim=cfg.dim,
        num_heads=cfg.num_heads,
        steps=cfg.default_steps,
    ).to(device)
    amp_dtype = get_amp_dtype(device, cfg.amp)
    print(f"\n=== [{model_id}] params={count_params(model):,} | epochs={epochs} | amp={amp_dtype} ===")

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1), eta_min=cfg.lr * 0.02)
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))

    best_acc = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        for x, y in train_loader:
            x = prepare_imagenette_batch(x.to(device, non_blocking=True), training=True, image_size=cfg.image_size)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(amp_dtype is not None)):
                _, traj = model(x, return_trajectory=True)
                loss = act1_progressive_loss(traj["step_logits"], y, label_smoothing=cfg.label_smoothing)
            if torch.isfinite(loss):
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                scaler.step(optimizer)
                scaler.update()

        scheduler.step()
        _, val_acc = evaluate_act1_epoch(model, val_loader, device, image_size=cfg.image_size)
        if val_acc > best_acc:
            best_acc = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if epoch == 1 or epoch == epochs or epoch % max(1, epochs // 5) == 0:
            print(f"  epoch {epoch:02d}/{epochs:02d} | val_acc={val_acc:.3f} (best={best_acc:.3f}) | {time.time() - t0:.1f}s")

    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(device)
    return model, best_acc


def extract_cnn_filters(model: nn.Module) -> dict[str, Any]:
    w_stem = model.stem[0].weight.detach().cpu().numpy()  # (C, 3, 3, 3)
    norms_stem = np.linalg.norm(w_stem.reshape(w_stem.shape[0], -1), axis=1)
    idx_stem = np.argsort(norms_stem)[::-1][:24]
    stem_rgb = []
    for i in idx_stem:
        k = w_stem[i].transpose(1, 2, 0)
        k_min, k_max = float(k.min()), float(k.max())
        kn = ((k - k_min) / max(k_max - k_min, 1e-6) * 255.0).round().astype(int)
        stem_rgb.append(kn.tolist())

    blk = model.blocks[0]
    w_dw = blk.dwconv.weight.detach().cpu().numpy()[:, 0]  # (C, 5, 5)
    norms_dw = np.linalg.norm(w_dw.reshape(w_dw.shape[0], -1), axis=1)
    idx_dw = np.argsort(norms_dw)[::-1][:36]
    dw_kernels = []
    for i in idx_dw:
        k = w_dw[i]
        scale = max(float(np.abs(k).max()), 1e-6)
        dw_kernels.append([[round(float(v / scale), 3) for v in row] for row in k])

    w_inj = blk.inject.weight.detach().cpu().numpy()  # (C, 2C, 1, 1)
    half = w_inj.shape[1] // 2
    h_norm = float(np.linalg.norm(w_inj[:, :half]))
    x0_norm = float(np.linalg.norm(w_inj[:, half:]))
    denom = max(h_norm + x0_norm, 1e-6)

    gamma = np.abs(blk.gamma.detach().cpu().numpy().reshape(-1))
    return {
        "cnnStemRgb": stem_rgb,
        "cnnLoopDw5x5": dw_kernels,
        "cnnInjectionBalance": {
            "hShare": round(h_norm / denom, 4),
            "x0Share": round(x0_norm / denom, 4),
            "gammaMean": round(float(gamma.mean()), 4),
            "gammaMax": round(float(gamma.max()), 4),
            "gammaMin": round(float(gamma.min()), 4),
        },
    }


def extract_vit_filters(model: nn.Module) -> dict[str, Any]:
    w_patch = model.patch_embed.weight.detach().cpu().numpy()  # (D, 3, 8, 8)
    norms = np.linalg.norm(w_patch.reshape(w_patch.shape[0], -1), axis=1)
    idx = np.argsort(norms)[::-1][:24]
    patch_rgb = []
    for i in idx:
        k = w_patch[i].transpose(1, 2, 0)
        k_min, k_max = float(k.min()), float(k.max())
        kn = ((k - k_min) / max(k_max - k_min, 1e-6) * 255.0).round().astype(int)
        patch_rgb.append(kn.tolist())

    blk = model.blocks[0]
    w_inj = blk.inject.weight.detach().cpu().numpy()  # (D, 2D)
    half = w_inj.shape[1] // 2
    h_norm = float(np.linalg.norm(w_inj[:, :half]))
    x0_norm = float(np.linalg.norm(w_inj[:, half:]))
    denom = max(h_norm + x0_norm, 1e-6)

    g1 = np.abs(blk.gamma1.detach().cpu().numpy().reshape(-1))
    g2 = np.abs(blk.gamma2.detach().cpu().numpy().reshape(-1))
    return {
        "vitPatchRgb": patch_rgb,
        "vitInjectionBalance": {
            "hShare": round(h_norm / denom, 4),
            "x0Share": round(x0_norm / denom, 4),
            "gammaAttnMean": round(float(g1.mean()), 4),
            "gammaMlpMean": round(float(g2.mean()), 4),
        },
    }


@torch.no_grad()
def sweep_looping_more(
    model: nn.Module,
    val_loader: torch.utils.data.DataLoader,
    device: torch.device,
    max_t: int = 24,
    image_size: int = 128,
) -> tuple[dict[str, Any], list[int]]:
    """Run full validation sweep t=1..max_t with honest dynamical systems diagnostics."""
    model.eval()
    is_vit = getattr(model, "patch_embed", None) is not None
    blk = model.blocks[0]
    use_inj = getattr(blk, "use_input_injection", False) and getattr(blk, "inject", None) is not None
    pre_norm = getattr(blk, "pre_norm_inject", False)

    all_preds: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    conf_sum = np.zeros(max_t, dtype=np.float64)
    ent_sum = np.zeros(max_t, dtype=np.float64)
    state_norm_sum = np.zeros(max_t, dtype=np.float64)
    abs_delta_sum = np.zeros(max_t, dtype=np.float64)
    rel_res_sum = np.zeros(max_t, dtype=np.float64)
    eff_x0_sum = np.zeros(max_t, dtype=np.float64)
    total_n = 0

    for x, y in val_loader:
        x = prepare_imagenette_batch(x.to(device, non_blocking=True), training=False, image_size=image_size)
        bsz = int(x.shape[0])

        if is_vit:
            patches = model.patch_embed(x)
            b, c, hp, wp = patches.shape
            tokens = patches.flatten(2).transpose(1, 2)
            from looped_vision.models.vit import build_2d_sincos_pos_embed
            pos = build_2d_sincos_pos_embed(hp, wp, c, x.device, tokens.dtype)
            x0 = tokens + pos
        else:
            x0 = model.stem(x)

        h = x0
        preds_b = np.zeros((max_t, bsz), dtype=np.int32)
        for t in range(max_t):
            h_prev = h
            if use_inj:
                w = blk.inject.weight
                half = w.shape[1] // 2
                if is_vit:
                    wh = F.linear(h_prev, w[:, :half])
                    wx = F.linear(x0, w[:, half:])
                else:
                    h_c = blk.inj_norm_h(h_prev) if pre_norm and blk.inj_norm_h is not None else h_prev
                    x_c = blk.inj_norm_x0(x0) if pre_norm and blk.inj_norm_x0 is not None else x0
                    wh = F.conv2d(h_c, w[:, :half])
                    wx = F.conv2d(x_c, w[:, half:])
                nh = wh.flatten(1).norm(dim=1)
                nx = wx.flatten(1).norm(dim=1)
                eff_x0_sum[t] += float((nx / (nh + nx).clamp_min(1e-6)).sum().item())

            h = blk(h_prev, x0=x0)
            logits = model._classify(h)
            probs = F.softmax(logits, dim=-1)
            preds_b[t] = probs.argmax(dim=-1).cpu().numpy()
            conf_sum[t] += float(probs.max(dim=-1).values.sum().item())
            ent_sum[t] += float((-(probs * probs.clamp_min(1e-8).log()).sum(dim=-1)).sum().item())

            sn = h.flatten(1).norm(dim=1)
            dn = (h - h_prev).flatten(1).norm(dim=1)
            state_norm_sum[t] += float(sn.sum().item())
            abs_delta_sum[t] += float(dn.sum().item())
            rel_res_sum[t] += float((dn / sn.clamp_min(1e-6)).sum().item())

        all_preds.append(preds_b)
        all_labels.append(y.numpy())
        total_n += bsz

    preds_mat = np.concatenate(all_preds, axis=1)  # (T, N)
    labels = np.concatenate(all_labels, axis=0)    # (N,)
    correct_mat = preds_mat == labels[None, :]     # (T, N)

    acc = correct_mat.mean(axis=1)
    flip_rate = [0.0] + [float((preds_mat[t] != preds_mat[t - 1]).mean()) for t in range(1, max_t)]

    def transitions(a: int, b: int) -> dict[str, int]:
        ia, ib = min(a - 1, max_t - 1), min(b - 1, max_t - 1)
        ca, cb = correct_mat[ia], correct_mat[ib]
        return {
            "wrongToRight": int((~ca & cb).sum()),
            "rightToWrong": int((ca & ~cb).sum()),
            "stayedRight": int((ca & cb).sum()),
            "stayedWrong": int((~ca & ~cb).sum()),
        }

    cal_steps = [s for s in CALIPER_STEPS if s <= max_t]
    trans_grid: dict[str, dict[str, int]] = {}
    for i, sa in enumerate(cal_steps):
        for sb in cal_steps[i + 1 :]:
            trans_grid[f"{sa}->{sb}"] = transitions(sa, sb)

    flipped_idx = np.where((~correct_mat[0]) & correct_mat[min(7, max_t - 1)])[0].tolist()
    denom = max(total_n, 1)

    return {
        "steps": list(range(1, max_t + 1)),
        "accuracy": [round(float(v), 4) for v in acc],
        "meanConfidence": [round(float(v / denom), 4) for v in conf_sum],
        "meanEntropy": [round(float(v / denom), 4) for v in ent_sum],
        "flipRate": [round(float(v), 4) for v in flip_rate],
        "stateNorm": [round(float(v / denom), 2) for v in state_norm_sum],
        "absDelta": [round(float(v / denom), 2) for v in abs_delta_sum],
        "relResidual": [round(float(v / denom), 4) for v in rel_res_sum],
        "effectiveX0Share": [round(float(v / denom), 4) for v in eff_x0_sum],
        "numVal": total_n,
        "caliperSteps": cal_steps,
        "transitionsGrid": trans_grid,
        "transitions_1_to_8": transitions(1, 8),
        "transitions_8_to_16": transitions(8, 16),
        "transitions_8_to_24": transitions(8, max_t),
    }, flipped_idx


def pick_microscope_indices(
    val_ds: torch.utils.data.Dataset,
    flip_indices: list[int],
    total: int = 8,
) -> tuple[list[int], set[int]]:
    chosen: list[int] = []
    flipped_set: set[int] = set()
    used_classes: set[int] = set()

    for idx in flip_indices:
        _, y = val_ds[idx]
        if int(y) not in used_classes:
            chosen.append(int(idx))
            flipped_set.add(int(idx))
            used_classes.add(int(y))
            if len(chosen) >= min(4, total):
                break

    for idx in range(0, len(val_ds), max(1, len(val_ds) // 120)):
        if len(chosen) >= total:
            break
        _, y = val_ds[idx]
        if idx not in chosen and int(y) not in used_classes:
            chosen.append(int(idx))
            used_classes.add(int(y))

    for idx in range(len(val_ds)):
        if len(chosen) >= total:
            break
        if idx not in chosen:
            chosen.append(int(idx))
    return chosen, flipped_set


def save_microscope_images(
    val_ds: torch.utils.data.Dataset,
    indices: list[int],
    flipped_set: set[int],
    output_dir: Path,
    image_size: int = 128,
) -> tuple[list[dict[str, Any]], torch.Tensor, list[int]]:
    img_dir = output_dir / "internals"
    img_dir.mkdir(parents=True, exist_ok=True)
    mean = torch.tensor(IMAGENETTE_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENETTE_STD).view(3, 1, 1)

    metas = []
    raw_tensors = []
    labels = []
    for i, ds_idx in enumerate(indices):
        img_t, label = val_ds[ds_idx]
        raw_tensors.append(img_t)
        labels.append(int(label))
        if img_t.dtype == torch.uint8:
            arr = img_t.permute(1, 2, 0).numpy()
        else:
            unnorm = (img_t * std + mean).clamp(0.0, 1.0)
            arr = (unnorm.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
        pil_img = Image.fromarray(arr).resize((image_size, image_size), Image.Resampling.BICUBIC)
        fname = f"micro_{i:02d}_{IMAGENETTE_CLASSES[int(label)].lower().replace(' ', '_')}.png"
        pil_img.save(img_dir / fname, optimize=True)
        metas.append(
            {
                "id": f"micro_{i:02d}",
                "valIndex": int(ds_idx),
                "imageUrl": f"data/internals/{fname}",
                "trueLabel": int(label),
                "trueClass": IMAGENETTE_CLASSES[int(label)],
                "isFlipCandidate": ds_idx in flipped_set,
            }
        )
    batch = prepare_imagenette_batch(torch.stack(raw_tensors, dim=0), training=False, image_size=image_size)
    return metas, batch, labels


def _norm_map_seq(seq: np.ndarray) -> list[list[list[float]]]:
    lo, hi = float(seq.min()), float(seq.max())
    span = max(hi - lo, 1e-6)
    normed = (seq - lo) / span
    return [[[round(float(v), 2) for v in row] for row in mat] for mat in normed]


def _quantize_8x8_attn_prob_mass(attn_256: np.ndarray) -> list[list[int]]:
    """Pool (256, 256) attention matrix to 8x8 (64x64) preserving probability mass (row sum = 1000)."""
    m = attn_256.reshape(8, 2, 8, 2, 8, 2, 8, 2).mean(axis=(1, 3)).sum(axis=(3, 5))
    m = m.reshape(64, 64)
    row_sums = np.maximum(m.sum(axis=1, keepdims=True), 1e-8)
    q = np.clip((m / row_sums) * 1000.0, 0, 1000).round().astype(int)
    return q.tolist()


def compute_erf_maps(
    model: nn.Module,
    batch: torch.Tensor,
    device: torch.device,
    is_vit: bool,
    erf_steps: list[int] = ERF_STEPS,
) -> list[dict[str, list[list[float]]]]:
    """Compute real gradient-based Effective Receptive Field |d h_t[8,8] / d x| pooled to 32x32."""
    model.eval()
    n_imgs = batch.shape[0]
    out_per_sample: list[dict[str, list[list[float]]]] = [{} for _ in range(n_imgs)]

    for s_idx in range(n_imgs):
        for t in erf_steps:
            model.zero_grad(set_to_none=True)
            x_in = batch[s_idx : s_idx + 1].to(device).detach().requires_grad_(True)
            if is_vit:
                patches = model.patch_embed(x_in)
                b, c, hp, wp = patches.shape
                tokens = patches.flatten(2).transpose(1, 2)
                from looped_vision.models.vit import build_2d_sincos_pos_embed
                pos = build_2d_sincos_pos_embed(hp, wp, c, x_in.device, tokens.dtype)
                x0 = tokens + pos
                h = x0
                for _ in range(t):
                    h = model.blocks[0](h, x0=x0)
                target = h[0, 8 * 16 + 8].norm()
            else:
                x0 = model.stem(x_in)
                h = x0
                for _ in range(t):
                    h = model.blocks[0](h, x0=x0)
                target = h[0, :, 8, 8].norm()
            grad = torch.autograd.grad(target, x_in)[0]  # (1, 3, 128, 128)
            gmap = grad.abs().mean(dim=1, keepdim=True)  # (1, 1, 128, 128)
            g32 = F.avg_pool2d(gmap, kernel_size=4, stride=4)[0, 0].detach().cpu().numpy()
            gmax = max(float(g32.max()), 1e-8)
            out_per_sample[s_idx][str(t)] = [[round(float(v / gmax), 2) for v in row] for row in g32]
    return out_per_sample


def compute_head_stats(attn_all: np.ndarray) -> list[dict[str, Any]]:
    """Compute per-head mean spatial attention distance & entropy across t=1..T over all microscope images."""
    # attn_all: (T, N, H, 256, 256)
    t_len, _, n_heads, n_tok, _ = attn_all.shape
    side = int(round(n_tok ** 0.5))
    coords = np.array([(i // side, i % side) for i in range(n_tok)], dtype=np.float32)
    dist_mat = np.sqrt(((coords[:, None, :] - coords[None, :, :]) ** 2).sum(axis=-1))  # (256, 256)

    stats = []
    for h_i in range(n_heads):
        mean_dists = []
        mean_ents = []
        for t in range(t_len):
            a = np.clip(attn_all[t, :, h_i], 1e-8, 1.0)  # (N, 256, 256)
            d = float((a * dist_mat[None, :, :]).sum(axis=-1).mean())
            ent = float((-(a * np.log(a)).sum(axis=-1)).mean())
            mean_dists.append(round(d, 3))
            mean_ents.append(round(ent, 3))
        stats.append({"headIdx": h_i, "meanDist": mean_dists, "meanEntropy": mean_ents})
    return stats


def extract_single_model_internals(
    model_id: str,
    model: nn.Module,
    batch: torch.Tensor,
    labels: list[int],
    device: torch.device,
    max_steps: int = 16,
) -> dict[str, Any]:
    is_vit = model_id == "vit_looped"
    model.eval()
    x = batch.to(device)
    with torch.no_grad():
        if is_vit:
            _, traj = model(x, steps=max_steps, return_trajectory=True, return_attn=True, return_internals=True)
        else:
            _, traj = model(x, steps=max_steps, return_trajectory=True, return_internals=True)

        probs = F.softmax(traj["step_logits"], dim=-1).cpu().numpy()  # (T, N, K)
        energy = traj["energy_maps"].cpu().numpy()                      # (T, N, 16, 16)
        deltas = traj["delta_maps"].cpu().numpy()                       # (T, N, 16, 16)
        raw = traj["raw_states"].numpy()                                # (T, N, C, 16, 16)
        substeps = traj["substep_norms"]                                # list[dict] length T
        attn_all = traj["attn_weights"].numpy() if (is_vit and "attn_weights" in traj) else None

        # Compute exact Spatial Logit Lens per step for all 8 microscope images
        spatial_true = np.zeros((batch.shape[0], max_steps, 16, 16), dtype=np.float32)
        if is_vit:
            patches = model.patch_embed(x)
            b, c, hp, wp = patches.shape
            tokens = patches.flatten(2).transpose(1, 2)
            from looped_vision.models.vit import build_2d_sincos_pos_embed
            pos = build_2d_sincos_pos_embed(hp, wp, c, x.device, tokens.dtype)
            x0 = tokens + pos
        else:
            x0 = model.stem(x)
        h = x0
        for t in range(max_steps):
            h = model.blocks[0](h, x0=x0)
            s_log = model.spatial_logits(h)  # (N, K, 16, 16)
            s_prob = F.softmax(s_log, dim=1).cpu().numpy()
            for s_idx, lbl in enumerate(labels):
                spatial_true[s_idx, t] = s_prob[s_idx, lbl]

    # Real gradient ERF maps (uses autograd)
    erf_per_sample = compute_erf_maps(model, batch, device, is_vit=is_vit, erf_steps=ERF_STEPS)

    per_sample = []
    for s_idx in range(batch.shape[0]):
        s_raw = raw[:, s_idx]  # (T, C, 16, 16)
        ch_var = s_raw.var(axis=(0, 2, 3))
        top_ch = np.argsort(ch_var)[::-1][:8].tolist()

        # FIX: Global-across-time min/max normalization per (sample, channel) so growth is preserved!
        ch_bounds: dict[int, tuple[float, float]] = {}
        for ch in top_ch:
            series = [s_raw[min(t - 1, max_steps - 1), ch] for t in CHANNEL_STEPS]
            stacked = np.stack(series, axis=0)
            ch_bounds[ch] = (float(stacked.min()), max(float(stacked.max() - stacked.min()), 1e-6))

        ch_snapshots: dict[str, list[list[list[float]]]] = {}
        for t in CHANNEL_STEPS:
            ti = min(t - 1, max_steps - 1)
            maps_t = []
            for ch in top_ch:
                lo, span = ch_bounds[ch]
                m = s_raw[ti, ch]
                maps_t.append([[round(float(np.clip((v - lo) / span, 0.0, 1.0)), 2) for v in row] for row in m])
            ch_snapshots[str(t)] = maps_t

        steps_meta = []
        for t in range(max_steps):
            pt = probs[t, s_idx]
            ent = float(-(pt * np.log(np.clip(pt, 1e-8, 1.0))).sum())
            top3_idx = np.argsort(pt)[::-1][:3]
            steps_meta.append(
                {
                    "step": t + 1,
                    "predIdx": int(top3_idx[0]),
                    "predClass": IMAGENETTE_CLASSES[int(top3_idx[0])],
                    "entropy": round(ent, 3),
                    "top3": [
                        {"classIdx": int(k), "className": IMAGENETTE_CLASSES[int(k)], "prob": round(float(pt[k]), 4)}
                        for k in top3_idx
                    ],
                }
            )

        entry: dict[str, Any] = {
            "energyMaps": _norm_map_seq(energy[:, s_idx]),
            "deltaMaps": _norm_map_seq(deltas[:, s_idx]),
            "spatialLogitTrue": [[[round(float(v), 2) for v in row] for row in mat] for mat in spatial_true[s_idx]],
            "erfMaps": erf_per_sample[s_idx],
            "channelIds": [int(c) for c in top_ch],
            "channelsByStep": ch_snapshots,
            "stepsMeta": steps_meta,
        }

        if attn_all is not None:
            mean_attn = attn_all[:, s_idx].mean(axis=1)  # (T, 256, 256)
            in_attn = mean_attn.mean(axis=1).reshape(max_steps, 16, 16)
            entry["attnReceived"] = _norm_map_seq(in_attn)

            # Probability-mass-preserving 8x8 attention + multi-hop Attention Rollout
            eye = np.eye(mean_attn.shape[1], dtype=np.float32)
            rollout = None
            attn_grid: dict[str, list[list[int]]] = {}
            rollout_grid: dict[str, list[list[int]]] = {}
            for t in range(1, max_steps + 1):
                a_t = 0.5 * mean_attn[t - 1] + 0.5 * eye
                a_t = a_t / np.maximum(a_t.sum(axis=-1, keepdims=True), 1e-8)
                rollout = a_t if rollout is None else (a_t @ rollout)
                if t in ATTN_STEPS:
                    attn_grid[str(t)] = _quantize_8x8_attn_prob_mass(mean_attn[t - 1])
                    rollout_grid[str(t)] = _quantize_8x8_attn_prob_mass(rollout)
            entry["attnGrid8x8"] = attn_grid
            entry["rolloutGrid8x8"] = rollout_grid

            peak_patch = int(np.argmax(in_attn[min(7, max_steps - 1)].reshape(-1)))
            head_maps: dict[str, list[list[list[float]]]] = {}
            for t in HEAD_STEPS:
                ti = min(t - 1, max_steps - 1)
                h_list = []
                for h_i in range(attn_all.shape[2]):
                    vec = attn_all[ti, s_idx, h_i, peak_patch].reshape(16, 16)
                    vmax = max(float(vec.max()), 1e-6)
                    h_list.append([[round(float(v / vmax), 2) for v in row] for row in vec])
                head_maps[str(t)] = h_list
            entry["peakPatch"] = [peak_patch // 16, peak_patch % 16]
            entry["headMapsByStep"] = head_maps

        per_sample.append(entry)

    result: dict[str, Any] = {
        "substepNorms": substeps,
        "samples": per_sample,
    }
    if attn_all is not None:
        result["headStats"] = compute_head_stats(attn_all)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Train looped CNN & ViT and export v2 internals + split ONNX.")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--model", choices=["both", "iso_cnn_looped_1x8", "vit_looped"], default="both")
    parser.add_argument("--data-dir", default="./data")
    parser.add_argument("--output-dir", default="./site/public/data")
    parser.add_argument("--ckpt-dir", default=None)
    parser.add_argument("--train-only", action="store_true")
    parser.add_argument("--merge-ckpts", action="store_true")
    parser.add_argument("--skip-onnx", action="store_true")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--cache-in-ram", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True

    cfg = Act1Config(data_dir=args.data_dir, output_dir=args.output_dir, seed=args.seed)
    if args.smoke:
        cfg.epochs = args.epochs or 2
        cfg.batch_size = args.batch_size or 32
        cfg.dim = 96
        cfg.num_heads = 4
        max_train, max_val, sweep_t = 128, 64, 16
        status = "smoke"
    else:
        cfg.epochs = args.epochs or 40
        cfg.batch_size = args.batch_size or 128
        cfg.dim = 192
        cfg.num_heads = 6
        max_train, max_val, sweep_t = None, None, 24
        status = "gpu_trained" if torch.cuda.is_available() else "cpu_trained"

    device = resolve_device(cfg.device)
    hw_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"Act 1 Internals v2 | model={args.model} | smoke={args.smoke} | device={device} ({hw_name})")

    train_loader, val_loader, val_ds = build_imagenette_loaders(
        data_dir=cfg.data_dir,
        image_size=cfg.image_size,
        batch_size=cfg.batch_size,
        num_workers=0 if args.cache_in_ram else 2,
        max_train=max_train,
        max_val=max_val,
        seed=cfg.seed,
        cache_in_ram=args.cache_in_ram,
    )

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = Path(args.ckpt_dir) if args.ckpt_dir else out_dir / "ckpts"

    trained: dict[str, nn.Module] = {}
    best_accs: dict[str, float] = {}
    filters: dict[str, Any] = {}
    looping_more: dict[str, Any] = {}
    cnn_flips: list[int] = []

    if args.merge_ckpts:
        for mid in ("iso_cnn_looped_1x8", "vit_looped"):
            model = build_act1_model(
                mid,
                num_classes=cfg.num_classes,
                dim=cfg.dim,
                num_heads=cfg.num_heads,
                steps=cfg.default_steps,
            ).to(device)
            state = torch.load(ckpt_dir / f"{mid}.pt", map_location=device, weights_only=True)
            model.load_state_dict(state)
            trained[mid] = model
            meta_blob = json.loads((ckpt_dir / f"{mid}_summary.json").read_text())
            best_accs[mid] = meta_blob["bestValAcc"]
            filters.update(meta_blob["filters"])
            looping_more[mid] = meta_blob["loopingMore"]
            if mid == "iso_cnn_looped_1x8":
                cnn_flips = meta_blob["flips"]
        print(f"Loaded both checkpoints from {ckpt_dir} | cnn_flips={len(cnn_flips)}")
    else:
        target_models = ["iso_cnn_looped_1x8", "vit_looped"] if args.model == "both" else [args.model]
        for mid in target_models:
            model, bacc = train_looped_model(mid, train_loader, val_loader, cfg, device, epochs=cfg.epochs)
            trained[mid] = model
            best_accs[mid] = round(float(bacc), 4)
            m_filters = extract_cnn_filters(model) if mid == "iso_cnn_looped_1x8" else extract_vit_filters(model)
            filters.update(m_filters)
            sweep, flips = sweep_looping_more(model, val_loader, device, max_t=sweep_t, image_size=cfg.image_size)
            looping_more[mid] = sweep
            if mid == "iso_cnn_looped_1x8":
                cnn_flips = flips
            print(f"  sweep {mid}: t=1:{sweep['accuracy'][0]:.3f} -> t=8:{sweep['accuracy'][7]:.3f} -> t={sweep_t}:{sweep['accuracy'][-1]:.3f} | flips(1->8)={len(flips)}")
            if args.train_only:
                ckpt_dir.mkdir(parents=True, exist_ok=True)
                torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, ckpt_dir / f"{mid}.pt")
                (ckpt_dir / f"{mid}_summary.json").write_text(
                    json.dumps(
                        {
                            "bestValAcc": best_accs[mid],
                            "filters": m_filters,
                            "loopingMore": sweep,
                            "flips": flips,
                        },
                        separators=(",", ":"),
                    )
                )
        if args.train_only:
            print(f"Train-only finished for {target_models}; saved to {ckpt_dir}")
            return

    micro_idx, flipped_set = pick_microscope_indices(val_ds, cnn_flips, total=8)
    sample_metas, sample_batch, sample_labels = save_microscope_images(val_ds, micro_idx, flipped_set, out_dir, image_size=cfg.image_size)

    model_internals: dict[str, Any] = {}
    for mid, model in trained.items():
        model_internals[mid] = extract_single_model_internals(mid, model, sample_batch, sample_labels, device, max_steps=16)

    onnx_info: dict[str, Any] | None = None
    if not args.skip_onnx and "iso_cnn_looped_1x8" in trained and "vit_looped" in trained:
        onnx_dir = out_dir / "onnx"
        print(f"Exporting split Act 1 ONNX models to {onnx_dir}...")
        export_act1_models_to_onnx(
            trained["iso_cnn_looped_1x8"],
            trained["vit_looped"],
            onnx_dir,
            image_size=cfg.image_size,
        )
        onnx_info = verify_act1_onnx(
            trained["iso_cnn_looped_1x8"],
            trained["vit_looped"],
            onnx_dir,
            image_size=cfg.image_size,
            steps=cfg.default_steps,
        )
        print(f"Act 1 ONNX parity OK: cnn={onnx_info['maxDiffCnn']:.2e}, vit={onnx_info['maxDiffVit']:.2e} | sizes={onnx_info['sizesKB']}")

    payload: dict[str, Any] = {
        "schemaVersion": 2,
        "status": status,
        "hardware": hw_name,
        "epochs": cfg.epochs,
        "trainSteps": cfg.default_steps,
        "bestValAccs": best_accs,
        "channelSteps": CHANNEL_STEPS,
        "attnSteps": ATTN_STEPS,
        "headSteps": HEAD_STEPS,
        "erfSteps": ERF_STEPS,
        "filters": filters,
        "loopingMore": looping_more,
        "microscopeMeta": sample_metas,
        "models": model_internals,
    }
    if onnx_info is not None:
        payload["onnxParity"] = {"maxDiffCnn": onnx_info["maxDiffCnn"], "maxDiffVit": onnx_info["maxDiffVit"]}
        payload["onnxSizesKB"] = onnx_info["sizesKB"]

    write_json(out_dir / "act1_internals.json", payload)
    meta_updates: dict[str, Any] = {
        "act1InternalsStatus": status,
        "act1InternalsHardware": hw_name,
        "act1InternalsVersion": 2,
    }
    if onnx_info is not None:
        meta_updates["act1OnnxSizesKB"] = onnx_info["sizesKB"]
        meta_updates["act1OnnxParity"] = payload["onnxParity"]
    update_meta(out_dir, meta_updates)
    size_kb = (out_dir / "act1_internals.json").stat().st_size / 1024.0
    print(f"Wrote act1_internals.json v2 ({size_kb:.1f} KB) to {out_dir}")


if __name__ == "__main__":
    main()
