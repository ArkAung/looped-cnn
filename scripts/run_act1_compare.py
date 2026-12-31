#!/usr/bin/env python3
"""Train iso_cnn_deep (L1/L4/L8 filters + CKA) and iso_cnn_looped_stabilized (pre-norm recall + detached warm-up).

Exports act1_compare.json for Section 02 (Deep vs Looped filters) and Section 05 (Fixed-Point Illusion causal fix).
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

from looped_vision.config import Act1Config
from looped_vision.data.imagenette import build_imagenette_loaders, prepare_imagenette_batch
from looped_vision.export.telemetry import update_meta, write_json
from looped_vision.models.registry import build_act1_model, count_params
from looped_vision.training.losses import act1_progressive_loss
from looped_vision.training.metrics import evaluate_act1_epoch, linear_cka


CALIPER_STEPS = [1, 2, 4, 6, 8, 12, 16, 20, 24]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_amp_dtype(device: torch.device, enabled: bool) -> torch.dtype | None:
    if not enabled or device.type != "cuda":
        return None
    major, _ = torch.cuda.get_device_capability(device)
    return torch.bfloat16 if major >= 8 else torch.float16


def extract_layer_dw_filters(blk: nn.Module, top_k: int = 18) -> list[list[list[float]]]:
    w_dw = blk.dwconv.weight.detach().cpu().numpy()[:, 0]  # (C, 5, 5)
    norms = np.linalg.norm(w_dw.reshape(w_dw.shape[0], -1), axis=1)
    idx = np.argsort(norms)[::-1][:top_k]
    out = []
    for i in idx:
        k = w_dw[i]
        scale = max(float(np.abs(k).max()), 1e-6)
        out.append([[round(float(v / scale), 3) for v in row] for row in k])
    return out


def compute_cka_matrix(feat_batches: list[np.ndarray]) -> list[list[float]]:
    feats = np.concatenate(feat_batches, axis=1)  # (T, N, C)
    t_len = feats.shape[0]
    mat = np.zeros((t_len, t_len), dtype=np.float32)
    for i in range(t_len):
        for j in range(i, t_len):
            v = 1.0 if i == j else linear_cka(feats[i], feats[j])
            mat[i, j] = v
            mat[j, i] = v
    return [[round(float(v), 4) for v in row] for row in mat]


@torch.no_grad()
def eval_deep_model(
    model: nn.Module,
    val_loader: torch.utils.data.DataLoader,
    device: torch.device,
    image_size: int = 128,
) -> dict[str, Any]:
    model.eval()
    layer_correct = None
    feat_batches = []
    total_n = 0

    for x, y in val_loader:
        x = prepare_imagenette_batch(x.to(device, non_blocking=True), training=False, image_size=image_size)
        y = y.to(device, non_blocking=True)
        _, traj = model(x, return_trajectory=True)
        preds = traj["step_logits"].argmax(dim=-1)  # (L, B)
        corr = (preds == y.unsqueeze(0)).sum(dim=1).cpu().numpy().astype(np.float64)
        layer_correct = corr if layer_correct is None else layer_correct + corr
        feat_batches.append(traj["feat_vecs"].cpu().numpy())
        total_n += int(y.shape[0])

    layer_accs = [round(float(c / max(total_n, 1)), 4) for c in (layer_correct if layer_correct is not None else [])]
    cka = compute_cka_matrix(feat_batches) if feat_batches else []
    n_blk = len(model.blocks)
    pick_layers = sorted({0, n_blk // 2 - 1 if n_blk >= 4 else 0, n_blk - 1})
    filters_by_layer = {
        str(li + 1): extract_layer_dw_filters(model.blocks[li], top_k=18) for li in pick_layers
    }
    return {
        "layerAccuracies": layer_accs,
        "ckaMatrix": cka,
        "filtersByLayer": filters_by_layer,
        "numVal": total_n,
    }


@torch.no_grad()
def eval_stabilized_sweep(
    model: nn.Module,
    val_loader: torch.utils.data.DataLoader,
    device: torch.device,
    max_t: int = 24,
    image_size: int = 128,
) -> dict[str, Any]:
    model.eval()
    blk = model.blocks[0]
    all_preds = []
    all_labels = []
    ent_sum = np.zeros(max_t, dtype=np.float64)
    state_norm_sum = np.zeros(max_t, dtype=np.float64)
    abs_delta_sum = np.zeros(max_t, dtype=np.float64)
    rel_res_sum = np.zeros(max_t, dtype=np.float64)
    eff_x0_sum = np.zeros(max_t, dtype=np.float64)
    feat_batches = []
    total_n = 0

    for x, y in val_loader:
        x = prepare_imagenette_batch(x.to(device, non_blocking=True), training=False, image_size=image_size)
        bsz = int(x.shape[0])
        x0 = model.stem(x)
        h = x0
        preds_b = np.zeros((max_t, bsz), dtype=np.int32)
        feats_b = []

        for t in range(max_t):
            h_prev = h
            w = blk.inject.weight
            half = w.shape[1] // 2
            h_c = blk.inj_norm_h(h_prev) if blk.inj_norm_h is not None else h_prev
            x_c = blk.inj_norm_x0(x0) if blk.inj_norm_x0 is not None else x0
            nh = F.conv2d(h_c, w[:, :half]).flatten(1).norm(dim=1)
            nx = F.conv2d(x_c, w[:, half:]).flatten(1).norm(dim=1)
            eff_x0_sum[t] += float((nx / (nh + nx).clamp_min(1e-6)).sum().item())

            h = blk(h_prev, x0=x0)
            probs = F.softmax(model._classify(h), dim=-1)
            preds_b[t] = probs.argmax(dim=-1).cpu().numpy()
            ent_sum[t] += float((-(probs * probs.clamp_min(1e-8).log()).sum(dim=-1)).sum().item())

            sn = h.flatten(1).norm(dim=1)
            dn = (h - h_prev).flatten(1).norm(dim=1)
            state_norm_sum[t] += float(sn.sum().item())
            abs_delta_sum[t] += float(dn.sum().item())
            rel_res_sum[t] += float((dn / sn.clamp_min(1e-6)).sum().item())
            if t < min(max_t, 16):
                feats_b.append(h.mean(dim=(2, 3)).cpu().numpy())

        all_preds.append(preds_b)
        all_labels.append(y.numpy())
        if feats_b and total_n < 1536:
            feat_batches.append(np.stack(feats_b, axis=0))
        total_n += bsz

    preds_mat = np.concatenate(all_preds, axis=1)
    labels = np.concatenate(all_labels, axis=0)
    correct_mat = preds_mat == labels[None, :]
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
    trans_grid = {}
    for i, sa in enumerate(cal_steps):
        for sb in cal_steps[i + 1 :]:
            trans_grid[f"{sa}->{sb}"] = transitions(sa, sb)

    denom = max(total_n, 1)
    return {
        "steps": list(range(1, max_t + 1)),
        "accuracy": [round(float(v), 4) for v in acc],
        "meanEntropy": [round(float(v / denom), 4) for v in ent_sum],
        "flipRate": [round(float(v), 4) for v in flip_rate],
        "stateNorm": [round(float(v / denom), 2) for v in state_norm_sum],
        "absDelta": [round(float(v / denom), 2) for v in abs_delta_sum],
        "relResidual": [round(float(v / denom), 4) for v in rel_res_sum],
        "effectiveX0Share": [round(float(v / denom), 4) for v in eff_x0_sum],
        "caliperSteps": cal_steps,
        "transitionsGrid": trans_grid,
        "ckaMatrix": compute_cka_matrix(feat_batches) if feat_batches else [],
        "numVal": total_n,
    }


def train_deep(train_loader, val_loader, cfg: Act1Config, device: torch.device, epochs: int) -> tuple[nn.Module, float]:
    seed_everything(cfg.seed)
    model = build_act1_model("iso_cnn_deep", num_classes=cfg.num_classes, dim=cfg.dim, steps=cfg.default_steps).to(device)
    amp_dtype = get_amp_dtype(device, cfg.amp)
    print(f"\n=== [iso_cnn_deep] params={count_params(model):,} | epochs={epochs} | amp={amp_dtype} ===")
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=cfg.lr * 0.02)
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))
    best_acc, best_state = -1.0, None
    t0 = time.time()

    for ep in range(1, epochs + 1):
        model.train()
        for x, y in train_loader:
            x = prepare_imagenette_batch(x.to(device, non_blocking=True), training=True, image_size=cfg.image_size)
            y = y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(amp_dtype is not None)):
                logits = model(x)
                loss = F.cross_entropy(logits, y, label_smoothing=cfg.label_smoothing)
            if torch.isfinite(loss):
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler.step(opt)
                scaler.update()
        sched.step()
        _, vacc = evaluate_act1_epoch(model, val_loader, device, image_size=cfg.image_size)
        if vacc > best_acc:
            best_acc = vacc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep == 1 or ep == epochs or ep % max(1, epochs // 5) == 0:
            print(f"  epoch {ep:02d}/{epochs:02d} | val_acc={vacc:.3f} (best={best_acc:.3f}) | {time.time() - t0:.1f}s")
    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(device)
    return model, best_acc


def train_stabilized(train_loader, val_loader, cfg: Act1Config, device: torch.device, epochs: int) -> tuple[nn.Module, float]:
    """Train pre-norm recall looped CNN with 50% Bansal-style detached random warm-up."""
    seed_everything(cfg.seed)
    model = build_act1_model("iso_cnn_looped_stabilized", num_classes=cfg.num_classes, dim=cfg.dim, steps=cfg.default_steps).to(device)
    amp_dtype = get_amp_dtype(device, cfg.amp)
    print(f"\n=== [iso_cnn_looped_stabilized] params={count_params(model):,} | epochs={epochs} | amp={amp_dtype} ===")
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=cfg.lr * 0.02)
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))
    best_acc, best_state = -1.0, None
    t0 = time.time()

    for ep in range(1, epochs + 1):
        model.train()
        for x, y in train_loader:
            x = prepare_imagenette_batch(x.to(device, non_blocking=True), training=True, image_size=cfg.image_size)
            y = y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            use_detached = random.random() < 0.5
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(amp_dtype is not None)):
                if use_detached:
                    n_warm = random.randint(0, 8)
                    k_grad = random.randint(2, 8)
                    with torch.no_grad():
                        x0_w = model.stem(x)
                        h_w = x0_w
                        for _ in range(n_warm):
                            h_w = model.blocks[0](h_w, x0=x0_w)
                    h_det = h_w.detach()
                    x0_g = model.stem(x)
                    logits_seq = []
                    h_cur = h_det
                    for _ in range(k_grad):
                        h_cur = model.blocks[0](h_cur, x0=x0_g)
                        logits_seq.append(model._classify(h_cur))
                    loss = act1_progressive_loss(torch.stack(logits_seq, dim=0), y, label_smoothing=cfg.label_smoothing)
                else:
                    _, traj = model(x, return_trajectory=True)
                    loss = act1_progressive_loss(traj["step_logits"], y, label_smoothing=cfg.label_smoothing)
            if torch.isfinite(loss):
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler.step(opt)
                scaler.update()
        sched.step()
        _, vacc = evaluate_act1_epoch(model, val_loader, device, image_size=cfg.image_size)
        if vacc > best_acc:
            best_acc = vacc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep == 1 or ep == epochs or ep % max(1, epochs // 5) == 0:
            print(f"  epoch {ep:02d}/{epochs:02d} | val_acc={vacc:.3f} (best={best_acc:.3f}) | {time.time() - t0:.1f}s")
    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(device)
    return model, best_acc


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--mode", choices=["both", "deep", "stabilized", "merge"], default="both")
    parser.add_argument("--data-dir", default="./data")
    parser.add_argument("--output-dir", default="./site/public/data")
    parser.add_argument("--ckpt-dir", default="./tmp_compare_parts")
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

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hw_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    part_dir = Path(args.ckpt_dir)
    part_dir.mkdir(parents=True, exist_ok=True)
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode in ("both", "deep", "stabilized"):
        train_loader, val_loader, _ = build_imagenette_loaders(
            data_dir=cfg.data_dir,
            image_size=cfg.image_size,
            batch_size=cfg.batch_size,
            num_workers=0 if args.cache_in_ram else 2,
            max_train=max_train,
            max_val=max_val,
            seed=cfg.seed,
            cache_in_ram=args.cache_in_ram,
        )

    if args.mode in ("both", "deep"):
        deep_model, deep_best = train_deep(train_loader, val_loader, cfg, device, epochs=cfg.epochs)
        deep_data = eval_deep_model(deep_model, val_loader, device, image_size=cfg.image_size)
        deep_data["bestValAcc"] = round(float(deep_best), 4)
        deep_data["params"] = count_params(deep_model)
        (part_dir / "deep.json").write_text(json.dumps(deep_data, separators=(",", ":")))

    if args.mode in ("both", "stabilized"):
        stab_model, stab_best = train_stabilized(train_loader, val_loader, cfg, device, epochs=cfg.epochs)
        stab_data = eval_stabilized_sweep(stab_model, val_loader, device, max_t=sweep_t, image_size=cfg.image_size)
        stab_data["bestValAcc"] = round(float(stab_best), 4)
        stab_data["params"] = count_params(stab_model)
        print(f"  stabilized sweep: t=1:{stab_data['accuracy'][0]:.3f} -> t=8:{stab_data['accuracy'][7]:.3f} -> t={sweep_t}:{stab_data['accuracy'][-1]:.3f}")
        (part_dir / "stabilized.json").write_text(json.dumps(stab_data, separators=(",", ":")))

    if args.mode in ("both", "merge"):
        deep_blob = json.loads((part_dir / "deep.json").read_text())
        stab_blob = json.loads((part_dir / "stabilized.json").read_text())
        payload = {
            "status": status,
            "hardware": hw_name,
            "epochs": cfg.epochs,
            "trainSteps": cfg.default_steps,
            "deepLayers": deep_blob,
            "stabilizedSweep": stab_blob,
        }
        write_json(out_dir / "act1_compare.json", payload)
        update_meta(out_dir, {"act1CompareStatus": status, "act1CompareHardware": hw_name})
        size_kb = (out_dir / "act1_compare.json").stat().st_size / 1024.0
        print(f"Wrote act1_compare.json ({size_kb:.1f} KB) to {out_dir}")


if __name__ == "__main__":
    main()
