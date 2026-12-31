#!/usr/bin/env python3
"""Train and export Act 1 (Imagenette 128x128) benchmarks, ablations, and sample trajectories."""

from __future__ import annotations

import argparse
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from looped_vision.config import IMAGENETTE_CLASSES, Act1Config
from looped_vision.data.imagenette import build_imagenette_loaders, save_curated_samples
from looped_vision.export.telemetry import update_meta, write_json
from looped_vision.models.registry import (
    ACT1_ABLATION_MODELS,
    ACT1_MAIN_MODELS,
    build_act1_model,
    count_params,
    estimate_flops,
)
from looped_vision.training.losses import act1_progressive_loss
from looped_vision.training.metrics import evaluate_act1_epoch, extract_act1_dynamics


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def get_amp_dtype(device: torch.device, enabled: bool) -> torch.dtype | None:
    if not enabled or device.type != "cuda":
        return None
    major, _ = torch.cuda.get_device_capability(device)
    return torch.bfloat16 if major >= 8 else torch.float16


def train_one_model(
    spec: dict[str, Any],
    train_loader: torch.utils.data.DataLoader,
    val_loader: torch.utils.data.DataLoader,
    cfg: Act1Config,
    device: torch.device,
    epochs: int,
    eval_steps: list[int],
    max_dyn_batches: int = 8,
    save_ckpt_dir: Path | None = None,
) -> tuple[nn.Module, dict[str, Any]]:
    seed_everything(cfg.seed)
    model_id = spec["id"]
    model = build_act1_model(
        model_id,
        num_classes=cfg.num_classes,
        dim=cfg.dim,
        num_heads=cfg.num_heads,
        steps=cfg.default_steps,
    ).to(device)

    params = count_params(model)
    flops = estimate_flops(model, input_shape=(1, 3, cfg.image_size, cfg.image_size))
    amp_dtype = get_amp_dtype(device, cfg.amp)
    print(f"\n=== [{model_id}] params={params:,} | FLOPs={flops / 1e9:.3f}G | epochs={epochs} | amp={amp_dtype} ===")

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1), eta_min=cfg.lr * 0.02)
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))

    use_prog = bool(spec.get("progressive_loss", False))
    history: list[dict[str, float]] = []
    best_acc = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        running_correct = 0
        running_total = 0

        for x, y in train_loader:
            from looped_vision.data.imagenette import prepare_imagenette_batch
            x = prepare_imagenette_batch(
                x.to(device, non_blocking=True), training=True, image_size=cfg.image_size
            )
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(amp_dtype is not None)):
                if use_prog and getattr(model, "mode", "") == "looped":
                    logits, traj = model(x, return_trajectory=True)
                    loss = act1_progressive_loss(
                        traj["step_logits"], y, label_smoothing=cfg.label_smoothing
                    )
                else:
                    logits = model(x)
                    loss = F.cross_entropy(logits, y, label_smoothing=cfg.label_smoothing)

            if torch.isfinite(loss):
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                scaler.step(optimizer)
                scaler.update()

            bsz = y.shape[0]
            running_loss += float(loss.item()) * bsz if torch.isfinite(loss) else 0.0
            running_correct += int((logits.argmax(dim=1) == y).sum().item())
            running_total += bsz

        scheduler.step()
        val_loss, val_acc = evaluate_act1_epoch(model, val_loader, device)
        train_loss = running_loss / max(running_total, 1)
        train_acc = running_correct / max(running_total, 1)
        if not np.isfinite(val_loss):
            val_loss = 9.99

        history.append(
            {
                "epoch": epoch,
                "trainLoss": round(float(train_loss), 4),
                "trainAcc": round(float(train_acc), 4),
                "valLoss": round(float(val_loss), 4),
                "valAcc": round(float(val_acc), 4),
            }
        )

        if val_acc > best_acc:
            best_acc = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if epoch == 1 or epoch == epochs or epoch % max(1, epochs // 5) == 0:
            print(
                f"  epoch {epoch:02d}/{epochs:02d} | train_acc={train_acc:.3f} val_acc={val_acc:.3f} "
                f"| train_loss={train_loss:.3f} val_loss={val_loss:.3f} | {time.time() - t0:.1f}s"
            )

    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(device)

    if save_ckpt_dir is not None:
        save_ckpt_dir.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), save_ckpt_dir / f"{model_id}.pt")

    dynamics = extract_act1_dynamics(
        model, val_loader, device, eval_steps=eval_steps, max_batches=max_dyn_batches
    )
    elapsed = round(time.time() - t0, 1)

    record = {
        "id": model_id,
        "label": spec["label"],
        "family": spec.get("family", spec.get("group", "ablation")),
        "kind": spec.get("kind", "looped"),
        "group": spec.get("group", ""),
        "description": spec.get("description", ""),
        "defaultSteps": getattr(model, "default_steps", cfg.default_steps),
        "params": params,
        "flops": flops,
        "bestValAcc": round(float(best_acc), 4),
        "finalValAcc": history[-1]["valAcc"] if history else 0.0,
        "trainSeconds": elapsed,
        "history": history,
        "dynamics": dynamics,
    }
    return model, record


@torch.no_grad()
def extract_sample_trajectories(
    models: dict[str, nn.Module],
    sample_metas: list[dict[str, Any]],
    sample_tensor: torch.Tensor,
    device: torch.device,
    steps: int = 12,
) -> dict[str, Any]:
    """Extract per-step top-5 class probabilities and normalized 16x16 activation energy maps."""
    x = sample_tensor.to(device)
    model_outputs: dict[str, Any] = {}

    for model_id, model in models.items():
        if model_id not in ("iso_cnn_looped_1x8", "iso_cnn_deep", "vit_looped", "vit_deep"):
            continue
        model.eval()
        run_steps = steps if getattr(model, "mode", "") == "looped" else getattr(model, "default_steps", 8)
        _, traj = model(x, steps=run_steps, return_trajectory=True)
        step_logits = traj["step_logits"]  # (T, N, K)
        step_probs = F.softmax(step_logits, dim=-1).cpu().numpy()
        energy = traj["energy_maps"].cpu().numpy()  # (T, N, H', W')

        per_sample = []
        for s_idx in range(sample_tensor.shape[0]):
            steps_data = []
            # Normalize energy per sample across all steps for stable color scaling
            s_energy = energy[:, s_idx]
            e_min = float(s_energy.min())
            e_max = float(s_energy.max())
            e_span = max(e_max - e_min, 1e-6)

            for t in range(step_probs.shape[0]):
                probs_t = step_probs[t, s_idx]
                top_idx = np.argsort(probs_t)[::-1][:5]
                top5 = [
                    {"classIdx": int(k), "className": IMAGENETTE_CLASSES[int(k)], "prob": round(float(probs_t[k]), 4)}
                    for k in top_idx
                ]
                emap = (s_energy[t] - e_min) / e_span
                emap_list = [[round(float(v), 3) for v in row] for row in emap]
                steps_data.append(
                    {
                        "step": t + 1,
                        "predIdx": int(top_idx[0]),
                        "predClass": IMAGENETTE_CLASSES[int(top_idx[0])],
                        "predProb": round(float(probs_t[top_idx[0]]), 4),
                        "top5": top5,
                        "energyMap": emap_list,
                    }
                )
            per_sample.append(steps_data)
        model_outputs[model_id] = {
            "steps": step_probs.shape[0],
            "samples": per_sample,
        }

    return {
        "classes": IMAGENETTE_CLASSES,
        "samples": sample_metas,
        "models": model_outputs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Act 1 (Imagenette) looped vision experiments.")
    parser.add_argument("--mode", choices=["main", "ablations", "all"], default="all")
    parser.add_argument("--smoke", action="store_true", help="Fast CPU smoke test on tiny subset.")
    parser.add_argument("--data-dir", default="./data")
    parser.add_argument("--output-dir", default="./site/public/data")
    parser.add_argument("--ckpt-dir", default="./checkpoints/act1")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--dim", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--cache-in-ram", action="store_true", help="Decode Imagenette into RAM once for fast GPU training.")
    parser.add_argument("--model-ids", default="", help="Optional comma-separated subset of model IDs to run.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True

    cfg = Act1Config(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        seed=args.seed,
        device=args.device,
        amp=not args.no_amp,
    )
    if args.smoke:
        cfg.epochs = args.epochs or 2
        cfg.batch_size = args.batch_size or 32
        cfg.dim = args.dim or 96
        cfg.num_heads = 4
        cfg.num_workers = args.num_workers if args.num_workers is not None else 0
        cfg.eval_steps = list(range(1, 13))
        max_train, max_val, max_dyn_batches, sample_steps = 160, 80, 3, 10
        run_status = "smoke"
    else:
        cfg.epochs = args.epochs or 50
        cfg.batch_size = args.batch_size or 128
        cfg.dim = args.dim or 192
        cfg.num_heads = 6
        cfg.num_workers = args.num_workers if args.num_workers is not None else min(4, os.cpu_count() or 2)
        cfg.eval_steps = list(range(1, 17))
        max_train, max_val, max_dyn_batches, sample_steps = None, None, 10, 12
        run_status = "gpu_trained" if torch.cuda.is_available() else "cpu_trained"

    if args.lr is not None:
        cfg.lr = args.lr

    selected_ids = {s.strip() for s in args.model_ids.split(",") if s.strip()}

    device = resolve_device(cfg.device)
    hw_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"Act 1 starting | mode={args.mode} | smoke={args.smoke} | cache_ram={args.cache_in_ram} | device={device} ({hw_name})")

    train_loader, val_loader, val_ds = build_imagenette_loaders(
        data_dir=cfg.data_dir,
        image_size=cfg.image_size,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        max_train=max_train,
        max_val=max_val,
        seed=cfg.seed,
        cache_in_ram=args.cache_in_ram,
    )
    out_dir = Path(cfg.output_dir)
    ckpt_dir = Path(args.ckpt_dir) if not args.smoke else None

    if args.mode in ("main", "all"):
        specs = [s for s in ACT1_MAIN_MODELS if not selected_ids or s["id"] in selected_ids]
        sample_metas, sample_tensor = save_curated_samples(
            val_ds, output_dir=out_dir, num_samples=cfg.num_samples, thumb_size=cfg.image_size
        )
        trained_models: dict[str, nn.Module] = {}
        records: list[dict[str, Any]] = []
        for spec in specs:
            model, rec = train_one_model(
                spec,
                train_loader,
                val_loader,
                cfg,
                device,
                epochs=cfg.epochs,
                eval_steps=cfg.eval_steps,
                max_dyn_batches=max_dyn_batches,
                save_ckpt_dir=ckpt_dir,
            )
            trained_models[spec["id"]] = model
            records.append(rec)

        write_json(
            out_dir / "act1_benchmarks.json",
            {
                "status": run_status,
                "hardware": hw_name,
                "dataset": "Imagenette-160 (resized to 128×128, 10 classes)",
                "imageSize": cfg.image_size,
                "epochs": cfg.epochs,
                "defaultSteps": cfg.default_steps,
                "dim": cfg.dim,
                "models": records,
            },
        )
        sample_payload = extract_sample_trajectories(
            trained_models, sample_metas, sample_tensor, device, steps=sample_steps
        )
        write_json(out_dir / "act1_samples.json", sample_payload)
        update_meta(out_dir, {"act1Status": run_status, "act1Hardware": hw_name, "act1Epochs": cfg.epochs})
        print(f"Wrote Act 1 main benchmarks & samples to {out_dir}")

    if args.mode in ("ablations", "all"):
        specs = [s for s in ACT1_ABLATION_MODELS if not selected_ids or s["id"] in selected_ids]
        ablation_records: list[dict[str, Any]] = []
        for spec in specs:
            _, rec = train_one_model(
                spec,
                train_loader,
                val_loader,
                cfg,
                device,
                epochs=cfg.epochs,
                eval_steps=cfg.eval_steps,
                max_dyn_batches=max_dyn_batches,
                save_ckpt_dir=ckpt_dir,
            )
            ablation_records.append(rec)

        write_json(
            out_dir / "act1_ablations.json",
            {
                "status": run_status,
                "hardware": hw_name,
                "epochs": cfg.epochs,
                "defaultSteps": cfg.default_steps,
                "dim": cfg.dim,
                "ablations": ablation_records,
            },
        )
        update_meta(out_dir, {"act1AblationsStatus": run_status, "act1AblationsHardware": hw_name})
        print(f"Wrote Act 1 ablations to {out_dir}")


if __name__ == "__main__":
    main()
