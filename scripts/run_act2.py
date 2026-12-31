#!/usr/bin/env python3
"""Train and export Act 2 (2D Maze Reasoning) models, OOD scaling telemetry, samples, and ONNX weights."""

from __future__ import annotations

import argparse
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from looped_vision.config import Act2Config
from looped_vision.data.mazes import MazeDataset, generate_maze_split
from looped_vision.export.onnx_export import export_maze_models_to_onnx, verify_maze_onnx
from looped_vision.export.telemetry import update_meta, write_json
from looped_vision.models.maze_models import MazeDeepCNN, MazeLoopedCNN
from looped_vision.models.registry import build_act2_model, count_params, estimate_flops
from looped_vision.training.losses import maze_cross_entropy_loss, maze_progressive_recall_step
from looped_vision.training.metrics import evaluate_maze_grid, evaluate_maze_grid_multi_budget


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


def train_maze_model(
    model_id: str,
    model: nn.Module,
    train_loaders: dict[int, DataLoader],
    val_loader: DataLoader,
    cfg: Act2Config,
    device: torch.device,
    epochs: int,
    is_looped: bool,
    save_ckpt_dir: Path | None = None,
) -> dict[str, Any]:
    seed_everything(cfg.seed)
    model = model.to(device)
    params = count_params(model)
    flops_13 = estimate_flops(model, input_shape=(1, 3, 13, 13), steps=cfg.train_steps if is_looped else None)
    amp_dtype = get_amp_dtype(device, cfg.amp)
    print(f"\n=== [{model_id}] params={params:,} | FLOPs(13x13)={flops_13 / 1e6:.2f}M | epochs={epochs} | amp={amp_dtype} ===")

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1), eta_min=cfg.lr * 0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))

    history: list[dict[str, float]] = []
    best_exact = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    t0 = time.time()

    sizes = sorted(train_loaders.keys())
    for epoch in range(1, epochs + 1):
        model.train()
        iterators = [iter(train_loaders[s]) for s in sizes]
        active = list(range(len(sizes)))
        total_loss = 0.0
        total_batches = 0

        # Interleave batches from 9x9 and 13x13 mazes so gradients see multiple scales every epoch
        while active:
            choice = random.choice(active)
            try:
                x, y = next(iterators[choice])
            except StopIteration:
                active.remove(choice)
                continue

            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(amp_dtype is not None)):
                if is_looped:
                    loss = maze_progressive_recall_step(
                        model,
                        x,
                        y,
                        max_iters=cfg.train_steps,
                        max_grad_iters=8,
                        prog_weight=cfg.prog_weight,
                        pos_weight=cfg.pos_class_weight,
                    )
                else:
                    logits = model(x)
                    loss = maze_cross_entropy_loss(logits, y, pos_weight=cfg.pos_class_weight)

            if torch.isfinite(loss):
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                total_loss += float(loss.item())
                total_batches += 1

        scheduler.step()
        avg_loss = total_loss / max(total_batches, 1)

        if epoch == 1 or epoch == epochs or epoch % max(1, epochs // 8) == 0:
            eval_res = evaluate_maze_grid(model, val_loader, device, steps=cfg.train_steps)
            history.append(
                {
                    "epoch": epoch,
                    "trainLoss": round(avg_loss, 4),
                    "valExact13": eval_res["exactAcc"],
                    "valF1_13": eval_res["pathF1"],
                }
            )
            if eval_res["exactAcc"] >= best_exact:
                best_exact = eval_res["exactAcc"]
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(
                f"  epoch {epoch:02d}/{epochs:02d} | loss={avg_loss:.4f} | "
                f"13x13 exact={eval_res['exactAcc']:.3f} f1={eval_res['pathF1']:.3f} | {time.time() - t0:.1f}s"
            )

    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(device)

    if save_ckpt_dir is not None:
        save_ckpt_dir.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), save_ckpt_dir / f"{model_id}.pt")

    return {
        "id": model_id,
        "params": params,
        "flops13x13": flops_13,
        "trainSeconds": round(time.time() - t0, 1),
        "history": history,
    }


@torch.no_grad()
def extract_maze_samples(
    models: dict[str, nn.Module],
    test_arrays: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]],
    device: torch.device,
    sample_sizes: list[int],
    max_steps: int = 48,
) -> dict[str, Any]:
    """Save curated mazes with per-step path probabilities for offline scrubbing."""
    samples = []
    # Pick 2 mazes per requested size (first medium, one long path)
    for sz in sample_sizes:
        if sz not in test_arrays:
            continue
        inps, tgts, plens = test_arrays[sz]
        order = np.argsort(plens)
        picks = [int(order[len(order) // 2]), int(order[-1])] if len(order) > 1 else [0]
        for p_idx, m_idx in enumerate(picks):
            x_np = inps[m_idx]
            y_np = tgts[m_idx]
            x_t = torch.from_numpy(x_np).unsqueeze(0).to(device)

            preds_by_model: dict[str, Any] = {}
            for mid, model in models.items():
                model.eval()
                is_looped = mid != "maze_cnn_normal"
                # Subsample evenly across step snapshots to keep JSON compact
                run_steps = max_steps if is_looped else getattr(model, "depth", 16)
                _, traj = model(x_t, steps=run_steps, return_trajectory=True)
                probs = F.softmax(traj["step_logits"], dim=2)[:, 0, 1].cpu().numpy()  # (T, H, W)
                residuals = traj["rel_residuals"][:, 0].cpu().numpy().tolist()

                snap_indices = sorted(
                    set(
                        [0, 1, 3, 5, 7, 11, 15, 23, 31, 39, run_steps - 1]
                        if run_steps >= 24
                        else [0, 3, 7, 11, run_steps - 1]
                    )
                )
                snap_indices = [i for i in snap_indices if i < run_steps]
                snapshots = []
                for si in snap_indices:
                    grid = [[round(float(v), 2) for v in row] for row in probs[si]]
                    snapshots.append({"step": si + 1, "probs": grid})

                preds_by_model[mid] = {
                    "steps": run_steps,
                    "snapshots": snapshots,
                    "relResiduals": [round(float(r), 4) for r in residuals],
                }

            start_pos = np.argwhere(x_np[1] > 0.5)[0].tolist()
            goal_pos = np.argwhere(x_np[2] > 0.5)[0].tolist()
            samples.append(
                {
                    "id": f"maze_{sz}x{sz}_{p_idx}",
                    "size": sz,
                    "pathLen": int(plens[m_idx]),
                    "openGrid": x_np[0].astype(int).tolist(),
                    "target": y_np.astype(int).tolist(),
                    "start": start_pos,
                    "goal": goal_pos,
                    "models": preds_by_model,
                }
            )
    return {"samples": samples}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Act 2 (2D Maze Reasoning) experiments and ONNX export.")
    parser.add_argument("--smoke", action="store_true", help="Fast CPU smoke test.")
    parser.add_argument("--data-dir", default="./data")
    parser.add_argument("--output-dir", default="./site/public/data")
    parser.add_argument("--ckpt-dir", default="./checkpoints/act2")
    parser.add_argument("--epochs-normal", type=int, default=None)
    parser.add_argument("--epochs-looped", type=int, default=None)
    parser.add_argument("--train-count", type=int, default=None)
    parser.add_argument("--test-count", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--channels", type=int, default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True

    cfg = Act2Config(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        seed=args.seed,
        device=args.device,
        amp=not args.no_amp,
    )
    if args.smoke:
        cfg.channels = args.channels or 32
        cfg.train_count_per_size = args.train_count or 120
        cfg.test_count_per_size = args.test_count or 24
        cfg.test_sizes = [9, 13, 19, 25]
        cfg.eval_loop_budgets = [4, 8, 12, 16, 24, 32]
        cfg.epochs_normal = args.epochs_normal or 2
        cfg.epochs_looped = args.epochs_looped or 2
        cfg.batch_size = args.batch_size or 32
        sample_sizes = [13, 19]
        sample_max_steps = 32
        run_status = "smoke"
    else:
        cfg.channels = args.channels or 64
        cfg.train_count_per_size = args.train_count or 8000
        cfg.test_count_per_size = args.test_count or 200
        cfg.test_sizes = [9, 13, 19, 25, 31]
        cfg.eval_loop_budgets = [4, 8, 12, 16, 20, 28, 40, 60, 80, 100]
        cfg.epochs_normal = args.epochs_normal or 40
        cfg.epochs_looped = args.epochs_looped or 60
        cfg.batch_size = args.batch_size or 256
        sample_sizes = [13, 19, 25]
        sample_max_steps = 60
        run_status = "gpu_trained" if torch.cuda.is_available() else "cpu_trained"

    device = resolve_device(cfg.device)
    hw_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"Act 2 starting | smoke={args.smoke} | batch={cfg.batch_size} | device={device} ({hw_name})")

    # Generate train sets (9x9 and 13x13) and OOD test sets
    train_loaders: dict[int, DataLoader] = {}
    for sz in cfg.train_sizes:
        inps, tgts, plens = generate_maze_split(
            sz, cfg.train_count_per_size, seed=cfg.seed + sz, cache_dir=cfg.data_dir, split_name="train"
        )
        print(f"  train {sz}x{sz}: n={len(inps)}, mean_path_len={plens.mean():.1f}, max={plens.max()}")
        train_loaders[sz] = DataLoader(MazeDataset(inps, tgts, plens), batch_size=cfg.batch_size, shuffle=True)

    test_arrays: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    test_loaders: dict[int, DataLoader] = {}
    for sz in cfg.test_sizes:
        inps, tgts, plens = generate_maze_split(
            sz, cfg.test_count_per_size, seed=cfg.seed + 1000 + sz, cache_dir=cfg.data_dir, split_name="test"
        )
        print(f"  test  {sz}x{sz}: n={len(inps)}, mean_path_len={plens.mean():.1f}, max={plens.max()}")
        test_arrays[sz] = (inps, tgts, plens)
        test_loaders[sz] = DataLoader(MazeDataset(inps, tgts, plens), batch_size=min(cfg.batch_size, 64), shuffle=False)

    out_dir = Path(cfg.output_dir)
    ckpt_dir = Path(args.ckpt_dir) if not args.smoke else None

    model_specs = [
        ("maze_cnn_normal", "Deep Normal CNN (20×)", False, cfg.epochs_normal),
        ("maze_cnn_looped", "Looped Recall CNN (1×T)", True, cfg.epochs_looped),
        ("maze_vit_looped", "Looped ViT (1×T)", True, cfg.epochs_looped),
    ]

    trained_models: dict[str, nn.Module] = {}
    model_records: list[dict[str, Any]] = []

    for mid, label, is_looped, epochs in model_specs:
        model = build_act2_model(
            mid,
            channels=cfg.channels,
            num_heads=cfg.num_heads,
            deep_depth=cfg.deep_depth,
            train_steps=cfg.train_steps,
        )
        meta = train_maze_model(
            mid, model, train_loaders, test_loaders[13], cfg, device, epochs, is_looped, save_ckpt_dir=ckpt_dir
        )
        meta["label"] = label
        meta["isLooped"] = is_looped

        # Single-pass multi-budget evaluation across all grid sizes
        ood_results: dict[str, Any] = {}
        for sz in cfg.test_sizes:
            size_key = f"{sz}x{sz}"
            budgets = cfg.eval_loop_budgets if is_looped else [cfg.deep_depth]
            want_res = sz in (13, 25)
            by_budget, res_curve = evaluate_maze_grid_multi_budget(
                model, test_loaders[sz], device, budgets=budgets, return_residuals=want_res
            )
            ood_results[size_key] = {
                "gridSize": sz,
                "meanPathLen": round(float(test_arrays[sz][2].mean()), 1),
                "results": by_budget,
                "relResiduals": res_curve,
            }
            best_b = max(by_budget, key=lambda r: r["exactAcc"])
            print(f"    OOD {size_key}: best exact={best_b['exactAcc']:.3f} f1={best_b['pathF1']:.3f} at T={best_b['steps']}")

        meta["ood"] = ood_results
        model_records.append(meta)
        trained_models[mid] = model

    # Export JSON telemetry
    write_json(
        out_dir / "act2_mazes.json",
        {
            "status": run_status,
            "hardware": hw_name,
            "trainSizes": cfg.train_sizes,
            "testSizes": cfg.test_sizes,
            "trainSteps": cfg.train_steps,
            "evalLoopBudgets": cfg.eval_loop_budgets,
            "models": model_records,
        },
    )
    sample_payload = extract_maze_samples(
        trained_models, test_arrays, device, sample_sizes=sample_sizes, max_steps=sample_max_steps
    )
    write_json(out_dir / "act2_samples.json", sample_payload)

    # Export & verify ONNX models for live in-browser inference
    onnx_dir = out_dir / "onnx"
    onnx_paths = export_maze_models_to_onnx(
        trained_models["maze_cnn_looped"],
        trained_models["maze_cnn_normal"],
        onnx_dir,
        opset_version=17,
    )
    parity = verify_maze_onnx(
        trained_models["maze_cnn_looped"],
        trained_models["maze_cnn_normal"],
        onnx_dir,
        grid_sizes=(9, 13, 21),
        test_steps=8,
    )
    sizes_kb = {k: round(Path(v).stat().st_size / 1024.0, 1) for k, v in onnx_paths.items()}
    print(f"ONNX export verified | sizes(KB)={sizes_kb} | parity={parity}")

    update_meta(
        out_dir,
        {
            "act2Status": run_status,
            "act2Hardware": hw_name,
            "act2OnnxSizesKB": sizes_kb,
            "act2OnnxParity": parity,
        },
    )
    print(f"Wrote Act 2 results & ONNX files to {out_dir}")


if __name__ == "__main__":
    main()
