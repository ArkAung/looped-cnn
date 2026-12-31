"""Evaluation metrics: accuracy, Linear CKA, fixed-point dynamics, and maze exact-match."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader


def linear_cka(x: np.ndarray, y: np.ndarray) -> float:
    """Centered Kernel Alignment (linear kernel) between (N, D1) and (N, D2) representations."""
    xc = x - x.mean(axis=0, keepdims=True)
    yc = y - y.mean(axis=0, keepdims=True)
    num = np.linalg.norm(xc.T @ yc, ord="fro") ** 2
    denom = np.linalg.norm(xc.T @ xc, ord="fro") * np.linalg.norm(yc.T @ yc, ord="fro")
    if denom < 1e-12:
        return 0.0
    return float(np.clip(num / denom, 0.0, 1.0))


@torch.no_grad()
def evaluate_act1_epoch(
    model: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    image_size: int = 128,
) -> tuple[float, float]:
    """Return (val_loss, val_acc) at the model's default step count."""
    from looped_vision.data.imagenette import prepare_imagenette_batch

    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_items = 0

    for x, y in val_loader:
        x = prepare_imagenette_batch(x.to(device, non_blocking=True), training=False, image_size=image_size)
        y = y.to(device, non_blocking=True)
        logits = model(x)
        loss = F.cross_entropy(logits, y)
        bsz = y.shape[0]
        total_loss += float(loss.item()) * bsz
        total_correct += int((logits.argmax(dim=1) == y).sum().item())
        total_items += bsz

    return total_loss / max(total_items, 1), total_correct / max(total_items, 1)


@torch.no_grad()
def extract_act1_dynamics(
    model: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    eval_steps: list[int],
    max_batches: int | None = None,
    image_size: int = 128,
) -> dict[str, Any]:
    """Extract per-step accuracy, fixed-point residuals, cosine-to-final, activation stats, and CKA."""
    from looped_vision.data.imagenette import prepare_imagenette_batch

    model.eval()
    max_t = max(eval_steps)
    is_looped = getattr(model, "mode", "deep") == "looped"
    run_steps = max_t if is_looped else getattr(model, "default_steps", 8)

    correct_per_t: np.ndarray | None = None
    total_items = 0
    res_sum: np.ndarray | None = None
    cos_sum: np.ndarray | None = None
    mean_list: list[np.ndarray] = []
    std_list: list[np.ndarray] = []
    feat_batches: list[np.ndarray] = []

    for b_idx, (x, y) in enumerate(val_loader):
        if max_batches is not None and b_idx >= max_batches:
            break
        x = prepare_imagenette_batch(x.to(device, non_blocking=True), training=False, image_size=image_size)
        y = y.to(device, non_blocking=True)
        _, traj = model(x, steps=run_steps, return_trajectory=True)

        step_logits = traj["step_logits"]  # (T, B, K)
        t_actual = step_logits.shape[0]
        bsz = y.shape[0]

        preds = step_logits.argmax(dim=-1)  # (T, B)
        corr = (preds == y.unsqueeze(0)).sum(dim=1).cpu().numpy()
        if correct_per_t is None:
            correct_per_t = corr.astype(np.float64)
        else:
            correct_per_t += corr

        if "rel_residuals" in traj:
            res_b = traj["rel_residuals"].sum(dim=1).cpu().numpy()
            res_sum = res_b.astype(np.float64) if res_sum is None else res_sum + res_b
        if "cos_to_final" in traj:
            cos_b = traj["cos_to_final"].sum(dim=1).cpu().numpy()
            cos_sum = cos_b.astype(np.float64) if cos_sum is None else cos_sum + cos_b
        if "act_means" in traj:
            mean_list.append(traj["act_means"].cpu().numpy())
            std_list.append(traj["act_stds"].cpu().numpy())
        if "feat_vecs" in traj:
            feat_batches.append(traj["feat_vecs"].cpu().numpy())  # (T, B, C)

        total_items += bsz

    step_accs = (correct_per_t / max(total_items, 1)).tolist() if correct_per_t is not None else []
    rel_residuals = (res_sum / max(total_items, 1)).tolist() if res_sum is not None else []
    cos_to_final = (cos_sum / max(total_items, 1)).tolist() if cos_sum is not None else []
    act_means = np.mean(mean_list, axis=0).tolist() if mean_list else []
    act_stds = np.mean(std_list, axis=0).tolist() if std_list else []

    cka_matrix: list[list[float]] = []
    if feat_batches:
        feats = np.concatenate(feat_batches, axis=1)  # (T, N, C)
        t_len = feats.shape[0]
        # Compute CKA up to min(t_len, 16) for compact JSON
        idx = list(range(t_len))
        mat = np.zeros((len(idx), len(idx)), dtype=np.float32)
        for i, ti in enumerate(idx):
            for j, tj in enumerate(idx):
                if j < i:
                    mat[i, j] = mat[j, i]
                elif i == j:
                    mat[i, j] = 1.0
                else:
                    mat[i, j] = linear_cka(feats[ti], feats[tj])
        cka_matrix = [[round(float(v), 4) for v in row] for row in mat]

    return {
        "steps": list(range(1, len(step_accs) + 1)),
        "stepAccuracies": [round(float(v), 4) for v in step_accs],
        "relResiduals": [round(float(v), 5) for v in rel_residuals],
        "cosToFinal": [round(float(v), 4) for v in cos_to_final],
        "actMeans": [round(float(v), 5) for v in act_means],
        "actStds": [round(float(v), 5) for v in act_stds],
        "ckaMatrix": cka_matrix,
    }


@torch.no_grad()
def evaluate_maze_grid(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    steps: int,
    return_residuals: bool = False,
) -> dict[str, Any]:
    """Evaluate exact-match accuracy and path F1 on a maze test split at a given loop budget."""
    model.eval()
    exact_matches = 0
    total_mazes = 0
    tp = 0
    fp = 0
    fn = 0
    res_accum: np.ndarray | None = None

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        if return_residuals:
            logits, traj = model(x, steps=steps, return_trajectory=True)
            rb = traj["rel_residuals"].sum(dim=1).cpu().numpy()
            res_accum = rb.astype(np.float64) if res_accum is None else res_accum + rb
        else:
            logits = model(x, steps=steps)

        pred = logits.argmax(dim=1)  # (B, H, W)
        # Only score cells inside the maze (wall pixels stay 0 by masking walls to 0)
        open_mask = x[:, 0] > 0.5
        pred_masked = pred * open_mask.long()

        matches = (pred_masked == y).all(dim=(1, 2))
        exact_matches += int(matches.sum().item())
        total_mazes += int(y.shape[0])

        tp += int(((pred_masked == 1) & (y == 1)).sum().item())
        fp += int(((pred_masked == 1) & (y == 0)).sum().item())
        fn += int(((pred_masked == 0) & (y == 1)).sum().item())

    exact_acc = exact_matches / max(total_mazes, 1)
    f1 = (2 * tp) / max(2 * tp + fp + fn, 1)
    out: dict[str, Any] = {
        "exactAcc": round(float(exact_acc), 4),
        "pathF1": round(float(f1), 4),
        "count": total_mazes,
    }
    if return_residuals and res_accum is not None:
        out["relResiduals"] = [round(float(v / max(total_mazes, 1)), 5) for v in res_accum]
    return out


@torch.no_grad()
def evaluate_maze_grid_multi_budget(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    budgets: list[int],
    return_residuals: bool = False,
) -> tuple[list[dict[str, Any]], list[float]]:
    """Evaluate exact-match & path F1 at ALL requested loop budgets in a SINGLE forward pass."""
    model.eval()
    sorted_b = sorted(set(budgets))
    max_b = sorted_b[-1]
    budget_set = set(sorted_b)

    stats: dict[int, list[int]] = {b: [0, 0, 0, 0] for b in sorted_b}  # exact, tp, fp, fn
    total_mazes = 0
    res_accum: np.ndarray | None = None

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        open_mask = x[:, 0] > 0.5
        bsz = int(y.shape[0])
        total_mazes += bsz

        if hasattr(model, "step") and hasattr(model, "stem") and hasattr(model, "head"):
            h = model.stem(x)
            for t in range(1, max_b + 1):
                h_prev = h
                h = model.step(h, x)
                if return_residuals:
                    diff = (h - h_prev).flatten(1).norm(dim=1)
                    denom = h.flatten(1).norm(dim=1).clamp_min(1e-6)
                    rb = (diff / denom).sum().item()
                    if res_accum is None:
                        res_accum = np.zeros((max_b,), dtype=np.float64)
                    res_accum[t - 1] += rb
                if t in budget_set:
                    logits = model.head(h)
                    pred_m = logits.argmax(dim=1) * open_mask.long()
                    st = stats[t]
                    st[0] += int((pred_m == y).all(dim=(1, 2)).sum().item())
                    st[1] += int(((pred_m == 1) & (y == 1)).sum().item())
                    st[2] += int(((pred_m == 1) & (y == 0)).sum().item())
                    st[3] += int(((pred_m == 0) & (y == 1)).sum().item())
        else:
            # Generic fallback (e.g. MazeLoopedViT / fixed-depth MazeDeepCNN)
            _, traj = model(x, steps=max_b, return_trajectory=True)
            step_logits = traj["step_logits"]
            if return_residuals and "rel_residuals" in traj:
                rb_arr = traj["rel_residuals"].sum(dim=1).cpu().numpy()
                res_accum = rb_arr.astype(np.float64) if res_accum is None else res_accum + rb_arr
            t_actual = step_logits.shape[0]
            for b in sorted_b:
                idx = min(b - 1, t_actual - 1)
                pred_m = step_logits[idx].argmax(dim=1) * open_mask.long()
                st = stats[b]
                st[0] += int((pred_m == y).all(dim=(1, 2)).sum().item())
                st[1] += int(((pred_m == 1) & (y == 1)).sum().item())
                st[2] += int(((pred_m == 1) & (y == 0)).sum().item())
                st[3] += int(((pred_m == 0) & (y == 1)).sum().item())

    results = []
    for b in sorted_b:
        exact, tp, fp, fn = stats[b]
        results.append(
            {
                "steps": b,
                "exactAcc": round(float(exact / max(total_mazes, 1)), 4),
                "pathF1": round(float((2 * tp) / max(2 * tp + fp + fn, 1)), 4),
                "count": total_mazes,
            }
        )
    res_curve = (
        [round(float(v / max(total_mazes, 1)), 5) for v in res_accum]
        if (return_residuals and res_accum is not None)
        else []
    )
    return results, res_curve
