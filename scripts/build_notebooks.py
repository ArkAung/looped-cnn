#!/usr/bin/env python3
"""Generate clean, reproducible Colab Pro notebooks for the Looped Vision project."""

from __future__ import annotations

from pathlib import Path
import nbformat as nbf


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip() + "\n")


def code(text: str):
    return nbf.v4.new_code_cell(text.strip() + "\n")


SETUP_CELL = """
import os, subprocess, torch

REPO_URL = "https://github.com/ArkAung/looped-cnn.git"
if not os.path.exists("looped-cnn"):
    subprocess.run(["git", "clone", "--depth", "1", REPO_URL], check=True)
os.chdir("looped-cnn")
subprocess.run(["pip", "install", "-q", "-e", ".[export]"], check=True)

if torch.cuda.is_available():
    gpu = torch.cuda.get_device_name(0)
    mem_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    bf16 = torch.cuda.is_bf16_supported()
    print(f"GPU: {gpu} ({mem_gb:.1f} GB) | bf16={bf16}")
else:
    print("WARNING: No GPU detected. Switch Runtime -> Change runtime type -> L4/A100/T4 GPU.")
"""


def build_act1_notebook() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.cells = [
        md("""
# Act 1: Looped Architectures on Natural Vision (Imagenette 128×128)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ArkAung/looped-cnn/blob/main/notebooks/01_act1_imagenette.ipynb)

This notebook trains and benchmarks **8 vision models** spanning three architectural families under matched parameter / FLOP budgets:
1. **Isotropic ConvNeXt CNN:** Shallow (1 block), Deep (8 distinct blocks), Looped (`1×8`), Looped Cell (`2×4`)
2. **Pyramidal Per-Stage ResNet:** Standard (12 unique blocks) vs. Per-Stage Looped (1 shared block × 4 loops per stage)
3. **Isotropic Vision Transformer (ViT):** Deep (8 distinct blocks) vs. Looped (`1×8`)

Recommended runtime: **Colab Pro L4 (24 GB) or A100 (40 GB)** (~15–25 min total with AMP). Free T4 works with `--batch-size 64`.
"""),
        code(SETUP_CELL),
        md("## 1. Run Act 1 Main Benchmark Suite & Export Telemetry"),
        code("""
# Tune epochs / batch size automatically for GPU class
import torch
mem_gb = torch.cuda.get_device_properties(0).total_memory / 1e9 if torch.cuda.is_available() else 0
batch_size = 128 if mem_gb >= 15 else 64
epochs = 40

!python scripts/run_act1.py \\
    --mode main \\
    --epochs {epochs} \\
    --batch-size {batch_size} \\
    --cache-in-ram \\
    --data-dir ./data \\
    --output-dir ./site/public/data
"""),
        md("## 2. Quick Visual Check: Accuracy vs. Parameters & Anytime Loop Curves"),
        code("""
import json
import matplotlib.pyplot as plt

with open("site/public/data/act1_benchmarks.json") as f:
    data = json.load(f)

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=120)
for m in data["models"]:
    axes[0].scatter(m["params"] / 1e6, m["bestValAcc"] * 100, s=90, label=m["label"])
    axes[0].annotate(m["id"], (m["params"] / 1e6, m["bestValAcc"] * 100), fontsize=7, xytext=(4, 4), textcoords="offset points")
axes[0].set_xlabel("Parameters (M)")
axes[0].set_ylabel("Best Val Accuracy (%)")
axes[0].set_title("Imagenette Accuracy vs. Parameters")
axes[0].grid(alpha=0.25)

for m in data["models"]:
    dyn = m["dynamics"]
    if len(dyn["stepAccuracies"]) > 1:
        axes[1].plot(dyn["steps"], [a * 100 for a in dyn["stepAccuracies"]], marker="o", markersize=3, label=m["label"])
axes[1].axvline(8, color="gray", linestyle="--", linewidth=1, label="T_train = 8")
axes[1].set_xlabel("Iteration / Layer Step t")
axes[1].set_ylabel("Top-1 Accuracy (%)")
axes[1].set_title("Anytime Prediction & Extrapolation")
axes[1].legend(fontsize=7)
axes[1].grid(alpha=0.25)
plt.tight_layout()
plt.show()
"""),
        md("## 3. Optional: Download Exported Artifacts for GitHub Pages"),
        code("""
!zip -r act1_artifacts.zip site/public/data/act1_benchmarks.json site/public/data/act1_samples.json site/public/data/samples/
try:
    from google.colab import files
    files.download("act1_artifacts.zip")
except ImportError:
    print("Saved act1_artifacts.zip locally.")
"""),
    ]
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nb.metadata["accelerator"] = "GPU"
    return nb


def build_act2_notebook() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.cells = [
        md("""
# Act 2: Visual Reasoning & Test-Time Compute Scaling (2D Mazes)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ArkAung/looped-cnn/blob/main/notebooks/02_act2_maze_reasoning.ipynb)

This notebook reproduces the centerpiece **test-time compute scaling** experiment inspired by *Deep Thinking* (Schwarzschild et al., 2021; Bansal et al., 2022):
- **Train** on small mazes (`9×9` and `13×13`) with `T_train = 20` iterations using **progressive recall loss**.
- **Test out-of-distribution** on larger mazes (`19×19`, `25×25`, `31×31`) while dialing test-time loop budget `T_test` from `4` to `100`!
- **Export ONNX weights** (`stem`, `step`, `head`, and `normal`) for live in-browser inference on GitHub Pages.

Recommended runtime: **Colab Pro L4 / A100** (~12–20 min).
"""),
        code(SETUP_CELL),
        md("## 1. Train Maze Models, Evaluate OOD Scaling & Export ONNX"),
        code("""
!python scripts/run_act2.py \\
    --data-dir ./data \\
    --output-dir ./site/public/data \\
    --epochs-normal 20 \\
    --epochs-looped 40 \\
    --batch-size 256 \\
    --train-count 8000 \\
    --test-count 200
"""),
        md("## 2. Plot OOD Exact-Match Accuracy vs. Test-Time Compute Budget"),
        code("""
import json
import matplotlib.pyplot as plt

with open("site/public/data/act2_mazes.json") as f:
    data = json.load(f)

sizes = [f"{s}x{s}" for s in data["testSizes"]]
fig, axes = plt.subplots(1, len(sizes), figsize=(3.4 * len(sizes), 3.6), sharey=True, dpi=120)
for ax, sz in zip(axes, sizes):
    for m in data["models"]:
        res = m["ood"][sz]["results"]
        xs = [r["steps"] for r in res]
        ys = [r["exactAcc"] * 100 for r in res]
        if len(xs) == 1:
            ax.axhline(ys[0], linestyle="--", label=f"{m['label']} (fixed)")
        else:
            ax.plot(xs, ys, marker="o", label=m["label"])
    ax.axvline(data["trainSteps"], color="gray", linestyle=":", linewidth=1)
    ax.set_title(f"Maze {sz}")
    ax.set_xlabel("Test-time steps T")
    ax.grid(alpha=0.25)
axes[0].set_ylabel("Exact-Match Accuracy (%)")
axes[-1].legend(fontsize=7, loc="lower right")
plt.tight_layout()
plt.show()
"""),
        md("## 3. Optional: Download Artifacts & ONNX Weights"),
        code("""
!zip -r act2_artifacts.zip site/public/data/act2_mazes.json site/public/data/act2_samples.json site/public/data/onnx/
try:
    from google.colab import files
    files.download("act2_artifacts.zip")
except ImportError:
    print("Saved act2_artifacts.zip locally.")
"""),
    ]
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nb.metadata["accelerator"] = "GPU"
    return nb


def build_ablations_notebook() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.cells = [
        md("""
# Act 1 Ablations: Making Looped CNNs Actually Work

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ArkAung/looped-cnn/blob/main/notebooks/03_ablations_and_dynamics.ipynb)

Naively looping a standard CNN often fails. This notebook isolates **four critical engineering decisions** on Imagenette:
1. **The BatchNorm Trap:** Shared `BatchNorm2d` vs. `LayerNorm2d` (with per-step activation mean/std drift!)
2. **Input Injection (`x₀` Recall):** Feeding stem features into every iteration vs. pure Markovian recurrence
3. **Progressive Supervision:** Supervising intermediate iterations vs. final-step loss only
4. **Learned Step Embeddings:** Iteration-index conditioning vs. autonomous time-invariant dynamics (and how it affects `T > T_train` extrapolation)
"""),
        code(SETUP_CELL),
        md("## 1. Run Ablation Suite"),
        code("""
!python scripts/run_act1.py \\
    --mode ablations \\
    --epochs 40 \\
    --batch-size 128 \\
    --cache-in-ram \\
    --data-dir ./data \\
    --output-dir ./site/public/data
"""),
        md("## 2. Visualize Ablation Takeaways"),
        code("""
import json
import matplotlib.pyplot as plt

with open("site/public/data/act1_ablations.json") as f:
    data = json.load(f)

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=120)
for m in data["ablations"]:
    d = m["dynamics"]
    axes[0].plot(d["steps"], [a * 100 for a in d["stepAccuracies"]], marker="o", markersize=3, label=m["label"])
    if d["actStds"]:
        axes[1].plot(d["steps"], d["actStds"], marker="s", markersize=3, label=m["label"])

axes[0].axvline(8, color="gray", linestyle="--", linewidth=1)
axes[0].set_xlabel("Loop Step t")
axes[0].set_ylabel("Validation Accuracy (%)")
axes[0].set_title("Anytime Accuracy & Extrapolation (Ablations)")
axes[0].legend(fontsize=7)
axes[0].grid(alpha=0.25)

axes[1].set_xlabel("Loop Step t")
axes[1].set_ylabel("Activation Std Dev")
axes[1].set_title("Latent Scale Stability Across Iterations")
axes[1].legend(fontsize=7)
axes[1].grid(alpha=0.25)
plt.tight_layout()
plt.show()
"""),
        md("## 3. Optional: Download Ablation JSON"),
        code("""
try:
    from google.colab import files
    files.download("site/public/data/act1_ablations.json")
except ImportError:
    print("Saved site/public/data/act1_ablations.json locally.")
"""),
    ]
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nb.metadata["accelerator"] = "GPU"
    return nb


def main() -> None:
    out = Path("notebooks")
    out.mkdir(parents=True, exist_ok=True)
    nbf.write(build_act1_notebook(), out / "01_act1_imagenette.ipynb")
    nbf.write(build_act2_notebook(), out / "02_act2_maze_reasoning.ipynb")
    nbf.write(build_ablations_notebook(), out / "03_ablations_and_dynamics.ipynb")
    print("Wrote 3 Colab Pro notebooks to notebooks/")


if __name__ == "__main__":
    main()
