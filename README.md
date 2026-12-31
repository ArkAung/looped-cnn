# Depth Through Time: Inside Looped Vision Models

An open, reproducible interactive field guide opening up the learned weights, evolving activations, attention arcs, and failure modes of weight-shared Vision Transformers and Convolutional Networks on natural photographs (Imagenette at 128×128), plus a compact closing case study on algorithmic 2D maze solving.

- **Interactive Field Guide (GitHub Pages):** https://arkaung.github.io/looped-cnn/
- **Act 1 Notebook:** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ArkAung/looped-cnn/blob/main/notebooks/01_act1_imagenette.ipynb)
- **Ablations Notebook:** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ArkAung/looped-cnn/blob/main/notebooks/03_ablations_and_dynamics.ipynb)
- **Act 2 Mazes Notebook:** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ArkAung/looped-cnn/blob/main/notebooks/02_act2_maze_reasoning.ipynb)

## Summary of Tesla T4 GPU Results

All experiments were trained on NVIDIA Tesla T4 GPUs with native `float16` mixed precision. Every chart, live WebAssembly intervention, and metric on the site reads directly from the exported artifacts in `site/public/data/`.

### Imagenette Benchmarks (128×128, 40 epochs)

| Model | Family | Params | FLOPs | Best Val Acc |
|---|---|---:|---:|---:|
| `iso_cnn_shallow` | Isotropic ConvNeXt CNN | 0.73M | 0.65G | 83.5% |
| `iso_cnn_deep` | Isotropic ConvNeXt CNN | 2.92M | 1.76G | 84.4% |
| `iso_cnn_looped_1x8` | Isotropic ConvNeXt CNN | 0.81M | 1.76G | 84.1% |
| `iso_cnn_looped_2x4` | Isotropic ConvNeXt CNN | 1.11M | 1.76G | 84.3% |
| `pyr_resnet_normal` | Pyramidal ResNet | 6.58M | 1.93G | 80.5% |
| `pyr_resnet_looped` | Pyramidal ResNet | 2.10M | 2.13G | 80.0% |
| `vit_deep` | Isotropic ViT | 3.01M | 1.93G | 79.5% |
| `vit_looped` | Isotropic ViT | 0.48M | 2.23G | 77.4% |

Note on stem budgets: `iso_cnn_looped_1x8` places 62.3% of its parameters inside its 3-layer strided stem, whereas `vit_looped` places 7.6% inside its 8×8 patch embedding. On `iso_cnn_deep`, full-validation per-layer accuracy climbs steadily from 37.1% at layer 1 to 84.4% at layer 8 (`[37.1, 43.6, 50.2, 57.4, 63.1, 71.7, 76.6, 84.4]`), while the looped CNN already starts at 77.8% on iteration 1.

### The Fixed-Point Illusion and Stabilized Recall Fix (t = 1 to 24, T_train = 8)

Standard looped blocks concatenate unnormalized `[h, x_0]` inside input injection. Across iterations, `‖h_t‖_2` grows linearly while `‖Δh_t‖_2` stays nearly constant. That makes the relative residual `‖Δh_t‖ / ‖h_t‖` fall like `1/t` (resembling fixed-point convergence) while drowning out fresh `x_0` image recall. Adding pre-normalized recall (`[LN(h), LN(x_0)]`) and Bansal-style detached random warm-up keeps `x_0` balanced and cuts extrapolation drop by 6.7×:

| Model | t = 1 | t = 8 | t = 24 | Drop (8 → 24) | `‖h‖` (1 → 8 → 24) | Effective `x_0` Share |
|---|---:|---:|---:|---:|---|---|
| `iso_cnn_looped_1x8` | 77.8% | 84.1% | 72.0% | -12.1 pts | 65.1 → 194.7 → 548.9 | 51.6% → 25.0% → 10.6% |
| `iso_cnn_looped_stabilized` | 76.1% | 82.5% | 80.7% | **-1.8 pts** | stabilized | **56.1% → 46.7% → 46.3%** |
| `vit_looped` | 63.6% | 77.4% | 60.8% | -16.6 pts | 247.5 → 480.6 → 1067.9 | 47.0% → 36.2% → 22.9% |

Flips between `t = 1` and `t = 8`: `iso_cnn_looped_1x8` fixed 390 early mistakes and broke 143; `vit_looped` fixed 699 early mistakes and broke 156.

### Ablation Suite (Isotropic ConvNeXt CNN, 40 epochs)

| Variant | Step 4 Acc | Step 8 Acc | Best Val Acc |
|---|---:|---:|---:|
| `abl_baseline_ln_inj_prog` | 84.2% | 85.2% | 84.1% |
| `abl_batchnorm_trap` | 73.0% | 79.8% | 81.5% |
| `abl_no_input_injection` | 84.4% | 85.3% | 83.6% |
| `abl_final_loss_only` | 67.4% | 85.6% | 83.8% |
| `abl_step_embed` | 83.3% | 84.9% | 84.1% |

### Closing Case Study: 2D Mazes (T_train = 20, 200 Test Mazes per Size)

| Model | Params | 13×13 (ID) | 19×19 (OOD) | 25×25 (OOD) | 31×31 (OOD) |
|---|---:|---:|---:|---:|---:|
| `maze_cnn_normal` (fixed 20) | 2.28M | 100.0% | 68.5% | 27.0% | 7.0% |
| `maze_cnn_looped` (peak T) | 133K | 100.0% | 92.5% (T=40) | 66.5% (T=80) | 31.0% (T=100) |
| `maze_vit_looped` (peak T) | 52K | 2.0% | 0.0% | 0.0% | 0.0% |

### Live In-Browser Split ONNX Weights

Both natural-image models (`cnn_stem/step/head.onnx`, `vit_stem/step/head.onnx`, total ~5.2 MB) and maze models export as separate stem, step, and head graphs for live client-side `onnxruntime-web` interventions (occlusion painting, `x_0` recall cut, LayerScale scaling, and mid-loop latent corruption). Verified parity vs. PyTorch: CNN `5.96e-7`, ViT `1.43e-6`, Maze looped `3.78e-5`.

## Project Structure

- `looped_vision/`: Core PyTorch package (`models/`, `data/`, `training/`, `export/` including `act1_onnx.py`).
- `notebooks/`: Reproducible Colab Pro notebooks (`T4`, `L4`, or `A100`).
- `scripts/`: CLI runners (`run_act1.py`, `run_act1_internals.py`, `run_act1_compare.py`, `run_act2.py`), telemetry verifier (`verify_site_data.py`), and Kaggle 2-GPU launcher (`kaggle_runner.py`).
- `site/`: Self-hosted-font interactive monograph built with React, TypeScript, Vite, KaTeX, and `onnxruntime-web`.
- `tests/`: Pytest suite covering shapes, FLOPs, mazes, progressive loss, and ONNX parity (`11/11` passing).

## Quick Start (Local)

```bash
pip install -e ".[export,dev]"
pytest -v

# Fast CPU smoke runs
python scripts/run_act1.py --smoke --cache-in-ram --mode all
python scripts/run_act1_internals.py --smoke --cache-in-ram
python scripts/run_act1_compare.py --smoke --cache-in-ram
python scripts/run_act2.py --smoke

# Preview interactive guide
cd site && npm install && npm run dev
```

## Full GPU Training (Colab Pro or Kaggle)

```bash
python scripts/run_act1.py --mode main --epochs 40 --batch-size 128 --cache-in-ram
python scripts/run_act1.py --mode ablations --epochs 40 --batch-size 128 --cache-in-ram
python scripts/run_act1_internals.py --epochs 40 --batch-size 128 --cache-in-ram
python scripts/run_act1_compare.py --epochs 40 --batch-size 128 --cache-in-ram
python scripts/run_act2.py --epochs-normal 20 --epochs-looped 40 --batch-size 256 --train-count 8000 --test-count 200
```
