# Depth Through Time: Inside Looped Vision Models

An open, reproducible educational project exploring looped architectures in computer vision. This repository opens up the internals of weight-shared Vision Transformers and Convolutional Networks on natural photographs (Imagenette at 128×128) and includes a compact closing experiment on algorithmic 2D maze solving with test-time compute scaling.

- **Interactive Explainer (GitHub Pages):** https://arkaung.github.io/looped-cnn/
- **Act 1 Notebook:** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ArkAung/looped-cnn/blob/main/notebooks/01_act1_imagenette.ipynb)
- **Ablations Notebook:** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ArkAung/looped-cnn/blob/main/notebooks/03_ablations_and_dynamics.ipynb)
- **Act 2 Mazes Notebook:** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ArkAung/looped-cnn/blob/main/notebooks/02_act2_maze_reasoning.ipynb)

## Summary of Tesla T4 GPU Results

All reported numbers were trained on NVIDIA Tesla T4 GPUs with native `float16` mixed precision and evaluated directly from the exported artifacts in `site/public/data/`.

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

### Looping From t = 1 to 24 (Full Validation Sweep, T_train = 8)

| Model | t = 1 | t = 8 | t = 24 | Flips (1 -> 8) | Flips (8 -> 24) |
|---|---:|---:|---:|---:|---:|
| `iso_cnn_looped_1x8` | 77.8% | 84.1% | 71.9% | +390 / -144 | +79 / -556 |
| `vit_looped` | 63.3% | 77.4% | 62.0% | +717 / -162 | +147 / -750 |

Both trained blocks balance recycled state and fresh input recall in their input-injection layer: the looped ConvNeXt CNN places 48.6% of its projection weight norm on fresh stem features `x_0`, and the looped ViT places 44.6% on fresh patch embeddings.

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

## Project Structure

- `looped_vision/`: Core PyTorch package (`models/`, `data/`, `training/`, `export/`).
- `notebooks/`: Reproducible Colab Pro notebooks (`T4`, `L4`, or `A100`).
- `scripts/`: Experiment CLI runners (`run_act1.py`, `run_act1_internals.py`, `run_act2.py`), telemetry verifier (`verify_site_data.py`), and Kaggle 2-GPU runner (`kaggle_runner.py`).
- `site/`: Interactive explainer built with React, TypeScript, Vite, KaTeX, and `onnxruntime-web`.
- `tests/`: Pytest suite covering forward shapes, FLOPs and parameter counting, maze solvability, progressive loss, and ONNX parity.

## Quick Start (Local)

```bash
pip install -e ".[export,dev]"
pytest -v

# Fast CPU smoke runs
python scripts/run_act1.py --smoke --cache-in-ram --mode all
python scripts/run_act1_internals.py --smoke --cache-in-ram
python scripts/run_act2.py --smoke

# Preview interactive explainer
cd site && npm install && npm run dev
```

## Full GPU Training (Colab Pro or Kaggle)

```bash
# Act 1: Imagenette benchmarks and ablations
python scripts/run_act1.py --mode main --epochs 40 --batch-size 128 --cache-in-ram
python scripts/run_act1.py --mode ablations --epochs 40 --batch-size 128 --cache-in-ram

# Act 1 Internals: learned filters, feature channels, ViT attention, and t=1..24 sweep
python scripts/run_act1_internals.py --epochs 40 --batch-size 128 --cache-in-ram

# Act 2: 2D Mazes (OOD scaling + split ONNX export)
python scripts/run_act2.py --epochs-normal 20 --epochs-looped 40 --batch-size 256 --train-count 8000 --test-count 200
```
