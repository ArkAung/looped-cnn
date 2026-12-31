# Depth Through Time: Looped Architectures in Vision

An open, reproducible educational project exploring looped architectures in computer vision. This repository compares standard unrolled models with weight-shared looped CNNs and Vision Transformers across natural images (Imagenette at 128×128) and algorithmic spatial reasoning (2D maze solving with out-of-distribution test-time compute scaling).

- **Interactive Explainer (GitHub Pages):** https://arkaung.github.io/looped-cnn/
- **Act 1 Notebook:** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ArkAung/looped-cnn/blob/main/notebooks/01_act1_imagenette.ipynb)
- **Act 2 Notebook:** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ArkAung/looped-cnn/blob/main/notebooks/02_act2_maze_reasoning.ipynb)
- **Ablations Notebook:** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ArkAung/looped-cnn/blob/main/notebooks/03_ablations_and_dynamics.ipynb)

## Project Structure

- `looped_vision/`: Core PyTorch package (`models/`, `data/`, `training/`, `export/`).
- `notebooks/`: Reproducible Colab Pro notebooks (`T4`, `L4`, or `A100`).
- `scripts/`: Experiment CLI runners (`run_act1.py`, `run_act2.py`), verification helper (`verify_site_data.py`), and Kaggle GPU runner (`kaggle_runner.py`).
- `site/`: Interactive explainer built with React, TypeScript, Vite, KaTeX, and `onnxruntime-web`.
- `tests/`: Pytest suite covering forward shapes, FLOPs and parameter counting, maze solvability, progressive loss, and ONNX parity.

## Quick Start (Local)

```bash
pip install -e ".[export,dev]"
pytest -v

# Fast CPU smoke runs
python scripts/run_act1.py --smoke --mode all
python scripts/run_act2.py --smoke

# Preview interactive explainer
cd site && npm install && npm run dev
```

## Full GPU Training (Colab Pro or Kaggle)

```bash
# Act 1: Imagenette (8 main models + 5 ablations)
python scripts/run_act1.py --mode main --epochs 50 --batch-size 128
python scripts/run_act1.py --mode ablations --epochs 50 --batch-size 128

# Act 2: 2D Mazes (OOD scaling + ONNX export)
python scripts/run_act2.py --epochs-normal 40 --epochs-looped 60 --train-count 8000 --test-count 200
```
