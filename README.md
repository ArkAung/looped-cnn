# Depth Through Time: Looped Architectures in Vision

An open, reproducible educational & research project exploring **looped architectures in computer vision** — comparing standard vs. weight-shared CNNs and ViTs across natural images (**Imagenette 128×128**) and algorithmic spatial reasoning (**2D Mazes**, out-of-distribution test-time compute scaling).

- **Interactive Explainer (GitHub Pages):** https://arkaung.github.io/looped-cnn/
- **Act 1 Notebook:** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ArkAung/looped-cnn/blob/main/notebooks/01_act1_imagenette.ipynb)
- **Act 2 Notebook:** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ArkAung/looped-cnn/blob/main/notebooks/02_act2_maze_reasoning.ipynb)
- **Ablations Notebook:** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ArkAung/looped-cnn/blob/main/notebooks/03_ablations_and_dynamics.ipynb)

## Project Structure

- `looped_vision/` — Core PyTorch package (`models/`, `data/`, `training/`, `export/`).
- `notebooks/` — Thin, reproducible Colab Pro notebooks (`T4` / `L4` / `A100`).
- `scripts/` — Experiment CLI runners (`run_act1.py`, `run_act2.py`) and Kaggle GPU kernel runner (`kaggle_runner.py`).
- `site/` — Distill.pub-style interactive explainer (React + TypeScript + Vite + KaTeX + `onnxruntime-web`).
- `tests/` — Pytest suite covering forward shapes, FLOPs/params, maze BFS validity, progressive loss, and ONNX parity.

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
