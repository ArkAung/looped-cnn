"""Export Act 2 Maze CNN models to compact dynamic-shape ONNX files for onnxruntime-web."""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from looped_vision.models.maze_models import MazeDeepCNN, MazeLoopedCNN


class _LoopedStepWrapper(nn.Module):
    def __init__(self, model: MazeLoopedCNN) -> None:
        super().__init__()
        self.block = model.block

    def forward(self, h: torch.Tensor, x_raw: torch.Tensor) -> torch.Tensor:
        return self.block(h, x_raw)


def _export_single(
    module: nn.Module,
    args: tuple[torch.Tensor, ...],
    output_path: Path,
    input_names: list[str],
    output_names: list[str],
    dynamic_axes: dict[str, dict[int, str]],
    opset_version: int = 17,
) -> None:
    kwargs: dict[str, Any] = {
        "export_params": True,
        "opset_version": opset_version,
        "do_constant_folding": True,
        "input_names": input_names,
        "output_names": output_names,
        "dynamic_axes": dynamic_axes,
    }
    # Use legacy TorchScript exporter on PyTorch 2.6+ so weights stay inline in a single file
    # and opset 17 dynamic_axes work cleanly across onnxruntime-web WASM.
    sig = inspect.signature(torch.onnx.export)
    if "dynamo" in sig.parameters:
        kwargs["dynamo"] = False

    torch.onnx.export(module, args, str(output_path), **kwargs)


def export_maze_models_to_onnx(
    looped_model: MazeLoopedCNN,
    normal_model: MazeDeepCNN,
    output_dir: str | Path,
    opset_version: int = 17,
) -> dict[str, str]:
    """Export split looped model (stem, step, head) + monolithic normal CNN model."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    looped_cpu = looped_model.eval().cpu()
    normal_cpu = normal_model.eval().cpu()

    dummy_x = torch.zeros(1, 3, 13, 13, dtype=torch.float32)
    dummy_h = torch.zeros(1, looped_cpu.channels, 13, 13, dtype=torch.float32)

    paths = {
        "stem": out / "maze_looped_stem.onnx",
        "step": out / "maze_looped_step.onnx",
        "head": out / "maze_looped_head.onnx",
        "normal": out / "maze_normal.onnx",
    }

    _export_single(
        looped_cpu.stem,
        (dummy_x,),
        paths["stem"],
        input_names=["x"],
        output_names=["h"],
        dynamic_axes={"x": {0: "batch", 2: "height", 3: "width"}, "h": {0: "batch", 2: "height", 3: "width"}},
        opset_version=opset_version,
    )
    _export_single(
        _LoopedStepWrapper(looped_cpu),
        (dummy_h, dummy_x),
        paths["step"],
        input_names=["h", "x"],
        output_names=["h_next"],
        dynamic_axes={
            "h": {0: "batch", 2: "height", 3: "width"},
            "x": {0: "batch", 2: "height", 3: "width"},
            "h_next": {0: "batch", 2: "height", 3: "width"},
        },
        opset_version=opset_version,
    )
    _export_single(
        looped_cpu.head,
        (dummy_h,),
        paths["head"],
        input_names=["h"],
        output_names=["logits"],
        dynamic_axes={"h": {0: "batch", 2: "height", 3: "width"}, "logits": {0: "batch", 2: "height", 3: "width"}},
        opset_version=opset_version,
    )
    _export_single(
        normal_cpu,
        (dummy_x,),
        paths["normal"],
        input_names=["x"],
        output_names=["logits"],
        dynamic_axes={"x": {0: "batch", 2: "height", 3: "width"}, "logits": {0: "batch", 2: "height", 3: "width"}},
        opset_version=opset_version,
    )

    return {k: str(v) for k, v in paths.items()}


def verify_maze_onnx(
    looped_model: MazeLoopedCNN,
    normal_model: MazeDeepCNN,
    onnx_dir: str | Path,
    grid_sizes: tuple[int, ...] = (9, 13, 21),
    test_steps: int = 8,
    atol: float = 1e-4,
) -> dict[str, float]:
    """Verify ONNX Runtime numerical parity against PyTorch across multiple spatial grid sizes."""
    import onnxruntime as ort

    d = Path(onnx_dir)
    s_stem = ort.InferenceSession(str(d / "maze_looped_stem.onnx"), providers=["CPUExecutionProvider"])
    s_step = ort.InferenceSession(str(d / "maze_looped_step.onnx"), providers=["CPUExecutionProvider"])
    s_head = ort.InferenceSession(str(d / "maze_looped_head.onnx"), providers=["CPUExecutionProvider"])
    s_norm = ort.InferenceSession(str(d / "maze_normal.onnx"), providers=["CPUExecutionProvider"])

    looped_cpu = looped_model.eval().cpu()
    normal_cpu = normal_model.eval().cpu()

    max_diff_looped = 0.0
    max_diff_normal = 0.0

    for g in grid_sizes:
        x_pt = torch.rand(1, 3, g, g, dtype=torch.float32)
        x_np = x_pt.numpy()

        with torch.no_grad():
            y_loop_pt = looped_cpu(x_pt, steps=test_steps).numpy()
            y_norm_pt = normal_cpu(x_pt).numpy()

        h = s_stem.run(None, {"x": x_np})[0]
        for _ in range(test_steps):
            h = s_step.run(None, {"h": h, "x": x_np})[0]
        y_loop_ort = s_head.run(None, {"h": h})[0]
        y_norm_ort = s_norm.run(None, {"x": x_np})[0]

        max_diff_looped = max(max_diff_looped, float(np.max(np.abs(y_loop_pt - y_loop_ort))))
        max_diff_normal = max(max_diff_normal, float(np.max(np.abs(y_norm_pt - y_norm_ort))))

    if max_diff_looped > atol or max_diff_normal > atol:
        raise AssertionError(
            f"ONNX parity exceeded {atol}: looped={max_diff_looped:.3e}, normal={max_diff_normal:.3e}"
        )

    return {"maxDiffLooped": max_diff_looped, "maxDiffNormal": max_diff_normal}
