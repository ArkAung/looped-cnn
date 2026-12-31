"""Unit tests for dynamic-spatial-size ONNX export and numerical parity."""

from looped_vision.export.onnx_export import export_maze_models_to_onnx, verify_maze_onnx
from looped_vision.models.maze_models import MazeDeepCNN, MazeLoopedCNN


def test_maze_onnx_export_and_dynamic_parity(tmp_path):
    looped = MazeLoopedCNN(channels=16, default_steps=6)
    normal = MazeDeepCNN(channels=16, depth=6)
    paths = export_maze_models_to_onnx(looped, normal, tmp_path, opset_version=17)
    assert len(paths) == 4
    parity = verify_maze_onnx(looped, normal, tmp_path, grid_sizes=(9, 13, 21), test_steps=10, atol=1e-4)
    assert parity["maxDiffLooped"] < 1e-4
    assert parity["maxDiffNormal"] < 1e-4
