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


def test_act1_onnx_export_and_parity(tmp_path):
    from looped_vision.export.act1_onnx import export_act1_models_to_onnx, verify_act1_onnx
    from looped_vision.models.isotropic_cnn import IsotropicCNN
    from looped_vision.models.vit import IsotropicViT

    cnn = IsotropicCNN(num_classes=10, dim=48, mode="looped", steps=4, num_unique_blocks=1, norm_type="ln", use_input_injection=True)
    vit = IsotropicViT(num_classes=10, dim=48, num_heads=4, patch_size=8, mode="looped", steps=4, use_input_injection=True)
    paths = export_act1_models_to_onnx(cnn, vit, tmp_path, image_size=128, opset_version=17)
    assert len(paths) == 6
    parity = verify_act1_onnx(cnn, vit, tmp_path, image_size=128, steps=8, atol=1e-4)
    assert parity["maxDiffCnn"] < 1e-4
    assert parity["maxDiffVit"] < 1e-4

