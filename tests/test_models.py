"""Unit tests for Act 1 & Act 2 models, param/FLOPs accounting, and progressive losses."""

import torch

from looped_vision.models.registry import (
    ACT1_ABLATION_MODELS,
    ACT1_MAIN_MODELS,
    build_act1_model,
    build_act2_model,
    count_params,
    estimate_flops,
)
from looped_vision.training.losses import act1_progressive_loss, maze_progressive_recall_step
from looped_vision.training.metrics import linear_cka
import numpy as np


def test_act1_main_models_forward_and_trajectory():
    x = torch.randn(2, 3, 128, 128)
    for spec in ACT1_MAIN_MODELS:
        model = build_act1_model(spec["id"], num_classes=10, dim=96, num_heads=4, steps=4)
        model.eval()
        with torch.no_grad():
            logits = model(x)
            assert logits.shape == (2, 10), f"{spec['id']} bad logits shape {logits.shape}"
            out, traj = model(x, steps=None, return_trajectory=True)
            assert out.shape == (2, 10)
            assert "step_logits" in traj
            assert "rel_residuals" in traj
        p = count_params(model)
        f = estimate_flops(model, (1, 3, 128, 128))
        assert p > 0 and f > 0


def test_looped_vs_deep_param_and_flop_relationship():
    shallow = build_act1_model("iso_cnn_shallow", dim=96, steps=4)
    deep = build_act1_model("iso_cnn_deep", dim=96, steps=4)
    looped = build_act1_model("iso_cnn_looped_1x8", dim=96, steps=4)

    assert count_params(looped) < count_params(deep) * 0.6
    # Looped can extrapolate beyond training steps at inference time
    x = torch.randn(1, 3, 128, 128)
    _, traj = looped(x, steps=7, return_trajectory=True)
    assert traj["step_logits"].shape == (7, 1, 10)
    assert estimate_flops(looped, (1, 3, 128, 128), steps=8) > estimate_flops(
        looped, (1, 3, 128, 128), steps=4
    )
    assert count_params(shallow) < count_params(deep)


def test_act1_ablation_models_and_progressive_loss():
    x = torch.randn(2, 3, 128, 128)
    y = torch.tensor([0, 3])
    for spec in ACT1_ABLATION_MODELS:
        model = build_act1_model(spec["id"], dim=96, steps=4)
        _, traj = model(x, return_trajectory=True)
        loss = act1_progressive_loss(traj["step_logits"], y)
        assert torch.isfinite(loss)
        loss.backward()


def test_act2_maze_models_arbitrary_grid_sizes():
    for mid in ("maze_cnn_normal", "maze_cnn_looped", "maze_vit_looped"):
        model = build_act2_model(mid, channels=32, num_heads=4, deep_depth=6, train_steps=6)
        for sz in (9, 13, 21):
            x = torch.rand(2, 3, sz, sz)
            out, traj = model(x, steps=6, return_trajectory=True)
            assert out.shape == (2, 2, sz, sz)
            assert traj["rel_residuals"].shape[0] == 6


def test_maze_progressive_recall_step_backward():
    model = build_act2_model("maze_cnn_looped", channels=32, train_steps=6)
    x = torch.rand(2, 3, 13, 13)
    y = torch.randint(0, 2, (2, 13, 13))
    loss = maze_progressive_recall_step(model, x, y, max_iters=6, max_grad_iters=3, prog_weight=1.0)
    assert torch.isfinite(loss)
    loss.backward()


def test_linear_cka_properties():
    rng = np.random.default_rng(0)
    a = rng.standard_normal((40, 16))
    assert abs(linear_cka(a, a) - 1.0) < 1e-5
    assert abs(linear_cka(a, a * 3.5 + 1.2) - 1.0) < 1e-5
    b = rng.standard_normal((40, 16))
    val = linear_cka(a, b)
    assert 0.0 <= val <= 1.0


def test_prepare_imagenette_batch_uint8_and_float():
    from looped_vision.data.imagenette import prepare_imagenette_batch

    raw = torch.randint(0, 256, (4, 3, 144, 144), dtype=torch.uint8)
    out_tr = prepare_imagenette_batch(raw, training=True, image_size=128)
    out_va = prepare_imagenette_batch(raw, training=False, image_size=128)
    assert out_tr.dtype == torch.float32 and out_tr.shape == (4, 3, 128, 128)
    assert out_va.dtype == torch.float32 and out_va.shape == (4, 3, 128, 128)
    assert torch.isfinite(out_tr).all() and torch.isfinite(out_va).all()
    # Floating-point inputs pass through unchanged
    assert prepare_imagenette_batch(out_va) is out_va
