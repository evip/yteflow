"""Unit tests for DiT-Small, SSFM masked loss, Flow Matching ODE solvers, and EMA."""

from __future__ import annotations

import pytest
import torch

from src.losses.ssfm_loss import SSFMLoss, compute_ssfm_loss, sample_binary_mask
from src.models.dit_small import DiTSmall, dit_small_from_config
from src.models.flow_matching import EMAModel, OptimalTransportFlowMatching
from src.utils.drive_paths import load_config


def test_dit_small_forward_and_backward_pass() -> None:
    cfg = load_config("configs/ssfm_isic2024.yaml")
    model = dit_small_from_config(cfg)
    model.train()

    x = torch.randn(4, 4, 32, 32)
    t = torch.rand(4)
    y = torch.tensor([0, 1, 1, 0], dtype=torch.long)

    out = model(x, t, y)
    assert out.shape == x.shape

    # Zero-init final layer should initially output near-zero velocity
    assert torch.allclose(out, torch.zeros_like(out), atol=1e-6)

    loss = (out - x).pow(2).mean()
    loss.backward()

    # Check gradients flow cleanly across parameters without NaNs
    has_nonzero_grad = False
    for p in model.parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()
            if p.grad.abs().sum().item() > 0:
                has_nonzero_grad = True
    assert has_nonzero_grad


def test_dit_small_cfg_forward() -> None:
    model = DiTSmall(
        input_size=16,
        patch_size=2,
        in_channels=4,
        hidden_size=64,
        depth=2,
        num_heads=4,
        num_classes=2,
        class_dropout_prob=0.1,
    ).eval()
    # Perturb final layer so predictions are non-zero
    torch.nn.init.normal_(model.final_layer.linear.weight, std=0.05)

    x = torch.randn(3, 4, 16, 16)
    t = torch.tensor([0.2, 0.5, 0.8])
    y = torch.tensor([0, 1, 1], dtype=torch.long)

    v_cond = model(x, t, y)
    v_cfg1 = model.forward_with_cfg(x, t, y, cfg_scale=1.0)
    v_cfg2 = model.forward_with_cfg(x, t, y, cfg_scale=2.0)

    assert torch.allclose(v_cond, v_cfg1, atol=1e-5)
    assert v_cfg2.shape == x.shape
    assert torch.isfinite(v_cfg2).all()


@pytest.mark.parametrize("eta", [0.0, 0.5, 0.85, 0.95, 0.98])
def test_ssfm_loss_ablation_ratios(eta: float) -> None:
    torch.manual_seed(0)
    v_pred = torch.randn(8, 4, 32, 32, requires_grad=True)
    v_target = torch.randn(8, 4, 32, 32)

    criterion = SSFMLoss(mask_ratio=eta, mask_mode="spatial", eps=1e-6)
    loss, metrics = criterion(v_pred, v_target)

    assert torch.isfinite(loss)
    assert loss.item() > 0.0
    loss.backward()
    assert v_pred.grad is not None and torch.isfinite(v_pred.grad).all()

    if eta == 0.0:
        expected_mse = (v_pred.detach() - v_target).pow(2).mean()
        assert torch.isclose(loss.detach(), expected_mse, rtol=1e-4)
        assert metrics["unmasked_fraction"] == pytest.approx(1.0)
    else:
        assert abs(metrics["unmasked_fraction"] - (1.0 - eta)) < 0.08


def test_ssfm_spatial_mask_broadcast_and_exact_formula() -> None:
    v_pred = torch.ones(2, 4, 4, 4) * 3.0
    v_target = torch.ones(2, 4, 4, 4) * 1.0
    mask = torch.zeros(2, 1, 4, 4)
    mask[:, :, 0, 0] = 1.0  # Keep 1 spatial cell per sample -> 4 elements per sample

    loss, metrics = compute_ssfm_loss(v_pred, v_target, mask_ratio=0.9, mask=mask, eps=0.0)
    # Squared error at every kept element is (3 - 1)^2 = 4.0
    assert loss.item() == pytest.approx(4.0, rel=1e-5)
    assert metrics["unmasked_fraction"] == pytest.approx(1.0 / 16.0)

    sampled = sample_binary_mask((4, 4, 8, 8), mask_ratio=0.98, device=torch.device("cpu"))
    assert sampled.shape == (4, 4, 8, 8)
    # Every sample must have at least 1 unmasked spatial entry
    assert (sampled.sum(dim=(1, 2, 3)) >= 4.0).all()


@pytest.mark.parametrize("solver", ["euler", "midpoint", "rk4"])
def test_flow_matching_ode_solvers_and_exact_linear_transport(solver: str) -> None:
    # Constant velocity oracle u(x, t, y) = target - x0 must transport x0 -> target exactly!
    x0 = torch.zeros(2, 4, 8, 8)
    target = torch.ones(2, 4, 8, 8) * 2.5

    class _ConstantVelocityModel(torch.nn.Module):
        def __init__(self, vel: torch.Tensor) -> None:
            super().__init__()
            self.register_buffer("vel", vel)

        def forward(self, x: torch.Tensor, t: torch.Tensor, y=None) -> torch.Tensor:
            return self.vel.expand_as(x)

    fm = OptimalTransportFlowMatching(mask_ratio=0.85, stratified_time=True)
    x1_hat = fm.sample_ode(
        model=_ConstantVelocityModel(target - x0),
        shape=tuple(x0.shape),
        num_steps=4,
        solver=solver,
        cfg_scale=1.0,
        device=torch.device("cpu"),
        x0=x0,
    )
    assert torch.allclose(x1_hat, target, atol=1e-5)


def test_flow_matching_with_dit_and_ema() -> None:
    model = DiTSmall(
        input_size=16,
        patch_size=2,
        in_channels=4,
        hidden_size=64,
        depth=2,
        num_heads=4,
        num_classes=2,
        class_dropout_prob=0.1,
    )
    ema = EMAModel(model, decay=0.999)
    fm = OptimalTransportFlowMatching(mask_ratio=0.85, stratified_time=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    x1 = torch.randn(4, 4, 16, 16)
    y = torch.tensor([0, 1, 0, 1], dtype=torch.long)

    optimizer.zero_grad()
    loss, metrics = fm.training_losses(model, x1, y)
    loss.backward()
    optimizer.step()
    ema.update(model)

    assert torch.isfinite(loss)
    assert "full_mse" in metrics

    samples, actual_nfe = fm.sample_with_nfe(
        model=ema.ema_model,
        shape=(2, 4, 16, 16),
        nfe=12,
        solver="rk4",
        y=torch.tensor([1, 1], dtype=torch.long),
        cfg_scale=2.0,
        device=torch.device("cpu"),
    )
    assert samples.shape == (2, 4, 16, 16)
    assert actual_nfe == 12
    assert torch.isfinite(samples).all()
