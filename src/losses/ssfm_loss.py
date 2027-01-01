"""Sparsely Supervised Flow Matching (SSFM) Loss.

Implements:
    x_t = (1 - t) * x_0 + t * x_1
    v_target = x_1 - x_0
    L_SSFM(theta) = E [ || M_eta * (u_theta(x_t, t, y) - (x_1 - x_0)) ||_2^2 / (||M_eta||_1 + eps) ]

where M_eta is a random binary mask with masking probability eta (kept with
probability 1 - eta). When eta = 0.0, L_SSFM reduces exactly to Vanilla Flow Matching.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn


def sample_binary_mask(
    shape: Tuple[int, ...],
    mask_ratio: float,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
    mask_mode: str = "spatial",
    ensure_nonempty: bool = True,
) -> torch.Tensor:
    """Sample binary supervision mask M_eta (0 = masked with prob eta, 1 = kept with prob 1 - eta).

    Args:
        shape: Tensor shape (B, C, H, W).
        mask_ratio: Masking probability eta in [0.0, 1.0).
        device: Target tensor device.
        dtype: Output mask dtype.
        mask_mode:
            - "spatial": mask has spatial dims (B, 1, H, W) broadcast across channels C.
            - "element": independent mask per element (B, C, H, W).
        ensure_nonempty: Guarantee at least 1 unmasked spatial entry per sample when eta < 1.0.

    Returns:
        Binary mask tensor broadcastable to `shape` (actually returned expanded to `shape`
        for exact ||M_eta||_1 normalization across channels).
    """
    if not (0.0 <= mask_ratio < 1.0):
        raise ValueError(f"mask_ratio (eta) must be in [0.0, 1.0), got {mask_ratio}.")

    B, C, H, W = shape
    if mask_ratio == 0.0:
        return torch.ones(shape, device=device, dtype=dtype)

    keep_prob = 1.0 - mask_ratio
    if mask_mode == "spatial":
        base_mask = (torch.rand((B, 1, H, W), device=device) < keep_prob).to(dtype)
        if ensure_nonempty:
            empty_samples = base_mask.view(B, -1).sum(dim=1) == 0
            if empty_samples.any():
                rand_idx = torch.randint(0, H * W, (int(empty_samples.sum().item()),), device=device)
                flat = base_mask.view(B, H * W)
                flat[empty_samples, rand_idx] = 1.0
        return base_mask.expand(B, C, H, W)
    elif mask_mode == "element":
        mask = (torch.rand((B, C, H, W), device=device) < keep_prob).to(dtype)
        if ensure_nonempty:
            empty_samples = mask.view(B, -1).sum(dim=1) == 0
            if empty_samples.any():
                rand_idx = torch.randint(0, C * H * W, (int(empty_samples.sum().item()),), device=device)
                flat = mask.view(B, C * H * W)
                flat[empty_samples, rand_idx] = 1.0
        return mask
    else:
        raise ValueError(f"Unsupported mask_mode: {mask_mode}. Choose 'spatial' or 'element'.")


def compute_ssfm_loss(
    v_pred: torch.Tensor,
    v_target: torch.Tensor,
    mask_ratio: float = 0.85,
    mask: Optional[torch.Tensor] = None,
    mask_mode: str = "spatial",
    eps: float = 1e-6,
    ensure_nonempty: bool = True,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute Sparsely Supervised Flow Matching loss and detached diagnostics."""
    if v_pred.shape != v_target.shape:
        raise ValueError(f"Shape mismatch: v_pred {tuple(v_pred.shape)} vs v_target {tuple(v_target.shape)}.")

    # Compute loss in float32 for numerical precision under bfloat16/float16 AMP
    diff = v_pred.float() - v_target.float()
    sq_err = diff.pow(2)

    if mask is None:
        mask = sample_binary_mask(
            shape=tuple(v_pred.shape),
            mask_ratio=mask_ratio,
            device=v_pred.device,
            dtype=torch.float32,
            mask_mode=mask_mode,
            ensure_nonempty=ensure_nonempty,
        )
    else:
        mask = mask.to(device=v_pred.device, dtype=torch.float32)
        if mask.shape != v_pred.shape:
            mask = mask.expand_as(v_pred)

    reduce_dims = tuple(range(1, v_pred.ndim))
    masked_sq_err = (mask * sq_err).sum(dim=reduce_dims)
    mask_l1 = mask.abs().sum(dim=reduce_dims) + eps
    loss = (masked_sq_err / mask_l1).mean()

    with torch.no_grad():
        metrics = {
            "loss": float(loss.item()),
            "full_mse": float(sq_err.mean().item()),
            "unmasked_fraction": float(mask.mean().item()),
            "mask_ratio": float(mask_ratio),
        }
    return loss, metrics


class SSFMLoss(nn.Module):
    """Module wrapper for Sparsely Supervised Flow Matching loss."""

    def __init__(
        self,
        mask_ratio: float = 0.85,
        mask_mode: str = "spatial",
        eps: float = 1e-6,
        ensure_nonempty: bool = True,
    ) -> None:
        super().__init__()
        if not (0.0 <= mask_ratio < 1.0):
            raise ValueError(f"mask_ratio must be in [0.0, 1.0), got {mask_ratio}.")
        self.mask_ratio = float(mask_ratio)
        self.mask_mode = mask_mode
        self.eps = float(eps)
        self.ensure_nonempty = ensure_nonempty

    def forward(
        self,
        v_pred: torch.Tensor,
        v_target: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        return compute_ssfm_loss(
            v_pred=v_pred,
            v_target=v_target,
            mask_ratio=self.mask_ratio,
            mask=mask,
            mask_mode=self.mask_mode,
            eps=self.eps,
            ensure_nonempty=self.ensure_nonempty,
        )
