"""Optimal Transport Flow Matching (Interpolant, ODE Solvers, and EMA)."""

from __future__ import annotations

import copy
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn

from src.losses.ssfm_loss import SSFMLoss


class EMAModel:
    """Exponential Moving Average (EMA) parameter shadow with decay=0.999."""

    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        if not (0.0 <= decay < 1.0):
            raise ValueError(f"EMA decay must be in [0, 1), got {decay}.")
        self.decay = float(decay)
        self.ema_model = copy.deepcopy(model).eval()
        for param in self.ema_model.parameters():
            param.requires_grad_(False)

    def to(self, device: torch.device) -> "EMAModel":
        self.ema_model.to(device)
        return self

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        d = self.decay
        model_params = dict(model.named_parameters())
        for name, ema_param in self.ema_model.named_parameters():
            src = model_params[name].detach()
            ema_param.mul_(d).add_(src, alpha=1.0 - d)
        model_buffers = dict(model.named_buffers())
        for name, ema_buf in self.ema_model.named_buffers():
            if name in model_buffers:
                ema_buf.copy_(model_buffers[name].detach())

    def state_dict(self) -> Dict[str, Any]:
        return {
            "decay": self.decay,
            "state_dict": self.ema_model.state_dict(),
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.decay = float(state.get("decay", self.decay))
        self.ema_model.load_state_dict(state["state_dict"])


class OptimalTransportFlowMatching:
    """Optimal Transport Flow Matching (linear interpolant + Euler/Midpoint/RK4 ODE solvers)."""

    def __init__(
        self,
        mask_ratio: float = 0.85,
        mask_mode: str = "spatial",
        stratified_time: bool = True,
        eps: float = 1e-6,
    ) -> None:
        self.stratified_time = stratified_time
        self.criterion = SSFMLoss(
            mask_ratio=mask_ratio,
            mask_mode=mask_mode,
            eps=eps,
        )

    def sample_time(self, batch_size: int, device: torch.device) -> torch.Tensor:
        """Sample t ~ U[0, 1] using variance-reduced stratified batch sampling."""
        if self.stratified_time and batch_size > 1:
            u = torch.rand(batch_size, device=device, dtype=torch.float32)
            t = (torch.arange(batch_size, device=device, dtype=torch.float32) + u) / batch_size
            perm = torch.randperm(batch_size, device=device)
            return t[perm]
        return torch.rand(batch_size, device=device, dtype=torch.float32)

    @staticmethod
    def interpolate(
        x0: torch.Tensor,
        x1: torch.Tensor,
        t: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute OT linear path x_t = (1 - t) x_0 + t x_1 and target velocity x_1 - x_0."""
        t_view = t.view(-1, *([1] * (x1.ndim - 1))).to(dtype=x1.dtype, device=x1.device)
        x_t = (1.0 - t_view) * x0 + t_view * x1
        v_target = x1 - x0
        return x_t, v_target

    def training_losses(
        self,
        model: nn.Module,
        x1: torch.Tensor,
        y: Optional[torch.Tensor] = None,
        x0: Optional[torch.Tensor] = None,
        t: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Run one OT Flow Matching forward pass and return SSFM loss + metrics."""
        B = x1.shape[0]
        if x0 is None:
            x0 = torch.randn_like(x1)
        if t is None:
            t = self.sample_time(B, device=x1.device)

        x_t, v_target = self.interpolate(x0, x1, t)
        v_pred = model(x_t, t, y)
        return self.criterion(v_pred, v_target)

    @staticmethod
    def steps_per_nfe(solver: str) -> int:
        solver_l = solver.lower()
        if solver_l == "euler":
            return 1
        if solver_l == "midpoint":
            return 2
        if solver_l == "rk4":
            return 4
        raise ValueError(f"Unsupported ODE solver '{solver}'. Choose 'euler', 'midpoint', or 'rk4'.")

    @staticmethod
    def _eval_velocity(
        model: nn.Module,
        x: torch.Tensor,
        t_scalar: float,
        y: Optional[torch.Tensor],
        cfg_scale: float,
        amp_enabled: bool,
        amp_dtype: torch.dtype,
    ) -> torch.Tensor:
        B = x.shape[0]
        t_batch = torch.full((B,), float(t_scalar), device=x.device, dtype=torch.float32)
        with torch.amp.autocast(
            device_type=x.device.type,
            dtype=amp_dtype,
            enabled=amp_enabled,
        ):
            if y is not None and cfg_scale != 1.0 and hasattr(model, "forward_with_cfg"):
                v = model.forward_with_cfg(x, t_batch, y, cfg_scale=cfg_scale)
            else:
                v = model(x, t_batch, y)
        return v.float()

    @torch.inference_mode()
    def sample_ode(
        self,
        model: nn.Module,
        shape: Tuple[int, ...],
        y: Optional[torch.Tensor] = None,
        num_steps: int = 20,
        solver: str = "rk4",
        cfg_scale: float = 2.0,
        device: Optional[torch.device] = None,
        x0: Optional[torch.Tensor] = None,
        amp_enabled: bool = False,
        amp_dtype: torch.dtype = torch.bfloat16,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        """Integrate dx/dt = u_theta(x, t, y) from t=0 (noise) to t=1 (data/latent)."""
        if num_steps < 1:
            raise ValueError(f"num_steps must be >= 1, got {num_steps}.")

        solver_l = solver.lower()
        if solver_l not in ("euler", "midpoint", "rk4"):
            raise ValueError(f"Unsupported solver '{solver}'. Choose 'euler', 'midpoint', or 'rk4'.")

        if device is None:
            device = next(model.parameters()).device

        was_training = model.training
        model.eval()

        try:
            if x0 is None:
                x = torch.randn(shape, device=device, dtype=torch.float32, generator=generator)
            else:
                x = x0.to(device=device, dtype=torch.float32).clone()

            if y is not None:
                y = y.to(device=device, dtype=torch.long)

            dt = 1.0 / float(num_steps)
            for step in range(num_steps):
                t0 = step * dt
                if solver_l == "euler":
                    k1 = self._eval_velocity(model, x, t0, y, cfg_scale, amp_enabled, amp_dtype)
                    x = x + dt * k1
                elif solver_l == "midpoint":
                    k1 = self._eval_velocity(model, x, t0, y, cfg_scale, amp_enabled, amp_dtype)
                    k2 = self._eval_velocity(
                        model, x + 0.5 * dt * k1, t0 + 0.5 * dt, y, cfg_scale, amp_enabled, amp_dtype
                    )
                    x = x + dt * k2
                elif solver_l == "rk4":
                    k1 = self._eval_velocity(model, x, t0, y, cfg_scale, amp_enabled, amp_dtype)
                    k2 = self._eval_velocity(
                        model, x + 0.5 * dt * k1, t0 + 0.5 * dt, y, cfg_scale, amp_enabled, amp_dtype
                    )
                    k3 = self._eval_velocity(
                        model, x + 0.5 * dt * k2, t0 + 0.5 * dt, y, cfg_scale, amp_enabled, amp_dtype
                    )
                    k4 = self._eval_velocity(
                        model, x + dt * k3, min(1.0, t0 + dt), y, cfg_scale, amp_enabled, amp_dtype
                    )
                    x = x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            return x
        finally:
            if was_training:
                model.train()

    @torch.inference_mode()
    def sample_with_nfe(
        self,
        model: nn.Module,
        shape: Tuple[int, ...],
        nfe: int = 20,
        solver: str = "rk4",
        y: Optional[torch.Tensor] = None,
        cfg_scale: float = 2.0,
        device: Optional[torch.device] = None,
        x0: Optional[torch.Tensor] = None,
        amp_enabled: bool = False,
        amp_dtype: torch.dtype = torch.bfloat16,
        generator: Optional[torch.Generator] = None,
    ) -> Tuple[torch.Tensor, int]:
        """Sample using an NFE (Number of Function Evaluations) budget; returns (samples, actual_nfe)."""
        evals_per_step = self.steps_per_nfe(solver)
        num_steps = max(1, int(round(nfe / evals_per_step)))
        actual_nfe = num_steps * evals_per_step
        samples = self.sample_ode(
            model=model,
            shape=shape,
            y=y,
            num_steps=num_steps,
            solver=solver,
            cfg_scale=cfg_scale,
            device=device,
            x0=x0,
            amp_enabled=amp_enabled,
            amp_dtype=amp_dtype,
            generator=generator,
        )
        return samples, actual_nfe
