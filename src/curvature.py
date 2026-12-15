"""Deterministic float64 Hessian curvature probes via autograd HVP.

Implements:
  - Top Hessian eigenvalue lambda_max(H) via 30-step Lanczos iteration with full
    reorthogonalization (handles indefinite Hessians cleanly without sign confusion).
  - Normalized curvature lambda_max(H) / ||W||_F^2.
  - Hutchinson trace estimator Tr(H) using fixed-seed Rademacher (+/-1) probes.

All probes operate on the smooth, unquantized loss L(w) (`apply_quant=False`) at the
target clean weight point (for `dyadic_ste`, around W_q; for `frozen_weight_noise`,
around W + xi_fixed; for continuous modes, around W), preserving exact autograd
second derivatives in float64 with Barron cross-entropy.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Dict, Optional

import numpy as np
import torch

from src.models import BaseGrokModel


@dataclass(frozen=True)
class CurvatureConfig:
    lanczos_steps: int = 30
    hutchinson_probes: int = 10
    seed: int = 0
    zero_tol: float = 1e-30


def _flatten_tensors(tensors: list[torch.Tensor]) -> torch.Tensor:
    return torch.cat([t.reshape(-1) for t in tensors])


def _unflatten_like(vec: torch.Tensor, templates: list[torch.Tensor]) -> list[torch.Tensor]:
    out: list[torch.Tensor] = []
    offset = 0
    for t in templates:
        n = t.numel()
        out.append(vec[offset : offset + n].view_as(t))
        offset += n
    return out


def compute_hvp_from_grads(
    grads: list[torch.Tensor],
    params: list[torch.Tensor],
    vec_flat: torch.Tensor,
) -> torch.Tensor:
    """Compute Hessian-vector product H @ vec_flat using existing first-order graph `grads`."""
    vec_parts = _unflatten_like(vec_flat, params)
    dot = torch.zeros((), dtype=vec_flat.dtype, device=vec_flat.device)
    for g, v in zip(grads, vec_parts):
        dot = dot + (g * v).sum()
    hv_parts = torch.autograd.grad(
        dot,
        params,
        retain_graph=True,
        allow_unused=False,
    )
    hv_flat = _flatten_tensors([h.detach() for h in hv_parts])
    if not torch.isfinite(hv_flat).all():
        raise FloatingPointError("Non-finite value produced during Hessian-vector product (HVP).")
    return hv_flat


def estimate_hessian_curvature(
    model: BaseGrokModel,
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    cfg: Optional[CurvatureConfig] = None,
    weights: Optional[Dict[str, torch.Tensor]] = None,
) -> dict[str, float | int]:
    """Estimate lambda_max(H), lambda_max(H)/||W||_F^2, and Hutchinson Tr(H) in float64.

    Args:
        model: BaseGrokModel instance.
        train_x: Full-batch training inputs on target device.
        train_y: Full-batch training targets on target device.
        loss_fn: Smooth float64 loss function (e.g., barron_cross_entropy).
        cfg: CurvatureConfig specifying Lanczos steps, Rademacher probes, and RNG seed.
        weights: Optional explicit parameter dict at which to evaluate the smooth Hessian.
            Defaults to `model.named_quantized_weights()`.

    Returns:
        Dictionary of finite curvature diagnostics.
    """
    if cfg is None:
        cfg = CurvatureConfig()

    eval_weights = weights if weights is not None else model.named_quantized_weights()
    clone = model.clone_at_weights(eval_weights)
    clone.eval()
    params = [p for p in clone.parameters() if p.requires_grad]
    if not params:
        raise ValueError("Model has no differentiable parameters for curvature estimation.")

    device = params[0].device
    dtype = params[0].dtype
    if dtype != torch.float64:
        raise TypeError(f"Curvature HVP requires torch.float64 parameters (got {dtype}).")

    total_params = sum(p.numel() for p in params)
    frob_sq = sum(float(p.detach().square().sum().item()) for p in params)
    frob_norm = math.sqrt(frob_sq)

    # Single forward + first-order backward with create_graph=True reused across all HVPs
    logits = clone(train_x, apply_quant=False)
    loss = loss_fn(logits, train_y)
    clean_loss = float(loss.detach().item())
    if not math.isfinite(clean_loss):
        raise FloatingPointError(f"Non-finite loss in curvature probe: {clean_loss}")

    grads_tuple = torch.autograd.grad(loss, params, create_graph=True, allow_unused=False)
    grads = list(grads_tuple)
    grad_norm_sq = sum(float(g.detach().square().sum().item()) for g in grads)
    if not math.isfinite(grad_norm_sq):
        raise FloatingPointError("Non-finite first-order gradient in curvature probe.")

    # Deterministic generator for Lanczos start vector and Hutchinson Rademacher probes
    gen = torch.Generator(device=device)
    gen.manual_seed(int(cfg.seed) & 0x7FFFFFFFFFFFFFFF)

    # ------------------------------------------------------------------
    # 1. Lanczos iteration with full Gram-Schmidt reorthogonalization
    # ------------------------------------------------------------------
    max_steps = min(int(cfg.lanczos_steps), total_params)
    v0 = torch.randn(total_params, dtype=torch.float64, device=device, generator=gen)
    v0_norm = float(torch.linalg.vector_norm(v0).item())
    if v0_norm <= 0.0:
        raise RuntimeError("Degenerate random start vector in Lanczos.")
    v = v0 / v0_norm

    basis: list[torch.Tensor] = [v]
    alphas: list[float] = []
    betas: list[float] = []
    beta_prev = 0.0
    v_prev: Optional[torch.Tensor] = None

    for step_idx in range(max_steps):
        w = compute_hvp_from_grads(grads, params, v)
        if v_prev is not None:
            w = w - beta_prev * v_prev
        alpha = float(torch.dot(v, w).item())
        w = w - alpha * v

        # Full reorthogonalization (twice for classical Gram-Schmidt numerical stability)
        for _ in range(2):
            for q in basis:
                proj = float(torch.dot(q, w).item())
                w = w - proj * q

        alphas.append(alpha)
        beta = float(torch.linalg.vector_norm(w).item())
        if step_idx + 1 == max_steps or beta <= cfg.zero_tol:
            if step_idx + 1 < max_steps:
                # Exact invariant subspace (e.g. zero Hessian at machine underflow)
                break
            break

        betas.append(beta)
        v_prev = v
        beta_prev = beta
        v = w / beta
        basis.append(v)

    k_dim = len(alphas)
    tridiag = np.zeros((k_dim, k_dim), dtype=np.float64)
    for i in range(k_dim):
        tridiag[i, i] = alphas[i]
        if i < len(betas):
            tridiag[i, i + 1] = betas[i]
            tridiag[i + 1, i] = betas[i]

    eigvals, eigvecs = np.linalg.eigh(tridiag)
    lambda_max = float(eigvals[-1])
    lambda_min = float(eigvals[0])
    spectral_norm = float(max(abs(lambda_max), abs(lambda_min)))

    # Residual bound for top Ritz pair: |beta_{k}| * |e_k^T y_max|
    if k_dim > 0 and len(betas) == k_dim - 1:
        # Compute exact residual ||H u_max - lambda_max u_max||_2 for top Ritz vector
        y_max = eigvecs[:, -1]
        u_max = torch.zeros(total_params, dtype=torch.float64, device=device)
        for coeff, q in zip(y_max, basis):
            u_max = u_max + float(coeff) * q
        hu_max = compute_hvp_from_grads(grads, params, u_max)
        lanczos_residual = float(torch.linalg.vector_norm(hu_max - lambda_max * u_max).item())
    else:
        lanczos_residual = 0.0

    # ------------------------------------------------------------------
    # 2. Hutchinson Trace Estimator (fixed-seed Rademacher +/-1 probes)
    # ------------------------------------------------------------------
    n_probes = int(cfg.hutchinson_probes)
    probe_vals: list[float] = []
    for _ in range(n_probes):
        r_bits = torch.randint(0, 2, (total_params,), device=device, generator=gen)
        z = (2.0 * r_bits.to(torch.float64)) - 1.0
        hz = compute_hvp_from_grads(grads, params, z)
        probe_vals.append(float(torch.dot(z, hz).item()))

    probe_arr = np.asarray(probe_vals, dtype=np.float64)
    trace_mean = float(probe_arr.mean())
    trace_se = float(probe_arr.std(ddof=1) / math.sqrt(n_probes)) if n_probes > 1 else 0.0

    # Explicit cleanup of autograd graph references
    del grads, grads_tuple, loss, logits

    norm_sq_safe = frob_sq if frob_sq > 0.0 else float("nan")
    result: dict[str, float | int] = {
        "lambda_max": lambda_max,
        "lambda_min": lambda_min,
        "spectral_norm": spectral_norm,
        "lambda_max_over_norm2": float(lambda_max / norm_sq_safe),
        "lanczos_iters": int(k_dim),
        "lanczos_residual": float(lanczos_residual),
        "hessian_trace": trace_mean,
        "hessian_trace_se": trace_se,
        "hessian_trace_over_norm2": float(trace_mean / norm_sq_safe),
        "hutchinson_probes": n_probes,
        "clean_loss": clean_loss,
        "clean_grad_norm": math.sqrt(grad_norm_sq),
        "frob_norm": frob_norm,
    }
    for k_name, v_val in result.items():
        if isinstance(v_val, float) and not math.isfinite(v_val):
            raise FloatingPointError(f"Non-finite curvature diagnostic {k_name}={v_val}")
    return result
