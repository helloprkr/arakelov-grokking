"""Deterministic float64 SGLD Local Learning Coefficient (LLC) estimator.

Follows Watanabe's Singular Learning Theory and Lau et al. (2025):
  Localized potential: U(w) = beta * N * L_N(w) + (gamma / 2) * ||w - w*||_2^2
  SGLD step (dt = lr / 2):
      w_{t+1} = w_t - (lr / 2) * [beta * N * grad L_B(w_t) + gamma * (w_t - w*)]
                    + sqrt(lr) * eta_t,   eta_t ~ N(0, I)
  Estimator:
      lambda_hat(w*) = N * beta * E_{w ~ p}[L_N(w) - L_N(w*)]

Quantized checkpoint convention (locked in GEMINI.md / CONTEXT.md):
  Never run SGLD through discontinuous round(). Always initialize continuous float64
  SGLD chains at w* = W_q (or W_master for secondary pilot diagnostics) and evaluate
  the smooth, unquantized loss L(w) (`apply_quant=False`) localized around w*.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
import torch
import torch.nn as nn


@dataclass(frozen=True)
class SGLDConfig:
    lr: float = 1e-4
    localization: float = 10.0  # gamma
    beta: Optional[float] = None  # default: 1.0 / log(N)
    num_chains: int = 4
    num_burnin: int = 200
    num_draws: int = 400
    batch_size: Optional[int] = None  # None => full-batch SGLD (lowest variance)
    seed: int = 0
    explosion_threshold: float = 1e6
    strict: bool = True

    def __post_init__(self) -> None:
        if self.num_chains < 4:
            raise ValueError(f"num_chains must be >= 4 per GEMINI.md (got {self.num_chains}).")
        if self.lr <= 0.0:
            raise ValueError(f"lr must be > 0 (got {self.lr}).")
        if self.localization <= 0.0:
            raise ValueError(f"localization (gamma) must be > 0 (got {self.localization}).")
        if self.num_draws < 2:
            raise ValueError(f"num_draws must be >= 2 (got {self.num_draws}).")


def analytical_rrr_rlct(d_out: int, d_in: int, hidden: int, true_rank: int) -> float:
    """Exact analytical RLCT for 2-layer linear reduced-rank regression (Aoyagi & Watanabe 2005, Thm 1).

    Model: Y = A B X + eps, where A in R^{d_out x hidden}, B in R^{hidden x d_in},
    true rank r = rank(A* B*) <= min(d_out, d_in, hidden), Gaussian noise with variance 1
    (loss L_N(w) = 1/(2N) sum ||y_i - A B x_i||_2^2).
    """
    m, k, h, r = int(d_out), int(d_in), int(hidden), int(true_rank)
    if not (0 <= r <= min(m, k, h)):
        raise ValueError(f"true_rank {r} must satisfy 0 <= r <= min({m}, {k}, {h}).")

    smooth_part = 0.5 * r * (m + k - r)
    a = m - r
    b = k - r
    hh = h - r

    if hh == 0 or a == 0 or b == 0:
        res_part = 0.0
    elif a + hh <= b:
        res_part = 0.5 * a * hh
    elif b + hh <= a:
        res_part = 0.5 * b * hh
    elif a + b <= hh:
        res_part = 0.5 * a * b
    else:
        quad = 2 * (a * b + b * hh + hh * a) - (a * a + b * b + hh * hh)
        if (a + b + hh) % 2 == 1:
            quad += 1
        res_part = quad / 8.0

    return float(smooth_part + res_part)


def estimate_llc_from_eval_model(
    eval_model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    loss_fn: Callable[[nn.Module, torch.Tensor, torch.Tensor], torch.Tensor],
    cfg: SGLDConfig,
) -> dict[str, float | int | bool | list[float]]:
    """Run multi-chain deterministic float64 SGLD on `eval_model` around its current weights.

    `eval_model` is copied per chain via parameter tensors (never mutating the caller's model).
    All parameters of `eval_model` MUST be `torch.float64`.
    """
    params = list(eval_model.parameters())
    if not params:
        raise ValueError("eval_model has no parameters.")
    for p in params:
        if p.dtype != torch.float64:
            raise TypeError(f"All parameters must be torch.float64 for SGLD (got {p.dtype}).")

    device = params[0].device
    n_data = int(x.shape[0])
    if n_data < 2:
        raise ValueError(f"Dataset size N must be >= 2 (got {n_data}).")
    beta = float(1.0 / math.log(n_data)) if cfg.beta is None else float(cfg.beta)
    if beta <= 0.0:
        raise ValueError(f"beta must be > 0 (got {beta}).")

    w_star = [p.detach().clone() for p in params]

    # Exact baseline full-dataset loss L_N(w*)
    with torch.no_grad():
        base_loss_t = loss_fn(eval_model, x, y)
        if base_loss_t.dtype != torch.float64:
            raise TypeError(f"loss_fn must return torch.float64 (got {base_loss_t.dtype}).")
        base_loss = float(base_loss_t.item())
    if not math.isfinite(base_loss):
        raise FloatingPointError(f"Non-finite baseline loss {base_loss} at w*.")

    chain_llcs: list[float] = []
    chain_first_half: list[float] = []
    chain_second_half: list[float] = []
    chain_mean_dists: list[float] = []
    chain_mean_deltas: list[float] = []
    exploded = False
    max_observed_delta = 0.0

    half_lr = 0.5 * cfg.lr
    sqrt_lr = math.sqrt(cfg.lr)
    n_beta = float(n_data) * beta

    try:
        for c in range(cfg.num_chains):
            # Reset eval_model parameters cleanly to w*
            with torch.no_grad():
                for p, ws in zip(params, w_star):
                    p.copy_(ws)

            gen = torch.Generator(device=device)
            gen.manual_seed(int(cfg.seed) + 10_007 * c)

            draws_delta: list[float] = []
            draws_dist: list[float] = []
            total_steps = cfg.num_burnin + cfg.num_draws

            for step in range(total_steps):
                if cfg.batch_size is None or cfg.batch_size >= n_data:
                    xb, yb = x, y
                else:
                    idx = torch.randint(0, n_data, (cfg.batch_size,), generator=gen, device=device)
                    xb, yb = x[idx], y[idx]

                eval_model.zero_grad(set_to_none=True)
                loss_t = loss_fn(eval_model, xb, yb)
                if loss_t.dtype != torch.float64:
                    raise TypeError(f"loss_fn must return torch.float64 (got {loss_t.dtype}).")
                loss_val = float(loss_t.detach().item())
                delta = loss_val - base_loss

                if (not math.isfinite(loss_val)) or abs(delta) > cfg.explosion_threshold:
                    exploded = True
                    if cfg.strict:
                        raise RuntimeError(
                            f"SGLD chain {c} exploded at step {step}: "
                            f"loss={loss_val}, base_loss={base_loss}, delta={delta}."
                        )
                    break

                if abs(delta) > max_observed_delta:
                    max_observed_delta = abs(delta)

                if step >= cfg.num_burnin:
                    draws_delta.append(delta)
                    with torch.no_grad():
                        sq_dist = sum(
                            float((p - ws).square().sum().item()) for p, ws in zip(params, w_star)
                        )
                    draws_dist.append(math.sqrt(sq_dist))

                loss_t.backward()

                with torch.no_grad():
                    for p, ws in zip(params, w_star):
                        if p.grad is None:
                            continue
                        if not torch.isfinite(p.grad).all():
                            exploded = True
                            if cfg.strict:
                                raise RuntimeError(
                                    f"Non-finite gradient in SGLD chain {c} at step {step}."
                                )
                            break
                        noise = torch.randn(p.shape, dtype=torch.float64, device=device, generator=gen)
                        # w <- w - (lr/2) * (n*beta*grad + gamma*(w - w*)) + sqrt(lr) * noise
                        p.add_(p.grad, alpha=-half_lr * n_beta)
                        p.add_(p - ws, alpha=-half_lr * cfg.localization)
                        p.add_(noise, alpha=sqrt_lr)

                if exploded:
                    break

            if exploded:
                break

            arr = np.asarray(draws_delta, dtype=np.float64)
            mid = arr.shape[0] // 2
            c_llc = float(n_beta * arr.mean())
            c_h1 = float(n_beta * arr[:mid].mean())
            c_h2 = float(n_beta * arr[mid:].mean())
            chain_llcs.append(c_llc)
            chain_first_half.append(c_h1)
            chain_second_half.append(c_h2)
            chain_mean_deltas.append(float(arr.mean()))
            chain_mean_dists.append(float(np.mean(draws_dist)))
    finally:
        # Always restore eval_model weights to w*
        with torch.no_grad():
            for p, ws in zip(params, w_star):
                p.copy_(ws)

    if exploded or len(chain_llcs) < cfg.num_chains:
        return {
            "llc_mean": float("nan"),
            "llc_std": float("nan"),
            "llc_se": float("nan"),
            "chain_llcs": chain_llcs,
            "first_half_mean": float("nan"),
            "second_half_mean": float("nan"),
            "trace_drift": float("nan"),
            "base_loss": float(base_loss),
            "mean_loss_delta": float("nan"),
            "mean_param_dist": float("nan"),
            "max_observed_delta": float(max_observed_delta),
            "exploded": True,
            "num_chains": int(cfg.num_chains),
            "beta": float(beta),
            "lr": float(cfg.lr),
            "localization": float(cfg.localization),
        }

    llcs_np = np.asarray(chain_llcs, dtype=np.float64)
    llc_mean = float(llcs_np.mean())
    llc_std = float(llcs_np.std(ddof=1))
    llc_se = float(llc_std / math.sqrt(cfg.num_chains))
    h1_mean = float(np.mean(chain_first_half))
    h2_mean = float(np.mean(chain_second_half))
    trace_drift = float(abs(h2_mean - h1_mean) / max(abs(llc_mean), 1e-12))

    return {
        "llc_mean": llc_mean,
        "llc_std": llc_std,
        "llc_se": llc_se,
        "chain_llcs": [float(v) for v in chain_llcs],
        "first_half_mean": h1_mean,
        "second_half_mean": h2_mean,
        "trace_drift": trace_drift,
        "base_loss": float(base_loss),
        "mean_loss_delta": float(np.mean(chain_mean_deltas)),
        "mean_param_dist": float(np.mean(chain_mean_dists)),
        "max_observed_delta": float(max_observed_delta),
        "exploded": False,
        "num_chains": int(cfg.num_chains),
        "beta": float(beta),
        "lr": float(cfg.lr),
        "localization": float(cfg.localization),
    }


def estimate_grok_model_llc(
    model,
    x: torch.Tensor,
    y: torch.Tensor,
    loss_fn_logits: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    cfg: SGLDConfig,
    center: str = "quantized",
) -> dict[str, float | int | bool | list[float]]:
    """Estimate LLC for a BaseGrokModel on smooth unquantized loss around W_q (or W_master).

    Args:
        model: BaseGrokModel instance.
        x, y: Training dataset tensors on the model's device.
        loss_fn_logits: Callable(logits, y) -> scalar float64 loss (e.g., barron_cross_entropy).
        cfg: SGLDConfig.
        center: "quantized" (primary convention, w* = W_q) or "master" (pilot diagnostic, w* = W_master).
    """
    if center == "quantized":
        weights = model.named_quantized_weights()
    elif center == "master":
        weights = model.named_master_weights()
    else:
        raise ValueError(f"center must be 'quantized' or 'master' (got {center!r}).")

    # Cloned fp64 model with apply_quant=False => smooth unquantized loss L(w)
    eval_model = model.clone_at_weights(weights)

    def _loss_fn(m: nn.Module, xb: torch.Tensor, yb: torch.Tensor) -> torch.Tensor:
        logits = m(xb, apply_quant=False)
        return loss_fn_logits(logits, yb)

    stats = estimate_llc_from_eval_model(eval_model, x, y, _loss_fn, cfg)
    stats["center"] = center
    return stats
