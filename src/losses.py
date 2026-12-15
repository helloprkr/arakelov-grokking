"""Exact float64 cross-entropy losses.

Implements Barron, Gnanapragasam, and Tschannen (2026),
"A Fix for Softmax and Cross-Entropy", arXiv:2610.31642v3 (DOI: 10.48550/arXiv.2610.31642),
including the Errata (citing Maaz 2026, arXiv:2610.36427) avoiding softplus(log(s)) NaNs.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _require_float64(
    logits: torch.Tensor,
    name: str = "logits",
    allow_fp32: bool = False,
) -> None:
    if allow_fp32:
        if logits.dtype not in (torch.float64, torch.float32):
            raise TypeError(
                f"{name} must be torch.float64 or torch.float32 (allow_fp32=True) (got {logits.dtype})."
            )
        return
    if logits.dtype != torch.float64:
        raise TypeError(
            f"{name} must be torch.float64 (got {logits.dtype}); silent downgrade is forbidden."
        )


def barron_cross_entropy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    reduction: str = "mean",
    allow_fp32: bool = False,
) -> torch.Tensor:
    """Verbatim Barron et al. (2026, arXiv:2610.31642v3) bug-free hard-target cross-entropy.

    Args:
        logits: Tensor of shape (..., K) in torch.float64 (or torch.float32 ONLY when
            allow_fp32=True for the explicit Softmax Collapse negative control).
        targets: Integer tensor of shape (...) with values in [0, K-1].
        reduction: One of "mean", "sum", or "none".
        allow_fp32: Must remain False everywhere except the explicit --allow-fp32-control ablation.

    Returns:
        Scalar or per-example loss tensor matching logits dtype.
    """
    _require_float64(logits, "logits", allow_fp32=allow_fp32)
    if targets.dtype not in (torch.int64, torch.int32, torch.int16, torch.int8, torch.uint8):
        raise TypeError(f"targets must be an integer tensor (got {targets.dtype}).")
    targets_long = targets.to(torch.long)

    z_t = logits.gather(-1, targets_long.unsqueeze(-1))
    is_t = F.one_hot(targets_long, num_classes=logits.shape[-1]).to(torch.bool)
    shifted = torch.where(is_t, torch.zeros_like(logits), logits - z_t)
    # b >= 0 always; detached so dL/db = 0 avoids argmax subgradient artifacts.
    b = shifted.max(dim=-1, keepdim=True).values.detach()
    exp_others = torch.where(is_t, torch.zeros_like(logits), torch.exp(shifted - b))
    s = exp_others.sum(dim=-1)
    b_sq = b.squeeze(-1)
    loss = b_sq + torch.log1p(s + torch.expm1(-b_sq))

    if reduction == "mean":
        return loss.mean()
    if reduction == "sum":
        return loss.sum()
    if reduction == "none":
        return loss
    raise ValueError(f"Unsupported reduction: {reduction!r}")


def barron_log_softmax(logits: torch.Tensor) -> torch.Tensor:
    """Barron et al. (2026) exact log-softmax in float64 across all classes.

    Computes log_softmax(z)[..., k] = -barron_cross_entropy(z, k) stably for every class k,
    without NaN gradients when non-target logits are masked to -inf or margins are extreme.
    """
    _require_float64(logits, "logits")
    k = logits.shape[-1]
    # Expand last dimension to (..., K_target, K_class):
    # diff[..., t, j] = z[..., j] - z[..., t]
    z_col = logits.unsqueeze(-1)  # (..., K, 1)
    z_row = logits.unsqueeze(-2)  # (..., 1, K)
    eye = torch.eye(k, dtype=torch.bool, device=logits.device)
    is_t = eye.expand(logits.shape[:-1] + (k, k))

    # Avoid (-inf) - (-inf) = NaN on the diagonal by masking before subtraction where needed:
    # For finite targets z_t, z_j - z_t is well-defined; on diagonal we force 0.0.
    safe_z_col = torch.where(torch.isinf(z_col), torch.zeros_like(z_col), z_col)
    diff = z_row - safe_z_col
    shifted = torch.where(is_t, torch.zeros_like(diff), diff)
    b = shifted.max(dim=-1, keepdim=True).values.detach()
    exp_others = torch.where(is_t, torch.zeros_like(diff), torch.exp(shifted - b))
    s = exp_others.sum(dim=-1)
    b_sq = b.squeeze(-1)
    neg_log_p = b_sq + torch.log1p(s + torch.expm1(-b_sq))
    # Restore -inf for any class whose own logit is -inf
    neg_log_p = torch.where(torch.isneginf(logits), torch.full_like(neg_log_p, float("inf")), neg_log_p)
    return -neg_log_p


def barron_margins(
    logits: torch.Tensor,
    targets: torch.Tensor,
    allow_fp32: bool = False,
) -> torch.Tensor:
    """Exact per-example Barron margin m_i = z_{i, t_i} - logsumexp_{j != t_i}(z_{i, j}).

    Satisfies barron_cross_entropy(z, t, reduction="none") == log(1 + exp(-m)) identically
    without overflow or underflow at extreme logits.
    """
    _require_float64(logits, "logits", allow_fp32=allow_fp32)
    if targets.dtype not in (torch.int64, torch.int32, torch.int16, torch.int8, torch.uint8):
        raise TypeError(f"targets must be an integer tensor (got {targets.dtype}).")
    targets_long = targets.to(torch.long)

    z_t = logits.gather(-1, targets_long.unsqueeze(-1))
    is_t = F.one_hot(targets_long, num_classes=logits.shape[-1]).to(torch.bool)
    neg_inf = torch.tensor(float("-inf"), dtype=logits.dtype, device=logits.device)
    diff_others = torch.where(is_t, neg_inf, logits - z_t)
    m_off = diff_others.max(dim=-1, keepdim=True).values
    safe_m_off = torch.where(torch.isneginf(m_off), torch.zeros_like(m_off), m_off)
    exp_shifted = torch.where(is_t, torch.zeros_like(logits), torch.exp(diff_others - safe_m_off))
    lse_shifted = m_off.squeeze(-1) + torch.log(exp_shifted.sum(dim=-1))
    return -lse_shifted


def standard_cross_entropy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    reduction: str = "mean",
    allow_fp32: bool = False,
) -> torch.Tensor:
    """Standard PyTorch F.cross_entropy strictly as an ablation control for Softmax Collapse."""
    _require_float64(logits, "logits", allow_fp32=allow_fp32)
    return F.cross_entropy(logits, targets.to(torch.long), reduction=reduction)
