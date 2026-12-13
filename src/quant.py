"""Weight-only quantization operators with Straight-Through Estimator (STE) in float64.

Modes:
  - "fp64": exact float64 passthrough (k = inf).
  - "dyadic_ste": fixed-point dyadic grid W_q = round(W * 2^k) / 2^k, hard-capping ||W_q||_2 <= 2^k.
    Optionally clamps to signed I-bit integer range [-2^I, 2^I - 2^-k] for H3a total bit-budget
    matching (B = 1 + I + k; with I = 2, B = 3 + k).
  - "float_mantissa_ste" (H3b): m-bit explicit significand with unbounded dyadic exponent
    (matched local step size 2^-m around |w| ~ 1, unbounded ||W||_2).
  - "float_mantissa_ste_bounded" (H3a): IEEE-style mini-float with 1 sign + E exponent bits
    (default E=4, bias=7) + m explicit mantissa bits (B = 1 + E + m = 5 + m), matched to
    dyadic_ste(k, clamp_int_bits=2) via m = k - 2.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch

VALID_QUANT_MODES = (
    "fp64",
    "dyadic_ste",
    "float_mantissa_ste",
    "float_mantissa_ste_bounded",
)


def matched_h3a_mantissa_bits(k: int, clamp_int_bits: int = 2, exp_bits: int = 4) -> int:
    """Return explicit mantissa bit count m matching total storage bits B.

    Fixed-point signed Q(1+I).k has B = 1 + clamp_int_bits + k bits.
    Mini-float has B = 1 + exp_bits + m bits.
    Thus m = k + clamp_int_bits - exp_bits (for I=2, E=4: m = k - 2).
    """
    m = int(k) + int(clamp_int_bits) - int(exp_bits)
    if m < 0:
        raise ValueError(
            f"Matched H3a mantissa bits m={m} < 0 for k={k}, I={clamp_int_bits}, E={exp_bits}."
        )
    return m


@dataclass(frozen=True)
class QuantConfig:
    mode: str = "fp64"
    k: Optional[int] = None
    m: Optional[int] = None
    clamp_int_bits: Optional[int] = None
    exp_bits: int = 4

    def __post_init__(self) -> None:
        if self.mode not in VALID_QUANT_MODES:
            raise ValueError(f"Unknown quant mode {self.mode!r}; expected one of {VALID_QUANT_MODES}.")
        if self.mode == "dyadic_ste":
            if self.k is None:
                raise ValueError("dyadic_ste requires integer fractional bit-depth k.")
            if self.clamp_int_bits is not None and self.clamp_int_bits < 0:
                raise ValueError("clamp_int_bits must be >= 0.")
        elif self.mode == "float_mantissa_ste":
            if self.m is None or self.m < 0:
                raise ValueError("float_mantissa_ste requires explicit mantissa bits m >= 0.")
        elif self.mode == "float_mantissa_ste_bounded":
            if self.m is None or self.m < 0:
                raise ValueError("float_mantissa_ste_bounded requires explicit mantissa bits m >= 0.")
            if self.exp_bits < 2:
                raise ValueError("float_mantissa_ste_bounded requires exp_bits >= 2.")


def _require_float64(w: torch.Tensor) -> None:
    if w.dtype != torch.float64:
        raise TypeError(f"Weights must be torch.float64 (got {w.dtype}).")


def dyadic_quantize_forward(
    w: torch.Tensor,
    k: int,
    clamp_int_bits: Optional[int] = None,
) -> torch.Tensor:
    """Exact forward quantization onto 2^-k Z (with optional signed fixed-point clamp)."""
    _require_float64(w)
    k_tensor = torch.tensor(int(k), dtype=torch.int64, device=w.device)
    neg_k_tensor = torch.tensor(-int(k), dtype=torch.int64, device=w.device)
    q = torch.ldexp(torch.round(torch.ldexp(w, k_tensor)), neg_k_tensor)
    if clamp_int_bits is not None:
        bound = float(2 ** int(clamp_int_bits))
        step = math.ldexp(1.0, -int(k))
        q = q.clamp(min=-bound, max=bound - step)
    if not torch.isfinite(q).all():
        raise FloatingPointError("Non-finite value produced by dyadic_quantize_forward.")
    return q


def dyadic_ste(
    w: torch.Tensor,
    k: int,
    clamp_int_bits: Optional[int] = None,
) -> torch.Tensor:
    """Fixed-point dyadic quantization with Straight-Through Estimator."""
    q = dyadic_quantize_forward(w.detach(), k=k, clamp_int_bits=clamp_int_bits)
    return w + (q - w).detach()


def float_mantissa_quantize_forward(w: torch.Tensor, m: int) -> torch.Tensor:
    """Quantize to m explicit significand bits (m+1 total significand bits) with unbounded exponent.

    For |w| in [1, 2), grid spacing is 2^-m, matching dyadic_ste(k=m) locally around |w| ~ 1
    while leaving the 2-adic norm ||W||_2 unbounded.
    """
    _require_float64(w)
    if m < 0:
        raise ValueError(f"m must be >= 0 (got {m}).")
    # w == mant * 2^exp with |mant| in [0.5, 1.0) for nonzero w, and (0, 0) for w == 0.
    mant, exp = torch.frexp(w)
    shift_up = torch.tensor(int(m) + 1, dtype=torch.int64, device=w.device)
    shift_down = torch.tensor(-(int(m) + 1), dtype=torch.int64, device=w.device)
    q_mant = torch.ldexp(torch.round(torch.ldexp(mant, shift_up)), shift_down)
    q = torch.ldexp(q_mant, exp.to(torch.int64))
    q = torch.where(w == 0.0, torch.zeros_like(q), q)
    if not torch.isfinite(q).all():
        raise FloatingPointError("Non-finite value produced by float_mantissa_quantize_forward.")
    return q


def float_mantissa_ste(w: torch.Tensor, m: int) -> torch.Tensor:
    """Unbounded-exponent m-bit mantissa quantization with STE (H3b control)."""
    q = float_mantissa_quantize_forward(w.detach(), m=m)
    return w + (q - w).detach()


def float_mantissa_bounded_quantize_forward(
    w: torch.Tensor,
    m: int,
    exp_bits: int = 4,
) -> torch.Tensor:
    """IEEE-style finite mini-float quantization with 1 sign + E exponent + m explicit mantissa bits.

    Uses standard bias = 2^(E-1) - 1:
      - Normal unbiased exponents: e in [e_min, e_max] = [1 - bias, (2^E - 2) - bias]
        (for E=4: bias=7, e in [-6, 7]).
      - Subnormals at exponent e_min with step 2^(e_min - m).
      - Saturated clamp at max finite value (2 - 2^-m) * 2^e_max.
    """
    _require_float64(w)
    if m < 0:
        raise ValueError(f"m must be >= 0 (got {m}).")
    if exp_bits < 2:
        raise ValueError(f"exp_bits must be >= 2 (got {exp_bits}).")

    bias = (1 << (exp_bits - 1)) - 1
    e_min = 1 - bias
    e_max = ((1 << exp_bits) - 2) - bias
    min_normal = math.ldexp(1.0, e_min)
    max_val = math.ldexp(2.0 - math.ldexp(1.0, -m), e_max)

    w_clamped = w.clamp(min=-max_val, max=max_val)
    abs_w = w_clamped.abs()

    # Normal path: m explicit mantissa bits (same as float_mantissa_quantize_forward)
    q_normal = float_mantissa_quantize_forward(w_clamped, m=m)
    # Re-clamp in case rounding a value near max_val carried up to 2^(e_max + 1)
    q_normal = q_normal.clamp(min=-max_val, max=max_val)

    # Subnormal path: fixed grid spacing 2^(e_min - m)
    sub_k = -(e_min - m)  # = m - e_min > 0
    q_sub = dyadic_quantize_forward(w_clamped, k=sub_k, clamp_int_bits=None)

    q = torch.where(abs_w < min_normal, q_sub, q_normal)
    if not torch.isfinite(q).all():
        raise FloatingPointError("Non-finite value produced by float_mantissa_bounded_quantize_forward.")
    return q


def float_mantissa_ste_bounded(w: torch.Tensor, m: int, exp_bits: int = 4) -> torch.Tensor:
    """IEEE-style mini-float quantization with STE (H3a matched total storage bits control)."""
    q = float_mantissa_bounded_quantize_forward(w.detach(), m=m, exp_bits=exp_bits)
    return w + (q - w).detach()


def quantize_weight(w: torch.Tensor, cfg: QuantConfig) -> torch.Tensor:
    """Dispatch weight quantization according to cfg."""
    _require_float64(w)
    if cfg.mode == "fp64":
        return w
    if cfg.mode == "dyadic_ste":
        assert cfg.k is not None
        return dyadic_ste(w, k=cfg.k, clamp_int_bits=cfg.clamp_int_bits)
    if cfg.mode == "float_mantissa_ste":
        assert cfg.m is not None
        return float_mantissa_ste(w, m=cfg.m)
    if cfg.mode == "float_mantissa_ste_bounded":
        assert cfg.m is not None
        return float_mantissa_ste_bounded(w, m=cfg.m, exp_bits=cfg.exp_bits)
    raise ValueError(f"Unsupported quant mode: {cfg.mode!r}")
