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
  - "hard_threshold_ste" (Causal mechanism control 1): zeroes |w| < 2^{-(k+1)} with STE,
    leaving |w| >= 2^{-(k+1)} continuous float64 (isolates dead-zone sparsity vs. 2-adic lattice).
  - "matched_noise" (Causal mechanism control 2): adds deterministic per-step zero-mean
    uniform noise U(-2^{-(k+1)}, +2^{-(k+1)}) (variance 2^{-2k}/12) in the forward pass
    without lattice rounding or zeroing (isolates STE noise regularization).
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
    "hard_threshold_ste",
    "matched_noise",
    "gaussian_weight_noise",
    "frozen_weight_noise",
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
    allow_fp32: bool = False

    def __post_init__(self) -> None:
        if self.mode not in VALID_QUANT_MODES:
            raise ValueError(f"Unknown quant mode {self.mode!r}; expected one of {VALID_QUANT_MODES}.")
        if self.allow_fp32 and self.mode != "fp64":
            raise ValueError("allow_fp32 is strictly restricted to unquantized mode='fp64' controls.")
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
        elif self.mode == "hard_threshold_ste":
            if self.k is None:
                raise ValueError("hard_threshold_ste requires integer bit-depth k.")
        elif self.mode == "matched_noise":
            if self.k is None:
                raise ValueError("matched_noise requires integer bit-depth k.")
        elif self.mode == "gaussian_weight_noise":
            if self.k is None:
                raise ValueError("gaussian_weight_noise requires integer bit-depth k.")
        elif self.mode == "frozen_weight_noise":
            if self.k is None:
                raise ValueError("frozen_weight_noise requires integer bit-depth k.")


_INT64_SCALAR_CACHE: dict[tuple[torch.device, int], torch.Tensor] = {}


def _cached_int64_scalar(val: int, device: torch.device) -> torch.Tensor:
    key = (device, int(val))
    t = _INT64_SCALAR_CACHE.get(key)
    if t is None:
        t = torch.tensor(int(val), dtype=torch.int64, device=device)
        _INT64_SCALAR_CACHE[key] = t
    return t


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
    k_tensor = _cached_int64_scalar(int(k), w.device)
    neg_k_tensor = _cached_int64_scalar(-int(k), w.device)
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
    shift_up = _cached_int64_scalar(int(m) + 1, w.device)
    shift_down = _cached_int64_scalar(-(int(m) + 1), w.device)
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


def hard_threshold_forward(w: torch.Tensor, k: int) -> torch.Tensor:
    """Zero entries with |w| < 2^{-(k+1)}, leaving |w| >= 2^{-(k+1)} continuous float64."""
    _require_float64(w)
    half_step = math.ldexp(1.0, -(int(k) + 1))
    q = torch.where(w.abs() < half_step, torch.zeros_like(w), w)
    if not torch.isfinite(q).all():
        raise FloatingPointError("Non-finite value produced by hard_threshold_forward.")
    return q


def hard_threshold_ste(w: torch.Tensor, k: int) -> torch.Tensor:
    """Dead-zone hard thresholding |w| < 2^{-(k+1)} -> 0 with Straight-Through Estimator."""
    q = hard_threshold_forward(w.detach(), k=k)
    return w + (q - w).detach()


def matched_noise(
    w: torch.Tensor,
    k: int,
    seed: Optional[int] = None,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Add deterministic zero-mean U(-2^{-(k+1)}, +2^{-(k+1)}) weight noise (var = 2^{-2k}/12).

    Preserves exact STE / identity gradients (d(w + noise)/dw == 1) without lattice rounding
    or dead-zone zeroing, isolating STE quantization-noise regularization.
    """
    _require_float64(w)
    half_step = math.ldexp(1.0, -(int(k) + 1))
    if generator is None and seed is not None:
        generator = torch.Generator(device=w.device)
        generator.manual_seed(int(seed) & 0x7FFFFFFFFFFFFFFF)
    with torch.no_grad():
        if generator is not None:
            u = torch.rand(w.shape, dtype=torch.float64, device=w.device, generator=generator)
        else:
            u = torch.rand(w.shape, dtype=torch.float64, device=w.device)
        noise = (2.0 * u - 1.0) * half_step
    out = w + noise
    if not torch.isfinite(out).all():
        raise FloatingPointError("Non-finite value produced by matched_noise.")
    return out


def sample_uniform_weight_noise(
    shape: torch.Size | tuple[int, ...],
    device: torch.device,
    k: int,
    seed: Optional[int] = None,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Draw deterministic zero-mean U(-2^{-(k+1)}, +2^{-(k+1)}) float64 noise tensor."""
    half_step = math.ldexp(1.0, -(int(k) + 1))
    if generator is None and seed is not None:
        generator = torch.Generator(device=device)
        generator.manual_seed(int(seed) & 0x7FFFFFFFFFFFFFFF)
    with torch.no_grad():
        if generator is not None:
            u = torch.rand(shape, dtype=torch.float64, device=device, generator=generator)
        else:
            u = torch.rand(shape, dtype=torch.float64, device=device)
        noise = (2.0 * u - 1.0) * half_step
    if not torch.isfinite(noise).all():
        raise FloatingPointError("Non-finite value produced by sample_uniform_weight_noise.")
    return noise


def gaussian_weight_noise(
    w: torch.Tensor,
    k: int,
    seed: Optional[int] = None,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Add deterministic zero-mean Gaussian N(0, sigma_k^2 I) weight noise with sigma_k = 2^{-k}/sqrt(12).

    Variance-matched to matched_noise(k) and dyadic_ste(k) rounding error, preserving exact
    identity/STE gradients d(w + noise)/dw == 1.
    """
    _require_float64(w)
    sigma = math.ldexp(1.0, -int(k)) / math.sqrt(12.0)
    if generator is None and seed is not None:
        generator = torch.Generator(device=w.device)
        generator.manual_seed(int(seed) & 0x7FFFFFFFFFFFFFFF)
    with torch.no_grad():
        if generator is not None:
            z = torch.randn(w.shape, dtype=torch.float64, device=w.device, generator=generator)
        else:
            z = torch.randn(w.shape, dtype=torch.float64, device=w.device)
        noise = z * sigma
    out = w + noise
    if not torch.isfinite(out).all():
        raise FloatingPointError("Non-finite value produced by gaussian_weight_noise.")
    return out


def quantize_weight(
    w: torch.Tensor,
    cfg: QuantConfig,
    seed: Optional[int] = None,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Dispatch weight quantization according to cfg."""
    if cfg.mode == "fp64":
        if cfg.allow_fp32 and w.dtype == torch.float32:
            return w
        _require_float64(w)
        return w
    _require_float64(w)
    if cfg.mode == "dyadic_ste":
        assert cfg.k is not None
        return dyadic_ste(w, k=cfg.k, clamp_int_bits=cfg.clamp_int_bits)
    if cfg.mode == "float_mantissa_ste":
        assert cfg.m is not None
        return float_mantissa_ste(w, m=cfg.m)
    if cfg.mode == "float_mantissa_ste_bounded":
        assert cfg.m is not None
        return float_mantissa_ste_bounded(w, m=cfg.m, exp_bits=cfg.exp_bits)
    if cfg.mode == "hard_threshold_ste":
        assert cfg.k is not None
        return hard_threshold_ste(w, k=cfg.k)
    if cfg.mode == "matched_noise":
        assert cfg.k is not None
        return matched_noise(w, k=cfg.k, seed=seed, generator=generator)
    if cfg.mode == "gaussian_weight_noise":
        assert cfg.k is not None
        return gaussian_weight_noise(w, k=cfg.k, seed=seed, generator=generator)
    if cfg.mode == "frozen_weight_noise":
        assert cfg.k is not None
        return w + sample_uniform_weight_noise(w.shape, w.device, k=cfg.k, seed=seed, generator=generator)
    raise ValueError(f"Unsupported quant mode: {cfg.mode!r}")
