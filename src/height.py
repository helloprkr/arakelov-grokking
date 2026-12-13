"""Exact Projective and Affine Arakelov L2 Heights.

For any finite nonzero tensor W of dyadic rationals (which includes all finite IEEE-754 floats):
Decompose each nonzero entry x_i = m_odd_i * 2^(e_i) via exact float.as_integer_ratio(),
where m_odd_i is an odd integer and e_i in Z.
With e_min = min_{x_i != 0} e_i and g_odd = gcd({|m_odd_i|}):

    h_Ar(W) = log(||W||_F) - e_min * log(2) - log(g_odd)

This matches log(||W||_F) + log(||W||_2) + sum_{p>2} log(||W||_p) = log(||M||_F / gcd(M))
identically, uses Python arbitrary-precision integers (never overflowing int64 even across
extreme float_mantissa_ste dynamic ranges), and satisfies Product Formula scale invariance
to machine epsilon (~1e-15).
"""

from __future__ import annotations

import math
from typing import Iterable, Mapping, Sequence

import numpy as np
import torch

_LOG2 = math.log(2.0)
_ABS_MASK_U64 = np.uint64(0x7FFFFFFFFFFFFFFF)
_FRAC_MASK_U64 = np.uint64((1 << 52) - 1)
_IMPLICIT_BIT_U64 = np.uint64(1 << 52)
_SHIFT_52_U64 = np.uint64(52)
_ONE_U64 = np.uint64(1)
_ZERO_U64 = np.uint64(0)
_EXP_BIAS_U64 = np.uint64(1023)
_GCD_PREFIX_LEN = 64


def _decompose_nonzero_dyadic(x: float) -> tuple[int, int]:
    """Return (|m_odd|, e) such that |x| == |m_odd| * 2^e with |m_odd| odd and positive."""
    num, den = x.as_integer_ratio()
    # Every finite IEEE-754 float has denominator equal to a power of 2.
    q = den.bit_length() - 1
    if den != (1 << q):
        raise ValueError(f"Non-dyadic denominator {den} encountered for value {x!r}")
    a = abs(num)
    if a == 0:
        raise ValueError("Zero passed to _decompose_nonzero_dyadic")
    tz = (a & -a).bit_length() - 1
    m_odd = a >> tz
    e = tz - q
    return m_odd, e


def _decompose_nonzero_array_np(nz: np.ndarray) -> tuple[int, int]:
    """Bit-exact vectorized IEEE-754 binary64 decomposition returning (e_min, g_odd).

    For every finite nonzero float64 value x:
      - Normal (exp_bits > 0):    |x| = (2^52 + frac) * 2^(exp_bits - 1075)
      - Subnormal (exp_bits == 0): |x| = frac * 2^(-1074)
    Writing |x| = M * 2^e_base with 1 <= M < 2^53, the lowest set bit lsb = M & (-M) is an
    exact power of 2 in {2^0, ..., 2^52}, so converting lsb to float64 recovers tz(M) exactly
    from its IEEE-754 exponent field. Then e = e_base + tz and m_odd = M >> tz.

    `g_odd = gcd({m_odd})` early-exits as soon as g == 1 (typically in 2-5 elements) and falls
    back to compiled C `np.gcd.reduce` if the prefix shares a common odd factor > 1.
    """
    arr = np.ascontiguousarray(nz, dtype=np.float64)
    bits = arr.view(np.uint64) & _ABS_MASK_U64
    exp_bits = bits >> _SHIFT_52_U64
    frac = bits & _FRAC_MASK_U64
    is_normal = exp_bits > _ZERO_U64

    M = np.where(is_normal, frac | _IMPLICIT_BIT_U64, frac)
    e_base = np.where(is_normal, exp_bits.astype(np.int64) - np.int64(1075), np.int64(-1074))

    lsb = M & (~M + _ONE_U64)
    tz_u64 = (lsb.astype(np.float64).view(np.uint64) >> _SHIFT_52_U64) - _EXP_BIAS_U64
    tz = tz_u64.astype(np.int64)

    e_min = int((e_base + tz).min())

    # Early-exit gcd on prefix; avoids shifting the entire array when g_odd hits 1 immediately.
    prefix_n = min(_GCD_PREFIX_LEN, M.size)
    m_odd_prefix = (M[:prefix_n] >> tz_u64[:prefix_n]).astype(np.int64)
    g_odd = 0
    for m_val in m_odd_prefix.tolist():
        g_odd = math.gcd(g_odd, m_val)
        if g_odd == 1:
            return e_min, 1

    if M.size > prefix_n:
        m_odd_rest = (M[prefix_n:] >> tz_u64[prefix_n:]).astype(np.int64)
        g_odd = math.gcd(g_odd, int(np.gcd.reduce(m_odd_rest)))
    return e_min, g_odd


def _stable_log_frobenius_parts_np(nz: np.ndarray, extra_one: bool = False) -> tuple[float, int]:
    """Return (log_scaled_norm, exp2) such that log(||v||_2) == log_scaled_norm + exp2 * log(2).

    Factoring out the exact power-of-2 exponent `e_s` of max(|v_i|) via math.frexp and rescaling
    with exact bit-level np.ldexp(nz, -e_s) achieves zero rounding error on power-of-2 rescalings
    and works without overflow/underflow across the entire float64 range (including subnormals).
    """
    max_abs = float(np.abs(nz).max())
    if extra_one and 1.0 > max_abs:
        max_abs = 1.0
    if max_abs == 0.0:
        raise ValueError("Cannot compute log Frobenius norm of an all-zero tensor.")
    _, e_s = math.frexp(max_abs)  # max_abs == m_s * 2^e_s with m_s in [0.5, 1.0)
    scaled = np.ldexp(nz, -e_s)
    sq_sum = float(np.dot(scaled, scaled))
    if extra_one:
        one_scaled = math.ldexp(1.0, -e_s)
        sq_sum += one_scaled * one_scaled
    return 0.5 * math.log(sq_sum), e_s


def _stable_log_frobenius_parts(values: Sequence[float], extra_one: bool = False) -> tuple[float, int]:
    """Return (log_scaled_norm, exp2) such that log(||v||_2) == log_scaled_norm + exp2 * log(2)."""
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    return _stable_log_frobenius_parts_np(arr, extra_one=extra_one)


def _stable_log_frobenius(values: Sequence[float], extra_one: bool = False) -> float:
    """Compute log(||v||_2) without overflow/underflow across the entire float64 range."""
    log_m, e_s = _stable_log_frobenius_parts(values, extra_one=extra_one)
    return log_m + float(e_s) * _LOG2


def exact_arakelov_height_rational(
    M_int: torch.Tensor | Sequence[int],
    k: int = 0,
) -> float:
    """Exact projective Arakelov L2 height for W = M_int / 2^k via arbitrary-precision int gcd.

    Note: By the Product Formula, h_Ar(M_int / 2^k) = log(||M_int||_F / gcd(M_int)) is
    strictly independent of k. The argument k is validated and accepted for API clarity.
    """
    _ = int(k)
    if isinstance(M_int, torch.Tensor):
        if M_int.is_floating_point():
            raise TypeError(f"M_int must be an integer tensor (got {M_int.dtype}).")
        flat = M_int.detach().cpu().reshape(-1).tolist()
    else:
        flat = [int(v) for v in M_int]

    nonzeros = [abs(int(v)) for v in flat if int(v) != 0]
    if not nonzeros:
        raise ValueError("Projective Arakelov height is undefined for the zero vector.")

    g = 0
    for v in nonzeros:
        g = math.gcd(g, v)
        if g == 1:
            break

    sq_sum = 0
    if g == 1:
        for v in nonzeros:
            sq_sum += v * v
    else:
        for v in nonzeros:
            q = v // g
            sq_sum += q * q

    return 0.5 * math.log(sq_sum)


def _decomposed_height_stats_from_np(
    w_np: np.ndarray,
    M_int: torch.Tensor | None = None,
    k: int | None = None,
    allow_zero: bool = False,
) -> dict[str, float | int | bool]:
    """Internal vectorized exact height decomposition on a flat finite float64 NumPy array."""
    n_params = int(w_np.size)
    nonzeros = w_np[w_np != 0.0]
    n_nonzero = int(nonzeros.size)

    if n_nonzero == 0:
        if not allow_zero:
            raise ValueError("Projective Arakelov height is undefined for an all-zero tensor.")
        return {
            "is_zero": True,
            "n_params": n_params,
            "n_nonzero": 0,
            "k_eff": 0,
            "e_min": 0,
            "log_norm_inf": float("-inf"),
            "log_norm_2": 0.0,
            "log_odd_gcd_corr": 0.0,
            "h_Ar_total": 0.0,
            "h_Ar_bits": 0.0,
            "h_rms_bits": 0.0,
            "h_ar_per_param_bits": 0.0,
            "affine_height": 0.0,
            "affine_height_bits": 0.0,
        }

    e_min, g_odd = _decompose_nonzero_array_np(nonzeros)
    k_eff = -e_min
    log_m_inf, e_s_inf = _stable_log_frobenius_parts_np(nonzeros, extra_one=False)
    log_norm_inf = log_m_inf + float(e_s_inf) * _LOG2
    log_norm_2 = float(k_eff) * _LOG2
    log_odd_gcd_corr = -math.log(g_odd)
    # Cancel integer power-of-2 exponents BEFORE multiplying by log(2) to eliminate float cancellation
    net_pow2 = e_s_inf + k_eff
    h_ar_total = log_m_inf + float(net_pow2) * _LOG2 + log_odd_gcd_corr
    h_ar_bits = (log_m_inf + log_odd_gcd_corr) / _LOG2 + float(net_pow2)

    # Per-parameter RMS height: log2(RMS(W)) + k_eff = log2(||W||_F) - 0.5*log2(N) + k_eff
    half_log_n = 0.5 * math.log(n_params)
    h_rms_bits = (log_m_inf - half_log_n) / _LOG2 + float(net_pow2)
    h_ar_per_param_bits = (log_m_inf + log_odd_gcd_corr - half_log_n) / _LOG2 + float(net_pow2)

    # Affine height h_Ar([1 : W]): appending 1 = 1 * 2^0 forces e_min_aff = min(0, e_min) and g_odd_aff = 1.
    log_m_aff, e_s_aff = _stable_log_frobenius_parts_np(nonzeros, extra_one=True)
    k_eff_aff = max(0, k_eff)
    net_pow2_aff = e_s_aff + k_eff_aff
    affine_height = log_m_aff + float(net_pow2_aff) * _LOG2
    affine_height_bits = log_m_aff / _LOG2 + float(net_pow2_aff)

    if M_int is not None and k is not None:
        h_rat = exact_arakelov_height_rational(M_int, k)
        if abs(h_rat - h_ar_total) > 1e-11:
            raise AssertionError(
                f"Height mismatch between float ratio ({h_ar_total:.15e}) and "
                f"integer rational ({h_rat:.15e}) formulas."
            )

    return {
        "is_zero": False,
        "n_params": n_params,
        "n_nonzero": n_nonzero,
        "k_eff": int(k_eff),
        "e_min": int(e_min),
        "log_norm_inf": float(log_norm_inf),
        "log_norm_2": float(log_norm_2),
        "log_odd_gcd_corr": float(log_odd_gcd_corr),
        "h_Ar_total": float(h_ar_total),
        "h_Ar_bits": float(h_ar_bits),
        "h_rms_bits": float(h_rms_bits),
        "h_ar_per_param_bits": float(h_ar_per_param_bits),
        "affine_height": float(affine_height),
        "affine_height_bits": float(affine_height_bits),
    }


def decomposed_height_stats(
    W: torch.Tensor,
    M_int: torch.Tensor | None = None,
    k: int | None = None,
    allow_zero: bool = False,
) -> dict[str, float | int | bool]:
    """Compute exact projective and affine Arakelov height decomposition for tensor W.

    Uses bit-exact vectorized IEEE-754 binary64 decomposition on W so it works identically for
    dyadic_ste, float_mantissa_ste (arbitrary exponent range), and fp64 weights without
    int64 overflow. If M_int and k are provided, verifies consistency when k is finite.
    """
    if not isinstance(W, torch.Tensor):
        raise TypeError(f"W must be a torch.Tensor (got {type(W)}).")
    if not torch.isfinite(W).all():
        raise ValueError("Non-finite value (NaN or Inf) encountered in weight tensor W.")

    w_np = W.detach().cpu().to(torch.float64).reshape(-1).numpy()
    return _decomposed_height_stats_from_np(w_np, M_int=M_int, k=k, allow_zero=allow_zero)


def network_height_stats(
    named_weights: Mapping[str, torch.Tensor] | Iterable[tuple[str, torch.Tensor]],
    include_per_layer: bool = False,
) -> dict[str, float | int | dict]:
    """Compute primary per-layer and secondary global/affine network Arakelov height stats.

    Primary predictor (H1 & H4):
      - H_layer: sum_l h_Ar(W_l)
      - H_layer_bits: H_layer / log(2)
      - h_layer_mean_per_param_bits: parameter-weighted mean of per-layer h_ar_per_param_bits
      - h_layer_mean_rms_bits: parameter-weighted mean of per-layer h_rms_bits
      - sum_log_norm_inf: sum_l log(||W_l||_F)  (Archimedean-only baseline for H1)
      - sum_log_norm_2: sum_l log(||W_l||_2)

    Secondary diagnostics:
      - H_global / H_global_bits: h_Ar(vec(W)) over concatenated parameters
      - H_affine_layer / H_affine_layer_bits: sum_l h_Ar([1 : W_l])
    """
    items = list(named_weights.items()) if isinstance(named_weights, Mapping) else list(named_weights)
    if not items:
        raise ValueError("named_weights must be non-empty.")

    h_layer = 0.0
    h_affine_layer = 0.0
    sum_log_norm_inf = 0.0
    sum_log_norm_2 = 0.0
    sum_log_odd_gcd = 0.0
    weighted_per_param_bits = 0.0
    weighted_rms_bits = 0.0
    total_params = 0
    total_nonzero = 0
    n_zero_layers = 0
    max_k_eff = None

    per_layer: dict[str, dict[str, float | int | bool]] = {}
    flat_chunks: list[np.ndarray] = []

    for name, w in items:
        if not isinstance(w, torch.Tensor):
            raise TypeError(f"Weight {name!r} must be a torch.Tensor (got {type(w)}).")
        if not torch.isfinite(w).all():
            raise ValueError(f"Non-finite value (NaN or Inf) encountered in weight tensor {name!r}.")
        w_np = w.detach().cpu().to(torch.float64).reshape(-1).numpy()
        stats = _decomposed_height_stats_from_np(w_np, allow_zero=True)
        n_p = int(stats["n_params"])
        total_params += n_p
        total_nonzero += int(stats["n_nonzero"])
        flat_chunks.append(w_np)

        if stats["is_zero"]:
            n_zero_layers += 1
        else:
            h_layer += float(stats["h_Ar_total"])
            h_affine_layer += float(stats["affine_height"])
            sum_log_norm_inf += float(stats["log_norm_inf"])
            sum_log_norm_2 += float(stats["log_norm_2"])
            sum_log_odd_gcd += float(stats["log_odd_gcd_corr"])
            weighted_per_param_bits += float(stats["h_ar_per_param_bits"]) * n_p
            weighted_rms_bits += float(stats["h_rms_bits"]) * n_p
            ke = int(stats["k_eff"])
            max_k_eff = ke if max_k_eff is None else max(max_k_eff, ke)

        if include_per_layer:
            per_layer[name] = stats

    global_vec = np.concatenate(flat_chunks, axis=0)
    global_stats = _decomposed_height_stats_from_np(global_vec, allow_zero=True)

    denom = max(total_params, 1)
    result: dict[str, float | int | dict] = {
        "H_layer": float(h_layer),
        "H_layer_bits": float(h_layer / _LOG2),
        "h_layer_mean_per_param_bits": float(weighted_per_param_bits / denom),
        "h_layer_mean_rms_bits": float(weighted_rms_bits / denom),
        "sum_log_norm_inf": float(sum_log_norm_inf),
        "sum_log_norm_2": float(sum_log_norm_2),
        "sum_log_odd_gcd_corr": float(sum_log_odd_gcd),
        "H_affine_layer": float(h_affine_layer),
        "H_affine_layer_bits": float(h_affine_layer / _LOG2),
        "H_global": float(global_stats["h_Ar_total"]),
        "H_global_bits": float(global_stats["h_Ar_bits"]),
        "global_log_norm_inf": float(global_stats["log_norm_inf"]),
        "global_log_norm_2": float(global_stats["log_norm_2"]),
        "global_k_eff": int(global_stats["k_eff"]),
        "max_layer_k_eff": int(max_k_eff) if max_k_eff is not None else 0,
        "total_params": int(total_params),
        "total_nonzero": int(total_nonzero),
        "nonzero_frac": float(total_nonzero / denom),
        "n_layers": len(items),
        "n_zero_layers": int(n_zero_layers),
    }
    if include_per_layer:
        result["per_layer"] = per_layer
    return result
