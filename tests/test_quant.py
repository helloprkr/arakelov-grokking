"""Red-team tests for weight-only quantization modes (dyadic_ste, H3a, H3b, fp64)."""

from __future__ import annotations

import math

import pytest
import torch

from src.height import decomposed_height_stats
from src.quant import (
    QuantConfig,
    dyadic_ste,
    float_mantissa_ste,
    float_mantissa_ste_bounded,
    matched_h3a_mantissa_bits,
    quantize_weight,
)


@pytest.mark.parametrize("k", [2, 3, 5, 8, 12])
def test_dyadic_ste_hard_caps_2adic_norm_and_exact_ste_grad(k: int) -> None:
    torch.manual_seed(k)
    w = torch.randn(16, 16, dtype=torch.float64, requires_grad=True)
    w_q = dyadic_ste(w, k=k)

    # Strictly lies on 2^-k Z => ||W_q||_2 <= 2^k => k_eff <= k
    stats = decomposed_height_stats(w_q)
    assert stats["k_eff"] <= k, f"Expected k_eff <= {k}, got {stats['k_eff']}"

    # Every entry * 2^k must be an exact integer
    scaled = w_q.detach() * (2.0 ** k)
    assert torch.all(scaled == torch.round(scaled))

    # Exact STE gradient: d(sum(a * w_q))/dw == a
    coeff = torch.randn_like(w)
    (grad,) = torch.autograd.grad((coeff * w_q).sum(), w)
    assert torch.allclose(grad, coeff, atol=1e-15, rtol=0.0)


def test_dyadic_ste_clamped_range_for_h3a() -> None:
    w = torch.tensor([-10.0, -4.0, -0.13, 0.0, 3.99, 10.0], dtype=torch.float64, requires_grad=True)
    k = 5
    w_q = dyadic_ste(w, k=k, clamp_int_bits=2)
    assert float(w_q.min().item()) >= -4.0
    assert float(w_q.max().item()) <= 4.0 - 2.0 ** -k
    assert decomposed_height_stats(w_q)["k_eff"] <= k

    (grad,) = torch.autograd.grad(w_q.sum(), w)
    assert torch.all(grad == 1.0)


def test_h3b_float_mantissa_ste_matched_local_precision_unbounded_2adic() -> None:
    """H3b (m=k): matches local spacing 2^-k on [1, 2) while leaving ||W||_2 unbounded."""
    k = 5
    # Near |w| in [1, 2), step size is 2^-5
    w_unit = torch.tensor([1.0, 1.0 + 2.0 ** -5, 1.5 + 2.0 ** -5, -1.75], dtype=torch.float64)
    assert torch.equal(float_mantissa_ste(w_unit, m=k), w_unit)

    # Tiny weight around 2^-20 keeps 2-adic norm 2^(20 + m) >> 2^k
    w_tiny = torch.tensor([math.ldexp(1.0 + 2.0 ** -k, -20), 1.0], dtype=torch.float64, requires_grad=True)
    w_q = float_mantissa_ste(w_tiny, m=k)
    stats = decomposed_height_stats(w_q)
    assert stats["k_eff"] == 20 + k
    assert stats["k_eff"] > k

    # Exact STE gradient
    coeff = torch.tensor([2.5, -3.25], dtype=torch.float64)
    (grad,) = torch.autograd.grad((coeff * w_q).sum(), w_tiny)
    assert torch.allclose(grad, coeff, atol=1e-15, rtol=0.0)


def test_h3a_bounded_minifloat_bit_matching_and_ste() -> None:
    """H3a: Q3.k (B=3+k) matches E4M(k-2) (B=5+m)."""
    assert matched_h3a_mantissa_bits(3) == 1  # 6-bit: Q3.3 vs E4M1
    assert matched_h3a_mantissa_bits(5) == 3  # 8-bit: Q3.5 vs E4M3
    assert matched_h3a_mantissa_bits(7) == 5  # 10-bit: Q3.7 vs E4M5

    # E4M3: e_min = -6, e_max = 7, max_val = (2 - 1/8) * 128 = 240.0, min_sub = 2^-9
    w = torch.tensor(
        [0.0, math.ldexp(1.0, -9), math.ldexp(1.0, -6), 1.375, 500.0, -500.0],
        dtype=torch.float64,
        requires_grad=True,
    )
    w_q = float_mantissa_ste_bounded(w, m=3, exp_bits=4)
    expected = torch.tensor(
        [0.0, math.ldexp(1.0, -9), math.ldexp(1.0, -6), 1.375, 240.0, -240.0],
        dtype=torch.float64,
    )
    assert torch.equal(w_q.detach(), expected)

    # Subnormal allows k_eff = 9 > k = 5 at identical 8-bit total storage
    assert decomposed_height_stats(w_q)["k_eff"] == 9

    (grad,) = torch.autograd.grad(w_q.sum(), w)
    assert torch.all(grad == 1.0)


def test_fp64_passthrough_and_dtype_guard() -> None:
    w = torch.randn(8, dtype=torch.float64, requires_grad=True)
    cfg = QuantConfig(mode="fp64")
    assert quantize_weight(w, cfg) is w

    w32 = torch.randn(8, dtype=torch.float32)
    with pytest.raises(TypeError):
        quantize_weight(w32, cfg)
    with pytest.raises(TypeError):
        dyadic_ste(w32, k=4)
