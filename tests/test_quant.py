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
    hard_threshold_ste,
    matched_h3a_mantissa_bits,
    matched_noise,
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
    with pytest.raises(TypeError):
        hard_threshold_ste(w32, k=4)
    with pytest.raises(TypeError):
        matched_noise(w32, k=4, seed=0)

    # Explicit allow_fp32 opt-in works ONLY for unquantized mode="fp64"
    cfg_fp32_ctrl = QuantConfig(mode="fp64", allow_fp32=True)
    assert quantize_weight(w32, cfg_fp32_ctrl) is w32
    with pytest.raises(ValueError):
        QuantConfig(mode="dyadic_ste", k=4, allow_fp32=True)


@pytest.mark.parametrize("k", [2, 4, 5, 8])
def test_hard_threshold_ste_dead_zone_continuous_survivors_and_ste_grad(k: int) -> None:
    """hard_threshold_ste zeroes |w| < 2^{-(k+1)}, keeps |w| >= 2^{-(k+1)} exact float64, exact STE."""
    half_step = math.ldexp(1.0, -(k + 1))
    # Construct values strictly inside dead zone, at exact boundary, and continuous irrational-like floats
    w = torch.tensor(
        [
            0.0,
            0.5 * half_step,
            -0.999999 * half_step,
            half_step,
            -half_step,
            half_step + 1.234567890123e-7,
            -(half_step + 0.1379123456789),
            math.pi,
        ],
        dtype=torch.float64,
        requires_grad=True,
    )
    w_q = hard_threshold_ste(w, k=k)

    # Dead-zone entries strictly zeroed
    assert torch.all(w_q[:3] == 0.0)
    # Boundary and surviving entries kept bit-identical (continuous float64, NOT snapped to 2^-k Z!)
    assert torch.equal(w_q[3:].detach(), w[3:].detach())
    # Verify surviving continuous float64 retains unbounded 2-adic norm (k_eff >> k)
    stats = decomposed_height_stats(w_q)
    assert stats["k_eff"] > k + 10

    # Exact STE gradient (even on zeroed entries)
    coeff = torch.linspace(-2.0, 3.0, w.numel(), dtype=torch.float64)
    (grad,) = torch.autograd.grad((coeff * w_q).sum(), w)
    assert torch.allclose(grad, coeff, atol=1e-15, rtol=0.0)

    # Dispatch via QuantConfig
    q_via_cfg = quantize_weight(w, QuantConfig(mode="hard_threshold_ste", k=k))
    assert torch.equal(q_via_cfg.detach(), w_q.detach())


@pytest.mark.parametrize("k", [3, 5, 7])
def test_matched_noise_support_moments_determinism_and_exact_grad(k: int) -> None:
    """matched_noise adds deterministic U(-2^{-(k+1)}, +2^{-(k+1)}) noise with var 2^{-2k}/12."""
    half_step = math.ldexp(1.0, -(k + 1))
    expected_var = (2.0 ** (-2 * k)) / 12.0

    w = torch.zeros(200_000, dtype=torch.float64, requires_grad=True)
    y1 = matched_noise(w, k=k, seed=12345)
    y2 = matched_noise(w, k=k, seed=12345)
    y3 = matched_noise(w, k=k, seed=12346)

    # Deterministic given same seed; differs across seeds
    assert torch.equal(y1.detach(), y2.detach())
    assert not torch.equal(y1.detach(), y3.detach())

    noise = (y1 - w).detach()
    # Strict support [-2^{-(k+1)}, +2^{-(k+1)}]
    assert float(noise.min().item()) >= -half_step
    assert float(noise.max().item()) <= half_step
    # Zero mean and variance == 2^{-2k}/12 within tight Monte Carlo tolerance
    std_err_mean = math.sqrt(expected_var / noise.numel())
    assert abs(float(noise.mean().item())) < 5.0 * std_err_mean
    emp_var = float(noise.var(unbiased=True).item())
    assert abs(emp_var - expected_var) / expected_var < 0.02

    # No zeroing / no lattice snapping on continuous nonzero weights
    w_small = torch.full((64,), 0.1 * half_step, dtype=torch.float64, requires_grad=True)
    y_small = quantize_weight(w_small, QuantConfig(mode="matched_noise", k=k), seed=7)
    assert torch.all(y_small != 0.0)

    # Exact identity/STE gradient
    coeff = torch.randn_like(w_small)
    (grad,) = torch.autograd.grad((coeff * y_small).sum(), w_small)
    assert torch.allclose(grad, coeff, atol=1e-15, rtol=0.0)


def test_model_matched_noise_train_vs_eval_and_per_step_determinism() -> None:
    """matched_noise perturbs weights deterministically per step in train(), clean in eval()."""
    from src.models import GrokMLP

    torch.manual_seed(0)
    model = GrokMLP(num_classes=11, d_hidden=16, quant_cfg=QuantConfig(mode="matched_noise", k=4))
    model.set_quant_seed(42)
    tokens = torch.tensor([[1, 2], [3, 4], [5, 6]], dtype=torch.int64)

    model.eval()
    out_eval_1 = model(tokens, apply_quant=True)
    out_eval_clean = model(tokens, apply_quant=False)
    assert torch.equal(out_eval_1, out_eval_clean)

    model.train()
    model.set_quant_step(10)
    out_step10_a = model(tokens, apply_quant=True)
    out_step10_b = model(tokens, apply_quant=True)
    model.set_quant_step(11)
    out_step11 = model(tokens, apply_quant=True)

    assert torch.equal(out_step10_a, out_step10_b)
    assert not torch.equal(out_step10_a, out_step11)
    assert not torch.equal(out_step10_a, out_eval_clean)
