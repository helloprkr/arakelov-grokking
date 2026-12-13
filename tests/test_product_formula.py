"""Red-team tests for Product Formula invariance and exact Arakelov height arithmetic."""

from __future__ import annotations

import math

import pytest
import torch

from src.height import (
    _decompose_nonzero_array_np,
    _decompose_nonzero_dyadic,
    decomposed_height_stats,
    exact_arakelov_height_rational,
    network_height_stats,
)


def test_product_formula_power_of_two_extreme_scales() -> None:
    """Exact scale invariance |h_Ar(2^m * W) - h_Ar(W)| < 1e-14 across 2^-300 .. 2^300."""
    torch.manual_seed(0)
    M = torch.tensor([[3, -6, 12, 0], [15, -9, 21, 30]], dtype=torch.int64)
    k = 5
    W = M.to(torch.float64) * (2.0 ** -k)

    base_stats = decomposed_height_stats(W, M_int=M, k=k)
    base_h = base_stats["h_Ar_total"]
    exact_h = exact_arakelov_height_rational(M, k)
    assert abs(base_h - exact_h) < 1e-14

    for shift in (-300, -120, -17, -1, 1, 17, 120, 300):
        alpha = math.ldexp(1.0, shift)
        W_scaled = W * alpha
        stats = decomposed_height_stats(W_scaled)
        assert abs(stats["h_Ar_total"] - base_h) < 1e-14, (
            f"Product formula violated at 2^{shift}: diff={abs(stats['h_Ar_total'] - base_h)}"
        )


def test_product_formula_odd_and_dyadic_scalings() -> None:
    """Exact scale invariance under arbitrary odd integer and dyadic rational multipliers."""
    M = torch.tensor([5, -10, 25, 0, -35, 15], dtype=torch.int64)
    k = 4
    W = M.to(torch.float64) * (2.0 ** -k)
    base_h = decomposed_height_stats(W, M_int=M, k=k)["h_Ar_total"]

    for odd_mult in (-97, -21, -7, -3, 3, 5, 13, 63, 255):
        for p2 in (-20, -3, 0, 5, 25):
            alpha = math.ldexp(float(odd_mult), p2)
            W_scaled = W * alpha
            h_scaled = decomposed_height_stats(W_scaled)["h_Ar_total"]
            assert abs(h_scaled - base_h) < 1e-14, (
                f"Failed for alpha={odd_mult}*2^{p2}: diff={abs(h_scaled - base_h)}"
            )
            # Also check rational integer version directly
            h_rat = exact_arakelov_height_rational(M * odd_mult, k - p2)
            assert abs(h_rat - base_h) < 1e-14


def test_no_int64_overflow_extreme_dynamic_range() -> None:
    """float_mantissa_ste can mix 2^-150 and 2^150; exact_ratio must not overflow int64."""
    W = torch.tensor(
        [math.ldexp(3.0, -150), math.ldexp(-5.0, 0), math.ldexp(7.0, 150)],
        dtype=torch.float64,
    )
    s0 = decomposed_height_stats(W)
    assert math.isfinite(s0["h_Ar_total"])
    assert s0["e_min"] == -150
    assert s0["k_eff"] == 150

    for shift in (-100, 100):
        s1 = decomposed_height_stats(W * math.ldexp(1.0, shift))
        assert abs(s1["h_Ar_total"] - s0["h_Ar_total"]) < 1e-14


def test_layerwise_vs_global_projective_symmetry() -> None:
    """H_layer is invariant under independent per-layer rescalings W1 -> c W1, W2 -> c^-1 W2."""
    M1 = torch.tensor([[3, -5], [7, 11]], dtype=torch.int64)
    M2 = torch.tensor([[2, -6], [4, 10]], dtype=torch.int64)
    W1 = M1.to(torch.float64) * (2.0 ** -4)
    W2 = M2.to(torch.float64) * (2.0 ** -4)

    base = network_height_stats({"W1": W1, "W2": W2}, include_per_layer=True)
    c = math.ldexp(1.0, 12)
    rescaled = network_height_stats({"W1": W1 * c, "W2": W2 / c}, include_per_layer=True)

    # Primary predictor H_layer is strictly invariant under layer-wise homogeneous rescaling
    assert abs(rescaled["H_layer"] - base["H_layer"]) < 1e-14
    assert abs(rescaled["H_layer_bits"] - base["H_layer_bits"]) < 1e-14
    # Global concatenated height is NOT invariant because it mixes exponents across layers
    assert abs(rescaled["H_global"] - base["H_global"]) > 1.0
    # Affine height [1 : W] is NOT projective scale-invariant
    assert abs(rescaled["H_affine_layer"] - base["H_affine_layer"]) > 1.0


def test_affine_height_and_error_guards() -> None:
    """Verify exact affine height h_Ar([1:W]) and loud failures on zero / NaN inputs."""
    W = torch.tensor([0.5, -0.25], dtype=torch.float64)
    stats = decomposed_height_stats(W)
    # [1, 1/2, -1/4] = [4, 2, -1] / 4, gcd=1, ||[4,2,-1]||_F = sqrt(21)
    expected_aff = 0.5 * math.log(21.0)
    assert abs(stats["affine_height"] - expected_aff) < 1e-14
    assert abs(stats["affine_height_bits"] - expected_aff / math.log(2.0)) < 1e-14

    with pytest.raises(ValueError):
        exact_arakelov_height_rational(torch.zeros(4, dtype=torch.int64), k=3)
    with pytest.raises(ValueError):
        decomposed_height_stats(torch.zeros(4, dtype=torch.float64), allow_zero=False)
    with pytest.raises(ValueError):
        decomposed_height_stats(torch.tensor([1.0, float("nan")], dtype=torch.float64))
    with pytest.raises(ValueError):
        decomposed_height_stats(torch.tensor([1.0, float("inf")], dtype=torch.float64))


def test_vectorized_decomposition_bit_exact_vs_scalar_reference() -> None:
    """Vectorized IEEE-754 uint64 decomposition matches float.as_integer_ratio() bit-for-bit."""
    import numpy as np

    rng = np.random.default_rng(1234)
    cases = [
        # Subnormal float64 values (exp_bits == 0)
        np.array([math.ldexp(1.0, -1074), -math.ldexp(3.0, -1074), math.ldexp(7.0, -1070)], dtype=np.float64),
        # Mixed subnormal + normal + extreme max
        np.array([math.ldexp(5.0, -1074), math.ldexp(-15.0, -500), math.ldexp(25.0, 900)], dtype=np.float64),
        # Large tensor (> 64 elements) with common odd factor > 1 (triggers np.gcd.reduce fallback)
        (np.round(rng.standard_normal(512) * 16.0) / 16.0) * 21.0,
        # Random continuous float64 (triggers early-exit g == 1)
        rng.standard_normal(1024).astype(np.float64),
        # Dyadic k=4 with zeros removed
        np.round(rng.standard_normal(1024) * 16.0) / 16.0,
    ]
    for arr in cases:
        nz = arr[arr != 0.0]
        e_min_vec, g_odd_vec = _decompose_nonzero_array_np(nz)
        e_min_ref = None
        g_odd_ref = 0
        for v in nz.tolist():
            m_odd, e = _decompose_nonzero_dyadic(v)
            if e_min_ref is None or e < e_min_ref:
                e_min_ref = e
            g_odd_ref = math.gcd(g_odd_ref, m_odd)
        assert e_min_vec == e_min_ref
        assert g_odd_vec == g_odd_ref
