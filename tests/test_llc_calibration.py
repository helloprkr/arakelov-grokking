"""SGLD Local Learning Coefficient (LLC) calibration against analytical RLCTs (Gate 1).

Verifies that our deterministic float64 SGLD LLC estimator in src/llc.py recovers the exact
Aoyagi & Watanabe (2005, Theorem 1) analytical RLCT of a 2-layer linear reduced-rank regression
model within +/-15% BEFORE being applied to neural networks.
"""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn

from src.llc import (
    SGLDConfig,
    analytical_rrr_rlct,
    estimate_grok_model_llc,
    estimate_llc_from_eval_model,
)
from src.losses import barron_cross_entropy
from src.models import GrokMLP, GrokTransformer
from src.quant import QuantConfig
from src.tasks import build_task


class ReducedRankLinear(nn.Module):
    """2-layer linear network f(X) = A B X in float64."""

    def __init__(self, d_out: int, d_in: int, hidden: int, A_init: torch.Tensor, B_init: torch.Tensor) -> None:
        super().__init__()
        self.A = nn.Parameter(A_init.to(torch.float64).clone())
        self.B = nn.Parameter(B_init.to(torch.float64).clone())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (N, d_in) -> (N, d_out)
        return x @ (self.A @ self.B).transpose(0, 1)


def _make_orthonormal_design(n: int, d_in: int, seed: int = 0) -> torch.Tensor:
    """Construct X of shape (N, d_in) with exact (1/N) X^T X = I_{d_in}."""
    gen = torch.Generator().manual_seed(seed)
    raw = torch.randn(n, d_in, dtype=torch.float64, generator=gen)
    q, _ = torch.linalg.qr(raw, mode="reduced")
    return q * math.sqrt(float(n))


def test_analytical_rrr_rlct_known_values() -> None:
    """Verify Aoyagi-Watanabe (2005) Theorem 1 against hand-derived RLCTs."""
    # Regular full-rank 2x2: lambda = d_eff / 2 = 4 / 2 = 2.0
    assert analytical_rrr_rlct(2, 2, 2, true_rank=2) == pytest.approx(2.0)
    # Singular 2x2, H=2, r=1: smooth 3/2 + residual (ab)^2 1/2 = 2.0
    assert analytical_rrr_rlct(2, 2, 2, true_rank=1) == pytest.approx(2.0)
    # Singular 2x2, H=2, r=0: lambda = 3/2 = 1.5 < 2.0
    assert analytical_rrr_rlct(2, 2, 2, true_rank=0) == pytest.approx(1.5)
    # Rectangular M=1, K=4, H=2, r=0: a+h=3 <= b=4 => lambda = a*h/2 = 1.0
    assert analytical_rrr_rlct(1, 4, 2, true_rank=0) == pytest.approx(1.0)
    # M=4, K=4, H=2, r=1: smooth 7/2 + residual (a=3,b=3,h=1) 3/2 = 5.0
    assert analytical_rrr_rlct(4, 4, 2, true_rank=1) == pytest.approx(5.0)
    # M=4, K=4, H=2, r=0: (a=4,b=4,h=2) => 7/2 = 3.5 (vs regular 8.0)
    assert analytical_rrr_rlct(4, 4, 2, true_rank=0) == pytest.approx(3.5)


def test_sgld_recovers_rrr_rlct_rank1_within_15pct() -> None:
    """Recover exact RLCT = 5.0 for (d_out=4, d_in=4, H=2, true_rank=1) within +/-15%."""
    torch.use_deterministic_algorithms(True)
    d_out, d_in, hidden, r = 4, 4, 2, 1
    exact_rlct = analytical_rrr_rlct(d_out, d_in, hidden, r)
    assert exact_rlct == pytest.approx(5.0)

    n = 4000
    x = _make_orthonormal_design(n, d_in, seed=11)
    # True rank-1 factorization W* = A* B* with singular value 1.0 and 1 redundant zero hidden unit
    A_star = torch.zeros(d_out, hidden, dtype=torch.float64)
    B_star = torch.zeros(hidden, d_in, dtype=torch.float64)
    A_star[0, 0] = 1.0
    B_star[0, 0] = 1.0
    y = x @ (A_star @ B_star).transpose(0, 1)

    model = ReducedRankLinear(d_out, d_in, hidden, A_star, B_star)

    def gaussian_nll(m: nn.Module, xb: torch.Tensor, yb: torch.Tensor) -> torch.Tensor:
        # Exact Gaussian log-likelihood (sigma^2 = 1): 1/(2N) sum ||y - y_hat||_2^2
        diff = yb - m(xb)
        return 0.5 * diff.square().sum(dim=-1).mean()

    cfg = SGLDConfig(
        lr=1.5e-4,
        localization=0.5,
        beta=1.0 / math.log(n),
        num_chains=6,
        num_burnin=600,
        num_draws=1000,
        batch_size=None,
        seed=123,
        strict=True,
    )
    res = estimate_llc_from_eval_model(model, x, y, gaussian_nll, cfg)
    rel_err = abs(res["llc_mean"] - exact_rlct) / exact_rlct
    print(
        f"\n[LLC Calibration r=1] exact={exact_rlct:.3f}, "
        f"est={res['llc_mean']:.3f} +/- {res['llc_se']:.3f} (SE), "
        f"rel_err={rel_err*100:.2f}%, drift={res['trace_drift']:.3f}"
    )

    assert not res["exploded"]
    assert rel_err <= 0.15, (
        f"SGLD LLC failed +/-15% calibration on RRR (r=1): "
        f"est={res['llc_mean']:.3f}, exact={exact_rlct:.3f}, rel_err={rel_err*100:.2f}%"
    )
    assert res["trace_drift"] < 0.25

    # Determinism check
    res2 = estimate_llc_from_eval_model(model, x, y, gaussian_nll, cfg)
    assert res["llc_mean"] == res2["llc_mean"]
    assert res["chain_llcs"] == res2["chain_llcs"]


def test_sgld_recovers_rrr_rlct_singular_rank0_within_15pct() -> None:
    """Recover singular RLCT = 3.5 at origin (d_out=4, d_in=4, H=2, true_rank=0) within +/-15%."""
    torch.use_deterministic_algorithms(True)
    d_out, d_in, hidden, r = 4, 4, 2, 0
    exact_rlct = analytical_rrr_rlct(d_out, d_in, hidden, r)
    assert exact_rlct == pytest.approx(3.5)

    n = 10_000
    x = _make_orthonormal_design(n, d_in, seed=29)
    A_star = torch.zeros(d_out, hidden, dtype=torch.float64)
    B_star = torch.zeros(hidden, d_in, dtype=torch.float64)
    y = torch.zeros(n, d_out, dtype=torch.float64)

    model = ReducedRankLinear(d_out, d_in, hidden, A_star, B_star)

    def gaussian_nll(m: nn.Module, xb: torch.Tensor, yb: torch.Tensor) -> torch.Tensor:
        diff = yb - m(xb)
        return 0.5 * diff.square().sum(dim=-1).mean()

    cfg = SGLDConfig(
        lr=3e-4,
        localization=0.2,
        beta=1.0 / math.log(n),
        num_chains=6,
        num_burnin=600,
        num_draws=1200,
        batch_size=None,
        seed=456,
        strict=True,
    )
    res = estimate_llc_from_eval_model(model, x, y, gaussian_nll, cfg)
    rel_err = abs(res["llc_mean"] - exact_rlct) / exact_rlct
    print(
        f"\n[LLC Calibration r=0] exact={exact_rlct:.3f}, "
        f"est={res['llc_mean']:.3f} +/- {res['llc_se']:.3f} (SE), "
        f"rel_err={rel_err*100:.2f}%, drift={res['trace_drift']:.3f}"
    )

    assert not res["exploded"]
    assert rel_err <= 0.15, (
        f"SGLD LLC failed +/-15% calibration on singular RRR (r=0): "
        f"est={res['llc_mean']:.3f}, exact={exact_rlct:.3f}, rel_err={rel_err*100:.2f}%"
    )
    assert res["trace_drift"] < 0.25


def test_grok_model_llc_uses_smooth_loss_and_does_not_mutate_model() -> None:
    """Verify quantized-center and master-center LLC run cleanly without mutating weights."""
    torch.manual_seed(0)
    torch.set_default_dtype(torch.float64)
    task = build_task("mod_add_31", split_seed=0)
    qcfg = QuantConfig(mode="dyadic_ste", k=5)

    for model in [
        GrokMLP(num_classes=task.num_classes, d_hidden=32, quant_cfg=qcfg),
        GrokTransformer(
            vocab_size=task.vocab_size,
            num_classes=task.num_classes,
            d_model=32,
            n_heads=4,
            d_mlp=64,
            quant_cfg=qcfg,
        ),
    ]:
        before = {k: v.detach().clone() for k, v in model.named_parameters()}
        cfg = SGLDConfig(
            lr=1e-5,
            localization=10.0,
            num_chains=4,
            num_burnin=10,
            num_draws=20,
            seed=7,
            strict=True,
        )
        res_q = estimate_grok_model_llc(
            model, task.train_x, task.train_y, barron_cross_entropy, cfg, center="quantized"
        )
        res_m = estimate_grok_model_llc(
            model, task.train_x, task.train_y, barron_cross_entropy, cfg, center="master"
        )
        assert not res_q["exploded"]
        assert not res_m["exploded"]
        assert math.isfinite(res_q["llc_mean"])
        assert math.isfinite(res_m["llc_mean"])
        for k, v in model.named_parameters():
            assert torch.equal(v.detach(), before[k]), f"Parameter {k} was mutated by LLC!"
