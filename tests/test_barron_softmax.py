"""Red-team tests for Barron et al. (2026, arXiv:2610.31642v3) bug-free cross-entropy."""

from __future__ import annotations

import math

import pytest
import torch

from src.losses import barron_cross_entropy, barron_log_softmax, standard_cross_entropy


def test_matches_standard_ce_on_moderate_logits() -> None:
    torch.manual_seed(42)
    z = torch.randn(32, 97, dtype=torch.float64, requires_grad=True)
    t = torch.randint(0, 97, (32,), dtype=torch.int64)

    loss_b = barron_cross_entropy(z, t, reduction="mean")
    (grad_b,) = torch.autograd.grad(loss_b, z)

    loss_s = standard_cross_entropy(z, t, reduction="mean")
    (grad_s,) = torch.autograd.grad(loss_s, z)

    assert abs(float(loss_b.item() - loss_s.item())) < 1e-14
    assert float((grad_b - grad_s).abs().max().item()) < 1e-14


@pytest.mark.parametrize(
    "logits_list,target_idx",
    [
        ([9.0, -9.0, -9.0], 0),
        ([50.0, -50.0, -50.0], 0),
        ([-50.0, 50.0, 0.0], 0),
    ],
)
def test_extreme_logits_gradient_sum_to_zero_and_accuracy(
    logits_list: list[float], target_idx: int
) -> None:
    z = torch.tensor(logits_list, dtype=torch.float64, requires_grad=True)
    t = torch.tensor(target_idx, dtype=torch.int64)

    loss = barron_cross_entropy(z, t, reduction="none")
    (grad,) = torch.autograd.grad(loss, z)

    assert torch.isfinite(loss).all()
    assert torch.isfinite(grad).all()
    # Exact sum-to-zero property of cross-entropy gradients: sum_j dL/dz_j == 0
    assert abs(float(grad.sum().item())) < 1e-14

    if logits_list == [50.0, -50.0, -50.0]:
        # Margin = 100: Barron CE preserves exact nonzero gradient exp(-100),
        # whereas standard F.cross_entropy suffers Softmax Collapse (zero gradient!).
        expected_other = math.exp(-100.0) / (1.0 + 2.0 * math.exp(-100.0))
        assert grad[1].item() > 0.0
        assert abs(grad[1].item() - expected_other) / expected_other < 1e-12
        assert abs(grad[0].item() + 2.0 * expected_other) / (2.0 * expected_other) < 1e-12

        # Confirm standard CE exhibits Barron's Softmax Collapse bug at margin 100 in float64:
        # p_0 rounds to 1.0 so grad_std[0] == 0.0 while grad_std[1:] == exp(-100), breaking
        # gradient sum-to-zero by 200% relative error!
        z_std = torch.tensor(logits_list, dtype=torch.float64, requires_grad=True)
        loss_std = standard_cross_entropy(z_std.unsqueeze(0), t.unsqueeze(0), reduction="mean")
        (grad_std,) = torch.autograd.grad(loss_std, z_std)
        assert float(grad_std[0].item()) == 0.0
        assert float(grad_std.sum().item()) > 0.0
        assert abs(float(grad_std.sum().item())) / float(grad_std.abs().max().item()) > 1.9

    if logits_list == [-50.0, 50.0, 0.0]:
        # Wrong prediction by margin 100 => loss == 100 + log(1 + e^-50 + e^-100) == 100.0 in fp64
        assert abs(float(loss.item()) - 100.0) < 1e-12
        assert abs(grad[0].item() - (-1.0)) < 1e-14
        assert abs(grad[1].item() - 1.0) < 1e-14


def test_masked_neg_inf_logits_zero_nans() -> None:
    """Per Barron et al. Errata / Maaz (2026): [5.0, -inf, -inf] must give zero NaNs in loss & grad."""
    z = torch.tensor([5.0, float("-inf"), float("-inf")], dtype=torch.float64, requires_grad=True)
    t = torch.tensor(0, dtype=torch.int64)

    loss = barron_cross_entropy(z, t, reduction="none")
    (grad,) = torch.autograd.grad(loss, z)

    assert not torch.isnan(loss).any()
    assert not torch.isnan(grad).any()
    assert float(loss.item()) == 0.0
    assert torch.all(grad == 0.0)


def test_barron_log_softmax_properties() -> None:
    z = torch.tensor([[5.0, -2.0, 1.5], [5.0, float("-inf"), float("-inf")]], dtype=torch.float64, requires_grad=True)
    lsm = barron_log_softmax(z)
    probs = torch.exp(lsm)
    assert torch.allclose(probs.sum(dim=-1), torch.ones(2, dtype=torch.float64), atol=1e-14)
    # Check finite gradient on non-masked entries
    loss = -lsm[0, 0] - lsm[1, 0]
    (grad,) = torch.autograd.grad(loss, z)
    assert not torch.isnan(grad).any()
    assert abs(float(grad[0].sum().item())) < 1e-14
    assert torch.all(grad[1] == 0.0)


def test_rejects_float32_loudly() -> None:
    z32 = torch.randn(4, 5, dtype=torch.float32)
    t = torch.zeros(4, dtype=torch.int64)
    with pytest.raises(TypeError):
        barron_cross_entropy(z32, t)
    with pytest.raises(TypeError):
        barron_log_softmax(z32)
    with pytest.raises(TypeError):
        standard_cross_entropy(z32, t)


def test_explicit_fp32_control_demonstrates_softmax_collapse_and_barron_fix() -> None:
    """With explicit allow_fp32=True, standard_ce suffers Softmax Collapse at [9,-9,-9] while barron_ce does not."""
    z_b = torch.tensor([9.0, -9.0, -9.0], dtype=torch.float32, requires_grad=True)
    z_s = torch.tensor([9.0, -9.0, -9.0], dtype=torch.float32, requires_grad=True)
    t = torch.tensor(0, dtype=torch.int64)

    loss_b = barron_cross_entropy(z_b, t, reduction="none", allow_fp32=True)
    (grad_b,) = torch.autograd.grad(loss_b, z_b)
    assert torch.isfinite(loss_b).all() and torch.isfinite(grad_b).all()
    assert float(grad_b[0].item()) < 0.0
    assert abs(float(grad_b.sum().item())) < 1e-12

    loss_s = standard_cross_entropy(z_s.unsqueeze(0), t.unsqueeze(0), reduction="mean", allow_fp32=True)
    (grad_s,) = torch.autograd.grad(loss_s, z_s)
    # In float32, margin 18 > 16.6 causes p_0 to round to 1.0 => grad_s[0] == 0.0 (Softmax Collapse)
    assert float(grad_s[0].item()) == 0.0
    assert float(grad_s.sum().item()) > 0.0
