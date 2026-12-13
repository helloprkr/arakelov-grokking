"""Anti-leakage & task integrity tests (Gate 1 mandatory red-team check)."""

from __future__ import annotations

import math

import pytest
import torch

from src.losses import barron_cross_entropy
from src.models import GrokMLP
from src.quant import QuantConfig
from src.tasks import build_task


@pytest.mark.parametrize(
    "task_name,expected_order,expected_frac",
    [
        ("mod_add_97", 97, 0.30),
        ("mod_add_77", 77, 0.30),
        ("mod_add_31", 31, 0.30),
        ("s5_comp", 120, 0.40),
    ],
)
def test_task_splits_disjoint_and_deterministic(
    task_name: str, expected_order: int, expected_frac: float
) -> None:
    t1 = build_task(task_name, split_seed=7)
    t2 = build_task(task_name, split_seed=7)

    assert t1.group_order == expected_order
    assert torch.equal(t1.train_x, t2.train_x)
    assert torch.equal(t1.train_y, t2.train_y)
    assert torch.equal(t1.val_x, t2.val_x)
    assert torch.equal(t1.val_y, t2.val_y)

    total = expected_order * expected_order
    assert t1.train_x.shape[0] + t1.val_x.shape[0] == total
    assert abs(t1.train_x.shape[0] / total - expected_frac) < 1e-3

    # Verify strict zero overlap between train and val pairs (a, b)
    train_pairs = set(map(tuple, t1.train_x[:, :2].tolist()))
    val_pairs = set(map(tuple, t1.val_x[:, :2].tolist()))
    assert len(train_pairs) == t1.train_x.shape[0]
    assert len(val_pairs) == t1.val_x.shape[0]
    assert train_pairs.isdisjoint(val_pairs)


def test_s5_is_non_abelian() -> None:
    t = build_task("s5_comp", split_seed=0)
    all_x = torch.cat([t.train_x, t.val_x], dim=0)
    all_y = torch.cat([t.train_y, t.val_y], dim=0)
    table = {(int(row[0]), int(row[1])): int(y) for row, y in zip(all_x, all_y)}
    non_commuting = sum(1 for (a, b), y in table.items() if table[(b, a)] != y)
    assert non_commuting > 10_000


def test_shuffled_label_control_stays_at_chance() -> None:
    """Mandatory anti-leakage gate: memorizing shuffled mod_add_31 MUST give chance val accuracy."""
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    torch.set_default_dtype(torch.float64)

    task = build_task("mod_add_31", split_seed=0, shuffled_labels=True)
    model = GrokMLP(num_classes=task.num_classes, d_hidden=128, quant_cfg=QuantConfig(mode="fp64"))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=0.01)

    for _ in range(400):
        opt.zero_grad(set_to_none=True)
        logits = model(task.train_x, apply_quant=True)
        loss = barron_cross_entropy(logits, task.train_y)
        loss.backward()
        opt.step()

    with torch.no_grad():
        train_acc = float((model(task.train_x).argmax(dim=-1) == task.train_y).to(torch.float64).mean())
        val_acc = float((model(task.val_x).argmax(dim=-1) == task.val_y).to(torch.float64).mean())

    # Confirm the model genuinely memorized the shuffled training set
    assert train_acc >= 0.99, f"Expected train memorization >= 0.99, got {train_acc:.4f}"

    # Confirm validation accuracy stays strictly within chance 1/N +/- 3*SE
    p_chance = 1.0 / task.num_classes
    n_val = task.val_x.shape[0]
    se = math.sqrt(p_chance * (1.0 - p_chance) / n_val)
    assert abs(val_acc - p_chance) <= 3.0 * se, (
        f"Data leakage detected! val_acc={val_acc:.4f} outside "
        f"{p_chance:.4f} +/- {3.0 * se:.4f}"
    )
