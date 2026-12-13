"""Deterministic algebraic grokking task generators.

Tasks:
  - mod_add_97: (a + b) mod 97, canonical 30/70 train/val split
  - mod_add_77: (a + b) mod 77 (composite modulus 7*11), canonical 30/70 train/val split
  - mod_add_31: (a + b) mod 31, fast smoke & leakage verification, 30/70 split
  - s5_comp: non-abelian symmetric group S_5 composition (|S_5| = 120), canonical 40/60 split

All tasks support `shuffled_labels=True` (independent uniform random labels in [0, num_classes-1])
for mandatory anti-leakage negative controls.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch


@dataclass(frozen=True)
class TaskData:
    name: str
    group_order: int
    vocab_size: int
    num_classes: int
    eq_token: int
    train_x: torch.Tensor  # shape (N_train, 3): [a, b, eq_token], int64
    train_y: torch.Tensor  # shape (N_train,), int64
    val_x: torch.Tensor    # shape (N_val, 3): [a, b, eq_token], int64
    val_y: torch.Tensor    # shape (N_val,), int64
    train_frac: float
    split_seed: int
    shuffled_labels: bool
    is_abelian_cyclic: bool


DEFAULT_TRAIN_FRACS = {
    "mod_add_97": 0.30,
    "mod_add_77": 0.30,
    "mod_add_31": 0.30,
    "s5_comp": 0.40,
}


def _build_mod_add_table(n: int) -> tuple[np.ndarray, np.ndarray]:
    a = np.repeat(np.arange(n, dtype=np.int64), n)
    b = np.tile(np.arange(n, dtype=np.int64), n)
    y = (a + b) % n
    eq = np.full_like(a, n)
    x = np.stack([a, b, eq], axis=1)
    return x, y


def _build_s5_table() -> tuple[np.ndarray, np.ndarray]:
    perms = list(itertools.permutations(range(5)))
    perm_to_id = {p: idx for idx, p in enumerate(perms)}
    n = len(perms)
    assert n == 120

    xs = np.empty((n * n, 3), dtype=np.int64)
    ys = np.empty((n * n,), dtype=np.int64)
    row = 0
    for i, p in enumerate(perms):
        for j, q in enumerate(perms):
            # Composition (p o q)(k) = p[q[k]]
            comp = tuple(p[q[k]] for k in range(5))
            xs[row, 0] = i
            xs[row, 1] = j
            xs[row, 2] = n
            ys[row] = perm_to_id[comp]
            row += 1
    return xs, ys


def build_task(
    name: str,
    train_frac: Optional[float] = None,
    split_seed: int = 0,
    shuffled_labels: bool = False,
    label_seed: Optional[int] = None,
) -> TaskData:
    """Create a deterministic train/val split for the requested algebraic task."""
    if name not in DEFAULT_TRAIN_FRACS:
        raise ValueError(f"Unknown task {name!r}; expected one of {tuple(DEFAULT_TRAIN_FRACS)}.")

    frac = DEFAULT_TRAIN_FRACS[name] if train_frac is None else float(train_frac)
    if not (0.0 < frac < 1.0):
        raise ValueError(f"train_frac must be in (0, 1) (got {frac}).")

    if name == "mod_add_97":
        n, is_cyclic = 97, True
        x_all, y_all = _build_mod_add_table(n)
    elif name == "mod_add_77":
        n, is_cyclic = 77, True
        x_all, y_all = _build_mod_add_table(n)
    elif name == "mod_add_31":
        n, is_cyclic = 31, True
        x_all, y_all = _build_mod_add_table(n)
    elif name == "s5_comp":
        n, is_cyclic = 120, False
        x_all, y_all = _build_s5_table()
    else:
        raise AssertionError("Unreachable")

    if shuffled_labels:
        # Independent uniform random labels in [0, n-1] guarantee exact 1/n chance accuracy
        # on the held-out set with zero mutual information between train and val labels.
        l_seed = (split_seed + 1_000_003) if label_seed is None else int(label_seed)
        l_rng = np.random.Generator(np.random.PCG64(l_seed))
        y_all = l_rng.integers(0, n, size=y_all.shape[0], dtype=np.int64)

    total = x_all.shape[0]
    n_train = int(round(total * frac))
    rng = np.random.Generator(np.random.PCG64(int(split_seed)))
    perm = rng.permutation(total)
    train_idx = perm[:n_train]
    val_idx = perm[n_train:]

    return TaskData(
        name=name,
        group_order=n,
        vocab_size=n + 1,
        num_classes=n,
        eq_token=n,
        train_x=torch.from_numpy(x_all[train_idx].copy()),
        train_y=torch.from_numpy(y_all[train_idx].copy()),
        val_x=torch.from_numpy(x_all[val_idx].copy()),
        val_y=torch.from_numpy(y_all[val_idx].copy()),
        train_frac=frac,
        split_seed=int(split_seed),
        shuffled_labels=bool(shuffled_labels),
        is_abelian_cyclic=is_cyclic,
    )
