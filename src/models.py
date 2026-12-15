"""Canonical homogeneous (bias-free, LayerNorm-free) models in float64.

Models:
  - GrokTransformer: 1-layer, 4-head ReLU Transformer (d_model=128, d_head=32, d_mlp=512,
    no LayerNorm, no biases), matching Nanda et al. (2023) & Barron et al. (2026).
  - GrokMLP: 2-layer bias-free ReLU MLP (d_hidden=256).

Both models keep master weights in float64, apply weight-only quantization via `QuantConfig`
when `apply_quant=True`, and support `apply_quant=False` so SGLD LLC estimation runs on the
smooth, unquantized loss around the quantized parameter point W_q.
"""

from __future__ import annotations

import math
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.quant import QuantConfig, quantize_weight, sample_uniform_weight_noise


def _compute_fourier_concentration(matrix_n_by_d: torch.Tensor) -> dict[str, float]:
    """Compute exact 1D unitary DFT spectral concentration along axis 0 (group Z/nZ).

    Excludes the DC (k=0) frequency and evaluates Inverse Participation Ratio (IPR),
    exact Gini coefficient, and top-5 frequency power fraction over frequencies 1..floor(n/2).
    """
    mat = matrix_n_by_d.detach().cpu().to(torch.float64)
    n = mat.shape[0]
    spec = torch.fft.rfft(mat, dim=0, norm="ortho")  # shape (n//2 + 1, d)
    # Power per frequency, excluding DC (k=0)
    power = (spec[1:].real.square() + spec[1:].imag.square()).sum(dim=1)
    total_power = float(power.sum().item())
    if total_power <= 0.0:
        return {
            "fourier_ipr": 0.0,
            "fourier_gini": 0.0,
            "fourier_top5_frac": 0.0,
            "fourier_n_freqs": int(power.numel()),
        }

    probs = power / total_power
    ipr = float(probs.square().sum().item())

    # Exact Gini coefficient for non-negative values sorted ascending:
    # G = (2 * sum_{i=1..K} i * x_(i)) / (K * sum x_i) - (K + 1) / K
    sorted_p, _ = torch.sort(probs)
    k_freqs = sorted_p.numel()
    idx = torch.arange(1, k_freqs + 1, dtype=torch.float64)
    gini = float((2.0 * (idx * sorted_p).sum().item()) / k_freqs - (k_freqs + 1.0) / k_freqs)

    top_k = min(5, k_freqs)
    top5_frac = float(torch.topk(probs, k=top_k).values.sum().item())

    return {
        "fourier_ipr": ipr,
        "fourier_gini": gini,
        "fourier_top5_frac": top5_frac,
        "fourier_n_freqs": int(k_freqs),
    }


class BaseGrokModel(nn.Module):
    """Shared interface for weight-quantized float64 grokking models."""

    def __init__(self, quant_cfg: Optional[QuantConfig] = None) -> None:
        super().__init__()
        self.quant_cfg = quant_cfg if quant_cfg is not None else QuantConfig(mode="fp64")
        self._quant_seed: int = 0
        self._quant_step: int = 0
        self._force_noise_eval: bool = False
        self._eval_noise_draw: int = 0
        self._frozen_noise_cache: dict[tuple[int, tuple[int, ...], str, int, int], torch.Tensor] = {}

    def set_quant_seed(self, seed: int) -> None:
        if int(seed) != self._quant_seed:
            self._frozen_noise_cache.clear()
        self._quant_seed = int(seed)

    def set_quant_step(self, step: int) -> None:
        self._quant_step = int(step)

    def get_frozen_noise(self, p: torch.Tensor, param_idx: int) -> torch.Tensor:
        """Return static step-0 U(-2^{-(k+1)}, +2^{-(k+1)}) offset tensor for frozen_weight_noise."""
        assert self.quant_cfg.k is not None
        key = (param_idx, tuple(p.shape), str(p.device), self._quant_seed, int(self.quant_cfg.k))
        cached = self._frozen_noise_cache.get(key)
        if cached is None:
            fixed_seed = (self._quant_seed * 1_000_003 + param_idx * 17) & 0x7FFFFFFFFFFFFFFF
            cached = sample_uniform_weight_noise(p.shape, p.device, k=self.quant_cfg.k, seed=fixed_seed)
            self._frozen_noise_cache[key] = cached
        return cached

    def _q(self, p: torch.Tensor, apply_quant: bool, param_idx: int = 0) -> torch.Tensor:
        if not apply_quant:
            return p
        mode = self.quant_cfg.mode
        if mode in ("matched_noise", "gaussian_weight_noise"):
            if not self.training and not self._force_noise_eval:
                return p
            if self._force_noise_eval:
                step_seed = (
                    self._quant_seed * 1_000_003
                    + self._quant_step * 1009
                    + self._eval_noise_draw * 100_003
                    + param_idx * 17
                    + 777
                ) & 0x7FFFFFFFFFFFFFFF
            else:
                step_seed = (
                    self._quant_seed * 1_000_003 + self._quant_step * 1009 + param_idx * 17
                ) & 0x7FFFFFFFFFFFFFFF
            return quantize_weight(p, self.quant_cfg, seed=step_seed)
        if mode == "frozen_weight_noise":
            if not self.training and not self._force_noise_eval:
                return p
            return p + self.get_frozen_noise(p, param_idx)
        return quantize_weight(p, self.quant_cfg)

    def forward_perturbed_eval(self, tokens: torch.Tensor, draw_idx: int = 0) -> torch.Tensor:
        """Evaluate forward pass with weight noise / frozen offset explicitly active."""
        prev_force = self._force_noise_eval
        prev_draw = self._eval_noise_draw
        self._force_noise_eval = True
        self._eval_noise_draw = int(draw_idx)
        try:
            return self.forward(tokens, apply_quant=True)
        finally:
            self._force_noise_eval = prev_force
            self._eval_noise_draw = prev_draw

    def named_master_weights(self) -> Dict[str, torch.Tensor]:
        return {name: p.detach() for name, p in self.named_parameters()}

    def named_frozen_offset_weights(self) -> Dict[str, torch.Tensor]:
        """Return {name: W + xi_fixed} for frozen_weight_noise."""
        if self.quant_cfg.mode != "frozen_weight_noise":
            return self.named_quantized_weights()
        with torch.no_grad():
            return {
                name: (p.detach() + self.get_frozen_noise(p, idx)).detach()
                for idx, (name, p) in enumerate(self.named_parameters())
            }

    def named_quantized_weights(self) -> Dict[str, torch.Tensor]:
        if self.quant_cfg.mode in ("matched_noise", "gaussian_weight_noise", "frozen_weight_noise"):
            # Forward weight-perturbation modes keep continuous master weights without lattice rounding.
            return self.named_master_weights()
        with torch.no_grad():
            return {
                name: quantize_weight(p.detach(), self.quant_cfg).detach()
                for name, p in self.named_parameters()
            }

    def clone_at_weights(self, weights: Dict[str, torch.Tensor]) -> "BaseGrokModel":
        raise NotImplementedError

    def compute_fourier_metrics(self, group_order: int) -> dict[str, float]:
        raise NotImplementedError


class GrokTransformer(BaseGrokModel):
    """1-layer, 4-head ReLU Transformer without LayerNorm or biases (exact layer homogeneity)."""

    def __init__(
        self,
        vocab_size: int,
        num_classes: int,
        d_model: int = 128,
        n_heads: int = 4,
        d_mlp: int = 512,
        seq_len: int = 3,
        quant_cfg: Optional[QuantConfig] = None,
    ) -> None:
        super().__init__(quant_cfg=quant_cfg)
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads}).")

        self.vocab_size = int(vocab_size)
        self.num_classes = int(num_classes)
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.d_head = self.d_model // self.n_heads
        self.d_mlp = int(d_mlp)
        self.seq_len = int(seq_len)

        # Standard Xavier/Gaussian initialization in float64
        scale_emb = 1.0 / math.sqrt(self.d_model)
        scale_attn = 1.0 / math.sqrt(self.d_model)
        scale_mlp_in = 1.0 / math.sqrt(self.d_model)
        scale_mlp_out = 1.0 / math.sqrt(self.d_mlp)
        scale_unemb = 1.0 / math.sqrt(self.d_model)

        self.W_E = nn.Parameter(torch.randn(self.vocab_size, self.d_model, dtype=torch.float64) * scale_emb)
        self.W_pos = nn.Parameter(torch.randn(self.seq_len, self.d_model, dtype=torch.float64) * scale_emb)
        self.W_Q = nn.Parameter(torch.randn(self.d_model, self.d_model, dtype=torch.float64) * scale_attn)
        self.W_K = nn.Parameter(torch.randn(self.d_model, self.d_model, dtype=torch.float64) * scale_attn)
        self.W_V = nn.Parameter(torch.randn(self.d_model, self.d_model, dtype=torch.float64) * scale_attn)
        self.W_O = nn.Parameter(torch.randn(self.d_model, self.d_model, dtype=torch.float64) * scale_attn)
        self.W_in = nn.Parameter(torch.randn(self.d_model, self.d_mlp, dtype=torch.float64) * scale_mlp_in)
        self.W_out = nn.Parameter(torch.randn(self.d_mlp, self.d_model, dtype=torch.float64) * scale_mlp_out)
        self.W_U = nn.Parameter(torch.randn(self.d_model, self.num_classes, dtype=torch.float64) * scale_unemb)

        # Upper-triangular causal mask (True where masked out)
        mask = torch.triu(torch.ones(self.seq_len, self.seq_len, dtype=torch.bool), diagonal=1)
        self.register_buffer("causal_mask", mask, persistent=False)

    def forward(self, tokens: torch.Tensor, apply_quant: bool = True) -> torch.Tensor:
        """Forward pass on token indices (B, seq_len) -> logits (B, num_classes)."""
        w_e = self._q(self.W_E, apply_quant, param_idx=0)
        w_pos = self._q(self.W_pos, apply_quant, param_idx=1)
        w_q = self._q(self.W_Q, apply_quant, param_idx=2)
        w_k = self._q(self.W_K, apply_quant, param_idx=3)
        w_v = self._q(self.W_V, apply_quant, param_idx=4)
        w_o = self._q(self.W_O, apply_quant, param_idx=5)
        w_in = self._q(self.W_in, apply_quant, param_idx=6)
        w_out = self._q(self.W_out, apply_quant, param_idx=7)
        w_u = self._q(self.W_U, apply_quant, param_idx=8)

        bsz, seq = tokens.shape
        x = w_e[tokens] + w_pos[:seq].unsqueeze(0)  # (B, T, d_model)

        q = (x @ w_q).view(bsz, seq, self.n_heads, self.d_head).transpose(1, 2)  # (B, H, T, d_h)
        k = (x @ w_k).view(bsz, seq, self.n_heads, self.d_head).transpose(1, 2)
        v = (x @ w_v).view(bsz, seq, self.n_heads, self.d_head).transpose(1, 2)

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_head)
        scores = scores.masked_fill(self.causal_mask[:seq, :seq], float("-inf"))
        attn = torch.softmax(scores, dim=-1)
        ctx = (attn @ v).transpose(1, 2).contiguous().view(bsz, seq, self.d_model)
        x = x + (ctx @ w_o)

        mlp_hidden = F.relu(x @ w_in)
        x = x + (mlp_hidden @ w_out)

        logits = x[:, -1, :] @ w_u
        return logits

    def clone_at_weights(self, weights: Dict[str, torch.Tensor]) -> "GrokTransformer":
        clone = GrokTransformer(
            vocab_size=self.vocab_size,
            num_classes=self.num_classes,
            d_model=self.d_model,
            n_heads=self.n_heads,
            d_mlp=self.d_mlp,
            seq_len=self.seq_len,
            quant_cfg=QuantConfig(mode="fp64"),
        ).to(device=self.W_E.device, dtype=torch.float64)
        with torch.no_grad():
            for name, p in clone.named_parameters():
                p.copy_(weights[name].to(device=p.device, dtype=torch.float64))
        return clone

    def compute_fourier_metrics(self, group_order: int) -> dict[str, float]:
        q_weights = self.named_quantized_weights()
        w_e_q = q_weights["W_E"][:group_order, :]
        w_u_q = q_weights["W_U"].transpose(0, 1)[:group_order, :]
        emb_m = _compute_fourier_concentration(w_e_q)
        unemb_m = _compute_fourier_concentration(w_u_q)
        return {
            "fourier_ipr": emb_m["fourier_ipr"],
            "fourier_gini": emb_m["fourier_gini"],
            "fourier_top5_frac": emb_m["fourier_top5_frac"],
            "fourier_unemb_ipr": unemb_m["fourier_ipr"],
            "fourier_unemb_gini": unemb_m["fourier_gini"],
        }


class GrokMLP(BaseGrokModel):
    """2-layer bias-free ReLU MLP consuming pairs [a, b] via one-hot linear projection."""

    def __init__(
        self,
        num_classes: int,
        d_hidden: int = 256,
        quant_cfg: Optional[QuantConfig] = None,
    ) -> None:
        super().__init__(quant_cfg=quant_cfg)
        self.num_classes = int(num_classes)
        self.d_hidden = int(d_hidden)

        scale_1 = 1.0 / math.sqrt(2.0 * self.num_classes)
        scale_2 = 1.0 / math.sqrt(self.d_hidden)
        self.W_1 = nn.Parameter(
            torch.randn(2 * self.num_classes, self.d_hidden, dtype=torch.float64) * scale_1
        )
        self.W_2 = nn.Parameter(
            torch.randn(self.d_hidden, self.num_classes, dtype=torch.float64) * scale_2
        )

    def forward(self, tokens: torch.Tensor, apply_quant: bool = True) -> torch.Tensor:
        """Forward pass on token indices (B, >=2) -> logits (B, num_classes)."""
        w_1 = self._q(self.W_1, apply_quant, param_idx=0)
        w_2 = self._q(self.W_2, apply_quant, param_idx=1)
        a = tokens[:, 0]
        b = tokens[:, 1]
        # Exact equivalent of one_hot([a, b]) @ W_1 without materializing dense one-hot vectors
        h = F.relu(w_1[a] + w_1[self.num_classes + b])
        return h @ w_2

    def clone_at_weights(self, weights: Dict[str, torch.Tensor]) -> "GrokMLP":
        clone = GrokMLP(
            num_classes=self.num_classes,
            d_hidden=self.d_hidden,
            quant_cfg=QuantConfig(mode="fp64"),
        ).to(device=self.W_1.device, dtype=torch.float64)
        with torch.no_grad():
            for name, p in clone.named_parameters():
                p.copy_(weights[name].to(device=p.device, dtype=torch.float64))
        return clone

    def compute_fourier_metrics(self, group_order: int) -> dict[str, float]:
        q_weights = self.named_quantized_weights()
        w_1_q = q_weights["W_1"][:group_order, :]
        w_2_q = q_weights["W_2"].transpose(0, 1)[:group_order, :]
        emb_m = _compute_fourier_concentration(w_1_q)
        unemb_m = _compute_fourier_concentration(w_2_q)
        return {
            "fourier_ipr": emb_m["fourier_ipr"],
            "fourier_gini": emb_m["fourier_gini"],
            "fourier_top5_frac": emb_m["fourier_top5_frac"],
            "fourier_unemb_ipr": unemb_m["fourier_ipr"],
            "fourier_unemb_gini": unemb_m["fourier_gini"],
        }


def build_model(
    arch: str,
    vocab_size: int,
    num_classes: int,
    quant_cfg: QuantConfig,
    d_model: int = 128,
    n_heads: int = 4,
    d_mlp: int = 512,
    d_hidden: int = 256,
) -> BaseGrokModel:
    if arch == "transformer":
        return GrokTransformer(
            vocab_size=vocab_size,
            num_classes=num_classes,
            d_model=d_model,
            n_heads=n_heads,
            d_mlp=d_mlp,
            quant_cfg=quant_cfg,
        )
    if arch == "mlp":
        return GrokMLP(
            num_classes=num_classes,
            d_hidden=d_hidden,
            quant_cfg=quant_cfg,
        )
    raise ValueError(f"Unknown architecture {arch!r}; expected 'transformer' or 'mlp'.")
