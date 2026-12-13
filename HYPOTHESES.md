# Preregistered Hypotheses & Falsification Criteria (Lane D)
**Committed to Git before running any pilot or multi-seed sweeps.**

## Core Research Question
Stored fixed-point neural network weights $W \in 2^{-k}\mathbb{Z}^N$ possess both an Archimedean norm $\|W\|_F$ (regularized by weight decay $\lambda$) and a 2-adic norm $\|W\|_2 \le 2^k$ (bounded by fractional bit depth $k$). Together they define the exact projective Arakelov height
$$h_{\mathrm{Ar}}(W) = \log \|W\|_F + \log \|W\|_2 + \sum_{p>2} \log \|W\|_p = \log \|W\|_F - e_{\min}\log 2 - \log g_{\mathrm{odd}}.$$

For bias-free, LayerNorm-free homogeneous neural networks, each weight matrix $W_\ell$ carries exact layer-wise projective scale symmetry ($W_1 \to c W_1,\, W_2 \to c^{-1} W_2$). Therefore, our **primary network-level complexity predictor** is the sum of per-layer projective Arakelov heights
$$H_{\mathrm{layer}}(W) = \sum_{\ell} h_{\mathrm{Ar}}(W_\ell)$$
(alongside parameter-weighted mean per-parameter height $\bar{h}_{\mathrm{layer}}$), while global concatenated $h_{\mathrm{Ar}}(\mathrm{vec}(W))$ and per-layer affine height $\sum_\ell h_{\mathrm{Ar}}([1 : W_\ell])$ are logged as secondary diagnostics.

With Softmax Collapse eliminated via Barron et al. (2026, `arXiv:2610.31642v3`) exact hard-target cross-entropy in `float64`, we test whether grokking and Local Learning Coefficient (LLC) dynamics are governed by the **joint Arakelov height budget** rather than either place independently.

## Primary Hypotheses

### H1 (2D Height-Collapse Hypothesis)
Across the 2D grid of weight decay $\lambda$ and dyadic precision $k$ on modular addition ($\mathbb{Z}/97\mathbb{Z}$, $\mathbb{Z}/77\mathbb{Z}$) and non-abelian group composition ($S_5$):
- **Prediction:** Post-memorization grokking onset $\log t_{\mathrm{grok}}$ and final test accuracy are predicted with strictly higher cross-validated $R^2$ by the per-layer projective Arakelov height $H_{\mathrm{layer}}(W)$ (measured at memorization / transition) than by $\sum_\ell \log \|W_\ell\|_F$ alone or $k$ alone.
- **Falsification:** If $\sum_\ell \log \|W_\ell\|_F$ alone matches or exceeds $H_{\mathrm{layer}}(W)$ in cross-validated $R^2$ across all $k$, H1 is **falsified** (meaning 2-adic truncation does not act symmetrically with Archimedean norm).

### H2 (Pure 2-adic Grokking at $\lambda = 0$)
- **Prediction:** Under bug-free `float64` Barron CE with **zero weight decay ($\lambda = 0$)**, no LayerNorm, and no biases, restricting weights to a tight dyadic grid $W \in 2^{-k}\mathbb{Z}$ ($k \in \{3, 4, 5, 6\}$) either induces genuine grokking (test acc $> 95\%$ after memorization) or cleanly fails across all $k$.
- **Optimizer sensitivity controls:** To rule out Adam step-size stalling near rounding thresholds $2^{-(k+1)}$, the $\lambda = 0$ slice explicitly includes `lr=3e-4` AdamW and SGD + momentum (`0.9`) ablations alongside canonical AdamW (`lr=1e-3`).
- **Why both outcomes are publishable:**
  - *If confirmed:* Demonstrates genuine weight-decay-free grokking driven purely by the 2-adic place, free of Softmax Collapse slingshots.
  - *If falsified:* Refutes naive equivalence between bit-depth compression and weight decay (e.g., $I = \log(\lambda/\delta)$ heuristics), proving Archimedean gradient smoothing plays a structurally distinct role from discrete 2-adic truncation.

### H3 (Fixed-Point Dyadic vs. Floating-Point Mantissa Divergence)
We test two explicit matched bit-width controls under identical weight decay $\lambda > 0$:
- **H3a (Matched total storage bits $B$):** Signed fixed-point `dyadic_ste(k)` ($1$ sign + $I=2$ integer + $k$ fractional bits $\Rightarrow B = 3 + k$) vs. IEEE-style mini-float `float_mantissa_ste_bounded(m, E=4)` ($1$ sign + $4$ exponent + $m$ explicit mantissa bits $\Rightarrow B = 5 + m$), matched via $m = k - 2$ (e.g., 8-bit `Q3.5` vs `E4M3`, 6-bit `Q3.3` vs `E4M1`, 10-bit `Q3.7` vs `E4M5`).
- **H3b (Matched local precision, unbounded exponent):** `dyadic_ste(k)` vs. `float_mantissa_ste(m=k)` with unbounded dyadic exponent (identical relative step size $2^{-k}$ near $|w| \sim 1$, plus free unbounded exponent bits).
- **Prediction:** Fixed-point dyadic weights (capped $\|W\|_2 \le 2^k$) exhibit strictly stronger projective Arakelov height compression during grokking than floating-point mantissa weights (unbounded $\|W\|_2$), with divergent grokking trajectories.

### H4 (LLC–Height Coupling)
- **LLC measurement convention:** At every checkpoint, SGLD is run in continuous `float64` on the **smooth, unquantized loss $L(w)$** localized around the quantized parameter point $w^* = W_q$ via $\frac{\gamma}{2}\|w - W_q\|_2^2$ (preserving Langevin detailed balance; never differentiating/sampling through discontinuous `round()`). Secondary pilot diagnostics also verify LLC around $W_{\text{master}}$.
- **Prediction:** Across grokking trajectories, the drop in Local Learning Coefficient $\Delta \mathrm{LLC}$ correlates positively with the drop in per-layer projective Arakelov height $\Delta H_{\mathrm{layer}}(W)$ across both the $\lambda$ and $k$ axes, linking Diophantine complexity directly to Watanabe's singular geometry.

## Mandatory Negative Controls
1. **Shuffled-Label Control:** Random labels on $\mathbb{Z}/97\mathbb{Z}$ (and $\mathbb{Z}/31\mathbb{Z}$ in unit tests) MUST remain at chance test accuracy ($\approx 1/N$) across all $(\lambda, k)$.
2. **Standard CE vs. Barron CE Control:** Confirm on at least one reference slice that standard `F.cross_entropy` exhibits Softmax Collapse / gradient-vanishing / slingshot instability when margins exceed the precision cliff, whereas Barron CE eliminates it.

## Canonical Model & Dataset Preregistration
- **Primary model:** 1-layer, 4-head ReLU Transformer (`d_model=128`, `d_head=32`, `d_mlp=512`, no LayerNorm, no biases).
- **Secondary model:** 2-layer ReLU MLP (`d_hidden=256`, no biases).
- **Datasets (deterministic splits):** `mod_add_97` (30/70), `mod_add_77` (30/70), `s5_comp` (40/60), plus `mod_add_31` (30/70) for smoke/leakage verification.
- **Canonical optimizer:** Full-batch AdamW (`lr=1e-3`, `betas=(0.9, 0.98)`, `eps=1e-8`, 40k steps).
