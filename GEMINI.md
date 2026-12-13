# Project Constitution: Projective Arakelov Height in Grokking (Lane D)

You are acting as a rigorous scientific software engineer and numerical analyst.
The goal of this repository is a verifiable, reproducible arXiv preprint + public GitHub repo.
Accuracy and falsifiability outrank speed or "exciting" results.

## 1. Non-Negotiable Scientific & Engineering Rules
1. **NO MOCKED OR HAND-TYPED RESULTS:** Every number, table, and plot in `paper/` MUST be auto-generated directly from immutable run logs in `runs/` via `analysis/build_paper_artifacts.py`. Never hard-code metrics into LaTeX or Markdown.
2. **NO SILENT FALLBACKS:** Never silently downgrade `float64` to `float32`, never catch and swallow NaNs, and never silently skip failed seeds. Crash loudly on any numerical anomaly.
3. **DEVICE & DTYPE POLICY:**
   - Default compute dtype for ALL activations, logits, loss, and SGLD/LLC estimation: `torch.float64`.
   - Local Apple Silicon M4 Max: run on `cpu` (`float64`) for unit tests, verification, and local pilot sweeps. DO NOT use `mps` (lacks `float64`). When running multi-worker local sweeps (`--workers N`, `N > 1`), enforce `torch.set_num_threads(1)` and single-threaded BLAS per worker.
   - Cloud sweeps (Colab A100): run on `cuda` (`float64`, utilizing A100 native FP64).
   - Determinism: set `torch.manual_seed`, `np.random.seed`, and `torch.use_deterministic_algorithms(True)` on every run; log the exact git commit SHA, hardware, PyTorch version, and RNG seed in every `metrics.jsonl` / `summary.json`.
4. **ANTI-LEAKAGE & RED-TEAM GATING:** Do NOT launch any multi-seed sweep or cloud GPU run until `pytest tests/ -v` passes 100%, including:
   - `test_product_formula.py`: exact scale invariance `|h_Ar(alpha * W) - h_Ar(W)| < 1e-14` across extreme dynamic ranges (no `int64` overflow).
   - `test_barron_softmax.py`: gradient sum-to-zero `< 1e-14` at extreme logits `[9, -9, -9]` and `[50, -50, -50]`, wrong logits `[-50, 50, 0]`, AND zero NaNs on masked `-inf` logits `[5.0, -inf, -inf]` via `torch.autograd.grad`.
   - `test_quant.py`: `||W_q||_2 <= 2^k` strictly for `dyadic_ste`, exact STE gradient flow, and both H3a (`E=4, m=k-2`) and H3b (`m=k`, unbounded exponent) mini-float quantizers.
   - `test_no_leakage.py`: shuffled-label control MUST stay within chance accuracy (`1/N ± 3*SE`).
   - `test_llc_calibration.py`: SGLD LLC estimator MUST recover the known analytical RLCT of a toy reduced-rank regression model within ±15% before being applied to neural networks.

## 2. Exact Mathematical Specifications (Do NOT "Simplify" These Formulas!)

### A. Barron et al. (2026, arXiv:2610.31642v3) Bug-Free Hard-Target Cross-Entropy
Reference: Jonathan T. Barron, Dan Gnanapragasam, Michael Tschannen (Google DeepMind), *"A Fix for Softmax and Cross-Entropy"*, `arXiv:2610.31642v3` (Oct 29, 2026; v1 Oct 22, 2026), DOI `10.48550/arXiv.2610.31642` (Errata citing Maaz 2026, `arXiv:2610.36427`).

Do NOT replace this with `F.cross_entropy` or `softplus(log(s))` (the latter causes NaN gradients when `s=0`, per Barron et al. Errata / Maaz 2026). Implement verbatim in `src/losses.py`:
- Given logits `z` of shape `(..., K)` in `float64` and integer targets `t` of shape `(...)`:
  1. `z_t = z.gather(-1, t.unsqueeze(-1))`
  2. `is_t = F.one_hot(t, num_classes=z.shape[-1]).to(torch.bool)`
  3. `shifted = torch.where(is_t, torch.zeros_like(z), z - z_t)`
  4. `b = shifted.max(dim=-1, keepdim=True).values.detach()`  # Note: b >= 0 always; detached so dL/db = 0 avoids argmax subgrad issues
  5. `exp_others = torch.where(is_t, torch.zeros_like(z), torch.exp(shifted - b))`
  6. `s = exp_others.sum(dim=-1)`
  7. `loss = b.squeeze(-1) + torch.log1p(s + torch.expm1(-b.squeeze(-1)))`
- Also provide `barron_log_softmax` and `standard_cross_entropy` (strictly as an ablation control to confirm removal of Softmax Collapse / slingshots).

### B. Exact Projective Arakelov Height (`src/height.py`)
For any nonzero finite tensor $W$ of dyadic rationals (including all finite IEEE-754 floats):
- Use Python's exact `float.as_integer_ratio()` to decompose every nonzero entry $x_i = m_{\text{odd}, i} \cdot 2^{e_i}$ with odd integer $m_{\text{odd}, i} \neq 0$ and integer exponent $e_i \in \mathbb{Z}$.
- With $e_{\min} = \min_{x_i \neq 0} e_i$ (so $\|W\|_2 = 2^{-e_{\min}} = 2^{k_{\text{eff}}}$) and $g_{\text{odd}} = \gcd(\{|m_{\text{odd}, i}|\})$ computed in Python arbitrary-precision `int`:
  $$h_{\mathrm{Ar}}(W) = \log \|W\|_F - e_{\min}\log 2 - \log g_{\text{odd}}$$
  using a scaled Frobenius norm $\log \|W\|_F = \log s + \frac{1}{2}\log \sum_i (x_i / s)^2$ ($s = \max_i |x_i|$) so it never overflows or underflows even across a $2^{300}$ dynamic range, and satisfies Product Formula invariance to machine epsilon ($\sim 10^{-15}$).
- **Network-Level Conventions:**
  - **Primary predictor (H1 & H4):** Sum of per-layer projective Arakelov heights $H_{\mathrm{layer}}(W) = \sum_\ell h_{\mathrm{Ar}}(W_\ell)$ and parameter-weighted mean per-parameter height $\bar{h}_{\mathrm{layer}}$. (Matches exact layer-wise scaling symmetry of bias-free, LayerNorm-free ReLU / Transformer layers.)
  - **Secondary diagnostics (always logged):** Global concatenated $h_{\mathrm{Ar}}(\mathrm{vec}(W))$ and per-layer affine height $\sum_\ell h_{\mathrm{Ar}}([1 : W_\ell])$ (plus `affine_height_bits`).
- Implement `exact_arakelov_height_rational`, `decomposed_height_stats` (logging `log_norm_inf`, `log_norm_2`, `log_odd_gcd_corr`, `h_Ar_total`, `h_rms_bits`, `affine_height`, `affine_height_bits`), and `network_height_stats`.

### C. Dyadic Fixed-Point vs. Floating-Point Weight Quantization (`src/quant.py`)
To isolate the 2-adic place of the WEIGHTS cleanly from activation/softmax precision (activations, attention, and Barron CE remain in `float64`):
- **Fixed-Point Dyadic QAT (`mode="dyadic_ste"`):** Maintain `float64` master weights `W_master`. In forward pass, quantize weights ONLY to $W_q = \mathrm{round}(W_{\text{master}} \cdot 2^k) / 2^k$ using Straight-Through Estimator (`W_q = W_master + (W_q - W_master).detach()`). Hard-caps $\|W_q\|_2 \le 2^k$. Optional saturation clamp for H3a total bit-budget matching ($1$ sign + $I=2$ integer + $k$ fractional bits $\Rightarrow B = 3 + k$, range $[-4, 4 - 2^{-k}]$).
- **Floating-Point Mantissa Baselines:**
  - **H3a (`mode="float_mantissa_ste_bounded"`, matched total storage bits $B$):** IEEE-style mini-float with $1$ sign + $E=4$ exponent bits + $m$ explicit mantissa bits ($B = 5 + m$), matched to fixed-point $B = 3 + k$ via $m = k - 2$ (e.g., 8-bit `Q3.5` vs `E4M3`, 6-bit `Q3.3` vs `E4M1`, 10-bit `Q3.7` vs `E4M5`).
  - **H3b (`mode="float_mantissa_ste"`, matched local precision):** $m = k$ explicit significand bits with unbounded dyadic exponent (same relative precision $2^{-k}$ around $|w| \sim 1$, unbounded $\|W\|_2$).
- **Unquantized Baseline (`mode="fp64"`):** $k = \infty$.

### D. Local Learning Coefficient (`src/llc.py`)
- Clean, deterministic, self-contained `float64` SGLD LLC estimator (following Lau et al. 2025 / Watanabe SLT).
- **Quantized Checkpoint Convention:** NEVER run SGLD through discontinuous `round()`. At every checkpoint, take the quantized parameter vector $w^* = W_q$ and run continuous `float64` SGLD on the **smooth, unquantized loss $L(w)$** localized around $W_q$ with $\frac{\gamma}{2}\|w - W_q\|_2^2$. This preserves Langevin detailed balance and rigorously measures the local singular geometry at $W_q$. Also support evaluating around $W_{\text{master}}$ as a pilot diagnostic.
- Every LLC estimate MUST report: `llc_mean`, `llc_std`, `llc_se` across independent SGLD chains ($\ge 4$ chains), trace stability diagnostic (first-half vs. second-half chain drift), and acceptance/explosion checks.

### E. Canonical Models, Datasets, and Training Setup
- **Primary model:** 1-layer, 4-head ReLU Transformer (`d_model=128`, `d_head=32`, `d_mlp=512`, **no LayerNorm**, **no biases** so layer homogeneity is exact), matching Nanda et al. (2023) and Barron et al. (2026), with exact Fourier spectral concentration (Gini / IPR) hooks on $\mathbb{Z}/n\mathbb{Z}$.
- **Secondary model:** 2-layer ReLU MLP (`d_hidden=256`, **no biases**).
- **Datasets (deterministic splits):** `mod_add_97` (30/70), `mod_add_77` (30/70), `s5_comp` (40/60), plus `mod_add_31` (30/70) for fast smoke/leakage tests, all supporting `shuffled_labels=True`.
- **Optimizer:** Full-batch AdamW (`lr=1e-3`, `betas=(0.9, 0.98)`, `eps=1e-8`, 40k steps canonical). On H2 ($\lambda=0$) slice, include `lr=3e-4` and SGD+momentum (`0.9`) ablations.

## 3. Repository Structure
```text
src/       -> height.py, losses.py, quant.py, models.py, tasks.py, train.py, llc.py
scripts/   -> run_sweep.py (atomic DONE sentinel, resumable, M4 Max single-thread worker control)
tests/     -> test_product_formula.py, test_barron_softmax.py, test_no_leakage.py, test_llc_calibration.py, test_quant.py
configs/   -> pilot_grid.yaml, full_grid.yaml
runs/      -> immutable run artifacts (gitignored if large, synced to Drive/releases)
analysis/  -> build_paper_artifacts.py, stats_collapse.py
paper/     -> main.tex, references.bib, generated/ (auto-generated .tex tables & .pdf figures)
```
