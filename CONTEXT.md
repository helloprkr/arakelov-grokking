# Project Context & Execution Decisions (Lane D)

## 1. Locked Design Decisions (Preregistered)

1. **Global vs. per-layer Arakelov height + exact arithmetic:**
   - **Primary predictor (H1 & H4):** Sum of per-layer projective Arakelov heights $H_{\mathrm{layer}}(W) = \sum_\ell h_{\mathrm{Ar}}(W_\ell)$ and parameter-weighted mean $\bar{h}_{\mathrm{layer}}$. Homogeneous bias-free, LayerNorm-free ReLU / Transformer layers have exact layer-wise scaling symmetry ($W_1 \to c W_1,\, W_2 \to c^{-1} W_2$), which preserves each $h_{\mathrm{Ar}}(W_\ell)$ individually.
   - **Secondary diagnostics (logged alongside):** Global concatenated $h_{\mathrm{Ar}}(\mathrm{vec}(W))$ and per-layer affine height $\sum_\ell h_{\mathrm{Ar}}([1 : W_\ell])$.
   - **Zero-overflow exact implementation:** Use Python's exact `float.as_integer_ratio()` to decompose every nonzero finite float $x = m_{\text{odd}} \cdot 2^e$ ($m_{\text{odd}}$ odd). With $e_{\min} = \min_{x_i \neq 0} e_i$ and $g_{\text{odd}} = \gcd(\{|m_{\text{odd}, i}|\})$:
     $$h_{\mathrm{Ar}}(W) = \log \|W\|_F - e_{\min}\log 2 - \log g_{\text{odd}}$$
     using scaled Frobenius norm + arbitrary-precision Python `int` for `gcd`. Never overflows `int64` even across $2^{300}$ dynamic range; Product Formula invariance holds to machine epsilon ($\sim 10^{-15}$).

2. **Exact bit-width matching for H3:**
   - **H3a — Matched total storage bits $B$:** Signed fixed-point `dyadic_ste(k)` ($1$ sign + $I=2$ integer + $k$ fractional $\Rightarrow B = 3 + k$) vs. IEEE-style mini-float `float_mantissa_ste_bounded(m, E=4)` ($1$ sign + $4$ exponent + $m$ explicit mantissa $\Rightarrow B = 5 + m$), so **$m = k - 2$** (`Q3.5` vs `E4M3`, `Q3.3` vs `E4M1`, `Q3.7` vs `E4M5`).
   - **H3b — Matched local precision ($m = k$, unbounded exponent):** `float_mantissa_ste(m=k)` gives identical relative step size $2^{-k}$ around $|w| \sim 1$ plus free unbounded exponent bits, isolating the bounded 2-adic place $\|W\|_2 \le 2^k$.

3. **SGLD LLC convention on quantized checkpoints:**
   - **Primary convention:** Never run SGLD through discontinuous `round()`. At every checkpoint, take the quantized parameter point $w^* = W_q$ and run continuous `float64` SGLD on the **smooth, unquantized loss $L(w)$** localized around $W_q$ via $\frac{\gamma}{2}\|w - W_q\|_2^2$, preserving Langevin detailed balance.
   - **Secondary pilot diagnostic:** Also evaluate LLC around $W_{\text{master}}$ on pilot checkpoints to verify both sit in the same basin.

4. **Canonical training setup:**
   - **Primary model:** 1-layer, 4-head ReLU Transformer (`d_model=128`, `d_head=32`, `d_mlp=512`, no LayerNorm, no biases).
   - **Secondary model:** 2-layer ReLU MLP (`d_hidden=256`, no biases).
   - **Datasets & splits:** `mod_add_97` (30/70), `mod_add_77` (30/70), `s5_comp` (40/60), plus `mod_add_31` (30/70) for smoke/leakage tests.
   - **Optimizer:** Full-batch AdamW (`lr=1e-3`, `betas=(0.9, 0.98)`, `eps=1e-8`, 40k steps). On the H2 ($\lambda=0$) slice, include `lr=3e-4` AdamW and SGD + momentum (`0.9`) ablations.

5. **Verified Citation:**
   - Jonathan T. Barron, Dan Gnanapragasam, and Michael Tschannen (Google DeepMind), *"A Fix for Softmax and Cross-Entropy"*, `arXiv:2610.31642v3`, Oct 29, 2026 (v1: Oct 22, 2026), DOI `10.48550/arXiv.2610.31642` (Errata citing Maaz 2026, `arXiv:2610.36427`).

## 2. Compute & Runner Architecture

### Local Apple M4 Max (Phase 0, 1, & 2)
- 16 cores (12P + 4E), 48 GB RAM, `cpu` `float64` (never `mps`).
- `scripts/run_sweep.py` uses atomic per-run directories `runs/<run_id>/`, writes `summary.json`, and touches `DONE` only after completion so sweeps are 100% resumable and portable across local M4 Max and Colab A100.
- For `--workers N` ($N > 1$), enforces `torch.set_num_threads(1)` and single-threaded OpenMP/BLAS per worker (`OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `VECLIB_MAXIMUM_THREADS=1`) to avoid thread oversubscription on M4 Max.
- Overnight macOS invocation pattern:
  ```bash
  caffeinate -ims nice -n 10 env \
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
    uv run python scripts/run_sweep.py --config configs/pilot_grid.yaml --workers 8
  ```

### Cloud Colab A100 (Phase 3 — Awaits User Confirmation)
- Native hardware FP64 Tensor Cores (`--device cuda`, `float64`).
- Full multi-seed 2D sweep (`configs/full_grid.yaml`) runs only after Gate 1 (`pytest tests/ -v` 100% green) and Phase 2 local pilot verification are approved by the user.
