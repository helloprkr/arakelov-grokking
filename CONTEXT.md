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

### Cloud Colab A100 (Phase 3)
- Native hardware FP64 Tensor Cores (`--device cuda`, `float64`), `--workers 4` with deterministic `CUBLAS_WORKSPACE_CONFIG=:4096:8` (verified bit-exact `max_abs_diff = 0.000e+00` vs `--workers 1`, `1.65×` throughput speedup).
- **Phase 3A Pre-Flight (25/25 completed cleanly on A100):** Validated H2 monotonic `wd=0` ladder (`fp64` 6.7% → `k=2` 72.8%), sharp non-abelian `s5_comp` grokking (`dyadic_ste k=5` 100.0% at step 35k vs `fp64` 0.8%), `fp32` Softmax Collapse control (`maxZ=110.8` vs `46.9`), H5 mechanism signal (`matched_noise` fastest at `wd=1.0` despite uncompressed `H_layer ≈ 450`), and SGLD $\gamma$-sensitivity across $\gamma \in \{100, 300, 1000\}$.
- **Phase 3B SGLD Localization Default (`llc_localization = 300.0` for Transformers):**
  - Rationale: Phase 3A $\gamma$-sensitivity showed consistent LLC rank ordering across $\gamma \in \{100, 300, 1000\}$ on grokked checkpoints, while $\gamma = 1000$ compressed post-grok LLCs down to an $\approx 0.10$ saturation floor (`fp64` final LLC $\approx 0.06$). Lowering to $\gamma = 300.0$ cleanly lifts post-grok resolution off the floor without instability.
  - Local `mem`-milestone verification (step 250, exact reproduction of saved pilot checkpoints on `mod_add_97` Transformer, `wd=1.0`, `llc_lr=1.5e-5`, 4 chains):
    - `dyadic_k4` at `mem`: $\gamma=1000 \Rightarrow \text{LLC}=233.76 \pm 2.66$ (`drift=0.025`, `exploded=False`); $\gamma=300 \Rightarrow \text{LLC}=579.22 \pm 4.45$ (`drift=0.191`, `dist=22.55`, `max_dL=1.94`, `exploded=False`).
    - `fp64` at `mem`: $\gamma=1000 \Rightarrow \text{LLC}=213.85 \pm 0.79$ (`drift=0.010`, `exploded=False`); $\gamma=300 \Rightarrow \text{LLC}=590.53 \pm 2.60$ (`drift=0.193`, `dist=22.54`, `max_dL=1.98`, `exploded=False`).
  - Therefore `llc_localization = 300.0` is locked as the Phase 3B Transformer default (both `mod_add_97`/`mod_add_77` at `llc_lr=1.5e-5` and `s5_comp` at `llc_lr=1.0e-5`), while 2-layer MLPs retain their calibrated `llc_lr=5.0e-4, llc_localization=30.0`.
- **Pre-Phase-3B Performance Engineering (100% bit-exact):**
  - Vectorized `src/height.py` via IEEE-754 `uint64` bit-level `e_min` extraction, early-exit `math.gcd` with compiled C `np.gcd.reduce` fallback, and `np.ldexp` Frobenius scaling: **76×–93× speedup** on `network_height_stats` (`385 ms → 4.1 ms` on `fp64`, `250 ms → 3.3 ms` on `dyadic_ste k=4`).
  - Cached device `int64` exponent scalars in `src/quant.py` (eliminating 18 per-step H2D copies in `dyadic_ste`), batched per-step finiteness syncs and gated `grad_norm` computation to log steps in `src/train.py`, and deduplicated `named_quantized_weights()` calls in `compute_fourier_metrics`.
- **Phase 3B Tightened Full Grid (`configs/full_grid.yaml`):** Reduced from 390 runs to high-signal multi-seed coverage of H1–H5 (ordered longest-first for optimal 4-worker A100 bin packing); awaits user sign-off before Colab launch.
