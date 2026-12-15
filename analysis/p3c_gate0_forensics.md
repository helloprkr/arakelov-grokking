# Phase 3C Gate 0 Forensics Report (`p3c_gate0_forensics.md`)

Generated locally from immutable Phase 3B artifacts (`runs/`) and `src/` at commit `1a213ee19a5699c23d23f229592705faae7b2bf0`.

## Executive Summary (The 4 Gate 0 Answers)

1. **Training Loss & Hyperparameters Audit:** Verified verbatim in `src/train.py` AND `30/30` Phase 3B `wd=0` Transformer `config.json` files (`p3b_h1_mod97*wd0*` + `p3b_h2_mod97*`) and `18/18` R5 MLP runs: **ALL trained with `barron_ce`**, `dtype=float64`, `optimizer=adamw`, `lr=1e-3`, `betas=[0.9, 0.98]`, **`adam_eps=1e-8`**, full-batch (`N_train=2823`, `N_val=6586`). **Automatic Config Adaptation:** `needs_barron_parity_runs = False` — no extra Barron parity runs needed; Phase 3B `wd=0` runs are reused directly.
2. **Architecture, Perturbation Sites, and Git Provenance:** `GrokTransformer` is strictly **no-LayerNorm, no-RMSNorm, no-bias** (`221,952` params across 9 tensors: `W_E, W_pos, W_Q, W_K, W_V, W_O, W_in, W_out, W_U`). In `matched_noise`, uniform noise is added ONLY when `self.training == True` and turned OFF during `model.eval()`. `git_dirty` is computed via `git status --porcelain`; pointing `--output-dir` outside the git clone keeps `git_dirty == False` when no files are written inside the repo.
3. **Norm-vs-Noise Washout & `dyadic_ste` Rounding-Error Calibration:**
   - **`matched_noise k=3` (`sigma=0.03608`):** `sigma / weight_rms` moves only from `0.464` (`init`) -> `0.310` (`mem`) -> `0.190` (`grok`) -> `0.162` (`final`), because total `||W||_F` grows modestly from `54.88` (`mem`) to `89.64` (`grok`, only `1.63x`) — noise is NEVER washed out before grokking.
   - **`matched_noise k=2` (`sigma=0.07217`):** `sigma / weight_rms` moves from `0.927` (`init`) -> `0.512` (`mem`) -> `0.298` (`grok`) -> `0.261` (`final`).
   - **`dyadic_ste` Rounding Error & Autocorrelation (post-`t_mem` 200-step replay):** At `k=3`, empirical `RMS(Q_k(W)-W) = 0.03741` (`1.037x` nominal `sigma_3`), with **lag-1 autocorrelation `Corr(e_t, e_{t-1}) = 0.9830`** and grid-flip rate `0.305%`/step! At `k=2`, empirical `RMS = 0.07654` (`1.061x` nominal `sigma_2`), **lag-1 autocorrelation `0.9840`**, grid-flip rate `0.301%`/step. This explains why `dyadic_ste` behaves nearly like static quantization offset rather than i.i.d. resampled noise!
4. **Tier-2 2L MLP `k_mlp` Calibration:** Recommended **`k_mlp = 2`**. k_mlp=2 (sigma=0.07217) gives sigma/weight_rms = 0.173 at wd=0 mem (vs Transformer k=3 reference 0.310), and memorizes cleanly under both matched_noise (t_mem=500) and dyadic_ste (t_mem=750).

---
## 1. Exact Code & Config Audit

- **Phase 3B `wd=0` TF runs (`N=30`):** losses=`{'barron_ce': 30}`, lrs=`{'0.001': 30}`, betas=`['[0.9, 0.98]']`, eps=`[1e-08]`, dtype=`{'float64': 30}`, optimizer=`{'adamw': 30}`, steps=`[50000]`, git_dirty=`{'True': 30, 'False': 0}`.
- **Phase 3B R5 2L MLP runs (`N=18`):** losses=`{'barron_ce': 18}`, lrs=`{'0.001': 18}`, betas=`['[0.9, 0.98]']`, eps=`[1e-08]`, dtype=`{'float64': 18}`, wd=`[1.0]`, steps=`[40000]`.
- **Full-batch training:** `N_train = 2823`, `N_val = 6586` (`train_frac = 0.3`).
- **Transformer (`GrokTransformer`):** `has_layernorm_or_rmsnorm=False`, `has_biases=False`, `matched_noise_train_only=True`, total params=`221952`.

| Tensor | Shape | Numel |
|---|---|---:|
| `W_E` | `[98, 128]` | 12544 |
| `W_pos` | `[3, 128]` | 384 |
| `W_Q` | `[128, 128]` | 16384 |
| `W_K` | `[128, 128]` | 16384 |
| `W_V` | `[128, 128]` | 16384 |
| `W_O` | `[128, 128]` | 16384 |
| `W_in` | `[128, 512]` | 65536 |
| `W_out` | `[512, 128]` | 65536 |
| `W_U` | `[128, 97]` | 12416 |

---
## 2. Existing `wd=0` Trajectory Forensics (All 3 Seeds)

| Arm | Seed | Milestone | Step | `||W||_F` | `RMS(W)` | `sum_log_inf` | `max|z|` | `train_loss` | `val_acc` | `grad_norm` | `sigma/RMS` |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `fp64` | 0 | `init` | 0 | 36.74 | 0.0780 | 20.44 | 0.6 | 4.59e+00 | 0.9% | 0.00e+00 | -- |
| `fp64` | 0 | `mem` | 250 | 60.20 | 0.1278 | 24.70 | 58.3 | 1.50e-03 | 5.6% | 1.90e-03 | -- |
| `fp64` | 0 | `final` | 50000 | 67.84 | 0.1440 | 25.69 | 148.1 | 2.58e-11 | 6.7% | 1.49e-10 | -- |
| `fp64` | 1 | `init` | 0 | 36.70 | 0.0779 | 20.33 | 0.8 | 4.59e+00 | 1.0% | 0.00e+00 | -- |
| `fp64` | 1 | `mem` | 250 | 60.02 | 0.1274 | 24.65 | 72.5 | 1.45e-03 | 3.8% | 1.80e-03 | -- |
| `fp64` | 1 | `final` | 50000 | 67.63 | 0.1436 | 25.66 | 182.6 | 2.57e-11 | 4.4% | 7.58e-11 | -- |
| `fp64` | 2 | `init` | 0 | 36.53 | 0.0775 | 20.28 | 0.7 | 4.59e+00 | 0.9% | 0.00e+00 | -- |
| `fp64` | 2 | `mem` | 250 | 60.03 | 0.1274 | 24.62 | 55.6 | 1.32e-03 | 4.5% | 1.58e-03 | -- |
| `fp64` | 2 | `final` | 50000 | 67.56 | 0.1434 | 25.62 | 136.5 | 2.56e-11 | 4.9% | 1.08e-10 | -- |
| `dyadic_ste_k1` | 0 | `init` | 0 | 13.90 | 0.0295 | 11.08 | 0.2 | 4.58e+00 | 1.0% | 0.00e+00 | 4.892 |
| `dyadic_ste_k1` | 0 | `mem` | 3250 | 66.13 | 0.1404 | 24.74 | 293.2 | 2.24e-02 | 96.3% | 8.21e-01 | 1.028 |
| `dyadic_ste_k1` | 0 | `val25` | 1250 | 52.59 | 0.1116 | 23.17 | 36.4 | 1.33e+00 | 25.6% | 2.40e+00 | 1.293 |
| `dyadic_ste_k1` | 0 | `val75` | 2500 | 61.86 | 0.1313 | 24.26 | 131.4 | 1.15e-01 | 83.3% | 1.13e+00 | 1.099 |
| `dyadic_ste_k1` | 0 | `grok` | 3250 | 66.13 | 0.1404 | 24.74 | 293.2 | 2.24e-02 | 96.3% | 8.21e-01 | 1.028 |
| `dyadic_ste_k1` | 0 | `final` | 50000 | 87.55 | 0.1858 | 26.88 | 5037.1 | 7.48e-22 | 99.7% | 2.65e-18 | 0.777 |
| `dyadic_ste_k1` | 1 | `init` | 0 | 13.38 | 0.0284 | 10.30 | 0.0 | 4.57e+00 | 1.0% | 0.00e+00 | 5.083 |
| `dyadic_ste_k1` | 1 | `mem` | 2500 | 61.86 | 0.1313 | 23.35 | 154.2 | 2.42e-02 | 95.4% | 5.86e-01 | 1.099 |
| `dyadic_ste_k1` | 1 | `val25` | 1500 | 53.21 | 0.1129 | 22.28 | 38.7 | 1.22e+00 | 33.8% | 3.05e+00 | 1.278 |
| `dyadic_ste_k1` | 1 | `val75` | 2000 | 58.26 | 0.1237 | 22.90 | 80.9 | 8.70e-02 | 87.5% | 5.15e-01 | 1.167 |
| `dyadic_ste_k1` | 1 | `grok` | 2500 | 61.86 | 0.1313 | 23.35 | 154.2 | 2.42e-02 | 95.4% | 5.86e-01 | 1.099 |
| `dyadic_ste_k1` | 1 | `final` | 50000 | 86.25 | 0.1831 | 26.20 | 3510.2 | 1.37e-22 | 99.7% | 5.29e-19 | 0.788 |
| `dyadic_ste_k1` | 2 | `init` | 0 | 12.99 | 0.0276 | 10.23 | 0.2 | 4.58e+00 | 1.0% | 0.00e+00 | 5.235 |
| `dyadic_ste_k1` | 2 | `mem` | 3250 | 63.58 | 0.1349 | 23.68 | 207.5 | 2.01e-02 | 95.5% | 4.47e-01 | 1.070 |
| `dyadic_ste_k1` | 2 | `val25` | 1500 | 52.49 | 0.1114 | 22.30 | 40.2 | 9.06e-01 | 38.7% | 2.73e+00 | 1.296 |
| `dyadic_ste_k1` | 2 | `val75` | 2250 | 58.18 | 0.1235 | 22.86 | 89.4 | 2.62e-01 | 75.5% | 1.70e+00 | 1.169 |
| `dyadic_ste_k1` | 2 | `grok` | 3250 | 63.58 | 0.1349 | 23.68 | 207.5 | 2.01e-02 | 95.5% | 4.47e-01 | 1.070 |
| `dyadic_ste_k1` | 2 | `final` | 50000 | 84.02 | 0.1783 | 26.03 | 4485.3 | 5.02e-18 | 99.8% | 2.56e-14 | 0.809 |
| `dyadic_ste_k2` | 0 | `init` | 0 | 39.52 | 0.0839 | 20.39 | 1.1 | 4.59e+00 | 1.0% | 0.00e+00 | 0.860 |
| `dyadic_ste_k2` | 0 | `mem` | 1250 | 73.17 | 0.1553 | 26.15 | 85.2 | 2.65e-02 | 10.0% | 5.24e-01 | 0.465 |
| `dyadic_ste_k2` | 0 | `val25` | 4000 | 84.80 | 0.1800 | 27.19 | 271.7 | 9.12e-03 | 25.7% | 2.16e-01 | 0.401 |
| `dyadic_ste_k2` | 0 | `final` | 50000 | 106.03 | 0.2251 | 28.45 | 1664.2 | 1.11e-17 | 69.9% | 1.16e-14 | 0.321 |
| `dyadic_ste_k2` | 1 | `init` | 0 | 39.47 | 0.0838 | 20.29 | 0.7 | 4.59e+00 | 1.0% | 0.00e+00 | 0.861 |
| `dyadic_ste_k2` | 1 | `mem` | 1500 | 75.14 | 0.1595 | 26.31 | 98.0 | 2.48e-02 | 19.1% | 3.88e-01 | 0.452 |
| `dyadic_ste_k2` | 1 | `val25` | 2750 | 81.37 | 0.1727 | 26.95 | 183.9 | 1.61e-02 | 25.7% | 4.02e-01 | 0.418 |
| `dyadic_ste_k2` | 1 | `val75` | 12250 | 98.58 | 0.2092 | 28.04 | 1045.7 | 1.92e-06 | 76.2% | 5.73e-01 | 0.345 |
| `dyadic_ste_k2` | 1 | `final` | 50000 | 101.17 | 0.2147 | 28.20 | 1202.5 | 3.62e-17 | 82.1% | 6.06e-14 | 0.336 |
| `dyadic_ste_k2` | 2 | `init` | 0 | 39.21 | 0.0832 | 20.21 | 0.7 | 4.59e+00 | 1.3% | 0.00e+00 | 0.867 |
| `dyadic_ste_k2` | 2 | `mem` | 1500 | 75.19 | 0.1596 | 26.30 | 101.0 | 2.71e-02 | 22.5% | 5.44e-01 | 0.452 |
| `dyadic_ste_k2` | 2 | `val25` | 2500 | 80.69 | 0.1713 | 26.88 | 161.3 | 1.27e-02 | 25.3% | 4.67e-01 | 0.421 |
| `dyadic_ste_k2` | 2 | `final` | 50000 | 101.42 | 0.2153 | 28.35 | 1263.8 | 9.55e-16 | 53.5% | 6.78e-13 | 0.335 |
| `dyadic_ste_k3` | 0 | `init` | 0 | 39.77 | 0.0844 | 21.13 | 0.7 | 4.60e+00 | 1.0% | 0.00e+00 | 0.427 |
| `dyadic_ste_k3` | 0 | `mem` | 250 | 58.56 | 0.1243 | 24.46 | 35.0 | 1.23e-01 | 5.1% | 6.16e-01 | 0.290 |
| `dyadic_ste_k3` | 0 | `final` | 50000 | 72.48 | 0.1539 | 25.99 | 150.0 | 3.49e-12 | 14.4% | 3.29e-10 | 0.235 |
| `dyadic_ste_k3` | 1 | `init` | 0 | 39.79 | 0.0845 | 21.05 | 1.0 | 4.60e+00 | 0.9% | 0.00e+00 | 0.427 |
| `dyadic_ste_k3` | 1 | `mem` | 250 | 58.70 | 0.1246 | 24.41 | 41.5 | 1.11e-01 | 11.4% | 5.68e-01 | 0.290 |
| `dyadic_ste_k3` | 1 | `val25` | 32000 | 71.68 | 0.1522 | 25.86 | 145.1 | 3.30e-11 | 25.0% | 1.73e-09 | 0.237 |
| `dyadic_ste_k3` | 1 | `final` | 50000 | 72.09 | 0.1530 | 25.92 | 144.3 | 5.28e-12 | 24.7% | 4.53e-10 | 0.236 |
| `dyadic_ste_k3` | 2 | `init` | 0 | 39.66 | 0.0842 | 21.04 | 0.8 | 4.60e+00 | 1.0% | 0.00e+00 | 0.429 |
| `dyadic_ste_k3` | 2 | `mem` | 250 | 58.76 | 0.1247 | 24.40 | 37.1 | 1.04e-01 | 3.1% | 6.29e-01 | 0.289 |
| `dyadic_ste_k3` | 2 | `final` | 50000 | 71.85 | 0.1525 | 25.86 | 141.2 | 1.16e-07 | 9.1% | 3.68e-06 | 0.237 |
| `matched_noise_k2` | 0 | `init` | 0 | 36.74 | 0.0780 | 20.44 | 0.6 | 4.59e+00 | 0.9% | 0.00e+00 | 0.925 |
| `matched_noise_k2` | 0 | `mem` | 2000 | 68.16 | 0.1447 | 24.93 | 78.1 | 1.71e-02 | 29.8% | 1.65e+00 | 0.499 |
| `matched_noise_k2` | 0 | `val25` | 1750 | 65.03 | 0.1380 | 24.64 | 52.0 | 1.04e-01 | 27.6% | 1.58e+00 | 0.523 |
| `matched_noise_k2` | 0 | `val75` | 11250 | 101.87 | 0.2162 | 27.18 | 906.9 | 1.55e-19 | 75.3% | 3.69e-01 | 0.334 |
| `matched_noise_k2` | 0 | `grok` | 32750 | 122.75 | 0.2606 | 28.85 | 3606.5 | 2.16e-93 | 95.3% | 2.64e+00 | 0.277 |
| `matched_noise_k2` | 0 | `final` | 50000 | 132.09 | 0.2804 | 29.53 | 6300.5 | 2.31e-199 | 96.9% | 2.78e-10 | 0.257 |
| `matched_noise_k2` | 1 | `init` | 0 | 36.70 | 0.0779 | 20.33 | 0.8 | 4.59e+00 | 1.0% | 0.00e+00 | 0.926 |
| `matched_noise_k2` | 1 | `mem` | 1750 | 65.39 | 0.1388 | 24.66 | 52.3 | 5.09e-02 | 29.4% | 1.80e+00 | 0.520 |
| `matched_noise_k2` | 1 | `val25` | 1750 | 65.39 | 0.1388 | 24.66 | 52.3 | 5.09e-02 | 29.4% | 1.80e+00 | 0.520 |
| `matched_noise_k2` | 1 | `val75` | 6000 | 88.24 | 0.1873 | 26.33 | 472.9 | 2.85e-12 | 76.0% | 5.78e-01 | 0.385 |
| `matched_noise_k2` | 1 | `grok` | 15000 | 103.44 | 0.2196 | 27.35 | 1433.0 | 1.31e-46 | 95.3% | 6.72e-01 | 0.329 |
| `matched_noise_k2` | 1 | `final` | 50000 | 127.17 | 0.2699 | 29.18 | 6485.7 | 7.89e-173 | 99.6% | 2.34e-33 | 0.267 |
| `matched_noise_k2` | 2 | `init` | 0 | 36.53 | 0.0775 | 20.28 | 0.7 | 4.59e+00 | 0.9% | 0.00e+00 | 0.931 |
| `matched_noise_k2` | 2 | `mem` | 1750 | 65.74 | 0.1395 | 24.73 | 51.4 | 7.89e-02 | 27.8% | 1.79e+00 | 0.517 |
| `matched_noise_k2` | 2 | `val25` | 1750 | 65.74 | 0.1395 | 24.73 | 51.4 | 7.89e-02 | 27.8% | 1.79e+00 | 0.517 |
| `matched_noise_k2` | 2 | `val75` | 10250 | 100.16 | 0.2126 | 27.05 | 803.7 | 8.27e-17 | 76.5% | 5.50e-01 | 0.339 |
| `matched_noise_k2` | 2 | `grok` | 25000 | 116.53 | 0.2473 | 28.37 | 2473.0 | 4.58e-85 | 95.2% | 4.26e-06 | 0.292 |
| `matched_noise_k2` | 2 | `final` | 50000 | 131.24 | 0.2786 | 29.49 | 5890.0 | 5.60e-176 | 97.9% | 1.85e-62 | 0.259 |
| `matched_noise_k3` | 0 | `init` | 0 | 36.74 | 0.0780 | 20.44 | 0.6 | 4.59e+00 | 0.9% | 0.00e+00 | 0.463 |
| `matched_noise_k3` | 0 | `mem` | 500 | 54.88 | 0.1165 | 23.72 | 23.9 | 6.34e-02 | 25.3% | 1.46e+00 | 0.310 |
| `matched_noise_k3` | 0 | `val25` | 500 | 54.88 | 0.1165 | 23.72 | 23.9 | 6.34e-02 | 25.3% | 1.46e+00 | 0.310 |
| `matched_noise_k3` | 0 | `val75` | 6250 | 74.14 | 0.1574 | 25.83 | 214.8 | 1.48e-12 | 75.6% | 1.40e-01 | 0.229 |
| `matched_noise_k3` | 0 | `grok` | 17000 | 85.29 | 0.1810 | 26.56 | 548.0 | 5.81e-13 | 95.1% | 5.89e-04 | 0.199 |
| `matched_noise_k3` | 0 | `final` | 50000 | 103.99 | 0.2207 | 28.08 | 2025.4 | 2.43e-62 | 99.0% | 9.88e-08 | 0.163 |
| `matched_noise_k3` | 1 | `init` | 0 | 36.70 | 0.0779 | 20.33 | 0.8 | 4.59e+00 | 1.0% | 0.00e+00 | 0.463 |
| `matched_noise_k3` | 1 | `mem` | 500 | 55.04 | 0.1168 | 23.69 | 23.0 | 7.70e-02 | 10.2% | 1.39e+00 | 0.309 |
| `matched_noise_k3` | 1 | `val25` | 1750 | 66.20 | 0.1405 | 25.06 | 82.6 | 2.90e-07 | 25.1% | 1.45e-01 | 0.257 |
| `matched_noise_k3` | 1 | `val75` | 12500 | 83.73 | 0.1777 | 26.49 | 427.2 | 1.13e-14 | 76.3% | 6.63e-04 | 0.203 |
| `matched_noise_k3` | 1 | `grok` | 22750 | 92.14 | 0.1956 | 27.07 | 805.1 | 5.95e-26 | 95.1% | 9.99e-03 | 0.184 |
| `matched_noise_k3` | 1 | `final` | 50000 | 106.09 | 0.2252 | 28.19 | 1893.2 | 4.00e-64 | 98.9% | 2.36e-25 | 0.160 |
| `matched_noise_k3` | 2 | `init` | 0 | 36.53 | 0.0775 | 20.28 | 0.7 | 4.59e+00 | 0.9% | 0.00e+00 | 0.465 |
| `matched_noise_k3` | 2 | `mem` | 500 | 54.72 | 0.1162 | 23.63 | 21.9 | 9.54e-02 | 15.4% | 1.44e+00 | 0.311 |
| `matched_noise_k3` | 2 | `val25` | 1000 | 61.35 | 0.1302 | 24.46 | 52.6 | 2.77e-05 | 26.3% | 3.74e-01 | 0.277 |
| `matched_noise_k3` | 2 | `val75` | 10000 | 79.95 | 0.1697 | 26.24 | 347.1 | 2.02e-11 | 75.5% | 1.34e-03 | 0.213 |
| `matched_noise_k3` | 2 | `grok` | 23500 | 91.48 | 0.1942 | 27.03 | 743.9 | 2.12e-29 | 95.3% | 6.70e-07 | 0.186 |
| `matched_noise_k3` | 2 | `final` | 50000 | 105.44 | 0.2238 | 28.10 | 1911.3 | 1.58e-59 | 98.3% | 1.15e-07 | 0.161 |

## 3. Norm-vs-Noise Washout Check (`matched_noise k=2, 3`, Per-Layer `sigma_k / weight_rms`)

### `matched_noise_k3` (`sigma_k = 0.03608`)

| Layer | `RMS(init)` | `RMS(mem, s0)` | `RMS(final, mean3)` | `sigma/RMS (init)` | `sigma/RMS (mem)` | `sigma/RMS (final)` | `RMS(fin)/RMS(mem)` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `W_E` | 0.0881 | 0.1780 | 0.3071 | 0.409 | 0.203 | 0.118 | 1.73x |
| `W_pos` | 0.0877 | 0.0931 | 0.0918 | 0.411 | 0.387 | 0.393 | 0.99x |
| `W_Q` | 0.0884 | 0.1052 | 0.1239 | 0.408 | 0.343 | 0.291 | 1.18x |
| `W_K` | 0.0881 | 0.1045 | 0.1403 | 0.410 | 0.345 | 0.257 | 1.34x |
| `W_V` | 0.0882 | 0.1324 | 0.2565 | 0.409 | 0.273 | 0.141 | 1.94x |
| `W_O` | 0.0883 | 0.1399 | 0.2666 | 0.409 | 0.258 | 0.135 | 1.91x |
| `W_in` | 0.0882 | 0.1224 | 0.2322 | 0.409 | 0.295 | 0.155 | 1.90x |
| `W_out` | 0.0442 | 0.0792 | 0.2083 | 0.817 | 0.456 | 0.173 | 2.63x |
| `W_U` | 0.0878 | 0.1436 | 0.2341 | 0.411 | 0.251 | 0.154 | 1.63x |

### `matched_noise_k2` (`sigma_k = 0.07217`)

| Layer | `RMS(init)` | `RMS(mem, s0)` | `RMS(final, mean3)` | `sigma/RMS (init)` | `sigma/RMS (mem)` | `sigma/RMS (final)` | `RMS(fin)/RMS(mem)` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `W_E` | 0.0881 | 0.2244 | 0.4057 | 0.819 | 0.322 | 0.178 | 1.81x |
| `W_pos` | 0.0877 | 0.1287 | 0.1170 | 0.823 | 0.561 | 0.617 | 0.91x |
| `W_Q` | 0.0884 | 0.0896 | 0.1132 | 0.816 | 0.805 | 0.637 | 1.26x |
| `W_K` | 0.0881 | 0.0998 | 0.1241 | 0.819 | 0.723 | 0.582 | 1.24x |
| `W_V` | 0.0882 | 0.1262 | 0.2789 | 0.818 | 0.572 | 0.259 | 2.21x |
| `W_O` | 0.0883 | 0.1395 | 0.3021 | 0.817 | 0.517 | 0.239 | 2.17x |
| `W_in` | 0.0882 | 0.1606 | 0.3021 | 0.819 | 0.449 | 0.239 | 1.88x |
| `W_out` | 0.0442 | 0.1262 | 0.2614 | 1.634 | 0.572 | 0.276 | 2.07x |
| `W_U` | 0.0878 | 0.1794 | 0.3082 | 0.822 | 0.402 | 0.234 | 1.72x |

## 4. Empirical `dyadic_ste` Rounding-Error Calibration & Lag-1 Autocorrelation

### A. Post-`t_mem` 200-Step Deterministic Replay (Seed 0)

| Arm | Window | Nominal `sigma_k` | Mean Emp `RMS(e_t)` | `Emp / Nom` | Mean Lag-1 `Corr(e_t, e_{t-1})` | Grid-Flip Rate / Step |
|---|---|---:|---:|---:|---:|---:|
| `dyadic_ste (k=2)` | `1250..1450` | 0.07217 | 0.07654 | 1.061x | 0.98397 | 0.301% |
| `dyadic_ste (k=3)` | `250..450` | 0.03608 | 0.03741 | 1.037x | 0.98298 | 0.305% |

### B. Final Checkpoints (`step=50k`, All 3 Seeds)

| Arm | Seed | Nominal `sigma_k` | Final Emp `RMS(Q-W)` | `Emp / Nom` | Zero Fraction `Q==0` |
|---|---:|---:|---:|---:|---:|
| `dyadic_ste_k1` | 0 | 0.14434 | 0.11420 | 0.791x | 87.3% |
| `dyadic_ste_k1` | 1 | 0.14434 | 0.10976 | 0.760x | 88.5% |
| `dyadic_ste_k1` | 2 | 0.14434 | 0.10896 | 0.755x | 88.8% |
| `dyadic_ste_k2` | 0 | 0.07217 | 0.07718 | 1.070x | 49.5% |
| `dyadic_ste_k2` | 1 | 0.07217 | 0.07714 | 1.069x | 51.4% |
| `dyadic_ste_k2` | 2 | 0.07217 | 0.07822 | 1.084x | 51.3% |
| `dyadic_ste_k3` | 0 | 0.03608 | 0.03804 | 1.054x | 36.5% |
| `dyadic_ste_k3` | 1 | 0.03608 | 0.03808 | 1.055x | 36.6% |
| `dyadic_ste_k3` | 2 | 0.03608 | 0.03801 | 1.053x | 36.8% |

## 5. Tier-2 2L MLP Scale Calibration (`mod_add_97`)

- **Transformer `k=3` reference:** `sigma_3 = 0.03608`, `sigma_3 / weight_rms` = `0.464` (`init`), `0.310` (`mem`).
- **2L MLP `weight_rms`:** `init = 0.0687` (`W_1=0.0720`, `W_2=0.0628`), `mem (R5 wd=1) = 0.3501`, `mem (wd=0 fp64) = 0.4172` (`W_1=0.4069`, `W_2=0.4371`).

| Candidate `k_mlp` | `sigma_k` | `sigma/RMS (init)` | `sigma/RMS (wd=0 mem)` | `wd=0` `matched_noise` `t_mem` (1500-step probe) | `wd=0` `dyadic_ste` `t_mem` (1500-step probe) |
|---|---:|---:|---:|---:|---:|
| `k=2` | 0.07217 | 1.050 | 0.173 | 500 (end tr=100.0%) | 750 (end tr=100.0%) |
| `k=3` | 0.03608 | 0.525 | 0.086 | 500 (end tr=100.0%) | 500 (end tr=100.0%) |
| `k=4` | 0.01804 | 0.262 | 0.043 | 500 (end tr=100.0%) | 500 (end tr=100.0%) |

**Selected `k_mlp`:** **`k_mlp = 2`** — k_mlp=2 (sigma=0.07217) gives sigma/weight_rms = 0.173 at wd=0 mem (vs Transformer k=3 reference 0.310), and memorizes cleanly under both matched_noise (t_mem=500) and dyadic_ste (t_mem=750).
