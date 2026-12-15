# Phase 3B Statistical Verdicts & Hypothesis Scorecard (`VERDICT.md`)

**Evaluation stance:** Hostile peer-reviewer & forensic statistician. Preregistered definitions from `HYPOTHESES.md` (commit `623a407`) are evaluated verbatim first; all additional tests are tagged `[EXPLORATORY]`. Zero runs censored: all 3 seeds (`s0, s1, s2`) and exact grokking counts (`k/3`) are reported everywhere.
**Exact Weil height identity:** `h(p/q) = ln max(|p|, |q|) = ln max(1, |w|_∞) + Σ_{ℓ prime} ln max(1, |w|_ℓ)`
**Exact 2-adic column discipline:** Every non-Archimedean 2-adic quantity (`Σ ln ||W_ℓ||_{2-adic}`) is read verbatim from the logged `sum_log_norm_2` column (`src/height.py`), never Euclidean/spectral 2-norm.

## Executive Verdict Scorecard

| Hypothesis | Preregistered Claim | Strict Verdict | Core Quantitative Evidence |
|---|---|---:|---|
| **H1** | 2D Height-Collapse (`H_layer` beats `Σ ln||W||_F` & `k` in CV $R^2$) | **`FALSIFIED`** | Within `dyadic_ste` (N=33/60 grokked), at `t_mem` `H_layer` LOCO-CV $R^2=-0.469$ vs `Σ ln||W||_F` $R^2=-0.192$ and `Σ ln||W||_2-adic` $R^2=-0.399$; including `fp64` (N=36/72) collapses `H_layer` LOCO-CV $R^2$ to $-14.329$ (vs `Σ ln||W||_F` $-0.184$), $\hat{\beta}_2/\hat{\beta}_1 = 0.047$ (95% cell CI `[0.008, 0.119]` rejects 1:1), and `[EXPLORATORY]` out-of-method RMSE on `matched_noise` (`wd=1`) is `9.85` log-steps. |
| **H2** | Pure 2-adic grokking at `λ=0` ($k \in \{3,4,5,6\}$, $>95\%$ post-mem) | **`FALSIFIED`** | `0/9` grokked in preregistered $k \in \{3,4,5\}$ (max `25.3%`); `0/3` reached `>95%` at $k=2$ (`54.9%–82.2%`, mean final-10k slope `+0.02` pp); `k=1` reached `>=99.8%` (`3/3`) with `t_mem == t_grok` (`0/3` delayed grokking); meanwhile `matched_noise` (`k=2,3`, uncompressed `H_layer ≈ 455`) achieved **`6/6` genuine delayed grokking** (`97.3%–99.7%`). |
| **H3a** | Bit-matched fixed (`Q3.k`) vs mini-float (`E4M(k-2)`) compression & divergence | **`MIXED / PARTIAL`** | Fixed-point has lower *level* $H_{\mathrm{layer}}$ by exact subnormal offset (`-24.96` nats TF 8-bit), **NOT** stronger drop $|\Delta H_{\mathrm{layer}}|$ (`1/9` seeds TF; `d2adic == 0` for both). `Q3.k` groks faster on TF (`7/9` seeds: `3/3` at 6b, `3/3` at 8b, `1/3` at 10b), but **reverses sign on 2L MLP** (`dyadic k=5` faster `1/3` seeds; mean `26.25k` E4M3 vs `29.92k` dyadic, and $\Delta H_{\mathrm{layer}} > 0$ on MLP). |
| **H3b** | Unbounded float (`fmant m=k`) Product-Formula rebound vs `dyadic_ste(k)` | **`MIXED / PARTIAL`** | `dyadic_ste` groks faster `6/6` seeds (`k=4,5`), **BUT** unbounded `fmant` shows positive 2-adic rebound on only `2/6` seeds (`mem→final`), and `dyadic_ste` shows larger $|\Delta H_{\mathrm{layer}}|$ drop on `2/6` seeds due to extreme-value noise in `min_i e_i`. |
| **H4** | $\Delta\mathrm{LLC}$ couples positively with $\Delta H_{\mathrm{layer}}$ across $\lambda$ and $k$ | **`MIXED / PARTIAL`** | Within `dyadic_ste`, $\Delta H_{\mathrm{layer}} \equiv \Delta\sum\ln\|W_\ell\|_F$ identically (`100.0%` zero 2-adic change), giving raw $r=0.529$. Controlling for $\Delta\sum\ln\|W_\ell\|_F$ and `val_acc` across all TF runs (`N=162`), partial $r=0.007$ ($p=0.927$). `[EXPLORATORY]` On `matched_noise` (`33/33` grokked), LLC collapses by `98.2%` while `H_layer` changes by `-0.62%` (complete decoupling). |
| **H5** | Mechanism Showdown: Perturbation (`matched_noise`) vs Projective Height (`dyadic_ste`) | **`SUPPORTED`** *(Perturbation dominates)* | `matched_noise` beats `dyadic_ste` on **`31/33` paired seeds** (exact binomial `p=1.309e-07`) across all 5 regimes (`wd=1`, `wd=0`, `mod_add_77`, `s5_comp`, `2L MLP`) despite uncompressed `H_layer ≈ 450` (TF) / `102` (MLP). |

---
## H1: 2D Height-Collapse (`mod_add_97` TF, $\lambda \times k$)

**Verdict: `FALSIFIED`**

We evaluate H1 on **both** (A) the finite-$k$ `dyadic_ste` 2D grid (`N=60`, 20 cells, `33/60` grokked) and (B) the full `p3b_h1_mod97` grid including `fp64` (`N=72`, 24 cells, `36/72` grokked). All cross-validation uses **Leave-One-Cell-Out (Grouped CV holding out all 3 seeds of each $(\lambda, k)$ cell; zero seed leakage)** alongside 5-fold Grouped CV and 10,000-resample cell-clustered paired bootstrap 95% CIs.

### H1-A: Finite-$k$ `dyadic_ste` 2D Grid (`N_grok = 33 / 60`, 20 cells)

#### Predictors Measured at `t_mem` (Strictly Pre-Grokking Causal)

| Predictor | `log(t_grok)` In-Sample $R^2$ | `log(t_grok)` LOCO-CV $R^2$ | `log(t_grok)` 5-Fold Grp CV $R^2$ | `best_val_acc` LOCO-CV $R^2$ | Censored C-Index (LOCO / Direct) | Binary Grok AUC (LOCO / Direct) |
|---|---:|---:|---:|---:|---:|---:|
| `H_layer` | 0.103 | -0.469 | -0.221 | 0.044 | 0.614 / 0.751 | 0.606 / 0.788 |
| `h_bar_per_param_bits` | 0.108 | -0.481 | -0.222 | 0.045 | 0.609 / 0.750 | 0.606 / 0.788 |
| `sum_log_norm_inf` | 0.240 | -0.192 | -0.066 | -0.197 | 0.744 / 0.779 | 0.696 / 0.797 |
| `sum_log_norm_2` | 0.081 | -0.399 | -0.194 | 0.024 | 0.591 / 0.670 | 0.616 / 0.702 |
| `k_only` | 0.081 | -0.399 | -0.194 | 0.024 | 0.591 / 0.670 | 0.616 / 0.702 |
| `2feat_inf_plus_2adic` | 0.507 | -0.404 | -0.095 | 0.091 | 0.762 / -- | 0.772 / -- |
| `H_global` | 0.102 | -0.479 | -0.220 | 0.042 | 0.611 / 0.746 | 0.606 / 0.788 |
| `H_affine_layer` | 0.102 | -0.467 | -0.220 | 0.044 | 0.613 / 0.750 | 0.606 / 0.788 |

- **Paired 10k-bootstrap $\Delta R^2_{\text{LOCO}}(H_{\text{layer}} - \sum\ln\|W_\ell\|_F)$ on `log(t_grok)`:** `-0.2772` | cell-clustered 95% CI `[-1.6177, +0.5830]` (run-level CI `[-0.8343, +0.1591]`, $p_{cell}(\le 0)=0.7713$).
- **Paired 10k-bootstrap $\Delta R^2_{\text{LOCO}}(H_{\text{layer}} - \sum\ln\|W_\ell\|_{2\text{-adic}})$ on `log(t_grok)`:** `-0.0706` | cell-clustered 95% CI `[-0.5932, +0.0607]` ($p_{cell}(\le 0)=0.6516$).
- **Paired 10k-bootstrap $\Delta R^2_{\text{LOCO}}(H_{\text{layer}} - \sum\ln\|W_\ell\|_F)$ on `best_val_acc`:** `+0.2412` | cell-clustered 95% CI `[-0.3804, +0.8601]`.
- **Unconstrained 2-feature Product-Formula ratio test on `log(t_grok)`** ($\beta_1 \sum\ln\|W_\ell\|_F + \beta_2 \sum\ln\|W_\ell\|_{2\text{-adic}}$): $\hat{\beta}_1 = +0.7883$ (95% cell CI `[+0.2696, +1.9789]`), $\hat{\beta}_2 = +0.0372$ (95% cell CI `[+0.0073, +0.1040]`), **$\hat{\beta}_2 / \hat{\beta}_1 = +0.0472$** (cell-clustered 95% CI `[+0.0083, +0.1194]`, run-level 95% CI `[+0.0254, +0.0856]`). On `best_val_acc`: $\hat{\beta}_2 / \hat{\beta}_1 = +0.0827$ (cell 95% CI `[+0.0048, +0.2611]`).

#### Predictors Measured at `grok` / `final`

| Predictor | `log(t_grok)` In-Sample $R^2$ | `log(t_grok)` LOCO-CV $R^2$ | `log(t_grok)` 5-Fold Grp CV $R^2$ | `best_val_acc` LOCO-CV $R^2$ | Censored C-Index (LOCO / Direct) | Binary Grok AUC (LOCO / Direct) |
|---|---:|---:|---:|---:|---:|---:|
| `H_layer` | 0.090 | -0.485 | -0.246 | 0.181 | 0.644 / 0.762 | 0.724 / 0.817 |
| `h_bar_per_param_bits` | 0.089 | -0.523 | -0.236 | 0.199 | 0.662 / 0.777 | 0.717 / 0.846 |
| `sum_log_norm_inf` | 0.008 | -0.368 | -0.225 | 0.106 | 0.185 / 0.759 | 0.884 / 0.926 |
| `sum_log_norm_2` | 0.081 | -0.399 | -0.194 | 0.024 | 0.591 / 0.670 | 0.616 / 0.702 |
| `k_only` | 0.081 | -0.399 | -0.194 | 0.024 | 0.591 / 0.670 | 0.616 / 0.702 |
| `2feat_inf_plus_2adic` | 0.152 | -2.176 | -1.502 | 0.471 | 0.725 / -- | 0.985 / -- |
| `H_global` | 0.091 | -0.489 | -0.256 | 0.177 | 0.644 / 0.762 | 0.723 / 0.818 |
| `H_affine_layer` | 0.089 | -0.482 | -0.245 | 0.178 | 0.640 / 0.761 | 0.723 / 0.816 |

- **Paired 10k-bootstrap $\Delta R^2_{\text{LOCO}}(H_{\text{layer}} - \sum\ln\|W_\ell\|_F)$ on `log(t_grok)`:** `-0.1169` | cell-clustered 95% CI `[-1.6300, +0.3571]` (run-level CI `[-0.6933, +0.2031]`, $p_{cell}(\le 0)=0.6278$).
- **Paired 10k-bootstrap $\Delta R^2_{\text{LOCO}}(H_{\text{layer}} - \sum\ln\|W_\ell\|_{2\text{-adic}})$ on `log(t_grok)`:** `-0.0862` | cell-clustered 95% CI `[-0.6119, +0.0468]` ($p_{cell}(\le 0)=0.6512$).
- **Paired 10k-bootstrap $\Delta R^2_{\text{LOCO}}(H_{\text{layer}} - \sum\ln\|W_\ell\|_F)$ on `best_val_acc`:** `+0.0753` | cell-clustered 95% CI `[-0.7722, +1.1671]`.
- **Unconstrained 2-feature Product-Formula ratio test on `log(t_grok)`** ($\beta_1 \sum\ln\|W_\ell\|_F + \beta_2 \sum\ln\|W_\ell\|_{2\text{-adic}}$): $\hat{\beta}_1 = +0.3275$ (95% cell CI `[-0.3637, +1.3001]`), $\hat{\beta}_2 = +0.0453$ (95% cell CI `[-0.0082, +0.2219]`), **$\hat{\beta}_2 / \hat{\beta}_1 = +0.1382$** (cell-clustered 95% CI `[-0.2811, +0.4760]`, run-level 95% CI `[+0.0705, +0.3820]`). On `best_val_acc`: $\hat{\beta}_2 / \hat{\beta}_1 = +0.1435$ (cell 95% CI `[+0.0647, +0.2853]`).

### H1-B: Full 2D Grid Including `fp64` (`N_grok = 36 / 72`, 24 cells)

#### Predictors Measured at `t_mem` (Strictly Pre-Grokking Causal)

| Predictor | `log(t_grok)` In-Sample $R^2$ | `log(t_grok)` LOCO-CV $R^2$ | `log(t_grok)` 5-Fold Grp CV $R^2$ | `best_val_acc` LOCO-CV $R^2$ | Censored C-Index (LOCO / Direct) | Binary Grok AUC (LOCO / Direct) |
|---|---:|---:|---:|---:|---:|---:|
| `H_layer` | 0.003 | -14.329 | -92.233 | -0.118 | 0.444 / 0.739 | 0.229 / 0.775 |
| `h_bar_per_param_bits` | 0.003 | -15.521 | -100.069 | -0.118 | 0.442 / 0.738 | 0.229 / 0.775 |
| `sum_log_norm_inf` | 0.233 | -0.184 | -0.138 | -0.176 | 0.772 / 0.796 | 0.766 / 0.816 |
| `sum_log_norm_2` | 0.003 | -10.837 | -65.090 | -0.119 | 0.436 / 0.678 | 0.229 / 0.715 |
| `2feat_inf_plus_2adic` | 0.248 | -40.650 | -208.185 | -0.160 | 0.715 / -- | 0.722 / -- |
| `H_global` | 0.003 | -15.816 | -106.159 | -0.115 | 0.439 / 0.741 | 0.229 / 0.785 |
| `H_affine_layer` | 0.003 | -14.201 | -91.408 | -0.118 | 0.442 / 0.738 | 0.229 / 0.775 |

- **Paired 10k-bootstrap $\Delta R^2_{\text{LOCO}}(H_{\text{layer}} - \sum\ln\|W_\ell\|_F)$ on `log(t_grok)`:** `-14.1454` | cell-clustered 95% CI `[-80.7531, +0.6364]` (run-level CI `[-39.7330, -0.0516]`, $p_{cell}(\le 0)=0.8472$).
- **Paired 10k-bootstrap $\Delta R^2_{\text{LOCO}}(H_{\text{layer}} - \sum\ln\|W_\ell\|_{2\text{-adic}})$ on `log(t_grok)`:** `-3.4924` | cell-clustered 95% CI `[-20.0954, +0.0010]` ($p_{cell}(\le 0)=0.7644$).
- **Paired 10k-bootstrap $\Delta R^2_{\text{LOCO}}(H_{\text{layer}} - \sum\ln\|W_\ell\|_F)$ on `best_val_acc`:** `+0.0585` | cell-clustered 95% CI `[-0.4529, +0.6419]`.
- **Unconstrained 2-feature Product-Formula ratio test on `log(t_grok)`** ($\beta_1 \sum\ln\|W_\ell\|_F + \beta_2 \sum\ln\|W_\ell\|_{2\text{-adic}}$): $\hat{\beta}_1 = +0.5553$ (95% cell CI `[+0.0726, +2.0306]`), $\hat{\beta}_2 = +0.0007$ (95% cell CI `[-0.0005, +0.0926]`), **$\hat{\beta}_2 / \hat{\beta}_1 = +0.0013$** (cell-clustered 95% CI `[-0.0015, +0.1010]`, run-level 95% CI `[-0.0001, +0.0454]`). On `best_val_acc`: $\hat{\beta}_2 / \hat{\beta}_1 = +0.0040$ (cell 95% CI `[-0.0141, +0.0589]`).

#### Predictors Measured at `grok` / `final`

| Predictor | `log(t_grok)` In-Sample $R^2$ | `log(t_grok)` LOCO-CV $R^2$ | `log(t_grok)` 5-Fold Grp CV $R^2$ | `best_val_acc` LOCO-CV $R^2$ | Censored C-Index (LOCO / Direct) | Binary Grok AUC (LOCO / Direct) |
|---|---:|---:|---:|---:|---:|---:|
| `H_layer` | 0.003 | -13.368 | -95.205 | -0.106 | 0.436 / 0.756 | 0.229 / 0.809 |
| `h_bar_per_param_bits` | 0.002 | -15.071 | -120.308 | -0.112 | 0.435 / 0.763 | 0.229 / 0.823 |
| `sum_log_norm_inf` | 0.009 | -0.334 | -0.404 | 0.175 | 0.167 / 0.771 | 0.869 / 0.914 |
| `sum_log_norm_2` | 0.003 | -10.322 | -61.984 | -0.113 | 0.436 / 0.686 | 0.229 / 0.726 |
| `2feat_inf_plus_2adic` | 0.009 | -56.376 | -746.196 | 0.237 | 0.211 / -- | 0.898 / -- |
| `H_global` | 0.002 | -16.326 | -114.176 | -0.115 | 0.434 / 0.749 | 0.229 / 0.801 |
| `H_affine_layer` | 0.003 | -13.303 | -94.627 | -0.107 | 0.437 / 0.755 | 0.229 / 0.809 |

- **Paired 10k-bootstrap $\Delta R^2_{\text{LOCO}}(H_{\text{layer}} - \sum\ln\|W_\ell\|_F)$ on `log(t_grok)`:** `-13.0345` | cell-clustered 95% CI `[-75.4481, +0.3833]` (run-level CI `[-36.9681, +0.1263]`, $p_{cell}(\le 0)=0.6582$).
- **Paired 10k-bootstrap $\Delta R^2_{\text{LOCO}}(H_{\text{layer}} - \sum\ln\|W_\ell\|_{2\text{-adic}})$ on `log(t_grok)`:** `-3.0459` | cell-clustered 95% CI `[-17.5269, +0.0009]` ($p_{cell}(\le 0)=0.7833$).
- **Paired 10k-bootstrap $\Delta R^2_{\text{LOCO}}(H_{\text{layer}} - \sum\ln\|W_\ell\|_F)$ on `best_val_acc`:** `-0.2814` | cell-clustered 95% CI `[-0.9197, +0.5321]`.
- **Unconstrained 2-feature Product-Formula ratio test on `log(t_grok)`** ($\beta_1 \sum\ln\|W_\ell\|_F + \beta_2 \sum\ln\|W_\ell\|_{2\text{-adic}}$): $\hat{\beta}_1 = -0.0562$ (95% cell CI `[-0.5410, +1.1571]`), $\hat{\beta}_2 = +0.0001$ (95% cell CI `[-0.0017, +0.1987]`), **$\hat{\beta}_2 / \hat{\beta}_1 = -0.0017$** (cell-clustered 95% CI `[-0.0710, +0.2592]`, run-level 95% CI `[-0.0592, +0.1519]`). On `best_val_acc`: $\hat{\beta}_2 / \hat{\beta}_1 = +0.0071$ (cell 95% CI `[+0.0010, +0.0255]`).

### `[EXPLORATORY]` H1 Out-of-Method Stress Test

Evaluating the linear `H_layer` model fitted on grokked `dyadic_ste` runs (`N=33`) out-of-method onto `fp64`, `matched_noise`, `hard_threshold_ste`, `H3a` mini-float, and `H3b` unbounded float:

**Fitted & Evaluated at `t_mem`:** $\widehat{\ln t}_{\text{grok}} = 7.765 + 0.0218 \cdot H_{\text{layer}}$ (in-sample `dyadic_ste` RMSE = `0.670` log-steps).

| Out-of-Method Target | N | Mean `H_layer` | Mean Actual `ln(t_grok)` | Mean Pred `ln(t_grok)` | Mean Residual (Actual - Pred) | RMSE (`ln t`) |
|---|---:|---:|---:|---:|---:|---:|
| `fp64_wd1` | 3 | 456.58 | 8.855 | 17.699 | -8.845 | 8.846 |
| `matched_noise_wd1` | 9 | 453.69 | 7.803 | 17.636 | -9.833 | 9.845 |
| `matched_noise_wd0` | 6 | 455.94 | 9.996 | 17.685 | -7.689 | 7.693 |
| `hard_threshold_ste_wd1` | 9 | 379.28 | 8.675 | 16.017 | -7.342 | 7.343 |
| `h3a_minifloat_E4M_wd1` | 9 | 79.82 | 8.817 | 9.502 | -0.685 | 0.718 |
| `h3b_unbounded_fmant_wd1` | 6 | 156.27 | 8.905 | 11.165 | -2.260 | 2.270 |

**Fitted & Evaluated at `grok`:** $\widehat{\ln t}_{\text{grok}} = 7.833 + 0.0216 \cdot H_{\text{layer}}$ (in-sample `dyadic_ste` RMSE = `0.675` log-steps).

| Out-of-Method Target | N | Mean `H_layer` | Mean Actual `ln(t_grok)` | Mean Pred `ln(t_grok)` | Mean Residual (Actual - Pred) | RMSE (`ln t`) |
|---|---:|---:|---:|---:|---:|---:|
| `fp64_wd1` | 3 | 442.85 | 8.855 | 17.393 | -8.539 | 8.540 |
| `matched_noise_wd1` | 9 | 452.03 | 7.803 | 17.592 | -9.789 | 9.801 |
| `matched_noise_wd0` | 6 | 454.98 | 9.996 | 17.655 | -7.659 | 7.664 |
| `hard_threshold_ste_wd1` | 9 | 375.71 | 8.675 | 15.944 | -7.269 | 7.270 |
| `h3a_minifloat_E4M_wd1` | 9 | 76.14 | 8.817 | 9.477 | -0.660 | 0.692 |
| `h3b_unbounded_fmant_wd1` | 6 | 151.14 | 8.905 | 11.096 | -2.191 | 2.197 |

---
## H2: `wd = 0` Pure 2-adic Ladder & Mechanism Showdown (50k Steps)

**Verdict: `FALSIFIED`**

- **Preregistered $k \in \{3, 4, 5, 6\}$ grokking rate:** `0/9` (`k=6` was omitted in tightened Phase 3B; `k=3,4,5` peak at `25.3%`, `12.6%`, `7.0%`).
- **Boundary $k=2$ (`dyadic_ste`):** `0/3` reached `>95%` (best val acc `[72.8%, 82.2%, 54.9%]`; clamped `k=2, I=2` is **bit-exact identical** to unclamped `k=2` on all 3 seeds!). `[EXPLORATORY]` Final-10k slope `val_acc[50k] - val_acc[40k]` = `[-0.02 pp, +0.27 pp, -0.21 pp]` (mean `+0.02 pp`), confirming a true plateau rather than slow climbing toward 95%.
- **Ultra-coarse $k=1$ (`dyadic_ste`):** `3/3` reached `>99.8%`, **BUT** `t_mem == t_grok` on all 3 seeds (`3250/3250`, `2500/2500`, `3250/3250` — `0/3` delayed post-memorization grokking; direct capacity-bottlenecked learning, with `H_layer` *rising* from `mem→final`).
- **Zero-WD Mechanism Showdown (`matched_noise`):** `6/6 (all with uncompressed H_layer ~ 455)` — pure zero-mean perturbation reproduces AND beats `dyadic_ste` with genuine delayed grokking (`t_mem=500 → t_grok=17k–23.5k` at `k=3`) and uncompressed `H_layer ≈ 455`.
- **Preregistration Audit Note:** `HYPOTHESES.md` specified `lr=3e-4` AdamW and `SGD+momentum (0.9)` controls on the `wd=0` slice; these optimizer ablations were omitted from Phase 3B `configs/full_grid.yaml` (only 2 single-seed MLP pilots exist from Phase 2).

### Complete Per-Seed Raw Table (`wd = 0.0`, `mod_add_97` TF, 50k Steps, All 30 Runs)

| Condition | Seed | `t_mem` | `t_grok` | Best Val | Final Val | `[EXPL]` `val[50k]-val[40k]` | Fourier Gini (`mem→fin`) | Max `|z|` | `H_layer` (`mem→fin`) | `LLC` (`mem→fin`) |
|---|---:|---:|---:|---:|---:|---:|---|---:|---|---|
| `dyadic_ste (k=1)` | s0 | 3250 | 3250 | 99.9% | 99.7% | +0.00 pp | 0.503→0.647 | 5645.6 | 30.97→33.12 | 22.5→1.34 |
| `dyadic_ste (k=1)` | s1 | 2500 | 2500 | 99.8% | 99.7% | +0.00 pp | 0.507→0.661 | 3887.0 | 29.59→32.44 | 27.7→1.35 |
| `dyadic_ste (k=1)` | s2 | 3250 | 3250 | 99.8% | 99.8% | +0.00 pp | 0.506→0.655 | 4529.1 | 29.91→32.27 | 25.8→1.33 |
| `dyadic_ste (k=2)` | s0 | 1250 | None | 72.8% | 69.9% | -0.02 pp | 0.194→0.407 | 1665.6 | 38.63→40.92 | 254.2→5.42 |
| `dyadic_ste (k=2)` | s1 | 1500 | None | 82.2% | 82.1% | +0.27 pp | 0.196→0.420 | 1252.6 | 38.79→40.67 | 227.9→5.58 |
| `dyadic_ste (k=2)` | s2 | 1500 | None | 54.9% | 53.5% | -0.21 pp | 0.152→0.329 | 1263.8 | 38.77→40.83 | 248.9→11.54 |
| `dyadic_ste (k=2, I=2 clamp)` | s0 | 1250 | None | 72.8% | 69.9% | -0.02 pp | 0.194→0.407 | 1665.6 | 38.63→40.92 | 254.2→5.42 |
| `dyadic_ste (k=2, I=2 clamp)` | s1 | 1500 | None | 82.2% | 82.1% | +0.27 pp | 0.196→0.420 | 1252.6 | 38.79→40.67 | 227.9→5.58 |
| `dyadic_ste (k=2, I=2 clamp)` | s2 | 1500 | None | 54.9% | 53.5% | -0.21 pp | 0.152→0.329 | 1263.8 | 38.77→40.83 | 248.9→11.54 |
| `dyadic_ste (k=3)` | s0 | 250 | None | 15.7% | 14.4% | -0.15 pp | 0.129→0.201 | 155.6 | 43.17→44.71 | 638.7→119.18 |
| `dyadic_ste (k=3)` | s1 | 250 | None | 25.3% | 24.7% | +0.74 pp | 0.130→0.209 | 151.9 | 43.13→44.63 | 641.8→119.49 |
| `dyadic_ste (k=3)` | s2 | 250 | None | 9.2% | 9.1% | +0.65 pp | 0.134→0.198 | 143.8 | 43.12→44.57 | 619.1→174.08 |
| `dyadic_ste (k=4)` | s0 | 250 | None | 12.6% | 12.2% | +0.08 pp | 0.121→0.150 | 151.6 | 49.36→50.57 | 573.2→235.38 |
| `dyadic_ste (k=4)` | s1 | 250 | None | 6.1% | 5.8% | -0.24 pp | 0.115→0.140 | 176.2 | 49.31→50.57 | 601.6→234.40 |
| `dyadic_ste (k=4)` | s2 | 250 | None | 4.9% | 4.5% | +0.00 pp | 0.127→0.153 | 163.0 | 49.30→50.54 | 564.2→214.28 |
| `dyadic_ste (k=5)` | s0 | 250 | None | 7.0% | 6.9% | +0.09 pp | 0.103→0.120 | 136.5 | 55.66→56.79 | 597.6→292.56 |
| `dyadic_ste (k=5)` | s1 | 250 | None | 6.3% | 6.0% | -0.23 pp | 0.111→0.128 | 183.7 | 55.60→56.75 | 595.4→290.36 |
| `dyadic_ste (k=5)` | s2 | 250 | None | 6.2% | 6.0% | +0.20 pp | 0.114→0.132 | 158.5 | 55.56→56.71 | 573.1→280.10 |
| `dyadic_ste (k=8)` | s0 | 250 | None | 6.9% | 6.7% | +0.02 pp | 0.104→0.120 | 153.0 | 74.55→75.58 | 601.9→334.54 |
| `dyadic_ste (k=8)` | s1 | 250 | None | 5.2% | 5.2% | +0.06 pp | 0.108→0.123 | 188.3 | 74.50→75.54 | 592.6→332.47 |
| `dyadic_ste (k=8)` | s2 | 250 | None | 6.4% | 6.3% | +0.02 pp | 0.109→0.121 | 144.6 | 74.46→75.49 | 575.7→310.02 |
| `fp64 (k=inf)` | s0 | 250 | None | 6.7% | 6.7% | -0.02 pp | 0.104→0.118 | 148.1 | 450.29→449.21 | 593.1→342.03 |
| `fp64 (k=inf)` | s1 | 250 | None | 4.4% | 4.4% | +0.00 pp | 0.104→0.117 | 182.6 | 458.56→450.56 | 584.2→334.96 |
| `fp64 (k=inf)` | s2 | 250 | None | 5.0% | 4.9% | +0.00 pp | 0.102→0.113 | 136.5 | 454.38→450.52 | 570.7→319.18 |
| `matched_noise (k=2)` | s0 | 2000 | 32750 | 97.3% | 96.9% | +0.99 pp | 0.366→0.612 | 7610.9 | 456.76→458.59 | 16.5→0.00 |
| `matched_noise (k=2)` | s1 | 1750 | 15000 | 99.7% | 99.6% | +0.15 pp | 0.373→0.647 | 7701.9 | 455.11→454.08 | 25.8→0.00 |
| `matched_noise (k=2)` | s2 | 1750 | 25000 | 98.7% | 97.9% | +0.33 pp | 0.317→0.601 | 6471.4 | 455.17→456.47 | 31.5→0.00 |
| `matched_noise (k=3)` | s0 | 500 | 17000 | 99.6% | 99.0% | +0.12 pp | 0.204→0.546 | 2121.3 | 456.94→456.44 | 256.4→0.24 |
| `matched_noise (k=3)` | s1 | 500 | 22750 | 99.2% | 98.9% | +0.59 pp | 0.186→0.504 | 2222.4 | 455.52→455.17 | 272.4→0.10 |
| `matched_noise (k=3)` | s2 | 500 | 23500 | 98.7% | 98.3% | +0.84 pp | 0.182→0.514 | 2111.5 | 456.15→451.61 | 266.9→0.18 |

### `t_mem` Memorization Delay Comparison (`dyadic_ste` vs `matched_noise` at `wd = 0`)

- **`k=2`:** `dyadic_ste` `t_mem = [1250, 1500, 1500]` (mean `1416.7`) vs `matched_noise` `t_mem = [2000, 1750, 1750]` (mean `1833.3`), paired diff (`noise - dyadic`) = `[750, 250, 250]` (`matched_noise` delays memorization strictly longer on `3/3` seeds).
- **`k=3`:** `dyadic_ste` `t_mem = [250, 250, 250]` (mean `250.0`) vs `matched_noise` `t_mem = [500, 500, 500]` (mean `500.0`), paired diff (`noise - dyadic`) = `[250, 250, 250]` (`matched_noise` delays memorization strictly longer on `3/3` seeds).

---
## H3a & H3b: Bit-Matched Fixed-Point vs. Floating-Point

**Verdicts:** H3a = **`MIXED / PARTIAL`** | H3b = **`MIXED / PARTIAL`**

- **Clamp audit (`I=2` at `wd=1.0`):** `max|H_layer(Q3.3) - H_layer(dyadic k=3)| = 0.00e+00`, `max|H_layer(Q3.5) - H_layer(dyadic k=5)| = 0.00e+00` — the `±4` integer saturation bound was **never hit** at `wd=1.0`.
- **Architecture Sign Reversal (8-bit `Q3.5 / k=5` vs `E4M3`, TF vs 2L MLP):** `t_grok` sign reversal = **`True`**; `ΔH_layer` sign reversal = **`True`** (on 2L MLP, `H_layer` *increases* from `mem→final` for both fixed-point and `E4M3`, AND `E4M3` groks faster than `dyadic k=5` on 2/3 seeds and in mean!).

### Paired-by-Seed Comparisons (`H3a` & `H3b`)

| Comparison | Seed | Fixed `H` (`mem→fin`, `ΔH`) | Float `H` (`mem→fin`, `ΔH`) | Float `Δ(2-adic)` | Fixed `t_grok` | Float `t_grok` | `Δt_grok` (`fx - fl`) |
|---|---:|---|---|---:|---:|---:|---:|
| `TF 6-bit: Q3.3 vs E4M1` | s0 | 42.15→37.36 (-4.79) | 67.23→61.81 (-5.43) | +0.00 | 3000 | 6500 | -3500 |
| `TF 6-bit: Q3.3 vs E4M1` | s1 | 42.09→37.50 (-4.59) | 67.23→61.79 (-5.44) | +0.00 | 2000 | 7000 | -5000 |
| `TF 6-bit: Q3.3 vs E4M1` | s2 | 42.07→37.20 (-4.87) | 67.21→61.81 (-5.40) | +0.00 | 2500 | 6000 | -3500 |
| `TF 8-bit: Q3.5 vs E4M3` | s0 | 54.78→49.41 (-5.37) | 79.86→74.29 (-5.58) | +0.00 | 5000 | 7000 | -2000 |
| `TF 8-bit: Q3.5 vs E4M3` | s1 | 54.73→49.41 (-5.31) | 79.84→74.25 (-5.59) | +0.00 | 7000 | 7500 | -500 |
| `TF 8-bit: Q3.5 vs E4M3` | s2 | 54.71→49.17 (-5.54) | 79.80→74.33 (-5.46) | +0.00 | 5750 | 6000 | -250 |
| `TF 10-bit: Q3.7 vs E4M5` | s0 | 67.43→61.85 (-5.57) | 92.43→86.74 (-5.69) | +0.00 | 7500 | 6000 | +1500 |
| `TF 10-bit: Q3.7 vs E4M5` | s1 | 67.36→61.79 (-5.58) | 92.42→86.72 (-5.70) | +0.00 | 7500 | 7750 | -250 |
| `TF 10-bit: Q3.7 vs E4M5` | s2 | 67.33→61.71 (-5.62) | 92.38→86.66 (-5.73) | +0.00 | 7750 | 7250 | +500 |
| `2L MLP 8-bit: dyadic(k=5) vs E4M3` | s0 | 15.25→15.86 (+0.60) | 20.82→21.38 (+0.56) | +0.00 | 33000 | 24500 | +8500 |
| `2L MLP 8-bit: dyadic(k=5) vs E4M3` | s1 | 15.25→15.84 (+0.59) | 20.81→21.39 (+0.57) | +0.00 | 26750 | 27250 | -500 |
| `2L MLP 8-bit: dyadic(k=5) vs E4M3` | s2 | 15.25→15.84 (+0.59) | 20.82→21.38 (+0.57) | +0.00 | 30000 | 27000 | +3000 |
| `TF H3b (k=4 vs fmant m=4)` | s0 | 48.47→43.10 (-5.37) | 149.24→147.00 (-2.24) | +3.47 | 4500 | 7250 | -2750 |
| `TF H3b (k=4 vs fmant m=4)` | s1 | 48.46→43.32 (-5.15) | 149.22→145.66 (-3.56) | +2.08 | 4250 | 8500 | -4250 |
| `TF H3b (k=4 vs fmant m=4)` | s2 | 48.41→43.27 (-5.14) | 154.70→142.11 (-12.59) | -6.93 | 3500 | 7500 | -4000 |
| `TF H3b (k=5 vs fmant m=5)` | s0 | 54.78→49.41 (-5.37) | 158.29→147.28 (-11.01) | -5.55 | 5000 | 5250 | -250 |
| `TF H3b (k=5 vs fmant m=5)` | s1 | 54.73→49.41 (-5.31) | 163.11→157.41 (-5.70) | +0.00 | 7000 | 8250 | -1250 |
| `TF H3b (k=5 vs fmant m=5)` | s2 | 54.71→49.17 (-5.54) | 163.08→150.51 (-12.57) | -6.93 | 5750 | 8000 | -2250 |

---
## H4: LLC–Height Coupling & `[EXPLORATORY]` Decoupling Check

**Verdict: `MIXED / PARTIAL`**

### Raw & Partial Correlations (`ΔLLC` vs `ΔH_layer`, `mem → final`)

| Subset | N | Frac `Δ(2-adic)==0` | Raw Pearson $r$ ($p$) | Raw Spearman $\rho$ ($p$) | Partial $r$ ctrl `ΔInf + val_acc` ($p$) | Partial $\rho$ ctrl `ΔInf + val_acc` ($p$) | Partial $r$ ctrl `val_acc` only ($p$) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `h1_dyadic_only_mod97_tf` | 60 | 100.0% | +0.529 (1.38e-05) | +0.520 (2.04e-05) | -- (collinear (zero residual variance)) | -- (collinear (zero residual variance)) | +0.266 (4.16e-02) |
| `h1_full_grid_mod97_tf` | 72 | 83.3% | +0.339 (3.56e-03) | +0.420 (2.36e-04) | -0.003 (9.78e-01) | -0.125 (3.04e-01) | +0.120 (3.20e-01) |
| `all_mod97_tf` | 126 | 75.4% | +0.416 (1.27e-06) | +0.516 (6.54e-10) | -0.048 (5.97e-01) | -0.147 (1.04e-01) | +0.330 (1.72e-04) |
| `all_tf_all_tasks` | 162 | 69.8% | +0.238 (2.30e-03) | +0.414 (4.44e-08) | +0.007 (9.27e-01) | +0.047 (5.53e-01) | +0.177 (2.48e-02) |
| `mlp_mod97` | 18 | 55.6% | -0.404 (9.61e-02) | -0.218 (3.85e-01) | +0.251 (3.48e-01) | +0.274 (3.04e-01) | +0.314 (2.20e-01) |
| `all_180_eval_llc` | 180 | 68.3% | +0.250 (7.19e-04) | +0.405 (1.75e-08) | +0.000 (9.97e-01) | -0.008 (9.16e-01) | +0.211 (4.63e-03) |

### Final `LLC` at Matched Base Loss (`dyadic_ste` vs `matched_noise` vs `fp64`)

| Regime | `dyadic_ste` Final LLC (base loss) | `matched_noise` Final LLC (base loss) | `fp64` Final LLC (base loss) |
|---|---|---|---|
| `mod_add_97 TF wd=1 (k=5 vs fp64)` | [6.37, 6.25, 13.41] (3/3; loss: 8.8e-08, 9.4e-08, 9.2e-08) | [4.46, 5.40, 6.29] (3/3; loss: 5.1e-08, 4.8e-08, 5.1e-08) | [6.21, 6.07, 11.85] (3/3; loss: 8.6e-08, 8.6e-08, 8.4e-08) |
| `mod_add_97 TF wd=1 (k=4 vs fp64)` | [14.72, 7.38, 6.89] (3/3; loss: 9.3e-08, 9.2e-08, 9.3e-08) | [23.37, 7.41, 9.88] (3/3; loss: 5.9e-05, 2.6e-06, 8.5e-06) | [6.21, 6.07, 11.85] (3/3; loss: 8.6e-08, 8.6e-08, 8.4e-08) |
| `mod_add_77 TF wd=1 (k=5 vs fp64)` | [2.57, 6.14, 6.67] (3/3; loss: 7.3e-08, 8.9e-08, 8.0e-08) | [2.17, 2.39, 2.95] (3/3; loss: 4.7e-08, 5.0e-08, 5.3e-08) | [96.10, 128.88, 6.54] (1/3; loss: 1.6e-07, 1.8e-07, 7.9e-08) |
| `s5_comp TF wd=1 (k=5 vs fp64)` | [13.13, 22.67, 47.05] (3/3; loss: 1.1e-07, 1.5e-07, 9.5e-08) | [12.86, 12.88, 5.35] (3/3; loss: 4.6e-08, 3.7e-08, 3.1e-08) | [870.97, 825.27, 42.10] (1/3; loss: 3.5e-07, 3.5e-07, 8.5e-08) |
| `mod_add_97 2L MLP wd=1 (k=5 vs fp64)` | [3.08, 3.06, 3.01] (3/3; loss: 1.3e-05, 1.2e-05, 1.2e-05) | [2.75, 2.75, 2.64] (3/3; loss: 1.1e-05, 1.0e-05, 1.1e-05) | [3.30, 3.33, 3.07] (3/3; loss: 1.2e-05, 1.2e-05, 1.2e-05) |
| `mod_add_97 2L MLP wd=1 (k=4 vs fp64)` | [3.04, 2.92, 2.86] (3/3; loss: 1.3e-05, 1.2e-05, 1.2e-05) | [2.45, 2.47, 2.38] (3/3; loss: 1.1e-05, 9.8e-06, 1.0e-05) | [3.30, 3.33, 3.07] (3/3; loss: 1.2e-05, 1.2e-05, 1.2e-05) |

### `[EXPLORATORY]` Direct Decoupling Check on `matched_noise` (All 33 Runs)

Across all `33` `matched_noise` runs (`33/33` grokked across `mod_add_97` `wd=1`/`wd=0`, `mod_add_77`, `s5_comp`, and `2L MLP`): **LLC collapses by a mean of `94.4%` (`mem→grok`) and `98.2%` (`mem→final`, min `89.2%`)**, while **`H_layer` remains uncompressed (`~450` TF / `~102` MLP, mean change `-0.62%`)**. This cleanly separates geometric basin complexity (Watanabe LLC) from arithmetic denominator height (`H_layer`).

| Regime (`matched_noise`) | Seed | `LLC` (`mem → grok → final`) | LLC Drop (`mem→fin`) | `H_layer` (`mem → grok → final`) | `H_layer` Change |
|---|---:|---|---:|---|---:|
| `mod_add_77/transformer wd=1 k=4` | s0 | 279.2 → 15.8 → 5.42 | -98.1% | 466.6 → 447.3 → 448.5 | -3.89% |
| `mod_add_77/transformer wd=1 k=4` | s1 | 210.4 → 10.1 → 11.37 | -94.6% | 450.1 → 447.8 → 451.2 | +0.24% |
| `mod_add_77/transformer wd=1 k=4` | s2 | 192.3 → 10.9 → 3.93 | -98.0% | 457.6 → 444.8 → 446.6 | -2.41% |
| `mod_add_77/transformer wd=1 k=5` | s0 | 293.9 → 18.3 → 2.17 | -99.3% | 449.7 → 443.0 → 452.3 | +0.56% |
| `mod_add_77/transformer wd=1 k=5` | s1 | 309.9 → 21.4 → 2.39 | -99.2% | 456.1 → 448.8 → 444.3 | -2.60% |
| `mod_add_77/transformer wd=1 k=5` | s2 | 306.4 → 13.7 → 2.95 | -99.0% | 455.3 → 444.8 → 450.7 | -1.02% |
| `mod_add_97/mlp wd=1 k=4` | s0 | 414.2 → 2.9 → 2.45 | -99.4% | 103.9 → 103.2 → 103.2 | -0.68% |
| `mod_add_97/mlp wd=1 k=4` | s1 | 412.9 → 2.9 → 2.47 | -99.4% | 101.8 → 102.5 → 101.1 | -0.72% |
| `mod_add_97/mlp wd=1 k=4` | s2 | 410.6 → 2.8 → 2.38 | -99.4% | 100.4 → 101.8 → 101.8 | +1.35% |
| `mod_add_97/mlp wd=1 k=5` | s0 | 411.9 → 2.9 → 2.75 | -99.3% | 100.5 → 104.6 → 101.1 | +0.58% |
| `mod_add_97/mlp wd=1 k=5` | s1 | 409.8 → 3.4 → 2.75 | -99.3% | 101.9 → 103.2 → 103.2 | +1.25% |
| `mod_add_97/mlp wd=1 k=5` | s2 | 407.1 → 3.1 → 2.64 | -99.4% | 103.3 → 101.8 → 102.5 | -0.78% |
| `mod_add_97/transformer wd=0 k=2` | s0 | 16.5 → 0.0 → 0.00 | -100.0% | 456.8 → 455.8 → 458.6 | +0.40% |
| `mod_add_97/transformer wd=0 k=2` | s1 | 25.8 → 0.0 → 0.00 | -100.0% | 455.1 → 459.2 → 454.1 | -0.23% |
| `mod_add_97/transformer wd=0 k=2` | s2 | 31.5 → 0.0 → 0.00 | -100.0% | 455.2 → 460.2 → 456.5 | +0.29% |
| `mod_add_97/transformer wd=0 k=3` | s0 | 256.4 → 1.2 → 0.24 | -99.9% | 456.9 → 452.8 → 456.4 | -0.11% |
| `mod_add_97/transformer wd=0 k=3` | s1 | 272.4 → 0.7 → 0.10 | -100.0% | 455.5 → 447.1 → 455.2 | -0.08% |
| `mod_add_97/transformer wd=0 k=3` | s2 | 266.9 → 1.0 → 0.18 | -99.9% | 456.2 → 454.7 → 451.6 | -1.00% |
| `mod_add_97/transformer wd=1 k=3` | s0 | 132.7 → 27.9 → 14.34 | -89.2% | 455.9 → 448.6 → 451.2 | -1.04% |
| `mod_add_97/transformer wd=1 k=3` | s1 | 161.4 → 15.4 → 5.69 | -96.5% | 452.6 → 458.1 → 445.3 | -1.61% |
| `mod_add_97/transformer wd=1 k=3` | s2 | 147.3 → 25.0 → 11.13 | -92.4% | 455.4 → 457.3 → 452.8 | -0.56% |
| `mod_add_97/transformer wd=1 k=4` | s0 | 365.7 → 40.6 → 23.37 | -93.6% | 458.5 → 452.8 → 447.4 | -2.42% |
| `mod_add_97/transformer wd=1 k=4` | s1 | 421.2 → 30.7 → 7.41 | -98.2% | 448.9 → 453.0 → 452.1 | +0.71% |
| `mod_add_97/transformer wd=1 k=4` | s2 | 384.5 → 35.7 → 9.88 | -97.4% | 457.9 → 449.6 → 450.9 | -1.53% |
| `mod_add_97/transformer wd=1 k=5` | s0 | 575.0 → 37.5 → 4.46 | -99.2% | 448.1 → 448.0 → 453.4 | +1.18% |
| `mod_add_97/transformer wd=1 k=5` | s1 | 592.6 → 26.1 → 5.40 | -99.1% | 448.8 → 443.8 → 454.8 | +1.35% |
| `mod_add_97/transformer wd=1 k=5` | s2 | 570.3 → 41.3 → 6.29 | -98.9% | 457.1 → 457.0 → 458.2 | +0.25% |
| `s5_comp/transformer wd=1 k=4` | s0 | 938.7 → 50.3 → 39.31 | -95.8% | 459.7 → 453.0 → 451.6 | -1.77% |
| `s5_comp/transformer wd=1 k=4` | s1 | 930.2 → 79.5 → 4.81 | -99.5% | 460.6 → 454.3 → 454.3 | -1.37% |
| `s5_comp/transformer wd=1 k=4` | s2 | 906.0 → 77.7 → 3.78 | -99.6% | 457.1 → 446.3 → 457.1 | +0.02% |
| `s5_comp/transformer wd=1 k=5` | s0 | 1233.6 → 111.4 → 12.86 | -99.0% | 456.2 → 449.3 → 440.8 | -3.38% |
| `s5_comp/transformer wd=1 k=5` | s1 | 1352.8 → 118.9 → 12.88 | -99.0% | 460.5 → 448.6 → 449.5 | -2.38% |
| `s5_comp/transformer wd=1 k=5` | s2 | 1221.6 → 125.9 → 5.35 | -99.6% | 456.4 → 446.5 → 460.4 | +0.89% |

---
## H5 (Post-3A Addendum): Perturbation vs. Projective Height Mechanism Showdown

**Overall Verdict: `SUPPORTED`** — Perturbation-dominance mechanism (H5 discriminator) SUPPORTED: zero-mean matched_noise matches or beats dyadic_ste on 31/33 paired seeds across all 5 regimes despite completely uncompressed H_layer (~450 TF / ~102 MLP), falsifying the hypothesis that projective Arakelov height compression is the primary causal driver of dyadic QAT grokking acceleration.
- **Sub-verdicts:** H5a (`mod_add_97` `wd=1`) = `SUPPORTED` | H5b (`mod_add_97` `wd=0`) = `SUPPORTED` | H5c (Cross-task & MLP transfer) = `SUPPORTED`.
- **Head-to-head paired win/loss (`matched_noise` vs `dyadic_ste` across all 5 regimes):** **`31` wins for `matched_noise`, `2` wins for `dyadic_ste`, `0` ties** out of `33` paired seeds (exact two-sided binomial $p = 1.309e-07$).

### R1: mod_add_97 TF (wd=1.0, 20k) — `matched_noise` wins `9/9`

| $k$ | Seed | `matched_noise` (`t_mem`/`t_grok`/val/`H`) | `dyadic_ste` (`t_mem`/`t_grok`/val/`H`) | `hard_thresh` (`t_mem`/`t_grok`/val/`H`) | `fp64` (`t_mem`/`t_grok`/val/`H`) | Ratio `t_dyad/t_noise` | Winner |
|---:|---:|---|---|---|---|---:|---|
| 3 | s0 | 750 / 1250 / 100.0% / 451.2 | 500 / 3000 / 100.0% / 37.4 | 250 / 5750 / 100.0% / 367.6 | 250 / 5750 / 100.0% / 454.8 | 2.40× | `matched_noise` |
| 3 | s1 | 750 / 1500 / 100.0% / 445.3 | 500 / 2000 / 100.0% / 37.5 | 250 / 4500 / 100.0% / 367.6 | 250 / 8250 / 100.0% / 441.6 | 1.33× | `matched_noise` |
| 3 | s2 | 750 / 1750 / 100.0% / 452.8 | 500 / 2500 / 100.0% / 37.2 | 250 / 4750 / 100.0% / 367.5 | 250 / 7250 / 100.0% / 449.3 | 1.43× | `matched_noise` |
| 4 | s0 | 500 / 2250 / 100.0% / 447.4 | 250 / 4500 / 100.0% / 43.1 | 250 / 6000 / 100.0% / 374.1 | 250 / 5750 / 100.0% / 454.8 | 2.00× | `matched_noise` |
| 4 | s1 | 500 / 2500 / 100.0% / 452.1 | 250 / 4250 / 100.0% / 43.3 | 250 / 6500 / 100.0% / 373.7 | 250 / 8250 / 100.0% / 441.6 | 1.70× | `matched_noise` |
| 4 | s2 | 500 / 2250 / 100.0% / 450.9 | 250 / 3500 / 100.0% / 43.3 | 250 / 6750 / 100.0% / 373.7 | 250 / 7250 / 100.0% / 449.3 | 1.56× | `matched_noise` |
| 5 | s0 | 250 / 4000 / 100.0% / 453.4 | 250 / 5000 / 100.0% / 49.4 | 250 / 5500 / 100.0% / 380.0 | 250 / 5750 / 100.0% / 454.8 | 1.25× | `matched_noise` |
| 5 | s1 | 250 / 4750 / 100.0% / 454.8 | 250 / 7000 / 100.0% / 49.4 | 250 / 6500 / 100.0% / 379.6 | 250 / 8250 / 100.0% / 441.6 | 1.47× | `matched_noise` |
| 5 | s2 | 250 / 4000 / 100.0% / 458.2 | 250 / 5750 / 100.0% / 49.2 | 250 / 7000 / 100.0% / 379.9 | 250 / 7250 / 100.0% / 449.3 | 1.44× | `matched_noise` |

### R2: mod_add_97 TF (wd=0.0, 50k) — `matched_noise` wins `6/6`

| $k$ | Seed | `matched_noise` (`t_mem`/`t_grok`/val/`H`) | `dyadic_ste` (`t_mem`/`t_grok`/val/`H`) | `hard_thresh` (`t_mem`/`t_grok`/val/`H`) | `fp64` (`t_mem`/`t_grok`/val/`H`) | Ratio `t_dyad/t_noise` | Winner |
|---:|---:|---|---|---|---|---:|---|
| 2 | s0 | 2000 / 32750 / 97.3% / 458.6 | 1250 / None / 72.8% / 40.9 | -- | 250 / None / 6.7% / 449.2 | noise-only | `matched_noise` |
| 2 | s1 | 1750 / 15000 / 99.7% / 454.1 | 1500 / None / 82.2% / 40.7 | -- | 250 / None / 4.4% / 450.6 | noise-only | `matched_noise` |
| 2 | s2 | 1750 / 25000 / 98.7% / 456.5 | 1500 / None / 54.9% / 40.8 | -- | 250 / None / 5.0% / 450.5 | noise-only | `matched_noise` |
| 3 | s0 | 500 / 17000 / 99.6% / 456.4 | 250 / None / 15.7% / 44.7 | -- | 250 / None / 6.7% / 449.2 | noise-only | `matched_noise` |
| 3 | s1 | 500 / 22750 / 99.2% / 455.2 | 250 / None / 25.3% / 44.6 | -- | 250 / None / 4.4% / 450.6 | noise-only | `matched_noise` |
| 3 | s2 | 500 / 23500 / 98.7% / 451.6 | 250 / None / 9.2% / 44.6 | -- | 250 / None / 5.0% / 450.5 | noise-only | `matched_noise` |

### R3: mod_add_77 TF (wd=1.0, 20k) — `matched_noise` wins `6/6`

| $k$ | Seed | `matched_noise` (`t_mem`/`t_grok`/val/`H`) | `dyadic_ste` (`t_mem`/`t_grok`/val/`H`) | `hard_thresh` (`t_mem`/`t_grok`/val/`H`) | `fp64` (`t_mem`/`t_grok`/val/`H`) | Ratio `t_dyad/t_noise` | Winner |
|---:|---:|---|---|---|---|---:|---|
| 4 | s0 | 250 / 4250 / 100.0% / 448.5 | 250 / 11500 / 100.0% / 43.0 | -- | 250 / None / 13.4% / 447.8 | 2.71× | `matched_noise` |
| 4 | s1 | 500 / 6750 / 100.0% / 451.2 | 250 / 8250 / 100.0% / 43.1 | -- | 250 / None / 2.6% / 437.5 | 1.22× | `matched_noise` |
| 4 | s2 | 500 / 3000 / 100.0% / 446.6 | 250 / 6500 / 100.0% / 42.9 | -- | 250 / 14250 / 100.0% / 450.3 | 2.17× | `matched_noise` |
| 5 | s0 | 250 / 8250 / 100.0% / 452.3 | 250 / 10500 / 100.0% / 49.0 | 250 / None / 33.8% / 382.2 | 250 / None / 13.4% / 447.8 | 1.27× | `matched_noise` |
| 5 | s1 | 250 / 11250 / 100.0% / 444.3 | 250 / 13750 / 100.0% / 49.2 | 250 / None / 3.0% / 382.7 | 250 / None / 2.6% / 437.5 | 1.22× | `matched_noise` |
| 5 | s2 | 250 / 6000 / 100.0% / 450.7 | 250 / 8250 / 100.0% / 49.2 | 250 / 11000 / 100.0% / 379.3 | 250 / 14250 / 100.0% / 450.3 | 1.38× | `matched_noise` |

### R4: s5_comp TF (wd=1.0, 40k) — `matched_noise` wins `4/6`

| $k$ | Seed | `matched_noise` (`t_mem`/`t_grok`/val/`H`) | `dyadic_ste` (`t_mem`/`t_grok`/val/`H`) | `hard_thresh` (`t_mem`/`t_grok`/val/`H`) | `fp64` (`t_mem`/`t_grok`/val/`H`) | Ratio `t_dyad/t_noise` | Winner |
|---:|---:|---|---|---|---|---:|---|
| 4 | s0 | 750 / 13750 / 100.0% / 451.6 | 500 / 10000 / 100.0% / 44.1 | -- | 250 / None / 0.8% / 444.8 | 0.73× | `dyadic_ste` |
| 4 | s1 | 750 / 7250 / 100.0% / 454.3 | 500 / 17500 / 100.0% / 45.3 | -- | 250 / None / 0.9% / 446.1 | 2.41× | `matched_noise` |
| 4 | s2 | 750 / 4000 / 100.0% / 457.1 | 500 / 7750 / 100.0% / 43.5 | -- | 250 / 29500 / 100.0% / 454.3 | 1.94× | `matched_noise` |
| 5 | s0 | 500 / 36500 / 100.0% / 440.8 | 250 / 35000 / 100.0% / 50.5 | 250 / None / 0.9% / 383.3 | 250 / None / 0.8% / 444.8 | 0.96× | `dyadic_ste` |
| 5 | s1 | 500 / 11500 / 100.0% / 449.5 | 250 / 25250 / 100.0% / 50.8 | 250 / 31750 / 100.0% / 381.3 | 250 / None / 0.9% / 446.1 | 2.20× | `matched_noise` |
| 5 | s2 | 500 / 8000 / 100.0% / 460.4 | 250 / 11500 / 100.0% / 49.6 | 250 / 20250 / 100.0% / 380.1 | 250 / 29500 / 100.0% / 454.3 | 1.44× | `matched_noise` |

### R5: mod_add_97 2L MLP (wd=1.0, 40k) — `matched_noise` wins `6/6`

| $k$ | Seed | `matched_noise` (`t_mem`/`t_grok`/val/`H`) | `dyadic_ste` (`t_mem`/`t_grok`/val/`H`) | `hard_thresh` (`t_mem`/`t_grok`/val/`H`) | `fp64` (`t_mem`/`t_grok`/val/`H`) | Ratio `t_dyad/t_noise` | Winner |
|---:|---:|---|---|---|---|---:|---|
| 4 | s0 | 500 / 25500 / 99.7% / 103.2 | 500 / 27000 / 99.4% / 14.5 | -- | 500 / 34000 / 97.8% / 99.7 | 1.06× | `matched_noise` |
| 4 | s1 | 500 / 21000 / 99.9% / 101.1 | 500 / 22250 / 100.0% / 14.4 | -- | 500 / 30250 / 99.1% / 100.4 | 1.06× | `matched_noise` |
| 4 | s2 | 500 / 21250 / 99.9% / 101.8 | 500 / 23000 / 99.9% / 14.4 | -- | 500 / 36250 / 97.4% / 99.0 | 1.08× | `matched_noise` |
| 5 | s0 | 500 / 27500 / 99.8% / 101.1 | 500 / 33000 / 98.8% / 15.9 | -- | 500 / 34000 / 97.8% / 99.7 | 1.20× | `matched_noise` |
| 5 | s1 | 500 / 22750 / 99.8% / 103.2 | 500 / 26750 / 99.3% / 15.8 | -- | 500 / 30250 / 99.1% / 100.4 | 1.18× | `matched_noise` |
| 5 | s2 | 500 / 24500 / 99.7% / 102.5 | 500 / 30000 / 99.3% / 15.8 | -- | 500 / 36250 / 97.4% / 99.0 | 1.22× | `matched_noise` |

