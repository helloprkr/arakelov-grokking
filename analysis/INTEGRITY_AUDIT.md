# Phase 3B Forensic Integrity Audit (`INTEGRITY_AUDIT.md`)

**Scope:** All `192` preregistered Phase 3B runs defined in `configs/full_grid.yaml` (synced locally in `runs/`). Zero runs censored or excluded.
**Exact Weil height identity verified:** `h(p/q) = ln max(|p|, |q|) = ln max(1, |w|_∞) + Σ_{ℓ prime} ln max(1, |w|_ℓ)`

## 1. Completeness, Sentinels, and Provenance

- **Expected `configs/full_grid.yaml` runs:** `192` (duplicate config IDs: `0`)
- **Present `runs/p3b_*` directories:** `192`
- **`DONE` sentinels present:** `192/192` (**PASS**)
- **Missing expected runs:** `0`
- **Missing `DONE` sentinels:** `0`
- **Unexpected `p3b_*` directories:** `0`
- **Missing required run files / row-count mismatches:** `0`
- **Config parity mismatches vs `configs/full_grid.yaml`:** `0`
- **Non-Phase-3B directories present in `runs/` (excluded from Phase 3B analysis):** `27` legacy pilot/smoke dirs (`pilot__*`, `smoke_g2__*`) and `1` archive file(s) (drive-download-20261215T060444Z-1-001.zip).

### Git, Hardware, and Precision Provenance

| Provenance Field | Observed Distribution across 192 Runs |
|---|---|
| `git_commit` | `8d6d44de12bf` (192/192) |
| `git_dirty` | `True` (192/192) |
| Hardware / GPU | `NVIDIA A100-SXM4-80GB` (192/192) |
| PyTorch version | `2.14.1+cu130` (192/192) |
| Python version | `3.13.18` (192/192) |
| `dtype` (186 primary runs) | `float64` (186/186) |
| `dtype` (6 Softmax Collapse controls) | `float32` (6/6) |

> **Provenance Warning (`git_dirty=True` on 192/192 runs):** All 192 runs report commit `8d6d44de12bf` (`HEAD` of `main` at Phase 3B launch), but `git status --porcelain` was non-empty inside the Colab working tree (e.g., untracked runtime artifacts or notebook sync state). Code parity is anchored by identical `config.json`, `git_commit`, and deterministic CUDA settings, but `git_dirty=True` is logged here for strict auditability.

## 2. Numerical Hygiene, Exact Height Identity, and SGLD Diagnostics

- **Total `metrics.jsonl` rows scanned:** `22,032` (`718,182` numeric fields)
- **NaNs in `metrics.jsonl`:** `0` | **Infs in `metrics.jsonl`:** `0`
- **Exact projective height identity check** (`|H_layer - (sum_log_norm_inf + sum_log_norm_2 + sum_log_odd_gcd_corr)|` across all `22,032` rows): max error = `1.705e-13`, violations `> 1e-10` = `0`
- **Runs with `eval_llc=True`:** `180/180` (`936` total LLC milestone records, `20,592` numeric fields)
- **NaNs in `llc_trace.jsonl`:** `0` | **Infs in `llc_trace.jsonl`:** `0` | **SGLD `exploded=True`:** `0`
- **Flagged LLC milestones (`trace_drift > 0.5` OR `se / |mean| > 0.20` OR `llc_mean <= 0`):** **`167/936` (17.84%)** (`drift > 0.5`: `135`, `se/|mean| > 0.20`: `43`, `llc_mean <= 0`: `1`)

### Flagged LLC Breakdown by Milestone Tag and Regime

| Milestone Tag | Flagged / Total | Flag Rate |
|---|---:|---:|
| `init` | 32 / 180 | 17.8% |
| `mem` | 0 / 180 | 0.0% |
| `val25` | 8 / 144 | 5.6% |
| `val75` | 14 / 137 | 10.2% |
| `grok` | 21 / 134 | 15.7% |
| `final` | 94 / 180 | 52.2% |

**By task/architecture:** `mod_add_77/transformer`: 27, `mod_add_97/transformer`: 101, `s5_comp/transformer`: 39

### Complete List of ALL Flagged LLC Milestones (Zero Censoring)

| Run ID | Tag | Step | LLC Mean | LLC SE | SE/\|Mean\| | Drift | Base Loss | Val Acc | Flag Reason(s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `p3b_h2_mod97__mod_add_97__transformer__matched_noise__k3__lr0p001__wd0__s1` | `final` | 50000 | 0.104 | 0.024 | 0.231 | 1.799 | 4.002e-64 | 98.9% | drift=1.799>0.5, se/mean=0.231>0.20 |
| `p3b_s5__s5_comp__transformer__matched_noise__k4__lr0p001__wd1__s1` | `final` | 40000 | 4.814 | 0.307 | 0.064 | 1.370 | 7.634e-09 | 100.0% | drift=1.370>0.5 |
| `p3b_s5__s5_comp__transformer__matched_noise__k4__lr0p001__wd1__s2` | `final` | 40000 | 3.778 | 0.472 | 0.125 | 1.178 | 2.543e-09 | 100.0% | drift=1.178>0.5 |
| `p3b_s5__s5_comp__transformer__matched_noise__k5__lr0p001__wd1__s1` | `final` | 40000 | 12.877 | 1.231 | 0.096 | 1.002 | 3.731e-08 | 100.0% | drift=1.002>0.5 |
| `p3b_h2_mod97__mod_add_97__transformer__matched_noise__k3__lr0p001__wd0__s2` | `final` | 50000 | 0.177 | 0.052 | 0.293 | 0.998 | 1.582e-59 | 98.3% | drift=0.998>0.5, se/mean=0.293>0.20 |
| `p3b_mod77__mod_add_77__transformer__dyadic_ste__k4__lr0p001__wd1__s2` | `final` | 20000 | 2.081 | 0.423 | 0.203 | 0.985 | 9.296e-08 | 100.0% | drift=0.985>0.5, se/mean=0.203>0.20 |
| `p3b_s5__s5_comp__transformer__matched_noise__k5__lr0p001__wd1__s0` | `final` | 40000 | 12.856 | 0.990 | 0.077 | 0.960 | 4.574e-08 | 100.0% | drift=0.960>0.5 |
| `p3b_s5__s5_comp__transformer__hard_threshold_ste__k5__lr0p001__wd1__s1` | `final` | 40000 | 17.054 | 0.503 | 0.029 | 0.955 | 1.407e-07 | 100.0% | drift=0.955>0.5 |
| `p3b_s5__s5_comp__transformer__matched_noise__k5__lr0p001__wd1__s2` | `final` | 40000 | 5.352 | 0.351 | 0.066 | 0.945 | 3.060e-08 | 100.0% | drift=0.945>0.5 |
| `p3b_h3b_mod97_float__mod_add_97__transformer__float_mantissa_ste__m4__lr0p001__wd1__s1` | `final` | 20000 | 6.109 | 0.558 | 0.091 | 0.933 | 8.674e-08 | 100.0% | drift=0.933>0.5 |
| `p3b_h1_mod97__mod_add_97__transformer__dyadic_ste__k2__lr0p001__wd0p3__s0` | `final` | 20000 | 3.185 | 0.342 | 0.107 | 0.932 | 2.530e-08 | 100.0% | drift=0.932>0.5 |
| `p3b_h1_mod97__mod_add_97__transformer__dyadic_ste__k3__lr0p001__wd0p3__s1` | `final` | 20000 | 4.686 | 0.613 | 0.131 | 0.920 | 2.877e-08 | 100.0% | drift=0.920>0.5 |
| `p3b_mod77__mod_add_77__transformer__matched_noise__k5__lr0p001__wd1__s1` | `final` | 20000 | 2.388 | 0.395 | 0.165 | 0.872 | 4.983e-08 | 100.0% | drift=0.872>0.5 |
| `p3b_s5__s5_comp__transformer__dyadic_ste__k5__lr0p001__wd1__s0` | `final` | 40000 | 13.132 | 0.646 | 0.049 | 0.866 | 1.110e-07 | 100.0% | drift=0.866>0.5 |
| `p3b_h5_mod97__mod_add_97__transformer__matched_noise__k3__lr0p001__wd1__s1` | `final` | 20000 | 5.689 | 0.467 | 0.082 | 0.864 | 1.503e-05 | 100.0% | drift=0.864>0.5 |
| `p3b_mod77__mod_add_77__transformer__matched_noise__k5__lr0p001__wd1__s2` | `final` | 20000 | 2.952 | 0.648 | 0.220 | 0.854 | 5.262e-08 | 100.0% | drift=0.854>0.5, se/mean=0.220>0.20 |
| `p3b_h1_mod97__mod_add_97__transformer__dyadic_ste__k5__lr0p001__wd1__s1` | `final` | 20000 | 6.247 | 0.311 | 0.050 | 0.847 | 9.375e-08 | 100.0% | drift=0.847>0.5 |
| `p3b_h3a_mod97_fixed__mod_add_97__transformer__dyadic_ste__k5__I2__lr0p001__wd1__s1` | `final` | 20000 | 6.247 | 0.311 | 0.050 | 0.847 | 9.375e-08 | 100.0% | drift=0.847>0.5 |
| `p3b_mod77__mod_add_77__transformer__matched_noise__k5__lr0p001__wd1__s0` | `final` | 20000 | 2.166 | 0.357 | 0.165 | 0.833 | 4.710e-08 | 100.0% | drift=0.833>0.5 |
| `p3b_h3a_mod97_float__mod_add_97__transformer__float_mantissa_ste_bounded__m5__lr0p001__wd1__s1` | `final` | 20000 | 6.203 | 0.313 | 0.050 | 0.827 | 8.588e-08 | 100.0% | drift=0.827>0.5 |
| `p3b_h1_mod97__mod_add_97__transformer__dyadic_ste__k3__lr0p001__wd0p3__s0` | `final` | 20000 | 5.357 | 0.511 | 0.095 | 0.803 | 2.248e-08 | 100.0% | drift=0.803>0.5 |
| `p3b_h1_mod97__mod_add_97__transformer__fp64__lr0p001__wd1__s1` | `final` | 20000 | 6.071 | 0.100 | 0.016 | 0.802 | 8.648e-08 | 100.0% | drift=0.802>0.5 |
| `p3b_h5_mod97__mod_add_97__transformer__hard_threshold_ste__k4__lr0p001__wd1__s1` | `final` | 20000 | 5.963 | 0.455 | 0.076 | 0.789 | 8.994e-08 | 100.0% | drift=0.789>0.5 |
| `p3b_h1_mod97__mod_add_97__transformer__dyadic_ste__k8__lr0p001__wd1__s2` | `final` | 20000 | 6.704 | 0.424 | 0.063 | 0.785 | 8.456e-08 | 100.0% | drift=0.785>0.5 |
| `p3b_s5__s5_comp__transformer__dyadic_ste__k4__lr0p001__wd1__s0` | `final` | 40000 | 13.337 | 0.775 | 0.058 | 0.784 | 1.197e-07 | 100.0% | drift=0.784>0.5 |
| `p3b_s5__s5_comp__transformer__dyadic_ste__k5__lr0p001__wd1__s1` | `final` | 40000 | 22.672 | 0.614 | 0.027 | 0.784 | 1.462e-07 | 100.0% | drift=0.784>0.5 |
| `p3b_mod77__mod_add_77__transformer__dyadic_ste__k5__lr0p001__wd1__s0` | `final` | 20000 | 2.566 | 0.288 | 0.112 | 0.781 | 7.293e-08 | 100.0% | drift=0.781>0.5 |
| `p3b_h1_mod97__mod_add_97__transformer__fp64__lr0p001__wd1__s0` | `final` | 20000 | 6.205 | 0.285 | 0.046 | 0.772 | 8.600e-08 | 100.0% | drift=0.772>0.5 |
| `p3b_h5_mod97__mod_add_97__transformer__hard_threshold_ste__k3__lr0p001__wd1__s0` | `final` | 20000 | 7.115 | 0.648 | 0.091 | 0.765 | 1.010e-07 | 100.0% | drift=0.765>0.5 |
| `p3b_h3b_mod97_float__mod_add_97__transformer__float_mantissa_ste__m5__lr0p001__wd1__s0` | `final` | 20000 | 6.741 | 0.308 | 0.046 | 0.762 | 9.617e-08 | 100.0% | drift=0.762>0.5 |
| `p3b_mod77__mod_add_77__transformer__dyadic_ste__k4__lr0p001__wd1__s0` | `final` | 20000 | 3.240 | 0.432 | 0.133 | 0.756 | 7.923e-08 | 100.0% | drift=0.756>0.5 |
| `p3b_s5__s5_comp__transformer__fp64__lr0p001__wd1__s2` | `final` | 40000 | 42.101 | 2.269 | 0.054 | 0.754 | 8.488e-08 | 100.0% | drift=0.754>0.5 |
| `p3b_h1_mod97__mod_add_97__transformer__dyadic_ste__k3__lr0p001__wd1__s1` | `final` | 20000 | 5.244 | 0.299 | 0.057 | 0.750 | 1.316e-07 | 100.0% | drift=0.750>0.5 |
| `p3b_h3a_mod97_fixed__mod_add_97__transformer__dyadic_ste__k3__I2__lr0p001__wd1__s1` | `final` | 20000 | 5.244 | 0.299 | 0.057 | 0.750 | 1.316e-07 | 100.0% | drift=0.750>0.5 |
| `p3b_s5__s5_comp__transformer__matched_noise__k4__lr0p001__wd1__s0` | `final` | 40000 | 39.314 | 2.148 | 0.055 | 0.743 | 6.785e-07 | 100.0% | drift=0.743>0.5 |
| `p3b_s5__s5_comp__transformer__dyadic_ste__k4__lr0p001__wd1__s2` | `final` | 40000 | 46.261 | 1.149 | 0.025 | 0.742 | 9.070e-08 | 100.0% | drift=0.742>0.5 |
| `p3b_h5_mod97__mod_add_97__transformer__matched_noise__k4__lr0p001__wd1__s1` | `final` | 20000 | 7.413 | 0.649 | 0.088 | 0.731 | 2.589e-06 | 100.0% | drift=0.731>0.5 |
| `p3b_h3b_mod97_float__mod_add_97__transformer__float_mantissa_ste__m4__lr0p001__wd1__s0` | `final` | 20000 | 6.278 | 0.323 | 0.051 | 0.725 | 8.603e-08 | 100.0% | drift=0.725>0.5 |
| `p3b_h3a_mod97_fixed__mod_add_97__transformer__dyadic_ste__k7__I2__lr0p001__wd1__s1` | `final` | 20000 | 12.849 | 0.547 | 0.043 | 0.714 | 8.384e-08 | 100.0% | drift=0.714>0.5 |
| `p3b_s5__s5_comp__transformer__hard_threshold_ste__k5__lr0p001__wd1__s2` | `final` | 40000 | 39.702 | 1.554 | 0.039 | 0.706 | 8.535e-08 | 100.0% | drift=0.706>0.5 |
| `p3b_s5__s5_comp__transformer__dyadic_ste__k5__lr0p001__wd1__s2` | `final` | 40000 | 47.049 | 0.794 | 0.017 | 0.702 | 9.541e-08 | 100.0% | drift=0.702>0.5 |
| `p3b_h1_mod97__mod_add_97__transformer__dyadic_ste__k8__lr0p001__wd1__s1` | `final` | 20000 | 9.571 | 0.397 | 0.041 | 0.702 | 7.959e-08 | 100.0% | drift=0.702>0.5 |
| `p3b_h3a_mod97_float__mod_add_97__transformer__float_mantissa_ste_bounded__m3__lr0p001__wd1__s1` | `final` | 20000 | 6.471 | 0.422 | 0.065 | 0.694 | 8.703e-08 | 100.0% | drift=0.694>0.5 |
| `p3b_mod77__mod_add_77__transformer__matched_noise__k4__lr0p001__wd1__s2` | `final` | 20000 | 3.929 | 0.164 | 0.042 | 0.693 | 4.436e-06 | 100.0% | drift=0.693>0.5 |
| `p3b_mod77__mod_add_77__transformer__hard_threshold_ste__k5__lr0p001__wd1__s2` | `final` | 20000 | 6.373 | 0.700 | 0.110 | 0.687 | 7.148e-08 | 100.0% | drift=0.687>0.5 |
| `p3b_h3a_mod97_float__mod_add_97__transformer__float_mantissa_ste_bounded__m5__lr0p001__wd1__s0` | `final` | 20000 | 5.484 | 0.285 | 0.052 | 0.682 | 8.617e-08 | 100.0% | drift=0.682>0.5 |
| `p3b_h3a_mod97_fixed__mod_add_97__transformer__dyadic_ste__k7__I2__lr0p001__wd1__s0` | `final` | 20000 | 10.020 | 0.221 | 0.022 | 0.659 | 9.150e-08 | 100.0% | drift=0.659>0.5 |
| `p3b_h1_mod97__mod_add_97__transformer__dyadic_ste__k2__lr0p001__wd0p1__s0` | `final` | 20000 | 7.283 | 0.705 | 0.097 | 0.657 | 1.423e-08 | 100.0% | drift=0.657>0.5 |
| `p3b_h3b_mod97_float__mod_add_97__transformer__float_mantissa_ste__m5__lr0p001__wd1__s1` | `final` | 20000 | 10.656 | 0.347 | 0.033 | 0.655 | 8.453e-08 | 100.0% | drift=0.655>0.5 |
| `p3b_h1_mod97__mod_add_97__transformer__dyadic_ste__k3__lr0p001__wd1__s0` | `final` | 20000 | 6.897 | 0.535 | 0.078 | 0.654 | 1.041e-07 | 100.0% | drift=0.654>0.5 |
| `p3b_h3a_mod97_fixed__mod_add_97__transformer__dyadic_ste__k3__I2__lr0p001__wd1__s0` | `final` | 20000 | 6.897 | 0.535 | 0.078 | 0.654 | 1.041e-07 | 100.0% | drift=0.654>0.5 |
| `p3b_h5_mod97__mod_add_97__transformer__hard_threshold_ste__k4__lr0p001__wd1__s2` | `final` | 20000 | 6.635 | 0.425 | 0.064 | 0.651 | 8.967e-08 | 100.0% | drift=0.651>0.5 |
| `p3b_h5_mod97__mod_add_97__transformer__matched_noise__k3__lr0p001__wd1__s0` | `final` | 20000 | 14.340 | 0.596 | 0.042 | 0.644 | 1.715e-04 | 99.9% | drift=0.644>0.5 |
| `p3b_mod77__mod_add_77__transformer__matched_noise__k4__lr0p001__wd1__s0` | `final` | 20000 | 5.420 | 0.329 | 0.061 | 0.637 | 6.365e-06 | 100.0% | drift=0.637>0.5 |
| `p3b_h5_mod97__mod_add_97__transformer__matched_noise__k5__lr0p001__wd1__s0` | `final` | 20000 | 4.463 | 0.143 | 0.032 | 0.636 | 5.146e-08 | 100.0% | drift=0.636>0.5 |
| `p3b_h1_mod97__mod_add_97__transformer__dyadic_ste__k2__lr0p001__wd0p3__s2` | `final` | 20000 | 5.384 | 0.481 | 0.089 | 0.635 | 9.970e-08 | 100.0% | drift=0.635>0.5 |
| `p3b_h1_mod97__mod_add_97__transformer__dyadic_ste__k4__lr0p001__wd0p3__s1` | `final` | 20000 | 6.059 | 0.604 | 0.100 | 0.630 | 2.388e-08 | 100.0% | drift=0.630>0.5 |
| `p3b_h1_mod97__mod_add_97__transformer__dyadic_ste__k8__lr0p001__wd1__s0` | `final` | 20000 | 4.499 | 0.277 | 0.062 | 0.621 | 8.833e-08 | 100.0% | drift=0.621>0.5 |
| `p3b_mod77__mod_add_77__transformer__fp64__lr0p001__wd1__s2` | `final` | 20000 | 6.538 | 0.620 | 0.095 | 0.620 | 7.938e-08 | 100.0% | drift=0.620>0.5 |
| `p3b_h3b_mod97_float__mod_add_97__transformer__float_mantissa_ste__m4__lr0p001__wd1__s2` | `final` | 20000 | 6.007 | 0.334 | 0.056 | 0.617 | 8.467e-08 | 100.0% | drift=0.617>0.5 |
| `p3b_h1_mod97__mod_add_97__transformer__dyadic_ste__k5__lr0p001__wd0p3__s0` | `final` | 20000 | 10.669 | 0.832 | 0.078 | 0.609 | 2.739e-08 | 100.0% | drift=0.609>0.5 |
| `p3b_h3a_mod97_float__mod_add_97__transformer__float_mantissa_ste_bounded__m5__lr0p001__wd1__s2` | `final` | 20000 | 6.328 | 0.338 | 0.053 | 0.609 | 8.441e-08 | 100.0% | drift=0.609>0.5 |
| `p3b_h1_mod97__mod_add_97__transformer__dyadic_ste__k3__lr0p001__wd1__s2` | `final` | 20000 | 5.569 | 0.168 | 0.030 | 0.608 | 1.078e-07 | 100.0% | drift=0.608>0.5 |
| `p3b_h3a_mod97_fixed__mod_add_97__transformer__dyadic_ste__k3__I2__lr0p001__wd1__s2` | `final` | 20000 | 5.569 | 0.168 | 0.030 | 0.608 | 1.078e-07 | 100.0% | drift=0.608>0.5 |
| `p3b_h1_mod97__mod_add_97__transformer__fp64__lr0p001__wd1__s2` | `final` | 20000 | 11.847 | 0.516 | 0.044 | 0.605 | 8.441e-08 | 100.0% | drift=0.605>0.5 |
| `p3b_h3a_mod97_float__mod_add_97__transformer__float_mantissa_ste_bounded__m1__lr0p001__wd1__s1` | `final` | 20000 | 10.870 | 1.081 | 0.099 | 0.598 | 9.066e-08 | 100.0% | drift=0.598>0.5 |
| `p3b_h3a_mod97_float__mod_add_97__transformer__float_mantissa_ste_bounded__m3__lr0p001__wd1__s0` | `final` | 20000 | 6.507 | 0.756 | 0.116 | 0.594 | 8.885e-08 | 100.0% | drift=0.594>0.5 |
| `p3b_h2_mod97__mod_add_97__transformer__matched_noise__k3__lr0p001__wd0__s0` | `final` | 50000 | 0.237 | 0.094 | 0.397 | 0.593 | 2.428e-62 | 99.0% | drift=0.593>0.5, se/mean=0.397>0.20 |
| `p3b_mod77__mod_add_77__transformer__dyadic_ste__k5__lr0p001__wd1__s2` | `final` | 20000 | 6.674 | 0.550 | 0.082 | 0.589 | 8.033e-08 | 100.0% | drift=0.589>0.5 |
| `p3b_h3b_mod97_float__mod_add_97__transformer__float_mantissa_ste__m5__lr0p001__wd1__s2` | `final` | 20000 | 9.745 | 0.866 | 0.089 | 0.586 | 8.299e-08 | 100.0% | drift=0.586>0.5 |
| `p3b_h5_mod97__mod_add_97__transformer__hard_threshold_ste__k5__lr0p001__wd1__s2` | `final` | 20000 | 11.091 | 0.457 | 0.041 | 0.586 | 8.457e-08 | 100.0% | drift=0.586>0.5 |
| `p3b_h5_mod97__mod_add_97__transformer__hard_threshold_ste__k3__lr0p001__wd1__s2` | `final` | 20000 | 6.217 | 0.470 | 0.076 | 0.585 | 9.100e-08 | 100.0% | drift=0.585>0.5 |
| `p3b_mod77__mod_add_77__transformer__dyadic_ste__k4__lr0p001__wd1__s1` | `final` | 20000 | 4.108 | 0.229 | 0.056 | 0.583 | 9.570e-08 | 100.0% | drift=0.583>0.5 |
| `p3b_h5_mod97__mod_add_97__transformer__matched_noise__k5__lr0p001__wd1__s1` | `final` | 20000 | 5.399 | 0.971 | 0.180 | 0.581 | 4.839e-08 | 100.0% | drift=0.581>0.5 |
| `p3b_h1_mod97__mod_add_97__transformer__dyadic_ste__k5__lr0p001__wd1__s0` | `final` | 20000 | 6.365 | 0.522 | 0.082 | 0.574 | 8.836e-08 | 100.0% | drift=0.574>0.5 |
| `p3b_h3a_mod97_fixed__mod_add_97__transformer__dyadic_ste__k5__I2__lr0p001__wd1__s0` | `final` | 20000 | 6.365 | 0.522 | 0.082 | 0.574 | 8.836e-08 | 100.0% | drift=0.574>0.5 |
| `p3b_h5_mod97__mod_add_97__transformer__matched_noise__k4__lr0p001__wd1__s2` | `final` | 20000 | 9.879 | 0.514 | 0.052 | 0.573 | 8.467e-06 | 100.0% | drift=0.573>0.5 |
| `p3b_h5_mod97__mod_add_97__transformer__hard_threshold_ste__k3__lr0p001__wd1__s1` | `final` | 20000 | 4.989 | 0.708 | 0.142 | 0.565 | 9.964e-08 | 100.0% | drift=0.565>0.5 |
| `p3b_h5_mod97__mod_add_97__transformer__matched_noise__k3__lr0p001__wd1__s2` | `final` | 20000 | 11.133 | 0.718 | 0.065 | 0.565 | 6.005e-05 | 100.0% | drift=0.565>0.5 |
| `p3b_h1_mod97__mod_add_97__transformer__dyadic_ste__k2__lr0p001__wd0p3__s1` | `final` | 20000 | 4.885 | 0.297 | 0.061 | 0.556 | 3.443e-08 | 100.0% | drift=0.556>0.5 |
| `p3b_h1_mod97__mod_add_97__transformer__dyadic_ste__k3__lr0p001__wd0p3__s2` | `final` | 20000 | 7.006 | 0.568 | 0.081 | 0.556 | 2.737e-08 | 100.0% | drift=0.556>0.5 |
| `p3b_h3a_mod97_float__mod_add_97__transformer__float_mantissa_ste_bounded__m3__lr0p001__wd1__s2` | `final` | 20000 | 9.220 | 0.503 | 0.055 | 0.555 | 8.849e-08 | 100.0% | drift=0.555>0.5 |
| `p3b_h5_mod97__mod_add_97__transformer__hard_threshold_ste__k5__lr0p001__wd1__s1` | `final` | 20000 | 10.214 | 0.286 | 0.028 | 0.554 | 8.044e-08 | 100.0% | drift=0.554>0.5 |
| `p3b_h1_mod97__mod_add_97__transformer__dyadic_ste__k3__lr0p001__wd0p1__s0` | `final` | 20000 | 19.025 | 1.585 | 0.083 | 0.546 | 6.743e-08 | 99.8% | drift=0.546>0.5 |
| `p3b_h1_mod97__mod_add_97__transformer__dyadic_ste__k5__lr0p001__wd0p3__s2` | `final` | 20000 | 11.516 | 0.309 | 0.027 | 0.544 | 2.521e-08 | 100.0% | drift=0.544>0.5 |
| `p3b_s5__s5_comp__transformer__dyadic_ste__k4__lr0p001__wd1__s1` | `final` | 40000 | 62.340 | 0.461 | 0.007 | 0.539 | 2.174e-06 | 100.0% | drift=0.539>0.5 |
| `p3b_h1_mod97__mod_add_97__transformer__dyadic_ste__k5__lr0p001__wd0p3__s1` | `final` | 20000 | 21.543 | 1.812 | 0.084 | 0.532 | 3.492e-08 | 98.2% | drift=0.532>0.5 |
| `p3b_h3a_mod97_float__mod_add_97__transformer__float_mantissa_ste_bounded__m1__lr0p001__wd1__s2` | `final` | 20000 | 11.921 | 0.444 | 0.037 | 0.528 | 8.617e-08 | 100.0% | drift=0.528>0.5 |
| `p3b_h1_mod97__mod_add_97__transformer__dyadic_ste__k2__lr0p001__wd0p1__s1` | `final` | 20000 | 6.909 | 0.489 | 0.071 | 0.519 | 1.207e-08 | 100.0% | drift=0.519>0.5 |
| `p3b_mod77__mod_add_77__transformer__dyadic_ste__k5__lr0p001__wd1__s1` | `final` | 20000 | 6.144 | 0.434 | 0.071 | 0.517 | 8.852e-08 | 100.0% | drift=0.517>0.5 |
| `p3b_h5_mod97__mod_add_97__transformer__matched_noise__k5__lr0p001__wd1__s2` | `final` | 20000 | 6.294 | 0.259 | 0.041 | 0.513 | 5.127e-08 | 100.0% | drift=0.513>0.5 |
| `p3b_h2_mod97__mod_add_97__transformer__matched_noise__k2__lr0p001__wd0__s2` | `final` | 50000 | 0.000 | 0.000 | inf | 0.000 | 5.596e-176 | 97.9% | se/mean=inf>0.20 |
| `p3b_h2_mod97__mod_add_97__transformer__matched_noise__k2__lr0p001__wd0__s1` | `final` | 50000 | 0.000 | 0.000 | inf | 0.000 | 7.886e-173 | 99.6% | se/mean=inf>0.20 |
| `p3b_h2_mod97__mod_add_97__transformer__matched_noise__k2__lr0p001__wd0__s0` | `final` | 50000 | 0.000 | 0.000 | inf | 0.000 | 2.307e-199 | 96.9% | se/mean=inf>0.20 |
| `p3b_h2_mod97__mod_add_97__transformer__matched_noise__k2__lr0p001__wd0__s1` | `grok` | 15000 | 0.000 | 0.000 | 1.000 | 2.000 | 1.309e-46 | 95.3% | drift=2.000>0.5, se/mean=1.000>0.20 |
| `p3b_mod77__mod_add_77__transformer__matched_noise__k4__lr0p001__wd1__s1` | `grok` | 6750 | 10.095 | 0.984 | 0.097 | 0.721 | 5.134e-06 | 98.0% | drift=0.721>0.5 |
| `p3b_h2_mod97__mod_add_97__transformer__matched_noise__k3__lr0p001__wd0__s1` | `grok` | 22750 | 0.697 | 0.168 | 0.242 | 0.683 | 5.954e-26 | 95.1% | drift=0.683>0.5, se/mean=0.242>0.20 |
| `p3b_s5__s5_comp__transformer__matched_noise__k4__lr0p001__wd1__s0` | `grok` | 13750 | 50.300 | 2.515 | 0.050 | 0.658 | 2.250e-05 | 99.2% | drift=0.658>0.5 |
| `p3b_s5__s5_comp__transformer__matched_noise__k4__lr0p001__wd1__s1` | `grok` | 7250 | 79.471 | 0.683 | 0.009 | 0.640 | 7.010e-05 | 96.7% | drift=0.640>0.5 |
| `p3b_mod77__mod_add_77__transformer__matched_noise__k5__lr0p001__wd1__s2` | `grok` | 6000 | 13.720 | 0.651 | 0.047 | 0.636 | 8.076e-08 | 96.6% | drift=0.636>0.5 |
| `p3b_s5__s5_comp__transformer__matched_noise__k5__lr0p001__wd1__s0` | `grok` | 36500 | 111.357 | 3.189 | 0.029 | 0.594 | 2.176e-06 | 95.7% | drift=0.594>0.5 |
| `p3b_s5__s5_comp__transformer__hard_threshold_ste__k5__lr0p001__wd1__s1` | `grok` | 31750 | 63.021 | 1.723 | 0.027 | 0.557 | 1.886e-07 | 97.5% | drift=0.557>0.5 |
| `p3b_h5_mod97__mod_add_97__transformer__matched_noise__k3__lr0p001__wd1__s1` | `grok` | 1500 | 15.359 | 0.408 | 0.027 | 0.556 | 3.171e-04 | 99.8% | drift=0.556>0.5 |
| `p3b_mod77__mod_add_77__transformer__matched_noise__k4__lr0p001__wd1__s0` | `grok` | 4250 | 15.794 | 0.187 | 0.012 | 0.537 | 4.139e-05 | 97.6% | drift=0.537>0.5 |
| `p3b_h1_mod97__mod_add_97__transformer__dyadic_ste__k5__lr0p001__wd0p3__s1` | `grok` | 19500 | 24.957 | 1.571 | 0.063 | 0.530 | 3.685e-08 | 95.6% | drift=0.530>0.5 |
| `p3b_h1_mod97__mod_add_97__transformer__fp64__lr0p001__wd1__s0` | `grok` | 5750 | 34.537 | 0.529 | 0.015 | 0.513 | 1.394e-07 | 96.4% | drift=0.513>0.5 |
| `p3b_h3a_mod97_float__mod_add_97__transformer__float_mantissa_ste_bounded__m1__lr0p001__wd1__s0` | `grok` | 6500 | 27.132 | 1.001 | 0.037 | 0.509 | 1.423e-07 | 98.0% | drift=0.509>0.5 |
| `p3b_h3a_mod97_float__mod_add_97__transformer__float_mantissa_ste_bounded__m5__lr0p001__wd1__s2` | `grok` | 7250 | 26.538 | 0.795 | 0.030 | 0.508 | 1.245e-07 | 99.3% | drift=0.508>0.5 |
| `p3b_s5__s5_comp__transformer__hard_threshold_ste__k5__lr0p001__wd1__s2` | `grok` | 20250 | 80.659 | 2.682 | 0.033 | 0.503 | 1.370e-07 | 99.9% | drift=0.503>0.5 |
| `p3b_h1_mod97__mod_add_97__transformer__fp64__lr0p001__wd1__s1` | `grok` | 8250 | 26.651 | 1.257 | 0.047 | 0.500 | 1.308e-07 | 97.9% | drift=0.500>0.5 |
| `p3b_h2_mod97__mod_add_97__transformer__matched_noise__k3__lr0p001__wd0__s2` | `grok` | 23500 | 0.951 | 0.253 | 0.266 | 0.397 | 2.121e-29 | 95.3% | se/mean=0.266>0.20 |
| `p3b_h2_mod97__mod_add_97__transformer__matched_noise__k2__lr0p001__wd0__s2` | `grok` | 25000 | 0.000 | 0.000 | inf | 0.000 | 4.577e-85 | 95.2% | se/mean=inf>0.20 |
| `p3b_h2_mod97__mod_add_97__transformer__matched_noise__k2__lr0p001__wd0__s0` | `grok` | 32750 | 0.000 | 0.000 | inf | 0.000 | 2.162e-93 | 95.3% | se/mean=inf>0.20 |
| `p3b_h2_mod97__mod_add_97__transformer__dyadic_ste__k1__lr0p001__wd0__s2` | `init` | 0 | 0.479 | 0.126 | 0.263 | 0.793 | 4.575e+00 | 1.0% | drift=0.793>0.5, se/mean=0.263>0.20 |
| `p3b_mod77__mod_add_77__transformer__fp64__lr0p001__wd1__s1` | `init` | 0 | 3.139 | 0.304 | 0.097 | 0.569 | 4.363e+00 | 1.2% | drift=0.569>0.5 |
| `p3b_mod77__mod_add_77__transformer__matched_noise__k4__lr0p001__wd1__s1` | `init` | 0 | 3.139 | 0.304 | 0.097 | 0.569 | 4.363e+00 | 1.2% | drift=0.569>0.5 |
| `p3b_mod77__mod_add_77__transformer__matched_noise__k5__lr0p001__wd1__s1` | `init` | 0 | 3.139 | 0.304 | 0.097 | 0.569 | 4.363e+00 | 1.2% | drift=0.569>0.5 |
| `p3b_mod77__mod_add_77__transformer__dyadic_ste__k5__lr0p001__wd1__s1` | `init` | 0 | 3.379 | 0.258 | 0.076 | 0.545 | 4.363e+00 | 1.3% | drift=0.545>0.5 |
| `p3b_mod77__mod_add_77__transformer__hard_threshold_ste__k5__lr0p001__wd1__s1` | `init` | 0 | 3.196 | 0.300 | 0.094 | 0.537 | 4.362e+00 | 1.2% | drift=0.537>0.5 |
| `p3b_mod77__mod_add_77__transformer__dyadic_ste__k4__lr0p001__wd1__s1` | `init` | 0 | 2.755 | 0.480 | 0.174 | 0.526 | 4.370e+00 | 1.2% | drift=0.526>0.5 |
| `p3b_h2_mod97__mod_add_97__transformer__dyadic_ste__k1__lr0p001__wd0__s1` | `init` | 0 | 0.467 | 0.164 | 0.350 | 0.504 | 4.575e+00 | 1.0% | drift=0.504>0.5, se/mean=0.350>0.20 |
| `p3b_mod77__mod_add_77__transformer__dyadic_ste__k5__lr0p001__wd1__s0` | `init` | 0 | 3.377 | 0.687 | 0.203 | 0.427 | 4.363e+00 | 1.3% | se/mean=0.203>0.20 |
| `p3b_mod77__mod_add_77__transformer__hard_threshold_ste__k5__lr0p001__wd1__s0` | `init` | 0 | 3.260 | 0.682 | 0.209 | 0.424 | 4.363e+00 | 1.7% | se/mean=0.209>0.20 |
| `p3b_s5__s5_comp__transformer__fp64__lr0p001__wd1__s0` | `init` | 0 | 6.165 | 1.537 | 0.249 | 0.377 | 4.806e+00 | 0.8% | se/mean=0.249>0.20 |
| `p3b_s5__s5_comp__transformer__matched_noise__k4__lr0p001__wd1__s0` | `init` | 0 | 6.165 | 1.537 | 0.249 | 0.377 | 4.806e+00 | 0.8% | se/mean=0.249>0.20 |
| `p3b_s5__s5_comp__transformer__matched_noise__k5__lr0p001__wd1__s0` | `init` | 0 | 6.165 | 1.537 | 0.249 | 0.377 | 4.806e+00 | 0.8% | se/mean=0.249>0.20 |
| `p3b_s5__s5_comp__transformer__dyadic_ste__k5__lr0p001__wd1__s1` | `init` | 0 | 6.878 | 1.574 | 0.229 | 0.369 | 4.810e+00 | 0.8% | se/mean=0.229>0.20 |
| `p3b_s5__s5_comp__transformer__fp64__lr0p001__wd1__s1` | `init` | 0 | 6.650 | 1.377 | 0.207 | 0.358 | 4.808e+00 | 0.9% | se/mean=0.207>0.20 |
| `p3b_s5__s5_comp__transformer__matched_noise__k4__lr0p001__wd1__s1` | `init` | 0 | 6.650 | 1.377 | 0.207 | 0.358 | 4.808e+00 | 0.9% | se/mean=0.207>0.20 |
| `p3b_s5__s5_comp__transformer__matched_noise__k5__lr0p001__wd1__s1` | `init` | 0 | 6.650 | 1.377 | 0.207 | 0.358 | 4.808e+00 | 0.9% | se/mean=0.207>0.20 |
| `p3b_s5__s5_comp__transformer__dyadic_ste__k5__lr0p001__wd1__s0` | `init` | 0 | 6.247 | 1.644 | 0.263 | 0.348 | 4.806e+00 | 0.8% | se/mean=0.263>0.20 |
| `p3b_s5__s5_comp__transformer__hard_threshold_ste__k5__lr0p001__wd1__s0` | `init` | 0 | 6.464 | 1.607 | 0.249 | 0.344 | 4.806e+00 | 0.8% | se/mean=0.249>0.20 |
| `p3b_s5__s5_comp__transformer__dyadic_ste__k4__lr0p001__wd1__s0` | `init` | 0 | 6.340 | 1.271 | 0.200 | 0.304 | 4.812e+00 | 0.9% | se/mean=0.200>0.20 |
| `p3b_h2_mod97__mod_add_97__transformer__dyadic_ste__k1__lr0p001__wd0__s0` | `init` | 0 | 0.578 | 0.168 | 0.290 | 0.286 | 4.576e+00 | 1.0% | se/mean=0.290>0.20 |
| `p3b_h1_mod97__mod_add_97__transformer__dyadic_ste__k4__lr0p001__wd0__s1` | `init` | 0 | 5.886 | 1.239 | 0.210 | 0.244 | 4.597e+00 | 1.0% | se/mean=0.210>0.20 |
| `p3b_h1_mod97__mod_add_97__transformer__dyadic_ste__k4__lr0p001__wd0p1__s1` | `init` | 0 | 5.886 | 1.239 | 0.210 | 0.244 | 4.597e+00 | 1.0% | se/mean=0.210>0.20 |
| `p3b_h1_mod97__mod_add_97__transformer__dyadic_ste__k4__lr0p001__wd0p3__s1` | `init` | 0 | 5.886 | 1.239 | 0.210 | 0.244 | 4.597e+00 | 1.0% | se/mean=0.210>0.20 |
| `p3b_h1_mod97__mod_add_97__transformer__dyadic_ste__k4__lr0p001__wd1__s1` | `init` | 0 | 5.886 | 1.239 | 0.210 | 0.244 | 4.597e+00 | 1.0% | se/mean=0.210>0.20 |
| `p3b_h3a_mod97_float__mod_add_97__transformer__float_mantissa_ste_bounded__m3__lr0p001__wd1__s1` | `init` | 0 | 6.025 | 1.212 | 0.201 | 0.180 | 4.595e+00 | 1.0% | se/mean=0.201>0.20 |
| `p3b_h3a_mod97_float__mod_add_97__transformer__float_mantissa_ste_bounded__m1__lr0p001__wd1__s1` | `init` | 0 | 5.953 | 1.354 | 0.227 | 0.161 | 4.595e+00 | 1.0% | se/mean=0.227>0.20 |
| `p3b_h1_mod97__mod_add_97__transformer__dyadic_ste__k5__lr0p001__wd0__s1` | `init` | 0 | 5.792 | 1.213 | 0.209 | 0.133 | 4.597e+00 | 1.0% | se/mean=0.209>0.20 |
| `p3b_h1_mod97__mod_add_97__transformer__dyadic_ste__k5__lr0p001__wd0p1__s1` | `init` | 0 | 5.792 | 1.213 | 0.209 | 0.133 | 4.597e+00 | 1.0% | se/mean=0.209>0.20 |
| `p3b_h1_mod97__mod_add_97__transformer__dyadic_ste__k5__lr0p001__wd0p3__s1` | `init` | 0 | 5.792 | 1.213 | 0.209 | 0.133 | 4.597e+00 | 1.0% | se/mean=0.209>0.20 |
| `p3b_h1_mod97__mod_add_97__transformer__dyadic_ste__k5__lr0p001__wd1__s1` | `init` | 0 | 5.792 | 1.213 | 0.209 | 0.133 | 4.597e+00 | 1.0% | se/mean=0.209>0.20 |
| `p3b_h3a_mod97_fixed__mod_add_97__transformer__dyadic_ste__k5__I2__lr0p001__wd1__s1` | `init` | 0 | 5.792 | 1.213 | 0.209 | 0.133 | 4.597e+00 | 1.0% | se/mean=0.209>0.20 |
| `p3b_h2_mod97__mod_add_97__transformer__matched_noise__k3__lr0p001__wd0__s1` | `val25` | 1750 | 24.256 | 1.535 | 0.063 | 0.813 | 2.902e-07 | 25.1% | drift=0.813>0.5 |
| `p3b_h2_mod97__mod_add_97__transformer__matched_noise__k3__lr0p001__wd0__s2` | `val25` | 1000 | 54.659 | 0.101 | 0.002 | 0.616 | 2.766e-05 | 26.3% | drift=0.616>0.5 |
| `p3b_s5__s5_comp__transformer__matched_noise__k4__lr0p001__wd1__s1` | `val25` | 6750 | 189.526 | 5.049 | 0.027 | 0.545 | 4.843e-04 | 44.7% | drift=0.545>0.5 |
| `p3b_s5__s5_comp__transformer__matched_noise__k4__lr0p001__wd1__s2` | `val25` | 3750 | 163.250 | 4.526 | 0.028 | 0.526 | 6.005e-04 | 67.8% | drift=0.526>0.5 |
| `p3b_s5__s5_comp__transformer__matched_noise__k4__lr0p001__wd1__s0` | `val25` | 12750 | 232.553 | 4.869 | 0.021 | 0.519 | 7.181e-04 | 28.2% | drift=0.519>0.5 |
| `p3b_mod77__mod_add_77__transformer__matched_noise__k4__lr0p001__wd1__s1` | `val25` | 4750 | 38.922 | 0.318 | 0.008 | 0.518 | 1.156e-04 | 32.9% | drift=0.518>0.5 |
| `p3b_h2_mod97__mod_add_97__transformer__dyadic_ste__k1__lr0p001__wd0__s2` | `val25` | 1500 | 13.712 | 3.492 | 0.255 | 0.492 | 9.057e-01 | 38.7% | se/mean=0.255>0.20 |
| `p3b_h2_mod97__mod_add_97__transformer__dyadic_ste__k1__lr0p001__wd0__s1` | `val25` | 1500 | -37.695 | 5.322 | 0.141 | 0.022 | 1.223e+00 | 33.8% | llc_mean=-37.695<=0 |
| `p3b_h2_mod97__mod_add_97__transformer__matched_noise__k2__lr0p001__wd0__s0` | `val75` | 11250 | 0.001 | 0.001 | 1.000 | 2.000 | 1.548e-19 | 75.3% | drift=2.000>0.5, se/mean=1.000>0.20 |
| `p3b_h2_mod97__mod_add_97__transformer__matched_noise__k2__lr0p001__wd0__s1` | `val75` | 6000 | 0.022 | 0.011 | 0.484 | 1.583 | 2.848e-12 | 76.0% | drift=1.583>0.5, se/mean=0.484>0.20 |
| `p3b_h2_mod97__mod_add_97__transformer__matched_noise__k2__lr0p001__wd0__s2` | `val75` | 10250 | 0.000 | 0.000 | 0.419 | 1.010 | 8.271e-17 | 76.5% | drift=1.010>0.5, se/mean=0.419>0.20 |
| `p3b_h2_mod97__mod_add_97__transformer__matched_noise__k3__lr0p001__wd0__s0` | `val75` | 6250 | 3.994 | 0.566 | 0.142 | 0.811 | 1.476e-12 | 75.6% | drift=0.811>0.5 |
| `p3b_h2_mod97__mod_add_97__transformer__matched_noise__k3__lr0p001__wd0__s2` | `val75` | 10000 | 2.415 | 0.285 | 0.118 | 0.811 | 2.016e-11 | 75.5% | drift=0.811>0.5 |
| `p3b_s5__s5_comp__transformer__matched_noise__k4__lr0p001__wd1__s1` | `val75` | 7000 | 135.588 | 0.827 | 0.006 | 0.598 | 2.259e-04 | 76.3% | drift=0.598>0.5 |
| `p3b_s5__s5_comp__transformer__matched_noise__k4__lr0p001__wd1__s0` | `val75` | 13250 | 124.949 | 1.389 | 0.011 | 0.559 | 2.317e-04 | 75.3% | drift=0.559>0.5 |
| `p3b_s5__s5_comp__transformer__matched_noise__k5__lr0p001__wd1__s1` | `val75` | 11250 | 174.560 | 3.918 | 0.022 | 0.544 | 2.496e-05 | 81.7% | drift=0.544>0.5 |
| `p3b_mod77__mod_add_77__transformer__dyadic_ste__k5__lr0p001__wd1__s0` | `val75` | 10000 | 21.155 | 1.300 | 0.061 | 0.536 | 1.230e-07 | 82.3% | drift=0.536>0.5 |
| `p3b_h2_mod97__mod_add_97__transformer__matched_noise__k3__lr0p001__wd0__s1` | `val75` | 12500 | 2.001 | 0.373 | 0.186 | 0.525 | 1.131e-14 | 76.3% | drift=0.525>0.5 |
| `p3b_s5__s5_comp__transformer__matched_noise__k5__lr0p001__wd1__s0` | `val75` | 36250 | 173.816 | 3.040 | 0.017 | 0.509 | 1.497e-05 | 77.8% | drift=0.509>0.5 |
| `p3b_mod77__mod_add_77__transformer__matched_noise__k4__lr0p001__wd1__s1` | `val75` | 6250 | 22.471 | 0.476 | 0.021 | 0.501 | 5.876e-05 | 83.6% | drift=0.501>0.5 |
| `p3b_s5__s5_comp__transformer__matched_noise__k4__lr0p001__wd1__s2` | `val75+grok` | 4000 | 77.709 | 2.774 | 0.036 | 0.667 | 7.040e-05 | 99.2% | drift=0.667>0.5 |
| `p3b_s5__s5_comp__transformer__fp64__lr0p001__wd1__s2` | `val75+grok` | 29500 | 89.747 | 2.004 | 0.022 | 0.525 | 1.705e-07 | 95.9% | drift=0.525>0.5 |

## 3. Negative Control #1: Shuffled Labels (`mod_add_97`, 6 Runs)

- **Exact chance baseline:** `1/97 = 0.010309` (`1.031%`), `N_val = 6586`, `SE = 0.001245` (`0.124%`), **`1/97 ± 3*SE` = `[0.006575, 0.014043]`** (`[0.658%, 1.404%]`).
- **Train memorization:** `PASS` (all 6/6 runs reach `train_acc = 100.0%`).
- **Final validation accuracy within `1/97 ± 3*SE`:** `PASS` (6/6).
- **Peak (`best_val_acc` over 81 logged checkpoints) within `1/97 ± 3*SE`:** `PASS` (6/6).

| Mode | Seed | `t_mem` | Final Train Acc | Final Val Acc | z (final) | Final in ±3SE | Mean Post-Mem Val Acc | Best Val Acc (81 steps) | z (best) | Final `H_layer` |
|---|---:|---:|---:|---:|---:|:---:|---:|---:|---:|---:|
| `dyadic_ste(k=5)` | s0 | 250 | 100.0% | 1.078% | +0.38 | YES | 0.986% | 1.215% | +1.48 | 54.02 |
| `dyadic_ste(k=5)` | s1 | 250 | 100.0% | 1.078% | +0.38 | YES | 1.105% | 1.306% | +2.21 | 53.73 |
| `dyadic_ste(k=5)` | s2 | 250 | 100.0% | 1.124% | +0.74 | YES | 0.943% | 1.184% | +1.23 | 53.74 |
| `fp64` | s0 | 250 | 100.0% | 0.881% | -1.21 | YES | 0.889% | 0.972% | -0.48 | 444.82 |
| `fp64` | s1 | 250 | 100.0% | 0.911% | -0.96 | YES | 0.908% | 1.154% | +0.99 | 442.70 |
| `fp64` | s2 | 250 | 100.0% | 1.124% | +0.74 | YES | 1.193% | 1.336% | +2.45 | 445.25 |

## 4. Negative Control #2: `fp32` Softmax Collapse (`standard_ce` vs `barron_ce`, 6 Runs)

Spike / slingshot definitions applied identically to all 6 runs (logged every 250 steps, 20k steps): `train_loss_spikes` = post-mem steps with `train_loss > max(10 * prev, prev + 1e-3)`; `val_loss_spikes` = post-mem steps with `val_loss > max(2 * prev, prev + 0.5)`; `val_acc_slingshots` = steps dropping `> 5 pp` below prior `>= 90%` peak; `zero_grad_steps` = post-mem logged steps with `grad_norm == 0.0` (exact fp32 gradient underflow / Softmax Collapse).

| Loss (`fp32`) | Seed | `t_mem` | `t_grok` | Best Val | Final Val | Max `|z|` (step) | Final `|z|` | TrLoss Spikes | Val Slingshots | Max Post-Mem `||g||` | Min Post-Grok Val | Max Post-Grok VaLoss |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `barron_ce` | s0 | 250 | 6250 | 100.00% | 100.00% | 93.6 (5750) | 46.9 | 0 | 0 | 8.06e-04 | 98.89% | 3.645e-02 |
| `barron_ce` | s1 | 250 | 8000 | 100.00% | 100.00% | 73.4 (8250) | 51.2 | 0 | 0 | 1.03e-03 | 96.52% | 1.269e-01 |
| `barron_ce` | s2 | 250 | 8250 | 100.00% | 100.00% | 78.5 (8500) | 53.4 | 0 | 0 | 7.05e-04 | 99.04% | 2.826e-02 |
| `standard_ce` | s0 | 250 | 5750 | 100.00% | 100.00% | 455.1 (6250) | 110.8 | 6 | 0 | 6.13e-01 | 97.01% | 9.107e-02 |
| `standard_ce` | s1 | 250 | 7500 | 99.92% | 99.80% | 480.9 (12750) | 173.6 | 5 | 0 | 5.46e-01 | 97.08% | 9.493e-02 |
| `standard_ce` | s2 | 250 | 6750 | 100.00% | 99.98% | 633.6 (7500) | 162.9 | 5 | 1 | 2.33e-01 | 94.41% | 2.535e-01 |

### Softmax Collapse Control Summary

- **`standard_ce` (fp32):** grokked `3/3` seeds, `max|z|` across seeds = `[455.1, 480.9, 633.6]`, total `grad_norm == 0.0` logged steps = `0`, total train-loss spikes = `16`, val slingshots = `1`.
- **`barron_ce` (fp32):** grokked `3/3` seeds, `max|z|` across seeds = `[93.6, 73.4, 78.5]`, total `grad_norm == 0.0` logged steps = `0`, total train-loss spikes = `0`, val slingshots = `0`.

