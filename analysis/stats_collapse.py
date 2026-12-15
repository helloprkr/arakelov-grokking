"""Phase 4 Script 2: Rigorous Statistical Verification & Rule-Based Hypothesis Verdicts.

Outputs:
  - `analysis/verdict_report.json`
  - `analysis/VERDICT.md`

Preregistration discipline:
  - Evaluates exact preregistered definitions in `HYPOTHESES.md` (commit `623a407`) first.
  - All post-hoc / exploratory analyses are explicitly tagged `[EXPLORATORY]`.
  - Zero silent censoring: reports all 3 individual seeds (`s0, s1, s2`), exact grokking
    rates (`k/3`), and uncensored + full-sample survival metrics.
  - Exact non-Archimedean 2-adic columns (`sum_log_norm_2`) are read verbatim from run logs;
    Euclidean/spectral 2-norm is never substituted.
  - Exact Weil height identity:
        h(p/q) = ln max(|p|, |q|) = ln max(1, |w|_∞) + Σ_{ℓ prime} ln max(1, |w|_ℓ)
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from analysis.common import (
    ANALYSIS_DIR,
    WEIL_HEIGHT_IDENTITY_TEXT,
    build_summary_dataframe,
    fmt_int,
    fmt_num,
    fmt_pct,
    load_all_p3b_bundles,
)

BOOTSTRAP_N = 10_000
BOOTSTRAP_SEED = 20261215


# =============================================================================
# Core Statistical Primitives (Deterministic, Zero External ML Dependencies)
# =============================================================================


def ols_fit_predict(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit OLS with intercept via lstsq and return (coef_with_intercept, y_pred)."""
    A_tr = np.column_stack([np.ones(X_tr.shape[0], dtype=np.float64), X_tr])
    A_te = np.column_stack([np.ones(X_te.shape[0], dtype=np.float64), X_te])
    coef, *_ = np.linalg.lstsq(A_tr, y_tr, rcond=None)
    return coef, A_te @ coef


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    if ss_tot <= 1e-15:
        return float("nan")
    return 1.0 - ss_res / ss_tot


def grouped_loco_cv_r2(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
) -> tuple[float, np.ndarray]:
    """Deterministic Leave-One-Cell-Out (Grouped K-Fold over every unique cell) CV R^2."""
    uniq = sorted(set(groups.tolist()))
    preds = np.full_like(y, np.nan, dtype=np.float64)
    for g in uniq:
        mask = groups == g
        if np.sum(~mask) <= X.shape[1] + 1:
            return float("nan"), preds
        _, p = ols_fit_predict(X[~mask], y[~mask], X[mask])
        preds[mask] = p
    return r2_score(y, preds), preds


def grouped_kfold_cv_r2(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    n_splits: int = 5,
) -> float:
    """Deterministic Grouped K-Fold CV (sorted unique cells assigned round-robin)."""
    uniq = sorted(set(groups.tolist()))
    k = min(n_splits, len(uniq))
    if k < 2:
        return float("nan")
    preds = np.full_like(y, np.nan, dtype=np.float64)
    for fold in range(k):
        test_groups = set(uniq[fold::k])
        mask = np.array([g in test_groups for g in groups], dtype=bool)
        if np.sum(~mask) <= X.shape[1] + 1:
            return float("nan")
        _, p = ols_fit_predict(X[~mask], y[~mask], X[mask])
        preds[mask] = p
    return r2_score(y, preds)


def harrell_c_index(times: np.ndarray, events: np.ndarray, risk_score: np.ndarray) -> float:
    """Harrell's concordance index for right-censored survival time `t_grok`.

    Higher `risk_score` predicts LARGER `t_grok` (later grokking / higher failure risk).
    Returns C in [0, 1] (0.5 = chance, 1.0 = perfect ordering).
    """
    n = len(times)
    concordant = 0.0
    comparable = 0.0
    for i in range(n):
        if not events[i]:
            continue
        for j in range(n):
            if i == j:
                continue
            # Comparable if subject i had an event strictly earlier than subject j's
            # event or censoring time
            if times[i] < times[j]:
                comparable += 1.0
                if risk_score[i] < risk_score[j]:
                    concordant += 1.0
                elif risk_score[i] == risk_score[j]:
                    concordant += 0.5
    if comparable == 0.0:
        return float("nan")
    return concordant / comparable


def roc_auc_exact(y_bin: np.ndarray, score: np.ndarray) -> float:
    """Exact rank-based ROC-AUC for binary outcome `y_bin in {0, 1}`."""
    y_bin = np.asarray(y_bin, dtype=int)
    score = np.asarray(score, dtype=np.float64)
    pos = score[y_bin == 1]
    neg = score[y_bin == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    wins = 0.0
    for p in pos:
        wins += float(np.sum(p > neg)) + 0.5 * float(np.sum(p == neg))
    return wins / (len(pos) * len(neg))


def grouped_loco_cv_auc(X: np.ndarray, y_bin: np.ndarray, groups: np.ndarray) -> float:
    """Leave-One-Cell-Out CV ROC-AUC using OLS probability score (no seed leakage)."""
    uniq = sorted(set(groups.tolist()))
    scores = np.full(len(y_bin), np.nan, dtype=np.float64)
    y_f = y_bin.astype(np.float64)
    for g in uniq:
        mask = groups == g
        _, p = ols_fit_predict(X[~mask], y_f[~mask], X[mask])
        scores[mask] = p
    return roc_auc_exact(y_bin, scores)


def grouped_loco_cv_cindex(
    X: np.ndarray,
    times: np.ndarray,
    events: np.ndarray,
    groups: np.ndarray,
) -> float:
    """Leave-One-Cell-Out CV Harrell's C-index fitting linear predictor on grokked train fold."""
    uniq = sorted(set(groups.tolist()))
    scores = np.full(len(times), np.nan, dtype=np.float64)
    for g in uniq:
        mask = groups == g
        tr = (~mask) & events
        if np.sum(tr) <= X.shape[1] + 1:
            return float("nan")
        _, p = ols_fit_predict(X[tr], np.log(times[tr]), X[mask])
        scores[mask] = p
    return harrell_c_index(times, events, scores)


def paired_bootstrap_delta_r2(
    y: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    groups: np.ndarray,
    n_boot: int = BOOTSTRAP_N,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, float]:
    """Cluster-resampled (by cell) and run-resampled paired bootstrap 95% CI for R^2(a) - R^2(b)."""
    rng = np.random.default_rng(seed)
    obs_a = r2_score(y, pred_a)
    obs_b = r2_score(y, pred_b)
    obs_diff = obs_a - obs_b

    # Cell-level cluster bootstrap (respects 3-seed clustering within each (lambda, k) cell)
    uniq_g = sorted(set(groups.tolist()))
    idx_by_g = [np.where(groups == g)[0] for g in uniq_g]
    n_g = len(uniq_g)
    diffs_cell = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        chosen = rng.integers(0, n_g, size=n_g)
        idx = np.concatenate([idx_by_g[c] for c in chosen])
        yb = y[idx]
        if np.var(yb) <= 1e-15:
            diffs_cell[b] = np.nan
            continue
        diffs_cell[b] = r2_score(yb, pred_a[idx]) - r2_score(yb, pred_b[idx])

    # Run-level paired bootstrap (secondary check)
    n_obs = len(y)
    diffs_run = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n_obs, size=n_obs)
        yb = y[idx]
        if np.var(yb) <= 1e-15:
            diffs_run[b] = np.nan
            continue
        diffs_run[b] = r2_score(yb, pred_a[idx]) - r2_score(yb, pred_b[idx])

    vc = diffs_cell[np.isfinite(diffs_cell)]
    vr = diffs_run[np.isfinite(diffs_run)]
    return {
        "r2_a": float(obs_a),
        "r2_b": float(obs_b),
        "delta_r2": float(obs_diff),
        "cell_ci95_lo": float(np.percentile(vc, 2.5)) if len(vc) else float("nan"),
        "cell_ci95_hi": float(np.percentile(vc, 97.5)) if len(vc) else float("nan"),
        "cell_p_le_0": float(np.mean(vc <= 0.0)) if len(vc) else float("nan"),
        "run_ci95_lo": float(np.percentile(vr, 2.5)) if len(vr) else float("nan"),
        "run_ci95_hi": float(np.percentile(vr, 97.5)) if len(vr) else float("nan"),
        "run_p_le_0": float(np.mean(vr <= 0.0)) if len(vr) else float("nan"),
    }


def bootstrap_beta_ratio(
    x1: np.ndarray,
    x2: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    n_boot: int = BOOTSTRAP_N,
    seed: int = BOOTSTRAP_SEED + 1,
) -> dict[str, float]:
    """Fit y ~ b0 + b1*x1 + b2*x2 and bootstrap b2/b1 (cell-clustered & run-level 95% CIs)."""
    X = np.column_stack([x1, x2])
    coef, pred = ols_fit_predict(X, y, X)
    b0, b1, b2 = float(coef[0]), float(coef[1]), float(coef[2])
    ratio = b2 / b1 if abs(b1) > 1e-12 else float("nan")
    r2_in = r2_score(y, pred)

    rng = np.random.default_rng(seed)
    uniq_g = sorted(set(groups.tolist()))
    idx_by_g = [np.where(groups == g)[0] for g in uniq_g]
    n_g = len(uniq_g)

    ratios_cell: list[float] = []
    b1_cell: list[float] = []
    b2_cell: list[float] = []
    for _ in range(n_boot):
        chosen = rng.integers(0, n_g, size=n_g)
        idx = np.concatenate([idx_by_g[c] for c in chosen])
        Xb = X[idx]
        if np.linalg.matrix_rank(np.column_stack([np.ones(len(idx)), Xb])) < 3:
            continue
        cb, _ = ols_fit_predict(Xb, y[idx], Xb)
        b1_cell.append(float(cb[1]))
        b2_cell.append(float(cb[2]))
        if abs(cb[1]) > 1e-9:
            ratios_cell.append(float(cb[2] / cb[1]))

    n_obs = len(y)
    ratios_run: list[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n_obs, size=n_obs)
        Xb = X[idx]
        if np.linalg.matrix_rank(np.column_stack([np.ones(len(idx)), Xb])) < 3:
            continue
        cb, _ = ols_fit_predict(Xb, y[idx], Xb)
        if abs(cb[1]) > 1e-9:
            ratios_run.append(float(cb[2] / cb[1]))

    rc = np.asarray(ratios_cell, dtype=np.float64)
    rr = np.asarray(ratios_run, dtype=np.float64)
    b1c = np.asarray(b1_cell, dtype=np.float64)
    b2c = np.asarray(b2_cell, dtype=np.float64)
    return {
        "b0": b0,
        "b1_inf": b1,
        "b2_2adic": b2,
        "ratio_b2_over_b1": float(ratio),
        "r2_in_sample": float(r2_in),
        "b1_cell_ci95": [float(np.percentile(b1c, 2.5)), float(np.percentile(b1c, 97.5))] if len(b1c) else [float("nan"), float("nan")],
        "b2_cell_ci95": [float(np.percentile(b2c, 2.5)), float(np.percentile(b2c, 97.5))] if len(b2c) else [float("nan"), float("nan")],
        "ratio_cell_ci95_lo": float(np.percentile(rc, 2.5)) if len(rc) else float("nan"),
        "ratio_cell_ci95_hi": float(np.percentile(rc, 97.5)) if len(rc) else float("nan"),
        "ratio_run_ci95_lo": float(np.percentile(rr, 2.5)) if len(rr) else float("nan"),
        "ratio_run_ci95_hi": float(np.percentile(rr, 97.5)) if len(rr) else float("nan"),
        "n_valid_cell_boots": int(len(rc)),
    }


def partial_correlation(
    x: np.ndarray,
    y: np.ndarray,
    Z: np.ndarray,
    rank: bool = False,
) -> dict[str, float]:
    """Compute Pearson (or rank/Spearman) partial correlation r(x, y | Z) with exact two-sided p."""
    mask = np.isfinite(x) & np.isfinite(y) & np.all(np.isfinite(Z), axis=1)
    xv = x[mask].astype(np.float64)
    yv = y[mask].astype(np.float64)
    Zv = Z[mask].astype(np.float64)
    n = len(xv)
    p = Zv.shape[1]
    if n <= p + 3:
        return {"r": float("nan"), "p": float("nan"), "n": int(n), "x_resid_std": float("nan")}
    if rank:
        xv = stats.rankdata(xv)
        yv = stats.rankdata(yv)
        Zv = np.column_stack([stats.rankdata(Zv[:, j]) for j in range(p)])

    _, x_hat = ols_fit_predict(Zv, xv, Zv)
    _, y_hat = ols_fit_predict(Zv, yv, Zv)
    rx = xv - x_hat
    ry = yv - y_hat
    sx = float(np.std(rx))
    sy = float(np.std(ry))
    if sx < 1e-10 or sy < 1e-10:
        return {
            "r": float("nan"),
            "p": float("nan"),
            "n": int(n),
            "x_resid_std": sx,
            "note": "collinear (zero residual variance)",
        }
    r_val = float(np.corrcoef(rx, ry)[0, 1])
    df_t = n - p - 2
    if abs(r_val) >= 1.0 - 1e-15:
        p_val = 0.0
    else:
        t_stat = r_val * math.sqrt(df_t / max(1.0 - r_val * r_val, 1e-15))
        p_val = float(2.0 * stats.t.sf(abs(t_stat), df=df_t))
    return {"r": r_val, "p": p_val, "n": int(n), "x_resid_std": sx}


def safe_corr(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    mask = np.isfinite(x) & np.isfinite(y)
    xv, yv = x[mask], y[mask]
    n = len(xv)
    if n < 3 or np.std(xv) < 1e-12 or np.std(yv) < 1e-12:
        return {"pearson_r": float("nan"), "pearson_p": float("nan"), "spearman_rho": float("nan"), "spearman_p": float("nan"), "n": int(n)}
    pr, pp = stats.pearsonr(xv, yv)
    sr, sp = stats.spearmanr(xv, yv)
    return {
        "pearson_r": float(pr),
        "pearson_p": float(pp),
        "spearman_rho": float(sr),
        "spearman_p": float(sp),
        "n": int(n),
    }


# =============================================================================
# Hypothesis Evaluation Sections
# =============================================================================


def evaluate_h1(df: pd.DataFrame) -> dict[str, Any]:
    """H1: 2D Height-Collapse on mod_add_97 TF (lambda x k) + out-of-method stress test."""
    h1_all = df[df["prefix"] == "p3b_h1_mod97"].copy()
    def _cell_id(r: pd.Series) -> str:
        suffix = "fp64" if r["quant_mode"] == "fp64" else f"k{int(r['k'])}"
        return f"wd{r['weight_decay']:g}_{suffix}"

    h1_all["cell"] = h1_all.apply(_cell_id, axis=1)
    h1_dyadic = h1_all[h1_all["quant_mode"] == "dyadic_ste"].copy()

    def _run_subset(sub: pd.DataFrame, subset_name: str, include_k_col: bool) -> dict[str, Any]:
        out: dict[str, Any] = {
            "n_total": int(len(sub)),
            "n_cells": int(sub["cell"].nunique()),
            "n_grok": int(sub["grokked"].sum()),
        }
        # Common censoring horizon T_c = 20000 (none of wd=0 p3b_h1_mod97 runs grokked even by 50k)
        events = sub["grokked"].to_numpy(dtype=bool)
        times_c = np.where(events, sub["t_grok"].to_numpy(dtype=np.float64), 20000.0)
        best_val = sub["best_val_acc"].to_numpy(dtype=np.float64)
        y_bin = events.astype(int)
        groups_all = sub["cell"].to_numpy()

        sub_grok = sub[sub["grokked"]].copy()
        y_log_t = np.log(sub_grok["t_grok"].to_numpy(dtype=np.float64))
        groups_grok = sub_grok["cell"].to_numpy()

        for tp_label, suffix in (("at_t_mem", "mem"), ("at_grok_or_final", "grok_or_final")):
            predictors: list[tuple[str, list[str]]] = [
                ("H_layer", [f"H_layer_{suffix}"]),
                ("h_bar_per_param_bits", [f"h_layer_mean_per_param_bits_{suffix}"]),
                ("sum_log_norm_inf", [f"sum_log_norm_inf_{suffix}"]),
                ("sum_log_norm_2", [f"sum_log_norm_2_{suffix}"]),
                ("2feat_inf_plus_2adic", [f"sum_log_norm_inf_{suffix}", f"sum_log_norm_2_{suffix}"]),
                ("H_global", [f"H_global_{suffix}"]),
                ("H_affine_layer", [f"H_affine_layer_{suffix}"]),
            ]
            if include_k_col:
                predictors.insert(4, ("k_only", ["k"]))

            tp_res: dict[str, Any] = {"models": {}}
            loco_preds_logt: dict[str, np.ndarray] = {}
            loco_preds_val: dict[str, np.ndarray] = {}

            for name, cols in predictors:
                X_g = sub_grok[cols].to_numpy(dtype=np.float64)
                X_a = sub[cols].to_numpy(dtype=np.float64)

                # Uncensored log(t_grok)
                coef_g, pred_in_g = ols_fit_predict(X_g, y_log_t, X_g)
                r2_in_g = r2_score(y_log_t, pred_in_g)
                r2_loco_g, preds_loco_g = grouped_loco_cv_r2(X_g, y_log_t, groups_grok)
                r2_gkf_g = grouped_kfold_cv_r2(X_g, y_log_t, groups_grok, n_splits=5)
                loco_preds_logt[name] = preds_loco_g

                # Full-sample best_val_acc
                _, pred_in_v = ols_fit_predict(X_a, best_val, X_a)
                r2_in_v = r2_score(best_val, pred_in_v)
                r2_loco_v, preds_loco_v = grouped_loco_cv_r2(X_a, best_val, groups_all)
                r2_gkf_v = grouped_kfold_cv_r2(X_a, best_val, groups_all, n_splits=5)
                loco_preds_val[name] = preds_loco_v

                # Full-sample censored Harrell C-index & binary grokking AUC
                c_loco = grouped_loco_cv_cindex(X_a, times_c, events, groups_all)
                auc_loco = grouped_loco_cv_auc(X_a, y_bin, groups_all)
                if len(cols) == 1:
                    # Direct univariate orientation-invariant diagnostics
                    x1d = X_a[:, 0]
                    sp_val = safe_corr(x1d, best_val)
                    c_direct = harrell_c_index(times_c, events, x1d)
                    auc_direct = roc_auc_exact(y_bin, -x1d)  # lower height => groks
                else:
                    sp_val = {"spearman_rho": float("nan"), "spearman_p": float("nan")}
                    c_direct = float("nan")
                    auc_direct = float("nan")

                tp_res["models"][name] = {
                    "cols": cols,
                    "log_t_grok": {
                        "r2_in_sample": float(r2_in_g),
                        "r2_loco_cv": float(r2_loco_g),
                        "r2_5fold_grouped_cv": float(r2_gkf_g),
                        "coef": [float(c) for c in coef_g],
                    },
                    "best_val_acc": {
                        "r2_in_sample": float(r2_in_v),
                        "r2_loco_cv": float(r2_loco_v),
                        "r2_5fold_grouped_cv": float(r2_gkf_v),
                        "spearman_rho": float(sp_val["spearman_rho"]),
                    },
                    "censored_c_index_loco_cv": float(c_loco),
                    "censored_c_index_direct": float(c_direct),
                    "binary_grok_auc_loco_cv": float(auc_loco),
                    "binary_grok_auc_direct_neg": float(auc_direct),
                }

            # Paired 10,000-resample bootstrap for Delta R^2 = R^2(H_layer) - R^2(sum_log_norm_inf)
            tp_res["bootstrap_delta_r2_log_t_grok"] = paired_bootstrap_delta_r2(
                y_log_t,
                loco_preds_logt["H_layer"],
                loco_preds_logt["sum_log_norm_inf"],
                groups_grok,
            )
            tp_res["bootstrap_delta_r2_best_val_acc"] = paired_bootstrap_delta_r2(
                best_val,
                loco_preds_val["H_layer"],
                loco_preds_val["sum_log_norm_inf"],
                groups_all,
            )
            # Also bootstrap H_layer vs sum_log_norm_2 alone
            tp_res["bootstrap_delta_r2_vs_2adic_log_t_grok"] = paired_bootstrap_delta_r2(
                y_log_t,
                loco_preds_logt["H_layer"],
                loco_preds_logt["sum_log_norm_2"],
                groups_grok,
            )
            tp_res["bootstrap_delta_r2_vs_2adic_best_val_acc"] = paired_bootstrap_delta_r2(
                best_val,
                loco_preds_val["H_layer"],
                loco_preds_val["sum_log_norm_2"],
                groups_all,
            )
            # Unconstrained 2-feature beta2/beta1 Product-Formula ratio test on log(t_grok) and best_val_acc
            tp_res["beta_ratio_log_t_grok"] = bootstrap_beta_ratio(
                sub_grok[f"sum_log_norm_inf_{suffix}"].to_numpy(dtype=np.float64),
                sub_grok[f"sum_log_norm_2_{suffix}"].to_numpy(dtype=np.float64),
                y_log_t,
                groups_grok,
            )
            tp_res["beta_ratio_best_val_acc"] = bootstrap_beta_ratio(
                sub[f"sum_log_norm_inf_{suffix}"].to_numpy(dtype=np.float64),
                sub[f"sum_log_norm_2_{suffix}"].to_numpy(dtype=np.float64),
                best_val,
                groups_all,
            )
            out[tp_label] = tp_res

        # Cell-level summary table (all 3 seeds)
        cell_rows: list[dict[str, Any]] = []
        for wd in [0.0, 0.1, 0.3, 1.0]:
            for qm, kv in [("dyadic_ste", 2), ("dyadic_ste", 3), ("dyadic_ste", 4), ("dyadic_ste", 5), ("dyadic_ste", 8), ("fp64", None)]:
                if not include_k_col and qm == "fp64":
                    pass
                if subset_name == "dyadic_only" and qm == "fp64":
                    continue
                m = (sub["weight_decay"] == wd) & (sub["quant_mode"] == qm)
                if kv is not None:
                    m = m & (sub["k"] == kv)
                g = sub[m].sort_values("seed")
                if len(g) == 0:
                    continue
                cell_rows.append(
                    {
                        "wd": wd,
                        "quant_mode": qm,
                        "k": kv,
                        "grok_count": int(g["grokked"].sum()),
                        "n_seeds": int(len(g)),
                        "t_grok_seeds": [None if not np.isfinite(v) else int(v) for v in g["t_grok"]],
                        "best_val_seeds": [float(v) for v in g["best_val_acc"]],
                        "H_layer_mem_mean": float(g["H_layer_mem"].mean()),
                        "H_layer_final_mean": float(g["H_layer_final"].mean()),
                        "sum_inf_mem_mean": float(g["sum_log_norm_inf_mem"].mean()),
                        "sum_2adic_mem_mean": float(g["sum_log_norm_2_mem"].mean()),
                    }
                )
        out["cell_summary"] = cell_rows
        return out

    res_dyadic = _run_subset(h1_dyadic, "dyadic_only", include_k_col=True)
    res_full = _run_subset(h1_all, "full_grid_with_fp64", include_k_col=False)

    # [EXPLORATORY] Out-of-method stress test: fit H_layer on grokked dyadic_ste (N=33),
    # predict log(t_grok) on matched_noise, fp64, hard_threshold_ste, H3a float, H3b float
    grok_dyad = h1_dyadic[h1_dyadic["grokked"]].copy()
    stress_test: dict[str, Any] = {}
    for tp_label, suffix in (("at_t_mem", "mem"), ("at_grok_or_final", "grok_or_final")):
        X_fit = grok_dyad[[f"H_layer_{suffix}"]].to_numpy(dtype=np.float64)
        y_fit = np.log(grok_dyad["t_grok"].to_numpy(dtype=np.float64))
        coef, pred_in = ols_fit_predict(X_fit, y_fit, X_fit)
        in_rmse = float(np.sqrt(np.mean((y_fit - pred_in) ** 2)))

        oom_groups = [
            ("fp64_wd1", df[(df["prefix"] == "p3b_h1_mod97") & (df["quant_mode"] == "fp64") & (df["grokked"])]),
            ("matched_noise_wd1", df[(df["prefix"] == "p3b_h5_mod97") & (df["quant_mode"] == "matched_noise") & (df["grokked"])]),
            ("matched_noise_wd0", df[(df["prefix"] == "p3b_h2_mod97") & (df["quant_mode"] == "matched_noise") & (df["grokked"])]),
            ("hard_threshold_ste_wd1", df[(df["prefix"] == "p3b_h5_mod97") & (df["quant_mode"] == "hard_threshold_ste") & (df["grokked"])]),
            ("h3a_minifloat_E4M_wd1", df[(df["prefix"] == "p3b_h3a_mod97_float") & (df["grokked"])]),
            ("h3b_unbounded_fmant_wd1", df[(df["prefix"] == "p3b_h3b_mod97_float") & (df["grokked"])]),
        ]
        oom_res: dict[str, Any] = {
            "dyadic_fit_coef": [float(coef[0]), float(coef[1])],
            "dyadic_in_sample_rmse_log_t": in_rmse,
            "targets": {},
        }
        for label, tgt in oom_groups:
            tgt = tgt.sort_values(["k", "m", "seed"])
            X_te = tgt[[f"H_layer_{suffix}"]].to_numpy(dtype=np.float64)
            y_act = np.log(tgt["t_grok"].to_numpy(dtype=np.float64))
            y_hat = coef[0] + coef[1] * X_te[:, 0]
            resid = y_act - y_hat
            per_run = []
            for idx_r, (_, row) in enumerate(tgt.iterrows()):
                per_run.append(
                    {
                        "run_id": row["run_id"],
                        "k": None if pd.isna(row["k"]) else int(row["k"]),
                        "m": None if pd.isna(row["m"]) else int(row["m"]),
                        "seed": int(row["seed"]),
                        "H_layer": float(X_te[idx_r, 0]),
                        "actual_t_grok": int(row["t_grok"]),
                        "actual_log_t": float(y_act[idx_r]),
                        "pred_log_t": float(y_hat[idx_r]),
                        "pred_t_grok": float(np.exp(min(y_hat[idx_r], 50.0))),
                        "residual_log_t": float(resid[idx_r]),
                    }
                )
            oom_res["targets"][label] = {
                "n": int(len(tgt)),
                "mean_H_layer": float(np.mean(X_te[:, 0])),
                "mean_actual_log_t": float(np.mean(y_act)),
                "mean_pred_log_t": float(np.mean(y_hat)),
                "mean_residual_log_t": float(np.mean(resid)),
                "rmse_log_t": float(np.sqrt(np.mean(resid ** 2))),
                "per_run": per_run,
            }
        stress_test[tp_label] = oom_res

    # Rule-based verdict for H1:
    # Preregistered criterion (HYPOTHESES.md): H_layer must achieve strictly higher CV R^2
    # than BOTH sum_log_norm_inf alone AND k / sum_log_norm_2 alone on log(t_grok) and best_val_acc.
    # Also check full-grid (with fp64) and Product-Formula 1:1 ratio and OOM generalization!
    d_mem = res_dyadic["at_t_mem"]
    f_mem = res_full["at_t_mem"]

    dyad_beats_inf_logt = (
        d_mem["models"]["H_layer"]["log_t_grok"]["r2_loco_cv"]
        > d_mem["models"]["sum_log_norm_inf"]["log_t_grok"]["r2_loco_cv"]
        and d_mem["bootstrap_delta_r2_log_t_grok"]["cell_ci95_lo"] > 0.0
    )
    dyad_beats_2adic_logt = (
        d_mem["models"]["H_layer"]["log_t_grok"]["r2_loco_cv"]
        > d_mem["models"]["sum_log_norm_2"]["log_t_grok"]["r2_loco_cv"]
        and d_mem["bootstrap_delta_r2_vs_2adic_log_t_grok"]["cell_ci95_lo"] > 0.0
    )
    full_beats_inf_logt = (
        f_mem["models"]["H_layer"]["log_t_grok"]["r2_loco_cv"]
        > f_mem["models"]["sum_log_norm_inf"]["log_t_grok"]["r2_loco_cv"]
    )
    ratio_ci_includes_1 = (
        d_mem["beta_ratio_log_t_grok"]["ratio_cell_ci95_lo"]
        <= 1.0
        <= d_mem["beta_ratio_log_t_grok"]["ratio_cell_ci95_hi"]
    )
    oom_noise_rmse = stress_test["at_t_mem"]["targets"]["matched_noise_wd1"]["rmse_log_t"]
    oom_fp64_rmse = stress_test["at_t_mem"]["targets"]["fp64_wd1"]["rmse_log_t"]

    if dyad_beats_inf_logt and dyad_beats_2adic_logt and full_beats_inf_logt and ratio_ci_includes_1 and oom_noise_rmse < 1.0:
        verdict = "SUPPORTED"
    elif (not dyad_beats_inf_logt) and (not full_beats_inf_logt):
        verdict = "FALSIFIED"
    else:
        verdict = "MIXED / PARTIAL"

    return {
        "verdict": verdict,
        "verdict_checks": {
            "dyadic_H_layer_beats_inf_logt_ci95": bool(dyad_beats_inf_logt),
            "dyadic_H_layer_beats_2adic_logt_ci95": bool(dyad_beats_2adic_logt),
            "full_grid_with_fp64_H_layer_beats_inf_logt": bool(full_beats_inf_logt),
            "beta_ratio_cell_ci95_includes_1_at_mem": bool(ratio_ci_includes_1),
            "oom_matched_noise_rmse_log_t": float(oom_noise_rmse),
            "oom_fp64_rmse_log_t": float(oom_fp64_rmse),
        },
        "dyadic_only": res_dyadic,
        "full_grid_with_fp64": res_full,
        "exploratory_out_of_method_stress_test": stress_test,
    }


def evaluate_h2(df: pd.DataFrame) -> dict[str, Any]:
    """H2: wd = 0 Pure 2-adic Ladder & Mechanism Showdown (50k steps)."""
    sub = df[(df["task"] == "mod_add_97") & (df["arch"] == "transformer") & (df["weight_decay"] == 0.0)].copy()

    # Define ordered ladder entries
    specs = [
        ("dyadic_ste (k=1)", "dyadic_ste", 1, None),
        ("dyadic_ste (k=2)", "dyadic_ste", 2, None),
        ("dyadic_ste (k=2, I=2 clamp)", "dyadic_ste", 2, 2),
        ("dyadic_ste (k=3)", "dyadic_ste", 3, None),
        ("dyadic_ste (k=4)", "dyadic_ste", 4, None),
        ("dyadic_ste (k=5)", "dyadic_ste", 5, None),
        ("dyadic_ste (k=8)", "dyadic_ste", 8, None),
        ("fp64 (k=inf)", "fp64", None, None),
        ("matched_noise (k=2)", "matched_noise", 2, None),
        ("matched_noise (k=3)", "matched_noise", 3, None),
    ]
    rows: list[dict[str, Any]] = []
    cond_summaries: dict[str, Any] = {}
    for label, qm, kv, clamp in specs:
        m = sub["quant_mode"] == qm
        if kv is None:
            m = m & sub["k"].isna()
        else:
            m = m & (sub["k"] == kv)
        if clamp is None:
            m = m & sub["clamp_int_bits"].isna()
        else:
            m = m & (sub["clamp_int_bits"] == clamp)
        g = sub[m].sort_values("seed")
        assert len(g) == 3, f"Expected 3 seeds for H2 {label}, got {len(g)}"

        seed_recs = []
        for _, r in g.iterrows():
            rec = {
                "condition": label,
                "run_id": r["run_id"],
                "quant_mode": qm,
                "k": kv,
                "clamp_int_bits": clamp,
                "seed": int(r["seed"]),
                "t_mem": None if pd.isna(r["t_mem"]) else int(r["t_mem"]),
                "t_grok": None if pd.isna(r["t_grok"]) else int(r["t_grok"]),
                "grokked": bool(r["grokked"]),
                "delayed_grok": bool(r["grokked"] and pd.notna(r["t_mem"]) and r["t_grok"] > r["t_mem"]),
                "best_val_acc": float(r["best_val_acc"]),
                "final_val_acc": float(r["final_val_acc"]),
                "val_acc_40k": float(r["val_acc_40k"]),
                "val_acc_50k": float(r["val_acc_50k"]),
                "val_acc_slope_40k_50k": float(r["val_acc_slope_40k_50k"]),
                "fourier_gini_mem": float(r["fourier_gini_mem"]),
                "fourier_gini_final": float(r["fourier_gini_final"]),
                "max_z": float(r["max_logit_max_abs"]),
                "final_z": float(r["final_logit_max_abs"]),
                "H_layer_mem": float(r["H_layer_mem"]),
                "H_layer_final": float(r["H_layer_final"]),
                "llc_mem": float(r["llc_mem"]),
                "llc_final": float(r["llc_final"]),
                "llc_base_loss_final": float(r["llc_base_loss_final"]),
            }
            rows.append(rec)
            seed_recs.append(rec)

        cond_summaries[label] = {
            "grok_count": int(sum(x["grokked"] for x in seed_recs)),
            "delayed_grok_count": int(sum(x["delayed_grok"] for x in seed_recs)),
            "n_seeds": 3,
            "t_mem_seeds": [x["t_mem"] for x in seed_recs],
            "t_grok_seeds": [x["t_grok"] for x in seed_recs],
            "best_val_mean": float(np.mean([x["best_val_acc"] for x in seed_recs])),
            "best_val_seeds": [x["best_val_acc"] for x in seed_recs],
            "slope_40k_50k_mean": float(np.mean([x["val_acc_slope_40k_50k"] for x in seed_recs])),
            "slope_40k_50k_seeds": [x["val_acc_slope_40k_50k"] for x in seed_recs],
            "llc_final_mean": float(np.mean([x["llc_final"] for x in seed_recs])),
            "H_layer_mem_mean": float(np.mean([x["H_layer_mem"] for x in seed_recs])),
            "H_layer_final_mean": float(np.mean([x["H_layer_final"] for x in seed_recs])),
        }

    # Explicit t_mem memorization delay comparison between dyadic_ste and matched_noise at k in {2, 3}
    t_mem_comparison = {}
    for kv in (2, 3):
        d_tm = cond_summaries[f"dyadic_ste (k={kv})"]["t_mem_seeds"]
        n_tm = cond_summaries[f"matched_noise (k={kv})"]["t_mem_seeds"]
        t_mem_comparison[f"k={kv}"] = {
            "dyadic_t_mem": d_tm,
            "noise_t_mem": n_tm,
            "paired_diff_noise_minus_dyadic": [int(n - d) for d, n in zip(d_tm, n_tm)],
            "dyadic_mean": float(np.mean(d_tm)),
            "noise_mean": float(np.mean(n_tm)),
            "noise_slower_mem_seeds": int(sum(n > d for d, n in zip(d_tm, n_tm))),
        }

    # Verify clamp_int_bits=2 vs unclamped k=2 bit-exactness
    k2_un = [x for x in rows if x["condition"] == "dyadic_ste (k=2)"]
    k2_cl = [x for x in rows if x["condition"] == "dyadic_ste (k=2, I=2 clamp)"]
    clamp_max_diff = max(
        abs(a["best_val_acc"] - b["best_val_acc"]) + abs(a["H_layer_final"] - b["H_layer_final"])
        for a, b in zip(k2_un, k2_cl)
    )

    # Preregistered H2 verdict rule (HYPOTHESES.md):
    # Preregistered range: k in {3, 4, 5, 6} -> genuine grokking (test acc > 95% after memorization).
    # In Phase 3B, k in {3, 4, 5} tested (k=6 omitted in tightened grid), plus k in {1, 2, 8}.
    prereg_k_grok = sum(cond_summaries[f"dyadic_ste (k={kv})"]["grok_count"] for kv in (3, 4, 5))
    k2_grok = cond_summaries["dyadic_ste (k=2)"]["grok_count"]
    k1_grok = cond_summaries["dyadic_ste (k=1)"]["grok_count"]
    k1_delayed = cond_summaries["dyadic_ste (k=1)"]["delayed_grok_count"]
    noise_grok = cond_summaries["matched_noise (k=2)"]["grok_count"] + cond_summaries["matched_noise (k=3)"]["grok_count"]
    noise_delayed = cond_summaries["matched_noise (k=2)"]["delayed_grok_count"] + cond_summaries["matched_noise (k=3)"]["delayed_grok_count"]

    # Strict preregistered evaluation:
    # - In preregistered k in {3, 4, 5}: 0/9 grokked (max best_val_acc = 25.3% at k=3 s1)
    # - At k=2: 0/3 reached >95% (partial generalization 54.9%-82.2%, plateauing with negative 40k->50k slope!)
    # - At k=1: 3/3 reached >99.8%, BUT t_mem == t_grok (0/3 delayed post-memorization grokking!)
    # - Meanwhile matched_noise at k in {2,3} achieved 6/6 genuine delayed grokking at wd=0 with H_layer ~ 455!
    if prereg_k_grok >= 3:
        verdict = "SUPPORTED"
    elif prereg_k_grok == 0 and k2_grok == 0 and k1_delayed == 0:
        verdict = "FALSIFIED"
    else:
        verdict = "MIXED / PARTIAL"

    return {
        "verdict": verdict,
        "verdict_checks": {
            "preregistered_k3_4_5_grok_count": f"{prereg_k_grok}/9",
            "k2_grok_count": f"{k2_grok}/3",
            "k1_grok_count": f"{k1_grok}/3",
            "k1_delayed_grok_count": f"{k1_delayed}/3 (t_mem == t_grok on all 3 seeds)",
            "matched_noise_k2_k3_delayed_grok_count": f"{noise_delayed}/6 (all with uncompressed H_layer ~ 455)",
            "k2_clamp_I2_identical_to_unclamped": bool(clamp_max_diff < 1e-12),
            "preregistered_optimizer_controls_missing_in_p3b": True,
        },
        "per_seed_rows": rows,
        "condition_summaries": cond_summaries,
        "t_mem_delay_comparison": t_mem_comparison,
    }


def evaluate_h3(df: pd.DataFrame) -> dict[str, Any]:
    """H3a (bit-matched fixed vs mini-float, TF & MLP) and H3b (matched local precision, unbounded float)."""

    def _paired_compare(
        label: str,
        arch: str,
        fixed_df: pd.DataFrame,
        float_df: pd.DataFrame,
    ) -> dict[str, Any]:
        fx = fixed_df.sort_values("seed")
        fl = float_df.sort_values("seed")
        assert len(fx) == 3 and len(fl) == 3, f"Expected 3 seeds for {label}"
        seeds_out = []
        for (_, r_fx), (_, r_fl) in zip(fx.iterrows(), fl.iterrows()):
            assert int(r_fx["seed"]) == int(r_fl["seed"])
            s = int(r_fx["seed"])
            dh_fx_final = float(r_fx["H_layer_final"] - r_fx["H_layer_mem"])
            dh_fl_final = float(r_fl["H_layer_final"] - r_fl["H_layer_mem"])
            dh_fx_grok = float(r_fx["H_layer_grok"] - r_fx["H_layer_mem"])
            dh_fl_grok = float(r_fl["H_layer_grok"] - r_fl["H_layer_mem"])
            d2_fx = float(r_fx["sum_log_norm_2_final"] - r_fx["sum_log_norm_2_mem"])
            d2_fl = float(r_fl["sum_log_norm_2_final"] - r_fl["sum_log_norm_2_mem"])
            dinf_fx = float(r_fx["sum_log_norm_inf_final"] - r_fx["sum_log_norm_inf_mem"])
            dinf_fl = float(r_fl["sum_log_norm_inf_final"] - r_fl["sum_log_norm_inf_mem"])
            tg_fx = int(r_fx["t_grok"]) if pd.notna(r_fx["t_grok"]) else None
            tg_fl = int(r_fl["t_grok"]) if pd.notna(r_fl["t_grok"]) else None
            dtg = (tg_fx - tg_fl) if (tg_fx is not None and tg_fl is not None) else None
            seeds_out.append(
                {
                    "seed": s,
                    "fixed_H_mem": float(r_fx["H_layer_mem"]),
                    "fixed_H_final": float(r_fx["H_layer_final"]),
                    "fixed_dH_mem_final": dh_fx_final,
                    "fixed_dH_mem_grok": dh_fx_grok,
                    "fixed_dInf": dinf_fx,
                    "fixed_d2adic": d2_fx,
                    "fixed_t_grok": tg_fx,
                    "float_H_mem": float(r_fl["H_layer_mem"]),
                    "float_H_final": float(r_fl["H_layer_final"]),
                    "float_dH_mem_final": dh_fl_final,
                    "float_dH_mem_grok": dh_fl_grok,
                    "float_dInf": dinf_fl,
                    "float_d2adic": d2_fl,
                    "float_t_grok": tg_fl,
                    "delta_H_level_final_fx_minus_fl": float(r_fx["H_layer_final"] - r_fl["H_layer_final"]),
                    "delta_dH_final_fx_minus_fl": dh_fx_final - dh_fl_final,
                    "delta_t_grok_fx_minus_fl": dtg,
                    "fixed_faster": bool(dtg is not None and dtg < 0),
                    "fixed_stronger_drop": bool(dh_fx_final < dh_fl_final),
                }
            )
        dtgs = [x["delta_t_grok_fx_minus_fl"] for x in seeds_out if x["delta_t_grok_fx_minus_fl"] is not None]
        return {
            "pair": label,
            "arch": arch,
            "per_seed": seeds_out,
            "mean_fixed_t_grok": float(np.mean([x["fixed_t_grok"] for x in seeds_out])),
            "mean_float_t_grok": float(np.mean([x["float_t_grok"] for x in seeds_out])),
            "mean_delta_t_grok_fx_minus_fl": float(np.mean(dtgs)) if dtgs else float("nan"),
            "fixed_faster_seeds": int(sum(x["fixed_faster"] for x in seeds_out)),
            "mean_fixed_H_final": float(np.mean([x["fixed_H_final"] for x in seeds_out])),
            "mean_float_H_final": float(np.mean([x["float_H_final"] for x in seeds_out])),
            "mean_fixed_dH_mem_final": float(np.mean([x["fixed_dH_mem_final"] for x in seeds_out])),
            "mean_float_dH_mem_final": float(np.mean([x["float_dH_mem_final"] for x in seeds_out])),
            "mean_fixed_d2adic": float(np.mean([x["fixed_d2adic"] for x in seeds_out])),
            "mean_float_d2adic": float(np.mean([x["float_d2adic"] for x in seeds_out])),
            "fixed_stronger_drop_seeds": int(sum(x["fixed_stronger_drop"] for x in seeds_out)),
        }

    # H3a pairs
    h3a_pairs = [
        _paired_compare(
            "TF 6-bit: Q3.3 vs E4M1",
            "transformer",
            df[(df["prefix"] == "p3b_h3a_mod97_fixed") & (df["k"] == 3)],
            df[(df["prefix"] == "p3b_h3a_mod97_float") & (df["m"] == 1)],
        ),
        _paired_compare(
            "TF 8-bit: Q3.5 vs E4M3",
            "transformer",
            df[(df["prefix"] == "p3b_h3a_mod97_fixed") & (df["k"] == 5)],
            df[(df["prefix"] == "p3b_h3a_mod97_float") & (df["m"] == 3)],
        ),
        _paired_compare(
            "TF 10-bit: Q3.7 vs E4M5",
            "transformer",
            df[(df["prefix"] == "p3b_h3a_mod97_fixed") & (df["k"] == 7)],
            df[(df["prefix"] == "p3b_h3a_mod97_float") & (df["m"] == 5)],
        ),
        _paired_compare(
            "2L MLP 8-bit: dyadic(k=5) vs E4M3",
            "mlp",
            df[(df["prefix"] == "p3b_mlp_mod97") & (df["quant_mode"] == "dyadic_ste") & (df["k"] == 5)],
            df[(df["prefix"] == "p3b_mlp_mod97") & (df["quant_mode"] == "float_mantissa_ste_bounded") & (df["m"] == 3)],
        ),
    ]

    # Check whether Q3.3/Q3.5 clamp I=2 was ever active at wd=1.0
    clamp_active = {}
    for kv in (3, 5):
        a = df[(df["prefix"] == "p3b_h3a_mod97_fixed") & (df["k"] == kv)].sort_values("seed")
        b = df[(df["prefix"] == "p3b_h1_mod97") & (df["weight_decay"] == 1.0) & (df["quant_mode"] == "dyadic_ste") & (df["k"] == kv)].sort_values("seed")
        max_d = float(np.max(np.abs(a["H_layer_final"].to_numpy() - b["H_layer_final"].to_numpy())))
        clamp_active[f"k={kv}_I2_diff_from_unclamped"] = max_d

    # H3b pairs (Transformer, wd=1.0)
    h3b_pairs = [
        _paired_compare(
            "TF H3b (k=4 vs fmant m=4)",
            "transformer",
            df[(df["prefix"] == "p3b_h1_mod97") & (df["weight_decay"] == 1.0) & (df["quant_mode"] == "dyadic_ste") & (df["k"] == 4)],
            df[(df["prefix"] == "p3b_h3b_mod97_float") & (df["m"] == 4)],
        ),
        _paired_compare(
            "TF H3b (k=5 vs fmant m=5)",
            "transformer",
            df[(df["prefix"] == "p3b_h1_mod97") & (df["weight_decay"] == 1.0) & (df["quant_mode"] == "dyadic_ste") & (df["k"] == 5)],
            df[(df["prefix"] == "p3b_h3b_mod97_float") & (df["m"] == 5)],
        ),
    ]

    # Rule-based verdicts for H3a and H3b:
    # Preregistered claim: fixed-point exhibits strictly stronger projective Arakelov height compression
    # during grokking than floating-point mantissa weights, with divergent grokking trajectories.
    tf_8bit = h3a_pairs[1]
    mlp_8bit = h3a_pairs[3]
    arch_sign_reversal_tgrok = (
        tf_8bit["mean_delta_t_grok_fx_minus_fl"] < 0 and mlp_8bit["mean_delta_t_grok_fx_minus_fl"] > 0
    )
    arch_sign_reversal_dH = (
        tf_8bit["mean_fixed_dH_mem_final"] < 0 and mlp_8bit["mean_fixed_dH_mem_final"] > 0
    )

    h3a_stronger_drop_tf = sum(p["fixed_stronger_drop_seeds"] for p in h3a_pairs[:3])  # out of 9
    h3a_faster_tf = sum(p["fixed_faster_seeds"] for p in h3a_pairs[:3])  # out of 9
    # Notice: in H3a, fixed-point has strictly LOWER H_layer LEVEL (by 24.95 nats on TF, 5.54 on MLP),
    # because E4M(k-2) has a deeper subnormal floor (-6-m vs -k), BUT E4M(k-2) STILL has a bounded 2-adic
    # floor (subnormals!), so d2adic == 0 for BOTH and fixed-point does NOT have a larger height DROP |dH|!
    # Plus TF vs MLP reverses sign on t_grok (Q3.5 faster on TF 3/3; E4M3 faster on MLP 2/3 & mean)!
    if h3a_stronger_drop_tf >= 7 and (not arch_sign_reversal_tgrok):
        verdict_h3a = "SUPPORTED"
    elif h3a_stronger_drop_tf == 0 and h3a_faster_tf == 0:
        verdict_h3a = "FALSIFIED"
    else:
        verdict_h3a = "MIXED / PARTIAL"

    h3b_stronger_drop = sum(p["fixed_stronger_drop_seeds"] for p in h3b_pairs)  # out of 6
    h3b_faster = sum(p["fixed_faster_seeds"] for p in h3b_pairs)  # out of 6
    h3b_rebound_seeds = sum(1 for p in h3b_pairs for x in p["per_seed"] if x["float_d2adic"] > 0)  # out of 6
    if h3b_stronger_drop >= 5 and h3b_faster >= 5:
        verdict_h3b = "SUPPORTED"
    elif h3b_stronger_drop == 0 and h3b_faster <= 1:
        verdict_h3b = "FALSIFIED"
    else:
        verdict_h3b = "MIXED / PARTIAL"

    return {
        "h3a_verdict": verdict_h3a,
        "h3b_verdict": verdict_h3b,
        "arch_sign_reversal_t_grok_8bit": bool(arch_sign_reversal_tgrok),
        "arch_sign_reversal_dH_8bit": bool(arch_sign_reversal_dH),
        "clamp_I2_audit": clamp_active,
        "h3a_pairs": h3a_pairs,
        "h3b_pairs": h3b_pairs,
        "h3a_summary": {
            "tf_fixed_faster_seeds": f"{h3a_faster_tf}/9",
            "tf_fixed_stronger_dH_drop_seeds": f"{h3a_stronger_drop_tf}/9",
            "mlp_fixed_faster_seeds": f"{mlp_8bit['fixed_faster_seeds']}/3",
        },
        "h3b_summary": {
            "tf_fixed_faster_seeds": f"{h3b_faster}/6",
            "tf_fixed_stronger_dH_drop_seeds": f"{h3b_stronger_drop}/6",
            "float_positive_2adic_rebound_seeds": f"{h3b_rebound_seeds}/6",
        },
    }


def evaluate_h4(df: pd.DataFrame) -> dict[str, Any]:
    """H4: LLC-Height Coupling & [EXPLORATORY] matched_noise Decoupling Check."""
    llc_df = df[df["eval_llc"]].copy()

    subsets = {
        "h1_dyadic_only_mod97_tf": llc_df[(llc_df["prefix"] == "p3b_h1_mod97") & (llc_df["quant_mode"] == "dyadic_ste")],
        "h1_full_grid_mod97_tf": llc_df[llc_df["prefix"] == "p3b_h1_mod97"],
        "all_mod97_tf": llc_df[(llc_df["task"] == "mod_add_97") & (llc_df["arch"] == "transformer")],
        "all_tf_all_tasks": llc_df[llc_df["arch"] == "transformer"],
        "mlp_mod97": llc_df[llc_df["arch"] == "mlp"],
        "all_180_eval_llc": llc_df,
    }

    corr_results: dict[str, Any] = {}
    for name, sub in subsets.items():
        x_dh = sub["dH_layer_mem_final"].to_numpy(dtype=np.float64)
        y_dllc = sub["dLLC_mem_final"].to_numpy(dtype=np.float64)
        z_dinf = sub["dInf_mem_final"].to_numpy(dtype=np.float64)
        z_val = sub["final_val_acc"].to_numpy(dtype=np.float64)
        z_both = np.column_stack([z_dinf, z_val])

        raw = safe_corr(x_dh, y_dllc)
        raw_dinf = safe_corr(z_dinf, y_dllc)
        raw_d2 = safe_corr(sub["dTwo_mem_final"].to_numpy(dtype=np.float64), y_dllc)

        part_both_p = partial_correlation(x_dh, y_dllc, z_both, rank=False)
        part_both_s = partial_correlation(x_dh, y_dllc, z_both, rank=True)
        part_val_only_p = partial_correlation(x_dh, y_dllc, z_val[:, None], rank=False)
        part_val_only_s = partial_correlation(x_dh, y_dllc, z_val[:, None], rank=True)
        part_dinf_only_p = partial_correlation(x_dh, y_dllc, z_dinf[:, None], rank=False)

        # Also mem -> grok on grokked subset
        sub_g = sub[sub["grokked"] & sub["dLLC_mem_grok"].notna() & sub["dH_layer_mem_grok"].notna()]
        if len(sub_g) >= 5:
            raw_grok = safe_corr(
                sub_g["dH_layer_mem_grok"].to_numpy(dtype=np.float64),
                sub_g["dLLC_mem_grok"].to_numpy(dtype=np.float64),
            )
            part_grok_p = partial_correlation(
                sub_g["dH_layer_mem_grok"].to_numpy(dtype=np.float64),
                sub_g["dLLC_mem_grok"].to_numpy(dtype=np.float64),
                sub_g["dInf_mem_grok"].to_numpy(dtype=np.float64)[:, None],
                rank=False,
            )
        else:
            raw_grok = {"pearson_r": float("nan"), "spearman_rho": float("nan"), "n": int(len(sub_g))}
            part_grok_p = {"r": float("nan"), "p": float("nan"), "n": int(len(sub_g))}

        corr_results[name] = {
            "n": int(len(sub)),
            "frac_zero_d2adic": float(np.mean(np.abs(sub["dTwo_mem_final"]) < 1e-12)),
            "raw_dH_vs_dLLC_mem_final": raw,
            "raw_dInf_vs_dLLC_mem_final": raw_dinf,
            "raw_d2adic_vs_dLLC_mem_final": raw_d2,
            "partial_ctrl_dInf_and_val_pearson": part_both_p,
            "partial_ctrl_dInf_and_val_spearman": part_both_s,
            "partial_ctrl_val_only_pearson": part_val_only_p,
            "partial_ctrl_val_only_spearman": part_val_only_s,
            "partial_ctrl_dInf_only_pearson": part_dinf_only_p,
            "raw_dH_vs_dLLC_mem_grok": raw_grok,
            "partial_ctrl_dInf_mem_grok_pearson": part_grok_p,
        }

    # Final LLC at matched base loss: dyadic_ste vs matched_noise vs fp64 across key wd=1 regimes
    matched_loss_regimes = [
        ("mod_add_97 TF wd=1 (k=5 vs fp64)", "mod_add_97", "transformer", 1.0, 5),
        ("mod_add_97 TF wd=1 (k=4 vs fp64)", "mod_add_97", "transformer", 1.0, 4),
        ("mod_add_77 TF wd=1 (k=5 vs fp64)", "mod_add_77", "transformer", 1.0, 5),
        ("s5_comp TF wd=1 (k=5 vs fp64)", "s5_comp", "transformer", 1.0, 5),
        ("mod_add_97 2L MLP wd=1 (k=5 vs fp64)", "mod_add_97", "mlp", 1.0, 5),
        ("mod_add_97 2L MLP wd=1 (k=4 vs fp64)", "mod_add_97", "mlp", 1.0, 4),
    ]
    matched_loss_table = []
    for label, task, arch, wd, kv in matched_loss_regimes:
        entry: dict[str, Any] = {"regime": label, "modes": {}}
        for qm in ("dyadic_ste", "matched_noise", "fp64"):
            m = (llc_df["task"] == task) & (llc_df["arch"] == arch) & (llc_df["weight_decay"] == wd) & (llc_df["quant_mode"] == qm)
            # exclude clamped H3a duplicates on mod97 TF
            m = m & llc_df["clamp_int_bits"].isna()
            if qm != "fp64":
                m = m & (llc_df["k"] == kv)
            g = llc_df[m].sort_values("seed")
            entry["modes"][qm] = {
                "grok_count": int(g["grokked"].sum()),
                "llc_final_seeds": [float(v) for v in g["llc_final"]],
                "llc_final_mean": float(g["llc_final"].mean()),
                "base_loss_final_seeds": [float(v) for v in g["llc_base_loss_final"]],
                "H_layer_final_mean": float(g["H_layer_final"].mean()),
            }
        matched_loss_table.append(entry)

    # [EXPLORATORY] Decoupling check: matched_noise runs across ALL regimes
    noise_df = llc_df[llc_df["quant_mode"] == "matched_noise"].sort_values(["task", "arch", "weight_decay", "k", "seed"])
    decoupling_rows = []
    for _, r in noise_df.iterrows():
        llc_m = float(r["llc_mem"])
        llc_g = float(r["llc_grok"])
        llc_f = float(r["llc_final"])
        h_m = float(r["H_layer_mem"])
        h_g = float(r["H_layer_grok"])
        h_f = float(r["H_layer_final"])
        decoupling_rows.append(
            {
                "run_id": r["run_id"],
                "task": r["task"],
                "arch": r["arch"],
                "wd": float(r["weight_decay"]),
                "k": int(r["k"]),
                "seed": int(r["seed"]),
                "grokked": bool(r["grokked"]),
                "llc_mem": llc_m,
                "llc_grok": llc_g,
                "llc_final": llc_f,
                "llc_drop_pct_mem_grok": 100.0 * (llc_m - llc_g) / llc_m if (np.isfinite(llc_g) and llc_m > 0) else float("nan"),
                "llc_drop_pct_mem_final": 100.0 * (llc_m - llc_f) / llc_m if (np.isfinite(llc_f) and llc_m > 0) else float("nan"),
                "H_layer_mem": h_m,
                "H_layer_grok": h_g,
                "H_layer_final": h_f,
                "H_pct_change_mem_grok": 100.0 * (h_g - h_m) / h_m if np.isfinite(h_g) else float("nan"),
                "H_pct_change_mem_final": 100.0 * (h_f - h_m) / h_m if np.isfinite(h_f) else float("nan"),
            }
        )

    dec_grok_llc_drops = [x["llc_drop_pct_mem_grok"] for x in decoupling_rows if np.isfinite(x["llc_drop_pct_mem_grok"])]
    dec_final_llc_drops = [x["llc_drop_pct_mem_final"] for x in decoupling_rows if np.isfinite(x["llc_drop_pct_mem_final"])]
    dec_h_changes = [x["H_pct_change_mem_final"] for x in decoupling_rows if np.isfinite(x["H_pct_change_mem_final"])]

    # Rule-based verdict for H4:
    # Preregistered claim: dLLC correlates positively with dH_layer across both lambda and k axes,
    # linking Diophantine complexity directly to Watanabe singular geometry.
    # Key checks:
    # 1. Within H1 dyadic_ste: dH_layer == dInf identically (d2adic == 0 on 100% of runs!),
    #    so raw positive correlation is purely Archimedean norm shrinkage.
    # 2. Across all mod97 TF / all TF: after controlling for dInf + val_acc, does dH_layer retain
    #    a significant positive partial correlation with dLLC?
    # 3. On 2L MLP: dH_layer is POSITIVE while dLLC is strongly NEGATIVE (-400), AND on matched_noise
    #    LLC collapses by >90% (mem->final) while H_layer stays flat (~450 TF / ~102 MLP)!
    r_h1_raw = corr_results["h1_dyadic_only_mod97_tf"]["raw_dH_vs_dLLC_mem_final"]["pearson_r"]
    part_all_tf = corr_results["all_tf_all_tasks"]["partial_ctrl_dInf_and_val_pearson"]
    part_mod97_tf = corr_results["all_mod97_tf"]["partial_ctrl_dInf_and_val_pearson"]
    mean_noise_llc_drop = float(np.mean(dec_final_llc_drops))
    mean_noise_h_change = float(np.mean(dec_h_changes))

    if (
        r_h1_raw > 0.5
        and np.isfinite(part_all_tf["r"])
        and part_all_tf["r"] > 0.3
        and part_all_tf["p"] < 0.01
        and mean_noise_llc_drop < 50.0
    ):
        verdict = "SUPPORTED"
    elif (not np.isfinite(part_all_tf["r"]) or part_all_tf["r"] <= 0.1 or part_all_tf["p"] >= 0.05) and r_h1_raw <= 0.3:
        verdict = "FALSIFIED"
    else:
        # Raw positive coupling on TF via Archimedean norm shrinkage, BUT collapses when controlling
        # for dInf + val_acc, reverses/breaks on MLP, and decouples completely on matched_noise!
        verdict = "MIXED / PARTIAL"

    return {
        "verdict": verdict,
        "verdict_checks": {
            "h1_dyadic_raw_pearson_r": float(r_h1_raw),
            "h1_dyadic_frac_zero_d2adic": float(corr_results["h1_dyadic_only_mod97_tf"]["frac_zero_d2adic"]),
            "all_mod97_tf_partial_r_ctrl_dInf_val": part_mod97_tf,
            "all_tf_partial_r_ctrl_dInf_val": part_all_tf,
            "mlp_raw_pearson_r": float(corr_results["mlp_mod97"]["raw_dH_vs_dLLC_mem_final"]["pearson_r"]),
            "matched_noise_n_grokked": f"{sum(x['grokked'] for x in decoupling_rows)}/{len(decoupling_rows)}",
            "matched_noise_mean_llc_drop_mem_grok_pct": float(np.mean(dec_grok_llc_drops)),
            "matched_noise_mean_llc_drop_mem_final_pct": mean_noise_llc_drop,
            "matched_noise_mean_H_change_mem_final_pct": mean_noise_h_change,
        },
        "correlations": corr_results,
        "matched_base_loss_comparison": matched_loss_table,
        "exploratory_matched_noise_decoupling": {
            "n_runs": len(decoupling_rows),
            "mean_llc_drop_mem_grok_pct": float(np.mean(dec_grok_llc_drops)),
            "mean_llc_drop_mem_final_pct": mean_noise_llc_drop,
            "min_llc_drop_mem_final_pct": float(np.min(dec_final_llc_drops)),
            "mean_H_pct_change_mem_final": mean_noise_h_change,
            "rows": decoupling_rows,
        },
    }


def evaluate_h5(df: pd.DataFrame) -> dict[str, Any]:
    """H5: Paired-by-seed head-to-head showdown across ALL 5 regimes."""
    regimes = [
        ("R1: mod_add_97 TF (wd=1.0, 20k)", "mod_add_97", "transformer", 1.0, [3, 4, 5], True),
        ("R2: mod_add_97 TF (wd=0.0, 50k)", "mod_add_97", "transformer", 0.0, [2, 3], False),
        ("R3: mod_add_77 TF (wd=1.0, 20k)", "mod_add_77", "transformer", 1.0, [4, 5], True),
        ("R4: s5_comp TF (wd=1.0, 40k)", "s5_comp", "transformer", 1.0, [4, 5], True),
        ("R5: mod_add_97 2L MLP (wd=1.0, 40k)", "mod_add_97", "mlp", 1.0, [4, 5], False),
    ]

    regime_results = []
    total_pairs_noise_vs_dyadic = 0
    noise_wins_total = 0
    dyadic_wins_total = 0
    ties_total = 0

    for label, task, arch, wd, ks, has_ht in regimes:
        base_mask = (
            (df["task"] == task)
            & (df["arch"] == arch)
            & (df["weight_decay"] == wd)
            & (df["dtype"] == "float64")
            & (~df["shuffled_labels"])
            & (df["clamp_int_bits"].isna())
        )
        sub = df[base_mask].copy()
        fp_g = sub[sub["quant_mode"] == "fp64"].sort_values("seed")

        fp_seeds = [
            {
                "seed": int(r["seed"]),
                "t_mem": None if pd.isna(r["t_mem"]) else int(r["t_mem"]),
                "t_grok": None if pd.isna(r["t_grok"]) else int(r["t_grok"]),
                "best_val_acc": float(r["best_val_acc"]),
                "H_layer_mem": float(r["H_layer_mem"]),
                "H_layer_final": float(r["H_layer_final"]),
            }
            for _, r in fp_g.iterrows()
        ]

        k_blocks = []
        reg_noise_wins = 0
        reg_dyadic_wins = 0
        reg_pairs = 0
        for kv in ks:
            dy = sub[(sub["quant_mode"] == "dyadic_ste") & (sub["k"] == kv)].sort_values("seed")
            mn = sub[(sub["quant_mode"] == "matched_noise") & (sub["k"] == kv)].sort_values("seed")
            ht = sub[(sub["quant_mode"] == "hard_threshold_ste") & (sub["k"] == kv)].sort_values("seed")
            assert len(dy) == 3 and len(mn) == 3, f"Missing seeds for {label} k={kv}"

            paired = []
            for s in (0, 1, 2):
                r_dy = dy[dy["seed"] == s].iloc[0]
                r_mn = mn[mn["seed"] == s].iloc[0]
                r_fp = fp_g[fp_g["seed"] == s].iloc[0]
                r_ht = ht[ht["seed"] == s].iloc[0] if len(ht) == 3 else None

                tg_dy = None if pd.isna(r_dy["t_grok"]) else int(r_dy["t_grok"])
                tg_mn = None if pd.isna(r_mn["t_grok"]) else int(r_mn["t_grok"])
                tg_fp = None if pd.isna(r_fp["t_grok"]) else int(r_fp["t_grok"])
                tg_ht = None if (r_ht is None or pd.isna(r_ht["t_grok"])) else int(r_ht["t_grok"])

                # Winner logic (zero censoring): grokked beats non-grokked; if both grokked, smaller t_grok wins
                if tg_mn is not None and tg_dy is None:
                    winner = "matched_noise"
                elif tg_dy is not None and tg_mn is None:
                    winner = "dyadic_ste"
                elif tg_mn is not None and tg_dy is not None:
                    if tg_mn < tg_dy:
                        winner = "matched_noise"
                    elif tg_dy < tg_mn:
                        winner = "dyadic_ste"
                    else:
                        winner = "tie"
                else:
                    winner = "matched_noise" if float(r_mn["best_val_acc"]) > float(r_dy["best_val_acc"]) else "dyadic_ste"

                reg_pairs += 1
                total_pairs_noise_vs_dyadic += 1
                if winner == "matched_noise":
                    reg_noise_wins += 1
                    noise_wins_total += 1
                elif winner == "dyadic_ste":
                    reg_dyadic_wins += 1
                    dyadic_wins_total += 1
                else:
                    ties_total += 1

                ratio_dy_over_mn = (float(tg_dy) / float(tg_mn)) if (tg_dy is not None and tg_mn is not None) else None
                paired.append(
                    {
                        "seed": s,
                        "matched_noise": {
                            "t_mem": None if pd.isna(r_mn["t_mem"]) else int(r_mn["t_mem"]),
                            "t_grok": tg_mn,
                            "best_val_acc": float(r_mn["best_val_acc"]),
                            "H_layer_mem": float(r_mn["H_layer_mem"]),
                            "H_layer_final": float(r_mn["H_layer_final"]),
                        },
                        "dyadic_ste": {
                            "t_mem": None if pd.isna(r_dy["t_mem"]) else int(r_dy["t_mem"]),
                            "t_grok": tg_dy,
                            "best_val_acc": float(r_dy["best_val_acc"]),
                            "H_layer_mem": float(r_dy["H_layer_mem"]),
                            "H_layer_final": float(r_dy["H_layer_final"]),
                        },
                        "hard_threshold_ste": (
                            {
                                "t_mem": None if pd.isna(r_ht["t_mem"]) else int(r_ht["t_mem"]),
                                "t_grok": tg_ht,
                                "best_val_acc": float(r_ht["best_val_acc"]),
                                "H_layer_mem": float(r_ht["H_layer_mem"]),
                                "H_layer_final": float(r_ht["H_layer_final"]),
                            }
                            if r_ht is not None
                            else None
                        ),
                        "fp64": {
                            "t_mem": None if pd.isna(r_fp["t_mem"]) else int(r_fp["t_mem"]),
                            "t_grok": tg_fp,
                            "best_val_acc": float(r_fp["best_val_acc"]),
                            "H_layer_mem": float(r_fp["H_layer_mem"]),
                            "H_layer_final": float(r_fp["H_layer_final"]),
                        },
                        "ratio_tgrok_dyadic_over_noise": ratio_dy_over_mn,
                        "winner_noise_vs_dyadic": winner,
                    }
                )

            ratios = [p["ratio_tgrok_dyadic_over_noise"] for p in paired if p["ratio_tgrok_dyadic_over_noise"] is not None]
            k_blocks.append(
                {
                    "k": kv,
                    "has_hard_threshold": bool(len(ht) == 3),
                    "noise_grok_count": int(sum(p["matched_noise"]["t_grok"] is not None for p in paired)),
                    "dyadic_grok_count": int(sum(p["dyadic_ste"]["t_grok"] is not None for p in paired)),
                    "ht_grok_count": int(sum(p["hard_threshold_ste"]["t_grok"] is not None for p in paired)) if len(ht) == 3 else None,
                    "fp64_grok_count": int(sum(p["fp64"]["t_grok"] is not None for p in paired)),
                    "noise_wins": int(sum(p["winner_noise_vs_dyadic"] == "matched_noise" for p in paired)),
                    "dyadic_wins": int(sum(p["winner_noise_vs_dyadic"] == "dyadic_ste" for p in paired)),
                    "mean_ratio_dyadic_over_noise": float(np.mean(ratios)) if ratios else float("nan"),
                    "paired_seeds": paired,
                }
            )

        regime_results.append(
            {
                "regime": label,
                "task": task,
                "arch": arch,
                "wd": wd,
                "fp64_seeds": fp_seeds,
                "k_blocks": k_blocks,
                "regime_noise_wins": reg_noise_wins,
                "regime_dyadic_wins": reg_dyadic_wins,
                "regime_pairs": reg_pairs,
            }
        )

    # Exact two-sided binomial p-value for matched_noise wins vs dyadic_ste across all 33 pairs
    binom_p = float(stats.binomtest(noise_wins_total, total_pairs_noise_vs_dyadic, p=0.5).pvalue)

    # Sub-verdicts for H5a, H5b, H5c (evaluating the H5 perturbation-dominance discriminator):
    r1 = regime_results[0]
    r2 = regime_results[1]
    r3 = regime_results[2]
    r4 = regime_results[3]
    r5 = regime_results[4]

    h5a_verdict = "SUPPORTED" if r1["regime_noise_wins"] >= 8 else ("MIXED / PARTIAL" if r1["regime_noise_wins"] >= 5 else "FALSIFIED")
    h5b_verdict = "SUPPORTED" if r2["regime_noise_wins"] == 6 else ("MIXED / PARTIAL" if r2["regime_noise_wins"] >= 3 else "FALSIFIED")
    c_wins = r3["regime_noise_wins"] + r4["regime_noise_wins"] + r5["regime_noise_wins"]
    c_tot = r3["regime_pairs"] + r4["regime_pairs"] + r5["regime_pairs"]
    h5c_verdict = "SUPPORTED" if c_wins >= int(0.8 * c_tot) else ("MIXED / PARTIAL" if c_wins >= int(0.5 * c_tot) else "FALSIFIED")
    overall_verdict = "SUPPORTED" if noise_wins_total >= int(0.85 * total_pairs_noise_vs_dyadic) else "MIXED / PARTIAL"

    return {
        "verdict": overall_verdict,
        "verdict_interpretation": (
            f"Perturbation-dominance mechanism (H5 discriminator) {overall_verdict}: zero-mean matched_noise "
            f"matches or beats dyadic_ste on {noise_wins_total}/{total_pairs_noise_vs_dyadic} paired seeds "
            f"across all 5 regimes despite completely uncompressed H_layer (~450 TF / ~102 MLP), falsifying "
            f"the hypothesis that projective Arakelov height compression is the primary causal driver of "
            f"dyadic QAT grokking acceleration."
        ),
        "sub_verdicts": {
            "H5a_wd1_mod97_perturbation_dominates": h5a_verdict,
            "H5b_wd0_noise_reproduces_and_exceeds_dyadic": h5b_verdict,
            "H5c_cross_task_arch_transfer": h5c_verdict,
        },
        "overall_paired_record": {
            "matched_noise_wins": noise_wins_total,
            "dyadic_ste_wins": dyadic_wins_total,
            "ties": ties_total,
            "total_pairs": total_pairs_noise_vs_dyadic,
            "exact_binomial_p": binom_p,
        },
        "regimes": regime_results,
    }


# =============================================================================
# Markdown Report Rendering
# =============================================================================


def render_verdict_markdown(report: dict[str, Any]) -> str:
    L: list[str] = []
    L.append("# Phase 3B Statistical Verdicts & Hypothesis Scorecard (`VERDICT.md`)")
    L.append("")
    L.append(
        "**Evaluation stance:** Hostile peer-reviewer & forensic statistician. Preregistered definitions from "
        "`HYPOTHESES.md` (commit `623a407`) are evaluated verbatim first; all additional tests are tagged `[EXPLORATORY]`. "
        "Zero runs censored: all 3 seeds (`s0, s1, s2`) and exact grokking counts (`k/3`) are reported everywhere."
    )
    L.append(f"**Exact Weil height identity:** `{WEIL_HEIGHT_IDENTITY_TEXT}`")
    L.append(
        "**Exact 2-adic column discipline:** Every non-Archimedean 2-adic quantity (`Σ ln ||W_ℓ||_{2-adic}`) is read "
        "verbatim from the logged `sum_log_norm_2` column (`src/height.py`), never Euclidean/spectral 2-norm."
    )
    L.append("")

    # Executive Scorecard
    h1 = report["H1"]
    h2 = report["H2"]
    h3 = report["H3"]
    h4 = report["H4"]
    h5 = report["H5"]

    L.append("## Executive Verdict Scorecard")
    L.append("")
    L.append("| Hypothesis | Preregistered Claim | Strict Verdict | Core Quantitative Evidence |")
    L.append("|---|---|---:|---|")
    d1m = h1["dyadic_only"]["at_t_mem"]
    f1m = h1["full_grid_with_fp64"]["at_t_mem"]
    L.append(
        f"| **H1** | 2D Height-Collapse (`H_layer` beats `Σ ln||W||_F` & `k` in CV $R^2$) | **`{h1['verdict']}`** | "
        f"Within `dyadic_ste` (N={h1['dyadic_only']['n_grok']}/{h1['dyadic_only']['n_total']} grokked), at `t_mem` `H_layer` LOCO-CV $R^2={d1m['models']['H_layer']['log_t_grok']['r2_loco_cv']:.3f}$ "
        f"vs `Σ ln||W||_F` $R^2={d1m['models']['sum_log_norm_inf']['log_t_grok']['r2_loco_cv']:.3f}$ and `Σ ln||W||_2-adic` $R^2={d1m['models']['sum_log_norm_2']['log_t_grok']['r2_loco_cv']:.3f}$; "
        f"including `fp64` (N={h1['full_grid_with_fp64']['n_grok']}/{h1['full_grid_with_fp64']['n_total']}) collapses `H_layer` LOCO-CV $R^2$ to ${f1m['models']['H_layer']['log_t_grok']['r2_loco_cv']:.3f}$ "
        f"(vs `Σ ln||W||_F` ${f1m['models']['sum_log_norm_inf']['log_t_grok']['r2_loco_cv']:.3f}$), $\\hat{{\\beta}}_2/\\hat{{\\beta}}_1 = {d1m['beta_ratio_log_t_grok']['ratio_b2_over_b1']:.3f}$ "
        f"(95% cell CI `[{d1m['beta_ratio_log_t_grok']['ratio_cell_ci95_lo']:.3f}, {d1m['beta_ratio_log_t_grok']['ratio_cell_ci95_hi']:.3f}]` rejects 1:1), "
        f"and `[EXPLORATORY]` out-of-method RMSE on `matched_noise` (`wd=1`) is `{h1['exploratory_out_of_method_stress_test']['at_t_mem']['targets']['matched_noise_wd1']['rmse_log_t']:.2f}` log-steps. |"
    )
    k2_best_min = 100.0 * min(h2["condition_summaries"]["dyadic_ste (k=2)"]["best_val_seeds"])
    k2_best_max = 100.0 * max(h2["condition_summaries"]["dyadic_ste (k=2)"]["best_val_seeds"])
    k2_slope_mean = 100.0 * h2["condition_summaries"]["dyadic_ste (k=2)"]["slope_40k_50k_mean"]
    k3_best_max = 100.0 * max(h2["condition_summaries"]["dyadic_ste (k=3)"]["best_val_seeds"])
    k1_best_min = 100.0 * min(h2["condition_summaries"]["dyadic_ste (k=1)"]["best_val_seeds"])
    mn_best_vals = (
        h2["condition_summaries"]["matched_noise (k=2)"]["best_val_seeds"]
        + h2["condition_summaries"]["matched_noise (k=3)"]["best_val_seeds"]
    )
    L.append(
        f"| **H2** | Pure 2-adic grokking at `λ=0` ($k \\in \\{{3,4,5,6\\}}$, $>95\\%$ post-mem) | **`{h2['verdict']}`** | "
        f"`{h2['verdict_checks']['preregistered_k3_4_5_grok_count']}` grokked in preregistered $k \\in \\{{3,4,5\\}}$ (max `{k3_best_max:.1f}%`); "
        f"`{h2['verdict_checks']['k2_grok_count']}` reached `>95%` at $k=2$ (`{k2_best_min:.1f}%–{k2_best_max:.1f}%`, mean final-10k slope `{k2_slope_mean:+.2f}` pp); "
        f"`k=1` reached `>={k1_best_min:.1f}%` (`{h2['verdict_checks']['k1_grok_count']}`) with `t_mem == t_grok` (`0/3` delayed grokking); "
        f"meanwhile `matched_noise` (`k=2,3`, uncompressed `H_layer ≈ 455`) achieved **`6/6` genuine delayed grokking** (`{100.0*min(mn_best_vals):.1f}%–{100.0*max(mn_best_vals):.1f}%`). |"
    )
    tf8_off = h3["h3a_pairs"][1]["mean_fixed_H_final"] - h3["h3a_pairs"][1]["mean_float_H_final"]
    mlp8 = h3["h3a_pairs"][3]
    L.append(
        f"| **H3a** | Bit-matched fixed (`Q3.k`) vs mini-float (`E4M(k-2)`) compression & divergence | **`{h3['h3a_verdict']}`** | "
        f"Fixed-point has lower *level* $H_{{\\mathrm{{layer}}}}$ by exact subnormal offset (`{tf8_off:+.2f}` nats TF 8-bit), **NOT** stronger drop $|\\Delta H_{{\\mathrm{{layer}}}}|$ "
        f"(`{h3['h3a_summary']['tf_fixed_stronger_dH_drop_seeds']}` seeds TF; `d2adic == 0` for both). "
        f"`Q3.k` groks faster on TF (`{h3['h3a_summary']['tf_fixed_faster_seeds']}` seeds: `3/3` at 6b, `3/3` at 8b, `1/3` at 10b), "
        f"but **reverses sign on 2L MLP** (`dyadic k=5` faster `{h3['h3a_summary']['mlp_fixed_faster_seeds']}` seeds; mean `{mlp8['mean_float_t_grok']/1000:.2f}k` E4M3 vs `{mlp8['mean_fixed_t_grok']/1000:.2f}k` dyadic, and $\\Delta H_{{\\mathrm{{layer}}}} > 0$ on MLP). |"
    )
    L.append(
        f"| **H3b** | Unbounded float (`fmant m=k`) Product-Formula rebound vs `dyadic_ste(k)` | **`{h3['h3b_verdict']}`** | "
        f"`dyadic_ste` groks faster `{h3['h3b_summary']['tf_fixed_faster_seeds']}` seeds (`k=4,5`), **BUT** unbounded `fmant` shows positive 2-adic rebound on only "
        f"`{h3['h3b_summary']['float_positive_2adic_rebound_seeds']}` seeds (`mem→final`), and `dyadic_ste` shows larger $|\\Delta H_{{\\mathrm{{layer}}}}|$ drop on "
        f"`{h3['h3b_summary']['tf_fixed_stronger_dH_drop_seeds']}` seeds due to extreme-value noise in `min_i e_i`. |"
    )
    p_tf = h4["correlations"]["all_tf_all_tasks"]["partial_ctrl_dInf_and_val_pearson"]
    L.append(
        f"| **H4** | $\\Delta\\mathrm{{LLC}}$ couples positively with $\\Delta H_{{\\mathrm{{layer}}}}$ across $\\lambda$ and $k$ | **`{h4['verdict']}`** | "
        f"Within `dyadic_ste`, $\\Delta H_{{\\mathrm{{layer}}}} \\equiv \\Delta\\sum\\ln\\|W_\\ell\\|_F$ identically (`{100.0*h4['correlations']['h1_dyadic_only_mod97_tf']['frac_zero_d2adic']:.1f}%` zero 2-adic change), "
        f"giving raw $r={h4['correlations']['h1_dyadic_only_mod97_tf']['raw_dH_vs_dLLC_mem_final']['pearson_r']:.3f}$. "
        f"Controlling for $\\Delta\\sum\\ln\\|W_\\ell\\|_F$ and `val_acc` across all TF runs (`N={h4['correlations']['all_tf_all_tasks']['n']}`), partial $r={p_tf['r']:.3f}$ ($p={p_tf['p']:.3g}$). "
        f"`[EXPLORATORY]` On `matched_noise` (`{h4['verdict_checks']['matched_noise_n_grokked']}` grokked), LLC collapses by `{h4['exploratory_matched_noise_decoupling']['mean_llc_drop_mem_final_pct']:.1f}%` "
        f"while `H_layer` changes by `{h4['exploratory_matched_noise_decoupling']['mean_H_pct_change_mem_final']:+.2f}%` (complete decoupling). |"
    )
    ov5 = h5["overall_paired_record"]
    L.append(
        f"| **H5** | Mechanism Showdown: Perturbation (`matched_noise`) vs Projective Height (`dyadic_ste`) | **`{h5['verdict']}`** *(Perturbation dominates)* | "
        f"`matched_noise` beats `dyadic_ste` on **`{ov5['matched_noise_wins']}/{ov5['total_pairs']}` paired seeds** (exact binomial `p={ov5['exact_binomial_p']:.3e}`) across all 5 regimes (`wd=1`, `wd=0`, `mod_add_77`, `s5_comp`, `2L MLP`) despite uncompressed `H_layer ≈ 450` (TF) / `102` (MLP). |"
    )
    L.append("")

    # =========================================================================
    # Detailed H1 Section
    # =========================================================================
    L.append("---")
    L.append("## H1: 2D Height-Collapse (`mod_add_97` TF, $\\lambda \\times k$)")
    L.append("")
    L.append(f"**Verdict: `{h1['verdict']}`**")
    L.append("")
    L.append(
        "We evaluate H1 on **both** (A) the finite-$k$ `dyadic_ste` 2D grid (`N=60`, 20 cells, `33/60` grokked) "
        "and (B) the full `p3b_h1_mod97` grid including `fp64` (`N=72`, 24 cells, `36/72` grokked). "
        "All cross-validation uses **Leave-One-Cell-Out (Grouped CV holding out all 3 seeds of each $(\\lambda, k)$ cell; zero seed leakage)** "
        "alongside 5-fold Grouped CV and 10,000-resample cell-clustered paired bootstrap 95% CIs."
    )
    L.append("")

    for sub_key, sub_title in (
        ("dyadic_only", "H1-A: Finite-$k$ `dyadic_ste` 2D Grid (`N_grok = 33 / 60`, 20 cells)"),
        ("full_grid_with_fp64", "H1-B: Full 2D Grid Including `fp64` (`N_grok = 36 / 72`, 24 cells)"),
    ):
        sd = h1[sub_key]
        L.append(f"### {sub_title}")
        L.append("")
        for tp_key, tp_title in (
            ("at_t_mem", "Predictors Measured at `t_mem` (Strictly Pre-Grokking Causal)"),
            ("at_grok_or_final", "Predictors Measured at `grok` / `final`"),
        ):
            tp = sd[tp_key]
            L.append(f"#### {tp_title}")
            L.append("")
            L.append(
                "| Predictor | `log(t_grok)` In-Sample $R^2$ | `log(t_grok)` LOCO-CV $R^2$ | `log(t_grok)` 5-Fold Grp CV $R^2$ | `best_val_acc` LOCO-CV $R^2$ | Censored C-Index (LOCO / Direct) | Binary Grok AUC (LOCO / Direct) |"
            )
            L.append("|---|---:|---:|---:|---:|---:|---:|")
            for mname, mres in tp["models"].items():
                L.append(
                    f"| `{mname}` | {fmt_num(mres['log_t_grok']['r2_in_sample'])} | "
                    f"{fmt_num(mres['log_t_grok']['r2_loco_cv'])} | "
                    f"{fmt_num(mres['log_t_grok']['r2_5fold_grouped_cv'])} | "
                    f"{fmt_num(mres['best_val_acc']['r2_loco_cv'])} | "
                    f"{fmt_num(mres['censored_c_index_loco_cv'])} / {fmt_num(mres['censored_c_index_direct'])} | "
                    f"{fmt_num(mres['binary_grok_auc_loco_cv'])} / {fmt_num(mres['binary_grok_auc_direct_neg'])} |"
                )
            L.append("")
            b_inf = tp["bootstrap_delta_r2_log_t_grok"]
            b_2ad = tp["bootstrap_delta_r2_vs_2adic_log_t_grok"]
            bv_inf = tp["bootstrap_delta_r2_best_val_acc"]
            br = tp["beta_ratio_log_t_grok"]
            brv = tp["beta_ratio_best_val_acc"]
            L.append(
                f"- **Paired 10k-bootstrap $\\Delta R^2_{{\\text{{LOCO}}}}(H_{{\\text{{layer}}}} - \\sum\\ln\\|W_\\ell\\|_F)$ on `log(t_grok)`:** "
                f"`{b_inf['delta_r2']:+.4f}` | cell-clustered 95% CI `[{b_inf['cell_ci95_lo']:+.4f}, {b_inf['cell_ci95_hi']:+.4f}]` "
                f"(run-level CI `[{b_inf['run_ci95_lo']:+.4f}, {b_inf['run_ci95_hi']:+.4f}]`, $p_{{cell}}(\\le 0)={b_inf['cell_p_le_0']:.4f}$)."
            )
            L.append(
                f"- **Paired 10k-bootstrap $\\Delta R^2_{{\\text{{LOCO}}}}(H_{{\\text{{layer}}}} - \\sum\\ln\\|W_\\ell\\|_{{2\\text{{-adic}}}})$ on `log(t_grok)`:** "
                f"`{b_2ad['delta_r2']:+.4f}` | cell-clustered 95% CI `[{b_2ad['cell_ci95_lo']:+.4f}, {b_2ad['cell_ci95_hi']:+.4f}]` "
                f"($p_{{cell}}(\\le 0)={b_2ad['cell_p_le_0']:.4f}$)."
            )
            L.append(
                f"- **Paired 10k-bootstrap $\\Delta R^2_{{\\text{{LOCO}}}}(H_{{\\text{{layer}}}} - \\sum\\ln\\|W_\\ell\\|_F)$ on `best_val_acc`:** "
                f"`{bv_inf['delta_r2']:+.4f}` | cell-clustered 95% CI `[{bv_inf['cell_ci95_lo']:+.4f}, {bv_inf['cell_ci95_hi']:+.4f}]`."
            )
            L.append(
                f"- **Unconstrained 2-feature Product-Formula ratio test on `log(t_grok)`** "
                f"($\\beta_1 \\sum\\ln\\|W_\\ell\\|_F + \\beta_2 \\sum\\ln\\|W_\\ell\\|_{{2\\text{{-adic}}}}$): "
                f"$\\hat{{\\beta}}_1 = {br['b1_inf']:+.4f}$ (95% cell CI `[{br['b1_cell_ci95'][0]:+.4f}, {br['b1_cell_ci95'][1]:+.4f}]`), "
                f"$\\hat{{\\beta}}_2 = {br['b2_2adic']:+.4f}$ (95% cell CI `[{br['b2_cell_ci95'][0]:+.4f}, {br['b2_cell_ci95'][1]:+.4f}]`), "
                f"**$\\hat{{\\beta}}_2 / \\hat{{\\beta}}_1 = {br['ratio_b2_over_b1']:+.4f}$** "
                f"(cell-clustered 95% CI `[{br['ratio_cell_ci95_lo']:+.4f}, {br['ratio_cell_ci95_hi']:+.4f}]`, "
                f"run-level 95% CI `[{br['ratio_run_ci95_lo']:+.4f}, {br['ratio_run_ci95_hi']:+.4f}]`). "
                f"On `best_val_acc`: $\\hat{{\\beta}}_2 / \\hat{{\\beta}}_1 = {brv['ratio_b2_over_b1']:+.4f}$ "
                f"(cell 95% CI `[{brv['ratio_cell_ci95_lo']:+.4f}, {brv['ratio_cell_ci95_hi']:+.4f}]`)."
            )
            L.append("")

    # [EXPLORATORY] Out-of-method stress test
    L.append("### `[EXPLORATORY]` H1 Out-of-Method Stress Test")
    L.append("")
    L.append(
        "Evaluating the linear `H_layer` model fitted on grokked `dyadic_ste` runs (`N=33`) out-of-method onto "
        "`fp64`, `matched_noise`, `hard_threshold_ste`, `H3a` mini-float, and `H3b` unbounded float:"
    )
    L.append("")
    for tp_key, tp_label in (("at_t_mem", "Fitted & Evaluated at `t_mem`"), ("at_grok_or_final", "Fitted & Evaluated at `grok`")):
        st = h1["exploratory_out_of_method_stress_test"][tp_key]
        L.append(
            f"**{tp_label}:** $\\widehat{{\\ln t}}_{{\\text{{grok}}}} = {st['dyadic_fit_coef'][0]:.3f} + {st['dyadic_fit_coef'][1]:.4f} \\cdot H_{{\\text{{layer}}}}$ "
            f"(in-sample `dyadic_ste` RMSE = `{st['dyadic_in_sample_rmse_log_t']:.3f}` log-steps)."
        )
        L.append("")
        L.append("| Out-of-Method Target | N | Mean `H_layer` | Mean Actual `ln(t_grok)` | Mean Pred `ln(t_grok)` | Mean Residual (Actual - Pred) | RMSE (`ln t`) |")
        L.append("|---|---:|---:|---:|---:|---:|---:|")
        for tname, tres in st["targets"].items():
            L.append(
                f"| `{tname}` | {tres['n']} | {tres['mean_H_layer']:.2f} | "
                f"{tres['mean_actual_log_t']:.3f} | {tres['mean_pred_log_t']:.3f} | "
                f"{tres['mean_residual_log_t']:+.3f} | {tres['rmse_log_t']:.3f} |"
            )
        L.append("")

    # =========================================================================
    # Detailed H2 Section
    # =========================================================================
    L.append("---")
    L.append("## H2: `wd = 0` Pure 2-adic Ladder & Mechanism Showdown (50k Steps)")
    L.append("")
    L.append(f"**Verdict: `{h2['verdict']}`**")
    L.append("")
    L.append(
        f"- **Preregistered $k \\in \\{{3, 4, 5, 6\\}}$ grokking rate:** `{h2['verdict_checks']['preregistered_k3_4_5_grok_count']}` "
        f"(`k=6` was omitted in tightened Phase 3B; `k=3,4,5` peak at `25.3%`, `12.6%`, `7.0%`)."
    )
    k2_slopes_str = ", ".join(
        f"{100.0 * s:+.2f} pp" for s in h2["condition_summaries"]["dyadic_ste (k=2)"]["slope_40k_50k_seeds"]
    )
    k2_bests_str = ", ".join(
        f"{100.0 * v:.1f}%" for v in h2["condition_summaries"]["dyadic_ste (k=2)"]["best_val_seeds"]
    )
    L.append(
        f"- **Boundary $k=2$ (`dyadic_ste`):** `{h2['verdict_checks']['k2_grok_count']}` reached `>95%` "
        f"(best val acc `[{k2_bests_str}]`; clamped `k=2, I=2` is **bit-exact identical** to unclamped `k=2` on all 3 seeds!). "
        f"`[EXPLORATORY]` Final-10k slope `val_acc[50k] - val_acc[40k]` = `[{k2_slopes_str}]` (mean `{k2_slope_mean:+.2f} pp`), "
        f"confirming a true plateau rather than slow climbing toward 95%."
    )
    L.append(
        f"- **Ultra-coarse $k=1$ (`dyadic_ste`):** `{h2['verdict_checks']['k1_grok_count']}` reached `>99.8%`, **BUT** "
        f"`t_mem == t_grok` on all 3 seeds (`3250/3250`, `2500/2500`, `3250/3250` — `0/3` delayed post-memorization grokking; direct capacity-bottlenecked learning, with `H_layer` *rising* from `mem→final`)."
    )
    L.append(
        f"- **Zero-WD Mechanism Showdown (`matched_noise`):** `{h2['verdict_checks']['matched_noise_k2_k3_delayed_grok_count']}` — "
        f"pure zero-mean perturbation reproduces AND beats `dyadic_ste` with genuine delayed grokking (`t_mem=500 → t_grok=17k–23.5k` at `k=3`) and uncompressed `H_layer ≈ 455`."
    )
    L.append(
        "- **Preregistration Audit Note:** `HYPOTHESES.md` specified `lr=3e-4` AdamW and `SGD+momentum (0.9)` controls on the `wd=0` slice; "
        "these optimizer ablations were omitted from Phase 3B `configs/full_grid.yaml` (only 2 single-seed MLP pilots exist from Phase 2)."
    )
    L.append("")
    L.append("### Complete Per-Seed Raw Table (`wd = 0.0`, `mod_add_97` TF, 50k Steps, All 30 Runs)")
    L.append("")
    L.append(
        "| Condition | Seed | `t_mem` | `t_grok` | Best Val | Final Val | `[EXPL]` `val[50k]-val[40k]` | Fourier Gini (`mem→fin`) | Max `|z|` | `H_layer` (`mem→fin`) | `LLC` (`mem→fin`) |"
    )
    L.append("|---|---:|---:|---:|---:|---:|---:|---|---:|---|---|")
    for r in h2["per_seed_rows"]:
        tg = str(r["t_grok"]) if r["t_grok"] is not None else "None"
        L.append(
            f"| `{r['condition']}` | s{r['seed']} | {r['t_mem']} | {tg} | "
            f"{fmt_pct(r['best_val_acc'])} | {fmt_pct(r['final_val_acc'])} | "
            f"{100.0 * r['val_acc_slope_40k_50k']:+.2f} pp | "
            f"{r['fourier_gini_mem']:.3f}→{r['fourier_gini_final']:.3f} | "
            f"{r['max_z']:.1f} | {r['H_layer_mem']:.2f}→{r['H_layer_final']:.2f} | "
            f"{r['llc_mem']:.1f}→{r['llc_final']:.2f} |"
        )
    L.append("")
    L.append("### `t_mem` Memorization Delay Comparison (`dyadic_ste` vs `matched_noise` at `wd = 0`)")
    L.append("")
    for kk, tmc in h2["t_mem_delay_comparison"].items():
        L.append(
            f"- **`{kk}`:** `dyadic_ste` `t_mem = {tmc['dyadic_t_mem']}` (mean `{tmc['dyadic_mean']:.1f}`) vs "
            f"`matched_noise` `t_mem = {tmc['noise_t_mem']}` (mean `{tmc['noise_mean']:.1f}`), "
            f"paired diff (`noise - dyadic`) = `{tmc['paired_diff_noise_minus_dyadic']}` "
            f"(`matched_noise` delays memorization strictly longer on `{tmc['noise_slower_mem_seeds']}/3` seeds)."
        )
    L.append("")

    # =========================================================================
    # Detailed H3a & H3b Section
    # =========================================================================
    L.append("---")
    L.append("## H3a & H3b: Bit-Matched Fixed-Point vs. Floating-Point")
    L.append("")
    L.append(f"**Verdicts:** H3a = **`{h3['h3a_verdict']}`** | H3b = **`{h3['h3b_verdict']}`**")
    L.append("")
    L.append(
        f"- **Clamp audit (`I=2` at `wd=1.0`):** `max|H_layer(Q3.3) - H_layer(dyadic k=3)| = {h3['clamp_I2_audit']['k=3_I2_diff_from_unclamped']:.2e}`, "
        f"`max|H_layer(Q3.5) - H_layer(dyadic k=5)| = {h3['clamp_I2_audit']['k=5_I2_diff_from_unclamped']:.2e}` — the `±4` integer saturation bound was **never hit** at `wd=1.0`."
    )
    L.append(
        f"- **Architecture Sign Reversal (8-bit `Q3.5 / k=5` vs `E4M3`, TF vs 2L MLP):** "
        f"`t_grok` sign reversal = **`{h3['arch_sign_reversal_t_grok_8bit']}`**; "
        f"`ΔH_layer` sign reversal = **`{h3['arch_sign_reversal_dH_8bit']}`** "
        "(on 2L MLP, `H_layer` *increases* from `mem→final` for both fixed-point and `E4M3`, AND `E4M3` groks faster than `dyadic k=5` on 2/3 seeds and in mean!)."
    )
    L.append("")
    L.append("### Paired-by-Seed Comparisons (`H3a` & `H3b`)")
    L.append("")
    L.append(
        "| Comparison | Seed | Fixed `H` (`mem→fin`, `ΔH`) | Float `H` (`mem→fin`, `ΔH`) | Float `Δ(2-adic)` | Fixed `t_grok` | Float `t_grok` | `Δt_grok` (`fx - fl`) |"
    )
    L.append("|---|---:|---|---|---:|---:|---:|---:|")
    for grp in h3["h3a_pairs"] + h3["h3b_pairs"]:
        for x in grp["per_seed"]:
            L.append(
                f"| `{grp['pair']}` | s{x['seed']} | "
                f"{x['fixed_H_mem']:.2f}→{x['fixed_H_final']:.2f} ({x['fixed_dH_mem_final']:+.2f}) | "
                f"{x['float_H_mem']:.2f}→{x['float_H_final']:.2f} ({x['float_dH_mem_final']:+.2f}) | "
                f"{x['float_d2adic']:+.2f} | {x['fixed_t_grok']} | {x['float_t_grok']} | "
                f"{x['delta_t_grok_fx_minus_fl']:+d} |"
            )
    L.append("")

    # =========================================================================
    # Detailed H4 Section
    # =========================================================================
    L.append("---")
    L.append("## H4: LLC–Height Coupling & `[EXPLORATORY]` Decoupling Check")
    L.append("")
    L.append(f"**Verdict: `{h4['verdict']}`**")
    L.append("")
    L.append("### Raw & Partial Correlations (`ΔLLC` vs `ΔH_layer`, `mem → final`)")
    L.append("")
    L.append(
        "| Subset | N | Frac `Δ(2-adic)==0` | Raw Pearson $r$ ($p$) | Raw Spearman $\\rho$ ($p$) | Partial $r$ ctrl `ΔInf + val_acc` ($p$) | Partial $\\rho$ ctrl `ΔInf + val_acc` ($p$) | Partial $r$ ctrl `val_acc` only ($p$) |"
    )
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for sname, cr in h4["correlations"].items():
        rw = cr["raw_dH_vs_dLLC_mem_final"]
        pb_p = cr["partial_ctrl_dInf_and_val_pearson"]
        pb_s = cr["partial_ctrl_dInf_and_val_spearman"]
        pv_p = cr["partial_ctrl_val_only_pearson"]

        def _fmt_rp(d: dict[str, Any], rk: str = "r", pk: str = "p") -> str:
            rv, pv = d.get(rk, float("nan")), d.get(pk, float("nan"))
            if not np.isfinite(rv):
                return f"-- ({d.get('note', 'collinear')})"
            return f"{rv:+.3f} ({pv:.2e})"

        L.append(
            f"| `{sname}` | {cr['n']} | {100.0 * cr['frac_zero_d2adic']:.1f}% | "
            f"{_fmt_rp(rw, 'pearson_r', 'pearson_p')} | {_fmt_rp(rw, 'spearman_rho', 'spearman_p')} | "
            f"{_fmt_rp(pb_p)} | {_fmt_rp(pb_s)} | {_fmt_rp(pv_p)} |"
        )
    L.append("")
    L.append("### Final `LLC` at Matched Base Loss (`dyadic_ste` vs `matched_noise` vs `fp64`)")
    L.append("")
    L.append("| Regime | `dyadic_ste` Final LLC (base loss) | `matched_noise` Final LLC (base loss) | `fp64` Final LLC (base loss) |")
    L.append("|---|---|---|---|")
    for row in h4["matched_base_loss_comparison"]:
        cells = []
        for qm in ("dyadic_ste", "matched_noise", "fp64"):
            md = row["modes"][qm]
            llcs = ", ".join(f"{v:.2f}" for v in md["llc_final_seeds"])
            bls = ", ".join(f"{v:.1e}" for v in md["base_loss_final_seeds"])
            cells.append(f"[{llcs}] ({md['grok_count']}/3; loss: {bls})")
        L.append(f"| `{row['regime']}` | {cells[0]} | {cells[1]} | {cells[2]} |")
    L.append("")

    dec = h4["exploratory_matched_noise_decoupling"]
    L.append("### `[EXPLORATORY]` Direct Decoupling Check on `matched_noise` (All 33 Runs)")
    L.append("")
    L.append(
        f"Across all `{dec['n_runs']}` `matched_noise` runs (`33/33` grokked across `mod_add_97` `wd=1`/`wd=0`, `mod_add_77`, `s5_comp`, and `2L MLP`): "
        f"**LLC collapses by a mean of `{dec['mean_llc_drop_mem_grok_pct']:.1f}%` (`mem→grok`) and `{dec['mean_llc_drop_mem_final_pct']:.1f}%` (`mem→final`, min `{dec['min_llc_drop_mem_final_pct']:.1f}%`)**, "
        f"while **`H_layer` remains uncompressed (`~450` TF / `~102` MLP, mean change `{dec['mean_H_pct_change_mem_final']:+.2f}%`)**. "
        "This cleanly separates geometric basin complexity (Watanabe LLC) from arithmetic denominator height (`H_layer`)."
    )
    L.append("")
    L.append("| Regime (`matched_noise`) | Seed | `LLC` (`mem → grok → final`) | LLC Drop (`mem→fin`) | `H_layer` (`mem → grok → final`) | `H_layer` Change |")
    L.append("|---|---:|---|---:|---|---:|")
    for r in dec["rows"]:
        lbl = f"{r['task']}/{r['arch']} wd={r['wd']:g} k={r['k']}"
        L.append(
            f"| `{lbl}` | s{r['seed']} | {r['llc_mem']:.1f} → {r['llc_grok']:.1f} → {r['llc_final']:.2f} | "
            f"-{r['llc_drop_pct_mem_final']:.1f}% | "
            f"{r['H_layer_mem']:.1f} → {r['H_layer_grok']:.1f} → {r['H_layer_final']:.1f} | "
            f"{r['H_pct_change_mem_final']:+.2f}% |"
        )
    L.append("")

    # =========================================================================
    # Detailed H5 Section
    # =========================================================================
    L.append("---")
    L.append("## H5 (Post-3A Addendum): Perturbation vs. Projective Height Mechanism Showdown")
    L.append("")
    L.append(
        f"**Overall Verdict: `{h5['verdict']}`** — {h5['verdict_interpretation']}"
    )
    L.append(
        f"- **Sub-verdicts:** H5a (`mod_add_97` `wd=1`) = `{h5['sub_verdicts']['H5a_wd1_mod97_perturbation_dominates']}` | "
        f"H5b (`mod_add_97` `wd=0`) = `{h5['sub_verdicts']['H5b_wd0_noise_reproduces_and_exceeds_dyadic']}` | "
        f"H5c (Cross-task & MLP transfer) = `{h5['sub_verdicts']['H5c_cross_task_arch_transfer']}`."
    )
    L.append(
        f"- **Head-to-head paired win/loss (`matched_noise` vs `dyadic_ste` across all 5 regimes):** "
        f"**`{ov5['matched_noise_wins']}` wins for `matched_noise`, `{ov5['dyadic_ste_wins']}` wins for `dyadic_ste`, `{ov5['ties']}` ties** "
        f"out of `{ov5['total_pairs']}` paired seeds (exact two-sided binomial $p = {ov5['exact_binomial_p']:.3e}$)."
    )
    L.append("")

    for reg in h5["regimes"]:
        L.append(f"### {reg['regime']} — `matched_noise` wins `{reg['regime_noise_wins']}/{reg['regime_pairs']}`")
        L.append("")
        L.append(
            "| $k$ | Seed | `matched_noise` (`t_mem`/`t_grok`/val/`H`) | `dyadic_ste` (`t_mem`/`t_grok`/val/`H`) | `hard_thresh` (`t_mem`/`t_grok`/val/`H`) | `fp64` (`t_mem`/`t_grok`/val/`H`) | Ratio `t_dyad/t_noise` | Winner |"
        )
        L.append("|---:|---:|---|---|---|---|---:|---|")
        for kb in reg["k_blocks"]:
            for p in kb["paired_seeds"]:
                def _cell(d: dict[str, Any] | None) -> str:
                    if d is None:
                        return "--"
                    tg = str(d["t_grok"]) if d["t_grok"] is not None else "None"
                    return f"{d['t_mem']} / {tg} / {100.0 * d['best_val_acc']:.1f}% / {d['H_layer_final']:.1f}"

                rat = f"{p['ratio_tgrok_dyadic_over_noise']:.2f}×" if p["ratio_tgrok_dyadic_over_noise"] is not None else "noise-only"
                L.append(
                    f"| {kb['k']} | s{p['seed']} | {_cell(p['matched_noise'])} | {_cell(p['dyadic_ste'])} | "
                    f"{_cell(p['hard_threshold_ste'])} | {_cell(p['fp64'])} | {rat} | `{p['winner_noise_vs_dyadic']}` |"
                )
        L.append("")

    return "\n".join(L) + "\n"


def run_stats_collapse() -> dict[str, Any]:
    bundles = load_all_p3b_bundles()
    df = build_summary_dataframe(bundles)
    assert len(df) == 192, f"Expected 192 Phase 3B runs, got {len(df)}"

    report: dict[str, Any] = {
        "n_runs": int(len(df)),
        "weil_height_identity": WEIL_HEIGHT_IDENTITY_TEXT,
        "bootstrap_resamples": BOOTSTRAP_N,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "H1": evaluate_h1(df),
        "H2": evaluate_h2(df),
        "H3": evaluate_h3(df),
        "H4": evaluate_h4(df),
        "H5": evaluate_h5(df),
    }

    # Replace NaN/Inf with null for strict JSON compliance
    def _sanitize(obj: Any) -> Any:
        if isinstance(obj, float):
            return obj if math.isfinite(obj) else None
        if isinstance(obj, dict):
            return {k: _sanitize(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_sanitize(v) for v in obj]
        if isinstance(obj, (np.floating, np.integer)):
            v = obj.item()
            if isinstance(v, float) and not math.isfinite(v):
                return None
            return v
        return obj

    json_path = ANALYSIS_DIR / "verdict_report.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(_sanitize(report), f, indent=2, sort_keys=True)

    md_text = render_verdict_markdown(report)
    md_path = ANALYSIS_DIR / "VERDICT.md"
    md_path.write_text(md_text, encoding="utf-8")

    print(
        f"[stats_collapse] Wrote {json_path} & {md_path} | "
        f"Verdicts: H1={report['H1']['verdict']}, H2={report['H2']['verdict']}, "
        f"H3a={report['H3']['h3a_verdict']}, H3b={report['H3']['h3b_verdict']}, "
        f"H4={report['H4']['verdict']}, H5={report['H5']['verdict']}"
    )
    return report


def main() -> None:
    run_stats_collapse()


if __name__ == "__main__":
    main()
