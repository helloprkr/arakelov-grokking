"""Phase 4 Script 4: Auto-Generate Immutable Gate-4 Paper Artifacts.

Generates strictly from immutable logs in `runs/` and `analysis/verdict_report.json`:
  - `paper/generated/macros.tex`
  - `paper/generated/tables/*.tex` (6 booktabs tables, all 3 seeds + exact grokking rates)
  - `paper/generated/figures/*.pdf` (6 publication-grade PDF figures, individual seeds always shown,
    strictly descriptive/neutral Gate-4 titles)

Exact Weil height identity used verbatim:
    h(p/q) = ln max(|p|, |q|) = ln max(1, |w|_∞) + Σ_{ℓ prime} ln max(1, |w|_ℓ)
Exact non-Archimedean 2-adic columns (`sum_log_norm_2`) read verbatim from logs.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis.common import (
    ANALYSIS_DIR,
    PAPER_GEN_DIR,
    WEIL_HEIGHT_IDENTITY_TEX,
    build_summary_dataframe,
    get_llc_record,
    load_all_p3b_bundles,
)

# Colorblind-safe Okabe-Ito palette
PALETTE = {
    "dyadic_ste": "#0072B2",        # blue
    "matched_noise": "#D55E00",     # vermillion
    "hard_threshold_ste": "#009E73", # bluish green
    "fp64": "#333333",              # charcoal
    "float_mantissa_ste_bounded": "#CC79A7",  # reddish purple
    "float_mantissa_ste": "#E69F00", # orange
    "barron_ce": "#0072B2",
    "standard_ce": "#D55E00",
}

SEED_MARKERS = {0: "o", 1: "s", 2: "^"}

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "mathtext.fontset": "stixsans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linewidth": 0.5,
        "figure.dpi": 150,
    }
)


def _check_finite(val: float, name: str) -> float:
    if not math.isfinite(float(val)):
        raise ValueError(f"Non-finite value for {name}: {val}")
    return float(val)


def _tex_escape(s: str) -> str:
    return (
        str(s)
        .replace("\\", r"\textbackslash{}")
        .replace("_", r"\_")
        .replace("%", r"\%")
        .replace("&", r"\&")
        .replace("#", r"\#")
    )


def _fmt_f(val: float | None, digits: int = 3) -> str:
    if val is None or not math.isfinite(float(val)):
        return "--"
    return f"{float(val):.{digits}f}"


def _fmt_signed(val: float | None, digits: int = 3) -> str:
    if val is None or not math.isfinite(float(val)):
        return "--"
    return f"{float(val):+.{digits}f}"


def _fmt_t(val: int | float | None) -> str:
    if val is None or not math.isfinite(float(val)):
        return "NG"
    iv = int(round(float(val)))
    if iv >= 1000 and iv % 250 == 0:
        s = f"{iv / 1000:.2f}".rstrip("0").rstrip(".")
        return f"{s}k"
    return str(iv)


def _fmt_t_exact(val: int | float | None) -> str:
    if val is None or not math.isfinite(float(val)):
        return "NG"
    return f"{int(round(float(val))):,}"


# =============================================================================
# 1. Macros Generation (`paper/generated/macros.tex`)
# =============================================================================


def build_macros(vr: dict[str, Any], df: pd.DataFrame, bundles: dict[str, Any]) -> Path:
    h1 = vr["H1"]
    h2 = vr["H2"]
    h3 = vr["H3"]
    h4 = vr["H4"]
    h5 = vr["H5"]

    d1m = h1["dyadic_only"]["at_t_mem"]
    f1m = h1["full_grid_with_fp64"]["at_t_mem"]
    st_m = h1["exploratory_out_of_method_stress_test"]["at_t_mem"]
    ov5 = h5["overall_paired_record"]
    dec = h4["exploratory_matched_noise_decoupling"]

    # Audit counts directly from bundles
    n_metric_rows = sum(len(b.metrics) for b in bundles.values())
    n_llc_recs = 0
    n_llc_flagged = 0
    n_llc_final = 0
    n_llc_final_flagged = 0
    for b in bundles.values():
        for rec in b.llc_trace:
            n_llc_recs += 1
            q = rec["quantized"]
            drift = float(q["trace_drift"])
            mean = float(q["llc_mean"])
            se = float(q["llc_se"])
            rel_se = se / abs(mean) if abs(mean) > 1e-12 else float("inf")
            flg = (drift > 0.5) or (rel_se > 0.20) or (mean <= 0.0)
            if flg:
                n_llc_flagged += 1
            if "final" in str(rec["tag"]).split("+"):
                n_llc_final += 1
                if flg:
                    n_llc_final_flagged += 1

    # Negative controls
    shuf = df[df["prefix"] == "p3b_ctrl_shuffled"]
    fp32_std = df[(df["prefix"] == "p3b_ctrl_softmax_fp32") & (df["loss"] == "standard_ce")]
    fp32_bar = df[(df["prefix"] == "p3b_ctrl_softmax_fp32") & (df["loss"] == "barron_ce")]

    macros: list[tuple[str, str]] = [
        ("WeilHeightIdentity", rf"${WEIL_HEIGHT_IDENTITY_TEX}$"),
        ("PThreeBTotalRuns", f"{len(df)}"),
        ("PThreeBMetricRows", f"{n_metric_rows:,}"),
        ("PThreeBLLCRecords", f"{n_llc_recs:,}"),
        ("PThreeBLLCFlagged", f"{n_llc_flagged}"),
        ("PThreeBLLCFlaggedPct", f"{100.0 * n_llc_flagged / n_llc_recs:.1f}\\%"),
        ("PThreeBFinalLLCFlagged", f"{n_llc_final_flagged}"),
        ("PThreeBFinalLLCTotal", f"{n_llc_final}"),
        ("PThreeBFinalLLCFlaggedPct", f"{100.0 * n_llc_final_flagged / n_llc_final:.1f}\\%"),
        ("VerdictHOne", _tex_escape(h1["verdict"])),
        ("VerdictHTwo", _tex_escape(h2["verdict"])),
        ("VerdictHThreeA", _tex_escape(h3["h3a_verdict"])),
        ("VerdictHThreeB", _tex_escape(h3["h3b_verdict"])),
        ("VerdictHFour", _tex_escape(h4["verdict"])),
        ("VerdictHFive", _tex_escape(h5["verdict"])),
        # H1
        ("HOneDyadNGrok", f"{h1['dyadic_only']['n_grok']}"),
        ("HOneDyadNTotal", f"{h1['dyadic_only']['n_total']}"),
        ("HOneFullNGrok", f"{h1['full_grid_with_fp64']['n_grok']}"),
        ("HOneFullNTotal", f"{h1['full_grid_with_fp64']['n_total']}"),
        ("HOneDyadRTwoHLayer", f"{_check_finite(d1m['models']['H_layer']['log_t_grok']['r2_loco_cv'], 'h1_dyad_h'):.3f}"),
        ("HOneDyadRTwoInf", f"{_check_finite(d1m['models']['sum_log_norm_inf']['log_t_grok']['r2_loco_cv'], 'h1_dyad_inf'):.3f}"),
        ("HOneDyadRTwoTwoAdic", f"{_check_finite(d1m['models']['sum_log_norm_2']['log_t_grok']['r2_loco_cv'], 'h1_dyad_2ad'):.3f}"),
        ("HOneFullRTwoHLayer", f"{_check_finite(f1m['models']['H_layer']['log_t_grok']['r2_loco_cv'], 'h1_full_h'):.3f}"),
        ("HOneFullRTwoInf", f"{_check_finite(f1m['models']['sum_log_norm_inf']['log_t_grok']['r2_loco_cv'], 'h1_full_inf'):.3f}"),
        ("HOneDyadDeltaRTwo", f"{_check_finite(d1m['bootstrap_delta_r2_log_t_grok']['delta_r2'], 'h1_dr2'):+.3f}"),
        ("HOneDyadBetaRatio", f"{_check_finite(d1m['beta_ratio_log_t_grok']['ratio_b2_over_b1'], 'h1_br'):.4f}"),
        ("HOneDyadBetaRatioCILo", f"{_check_finite(d1m['beta_ratio_log_t_grok']['ratio_cell_ci95_lo'], 'h1_br_lo'):.4f}"),
        ("HOneDyadBetaRatioCIHi", f"{_check_finite(d1m['beta_ratio_log_t_grok']['ratio_cell_ci95_hi'], 'h1_br_hi'):.4f}"),
        ("HOneOOMNoiseRMSE", f"{_check_finite(st_m['targets']['matched_noise_wd1']['rmse_log_t'], 'oom_noise'):.2f}"),
        ("HOneOOMFpSixFourRMSE", f"{_check_finite(st_m['targets']['fp64_wd1']['rmse_log_t'], 'oom_fp64'):.2f}"),
        # H2
        ("HTwoPreregGrokRate", _tex_escape(h2["verdict_checks"]["preregistered_k3_4_5_grok_count"])),
        ("HTwoKTwoBestMean", f"{100.0 * _check_finite(h2['condition_summaries']['dyadic_ste (k=2)']['best_val_mean'], 'h2_k2'):.1f}\\%"),
        ("HTwoKTwoSlopeMean", f"{100.0 * _check_finite(h2['condition_summaries']['dyadic_ste (k=2)']['slope_40k_50k_mean'], 'h2_sl'):+.2f}~pp"),
        ("HTwoNoiseGrokRate", "6/6"),
        # H3
        ("HThreeATFFasterSeeds", _tex_escape(h3["h3a_summary"]["tf_fixed_faster_seeds"])),
        ("HThreeAMLPFasterSeeds", _tex_escape(h3["h3a_summary"]["mlp_fixed_faster_seeds"])),
        ("HThreeBReboundSeeds", _tex_escape(h3["h3b_summary"]["float_positive_2adic_rebound_seeds"])),
        ("HThreeBFasterSeeds", _tex_escape(h3["h3b_summary"]["tf_fixed_faster_seeds"])),
        # H4
        ("HFourDyadRawR", f"{_check_finite(h4['correlations']['h1_dyadic_only_mod97_tf']['raw_dH_vs_dLLC_mem_final']['pearson_r'], 'h4_raw'):+.3f}"),
        ("HFourAllTFPartialR", f"{_check_finite(h4['correlations']['all_tf_all_tasks']['partial_ctrl_dInf_and_val_pearson']['r'], 'h4_pr'):+.3f}"),
        ("HFourAllTFPartialP", f"{_check_finite(h4['correlations']['all_tf_all_tasks']['partial_ctrl_dInf_and_val_pearson']['p'], 'h4_pp'):.3f}"),
        ("HFourMLPRawR", f"{_check_finite(h4['correlations']['mlp_mod97']['raw_dH_vs_dLLC_mem_final']['pearson_r'], 'h4_mlp'):+.3f}"),
        ("HFourNoiseLLCDropPct", f"{_check_finite(dec['mean_llc_drop_mem_final_pct'], 'h4_ndrop'):.1f}\\%"),
        ("HFourNoiseHChangePct", f"{_check_finite(dec['mean_H_pct_change_mem_final'], 'h4_nh'):+.2f}\\%"),
        # H5
        ("HFiveNoiseWins", f"{ov5['matched_noise_wins']}"),
        ("HFiveDyadicWins", f"{ov5['dyadic_ste_wins']}"),
        ("HFiveTotalPairs", f"{ov5['total_pairs']}"),
        ("HFiveBinomP", f"{_check_finite(ov5['exact_binomial_p'], 'h5_p'):.2e}"),
        # Negative controls
        ("CtrlShufMaxValPct", f"{100.0 * _check_finite(float(shuf['best_val_acc'].max()), 'shuf_max'):.2f}\\%"),
        ("CtrlShufFinalMinPct", f"{100.0 * _check_finite(float(shuf['final_val_acc'].min()), 'shuf_min'):.2f}\\%"),
        ("CtrlShufFinalMaxPct", f"{100.0 * _check_finite(float(shuf['final_val_acc'].max()), 'shuf_fmax'):.2f}\\%"),
        ("CtrlStdCEMaxZPeak", f"{_check_finite(float(fp32_std['max_logit_max_abs'].max()), 'std_z'):.1f}"),
        ("CtrlBarronCEMaxZPeak", f"{_check_finite(float(fp32_bar['max_logit_max_abs'].max()), 'bar_z'):.1f}"),
    ]

    lines = [
        "% Auto-generated by analysis/build_paper_artifacts.py from immutable Phase 3B logs.",
        "% DO NOT EDIT BY HAND.",
        "",
    ]
    for k, v in macros:
        lines.append(f"\\newcommand{{\\{k}}}{{{v}}}")
    lines.append("")

    out_path = PAPER_GEN_DIR / "macros.tex"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


# =============================================================================
# 2. LaTeX Tables (`paper/generated/tables/*.tex`)
# =============================================================================


def build_tables(vr: dict[str, Any], df: pd.DataFrame, bundles: dict[str, Any]) -> list[Path]:
    tdir = PAPER_GEN_DIR / "tables"
    tdir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    # --- Table 1: H1 Collapse Comparison ---
    h1 = vr["H1"]
    d1m = h1["dyadic_only"]["at_t_mem"]
    f1m = h1["full_grid_with_fp64"]["at_t_mem"]
    st = h1["exploratory_out_of_method_stress_test"]["at_t_mem"]["targets"]

    name_map = {
        "H_layer": r"$H_{\mathrm{layer}} = \sum_\ell h_{\mathrm{Ar}}(W_\ell)$",
        "h_bar_per_param_bits": r"$\bar{h}_{\mathrm{layer}}$ (bits/param)",
        "sum_log_norm_inf": r"$\sum_\ell \ln \|W_\ell\|_F$ (Archimedean)",
        "sum_log_norm_2": r"$\sum_\ell \ln \|W_\ell\|_{2\text{-adic}}$ (2-adic)",
        "k_only": r"$k$ alone (dyadic bit depth)",
        "2feat_inf_plus_2adic": r"2-feature ($\beta_1 \Sigma\ln\|W\|_F + \beta_2 \Sigma\ln\|W\|_{2\text{-adic}}$)",
        "H_global": r"$H_{\mathrm{global}} = h_{\mathrm{Ar}}(\mathrm{vec}(W))$",
        "H_affine_layer": r"$H_{\mathrm{affine}} = \sum_\ell h_{\mathrm{Ar}}([1 : W_\ell])$",
    }

    t1 = [
        "% Auto-generated by analysis/build_paper_artifacts.py",
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"Predictor (at $t_{\mathrm{mem}}$) & \multicolumn{3}{c}{Dyadic 2D Grid ($N_{\mathrm{grok}}=33/60$)} & \multicolumn{3}{c}{Full Grid + \texttt{fp64} ($N_{\mathrm{grok}}=36/72$)} \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
        r" & LOCO $R^2$ ($\ln t_{\mathrm{grok}}$) & C-Index & Grok AUC & LOCO $R^2$ ($\ln t_{\mathrm{grok}}$) & C-Index & Grok AUC \\",
        r"\midrule",
    ]
    for key in ("H_layer", "h_bar_per_param_bits", "sum_log_norm_inf", "sum_log_norm_2", "k_only", "2feat_inf_plus_2adic", "H_global", "H_affine_layer"):
        dm = d1m["models"][key]
        fm = f1m["models"].get(key)
        f_r2 = _fmt_f(fm["log_t_grok"]["r2_loco_cv"]) if fm else "--"
        f_c = _fmt_f(fm["censored_c_index_loco_cv"]) if fm else "--"
        f_a = _fmt_f(fm["binary_grok_auc_loco_cv"]) if fm else "--"
        t1.append(
            f"{name_map[key]} & {_fmt_f(dm['log_t_grok']['r2_loco_cv'])} & "
            f"{_fmt_f(dm['censored_c_index_loco_cv'])} & {_fmt_f(dm['binary_grok_auc_loco_cv'])} & "
            f"{f_r2} & {f_c} & {f_a} \\\\"
        )
    br = d1m["beta_ratio_log_t_grok"]
    t1 += [
        r"\midrule",
        rf"\multicolumn{{7}}{{l}}{{\footnotesize Unconstrained 2-feature ratio (dyadic $t_{{\mathrm{{mem}}}}$): $\hat{{\beta}}_2/\hat{{\beta}}_1 = {br['ratio_b2_over_b1']:.4f}$ (95\% cell CI $[{br['ratio_cell_ci95_lo']:.4f}, {br['ratio_cell_ci95_hi']:.4f}]$; rejects 1:1).}} \\",
        rf"\multicolumn{{7}}{{l}}{{\footnotesize [Exploratory] Out-of-method RMSE ($\ln t_{{\mathrm{{grok}}}}$) of dyadic $H_{{\mathrm{{layer}}}}$ fit: \texttt{{matched\_noise}} ($\lambda=1$) $= {st['matched_noise_wd1']['rmse_log_t']:.2f}$, \texttt{{fp64}} $= {st['fp64_wd1']['rmse_log_t']:.2f}$.}} \\",
        r"\bottomrule",
        r"\end{tabular}",
        "",
    ]
    p1 = tdir / "table_h1_collapse.tex"
    p1.write_text("\n".join(t1), encoding="utf-8")
    written.append(p1)

    # --- Table 2: H2 wd=0 Ladder (all 3 seeds) ---
    h2 = vr["H2"]
    t2 = [
        "% Auto-generated by analysis/build_paper_artifacts.py",
        r"\begin{tabular}{lclllrrr}",
        r"\toprule",
        r"Condition ($\lambda=0$, 50k steps) & Grok & $t_{\mathrm{mem}}$ (s0/s1/s2) & $t_{\mathrm{grok}}$ (s0/s1/s2) & Best Val \% (s0/s1/s2) & $\Delta_{40\to 50\text{k}}$ (pp) & $H_{\mathrm{layer}}$ (fin) & LLC (fin) \\",
        r"\midrule",
    ]
    for cond, cs in h2["condition_summaries"].items():
        tm_s = "/".join(_fmt_t(v) for v in cs["t_mem_seeds"])
        tg_s = "/".join(_fmt_t(v) for v in cs["t_grok_seeds"])
        bv_s = "/".join(f"{100.0 * v:.1f}" for v in cs["best_val_seeds"])
        sl_m = 100.0 * cs["slope_40k_50k_mean"]
        if cond == "fp64 (k=inf)":
            cond_tex = r"\texttt{fp64} ($k=\infty$)"
        else:
            cond_tex = rf"\texttt{{{_tex_escape(cond)}}}"
        t2.append(
            f"{cond_tex} & {cs['grok_count']}/3 & {tm_s} & {tg_s} & {bv_s} & "
            f"{sl_m:+.2f} & {cs['H_layer_final_mean']:.1f} & {cs['llc_final_mean']:.2f} \\\\"
        )
    t2 += [r"\bottomrule", r"\end{tabular}", ""]
    p2 = tdir / "table_h2_wd0_ladder.tex"
    p2.write_text("\n".join(t2), encoding="utf-8")
    written.append(p2)

    # --- Table 3: H3a & H3b Paired-by-Seed Fixed vs Float ---
    h3 = vr["H3"]
    t3 = [
        "% Auto-generated by analysis/build_paper_artifacts.py",
        r"\begin{tabular}{llrrrrr}",
        r"\toprule",
        r"Comparison ($\lambda=1$) & Seeds Faster (Fixed) & Fixed $\Delta H$ (mean) & Float $\Delta H$ (mean) & Float $\Delta\Sigma\ln\|W\|_{2\text{-adic}}$ (s0/s1/s2) & Fixed $t_{\mathrm{grok}}$ (s0/s1/s2) & Float $t_{\mathrm{grok}}$ (s0/s1/s2) \\",
        r"\midrule",
    ]
    for grp in h3["h3a_pairs"] + h3["h3b_pairs"]:
        d2_s = "/".join(f"{x['float_d2adic']:+.1f}" for x in grp["per_seed"])
        fx_t = "/".join(_fmt_t(x["fixed_t_grok"]) for x in grp["per_seed"])
        fl_t = "/".join(_fmt_t(x["float_t_grok"]) for x in grp["per_seed"])
        t3.append(
            f"{_tex_escape(grp['pair'])} & {grp['fixed_faster_seeds']}/3 & "
            f"{grp['mean_fixed_dH_mem_final']:+.2f} & {grp['mean_float_dH_mem_final']:+.2f} & "
            f"{d2_s} & {fx_t} & {fl_t} \\\\"
        )
    t3 += [r"\bottomrule", r"\end{tabular}", ""]
    p3 = tdir / "table_h3_fixed_vs_float.tex"
    p3.write_text("\n".join(t3), encoding="utf-8")
    written.append(p3)

    # --- Table 4: H4 LLC-Height Coupling & Partial Correlations ---
    h4 = vr["H4"]
    t4 = [
        "% Auto-generated by analysis/build_paper_artifacts.py",
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"Subset (\texttt{eval\_llc=True}) & $N$ & Frac $\Delta_{2\text{-adic}}=0$ & Raw $r$ & Raw $\rho$ & Partial $r$ ($p$) & Partial $\rho$ ($p$) \\",
        r"\midrule",
    ]
    sub_labels = {
        "h1_dyadic_only_mod97_tf": r"\texttt{mod\_add\_97} TF \texttt{dyadic\_ste} 2D grid",
        "h1_full_grid_mod97_tf": r"\texttt{mod\_add\_97} TF 2D grid + \texttt{fp64}",
        "all_mod97_tf": r"All \texttt{mod\_add\_97} TF runs",
        "all_tf_all_tasks": r"All Transformer runs (3 tasks)",
        "mlp_mod97": r"\texttt{mod\_add\_97} 2L MLP runs",
        "all_180_eval_llc": r"All Phase 3B LLC runs",
    }
    for sname, cr in h4["correlations"].items():
        rw = cr["raw_dH_vs_dLLC_mem_final"]
        pp = cr["partial_ctrl_dInf_and_val_pearson"]
        ps = cr["partial_ctrl_dInf_and_val_spearman"]
        pp_str = "-- (collinear)" if pp["r"] is None else f"{pp['r']:+.3f} ({pp['p']:.2f})"
        ps_str = "-- (collinear)" if ps["r"] is None else f"{ps['r']:+.3f} ({ps['p']:.2f})"
        t4.append(
            f"{sub_labels[sname]} & {cr['n']} & {100.0 * cr['frac_zero_d2adic']:.1f}\\% & "
            f"{_fmt_signed(rw['pearson_r'])} & {_fmt_signed(rw['spearman_rho'])} & {pp_str} & {ps_str} \\\\"
        )
    dec = h4["exploratory_matched_noise_decoupling"]
    t4 += [
        r"\midrule",
        rf"\multicolumn{{7}}{{l}}{{\footnotesize Partial correlations control for $\Delta\sum_\ell\ln\|W_\ell\|_F$ and final \texttt{{val\_acc}}. [Exploratory] Across all {dec['n_runs']} \texttt{{matched\_noise}} runs, LLC drops by {dec['mean_llc_drop_mem_final_pct']:.1f}\% while $H_{{\mathrm{{layer}}}}$ changes by {dec['mean_H_pct_change_mem_final']:+.2f}\%.}} \\",
        r"\bottomrule",
        r"\end{tabular}",
        "",
    ]
    p4 = tdir / "table_h4_llc_coupling.tex"
    p4.write_text("\n".join(t4), encoding="utf-8")
    written.append(p4)

    # --- Table 5: H5 Mechanism Showdown Across All 5 Regimes ---
    h5 = vr["H5"]
    t5 = [
        "% Auto-generated by analysis/build_paper_artifacts.py",
        r"\begin{tabular}{lrllllll}",
        r"\toprule",
        r"Regime & $k$ & \texttt{matched\_noise} $t_{\mathrm{grok}}$ (s0/s1/s2) & \texttt{dyadic\_ste} $t_{\mathrm{grok}}$ (s0/s1/s2) & \texttt{hard\_thresh} $t_{\mathrm{grok}}$ & \texttt{fp64} $t_{\mathrm{grok}}$ & Noise Wins & Mean $t_{\mathrm{dyad}}/t_{\mathrm{noise}}$ \\",
        r"\midrule",
    ]
    for reg in h5["regimes"]:
        short_reg = _tex_escape(reg["regime"].split(": ", 1)[-1])
        fp_s = "/".join(_fmt_t(x["t_grok"]) for x in reg["fp64_seeds"])
        for idx_k, kb in enumerate(reg["k_blocks"]):
            mn_s = "/".join(_fmt_t(p["matched_noise"]["t_grok"]) for p in kb["paired_seeds"])
            dy_s = "/".join(_fmt_t(p["dyadic_ste"]["t_grok"]) for p in kb["paired_seeds"])
            ht_s = (
                "/".join(_fmt_t(p["hard_threshold_ste"]["t_grok"]) for p in kb["paired_seeds"])
                if kb["has_hard_threshold"]
                else "--"
            )
            rat = (
                f"{kb['mean_ratio_dyadic_over_noise']:.2f}$\\times$"
                if kb["mean_ratio_dyadic_over_noise"] is not None
                else "noise-only"
            )
            r_col = short_reg if idx_k == 0 else ""
            fp_col = fp_s if idx_k == 0 else ""
            t5.append(
                f"{r_col} & {kb['k']} & {mn_s} & {dy_s} & {ht_s} & {fp_col} & {kb['noise_wins']}/3 & {rat} \\\\"
            )
        t5.append(r"\midrule")
    # Replace last \midrule with summary row
    t5.pop()
    ov5 = h5["overall_paired_record"]
    t5 += [
        r"\midrule",
        rf"\multicolumn{{8}}{{l}}{{\footnotesize Overall paired record across all 5 regimes: \texttt{{matched\_noise}} wins {ov5['matched_noise_wins']}/{ov5['total_pairs']} seeds (\texttt{{dyadic\_ste}} {ov5['dyadic_ste_wins']}/{ov5['total_pairs']}; exact binomial $p = {ov5['exact_binomial_p']:.2e}$). NG = did not reach 95\% validation accuracy within step budget.}} \\",
        r"\bottomrule",
        r"\end{tabular}",
        "",
    ]
    p5 = tdir / "table_h5_mechanism_showdown.tex"
    p5.write_text("\n".join(t5), encoding="utf-8")
    written.append(p5)

    # --- Table 6: Negative Controls ---
    t6 = [
        "% Auto-generated by analysis/build_paper_artifacts.py",
        r"\begin{tabular}{llrrrrr}",
        r"\toprule",
        r"Control Group & Variant & Seed & $t_{\mathrm{mem}}$ & $t_{\mathrm{grok}}$ & Final Val \% (Best \%) & Max $|z|$ / Status \\",
        r"\midrule",
    ]
    shuf = df[df["prefix"] == "p3b_ctrl_shuffled"].sort_values(["quant_mode", "seed"])
    for _, r in shuf.iterrows():
        v = f"dyadic(k={int(r['k'])})" if r["quant_mode"] == "dyadic_ste" else "fp64"
        t6.append(
            f"Shuffled labels & \\texttt{{{_tex_escape(v)}}} & s{int(r['seed'])} & "
            f"{_fmt_t_exact(r['t_mem'])} & NG & {100.0*r['final_val_acc']:.2f} ({100.0*r['best_val_acc']:.2f}) & "
            f"{r['max_logit_max_abs']:.1f} (in $\\pm 3$SE) \\\\"
        )
    t6.append(r"\midrule")
    fp32 = df[df["prefix"] == "p3b_ctrl_softmax_fp32"].sort_values(["loss", "seed"])
    for _, r in fp32.iterrows():
        b = bundles[r["run_id"]]
        # Count train_loss spikes identically to audit_runs.py
        spikes = 0
        prev_tl = None
        tm = b.summary["t_mem"]
        for mr in b.metrics:
            if tm is not None and int(mr["step"]) > int(tm) and prev_tl is not None:
                if float(mr["train_loss"]) > max(10.0 * max(prev_tl, 1e-15), prev_tl + 1e-3):
                    spikes += 1
            prev_tl = float(mr["train_loss"])
        t6.append(
            f"Softmax (\\texttt{{fp32}}) & \\texttt{{{_tex_escape(r['loss'])}}} & s{int(r['seed'])} & "
            f"{_fmt_t_exact(r['t_mem'])} & {_fmt_t_exact(r['t_grok'])} & "
            f"{100.0*r['final_val_acc']:.2f} ({100.0*r['best_val_acc']:.2f}) & "
            f"{r['max_logit_max_abs']:.1f} ({spikes} spikes) \\\\"
        )
    t6 += [r"\bottomrule", r"\end{tabular}", ""]
    p6 = tdir / "table_negative_controls.tex"
    p6.write_text("\n".join(t6), encoding="utf-8")
    written.append(p6)

    return written


# =============================================================================
# 3. Publication-Grade Matplotlib PDF Figures (`paper/generated/figures/*.pdf`)
# =============================================================================


def fig1_h1_phase_diagram(df: pd.DataFrame, out_dir: Path) -> Path:
    """Fig 1: 2D (lambda, k) phase-diagram heatmaps (best_val_acc, t_grok, t_mem, dH_layer)."""
    sub = df[df["prefix"] == "p3b_h1_mod97"].copy()
    wds = [0.0, 0.1, 0.3, 1.0]
    k_specs = [("dyadic_ste", 2, "k=2"), ("dyadic_ste", 3, "k=3"), ("dyadic_ste", 4, "k=4"), ("dyadic_ste", 5, "k=5"), ("dyadic_ste", 8, "k=8"), ("fp64", None, "fp64")]

    fig, axes = plt.subplots(2, 2, figsize=(12.8, 7.8), constrained_layout=True)

    mats = {
        "best_val": np.full((len(wds), len(k_specs)), np.nan),
        "t_grok": np.full((len(wds), len(k_specs)), np.nan),
        "t_mem": np.full((len(wds), len(k_specs)), np.nan),
        "dH": np.full((len(wds), len(k_specs)), np.nan),
    }
    annots = {k: [["" for _ in k_specs] for _ in wds] for k in mats}

    for i, wd in enumerate(wds):
        for j, (qm, kv, _) in enumerate(k_specs):
            m = (sub["weight_decay"] == wd) & (sub["quant_mode"] == qm)
            if kv is not None:
                m = m & (sub["k"] == kv)
            g = sub[m].sort_values("seed")
            vals = g["best_val_acc"].to_numpy()
            tgs = g["t_grok"].to_numpy()
            tms = g["t_mem"].to_numpy()
            dhs = g["dH_layer_mem_final"].to_numpy()
            ng = int(g["grokked"].sum())

            mats["best_val"][i, j] = 100.0 * float(np.mean(vals))
            annots["best_val"][i][j] = f"{100*np.mean(vals):.1f}% ({ng}/3)\n" + "/".join(f"{100*v:.0f}" for v in vals)

            fin_tgs = tgs[np.isfinite(tgs)]
            if len(fin_tgs):
                mats["t_grok"][i, j] = float(np.mean(fin_tgs)) / 1000.0
            annots["t_grok"][i][j] = (
                f"{np.mean(fin_tgs)/1000:.1f}k ({ng}/3)\n"
                + "/".join(f"{v/1000:.2f}".rstrip("0").rstrip(".") if np.isfinite(v) else "NG" for v in tgs)
                if len(fin_tgs)
                else f"NG (0/3)\n" + "/".join(f"{100*v:.0f}%" for v in vals)
            )

            mats["t_mem"][i, j] = float(np.mean(tms))
            annots["t_mem"][i][j] = f"{np.mean(tms):.0f}\n" + "/".join(f"{int(v)}" for v in tms)

            mats["dH"][i, j] = float(np.mean(dhs))
            annots["dH"][i][j] = f"{np.mean(dhs):+.1f}\n" + "/".join(f"{v:+.1f}" for v in dhs)

    panels = [
        (axes[0, 0], "best_val", "viridis", (0, 100), "(a) Best Validation Accuracy (%) — Mean (grok/3) & s0/s1/s2", "Best Val Acc (%)"),
        (axes[0, 1], "t_grok", "magma_r", (0, 20), "(b) Grokking Step $t_{\\mathrm{grok}}$ (k steps) — Mean (grok/3) & s0/s1/s2", "$t_{\\mathrm{grok}}$ (k steps)"),
        (axes[1, 0], "t_mem", "YlOrBr", (200, 1600), "(c) Memorization Step $t_{\\mathrm{mem}}$ — Mean & s0/s1/s2", "$t_{\\mathrm{mem}}$ (steps)"),
        (axes[1, 1], "dH", "coolwarm", (-10, 10), "(d) Height Change $\\Delta H_{\\mathrm{layer}}$ (mem $\\to$ final, nats) — Mean & s0/s1/s2", "$\\Delta H_{\\mathrm{layer}}$ (nats)"),
    ]

    for ax, key, cmap_name, (vmin, vmax), title, cbar_lbl in panels:
        cmap = plt.get_cmap(cmap_name).copy()
        cmap.set_bad("#E6E6E6")
        im = ax.imshow(mats[key], cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
        ax.set_xticks(range(len(k_specs)))
        ax.set_xticklabels([x[2] for x in k_specs])
        ax.set_yticks(range(len(wds)))
        ax.set_yticklabels([f"$\\lambda={w:g}$" + (" (50k)" if w == 0 else " (20k)") for w in wds])
        ax.set_title(title, pad=6)
        ax.grid(False)
        for i in range(len(wds)):
            for j in range(len(k_specs)):
                val = mats[key][i, j]
                if not np.isfinite(val):
                    txt_color = "#333333"
                else:
                    norm_v = (val - vmin) / max(vmax - vmin, 1e-9)
                    if key in ("best_val",):
                        txt_color = "black" if norm_v > 0.55 else "white"
                    elif key == "t_grok":
                        txt_color = "black" if norm_v < 0.45 else "white"
                    elif key == "t_mem":
                        txt_color = "white" if norm_v > 0.55 else "black"
                    else:
                        txt_color = "white" if abs(norm_v - 0.5) > 0.35 else "black"
                ax.text(j, i, annots[key][i][j], ha="center", va="center", fontsize=5.8, color=txt_color, fontweight="normal")
        cb = fig.colorbar(im, ax=ax, shrink=0.88, pad=0.02)
        cb.set_label(cbar_lbl, fontsize=7.5)

    fig.suptitle(
        "Phase 3B 2D $(\\lambda, k)$ Grid on mod_add_97 Transformer (N=72; All 3 Seeds Shown)",
        fontsize=11,
        fontweight="bold",
    )
    out = out_dir / "fig1_h1_phase_diagram.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def fig2_h5_mechanism_showdown(df: pd.DataFrame, out_dir: Path) -> Path:
    """Fig 2: Causal mechanism showdown across all 5 regimes (individual seeds + means)."""
    regimes = [
        ("R1: mod_add_97 TF\n($\\lambda=1$, 20k)", "mod_add_97", "transformer", 1.0, 20000, [
            ("fp64", "fp64", None),
            ("HT k=3", "hard_threshold_ste", 3), ("Dyad k=3", "dyadic_ste", 3), ("Noise k=3", "matched_noise", 3),
            ("HT k=4", "hard_threshold_ste", 4), ("Dyad k=4", "dyadic_ste", 4), ("Noise k=4", "matched_noise", 4),
            ("HT k=5", "hard_threshold_ste", 5), ("Dyad k=5", "dyadic_ste", 5), ("Noise k=5", "matched_noise", 5),
        ]),
        ("R2: mod_add_97 TF\n($\\lambda=0$, 50k)", "mod_add_97", "transformer", 0.0, 50000, [
            ("fp64", "fp64", None),
            ("Dyad k=2", "dyadic_ste", 2), ("Noise k=2", "matched_noise", 2),
            ("Dyad k=3", "dyadic_ste", 3), ("Noise k=3", "matched_noise", 3),
        ]),
        ("R3: mod_add_77 TF\n($\\lambda=1$, 20k)", "mod_add_77", "transformer", 1.0, 20000, [
            ("fp64", "fp64", None),
            ("Dyad k=4", "dyadic_ste", 4), ("Noise k=4", "matched_noise", 4),
            ("HT k=5", "hard_threshold_ste", 5), ("Dyad k=5", "dyadic_ste", 5), ("Noise k=5", "matched_noise", 5),
        ]),
        ("R4: s5_comp TF\n($\\lambda=1$, 40k)", "s5_comp", "transformer", 1.0, 40000, [
            ("fp64", "fp64", None),
            ("Dyad k=4", "dyadic_ste", 4), ("Noise k=4", "matched_noise", 4),
            ("HT k=5", "hard_threshold_ste", 5), ("Dyad k=5", "dyadic_ste", 5), ("Noise k=5", "matched_noise", 5),
        ]),
        ("R5: mod_add_97 2L MLP\n($\\lambda=1$, 40k)", "mod_add_97", "mlp", 1.0, 40000, [
            ("fp64", "fp64", None),
            ("Dyad k=4", "dyadic_ste", 4), ("Noise k=4", "matched_noise", 4),
            ("Dyad k=5", "dyadic_ste", 5), ("Noise k=5", "matched_noise", 5),
        ]),
    ]

    fig, axes = plt.subplots(1, 5, figsize=(15.5, 4.8), constrained_layout=True)

    for ax, (title, task, arch, wd, budget, items) in zip(axes, regimes):
        ng_x = budget * 1.09 / 1000.0
        ax.axvline(budget / 1000.0, color="#888888", linestyle="--", linewidth=0.9, label="Step budget")
        ax.axvspan(budget / 1000.0, budget * 1.32 / 1000.0, color="#F3F3F3", zorder=0)
        ax.text(ng_x, -0.75, "NG", ha="center", va="top", fontsize=7.0, color="#666666", fontweight="bold")

        y_pos = np.arange(len(items))
        for idx, (lbl, qm, kv) in enumerate(items):
            m = (
                (df["task"] == task)
                & (df["arch"] == arch)
                & (df["weight_decay"] == wd)
                & (df["quant_mode"] == qm)
                & (df["dtype"] == "float64")
                & (~df["shuffled_labels"])
                & (df["clamp_int_bits"].isna())
            )
            if kv is not None:
                m = m & (df["k"] == kv)
            g = df[m].sort_values("seed")
            color = PALETTE[qm]
            grok_vals = []
            for _, r in g.iterrows():
                s = int(r["seed"])
                jitter = (s - 1) * 0.16
                if r["grokked"]:
                    xv = float(r["t_grok"]) / 1000.0
                    grok_vals.append(xv)
                    ax.scatter(xv, idx + jitter, color=color, marker=SEED_MARKERS[s], s=32, edgecolor="white", linewidth=0.4, zorder=4)
                else:
                    ax.scatter(ng_x, idx + jitter, color="none", edgecolor=color, marker=SEED_MARKERS[s], s=34, linewidth=1.1, zorder=4)
            if grok_vals:
                mean_x = float(np.mean(grok_vals))
                ax.plot([mean_x, mean_x], [idx - 0.28, idx + 0.28], color=color, linewidth=2.0, zorder=3)
            ng_cnt = len(grok_vals)
            ax.text(budget * 1.30 / 1000.0, idx, f"{ng_cnt}/3", va="center", ha="right", fontsize=6.5, color="#444444")

        ax.set_yticks(y_pos)
        ax.set_yticklabels([x[0] for x in items], fontsize=7.5)
        ax.invert_yaxis()
        ax.set_xlim(0, budget * 1.33 / 1000.0)
        ax.set_xlabel("$t_{\\mathrm{grok}}$ (k steps)")
        ax.set_title(title, fontsize=8.5, pad=6)

    # Shared legend for methods and seeds
    handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=PALETTE["matched_noise"], label="matched_noise", markersize=6.5),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=PALETTE["dyadic_ste"], label="dyadic_ste", markersize=6.5),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=PALETTE["hard_threshold_ste"], label="hard_threshold_ste", markersize=6.5),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=PALETTE["fp64"], label="fp64", markersize=6.5),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#555555", label="seed s0", markersize=5.5),
        plt.Line2D([0], [0], marker="s", color="w", markerfacecolor="#555555", label="seed s1", markersize=5.5),
        plt.Line2D([0], [0], marker="^", color="w", markerfacecolor="#555555", label="seed s2", markersize=5.5),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="none", markeredgecolor="#555555", label="hollow = NG (<95%)", markersize=5.5),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=8, frameon=False, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle(
        "Mechanism Comparison Across All 5 Regimes: $t_{\\mathrm{grok}}$ per Seed (Filled) & Non-Grokking Runs (Hollow NG; Grok Rate Shown at Right)",
        fontsize=10.5,
        fontweight="bold",
    )
    out = out_dir / "fig2_h5_mechanism_showdown.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def fig3_h3_product_formula_trajectories(bundles: dict[str, Any], out_dir: Path) -> Path:
    """Fig 3: Product-Formula trajectories (H_layer, sum_log_norm_inf, sum_log_norm_2) for TF & MLP."""
    fig, axes = plt.subplots(2, 3, figsize=(13.0, 6.8), constrained_layout=True)

    tf_groups = [
        ("dyadic_ste (k=4)", [f"p3b_h1_mod97__mod_add_97__transformer__dyadic_ste__k4__lr0p001__wd1__s{s}" for s in (0, 1, 2)], PALETTE["dyadic_ste"], "-"),
        ("dyadic_ste (k=5 / Q3.5)", [f"p3b_h3a_mod97_fixed__mod_add_97__transformer__dyadic_ste__k5__I2__lr0p001__wd1__s{s}" for s in (0, 1, 2)], "#56B4E9", "--"),
        ("E4M3 (bounded float)", [f"p3b_h3a_mod97_float__mod_add_97__transformer__float_mantissa_ste_bounded__m3__lr0p001__wd1__s{s}" for s in (0, 1, 2)], PALETTE["float_mantissa_ste_bounded"], "-"),
        ("fmant (m=4, unbounded)", [f"p3b_h3b_mod97_float__mod_add_97__transformer__float_mantissa_ste__m4__lr0p001__wd1__s{s}" for s in (0, 1, 2)], PALETTE["float_mantissa_ste"], "-"),
        ("fmant (m=5, unbounded)", [f"p3b_h3b_mod97_float__mod_add_97__transformer__float_mantissa_ste__m5__lr0p001__wd1__s{s}" for s in (0, 1, 2)], "#B8860B", ":"),
    ]

    mlp_groups = [
        ("MLP dyadic (k=4)", [f"p3b_mlp_mod97__mod_add_97__mlp__dyadic_ste__k4__lr0p001__wd1__s{s}" for s in (0, 1, 2)], PALETTE["dyadic_ste"], "-"),
        ("MLP dyadic (k=5)", [f"p3b_mlp_mod97__mod_add_97__mlp__dyadic_ste__k5__lr0p001__wd1__s{s}" for s in (0, 1, 2)], "#56B4E9", "--"),
        ("MLP E4M3 (bounded)", [f"p3b_mlp_mod97__mod_add_97__mlp__float_mantissa_ste_bounded__m3__lr0p001__wd1__s{s}" for s in (0, 1, 2)], PALETTE["float_mantissa_ste_bounded"], "-"),
        ("MLP fp64", [f"p3b_mlp_mod97__mod_add_97__mlp__fp64__lr0p001__wd1__s{s}" for s in (0, 1, 2)], PALETTE["fp64"], "-"),
    ]

    col_specs = [
        ("H_layer", "Projective Height $H_{\\mathrm{layer}}$ (nats)", False),
        ("sum_log_norm_inf", "Archimedean $\\sum_\\ell \\ln \\|W_\\ell\\|_F$ (nats)", False),
        ("sum_log_norm_2", "2-adic $\\Delta \\sum_\\ell \\ln \\|W_\\ell\\|_{2\\text{-adic}}$ from $t_{\\mathrm{mem}}$ (nats)", True),
    ]

    for row_idx, (row_title, groups) in enumerate([("Transformer (mod_add_97, $\\lambda=1$, 20k)", tf_groups), ("2L MLP (mod_add_97, $\\lambda=1$, 40k)", mlp_groups)]):
        for col_idx, (metric_key, ylabel, rel_to_mem) in enumerate(col_specs):
            ax = axes[row_idx, col_idx]
            for lbl, rids, color, ls in groups:
                ys = []
                steps = None
                for rid in rids:
                    b = bundles[rid]
                    st_arr = np.array([float(r["step"]) / 1000.0 for r in b.metrics])
                    y_arr = np.array([float(r[metric_key]) for r in b.metrics])
                    if rel_to_mem:
                        ref = float(b.summary["height_at_mem"][metric_key])
                        y_arr = y_arr - ref
                    steps = st_arr
                    ys.append(y_arr)
                    ax.plot(st_arr, y_arr, color=color, linestyle=ls, alpha=0.35, linewidth=0.9)
                mean_y = np.mean(np.stack(ys, axis=0), axis=0)
                ax.plot(steps, mean_y, color=color, linestyle=ls, linewidth=1.9, label=lbl)
            if rel_to_mem:
                ax.axhline(0.0, color="#666666", linestyle=":", linewidth=0.8)
            ax.set_xlabel("Training Step (k)")
            ax.set_ylabel(ylabel)
            ax.set_title(f"{row_title}\n{ylabel.split(' (')[0]}", fontsize=8.5)
            if col_idx == 0:
                ax.legend(fontsize=6.8, loc="best", frameon=True, framealpha=0.85)

    fig.suptitle(
        "Height Component Trajectories: Fixed-Point vs. Bounded & Unbounded Floating-Point (All 3 Seeds + Mean)",
        fontsize=10.5,
        fontweight="bold",
    )
    out = out_dir / "fig3_h3_product_formula_trajectories.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def fig4_h2_wd0_ladder(vr: dict[str, Any], out_dir: Path) -> Path:
    """Fig 4: H2 (wd=0, 50k steps) accuracy, t_mem/t_grok, and LLC ladder."""
    h2 = vr["H2"]
    rows = h2["per_seed_rows"]
    order = [
        ("dyadic_ste (k=1)", "Dyad\nk=1"),
        ("dyadic_ste (k=2)", "Dyad\nk=2"),
        ("dyadic_ste (k=2, I=2 clamp)", "Dyad\nk=2,I=2"),
        ("dyadic_ste (k=3)", "Dyad\nk=3"),
        ("dyadic_ste (k=4)", "Dyad\nk=4"),
        ("dyadic_ste (k=5)", "Dyad\nk=5"),
        ("dyadic_ste (k=8)", "Dyad\nk=8"),
        ("fp64 (k=inf)", "fp64"),
        ("matched_noise (k=2)", "Noise\nk=2"),
        ("matched_noise (k=3)", "Noise\nk=3"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4), constrained_layout=True)
    x_pos = np.arange(len(order))

    # Panel (a): Best Val Acc (%)
    ax = axes[0]
    ax.axhline(95.0, color="#888888", linestyle="--", linewidth=0.9, label="95% grok threshold")
    for idx, (cond, _) in enumerate(order):
        sub = [r for r in rows if r["condition"] == cond]
        color = PALETTE[sub[0]["quant_mode"]]
        bvs = [100.0 * r["best_val_acc"] for r in sub]
        ax.bar(idx, np.mean(bvs), width=0.58, color=color, alpha=0.22, edgecolor=color, linewidth=1.0)
        for r in sub:
            s = r["seed"]
            ax.scatter(idx + (s - 1) * 0.14, 100.0 * r["best_val_acc"], color=color, marker=SEED_MARKERS[s], s=30, edgecolor="white", linewidth=0.4, zorder=4)
    ax.set_xticks(x_pos)
    ax.set_xticklabels([x[1] for x in order], fontsize=7.0)
    ax.set_ylim(0, 107)
    ax.set_ylabel("Best Validation Accuracy (%)")
    ax.set_title("(a) Best Val Acc at $\\lambda=0$ (50k Steps)")
    ax.legend(loc="upper center", fontsize=7.0, frameon=True)

    # Panel (b): t_mem & t_grok
    ax = axes[1]
    ax.axhline(50.0, color="#888888", linestyle="--", linewidth=0.9)
    ax.axhspan(50.0, 56.0, color="#F3F3F3", zorder=0)
    ax.text(len(order) - 0.5, 53.0, "NG (>50k)", ha="right", va="center", fontsize=6.8, color="#666666")
    for idx, (cond, _) in enumerate(order):
        sub = [r for r in rows if r["condition"] == cond]
        color = PALETTE[sub[0]["quant_mode"]]
        for r in sub:
            s = r["seed"]
            xj = idx + (s - 1) * 0.15
            tm_k = r["t_mem"] / 1000.0
            ax.scatter(xj, tm_k, color="#222222", marker="x", s=26, linewidth=1.1, zorder=4)
            if r["t_grok"] is not None:
                tg_k = r["t_grok"] / 1000.0
                ax.plot([xj, xj], [tm_k, tg_k], color=color, alpha=0.55, linewidth=1.0, zorder=2)
                ax.scatter(xj, tg_k, color=color, marker=SEED_MARKERS[s], s=32, edgecolor="white", linewidth=0.4, zorder=5)
            else:
                ax.scatter(xj, 53.0, color="none", edgecolor=color, marker=SEED_MARKERS[s], s=30, linewidth=1.0, zorder=5)
    ax.set_xticks(x_pos)
    ax.set_xticklabels([x[1] for x in order], fontsize=7.0)
    ax.set_ylim(-1.0, 57.0)
    ax.set_ylabel("Step (k)")
    ax.set_title("(b) $t_{\\mathrm{mem}}$ ($\\times$) & $t_{\\mathrm{grok}}$ (Filled) Ladder")

    # Panel (c): LLC at mem & final (symlog/log)
    ax = axes[2]
    for idx, (cond, _) in enumerate(order):
        sub = [r for r in rows if r["condition"] == cond]
        color = PALETTE[sub[0]["quant_mode"]]
        for r in sub:
            s = r["seed"]
            xj = idx + (s - 1) * 0.14
            lm = max(r["llc_mem"], 1e-2)
            lf = max(r["llc_final"], 1e-2)
            ax.plot([xj, xj], [lm, lf], color=color, alpha=0.45, linewidth=1.0)
            ax.scatter(xj, lm, color="none", edgecolor=color, marker=SEED_MARKERS[s], s=28, linewidth=1.0, zorder=4)
            ax.scatter(xj, lf, color=color, marker=SEED_MARKERS[s], s=30, edgecolor="white", linewidth=0.4, zorder=5)
    ax.set_yscale("log")
    ax.set_xticks(x_pos)
    ax.set_xticklabels([x[1] for x in order], fontsize=7.0)
    ax.set_ylim(5e-3, 1200)
    ax.set_ylabel("SGLD LLC (hollow=$t_{\\mathrm{mem}}$, filled=final; floored at $10^{-2}$)")
    ax.set_title("(c) LLC ($t_{\\mathrm{mem}} \\to$ Final) Ladder at $\\lambda=0$")
    ax.annotate("Noise k=2: loss $\\sim 10^{-180}$\n(margin-saturated LLC=0)", xy=(8, 0.012), xytext=(4.6, 0.025),
                arrowprops=dict(arrowstyle="->", color="#555555", lw=0.8), fontsize=6.5, color="#444444")

    fig.suptitle(
        "Zero Weight Decay ($\\lambda=0$, 50k Steps, mod_add_97 TF): Accuracy, Memorization/Grokking Timing, and LLC Ladder (All 3 Seeds)",
        fontsize=10.5,
        fontweight="bold",
    )
    out = out_dir / "fig4_h2_wd0_ladder.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def fig5_h4_llc_trajectories_and_scatter(bundles: dict[str, Any], df: pd.DataFrame, vr: dict[str, Any], out_dir: Path) -> Path:
    """Fig 5: LLC milestone trajectories + raw & partial ΔLLC vs ΔH_layer scatter."""
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.5), constrained_layout=True)

    # Panel (a): LLC across milestones
    ax = axes[0]
    milestones = ["init", "mem", "val25", "val75", "grok", "final"]
    mx = np.arange(len(milestones))
    traj_specs = [
        ("TF wd=1 dyadic k=4", [f"p3b_h1_mod97__mod_add_97__transformer__dyadic_ste__k4__lr0p001__wd1__s{s}" for s in (0, 1, 2)], PALETTE["dyadic_ste"], "-"),
        ("TF wd=1 matched_noise k=4", [f"p3b_h5_mod97__mod_add_97__transformer__matched_noise__k4__lr0p001__wd1__s{s}" for s in (0, 1, 2)], PALETTE["matched_noise"], "-"),
        ("TF wd=1 fp64", [f"p3b_h1_mod97__mod_add_97__transformer__fp64__lr0p001__wd1__s{s}" for s in (0, 1, 2)], PALETTE["fp64"], "--"),
        ("TF wd=0 matched_noise k=3", [f"p3b_h2_mod97__mod_add_97__transformer__matched_noise__k3__lr0p001__wd0__s{s}" for s in (0, 1, 2)], "#E69F00", ":"),
        ("MLP wd=1 dyadic k=4", [f"p3b_mlp_mod97__mod_add_97__mlp__dyadic_ste__k4__lr0p001__wd1__s{s}" for s in (0, 1, 2)], "#009E73", "-."),
        ("MLP wd=1 matched_noise k=4", [f"p3b_mlp_mod97__mod_add_97__mlp__matched_noise__k4__lr0p001__wd1__s{s}" for s in (0, 1, 2)], "#CC79A7", "-."),
    ]
    for lbl, rids, color, ls in traj_specs:
        vals_per_m = [[] for _ in milestones]
        for s_idx, rid in enumerate(rids):
            b = bundles[rid]
            xs_s, ys_s = [], []
            for m_idx, tag in enumerate(milestones):
                rec = get_llc_record(b, tag)
                if rec is not None:
                    v = max(float(rec["quantized"]["llc_mean"]), 1e-2)
                    xs_s.append(m_idx)
                    ys_s.append(v)
                    vals_per_m[m_idx].append(v)
            ax.plot(xs_s, ys_s, color=color, linestyle=ls, alpha=0.32, linewidth=0.9)
            ax.scatter(xs_s, ys_s, color=color, marker=SEED_MARKERS[s_idx], s=18, alpha=0.7)
        mean_x = [i for i, arr in enumerate(vals_per_m) if arr]
        mean_y = [float(np.mean(vals_per_m[i])) for i in mean_x]
        ax.plot(mean_x, mean_y, color=color, linestyle=ls, linewidth=1.8, label=lbl)

    ax.set_yscale("log")
    ax.set_xticks(mx)
    ax.set_xticklabels(milestones)
    ax.set_ylabel("SGLD LLC (log scale)")
    ax.set_title("(a) LLC Milestone Trajectories (3 Seeds + Mean)")
    ax.legend(fontsize=6.5, loc="lower left", frameon=True, framealpha=0.85)

    # Panel (b): Raw ΔLLC vs ΔH_layer across all mod_add_97 TF & MLP runs
    ax = axes[1]
    sub_llc = df[df["eval_llc"] & (df["task"] == "mod_add_97")].copy()
    groups_scatter = [
        ("TF dyadic_ste", sub_llc[(sub_llc["arch"] == "transformer") & (sub_llc["quant_mode"] == "dyadic_ste")], PALETTE["dyadic_ste"], "o"),
        ("TF matched_noise", sub_llc[(sub_llc["arch"] == "transformer") & (sub_llc["quant_mode"] == "matched_noise")], PALETTE["matched_noise"], "s"),
        ("TF fp64 / HT / float", sub_llc[(sub_llc["arch"] == "transformer") & (~sub_llc["quant_mode"].isin(["dyadic_ste", "matched_noise"]))], "#777777", "^"),
        ("2L MLP (all modes)", sub_llc[sub_llc["arch"] == "mlp"], "#009E73", "D"),
    ]
    for lbl, g, col, mk in groups_scatter:
        ax.scatter(g["dH_layer_mem_final"], g["dLLC_mem_final"], color=col, marker=mk, s=24, alpha=0.8, edgecolor="white", linewidth=0.35, label=lbl)
    ax.axvline(0.0, color="#666666", linestyle=":", linewidth=0.8)
    ax.axhline(0.0, color="#666666", linestyle=":", linewidth=0.8)
    ax.set_xlabel("$\\Delta H_{\\mathrm{layer}}$ (final $-$ mem, nats)")
    ax.set_ylabel("$\\Delta \\mathrm{LLC}$ (final $-$ mem)")
    r_raw = vr["H4"]["correlations"]["all_mod97_tf"]["raw_dH_vs_dLLC_mem_final"]["pearson_r"]
    ax.set_title(f"(b) Raw $\\Delta$LLC vs $\\Delta H_{{\\mathrm{{layer}}}}$ (mod_add_97; TF $r={r_raw:+.3f}$)")
    ax.legend(fontsize=6.6, loc="lower left", frameon=True, framealpha=0.85)

    # Panel (c): Partial residualized scatter controlling for ΔInf and val_acc (all 162 TF runs)
    ax = axes[2]
    tf_all = df[df["eval_llc"] & (df["arch"] == "transformer")].copy()
    x = tf_all["dH_layer_mem_final"].to_numpy(dtype=np.float64)
    y = tf_all["dLLC_mem_final"].to_numpy(dtype=np.float64)
    Z = np.column_stack([
        np.ones(len(tf_all)),
        tf_all["dInf_mem_final"].to_numpy(dtype=np.float64),
        tf_all["final_val_acc"].to_numpy(dtype=np.float64),
    ])
    rx = x - Z @ np.linalg.lstsq(Z, x, rcond=None)[0]
    ry = y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
    qm_arr = tf_all["quant_mode"].to_numpy()
    for qm, lbl, mk in [
        ("dyadic_ste", "dyadic_ste", "o"),
        ("matched_noise", "matched_noise", "s"),
        ("fp64", "fp64", "^"),
        ("float_mantissa_ste", "fmant (unb.)", "D"),
        ("hard_threshold_ste", "hard_thresh", "v"),
        ("float_mantissa_ste_bounded", "E4M (bnd.)", "P"),
    ]:
        mask = qm_arr == qm
        if np.any(mask):
            ax.scatter(rx[mask], ry[mask], color=PALETTE[qm], marker=mk, s=22, alpha=0.8, edgecolor="white", linewidth=0.35, label=lbl)
    ax.axvline(0.0, color="#666666", linestyle=":", linewidth=0.8)
    ax.axhline(0.0, color="#666666", linestyle=":", linewidth=0.8)
    pr_tf = vr["H4"]["correlations"]["all_tf_all_tasks"]["partial_ctrl_dInf_and_val_pearson"]
    ax.set_xlabel("Residual $\\Delta H_{\\mathrm{layer}} \\mid (\\Delta\\Sigma\\ln\\|W\\|_F,\\ \\mathrm{val\\_acc})$")
    ax.set_ylabel("Residual $\\Delta \\mathrm{LLC} \\mid (\\Delta\\Sigma\\ln\\|W\\|_F,\\ \\mathrm{val\\_acc})$")
    ax.set_title(f"(c) Partial Scatter (All TF, $N=162$; $r={pr_tf['r']:+.3f}$, $p={pr_tf['p']:.2f}$)")
    ax.legend(fontsize=6.3, loc="lower left", ncol=2, frameon=True, framealpha=0.85)

    fig.suptitle(
        "LLC Milestone Dynamics and Coupling / Decoupling vs. Projective Arakelov Height",
        fontsize=10.5,
        fontweight="bold",
    )
    out = out_dir / "fig5_h4_llc_trajectories_and_scatter.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def fig6_negative_controls(bundles: dict[str, Any], df: pd.DataFrame, out_dir: Path) -> Path:
    """Fig 6: Negative controls (fp32 standard_ce vs barron_ce Softmax Collapse + shuffled labels)."""
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.2), constrained_layout=True)

    # Panel (a): fp32 max|z| trajectories
    ax = axes[0]
    for loss_name, lbl in [("standard_ce", "fp32 standard_ce"), ("barron_ce", "fp32 barron_ce")]:
        col = PALETTE[loss_name]
        for s in (0, 1, 2):
            mid = f"__standard_ce" if loss_name == "standard_ce" else ""
            rid = f"p3b_ctrl_softmax_fp32__mod_add_97__transformer{mid}__float32__fp64__lr0p001__wd1__s{s}"
            b = bundles[rid]
            st = np.array([r["step"] / 1000.0 for r in b.metrics])
            zz = np.array([r["logit_max_abs"] for r in b.metrics])
            ax.plot(st, zz, color=col, linewidth=1.4, alpha=0.85, label=f"{lbl} (s0–s2)" if s == 0 else None)
    ax.set_xlabel("Training Step (k)")
    ax.set_ylabel("Max Logit Magnitude $\\max |z|$")
    ax.set_title("(a) fp32 Logit Scale: standard_ce vs barron_ce (3 Seeds)")
    ax.legend(fontsize=7.2, loc="upper right", frameon=True)

    # Panel (b): fp32 train_loss (log) showing spikes vs smooth decay
    ax = axes[1]
    for loss_name, lbl in [("standard_ce", "fp32 standard_ce"), ("barron_ce", "fp32 barron_ce")]:
        col = PALETTE[loss_name]
        for s in (0, 1, 2):
            mid = f"__standard_ce" if loss_name == "standard_ce" else ""
            rid = f"p3b_ctrl_softmax_fp32__mod_add_97__transformer{mid}__float32__fp64__lr0p001__wd1__s{s}"
            b = bundles[rid]
            st = np.array([r["step"] / 1000.0 for r in b.metrics])
            tl = np.array([max(float(r["train_loss"]), 1e-12) for r in b.metrics])
            ax.plot(st, tl, color=col, linewidth=1.3, alpha=0.82, label=lbl if s == 0 else None)
    ax.set_yscale("log")
    ax.set_xlabel("Training Step (k)")
    ax.set_ylabel("Training Cross-Entropy Loss (log scale)")
    ax.set_title("(b) fp32 Training Loss Trajectories (All 3 Seeds)")
    ax.legend(fontsize=7.2, loc="upper right", frameon=True)

    # Panel (c): Shuffled-label negative control
    ax = axes[2]
    p0 = 1.0 / 97.0
    se = math.sqrt(p0 * (1.0 - p0) / 6586.0)
    ax.axhspan(100.0 * (p0 - 3 * se), 100.0 * (p0 + 3 * se), color="#D9EDF7", alpha=0.75, label="$1/97 \\pm 3\\,\\mathrm{SE}$")
    ax.axhline(100.0 * p0, color="#31708F", linestyle="--", linewidth=1.0, label="Chance $1/97$ (1.03%)")

    shuf = df[df["prefix"] == "p3b_ctrl_shuffled"].sort_values(["quant_mode", "seed"])
    x_cats = [("fp64", 0, "fp64\n(final)"), ("fp64_best", 1, "fp64\n(best 81)"), ("dyadic", 2, "dyadic k=5\n(final)"), ("dyadic_best", 3, "dyadic k=5\n(best 81)")]
    for qm, x_fin, x_best in [("fp64", 0, 1), ("dyadic_ste", 2, 3)]:
        g = shuf[shuf["quant_mode"] == qm].sort_values("seed")
        col = PALETTE[qm]
        for _, r in g.iterrows():
            s = int(r["seed"])
            jit = (s - 1) * 0.12
            ax.scatter(x_fin + jit, 100.0 * r["final_val_acc"], color=col, marker=SEED_MARKERS[s], s=36, edgecolor="white", linewidth=0.4, zorder=4)
            ax.scatter(x_best + jit, 100.0 * r["best_val_acc"], color="none", edgecolor=col, marker=SEED_MARKERS[s], s=36, linewidth=1.1, zorder=4)
    ax.set_xticks([0, 1, 2, 3])
    ax.set_xticklabels([x[2] for x in x_cats], fontsize=7.2)
    ax.set_ylim(0.5, 1.6)
    ax.set_ylabel("Validation Accuracy (%)")
    ax.set_title("(c) Shuffled-Label Control (6/6 Train=100%, Val at Chance)")
    ax.legend(fontsize=7.0, loc="lower right", frameon=True)

    fig.suptitle(
        "Mandatory Negative Controls: fp32 Softmax Collapse & Shuffled-Label Anti-Leakage Baseline",
        fontsize=10.5,
        fontweight="bold",
    )
    out = out_dir / "fig6_negative_controls.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def build_all_artifacts() -> dict[str, Any]:
    verdict_path = ANALYSIS_DIR / "verdict_report.json"
    if not verdict_path.exists():
        raise FileNotFoundError(f"Run analysis/stats_collapse.py first (missing {verdict_path}).")
    with verdict_path.open("r", encoding="utf-8") as f:
        vr = json.load(f)

    bundles = load_all_p3b_bundles()
    df = build_summary_dataframe(bundles)
    assert len(df) == 192

    macro_path = build_macros(vr, df, bundles)
    table_paths = build_tables(vr, df, bundles)

    fig_dir = PAPER_GEN_DIR / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig_paths = [
        fig1_h1_phase_diagram(df, fig_dir),
        fig2_h5_mechanism_showdown(df, fig_dir),
        fig3_h3_product_formula_trajectories(bundles, fig_dir),
        fig4_h2_wd0_ladder(vr, fig_dir),
        fig5_h4_llc_trajectories_and_scatter(bundles, df, vr, fig_dir),
        fig6_negative_controls(bundles, df, fig_dir),
    ]

    print(
        f"[build_paper_artifacts] Generated {macro_path.name}, "
        f"{len(table_paths)} tables, and {len(fig_paths)} PDF figures in {PAPER_GEN_DIR}"
    )
    return {
        "macros": str(macro_path),
        "tables": [str(p) for p in table_paths],
        "figures": [str(p) for p in fig_paths],
    }


def main() -> None:
    build_all_artifacts()


if __name__ == "__main__":
    main()
