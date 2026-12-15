"""Post-Colab Analysis, Decision-Gate Verdict, and 4-Panel Publication Figure for Phase 3C.

Merges existing Phase 3B `wd=0` Transformer baseline runs (`runs/p3b_h1_mod97*wd0*` and
`runs/p3b_h2_mod97*`) with all 45 Phase 3C runs (33 Tier-1 TF + 12 Tier-2 2L MLP) and generates:
  1. `analysis/p3c_dissection_report.json` (strict JSON, zero NaN/Inf tokens)
  2. `P3C_VERDICT.md` (zero censoring, exact x/3 counts, per-seed tuples, 5 decision gates)
  3. `figures/fig_p3c_wd0_dissection.pdf` and `figures/fig_p3c_wd0_dissection.png` (4 panels)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Optional

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")

import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_sweep import expand_sweep_config

# Colorblind-safe palette consistent with analysis/build_paper_artifacts.py
ARM_COLORS: dict[str, str] = {
    "fp64 (eps=1e-8)": "#333333",
    "fp64_tiny_eps (1e-30)": "#777777",
    "dyadic_ste (k=1)": "#56B4E9",
    "dyadic_ste (k=2)": "#0072B2",
    "dyadic_ste (k=3)": "#004C77",
    "matched_noise (k=3)": "#D55E00",
    "matched_noise (k=2)": "#E69F00",
    "gaussian_weight_noise (k=3)": "#009E73",
    "gaussian_weight_noise (k=2)": "#66C2A5",
    "frozen_weight_noise (k=3)": "#CC79A7",
    "grad_noise_online_matched (k=3)": "#882255",
    "grad_noise_fixed (1e-3)": "#AA4499",
    "update_noise (1e-3)": "#999933",
    "sam (rho=0.05)": "#8DA0CB",
    "sam (rho=0.2)": "#6A3D9A",
    "sam (rho=0.5)": "#332288",
    "sam (rho=1.0)": "#1B1464",
    # MLP arms
    "mlp: fp64 (eps=1e-8)": "#333333",
    "mlp: dyadic_ste (k=2)": "#0072B2",
    "mlp: matched_noise (k=2)": "#D55E00",
    "mlp: gaussian_weight_noise (k=2)": "#009E73",
}

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "mathtext.fontset": "stixsans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": 8.2,
        "axes.titlesize": 9.2,
        "axes.labelsize": 8.2,
        "xtick.labelsize": 7.4,
        "ytick.labelsize": 7.4,
        "legend.fontsize": 6.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linewidth": 0.5,
        "figure.dpi": 180,
    }
)


P3B_TF_BASELINE_SPECS: list[tuple[str, str]] = [
    ("fp64 (eps=1e-8)", "p3b_h1_mod97__mod_add_97__transformer__fp64__lr0p001__wd0__s{s}"),
    ("dyadic_ste (k=1)", "p3b_h2_mod97__mod_add_97__transformer__dyadic_ste__k1__lr0p001__wd0__s{s}"),
    ("dyadic_ste (k=2)", "p3b_h1_mod97__mod_add_97__transformer__dyadic_ste__k2__lr0p001__wd0__s{s}"),
    ("dyadic_ste (k=3)", "p3b_h1_mod97__mod_add_97__transformer__dyadic_ste__k3__lr0p001__wd0__s{s}"),
    ("matched_noise (k=2)", "p3b_h2_mod97__mod_add_97__transformer__matched_noise__k2__lr0p001__wd0__s{s}"),
    ("matched_noise (k=3)", "p3b_h2_mod97__mod_add_97__transformer__matched_noise__k3__lr0p001__wd0__s{s}"),
]


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        fv = float(obj)
        return fv if math.isfinite(fv) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def _reject_nonfinite(tok: str) -> None:
    raise ValueError(f"Non-finite JSON token detected: {tok!r}")


def _read_run(run_dir: Path) -> dict[str, Any]:
    summary_path = run_dir / "summary.json"
    metrics_path = run_dir / "metrics.jsonl"
    done_path = run_dir / "DONE"
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing summary.json: {summary_path}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"), parse_constant=_reject_nonfinite)
    metrics: list[dict[str, Any]] = []
    if metrics_path.exists():
        for line in metrics_path.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if s:
                metrics.append(json.loads(s, parse_constant=_reject_nonfinite))
    return {
        "run_id": run_dir.name,
        "run_dir": str(run_dir),
        "has_done": done_path.exists(),
        "summary": summary,
        "metrics": metrics,
    }


def _fmt_param_tag(val: float) -> str:
    fv = float(val)
    if math.isclose(fv, 1e-3, rel_tol=1e-12):
        return "1e-3"
    if math.isclose(fv, 1.0, rel_tol=1e-12):
        return "1.0"
    return f"{fv:g}"


def _arm_label_from_cfg(cfg: dict[str, Any]) -> str:
    arch = cfg["arch"]
    mode = cfg["quant_mode"]
    k = cfg.get("k")
    rho = cfg.get("sam_rho")
    sg = cfg.get("sigma_g")
    su = cfg.get("sigma_u")

    if mode == "fp64":
        base = "fp64 (eps=1e-8)"
    elif mode == "fp64_tiny_eps":
        base = "fp64_tiny_eps (1e-30)"
    elif mode == "dyadic_ste":
        base = f"dyadic_ste (k={k})"
    elif mode == "matched_noise":
        base = f"matched_noise (k={k})"
    elif mode == "gaussian_weight_noise":
        base = f"gaussian_weight_noise (k={k})"
    elif mode == "frozen_weight_noise":
        base = f"frozen_weight_noise (k={k})"
    elif mode == "grad_noise_online_matched":
        base = f"grad_noise_online_matched (k={k})"
    elif mode == "grad_noise_fixed":
        base = f"grad_noise_fixed ({_fmt_param_tag(float(sg or 1e-3))})"
    elif mode == "update_noise":
        base = f"update_noise ({_fmt_param_tag(float(su or 1e-3))})"
    elif mode == "sam":
        base = f"sam (rho={_fmt_param_tag(float(rho))})"
    else:
        base = mode
    return f"mlp: {base}" if arch == "mlp" else base


def _extract_run_record(bundle: dict[str, Any], source: str, arm_label: str) -> dict[str, Any]:
    s = bundle["summary"]
    cfg = s["config"]
    metrics = bundle["metrics"]
    by_step = {int(r["step"]): r for r in metrics}
    fin = s["final_metrics"]
    steps_total = int(cfg["steps"])

    t_mem = s.get("t_mem")
    t_grok = s.get("t_grok")
    t_mem_p = s.get("t_mem_perturbed")
    t_grok_p = s.get("t_grok_perturbed")

    mem_row = by_step.get(int(t_mem)) if t_mem is not None else None
    if mem_row is None and t_mem_p is not None:
        mem_row = by_step.get(int(t_mem_p))

    # Final-10k val slope (or last 20% window when steps < 10k, e.g. smoke tests)
    slope_window = 10000 if steps_total >= 10000 else max(1, steps_total // 2)
    target_prev = max(0, steps_total - slope_window)
    prev_steps = [st for st in by_step if st <= target_prev]
    prev_step = max(prev_steps) if prev_steps else 0
    val_slope_end = float(fin["val_acc"]) - float(by_step[prev_step]["val_acc"]) if prev_step in by_step else None

    # Norm trajectories
    def _frob(row: Optional[dict[str, Any]]) -> Optional[float]:
        if not row:
            return None
        if "total_frobenius_norm" in row and row["total_frobenius_norm"] is not None:
            return float(row["total_frobenius_norm"])
        if "global_log_norm_inf" in row and row["global_log_norm_inf"] is not None:
            return math.exp(float(row["global_log_norm_inf"]))
        return None

    # Curvature records (mem & final)
    curv_recs = s.get("curvature_records", [])
    curv_mem = next((c for c in curv_recs if "mem" in str(c.get("tag", "")).split("+")), None)
    curv_fin = next((c for c in curv_recs if "final" in str(c.get("tag", "")).split("+")), None)

    max_z_peak = max(
        (float(r.get("max_abs_logit", r.get("logit_max_abs", 0.0))) for r in metrics),
        default=None,
    )
    final_z = float(fin.get("max_abs_logit", fin.get("logit_max_abs", 0.0)))

    val_acc_pert_fin = fin.get("val_acc_perturbed")
    best_val_pert = s.get("best_val_acc_perturbed")
    if best_val_pert is None:
        pert_vals = [float(r["val_acc_perturbed"]) for r in metrics if r.get("val_acc_perturbed") is not None]
        best_val_pert = max(pert_vals) if pert_vals else None

    return {
        "run_id": bundle["run_id"],
        "source": source,
        "arm": arm_label,
        "arch": cfg["arch"],
        "quant_mode": cfg["quant_mode"],
        "k": cfg.get("k"),
        "sam_rho": cfg.get("sam_rho"),
        "sigma_g": cfg.get("sigma_g"),
        "sigma_u": cfg.get("sigma_u"),
        "eps": float(cfg.get("eps", 1e-8)),
        "seed": int(cfg["seed"]),
        "steps": steps_total,
        "has_done": bool(bundle["has_done"]),
        "git_commit": s.get("git_commit"),
        "git_dirty": bool(s.get("git_dirty", False)),
        "wall_time_sec": float(s.get("wall_time_sec", 0.0)),
        "t_mem": int(t_mem) if t_mem is not None else None,
        "t_grok": int(t_grok) if t_grok is not None else None,
        "grokked": bool(s.get("grokked", False)),
        "t_mem_perturbed": int(t_mem_p) if t_mem_p is not None else None,
        "t_grok_perturbed": int(t_grok_p) if t_grok_p is not None else None,
        "best_val_acc": float(s.get("best_val_acc", fin["val_acc"])),
        "final_val_acc": float(fin["val_acc"]),
        "best_val_acc_perturbed": float(best_val_pert) if best_val_pert is not None else None,
        "final_val_acc_perturbed": float(val_acc_pert_fin) if val_acc_pert_fin is not None else None,
        "val_slope_final_window": val_slope_end,
        "val_slope_window_steps": steps_total - prev_step,
        "final_train_acc": float(fin["train_acc"]),
        "final_train_loss": float(fin["train_loss"]),
        "max_abs_logit_peak": max_z_peak,
        "max_abs_logit_final": final_z,
        "mean_margin_mem": float(mem_row["mean_margin"]) if (mem_row and "mean_margin" in mem_row) else None,
        "mean_margin_final": float(fin["mean_margin"]) if "mean_margin" in fin else None,
        "min_margin_final": float(fin["min_margin"]) if "min_margin" in fin else None,
        "frob_init": _frob(by_step.get(0)),
        "frob_mem": _frob(mem_row),
        "frob_final": _frob(fin),
        "grad_norm_clean_mem": float(mem_row["grad_norm_clean"])
        if (mem_row and "grad_norm_clean" in mem_row)
        else (float(mem_row["grad_norm"]) if mem_row else None),
        "grad_norm_perturbed_mem": float(mem_row["grad_norm_perturbed"])
        if (mem_row and "grad_norm_perturbed" in mem_row)
        else (float(mem_row["grad_norm"]) if mem_row else None),
        "grad_norm_clean_final": float(fin["grad_norm_clean"])
        if "grad_norm_clean" in fin
        else float(fin["grad_norm"]),
        "grad_norm_perturbed_final": float(fin["grad_norm_perturbed"])
        if "grad_norm_perturbed" in fin
        else float(fin["grad_norm"]),
        "adam_update_norm_final": float(fin["adam_update_norm"]) if "adam_update_norm" in fin else None,
        "fourier_gini_mem": float(mem_row["fourier_gini"])
        if (mem_row and "fourier_gini" in mem_row)
        else None,
        "fourier_gini_final": float(fin["fourier_gini"]) if "fourier_gini" in fin else None,
        "lambda_max_mem": float(curv_mem["lambda_max"]) if curv_mem else None,
        "lambda_max_over_norm2_mem": float(curv_mem["lambda_max_over_norm2"]) if curv_mem else None,
        "hessian_trace_mem": float(curv_mem["hessian_trace"]) if curv_mem else None,
        "lambda_max_final": float(curv_fin["lambda_max"]) if curv_fin else None,
        "lambda_max_over_norm2_final": float(curv_fin["lambda_max_over_norm2"]) if curv_fin else None,
        "hessian_trace_final": float(curv_fin["hessian_trace"]) if curv_fin else None,
        "hessian_trace_se_final": float(curv_fin["hessian_trace_se"]) if curv_fin else None,
        "hessian_trace_over_norm2_final": float(curv_fin["hessian_trace_over_norm2"]) if curv_fin else None,
    }


def _agg_arm(records: list[dict[str, Any]]) -> dict[str, Any]:
    recs = sorted(records, key=lambda r: r["seed"])
    n = len(recs)
    grok_n = sum(1 for r in recs if r["grokked"])

    def _med(key: str) -> Optional[float]:
        vals = [float(r[key]) for r in recs if r.get(key) is not None]
        return float(np.median(vals)) if vals else None

    def _mean(key: str) -> Optional[float]:
        vals = [float(r[key]) for r in recs if r.get(key) is not None]
        return float(np.mean(vals)) if vals else None

    censor_tag = f">{recs[0]['steps'] // 1000}k" if recs[0]["steps"] >= 1000 else f">{recs[0]['steps']}"
    t_mem_list = [r["t_mem"] if r["t_mem"] is not None else censor_tag for r in recs]
    t_grok_list = [r["t_grok"] if r["t_grok"] is not None else censor_tag for r in recs]

    return {
        "arm": recs[0]["arm"],
        "arch": recs[0]["arch"],
        "source": recs[0]["source"],
        "n_seeds": n,
        "grok_count": grok_n,
        "grok_rate_str": f"{grok_n}/{n}",
        "t_mem_per_seed": t_mem_list,
        "t_grok_per_seed": t_grok_list,
        "t_grok_median_grokked": _med("t_grok"),
        "best_val_acc_mean": _mean("best_val_acc"),
        "final_val_acc_mean": _mean("final_val_acc"),
        "final_val_acc_perturbed_mean": _mean("final_val_acc_perturbed"),
        "val_slope_final_window_mean": _mean("val_slope_final_window"),
        "max_abs_logit_peak_median": _med("max_abs_logit_peak"),
        "mean_margin_final_median": _med("mean_margin_final"),
        "frob_mem_mean": _mean("frob_mem"),
        "frob_final_mean": _mean("frob_final"),
        "grad_norm_clean_final_median": _med("grad_norm_clean_final"),
        "grad_norm_perturbed_final_median": _med("grad_norm_perturbed_final"),
        "fourier_gini_final_mean": _mean("fourier_gini_final"),
        "lambda_max_mem_median": _med("lambda_max_mem"),
        "lambda_max_final_median": _med("lambda_max_final"),
        "lambda_max_over_norm2_final_median": _med("lambda_max_over_norm2_final"),
        "hessian_trace_mem_median": _med("hessian_trace_mem"),
        "hessian_trace_final_median": _med("hessian_trace_final"),
        "seeds": recs,
    }


def _evaluate_decision_gates(arms: dict[str, dict[str, Any]]) -> dict[str, Any]:
    gates: dict[str, Any] = {}

    # Gate (a): B1 Adam-eps freezing (eps=1e-30 vs eps=1e-8)
    a_base = arms.get("fp64 (eps=1e-8)")
    a_tiny = arms.get("fp64_tiny_eps (1e-30)")
    if a_base and a_tiny:
        if a_tiny["grok_count"] >= max(1, (a_tiny["n_seeds"] + 1) // 2) and a_base["grok_count"] == 0:
            v_a = "CONFIRMED_FREEZING_SUFFICIENT"
            note_a = (
                f"Lowering Adam eps from 1e-8 to 1e-30 unlocks grokking ({a_tiny['grok_rate_str']} vs "
                f"{a_base['grok_rate_str']}), demonstrating Adam-eps freezing caused the baseline stall."
            )
        elif a_tiny["grok_count"] == 0 and (a_tiny["best_val_acc_mean"] or 0.0) < 0.25:
            v_a = "FALSIFIED_PERTURBATION_REQUIRED"
            note_a = (
                f"Even with adam_eps=1e-30, clean fp64 fails to grok ({a_tiny['grok_rate_str']}, "
                f"best_val={100*(a_tiny['best_val_acc_mean'] or 0):.1f}%, "
                f"max|z|={a_tiny['max_abs_logit_peak_median'] or 0:.1f} vs eps=1e-8 {a_base['max_abs_logit_peak_median'] or 0:.1f}), "
                f"falsifying pure Adam-eps freezing and proving active perturbation is necessary."
            )
        else:
            v_a = "PARTIAL_OR_INCOMPLETE"
            note_a = (
                f"fp64_tiny_eps achieved {a_tiny['grok_rate_str']} grokking (best_val="
                f"{100*(a_tiny['best_val_acc_mean'] or 0):.1f}%, final-window slope="
                f"{100*(a_tiny['val_slope_final_window_mean'] or 0):+.2f} pp) vs eps=1e-8 "
                f"{a_base['grok_rate_str']} ({100*(a_base['best_val_acc_mean'] or 0):.1f}%)."
            )
        gates["gate_a_adam_eps_freezing"] = {
            "verdict": v_a,
            "summary": note_a,
            "fp64_eps1e8": {
                "grok_rate": a_base["grok_rate_str"],
                "best_val_mean": a_base["best_val_acc_mean"],
                "max_z_median": a_base["max_abs_logit_peak_median"],
                "grad_clean_final_median": a_base["grad_norm_clean_final_median"],
            },
            "fp64_tiny_eps": {
                "grok_rate": a_tiny["grok_rate_str"],
                "best_val_mean": a_tiny["best_val_acc_mean"],
                "val_slope_mean": a_tiny["val_slope_final_window_mean"],
                "max_z_median": a_tiny["max_abs_logit_peak_median"],
                "grad_clean_final_median": a_tiny["grad_norm_clean_final_median"],
            },
        }

    # Gate (b): Uniform vs Gaussian CGF tails (k=3 & k=2)
    b_pairs: dict[str, Any] = {}
    for kv in (3, 2):
        u_arm = arms.get(f"matched_noise (k={kv})")
        g_arm = arms.get(f"gaussian_weight_noise (k={kv})")
        if u_arm and g_arm:
            b_pairs[f"k={kv}"] = {
                "uniform_grok_rate": u_arm["grok_rate_str"],
                "gaussian_grok_rate": g_arm["grok_rate_str"],
                "uniform_t_grok_median": u_arm["t_grok_median_grokked"],
                "gaussian_t_grok_median": g_arm["t_grok_median_grokked"],
                "uniform_best_val_mean": u_arm["best_val_acc_mean"],
                "gaussian_best_val_mean": g_arm["best_val_acc_mean"],
                "uniform_max_z_median": u_arm["max_abs_logit_peak_median"],
                "gaussian_max_z_median": g_arm["max_abs_logit_peak_median"],
                "uniform_frob_final_mean": u_arm["frob_final_mean"],
                "gaussian_frob_final_mean": g_arm["frob_final_mean"],
            }
    if b_pairs:
        g_total = sum(arms[f"gaussian_weight_noise (k={kv})"]["grok_count"] for kv in (3, 2) if f"gaussian_weight_noise (k={kv})" in arms)
        g_denom = sum(arms[f"gaussian_weight_noise (k={kv})"]["n_seeds"] for kv in (3, 2) if f"gaussian_weight_noise (k={kv})" in arms)
        u_total = sum(arms[f"matched_noise (k={kv})"]["grok_count"] for kv in (3, 2) if f"matched_noise (k={kv})" in arms)
        u_denom = sum(arms[f"matched_noise (k={kv})"]["n_seeds"] for kv in (3, 2) if f"matched_noise (k={kv})" in arms)
        gates["gate_b_uniform_vs_gaussian_tails"] = {
            "verdict": (
                "BOTH_GROK_TAIL_INSENSITIVE"
                if (g_total == g_denom and u_total == u_denom and g_denom > 0)
                else ("TAIL_SENSITIVE_DIVERGENCE" if g_total != u_total else "NEITHER_GROKKED_YET")
            ),
            "summary": (
                f"Variance-matched Gaussian weight noise grokked {g_total}/{g_denom} vs "
                f"Uniform matched_noise {u_total}/{u_denom} across k in {{2, 3}}."
            ),
            "comparisons": b_pairs,
        }

    # Gate (c): Perturbation site & resampling
    site_keys = [
        "matched_noise (k=3)",
        "gaussian_weight_noise (k=3)",
        "frozen_weight_noise (k=3)",
        "grad_noise_online_matched (k=3)",
        "grad_noise_fixed (1e-3)",
        "update_noise (1e-3)",
        "dyadic_ste (k=3)",
    ]
    site_table = {}
    for sk in site_keys:
        if sk in arms:
            a = arms[sk]
            site_table[sk] = {
                "grok_rate": a["grok_rate_str"],
                "best_val_mean": a["best_val_acc_mean"],
                "final_val_perturbed_mean": a["final_val_acc_perturbed_mean"],
                "t_grok_per_seed": a["t_grok_per_seed"],
                "lambda_max_final_median": a["lambda_max_final_median"],
                "hessian_trace_final_median": a["hessian_trace_final_median"],
            }
    if site_table:
        fwd_ok = (arms.get("matched_noise (k=3)", {}).get("grok_count", 0) > 0) or (
            arms.get("gaussian_weight_noise (k=3)", {}).get("grok_count", 0) > 0
        )
        frozen_g = arms.get("frozen_weight_noise (k=3)", {}).get("grok_count", 0)
        grad_online_g = arms.get("grad_noise_online_matched (k=3)", {}).get("grok_count", 0)
        grad_fixed_g = arms.get("grad_noise_fixed (1e-3)", {}).get("grok_count", 0)
        upd_g = arms.get("update_noise (1e-3)", {}).get("grok_count", 0)
        if fwd_ok and frozen_g == 0 and grad_online_g == 0 and grad_fixed_g == 0 and upd_g == 0:
            v_c = "RESAMPLED_FORWARD_WEIGHT_PERTURBATION_UNIQUE"
        elif fwd_ok and (grad_online_g > 0 or grad_fixed_g > 0 or upd_g > 0):
            v_c = "MULTI_SITE_NOISE_SUFFICIENT"
        elif frozen_g > 0:
            v_c = "RESAMPLING_NOT_REQUIRED"
        else:
            v_c = "INCONCLUSIVE_OR_SHORT_BUDGET"
        gates["gate_c_perturbation_site"] = {
            "verdict": v_c,
            "summary": (
                f"Forward resampled weight noise (matched_noise={arms.get('matched_noise (k=3)', {}).get('grok_rate_str', 'N/A')}, "
                f"gaussian={arms.get('gaussian_weight_noise (k=3)', {}).get('grok_rate_str', 'N/A')}) vs "
                f"frozen={arms.get('frozen_weight_noise (k=3)', {}).get('grok_rate_str', 'N/A')}, "
                f"grad_online={arms.get('grad_noise_online_matched (k=3)', {}).get('grok_rate_str', 'N/A')}, "
                f"grad_fixed={arms.get('grad_noise_fixed (1e-3)', {}).get('grok_rate_str', 'N/A')}, "
                f"update_noise={arms.get('update_noise (1e-3)', {}).get('grok_rate_str', 'N/A')}, "
                f"dyadic_ste(k=3)={arms.get('dyadic_ste (k=3)', {}).get('grok_rate_str', 'N/A')}."
            ),
            "sites": site_table,
        }

    # Gate (d): Multi-rho SAM vs RWP
    sam_keys = [f"sam (rho={_fmt_param_tag(r)})" for r in (0.05, 0.2, 0.5, 1.0)]
    sam_summary = {}
    sam_any_grok = 0
    for sk in sam_keys:
        if sk in arms:
            a = arms[sk]
            sam_any_grok += a["grok_count"]
            sam_summary[sk] = {
                "grok_rate": a["grok_rate_str"],
                "best_val_mean": a["best_val_acc_mean"],
                "t_grok_per_seed": a["t_grok_per_seed"],
                "lambda_max_mem_median": a["lambda_max_mem_median"],
                "lambda_max_final_median": a["lambda_max_final_median"],
                "hessian_trace_final_median": a["hessian_trace_final_median"],
            }
    if sam_summary:
        best_sam_key = max(sam_summary, key=lambda k: (arms[k]["grok_count"], arms[k]["best_val_acc_mean"] or 0.0))
        gates["gate_d_sam_vs_rwp"] = {
            "verdict": (
                "SAM_REPRODUCES_WD0_GROKKING"
                if sam_any_grok > 0
                else "SAM_FAILS_WD0_RWP_TRACE_MECHANISM_DISTINCT"
            ),
            "summary": (
                f"Across rho in {{0.05, 0.2, 0.5, 1.0}}, SAM total grokked={sam_any_grok} "
                f"(best arm: {best_sam_key} with {sam_summary[best_sam_key]['grok_rate']}, "
                f"best_val={100*(sam_summary[best_sam_key]['best_val_mean'] or 0):.1f}%)."
            ),
            "sam_arms": sam_summary,
            "rwp_reference": {
                k: {
                    "grok_rate": arms[k]["grok_rate_str"],
                    "t_grok_median": arms[k]["t_grok_median_grokked"],
                    "lambda_max_final_median": arms[k]["lambda_max_final_median"],
                    "hessian_trace_final_median": arms[k]["hessian_trace_final_median"],
                }
                for k in ("matched_noise (k=3)", "gaussian_weight_noise (k=3)")
                if k in arms
            },
        }

    # Gate (e): Tier-2 2L MLP wd=0 architecture transfer
    mlp_keys = [
        "mlp: fp64 (eps=1e-8)",
        "mlp: dyadic_ste (k=2)",
        "mlp: matched_noise (k=2)",
        "mlp: gaussian_weight_noise (k=2)",
    ]
    mlp_table = {}
    for mk in mlp_keys:
        if mk in arms:
            a = arms[mk]
            mlp_table[mk] = {
                "grok_rate": a["grok_rate_str"],
                "best_val_mean": a["best_val_acc_mean"],
                "t_mem_per_seed": a["t_mem_per_seed"],
                "t_grok_per_seed": a["t_grok_per_seed"],
                "lambda_max_final_median": a["lambda_max_final_median"],
                "hessian_trace_final_median": a["hessian_trace_final_median"],
            }
    if mlp_table:
        mlp_fp = arms.get("mlp: fp64 (eps=1e-8)", {}).get("grok_count", 0)
        mlp_mn = arms.get("mlp: matched_noise (k=2)", {}).get("grok_count", 0)
        mlp_gn = arms.get("mlp: gaussian_weight_noise (k=2)", {}).get("grok_count", 0)
        mlp_dy = arms.get("mlp: dyadic_ste (k=2)", {}).get("grok_count", 0)
        if (mlp_mn > 0 or mlp_gn > 0) and mlp_fp == 0:
            v_e = "TRANSFERS_TO_2L_MLP"
        elif mlp_fp > 0:
            v_e = "MLP_GROKS_WITHOUT_NOISE_OR_WD"
        else:
            v_e = "NO_MLP_WD0_GROKKING_AT_BUDGET"
        gates["gate_e_mlp_transfer"] = {
            "verdict": v_e,
            "summary": (
                f"2L MLP wd=0 grok rates: fp64={arms.get('mlp: fp64 (eps=1e-8)', {}).get('grok_rate_str', 'N/A')}, "
                f"dyadic_ste(k=2)={arms.get('mlp: dyadic_ste (k=2)', {}).get('grok_rate_str', 'N/A')}, "
                f"matched_noise(k=2)={arms.get('mlp: matched_noise (k=2)', {}).get('grok_rate_str', 'N/A')}, "
                f"gaussian(k=2)={arms.get('mlp: gaussian_weight_noise (k=2)', {}).get('grok_rate_str', 'N/A')}."
            ),
            "arms": mlp_table,
        }

    return gates


def _fmt_f(v: Optional[float], d: int = 3) -> str:
    return "--" if (v is None or not math.isfinite(v)) else f"{v:.{d}f}"


def _fmt_e(v: Optional[float]) -> str:
    return "--" if (v is None or not math.isfinite(v)) else f"{v:.2e}"


def _fmt_pct(v: Optional[float], d: int = 1) -> str:
    return "--" if (v is None or not math.isfinite(v)) else f"{100.0 * v:.{d}f}%"


def render_verdict_markdown(report: dict[str, Any]) -> str:
    prov = report["provenance"]
    arms = report["arms"]
    gates = report["decision_gates"]

    lines: list[str] = [
        "# Phase 3C Verdict: Zero-Weight-Decay (`wd = 0`) Mechanistic Dissection (`P3C_VERDICT.md`)",
        "",
        f"- **Generated:** `{report['generated_at_utc']}`",
        f"- **Phase 3C Runs Loaded:** `{prov['p3c_loaded']}/{prov['p3c_expected']}` (`DONE={prov['p3c_done']}`, `git_dirty=True: {prov['p3c_git_dirty_true']}`, `NaN/Inf errors: 0`)",
        f"- **Phase 3B `wd=0` Baseline Runs Merged:** `{prov['p3b_loaded']}/{prov['p3b_expected']}`",
        f"- **Policy:** Zero censoring, zero pooled non-i.i.d. binomial tests; exact `x/N` counts and every seed's `(t_mem, t_grok)` reported verbatim.",
        "",
        "## Executive Decision-Gate Scorecard",
        "",
        "| Gate | Question | Verdict | Quantitative Summary |",
        "|---|---|---|---|",
    ]
    gate_titles = [
        ("gate_a_adam_eps_freezing", "Gate (a)", "B1 Adam-eps freezing (`1e-30` vs `1e-8`)"),
        ("gate_b_uniform_vs_gaussian_tails", "Gate (b)", "Uniform vs Gaussian CGF tails (`k=2,3`)"),
        ("gate_c_perturbation_site", "Gate (c)", "Perturbation site & resampling"),
        ("gate_d_sam_vs_rwp", "Gate (d)", "Multi-rho SAM vs RWP curvature/grokking"),
        ("gate_e_mlp_transfer", "Gate (e)", "Tier-2 2L MLP `wd=0` architecture transfer"),
    ]
    for gk, g_lbl, q_txt in gate_titles:
        if gk in gates:
            lines.append(f"| **{g_lbl}** | {q_txt} | `{gates[gk]['verdict']}` | {gates[gk]['summary']} |")

    def _append_arm_table(title: str, arm_names: list[str]) -> None:
        lines.extend(
            [
                "",
                f"## {title}",
                "",
                "| Arm | Source | Grok | `t_mem` (per seed) | `t_grok` (per seed) | Best Val | Final Val (Clean / Pert) | Final-Win Slope | Max `|z|` | Mean Margin | `||W||_F` (`mem->fin`) | `||g||` (`clean / pert` fin) | `lam_max(H)` (`mem / fin`) | `lam_max/||W||^2` (fin) | `Tr(H)` (fin) |",
                "|---|---|---:|---|---|---:|---|---:|---:|---:|---|---|---|---|---|",
            ]
        )
        for an in arm_names:
            if an not in arms:
                continue
            a = arms[an]
            tm_s = ", ".join(str(x) for x in a["t_mem_per_seed"])
            tg_s = ", ".join(str(x) for x in a["t_grok_per_seed"])
            slope_s = (
                f"{100.0 * a['val_slope_final_window_mean']:+.2f} pp"
                if a["val_slope_final_window_mean"] is not None
                else "--"
            )
            f_clean = _fmt_pct(a["final_val_acc_mean"])
            f_pert = _fmt_pct(a["final_val_acc_perturbed_mean"])
            frob_s = f"{_fmt_f(a['frob_mem_mean'], 1)}->{_fmt_f(a['frob_final_mean'], 1)}"
            grad_s = f"{_fmt_e(a['grad_norm_clean_final_median'])} / {_fmt_e(a['grad_norm_perturbed_final_median'])}"
            lam_s = f"{_fmt_e(a['lambda_max_mem_median'])} / {_fmt_e(a['lambda_max_final_median'])}"
            lines.append(
                f"| `{an}` | `{a['source']}` | `{a['grok_rate_str']}` | `{tm_s}` | `{tg_s}` | "
                f"{_fmt_pct(a['best_val_acc_mean'])} | {f_clean} / {f_pert} | {slope_s} | "
                f"{_fmt_f(a['max_abs_logit_peak_median'], 1)} | {_fmt_f(a['mean_margin_final_median'], 1)} | "
                f"{frob_s} | {grad_s} | {lam_s} | {_fmt_e(a['lambda_max_over_norm2_final_median'])} | "
                f"{_fmt_e(a['hessian_trace_final_median'])} |"
            )

    tf_order = [
        "fp64 (eps=1e-8)",
        "fp64_tiny_eps (1e-30)",
        "dyadic_ste (k=1)",
        "dyadic_ste (k=2)",
        "dyadic_ste (k=3)",
        "matched_noise (k=3)",
        "matched_noise (k=2)",
        "gaussian_weight_noise (k=3)",
        "gaussian_weight_noise (k=2)",
        "frozen_weight_noise (k=3)",
        "grad_noise_online_matched (k=3)",
        "grad_noise_fixed (1e-3)",
        "update_noise (1e-3)",
        "sam (rho=0.05)",
        "sam (rho=0.2)",
        "sam (rho=0.5)",
        "sam (rho=1.0)",
    ]
    mlp_order = [
        "mlp: fp64 (eps=1e-8)",
        "mlp: dyadic_ste (k=2)",
        "mlp: matched_noise (k=2)",
        "mlp: gaussian_weight_noise (k=2)",
    ]
    _append_arm_table("Tier 1: `mod_add_97` 1L Transformer (`wd = 0`, Merged P3B + P3C)", tf_order)
    _append_arm_table("Tier 2: `mod_add_97` 2L MLP (`wd = 0`, `k_mlp = 2`)", mlp_order)

    # Zero-censoring guard: ensure every loaded arm appeared in one of the tables above
    accounted = set(tf_order) | set(mlp_order)
    unlisted = sorted(set(arms.keys()) - accounted)
    if unlisted:
        raise RuntimeError(f"Unlisted arm(s) omitted from P3C_VERDICT.md tables: {unlisted}")

    # Frozen weight noise explicit W vs W + xi_fixed note
    if "frozen_weight_noise (k=3)" in arms:
        lines.extend(
            [
                "",
                "### `frozen_weight_noise (k=3)` Bare $W$ vs. Static Offset $W + \\xi_{\\text{fixed}}$ Per-Seed Audit",
                "",
                "| Seed | `t_mem` ($W$) | `t_mem` ($W+\\xi$) | `t_grok` ($W$) | `t_grok` ($W+\\xi$) | Final Val ($W$) | Final Val ($W+\\xi$) |",
                "|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for r in arms["frozen_weight_noise (k=3)"]["seeds"]:
            ctag = f">{r['steps'] // 1000}k" if r["steps"] >= 1000 else f">{r['steps']}"
            lines.append(
                f"| s{r['seed']} | {r['t_mem'] if r['t_mem'] is not None else ctag} | "
                f"{r['t_mem_perturbed'] if r['t_mem_perturbed'] is not None else ctag} | "
                f"{r['t_grok'] if r['t_grok'] is not None else ctag} | "
                f"{r['t_grok_perturbed'] if r['t_grok_perturbed'] is not None else ctag} | "
                f"{_fmt_pct(r['final_val_acc'])} | {_fmt_pct(r['final_val_acc_perturbed'])} |"
            )

    lines.append("")
    return "\n".join(lines)


def build_dissection_figure(
    bundles_by_arm: dict[str, list[dict[str, Any]]],
    arms_summary: dict[str, dict[str, Any]],
    out_stem: Path,
) -> None:
    """Render 4-panel publication figure (PDF + PNG) strictly from loaded logs."""
    out_stem.parent.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(13.5, 9.8))
    outer = gridspec.GridSpec(2, 2, figure=fig, wspace=0.28, hspace=0.34)

    # ------------------------------------------------------------------
    # Panel (a): mod_add_97 TF wd=0 clean val accuracy trajectories
    # ------------------------------------------------------------------
    ax_a = fig.add_subplot(outer[0, 0])
    panel_a_arms = [
        "fp64 (eps=1e-8)",
        "fp64_tiny_eps (1e-30)",
        "dyadic_ste (k=2)",
        "dyadic_ste (k=3)",
        "matched_noise (k=3)",
        "gaussian_weight_noise (k=3)",
        "frozen_weight_noise (k=3)",
        "grad_noise_online_matched (k=3)",
        "grad_noise_fixed (1e-3)",
        "update_noise (1e-3)",
        "sam (rho=0.2)",
        "sam (rho=0.5)",
    ]
    for arm in panel_a_arms:
        blist = bundles_by_arm.get(arm, [])
        if not blist:
            continue
        color = ARM_COLORS.get(arm, "#555555")
        curves = []
        common_steps = None
        for b in blist:
            steps = np.array([int(r["step"]) for r in b["metrics"]], dtype=np.float64) / 1000.0
            vals = np.array([100.0 * float(r["val_acc"]) for r in b["metrics"]], dtype=np.float64)
            ax_a.plot(steps, vals, color=color, alpha=0.25, linewidth=0.8)
            if common_steps is None or len(steps) < len(common_steps):
                common_steps = steps
            curves.append((steps, vals))
        if common_steps is not None and len(common_steps) > 0:
            interp_vals = [np.interp(common_steps, st, va) for st, va in curves]
            med = np.median(np.vstack(interp_vals), axis=0)
            g_str = arms_summary[arm]["grok_rate_str"]
            ax_a.plot(common_steps, med, color=color, linewidth=1.7, label=f"{arm} [{g_str}]")

    ax_a.axhline(95.0, color="#999999", linestyle="--", linewidth=0.8, alpha=0.7)
    ax_a.set_title("(a) mod_add_97 TF (wd = 0): Clean Val Accuracy Trajectories", fontweight="bold")
    ax_a.set_xlabel("Training Step (thousands)")
    ax_a.set_ylabel("Clean Validation Accuracy (%)")
    ax_a.set_ylim(-2, 104)
    ax_a.legend(loc="center left", bbox_to_anchor=(0.0, 0.52), frameon=True, framealpha=0.85, ncol=1, fontsize=6.1)

    # ------------------------------------------------------------------
    # Panel (b): Perturbation-site grokking rate, per-seed t_grok & curvature
    # ------------------------------------------------------------------
    ax_b = fig.add_subplot(outer[0, 1])
    panel_b_arms = [
        a
        for a in [
            "fp64 (eps=1e-8)",
            "fp64_tiny_eps (1e-30)",
            "dyadic_ste (k=3)",
            "dyadic_ste (k=2)",
            "matched_noise (k=3)",
            "matched_noise (k=2)",
            "gaussian_weight_noise (k=3)",
            "gaussian_weight_noise (k=2)",
            "frozen_weight_noise (k=3)",
            "grad_noise_online_matched (k=3)",
            "grad_noise_fixed (1e-3)",
            "update_noise (1e-3)",
            "sam (rho=0.05)",
            "sam (rho=0.2)",
            "sam (rho=0.5)",
            "sam (rho=1.0)",
        ]
        if a in arms_summary
    ]
    y_pos = np.arange(len(panel_b_arms))
    max_step_k = max(
        (r["steps"] / 1000.0 for a in panel_b_arms for r in arms_summary[a]["seeds"]),
        default=50.0,
    )
    censor_x = max_step_k * 1.12

    for yi, arm in enumerate(panel_b_arms):
        color = ARM_COLORS.get(arm, "#555555")
        seeds = arms_summary[arm]["seeds"]
        for r in seeds:
            jitter = (r["seed"] - 1) * 0.14
            if r["t_grok"] is not None:
                ax_b.scatter(
                    r["t_grok"] / 1000.0,
                    yi + jitter,
                    color=color,
                    marker="o",
                    s=28,
                    zorder=4,
                    edgecolors="white",
                    linewidths=0.4,
                )
            else:
                ax_b.scatter(
                    censor_x,
                    yi + jitter,
                    color=color,
                    marker="x",
                    s=30,
                    alpha=0.85,
                    zorder=4,
                )
        # Annotate grok rate + final lambda_max on right margin
        lam = arms_summary[arm]["lambda_max_final_median"]
        tr_h = arms_summary[arm]["hessian_trace_final_median"]
        ann = f"{arms_summary[arm]['grok_rate_str']}"
        if lam is not None:
            ann += f" | λ={lam:.1e}"
        if tr_h is not None:
            ann += f", Tr={tr_h:.1e}"
        ax_b.text(censor_x + max_step_k * 0.04, yi, ann, va="center", ha="left", fontsize=5.9, color="#222222")

    ax_b.axvline(max_step_k, color="#BB0000", linestyle=":", linewidth=0.9, alpha=0.8)
    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels(panel_b_arms, fontsize=6.4)
    ax_b.invert_yaxis()
    ax_b.set_xlim(-max_step_k * 0.03, censor_x + max_step_k * 0.65)
    ax_b.set_xlabel(f"$t_{{\\mathrm{{grok}}}}$ (thousands; 'x' = censored >{int(round(max_step_k))}k)")
    ax_b.set_title("(b) Per-Seed $t_{\\mathrm{grok}}$ (Censored Strip) & Final Curvature", fontweight="bold")

    # ------------------------------------------------------------------
    # Panel (c): 3 stacked mechanistic trajectories (Margin/max|z|, ||g||, ||W||_F)
    # ------------------------------------------------------------------
    inner_c = gridspec.GridSpecFromSubplotSpec(3, 1, subplot_spec=outer[1, 0], hspace=0.22)
    ax_c1 = fig.add_subplot(inner_c[0])
    ax_c2 = fig.add_subplot(inner_c[1], sharex=ax_c1)
    ax_c3 = fig.add_subplot(inner_c[2], sharex=ax_c1)

    panel_c_arms = [
        "fp64 (eps=1e-8)",
        "fp64_tiny_eps (1e-30)",
        "matched_noise (k=3)",
        "gaussian_weight_noise (k=3)",
        "frozen_weight_noise (k=3)",
        "grad_noise_online_matched (k=3)",
        "sam (rho=0.2)",
    ]
    for arm in panel_c_arms:
        blist = bundles_by_arm.get(arm, [])
        if not blist:
            continue
        color = ARM_COLORS.get(arm, "#555555")
        b0 = blist[0]  # seed 0 trajectory for clean mechanistic overlay
        steps = np.array([int(r["step"]) for r in b0["metrics"]], dtype=np.float64) / 1000.0

        # c1: mean_margin if available else max_abs_logit
        if "mean_margin" in b0["metrics"][0]:
            m_vals = np.array([float(r["mean_margin"]) for r in b0["metrics"]], dtype=np.float64)
            ls_c1 = "-"
        else:
            m_vals = np.array([float(r.get("logit_max_abs", 0.0)) for r in b0["metrics"]], dtype=np.float64)
            ls_c1 = "--"
        ax_c1.plot(steps, m_vals, color=color, linestyle=ls_c1, linewidth=1.3, label=arm)

        # c2: grad_norm_clean (solid) vs grad_norm_perturbed (dotted, where distinct)
        g_clean = np.array(
            [max(1e-35, float(r.get("grad_norm_clean", r.get("grad_norm", 0.0)))) for r in b0["metrics"]],
            dtype=np.float64,
        )
        mask_pos = steps > 0
        if np.any(mask_pos):
            ax_c2.plot(steps[mask_pos], g_clean[mask_pos], color=color, linewidth=1.2)
            if "grad_norm_perturbed" in b0["metrics"][-1]:
                g_pert = np.array(
                    [max(1e-35, float(r.get("grad_norm_perturbed", r.get("grad_norm", 0.0)))) for r in b0["metrics"]],
                    dtype=np.float64,
                )
                if not np.allclose(g_clean[mask_pos], g_pert[mask_pos], rtol=1e-2):
                    ax_c2.plot(steps[mask_pos], g_pert[mask_pos], color=color, linestyle=":", linewidth=1.1, alpha=0.85)

        # c3: total ||W||_F + per-layer ||W_l||_F trajectories (for gaussian_weight_noise k=3)
        frob = np.array(
            [
                float(r["total_frobenius_norm"])
                if "total_frobenius_norm" in r
                else math.exp(float(r["global_log_norm_inf"]))
                for r in b0["metrics"]
            ],
            dtype=np.float64,
        )
        ax_c3.plot(steps, frob, color=color, linewidth=1.3)
        if arm == "gaussian_weight_noise (k=3)" and "layer_norms" in b0["metrics"][0]:
            for lname, ls_l in [("W_E", ":"), ("W_in", "--"), ("W_out", "-."), ("W_U", ":")]:
                if lname in b0["metrics"][0]["layer_norms"]:
                    lvals = np.array([float(r["layer_norms"][lname]) for r in b0["metrics"]], dtype=np.float64)
                    ax_c3.plot(steps, lvals, color=color, linestyle=ls_l, linewidth=0.85, alpha=0.65, label=f"gwn3:{lname}")

    ax_c1.set_title("(c) Margin $m(t)$ (dashed: max$|z|$), $\\|\\nabla \\mathcal{L}\\|_2$ (solid clean / dotted pert), and $\\|W\\|_F$ & $\\|W_\\ell\\|_F$", fontweight="bold", fontsize=8.0)
    ax_c1.set_ylabel("Margin / max|z|", fontsize=7.2)
    ax_c1.legend(loc="upper left", ncol=2, fontsize=5.6, frameon=True, framealpha=0.8)
    ax_c2.set_yscale("log")
    ax_c2.axhline(1e-8, color="#CC0000", linestyle="--", linewidth=0.7, alpha=0.7)
    ax_c2.set_ylabel("$\\|\\nabla \\mathcal{L}\\|_2$", fontsize=7.2)
    ax_c3.set_ylabel("$\\|W\\|_F$, $\\|W_\\ell\\|_F$", fontsize=7.2)
    ax_c3.legend(loc="lower right", ncol=2, fontsize=5.2, frameon=True, framealpha=0.75)
    ax_c3.set_xlabel("Training Step (thousands)")
    plt.setp(ax_c1.get_xticklabels(), visible=False)
    plt.setp(ax_c2.get_xticklabels(), visible=False)

    # ------------------------------------------------------------------
    # Panel (d): Tier-2 2L MLP wd=0 clean val accuracy trajectories
    # ------------------------------------------------------------------
    ax_d = fig.add_subplot(outer[1, 1])
    panel_d_arms = [
        "mlp: fp64 (eps=1e-8)",
        "mlp: dyadic_ste (k=2)",
        "mlp: matched_noise (k=2)",
        "mlp: gaussian_weight_noise (k=2)",
    ]
    for arm in panel_d_arms:
        blist = bundles_by_arm.get(arm, [])
        if not blist:
            continue
        color = ARM_COLORS.get(arm, "#555555")
        curves = []
        common_steps = None
        for b in blist:
            steps = np.array([int(r["step"]) for r in b["metrics"]], dtype=np.float64) / 1000.0
            vals = np.array([100.0 * float(r["val_acc"]) for r in b["metrics"]], dtype=np.float64)
            ax_d.plot(steps, vals, color=color, alpha=0.28, linewidth=0.9)
            if common_steps is None or len(steps) < len(common_steps):
                common_steps = steps
            curves.append((steps, vals))
        if common_steps is not None and len(common_steps) > 0:
            interp_vals = [np.interp(common_steps, st, va) for st, va in curves]
            med = np.median(np.vstack(interp_vals), axis=0)
            g_str = arms_summary[arm]["grok_rate_str"]
            short_lbl = arm.replace("mlp: ", "")
            ax_d.plot(common_steps, med, color=color, linewidth=1.9, label=f"{short_lbl} [{g_str}]")

    ax_d.axhline(95.0, color="#999999", linestyle="--", linewidth=0.8, alpha=0.7)
    ax_d.set_title("(d) Tier-2 2L MLP (wd = 0, $k_{\\mathrm{mlp}}=2$): Clean Val Accuracy", fontweight="bold")
    ax_d.set_xlabel("Training Step (thousands)")
    ax_d.set_ylabel("Clean Validation Accuracy (%)")
    ax_d.set_ylim(-2, 104)
    ax_d.legend(loc="upper left", frameon=True, framealpha=0.88)

    fig.savefig(out_stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(out_stem.with_suffix(".png"), bbox_inches="tight", dpi=200)
    plt.close(fig)


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Analyze Phase 3C wd=0 mechanistic dissection runs.")
    parser.add_argument("--runs-dir", type=str, default=str(REPO_ROOT / "runs"), help="Root directory containing p3c_* runs.")
    parser.add_argument("--p3b-dir", type=str, default=str(REPO_ROOT / "runs"), help="Directory containing Phase 3B p3b_* baseline runs.")
    parser.add_argument("--out-json", type=str, default=str(REPO_ROOT / "analysis" / "p3c_dissection_report.json"))
    parser.add_argument("--out-md", type=str, default=str(REPO_ROOT / "P3C_VERDICT.md"))
    parser.add_argument("--out-fig-stem", type=str, default=str(REPO_ROOT / "figures" / "fig_p3c_wd0_dissection"))
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="Allow partial/smoke run sets (<45 Phase 3C runs) for local dry-run testing.",
    )
    args = parser.parse_args(argv)

    p3c_root = Path(args.runs_dir)
    p3b_root = Path(args.p3b_dir)

    expected_p3c = (
        expand_sweep_config(REPO_ROOT / "configs" / "p3c_wd0_dissect.yaml")
        + expand_sweep_config(REPO_ROOT / "configs" / "p3c_mlp_wd0_check.yaml")
    )

    records_by_arm: dict[str, list[dict[str, Any]]] = {}
    bundles_by_arm: dict[str, list[dict[str, Any]]] = {}

    # 1. Load existing Phase 3B wd=0 TF baselines (18 runs)
    p3b_loaded = 0
    for arm_label, pat in P3B_TF_BASELINE_SPECS:
        for seed in (0, 1, 2):
            rd = p3b_root / pat.format(s=seed)
            if not rd.exists():
                if args.allow_partial:
                    continue
                raise FileNotFoundError(f"Missing Phase 3B wd=0 baseline run: {rd}")
            b = _read_run(rd)
            rec = _extract_run_record(b, source="p3b", arm_label=arm_label)
            records_by_arm.setdefault(arm_label, []).append(rec)
            bundles_by_arm.setdefault(arm_label, []).append(b)
            p3b_loaded += 1

    # 2. Load Phase 3C runs (33 TF + 12 MLP = 45 expected)
    p3c_loaded = 0
    p3c_done = 0
    p3c_dirty = 0
    missing_p3c: list[str] = []
    for cfg in expected_p3c:
        rid = str(cfg["run_id"])
        rd = p3c_root / rid
        if not (rd / "summary.json").exists():
            missing_p3c.append(rid)
            continue
        b = _read_run(rd)
        arm_label = _arm_label_from_cfg(b["summary"]["config"])
        rec = _extract_run_record(b, source="p3c", arm_label=arm_label)
        records_by_arm.setdefault(arm_label, []).append(rec)
        bundles_by_arm.setdefault(arm_label, []).append(b)
        p3c_loaded += 1
        if rec["has_done"]:
            p3c_done += 1
        if rec["git_dirty"]:
            p3c_dirty += 1

    if missing_p3c and not args.allow_partial:
        raise FileNotFoundError(
            f"Incomplete Phase 3C dataset: {len(missing_p3c)}/45 runs missing in {p3c_root} "
            f"(first 5: {missing_p3c[:5]}). Pass --allow-partial only for smoke dry-runs."
        )

    arms_summary = {arm: _agg_arm(recs) for arm, recs in records_by_arm.items()}
    gates = _evaluate_decision_gates(arms_summary)

    report = _sanitize_json(
        {
            "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "provenance": {
                "p3b_expected": len(P3B_TF_BASELINE_SPECS) * 3,
                "p3b_loaded": p3b_loaded,
                "p3c_expected": len(expected_p3c),
                "p3c_loaded": p3c_loaded,
                "p3c_done": p3c_done,
                "p3c_git_dirty_true": p3c_dirty,
                "missing_p3c_count": len(missing_p3c),
                "allow_partial": bool(args.allow_partial),
            },
            "decision_gates": gates,
            "arms": arms_summary,
        }
    )

    out_json = Path(args.out_json)
    out_md = Path(args.out_md)
    out_fig_stem = Path(args.out_fig_stem)

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")

    md_text = render_verdict_markdown(report)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(md_text, encoding="utf-8")

    build_dissection_figure(bundles_by_arm, arms_summary, out_fig_stem)

    print(
        f"[analyze_p3c] Loaded p3b={p3b_loaded}/18, p3c={p3c_loaded}/45 (DONE={p3c_done}, dirty={p3c_dirty})\n"
        f"  -> JSON:   {out_json}\n"
        f"  -> MD:     {out_md}\n"
        f"  -> Figure: {out_fig_stem}.pdf & {out_fig_stem}.png",
        flush=True,
    )


if __name__ == "__main__":
    main()
