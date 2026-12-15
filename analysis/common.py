"""Shared immutable log loader and exact metric helpers for Phase 3B analysis.

Exact Weil height identity (used consistently across scripts, captions, and reports):
    h(p/q) = ln max(|p|, |q|) = ln max(1, |w|_∞) + Σ_{ℓ prime} ln max(1, |w|_ℓ)

Exact logged height columns from `src/height.py`:
    - `sum_log_norm_inf`:     Σ_ℓ ln ||W_ℓ||_F          (Archimedean place ∞)
    - `sum_log_norm_2`:       Σ_ℓ ln ||W_ℓ||_{2-adic}   (Non-Archimedean 2-adic place 2)
    - `sum_log_odd_gcd_corr`: Σ_ℓ Σ_{p>2} ln ||W_ℓ||_p  (Odd-prime gcd correction, <= 0)
    - `H_layer`:              sum_log_norm_inf + sum_log_norm_2 + sum_log_odd_gcd_corr
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from scripts.run_sweep import expand_sweep_config

REPO_ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = REPO_ROOT / "runs"
FULL_GRID_CONFIG = REPO_ROOT / "configs" / "full_grid.yaml"
ANALYSIS_DIR = REPO_ROOT / "analysis"
PAPER_GEN_DIR = REPO_ROOT / "paper" / "generated"

WEIL_HEIGHT_IDENTITY_TEXT = (
    "h(p/q) = ln max(|p|, |q|) = ln max(1, |w|_∞) + Σ_{ℓ prime} ln max(1, |w|_ℓ)"
)
WEIL_HEIGHT_IDENTITY_TEX = (
    r"h(p/q) = \ln \max(|p|, |q|) = \ln \max(1, |w|_\infty) "
    r"+ \sum_{\ell\text{ prime}} \ln \max(1, |w|_\ell)"
)


@dataclass(frozen=True)
class RunBundle:
    run_id: str
    prefix: str
    run_dir: Path
    summary: dict[str, Any]
    metrics: list[dict[str, Any]]
    llc_trace: list[dict[str, Any]]

    @property
    def cfg(self) -> dict[str, Any]:
        return self.summary["config"]

    @property
    def final(self) -> dict[str, Any]:
        return self.summary["final_metrics"]


def load_expected_p3b_configs() -> list[dict[str, Any]]:
    return expand_sweep_config(FULL_GRID_CONFIG)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            s = raw.strip()
            if not s:
                continue
            try:
                rows.append(json.loads(s))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Malformed JSON in {path}:{line_no}: {exc}") from exc
    return rows


def load_run_bundle(run_id: str, runs_dir: Path = RUNS_DIR) -> RunBundle:
    run_dir = runs_dir / run_id
    summary_path = run_dir / "summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing summary.json for {run_id}: {summary_path}")
    with summary_path.open("r", encoding="utf-8") as f:
        summary = json.load(f)
    metrics = _read_jsonl(run_dir / "metrics.jsonl")
    llc_trace = _read_jsonl(run_dir / "llc_trace.jsonl")
    prefix = run_id.split("__", 1)[0]
    return RunBundle(
        run_id=run_id,
        prefix=prefix,
        run_dir=run_dir,
        summary=summary,
        metrics=metrics,
        llc_trace=llc_trace,
    )


def load_all_p3b_bundles(runs_dir: Path = RUNS_DIR) -> dict[str, RunBundle]:
    expected = load_expected_p3b_configs()
    bundles: dict[str, RunBundle] = {}
    for cfg in expected:
        rid = str(cfg["run_id"])
        bundles[rid] = load_run_bundle(rid, runs_dir=runs_dir)
    return bundles


def get_llc_record(bundle: RunBundle, milestone: str) -> Optional[dict[str, Any]]:
    """Return the first LLC record whose compound tag contains `milestone`."""
    for rec in bundle.llc_trace:
        parts = str(rec.get("tag", "")).split("+")
        if milestone in parts:
            return rec
    return None


def get_llc_mean(bundle: RunBundle, milestone: str) -> float:
    rec = get_llc_record(bundle, milestone)
    if rec is None:
        return float("nan")
    q = rec.get("quantized", {})
    val = q.get("llc_mean")
    return float(val) if val is not None else float("nan")


def get_llc_se(bundle: RunBundle, milestone: str) -> float:
    rec = get_llc_record(bundle, milestone)
    if rec is None:
        return float("nan")
    q = rec.get("quantized", {})
    val = q.get("llc_se")
    return float(val) if val is not None else float("nan")


def get_llc_base_loss(bundle: RunBundle, milestone: str) -> float:
    rec = get_llc_record(bundle, milestone)
    if rec is None:
        return float("nan")
    q = rec.get("quantized", {})
    val = q.get("base_loss")
    return float(val) if val is not None else float("nan")


def get_metrics_at_step(bundle: RunBundle, step: Optional[int]) -> Optional[dict[str, Any]]:
    if step is None:
        return None
    for row in bundle.metrics:
        if int(row["step"]) == int(step):
            return row
    return None


def build_summary_dataframe(bundles: dict[str, RunBundle]) -> pd.DataFrame:
    """Build a flat, uncensored Pandas DataFrame with one row per Phase 3B run (N=192)."""
    rows: list[dict[str, Any]] = []
    for rid, b in bundles.items():
        cfg = b.cfg
        fin = b.final
        init_row = b.metrics[0] if b.metrics else {}
        t_mem = b.summary.get("t_mem")
        t_val25 = b.summary.get("t_val25")
        t_val75 = b.summary.get("t_val75")
        t_grok = b.summary.get("t_grok")

        mem_row = get_metrics_at_step(b, t_mem)
        grok_row = get_metrics_at_step(b, t_grok)
        row_40k = get_metrics_at_step(b, 40000)
        row_50k = get_metrics_at_step(b, 50000)

        h_mem = b.summary.get("height_at_mem") or {}
        h_grok = b.summary.get("height_at_grok") or {}

        # Trajectory extrema
        max_z = max((float(r["logit_max_abs"]) for r in b.metrics), default=float("nan"))
        final_z = float(fin.get("logit_max_abs", float("nan")))

        # Post-grok stability
        if t_grok is not None:
            post_grok = [r for r in b.metrics if int(r["step"]) >= int(t_grok)]
            min_val_after_grok = min(float(r["val_acc"]) for r in post_grok)
            max_val_loss_after_grok = max(float(r["val_loss"]) for r in post_grok)
            max_train_loss_after_grok = max(float(r["train_loss"]) for r in post_grok)
        else:
            min_val_after_grok = float("nan")
            max_val_loss_after_grok = float("nan")
            max_train_loss_after_grok = float("nan")

        # Height at grok if grokked else final
        h_eval_end = h_grok if h_grok else fin

        def _f(d: dict[str, Any], key: str) -> float:
            v = d.get(key)
            return float(v) if v is not None else float("nan")

        rec: dict[str, Any] = {
            "run_id": rid,
            "prefix": b.prefix,
            "task": cfg["task"],
            "arch": cfg["arch"],
            "loss": cfg["loss"],
            "dtype": cfg["dtype"],
            "quant_mode": cfg["quant_mode"],
            "k": cfg.get("k"),
            "m": cfg.get("m"),
            "clamp_int_bits": cfg.get("clamp_int_bits"),
            "exp_bits": cfg.get("exp_bits"),
            "weight_decay": float(cfg["weight_decay"]),
            "lr": float(cfg["lr"]),
            "steps": int(cfg["steps"]),
            "seed": int(cfg["seed"]),
            "shuffled_labels": bool(cfg["shuffled_labels"]),
            "eval_llc": bool(cfg["eval_llc"]),
            "llc_localization": float(cfg["llc_localization"]),
            "llc_lr": float(cfg["llc_lr"]),
            "git_commit": b.summary.get("git_commit"),
            "git_dirty": bool(b.summary.get("git_dirty", False)),
            "wall_time_sec": float(b.summary.get("wall_time_sec", float("nan"))),
            "t_mem": float(t_mem) if t_mem is not None else float("nan"),
            "t_val25": float(t_val25) if t_val25 is not None else float("nan"),
            "t_val75": float(t_val75) if t_val75 is not None else float("nan"),
            "t_grok": float(t_grok) if t_grok is not None else float("nan"),
            "grokked": bool(b.summary.get("grokked", False)),
            "best_val_acc": float(b.summary.get("best_val_acc", float("nan"))),
            "final_val_acc": _f(fin, "val_acc"),
            "final_train_acc": _f(fin, "train_acc"),
            "final_train_loss": _f(fin, "train_loss"),
            "final_val_loss": _f(fin, "val_loss"),
            "val_acc_40k": _f(row_40k, "val_acc") if row_40k else float("nan"),
            "val_acc_50k": _f(row_50k, "val_acc") if row_50k else float("nan"),
            "val_acc_slope_40k_50k": (
                float(row_50k["val_acc"]) - float(row_40k["val_acc"])
                if (row_40k and row_50k)
                else float("nan")
            ),
            "max_logit_max_abs": max_z,
            "final_logit_max_abs": final_z,
            "max_val_loss_after_mem": float(b.summary.get("max_val_loss_after_mem", float("nan"))),
            "min_val_after_grok": min_val_after_grok,
            "max_val_loss_after_grok": max_val_loss_after_grok,
            "max_train_loss_after_grok": max_train_loss_after_grok,
            "fourier_gini_mem": _f(mem_row or {}, "fourier_gini"),
            "fourier_gini_grok": _f(grok_row or {}, "fourier_gini"),
            "fourier_gini_final": _f(fin, "fourier_gini"),
            "fourier_ipr_final": _f(fin, "fourier_ipr"),
            "nonzero_frac_mem": _f(h_mem, "nonzero_frac"),
            "nonzero_frac_final": _f(fin, "nonzero_frac"),
            # Exact logged height quantities at init
            "H_layer_init": _f(init_row, "H_layer"),
            "sum_log_norm_inf_init": _f(init_row, "sum_log_norm_inf"),
            "sum_log_norm_2_init": _f(init_row, "sum_log_norm_2"),
            # Exact logged height quantities at t_mem
            "H_layer_mem": _f(h_mem, "H_layer"),
            "h_layer_mean_per_param_bits_mem": _f(h_mem, "h_layer_mean_per_param_bits"),
            "sum_log_norm_inf_mem": _f(h_mem, "sum_log_norm_inf"),
            "sum_log_norm_2_mem": _f(h_mem, "sum_log_norm_2"),
            "sum_log_odd_gcd_corr_mem": _f(h_mem, "sum_log_odd_gcd_corr"),
            "H_global_mem": _f(h_mem, "H_global"),
            "H_affine_layer_mem": _f(h_mem, "H_affine_layer"),
            # Exact logged height quantities at t_grok (NaN if not grokked)
            "H_layer_grok": _f(h_grok, "H_layer"),
            "h_layer_mean_per_param_bits_grok": _f(h_grok, "h_layer_mean_per_param_bits"),
            "sum_log_norm_inf_grok": _f(h_grok, "sum_log_norm_inf"),
            "sum_log_norm_2_grok": _f(h_grok, "sum_log_norm_2"),
            "H_global_grok": _f(h_grok, "H_global"),
            "H_affine_layer_grok": _f(h_grok, "H_affine_layer"),
            # Exact logged height quantities at grok (if grokked) else final
            "H_layer_grok_or_final": _f(h_eval_end, "H_layer"),
            "h_layer_mean_per_param_bits_grok_or_final": _f(h_eval_end, "h_layer_mean_per_param_bits"),
            "sum_log_norm_inf_grok_or_final": _f(h_eval_end, "sum_log_norm_inf"),
            "sum_log_norm_2_grok_or_final": _f(h_eval_end, "sum_log_norm_2"),
            "H_global_grok_or_final": _f(h_eval_end, "H_global"),
            "H_affine_layer_grok_or_final": _f(h_eval_end, "H_affine_layer"),
            # Exact logged height quantities at final
            "H_layer_final": _f(fin, "H_layer"),
            "h_layer_mean_per_param_bits_final": _f(fin, "h_layer_mean_per_param_bits"),
            "sum_log_norm_inf_final": _f(fin, "sum_log_norm_inf"),
            "sum_log_norm_2_final": _f(fin, "sum_log_norm_2"),
            "sum_log_odd_gcd_corr_final": _f(fin, "sum_log_odd_gcd_corr"),
            "H_global_final": _f(fin, "H_global"),
            "H_affine_layer_final": _f(fin, "H_affine_layer"),
            "n_layers": int(fin.get("n_layers", 0)),
            "total_params": int(fin.get("total_params", 0)),
            # LLC milestones
            "llc_init": get_llc_mean(b, "init"),
            "llc_mem": get_llc_mean(b, "mem"),
            "llc_val25": get_llc_mean(b, "val25"),
            "llc_val75": get_llc_mean(b, "val75"),
            "llc_grok": get_llc_mean(b, "grok"),
            "llc_final": get_llc_mean(b, "final"),
            "llc_se_mem": get_llc_se(b, "mem"),
            "llc_se_grok": get_llc_se(b, "grok"),
            "llc_se_final": get_llc_se(b, "final"),
            "llc_base_loss_mem": get_llc_base_loss(b, "mem"),
            "llc_base_loss_grok": get_llc_base_loss(b, "grok"),
            "llc_base_loss_final": get_llc_base_loss(b, "final"),
        }
        rec["dH_layer_mem_final"] = rec["H_layer_final"] - rec["H_layer_mem"]
        rec["dH_layer_mem_grok"] = rec["H_layer_grok"] - rec["H_layer_mem"]
        rec["dInf_mem_final"] = rec["sum_log_norm_inf_final"] - rec["sum_log_norm_inf_mem"]
        rec["dInf_mem_grok"] = rec["sum_log_norm_inf_grok"] - rec["sum_log_norm_inf_mem"]
        rec["dTwo_mem_final"] = rec["sum_log_norm_2_final"] - rec["sum_log_norm_2_mem"]
        rec["dLLC_mem_final"] = rec["llc_final"] - rec["llc_mem"]
        rec["dLLC_mem_grok"] = rec["llc_grok"] - rec["llc_mem"]
        rows.append(rec)

    df = pd.DataFrame(rows)
    return df


def fmt_num(val: Any, digits: int = 3, na: str = "--") -> str:
    if val is None:
        return na
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return str(val)
    if not math.isfinite(fv):
        return na
    return f"{fv:.{digits}f}"


def fmt_int(val: Any, na: str = "--") -> str:
    if val is None:
        return na
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return str(val)
    if not math.isfinite(fv):
        return na
    return f"{int(round(fv))}"


def fmt_pct(val: Any, digits: int = 1, na: str = "--") -> str:
    if val is None:
        return na
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return str(val)
    if not math.isfinite(fv):
        return na
    return f"{100.0 * fv:.{digits}f}%"
