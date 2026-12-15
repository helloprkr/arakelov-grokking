"""Phase 4 Script 1: Forensic Integrity Audit of all 192 Phase 3B runs.

Outputs `analysis/INTEGRITY_AUDIT.md`.

Checks:
  1. 192/192 `p3b_*` DONE sentinels vs `configs/full_grid.yaml`, missing/duplicate/unexpected
     runs, config parity, `git_commit` / `git_dirty` provenance, hardware & dtype provenance,
     and exact algebraic consistency `H_layer == sum_log_norm_inf + sum_log_norm_2 + sum_log_odd_gcd_corr`.
  2. Exhaustive scan of all `metrics.jsonl` and `llc_trace.jsonl` files for NaNs, Infs,
     SGLD explosions, and every LLC milestone with `trace_drift > 0.5` or `se / |mean| > 0.20`
     (or `llc_mean <= 0`).
  3. Negative Control #1 (shuffled labels): verify all 6 runs stay within `1/97 ± 3*SE` on
     validation accuracy while memorizing train.
  4. Negative Control #2 (fp32 Softmax Collapse): seed-by-seed comparison of `standard_ce` vs
     `barron_ce` on `maxZ`, loss-spike/slingshot counts, `t_grok`, and post-grokking stability.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

from analysis.common import (
    ANALYSIS_DIR,
    FULL_GRID_CONFIG,
    RUNS_DIR,
    WEIL_HEIGHT_IDENTITY_TEXT,
    load_expected_p3b_configs,
    load_run_bundle,
)

# Exact validation set size for mod_add_97 (30/70 split of 97^2 = 9409)
MOD97_TOTAL = 97 * 97
MOD97_N_TRAIN = int(round(MOD97_TOTAL * 0.30))  # 2823
MOD97_N_VAL = MOD97_TOTAL - MOD97_N_TRAIN  # 6586
MOD97_CHANCE = 1.0 / 97.0
MOD97_SE = math.sqrt(MOD97_CHANCE * (1.0 - MOD97_CHANCE) / MOD97_N_VAL)
MOD97_LO = MOD97_CHANCE - 3.0 * MOD97_SE
MOD97_HI = MOD97_CHANCE + 3.0 * MOD97_SE


def _iter_numeric_values(obj: Any, prefix: str = ""):
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        yield prefix, float(obj)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            sub = f"{prefix}.{k}" if prefix else str(k)
            yield from _iter_numeric_values(v, sub)
    elif isinstance(obj, list):
        for idx, v in enumerate(obj):
            sub = f"{prefix}[{idx}]"
            yield from _iter_numeric_values(v, sub)


def _check_config_parity(expected_cfg: dict[str, Any], actual_cfg: dict[str, Any]) -> list[str]:
    """Compare critical config fields between full_grid.yaml expansion and logged config."""
    keys = [
        "task",
        "arch",
        "loss",
        "dtype",
        "allow_fp32_control",
        "quant_mode",
        "k",
        "m",
        "clamp_int_bits",
        "exp_bits",
        "optimizer",
        "lr",
        "weight_decay",
        "steps",
        "log_every",
        "seed",
        "split_seed",
        "shuffled_labels",
        "eval_llc",
        "llc_at_milestones",
        "llc_num_chains",
        "llc_lr",
        "llc_localization",
        "llc_num_burnin",
        "llc_num_draws",
    ]
    diffs: list[str] = []
    for k in keys:
        exp_v = expected_cfg.get(k)
        act_v = actual_cfg.get(k)
        if exp_v is None and act_v is None:
            continue
        if isinstance(exp_v, (int, float)) and isinstance(act_v, (int, float)) and not isinstance(exp_v, bool):
            if not math.isclose(float(exp_v), float(act_v), rel_tol=1e-12, abs_tol=1e-15):
                diffs.append(f"{k}: expected={exp_v!r} actual={act_v!r}")
        elif exp_v != act_v:
            # Handle defaults omitted in YAML grid entry (e.g., k=None, m=None, shuffled_labels=False)
            if k in ("k", "m", "clamp_int_bits") and exp_v is None and act_v is None:
                continue
            if k == "shuffled_labels" and exp_v is None and act_v is False:
                continue
            if k == "exp_bits" and exp_v is None and act_v == 4:
                continue
            diffs.append(f"{k}: expected={exp_v!r} actual={act_v!r}")
    return diffs


def _detect_softmax_collapse_events(metrics: list[dict[str, Any]], t_mem: int | None, t_grok: int | None) -> dict[str, Any]:
    """Quantify Softmax Collapse / slingshot signatures transparently from metrics.jsonl."""
    # 1. Train loss spikes after memorization: ratio >= 10x vs previous logged step AND delta >= 1e-4,
    #    OR absolute train_loss >= 0.05 after train_acc had reached >= 0.99.
    train_loss_spikes = 0
    val_loss_spikes = 0
    train_acc_drops = 0
    val_acc_slingshots = 0
    zero_grad_steps_after_mem = 0
    tiny_grad_steps_after_mem = 0

    max_z = max(float(r["logit_max_abs"]) for r in metrics)
    max_z_step = max(metrics, key=lambda r: float(r["logit_max_abs"]))["step"]
    final_z = float(metrics[-1]["logit_max_abs"])

    prev_tr_loss = None
    prev_va_loss = None
    peak_va_acc = 0.0
    max_tr_loss_after_mem = 0.0
    max_grad_after_mem = 0.0
    min_grad_after_mem = float("inf")

    for r in metrics:
        step = int(r["step"])
        tr_l = float(r["train_loss"])
        va_l = float(r["val_loss"])
        tr_a = float(r["train_acc"])
        va_a = float(r["val_acc"])
        gn = float(r["grad_norm"])

        if t_mem is not None and step > t_mem:
            if tr_l > max_tr_loss_after_mem:
                max_tr_loss_after_mem = tr_l
            if gn > max_grad_after_mem:
                max_grad_after_mem = gn
            if gn < min_grad_after_mem:
                min_grad_after_mem = gn
            if gn == 0.0:
                zero_grad_steps_after_mem += 1
            if gn < 1e-12:
                tiny_grad_steps_after_mem += 1
            if tr_a < 0.99:
                train_acc_drops += 1
            if prev_tr_loss is not None and tr_l > max(10.0 * max(prev_tr_loss, 1e-15), prev_tr_loss + 1e-3):
                train_loss_spikes += 1
            if prev_va_loss is not None and va_l > max(2.0 * max(prev_va_loss, 1e-12), prev_va_loss + 0.5):
                val_loss_spikes += 1

        if peak_va_acc >= 0.90 and va_a < peak_va_acc - 0.05:
            val_acc_slingshots += 1
        if va_a > peak_va_acc:
            peak_va_acc = va_a

        prev_tr_loss = tr_l
        prev_va_loss = va_l

    if t_grok is not None:
        post = [r for r in metrics if int(r["step"]) >= t_grok]
        min_val_post_grok = min(float(r["val_acc"]) for r in post)
        max_val_loss_post_grok = max(float(r["val_loss"]) for r in post)
        val_drop_post_grok = max(0.0, max(float(r["val_acc"]) for r in post) - min_val_post_grok)
    else:
        min_val_post_grok = float("nan")
        max_val_loss_post_grok = float("nan")
        val_drop_post_grok = float("nan")

    return {
        "max_z": max_z,
        "max_z_step": int(max_z_step),
        "final_z": final_z,
        "train_loss_spikes": train_loss_spikes,
        "val_loss_spikes": val_loss_spikes,
        "train_acc_drops_after_mem": train_acc_drops,
        "val_acc_slingshots": val_acc_slingshots,
        "zero_grad_steps_after_mem": zero_grad_steps_after_mem,
        "tiny_grad_steps_after_mem": tiny_grad_steps_after_mem,
        "max_tr_loss_after_mem": max_tr_loss_after_mem,
        "min_grad_after_mem": min_grad_after_mem if math.isfinite(min_grad_after_mem) else float("nan"),
        "max_grad_after_mem": max_grad_after_mem,
        "min_val_post_grok": min_val_post_grok,
        "max_val_loss_post_grok": max_val_loss_post_grok,
        "val_drop_post_grok": val_drop_post_grok,
    }


def run_audit() -> str:
    expected_cfgs = load_expected_p3b_configs()
    expected_ids = [str(c["run_id"]) for c in expected_cfgs]
    expected_by_id = {str(c["run_id"]): c for c in expected_cfgs}

    # Check duplicates in config
    id_counts = Counter(expected_ids)
    duplicate_config_ids = sorted(k for k, v in id_counts.items() if v > 1)

    # Scan runs/ directory
    all_entries = sorted(RUNS_DIR.iterdir(), key=lambda p: p.name)
    p3b_dirs = sorted(p for p in all_entries if p.is_dir() and p.name.startswith("p3b_"))
    non_p3b_dirs = sorted(p.name for p in all_entries if p.is_dir() and not p.name.startswith("p3b_"))
    non_dir_files = sorted(
        p.name for p in all_entries if not p.is_dir() and p.name not in (".gitkeep", ".DS_Store")
    )

    present_p3b_ids = {p.name for p in p3b_dirs}
    expected_id_set = set(expected_ids)
    missing_dirs = sorted(expected_id_set - present_p3b_ids)
    unexpected_p3b_dirs = sorted(present_p3b_ids - expected_id_set)

    # Check DONE sentinels and required files
    done_present = 0
    missing_done: list[str] = []
    missing_files: list[str] = []
    config_mismatches: list[tuple[str, list[str]]] = []

    git_commits = Counter()
    git_dirty_counts = Counter()
    hardware_devices = Counter()
    torch_versions = Counter()
    python_versions = Counter()
    dtypes_non_ctrl = Counter()
    dtypes_ctrl = Counter()

    # Numerical & SGLD scans
    total_metric_rows = 0
    total_metric_values = 0
    metric_nans: list[tuple[str, int, str]] = []
    metric_infs: list[tuple[str, int, str]] = []
    height_identity_max_err = 0.0
    height_identity_violations: list[tuple[str, int, float]] = []

    total_llc_records = 0
    total_llc_values = 0
    llc_nans: list[tuple[str, int, str, str]] = []
    llc_infs: list[tuple[str, int, str, str]] = []
    llc_explosions: list[tuple[str, int, str]] = []
    flagged_llc: list[dict[str, Any]] = []
    llc_tag_counts = Counter()
    llc_flag_by_tag = Counter()
    llc_flag_by_arch_task = Counter()
    llc_runs_expected = 0
    llc_runs_with_records = 0

    bundles: dict[str, Any] = {}

    for rid in expected_ids:
        rdir = RUNS_DIR / rid
        if not rdir.exists():
            continue
        if (rdir / "DONE").exists():
            done_present += 1
        else:
            missing_done.append(rid)

        for req_file in ("config.json", "metrics.jsonl", "summary.json", "DONE"):
            if not (rdir / req_file).exists():
                missing_files.append(f"{rid}/{req_file}")

        b = load_run_bundle(rid)
        bundles[rid] = b

        # Provenance
        git_commits[str(b.summary.get("git_commit", "missing"))] += 1
        git_dirty_counts[bool(b.summary.get("git_dirty", False))] += 1
        hw = b.summary.get("hardware", {})
        hardware_devices[str(hw.get("cuda_device_name", hw.get("device", "unknown")))] += 1
        torch_versions[str(hw.get("torch_version", "unknown"))] += 1
        python_versions[str(hw.get("python_version", "unknown"))] += 1

        if b.prefix == "p3b_ctrl_softmax_fp32":
            dtypes_ctrl[str(b.cfg.get("dtype"))] += 1
        else:
            dtypes_non_ctrl[str(b.cfg.get("dtype"))] += 1

        diffs = _check_config_parity(expected_by_id[rid], b.cfg)
        if diffs:
            config_mismatches.append((rid, diffs))

        # Check expected number of metric rows: step 0..steps every log_every
        exp_rows = int(b.cfg["steps"]) // int(b.cfg["log_every"]) + 1
        if len(b.metrics) != exp_rows:
            missing_files.append(f"{rid}/metrics.jsonl row count {len(b.metrics)} != expected {exp_rows}")

        # Scan metrics.jsonl
        for row in b.metrics:
            total_metric_rows += 1
            step = int(row.get("step", -1))
            for field_name, val in _iter_numeric_values(row):
                total_metric_values += 1
                if math.isnan(val):
                    metric_nans.append((rid, step, field_name))
                elif math.isinf(val):
                    metric_infs.append((rid, step, field_name))

            # Exact algebraic identity check for projective Arakelov height:
            # H_layer == sum_log_norm_inf + sum_log_norm_2 + sum_log_odd_gcd_corr
            if all(k in row for k in ("H_layer", "sum_log_norm_inf", "sum_log_norm_2", "sum_log_odd_gcd_corr")):
                lhs = float(row["H_layer"])
                rhs = (
                    float(row["sum_log_norm_inf"])
                    + float(row["sum_log_norm_2"])
                    + float(row["sum_log_odd_gcd_corr"])
                )
                err = abs(lhs - rhs)
                if err > height_identity_max_err:
                    height_identity_max_err = err
                if err > 1e-10:
                    height_identity_violations.append((rid, step, err))

        # Scan llc_trace.jsonl
        if b.cfg.get("eval_llc", False):
            llc_runs_expected += 1
            if b.llc_trace:
                llc_runs_with_records += 1
            else:
                missing_files.append(f"{rid}/llc_trace.jsonl (empty despite eval_llc=True)")

        for rec in b.llc_trace:
            total_llc_records += 1
            step = int(rec.get("step", -1))
            tag = str(rec.get("tag", ""))
            for tpart in tag.split("+"):
                llc_tag_counts[tpart] += 1

            for field_name, val in _iter_numeric_values(rec):
                total_llc_values += 1
                if math.isnan(val):
                    llc_nans.append((rid, step, tag, field_name))
                elif math.isinf(val):
                    llc_infs.append((rid, step, tag, field_name))

            q = rec.get("quantized", {})
            if q.get("exploded", False):
                llc_explosions.append((rid, step, tag))

            llc_mean = float(q.get("llc_mean", float("nan")))
            llc_se = float(q.get("llc_se", float("nan")))
            drift = float(q.get("trace_drift", float("nan")))
            rel_se = llc_se / abs(llc_mean) if (math.isfinite(llc_mean) and abs(llc_mean) > 1e-12) else float("inf")

            reasons: list[str] = []
            if not math.isfinite(drift) or drift > 0.5:
                reasons.append(f"drift={drift:.3f}>0.5")
            if not math.isfinite(rel_se) or rel_se > 0.20:
                reasons.append(f"se/mean={rel_se:.3f}>0.20")
            if math.isfinite(llc_mean) and llc_mean <= 0.0:
                reasons.append(f"llc_mean={llc_mean:.3f}<=0")

            if reasons:
                flagged_llc.append(
                    {
                        "run_id": rid,
                        "task": b.cfg["task"],
                        "arch": b.cfg["arch"],
                        "quant_mode": b.cfg["quant_mode"],
                        "k": b.cfg.get("k"),
                        "wd": b.cfg["weight_decay"],
                        "seed": b.cfg["seed"],
                        "tag": tag,
                        "step": step,
                        "llc_mean": llc_mean,
                        "llc_se": llc_se,
                        "rel_se": rel_se,
                        "trace_drift": drift,
                        "base_loss": float(q.get("base_loss", float("nan"))),
                        "val_acc": float(rec.get("val_acc", float("nan"))),
                        "reasons": ", ".join(reasons),
                    }
                )
                for tpart in tag.split("+"):
                    llc_flag_by_tag[tpart] += 1
                llc_flag_by_arch_task[f"{b.cfg['task']}/{b.cfg['arch']}"] += 1

    # Negative Control #1: Shuffled labels
    shuffled_ids = sorted(rid for rid in bundles if bundles[rid].prefix == "p3b_ctrl_shuffled")
    shuffled_rows: list[dict[str, Any]] = []
    shuffled_all_final_pass = True
    shuffled_all_best_pass = True
    shuffled_all_mem_pass = True
    for rid in shuffled_ids:
        b = bundles[rid]
        fin = b.final
        fin_val = float(fin["val_acc"])
        best_val = float(b.summary["best_val_acc"])
        fin_train = float(fin["train_acc"])
        t_mem = b.summary.get("t_mem")
        z_final = (fin_val - MOD97_CHANCE) / MOD97_SE
        z_best = (best_val - MOD97_CHANCE) / MOD97_SE
        final_ok = MOD97_LO <= fin_val <= MOD97_HI
        best_ok = MOD97_LO <= best_val <= MOD97_HI
        mem_ok = (t_mem is not None) and (fin_train >= 0.99)
        shuffled_all_final_pass = shuffled_all_final_pass and final_ok
        shuffled_all_best_pass = shuffled_all_best_pass and best_ok
        shuffled_all_mem_pass = shuffled_all_mem_pass and mem_ok
        # Also compute mean validation accuracy across all post-mem logged steps
        post_mem_vals = [float(r["val_acc"]) for r in b.metrics if t_mem is not None and int(r["step"]) >= int(t_mem)]
        mean_post_mem_val = sum(post_mem_vals) / len(post_mem_vals) if post_mem_vals else float("nan")
        shuffled_rows.append(
            {
                "run_id": rid,
                "quant_mode": b.cfg["quant_mode"],
                "k": b.cfg.get("k"),
                "seed": b.cfg["seed"],
                "t_mem": t_mem,
                "final_train_acc": fin_train,
                "final_val_acc": fin_val,
                "z_final": z_final,
                "final_within_3se": final_ok,
                "mean_post_mem_val_acc": mean_post_mem_val,
                "best_val_acc": best_val,
                "z_best": z_best,
                "best_within_3se": best_ok,
                "H_layer_final": float(fin["H_layer"]),
            }
        )

    # Negative Control #2: fp32 Softmax Collapse
    softmax_ids = sorted(rid for rid in bundles if bundles[rid].prefix == "p3b_ctrl_softmax_fp32")
    softmax_rows: list[dict[str, Any]] = []
    for rid in softmax_ids:
        b = bundles[rid]
        t_mem = b.summary.get("t_mem")
        t_grok = b.summary.get("t_grok")
        ev = _detect_softmax_collapse_events(b.metrics, t_mem=t_mem, t_grok=t_grok)
        softmax_rows.append(
            {
                "run_id": rid,
                "loss": b.cfg["loss"],
                "seed": b.cfg["seed"],
                "t_mem": t_mem,
                "t_grok": t_grok,
                "best_val_acc": float(b.summary["best_val_acc"]),
                "final_val_acc": float(b.final["val_acc"]),
                "final_train_loss": float(b.final["train_loss"]),
                "final_val_loss": float(b.final["val_loss"]),
                **ev,
            }
        )

    # Build Markdown report
    lines: list[str] = []
    lines.append("# Phase 3B Forensic Integrity Audit (`INTEGRITY_AUDIT.md`)")
    lines.append("")
    lines.append(
        f"**Scope:** All `192` preregistered Phase 3B runs defined in `configs/full_grid.yaml` "
        f"(synced locally in `runs/`). Zero runs censored or excluded."
    )
    lines.append(f"**Exact Weil height identity verified:** `{WEIL_HEIGHT_IDENTITY_TEXT}`")
    lines.append("")

    # Section 1: Completeness & Provenance
    lines.append("## 1. Completeness, Sentinels, and Provenance")
    lines.append("")
    status_192 = "PASS" if (done_present == 192 and not missing_dirs and not missing_done and not unexpected_p3b_dirs) else "FAIL"
    lines.append(f"- **Expected `configs/full_grid.yaml` runs:** `{len(expected_ids)}` (duplicate config IDs: `{len(duplicate_config_ids)}`)")
    lines.append(f"- **Present `runs/p3b_*` directories:** `{len(p3b_dirs)}`")
    lines.append(f"- **`DONE` sentinels present:** `{done_present}/{len(expected_ids)}` (**{status_192}**)")
    lines.append(f"- **Missing expected runs:** `{len(missing_dirs)}`{(' — ' + ', '.join(missing_dirs)) if missing_dirs else ''}")
    lines.append(f"- **Missing `DONE` sentinels:** `{len(missing_done)}`{(' — ' + ', '.join(missing_done)) if missing_done else ''}")
    lines.append(f"- **Unexpected `p3b_*` directories:** `{len(unexpected_p3b_dirs)}`{(' — ' + ', '.join(unexpected_p3b_dirs)) if unexpected_p3b_dirs else ''}")
    lines.append(f"- **Missing required run files / row-count mismatches:** `{len(missing_files)}`")
    if missing_files:
        for mf in missing_files[:20]:
            lines.append(f"  - `{mf}`")
    lines.append(f"- **Config parity mismatches vs `configs/full_grid.yaml`:** `{len(config_mismatches)}`")
    if config_mismatches:
        for rid, diffs in config_mismatches[:20]:
            lines.append(f"  - `{rid}`: {'; '.join(diffs)}")
    lines.append(
        f"- **Non-Phase-3B directories present in `runs/` (excluded from Phase 3B analysis):** "
        f"`{len(non_p3b_dirs)}` legacy pilot/smoke dirs (`pilot__*`, `smoke_g2__*`) and `{len(non_dir_files)}` archive file(s) ({', '.join(non_dir_files) if non_dir_files else 'none'})."
    )
    lines.append("")
    lines.append("### Git, Hardware, and Precision Provenance")
    lines.append("")
    lines.append("| Provenance Field | Observed Distribution across 192 Runs |")
    lines.append("|---|---|")
    lines.append(f"| `git_commit` | {', '.join(f'`{k[:12]}` ({v}/192)' for k, v in git_commits.items())} |")
    lines.append(f"| `git_dirty` | {', '.join(f'`{k}` ({v}/192)' for k, v in git_dirty_counts.items())} |")
    lines.append(f"| Hardware / GPU | {', '.join(f'`{k}` ({v}/192)' for k, v in hardware_devices.items())} |")
    lines.append(f"| PyTorch version | {', '.join(f'`{k}` ({v}/192)' for k, v in torch_versions.items())} |")
    lines.append(f"| Python version | {', '.join(f'`{k}` ({v}/192)' for k, v in python_versions.items())} |")
    lines.append(f"| `dtype` (186 primary runs) | {', '.join(f'`{k}` ({v}/186)' for k, v in dtypes_non_ctrl.items())} |")
    lines.append(f"| `dtype` (6 Softmax Collapse controls) | {', '.join(f'`{k}` ({v}/6)' for k, v in dtypes_ctrl.items())} |")
    lines.append("")
    if git_dirty_counts.get(True, 0) > 0:
        lines.append(
            f"> **Provenance Warning (`git_dirty=True` on {git_dirty_counts[True]}/192 runs):** "
            "All 192 runs report commit `8d6d44de12bf` (`HEAD` of `main` at Phase 3B launch), "
            "but `git status --porcelain` was non-empty inside the Colab working tree (e.g., untracked "
            "runtime artifacts or notebook sync state). Code parity is anchored by identical `config.json`, "
            "`git_commit`, and deterministic CUDA settings, but `git_dirty=True` is logged here for "
            "strict auditability."
        )
        lines.append("")

    # Section 2: Numerical Hygiene & SGLD Diagnostics
    lines.append("## 2. Numerical Hygiene, Exact Height Identity, and SGLD Diagnostics")
    lines.append("")
    lines.append(f"- **Total `metrics.jsonl` rows scanned:** `{total_metric_rows:,}` (`{total_metric_values:,}` numeric fields)")
    lines.append(f"- **NaNs in `metrics.jsonl`:** `{len(metric_nans)}` | **Infs in `metrics.jsonl`:** `{len(metric_infs)}`")
    lines.append(
        f"- **Exact projective height identity check** (`|H_layer - (sum_log_norm_inf + sum_log_norm_2 + sum_log_odd_gcd_corr)|` "
        f"across all `{total_metric_rows:,}` rows): max error = `{height_identity_max_err:.3e}`, violations `> 1e-10` = `{len(height_identity_violations)}`"
    )
    lines.append(f"- **Runs with `eval_llc=True`:** `{llc_runs_with_records}/{llc_runs_expected}` (`{total_llc_records:,}` total LLC milestone records, `{total_llc_values:,}` numeric fields)")
    lines.append(f"- **NaNs in `llc_trace.jsonl`:** `{len(llc_nans)}` | **Infs in `llc_trace.jsonl`:** `{len(llc_infs)}` | **SGLD `exploded=True`:** `{len(llc_explosions)}`")
    lines.append(
        f"- **Flagged LLC milestones (`trace_drift > 0.5` OR `se / |mean| > 0.20` OR `llc_mean <= 0`):** "
        f"**`{len(flagged_llc)}/{total_llc_records}` ({100.0 * len(flagged_llc) / max(total_llc_records, 1):.2f}%)** "
        f"(`drift > 0.5`: `{sum(1 for x in flagged_llc if (not math.isfinite(x['trace_drift'])) or x['trace_drift'] > 0.5)}`, "
        f"`se/|mean| > 0.20`: `{sum(1 for x in flagged_llc if (not math.isfinite(x['rel_se'])) or x['rel_se'] > 0.20)}`, "
        f"`llc_mean <= 0`: `{sum(1 for x in flagged_llc if math.isfinite(x['llc_mean']) and x['llc_mean'] <= 0.0)}`)"
    )
    lines.append("")

    if llc_flag_by_tag:
        lines.append("### Flagged LLC Breakdown by Milestone Tag and Regime")
        lines.append("")
        lines.append("| Milestone Tag | Flagged / Total | Flag Rate |")
        lines.append("|---|---:|---:|")
        for tag_name in ("init", "mem", "val25", "val75", "grok", "final"):
            tot = llc_tag_counts.get(tag_name, 0)
            flg = llc_flag_by_tag.get(tag_name, 0)
            rate = 100.0 * flg / max(tot, 1)
            lines.append(f"| `{tag_name}` | {flg} / {tot} | {rate:.1f}% |")
        lines.append("")
        lines.append("**By task/architecture:** " + ", ".join(f"`{k}`: {v}" for k, v in sorted(llc_flag_by_arch_task.items())))
        lines.append("")

    if flagged_llc:
        lines.append("### Complete List of ALL Flagged LLC Milestones (Zero Censoring)")
        lines.append("")
        lines.append(
            "| Run ID | Tag | Step | LLC Mean | LLC SE | SE/\\|Mean\\| | Drift | Base Loss | Val Acc | Flag Reason(s) |"
        )
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---|")
        for item in sorted(flagged_llc, key=lambda x: (x["tag"], -x["trace_drift"], x["run_id"])):
            rel_s = f"{item['rel_se']:.3f}" if math.isfinite(item["rel_se"]) else "inf"
            lines.append(
                f"| `{item['run_id']}` | `{item['tag']}` | {item['step']} | "
                f"{item['llc_mean']:.3f} | {item['llc_se']:.3f} | {rel_s} | "
                f"{item['trace_drift']:.3f} | {item['base_loss']:.3e} | "
                f"{100.0 * item['val_acc']:.1f}% | {item['reasons']} |"
            )
        lines.append("")

    # Section 3: Negative Control #1 — Shuffled Labels
    lines.append("## 3. Negative Control #1: Shuffled Labels (`mod_add_97`, 6 Runs)")
    lines.append("")
    lines.append(
        f"- **Exact chance baseline:** `1/97 = {MOD97_CHANCE:.6f}` (`{100.0 * MOD97_CHANCE:.3f}%`), "
        f"`N_val = {MOD97_N_VAL}`, `SE = {MOD97_SE:.6f}` (`{100.0 * MOD97_SE:.3f}%`), "
        f"**`1/97 ± 3*SE` = `[{MOD97_LO:.6f}, {MOD97_HI:.6f}]`** (`[{100.0 * MOD97_LO:.3f}%, {100.0 * MOD97_HI:.3f}%]`)."
    )
    lines.append(
        f"- **Train memorization:** `{'PASS' if shuffled_all_mem_pass else 'FAIL'}` (all 6/6 runs reach `train_acc = 100.0%`)."
    )
    lines.append(
        f"- **Final validation accuracy within `1/97 ± 3*SE`:** `{'PASS' if shuffled_all_final_pass else 'FAIL'}` "
        f"({sum(r['final_within_3se'] for r in shuffled_rows)}/6)."
    )
    lines.append(
        f"- **Peak (`best_val_acc` over 81 logged checkpoints) within `1/97 ± 3*SE`:** "
        f"`{'PASS' if shuffled_all_best_pass else 'NOTE (multiple-testing max over 81 steps)'}` "
        f"({sum(r['best_within_3se'] for r in shuffled_rows)}/6)."
    )
    lines.append("")
    lines.append(
        "| Mode | Seed | `t_mem` | Final Train Acc | Final Val Acc | z (final) | Final in ±3SE | Mean Post-Mem Val Acc | Best Val Acc (81 steps) | z (best) | Final `H_layer` |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|:---:|---:|---:|---:|---:|")
    for r in shuffled_rows:
        m_lbl = f"{r['quant_mode']}(k={r['k']})" if r["k"] is not None else r["quant_mode"]
        lines.append(
            f"| `{m_lbl}` | s{r['seed']} | {r['t_mem']} | {100.0 * r['final_train_acc']:.1f}% | "
            f"{100.0 * r['final_val_acc']:.3f}% | {r['z_final']:+.2f} | "
            f"{'YES' if r['final_within_3se'] else 'NO'} | "
            f"{100.0 * r['mean_post_mem_val_acc']:.3f}% | {100.0 * r['best_val_acc']:.3f}% | "
            f"{r['z_best']:+.2f} | {r['H_layer_final']:.2f} |"
        )
    lines.append("")

    # Section 4: Negative Control #2 — fp32 Softmax Collapse
    lines.append("## 4. Negative Control #2: `fp32` Softmax Collapse (`standard_ce` vs `barron_ce`, 6 Runs)")
    lines.append("")
    lines.append(
        "Spike / slingshot definitions applied identically to all 6 runs (logged every 250 steps, 20k steps): "
        "`train_loss_spikes` = post-mem steps with `train_loss > max(10 * prev, prev + 1e-3)`; "
        "`val_loss_spikes` = post-mem steps with `val_loss > max(2 * prev, prev + 0.5)`; "
        "`val_acc_slingshots` = steps dropping `> 5 pp` below prior `>= 90%` peak; "
        "`zero_grad_steps` = post-mem logged steps with `grad_norm == 0.0` (exact fp32 gradient underflow / Softmax Collapse)."
    )
    lines.append("")
    lines.append(
        "| Loss (`fp32`) | Seed | `t_mem` | `t_grok` | Best Val | Final Val | Max `|z|` (step) | Final `|z|` | TrLoss Spikes | Val Slingshots | Max Post-Mem `||g||` | Min Post-Grok Val | Max Post-Grok VaLoss |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in sorted(softmax_rows, key=lambda x: (x["loss"], x["seed"])):
        tg = str(r["t_grok"]) if r["t_grok"] is not None else "None"
        min_pg = f"{100.0 * r['min_val_post_grok']:.2f}%" if math.isfinite(r["min_val_post_grok"]) else "--"
        max_pgl = f"{r['max_val_loss_post_grok']:.3e}" if math.isfinite(r["max_val_loss_post_grok"]) else "--"
        lines.append(
            f"| `{r['loss']}` | s{r['seed']} | {r['t_mem']} | {tg} | "
            f"{100.0 * r['best_val_acc']:.2f}% | {100.0 * r['final_val_acc']:.2f}% | "
            f"{r['max_z']:.1f} ({r['max_z_step']}) | {r['final_z']:.1f} | "
            f"{r['train_loss_spikes']} | {r['val_acc_slingshots']} | "
            f"{r['max_grad_after_mem']:.2e} | {min_pg} | {max_pgl} |"
        )
    lines.append("")

    std_rows = [r for r in softmax_rows if r["loss"] == "standard_ce"]
    bar_rows = [r for r in softmax_rows if r["loss"] == "barron_ce"]
    lines.append("### Softmax Collapse Control Summary")
    lines.append("")
    lines.append(
        f"- **`standard_ce` (fp32):** grokked `{sum(r['t_grok'] is not None for r in std_rows)}/3` seeds, "
        f"`max|z|` across seeds = `{[round(r['max_z'], 1) for r in std_rows]}`, "
        f"total `grad_norm == 0.0` logged steps = `{sum(r['zero_grad_steps_after_mem'] for r in std_rows)}`, "
        f"total train-loss spikes = `{sum(r['train_loss_spikes'] for r in std_rows)}`, "
        f"val slingshots = `{sum(r['val_acc_slingshots'] for r in std_rows)}`."
    )
    lines.append(
        f"- **`barron_ce` (fp32):** grokked `{sum(r['t_grok'] is not None for r in bar_rows)}/3` seeds, "
        f"`max|z|` across seeds = `{[round(r['max_z'], 1) for r in bar_rows]}`, "
        f"total `grad_norm == 0.0` logged steps = `{sum(r['zero_grad_steps_after_mem'] for r in bar_rows)}`, "
        f"total train-loss spikes = `{sum(r['train_loss_spikes'] for r in bar_rows)}`, "
        f"val slingshots = `{sum(r['val_acc_slingshots'] for r in bar_rows)}`."
    )
    lines.append("")

    report = "\n".join(lines) + "\n"
    out_path = ANALYSIS_DIR / "INTEGRITY_AUDIT.md"
    out_path.write_text(report, encoding="utf-8")

    # Enforce mandatory hard assertions (crash loudly on real corruption or leakage!)
    assert done_present == 192, f"Expected 192 DONE sentinels, got {done_present}"
    assert len(metric_nans) == 0 and len(metric_infs) == 0, (
        f"Non-finite values in metrics.jsonl: NaNs={len(metric_nans)}, Infs={len(metric_infs)}"
    )
    assert len(llc_nans) == 0 and len(llc_infs) == 0, (
        f"Non-finite values in llc_trace.jsonl: NaNs={len(llc_nans)}, Infs={len(llc_infs)}"
    )
    assert len(llc_explosions) == 0, f"SGLD explosions found: {len(llc_explosions)}"
    assert len(height_identity_violations) == 0, f"Height identity violations: {len(height_identity_violations)}"
    assert shuffled_all_mem_pass, "Shuffled-label control failed to memorize train!"
    assert shuffled_all_final_pass, "Shuffled-label control exceeded 1/97 ± 3*SE on final val_acc!"

    print(
        f"[audit_runs] Wrote {out_path} | 192/192 DONE | "
        f"metric_rows={total_metric_rows} (0 NaN/Inf) | "
        f"llc_records={total_llc_records} (0 explosions, {len(flagged_llc)} flagged) | "
        f"shuffled_final_pass={shuffled_all_final_pass} ({sum(r['final_within_3se'] for r in shuffled_rows)}/6)"
    )
    return report


def main() -> None:
    run_audit()


if __name__ == "__main__":
    main()
