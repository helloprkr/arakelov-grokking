"""Atomic, resumable multi-worker sweep runner for local M4 Max CPU and Colab A100 CUDA.

Features:
  - Expands YAML sweep specifications (explicit `runs:` list and/or Cartesian `grids:` entries).
  - Supports `--runs-dir` to point outputs directly to persistent storage (e.g. Google Drive).
  - Skips any run whose `<runs_dir>/<run_id>/DONE` sentinel already exists (100% resumable).
  - Supports `--device cuda --workers 4` on a single 80GB A100 (each run uses <200 MB VRAM),
    with deterministic `CUBLAS_WORKSPACE_CONFIG=:4096:8` and single-thread CPU pinning per worker.
  - Includes `--benchmark-parity` (~60s on A100) to verify deterministic parity and speedup
    between `--workers 1` and `--workers N`.
  - Fails loudly on any failed run (no silent skipping of failed seeds per GEMINI.md Rule #2).
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import yaml


def _canonical_val(val: Any) -> str:
    if val is None:
        return "none"
    if isinstance(val, bool):
        return "1" if val else "0"
    if isinstance(val, float):
        return f"{val:g}".replace("-", "m").replace(".", "p")
    return str(val)


def _make_run_id(params: dict[str, Any], prefix: str = "") -> str:
    if "run_id" in params and params["run_id"]:
        return str(params["run_id"])
    parts = [prefix] if prefix else []
    key_order = [
        ("task", ""),
        ("arch", ""),
        ("loss", ""),
        ("dtype", ""),
        ("quant_mode", ""),
        ("k", "k"),
        ("m", "m"),
        ("clamp_int_bits", "I"),
        ("sam_rho", "rho"),
        ("sigma_g", "sg"),
        ("sigma_u", "su"),
        ("eps", "eps"),
        ("optimizer", ""),
        ("lr", "lr"),
        ("weight_decay", "wd"),
        ("shuffled_labels", "shuf"),
        ("seed", "s"),
    ]
    for key, tag in key_order:
        if key not in params or params[key] is None:
            continue
        if key == "shuffled_labels" and not params[key]:
            continue
        if key == "clamp_int_bits" and params[key] is None:
            continue
        if key == "loss" and params[key] == "barron_ce":
            continue
        if key == "dtype" and params[key] == "float64":
            continue
        if key == "optimizer" and params[key] == "adamw":
            continue
        if key == "eps" and math.isclose(float(params[key]), 1e-8, rel_tol=1e-12):
            continue
        val_s = _canonical_val(params[key])
        parts.append(f"{tag}{val_s}" if tag else val_s)
    return "__".join(parts)


def expand_sweep_config(
    cfg_path: Path,
    runs_dir_override: str | None = None,
) -> list[dict[str, Any]]:
    with cfg_path.open("r", encoding="utf-8") as f:
        spec = yaml.safe_load(f) or {}

    defaults: dict[str, Any] = dict(spec.get("defaults", {}))
    prefix = str(spec.get("prefix", ""))
    runs: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for entry in spec.get("runs", []):
        merged = {**defaults, **entry}
        if runs_dir_override is not None:
            merged["output_dir"] = runs_dir_override
        merged["run_id"] = _make_run_id(merged, prefix=prefix)
        if merged["run_id"] in seen_ids:
            raise ValueError(f"Duplicate run_id {merged['run_id']!r} in {cfg_path}")
        seen_ids.add(merged["run_id"])
        runs.append(merged)

    for grid in spec.get("grids", []):
        grid_prefix = str(grid.get("prefix", prefix))
        base = {**defaults, **grid.get("fixed", {})}
        axes: dict[str, list[Any]] = grid.get("axes", {})
        axis_names = list(axes.keys())
        axis_vals = [axes[k] if isinstance(axes[k], list) else [axes[k]] for k in axis_names]
        for combo in itertools.product(*axis_vals):
            merged = dict(base)
            for k, v in zip(axis_names, combo):
                merged[k] = v
            if runs_dir_override is not None:
                merged["output_dir"] = runs_dir_override
            merged["run_id"] = _make_run_id(merged, prefix=grid_prefix)
            if merged["run_id"] in seen_ids:
                raise ValueError(f"Duplicate run_id {merged['run_id']!r} in {cfg_path}")
            seen_ids.add(merged["run_id"])
            runs.append(merged)

    return runs


def _run_one_subprocess(
    run_cfg: dict[str, Any],
    device: str,
    pin_single_thread: bool,
) -> tuple[str, int, str]:
    run_id = str(run_cfg["run_id"])
    output_dir = Path(run_cfg.get("output_dir", "runs"))
    done_marker = output_dir / run_id / "DONE"
    if done_marker.exists():
        return run_id, 0, "SKIPPED (DONE)"

    run_cfg = dict(run_cfg)
    run_cfg["device"] = device
    if pin_single_thread:
        run_cfg["num_threads"] = 1

    env = os.environ.copy()
    if device == "cuda":
        env.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if pin_single_thread:
        env["OMP_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["VECLIB_MAXIMUM_THREADS"] = "1"
        env["NUMEXPR_NUM_THREADS"] = "1"

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".yaml", prefix=f"run_{run_id}_", delete=False, encoding="utf-8"
    ) as tf:
        yaml.safe_dump(run_cfg, tf, sort_keys=True)
        tmp_cfg_path = tf.name

    try:
        proc = subprocess.run(
            [sys.executable, "-m", "src.train", "--config", tmp_cfg_path],
            env=env,
            capture_output=True,
            text=True,
        )
        output = (proc.stdout + "\n" + proc.stderr).strip()
        return run_id, proc.returncode, output
    finally:
        try:
            os.unlink(tmp_cfg_path)
        except OSError:
            pass


def _execute_runs(
    pending: list[dict[str, Any]],
    device: str,
    workers: int,
    quiet: bool = False,
) -> float:
    pin_single_thread = workers > 1
    t0 = time.perf_counter()
    failures: list[tuple[str, int, str]] = []

    if workers == 1:
        for idx, r in enumerate(pending, start=1):
            rid, rc, out = _run_one_subprocess(r, device=device, pin_single_thread=False)
            if not quiet:
                print(f"({idx}/{len(pending)}) {out}", flush=True)
            if rc != 0:
                failures.append((rid, rc, out))
                raise RuntimeError(f"Run {rid} failed with exit code {rc}:\n{out}")
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futs = {
                pool.submit(_run_one_subprocess, r, device, pin_single_thread): r["run_id"]
                for r in pending
            }
            completed_now = 0
            for fut in as_completed(futs):
                rid, rc, out = fut.result()
                completed_now += 1
                if not quiet:
                    print(f"({completed_now}/{len(pending)}) {out}", flush=True)
                if rc != 0:
                    failures.append((rid, rc, out))

    elapsed = time.perf_counter() - t0
    if failures:
        msg = "\n".join(f"  - {rid} (rc={rc}): {out[:400]}" for rid, rc, out in failures)
        raise RuntimeError(f"{len(failures)} sweep run(s) failed:\n{msg}")
    return elapsed


def _print_cuda_banner() -> None:
    try:
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("Requested --device cuda but torch.cuda.is_available() is False.")
        name = torch.cuda.get_device_name(0)
        free_b, total_b = torch.cuda.mem_get_info(0)
        print(
            f"CUDA device: {name} | VRAM: {free_b / 1e9:.1f} / {total_b / 1e9:.1f} GB free",
            flush=True,
        )
    except Exception as exc:
        raise RuntimeError(f"Failed CUDA pre-flight check: {exc}") from exc


def run_benchmark_parity(
    device: str,
    parallel_workers: int,
    steps: int = 400,
) -> None:
    """Run a ~60s benchmark comparing --workers 1 vs --workers N for exact deterministic parity."""
    if parallel_workers < 2:
        parallel_workers = 4
    if device == "cuda":
        _print_cuda_banner()

    print(
        f"=== Benchmark & Deterministic Parity Check ===\n"
        f"device={device}, workers=1 vs workers={parallel_workers}, steps={steps}, 4 jobs",
        flush=True,
    )

    base_specs = [
        {"run_id": "bench_fp64", "quant_mode": "fp64", "seed": 0},
        {"run_id": "bench_dyadic_k5", "quant_mode": "dyadic_ste", "k": 5, "seed": 1},
        {"run_id": "bench_hardthresh_k5", "quant_mode": "hard_threshold_ste", "k": 5, "seed": 2},
        {"run_id": "bench_noise_k5", "quant_mode": "matched_noise", "k": 5, "seed": 3},
    ]

    def _build_runs(out_dir: Path) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for s in base_specs:
            out.append(
                {
                    "output_dir": str(out_dir),
                    "task": "mod_add_97",
                    "arch": "transformer",
                    "loss": "barron_ce",
                    "dtype": "float64",
                    "optimizer": "adamw",
                    "lr": 1.0e-3,
                    "weight_decay": 1.0,
                    "steps": int(steps),
                    "log_every": max(1, int(steps) // 2),
                    "eval_llc": False,
                    "save_checkpoint": False,
                    **s,
                }
            )
        return out

    metric_keys = [
        "train_loss",
        "val_loss",
        "train_acc",
        "val_acc",
        "grad_norm",
        "H_layer",
        "H_global",
        "fourier_ipr",
        "fourier_gini",
    ]

    with tempfile.TemporaryDirectory(prefix="arakelov_parity_") as tmp_root:
        dir_w1 = Path(tmp_root) / "w1"
        dir_wn = Path(tmp_root) / f"w{parallel_workers}"

        print("\n[1/2] Running 4 jobs with --workers 1 ...", flush=True)
        t_w1 = _execute_runs(_build_runs(dir_w1), device=device, workers=1)

        print(f"\n[2/2] Running same 4 jobs with --workers {parallel_workers} ...", flush=True)
        t_wn = _execute_runs(_build_runs(dir_wn), device=device, workers=parallel_workers)

        max_abs_diff = 0.0
        for spec in base_specs:
            rid = spec["run_id"]
            m1_lines = [
                json.loads(line)
                for line in (dir_w1 / rid / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            mn_lines = [
                json.loads(line)
                for line in (dir_wn / rid / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            if len(m1_lines) != len(mn_lines):
                raise RuntimeError(
                    f"Parity failure on {rid}: row count {len(m1_lines)} != {len(mn_lines)}"
                )
            run_max_diff = 0.0
            for r1, rn in zip(m1_lines, mn_lines):
                if r1["step"] != rn["step"]:
                    raise RuntimeError(f"Parity failure on {rid}: step mismatch {r1['step']} vs {rn['step']}")
                for k in metric_keys:
                    v1, vn = float(r1[k]), float(rn[k])
                    if not (math.isfinite(v1) and math.isfinite(vn)):
                        raise RuntimeError(f"Non-finite metric {k} on {rid}: {v1} vs {vn}")
                    diff = abs(v1 - vn)
                    if diff > run_max_diff:
                        run_max_diff = diff
            if run_max_diff > max_abs_diff:
                max_abs_diff = run_max_diff
            print(f"  [PARITY] {rid:20s} | rows={len(m1_lines)} | max_abs_diff={run_max_diff:.3e}", flush=True)

        if max_abs_diff > 1e-13:
            raise RuntimeError(
                f"Deterministic parity FAILED: max_abs_diff={max_abs_diff:.3e} > 1e-13 "
                f"between --workers 1 and --workers {parallel_workers}!"
            )

        speedup = t_w1 / max(t_wn, 1e-9)
        print(
            f"\nPARITY PASSED (max_abs_diff={max_abs_diff:.3e})\n"
            f"Throughput: workers=1 took {t_w1:.2f}s | workers={parallel_workers} took {t_wn:.2f}s "
            f"| speedup={speedup:.2f}x",
            flush=True,
        )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Resumable sweep runner for Lane D.")
    parser.add_argument("--config", type=str, default=None, help="Sweep YAML config.")
    parser.add_argument(
        "--runs-dir",
        type=str,
        default=None,
        help="Override output_dir for all runs (e.g. /content/drive/MyDrive/arakelov-grokking/runs).",
    )
    parser.add_argument("--workers", type=int, default=1, help="Parallel worker processes.")
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--dry-run", action="store_true", help="Print expanded runs and exit.")
    parser.add_argument(
        "--benchmark-parity",
        action="store_true",
        help="Run ~60s deterministic parity & throughput check (--workers 1 vs --workers N).",
    )
    parser.add_argument(
        "--benchmark-steps",
        type=int,
        default=400,
        help="Training steps per job in --benchmark-parity mode (default: 400).",
    )
    args = parser.parse_args(argv)

    if args.benchmark_parity:
        run_benchmark_parity(
            device=args.device,
            parallel_workers=args.workers if args.workers > 1 else 4,
            steps=args.benchmark_steps,
        )
        return

    if not args.config:
        parser.error("--config is required unless --benchmark-parity is specified.")

    if args.device == "cuda" and not args.dry_run:
        _print_cuda_banner()

    runs = expand_sweep_config(Path(args.config), runs_dir_override=args.runs_dir)
    pending: list[dict[str, Any]] = []
    skipped = 0
    for r in runs:
        done_marker = Path(r.get("output_dir", "runs")) / r["run_id"] / "DONE"
        if done_marker.exists():
            skipped += 1
        else:
            pending.append(r)

    target_dir = args.runs_dir or (runs[0].get("output_dir", "runs") if runs else "runs")
    print(
        f"Sweep {args.config}: total={len(runs)}, completed={skipped}, pending={len(pending)}, "
        f"workers={args.workers}, device={args.device}, runs_dir={target_dir}",
        flush=True,
    )
    if args.dry_run:
        try:
            for r in runs:
                status = (
                    "DONE"
                    if (Path(r.get("output_dir", "runs")) / r["run_id"] / "DONE").exists()
                    else "TODO"
                )
                print(
                    f"  [{status}] {r['run_id']} (steps={r.get('steps')}, dtype={r.get('dtype', 'float64')})",
                    flush=True,
                )
        except BrokenPipeError:
            pass
        return

    if not pending:
        print("All runs already complete.", flush=True)
        return

    if args.device == "cuda" and args.workers > 1:
        print(
            f"Packing {args.workers} independent CUDA workers on single GPU "
            f"(~200 MB VRAM each; CUBLAS_WORKSPACE_CONFIG=:4096:8, single-thread CPU pinned).",
            flush=True,
        )

    elapsed = _execute_runs(pending, device=args.device, workers=args.workers)
    print(
        f"Sweep finished cleanly: {len(pending)} newly completed in {elapsed:.1f}s "
        f"({len(runs)} total DONE).",
        flush=True,
    )


if __name__ == "__main__":
    main()
