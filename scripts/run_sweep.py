"""Atomic, resumable multi-worker sweep runner for local M4 Max CPU and Colab A100 CUDA.

Features:
  - Expands YAML sweep specifications (explicit `runs:` list and/or Cartesian `grids:` entries).
  - Skips any run whose `runs/<run_id>/DONE` sentinel already exists (100% resumable).
  - When `--workers N` (N > 1) on CPU, pins OMP/MKL/OPENBLAS/VECLIB and `torch.set_num_threads(1)`
    in every worker subprocess for peak Apple M4 Max throughput without thread contention.
  - Fails loudly on any failed run (no silent skipping of failed seeds per GEMINI.md Rule #2).
"""

from __future__ import annotations

import argparse
import itertools
import json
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
        ("quant_mode", ""),
        ("k", "k"),
        ("m", "m"),
        ("clamp_int_bits", "I"),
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
        if key == "optimizer" and params[key] == "adamw":
            continue
        val_s = _canonical_val(params[key])
        parts.append(f"{tag}{val_s}" if tag else val_s)
    return "__".join(parts)


def expand_sweep_config(cfg_path: Path) -> list[dict[str, Any]]:
    with cfg_path.open("r", encoding="utf-8") as f:
        spec = yaml.safe_load(f) or {}

    defaults: dict[str, Any] = dict(spec.get("defaults", {}))
    prefix = str(spec.get("prefix", ""))
    runs: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for entry in spec.get("runs", []):
        merged = {**defaults, **entry}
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


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Resumable sweep runner for Lane D.")
    parser.add_argument("--config", type=str, required=True, help="Sweep YAML config.")
    parser.add_argument("--workers", type=int, default=1, help="Parallel worker processes.")
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--dry-run", action="store_true", help="Print expanded runs and exit.")
    args = parser.parse_args(argv)

    runs = expand_sweep_config(Path(args.config))
    pending: list[dict[str, Any]] = []
    skipped = 0
    for r in runs:
        done_marker = Path(r.get("output_dir", "runs")) / r["run_id"] / "DONE"
        if done_marker.exists():
            skipped += 1
        else:
            pending.append(r)

    print(
        f"Sweep {args.config}: total={len(runs)}, completed={skipped}, pending={len(pending)}, "
        f"workers={args.workers}, device={args.device}",
        flush=True,
    )
    if args.dry_run:
        for r in runs:
            status = "DONE" if (Path(r.get("output_dir", "runs")) / r["run_id"] / "DONE").exists() else "TODO"
            print(f"  [{status}] {r['run_id']}")
        return

    if not pending:
        print("All runs already complete.", flush=True)
        return

    if args.device == "cuda" and args.workers > 1:
        print("Warning: running multiple workers on a single CUDA device; ensure VRAM fits.", flush=True)

    pin_single_thread = args.device == "cpu" and args.workers > 1
    t0 = time.perf_counter()
    failures: list[tuple[str, int, str]] = []

    if args.workers == 1:
        for r in pending:
            rid, rc, out = _run_one_subprocess(r, device=args.device, pin_single_thread=False)
            print(out, flush=True)
            if rc != 0:
                failures.append((rid, rc, out))
                raise RuntimeError(f"Run {rid} failed with exit code {rc}:\n{out}")
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futs = {
                pool.submit(_run_one_subprocess, r, args.device, pin_single_thread): r["run_id"]
                for r in pending
            }
            completed_now = 0
            for fut in as_completed(futs):
                rid, rc, out = fut.result()
                completed_now += 1
                print(f"({completed_now}/{len(pending)}) {out}", flush=True)
                if rc != 0:
                    failures.append((rid, rc, out))

    elapsed = time.perf_counter() - t0
    if failures:
        msg = "\n".join(f"  - {rid} (rc={rc}): {out[:400]}" for rid, rc, out in failures)
        raise RuntimeError(f"{len(failures)} sweep run(s) failed:\n{msg}")

    print(
        f"Sweep finished cleanly: {len(pending)} newly completed in {elapsed:.1f}s "
        f"({len(runs)} total DONE).",
        flush=True,
    )


if __name__ == "__main__":
    main()
