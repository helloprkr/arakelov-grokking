"""Resume-safe, clean-provenance CLI runner for Phase 3C (p3c_wd0_dissect).

Features:
  - Enforces `--require-clean-git` (default True): aborts immediately if `git status --porcelain`
    is non-empty, and verifies `git_dirty == False` on every completed run.
  - Writes all `p3c_*` run directories strictly to `--output-dir` (e.g. Google Drive outside
    the git clone on Colab) so the repo working tree remains 100% clean.
  - Supports `--smoke` (runs 500 steps by default, overrideable via `--smoke-steps`, on seed 0
    of every unique condition) to verify zero crashes/NaNs/Infs in <60s.
  - Resume-safe atomic `DONE` sentinels: skips runs with valid `DONE` + `summary.json`,
    prints live `[done/total] ... | val_acc=... | ETA=...` progress, and flushes immediately.
  - Enforces `torch.set_num_threads(1)` and single-thread BLAS per worker when `--workers > 1`
    (per GEMINI.md Rule #3), and `CUBLAS_WORKSPACE_CONFIG=:4096:8` on CUDA.
"""

from __future__ import annotations

import argparse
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

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_sweep import expand_sweep_config


def check_clean_git(repo_root: Path = REPO_ROOT) -> tuple[str, bool, str]:
    sha = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=repo_root, stderr=subprocess.DEVNULL, text=True
    ).strip()
    porcelain = subprocess.check_output(
        ["git", "status", "--porcelain"], cwd=repo_root, stderr=subprocess.DEVNULL, text=True
    ).strip()
    return sha, bool(porcelain), porcelain


def _resolve_device(device_arg: str) -> str:
    if device_arg == "auto":
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    if device_arg == "mps":
        raise ValueError("MPS is forbidden per GEMINI.md (lacks float64). Use 'cpu' or 'cuda'.")
    return device_arg


def _is_valid_done(run_dir: Path) -> bool:
    done_marker = run_dir / "DONE"
    summary_path = run_dir / "summary.json"
    if not (done_marker.exists() and summary_path.exists()):
        return False
    try:
        with summary_path.open("r", encoding="utf-8") as f:
            json.load(f, parse_constant=lambda tok: (_ for _ in ()).throw(ValueError(tok)))
        return True
    except Exception:
        return False


def _audit_run_output(run_dir: Path, require_clean_git: bool) -> dict[str, Any]:
    """Verify DONE sentinel, zero NaNs/Infs in metrics.jsonl & summary.json, and git_dirty."""
    done_marker = run_dir / "DONE"
    summary_path = run_dir / "summary.json"
    metrics_path = run_dir / "metrics.jsonl"
    if not done_marker.exists():
        raise RuntimeError(f"Missing DONE sentinel in {run_dir}")
    if not summary_path.exists():
        raise RuntimeError(f"Missing summary.json in {run_dir}")
    if not metrics_path.exists():
        raise RuntimeError(f"Missing metrics.jsonl in {run_dir}")

    def _reject_nonfinite(tok: str) -> None:
        raise FloatingPointError(f"Non-finite JSON token {tok!r} in {run_dir}")

    with summary_path.open("r", encoding="utf-8") as sf:
        summary = json.load(sf, parse_constant=_reject_nonfinite)

    n_rows = 0
    with metrics_path.open("r", encoding="utf-8") as mf:
        for line in mf:
            s = line.strip()
            if not s:
                continue
            json.loads(s, parse_constant=_reject_nonfinite)
            n_rows += 1
    if n_rows < 2:
        raise RuntimeError(f"Expected >= 2 rows in {metrics_path}, got {n_rows}")

    if require_clean_git and summary.get("git_dirty") is not False:
        raise RuntimeError(
            f"Clean-git provenance check FAILED for {run_dir.name}: "
            f"summary['git_dirty']={summary.get('git_dirty')!r}"
        )
    return summary


def _run_one_worker(
    run_cfg: dict[str, Any],
    device: str,
    pin_single_thread: bool,
) -> tuple[str, int, float, str]:
    run_id = str(run_cfg["run_id"])
    output_dir = Path(run_cfg["output_dir"])
    run_dir = output_dir / run_id
    if _is_valid_done(run_dir):
        return run_id, 0, 0.0, "SKIPPED (DONE)"

    cfg = dict(run_cfg)
    cfg["device"] = device
    if pin_single_thread:
        cfg["num_threads"] = 1

    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{REPO_ROOT}{os.pathsep}{existing_pp}" if existing_pp else str(REPO_ROOT)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if device == "cuda":
        env.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if pin_single_thread:
        env["OMP_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["VECLIB_MAXIMUM_THREADS"] = "1"
        env["NUMEXPR_NUM_THREADS"] = "1"

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".yaml", prefix=f"p3c_{run_id}_", delete=False, encoding="utf-8"
    ) as tf:
        yaml.safe_dump(cfg, tf, sort_keys=True)
        tmp_cfg_path = tf.name

    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "src.train", "--config", tmp_cfg_path],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
        )
        dt = time.perf_counter() - t0
        out = (proc.stdout + "\n" + proc.stderr).strip()
        return run_id, proc.returncode, dt, out
    finally:
        try:
            os.unlink(tmp_cfg_path)
        except OSError:
            pass


def _format_eta(seconds: float) -> str:
    if not math.isfinite(seconds) or seconds < 0:
        return "--"
    if seconds < 90:
        return f"{seconds:.0f}s"
    if seconds < 3600:
        return f"{seconds / 60.0:.1f}m"
    return f"{seconds / 3600.0:.2f}h"


def _prepare_smoke_runs(runs: list[dict[str, Any]], smoke_steps: int) -> list[dict[str, Any]]:
    """Keep seed 0 of every unique condition and shorten steps for fast smoke testing."""
    smoke_runs: list[dict[str, Any]] = []
    for r in runs:
        if int(r.get("seed", 0)) != 0:
            continue
        sr = dict(r)
        sr["steps"] = int(smoke_steps)
        sr["log_every"] = min(int(sr.get("log_every", 250)), max(1, int(smoke_steps) // 2))
        sr["perturbed_eval_every"] = int(smoke_steps)
        sr["curvature_lanczos_steps"] = min(int(sr.get("curvature_lanczos_steps", 30)), 10)
        sr["curvature_hutchinson_probes"] = min(int(sr.get("curvature_hutchinson_probes", 10)), 4)
        sr["save_checkpoint"] = False
        smoke_runs.append(sr)
    return smoke_runs


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Resume-safe, clean-provenance Phase 3C runner (p3c_wd0_dissect)."
    )
    parser.add_argument("--config", type=str, required=True, help="Phase 3C YAML config path.")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory for run folders (use a path outside the git repo on Colab).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=3,
        help="Parallel worker processes (default: 3).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Target device ('auto' uses cuda if available else cpu).",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run smoke test (seed 0 of every unique condition for --smoke-steps steps).",
    )
    parser.add_argument(
        "--smoke-steps",
        type=int,
        default=500,
        help="Steps per condition in --smoke mode (default: 500).",
    )
    parser.add_argument(
        "--require-clean-git",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Abort immediately if `git status --porcelain` is non-empty (default: True).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print expanded runs and DONE/TODO status without executing.",
    )
    args = parser.parse_args(argv)

    sha, is_dirty, porcelain = check_clean_git(REPO_ROOT)
    if args.require_clean_git and is_dirty and not args.dry_run:
        raise RuntimeError(
            f"--require-clean-git FAILED at commit {sha[:12]}! "
            f"`git status --porcelain` is non-empty:\n{porcelain}\n"
            f"Commit or clean the working tree (or pass --no-require-clean-git for local testing)."
        )

    device = _resolve_device(args.device)
    if device == "cuda" and not args.dry_run:
        import torch

        name = torch.cuda.get_device_name(0)
        free_b, total_b = torch.cuda.mem_get_info(0)
        print(
            f"[Phase 3C] CUDA: {name} | VRAM: {free_b / 1e9:.1f}/{total_b / 1e9:.1f} GB free | "
            f"PyTorch {torch.__version__}",
            flush=True,
        )

    cfg_path = Path(args.config)
    runs = expand_sweep_config(cfg_path, runs_dir_override=args.output_dir)
    if args.smoke:
        runs = _prepare_smoke_runs(runs, smoke_steps=args.smoke_steps)

    if not runs:
        raise RuntimeError(f"No runs expanded from {cfg_path}")

    out_root = Path(runs[0]["output_dir"])
    out_root.mkdir(parents=True, exist_ok=True)

    pending: list[dict[str, Any]] = []
    completed_prior = 0
    for r in runs:
        if _is_valid_done(Path(r["output_dir"]) / r["run_id"]):
            completed_prior += 1
        else:
            pending.append(r)

    total = len(runs)
    mode_tag = f"SMOKE ({args.smoke_steps} steps)" if args.smoke else "FULL"
    print(
        f"[Phase 3C {mode_tag}] config={cfg_path} | commit={sha[:12]} | git_dirty={is_dirty} | "
        f"device={device} | workers={args.workers} | output_dir={out_root}\n"
        f"  total={total} | already_DONE={completed_prior} | pending={len(pending)}",
        flush=True,
    )

    if args.dry_run:
        for r in runs:
            status = "DONE" if _is_valid_done(Path(r["output_dir"]) / r["run_id"]) else "TODO"
            print(f"  [{status}] {r['run_id']} (steps={r['steps']})", flush=True)
        return

    if not pending:
        print("[Phase 3C] All runs already have valid DONE sentinels.", flush=True)
        return

    pin_single_thread = args.workers > 1
    t_sweep_start = time.perf_counter()
    done_total = completed_prior
    done_this_session = 0
    failures: list[tuple[str, int, str]] = []

    def _handle_completion(rid: str, rc: int, dt: float, out: str) -> None:
        nonlocal done_total, done_this_session
        if rc != 0:
            failures.append((rid, rc, out))
            print(f"  [FAIL] {rid} (rc={rc}) after {dt:.1f}s:\n{out}", flush=True)
            return
        run_dir = out_root / rid
        summary = _audit_run_output(run_dir, require_clean_git=args.require_clean_git)
        done_total += 1
        done_this_session += 1
        elapsed = time.perf_counter() - t_sweep_start
        remaining = len(pending) - done_this_session
        eta_sec = (elapsed / done_this_session) * remaining if done_this_session > 0 else float("nan")
        fm = summary["final_metrics"]
        va = float(fm.get("val_acc_clean", fm.get("val_acc", 0.0)))
        lam_s = ""
        if "lambda_max" in fm:
            lam_s = f" | lam_max={fm['lambda_max']:.2e}"
        print(
            f"[{done_total}/{total}] {rid} finished in {dt:.1f}s | "
            f"t_mem={summary['t_mem']} t_grok={summary['t_grok']} | "
            f"val_acc={100.0 * va:.1f}%{lam_s} | git_dirty={summary['git_dirty']} | "
            f"ETA={_format_eta(eta_sec)}",
            flush=True,
        )

    if args.workers <= 1:
        for r in pending:
            rid, rc, dt, out = _run_one_worker(r, device=device, pin_single_thread=False)
            _handle_completion(rid, rc, dt, out)
            if rc != 0:
                raise RuntimeError(f"Run {rid} failed with exit code {rc}:\n{out}")
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futs = {
                pool.submit(_run_one_worker, r, device, pin_single_thread): r["run_id"]
                for r in pending
            }
            for fut in as_completed(futs):
                rid, rc, dt, out = fut.result()
                _handle_completion(rid, rc, dt, out)

    total_elapsed = time.perf_counter() - t_sweep_start
    if failures:
        detail = "\n".join(f"  - {rid} (rc={rc}): {out[:500]}" for rid, rc, out in failures)
        raise RuntimeError(f"Phase 3C sweep FAILED on {len(failures)} run(s):\n{detail}")

    print(
        f"[Phase 3C {mode_tag}] Completed cleanly: {done_this_session} newly finished "
        f"({done_total}/{total} DONE) in {_format_eta(total_elapsed)}.",
        flush=True,
    )


if __name__ == "__main__":
    main()
