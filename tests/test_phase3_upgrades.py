"""Tests for Phase 3 pre-flight upgrades: fp32 control guard, LLC milestone logging, and sweep configs."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from scripts.run_sweep import expand_sweep_config
from src.train import RunConfig, run_training

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_train_rejects_float32_without_explicit_control_flag(tmp_path: Path) -> None:
    cfg_missing_flag = RunConfig(
        run_id="bad_fp32",
        output_dir=str(tmp_path),
        task="mod_add_31",
        arch="mlp",
        d_hidden=16,
        dtype="float32",
        allow_fp32_control=False,
        steps=2,
    )
    with pytest.raises(ValueError, match="allow-fp32-control"):
        run_training(cfg_missing_flag)

    cfg_quant_fp32 = RunConfig(
        run_id="bad_quant_fp32",
        output_dir=str(tmp_path),
        task="mod_add_31",
        arch="mlp",
        d_hidden=16,
        dtype="float32",
        allow_fp32_control=True,
        quant_mode="dyadic_ste",
        k=5,
        steps=2,
    )
    with pytest.raises(ValueError, match="unquantized"):
        run_training(cfg_quant_fp32)


@pytest.mark.parametrize("loss_name", ["standard_ce", "barron_ce"])
def test_train_explicit_fp32_control_runs_and_writes_done(tmp_path: Path, loss_name: str) -> None:
    cfg = RunConfig(
        run_id=f"ctrl_fp32_{loss_name}",
        output_dir=str(tmp_path),
        task="mod_add_31",
        arch="mlp",
        d_hidden=32,
        loss=loss_name,
        dtype="float32",
        allow_fp32_control=True,
        quant_mode="fp64",
        steps=10,
        log_every=5,
        eval_llc=False,
        save_checkpoint=False,
        seed=0,
    )
    summary = run_training(cfg)
    assert (tmp_path / cfg.run_id / "DONE").exists()
    assert summary["config"]["dtype"] == "float32"
    assert summary["config"]["allow_fp32_control"] is True
    assert math.isfinite(summary["final_metrics"]["train_loss"])


def test_train_logs_llc_base_loss_delta_milestones_and_gamma_sweep(tmp_path: Path) -> None:
    cfg = RunConfig(
        run_id="llc_diag_smoke",
        output_dir=str(tmp_path),
        task="mod_add_31",
        arch="mlp",
        d_hidden=32,
        quant_mode="dyadic_ste",
        k=5,
        steps=10,
        log_every=5,
        eval_llc=True,
        llc_at_milestones=True,
        llc_lr=1e-4,
        llc_localization=100.0,
        llc_extra_localizations=[30.0, 300.0],
        llc_num_chains=4,
        llc_num_burnin=5,
        llc_num_draws=10,
        save_checkpoint=False,
        seed=0,
    )
    summary = run_training(cfg)
    assert "t_val25" in summary
    assert "t_val75" in summary
    assert len(summary["llc_records"]) >= 2

    final_row = summary["final_metrics"]
    assert "llc_base_loss" in final_row
    assert "llc_mean_loss_delta" in final_row
    assert "llc_mean_param_dist" in final_row
    assert "llc_tag" in final_row
    assert math.isfinite(final_row["llc_base_loss"])
    assert math.isfinite(final_row["llc_mean_loss_delta"])

    final_llc = summary["llc_records"][-1]
    assert "gamma_sweep" in final_llc
    assert set(final_llc["gamma_sweep"].keys()) == {"30", "100", "300"}
    for rec in final_llc["gamma_sweep"].values():
        assert math.isfinite(rec["llc_mean"])
        assert math.isfinite(rec["base_loss"])
        assert math.isfinite(rec["mean_loss_delta"])


def test_phase3_configs_and_notebook_valid() -> None:
    p3a = expand_sweep_config(
        REPO_ROOT / "configs" / "phase3a_preflight.yaml",
        runs_dir_override="/content/drive/MyDrive/arakelov-grokking/runs",
    )
    assert len(p3a) == 25
    assert all(r["output_dir"] == "/content/drive/MyDrive/arakelov-grokking/runs" for r in p3a)

    # Check mechanism controls present
    modes_p3a = {r["quant_mode"] for r in p3a}
    assert {"dyadic_ste", "hard_threshold_ste", "matched_noise", "fp64"}.issubset(modes_p3a)

    # Check gamma-sensitivity configured on 2 grokked checkpoints
    gamma_runs = [r for r in p3a if r.get("llc_extra_localizations")]
    assert len(gamma_runs) == 2
    assert {r["quant_mode"] for r in gamma_runs} == {"dyadic_ste", "fp64"}

    # Check fp32 control runs explicitly opt in
    fp32_runs = [r for r in p3a if r.get("dtype") == "float32"]
    assert len(fp32_runs) == 2
    assert all(r.get("allow_fp32_control") is True for r in fp32_runs)

    # Check Phase 3B tightened full_grid smart step budgets & gamma=300 default
    full = expand_sweep_config(REPO_ROOT / "configs" / "full_grid.yaml")
    assert 150 <= len(full) <= 200
    for r in full:
        if r["arch"] == "transformer" and r["task"] in ("mod_add_97", "mod_add_77") and r["weight_decay"] >= 0.1:
            assert r["steps"] == 20000, f"Expected 20k steps for {r['run_id']}, got {r['steps']}"
        if r["arch"] == "transformer" and r["task"] == "mod_add_97" and r["weight_decay"] == 0.0 and not r.get("shuffled_labels"):
            assert r["steps"] == 50000, f"Expected 50k steps for {r['run_id']}, got {r['steps']}"
        if r["arch"] == "mlp" or r["task"] == "s5_comp":
            assert r["steps"] == 40000, f"Expected 40k steps for {r['run_id']}, got {r['steps']}"
        if r["arch"] == "transformer" and r.get("eval_llc", True):
            assert r["llc_localization"] == 300.0, f"Expected gamma=300 for {r['run_id']}, got {r['llc_localization']}"
        if r["arch"] == "mlp" and r.get("eval_llc", True):
            assert r["llc_localization"] == 30.0, f"Expected gamma=30 for {r['run_id']}, got {r['llc_localization']}"

    # Verify all required Phase 3B modes and tasks are represented
    assert {r["task"] for r in full} == {"mod_add_97", "mod_add_77", "s5_comp"}
    assert {r["arch"] for r in full} == {"transformer", "mlp"}
    assert {
        "fp64",
        "dyadic_ste",
        "matched_noise",
        "hard_threshold_ste",
        "float_mantissa_ste",
        "float_mantissa_ste_bounded",
    }.issubset({r["quant_mode"] for r in full})

    # Check Colab notebook is valid nbformat JSON and includes auto-unassign guard
    nb = json.loads((REPO_ROOT / "colab" / "run_phase3_a100.ipynb").read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 8
    full_cell = next(c for c in nb["cells"] if c.get("id") == "run-phase3-full")
    full_src = "".join(full_cell["source"])
    assert "AUTO_UNASSIGN_ON_COMPLETE = True" in full_src
    assert "runtime.unassign()" in full_src
