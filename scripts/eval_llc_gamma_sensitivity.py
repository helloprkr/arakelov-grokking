"""Standalone SGLD localization (gamma) sensitivity diagnostic for saved checkpoints.

Evaluates float64 SGLD LLC across localization gamma in {100, 300, 1000} (default)
around the quantized weights W_q of saved checkpoint_final.pt artifacts, reporting
raw L(w*), E[L(w)] - L(w*), mean_param_dist, trace_drift, and LLC +/- SE so we can
cleanly distinguish loss saturation from localization stiffness.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import torch

from src.llc import SGLDConfig, estimate_grok_model_llc
from src.losses import barron_cross_entropy, standard_cross_entropy
from src.models import build_model
from src.quant import QuantConfig
from src.tasks import build_task


def eval_checkpoint_gamma_sensitivity(
    checkpoint_path: Path,
    gammas: list[float],
    device: str = "cpu",
    llc_lr: float | None = None,
    num_chains: int | None = None,
    num_burnin: int | None = None,
    num_draws: int | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    if device == "mps":
        raise ValueError("MPS is forbidden per GEMINI.md (lacks float64). Use 'cpu' or 'cuda'.")
    if device == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.set_default_dtype(torch.float64)
    dev = torch.device(device)

    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    q_weights = ckpt["quantized_weights"]

    task = build_task(
        name=cfg["task"],
        train_frac=cfg.get("train_frac"),
        split_seed=cfg.get("split_seed", 0),
        shuffled_labels=cfg.get("shuffled_labels", False),
    )
    train_x = task.train_x.to(dev)
    train_y = task.train_y.to(dev)

    model = build_model(
        arch=cfg["arch"],
        vocab_size=task.vocab_size,
        num_classes=task.num_classes,
        quant_cfg=QuantConfig(mode="fp64"),
        d_model=cfg.get("d_model", 128),
        n_heads=cfg.get("n_heads", 4),
        d_mlp=cfg.get("d_mlp", 512),
        d_hidden=cfg.get("d_hidden", 256),
    ).to(device=dev, dtype=torch.float64)
    with torch.no_grad():
        for name, p in model.named_parameters():
            p.copy_(q_weights[name].to(device=dev, dtype=torch.float64))

    loss_fn = barron_cross_entropy if cfg.get("loss", "barron_ce") == "barron_ce" else standard_cross_entropy
    lr_val = float(llc_lr if llc_lr is not None else cfg.get("llc_lr", 1.5e-5))
    chains_val = int(num_chains if num_chains is not None else cfg.get("llc_num_chains", 4))
    burnin_val = int(num_burnin if num_burnin is not None else cfg.get("llc_num_burnin", 150))
    draws_val = int(num_draws if num_draws is not None else cfg.get("llc_num_draws", 250))

    results: dict[str, Any] = {}
    for gamma in gammas:
        sgld_cfg = SGLDConfig(
            lr=lr_val,
            localization=float(gamma),
            beta=cfg.get("llc_beta"),
            num_chains=chains_val,
            num_burnin=burnin_val,
            num_draws=draws_val,
            batch_size=cfg.get("llc_batch_size"),
            seed=int(seed) * 1009 + int(ckpt.get("step", 0)),
            strict=True,
        )
        res = estimate_grok_model_llc(model, train_x, train_y, loss_fn, sgld_cfg, center="quantized")
        results[f"{float(gamma):g}"] = res

    return {
        "checkpoint": str(checkpoint_path),
        "run_id": cfg.get("run_id", checkpoint_path.parent.name),
        "step": int(ckpt.get("step", 0)),
        "quant_mode": cfg.get("quant_mode"),
        "k": cfg.get("k"),
        "lr": lr_val,
        "gammas": [float(g) for g in gammas],
        "results": results,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="SGLD gamma-sensitivity diagnostic on saved checkpoints.")
    parser.add_argument(
        "--checkpoints",
        type=str,
        nargs="+",
        required=True,
        help="Paths to checkpoint_final.pt files.",
    )
    parser.add_argument(
        "--gammas",
        type=float,
        nargs="+",
        default=[100.0, 300.0, 1000.0],
        help="Localization gamma values to evaluate (default: 100 300 1000).",
    )
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--llc-lr", type=float, default=None)
    parser.add_argument("--num-chains", type=int, default=None)
    parser.add_argument("--num-burnin", type=int, default=None)
    parser.add_argument("--num-draws", type=int, default=None)
    parser.add_argument("--output", type=str, default=None, help="Optional JSON output path.")
    args = parser.parse_args(argv)

    all_reports: list[dict[str, Any]] = []
    print(
        f"{'run_id':38s} | {'gamma':>6s} | {'LLC +/- SE':>16s} | {'L(w*)':>10s} | "
        f"{'E[dL]':>10s} | {'dist':>7s} | {'drift':>6s}",
        flush=True,
    )
    print("-" * 112, flush=True)

    for ckpt_str in args.checkpoints:
        rep = eval_checkpoint_gamma_sensitivity(
            Path(ckpt_str),
            gammas=args.gammas,
            device=args.device,
            llc_lr=args.llc_lr,
            num_chains=args.num_chains,
            num_burnin=args.num_burnin,
            num_draws=args.num_draws,
        )
        all_reports.append(rep)
        for g_key, r in rep["results"].items():
            print(
                f"{rep['run_id']:38s} | {g_key:>6s} | "
                f"{r['llc_mean']:7.2f} +/- {r['llc_se']:5.2f} | "
                f"{r['base_loss']:10.3e} | {r['mean_loss_delta']:10.3e} | "
                f"{r['mean_param_dist']:7.4f} | {r['trace_drift']:6.3f}",
                flush=True,
            )

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(all_reports, indent=2, sort_keys=True), encoding="utf-8")
        print(f"\nSaved gamma-sensitivity report to {out_path}", flush=True)


if __name__ == "__main__":
    main()
