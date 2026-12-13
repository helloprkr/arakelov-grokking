"""Deterministic float64 single-run trainer for Projective Arakelov Height in Grokking.

Writes immutable artifacts into runs/<run_id>/:
  - config.json
  - metrics.jsonl
  - llc_trace.jsonl (when LLC estimation is enabled)
  - checkpoint_final.pt
  - summary.json
  - DONE (touched atomically ONLY after summary.json is persisted)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import random
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import yaml

from src.height import network_height_stats
from src.llc import SGLDConfig, estimate_grok_model_llc
from src.losses import barron_cross_entropy, standard_cross_entropy
from src.models import build_model
from src.quant import QuantConfig, matched_h3a_mantissa_bits
from src.tasks import build_task


@dataclass
class RunConfig:
    run_id: str = "smoke_run"
    output_dir: str = "runs"
    task: str = "mod_add_97"
    train_frac: Optional[float] = None
    split_seed: int = 0
    shuffled_labels: bool = False
    arch: str = "transformer"
    d_model: int = 128
    n_heads: int = 4
    d_mlp: int = 512
    d_hidden: int = 256
    loss: str = "barron_ce"  # "barron_ce" | "standard_ce"
    dtype: str = "float64"  # "float64" | "float32" (ONLY with allow_fp32_control=True)
    allow_fp32_control: bool = False
    quant_mode: str = "fp64"  # "fp64" | "dyadic_ste" | "float_mantissa_ste" | "float_mantissa_ste_bounded" | "hard_threshold_ste" | "matched_noise"
    k: Optional[int] = None
    m: Optional[int] = None
    clamp_int_bits: Optional[int] = None
    exp_bits: int = 4
    optimizer: str = "adamw"  # "adamw" | "sgd"
    lr: float = 1e-3
    weight_decay: float = 1.0
    betas: tuple[float, float] = (0.9, 0.98)
    eps: float = 1e-8
    momentum: float = 0.9
    steps: int = 40_000
    log_every: int = 200
    seed: int = 0
    device: str = "cpu"
    num_threads: Optional[int] = None
    # LLC estimation controls
    eval_llc: bool = False
    llc_steps: list[int] = field(default_factory=list)
    llc_at_milestones: bool = True  # eval at step 0, t_mem, val25, val75, t_grok, and final when eval_llc=True
    llc_also_master: bool = False  # secondary pilot check around W_master
    llc_lr: float = 1e-4
    llc_localization: float = 10.0
    llc_extra_localizations: list[float] = field(default_factory=list)  # gamma-sensitivity at grok & final
    llc_beta: Optional[float] = None
    llc_num_chains: int = 4
    llc_num_burnin: int = 150
    llc_num_draws: int = 300
    llc_batch_size: Optional[int] = None
    save_checkpoint: bool = True


def get_git_info() -> dict[str, Any]:
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"], stderr=subprocess.DEVNULL, text=True
        ).strip()
        return {"git_commit": sha, "git_dirty": bool(status)}
    except Exception:
        return {"git_commit": "unknown", "git_dirty": True}


def get_hardware_info(device: torch.device) -> dict[str, Any]:
    info: dict[str, Any] = {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "machine": platform.machine(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "device": str(device),
        "torch_num_threads": torch.get_num_threads(),
    }
    if device.type == "cuda":
        info["cuda_device_name"] = torch.cuda.get_device_name(device)
        info["cuda_capability"] = ".".join(map(str, torch.cuda.get_device_capability(device)))
    return info


def set_deterministic(seed: int, device: torch.device) -> None:
    if device.type == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.set_default_dtype(torch.float64)


def resolve_quant_config(cfg: RunConfig) -> QuantConfig:
    if cfg.quant_mode == "fp64":
        return QuantConfig(
            mode="fp64",
            allow_fp32=(cfg.dtype == "float32" and cfg.allow_fp32_control),
        )
    if cfg.quant_mode == "dyadic_ste":
        if cfg.k is None:
            raise ValueError("quant_mode='dyadic_ste' requires k.")
        return QuantConfig(mode="dyadic_ste", k=cfg.k, clamp_int_bits=cfg.clamp_int_bits)
    if cfg.quant_mode == "float_mantissa_ste":
        m = cfg.m if cfg.m is not None else cfg.k
        if m is None:
            raise ValueError("quant_mode='float_mantissa_ste' requires m (or k for H3b m=k).")
        return QuantConfig(mode="float_mantissa_ste", m=m)
    if cfg.quant_mode == "float_mantissa_ste_bounded":
        if cfg.m is not None:
            m = cfg.m
        elif cfg.k is not None:
            i_bits = 2 if cfg.clamp_int_bits is None else cfg.clamp_int_bits
            m = matched_h3a_mantissa_bits(cfg.k, clamp_int_bits=i_bits, exp_bits=cfg.exp_bits)
        else:
            raise ValueError("quant_mode='float_mantissa_ste_bounded' requires m or k.")
        return QuantConfig(mode="float_mantissa_ste_bounded", m=m, exp_bits=cfg.exp_bits)
    if cfg.quant_mode == "hard_threshold_ste":
        if cfg.k is None:
            raise ValueError("quant_mode='hard_threshold_ste' requires k.")
        return QuantConfig(mode="hard_threshold_ste", k=cfg.k)
    if cfg.quant_mode == "matched_noise":
        if cfg.k is None:
            raise ValueError("quant_mode='matched_noise' requires k.")
        return QuantConfig(mode="matched_noise", k=cfg.k)
    raise ValueError(f"Unsupported quant_mode: {cfg.quant_mode!r}")


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def run_training(cfg: RunConfig) -> dict[str, Any]:
    if cfg.device == "mps":
        raise ValueError("MPS is forbidden per GEMINI.md (lacks float64). Use 'cpu' or 'cuda'.")
    if cfg.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Requested --device cuda but CUDA is not available.")

    if cfg.dtype == "float64":
        compute_dtype = torch.float64
    elif cfg.dtype == "float32":
        if not cfg.allow_fp32_control:
            raise ValueError(
                "float32 is forbidden per GEMINI.md unless --allow-fp32-control is explicitly set "
                "for the Softmax Collapse negative control."
            )
        if cfg.quant_mode != "fp64":
            raise ValueError(
                f"float32 negative control is restricted to unquantized quant_mode='fp64' "
                f"(got {cfg.quant_mode!r})."
            )
        compute_dtype = torch.float32
    else:
        raise ValueError(f"Unsupported dtype {cfg.dtype!r}; expected 'float64' or 'float32'.")

    if cfg.num_threads is not None:
        torch.set_num_threads(int(cfg.num_threads))

    device = torch.device(cfg.device)
    set_deterministic(cfg.seed, device)

    run_dir = Path(cfg.output_dir) / cfg.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    done_marker = run_dir / "DONE"

    git_info = get_git_info()
    hw_info = get_hardware_info(device)
    quant_cfg = resolve_quant_config(cfg)

    task = build_task(
        name=cfg.task,
        train_frac=cfg.train_frac,
        split_seed=cfg.split_seed,
        shuffled_labels=cfg.shuffled_labels,
    )
    train_x = task.train_x.to(device)
    train_y = task.train_y.to(device)
    val_x = task.val_x.to(device)
    val_y = task.val_y.to(device)

    model = build_model(
        arch=cfg.arch,
        vocab_size=task.vocab_size,
        num_classes=task.num_classes,
        quant_cfg=quant_cfg,
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        d_mlp=cfg.d_mlp,
        d_hidden=cfg.d_hidden,
    ).to(device=device, dtype=compute_dtype)
    model.set_quant_seed(cfg.seed)

    allow_fp32_loss = compute_dtype == torch.float32
    if cfg.loss == "barron_ce":
        def train_loss_fn(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
            return barron_cross_entropy(logits, targets, allow_fp32=allow_fp32_loss)

        llc_loss_fn = barron_cross_entropy
    elif cfg.loss == "standard_ce":
        def train_loss_fn(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
            return standard_cross_entropy(logits, targets, allow_fp32=allow_fp32_loss)

        llc_loss_fn = standard_cross_entropy
    else:
        raise ValueError(f"Unsupported loss {cfg.loss!r}; expected 'barron_ce' or 'standard_ce'.")

    if cfg.optimizer == "adamw":
        optimizer: torch.optim.Optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=cfg.lr,
            betas=tuple(cfg.betas),
            eps=cfg.eps,
            weight_decay=cfg.weight_decay,
        )
    elif cfg.optimizer == "sgd":
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=cfg.lr,
            momentum=cfg.momentum,
            weight_decay=cfg.weight_decay,
        )
    else:
        raise ValueError(f"Unsupported optimizer {cfg.optimizer!r}; expected 'adamw' or 'sgd'.")

    _write_json_atomic(
        run_dir / "config.json",
        {
            "config": asdict(cfg),
            "resolved_quant": asdict(quant_cfg),
            **git_info,
            "hardware": hw_info,
        },
    )

    metrics_path = run_dir / "metrics.jsonl"
    llc_path = run_dir / "llc_trace.jsonl"
    if llc_path.exists():
        llc_path.unlink()
    explicit_llc_steps = set(int(s) for s in cfg.llc_steps)

    t_mem: Optional[int] = None
    t_val25: Optional[int] = None
    t_val75: Optional[int] = None
    t_grok: Optional[int] = None
    height_at_mem: Optional[dict[str, Any]] = None
    height_at_grok: Optional[dict[str, Any]] = None
    best_val_acc = 0.0
    max_val_loss_after_mem = 0.0
    llc_records: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    def _run_llc(
        step: int,
        tag: str,
        train_acc: float,
        val_acc: float,
        h_layer: float,
    ) -> dict[str, Any]:
        sgld_cfg = SGLDConfig(
            lr=cfg.llc_lr,
            localization=cfg.llc_localization,
            beta=cfg.llc_beta,
            num_chains=cfg.llc_num_chains,
            num_burnin=cfg.llc_num_burnin,
            num_draws=cfg.llc_num_draws,
            batch_size=cfg.llc_batch_size,
            seed=cfg.seed * 1009 + step,
            strict=True,
        )
        rec_q = estimate_grok_model_llc(
            model, train_x, train_y, llc_loss_fn, sgld_cfg, center="quantized"
        )
        entry: dict[str, Any] = {
            "step": step,
            "tag": tag,
            "train_acc": float(train_acc),
            "val_acc": float(val_acc),
            "H_layer": float(h_layer),
            "quantized": rec_q,
        }
        if cfg.llc_also_master and quant_cfg.mode not in ("fp64", "matched_noise"):
            rec_m = estimate_grok_model_llc(
                model, train_x, train_y, llc_loss_fn, sgld_cfg, center="master"
            )
            entry["master"] = rec_m
        tag_parts = set(tag.split("+"))
        if cfg.llc_extra_localizations and (tag_parts & {"grok", "final"}):
            gamma_sweep: dict[str, Any] = {
                f"{cfg.llc_localization:g}": rec_q,
            }
            for extra_gamma in cfg.llc_extra_localizations:
                g_val = float(extra_gamma)
                if math.isclose(g_val, float(cfg.llc_localization), rel_tol=1e-12):
                    continue
                extra_cfg = SGLDConfig(
                    lr=cfg.llc_lr,
                    localization=g_val,
                    beta=cfg.llc_beta,
                    num_chains=cfg.llc_num_chains,
                    num_burnin=cfg.llc_num_burnin,
                    num_draws=cfg.llc_num_draws,
                    batch_size=cfg.llc_batch_size,
                    seed=cfg.seed * 1009 + step,
                    strict=True,
                )
                gamma_sweep[f"{g_val:g}"] = estimate_grok_model_llc(
                    model, train_x, train_y, llc_loss_fn, extra_cfg, center="quantized"
                )
            entry["gamma_sweep"] = gamma_sweep
        llc_records.append(entry)
        with llc_path.open("a", encoding="utf-8") as lf:
            lf.write(json.dumps(entry, sort_keys=True) + "\n")
            lf.flush()
        return entry

    def _evaluate(step: int, grad_norm: float) -> dict[str, Any]:
        nonlocal t_mem, t_val25, t_val75, t_grok, height_at_mem, height_at_grok
        nonlocal best_val_acc, max_val_loss_after_mem
        model.eval()
        with torch.no_grad():
            tr_logits = model(train_x, apply_quant=True)
            va_logits = model(val_x, apply_quant=True)
            tr_loss = float(train_loss_fn(tr_logits, train_y).item())
            va_loss = float(train_loss_fn(va_logits, val_y).item())
            if not (math.isfinite(tr_loss) and math.isfinite(va_loss)):
                raise FloatingPointError(
                    f"Non-finite loss at step {step}: train_loss={tr_loss}, val_loss={va_loss}"
                )
            tr_acc = float((tr_logits.argmax(dim=-1) == train_y).to(torch.float64).mean().item())
            va_acc = float((va_logits.argmax(dim=-1) == val_y).to(torch.float64).mean().item())
            logit_max_abs = float(tr_logits.abs().max().item())

        q_weights = model.named_quantized_weights()
        h_stats = network_height_stats(q_weights, include_per_layer=False)

        just_memorized = False
        just_val25 = False
        just_val75 = False
        just_grokked = False
        if t_mem is None and tr_acc >= 0.99:
            t_mem = step
            height_at_mem = dict(h_stats)
            just_memorized = True
        if t_mem is not None and va_loss > max_val_loss_after_mem:
            max_val_loss_after_mem = va_loss
        if t_val25 is None and va_acc >= 0.25:
            t_val25 = step
            just_val25 = True
        if t_val75 is None and va_acc >= 0.75:
            t_val75 = step
            just_val75 = True
        if t_grok is None and va_acc >= 0.95:
            t_grok = step
            height_at_grok = dict(h_stats)
            just_grokked = True
        if va_acc > best_val_acc:
            best_val_acc = va_acc

        row: dict[str, Any] = {
            "step": step,
            "elapsed_sec": float(time.perf_counter() - t0),
            "train_loss": tr_loss,
            "val_loss": va_loss,
            "train_acc": tr_acc,
            "val_acc": va_acc,
            "logit_max_abs": logit_max_abs,
            "grad_norm": float(grad_norm),
            **h_stats,
        }
        if task.is_abelian_cyclic:
            row.update(model.compute_fourier_metrics(task.group_order))

        if cfg.eval_llc:
            tags: list[str] = []
            if step in explicit_llc_steps:
                tags.append("scheduled")
            if cfg.llc_at_milestones:
                if step == 0:
                    tags.append("init")
                if just_memorized:
                    tags.append("mem")
                if just_val25:
                    tags.append("val25")
                if just_val75:
                    tags.append("val75")
                if just_grokked:
                    tags.append("grok")
                if step == cfg.steps:
                    tags.append("final")
            if tags:
                llc_entry = _run_llc(
                    step,
                    "+".join(dict.fromkeys(tags)),
                    train_acc=tr_acc,
                    val_acc=va_acc,
                    h_layer=float(h_stats["H_layer"]),
                )
                row["llc_tag"] = llc_entry["tag"]
                row["llc_mean"] = llc_entry["quantized"]["llc_mean"]
                row["llc_se"] = llc_entry["quantized"]["llc_se"]
                row["llc_trace_drift"] = llc_entry["quantized"]["trace_drift"]
                row["llc_base_loss"] = llc_entry["quantized"]["base_loss"]
                row["llc_mean_loss_delta"] = llc_entry["quantized"]["mean_loss_delta"]
                row["llc_mean_param_dist"] = llc_entry["quantized"]["mean_param_dist"]
                if "master" in llc_entry:
                    row["llc_master_mean"] = llc_entry["master"]["llc_mean"]
                    row["llc_master_se"] = llc_entry["master"]["llc_se"]
                    row["llc_master_base_loss"] = llc_entry["master"]["base_loss"]
                    row["llc_master_mean_loss_delta"] = llc_entry["master"]["mean_loss_delta"]

        return row

    last_row: dict[str, Any] = {}
    with metrics_path.open("w", encoding="utf-8") as mf:
        # Step 0 evaluation before any optimizer step
        last_row = _evaluate(0, grad_norm=0.0)
        mf.write(json.dumps(last_row, sort_keys=True) + "\n")
        mf.flush()

        params = list(model.parameters())
        for step in range(1, cfg.steps + 1):
            model.train()
            model.set_quant_step(step)
            optimizer.zero_grad(set_to_none=True)
            logits = model(train_x, apply_quant=True)
            loss = train_loss_fn(logits, train_y)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite training loss at step {step}: {loss.item()}")
            loss.backward()

            grads = [p.grad for p in params if p.grad is not None]
            if grads and not torch.stack([torch.isfinite(g).all() for g in grads]).all():
                raise FloatingPointError(f"Non-finite gradient at step {step}.")

            should_log = (step % cfg.log_every == 0) or (step == cfg.steps) or (step in explicit_llc_steps)
            if should_log:
                grad_sq = sum(float(g.detach().square().sum().item()) for g in grads)
                grad_norm = math.sqrt(grad_sq)
            else:
                grad_norm = 0.0

            optimizer.step()

            if not torch.stack([torch.isfinite(p).all() for p in params]).all():
                raise FloatingPointError(f"Non-finite weight after step {step}.")

            if should_log:
                last_row = _evaluate(step, grad_norm=grad_norm)
                mf.write(json.dumps(last_row, sort_keys=True) + "\n")
                mf.flush()

    wall_time = float(time.perf_counter() - t0)

    if cfg.save_checkpoint:
        torch.save(
            {
                "master_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "quantized_weights": {
                    k: v.detach().cpu() for k, v in model.named_quantized_weights().items()
                },
                "config": asdict(cfg),
                "step": cfg.steps,
            },
            run_dir / "checkpoint_final.pt",
        )

    summary: dict[str, Any] = {
        "run_id": cfg.run_id,
        **git_info,
        "hardware": hw_info,
        "seed": cfg.seed,
        "config": asdict(cfg),
        "resolved_quant": asdict(quant_cfg),
        "wall_time_sec": wall_time,
        "t_mem": t_mem,
        "t_val25": t_val25,
        "t_val75": t_val75,
        "t_grok": t_grok,
        "grokked": t_grok is not None,
        "best_val_acc": best_val_acc,
        "max_val_loss_after_mem": max_val_loss_after_mem,
        "final_metrics": last_row,
        "height_at_mem": height_at_mem,
        "height_at_grok": height_at_grok,
        "llc_records": llc_records,
    }
    _write_json_atomic(run_dir / "summary.json", summary)

    # Atomic DONE sentinel written strictly last
    with done_marker.open("w", encoding="utf-8") as df:
        df.write(f"DONE {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n")
        df.flush()
        os.fsync(df.fileno())

    return summary


def load_run_config_from_yaml(path: str | Path) -> RunConfig:
    with Path(path).open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    if "betas" in raw and isinstance(raw["betas"], list):
        raw["betas"] = tuple(raw["betas"])
    return RunConfig(**raw)


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Single-run float64 grokking trainer.")
    parser.add_argument("--config", type=str, default=None, help="YAML file for RunConfig.")
    parser.add_argument("--run-id", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--task", type=str, default=None)
    parser.add_argument("--arch", type=str, default=None)
    parser.add_argument("--loss", type=str, default=None)
    parser.add_argument("--dtype", type=str, default=None, choices=["float64", "float32"])
    parser.add_argument(
        "--allow-fp32-control",
        action="store_true",
        help="Explicit opt-in for float32 ONLY on the Softmax Collapse negative control.",
    )
    parser.add_argument("--quant-mode", type=str, default=None)
    parser.add_argument("--k", type=int, default=None)
    parser.add_argument("--m", type=int, default=None)
    parser.add_argument("--clamp-int-bits", type=int, default=None)
    parser.add_argument("--optimizer", type=str, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--log-every", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--num-threads", type=int, default=None)
    parser.add_argument("--shuffled-labels", action="store_true")
    parser.add_argument("--eval-llc", action="store_true")
    args = parser.parse_args(argv)

    cfg = load_run_config_from_yaml(args.config) if args.config else RunConfig()
    overrides = {
        "run_id": args.run_id,
        "output_dir": args.output_dir,
        "task": args.task,
        "arch": args.arch,
        "loss": args.loss,
        "dtype": args.dtype,
        "quant_mode": args.quant_mode,
        "k": args.k,
        "m": args.m,
        "clamp_int_bits": args.clamp_int_bits,
        "optimizer": args.optimizer,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "steps": args.steps,
        "log_every": args.log_every,
        "seed": args.seed,
        "device": args.device,
        "num_threads": args.num_threads,
    }
    for key, val in overrides.items():
        if val is not None:
            setattr(cfg, key, val)
    if args.shuffled_labels:
        cfg.shuffled_labels = True
    if args.eval_llc:
        cfg.eval_llc = True
    if args.allow_fp32_control:
        cfg.allow_fp32_control = True

    summary = run_training(cfg)
    print(
        f"[{summary['run_id']}] done in {summary['wall_time_sec']:.1f}s | "
        f"t_mem={summary['t_mem']} t_grok={summary['t_grok']} | "
        f"val_acc={summary['final_metrics']['val_acc']:.4f} | "
        f"H_layer={summary['final_metrics']['H_layer']:.2f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
