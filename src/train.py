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

from src.curvature import CurvatureConfig, estimate_hessian_curvature
from src.height import network_height_stats
from src.llc import SGLDConfig, estimate_grok_model_llc
from src.losses import barron_cross_entropy, barron_margins, standard_cross_entropy
from src.models import build_model
from src.quant import QuantConfig, matched_h3a_mantissa_bits, sample_uniform_weight_noise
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
    quant_mode: str = "fp64"
    k: Optional[int] = None
    m: Optional[int] = None
    clamp_int_bits: Optional[int] = None
    exp_bits: int = 4
    # Phase 3C dissection hyperparameters (inactive for Phase 3B modes)
    sigma_g: Optional[float] = None
    sigma_u: Optional[float] = None
    calib_every: int = 50
    sam_rho: Optional[float] = None
    sam_eps: float = 1e-30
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
    # Phase 3C fast deterministic diagnostics & curvature probes (opt-in; preserves bit-exact P3B parity when False)
    p3c_diagnostics: bool = False
    eval_curvature: bool = False
    curvature_lanczos_steps: int = 30
    curvature_hutchinson_probes: int = 10
    noise_eval_draws: int = 5
    perturbed_eval_every: int = 2500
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
    repo_root = Path(__file__).resolve().parent.parent
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo_root, stderr=subprocess.DEVNULL, text=True
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=repo_root, stderr=subprocess.DEVNULL, text=True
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
    if cfg.quant_mode == "gaussian_weight_noise":
        if cfg.k is None:
            raise ValueError("quant_mode='gaussian_weight_noise' requires k.")
        return QuantConfig(mode="gaussian_weight_noise", k=cfg.k)
    if cfg.quant_mode == "frozen_weight_noise":
        if cfg.k is None:
            raise ValueError("quant_mode='frozen_weight_noise' requires k.")
        return QuantConfig(mode="frozen_weight_noise", k=cfg.k)
    if cfg.quant_mode in (
        "fp64_tiny_eps",
        "grad_noise_online_matched",
        "grad_noise_fixed",
        "update_noise",
        "sam",
    ):
        if cfg.dtype != "float64":
            raise ValueError(f"quant_mode={cfg.quant_mode!r} strictly requires dtype='float64'.")
        return QuantConfig(mode="fp64", allow_fp32=False)
    raise ValueError(f"Unsupported quant_mode: {cfg.quant_mode!r}")


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _make_local_generator(device: torch.device, seed: int) -> torch.Generator:
    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed) & 0x7FFFFFFFFFFFFFFF)
    return gen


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

    # Mode-specific validation & canonical parameter resolution for Phase 3C modes
    mode = cfg.quant_mode
    if mode == "fp64_tiny_eps":
        if math.isclose(float(cfg.eps), 1e-8, rel_tol=1e-12):
            cfg.eps = 1e-30
        if float(cfg.eps) > 1e-20:
            raise ValueError(f"quant_mode='fp64_tiny_eps' requires eps <= 1e-20 (got {cfg.eps}).")
    elif mode == "grad_noise_online_matched":
        if cfg.k is None:
            raise ValueError("quant_mode='grad_noise_online_matched' requires integer k (e.g., k=3).")
        if int(cfg.calib_every) < 1:
            raise ValueError(f"calib_every must be >= 1 (got {cfg.calib_every}).")
    elif mode == "grad_noise_fixed":
        if cfg.sigma_g is None:
            cfg.sigma_g = 1e-3
        if float(cfg.sigma_g) <= 0.0:
            raise ValueError(f"sigma_g must be > 0 (got {cfg.sigma_g}).")
    elif mode == "update_noise":
        if cfg.sigma_u is None:
            cfg.sigma_u = 1e-3
        if float(cfg.sigma_u) <= 0.0:
            raise ValueError(f"sigma_u must be > 0 (got {cfg.sigma_u}).")
    elif mode == "sam":
        if cfg.sam_rho is None or float(cfg.sam_rho) <= 0.0:
            raise ValueError(f"quant_mode='sam' requires sam_rho > 0 (got {cfg.sam_rho}).")
        if float(cfg.sam_eps) <= 0.0:
            raise ValueError(f"sam_eps must be > 0 (got {cfg.sam_eps}).")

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

    named_params = list(model.named_parameters())
    param_names = [n for n, _ in named_params]
    params = [p for _, p in named_params]
    total_params = sum(p.numel() for p in params)

    t_mem: Optional[int] = None
    t_val25: Optional[int] = None
    t_val75: Optional[int] = None
    t_grok: Optional[int] = None
    t_mem_perturbed: Optional[int] = None
    t_grok_perturbed: Optional[int] = None
    best_val_acc_perturbed: Optional[float] = None
    height_at_mem: Optional[dict[str, Any]] = None
    height_at_grok: Optional[dict[str, Any]] = None
    best_val_acc = 0.0
    max_val_loss_after_mem = 0.0
    llc_records: list[dict[str, Any]] = []
    curvature_records: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    # Online-matched gradient noise state
    sigma_g_per_tensor: list[float] = [0.0 for _ in params]
    sigma_g_global: float = 0.0
    last_shadow_loss: Optional[float] = None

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
        if cfg.llc_also_master and quant_cfg.mode not in (
            "fp64",
            "matched_noise",
            "gaussian_weight_noise",
            "frozen_weight_noise",
        ):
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
            lf.write(json.dumps(entry, sort_keys=True, allow_nan=False) + "\n")
            lf.flush()
        return entry

    def _compute_clean_grad_norm() -> float:
        """Compute clean full-batch gradient norm without modifying optimizer state."""
        model.eval()
        optimizer.zero_grad(set_to_none=True)
        logits_c = model(train_x, apply_quant=False)
        loss_c = train_loss_fn(logits_c, train_y)
        if not torch.isfinite(loss_c):
            raise FloatingPointError(f"Non-finite clean loss in diagnostic grad norm: {loss_c.item()}")
        grads_c = torch.autograd.grad(loss_c, params, create_graph=False, allow_unused=False)
        if not torch.stack([torch.isfinite(g).all() for g in grads_c]).all():
            raise FloatingPointError("Non-finite clean gradient in diagnostic grad norm.")
        sq = sum(float(g.detach().square().sum().item()) for g in grads_c)
        return math.sqrt(sq)

    def _evaluate_sam_perturbed() -> tuple[float, float, float]:
        """Evaluate (train_loss_pert, val_loss_pert, val_acc_pert) at W + eps*(W) cleanly."""
        assert cfg.sam_rho is not None
        model.eval()
        logits_c = model(train_x, apply_quant=False)
        loss_c = train_loss_fn(logits_c, train_y)
        grads_c = torch.autograd.grad(loss_c, params, create_graph=False, allow_unused=False)
        g_norm = math.sqrt(sum(float(g.detach().square().sum().item()) for g in grads_c))
        scale = float(cfg.sam_rho) / (g_norm + float(cfg.sam_eps))
        with torch.no_grad():
            orig = [p.detach().clone() for p in params]
            for p, g in zip(params, grads_c):
                p.add_(g.detach(), alpha=scale)
            try:
                tr_p_logits = model(train_x, apply_quant=False)
                va_p_logits = model(val_x, apply_quant=False)
                tr_p_loss = float(train_loss_fn(tr_p_logits, train_y).item())
                va_p_loss = float(train_loss_fn(va_p_logits, val_y).item())
                va_p_acc = float((va_p_logits.argmax(dim=-1) == val_y).to(torch.float64).mean().item())
            finally:
                for p, w0 in zip(params, orig):
                    p.copy_(w0)
        return tr_p_loss, va_p_loss, va_p_acc

    def _run_curvature(step: int, tag: str, train_acc: float, val_acc: float) -> dict[str, Any]:
        curv_cfg = CurvatureConfig(
            lanczos_steps=int(cfg.curvature_lanczos_steps),
            hutchinson_probes=int(cfg.curvature_hutchinson_probes),
            seed=int(cfg.seed) * 100_003 + int(step) * 31 + 17,
        )
        if mode == "frozen_weight_noise":
            eval_weights = model.named_frozen_offset_weights()
        else:
            eval_weights = model.named_quantized_weights()
        stats = estimate_hessian_curvature(
            model=model,
            train_x=train_x,
            train_y=train_y,
            loss_fn=llc_loss_fn,
            cfg=curv_cfg,
            weights=eval_weights,
        )
        entry = {
            "step": int(step),
            "tag": tag,
            "train_acc": float(train_acc),
            "val_acc": float(val_acc),
            **stats,
        }
        curvature_records.append(entry)
        return entry

    def _evaluate(
        step: int,
        grad_norm: float,
        step_diag: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        nonlocal t_mem, t_val25, t_val75, t_grok, height_at_mem, height_at_grok
        nonlocal t_mem_perturbed, t_grok_perturbed, best_val_acc_perturbed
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

        just_memorized_perturbed = False
        if cfg.p3c_diagnostics:
            sdiag = step_diag or {}
            with torch.no_grad():
                tr_margins = barron_margins(tr_logits, train_y, allow_fp32=allow_fp32_loss)
                va_margins = barron_margins(va_logits, val_y, allow_fp32=allow_fp32_loss)
                min_margin = float(tr_margins.min().item())
                mean_margin = float(tr_margins.mean().item())
                val_min_margin = float(va_margins.min().item())
                val_mean_margin = float(va_margins.mean().item())

            layer_norms = {
                name: float(torch.linalg.vector_norm(w.detach().to(torch.float64)).item())
                for name, w in q_weights.items()
            }
            total_frob = math.exp(float(h_stats["global_log_norm_inf"]))

            # Clean vs perturbed gradients
            if step == 0:
                grad_norm_clean = _compute_clean_grad_norm()
                grad_norm_perturbed = grad_norm_clean
            elif "grad_norm_clean" in sdiag:
                grad_norm_clean = float(sdiag["grad_norm_clean"])
                grad_norm_perturbed = float(sdiag.get("grad_norm_perturbed", grad_norm_clean))
            elif mode in ("matched_noise", "gaussian_weight_noise", "frozen_weight_noise"):
                grad_norm_clean = _compute_clean_grad_norm()
                grad_norm_perturbed = float(sdiag.get("grad_norm_perturbed", grad_norm))
            else:
                grad_norm_clean = float(grad_norm)
                grad_norm_perturbed = float(sdiag.get("grad_norm_perturbed", grad_norm))

            # Clean & perturbed losses / val accuracy
            train_loss_perturbed: float = float(sdiag.get("train_loss_perturbed", tr_loss))
            val_acc_perturbed: Optional[float] = None
            val_loss_perturbed: Optional[float] = None

            is_milestone = (
                (step == 0)
                or just_memorized
                or just_val25
                or just_val75
                or just_grokked
                or (step == cfg.steps)
            )
            do_expensive_pert_eval = is_milestone or (
                cfg.perturbed_eval_every > 0 and step % int(cfg.perturbed_eval_every) == 0
            )

            if mode == "frozen_weight_noise":
                # Evaluate both bare W (logged in *_clean) and static offset W + xi_fixed (*_perturbed)
                with torch.no_grad():
                    tr_p_logits = model.forward_perturbed_eval(train_x, draw_idx=0)
                    va_p_logits = model.forward_perturbed_eval(val_x, draw_idx=0)
                    train_loss_perturbed = float(train_loss_fn(tr_p_logits, train_y).item())
                    val_loss_perturbed = float(train_loss_fn(va_p_logits, val_y).item())
                    tr_p_acc = float((tr_p_logits.argmax(dim=-1) == train_y).to(torch.float64).mean().item())
                    val_acc_perturbed = float(
                        (va_p_logits.argmax(dim=-1) == val_y).to(torch.float64).mean().item()
                    )
                    tr_p_margins = barron_margins(tr_p_logits, train_y, allow_fp32=allow_fp32_loss)
                    row["train_acc_perturbed"] = tr_p_acc
                    row["max_abs_logit_perturbed"] = float(tr_p_logits.abs().max().item())
                    row["min_margin_perturbed"] = float(tr_p_margins.min().item())
                    row["mean_margin_perturbed"] = float(tr_p_margins.mean().item())
                if t_mem_perturbed is None and tr_p_acc >= 0.99:
                    t_mem_perturbed = step
                    just_memorized_perturbed = True
                if t_grok_perturbed is None and val_acc_perturbed >= 0.95:
                    t_grok_perturbed = step
                if best_val_acc_perturbed is None or val_acc_perturbed > best_val_acc_perturbed:
                    best_val_acc_perturbed = val_acc_perturbed
            elif mode in ("matched_noise", "gaussian_weight_noise"):
                if do_expensive_pert_eval:
                    model.set_quant_step(step)
                    n_draws = max(1, int(cfg.noise_eval_draws))
                    va_accs: list[float] = []
                    va_losses: list[float] = []
                    tr_losses: list[float] = []
                    with torch.no_grad():
                        for d_idx in range(n_draws):
                            va_p = model.forward_perturbed_eval(val_x, draw_idx=d_idx)
                            va_losses.append(float(train_loss_fn(va_p, val_y).item()))
                            va_accs.append(
                                float((va_p.argmax(dim=-1) == val_y).to(torch.float64).mean().item())
                            )
                            if step == 0:
                                tr_p = model.forward_perturbed_eval(train_x, draw_idx=d_idx)
                                tr_losses.append(float(train_loss_fn(tr_p, train_y).item()))
                    val_acc_perturbed = float(np.mean(va_accs))
                    val_loss_perturbed = float(np.mean(va_losses))
                    if step == 0 and tr_losses:
                        train_loss_perturbed = float(np.mean(tr_losses))
            elif mode == "sam":
                if do_expensive_pert_eval:
                    sam_tr_l, sam_va_l, sam_va_a = _evaluate_sam_perturbed()
                    val_acc_perturbed = sam_va_a
                    val_loss_perturbed = sam_va_l
                    if step == 0:
                        train_loss_perturbed = sam_tr_l
            elif mode == "dyadic_ste":
                val_acc_perturbed = va_acc
                val_loss_perturbed = va_loss
                if do_expensive_pert_eval:
                    with torch.no_grad():
                        va_m = model(val_x, apply_quant=False)
                        row["val_acc_master"] = float(
                            (va_m.argmax(dim=-1) == val_y).to(torch.float64).mean().item()
                        )
            else:
                val_acc_perturbed = va_acc
                val_loss_perturbed = va_loss
                if mode == "grad_noise_online_matched" and last_shadow_loss is not None:
                    train_loss_perturbed = float(last_shadow_loss)

            row.update(
                {
                    "train_loss_clean": tr_loss,
                    "train_loss_perturbed": float(train_loss_perturbed),
                    "train_acc_clean": tr_acc,
                    "val_loss_clean": va_loss,
                    "val_acc_clean": va_acc,
                    "val_acc_perturbed": val_acc_perturbed,
                    "val_loss_perturbed": val_loss_perturbed,
                    "max_abs_logit": logit_max_abs,
                    "min_margin": min_margin,
                    "mean_margin": mean_margin,
                    "val_min_margin": val_min_margin,
                    "val_mean_margin": val_mean_margin,
                    "grad_norm_clean": float(grad_norm_clean),
                    "grad_norm_perturbed": float(grad_norm_perturbed),
                    "adam_update_norm": float(sdiag.get("adam_update_norm", 0.0)),
                    "total_frobenius_norm": float(total_frob),
                    "layer_norms": layer_norms,
                }
            )
            if "total_update_norm" in sdiag:
                row["total_update_norm"] = float(sdiag["total_update_norm"])
            if mode == "grad_noise_online_matched":
                row["sigma_g_global"] = float(sigma_g_global)
                row["sigma_g_per_layer"] = {
                    n: float(s) for n, s in zip(param_names, sigma_g_per_tensor)
                }

        if cfg.eval_curvature:
            c_tags: list[str] = []
            mem_trigger = just_memorized_perturbed if mode == "frozen_weight_noise" else just_memorized
            if mem_trigger:
                c_tags.append("mem")
            if step == cfg.steps:
                c_tags.append("final")
            if c_tags:
                curv_entry = _run_curvature(
                    step=step,
                    tag="+".join(c_tags),
                    train_acc=row.get("train_acc_perturbed", tr_acc)
                    if mode == "frozen_weight_noise"
                    else tr_acc,
                    val_acc=val_acc_perturbed
                    if (mode == "frozen_weight_noise" and val_acc_perturbed is not None)
                    else va_acc,
                )
                row["curvature_tag"] = curv_entry["tag"]
                row["lambda_max"] = curv_entry["lambda_max"]
                row["lambda_min"] = curv_entry["lambda_min"]
                row["spectral_norm"] = curv_entry["spectral_norm"]
                row["lambda_max_over_norm2"] = curv_entry["lambda_max_over_norm2"]
                row["hessian_trace"] = curv_entry["hessian_trace"]
                row["hessian_trace_se"] = curv_entry["hessian_trace_se"]
                row["hessian_trace_over_norm2"] = curv_entry["hessian_trace_over_norm2"]
                row["lanczos_residual"] = curv_entry["lanczos_residual"]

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
        mf.write(json.dumps(last_row, sort_keys=True, allow_nan=False) + "\n")
        mf.flush()

        for step in range(1, cfg.steps + 1):
            should_log = (
                (step % cfg.log_every == 0) or (step == cfg.steps) or (step in explicit_llc_steps)
            )
            step_diag: dict[str, Any] = {}
            grad_norm = 0.0

            model.train()
            model.set_quant_step(step)

            if mode == "sam":
                assert cfg.sam_rho is not None
                optimizer.zero_grad(set_to_none=True)
                logits_1 = model(train_x, apply_quant=False)
                loss_1 = train_loss_fn(logits_1, train_y)
                if not torch.isfinite(loss_1):
                    raise FloatingPointError(f"Non-finite SAM step-1 loss at step {step}: {loss_1.item()}")
                loss_1.backward()

                g1_list = [p.grad for p in params]
                if any(g is None or not torch.isfinite(g).all() for g in g1_list):
                    raise FloatingPointError(f"Non-finite SAM step-1 gradient at step {step}.")
                g1_norm = math.sqrt(sum(float(g.detach().square().sum().item()) for g in g1_list if g is not None))
                scale = float(cfg.sam_rho) / (g1_norm + float(cfg.sam_eps))

                with torch.no_grad():
                    orig_weights = [p.detach().clone() for p in params]
                    for p, g in zip(params, g1_list):
                        assert g is not None
                        p.add_(g.detach(), alpha=scale)

                optimizer.zero_grad(set_to_none=True)
                logits_2 = model(train_x, apply_quant=False)
                loss_2 = train_loss_fn(logits_2, train_y)
                if not torch.isfinite(loss_2):
                    raise FloatingPointError(f"Non-finite SAM step-2 loss at step {step}: {loss_2.item()}")
                loss_2.backward()

                g2_list = [p.grad for p in params if p.grad is not None]
                if not torch.stack([torch.isfinite(g).all() for g in g2_list]).all():
                    raise FloatingPointError(f"Non-finite SAM step-2 gradient at step {step}.")

                with torch.no_grad():
                    for p, w0 in zip(params, orig_weights):
                        p.copy_(w0)

                if should_log:
                    g2_norm = math.sqrt(sum(float(g.detach().square().sum().item()) for g in g2_list))
                    grad_norm = g2_norm
                    if cfg.p3c_diagnostics:
                        step_diag["grad_norm_clean"] = g1_norm
                        step_diag["grad_norm_perturbed"] = g2_norm
                        step_diag["train_loss_perturbed"] = float(loss_2.detach().item())
                        pre_step_weights = [p.detach().clone() for p in params]
                optimizer.step()
                if should_log and cfg.p3c_diagnostics:
                    step_diag["adam_update_norm"] = math.sqrt(
                        sum(float((p.detach() - w0).square().sum().item()) for p, w0 in zip(params, pre_step_weights))
                    )

            elif mode in ("grad_noise_online_matched", "grad_noise_fixed"):
                optimizer.zero_grad(set_to_none=True)
                logits = model(train_x, apply_quant=False)
                loss = train_loss_fn(logits, train_y)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite training loss at step {step}: {loss.item()}")
                loss.backward()

                clean_grads_live = [p.grad for p in params if p.grad is not None]
                if not torch.stack([torch.isfinite(g).all() for g in clean_grads_live]).all():
                    raise FloatingPointError(f"Non-finite clean gradient at step {step}.")
                if should_log and cfg.p3c_diagnostics:
                    step_diag["grad_norm_clean"] = math.sqrt(
                        sum(float(g.detach().square().sum().item()) for g in clean_grads_live)
                    )

                if mode == "grad_noise_online_matched":
                    assert cfg.k is not None
                    if step == 1 or (step % int(cfg.calib_every) == 0):
                        clean_clones = [p.grad.detach().clone() for p in params if p.grad is not None]
                        orig_weights = [p.detach().clone() for p in params]
                        with torch.no_grad():
                            for idx, p in enumerate(params):
                                sh_seed = (
                                    cfg.seed * 1_000_003 + step * 1009 + idx * 17 + 271828
                                ) & 0x7FFFFFFFFFFFFFFF
                                xi_w = sample_uniform_weight_noise(p.shape, p.device, k=cfg.k, seed=sh_seed)
                                p.add_(xi_w)
                        optimizer.zero_grad(set_to_none=True)
                        s_logits = model(train_x, apply_quant=False)
                        s_loss = train_loss_fn(s_logits, train_y)
                        if not torch.isfinite(s_loss):
                            raise FloatingPointError(
                                f"Non-finite shadow loss at step {step}: {s_loss.item()}"
                            )
                        s_loss.backward()
                        last_shadow_loss = float(s_loss.detach().item())
                        with torch.no_grad():
                            for p, w0 in zip(params, orig_weights):
                                p.copy_(w0)
                            sq_diff_total = 0.0
                            for idx, (p, g_clean) in enumerate(zip(params, clean_clones)):
                                assert p.grad is not None
                                diff = p.grad.detach() - g_clean
                                if not torch.isfinite(diff).all():
                                    raise FloatingPointError(
                                        f"Non-finite shadow gradient diff at step {step}."
                                    )
                                sq_sum = float(diff.square().sum().item())
                                sq_diff_total += sq_sum
                                sigma_g_per_tensor[idx] = math.sqrt(sq_sum / p.numel())
                                p.grad.copy_(g_clean)
                            sigma_g_global = math.sqrt(sq_diff_total / max(total_params, 1))

                    with torch.no_grad():
                        for idx, p in enumerate(params):
                            assert p.grad is not None
                            sig = sigma_g_per_tensor[idx]
                            if sig > 0.0:
                                g_seed = (
                                    cfg.seed * 1_000_003 + step * 1009 + idx * 17 + 314159
                                ) & 0x7FFFFFFFFFFFFFFF
                                gen = _make_local_generator(p.device, g_seed)
                                noise = torch.randn(p.shape, dtype=torch.float64, device=p.device, generator=gen)
                                p.grad.add_(noise, alpha=sig)
                else:
                    assert cfg.sigma_g is not None
                    sig_fixed = float(cfg.sigma_g)
                    with torch.no_grad():
                        for idx, p in enumerate(params):
                            assert p.grad is not None
                            g_seed = (
                                cfg.seed * 1_000_003 + step * 1009 + idx * 17 + 314159
                            ) & 0x7FFFFFFFFFFFFFFF
                            gen = _make_local_generator(p.device, g_seed)
                            noise = torch.randn(p.shape, dtype=torch.float64, device=p.device, generator=gen)
                            p.grad.add_(noise, alpha=sig_fixed)

                noisy_grads = [p.grad for p in params if p.grad is not None]
                if not torch.stack([torch.isfinite(g).all() for g in noisy_grads]).all():
                    raise FloatingPointError(f"Non-finite noisy gradient at step {step}.")
                if should_log:
                    grad_norm = math.sqrt(sum(float(g.detach().square().sum().item()) for g in noisy_grads))
                    if cfg.p3c_diagnostics:
                        step_diag["grad_norm_perturbed"] = grad_norm
                        pre_step_weights = [p.detach().clone() for p in params]
                optimizer.step()
                if should_log and cfg.p3c_diagnostics:
                    step_diag["adam_update_norm"] = math.sqrt(
                        sum(float((p.detach() - w0).square().sum().item()) for p, w0 in zip(params, pre_step_weights))
                    )

            elif mode == "update_noise":
                assert cfg.sigma_u is not None
                sig_u = float(cfg.sigma_u)
                optimizer.zero_grad(set_to_none=True)
                logits = model(train_x, apply_quant=False)
                loss = train_loss_fn(logits, train_y)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite training loss at step {step}: {loss.item()}")
                loss.backward()

                grads = [p.grad for p in params if p.grad is not None]
                if grads and not torch.stack([torch.isfinite(g).all() for g in grads]).all():
                    raise FloatingPointError(f"Non-finite gradient at step {step}.")
                if should_log:
                    grad_norm = math.sqrt(sum(float(g.detach().square().sum().item()) for g in grads))
                    if cfg.p3c_diagnostics:
                        step_diag["grad_norm_clean"] = grad_norm
                        step_diag["grad_norm_perturbed"] = grad_norm
                        pre_step_weights = [p.detach().clone() for p in params]

                optimizer.step()
                if should_log and cfg.p3c_diagnostics:
                    step_diag["adam_update_norm"] = math.sqrt(
                        sum(float((p.detach() - w0).square().sum().item()) for p, w0 in zip(params, pre_step_weights))
                    )

                with torch.no_grad():
                    for idx, p in enumerate(params):
                        u_seed = (
                            cfg.seed * 1_000_003 + step * 1009 + idx * 17 + 577215
                        ) & 0x7FFFFFFFFFFFFFFF
                        gen = _make_local_generator(p.device, u_seed)
                        noise = torch.randn(p.shape, dtype=torch.float64, device=p.device, generator=gen)
                        p.add_(noise, alpha=sig_u)

                if should_log and cfg.p3c_diagnostics:
                    step_diag["total_update_norm"] = math.sqrt(
                        sum(float((p.detach() - w0).square().sum().item()) for p, w0 in zip(params, pre_step_weights))
                    )

            else:
                # Standard path: ALL Phase 3B modes (bit-exact parity!) + fp64_tiny_eps,
                # gaussian_weight_noise, frozen_weight_noise.
                optimizer.zero_grad(set_to_none=True)
                logits = model(train_x, apply_quant=True)
                loss = train_loss_fn(logits, train_y)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite training loss at step {step}: {loss.item()}")
                loss.backward()

                grads = [p.grad for p in params if p.grad is not None]
                if grads and not torch.stack([torch.isfinite(g).all() for g in grads]).all():
                    raise FloatingPointError(f"Non-finite gradient at step {step}.")

                if should_log:
                    grad_sq = sum(float(g.detach().square().sum().item()) for g in grads)
                    grad_norm = math.sqrt(grad_sq)
                    if cfg.p3c_diagnostics:
                        step_diag["train_loss_perturbed"] = float(loss.detach().item())
                        step_diag["grad_norm_perturbed"] = grad_norm
                        pre_step_weights = [p.detach().clone() for p in params]

                optimizer.step()
                if should_log and cfg.p3c_diagnostics:
                    step_diag["adam_update_norm"] = math.sqrt(
                        sum(float((p.detach() - w0).square().sum().item()) for p, w0 in zip(params, pre_step_weights))
                    )

            if not torch.stack([torch.isfinite(p).all() for p in params]).all():
                raise FloatingPointError(f"Non-finite weight after step {step}.")

            if should_log:
                last_row = _evaluate(step, grad_norm=grad_norm, step_diag=step_diag if cfg.p3c_diagnostics else None)
                mf.write(json.dumps(last_row, sort_keys=True, allow_nan=False) + "\n")
                mf.flush()

    wall_time = float(time.perf_counter() - t0)

    if cfg.save_checkpoint:
        ckpt_payload: dict[str, Any] = {
            "master_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "quantized_weights": {
                k: v.detach().cpu() for k, v in model.named_quantized_weights().items()
            },
            "config": asdict(cfg),
            "step": cfg.steps,
        }
        if mode == "frozen_weight_noise":
            ckpt_payload["frozen_offset_weights"] = {
                k: v.detach().cpu() for k, v in model.named_frozen_offset_weights().items()
            }
        torch.save(ckpt_payload, run_dir / "checkpoint_final.pt")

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
    if cfg.eval_curvature:
        summary["curvature_records"] = curvature_records
    if mode == "frozen_weight_noise":
        summary["t_mem_perturbed"] = t_mem_perturbed
        summary["t_grok_perturbed"] = t_grok_perturbed
        summary["best_val_acc_perturbed"] = best_val_acc_perturbed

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
    parser.add_argument("--sigma-g", type=float, default=None)
    parser.add_argument("--sigma-u", type=float, default=None)
    parser.add_argument("--calib-every", type=int, default=None)
    parser.add_argument("--sam-rho", type=float, default=None)
    parser.add_argument("--sam-eps", type=float, default=None)
    parser.add_argument("--optimizer", type=str, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--eps", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--log-every", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--num-threads", type=int, default=None)
    parser.add_argument("--shuffled-labels", action="store_true")
    parser.add_argument("--eval-llc", action="store_true")
    parser.add_argument("--p3c-diagnostics", action="store_true")
    parser.add_argument("--eval-curvature", action="store_true")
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
        "sigma_g": args.sigma_g,
        "sigma_u": args.sigma_u,
        "calib_every": args.calib_every,
        "sam_rho": args.sam_rho,
        "sam_eps": args.sam_eps,
        "optimizer": args.optimizer,
        "lr": args.lr,
        "eps": args.eps,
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
    if args.p3c_diagnostics:
        cfg.p3c_diagnostics = True
    if args.eval_curvature:
        cfg.eval_curvature = True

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
