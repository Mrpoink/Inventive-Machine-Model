"""Stage E Modern General Mixture Training (E1) + Zero-Shot Evaluation (E2) Runner.

Supports:
- Wave E1-Anchor (M_1M x 4 runs + XL_10M s101 across 3 arms, ~18-22h)
- Wave E1-Confirm (ADAPTIVE_WAVE: XL_10M s102, s103, s101_repeat, ~36-40h)
- Wave E2 (Offline zero-shot BLiMP/LAMBADA/PIQA/ARC-Easy + domain PPL, ~25 min)
- Atomic rolling checkpoints (ckpt_tmp -> ckpt_prev -> ckpt_latest) with bit-exact SIGKILL resume
- 1/m_ff muP fan-in scaling fix on l0_rot.ff2.weight
- --plan-json for HOLD_AFTER_STAGE_D queue registration
- --smoke for <90s CPU-only end-to-end verification across all 3 arms.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import random
import shutil
import signal
import subprocess
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from imm_v1_36_scaling.micro_pools_1_36 import compute_aux_mse_v136, compute_beta_sparsity_loss_v136
from imm_v1_38_precursor.models_1_38 import (
    V138_TIERS,
    active_non_emb_params,
    apply_vram_fraction_from_env,
    build_v138_model,
    build_v138_optimizer,
    enforce_strict_fp32,
)
from imm_v1_38_precursor.telemetry_1_38 import measure_o1_state_bytes
from imm_v1_38_stage_e import SIGNED_BY_MODEL, STAGE_E_ARMS, VOCAB_SIZE_E
from imm_v1_38_stage_e.e2_evaluators import evaluate_stage_e2_suite
from imm_v1_38_stage_e.stage_e_corpus import (
    DEFAULT_E2_DIR,
    DEFAULT_STAGE_E_CORPUS_DIR,
    DEFAULT_TOKENIZER_PUBLIC_PATH,
    PUBLIC_STAGE_E_DIR,
    atomic_write_json,
    utc_now_iso,
)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_STAGE_E_RUN_DIR = Path("/data/imm_v1_38_stage_e_run")
DEFAULT_QUEUE_DB_PATH = Path("/tmp/imm_lab_queue/queue.db")
QUEUE_TOOL = REPO_ROOT / "tools" / "imm_gpu_queue.py"
BASE_S250K_FF_ROT = float(V138_TIERS["S_250k"]["ff_rot_w6"])
CPA_VENV_PYTHON = Path("/home/mrpoink/Projects/CPA/.venv/bin/python")


def _resolve_cpa_python() -> str:
    exe = Path(sys.executable)
    if exe.exists() and ("CPA" in str(exe) or not CPA_VENV_PYTHON.exists()):
        return str(exe)
    return str(CPA_VENV_PYTHON) if CPA_VENV_PYTHON.exists() else sys.executable


def resolve_device(device_str: str) -> torch.device:
    s = str(device_str or "auto").strip().lower()
    if s == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return torch.device(device_str)

TIER_EXEC_CFG_E: dict[str, dict[str, Any]] = {
    "S_250k": {"seq_len": 512, "micro_batch": 8, "grad_accum": 2, "use_grad_ckpt": False},
    "M_1M": {"seq_len": 512, "micro_batch": 8, "grad_accum": 2, "use_grad_ckpt": False},
    "XL_10M": {"seq_len": 512, "micro_batch": 2, "grad_accum": 8, "use_grad_ckpt": True},
}


def configure_determinism(seed: int) -> None:
    """Enforce deterministic Python, NumPy, and PyTorch execution."""
    os.environ["PYTHONHASHSEED"] = "0"
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)


def build_stage_e_optimizer(
    model: nn.Module,
    lr_base: float,
    weight_decay: float = 0.01,
    fix_l0_ff2_mup: bool = True,
) -> torch.optim.AdamW:
    """Build Stage-E AdamW with 1/m_ff muP fan-in scaling fix on l0_rot.ff2.weight."""
    opt = build_v138_optimizer(model, lr_base=lr_base, weight_decay=weight_decay)
    if not fix_l0_ff2_mup:
        return opt
    if not (hasattr(model, "l0_rot") and hasattr(model.l0_rot, "ff2")):
        return opt

    ff2_w = model.l0_rot.ff2.weight
    d_model = int(getattr(model, "d_model", 64))
    fan_in = float(ff2_w.shape[1])
    scale_lr = (BASE_S250K_FF_ROT / fan_in) if d_model > 64 else 1.0
    target_lr = float(lr_base) * scale_lr

    for grp in opt.param_groups:
        grp["params"] = [p for p in grp["params"] if p is not ff2_w]
    opt.param_groups = [g for g in opt.param_groups if g["params"]]
    opt.add_param_group({"params": [ff2_w], "lr": target_lr, "weight_decay": float(weight_decay)})
    return opt


def _build_warmup_cosine_scheduler(
    opt: torch.optim.Optimizer,
    total_steps: int,
    warmup_frac: float = 0.05,
    min_lr_ratio: float = 0.1,
) -> torch.optim.lr_scheduler.LambdaLR:
    t_steps = int(total_steps) if int(total_steps) > 0 else 1
    w_steps = int(float(t_steps) * float(warmup_frac))
    if w_steps < 1:
        w_steps = 1

    def _lr_lambda(step: int) -> float:
        if step < w_steps:
            return float(step + 1) / float(w_steps)
        denom = float(t_steps - w_steps) if (t_steps - w_steps) > 0 else 1.0
        prog = float(step - w_steps) / denom
        if prog > 1.0:
            prog = 1.0
        cos_v = 0.5 * (1.0 + math.cos(math.pi * prog))
        return float(min_lr_ratio) + (1.0 - float(min_lr_ratio)) * cos_v

    return torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)


def _sample_train_batch(
    mm_train: np.memmap,
    batch_size: int,
    seq_len: int,
    rng: np.random.Generator,
    device: torch.device,
) -> torch.Tensor:
    hi = int(mm_train.size) - int(seq_len) - 1
    if hi <= 1:
        raise RuntimeError(f"train.bin too small ({mm_train.size}) for seq_len={seq_len}")
    starts = rng.integers(0, hi, size=int(batch_size), endpoint=False)
    arr = np.stack([np.asarray(mm_train[int(s) : int(s) + int(seq_len)], dtype=np.int64) for s in starts], axis=0)
    return torch.from_numpy(arr).to(device)


def _atomic_torch_save(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _milestone_ckpt_filename(m_tok: int) -> str:
    if int(m_tok) >= 1_000_000 and int(m_tok) % 1_000_000 == 0:
        return f"ckpt_{int(m_tok) // 1_000_000}M.pt"
    return f"ckpt_{int(m_tok)}.pt"


def _save_rolling_ckpt(
    ckpt_dir: Path,
    ck_obj: dict[str, Any],
) -> Path:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_tmp = ckpt_dir / "ckpt_tmp.pt"
    ckpt_prev = ckpt_dir / "ckpt_prev.pt"
    ckpt_latest = ckpt_dir / "ckpt_latest.pt"
    _atomic_torch_save(ckpt_tmp, ck_obj)
    if ckpt_latest.exists():
        os.replace(ckpt_latest, ckpt_prev)
    os.replace(ckpt_tmp, ckpt_latest)
    return ckpt_latest


def _load_rolling_ckpt(ckpt_dir: Path) -> dict[str, Any] | None:
    ckpt_latest = ckpt_dir / "ckpt_latest.pt"
    ckpt_prev = ckpt_dir / "ckpt_prev.pt"
    for cand in (ckpt_latest, ckpt_prev):
        if cand.exists():
            try:
                return torch.load(cand, map_location="cpu", weights_only=False)
            except Exception:
                continue
    return None


def build_stage_e_plan(
    corpus_dir: Path = DEFAULT_STAGE_E_CORPUS_DIR,
    e2_dir: Path = DEFAULT_E2_DIR,
    tok_path: Path = DEFAULT_TOKENIZER_PUBLIC_PATH,
    run_dir: Path = DEFAULT_STAGE_E_RUN_DIR,
) -> dict[str, Any]:
    """Emit Stage E wave job specs for HOLD_AFTER_STAGE_D queue registration."""
    toks_per_step = 8192  # micro_batch * grad_accum * 512
    m_steps = 2442  # 2442 * 8192 = 20,004,864 tokens (20.00x on M_1M)
    xl_steps = 24415  # 24415 * 8192 = 200,007,680 tokens (20.00x on XL_10M)
    py_exe = _resolve_cpa_python()
    py_path = str(REPO_ROOT / "python")

    jobs: list[dict[str, Any]] = []

    # Wave E1-Anchor: M_1M (101, 102, 103, 101_repeat) + XL_10M (101) across 3 arms (~20h wall)
    for arm_name, cand in STAGE_E_ARMS:
        for seed, repeat in ((101, False), (102, False), (103, False), (101, True)):
            tag = f"{seed}_repeat" if repeat else str(seed)
            jid = f"e1_anchor_M1M_{arm_name}_s{tag}"
            jobs.append(
                {
                    "job_id": jid,
                    "wave": "E1-Anchor",
                    "adaptive_wave": False,
                    "queue_status": "HOLD_AFTER_STAGE_D",
                    "arm": arm_name,
                    "candidate": cand,
                    "tier": "M_1M",
                    "seed": int(seed),
                    "is_repeat": bool(repeat),
                    "total_steps": int(m_steps),
                    "tokens_budget": int(m_steps * toks_per_step),
                    "chinchilla_tok_per_param": 20,
                    "est_gpu_hours": 0.85,
                    "cmd": (
                        f"PYTHONPATH={py_path} {py_exe} -m imm_v1_38_stage_e.run_stage_e_general_lm "
                        f"--job-id {jid} --candidate {cand} --arm-name {arm_name} "
                        f"--tier M_1M --seed {seed} {'--repeat ' if repeat else ''}"
                        f"--device auto --total-steps {m_steps} --ckpt-every 250 --resume "
                        f"--corpus-dir {corpus_dir} --e2-dir {e2_dir} --tok-path {tok_path} --run-dir {run_dir}"
                    ),
                }
            )

    for arm_name, cand in STAGE_E_ARMS:
        jid = f"e1_anchor_XL10M_{arm_name}_s101"
        jobs.append(
            {
                "job_id": jid,
                "wave": "E1-Anchor",
                "adaptive_wave": False,
                "queue_status": "HOLD_AFTER_STAGE_D",
                "arm": arm_name,
                "candidate": cand,
                "tier": "XL_10M",
                "seed": 101,
                "is_repeat": False,
                "total_steps": int(xl_steps),
                "tokens_budget": int(xl_steps * toks_per_step),
                "chinchilla_tok_per_param": 20,
                "est_gpu_hours": 9.8,
                "cmd": (
                    f"PYTHONPATH={py_path} {py_exe} -m imm_v1_38_stage_e.run_stage_e_general_lm "
                    f"--job-id {jid} --candidate {cand} --arm-name {arm_name} "
                    f"--tier XL_10M --seed 101 --device auto --total-steps {xl_steps} --ckpt-every 250 --resume "
                    f"--corpus-dir {corpus_dir} --e2-dir {e2_dir} --tok-path {tok_path} --run-dir {run_dir}"
                ),
            }
        )

    # Wave E1-Confirm (ADAPTIVE_WAVE): remaining XL_10M s102, s103, s101_repeat across 3 arms
    for arm_name, cand in STAGE_E_ARMS:
        for seed, repeat in ((102, False), (103, False), (101, True)):
            tag = f"{seed}_repeat" if repeat else str(seed)
            jid = f"e1_confirm_XL10M_{arm_name}_s{tag}"
            jobs.append(
                {
                    "job_id": jid,
                    "wave": "E1-Confirm",
                    "adaptive_wave": True,
                    "queue_status": "HOLD_AFTER_STAGE_D",
                    "arm": arm_name,
                    "candidate": cand,
                    "tier": "XL_10M",
                    "seed": int(seed),
                    "is_repeat": bool(repeat),
                    "total_steps": int(xl_steps),
                    "tokens_budget": int(xl_steps * toks_per_step),
                    "chinchilla_tok_per_param": 20,
                    "est_gpu_hours": 8.6,
                    "cmd": (
                        f"PYTHONPATH={py_path} {py_exe} -m imm_v1_38_stage_e.run_stage_e_general_lm "
                        f"--job-id {jid} --candidate {cand} --arm-name {arm_name} "
                        f"--tier XL_10M --seed {seed} {'--repeat ' if repeat else ''}"
                        f"--device auto --total-steps {xl_steps} --ckpt-every 250 --resume "
                        f"--corpus-dir {corpus_dir} --e2-dir {e2_dir} --tok-path {tok_path} --run-dir {run_dir}"
                    ),
                }
            )

    anchor_gpu_h = sum(j["est_gpu_hours"] for j in jobs if j["wave"] == "E1-Anchor")
    confirm_gpu_h = sum(j["est_gpu_hours"] for j in jobs if j["wave"] == "E1-Confirm")
    return {
        "schema": "imm_v1_38_stage_e_plan_v1",
        "signed_by_model": SIGNED_BY_MODEL,
        "timestamp_utc": utc_now_iso(),
        "queue_default_status": "HOLD_AFTER_STAGE_D",
        "vocab_size": VOCAB_SIZE_E,
        "chinchilla_tok_per_param": 20,
        "waves": {
            "E1-Anchor": {
                "job_count": 15,
                "est_dual_gpu_wall_h": float(anchor_gpu_h / 1.98),
                "target_band_h": [18.0, 22.0],
            },
            "E1-Confirm": {
                "adaptive_wave": True,
                "job_count": 9,
                "est_dual_gpu_wall_h": float(confirm_gpu_h / 1.98),
                "est_full_e1_dual_gpu_wall_h": float((anchor_gpu_h + confirm_gpu_h) / 1.98),
                "target_full_band_h": [55.0, 62.0],
            },
            "E2": {
                "est_wall_min": 25.0,
                "zero_grad_enforced": True,
            },
        },
        "jobs": jobs,
    }


def run_single_job(
    *,
    job_id: str,
    candidate: str,
    arm_name: str,
    tier_name: str,
    seed: int,
    repeat: bool = False,
    device_str: str = "cpu",
    total_steps: int = 4,
    ckpt_every: int = 2,
    resume: bool = True,
    stop_after_step: int | None = None,
    corpus_dir: Path = DEFAULT_STAGE_E_CORPUS_DIR,
    e2_dir: Path = DEFAULT_E2_DIR,
    tok_path: Path = DEFAULT_TOKENIZER_PUBLIC_PATH,
    run_dir: Path = DEFAULT_STAGE_E_RUN_DIR,
    seq_len_override: int | None = None,
    micro_batch_override: int | None = None,
    grad_accum_override: int | None = None,
    skip_e2_eval: bool = False,
    smoke_e2: bool = False,
    notify_ready_file: Path | None = None,
    milestone_tokens: tuple[int, ...] = (50_000_000, 100_000_000),
) -> dict[str, Any]:
    """Run (or resume) one Stage E training + zero-grad E2 evaluation job."""
    configure_determinism(int(seed))
    enforce_strict_fp32()
    dev = resolve_device(device_str)
    if dev.type == "cuda":
        apply_vram_fraction_from_env(dev)

    ecfg = TIER_EXEC_CFG_E[tier_name]
    seq_len = int(seq_len_override) if seq_len_override is not None else int(ecfg["seq_len"])
    micro_batch = int(micro_batch_override) if micro_batch_override is not None else int(ecfg["micro_batch"])
    grad_accum = int(grad_accum_override) if grad_accum_override is not None else int(ecfg["grad_accum"])
    use_grad_ckpt = bool(ecfg["use_grad_ckpt"]) and (dev.type == "cuda")

    tcfg = V138_TIERS[tier_name]
    model = build_v138_model(candidate, tier_name=tier_name, device=dev, vocab_size=VOCAB_SIZE_E, enforce_band=True)
    if hasattr(model, "use_grad_ckpt"):
        model.use_grad_ckpt = use_grad_ckpt

    param_info = active_non_emb_params(model)
    o1_len_b = 128 if (dev.type == "cpu" and (smoke_e2 or skip_e2_eval)) else (1024 if dev.type == "cpu" else 4096)
    o1_info = measure_o1_state_bytes(model, dev, len_a=16, len_b=o1_len_b)
    opt = build_stage_e_optimizer(model, lr_base=float(tcfg["lr_base"]), weight_decay=0.01, fix_l0_ff2_mup=True)
    sched = _build_warmup_cosine_scheduler(opt, total_steps=int(total_steps), warmup_frac=0.05, min_lr_ratio=0.1)
    is_imm = hasattr(model, "layers") and len(getattr(model, "layers", [])) > 0

    mm_train = np.memmap(corpus_dir / "train.bin", dtype=np.uint16, mode="r")
    np_rng = np.random.default_rng(int(seed) * 1000003 + 29)

    job_dir = run_dir / "jobs" / job_id
    ckpt_dir = job_dir / "ckpts"
    result_path = job_dir / "result.json"
    job_dir.mkdir(parents=True, exist_ok=True)

    start_step = 0
    tokens_done = 0
    step_losses: list[float] = []

    if resume:
        ck = _load_rolling_ckpt(ckpt_dir)
        if ck is not None:
            model.load_state_dict(ck["model"])
            opt.load_state_dict(ck["optimizer"])
            sched.load_state_dict(ck["scheduler"])
            start_step = int(ck["step"])
            tokens_done = int(ck["tokens_done"])
            step_losses = list(ck["step_losses"])
            random.setstate(ck["py_rng"])
            np_rng.bit_generator.state = ck["np_rng"]
            torch.set_rng_state(ck["torch_cpu_rng"])
            if dev.type == "cuda" and ck.get("torch_cuda_rng") is not None:
                torch.cuda.set_rng_state(ck["torch_cuda_rng"], dev)

    milestones_sorted = tuple(sorted(int(m) for m in milestone_tokens if int(m) > 0))
    saved_milestones: list[str] = []
    t_wall0 = time.perf_counter()
    for step in range(start_step + 1, int(total_steps) + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        accum_loss = 0.0
        prev_tokens_done = int(tokens_done)
        for _ in range(grad_accum):
            xb = _sample_train_batch(mm_train, micro_batch, seq_len, np_rng, dev)
            lg, _ = model.forward_lm(xb)
            pred = lg[:, :-1, :].reshape(-1, lg.shape[-1])
            tgt = xb[:, 1:].reshape(-1)
            ce = F.cross_entropy(pred, tgt)
            loss = ce
            if is_imm:
                loss = loss + compute_aux_mse_v136(model, 0.15, 0.0) + compute_beta_sparsity_loss_v136(model)
            if not bool(torch.isfinite(loss).all().item()):
                raise RuntimeError(f"Non-finite loss at step={step} job={job_id}")
            (loss / float(grad_accum)).backward()
            accum_loss += float(ce.item()) / float(grad_accum)
            tokens_done += int(micro_batch * seq_len)

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        step_losses.append(float(accum_loss))

        need_rolling = (
            step % (int(ckpt_every) if int(ckpt_every) > 0 else 1) == 0
            or step == int(total_steps)
            or (stop_after_step is not None and step == int(stop_after_step))
        )
        due_milestones: list[int] = []
        for m_tok in milestones_sorted:
            m_fname = _milestone_ckpt_filename(m_tok)
            m_path = ckpt_dir / m_fname
            if int(tokens_done) >= m_tok and (prev_tokens_done < m_tok or not m_path.exists()):
                due_milestones.append(m_tok)

        if need_rolling or due_milestones:
            ck_obj = {
                "model": model.state_dict(),
                "optimizer": opt.state_dict(),
                "scheduler": sched.state_dict(),
                "step": int(step),
                "tokens_done": int(tokens_done),
                "step_losses": step_losses,
                "py_rng": random.getstate(),
                "np_rng": np_rng.bit_generator.state,
                "torch_cpu_rng": torch.get_rng_state(),
                "torch_cuda_rng": torch.cuda.get_rng_state(dev) if dev.type == "cuda" else None,
            }
            if need_rolling:
                _save_rolling_ckpt(ckpt_dir, ck_obj)
                if notify_ready_file is not None and step >= int(ckpt_every):
                    notify_ready_file.write_text(f"step={step}\n", encoding="utf-8")
            for m_tok in due_milestones:
                m_fname = _milestone_ckpt_filename(m_tok)
                _atomic_torch_save(ckpt_dir / m_fname, ck_obj)
                saved_milestones.append(m_fname)

        if stop_after_step is not None and step >= int(stop_after_step):
            return {
                "job_id": job_id,
                "stopped_early": True,
                "step": int(step),
                "tokens_done": int(tokens_done),
                "milestones_saved": saved_milestones,
                "step_losses": step_losses,
            }

    opt.zero_grad(set_to_none=True)
    e2_metrics: dict[str, Any] = {}
    if not skip_e2_eval:
        e2_metrics = evaluate_stage_e2_suite(
            model,
            device=dev,
            corpus_dir=corpus_dir,
            e2_dir=e2_dir,
            tok_path=tok_path,
            seq_len=seq_len,
            batch_size=(8 if smoke_e2 else 32),
            smoke=smoke_e2,
        )

    res = {
        "schema": "imm_v1_38_stage_e_job_result_v1",
        "signed_by_model": SIGNED_BY_MODEL,
        "timestamp_utc": utc_now_iso(),
        "job_id": job_id,
        "arm": arm_name,
        "candidate": candidate,
        "tier": tier_name,
        "seed": int(seed),
        "is_repeat": bool(repeat),
        "vocab_size": VOCAB_SIZE_E,
        "non_emb_params": int(param_info["non_emb"]),
        "total_steps": int(total_steps),
        "tokens_done": int(tokens_done),
        "milestones_saved": saved_milestones,
        "o1_state_bytes": int(o1_info["o1_state_bytes"]),
        "o1_byte_diff": int(o1_info["o1_byte_diff"]),
        "train_wall_s": float(time.perf_counter() - t_wall0),
        "step_losses": step_losses,
        "e2_metrics": e2_metrics,
    }
    atomic_write_json(result_path, res)
    return res


run_single_stage_e_job = run_single_job


def run_smoke_suite(
    out_dir: Path,
    corpus_dir: Path = DEFAULT_STAGE_E_CORPUS_DIR,
    e2_dir: Path = DEFAULT_E2_DIR,
    tok_path: Path = DEFAULT_TOKENIZER_PUBLIC_PATH,
) -> dict[str, Any]:
    """Run <90s CPU-only end-to-end E1 train + SIGKILL resume + E2 zero-grad eval across all 3 arms."""
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    smoke_run_dir = out_dir / "smoke_runs"

    arm_results: dict[str, Any] = {}
    for idx, (arm_name, cand) in enumerate(STAGE_E_ARMS):
        jid = f"smoke_{arm_name}"
        res = run_single_job(
            job_id=jid,
            candidate=cand,
            arm_name=arm_name,
            tier_name="S_250k",
            seed=101 + idx,
            device_str="cpu",
            total_steps=3,
            ckpt_every=1,
            resume=False,
            corpus_dir=corpus_dir,
            e2_dir=e2_dir,
            tok_path=tok_path,
            run_dir=smoke_run_dir,
            seq_len_override=32,
            micro_batch_override=1,
            grad_accum_override=1,
            skip_e2_eval=False,
            smoke_e2=True,
        )
        arm_results[arm_name] = {
            "non_emb_params": res["non_emb_params"],
            "o1_byte_diff": res["o1_byte_diff"],
            "step_losses": res["step_losses"],
            "zero_grad_verified": res["e2_metrics"]["zero_grad_guard"]["zero_grad_verified"],
            "blimp_paradigms": res["e2_metrics"]["blimp"]["paradigm_count"],
            "blimp_macro_acc": res["e2_metrics"]["blimp"]["macro_accuracy"],
            "lambada_ppl": res["e2_metrics"]["lambada"]["final_word_ppl"],
            "piqa_acc_norm": res["e2_metrics"]["piqa"]["acc_norm"],
            "arc_easy_acc_norm": res["e2_metrics"]["arc_easy"]["acc_norm"],
        }

    # Subprocess SIGKILL resume parity test on IMM-PureLM (S_250k)
    sigkill_job = "smoke_sigkill_IMM"
    sigkill_dir = smoke_run_dir / "jobs" / sigkill_job
    ready_file = sigkill_dir / "ckpt_step2_ready.flag"
    if ready_file.exists():
        ready_file.unlink()

    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    for _ek in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[_ek] = "1"
    env["PYTHONHASHSEED"] = "0"
    env["PYTHONPATH"] = str(REPO_ROOT / "python")
    sigkill_total_steps = 40
    cmd = [
        sys.executable,
        "-m",
        "imm_v1_38_stage_e.run_stage_e_general_lm",
        "--job-id",
        sigkill_job,
        "--candidate",
        "arch5_dft64_2rot1stat_bbarneg_par_l1_tied_p1",
        "--arm-name",
        "IMM-PureLM",
        "--tier",
        "S_250k",
        "--seed",
        "101",
        "--device",
        "cpu",
        "--total-steps",
        str(sigkill_total_steps),
        "--ckpt-every",
        "2",
        "--seq-len",
        "32",
        "--micro-batch",
        "1",
        "--grad-accum",
        "1",
        "--skip-e2-eval",
        "--corpus-dir",
        str(corpus_dir),
        "--e2-dir",
        str(e2_dir),
        "--tok-path",
        str(tok_path),
        "--run-dir",
        str(smoke_run_dir),
        "--notify-ready-file",
        str(ready_file),
    ]
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    deadline = time.perf_counter() + 45.0
    while not ready_file.exists():
        if proc.poll() is not None:
            raise RuntimeError(f"SIGKILL helper exited prematurely with code {proc.returncode}")
        if time.perf_counter() > deadline:
            proc.kill()
            raise RuntimeError("Timed out waiting for step-2 checkpoint in SIGKILL test")
        time.sleep(0.02)

    os.kill(proc.pid, signal.SIGKILL)
    proc.wait(timeout=5.0)

    ck_loaded = _load_rolling_ckpt(sigkill_dir / "ckpts")
    if ck_loaded is None:
        raise RuntimeError("Failed to load rolling checkpoint after SIGKILL")
    killed_at_step = int(ck_loaded["step"])
    resume_target_steps = killed_at_step + 2

    resumed_res = run_single_job(
        job_id=sigkill_job,
        candidate="arch5_dft64_2rot1stat_bbarneg_par_l1_tied_p1",
        arm_name="IMM-PureLM",
        tier_name="S_250k",
        seed=101,
        device_str="cpu",
        total_steps=sigkill_total_steps,
        ckpt_every=2,
        resume=True,
        stop_after_step=resume_target_steps,
        corpus_dir=corpus_dir,
        e2_dir=e2_dir,
        tok_path=tok_path,
        run_dir=smoke_run_dir,
        seq_len_override=32,
        micro_batch_override=1,
        grad_accum_override=1,
        skip_e2_eval=True,
    )
    uninterrupted_res = run_single_job(
        job_id="smoke_uninterrupted_IMM",
        candidate="arch5_dft64_2rot1stat_bbarneg_par_l1_tied_p1",
        arm_name="IMM-PureLM",
        tier_name="S_250k",
        seed=101,
        device_str="cpu",
        total_steps=sigkill_total_steps,
        ckpt_every=2,
        resume=False,
        stop_after_step=resume_target_steps,
        corpus_dir=corpus_dir,
        e2_dir=e2_dir,
        tok_path=tok_path,
        run_dir=smoke_run_dir,
        seq_len_override=32,
        micro_batch_override=1,
        grad_accum_override=1,
        skip_e2_eval=True,
    )
    max_diff = 0.0
    for a, b in zip(uninterrupted_res["step_losses"], resumed_res["step_losses"]):
        d = abs(float(a) - float(b))
        if d > max_diff:
            max_diff = d

    shutil.rmtree(smoke_run_dir, ignore_errors=True)
    wall_s = float(time.perf_counter() - t0)
    summary = {
        "schema": "imm_v1_38_stage_e_smoke_v1",
        "signed_by_model": SIGNED_BY_MODEL,
        "timestamp_utc": utc_now_iso(),
        "wall_s": wall_s,
        "arms": arm_results,
        "sigkill_resume": {
            "killed_at_ckpt_step": killed_at_step,
            "resumed_to_step": resume_target_steps,
            "ref_losses": uninterrupted_res["step_losses"],
            "resumed_losses": resumed_res["step_losses"],
            "resume_loss_diff": float(max_diff),
        },
        "passed": bool(wall_s < 90.0 and max_diff == 0.0),
    }
    atomic_write_json(out_dir / "stage_e_smoke_summary.json", summary)
    return summary


def summarize_stage_e2_results(run_dir: Path) -> dict[str, Any]:
    """Aggregate zero-grad E2 benchmark metrics from completed E1 job result.json files."""
    jobs_dir = run_dir / "jobs"
    records: list[dict[str, Any]] = []
    if jobs_dir.exists():
        for jdir in sorted(jobs_dir.iterdir()):
            rp = jdir / "result.json"
            if not rp.exists():
                continue
            try:
                data = json.loads(rp.read_text(encoding="utf-8"))
            except Exception:
                continue
            if data.get("e2_metrics"):
                records.append(
                    {
                        "job_id": data.get("job_id"),
                        "arm": data.get("arm"),
                        "tier": data.get("tier"),
                        "seed": data.get("seed"),
                        "e2_metrics": data.get("e2_metrics"),
                    }
                )
    summary = {
        "schema": "imm_v1_38_stage_e2_summary_v1",
        "signed_by_model": SIGNED_BY_MODEL,
        "timestamp_utc": utc_now_iso(),
        "zero_grad_enforced": True,
        "completed_e2_records": len(records),
        "records": records,
    }
    atomic_write_json(run_dir / "stage_e2_summary.json", summary)
    return summary


def enqueue_stage_e_jobs(
    db_path: Path,
    *,
    corpus_dir: Path = DEFAULT_STAGE_E_CORPUS_DIR,
    e2_dir: Path = DEFAULT_E2_DIR,
    tok_path: Path = DEFAULT_TOKENIZER_PUBLIC_PATH,
    run_dir: Path = DEFAULT_STAGE_E_RUN_DIR,
    out_dir: Path | None = None,
    mock_apps_json: str | None = None,
) -> dict[str, Any]:
    """Register E1_anchor_20x, E1_confirm_20x, and E2_zeroshot_general_eval strictly in HOLD_AFTER_STAGE_D."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    is_prod_db = db_path.resolve() == DEFAULT_QUEUE_DB_PATH.resolve()
    status_args = (
        []
        if is_prod_db
        else ["--status-json", str(db_path.parent / "gpu_queue_status.json")]
    )
    mock_args = ["--mock-apps-json", mock_apps_json] if mock_apps_json else []
    py_exe = _resolve_cpa_python()
    py_path = str(REPO_ROOT / "python")

    plan = build_stage_e_plan(
        corpus_dir=corpus_dir,
        e2_dir=e2_dir,
        tok_path=tok_path,
        run_dir=run_dir,
    )

    experiments = [
        (
            "E1_anchor_20x",
            "Stage E1-Anchor 20x Chinchilla (M_1M + XL_10M s101)",
            "IMMUTABLE_CONFIRMATORY",
            {
                "planned_runtime": "+18-22h",
                "planned_anchor_h": "18\u201322h",
                "planned_full_h": "55\u201362h",
                "gpu_pref": "both-idle",
                "initial_status": "HOLD_AFTER_STAGE_D",
            },
        ),
        (
            "E1_confirm_20x",
            "Stage E1-Confirm 20x Chinchilla (XL_10M s102/s103/repeat)",
            "ADAPTIVE_WAVE",
            {
                "planned_runtime": "+36-40h",
                "planned_anchor_h": "18\u201322h",
                "planned_full_h": "55\u201362h",
                "gpu_pref": "both-idle",
                "initial_status": "HOLD_AFTER_STAGE_D",
            },
        ),
        (
            "E2_zeroshot_general_eval",
            "Stage E2 Zero-Shot General Eval (BLiMP, LAMBADA, PIQA, ARC-Easy)",
            "IMMUTABLE_CONFIRMATORY",
            {
                "planned_runtime": "+0.4h",
                "planned_anchor_h": "18\u201322h",
                "planned_full_h": "55\u201362h",
                "gpu_pref": "both-idle",
                "initial_status": "HOLD_AFTER_STAGE_D",
                "zero_grad_enforced": True,
            },
        ),
    ]

    for exp_id, title, mode, meta in experiments:
        reg_proc = subprocess.run(
            [
                py_exe,
                str(QUEUE_TOOL),
                "register-experiment",
                "--db-path",
                str(db_path),
                *status_args,
                "--experiment-id",
                exp_id,
                "--title",
                title,
                "--mode",
                mode,
                "--metadata-json",
                json.dumps(meta, sort_keys=True),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if reg_proc.returncode != 0:
            raise RuntimeError(
                f"Failed to register {exp_id}: {reg_proc.stdout} {reg_proc.stderr}"
            )

    enqueued: list[dict[str, Any]] = []
    for job in plan["jobs"]:
        jid = str(job["job_id"])
        wave = str(job["wave"])
        is_anchor = wave == "E1-Anchor"
        exp_id = "E1_anchor_20x" if is_anchor else "E1_confirm_20x"
        prio = 50 if is_anchor else 40
        tier = str(job["tier"])
        vram_mib = 4500 if tier == "M_1M" else 9500
        est_sec = int(float(job.get("est_gpu_hours", 1.0)) * 3600.0 + 0.5)
        non_emb_proxy = 1_000_000.0 if tier == "M_1M" else 10_000_000.0
        flop_weight = float(non_emb_proxy) * float(job.get("tokens_budget", 1))
        raw_cmd = str(job["cmd"])
        cmd_str = raw_cmd if raw_cmd.startswith("PYTHONPATH=") else f"PYTHONPATH={py_path} {raw_cmd}"
        spec = {
            "wave": wave,
            "arm": job["arm"],
            "tier": tier,
            "seed": job["seed"],
            "is_repeat": job["is_repeat"],
            "planned_runtime": "+18-22h" if is_anchor else "+36-40h",
            "initial_status": "HOLD_AFTER_STAGE_D",
        }
        proc = subprocess.run(
            [
                py_exe,
                str(QUEUE_TOOL),
                "enqueue",
                "--db-path",
                str(db_path),
                *status_args,
                *mock_args,
                "--job-id",
                jid,
                "--priority",
                str(prio),
                "--vram-mib",
                str(vram_mib),
                "--est-sec",
                str(est_sec),
                "--gpu-pref",
                "both-idle",
                "--initial-status",
                "HOLD_AFTER_STAGE_D",
                "--experiment-id",
                exp_id,
                "--wave-id",
                wave,
                "--step-total",
                str(int(job.get("total_steps", 0))),
                "--flop-weight",
                str(flop_weight),
                "--spec-json",
                json.dumps(spec, sort_keys=True),
                "--cmd",
                cmd_str,
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"Failed to enqueue {jid}: {proc.stdout} {proc.stderr}"
            )
        enqueued.append(
            {
                "job_id": jid,
                "experiment_id": exp_id,
                "status": "HOLD_AFTER_STAGE_D",
                "gpu_pref": "both-idle",
                "planned_runtime": spec["planned_runtime"],
            }
        )

    # Register and enqueue E2 zero-shot general eval summary job in HOLD_AFTER_STAGE_D
    e2_cmd = (
        f"PYTHONPATH={py_path} {py_exe} -m imm_v1_38_stage_e.run_stage_e_general_lm "
        f"--e2-summary --device auto --run-dir {run_dir}"
    )
    e2_spec = {
        "wave": "E2",
        "planned_runtime": "+0.4h",
        "zero_grad_enforced": True,
        "initial_status": "HOLD_AFTER_STAGE_D",
    }
    e2_proc = subprocess.run(
        [
            py_exe,
            str(QUEUE_TOOL),
            "enqueue",
            "--db-path",
            str(db_path),
            *status_args,
            *mock_args,
            "--job-id",
            "e2_zeroshot_general_eval",
            "--priority",
            "30",
            "--vram-mib",
            "6500",
            "--est-sec",
            "1500",
            "--gpu-pref",
            "both-idle",
            "--initial-status",
            "HOLD_AFTER_STAGE_D",
            "--experiment-id",
            "E2_zeroshot_general_eval",
            "--wave-id",
            "E2",
            "--step-total",
            "1",
            "--flop-weight",
            "1.0",
            "--spec-json",
            json.dumps(e2_spec, sort_keys=True),
            "--cmd",
            e2_cmd,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if e2_proc.returncode != 0:
        raise RuntimeError(
            f"Failed to enqueue e2_zeroshot_general_eval: {e2_proc.stdout} {e2_proc.stderr}"
        )
    enqueued.append(
        {
            "job_id": "e2_zeroshot_general_eval",
            "experiment_id": "E2_zeroshot_general_eval",
            "status": "HOLD_AFTER_STAGE_D",
            "gpu_pref": "both-idle",
            "planned_runtime": "+0.4h",
        }
    )

    manifest = {
        "schema": "imm_v1_38_stage_e_enqueue_v1",
        "signed_by_model": SIGNED_BY_MODEL,
        "timestamp_utc": utc_now_iso(),
        "db_path": str(db_path),
        "initial_status": "HOLD_AFTER_STAGE_D",
        "experiments": [e[0] for e in experiments],
        "jobs": enqueued,
    }
    manifest_dir = (
        out_dir
        if out_dir is not None
        else (PUBLIC_STAGE_E_DIR if is_prod_db else db_path.parent)
    )
    manifest_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(manifest_dir / "stage_e_enqueue_manifest.json", manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="IMM v1.38 Stage E General Mixture Trainer & Evaluator")
    parser.add_argument("--plan-json", action="store_true", help="Emit Stage E queue job plan JSON")
    parser.add_argument("--plan-out", type=str, default=str(PUBLIC_STAGE_E_DIR / "stage_e_queue_plan.json"))
    parser.add_argument("--smoke", action="store_true", help="Run CPU-only <90s smoke suite across all 3 arms")
    parser.add_argument("--enqueue", action="store_true", help="Register Stage E jobs in queue.db with HOLD_AFTER_STAGE_D")
    parser.add_argument("--db", type=Path, default=DEFAULT_QUEUE_DB_PATH)
    parser.add_argument("--mock-apps-json", type=str, default=None)
    parser.add_argument("--e2-summary", action="store_true", help="Summarize zero-grad E2 benchmark results")
    parser.add_argument("--out-dir", type=str, default=None)
    parser.add_argument("--job-id", type=str, default="")
    parser.add_argument("--candidate", type=str, default="arch5_dft64_2rot1stat_bbarneg_par_l1_tied_p1")
    parser.add_argument("--arm-name", type=str, default="IMM-PureLM")
    parser.add_argument("--tier", type=str, default="M_1M")
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--repeat", action="store_true")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--total-steps", type=int, default=100)
    parser.add_argument("--ckpt-every", type=int, default=50)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stop-after-step", type=int, default=None)
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument("--micro-batch", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--skip-e2-eval", action="store_true")
    parser.add_argument("--corpus-dir", type=str, default=str(DEFAULT_STAGE_E_CORPUS_DIR))
    parser.add_argument("--e2-dir", type=str, default=str(DEFAULT_E2_DIR))
    parser.add_argument("--tok-path", type=str, default=str(DEFAULT_TOKENIZER_PUBLIC_PATH))
    parser.add_argument("--run-dir", type=str, default=str(DEFAULT_STAGE_E_RUN_DIR))
    parser.add_argument("--notify-ready-file", type=str, default="")
    parser.add_argument("--milestone-tokens", type=int, nargs="*", default=[50_000_000, 100_000_000])
    args = parser.parse_args()

    if args.plan_json:
        plan = build_stage_e_plan(
            corpus_dir=Path(args.corpus_dir),
            e2_dir=Path(args.e2_dir),
            tok_path=Path(args.tok_path),
            run_dir=Path(args.run_dir),
        )
        atomic_write_json(Path(args.plan_out), plan)
        print(json.dumps(plan, indent=2))
        return

    if args.smoke:
        summary = run_smoke_suite(
            out_dir=(Path(args.out_dir) if args.out_dir else PUBLIC_STAGE_E_DIR),
            corpus_dir=Path(args.corpus_dir),
            e2_dir=Path(args.e2_dir),
            tok_path=Path(args.tok_path),
        )
        print(json.dumps(summary, indent=2))
        return

    if args.enqueue:
        manifest = enqueue_stage_e_jobs(
            db_path=Path(args.db),
            corpus_dir=Path(args.corpus_dir),
            e2_dir=Path(args.e2_dir),
            tok_path=Path(args.tok_path),
            run_dir=Path(args.run_dir),
            out_dir=(Path(args.out_dir) if args.out_dir else None),
            mock_apps_json=args.mock_apps_json,
        )
        print(json.dumps(manifest, indent=2))
        return

    if args.e2_summary:
        summary = summarize_stage_e2_results(run_dir=Path(args.run_dir))
        print(json.dumps(summary, indent=2))
        return

    if not args.job_id:
        raise SystemExit("Must pass --plan-json, --smoke, --enqueue, --e2-summary, or --job-id")

    res = run_single_job(
        job_id=args.job_id,
        candidate=args.candidate,
        arm_name=args.arm_name,
        tier_name=args.tier,
        seed=args.seed,
        repeat=args.repeat,
        device_str=args.device,
        total_steps=args.total_steps,
        ckpt_every=args.ckpt_every,
        resume=args.resume,
        stop_after_step=args.stop_after_step,
        corpus_dir=Path(args.corpus_dir),
        e2_dir=Path(args.e2_dir),
        tok_path=Path(args.tok_path),
        run_dir=Path(args.run_dir),
        seq_len_override=args.seq_len,
        micro_batch_override=args.micro_batch,
        grad_accum_override=args.grad_accum,
        skip_e2_eval=args.skip_e2_eval,
        notify_ready_file=(Path(args.notify_ready_file) if args.notify_ready_file else None),
        milestone_tokens=tuple(args.milestone_tokens),
    )
    print(json.dumps({"job_id": res.get("job_id"), "step_losses": res.get("step_losses")}, indent=2))


if __name__ == "__main__":
    main()
