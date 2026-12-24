"""IMM v1.39 Stage E General Mixture Training (E1) + Zero-Shot Evaluation (E2) Runner.

Mirrors imm_v1_38_stage_e/run_stage_e_general_lm.py identically:
- Same tokenizer_1_38_bpe16k.json and /data/imm_v1_38_stage_e_general_corpus/ (strictly read-only)
- Same 20M tok M_1M (2442 steps * 8192 tok) / 200M tok XL_10M (24415 steps * 8192 tok) schedule
- Same E2 BLiMP/LAMBADA/PIQA/ARC-Easy + val_mixed & held-out domain PPL evaluation
- Writes run outputs to /data/imm_v1_39_stage_e_run/
- Supports --smoke for 2-step end-to-end verification (train + SIGKILL resume + zero-grad E2).
"""

from __future__ import annotations

import os

for _env_k in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_env_k] = "1"
os.environ["PYTHONHASHSEED"] = "0"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["TRITON_DEFAULT_FP_FUSION"] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import argparse
import json
import math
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
import torch.nn.functional as F

from imm_v1_36_scaling.micro_pools_1_36 import compute_aux_mse_v136, compute_beta_sparsity_loss_v136
from imm_v1_38_precursor.telemetry_1_38 import measure_o1_state_bytes
from imm_v1_38_stage_e.e2_evaluators import evaluate_stage_e2_suite
from imm_v1_38_stage_e.stage_e_corpus import (
    DEFAULT_E2_DIR,
    DEFAULT_STAGE_E_CORPUS_DIR,
    DEFAULT_TOKENIZER_PUBLIC_PATH,
    atomic_write_json,
    utc_now_iso,
)
from imm_v1_39_delta_mixer import SIGNED_BY_MODEL, VOCAB_SIZE_E
from imm_v1_39_delta_mixer.models_1_39 import (
    V139_TIERS,
    active_non_emb_params,
    apply_vram_fraction_from_env,
    build_mup_optimizer_v1_39,
    build_v139_model,
    enforce_strict_fp32,
)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_STAGE_E_V139_RUN_DIR = Path("/data/imm_v1_39_stage_e_run")
PUBLIC_V139_DIR = REPO_ROOT / "public" / "data" / "v1_39_delta_mixer"
CPA_VENV_PYTHON = Path("/home/mrpoink/Projects/CPA/.venv/bin/python")

TIER_EXEC_CFG_E: dict[str, dict[str, Any]] = {
    "S_250k": {"seq_len": 512, "micro_batch": 8, "grad_accum": 2, "use_grad_ckpt": False},
    "M_1M": {"seq_len": 512, "micro_batch": 8, "grad_accum": 2, "use_grad_ckpt": False},
    "XL_10M": {"seq_len": 512, "micro_batch": 2, "grad_accum": 8, "use_grad_ckpt": True},
    "XXL_30M": {"seq_len": 512, "micro_batch": 1, "grad_accum": 16, "use_grad_ckpt": True},
}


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


def configure_determinism(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = "0"
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)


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


def _save_rolling_ckpt(ckpt_dir: Path, ck_obj: dict[str, Any]) -> Path:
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
    for cand in (ckpt_dir / "ckpt_latest.pt", ckpt_dir / "ckpt_prev.pt"):
        if cand.exists():
            try:
                return torch.load(cand, map_location="cpu", weights_only=False)
            except Exception:
                continue
    return None


def build_stage_e_v1_39_plan(
    corpus_dir: Path = DEFAULT_STAGE_E_CORPUS_DIR,
    e2_dir: Path = DEFAULT_E2_DIR,
    tok_path: Path = DEFAULT_TOKENIZER_PUBLIC_PATH,
    run_dir: Path = DEFAULT_STAGE_E_V139_RUN_DIR,
) -> dict[str, Any]:
    """Emit Stage E v1.39 job schedule matching v1.38's exact 20M (M_1M) and 200M (XL_10M) token budgets."""
    toks_per_step = 8192
    m_steps = 2442
    xl_steps = 24415
    py_exe = _resolve_cpa_python()
    py_path = str(REPO_ROOT / "python")
    jobs: list[dict[str, Any]] = []

    for seed, repeat in ((101, False), (102, False), (103, False), (101, True)):
        tag = f"{seed}_repeat" if repeat else str(seed)
        jid = f"e1_v139_M1M_s{tag}"
        jobs.append(
            {
                "job_id": jid,
                "wave": "E1-Anchor",
                "arm": "IMM-PureLM-v1.39",
                "tier": "M_1M",
                "seed": int(seed),
                "is_repeat": bool(repeat),
                "total_steps": int(m_steps),
                "tokens_budget": int(m_steps * toks_per_step),
                "chinchilla_tok_per_param": 20,
                "cmd": (
                    f"PYTHONPATH={py_path} {py_exe} -m imm_v1_39_delta_mixer.run_stage_e_v1_39 "
                    f"--job-id {jid} --tier M_1M --seed {seed} {'--repeat ' if repeat else ''}"
                    f"--device auto --total-steps {m_steps} --ckpt-every 250 --resume "
                    f"--corpus-dir {corpus_dir} --e2-dir {e2_dir} --tok-path {tok_path} --run-dir {run_dir}"
                ),
            }
        )

    for seed, repeat in ((101, False), (102, False), (103, False), (101, True)):
        tag = f"{seed}_repeat" if repeat else str(seed)
        jid = f"e1_v139_XL10M_s{tag}"
        jobs.append(
            {
                "job_id": jid,
                "wave": "E1-Anchor" if seed == 101 and not repeat else "E1-Confirm",
                "arm": "IMM-PureLM-v1.39",
                "tier": "XL_10M",
                "seed": int(seed),
                "is_repeat": bool(repeat),
                "total_steps": int(xl_steps),
                "tokens_budget": int(xl_steps * toks_per_step),
                "chinchilla_tok_per_param": 20,
                "cmd": (
                    f"PYTHONPATH={py_path} {py_exe} -m imm_v1_39_delta_mixer.run_stage_e_v1_39 "
                    f"--job-id {jid} --tier XL_10M --seed {seed} {'--repeat ' if repeat else ''}"
                    f"--device auto --total-steps {xl_steps} --ckpt-every 250 --resume "
                    f"--corpus-dir {corpus_dir} --e2-dir {e2_dir} --tok-path {tok_path} --run-dir {run_dir}"
                ),
            }
        )

    return {
        "schema": "imm_v1_39_stage_e_plan_v1",
        "signed_by_model": SIGNED_BY_MODEL,
        "timestamp_utc": utc_now_iso(),
        "vocab_size": VOCAB_SIZE_E,
        "chinchilla_tok_per_param": 20,
        "jobs": jobs,
    }


def run_single_job_v1_39(
    *,
    job_id: str,
    tier_name: str,
    seed: int,
    repeat: bool = False,
    device_str: str = "auto",
    total_steps: int = 4,
    ckpt_every: int = 2,
    resume: bool = True,
    stop_after_step: int | None = None,
    corpus_dir: Path = DEFAULT_STAGE_E_CORPUS_DIR,
    e2_dir: Path = DEFAULT_E2_DIR,
    tok_path: Path = DEFAULT_TOKENIZER_PUBLIC_PATH,
    run_dir: Path = DEFAULT_STAGE_E_V139_RUN_DIR,
    seq_len_override: int | None = None,
    micro_batch_override: int | None = None,
    grad_accum_override: int | None = None,
    skip_e2_eval: bool = False,
    smoke_e2: bool = False,
    notify_ready_file: Path | None = None,
    milestone_tokens: tuple[int, ...] = (50_000_000, 100_000_000),
) -> dict[str, Any]:
    """Run (or resume) one IMM v1.39 Stage E training + zero-grad E2 evaluation job."""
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

    tcfg = V139_TIERS[tier_name]
    model = build_v139_model(tier_name=tier_name, device=dev, vocab_size=VOCAB_SIZE_E, enforce_band=True)
    model.use_grad_ckpt = use_grad_ckpt

    param_info = active_non_emb_params(model)
    o1_len_b = 128 if (dev.type == "cpu" and (smoke_e2 or skip_e2_eval)) else (1024 if dev.type == "cpu" else 4096)
    o1_info = measure_o1_state_bytes(model, dev, len_a=16, len_b=o1_len_b)
    opt = build_mup_optimizer_v1_39(model, lr_base=float(tcfg["lr_base"]), weight_decay=0.01)
    sched = _build_warmup_cosine_scheduler(opt, total_steps=int(total_steps), warmup_frac=0.05, min_lr_ratio=0.1)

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
            loss = ce + compute_aux_mse_v136(model, 0.15, 0.0) + compute_beta_sparsity_loss_v136(model)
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
        "schema": "imm_v1_39_stage_e_job_result_v1",
        "signed_by_model": SIGNED_BY_MODEL,
        "timestamp_utc": utc_now_iso(),
        "job_id": job_id,
        "arm": "IMM-PureLM-v1.39",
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


def run_smoke_suite_v1_39(
    out_dir: Path = PUBLIC_V139_DIR,
    corpus_dir: Path = DEFAULT_STAGE_E_CORPUS_DIR,
    e2_dir: Path = DEFAULT_E2_DIR,
    tok_path: Path = DEFAULT_TOKENIZER_PUBLIC_PATH,
) -> dict[str, Any]:
    """Run 2-step CPU-only Stage-E smoke suite (2-step train + E2 zero-grad eval + SIGKILL resume parity)."""
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    smoke_run_dir = out_dir / "_smoke_tmp"

    res = run_single_job_v1_39(
        job_id="smoke_v139_2step",
        tier_name="S_250k",
        seed=101,
        device_str="cpu",
        total_steps=2,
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

    sigkill_job = "smoke_sigkill_v139"
    sigkill_dir = smoke_run_dir / "jobs" / sigkill_job
    ready_file = sigkill_dir / "ckpt_step1_ready.flag"
    if ready_file.exists():
        ready_file.unlink()

    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    for _ek in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[_ek] = "1"
    env["PYTHONHASHSEED"] = "0"
    env["PYTHONPATH"] = str(REPO_ROOT / "python")
    cmd = [
        sys.executable,
        "-m",
        "imm_v1_39_delta_mixer.run_stage_e_v1_39",
        "--job-id",
        sigkill_job,
        "--tier",
        "S_250k",
        "--seed",
        "101",
        "--device",
        "cpu",
        "--total-steps",
        "20",
        "--ckpt-every",
        "1",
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
            raise RuntimeError("Timed out waiting for step-1 checkpoint in SIGKILL test")
        time.sleep(0.02)

    os.kill(proc.pid, signal.SIGKILL)
    proc.wait(timeout=5.0)

    ck_loaded = _load_rolling_ckpt(sigkill_dir / "ckpts")
    if ck_loaded is None:
        raise RuntimeError("Failed to load rolling checkpoint after SIGKILL")
    killed_at_step = int(ck_loaded["step"])
    resume_target_steps = killed_at_step + 1

    resumed_res = run_single_job_v1_39(
        job_id=sigkill_job,
        tier_name="S_250k",
        seed=101,
        device_str="cpu",
        total_steps=20,
        ckpt_every=1,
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
    uninterrupted_res = run_single_job_v1_39(
        job_id="smoke_uninterrupted_v139",
        tier_name="S_250k",
        seed=101,
        device_str="cpu",
        total_steps=20,
        ckpt_every=1,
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
    e2 = res["e2_metrics"]
    summary = {
        "schema": "imm_v1_39_stage_e_smoke_v1",
        "signed_by_model": SIGNED_BY_MODEL,
        "timestamp_utc": utc_now_iso(),
        "wall_s": wall_s,
        "non_emb_params": res["non_emb_params"],
        "o1_state_bytes": res["o1_state_bytes"],
        "o1_byte_diff": res["o1_byte_diff"],
        "step_losses": res["step_losses"],
        "e2_smoke": {
            "zero_grad_verified": e2["zero_grad_guard"]["zero_grad_verified"],
            "blimp_paradigms": e2["blimp"]["paradigm_count"],
            "blimp_macro_acc": e2["blimp"]["macro_accuracy"],
            "lambada_ppl": e2["lambada"]["final_word_ppl"],
            "piqa_acc_norm": e2["piqa"]["acc_norm"],
            "arc_easy_acc_norm": e2["arc_easy"]["acc_norm"],
            "val_mixed_ppl": e2["heldout_ppl"]["val_mixed"]["ppl"],
        },
        "sigkill_resume": {
            "killed_at_ckpt_step": killed_at_step,
            "resumed_to_step": resume_target_steps,
            "resume_loss_diff": float(max_diff),
        },
        "passed": bool(
            res["o1_byte_diff"] == 0
            and e2["zero_grad_guard"]["zero_grad_verified"]
            and max_diff == 0.0
            and all(math.isfinite(float(x)) for x in res["step_losses"])
        ),
    }
    atomic_write_json(out_dir / "stage_e_v1_39_smoke_summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="IMM v1.39 Stage E General Mixture Trainer & Evaluator")
    parser.add_argument("--plan-json", action="store_true")
    parser.add_argument("--plan-out", type=str, default=str(PUBLIC_V139_DIR / "stage_e_v1_39_plan.json"))
    parser.add_argument("--smoke", action="store_true", help="Run 2-step CPU-only smoke suite")
    parser.add_argument("--out-dir", type=str, default=None)
    parser.add_argument("--job-id", type=str, default="")
    parser.add_argument("--tier", type=str, default="M_1M")
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--repeat", action="store_true")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--total-steps", type=int, default=2442)
    parser.add_argument("--ckpt-every", type=int, default=250)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stop-after-step", type=int, default=None)
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument("--micro-batch", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--skip-e2-eval", action="store_true")
    parser.add_argument("--corpus-dir", type=str, default=str(DEFAULT_STAGE_E_CORPUS_DIR))
    parser.add_argument("--e2-dir", type=str, default=str(DEFAULT_E2_DIR))
    parser.add_argument("--tok-path", type=str, default=str(DEFAULT_TOKENIZER_PUBLIC_PATH))
    parser.add_argument("--run-dir", type=str, default=str(DEFAULT_STAGE_E_V139_RUN_DIR))
    parser.add_argument("--notify-ready-file", type=str, default="")
    parser.add_argument("--milestone-tokens", type=int, nargs="*", default=[50_000_000, 100_000_000])
    args = parser.parse_args()

    if args.plan_json:
        plan = build_stage_e_v1_39_plan(
            corpus_dir=Path(args.corpus_dir),
            e2_dir=Path(args.e2_dir),
            tok_path=Path(args.tok_path),
            run_dir=Path(args.run_dir),
        )
        atomic_write_json(Path(args.plan_out), plan)
        print(json.dumps(plan, indent=2))
        return

    if args.smoke:
        summary = run_smoke_suite_v1_39(
            out_dir=(Path(args.out_dir) if args.out_dir else PUBLIC_V139_DIR),
            corpus_dir=Path(args.corpus_dir),
            e2_dir=Path(args.e2_dir),
            tok_path=Path(args.tok_path),
        )
        print(json.dumps(summary, indent=2))
        return

    if not args.job_id:
        raise SystemExit("Must pass --plan-json, --smoke, or --job-id")

    res = run_single_job_v1_39(
        job_id=args.job_id,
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
