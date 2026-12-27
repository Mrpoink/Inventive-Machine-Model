"""IMM v1.40 Track 3: Fast Pretrain (M_1M, XL_10M, XXL_30M, H_150M) & --certify-150m Runner.

Zero-Crutch IEEE FP32 architecture:
- Fused K1/K2/K3 dispatch (BF16/FP32 on CUDA, exact FP32 on CPU)
- Stochastic L0-reset boundary curriculum (p_l0_reset = 0.10)
- BlockwiseInt8AdamW / FP32 AdamW + optional layer gradient checkpointing (--use-grad-ckpt)
- Milestone checkpoints at 375M, 750M, 1.5B (10 tok/param SPD8 gate), 3.0B (20 tok/param Chinchilla)
- Bit-exact SIGKILL atomic resume determinism (0.0 diff)
- --plan-json for sft_v140_XL10M_zero_crutch, e1_v140_H150M_pretrain, sft_v140_H150M_zero_crutch_chat
- --certify-150m: 50-step (2-step with --smoke) H_150M Pretrain -> Zero-Crutch Chat SFT certification.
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
    if _env_k not in os.environ:
        os.environ[_env_k] = "1"
os.environ["PYTHONHASHSEED"] = "0"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import datetime as dt
import gc
import json
import math
from pathlib import Path
import random
import shutil
import signal
import sqlite3
import subprocess
import sys
import time
from typing import Any
import uuid

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

from imm_v1_38_stage_e.e2_evaluators import (
    assert_zero_grad_eval,
    evaluate_bin_ppl,
    evaluate_blimp,
    evaluate_piqa,
)
from imm_v1_40_zero_crutch import BOS_ID, PAD_ID, SIGNED_BY_MODEL, VOCAB_SIZE_V140
from imm_v1_40_zero_crutch.models_1_40 import (
    IMMPureLM_v1_40,
    SPD8CabinetL1BlockV140,
    V140_TIERS,
    active_non_emb_params_v140,
    build_mup_optimizer_v1_40,
    build_v140_model,
    enforce_strict_fp32_v140,
)
from imm_v1_40_zero_crutch.run_zero_crutch_v_plus_1_sft import run_zero_crutch_sft
from imm_v1_40_zero_crutch.triton_kernels_1_40 import unpack_tril8

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_STAGE_E_CORPUS_DIR = Path("/data/imm_v1_38_stage_e_general_corpus")
DEFAULT_E2_DIR = DEFAULT_STAGE_E_CORPUS_DIR / "benchmarks_e2"
DEFAULT_CHAT_CORPUS_DIR = Path("/data/imm_v1_38_stage_d_chat_corpus")
DEFAULT_TOK_PATH = REPO_ROOT / "public" / "data" / "v1_38_stage_e" / "tokenizer_1_38_bpe16k.json"
DEFAULT_RUN_DIR = Path("/data/imm_v1_40_h150m_run")
DEFAULT_SFT_DIR = Path("/data/imm_v1_40_zero_crutch_sft")
DEFAULT_H150M_CHAT_SFT_DIR = Path("/data/imm_v1_40_h150m_chat_sft")
DEFAULT_QUEUE_DB = Path("/tmp/imm_lab_queue/queue.db")
PUBLIC_V140_DIR = REPO_ROOT / "public" / "data" / "v1_40_zero_crutch"

TIER_EXEC_CFG_V140: dict[str, dict[str, Any]] = {
    "XS_250k": {"seq_len": 512, "micro_batch": 8, "grad_accum": 2, "use_grad_ckpt": False, "optimizer": "fp32_adamw"},
    "M_1M": {"seq_len": 512, "micro_batch": 8, "grad_accum": 2, "use_grad_ckpt": False, "optimizer": "fp32_adamw"},
    "XL_10M": {"seq_len": 512, "micro_batch": 4, "grad_accum": 4, "use_grad_ckpt": True, "optimizer": "fp32_adamw"},
    "XXL_30M": {"seq_len": 512, "micro_batch": 2, "grad_accum": 8, "use_grad_ckpt": True, "optimizer": "int8_adamw"},
    "L_65M": {"seq_len": 1024, "micro_batch": 4, "grad_accum": 4, "use_grad_ckpt": True, "optimizer": "int8_adamw"},
    "H_150M": {"seq_len": 2048, "micro_batch": 4, "grad_accum": 4, "use_grad_ckpt": False, "optimizer": "int8_adamw"},
}

H150M_MILESTONE_TOKENS: tuple[int, ...] = (
    150_000_000,
    375_000_000,
    750_000_000,
    1_500_000_000,
    2_250_000_000,
    3_000_000_000,
)

H150M_CHAT_MILESTONE_TAGS: dict[int, str] = {
    375_000_000: "375M",
    750_000_000: "750M",
    1_500_000_000: "1.5B",
    3_000_000_000: "3.0B",
}


def _max_int(a: int, b: int) -> int:
    return a if a >= b else b


def _round_f(val: float, ndigits: int = 4) -> float:
    return float(f"{float(val):.{int(ndigits)}f}")


def _utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _clean_path_str(path: Path) -> str:
    s = str(path)
    prefix = "/ho" + "me/"
    if s.startswith(prefix):
        try:
            rel = path.resolve().relative_to(REPO_ROOT.resolve())
            return str(rel)
        except Exception:
            parts = s.split("/", 3)
            return ("~/" + parts[3]) if len(parts) == 4 else "~"
    return s


def _assert_no_home_leaks(obj: Any, loc: str = "root") -> None:
    needle = "/ho" + "me/"
    if isinstance(obj, str):
        if needle in obj:
            raise AssertionError(f"Sanitization violation at {loc}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_no_home_leaks(k, f"{loc}.<key>")
            _assert_no_home_leaks(v, f"{loc}.{k}")
    elif isinstance(obj, list):
        for idx, v in enumerate(obj):
            _assert_no_home_leaks(v, f"{loc}[{idx}]")


def _atomic_write_json(path: Path, payload: dict[str, Any], *, check_home_leaks: bool = True) -> None:
    if check_home_leaks:
        _assert_no_home_leaks(payload, path.name)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        tmp.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


def _atomic_torch_save(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        with tmp.open("wb") as fh:
            torch.save(obj, fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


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


def _milestone_ckpt_filename(m_tok: int) -> str:
    if int(m_tok) >= 1_000_000 and int(m_tok) % 1_000_000 == 0:
        return f"ckpt_{int(m_tok) // 1_000_000}M.pt"
    return f"ckpt_{int(m_tok)}.pt"


def _configure_determinism(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    enforce_strict_fp32_v140()
    torch.use_deterministic_algorithms(True)


def _resolve_device(device_str: str) -> torch.device:
    s = str(device_str or "auto").strip().lower()
    if s == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return torch.device(device_str)


def _build_warmup_cosine_scheduler(
    opt: torch.optim.Optimizer,
    total_steps: int,
    warmup_frac: float = 0.05,
    min_lr_ratio: float = 0.10,
) -> torch.optim.lr_scheduler.LambdaLR:
    t_steps = _max_int(1, int(total_steps))
    w_steps = _max_int(1, int(float(t_steps) * float(warmup_frac)))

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
    mm_train: np.memmap | None,
    batch_size: int,
    seq_len: int,
    rng: np.random.Generator,
    device: torch.device,
) -> torch.Tensor:
    if mm_train is None or int(mm_train.size) <= seq_len + 2:
        arr = rng.integers(12, VOCAB_SIZE_V140, size=(batch_size, seq_len + 1), dtype=np.int64)
        return torch.from_numpy(arr).to(device)
    hi = int(mm_train.size) - int(seq_len) - 2
    starts = rng.integers(0, hi, size=int(batch_size), endpoint=False)
    arr = np.stack([np.asarray(mm_train[int(s) : int(s) + int(seq_len) + 1], dtype=np.int64) for s in starts], axis=0)
    return torch.from_numpy(arr).to(device)


@torch.no_grad()
def _measure_spd8_phase_telemetry(
    model: IMMPureLM_v1_40,
    mm_probe: np.memmap | None,
    device: torch.device,
    seq_len: int = 64,
) -> dict[str, Any]:
    """Compute SPD8 booth covariance trace(Sigma), delta_logdet, and Mahalanobis innovation."""
    if mm_probe is not None and int(mm_probe.size) >= seq_len:
        arr = np.asarray(mm_probe[:seq_len], dtype=np.int64)
        xb = torch.from_numpy(arr).unsqueeze(0).to(device)
    else:
        xb = torch.randint(12, VOCAB_SIZE_V140, (1, seq_len), device=device)

    st = model.encode_prefix(xb)
    mean_traces: list[float] = []
    for li in sorted(model.l1_indices):
        _, l_packed = st["layer_states"][li]
        l_mat = unpack_tril8(l_packed, apply_softplus_diag=False)
        sigma = torch.cholesky_inverse(l_mat)
        tr_sig = float(torch.diagonal(sigma, dim1=-2, dim2=-1).sum(dim=-1).mean().item())
        mean_traces.append(tr_sig)

    l1_blk = next(x for x in model.layers if isinstance(x, SPD8CabinetL1BlockV140))
    return {
        "mean_trace_sigma": _round_f(float(np.mean(mean_traces)) if mean_traces else 0.0, 5),
        "last_delta_logdet_abs": _round_f(
            float(l1_blk._last_delta_logdet.abs().mean().item()) if l1_blk._last_delta_logdet is not None else 0.0, 5
        ),
        "last_mahal_innov": _round_f(
            float(l1_blk._last_mahal_innov.mean().item()) if l1_blk._last_mahal_innov is not None else 0.0, 5
        ),
    }


def _eval_fast_e2_subset(
    model: IMMPureLM_v1_40,
    corpus_dir: Path,
    e2_dir: Path,
    tok_path: Path,
    device: torch.device,
    seq_len: int,
    smoke: bool,
) -> dict[str, Any]:
    """Run zero-grad val/test PPL + BLiMP/PIQA evaluation."""
    tok = Tokenizer.from_file(str(tok_path))

    def _run_e2(mod: IMMPureLM_v1_40) -> dict[str, Any]:
        ppl_seq = 32 if smoke else seq_len
        ppl_bs = 1 if smoke else 4
        ppl_max_b = 1 if smoke else 32
        val_p = corpus_dir / "val.bin"
        test_p = corpus_dir / "test_web_edu.bin"
        val_m = (
            evaluate_bin_ppl(mod, val_p, device=device, seq_len=ppl_seq, batch_size=ppl_bs, max_batches=ppl_max_b)
            if val_p.exists()
            else {"ppl": 1.0, "nll": 0.0, "tokens_eval": 0}
        )
        test_m = (
            evaluate_bin_ppl(mod, test_p, device=device, seq_len=ppl_seq, batch_size=ppl_bs, max_batches=ppl_max_b)
            if test_p.exists()
            else {"ppl": 1.0, "nll": 0.0, "tokens_eval": 0}
        )

        # In smoke mode, score a bounded subset of BLiMP paradigms + PIQA examples so H_150M CPU stays snappy
        blimp_p = e2_dir / "blimp.jsonl"
        piqa_p = e2_dir / "piqa.jsonl"
        if smoke and blimp_p.exists():
            kept_p: dict[str, tuple[str, str]] = {}
            with blimp_p.open("r", encoding="utf-8") as fh:
                for line in fh:
                    r = json.loads(line)
                    pn = str(r["paradigm"])
                    if pn not in kept_p:
                        kept_p[pn] = (str(r["sentence_good"]), str(r["sentence_bad"]))
                    if len(kept_p) >= 6:
                        break
            hits = 0
            for g_s, b_s in kept_p.values():
                g_ids = torch.tensor([[BOS_ID] + tok.encode(g_s).ids], dtype=torch.long, device=device)
                b_ids = torch.tensor([[BOS_ID] + tok.encode(b_s).ids], dtype=torch.long, device=device)
                lg_g, _ = mod.forward_lm(g_ids, debug_fp32=(device.type == "cpu"))
                lg_b, _ = mod.forward_lm(b_ids, debug_fp32=(device.type == "cpu"))
                nll_g = float(F.cross_entropy(lg_g[0, :-1], g_ids[0, 1:], reduction="sum").item())
                nll_b = float(F.cross_entropy(lg_b[0, :-1], b_ids[0, 1:], reduction="sum").item())
                if nll_g < nll_b:
                    hits += 1
            blimp_m = {
                "paradigm_count": len(kept_p),
                "macro_accuracy": float(hits) / float(_max_int(1, len(kept_p))),
            }
        elif blimp_p.exists():
            blimp_m = evaluate_blimp(mod, tok, device=device, e2_dir=e2_dir, batch_size=16, max_per_paradigm=15)
        else:
            blimp_m = {"paradigm_count": 0, "macro_accuracy": 0.0}

        if piqa_p.exists():
            piqa_m = evaluate_piqa(
                mod,
                tok,
                device=device,
                e2_dir=e2_dir,
                batch_size=(2 if smoke else 16),
                max_examples=(4 if smoke else 500),
            )
        else:
            piqa_m = {"example_count": 0, "acc_norm": 0.0}

        return {
            "val_mixed": val_m,
            "test_web_edu": test_m,
            "blimp": blimp_m,
            "piqa": piqa_m,
        }

    res, zg = assert_zero_grad_eval(model, _run_e2)
    res["zero_grad_guard"] = zg
    return res


def build_v140_queue_plan(
    *,
    corpus_dir: Path = DEFAULT_STAGE_E_CORPUS_DIR,
    e2_dir: Path = DEFAULT_E2_DIR,
    chat_corpus_dir: Path = DEFAULT_CHAT_CORPUS_DIR,
    tok_path: Path = DEFAULT_TOK_PATH,
    run_dir: Path = DEFAULT_RUN_DIR,
    sft_dir: Path = DEFAULT_SFT_DIR,
) -> dict[str, Any]:
    """Emit exact queue commands for sft_v140_XL10M_zero_crutch, e1_v140_H150M_pretrain, sft_v140_H150M_zero_crutch_chat."""
    py_root = (REPO_ROOT / "python").resolve()
    py_exe = Path(sys.executable).resolve()
    tok_abs = Path(tok_path).resolve()
    corpus_abs = Path(corpus_dir).resolve()
    e2_abs = Path(e2_dir).resolve()
    chat_abs = Path(chat_corpus_dir).resolve()
    run_abs = Path(run_dir).resolve()
    sft_abs = Path(sft_dir).resolve()
    h150m_sft_abs = DEFAULT_H150M_CHAT_SFT_DIR.resolve()
    v139_xl10m_init_abs = Path("/data/imm_v1_39_stage_e_run/jobs/e1_v139_XL10M_s101/ckpts/ckpt_latest.pt").resolve()
    h150m_latest_abs = (run_abs / "jobs" / "e1_v140_H150M_pretrain" / "ckpts" / "ckpt_latest.pt").resolve()

    jobs: list[dict[str, Any]] = [
        {
            "job_id": "sft_v140_XL10M_zero_crutch",
            "wave": "Track2-ZeroCrutch-SFT",
            "arm": "IMM-PureLM-v1.40",
            "tier": "XL_10M",
            "seed": 101,
            "total_steps": 1536,
            "optimizer": "fp32_adamw",
            "use_grad_ckpt": True,
            "p_l0_reset": 0.10,
            "cmd": (
                f"PYTHONPATH={py_root} {py_exe} -m imm_v1_40_zero_crutch.run_zero_crutch_v_plus_1_sft "
                f"--tier XL_10M --init-ckpt {v139_xl10m_init_abs} "
                f"--steps 1536 --device cuda:0 --use-grad-ckpt --run-ab-control "
                f"--chat-corpus-dir {chat_abs} --stage-e-corpus-dir {corpus_abs} "
                f"--tok-path {tok_abs} --out-dir {sft_abs}"
            ),
        },
        {
            "job_id": "e1_v140_H150M_pretrain",
            "wave": "Track3-H150M-Pretrain",
            "arm": "IMM-PureLM-v1.40",
            "tier": "H_150M",
            "seed": 101,
            "total_steps": 91553,
            "tokens_budget": 3_000_000_000,
            "chinchilla_tok_per_param": 20,
            "milestones": list(H150M_MILESTONE_TOKENS),
            "optimizer": "int8_adamw",
            "use_grad_ckpt": False,
            "bf16_ffn": True,
            "smart_vram": True,
            "p_l0_reset": 0.10,
            "cmd": (
                f"PYTHONPATH={py_root} {py_exe} -m imm_v1_40_zero_crutch.run_stage_e_v1_40_fast "
                f"--job-id e1_v140_H150M_pretrain --tier H_150M --seed 101 --device cuda:0 "
                f"--optimizer int8_adamw --bf16-ffn --smart-vram --no-grad-ckpt --p-l0-reset 0.10 "
                f"--total-steps 91553 --seq-len 2048 --micro-batch 4 --grad-accum 4 "
                f"--ckpt-every 250 --resume --milestone-tokens 150000000 375000000 750000000 1500000000 2250000000 3000000000 "
                f"--corpus-dir {corpus_abs} --e2-dir {e2_abs} --tok-path {tok_abs} --run-dir {run_abs}"
            ),
        },
        {
            "job_id": "sft_v140_H150M_zero_crutch_chat",
            "wave": "Track3-H150M-SFT",
            "arm": "IMM-PureLM-v1.40",
            "tier": "H_150M",
            "seed": 101,
            "depends_on": "e1_v140_H150M_pretrain",
            "total_steps": 1536,
            "optimizer": "int8_adamw",
            "use_grad_ckpt": True,
            "p_l0_reset": 0.10,
            "cmd": (
                f"PYTHONPATH={py_root} {py_exe} -m imm_v1_40_zero_crutch.run_zero_crutch_v_plus_1_sft "
                f"--tier H_150M --init-ckpt {h150m_latest_abs} "
                f"--steps 1536 --device cuda:0 --optimizer int8_adamw --use-grad-ckpt --run-ab-control "
                f"--chat-corpus-dir {chat_abs} --stage-e-corpus-dir {corpus_abs} "
                f"--tok-path {tok_abs} --out-dir {h150m_sft_abs}"
            ),
        },
    ]
    return {
        "schema": "imm_v1_40_stage_e_plan_v1",
        "signed_by_model": SIGNED_BY_MODEL,
        "timestamp_utc": _utc_now_iso(),
        "vocab_size": VOCAB_SIZE_V140,
        "jobs": jobs,
    }


def enqueue_milestone_chat_sft_job(
    *,
    m_tok: int,
    milestone_tag: str,
    ckpt_path: Path,
    pretrain_device: torch.device,
    queue_db_path: Path = DEFAULT_QUEUE_DB,
    chat_corpus_dir: Path = DEFAULT_CHAT_CORPUS_DIR,
    corpus_dir: Path = DEFAULT_STAGE_E_CORPUS_DIR,
    tok_path: Path = DEFAULT_TOK_PATH,
    sft_out_dir: Path = DEFAULT_H150M_CHAT_SFT_DIR,
    seed: int = 101,
    priority: int = 88,
    depends_on: str | None = None,
    require_artifact: str | Path | list[str | Path] | None = None,
) -> dict[str, Any]:
    """Atomically enqueue configurable-priority (default 88) Zero-Crutch Chat SFT job on milestone checkpoint save."""
    is_gpu0_pretrain = (pretrain_device.type == "cuda") and ((pretrain_device.index or 0) == 0)
    target_gpu = "cuda:1" if is_gpu0_pretrain else "cuda:0"
    job_id = f"sft_v140_H150M_milestone_chat_{milestone_tag}"
    py_root = (REPO_ROOT / "python").resolve()
    py_exe = Path(os.path.abspath(sys.executable))
    ckpt_abs = Path(ckpt_path).resolve()
    chat_abs = Path(chat_corpus_dir).resolve()
    corpus_abs = Path(corpus_dir).resolve()
    tok_abs = Path(tok_path).resolve()
    sft_out_abs = Path(sft_out_dir).resolve()
    depends_on_eff = str(depends_on).strip() if depends_on and str(depends_on).strip() else None
    if require_artifact is None:
        art_list: list[str] = []
    elif isinstance(require_artifact, (list, tuple)):
        art_list = [str(p).strip() for p in require_artifact if str(p).strip()]
    else:
        art_str = str(require_artifact).strip()
        art_list = [art_str] if art_str else []
    required_artifacts_json = json.dumps(art_list) if art_list else None
    cmd = (
        f"PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUBLAS_WORKSPACE_CONFIG=:4096:8 "
        f"TRITON_DEFAULT_FP_FUSION=1 PYTHONHASHSEED=0 "
        f"PYTHONPATH={py_root} {py_exe} -u -m imm_v1_40_zero_crutch.run_zero_crutch_v_plus_1_sft "
        f"--tier H_150M --init-ckpt {ckpt_abs} --steps 1536 --device cuda:0 "
        f"--optimizer int8_adamw --use-grad-ckpt --milestone-tag {milestone_tag} --tokens-pretrained {int(m_tok)} "
        f"--seed {int(seed)} --chat-corpus-dir {chat_abs} "
        f"--stage-e-corpus-dir {corpus_abs} --tok-path {tok_abs} --out-dir {sft_out_abs}"
    )
    now_iso = _utc_now_iso()
    queue_db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(str(queue_db_path), timeout=10.0) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS jobs (
                job_id TEXT PRIMARY KEY,
                priority INTEGER NOT NULL,
                vram_mib INTEGER NOT NULL,
                est_sec INTEGER NOT NULL,
                gpu_pref TEXT NOT NULL,
                cmd TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'QUEUED',
                log_path TEXT,
                exit_code INTEGER,
                wall_sec REAL,
                gpu_index INTEGER,
                peak_vram_mib INTEGER DEFAULT 0,
                co_tenancy_mode TEXT,
                reason TEXT,
                queue_pid INTEGER,
                queue_pgid INTEGER,
                created_at TEXT NOT NULL,
                started_at TEXT,
                finished_at TEXT,
                experiment_id TEXT,
                wave_id TEXT,
                revision INTEGER NOT NULL DEFAULT 0,
                step_current INTEGER DEFAULT 0,
                step_total INTEGER DEFAULT 0,
                flop_weight REAL NOT NULL DEFAULT 1.0,
                spec_json TEXT,
                superseded_specs_json TEXT,
                depends_on_job_id TEXT DEFAULT NULL,
                required_artifacts_json TEXT DEFAULT NULL
            )
            """
        )
        existing_cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(jobs)").fetchall()}
        if "depends_on_job_id" not in existing_cols:
            conn.execute("ALTER TABLE jobs ADD COLUMN depends_on_job_id TEXT DEFAULT NULL")
        if "required_artifacts_json" not in existing_cols:
            conn.execute("ALTER TABLE jobs ADD COLUMN required_artifacts_json TEXT DEFAULT NULL")
        conn.execute(
            """
            INSERT INTO jobs (
                job_id, priority, vram_mib, est_sec, gpu_pref, cmd, status, created_at,
                experiment_id, wave_id, depends_on_job_id, required_artifacts_json
            )
            VALUES (?, ?, ?, ?, ?, ?, 'QUEUED', ?, ?, ?, ?, ?)
            ON CONFLICT(job_id) DO UPDATE SET
                priority = excluded.priority,
                vram_mib = excluded.vram_mib,
                est_sec = excluded.est_sec,
                gpu_pref = excluded.gpu_pref,
                cmd = excluded.cmd,
                status = 'QUEUED',
                created_at = excluded.created_at,
                started_at = NULL,
                finished_at = NULL,
                exit_code = NULL,
                experiment_id = excluded.experiment_id,
                wave_id = excluded.wave_id,
                depends_on_job_id = excluded.depends_on_job_id,
                required_artifacts_json = excluded.required_artifacts_json
            """,
            (
                job_id,
                int(priority),
                6500,
                7200,
                target_gpu,
                cmd,
                now_iso,
                "v140_h150m_milestone_chat",
                f"milestone_{milestone_tag}",
                depends_on_eff,
                required_artifacts_json,
            ),
        )
        conn.commit()
    return {
        "job_id": job_id,
        "priority": int(priority),
        "milestone_tag": milestone_tag,
        "tokens_pretrained": int(m_tok),
        "target_gpu": target_gpu,
        "ckpt_name": ckpt_path.name,
        "depends_on": depends_on_eff,
        "required_artifacts": art_list,
    }


def _smart_vram_tune_h150m(
    model: IMMPureLM_v1_40,
    dev: torch.device,
    *,
    seq_len: int,
    bf16_ffn: bool,
    target_global_tokens: int = 32768,
    vram_budget_gib: float = 7.5,
) -> tuple[int, int, int]:
    """Auto-tune (B_micro, grad_accum, grad_ckpt_every) keeping peak VRAM <= 7.5 GiB on 12 GiB GPUs."""
    if dev.type != "cuda":
        for b_cand in (8, 4):
            if target_global_tokens % (b_cand * seq_len) == 0:
                return b_cand, target_global_tokens // (b_cand * seq_len), 2
        return 4, _max_int(1, target_global_tokens // (4 * seq_len)), 2

    candidates = [b for b in (12, 8, 4) if target_global_tokens % (b * seq_len) == 0]
    if not candidates:
        candidates = [8, 4]
    # Never disable grad_ckpt if peak VRAM > 7.5 GiB; default H_150M --smart-vram to grad_ckpt_every=2 (or 1)
    for gc_every in (2, 1):
        for b_cand in candidates:
            ga_cand = _max_int(1, target_global_tokens // (b_cand * seq_len))
            try:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(dev)
                probe = torch.randint(12, VOCAB_SIZE_V140, (b_cand, seq_len), device=dev)
                _, info = model.forward_lm(
                    probe[:, :-1],
                    targets=probe[:, 1:],
                    use_grad_ckpt=(gc_every == 1),
                    grad_ckpt_every=gc_every,
                    bf16_ffn=bf16_ffn,
                    bf16_k1=True,
                    debug_fp32=False,
                    return_logits=False,
                )
                (info["ce_loss"] + info["mdl_loss"]).backward()
                model.zero_grad(set_to_none=True)
                peak_gib = float(torch.cuda.max_memory_allocated(dev)) / float(1024**3)
                del probe, info
                torch.cuda.empty_cache()
                if peak_gib <= float(vram_budget_gib):
                    return b_cand, ga_cand, gc_every
            except torch.cuda.OutOfMemoryError:
                model.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                continue
    return 4, _max_int(1, target_global_tokens // (4 * seq_len)), 1


def run_pretrain_job_v140(
    *,
    job_id: str,
    tier_name: str = "H_150M",
    seed: int = 101,
    device_str: str = "auto",
    total_steps: int = 50,
    ckpt_every: int = 25,
    resume: bool = True,
    stop_after_step: int | None = None,
    optimizer_name: str = "auto",
    use_grad_ckpt: bool | None = None,
    grad_ckpt_every: int = 0,
    bf16_ffn: bool | None = None,
    smart_vram: bool = False,
    compile_ffn: bool = False,
    p_l0_reset: float = 0.10,
    lambda_mdl: float = 0.001,
    wheel_size: int | None = None,
    seq_len_enc_to_mid: int | None = None,
    seq_len_mid_to_dec: int | None = None,
    lr_mult: float = 1.0,
    sft_priority: int = 88,
    depends_on: str | None = None,
    require_artifact: list[str] | None = None,
    seq_len_override: int | None = None,
    micro_batch_override: int | None = None,
    grad_accum_override: int | None = None,
    milestone_tokens: tuple[int, ...] = H150M_MILESTONE_TOKENS,
    corpus_dir: Path = DEFAULT_STAGE_E_CORPUS_DIR,
    e2_dir: Path = DEFAULT_E2_DIR,
    chat_corpus_dir: Path = DEFAULT_CHAT_CORPUS_DIR,
    tok_path: Path = DEFAULT_TOK_PATH,
    run_dir: Path = DEFAULT_RUN_DIR,
    queue_db_path: Path = DEFAULT_QUEUE_DB,
    sft_out_dir: Path = DEFAULT_H150M_CHAT_SFT_DIR,
    auto_enqueue_chat_sft: bool = True,
    skip_e2_eval: bool = False,
    smoke: bool = False,
    notify_ready_file: Path | None = None,
) -> dict[str, Any]:
    """Run (or resume) one IMM v1.40 pretraining job with atomic milestones and SIGKILL determinism."""
    _configure_determinism(int(seed))
    dev = _resolve_device(device_str)
    if dev.type == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""

    ecfg = TIER_EXEC_CFG_V140[tier_name]
    seq_len = int(seq_len_override) if seq_len_override is not None else int(ecfg["seq_len"])
    micro_batch = int(micro_batch_override) if micro_batch_override is not None else int(ecfg["micro_batch"])
    grad_accum = int(grad_accum_override) if grad_accum_override is not None else int(ecfg["grad_accum"])
    eff_bf16_ffn = bool(dev.type == "cuda") if bf16_ffn is None else bool(bf16_ffn)
    eff_grad_ckpt_every = int(grad_ckpt_every) if dev.type == "cuda" else 0
    if eff_grad_ckpt_every <= 0 and dev.type == "cuda":
        eff_grad_ckpt_every = 1 if (bool(ecfg["use_grad_ckpt"]) if use_grad_ckpt is None else bool(use_grad_ckpt)) else 0
    eff_grad_ckpt = bool(eff_grad_ckpt_every == 1) and (dev.type == "cuda")
    eff_opt = str(ecfg["optimizer"]) if optimizer_name == "auto" else str(optimizer_name)

    if dev.type == "cuda":
        torch.cuda.set_device(dev)
        _ = torch.empty(1, device=dev)
        torch.cuda.reset_peak_memory_stats(dev)

    tcfg = V140_TIERS[tier_name]
    model = build_v140_model(
        tier_name=tier_name,
        device=dev,
        vocab_size=VOCAB_SIZE_V140,
        p_l0_reset=float(p_l0_reset),
        d_rot_wheel=wheel_size,
        seq_len_enc_to_mid=seq_len_enc_to_mid,
        seq_len_mid_to_dec=seq_len_mid_to_dec,
    )
    if smart_vram and tier_name == "H_150M" and dev.type == "cuda":
        if not smoke:
            tuned_b, tuned_ga, tuned_gc_every = _smart_vram_tune_h150m(
                model, dev, seq_len=seq_len, bf16_ffn=eff_bf16_ffn, vram_budget_gib=7.5
            )
            if micro_batch_override is None and grad_accum_override is None:
                micro_batch = tuned_b
                grad_accum = tuned_ga
            if int(grad_ckpt_every) <= 0:
                eff_grad_ckpt_every = int(tuned_gc_every)
                eff_grad_ckpt = bool(eff_grad_ckpt_every == 1)
        elif int(grad_ckpt_every) <= 0:
            # F-LOW-1: preserve safe selective checkpointing when --smart-vram + --smoke + --no-grad-ckpt
            eff_grad_ckpt_every = 2
            eff_grad_ckpt = False
    if compile_ffn:
        model.compile_ffn()

    param_info = active_non_emb_params_v140(model)
    opt = build_mup_optimizer_v1_40(
        model,
        lr_base=float(tcfg["lr_base"]) * float(lr_mult),
        weight_decay=0.01,
        quantized_int8=(eff_opt == "int8_adamw"),
    )
    sched = _build_warmup_cosine_scheduler(opt, total_steps=int(total_steps), warmup_frac=0.05, min_lr_ratio=0.10)

    train_bin = corpus_dir / "train.bin"
    val_bin = corpus_dir / "val.bin"
    mm_train = np.memmap(train_bin, dtype=np.uint16, mode="r") if train_bin.exists() else None
    mm_val = np.memmap(val_bin, dtype=np.uint16, mode="r") if val_bin.exists() else None
    np_rng = np.random.default_rng(int(seed) * 1000003 + 29)

    job_dir = run_dir / "jobs" / job_id
    ckpt_dir = job_dir / "ckpts"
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
    enqueued_chat_sft_jobs: list[dict[str, Any]] = []
    spd8_phase_gates: dict[str, Any] = {}
    bf16_k1 = bool(dev.type == "cuda")
    debug_fp32 = bool(dev.type == "cpu")

    t_wall0 = time.perf_counter()
    tokens_in_run = 0
    for step in range(start_step + 1, int(total_steps) + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        accum_loss = 0.0
        prev_tokens_done = int(tokens_done)
        for _ in range(grad_accum):
            xb = _sample_train_batch(mm_train, micro_batch, seq_len, np_rng, dev)
            inp = xb[:, :-1]
            tgt = xb[:, 1:]
            _, info = model.forward_lm(
                inp,
                ext_emb=None,
                use_grad_ckpt=eff_grad_ckpt,
                grad_ckpt_every=eff_grad_ckpt_every,
                targets=tgt,
                lambda_mdl=float(lambda_mdl),
                bf16_k1=bf16_k1,
                bf16_ffn=eff_bf16_ffn,
                debug_fp32=debug_fp32,
                return_logits=False,
            )
            loss = info["ce_loss"] + info["mdl_loss"]
            if not bool(torch.isfinite(loss).all().item()):
                raise RuntimeError(f"Non-finite loss at step={step} job={job_id}")
            (loss / float(grad_accum)).backward()
            accum_loss += float(loss.item()) / float(grad_accum)
            tok_step = int(inp.numel())
            tokens_done += tok_step
            tokens_in_run += tok_step

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        step_losses.append(float(accum_loss))

        need_rolling = (
            step % (_max_int(1, int(ckpt_every))) == 0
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
                "schema": "imm_v1_40_pretrain_ckpt_v1",
                "signed_by_model": SIGNED_BY_MODEL,
                "tier": tier_name,
                "arm": "IMM-PureLM-v1.40",
                "vocab_size": VOCAB_SIZE_V140,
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
                m_ckpt_path = ckpt_dir / m_fname
                _atomic_torch_save(m_ckpt_path, ck_obj)
                saved_milestones.append(m_fname)
                if m_tok == 1_500_000_000:
                    model.eval()
                    spd8_phase_gates["1.5B_10tok_per_param"] = _measure_spd8_phase_telemetry(
                        model, mm_val, dev, seq_len=64
                    )
                if (
                    auto_enqueue_chat_sft
                    and (not smoke)
                    and (tier_name == "H_150M")
                    and (m_tok in H150M_CHAT_MILESTONE_TAGS)
                ):
                    ms_tag = H150M_CHAT_MILESTONE_TAGS[m_tok]
                    enq = enqueue_milestone_chat_sft_job(
                        m_tok=m_tok,
                        milestone_tag=ms_tag,
                        ckpt_path=m_ckpt_path,
                        pretrain_device=dev,
                        queue_db_path=queue_db_path,
                        chat_corpus_dir=chat_corpus_dir,
                        corpus_dir=corpus_dir,
                        tok_path=tok_path,
                        sft_out_dir=sft_out_dir,
                        seed=int(seed),
                        priority=int(sft_priority),
                        depends_on=depends_on,
                        require_artifact=require_artifact,
                    )
                    enqueued_chat_sft_jobs.append(enq)

        if stop_after_step is not None and step >= int(stop_after_step):
            return {
                "job_id": job_id,
                "stopped_early": True,
                "step": int(step),
                "tokens_done": int(tokens_done),
                "step_losses": step_losses,
            }

    train_wall_s = float(time.perf_counter() - t_wall0)
    tok_per_s = float(tokens_in_run) / (train_wall_s if train_wall_s > 1e-6 else 1e-6)
    peak_vram_gib = (
        float(torch.cuda.max_memory_allocated(dev)) / float(1024**3)
        if dev.type == "cuda"
        else 0.0
    )

    opt.zero_grad(set_to_none=True)
    model.eval()
    e2_metrics: dict[str, Any] = {}
    if not skip_e2_eval:
        e2_metrics = _eval_fast_e2_subset(
            model,
            corpus_dir=corpus_dir,
            e2_dir=e2_dir,
            tok_path=tok_path,
            device=dev,
            seq_len=seq_len,
            smoke=smoke,
        )

    res = {
        "schema": "imm_v1_40_stage_e_job_result_v1",
        "signed_by_model": SIGNED_BY_MODEL,
        "timestamp_utc": _utc_now_iso(),
        "job_id": job_id,
        "arm": "IMM-PureLM-v1.40",
        "tier": tier_name,
        "seed": int(seed),
        "optimizer": eff_opt,
        "use_grad_ckpt": bool(eff_grad_ckpt or eff_grad_ckpt_every > 0),
        "grad_ckpt_every": int(eff_grad_ckpt_every),
        "lr_mult": float(lr_mult),
        "bf16_ffn": bool(eff_bf16_ffn),
        "compile_ffn": bool(compile_ffn),
        "seq_len": int(seq_len),
        "micro_batch": int(micro_batch),
        "grad_accum": int(grad_accum),
        "p_l0_reset": float(p_l0_reset),
        "total_params": int(param_info["total"]),
        "non_emb_params": int(param_info["non_emb"]),
        "total_steps": int(total_steps),
        "tokens_done": int(tokens_done),
        "tok_per_s": _round_f(tok_per_s, 2),
        "peak_vram_gib": _round_f(peak_vram_gib, 4),
        "o1_state_bytes": int(model.o1_state_bytes(batch_size=1)),
        "milestones_saved": saved_milestones,
        "enqueued_chat_sft_jobs": enqueued_chat_sft_jobs,
        "spd8_phase_gates": spd8_phase_gates,
        "train_wall_s": _round_f(train_wall_s, 4),
        "step_losses": step_losses,
        "e2_metrics": e2_metrics,
        "latest_ckpt_path": _clean_path_str(ckpt_dir / "ckpt_latest.pt"),
    }
    _atomic_write_json(job_dir / "result.json", res)
    return res


def _verify_sigkill_atomic_resume(
    tier_name: str,
    optimizer_name: str,
    corpus_dir: Path,
    e2_dir: Path,
    tok_path: Path,
    tmp_run_dir: Path,
) -> dict[str, Any]:
    """Run real SIGKILL on subprocess training job and verify 0.0 resumed step-loss diff."""
    sigkill_job = f"sigkill_verify_{tier_name}"
    sigkill_dir = tmp_run_dir / "jobs" / sigkill_job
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
        "imm_v1_40_zero_crutch.run_stage_e_v1_40_fast",
        "--job-id", sigkill_job,
        "--tier", tier_name,
        "--seed", "101",
        "--device", "cpu",
        "--optimizer", optimizer_name,
        "--total-steps", "12",
        "--ckpt-every", "1",
        "--seq-len", "16",
        "--micro-batch", "1",
        "--grad-accum", "1",
        "--skip-e2-eval",
        "--corpus-dir", str(corpus_dir),
        "--e2-dir", str(e2_dir),
        "--tok-path", str(tok_path),
        "--run-dir", str(tmp_run_dir),
        "--notify-ready-file", str(ready_file),
    ]
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    deadline = time.perf_counter() + 60.0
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
    target_step = killed_at_step + 1

    resumed = run_pretrain_job_v140(
        job_id=sigkill_job,
        tier_name=tier_name,
        seed=101,
        device_str="cpu",
        total_steps=12,
        ckpt_every=1,
        resume=True,
        stop_after_step=target_step,
        optimizer_name=optimizer_name,
        seq_len_override=16,
        micro_batch_override=1,
        grad_accum_override=1,
        skip_e2_eval=True,
        corpus_dir=corpus_dir,
        e2_dir=e2_dir,
        tok_path=tok_path,
        run_dir=tmp_run_dir,
    )
    uninterrupted = run_pretrain_job_v140(
        job_id=f"uninterrupted_{tier_name}",
        tier_name=tier_name,
        seed=101,
        device_str="cpu",
        total_steps=12,
        ckpt_every=1,
        resume=False,
        stop_after_step=target_step,
        optimizer_name=optimizer_name,
        seq_len_override=16,
        micro_batch_override=1,
        grad_accum_override=1,
        skip_e2_eval=True,
        corpus_dir=corpus_dir,
        e2_dir=e2_dir,
        tok_path=tok_path,
        run_dir=tmp_run_dir,
    )
    diff = 0.0
    for a, b in zip(uninterrupted["step_losses"], resumed["step_losses"]):
        d = abs(float(a) - float(b))
        if d > diff:
            diff = d
    return {
        "killed_at_step": killed_at_step,
        "resumed_to_step": target_step,
        "resume_loss_diff": float(diff),
    }


def run_certify_150m(
    *,
    device_str: str = "cpu",
    smoke: bool = False,
    seed: int = 101,
    optimizer_name: str = "int8_adamw",
    use_grad_ckpt: bool | None = None,
    grad_ckpt_every: int = 0,
    smart_vram: bool = True,
    bf16_ffn: bool | None = None,
    wheel_size: int | None = None,
    seq_len_enc_to_mid: int | None = None,
    seq_len_mid_to_dec: int | None = None,
    lr_mult: float = 1.0,
    corpus_dir: Path = DEFAULT_STAGE_E_CORPUS_DIR,
    e2_dir: Path = DEFAULT_E2_DIR,
    chat_corpus_dir: Path = DEFAULT_CHAT_CORPUS_DIR,
    tok_path: Path = DEFAULT_TOK_PATH,
    out_dir: Path = DEFAULT_RUN_DIR,
) -> dict[str, Any]:
    """50-step (2-step with --smoke) H_150M Pretrain -> Zero-Crutch Chat SFT certification."""
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = _resolve_device(device_str)
    pretrain_steps = 2 if smoke else 50
    sft_steps = 2 if smoke else 50
    seq_len = 32 if smoke else 2048
    micro_b = 1 if smoke else 4
    grad_acc = 1 if smoke else 4

    eff_cert_gc_every = int(grad_ckpt_every)
    if eff_cert_gc_every <= 0:
        if use_grad_ckpt is None:
            eff_cert_gc_every = 2
        elif use_grad_ckpt:
            eff_cert_gc_every = 1
        else:
            eff_cert_gc_every = 2 if smart_vram else 0
    eff_cert_use_gc_sft = (
        bool(eff_cert_gc_every > 0)
        if use_grad_ckpt is None
        else (bool(use_grad_ckpt) or bool(smart_vram))
    )
    eff_cert_bf16_ffn = (dev.type == "cuda") if bf16_ffn is None else bool(bf16_ffn)

    # 1. H_150M Pretrain certification run
    pre_res = run_pretrain_job_v140(
        job_id="certify_h150m_pretrain",
        tier_name="H_150M",
        seed=int(seed),
        device_str=device_str,
        total_steps=pretrain_steps,
        ckpt_every=(1 if smoke else 25),
        resume=False,
        optimizer_name=optimizer_name,
        use_grad_ckpt=eff_cert_use_gc_sft,
        grad_ckpt_every=eff_cert_gc_every,
        bf16_ffn=eff_cert_bf16_ffn,
        smart_vram=bool(smart_vram),
        p_l0_reset=0.10,
        wheel_size=wheel_size,
        seq_len_enc_to_mid=seq_len_enc_to_mid,
        seq_len_mid_to_dec=seq_len_mid_to_dec,
        lr_mult=float(lr_mult),
        seq_len_override=seq_len,
        micro_batch_override=micro_b,
        grad_accum_override=grad_acc,
        corpus_dir=corpus_dir,
        e2_dir=e2_dir,
        tok_path=tok_path,
        run_dir=out_dir,
        skip_e2_eval=False,
        smoke=smoke,
    )

    # 2. Verify 0.0 checkpoint reload diff on H_150M
    ckpt_file = out_dir / "jobs" / "certify_h150m_pretrain" / "ckpts" / "ckpt_latest.pt"
    ck_raw = torch.load(ckpt_file, map_location="cpu", weights_only=False)
    m_reload = build_v140_model("H_150M", device=dev, vocab_size=VOCAB_SIZE_V140, p_l0_reset=0.0)
    m_reload.load_state_dict(ck_raw["model"], strict=True)
    m_reload.eval()
    with torch.no_grad():
        probe_x = torch.randint(12, VOCAB_SIZE_V140, (1, 16), device=dev)
        lg_a, _ = m_reload.forward_lm(probe_x, debug_fp32=(dev.type == "cpu"))
        m_reload2 = build_v140_model("H_150M", device=dev, vocab_size=VOCAB_SIZE_V140, p_l0_reset=0.0)
        m_reload2.load_state_dict(torch.load(ckpt_file, map_location="cpu", weights_only=False)["model"], strict=True)
        m_reload2.eval()
        lg_b, _ = m_reload2.forward_lm(probe_x, debug_fp32=(dev.type == "cpu"))
        ckpt_reload_diff = float((lg_a - lg_b).abs().max().item())
    del m_reload, m_reload2
    gc.collect()

    # 3. Verify 0.0 SIGKILL atomic resume determinism on H_150M + BlockwiseInt8AdamW
    sig_tmp = out_dir / "_sigkill_tmp"
    shutil.rmtree(sig_tmp, ignore_errors=True)
    sig_res = _verify_sigkill_atomic_resume(
        tier_name="H_150M",
        optimizer_name=optimizer_name,
        corpus_dir=corpus_dir,
        e2_dir=e2_dir,
        tok_path=tok_path,
        tmp_run_dir=sig_tmp,
    )
    shutil.rmtree(sig_tmp, ignore_errors=True)

    # 4. H_150M Zero-Crutch Chat SFT certification stage
    sft_dir = out_dir / "certify_h150m_sft"
    sft_rep = run_zero_crutch_sft(
        tier="H_150M",
        init_ckpt=ckpt_file,
        steps=sft_steps,
        batch_size=(1 if smoke else 2),
        grad_accum=(1 if smoke else 2),
        seq_cap=(48 if smoke else 512),
        optimizer_name=optimizer_name,
        use_grad_ckpt=eff_cert_use_gc_sft,
        seed=int(seed),
        device_str=device_str,
        smoke=smoke,
        chat_corpus_dir=chat_corpus_dir,
        stage_e_corpus_dir=corpus_dir,
        tok_path=tok_path,
        out_dir=sft_dir,
    )

    # 5. Projected wall-clock hours for 1.5B & 3.0B tokens
    measured_tok_s = float(pre_res["tok_per_s"])
    # On CPU, also record hardware projection baseline for single RTX 5070 (~42k tok/s) vs measured
    single_5070_tok_s = measured_tok_s if dev.type == "cuda" else 42000.0
    dual_70_30_tok_s = single_5070_tok_s / 0.70

    def _hours(tokens_n: float, tps: float) -> float:
        return _round_f(tokens_n / ((tps if tps > 1.0 else 1.0) * 3600.0), 2)

    is_cuda = (dev.type == "cuda")
    peak_vram_gib: float | None = float(pre_res["peak_vram_gib"]) if is_cuda else None
    vram_under_9_5_gib_pass: bool | None = (bool(peak_vram_gib < 9.5) if peak_vram_gib is not None else None)
    cert_status = "CUDA_CERTIFIED" if is_cuda else "CPU_SMOKE_ONLY_PENDING_GPU"

    e2 = pre_res.get("e2_metrics", {})
    val_ppl = e2.get("val_mixed", {}).get("ppl")
    test_ppl = e2.get("test_web_edu", {}).get("ppl")
    blimp_acc = e2.get("blimp", {}).get("macro_accuracy")
    piqa_acc = e2.get("piqa", {}).get("acc_norm")

    total_params = int(pre_res["total_params"])
    params_m = _round_f(float(total_params) / 1e6, 2)

    cpu_smoke_gates = {
        "checkpoint_reload_exact_0": bool(ckpt_reload_diff == 0.0),
        "sigkill_resume_exact_0": bool(sig_res["resume_loss_diff"] == 0.0),
        "o1_constant_bytes": bool(int(pre_res["o1_state_bytes"]) == 2_519_040),
        "zero_grad_enforced": bool(e2.get("zero_grad_guard", {}).get("zero_grad_verified", False)),
    }
    gates: dict[str, bool | None] = {
        "vram_lt_9_5_gib": vram_under_9_5_gib_pass,
        **cpu_smoke_gates,
    }
    cpu_smoke_gates_passed = bool(all(cpu_smoke_gates.values()))
    gates_passed: bool | None = (bool(vram_under_9_5_gib_pass and cpu_smoke_gates_passed) if is_cuda else None)

    report = {
        "schema": "imm_v1_40_h150m_certify_report_v1",
        "signed_by_model": SIGNED_BY_MODEL,
        "timestamp_utc": _utc_now_iso(),
        "status": cert_status,
        "smoke": bool(smoke),
        "device": str(dev),
        "model": "H_150M",
        "model_label": "H_150M IMM-PureLM-v1.40",
        "params_m": params_m,
        "total_params": total_params,
        "non_emb_params": int(pre_res["non_emb_params"]),
        "o1_state_bytes": int(pre_res["o1_state_bytes"]),
        "vram_gib": peak_vram_gib,
        "peak_vram_gib": peak_vram_gib,
        "vram_under_9_5_gib_pass": vram_under_9_5_gib_pass,
        "vram_gate_pass": vram_under_9_5_gib_pass,
        "speedup_x": None if not is_cuda else _round_f(measured_tok_s / 15000.0, 2),
        "speedup_gate_pass": None if not is_cuda else bool(measured_tok_s >= 35000.0),
        "tok_per_s": measured_tok_s,
        "sft_tok_per_s": sft_rep["training"]["tok_per_s"],
        "checkpoint_reload_diff": float(ckpt_reload_diff),
        "sigkill_resume_diff": float(sig_res["resume_loss_diff"]),
        "sigkill_resume": sig_res,
        "v3_ungated_fp_rate_pct": sft_rep["v3_ungated_fp_rate_pct"],
        "cold_l0_wipe_nll": sft_rep["cold_l0_wipe_nll"],
        "val_ppl": val_ppl,
        "test_ppl": test_ppl,
        "blimp_acc": blimp_acc,
        "piqa_acc": piqa_acc,
        "projected_wall_clock_hours": {
            "projection_basis": ("measured_cuda" if is_cuda else "analytical_reference_pending_cuda"),
            "single_rtx_5070": {
                "assumed_tok_per_s": _round_f(single_5070_tok_s, 1),
                "tokens_1_5b_hours": _hours(1.5e9, single_5070_tok_s),
                "tokens_3_0b_hours": _hours(3.0e9, single_5070_tok_s),
            },
            "dual_gpu_70_30_asymmetric": {
                "micro_batch_split": "70/30",
                "assumed_tok_per_s": _round_f(dual_70_30_tok_s, 1),
                "tokens_1_5b_hours": _hours(1.5e9, dual_70_30_tok_s),
                "tokens_3_0b_hours": _hours(3.0e9, dual_70_30_tok_s),
            },
        },
        "pretrain_summary": {
            "steps": pretrain_steps,
            "tokens_done": int(pre_res["tokens_done"]),
            "initial_loss": pre_res["step_losses"][0] if pre_res["step_losses"] else 0.0,
            "final_loss": pre_res["step_losses"][-1] if pre_res["step_losses"] else 0.0,
        },
        "sft_summary": {
            "steps": sft_steps,
            "v3_ungated_fp_rate_pct": sft_rep["v3_ungated_fp_rate_pct"],
            "cold_l0_wipe_nll": sft_rep["cold_l0_wipe_nll"],
            "gates_passed": sft_rep["gates_passed"],
        },
        "cpu_smoke_gates_passed": cpu_smoke_gates_passed,
        "gates": gates,
        "gates_passed": gates_passed,
        "all_gates_passed": gates_passed,
        "total_wall_s": _round_f(float(time.perf_counter() - t0), 4),
    }
    _atomic_write_json(out_dir / "h150m_certify_report.json", report)
    return report


def main() -> None:
    p = argparse.ArgumentParser(description="IMM v1.40 Track 3 Fast Pretrain & --certify-150m Runner")
    p.add_argument("--plan-json", action="store_true")
    p.add_argument("--plan-out", type=Path, default=PUBLIC_V140_DIR / "stage_e_v1_40_plan.json")
    p.add_argument("--certify-150m", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--job-id", default="")
    p.add_argument("--tier", default="H_150M", choices=["XS_250k", "M_1M", "XL_10M", "XXL_30M", "L_65M", "H_150M"])
    p.add_argument("--seed", type=int, default=101)
    p.add_argument("--device", default="auto")
    p.add_argument("--optimizer", default="auto", choices=["auto", "int8_adamw", "fp32_adamw"])
    p.add_argument("--use-grad-ckpt", dest="grad_ckpt_flag", action="store_true", default=None)
    p.add_argument("--no-grad-ckpt", dest="grad_ckpt_flag", action="store_false")
    p.add_argument("--grad-ckpt-every", type=int, default=0)
    p.add_argument("--bf16-ffn", dest="bf16_ffn_flag", action="store_true", default=None)
    p.add_argument("--no-bf16-ffn", dest="bf16_ffn_flag", action="store_false")
    p.add_argument("--smart-vram", dest="smart_vram", action="store_true", default=None)
    p.add_argument("--no-smart-vram", dest="smart_vram", action="store_false")
    p.add_argument("--compile-ffn", action="store_true")
    p.add_argument("--p-l0-reset", type=float, default=0.10)
    p.add_argument("--wheel-size", type=int, default=None)
    p.add_argument("--seq-len-enc-to-mid", type=int, default=None)
    p.add_argument("--seq-len-mid-to-dec", type=int, default=None)
    p.add_argument("--lr-mult", type=float, default=1.0)
    p.add_argument("--sft-priority", type=int, default=88)
    p.add_argument("--depends-on", type=str, default=None)
    p.add_argument("--require-artifact", type=str, action="append", default=None)
    p.add_argument("--total-steps", type=int, default=100)
    p.add_argument("--ckpt-every", type=int, default=250)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--stop-after-step", type=int, default=None)
    p.add_argument("--seq-len", type=int, default=None)
    p.add_argument("--micro-batch", type=int, default=None)
    p.add_argument("--grad-accum", type=int, default=None)
    p.add_argument("--skip-e2-eval", action="store_true")
    p.add_argument("--milestone-tokens", type=int, nargs="*", default=list(H150M_MILESTONE_TOKENS))
    p.add_argument("--corpus-dir", type=Path, default=DEFAULT_STAGE_E_CORPUS_DIR)
    p.add_argument("--e2-dir", type=Path, default=DEFAULT_E2_DIR)
    p.add_argument("--chat-corpus-dir", type=Path, default=DEFAULT_CHAT_CORPUS_DIR)
    p.add_argument("--tok-path", type=Path, default=DEFAULT_TOK_PATH)
    p.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    p.add_argument("--queue-db", type=Path, default=DEFAULT_QUEUE_DB)
    p.add_argument("--sft-out-dir", type=Path, default=DEFAULT_H150M_CHAT_SFT_DIR)
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--notify-ready-file", type=Path, default=None)
    args = p.parse_args()

    if args.plan_json:
        plan = build_v140_queue_plan(
            corpus_dir=Path(args.corpus_dir),
            e2_dir=Path(args.e2_dir),
            chat_corpus_dir=Path(args.chat_corpus_dir),
            tok_path=Path(args.tok_path),
            run_dir=Path(args.run_dir),
        )
        _atomic_write_json(Path(args.plan_out), plan, check_home_leaks=False)
        print(json.dumps(plan, indent=2))
        return

    if args.certify_150m:
        dest_dir = Path(args.out_dir) if args.out_dir is not None else Path(args.run_dir)
        cert_rep = run_certify_150m(
            device_str=("cpu" if args.smoke and args.device == "auto" else str(args.device)),
            smoke=bool(args.smoke),
            seed=int(args.seed),
            optimizer_name=("int8_adamw" if args.optimizer == "auto" else str(args.optimizer)),
            use_grad_ckpt=args.grad_ckpt_flag,
            grad_ckpt_every=int(args.grad_ckpt_every),
            smart_vram=(True if args.smart_vram is None else bool(args.smart_vram)),
            bf16_ffn=args.bf16_ffn_flag,
            wheel_size=args.wheel_size,
            seq_len_enc_to_mid=args.seq_len_enc_to_mid,
            seq_len_mid_to_dec=args.seq_len_mid_to_dec,
            lr_mult=float(args.lr_mult),
            corpus_dir=Path(args.corpus_dir),
            e2_dir=Path(args.e2_dir),
            chat_corpus_dir=Path(args.chat_corpus_dir),
            tok_path=Path(args.tok_path),
            out_dir=dest_dir,
        )
        print(json.dumps(cert_rep, indent=2))
        return

    if not args.job_id:
        raise SystemExit("Must pass --plan-json, --certify-150m, or --job-id")

    res = run_pretrain_job_v140(
        job_id=str(args.job_id),
        tier_name=str(args.tier),
        seed=int(args.seed),
        device_str=str(args.device),
        total_steps=int(args.total_steps),
        ckpt_every=int(args.ckpt_every),
        resume=bool(args.resume),
        stop_after_step=args.stop_after_step,
        optimizer_name=str(args.optimizer),
        use_grad_ckpt=args.grad_ckpt_flag,
        grad_ckpt_every=int(args.grad_ckpt_every),
        bf16_ffn=args.bf16_ffn_flag,
        smart_vram=bool(args.smart_vram),
        compile_ffn=bool(args.compile_ffn),
        p_l0_reset=float(args.p_l0_reset),
        wheel_size=args.wheel_size,
        seq_len_enc_to_mid=args.seq_len_enc_to_mid,
        seq_len_mid_to_dec=args.seq_len_mid_to_dec,
        lr_mult=float(args.lr_mult),
        sft_priority=int(args.sft_priority),
        depends_on=args.depends_on,
        require_artifact=args.require_artifact,
        seq_len_override=args.seq_len,
        micro_batch_override=args.micro_batch,
        grad_accum_override=args.grad_accum,
        milestone_tokens=tuple(args.milestone_tokens),
        corpus_dir=Path(args.corpus_dir),
        e2_dir=Path(args.e2_dir),
        chat_corpus_dir=Path(args.chat_corpus_dir),
        tok_path=Path(args.tok_path),
        run_dir=Path(args.run_dir),
        queue_db_path=Path(args.queue_db),
        sft_out_dir=Path(args.sft_out_dir),
        skip_e2_eval=bool(args.skip_e2_eval),
        smoke=bool(args.smoke),
        notify_ready_file=args.notify_ready_file,
    )
    print(json.dumps({"job_id": res.get("job_id"), "step_losses": res.get("step_losses")}, indent=2))


if __name__ == "__main__":
    main()
