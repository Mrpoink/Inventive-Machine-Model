"""Multi-day Pure Token-LM Scaling Campaign (S_250k -> XXL_30M) for IMM v1.38 Stage B."""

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
import copy
import csv
import ctypes
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
import signal
import subprocess
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

from imm_v1_11_1_stress.stats_utils import configure_determinism, device_report, set_device
from imm_v1_19_ext.datasets_1_19 import BOS_ID, DEFAULT_DATASET_DIR, EOS_ID, PAD_ID, ROOMS, VOCAB_SIZE
from imm_v1_36_scaling.micro_pools_1_36 import (
    _build_warmup_cosine_scheduler,
    compute_aux_mse_v136,
    compute_beta_sparsity_loss_v136,
)
from imm_v1_38_precursor.models_1_38 import (
    V138_TIERS,
    active_non_emb_params,
    build_v138_model,
    build_v138_optimizer,
    check_ast_zero_scaffold_v138_models,
    enforce_strict_fp32,
    sample_next_token,
)
from imm_v1_38_precursor.telemetry_1_38 import (
    compute_rep_4gram_rate,
    extract_imm_layer_diagnostics_lm,
    mean_std_ddof1,
    measure_o1_state_bytes,
    probe_grad_rms_lm,
    summarize_calibrated_metrics,
)

enforce_strict_fp32()

SIGNED_BY_MODEL = "Gemini 4 Hydrogen High (gemini-4-hydrogen-tiered-high)"
PG19_CORPUS_DIR = Path("/data/imm_v1_38_pg19_corpus")
PUBLIC_DIR = Path(__file__).resolve().parent.parent.parent / "public" / "data" / "v1_38_precursor"
CALIBRATION_JSON_PATH = PUBLIC_DIR / "multiday_schedule_calibration.json"

CAMPAIGN_TIERS: tuple[str, ...] = ("S_250k", "M_1M", "L_4M", "XL_10M", "XXL_30M")
CAMPAIGN_ARMS: tuple[tuple[str, str], ...] = (
    ("IMM-PureLM", "arch5_dft64_2rot1stat_bbarneg_par_l1_tied_p1"),
    ("GatedDeltaNet-Fair-LM", "gated_deltanet_fair_lm"),
    ("CausalTF-RoPE-Fair-LM", "causal_tf_rope_fair_lm"),
)
CAMPAIGN_SEEDS: tuple[int, ...] = (101, 102, 103)

TIER_EXEC_CFG: dict[str, dict[str, Any]] = {
    "S_250k": {"seq_len": 512, "micro_batch": 16, "grad_accum": 1, "use_grad_ckpt": False},
    "M_1M": {"seq_len": 512, "micro_batch": 8, "grad_accum": 2, "use_grad_ckpt": False},
    "L_4M": {"seq_len": 512, "micro_batch": 4, "grad_accum": 4, "use_grad_ckpt": False},
    "XL_10M": {"seq_len": 512, "micro_batch": 2, "grad_accum": 8, "use_grad_ckpt": True},
    "XXL_30M": {"seq_len": 512, "micro_batch": 1, "grad_accum": 16, "use_grad_ckpt": True},
}

MAX_DISK_CAP_BYTES = 30 * (1024**3)  # 30 GB rolling checkpoint disk cap
ACTORS: tuple[str, ...] = ("Mary", "John", "Sandra", "Daniel")
VERBS: tuple[str, ...] = ("went", "moved", "travelled", "journeyed")
S3_STATES: tuple[str, ...] = ("alpha", "beta", "gamma", "delta", "epsilon", "zeta")


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _set_pdeathsig_sigkill() -> None:
    """Ensure child process dies immediately with SIGKILL if parent supervisor exits."""
    try:
        libc = ctypes.CDLL("libc.so.6")
        libc.prctl(1, signal.SIGKILL)  # PR_SET_PDEATHSIG = 1
    except Exception:
        pass


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    raw = json.dumps(payload, indent=2).encode("utf-8")
    with tmp.open("wb") as fh:
        fh.write(raw)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _atomic_torch_save(path: Path, state_obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as fh:
        torch.save(state_obj, fh)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _log_line(log_fh: Any, msg: str) -> None:
    line = f"[{utc_now_iso()}] {msg}"
    print(line, flush=True)
    if log_fh is not None:
        log_fh.write(line + "\n")
        log_fh.flush()


def _gpu_vram_mib(dev: torch.device) -> float:
    if dev.type != "cuda" or not torch.cuda.is_available():
        return 0.0
    return float(torch.cuda.max_memory_allocated(dev) / float(1024 * 1024))


def _update_supervisor_status(
    status_path: Path,
    *,
    phase: str,
    job_id: str,
    step: int,
    total_steps: int,
    tokens_done: int,
    loss: float,
    tok_s: float,
    elapsed_h: float,
    eta_h: float,
    gpu_vram_mib: float,
    extra: dict[str, Any] | None = None,
) -> None:
    payload: dict[str, Any] = {
        "schema": "imm_v1_38_supervisor_status_v1",
        "signed_by_model": SIGNED_BY_MODEL,
        "timestamp_utc": utc_now_iso(),
        "phase": str(phase),
        "job_id": str(job_id),
        "step": int(step),
        "total_steps": int(total_steps),
        "tokens_done": int(tokens_done),
        "loss": float(loss),
        "tok_s": float(tok_s),
        "elapsed_h": float(elapsed_h),
        "eta_h": float(eta_h),
        "gpu_vram_mib": float(gpu_vram_mib),
    }
    if extra:
        payload.update(extra)
    _atomic_write_json(status_path, payload)


def _load_pg19_memmaps(corpus_dir: Path = PG19_CORPUS_DIR) -> dict[str, np.memmap]:
    man_path = corpus_dir / "pg19_corpus_manifest_sha256.json"
    if not man_path.exists():
        raise FileNotFoundError(f"PG-19 corpus manifest missing: {man_path}")
    out: dict[str, np.memmap] = {}
    for split in ("train", "val", "test"):
        bp = corpus_dir / f"pg19_{split}.bin"
        if not bp.exists():
            raise FileNotFoundError(f"PG-19 memmap missing: {bp}")
        out[split] = np.memmap(bp, dtype=np.uint16, mode="r")
    return out


def _sample_pg19_batch(
    mm: np.memmap,
    batch_size: int,
    seq_len: int,
    rng: np.random.Generator,
    dev: torch.device,
) -> torch.Tensor:
    max_off = int(mm.shape[0]) - int(seq_len) - 1
    offs = rng.integers(0, max_off, size=int(batch_size), dtype=np.int64)
    arr = np.empty((int(batch_size), int(seq_len)), dtype=np.int64)
    for i, off in enumerate(offs):
        arr[i, :] = mm[int(off) : int(off) + int(seq_len)]
    return torch.from_numpy(arr).to(dev)


def _eval_pg19_split(
    model: torch.nn.Module,
    mm: np.memmap,
    seq_len: int,
    n_seqs: int,
    batch_size: int,
    seed_offset: int,
    dev: torch.device,
) -> dict[str, float]:
    was_training = model.training
    model.eval()
    rng = np.random.default_rng(int(seed_offset))
    total_nll = 0.0
    total_toks = 0
    with torch.no_grad():
        for done in range(0, int(n_seqs), int(batch_size)):
            bs = min(int(batch_size), int(n_seqs) - done)
            xb = _sample_pg19_batch(mm, bs, int(seq_len), rng, dev)
            lg, _ = model.forward_lm(xb)
            pred = lg[:, :-1, :].reshape(-1, lg.shape[-1])
            tgt = xb[:, 1:].reshape(-1)
            nll_sum = float(F.cross_entropy(pred, tgt, reduction="sum").item())
            total_nll += nll_sum
            total_toks += int(tgt.numel())
    mean_nll = total_nll / float(max(total_toks, 1))
    ppl = float(math.exp(min(mean_nll, 20.0)))

    # Open-ended generation 4-gram repetition sanity
    gen_seqs: list[list[int]] = []
    g_rng = np.random.default_rng(int(seed_offset) + 777)
    with torch.no_grad():
        prompt = _sample_pg19_batch(mm, 4, 32, g_rng, dev)
        gen = torch.Generator(device=dev)
        gen.manual_seed(int(seed_offset) + 888)
        out_ids = model.generate(prompt, max_new_tokens=64, eos_token_id=None, temperature=0.8, top_p=0.9, generator=gen)
        for row in out_ids[:, 32:].cpu().tolist():
            gen_seqs.append([int(t) for t in row])
    rep_4g = compute_rep_4gram_rate(gen_seqs)

    if was_training:
        model.train()
    return {"nll": float(mean_nll), "ppl": float(ppl), "rep_4gram_rate": float(rep_4g)}


def _build_s2_episode(
    tok: Tokenizer,
    pg_mm: np.memmap,
    ctx_len: int,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Build single 8-turn [USER]/[ASST]/[EOS] generative fact-overwrite episode padded with PG-19 to ctx_len."""
    q_actor = ACTORS[int(rng.integers(0, len(ACTORS)))]
    other = [a for a in ACTORS if a != q_actor][int(rng.integers(0, len(ACTORS) - 1))]
    r0 = ROOMS[int(rng.integers(0, len(ROOMS)))]
    r1_pool = [r for r in ROOMS if r != r0]
    r1 = r1_pool[int(rng.integers(0, len(r1_pool)))]
    r_other = ROOMS[int(rng.integers(0, len(ROOMS)))]
    v0 = VERBS[int(rng.integers(0, len(VERBS)))]
    v1 = VERBS[int(rng.integers(0, len(VERBS)))]
    v2 = VERBS[int(rng.integers(0, len(VERBS)))]

    u_head = tok.encode("User: ").ids
    u_next = tok.encode("\nUser: ").ids
    a_pfx = tok.encode("\nAssistant:").ids
    ack = tok.encode(" Okay.").ids + [EOS_ID]

    f0 = tok.encode(f"{q_actor} {v0} to the {r0}.").ids
    f1 = tok.encode(f"{q_actor} {v1} to the {r1}.").ids
    f2 = tok.encode(f"{other} {v2} to the {r_other}.").ids
    q_mid = tok.encode(f"Where is {other}?").ids
    a_mid = tok.encode(f" {r_other}").ids + [EOS_ID]
    q_fin = tok.encode(f"Where is {q_actor}?").ids

    core_overhead = (
        1
        + len(u_head) + len(f0) + len(a_pfx) + len(ack)
        + len(u_next) + len(f1) + len(a_pfx) + len(ack)
        + len(u_next) + len(f2) + len(a_pfx) + len(ack)
        + len(u_next) + len(q_mid) + len(a_pfx) + len(a_mid)
        + len(u_next) + len(a_pfx) + len(ack)  # PG-19 chitchat turn
        + len(u_next) + len(q_fin) + len(a_pfx)
    )
    pg_budget = max(8, int(ctx_len) - core_overhead)
    off = int(rng.integers(0, int(pg_mm.shape[0]) - pg_budget - 1))
    pg_ids = [int(x) for x in pg_mm[off : off + pg_budget] if int(x) >= 4][:pg_budget]
    if len(pg_ids) < 8:
        pg_ids = [int(x) for x in tok.encode("The afternoon sun shone quietly across the wide stone courtyard.").ids]

    raw: list[int] = [BOS_ID]
    kinds: list[int] = [0]
    ans_mask: list[bool] = [False]
    fact_ends: set[int] = set()

    def _add(ids: list[int], kind: int, is_ans: bool, mark_end: bool = False) -> None:
        raw.extend(ids)
        kinds.extend([kind] * len(ids))
        ans_mask.extend([is_ans] * len(ids))
        if mark_end and ids:
            fact_ends.add(len(raw) - 1)

    # Turn 0: initial fact
    _add(u_head, 0, False); _add(f0, 1, False, True); _add(a_pfx, 0, False); _add(ack, 0, True)
    # Turn 1: overwrite fact
    _add(u_next, 0, False); _add(f1, 1, False, True); _add(a_pfx, 0, False); _add(ack, 0, True)
    # Turn 2: other actor update
    _add(u_next, 0, False); _add(f2, 1, False, True); _add(a_pfx, 0, False); _add(ack, 0, True)
    # Turn 3: mid-dialogue recall
    _add(u_next, 0, False); _add(q_mid, 0, False); _add(a_pfx, 0, False); _add(a_mid, 0, True)
    # Turn 4: PG-19 long-range distractor chitchat
    _add(u_next, 0, False); _add(pg_ids, 2, False); _add(a_pfx, 0, False); _add(ack, 0, True)
    # Turn 5: Final query
    _add(u_next, 0, False); _add(q_fin, 0, False); _add(a_pfx, 0, False)

    prompt_ids = list(raw)
    ans_ids = tok.encode(f" {r1}").ids + [EOS_ID]
    full_ids = prompt_ids + ans_ids
    full_ans_mask = ans_mask + [True] * len(ans_ids)

    return {
        "full_ids": full_ids,
        "prompt_ids": prompt_ids,
        "ans_tok_mask": full_ans_mask,
        "target_room": r1,
        "target_room_idx": ROOMS.index(r1),
        "recency_room_idx": ROOMS.index(r_other),
        "fact_tok_mask": [k == 1 for k in kinds],
        "dist_tok_mask": [k == 2 for k in kinds],
        "fact_end_tok_mask": [i in fact_ends for i in range(len(prompt_ids))],
    }


def _build_s3_episode(
    tok: Tokenizer,
    pg_mm: np.memmap,
    ctx_len: int,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Build dense state-tracking S3 episode (4 sequential permutation hops + PG-19 context to ctx_len)."""
    cur_idx = int(rng.integers(0, len(S3_STATES)))
    u_head = tok.encode("User: ").ids
    u_next = tok.encode("\nUser: ").ids
    a_pfx = tok.encode("\nAssistant:").ids
    ack = tok.encode(" Okay.").ids + [EOS_ID]

    hop_strs: list[str] = [f"State starts at {S3_STATES[cur_idx]}."]
    n_hops = 4
    for _ in range(n_hops):
        delta = int(rng.choice([1, 2, -1]))
        op_name = {1: "advance", 2: "double-advance", -1: "rewind"}[delta]
        cur_idx = (cur_idx + delta) % len(S3_STATES)
        hop_strs.append(f"Apply {op_name}.")

    q_fin = tok.encode("What is the current state?").ids
    hop_toks = [tok.encode(s).ids for s in hop_strs]
    overhead = 1 + len(u_head) + sum(len(h) + len(a_pfx) + len(ack) + len(u_next) for h in hop_toks) + len(q_fin) + len(a_pfx)
    pg_budget = max(8, int(ctx_len) - overhead)
    off = int(rng.integers(0, int(pg_mm.shape[0]) - pg_budget - 1))
    pg_ids = [int(x) for x in pg_mm[off : off + pg_budget] if int(x) >= 4][:pg_budget]

    raw: list[int] = [BOS_ID]
    kinds: list[int] = [0]
    ans_mask: list[bool] = [False]
    fact_ends: set[int] = set()

    def _add(ids: list[int], kind: int, is_ans: bool, mark_end: bool = False) -> None:
        raw.extend(ids)
        kinds.extend([kind] * len(ids))
        ans_mask.extend([is_ans] * len(ids))
        if mark_end and ids:
            fact_ends.add(len(raw) - 1)

    for hi, h_ids in enumerate(hop_toks):
        _add(u_head if hi == 0 else u_next, 0, False)
        _add(h_ids, 1, False, True)
        _add(a_pfx, 0, False)
        _add(ack, 0, True)
    _add(u_next, 0, False); _add(pg_ids, 2, False); _add(a_pfx, 0, False); _add(ack, 0, True)
    _add(u_next, 0, False); _add(q_fin, 0, False); _add(a_pfx, 0, False)

    target_state = S3_STATES[cur_idx]
    ans_ids = tok.encode(" " + target_state).ids + [EOS_ID]
    return {
        "full_ids": raw + ans_ids,
        "prompt_ids": raw,
        "ans_tok_mask": ans_mask + [True] * len(ans_ids),
        "target_state": target_state,
        "target_state_idx": cur_idx,
        "fact_tok_mask": [k == 1 for k in kinds],
        "dist_tok_mask": [k == 2 for k in kinds],
        "fact_end_tok_mask": [i in fact_ends for i in range(len(raw))],
    }


def _eval_s2_s3_suite(
    base_model: torch.nn.Module,
    tier_name: str,
    pg_val_mm: np.memmap,
    pg_test_mm: np.memmap,
    seed: int,
    dev: torch.device,
    ctx_lens: tuple[int, ...],
    adapt_steps: int,
    eval_n: int,
) -> dict[str, Any]:
    """Deterministic short train-split adaptation on cloned model + 0k..32k S2/S3 evaluation."""
    tok = Tokenizer.from_file(str(DEFAULT_DATASET_DIR / "tokenizer_1_19.json"))
    room_ids = [int(tok.encode(" " + r).ids[0]) for r in ROOMS]
    state_ids = [int(tok.encode(" " + s).ids[0]) for s in S3_STATES]

    # Clone weights cleanly so base checkpoint stays untouched
    adapt_mod = copy.deepcopy(base_model).to(dev)
    if hasattr(adapt_mod, "use_grad_ckpt"):
        adapt_mod.use_grad_ckpt = tier_name in ("XL_10M", "XXL_30M")
    lr_base = float(V138_TIERS[tier_name]["lr_base"])
    opt = build_v138_optimizer(adapt_mod, lr_base=lr_base, weight_decay=0.01)
    is_imm = hasattr(adapt_mod, "layers") and len(getattr(adapt_mod, "layers", [])) > 0

    rng_tr = np.random.default_rng(int(seed) * 911 + 17)
    tr_s2 = [_build_s2_episode(tok, pg_val_mm, 256, rng_tr) for _ in range(max(16, adapt_steps * 2))]
    tr_s3 = [_build_s3_episode(tok, pg_val_mm, 256, rng_tr) for _ in range(max(16, adapt_steps * 2))]
    tr_all = tr_s2 + tr_s3

    adapt_mod.train()
    bs_ad = 2 if tier_name in ("XL_10M", "XXL_30M") else 4
    for st_idx in range(int(adapt_steps)):
        batch = [tr_all[int(rng_tr.integers(0, len(tr_all)))] for _ in range(bs_ad)]
        mlen = max(len(e["full_ids"]) for e in batch)
        arr = np.full((bs_ad, mlen), PAD_ID, dtype=np.int64)
        am = np.zeros((bs_ad, mlen), dtype=bool)
        for bi, ep in enumerate(batch):
            n = len(ep["full_ids"])
            arr[bi, :n] = ep["full_ids"]
            am[bi, :n] = ep["ans_tok_mask"]
        inp = torch.from_numpy(arr).to(dev)
        ans_m = torch.from_numpy(am).to(dev)
        opt.zero_grad(set_to_none=True)
        lg, _ = adapt_mod.forward_lm(inp)
        pred = lg[:, :-1, :].reshape(-1, lg.shape[-1])
        tgt = inp[:, 1:].reshape(-1)
        m = ans_m[:, 1:].reshape(-1) & (tgt != PAD_ID)
        loss = F.cross_entropy(pred[m], tgt[m])
        if is_imm:
            loss = loss + compute_aux_mse_v136(adapt_mod, 0.15, 0.0) + compute_beta_sparsity_loss_v136(adapt_mod)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(adapt_mod.parameters(), 1.0)
        opt.step()

    adapt_mod.eval()
    if hasattr(adapt_mod, "use_grad_ckpt"):
        adapt_mod.use_grad_ckpt = False

    results: dict[str, dict[str, Any]] = {"S2": {}, "S3": {}}
    rng_ev = np.random.default_rng(int(seed) * 977 + 53)
    for task_name, builder, cls_ids, key_idx, key_str in [
        ("S2", _build_s2_episode, room_ids, "target_room_idx", "target_room"),
        ("S3", _build_s3_episode, state_ids, "target_state_idx", "target_state"),
    ]:
        for c_len in ctx_lens:
            exs = [builder(tok, pg_test_mm, int(c_len), rng_ev) for _ in range(int(eval_n))]
            exact_hits = 0
            eos_hits = 0
            cls_logits: list[np.ndarray] = []
            cls_tgts: list[int] = []
            cls_preds: list[int] = []
            rec_preds: list[int] = []
            if dev.type == "cuda":
                torch.cuda.reset_peak_memory_stats(dev)
            t0 = time.perf_counter()
            tok_total = 0

            with torch.no_grad():
                for ex in exs:
                    p_t = torch.tensor(ex["prompt_ids"], dtype=torch.long, device=dev).unsqueeze(0)
                    tok_total += int(p_t.shape[1])
                    lg, _ = adapt_mod.forward_lm(p_t)
                    first_lg = lg[0, -1, cls_ids].cpu().numpy()
                    cls_logits.append(first_lg)
                    cls_tgts.append(int(ex[key_idx]))
                    cls_preds.append(int(np.argmax(first_lg)))
                    rec_preds.append(int(ex.get("recency_room_idx", 0)))

                    out_ids = adapt_mod.generate(p_t, max_new_tokens=8, eos_token_id=EOS_ID, temperature=0.0)
                    gen_tail = out_ids[0, len(ex["prompt_ids"]) :].tolist()
                    if EOS_ID in gen_tail:
                        eos_hits += 1
                        ans_toks = gen_tail[: gen_tail.index(EOS_ID)]
                    else:
                        ans_toks = gen_tail
                    if tok.decode(ans_toks).strip() == ex[key_str]:
                        exact_hits += 1

            wall = max(time.perf_counter() - t0, 1e-6)
            cal = summarize_calibrated_metrics(np.stack(cls_logits, axis=0), np.asarray(cls_tgts, dtype=np.int64))
            imm_diag: dict[str, Any] = {}
            if is_imm and int(c_len) <= 4096:
                ex0 = exs[0]
                p0 = torch.tensor(ex0["prompt_ids"], dtype=torch.long, device=dev).unsqueeze(0)
                fb0 = torch.tensor(ex0["fact_tok_mask"], dtype=torch.bool, device=dev).unsqueeze(0)
                db0 = torch.tensor(ex0["dist_tok_mask"], dtype=torch.bool, device=dev).unsqueeze(0)
                fe0 = torch.tensor(ex0["fact_end_tok_mask"], dtype=torch.bool, device=dev).unsqueeze(0)
                imm_diag = extract_imm_layer_diagnostics_lm(
                    adapt_mod, [p0], [fb0], [db0], [cls_preds[0]], [cls_tgts[0]], [rec_preds[0]], 0,
                    block_size=1, fact_ret_masks=[fe0],
                )
            o1_len_b = min(4096, int(c_len)) if int(c_len) >= 16 else 256
            o1_info = measure_o1_state_bytes(adapt_mod, dev, len_a=16, len_b=o1_len_b)
            results[task_name][str(c_len)] = {
                "context_len": int(c_len),
                "n_eval": int(eval_n),
                "free_gen_exact_match": float(exact_hits / float(eval_n)),
                "eos_clean_stop_rate": float(eos_hits / float(eval_n)),
                "acc": float(cal["acc"]),
                "cal_nll": float(cal["cal_nll"]),
                "ece_15": float(cal["ece_15"]),
                "tok_s": float(tok_total / wall),
                "peak_vram_mib": _gpu_vram_mib(dev),
                "o1_state_bytes": int(o1_info["o1_state_bytes"]),
                "o1_byte_diff": int(o1_info["o1_byte_diff"]),
                "gate_stats": imm_diag.get("gate_stats", {}),
                "slot_health": imm_diag.get("slot_health", {}),
                "error_taxonomy": imm_diag.get("error_taxonomy", {}),
            }

    del adapt_mod
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return results


def run_worker_job(
    *,
    arm_name: str,
    candidate: str,
    tier_name: str,
    seed: int,
    repeat: bool,
    total_steps: int,
    t_iso_step: int,
    ckpt_every: int,
    stop_after_step: int | None,
    resume: bool,
    out_dir: Path,
    dev_str: str,
    ctx_lens: tuple[int, ...],
    eval_n_pg19: int,
    s2_adapt_steps: int,
    s2_eval_n: int,
    corpus_dir: Path,
) -> dict[str, Any]:
    """Run one (arm, tier, seed) training job with atomic rolling checkpoints and exact resume."""
    configure_determinism(int(seed) + 700)
    enforce_strict_fp32()
    dev = set_device(dev_str)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    job_id = f"{tier_name}__{arm_name}__s{seed}" + ("_repeat" if repeat else "")
    job_dir = out_dir / "jobs" / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    log_path = job_dir / "worker.log"
    status_path = job_dir / "supervisor_status.json"
    ckpt_latest = job_dir / "ckpt_latest.pt"
    ckpt_prev = job_dir / "ckpt_prev.pt"
    result_path = job_dir / "result.json"

    tcfg = V138_TIERS[tier_name]
    ecfg = TIER_EXEC_CFG[tier_name]
    seq_len = int(ecfg["seq_len"])
    micro_batch = int(ecfg["micro_batch"])
    grad_accum = int(ecfg["grad_accum"])
    use_grad_ckpt = bool(ecfg["use_grad_ckpt"])

    model = build_v138_model(candidate, tier_name=tier_name, device=dev)
    if hasattr(model, "use_grad_ckpt"):
        model.use_grad_ckpt = use_grad_ckpt
    param_info = active_non_emb_params(model)
    o1_info = measure_o1_state_bytes(model, dev, len_a=16, len_b=4096)
    opt = build_v138_optimizer(model, lr_base=float(tcfg["lr_base"]), weight_decay=0.01)
    sched = _build_warmup_cosine_scheduler(opt, total_steps=int(total_steps), warmup_frac=0.05, min_lr_ratio=0.1)
    is_imm = hasattr(model, "layers") and len(getattr(model, "layers", [])) > 0

    mms = _load_pg19_memmaps(corpus_dir)
    np_rng = np.random.default_rng(int(seed) * 1000003 + 19)

    start_step = 0
    tokens_done = 0
    step_losses: list[float] = []
    t_iso_report: dict[str, Any] | None = None

    if resume and (ckpt_latest.exists() or ckpt_prev.exists()):
        ck = None
        for cand_ckpt in (ckpt_latest, ckpt_prev):
            if cand_ckpt.exists():
                try:
                    ck = torch.load(cand_ckpt, map_location="cpu", weights_only=False)
                    break
                except Exception:
                    ck = None
        if ck is None:
            raise RuntimeError(f"Failed to load checkpoint from {ckpt_latest} or {ckpt_prev}")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])
        start_step = int(ck["step"])
        tokens_done = int(ck["tokens_done"])
        step_losses = list(ck["step_losses"])
        t_iso_report = ck.get("t_iso_report", None)
        random.setstate(ck["py_rng"])
        np_rng.bit_generator.state = ck["np_rng"]
        torch.set_rng_state(ck["torch_cpu_rng"])
        if dev.type == "cuda" and ck.get("torch_cuda_rng") is not None:
            torch.cuda.set_rng_state(ck["torch_cuda_rng"], dev)

    t_wall0 = time.perf_counter()
    with log_path.open("a", encoding="utf-8") as log_fh:
        _log_line(
            log_fh,
            f"START job={job_id} dev={dev} start_step={start_step}/{total_steps} "
            f"non_emb={param_info['non_emb']} grad_ckpt={use_grad_ckpt}",
        )
        for step in range(start_step + 1, int(total_steps) + 1):
            t_st = time.perf_counter()
            model.train()
            opt.zero_grad(set_to_none=True)
            accum_loss = 0.0
            for _ in range(grad_accum):
                xb = _sample_pg19_batch(mms["train"], micro_batch, seq_len, np_rng, dev)
                lg, _ = model.forward_lm(xb)
                pred = lg[:, :-1, :].reshape(-1, lg.shape[-1])
                tgt = xb[:, 1:].reshape(-1)
                ce = F.cross_entropy(pred, tgt)
                loss = ce
                if is_imm:
                    loss = loss + compute_aux_mse_v136(model, 0.15, 0.0) + compute_beta_sparsity_loss_v136(model)
                if not bool(torch.isfinite(loss).all().item()):
                    raise RuntimeError(f"Non-finite loss before backward at step={step} job={job_id}: {loss}")
                (loss / float(grad_accum)).backward()
                accum_loss += float(ce.item()) / float(grad_accum)
                tokens_done += int(micro_batch * seq_len)

            if not math.isfinite(accum_loss):
                raise RuntimeError(f"Non-finite accum_loss before opt.step at step={step} job={job_id}: {accum_loss}")
            for pname, p in model.named_parameters():
                if p.grad is not None and (not bool(torch.isfinite(p.grad).all().item())):
                    raise RuntimeError(f"Non-finite grad in {pname} before opt.step at step={step} job={job_id}")
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step_losses.append(float(accum_loss))

            dt = max(time.perf_counter() - t_st, 1e-6)
            tok_s = float((micro_batch * grad_accum * seq_len) / dt)
            elapsed_h = float((time.perf_counter() - t_wall0) / 3600.0)
            eta_h = float(((total_steps - step) * dt) / 3600.0)
            vram_mib = _gpu_vram_mib(dev)

            if step == int(t_iso_step) and t_iso_report is None:
                val_m = _eval_pg19_split(model, mms["val"], seq_len, eval_n_pg19, micro_batch, seed + 1001, dev)
                tst_m = _eval_pg19_split(model, mms["test"], seq_len, eval_n_pg19, micro_batch, seed + 2001, dev)
                s2s3_m = _eval_s2_s3_suite(model, tier_name, mms["val"], mms["test"], seed, dev, ctx_lens, s2_adapt_steps, s2_eval_n)
                t_iso_grad_rms: dict[str, float] = {}
                if is_imm:
                    probe_x_iso = _sample_pg19_batch(mms["val"], micro_batch, min(128, seq_len), np.random.default_rng(seed + 5002), dev)
                    t_iso_grad_rms = probe_grad_rms_lm(model, probe_x_iso)
                t_iso_report = {
                    "step": int(step),
                    "tokens_done": int(tokens_done),
                    "pg19_val": val_m,
                    "pg19_test": tst_m,
                    "s2_s3": s2s3_m,
                    "grad_rms": t_iso_grad_rms,
                }

            if step % max(1, int(ckpt_every)) == 0 or step == int(total_steps) or (stop_after_step is not None and step == int(stop_after_step)):
                for pname, p in model.named_parameters():
                    if not bool(torch.isfinite(p).all().item()):
                        raise RuntimeError(f"Non-finite parameter {pname} before ckpt write at step={step} job={job_id}")
                    if p.grad is not None and (not bool(torch.isfinite(p.grad).all().item())):
                        raise RuntimeError(f"Non-finite grad {pname} before ckpt write at step={step} job={job_id}")
                ck_obj = {
                    "model": model.state_dict(),
                    "optimizer": opt.state_dict(),
                    "scheduler": sched.state_dict(),
                    "step": int(step),
                    "tokens_done": int(tokens_done),
                    "step_losses": step_losses,
                    "t_iso_report": t_iso_report,
                    "py_rng": random.getstate(),
                    "np_rng": np_rng.bit_generator.state,
                    "torch_cpu_rng": torch.get_rng_state(),
                    "torch_cuda_rng": torch.cuda.get_rng_state(dev) if dev.type == "cuda" else None,
                }
                ckpt_new = ckpt_latest.with_name(f"{ckpt_latest.name}.new")
                _atomic_torch_save(ckpt_new, ck_obj)
                if ckpt_latest.exists():
                    os.replace(ckpt_latest, ckpt_prev)
                os.replace(ckpt_new, ckpt_latest)
                _log_line(
                    log_fh,
                    f"STEP {step}/{total_steps} job={job_id} tokens={tokens_done:,} "
                    f"loss={accum_loss:.5f} tok_s={tok_s:.1f} vram={vram_mib:.1f}MiB",
                )
                _update_supervisor_status(
                    status_path,
                    phase="train",
                    job_id=job_id,
                    step=step,
                    total_steps=total_steps,
                    tokens_done=tokens_done,
                    loss=accum_loss,
                    tok_s=tok_s,
                    elapsed_h=elapsed_h,
                    eta_h=eta_h,
                    gpu_vram_mib=vram_mib,
                )

            if stop_after_step is not None and step >= int(stop_after_step):
                _log_line(log_fh, f"STOP_AFTER_STEP={stop_after_step} reached cleanly for job={job_id}")
                return {"job_id": job_id, "stopped_early": True, "step": int(step), "step_losses": step_losses}

        # Final evaluation
        val_fin = _eval_pg19_split(model, mms["val"], seq_len, eval_n_pg19, micro_batch, seed + 3001, dev)
        tst_fin = _eval_pg19_split(model, mms["test"], seq_len, eval_n_pg19, micro_batch, seed + 4001, dev)
        s2s3_fin = _eval_s2_s3_suite(model, tier_name, mms["val"], mms["test"], seed + 99, dev, ctx_lens, s2_adapt_steps, s2_eval_n)

        grad_rms: dict[str, float] = {}
        if is_imm:
            probe_x = _sample_pg19_batch(mms["val"], micro_batch, min(128, seq_len), np.random.default_rng(seed + 5001), dev)
            grad_rms = probe_grad_rms_lm(model, probe_x)

        res = {
            "schema": "imm_v1_38_campaign_job_result_v1",
            "signed_by_model": SIGNED_BY_MODEL,
            "timestamp_utc": utc_now_iso(),
            "job_id": job_id,
            "arm": arm_name,
            "candidate": candidate,
            "tier": tier_name,
            "seed": int(seed),
            "is_repeat": bool(repeat),
            "assigned_device": str(dev_str),
            "non_emb_params": int(param_info["non_emb"]),
            "total_steps": int(total_steps),
            "tokens_done": int(tokens_done),
            "o1_state_bytes": int(o1_info["o1_state_bytes"]),
            "o1_byte_diff": int(o1_info["o1_byte_diff"]),
            "peak_vram_mib": _gpu_vram_mib(dev),
            "train_wall_s": float(time.perf_counter() - t_wall0),
            "step_losses": step_losses,
            "t_iso": t_iso_report,
            "final": {
                "step": int(total_steps),
                "tokens_done": int(tokens_done),
                "pg19_val": val_fin,
                "pg19_test": tst_fin,
                "s2_s3": s2s3_fin,
                "grad_rms": grad_rms,
            },
            "device": device_report(),
        }
        _atomic_write_json(result_path, res)
        _update_supervisor_status(
            status_path,
            phase="done",
            job_id=job_id,
            step=total_steps,
            total_steps=total_steps,
            tokens_done=tokens_done,
            loss=step_losses[-1] if step_losses else 0.0,
            tok_s=float(tokens_done / max(time.perf_counter() - t_wall0, 1e-6)),
            elapsed_h=float((time.perf_counter() - t_wall0) / 3600.0),
            eta_h=0.0,
            gpu_vram_mib=_gpu_vram_mib(dev),
        )
        _log_line(log_fh, f"DONE job={job_id} val_ppl={val_fin['ppl']:.3f} test_ppl={tst_fin['ppl']:.3f}")
        return res


def run_calibration(
    steps: int = 20,
    corpus_dir: Path = PG19_CORPUS_DIR,
    out_json: Path = CALIBRATION_JSON_PATH,
) -> dict[str, Any]:
    """Benchmark 20 steps/arm/tier on cuda:0 (RTX 5070) & cuda:1 (RTX 3060) and calibrate 48-84h budget."""
    configure_determinism(71)
    enforce_strict_fp32()
    mms = _load_pg19_memmaps(corpus_dir)
    gpu_indices = [0, 1] if torch.cuda.device_count() >= 2 else [0]
    gpu_names = {gi: torch.cuda.get_device_name(gi) for gi in gpu_indices}

    bench_rows: list[dict[str, Any]] = []
    for gi in gpu_indices:
        dev = set_device(f"cuda:{gi}")
        for tier in CAMPAIGN_TIERS:
            ecfg = TIER_EXEC_CFG[tier]
            seq_len = int(ecfg["seq_len"])
            mb = int(ecfg["micro_batch"])
            ga = int(ecfg["grad_accum"])
            use_ckpt = bool(ecfg["use_grad_ckpt"])
            toks_per_step = mb * ga * seq_len
            for arm_name, cand in CAMPAIGN_ARMS:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(dev)
                model = build_v138_model(cand, tier_name=tier, device=dev)
                if hasattr(model, "use_grad_ckpt"):
                    model.use_grad_ckpt = use_ckpt
                p_non_emb = active_non_emb_params(model)["non_emb"]
                o1_b = measure_o1_state_bytes(model, dev, len_a=16, len_b=4096)
                assert o1_b["o1_byte_diff"] == 0, (tier, arm_name, o1_b)

                opt = build_v138_optimizer(model, lr_base=float(V138_TIERS[tier]["lr_base"]), weight_decay=0.01)
                is_imm = hasattr(model, "layers") and len(getattr(model, "layers", [])) > 0
                rng = np.random.default_rng(101 + gi)

                # 2 warmup steps + `steps` timed steps
                model.train()
                for wi in range(2 + int(steps)):
                    if wi == 2:
                        torch.cuda.synchronize(dev)
                        t0 = time.perf_counter()
                    opt.zero_grad(set_to_none=True)
                    for _ in range(ga):
                        xb = _sample_pg19_batch(mms["train"], mb, seq_len, rng, dev)
                        lg, _ = model.forward_lm(xb)
                        loss = F.cross_entropy(lg[:, :-1, :].reshape(-1, lg.shape[-1]), xb[:, 1:].reshape(-1))
                        if is_imm:
                            loss = loss + compute_aux_mse_v136(model, 0.15, 0.0) + compute_beta_sparsity_loss_v136(model)
                        (loss / float(ga)).backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                torch.cuda.synchronize(dev)
                wall = max(time.perf_counter() - t0, 1e-6)
                tok_s = float((int(steps) * toks_per_step) / wall)
                peak_mib = _gpu_vram_mib(dev)
                assert peak_mib < 10752.0, f"VRAM {peak_mib:.1f} MiB >= 10.5 GiB on cuda:{gi} {tier} {arm_name}"
                row = {
                    "gpu_index": int(gi),
                    "gpu_name": gpu_names[gi],
                    "tier": tier,
                    "arm": arm_name,
                    "candidate": cand,
                    "non_emb_params": int(p_non_emb),
                    "micro_batch": mb,
                    "grad_accum": ga,
                    "seq_len": seq_len,
                    "use_grad_ckpt": use_ckpt,
                    "tok_s": tok_s,
                    "sec_per_1m_tok": float(1_000_000.0 / tok_s),
                    "peak_vram_mib": peak_mib,
                    "o1_state_bytes": int(o1_b["o1_state_bytes"]),
                    "o1_byte_diff": int(o1_b["o1_byte_diff"]),
                }
                bench_rows.append(row)
                print(
                    f"[cal gpu={gi}] {tier:7s} {arm_name:21s}: tok_s={tok_s:7.1f} "
                    f"vram={peak_mib:6.1f}MiB o1={o1_b['o1_state_bytes']:,}B",
                    flush=True,
                )
                del model, opt
                torch.cuda.empty_cache()

    # Compute mean tok/s across active GPUs per (tier, arm) and solve Chinchilla-proportional token budgets
    # Target 48.0 <= est_hours <= 84.0 (~64.0 hours dual-GPU wall time).
    # Tokens(tier) = max(2_000_000, round_to_8192(c_chinchilla * target_params))
    # Runs per (tier, arm): seeds [101, 102, 103] + 101_repeat (4 runs on S..XL, 3+1 on XXL).
    toks_per_step = 8192

    def _estimate_hours(c_mult: float) -> tuple[float, dict[str, Any]]:
        tier_budgets: dict[str, Any] = {}
        gpu_hours_total = 0.0
        n_runs = 4  # [101, 102, 103, 101_repeat]
        for tier in CAMPAIGN_TIERS:
            tgt_p = int(V138_TIERS[tier]["target"])
            raw_tok = max(2_000_000, int(round(c_mult * float(tgt_p))))
            steps_t = max(250, int(round(raw_tok / float(toks_per_step))))
            tok_budget = steps_t * toks_per_step
            t_iso_step = max(125, steps_t // 2)
            arm_h: dict[str, float] = {}
            for arm_name, _ in CAMPAIGN_ARMS:
                # Dual-GPU harmonic mean throughput (2 GPUs execute jobs concurrently)
                rates = [r["tok_s"] for r in bench_rows if r["tier"] == tier and r["arm"] == arm_name]
                h_per_run = [float(tok_budget / (r_s * 3600.0)) for r_s in rates]
                mean_h_per_run = float(sum(h_per_run) / len(h_per_run))
                # Eval overhead (~0.08h per run for PG-19 val/test + S2/S3 0k..32k)
                eval_h = 0.06 if tier in ("S_250k", "M_1M") else 0.12
                arm_h[arm_name] = float(n_runs * (mean_h_per_run + eval_h))
                gpu_hours_total += arm_h[arm_name]
            tier_budgets[tier] = {
                "target_params": tgt_p,
                "token_budget_per_run": int(tok_budget),
                "total_steps": int(steps_t),
                "t_iso_step": int(t_iso_step),
                "t_iso_tokens": int(t_iso_step * toks_per_step),
                "chinchilla_ratio_actual": float(tok_budget / float(tgt_p)),
                "n_runs_per_arm": n_runs,
                "arm_gpu_hours": arm_h,
            }
        # 2 GPUs running concurrently with ~94% load-balance efficiency
        n_gpus = float(len(gpu_indices))
        wall_h = gpu_hours_total / (n_gpus * 0.94)
        return float(wall_h), tier_budgets

    # Binary search / scan c_mult in [1.0, 40.0] to hit ~64.0h inside [48.0, 84.0]
    chosen_c = 10.0
    best_diff = 1e9
    for cand_c in np.linspace(1.0, 30.0, 291):
        eh, _ = _estimate_hours(float(cand_c))
        if 48.0 <= eh <= 84.0 and abs(eh - 64.0) < best_diff:
            best_diff = abs(eh - 64.0)
            chosen_c = float(cand_c)

    est_hours, tier_schedule = _estimate_hours(chosen_c)
    assert 48.0 <= est_hours <= 84.0, f"est_hours={est_hours:.2f} outside [48.0, 84.0]"

    xxl_max_vram = max(r["peak_vram_mib"] for r in bench_rows if r["tier"] == "XXL_30M")
    cal_payload = {
        "schema": "imm_v1_38_multiday_calibration_v1",
        "signed_by_model": SIGNED_BY_MODEL,
        "timestamp_utc": utc_now_iso(),
        "gpu_devices": gpu_names,
        "steps_per_benchmark": int(steps),
        "chinchilla_multiplier": float(chosen_c),
        "est_hours": float(est_hours),
        "xxl_30m_peak_vram_mib": float(xxl_max_vram),
        "seeds": list(CAMPAIGN_SEEDS),
        "include_repeat_101": True,
        "tier_schedule": tier_schedule,
        "benchmarks": bench_rows,
    }
    _atomic_write_json(out_json, cal_payload)
    return cal_payload


def _emit_tidy_csvs(out_dir: Path, job_results: list[dict[str, Any]]) -> dict[str, str]:
    csv_dir = out_dir / "csv"
    csv_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}

    # 1. pg19_scaling_curve.csv
    p1 = csv_dir / "pg19_scaling_curve.csv"
    with p1.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow([
            "tier", "target_params", "active_non_emb_params", "arm", "seed", "is_repeat",
            "checkpoint_tag", "step", "tokens_done", "is_t_iso",
            "pg19_val_nll", "pg19_val_ppl", "pg19_test_nll", "pg19_test_ppl",
            "rep_4gram_rate", "o1_state_bytes", "peak_vram_mib",
        ])
        for res in job_results:
            tier = str(res["tier"])
            tgt_p = int(V138_TIERS[tier]["target"])
            for tag, is_iso in [("t_iso", 1), ("final", 0)]:
                blk = res.get(tag)
                if not blk:
                    continue
                w.writerow([
                    tier, tgt_p, int(res["non_emb_params"]), res["arm"], int(res["seed"]), int(bool(res["is_repeat"])),
                    tag, int(blk["step"]), int(blk["tokens_done"]), is_iso,
                    f"{blk['pg19_val']['nll']:.6f}", f"{blk['pg19_val']['ppl']:.4f}",
                    f"{blk['pg19_test']['nll']:.6f}", f"{blk['pg19_test']['ppl']:.4f}",
                    f"{blk['pg19_test']['rep_4gram_rate']:.6f}",
                    int(res["o1_state_bytes"]), f"{res['peak_vram_mib']:.2f}",
                ])
    paths["pg19_scaling_curve"] = p1.name

    # 2. s2_s3_context_curve.csv
    p2 = csv_dir / "s2_s3_context_curve.csv"
    with p2.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow([
            "tier", "arm", "seed", "is_repeat", "checkpoint_tag", "task_type", "context_len",
            "free_gen_exact_match", "eos_clean_stop_rate", "acc", "cal_nll", "ece_15",
            "a_fact_L1", "a_dist_L1", "a_diff_L1", "corpus_dead_slots_frac",
            "err_unwritten_or_evicted_frac", "o1_state_bytes", "tok_s", "peak_vram_mib",
        ])
        for res in job_results:
            for tag in ("t_iso", "final"):
                blk = res.get(tag)
                if not blk:
                    continue
                s2s3 = blk.get("s2_s3", {})
                for task_t in ("S2", "S3"):
                    for c_str, cm in s2s3.get(task_t, {}).items():
                        gs = cm.get("gate_stats", {})
                        sh = cm.get("slot_health", {})
                        et = cm.get("error_taxonomy", {})
                        w.writerow([
                            res["tier"], res["arm"], int(res["seed"]), int(bool(res["is_repeat"])),
                            tag, task_t, int(c_str),
                            f"{cm['free_gen_exact_match']:.6f}", f"{cm['eos_clean_stop_rate']:.6f}",
                            f"{cm['acc']:.6f}", f"{cm['cal_nll']:.6f}", f"{cm['ece_15']:.6f}",
                            f"{gs.get('a_fact_L1', 0.0):.6f}", f"{gs.get('a_dist_L1', 0.0):.6f}",
                            f"{gs.get('a_diff_L1', 0.0):.6f}", f"{sh.get('corpus_dead_slots_frac', 0.0):.6f}",
                            f"{et.get('err_unwritten_or_evicted_frac', 0.0):.6f}",
                            int(cm["o1_state_bytes"]), f"{cm['tok_s']:.2f}", f"{cm['peak_vram_mib']:.2f}",
                        ])
    paths["s2_s3_context_curve"] = p2.name

    # 3. imm_telemetry_summary.csv
    grad_rms_keys = (
        "grad_rms_lie_monoid",
        "grad_rms_kv_wk",
        "grad_rms_kv_wv",
        "grad_rms_iekf_theta_q",
        "grad_rms_gate_a",
        "grad_rms_kv2lie",
        "grad_rms_marshal_vip",
    )
    p3 = csv_dir / "imm_telemetry_summary.csv"
    with p3.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow([
            "tier", "arm", "seed", "is_repeat", "checkpoint_tag", "context_len",
            "a_fact_L1", "a_dist_L1", "a_diff_L1", "occ_total_L1", "backpressure_p_L1",
            "corpus_dead_slots_frac", "active_write_dead_slots_frac", "err_unwritten_or_evicted_frac",
            *grad_rms_keys, "o1_state_bytes",
        ])
        for res in job_results:
            if res["arm"] != "IMM-PureLM":
                continue
            for tag in ("t_iso", "final"):
                blk = res.get(tag)
                if not blk:
                    continue
                gr = blk["grad_rms"]
                for k in grad_rms_keys:
                    if k not in gr:
                        raise KeyError(f"Missing required telemetry key {k!r} in {res['tier']} {tag} grad_rms={sorted(gr.keys())}")
                assert float(gr["grad_rms_lie_monoid"]) > 0.0 and float(gr["grad_rms_kv_wk"]) > 0.0, (
                    f"Non-positive core grad_rms on IMM row ({res['tier']}, {tag}): {gr}"
                )
                for c_str, cm in blk.get("s2_s3", {}).get("S2", {}).items():
                    gs = cm.get("gate_stats", {})
                    if not gs:
                        continue
                    sh = cm.get("slot_health", {})
                    et = cm.get("error_taxonomy", {})
                    w.writerow([
                        res["tier"], res["arm"], int(res["seed"]), int(bool(res["is_repeat"])),
                        tag, int(c_str),
                        f"{gs.get('a_fact_L1', 0.0):.6f}", f"{gs.get('a_dist_L1', 0.0):.6f}",
                        f"{gs.get('a_diff_L1', 0.0):.6f}", f"{gs.get('occ_total_L1', 0.0):.6f}",
                        f"{gs.get('backpressure_p_L1', 0.0):.6f}",
                        f"{sh.get('corpus_dead_slots_frac', 0.0):.6f}",
                        f"{sh.get('active_write_dead_slots_frac', 0.0):.6f}",
                        f"{et.get('err_unwritten_or_evicted_frac', 0.0):.6f}",
                        *[f"{float(gr[k]):.8e}" for k in grad_rms_keys],
                        int(res["o1_state_bytes"]),
                    ])
    paths["imm_telemetry_summary"] = p3.name

    # 4. paired_comparisons.csv (strict ddof=1)
    p4 = csv_dir / "paired_comparisons.csv"
    with p4.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow([
            "tier", "checkpoint_tag", "metric",
            "imm_mean", "imm_sd", "gdn_mean", "gdn_sd", "tf_mean", "tf_sd",
            "imm_minus_gdn", "imm_minus_tf",
        ])
        tiers_present = sorted({str(r["tier"]) for r in job_results})
        for tier in tiers_present:
            for tag in ("t_iso", "final"):
                by_arm: dict[str, list[dict[str, Any]]] = {a: [] for a, _ in CAMPAIGN_ARMS}
                for r in job_results:
                    if r["tier"] == tier and (not r["is_repeat"]) and r.get(tag):
                        by_arm[r["arm"]].append(r[tag])
                if not all(by_arm.values()):
                    continue
                for m_name, ext_fn in [
                    ("pg19_val_ppl", lambda b: float(b["pg19_val"]["ppl"])),
                    ("pg19_test_ppl", lambda b: float(b["pg19_test"]["ppl"])),
                ]:
                    st = {a: mean_std_ddof1([ext_fn(x) for x in by_arm[a]]) for a in by_arm}
                    im_m, gd_m, tf_m = st["IMM-PureLM"]["mean"], st["GatedDeltaNet-Fair-LM"]["mean"], st["CausalTF-RoPE-Fair-LM"]["mean"]
                    w.writerow([
                        tier, tag, m_name,
                        f"{im_m:.6f}", f"{st['IMM-PureLM']['std_ddof1']:.6f}",
                        f"{gd_m:.6f}", f"{st['GatedDeltaNet-Fair-LM']['std_ddof1']:.6f}",
                        f"{tf_m:.6f}", f"{st['CausalTF-RoPE-Fair-LM']['std_ddof1']:.6f}",
                        f"{im_m - gd_m:.6f}", f"{im_m - tf_m:.6f}",
                    ])
    paths["paired_comparisons"] = p4.name
    return paths


def _check_disk_usage_bytes(root: Path) -> int:
    return sum(int(p.stat().st_size) for p in root.rglob("*") if p.is_file())


def run_smoke_campaign(out_dir: Path, corpus_dir: Path = PG19_CORPUS_DIR) -> dict[str, Any]:
    """<= 90s end-to-end smoke: child PR_SET_PDEATHSIG, SIGKILL resume diff==0, repeat_diff==0, S2/S3, CSVs, verifier."""
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    sup_status = out_dir / "supervisor_status.json"
    sup_log = out_dir / "supervisor.log"
    ctx_lens = (256, 1024, 4096)

    py_exe = sys.executable
    mod_name = "imm_v1_38_precursor.run_multiday_pure_lm_campaign"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parent.parent)

    def _launch_worker(
        arm_name: str, cand: str, seed: int, repeat: bool, steps: int, t_iso: int, ckpt_every: int,
        dev_str: str, stop_after: int | None = None, resume: bool = False,
    ) -> subprocess.Popen[bytes]:
        cmd = [
            py_exe, "-m", mod_name, "--worker",
            "--arm", arm_name, "--candidate", cand, "--tier", "S_250k",
            "--seed", str(seed), "--total-steps", str(steps), "--t-iso-step", str(t_iso),
            "--ckpt-every", str(ckpt_every), "--device", dev_str,
            "--out-dir", str(out_dir), "--corpus-dir", str(corpus_dir),
            "--ctx-lens", "256,1024,4096", "--eval-n-pg19", "4",
            "--s2-adapt-steps", "4", "--s2-eval-n", "2",
        ]
        if repeat:
            cmd.append("--repeat")
        if resume:
            cmd.append("--resume")
        if stop_after is not None:
            cmd.extend(["--stop-after-step", str(stop_after)])
        return subprocess.Popen(cmd, env=env, preexec_fn=_set_pdeathsig_sigkill)

    with sup_log.open("w", encoding="utf-8") as lfh:
        _log_line(lfh, f"SMOKE START out_dir={out_dir}")
        _update_supervisor_status(
            sup_status, phase="smoke_train", job_id="smoke_init", step=0, total_steps=6,
            tokens_done=0, loss=0.0, tok_s=0.0, elapsed_h=0.0, eta_h=0.01, gpu_vram_mib=0.0,
        )

        # 1. Exact SIGKILL resume check: run continuous 8-step baseline on seed 101 (no repeat),
        #    then run seed 101 repeat -> SIGKILL after step 2 ckpt -> resume to step 8 -> diff==0.0!
        p_cont = _launch_worker("IMM-PureLM", "arch5_dft64_2rot1stat_bbarneg_par_l1_tied_p1", 101, False, 8, 4, 2, "cuda:0")
        assert p_cont.wait() == 0
        res_cont = json.loads((out_dir / "jobs" / "S_250k__IMM-PureLM__s101" / "result.json").read_text())

        p_kill = _launch_worker("IMM-PureLM", "arch5_dft64_2rot1stat_bbarneg_par_l1_tied_p1", 101, True, 8, 4, 2, "cuda:0")
        rep_ckpt = out_dir / "jobs" / "S_250k__IMM-PureLM__s101_repeat" / "ckpt_latest.pt"
        killed_mid = False
        while True:
            if rep_ckpt.exists():
                try:
                    ck_tmp = torch.load(rep_ckpt, map_location="cpu", weights_only=False)
                    if int(ck_tmp["step"]) >= 2 and p_kill.poll() is None:
                        p_kill.send_signal(signal.SIGKILL)
                        p_kill.wait()
                        killed_mid = True
                        break
                except Exception:
                    pass
            if p_kill.poll() is not None:
                break
            time.sleep(0.01)
        assert killed_mid, "SIGKILL test process finished before mid-step kill"

        p_res = _launch_worker("IMM-PureLM", "arch5_dft64_2rot1stat_bbarneg_par_l1_tied_p1", 101, True, 8, 4, 2, "cuda:0", resume=True)
        assert p_res.wait() == 0
        res_rep = json.loads((out_dir / "jobs" / "S_250k__IMM-PureLM__s101_repeat" / "result.json").read_text())

        resume_loss_diff = max(abs(a - b) for a, b in zip(res_cont["step_losses"], res_rep["step_losses"]))
        assert resume_loss_diff == 0.0, f"SIGKILL resume_loss_diff={resume_loss_diff} != 0.0"
        _log_line(lfh, f"SIGKILL RESUME CHECK PASS: resume_loss_diff={resume_loss_diff}")

        # 2. Run remaining paired jobs in parallel across cuda:0 & cuda:1
        g1 = "cuda:1" if torch.cuda.device_count() >= 2 else "cuda:0"
        other_specs = [
            ("IMM-PureLM", "arch5_dft64_2rot1stat_bbarneg_par_l1_tied_p1", 102, "cuda:0"),
            ("GatedDeltaNet-Fair-LM", "gated_deltanet_fair_lm", 101, g1),
            ("GatedDeltaNet-Fair-LM", "gated_deltanet_fair_lm", 102, g1),
            ("CausalTF-RoPE-Fair-LM", "causal_tf_rope_fair_lm", 101, "cuda:0"),
            ("CausalTF-RoPE-Fair-LM", "causal_tf_rope_fair_lm", 102, g1),
        ]
        idx = 0
        while idx < len(other_specs):
            procs = []
            for j in range(2 if g1 != "cuda:0" else 1):
                if idx + j < len(other_specs):
                    arm_n, cand_n, sd_n, dv = other_specs[idx + j]
                    procs.append(_launch_worker(arm_n, cand_n, sd_n, False, 8, 4, 4, dv))
            for pr in procs:
                assert pr.wait() == 0
            idx += (2 if g1 != "cuda:0" else 1)

        all_results = [
            json.loads(p.read_text())
            for p in sorted((out_dir / "jobs").glob("*/result.json"))
        ]
        csv_paths = _emit_tidy_csvs(out_dir, all_results)
        disk_bytes = _check_disk_usage_bytes(out_dir)
        assert disk_bytes < MAX_DISK_CAP_BYTES, disk_bytes

        repeat_loss_diff = max(abs(a - b) for a, b in zip(res_cont["step_losses"], res_rep["step_losses"]))
        repeat_ppl_diff = max(
            abs(float(res_cont["final"]["pg19_val"]["ppl"]) - float(res_rep["final"]["pg19_val"]["ppl"])),
            abs(float(res_cont["final"]["pg19_test"]["ppl"]) - float(res_rep["final"]["pg19_test"]["ppl"])),
        )
        summary = {
            "schema": "imm_v1_38_campaign_summary_v1",
            "signed_by_model": SIGNED_BY_MODEL,
            "timestamp_utc": utc_now_iso(),
            "mode": "smoke",
            "wall_s": float(time.perf_counter() - t0),
            "resume_loss_diff": float(resume_loss_diff),
            "repeat_loss_diff": float(repeat_loss_diff),
            "repeat_ppl_diff": float(repeat_ppl_diff),
            "disk_usage_bytes": int(disk_bytes),
            "disk_cap_bytes": int(MAX_DISK_CAP_BYTES),
            "n_jobs": len(all_results),
            "csv_files": csv_paths,
        }
        _atomic_write_json(out_dir / "campaign_summary.json", summary)
        _update_supervisor_status(
            sup_status, phase="done", job_id="smoke_complete", step=6, total_steps=6,
            tokens_done=sum(r["tokens_done"] for r in all_results),
            loss=res_cont["step_losses"][-1], tok_s=0.0,
            elapsed_h=float((time.perf_counter() - t0) / 3600.0), eta_h=0.0,
            gpu_vram_mib=max(r["peak_vram_mib"] for r in all_results),
        )
        _log_line(lfh, f"SMOKE COMPLETE in {time.perf_counter() - t0:.2f}s disk={disk_bytes / (1024**2):.1f}MiB")
    return summary


def run_full_campaign(out_dir: Path, cal_path: Path = CALIBRATION_JSON_PATH, corpus_dir: Path = PG19_CORPUS_DIR) -> dict[str, Any]:
    """Execute full multi-day Stage B campaign across S_250k..XXL_30M using calibrated schedule."""
    t0 = time.perf_counter()
    cal = json.loads(cal_path.read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)
    sup_status = out_dir / "supervisor_status.json"
    sup_log = out_dir / "supervisor.log"
    py_exe = sys.executable
    mod_name = "imm_v1_38_precursor.run_multiday_pure_lm_campaign"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parent.parent)

    queue: list[tuple[str, str, str, int, bool, int, int]] = []
    for tier in CAMPAIGN_TIERS:
        ts = cal["tier_schedule"][tier]
        steps_t = int(ts["total_steps"])
        t_iso_t = int(ts["t_iso_step"])
        for arm_name, cand in CAMPAIGN_ARMS:
            for sd in CAMPAIGN_SEEDS:
                queue.append((tier, arm_name, cand, sd, False, steps_t, t_iso_t))
            queue.append((tier, arm_name, cand, CAMPAIGN_SEEDS[0], True, steps_t, t_iso_t))

    gpu_pool = ["cuda:0", "cuda:1"] if torch.cuda.device_count() >= 2 else ["cuda:0"]
    pair_gpu: dict[tuple[str, str], str] = {}
    pair_idx = 0
    pending: list[tuple[str, str, str, int, bool, int, int, str | None]] = []
    for tier in CAMPAIGN_TIERS:
        ts = cal["tier_schedule"][tier]
        steps_t = int(ts["total_steps"])
        t_iso_t = int(ts["t_iso_step"])
        for arm_name, cand in CAMPAIGN_ARMS:
            pinned_dv = gpu_pool[pair_idx % len(gpu_pool)]
            pair_gpu[(tier, arm_name)] = pinned_dv
            pair_idx += 1
            for sd in CAMPAIGN_SEEDS:
                dv_pin = pinned_dv if sd == CAMPAIGN_SEEDS[0] else None
                pending.append((tier, arm_name, cand, sd, False, steps_t, t_iso_t, dv_pin))
            pending.append((tier, arm_name, cand, CAMPAIGN_SEEDS[0], True, steps_t, t_iso_t, pinned_dv))

    total_jobs = len(pending)
    done_jobs = 0
    active: dict[str, tuple[subprocess.Popen[bytes], tuple[Any, ...]]] = {}

    with sup_log.open("a", encoding="utf-8") as lfh:
        _log_line(lfh, f"CAMPAIGN START total_jobs={total_jobs} gpus={gpu_pool}")
        while pending or active:
            for dv in gpu_pool:
                if dv not in active and pending:
                    pick_idx: int | None = None
                    i = 0
                    while i < len(pending):
                        tier, arm_n, cand, sd, rep, st_t, ti_t, dv_pin = pending[i]
                        jid = f"{tier}__{arm_n}__s{sd}" + ("_repeat" if rep else "")
                        res_f = out_dir / "jobs" / jid / "result.json"
                        if res_f.exists():
                            _log_line(lfh, f"SKIP_DONE job={jid}")
                            pending.pop(i)
                            done_jobs += 1
                            continue
                        if dv_pin is None or dv_pin == dv:
                            pick_idx = i
                            break
                        i += 1
                    if pick_idx is not None:
                        tier, arm_n, cand, sd, rep, st_t, ti_t, _dv_pin = pending.pop(pick_idx)
                        jid = f"{tier}__{arm_n}__s{sd}" + ("_repeat" if rep else "")
                        ckpt_f = out_dir / "jobs" / jid / "ckpt_latest.pt"
                        cmd = [
                            py_exe, "-m", mod_name, "--worker",
                            "--arm", arm_n, "--candidate", cand, "--tier", tier,
                            "--seed", str(sd), "--total-steps", str(st_t), "--t-iso-step", str(ti_t),
                            "--ckpt-every", "250", "--device", dv,
                            "--out-dir", str(out_dir), "--corpus-dir", str(corpus_dir),
                            "--ctx-lens", "256,1024,4096,16384,32768", "--eval-n-pg19", "64",
                            "--s2-adapt-steps", "64", "--s2-eval-n", "16",
                        ]
                        if rep:
                            cmd.append("--repeat")
                        if ckpt_f.exists():
                            cmd.append("--resume")
                        pr = subprocess.Popen(cmd, env=env, preexec_fn=_set_pdeathsig_sigkill)
                        active[dv] = (pr, (jid, st_t))
                        _log_line(lfh, f"LAUNCH job={jid} on {dv}")

            done_devs = []
            for dv, (pr, (jid, _st_t)) in active.items():
                rc = pr.poll()
                if rc is not None:
                    if rc != 0:
                        raise RuntimeError(f"Worker failed rc={rc} job={jid}")
                    _log_line(lfh, f"COMPLETE job={jid} on {dv}")
                    done_devs.append(dv)
                    done_jobs += 1
            for dv in done_devs:
                active.pop(dv)

            _update_supervisor_status(
                sup_status, phase="campaign_running",
                job_id=",".join(v[1][0] for v in active.values()) or "idle",
                step=done_jobs, total_steps=total_jobs, tokens_done=0, loss=0.0, tok_s=0.0,
                elapsed_h=float((time.perf_counter() - t0) / 3600.0),
                eta_h=float(max(0.0, cal["est_hours"] - (time.perf_counter() - t0) / 3600.0)),
                gpu_vram_mib=0.0,
            )
            if active:
                time.sleep(5.0)

        all_results = [json.loads(p.read_text()) for p in sorted((out_dir / "jobs").glob("*/result.json"))]
        by_key = {(r["tier"], r["arm"], int(r["seed"]), bool(r["is_repeat"])): r for r in all_results}
        rep_loss_diffs: list[float] = []
        rep_ppl_diffs: list[float] = []
        for tier in CAMPAIGN_TIERS:
            for arm_n, _cand in CAMPAIGN_ARMS:
                r0 = by_key.get((tier, arm_n, int(CAMPAIGN_SEEDS[0]), False))
                r1 = by_key.get((tier, arm_n, int(CAMPAIGN_SEEDS[0]), True))
                if r0 is not None and r1 is not None:
                    assert r0.get("assigned_device") == r1.get("assigned_device"), (
                        f"Repeat GPU mismatch for {tier}/{arm_n}: "
                        f"{r0.get('assigned_device')} vs {r1.get('assigned_device')}"
                    )
                    l0, l1 = r0["step_losses"], r1["step_losses"]
                    assert len(l0) == len(l1) and len(l0) > 0
                    rep_loss_diffs.append(max(abs(float(a) - float(b)) for a, b in zip(l0, l1)))
                    rep_ppl_diffs.append(max(
                        abs(float(r0["final"]["pg19_val"]["ppl"]) - float(r1["final"]["pg19_val"]["ppl"])),
                        abs(float(r0["final"]["pg19_test"]["ppl"]) - float(r1["final"]["pg19_test"]["ppl"])),
                    ))
        assert len(rep_loss_diffs) == len(CAMPAIGN_TIERS) * len(CAMPAIGN_ARMS), (
            f"Missing repeat pairs: got {len(rep_loss_diffs)}"
        )
        repeat_loss_diff = max(rep_loss_diffs)
        repeat_ppl_diff = max(rep_ppl_diffs)
        csv_paths = _emit_tidy_csvs(out_dir, all_results)
        disk_bytes = _check_disk_usage_bytes(out_dir)
        summary = {
            "schema": "imm_v1_38_campaign_summary_v1",
            "signed_by_model": SIGNED_BY_MODEL,
            "timestamp_utc": utc_now_iso(),
            "mode": "full",
            "wall_h": float((time.perf_counter() - t0) / 3600.0),
            "repeat_loss_diff": float(repeat_loss_diff),
            "repeat_ppl_diff": float(repeat_ppl_diff),
            "disk_usage_bytes": int(disk_bytes),
            "disk_cap_bytes": int(MAX_DISK_CAP_BYTES),
            "n_jobs": len(all_results),
            "csv_files": csv_paths,
        }
        _atomic_write_json(out_dir / "campaign_summary.json", summary)
        return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="IMM v1.38 Stage B Multi-Day Pure-LM Scaling Campaign")
    parser.add_argument("--calibrate", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--run-full", action="store_true")
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=Path("/data/imm_v1_38_stageb_run"))
    parser.add_argument("--corpus-dir", type=Path, default=PG19_CORPUS_DIR)
    parser.add_argument("--cal-steps", type=int, default=20)
    # Worker arguments
    parser.add_argument("--arm", default="IMM-PureLM")
    parser.add_argument("--candidate", default="arch5_dft64_2rot1stat_bbarneg_par_l1_tied_p1")
    parser.add_argument("--tier", default="S_250k")
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--repeat", action="store_true")
    parser.add_argument("--total-steps", type=int, default=100)
    parser.add_argument("--t-iso-step", type=int, default=50)
    parser.add_argument("--ckpt-every", type=int, default=50)
    parser.add_argument("--stop-after-step", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--ctx-lens", default="256,1024,4096")
    parser.add_argument("--eval-n-pg19", type=int, default=8)
    parser.add_argument("--s2-adapt-steps", type=int, default=8)
    parser.add_argument("--s2-eval-n", type=int, default=4)
    args = parser.parse_args(argv)

    ast_chk = check_ast_zero_scaffold_v138_models()
    assert ast_chk["passed"], f"AST check failed: {ast_chk}"

    if args.worker:
        ctx_t = tuple(int(x.strip()) for x in args.ctx_lens.split(",") if x.strip())
        run_worker_job(
            arm_name=args.arm,
            candidate=args.candidate,
            tier_name=args.tier,
            seed=args.seed,
            repeat=bool(args.repeat),
            total_steps=args.total_steps,
            t_iso_step=args.t_iso_step,
            ckpt_every=args.ckpt_every,
            stop_after_step=args.stop_after_step,
            resume=bool(args.resume),
            out_dir=args.out_dir,
            dev_str=args.device,
            ctx_lens=ctx_t,
            eval_n_pg19=args.eval_n_pg19,
            s2_adapt_steps=args.s2_adapt_steps,
            s2_eval_n=args.s2_eval_n,
            corpus_dir=args.corpus_dir,
        )
        return 0

    if args.calibrate:
        cal = run_calibration(steps=args.cal_steps, corpus_dir=args.corpus_dir)
        print(
            f"CALIBRATION PASS: est_hours={cal['est_hours']:.2f}h "
            f"xxl_vram={cal['xxl_30m_peak_vram_mib']:.1f}MiB c_chinchilla={cal['chinchilla_multiplier']:.2f}"
        )
        return 0

    if args.smoke:
        sm = run_smoke_campaign(out_dir=args.out_dir, corpus_dir=args.corpus_dir)
        print(
            f"SMOKE PASS: wall={sm['wall_s']:.2f}s resume_loss_diff={sm['resume_loss_diff']:.1e} "
            f"n_jobs={sm['n_jobs']} disk={sm['disk_usage_bytes']/(1024**2):.1f}MiB"
        )
        return 0

    if args.run_full:
        run_full_campaign(out_dir=args.out_dir, corpus_dir=args.corpus_dir)
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
