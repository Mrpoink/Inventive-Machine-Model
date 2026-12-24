"""Phase D0: Read-Only Stage-B Telemetry Ingestion + Uniform S2/S3 Equalizer & Long-Context Eval."""

from __future__ import annotations

import copy
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from imm_v1_11_1_stress.stats_utils import configure_determinism
from imm_v1_19_ext.datasets_1_19 import DEFAULT_DATASET_DIR, EOS_ID, PAD_ID, ROOMS
from imm_v1_36_scaling.micro_pools_1_36 import compute_aux_mse_v136, compute_beta_sparsity_loss_v136
from imm_v1_38_precursor.models_1_38 import V138_TIERS, build_v138_model, enforce_strict_fp32
from imm_v1_38_precursor.run_multiday_pure_lm_campaign import (
    CAMPAIGN_ARMS,
    PG19_CORPUS_DIR,
    S3_STATES,
    _build_s2_episode,
    _build_s3_episode,
    _load_pg19_memmaps,
)
from imm_v1_38_precursor.telemetry_1_38 import mean_std_ddof1, measure_o1_state_bytes, summarize_calibrated_metrics
from imm_v1_38_stage_d import SIGNED_BY_MODEL
from imm_v1_38_stage_d.session_persistence import build_stage_d_optimizer

STAGE_B_DIR = Path("/data/imm_v1_38_stageb_run")
REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def ingest_stage_b_readonly(stageb_dir: Path, out_dir: Path) -> dict[str, Any]:
    """Safely inspect /data/imm_v1_38_stageb_run via a read-only symlink view (0 writes to stageb_dir)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    view_dir = out_dir / "_stageb_readonly_view"
    view_dir.mkdir(parents=True, exist_ok=True)
    for item_name in ("supervisor_status.json", "campaign_summary.json", "jobs", "csv"):
        src = stageb_dir / item_name
        dst = view_dir / item_name
        if dst.is_symlink() or dst.exists():
            if dst.is_symlink():
                dst.unlink()
        if src.exists():
            dst.symlink_to(src)

    sup_status: dict[str, Any] = {}
    sup_p = stageb_dir / "supervisor_status.json"
    if sup_p.exists():
        sup_status = json.loads(sup_p.read_text(encoding="utf-8"))

    completed_jobs: list[dict[str, Any]] = []
    if (stageb_dir / "jobs").exists():
        for jp in sorted((stageb_dir / "jobs").glob("*/result.json")):
            jr = json.loads(jp.read_text(encoding="utf-8"))
            completed_jobs.append(
                {
                    "job_dir": jp.parent.name,
                    "tier": jr.get("tier"),
                    "arm": jr.get("arm"),
                    "seed": jr.get("seed"),
                    "is_repeat": jr.get("is_repeat", False),
                    "ckpt_exists": (jp.parent / "ckpt_latest.pt").exists(),
                }
            )

    verify_script = REPO_ROOT / "python" / "verify_v1_38_multiday_campaign.py"
    proc = subprocess.run(
        [sys.executable, str(verify_script), "--out-dir", str(view_dir)],
        capture_output=True,
        text=True,
        check=False,
    )
    rep_p = view_dir / "verification_report.json"
    verify_rep = json.loads(rep_p.read_text(encoding="utf-8")) if rep_p.exists() else {"returncode": proc.returncode}
    return {
        "stageb_dir_readonly": str(stageb_dir),
        "supervisor_status": sup_status,
        "completed_jobs_count": len(completed_jobs),
        "completed_jobs_sample": completed_jobs[:12],
        "verifier_returncode": int(proc.returncode),
        "verifier_report": verify_rep,
    }


def _find_stageb_checkpoint(stageb_dir: Path, tier: str, arm: str, seed: int) -> Path | None:
    cand = stageb_dir / "jobs" / f"{tier}__{arm}__s{seed}" / "ckpt_latest.pt"
    return cand if cand.exists() else None


def run_d0_equalizer_job(
    tier: str,
    arm: str,
    candidate: str,
    seed: int,
    dev: torch.device,
    *,
    stageb_dir: Path = STAGE_B_DIR,
    equalize_steps: int = 64,
    equalize_bs: int = 2,
    equalize_grad_accum: int = 2,
    adapt_steps: int = 512,
    eval_n: int = 128,
    ctx_lens: tuple[int, ...] = (256, 1024, 4096, 16384, 32768),
    o1_len_b: int = 256,
    train_ctx_len: int = 256,
) -> dict[str, Any]:
    """Run Stage D0 uniform 256-episode S2/S3 equalizer + de-quantized adaptation + 256..32k eval."""
    enforce_strict_fp32()
    configure_determinism(seed)
    tok = Tokenizer.from_file(str(DEFAULT_DATASET_DIR / "tokenizer_1_19.json"))
    pg_mms = _load_pg19_memmaps(PG19_CORPUS_DIR)
    room_ids = [int(tok.encode(" " + r).ids[0]) for r in ROOMS]
    state_ids = [int(tok.encode(" " + s).ids[0]) for s in S3_STATES]

    model = build_v138_model(candidate, tier_name=tier, device=dev)
    ckpt_p = _find_stageb_checkpoint(stageb_dir, tier, arm, seed)
    loaded_ckpt = False
    if ckpt_p is not None:
        raw_ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        sd = raw_ckpt.get("model_state_dict", raw_ckpt.get("model", raw_ckpt))
        if isinstance(sd, dict):
            model.load_state_dict(sd, strict=False)
            loaded_ckpt = True
    model = copy.deepcopy(model).to(dev)
    if hasattr(model, "use_grad_ckpt"):
        model.use_grad_ckpt = bool(tier in ("XL_10M", "XXL_30M") and dev.type == "cuda")

    lr_base = float(V138_TIERS[tier]["lr_base"])
    opt = build_stage_d_optimizer(model, lr_base=lr_base, weight_decay=0.01, fix_l0_ff2_mup=True)
    is_imm = hasattr(model, "layers") and len(getattr(model, "layers", [])) > 0

    rng_tr = np.random.default_rng(int(seed) * 1301 + 7)
    n_eq_pool = int(equalize_steps * equalize_bs * equalize_grad_accum)
    eq_pool = [
        (_build_s2_episode if (i % 2 == 0) else _build_s3_episode)(tok, pg_mms["train"], int(train_ctx_len), rng_tr)
        for i in range(n_eq_pool)
    ]

    model.train()
    eq_losses: list[float] = []
    for step_idx in range(int(equalize_steps)):
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for acc_idx in range(int(equalize_grad_accum)):
            base_i = (step_idx * equalize_grad_accum + acc_idx) * equalize_bs
            batch = eq_pool[base_i : base_i + equalize_bs]
            mlen = 0
            for ep in batch:
                if len(ep["full_ids"]) > mlen:
                    mlen = len(ep["full_ids"])
            arr = np.full((len(batch), mlen), PAD_ID, dtype=np.int64)
            am = np.zeros((len(batch), mlen), dtype=bool)
            for bi, ep in enumerate(batch):
                n = len(ep["full_ids"])
                arr[bi, :n] = ep["full_ids"]
                am[bi, :n] = ep["ans_tok_mask"]
            inp = torch.from_numpy(arr).to(dev)
            ans_m = torch.from_numpy(am).to(dev)
            lg, _ = model.forward_lm(inp)
            pred = lg[:, :-1, :].reshape(-1, lg.shape[-1])
            tgt = inp[:, 1:].reshape(-1)
            m = ans_m[:, 1:].reshape(-1) & (tgt != PAD_ID)
            loss = F.cross_entropy(pred[m], tgt[m])
            if is_imm:
                loss = loss + compute_aux_mse_v136(model, 0.15, 0.0) + compute_beta_sparsity_loss_v136(model)
            (loss / float(equalize_grad_accum)).backward()
            step_loss += float(loss.item()) / float(equalize_grad_accum)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        eq_losses.append(step_loss)

    # De-quantized adaptation phase (512 steps default)
    ad_pool = [
        (_build_s2_episode if (i % 2 == 0) else _build_s3_episode)(tok, pg_mms["val"], int(train_ctx_len), rng_tr)
        for i in range(int(adapt_steps) * equalize_bs)
    ]
    ad_losses: list[float] = []
    for step_idx in range(int(adapt_steps)):
        batch = ad_pool[step_idx * equalize_bs : (step_idx + 1) * equalize_bs]
        mlen = 0
        for ep in batch:
            if len(ep["full_ids"]) > mlen:
                mlen = len(ep["full_ids"])
        arr = np.full((len(batch), mlen), PAD_ID, dtype=np.int64)
        am = np.zeros((len(batch), mlen), dtype=bool)
        for bi, ep in enumerate(batch):
            n = len(ep["full_ids"])
            arr[bi, :n] = ep["full_ids"]
            am[bi, :n] = ep["ans_tok_mask"]
        inp = torch.from_numpy(arr).to(dev)
        ans_m = torch.from_numpy(am).to(dev)
        opt.zero_grad(set_to_none=True)
        lg, _ = model.forward_lm(inp)
        pred = lg[:, :-1, :].reshape(-1, lg.shape[-1])
        tgt = inp[:, 1:].reshape(-1)
        m = ans_m[:, 1:].reshape(-1) & (tgt != PAD_ID)
        loss = F.cross_entropy(pred[m], tgt[m])
        if is_imm:
            loss = loss + compute_aux_mse_v136(model, 0.15, 0.0) + compute_beta_sparsity_loss_v136(model)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        ad_losses.append(float(loss.item()))

    model.eval()
    if hasattr(model, "use_grad_ckpt"):
        model.use_grad_ckpt = False

    eval_res: dict[str, dict[str, Any]] = {"S2": {}, "S3": {}}
    rng_ev = np.random.default_rng(int(seed) * 1901 + 11)
    for task_name, builder, cls_ids, key_idx, key_str in [
        ("S2", _build_s2_episode, room_ids, "target_room_idx", "target_room"),
        ("S3", _build_s3_episode, state_ids, "target_state_idx", "target_state"),
    ]:
        for c_len in ctx_lens:
            exs = [builder(tok, pg_mms["test"], int(c_len), rng_ev) for _ in range(int(eval_n))]
            exact_hits = 0
            eos_hits = 0
            cls_logits: list[np.ndarray] = []
            cls_tgts: list[int] = []
            with torch.no_grad():
                for ex in exs:
                    p_t = torch.tensor(ex["prompt_ids"], dtype=torch.long, device=dev).unsqueeze(0)
                    lg, _ = model.forward_lm(p_t)
                    cls_logits.append(lg[0, -1, cls_ids].cpu().numpy())
                    cls_tgts.append(int(ex[key_idx]))
                    out_ids = model.generate(p_t, max_new_tokens=6, eos_token_id=EOS_ID, temperature=0.0)
                    tail = out_ids[0, len(ex["prompt_ids"]) :].tolist()
                    if EOS_ID in tail:
                        eos_hits += 1
                        ans_toks = tail[: tail.index(EOS_ID)]
                    else:
                        ans_toks = tail
                    if tok.decode(ans_toks).strip() == ex[key_str]:
                        exact_hits += 1
            cal = summarize_calibrated_metrics(np.stack(cls_logits, axis=0), np.asarray(cls_tgts, dtype=np.int64))
            eval_res[task_name][str(c_len)] = {
                "context_len": int(c_len),
                "n_eval": int(eval_n),
                "free_gen_exact_match": float(exact_hits / float(eval_n)),
                "eos_clean_stop_rate": float(eos_hits / float(eval_n)),
                "acc": float(cal["acc"]),
                "ece_15": float(cal["ece_15"]),
            }

    o1_info = measure_o1_state_bytes(model, dev, len_a=16, len_b=int(o1_len_b))
    return {
        "schema": "imm_v1_38_stage_d_d0_job_v1",
        "signed_by_model": SIGNED_BY_MODEL,
        "tier": tier,
        "arm": arm,
        "seed": int(seed),
        "loaded_stageb_ckpt": loaded_ckpt,
        "equalizer_episodes": int(n_eq_pool),
        "equalizer_final_loss": float(eq_losses[-1]) if eq_losses else 0.0,
        "adapt_steps": int(adapt_steps),
        "adapt_final_loss": float(ad_losses[-1]) if ad_losses else 0.0,
        "o1_byte_diff": int(o1_info["o1_byte_diff"]),
        "o1_bytes": int(o1_info["o1_bytes_len_a"]),
        "eval": eval_res,
    }


def run_phase_d0(
    out_dir: Path,
    dev: torch.device,
    smoke: bool = False,
    tiers: tuple[str, ...] = ("XL_10M", "XXL_30M"),
    seeds: tuple[int, ...] = (101, 102, 103),
) -> dict[str, Any]:
    """Execute Phase D0 read-only Stage-B telemetry ingestion + equalizer suite."""
    t0 = time.perf_counter()
    ro_summary = ingest_stage_b_readonly(STAGE_B_DIR, out_dir)
    if smoke:
        tiers = ("XS_125k",)
        seeds = (101,)
        eq_steps, eq_bs, eq_acc = 1, 2, 1
        ad_steps, eval_n = 1, 1
        ctx_lens: tuple[int, ...] = (24,)
        o1_len_b = 24
        train_ctx_len = 32
        arms = (("IMM-PureLM", "arch5_dft64_2rot1stat_bbarneg_par_l1_tied_p1"),)
    else:
        eq_steps, eq_bs, eq_acc = 64, 2, 2
        ad_steps, eval_n = 512, 128
        ctx_lens = (256, 1024, 4096, 16384, 32768)
        o1_len_b = 256
        train_ctx_len = 256
        arms = CAMPAIGN_ARMS

    jobs: list[dict[str, Any]] = []
    for tier in tiers:
        for arm, cand in arms:
            for seed in seeds:
                jobs.append(
                    run_d0_equalizer_job(
                        tier,
                        arm,
                        cand,
                        seed,
                        dev,
                        equalize_steps=eq_steps,
                        equalize_bs=eq_bs,
                        equalize_grad_accum=eq_acc,
                        adapt_steps=ad_steps,
                        eval_n=eval_n,
                        ctx_lens=ctx_lens,
                        o1_len_b=o1_len_b,
                        train_ctx_len=train_ctx_len,
                    )
                )

    summary_stats: dict[str, Any] = {}
    for arm, _ in arms:
        vals = [
            j["eval"]["S2"][str(ctx_lens[-1])]["acc"]
            for j in jobs
            if j["arm"] == arm
        ]
        summary_stats[arm] = mean_std_ddof1(vals)

    report = {
        "schema": "imm_v1_38_stage_d_d0_report_v1",
        "signed_by_model": SIGNED_BY_MODEL,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "smoke": bool(smoke),
        "wall_s": float(time.perf_counter() - t0),
        "stageb_readonly_ingestion": ro_summary,
        "ddof1_summary_s2_max_ctx_acc": summary_stats,
        "jobs": jobs,
    }
    out_p = out_dir / "phase_d0_report.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
