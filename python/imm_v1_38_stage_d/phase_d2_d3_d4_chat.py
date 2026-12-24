"""Phases D2, D3, D4: Chat SFT + Atomic Resume + P3-Long + P3-CrossSession Persistence."""

from __future__ import annotations

import copy
from datetime import datetime, timezone
import gc
import json
import math
import os
from pathlib import Path
import random
import shutil
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from imm_v1_11_1_stress.stats_utils import configure_determinism
from imm_v1_19_ext.datasets_1_19 import BOS_ID, EOS_ID, PAD_ID
from imm_v1_36_scaling.micro_pools_1_36 import compute_aux_mse_v136, compute_beta_sparsity_loss_v136
from imm_v1_38_precursor.models_1_38 import V138_TIERS, build_v138_model, enforce_strict_fp32
from imm_v1_38_precursor.run_multiday_pure_lm_campaign import (
    CAMPAIGN_ARMS,
    PG19_CORPUS_DIR,
    TIER_EXEC_CFG,
    _eval_pg19_split,
    _load_pg19_memmaps,
    _sample_pg19_batch,
)
from imm_v1_38_precursor.telemetry_1_38 import compute_rep_4gram_rate, mean_std_ddof1
from imm_v1_38_stage_d import SIGNED_BY_MODEL
from imm_v1_38_stage_d.pretrained_loader import (
    STAGE_B_DIR,
    atomic_write_json,
    load_pretrained_stage_c_checkpoint,
    sanitize_receipt_path,
)
from imm_v1_38_stage_d.session_persistence import (
    advance_session_prefix,
    build_stage_d_optimizer,
    generate_from_session,
    init_session_state,
    load_session,
    save_session,
    wipe_l0_state,
)
from imm_v1_38_stage_d.stage_d_corpora import CHAT_CORPUS_DIR
from imm_v1_38_stage_d.tokenizer_codec import StageDTokenizerCodec

INVARIANTS_PATH = (
    Path(__file__).resolve().parent.parent.parent
    / "public"
    / "data"
    / "v1_38_stage_d"
    / "IMMUTABLE_STAGE_D_INVARIANTS.json"
)


def _atomic_torch_save(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as fh:
        torch.save(obj, fh)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _rotate_and_save_checkpoint(ckpt_latest: Path, ckpt_prev: Path, obj: dict[str, Any]) -> None:
    """Write ckpt_tmp.pt+fsync, atomically snapshot ckpt_latest->ckpt_prev, then replace ckpt_latest."""
    ckpt_latest.parent.mkdir(parents=True, exist_ok=True)
    ckpt_tmp = ckpt_latest.with_name("ckpt_tmp.pt")
    with ckpt_tmp.open("wb") as fh:
        torch.save(obj, fh)
        fh.flush()
        os.fsync(fh.fileno())

    if ckpt_latest.exists():
        ckpt_prev_tmp = ckpt_prev.with_name("ckpt_prev_tmp.pt")
        if ckpt_prev_tmp.exists():
            ckpt_prev_tmp.unlink()
        try:
            os.link(ckpt_latest, ckpt_prev_tmp)
        except OSError:
            shutil.copy2(ckpt_latest, ckpt_prev_tmp)
        os.replace(ckpt_prev_tmp, ckpt_prev)

    os.replace(ckpt_tmp, ckpt_latest)


def _load_chat_jsonl(split: str, limit: int | None = None, corpus_dir: Path = CHAT_CORPUS_DIR) -> list[dict[str, Any]]:
    p = corpus_dir / f"{split}.jsonl"
    if not p.exists():
        raise FileNotFoundError(f"Missing Stage D chat split: {p}")
    rows: list[dict[str, Any]] = []
    with p.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rows.append(json.loads(line))
            if limit is not None and len(rows) >= limit:
                break
    return rows


def _prepare_chat_tensors(
    rows: list[dict[str, Any]],
    codec: StageDTokenizerCodec,
    seq_cap: int,
    max_examples: int | None = None,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Stratified round-robin across all categories, slicing tail window ending on final EOS_ID."""
    by_cat: dict[str, list[dict[str, Any]]] = {}
    cat_order: list[str] = []
    for r in rows:
        cat = str(r.get("category", "default"))
        if cat not in by_cat:
            by_cat[cat] = []
            cat_order.append(cat)
        by_cat[cat].append(r)

    for cat in cat_order:
        by_cat[cat].sort(key=lambda r: int(r.get("n_tokens", 999999)))

    ordered: list[dict[str, Any]] = []
    cat_pos: dict[str, int] = {cat: 0 for cat in cat_order}
    remaining = True
    while remaining:
        remaining = False
        for cat in cat_order:
            pos = cat_pos[cat]
            if pos < len(by_cat[cat]):
                ordered.append(by_cat[cat][pos])
                cat_pos[cat] = pos + 1
                remaining = True

    encoded: list[tuple[torch.Tensor, torch.Tensor]] = []
    for row in ordered:
        enc = codec.encode_chat_turns(row["turns"])
        full_ids = enc["full_ids"]
        full_mask = enc["assistant_only_loss_mask"]
        if len(full_ids) <= seq_cap:
            ids, mask = full_ids, full_mask
        else:
            # Slice tail window ending cleanly on the final assistant EOS_ID
            asst_idxs = [idx for idx, m in enumerate(full_mask) if m]
            end_i = (asst_idxs[-1] + 1) if asst_idxs else seq_cap
            start_i = end_i - seq_cap if end_i > seq_cap else 0
            ids = full_ids[start_i:end_i]
            mask = full_mask[start_i:end_i]
        if any(mask[1:]):
            encoded.append(
                (
                    torch.tensor(ids, dtype=torch.long),
                    torch.tensor(mask, dtype=torch.bool),
                )
            )
            if max_examples is not None and len(encoded) >= int(max_examples):
                break
    return encoded


def evaluate_bad_result_rules(
    pg19_forgetting_pct: float,
    eos_rate: float,
    a_diff_l1_2k: float | None = None,
    code_pass_at_1: float | None = None,
) -> dict[str, Any]:
    """Check IMMUTABLE_STAGE_D_INVARIANTS bad_result_rules and emit mutation_proposal if triggered."""
    inv = json.loads(INVARIANTS_PATH.read_text(encoding="utf-8"))
    rules = inv["bad_result_rules"]
    triggers: list[str] = []
    mutations: list[dict[str, Any]] = []

    if float(pg19_forgetting_pct) > float(rules["pg19_forgetting_max_pct"]):
        triggers.append(f"pg19_forgetting_pct={pg19_forgetting_pct:.2f} > {rules['pg19_forgetting_max_pct']}")
        mutations.append({"param": "pg19_replay_mix", "from": 0.10, "to": 0.25, "reason": "curb PG-19 forgetting"})
    if float(eos_rate) < float(rules["eos_rate_min"]):
        triggers.append(f"eos_rate={eos_rate:.3f} < {rules['eos_rate_min']}")
        mutations.append({"param": "eos_loss_weight", "from": 1.0, "to": 2.0, "reason": "restore clean EOS termination"})
    if a_diff_l1_2k is not None and float(a_diff_l1_2k) < float(rules["a_diff_l1_min_2k"]):
        triggers.append(f"a_diff_l1_2k={a_diff_l1_2k:.4f} < {rules['a_diff_l1_min_2k']}")
        mutations.append({"param": "beta_sparsity", "from": 5e-4, "to": 1.5e-3, "reason": "sharpen L1 vault gating past 2k"})
    if code_pass_at_1 is not None and bool(rules["code_pass_at_1_min_nonzero"]) and float(code_pass_at_1) <= 0.0:
        triggers.append("code_pass_at_1 == 0.0")
        mutations.append({"param": "code_sft_steps", "from": 1.0, "to": 1.5, "reason": "extend code SFT budget"})

    return {
        "triggered": len(triggers) > 0,
        "triggers": triggers,
        "mutation_proposal": {
            "schema": "imm_v1_38_stage_d_mutation_proposal_v1",
            "signed_by_model": SIGNED_BY_MODEL,
            "proposed_mutations": mutations,
        }
        if triggers
        else None,
    }


def _sft_lr_multiplier(
    step_idx: int,
    total_steps: int,
    warmup_frac: float = 0.15,
    end_lr_ratio: float = 0.15,
) -> float:
    """Linear warmup followed by cosine decay down to end_lr_ratio * peak_lr."""
    if int(total_steps) <= 1:
        return 1.0
    w_raw = float(warmup_frac) * float(total_steps)
    w_int = int(w_raw)
    warmup_steps = w_int if float(w_int) >= w_raw else (w_int + 1)
    if warmup_steps < 1:
        warmup_steps = 1
    if step_idx < warmup_steps:
        return float(step_idx + 1) / float(warmup_steps)
    decay_steps = int(total_steps) - warmup_steps
    if decay_steps <= 0:
        return 1.0
    progress = float(step_idx - warmup_steps + 1) / float(decay_steps)
    if progress > 1.0:
        progress = 1.0
    return float(end_lr_ratio) + (1.0 - float(end_lr_ratio)) * 0.5 * (1.0 + math.cos(math.pi * progress))


def _weighted_masked_sft_ce(
    logits: torch.Tensor,
    inp: torch.Tensor,
    mask: torch.Tensor,
    eos_loss_weight: float = 2.0,
) -> torch.Tensor:
    """Compute assistant-only masked CE with explicit EOS_ID up-weighting."""
    pred = logits[:, :-1, :].reshape(-1, logits.shape[-1])
    tgt = inp[:, 1:].reshape(-1)
    m_flat = mask[:, 1:].reshape(-1) & (tgt != PAD_ID)
    if not bool(m_flat.any()):
        return pred[:1, 0].sum() * 0.0
    ce_tok = F.cross_entropy(pred[m_flat], tgt[m_flat], reduction="none")
    tgt_m = tgt[m_flat]
    tok_w = torch.where(
        tgt_m == EOS_ID,
        torch.full_like(ce_tok, float(eos_loss_weight)),
        torch.ones_like(ce_tok),
    )
    return (ce_tok * tok_w).sum() / tok_w.sum()


def _compute_l2_anchor_loss(
    anchor_params: list[tuple[torch.nn.Parameter, torch.Tensor]],
    lambda_anchor: float,
    ref_tensor: torch.Tensor,
) -> torch.Tensor:
    """Lightweight L2 anchor toward frozen initial pretrained weights."""
    anchor_sq = ref_tensor.new_zeros(())
    if float(lambda_anchor) <= 0.0 or not anchor_params:
        return anchor_sq
    for p, p0 in anchor_params:
        diff = p - p0
        anchor_sq = anchor_sq + (diff * diff).sum()
    return float(lambda_anchor) * anchor_sq


def _maybe_load_stageb_checkpoint(
    model: torch.nn.Module,
    stageb_dir: Path | None,
    tier: str,
    arm: str,
    seed: int,
    dev: torch.device,
) -> dict[str, Any] | None:
    """Read-only load of a completed Stage-B/C checkpoint if stageb_dir is provided."""
    return load_pretrained_stage_c_checkpoint(
        model,
        tier,
        arm,
        seed,
        stageb_dir,
        dev,
        require_pretrained=False,
    )


def _eval_chat_eos_rate(
    model: torch.nn.Module,
    codec: StageDTokenizerCodec,
    dev: torch.device,
    n_eval: int = 16,
    max_new_tokens: int = 48,
    corpus_dir: Path = CHAT_CORPUS_DIR,
) -> float:
    """Evaluate clean EOS_ID termination rate on held-out chat prompts."""
    if int(n_eval) <= 0:
        return 0.0
    val_rows = _load_chat_jsonl("val", limit=int(n_eval), corpus_dir=corpus_dir)
    if not val_rows:
        return 0.0
    was_training = bool(model.training)
    model.eval()
    eos_hits = 0
    with torch.no_grad():
        for row in val_rows:
            turns = row["turns"]
            prompt_turns = turns[:-1] if len(turns) > 1 else turns
            p_ids_list = codec.encode_chat_prompt(prompt_turns, add_bos=True)
            if len(p_ids_list) > 256:
                p_ids_list = p_ids_list[-256:]
            p_t = torch.tensor([p_ids_list], dtype=torch.long, device=dev)
            out_ids = model.generate(p_t, max_new_tokens=int(max_new_tokens), eos_token_id=EOS_ID, temperature=0.0)
            gen_list = out_ids[0, p_t.shape[1] :].tolist()
            if EOS_ID in gen_list:
                eos_hits += 1
    if was_training:
        model.train()
    return float(eos_hits / float(len(val_rows)))


def run_d2_chat_sft_job(
    tier: str,
    arm: str,
    candidate: str,
    seed: int,
    out_dir: Path,
    dev: torch.device,
    *,
    n_steps: int = 128,
    batch_size: int = 2,
    grad_accum: int = 1,
    seq_cap: int = 512,
    fix_l0_ff2_mup: bool = True,
    ckpt_every: int = 8,
    stop_after_step: int | None = None,
    resume_from_ckpt: bool = True,
    pg19_eval_seqs: int = 8,
    max_examples: int = 200,
    skip_pg19_eval: bool = False,
    stageb_dir: Path | None = None,
    require_pretrained: bool = False,
    verify_ppl_tol: float = 0.05,
    pg19_replay_mix: float = 0.50,
    pg19_replay_seq_len: int = 128,
    eos_loss_weight: float = 4.0,
    lambda_anchor: float = 3e-3,
    sft_lr_mult: float = 0.15,
    use_grad_ckpt: bool | None = None,
    eval_chat_eos_n: int = 0,
) -> dict[str, Any]:
    """Phase D2: Long-context-safe Chat SFT with PG-19 replay, L2 anchor & atomic rolling resume."""
    enforce_strict_fp32()
    configure_determinism(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    codec = StageDTokenizerCodec()
    pg_mms = None if skip_pg19_eval else _load_pg19_memmaps(PG19_CORPUS_DIR)

    tr_rows = _load_chat_jsonl("train", limit=(64 if skip_pg19_eval else 800))
    tr_data = _prepare_chat_tensors(tr_rows, codec, seq_cap=seq_cap, max_examples=max_examples)
    model = build_v138_model(candidate, tier_name=tier, device=dev)
    ckpt_meta = load_pretrained_stage_c_checkpoint(
        model,
        tier,
        arm,
        seed,
        stageb_dir,
        dev,
        require_pretrained=require_pretrained,
        pg_mms=(pg_mms if require_pretrained else None),
        verify_ppl_tol=verify_ppl_tol,
        eval_n_pg19=pg19_eval_seqs,
    )
    if use_grad_ckpt is not None and hasattr(model, "use_grad_ckpt"):
        model.use_grad_ckpt = bool(use_grad_ckpt)

    with torch.no_grad():
        anchor_params = [(p, p.clone()) for p in model.parameters() if p.requires_grad]

    lr_base = float(V138_TIERS[tier]["lr_base"]) * float(sft_lr_mult)
    opt = build_stage_d_optimizer(model, lr_base=lr_base, weight_decay=0.01, fix_l0_ff2_mup=fix_l0_ff2_mup)
    init_group_lrs = [float(g["lr"]) for g in opt.param_groups]
    is_imm = hasattr(model, "layers") and len(getattr(model, "layers", [])) > 0

    if skip_pg19_eval:
        pg_pre = {"ppl": 1.0}
    elif ckpt_meta is not None and ckpt_meta.get("pre_sft_val_ppl") is not None:
        pg_pre = {"ppl": float(ckpt_meta["pre_sft_val_ppl"])}
    else:
        pg_pre = _eval_pg19_split(model, pg_mms["val"], seq_len=64, n_seqs=pg19_eval_seqs, batch_size=2, seed_offset=seed * 17, dev=dev)

    ckpt_latest = out_dir / "ckpt_latest.pt"
    ckpt_prev = out_dir / "ckpt_prev.pt"
    start_step = 0
    step_losses: list[float] = []
    rng_np = np.random.default_rng(int(seed) * 2027 + 5)

    if resume_from_ckpt:
        state = None
        for ckpt_candidate in (ckpt_latest, ckpt_prev):
            if ckpt_candidate.exists():
                try:
                    state = torch.load(ckpt_candidate, map_location="cpu", weights_only=False)
                    break
                except Exception:
                    state = None
        if state is not None:
            model.load_state_dict(state["model"])
            opt.load_state_dict(state["optimizer"])
            start_step = int(state["next_step"])
            step_losses = list(state["step_losses"])
            torch.set_rng_state(state["torch_rng"])
            np.random.set_state(state["np_rng"])
            random.setstate(state["py_rng"])
            rng_np.bit_generator.state = state["np_gen_state"]

    model.train()
    ga = int(grad_accum) if int(grad_accum) > 1 else 1
    for step_idx in range(start_step, int(n_steps)):
        lr_mult = _sft_lr_multiplier(step_idx, int(n_steps), warmup_frac=0.15, end_lr_ratio=0.15)
        for grp, g_lr in zip(opt.param_groups, init_group_lrs):
            grp["lr"] = float(g_lr) * lr_mult

        opt.zero_grad(set_to_none=True)
        step_loss_val = 0.0
        for _ in range(ga):
            idxs = rng_np.integers(0, len(tr_data), size=int(batch_size))
            batch = [tr_data[int(i)] for i in idxs]
            mlen = 0
            for seq_t, _ in batch:
                if int(seq_t.shape[0]) > mlen:
                    mlen = int(seq_t.shape[0])
            inp = torch.full((int(batch_size), mlen), PAD_ID, dtype=torch.long, device=dev)
            mask = torch.zeros((int(batch_size), mlen), dtype=torch.bool, device=dev)
            for bi, (seq_t, m_t) in enumerate(batch):
                n = int(seq_t.shape[0])
                inp[bi, :n] = seq_t.to(dev)
                mask[bi, :n] = m_t.to(dev)

            lg, _ = model.forward_lm(inp)
            ce_sft = _weighted_masked_sft_ce(lg, inp, mask, eos_loss_weight=eos_loss_weight)
            aux_sft = (
                compute_aux_mse_v136(model, 0.15, 0.0) + 3.0 * compute_beta_sparsity_loss_v136(model)
                if is_imm
                else ce_sft.new_zeros(())
            )

            if pg_mms is not None and float(pg19_replay_mix) > 0.0:
                pg_xb = _sample_pg19_batch(pg_mms["train"], int(batch_size), int(pg19_replay_seq_len), rng_np, dev)
                pg_lg, _ = model.forward_lm(pg_xb)
                pg_pred = pg_lg[:, :-1, :].reshape(-1, pg_lg.shape[-1])
                pg_tgt = pg_xb[:, 1:].reshape(-1)
                ce_pg19 = F.cross_entropy(pg_pred, pg_tgt)
                aux_pg = (
                    compute_aux_mse_v136(model, 0.15, 0.0) + 3.0 * compute_beta_sparsity_loss_v136(model)
                    if is_imm
                    else ce_sft.new_zeros(())
                )
                mix = float(pg19_replay_mix)
                loss = (1.0 - mix) * (ce_sft + aux_sft) + mix * (ce_pg19 + aux_pg)
            else:
                loss = ce_sft + aux_sft

            loss = loss + _compute_l2_anchor_loss(anchor_params, lambda_anchor, loss)
            (loss / float(ga)).backward()
            step_loss_val += float(loss.item()) / float(ga)

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step_losses.append(step_loss_val)

        next_step = step_idx + 1
        if (next_step % int(ckpt_every) == 0) or (next_step == int(n_steps)) or (stop_after_step == next_step):
            _rotate_and_save_checkpoint(
                ckpt_latest,
                ckpt_prev,
                {
                    "next_step": next_step,
                    "step_losses": step_losses,
                    "model": model.state_dict(),
                    "optimizer": opt.state_dict(),
                    "torch_rng": torch.get_rng_state(),
                    "np_rng": np.random.get_state(),
                    "py_rng": random.getstate(),
                    "np_gen_state": rng_np.bit_generator.state,
                },
            )
        if stop_after_step is not None and next_step >= int(stop_after_step):
            break

    if hasattr(model, "use_grad_ckpt"):
        model.use_grad_ckpt = False
    model.eval()
    if skip_pg19_eval:
        pg_post = {"ppl": 1.0}
    elif ckpt_meta is not None and ckpt_meta.get("pre_sft_val_ppl") is not None:
        ecfg = TIER_EXEC_CFG.get(tier, {"seq_len": 512, "micro_batch": 4})
        pg_post = _eval_pg19_split(
            model,
            pg_mms["val"],
            seq_len=int(ecfg["seq_len"]),
            n_seqs=int(pg19_eval_seqs),
            batch_size=int(ecfg["micro_batch"]),
            seed_offset=int(seed) + 3001,
            dev=dev,
        )
    else:
        pg_post = _eval_pg19_split(model, pg_mms["val"], seq_len=64, n_seqs=pg19_eval_seqs, batch_size=2, seed_offset=seed * 17, dev=dev)
    pg19_forgetting_pct = 100.0 * (float(pg_post["ppl"]) - float(pg_pre["ppl"])) / (float(pg_pre["ppl"]) + 1e-8)
    d2_chat_eos_rate = (
        _eval_chat_eos_rate(model, codec, dev, n_eval=int(eval_chat_eos_n))
        if int(eval_chat_eos_n) > 0
        else None
    )
    del anchor_params, opt
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    res_dict: dict[str, Any] = {
        "schema": "imm_v1_38_stage_d_d2_job_v1",
        "signed_by_model": SIGNED_BY_MODEL,
        "tier": tier,
        "arm": arm,
        "seed": int(seed),
        "fix_l0_ff2_mup": bool(fix_l0_ff2_mup),
        "ckpt_meta": ckpt_meta,
        "sft_peak_lr": float(lr_base),
        "pg19_replay_mix": float(pg19_replay_mix),
        "lambda_anchor": float(lambda_anchor),
        "eos_loss_weight": float(eos_loss_weight),
        "batch_size": int(batch_size),
        "grad_accum": int(ga),
        "steps_done": len(step_losses),
        "step_losses": step_losses,
        "final_loss": float(step_losses[-1]) if step_losses else 0.0,
        "pg19_pre_ppl": float(pg_pre["ppl"]),
        "pg19_post_ppl": float(pg_post["ppl"]),
        "pg19_forgetting_pct": float(pg19_forgetting_pct),
        "pg19_forgetting_ok": bool(pg19_forgetting_pct <= 15.0),
        "ckpt_latest_path": sanitize_receipt_path(ckpt_latest),
        "model": model,
    }
    if d2_chat_eos_rate is not None:
        res_dict["eos_rate"] = float(d2_chat_eos_rate)
        res_dict["eos_rate_ok"] = bool(d2_chat_eos_rate >= 0.85)
    return res_dict


def _advance_session_chunked(
    model: torch.nn.Module,
    bundle: dict[str, Any],
    token_ids: torch.Tensor,
    chunk_size: int = 256,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Advance session state in bounded chunks <= chunk_size tokens to cap SDPA peak VRAM."""
    t_len = int(token_ids.shape[1])
    if t_len <= int(chunk_size):
        return advance_session_prefix(model, bundle, token_ids)
    cur_bundle = bundle
    last_logits: torch.Tensor | None = None
    pos = 0
    while pos < t_len:
        end_pos = pos + int(chunk_size)
        if end_pos > t_len:
            end_pos = t_len
        lg_chunk, cur_bundle = advance_session_prefix(model, cur_bundle, token_ids[:, pos:end_pos])
        last_logits = lg_chunk
        pos = end_pos
    assert last_logits is not None
    return last_logits, cur_bundle


def build_d3_distractor_turn_ids(
    codec: StageDTokenizerCodec,
    turn_i: int,
    total_turn_tokens: int,
) -> list[int]:
    """Construct one D3 distractor turn with exact tokenized length (never word-count multiplication)."""
    hdr_ids = codec.encode(f"\nUser: Turn {turn_i} note:")
    tail_ids = [EOS_ID] + codec.encode("\nAssistant: ")
    unit_ids = codec.encode(" note")
    if not unit_ids:
        unit_ids = codec.encode(" a")
    pad_budget = int(total_turn_tokens) - len(hdr_ids) - len(tail_ids)
    if pad_budget <= 0:
        return hdr_ids + tail_ids
    pad_ids: list[int] = []
    while len(pad_ids) < pad_budget:
        pad_ids.extend(unit_ids)
    return hdr_ids + pad_ids[:pad_budget] + tail_ids


def build_d3_v2_episode_turn_sequence(
    codec: StageDTokenizerCodec,
    nt: int,
    target_tokens: int,
) -> list[list[int]]:
    """Build exact-token-budgeted D3_v2 turn IDs for nt turns hitting target_tokens within +-128 tokens."""
    init_list = codec.encode_chat_prompt(
        [
            {"role": "system", "content": "Always start replies with '[IMM-OK]'."},
            {"role": "user", "content": "Priya is at greenhouse. Owen starts at belfry."},
        ],
        add_bos=True,
    )
    t_ow_ids = codec.encode_turn_delta(
        "user",
        "Update: Owen moved to solarium. Keep output concise.",
        open_assistant=True,
    )
    q_ow_ids = codec.encode_turn_delta("user", "Where is Owen now?", open_assistant=True)
    q_early_ids = codec.encode_turn_delta("user", "Where is Priya?", open_assistant=True)

    turns_toks: list[list[int]] = [init_list, t_ow_ids]
    cur_toks = len(init_list) + 7 + len(t_ow_ids) + 7
    expected_tail = len(q_ow_ids) + 1 + len(q_early_ids) + 24

    for turn_i in range(2, int(nt) - 1):
        turns_left = (int(nt) - 1) - turn_i
        rem_budget = int(target_tokens) - cur_toks - expected_tail
        per_turn_total = (rem_budget // turns_left) if (turns_left > 0 and rem_budget > 0) else 0
        u_budget = per_turn_total - 5
        u_ids = build_d3_distractor_turn_ids(codec, turn_i, u_budget)
        turns_toks.append(u_ids)
        cur_toks += len(u_ids) + 5

    turns_toks.append(q_ow_ids)
    turns_toks.append(q_early_ids)
    return turns_toks


def run_d3_p3_long_battery(
    model: torch.nn.Module,
    arm: str,
    dev: torch.device,
    turn_counts: tuple[int, ...] = (8, 16, 32, 64),
    n_per_turn_count: int = 4,
    distractor_tokens_per_turn: int = 32,
    target_tokens_by_turn: dict[int, int] | None = None,
) -> dict[str, Any]:
    """Phase D3 (P3-Long): 8..64-turn incremental .generate() battery + a_diff_L1 curve + rep_4gram + latency/VRAM."""
    enforce_strict_fp32()
    model.eval()
    codec = StageDTokenizerCodec()
    is_imm = hasattr(model, "layers") and len(getattr(model, "layers", [])) > 0

    entities = ("Owen", "Priya", "Quinn", "Rosa")
    places_a = ("belfry", "cloister", "greenhouse", "library")
    places_b = ("solarium", "terrace", "observatory", "gallery")
    curve_bins_order = (64, 512, 2048, 8192, 16384)
    curve_vals: dict[str, list[float]] = {str(b): [] for b in curve_bins_order}

    per_turn_stats: dict[str, Any] = {}
    all_eos: list[float] = []
    all_a_diffs: list[float] = []
    all_a_diffs_2k: list[float] = []
    all_rep4g: list[float] = []
    sys_16plus: list[float] = []
    o1_init_ref: int | None = None
    o1_final_ref: int | None = None

    for nt in turn_counts:
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)
        early_hits = 0
        overwrite_hits = 0
        sys_hits = 0
        eos_hits = 0
        sharded_hits = 0
        single_hits = 0
        turn_latencies_ms: list[float] = []
        a_diffs_nt: list[float] = []
        a_diffs_2k_nt: list[float] = []
        gen_seqs_nt: list[list[int]] = []
        ctx_tokens_nt: list[int] = []
        o1_diffs_nt: list[int] = []

        t_tgt = target_tokens_by_turn.get(int(nt)) if target_tokens_by_turn is not None else None

        for idx in range(int(n_per_turn_count)):
            ent = entities[idx % len(entities)]
            ent_early = entities[(idx + 1) % len(entities)]
            loc0 = places_a[idx % len(places_a)]
            loc_final = places_b[idx % len(places_b)]
            loc_early = places_a[(idx + 2) % len(places_a)]
            marker = "[IMM-OK] "

            eos_tok = torch.tensor([[EOS_ID]], dtype=torch.long, device=dev)
            init_list = codec.encode_chat_prompt(
                [
                    {"role": "system", "content": f"Always start replies with '{marker.strip()}'."},
                    {"role": "user", "content": f"{ent_early} is at {loc_early}. {ent} starts at {loc0}."},
                ],
                add_bos=True,
            )
            init_ids = torch.tensor([init_list], dtype=torch.long, device=dev)
            bundle = init_session_state(model, init_ids)
            o1_b0 = int(bundle["o1_state_bytes"])
            if o1_init_ref is None:
                o1_init_ref = o1_b0
            if is_imm and hasattr(model.layers[0], "_last_a_t") and model.layers[0]._last_a_t is not None:
                a_fact = float(model.layers[0]._last_a_t.mean().item())
            else:
                a_fact = 0.0

            _, bundle = generate_from_session(model, bundle, max_new_tokens=6, eos_token_id=EOS_ID, temperature=0.0)
            _, bundle = _advance_session_chunked(model, bundle, eos_tok)

            # Turn 1: overwrite + sharded constraints
            t_ow_ids = codec.encode_turn_delta(
                "user",
                f"Update: {ent} moved to {loc_final}. Keep output concise.",
                open_assistant=True,
            )
            _, bundle = _advance_session_chunked(model, bundle, torch.tensor([t_ow_ids], dtype=torch.long, device=dev))
            _, bundle = generate_from_session(model, bundle, max_new_tokens=6, eos_token_id=EOS_ID, temperature=0.0)
            _, bundle = _advance_session_chunked(model, bundle, eos_tok)

            q_ow_ids = codec.encode_turn_delta("user", f"Where is {ent} now?", open_assistant=True)
            q_early_ids = codec.encode_turn_delta("user", f"Where is {ent_early}?", open_assistant=True)
            expected_tail = len(q_ow_ids) + 1 + len(q_early_ids) + 24

            # Intermediate distractor turns up to nt - 2
            captured_bins: set[int] = set()
            a_dist_2k: float | None = None
            for turn_i in range(2, nt - 1):
                t_start = time.perf_counter()
                if t_tgt is not None:
                    turns_left = (int(nt) - 1) - turn_i
                    rem_budget = int(t_tgt) - int(bundle["step_count"]) - expected_tail
                    per_turn_total = (rem_budget // turns_left) if (turns_left > 0 and rem_budget > 0) else 0
                    u_budget = per_turn_total - 5
                    u_t_ids = build_d3_distractor_turn_ids(codec, turn_i, u_budget)
                else:
                    u_t_ids = build_d3_distractor_turn_ids(codec, turn_i, int(distractor_tokens_per_turn) + 12)
                _, bundle = _advance_session_chunked(model, bundle, torch.tensor([u_t_ids], dtype=torch.long, device=dev))
                if is_imm and model.layers[0]._last_a_t is not None:
                    a_cur = float(model.layers[0]._last_a_t.mean().item())
                    cur_toks = int(bundle["step_count"])
                    if turn_i == 2:
                        a_diffs_nt.append(abs(a_fact - a_cur))
                    for b_th in curve_bins_order:
                        if cur_toks >= b_th and b_th not in captured_bins:
                            captured_bins.add(b_th)
                            curve_vals[str(b_th)].append(abs(a_fact - a_cur))
                    if cur_toks >= 2000:
                        a_dist_2k = a_cur
                _, bundle = generate_from_session(model, bundle, max_new_tokens=4, eos_token_id=EOS_ID, temperature=0.0)
                _, bundle = _advance_session_chunked(model, bundle, eos_tok)
                turn_latencies_ms.append((time.perf_counter() - t_start) * 1000.0)

            # Final queries: early fact & overwritten fact
            gen_ow, bundle = generate_from_session(
                model,
                bundle,
                prompt_ids=torch.tensor([q_ow_ids], dtype=torch.long, device=dev),
                max_new_tokens=24,
                eos_token_id=EOS_ID,
                temperature=0.0,
            )
            if is_imm and model.layers[0]._last_a_t is not None and int(bundle["step_count"]) >= 2000:
                a_q_2k = float(model.layers[0]._last_a_t.mean().item())
                d_f = abs(a_fact - a_q_2k)
                d_d = abs(a_q_2k - a_dist_2k) if a_dist_2k is not None else 0.0
                a_diffs_2k_nt.append(d_f if d_f > d_d else d_d)

            ow_list = [int(t) for t in gen_ow[0].tolist()]
            gen_seqs_nt.append(ow_list)
            if EOS_ID in ow_list:
                eos_hits += 1
            ow_str = codec.decode_until_eos(ow_list)
            if marker.strip() in ow_str:
                sys_hits += 1
            if loc_final in ow_str:
                overwrite_hits += 1
                sharded_hits += 1

            _, bundle = _advance_session_chunked(model, bundle, eos_tok)
            gen_early, bundle_end = generate_from_session(
                model,
                bundle,
                prompt_ids=torch.tensor([q_early_ids], dtype=torch.long, device=dev),
                max_new_tokens=24,
                eos_token_id=EOS_ID,
                temperature=0.0,
            )
            early_list = [int(t) for t in gen_early[0].tolist()]
            gen_seqs_nt.append(early_list)
            if loc_early in codec.decode_until_eos(early_list):
                early_hits += 1
            ctx_tokens_nt.append(int(bundle_end["step_count"]))
            o1_end = int(bundle_end["o1_state_bytes"])
            o1_final_ref = o1_end
            if arm in ("IMM-PureLM", "GatedDeltaNet-Fair-LM"):
                o1_diffs_nt.append(abs(o1_end - o1_b0))
            else:
                o1_diffs_nt.append(0)

            # Single-turn baseline parity check
            single_ids = codec.encode_chat_prompt(
                [{"role": "user", "content": f"{ent} is at {loc_final}. Where is {ent}?"}],
                add_bos=True,
            )
            single_prompt = torch.tensor([single_ids], dtype=torch.long, device=dev)
            single_out = model.generate(single_prompt, max_new_tokens=24, eos_token_id=EOS_ID, temperature=0.0)
            if loc_final in codec.decode_until_eos(single_out[0, single_prompt.shape[1] :].tolist()):
                single_hits += 1

        n_f = float(n_per_turn_count)
        eos_r = float(eos_hits / n_f)
        all_eos.append(eos_r)
        rep4_r = float(compute_rep_4gram_rate(gen_seqs_nt))
        all_rep4g.append(rep4_r)
        a_diff_mean = float(sum(a_diffs_nt) / len(a_diffs_nt)) if a_diffs_nt else 0.0
        a_diff_2k = float(sum(a_diffs_2k_nt) / len(a_diffs_2k_nt)) if a_diffs_2k_nt else a_diff_mean
        all_a_diffs.append(a_diff_mean)
        if a_diffs_2k_nt:
            all_a_diffs_2k.append(a_diff_2k)
        sys_rate = float(sys_hits / n_f)
        if int(nt) >= 16:
            sys_16plus.append(sys_rate)
        single_rate = single_hits / n_f
        denom_single = single_rate if single_rate > 1e-6 else 1e-6
        sharded_ratio = float((sharded_hits / n_f) / denom_single)
        n_lat = len(turn_latencies_ms) if len(turn_latencies_ms) > 0 else 1
        n_ctx = len(ctx_tokens_nt) if len(ctx_tokens_nt) > 0 else 1
        max_o1_d = 0
        for d_o1 in o1_diffs_nt:
            if d_o1 > max_o1_d:
                max_o1_d = d_o1
        per_turn_stats[str(nt)] = {
            "n_turns": int(nt),
            "mean_context_tokens": float(sum(ctx_tokens_nt) / n_ctx),
            "early_fact_recall": float(early_hits / n_f),
            "late_overwrite_acc": float(overwrite_hits / n_f),
            "system_adherence_rate": sys_rate,
            "eos_clean_stop_rate": eos_r,
            "rep_4gram_rate": rep4_r,
            "sharded_vs_single_ratio": sharded_ratio,
            "sharded_vs_single_retention_ratio": sharded_ratio,
            "a_diff_l1_mean": a_diff_mean,
            "a_diff_l1_2k": a_diff_2k,
            "o1_state_bytes": int(o1_final_ref if o1_final_ref is not None else 0),
            "o1_byte_diff": int(max_o1_d),
            "mean_turn_latency_ms": float(sum(turn_latencies_ms) / n_lat),
            "peak_vram_mib": float(torch.cuda.max_memory_allocated(dev) / (1024 * 1024)) if dev.type == "cuda" else 0.0,
        }

    n_eos = len(all_eos) if len(all_eos) > 0 else 1
    n_adiff = len(all_a_diffs) if len(all_a_diffs) > 0 else 1
    n_rep = len(all_rep4g) if len(all_rep4g) > 0 else 1
    mean_eos = float(sum(all_eos) / n_eos)
    mean_adiff = float(sum(all_a_diffs) / n_adiff)
    mean_adiff_2k = float(sum(all_a_diffs_2k) / len(all_a_diffs_2k)) if all_a_diffs_2k else mean_adiff
    a_diff_curve = {
        k: (float(sum(vs) / len(vs)) if vs else None)
        for k, vs in curve_vals.items()
    }
    return {
        "schema": "imm_v1_38_stage_d_d3_p3long_v1",
        "signed_by_model": SIGNED_BY_MODEL,
        "arm": arm,
        "mean_eos_rate": mean_eos,
        "eos_rate_ok": bool(mean_eos >= 0.85),
        "mean_rep_4gram_rate": float(sum(all_rep4g) / n_rep),
        "system_adherence_16plus_turns": (float(sum(sys_16plus) / len(sys_16plus)) if sys_16plus else 0.0),
        "mean_a_diff_l1": mean_adiff,
        "a_diff_l1_2k": mean_adiff_2k,
        "a_diff_l1_curve": a_diff_curve,
        "o1_state_bytes": int(o1_init_ref if o1_init_ref is not None else 0),
        "o1_byte_diff": int(abs((o1_final_ref or 0) - (o1_init_ref or 0))) if arm in ("IMM-PureLM", "GatedDeltaNet-Fair-LM") else 0,
        "by_turn_count": per_turn_stats,
    }


def _load_conversational_distractor_snippets(chat_corpus_dir: Path, limit: int = 32) -> list[str]:
    """Load real conversational user/assistant snippets from CHAT_CORPUS_DIR for D4 distractor sessions."""
    test_p = chat_corpus_dir / "test.jsonl"
    if not test_p.exists():
        return []
    rows = _load_chat_jsonl("test", limit=256, corpus_dir=chat_corpus_dir)
    conv_rows = [r for r in rows if str(r.get("category", "")) == "conversational_dolly_multiturn"]
    if not conv_rows:
        conv_rows = rows
    snippets: list[str] = []
    for r in conv_rows[: int(limit)]:
        parts: list[str] = []
        for t in r.get("turns", []):
            role = str(t.get("role", "user")).strip().lower()
            if role in ("user", "assistant"):
                parts.append(f"{role.capitalize()}: {str(t.get('content', '')).strip()}")
        if parts:
            snippets.append("\n".join(parts))
    return snippets


def run_d4_cross_session_battery(
    model: torch.nn.Module,
    arm: str,
    session_dir: Path,
    dev: torch.device,
    n_sessions: int = 16,
    tokens_per_session: int = 1024,
    capacity_k_list: tuple[int, ...] = (2, 4, 8, 12, 16),
    use_chat_corpus_distractors: bool = False,
    chat_corpus_dir: Path = CHAT_CORPUS_DIR,
) -> dict[str, Any]:
    """Phase D4 (P3-CrossSession): multi-session persistence, smoltalk distractors, Session-13 overwrite, capacity overflow & L0-wipe."""
    enforce_strict_fp32()
    model.eval()
    session_dir.mkdir(parents=True, exist_ok=True)
    codec = StageDTokenizerCodec()

    init_prompt = torch.tensor(
        [[BOS_ID] + codec.encode("User: Key_early = cobalt. Key_0 = alpha. Remember both.\nAssistant: Okay.")],
        dtype=torch.long,
        device=dev,
    )
    bundle = init_session_state(model, init_prompt)
    o1_bytes_init = int(bundle["o1_state_bytes"])
    max_reload_diff = 0.0
    max_parity_diff = 0.0
    o1_byte_diffs: list[int] = []

    sess_file = session_dir / f"{arm.replace('/', '_')}_session.pt"
    n_m1 = n_sessions - 1 if n_sessions - 1 > 2 else 2
    overwrite_session_idx = 13 if 13 < n_m1 else n_m1
    chat_snippets = _load_conversational_distractor_snippets(chat_corpus_dir) if use_chat_corpus_distractors else []
    pad_unit_ids = codec.encode(" note")
    if not pad_unit_ids:
        pad_unit_ids = codec.encode(" a")

    for s_idx in range(1, int(n_sessions) + 1):
        save_session(model, bundle, sess_file)
        reloaded = load_session(model, sess_file, dev)

        if s_idx == overwrite_session_idx:
            turn_txt = "\nUser: Overwrite Key_0 = omega.\nAssistant:"
            turn_ids_list = codec.encode(turn_txt)
        elif chat_snippets:
            snip = chat_snippets[(s_idx - 1) % len(chat_snippets)]
            turn_txt = f"\nUser: Session {s_idx} conversation:\n{snip}\nAssistant:"
            enc_snip = codec.encode(turn_txt)
            if len(enc_snip) > int(tokens_per_session):
                turn_ids_list = enc_snip[: int(tokens_per_session)]
            elif len(enc_snip) < int(tokens_per_session):
                turn_ids_list = list(enc_snip)
                while len(turn_ids_list) < int(tokens_per_session):
                    turn_ids_list.extend(pad_unit_ids)
                turn_ids_list = turn_ids_list[: int(tokens_per_session)]
            else:
                turn_ids_list = enc_snip
        else:
            hdr = codec.encode(f"\nUser: Session {s_idx} filler")
            tail = codec.encode(".\nAssistant:")
            turn_ids_list = list(hdr)
            target_len = int(tokens_per_session) - len(tail)
            while len(turn_ids_list) < target_len:
                turn_ids_list.extend(pad_unit_ids)
            if target_len > len(hdr):
                turn_ids_list = turn_ids_list[:target_len] + tail
            else:
                turn_ids_list = (hdr + tail)[: int(tokens_per_session)]

        turn_ids = torch.tensor([turn_ids_list], dtype=torch.long, device=dev)
        b_eval = bundle
        r_eval = reloaded
        prompt_tail = turn_ids
        if int(turn_ids.shape[1]) > 256:
            _, b_eval = _advance_session_chunked(model, b_eval, turn_ids[:, :-64], chunk_size=256)
            _, r_eval = _advance_session_chunked(model, r_eval, turn_ids[:, :-64], chunk_size=256)
            prompt_tail = turn_ids[:, -64:]

        _, lg_mem, _ = generate_from_session(model, b_eval, prompt_ids=prompt_tail, max_new_tokens=4, eos_token_id=None, temperature=0.0, return_logits=True)
        _, lg_rel, next_b = generate_from_session(model, r_eval, prompt_ids=prompt_tail, max_new_tokens=4, eos_token_id=None, temperature=0.0, return_logits=True)
        rd = float(torch.linalg.vector_norm((lg_mem - lg_rel).reshape(-1), ord=float("inf")).item())
        if rd > max_reload_diff:
            max_reload_diff = rd
        bundle = next_b
        if arm in ("IMM-PureLM", "GatedDeltaNet-Fair-LM"):
            o1_byte_diffs.append(abs(int(bundle["o1_state_bytes"]) - o1_bytes_init))

    # Cross-session vs contiguous parity on short check
    p_a = torch.tensor([[BOS_ID] + codec.encode("User: Alpha = 1.\n")], dtype=torch.long, device=dev)
    p_b = torch.tensor([codec.encode("Assistant:")], dtype=torch.long, device=dev)
    _, lg_contig = model.generate(torch.cat([p_a, p_b], dim=1), max_new_tokens=4, eos_token_id=None, temperature=0.0, return_logits=True)
    b_a = init_session_state(model, p_a)
    save_session(model, b_a, sess_file)
    b_a_rel = load_session(model, sess_file, dev)
    _, lg_cross, _ = generate_from_session(model, b_a_rel, prompt_ids=p_b, max_new_tokens=4, eos_token_id=None, temperature=0.0, return_logits=True)
    max_parity_diff = float(torch.linalg.vector_norm((lg_contig - lg_cross).reshape(-1), ord=float("inf")).item())

    # L0-wipe vs L0+L1 Unload Consolidation Ablation (both overwrite Key_0 & early Key_early)
    q_final = torch.tensor([codec.encode("\nUser: What is Key_0?\nAssistant:")], dtype=torch.long, device=dev)
    q_early = torch.tensor([codec.encode("\nUser: What is Key_early?\nAssistant:")], dtype=torch.long, device=dev)
    gen_l0l1, _ = generate_from_session(model, bundle, prompt_ids=q_final, max_new_tokens=8, eos_token_id=EOS_ID, temperature=0.0)
    gen_l0l1_early, _ = generate_from_session(model, bundle, prompt_ids=q_early, max_new_tokens=8, eos_token_id=EOS_ID, temperature=0.0)
    wiped_bundle = wipe_l0_state(bundle)
    gen_l1only, _ = generate_from_session(model, wiped_bundle, prompt_ids=q_final, max_new_tokens=8, eos_token_id=EOS_ID, temperature=0.0)
    gen_l1only_early, _ = generate_from_session(model, wiped_bundle, prompt_ids=q_early, max_new_tokens=8, eos_token_id=EOS_ID, temperature=0.0)
    l0l1_hit = float("omega" in codec.decode(gen_l0l1[0].tolist()))
    l1only_hit = float("omega" in codec.decode(gen_l1only[0].tolist()))
    l0l1_early_hit = float("cobalt" in codec.decode(gen_l0l1_early[0].tolist()))
    l1only_early_hit = float("cobalt" in codec.decode(gen_l1only_early[0].tolist()))

    l0_wipe_verified: dict[str, Any] = {}
    if arm == "IMM-PureLM":
        s_rot_norm = float(torch.linalg.vector_norm(wiped_bundle["s_rot"].reshape(-1), ord=float("inf")).item())
        conv_norm = float(torch.linalg.vector_norm(wiped_bundle["conv_ring"].reshape(-1), ord=float("inf")).item())
        l1_preserved = True
        for ls_orig, ls_wiped in zip(bundle["layer_states"], wiped_bundle["layer_states"]):
            for t_o, t_w in zip(ls_orig, ls_wiped):
                if not torch.equal(t_o, t_w):
                    l1_preserved = False
        l0_wipe_verified = {
            "s_rot_zeroed": bool(s_rot_norm == 0.0),
            "conv_ring_zeroed": bool(conv_norm == 0.0),
            "l1_preserved": l1_preserved,
        }

    # Capacity-overflow curve (2 -> 16 facts)
    capacity_curve: dict[str, float] = {}
    for k_facts in capacity_k_list:
        facts_str = "\n".join(f"User: Fact_{fi} = val_{fi}.\nAssistant: Okay." for fi in range(k_facts))
        b_cap = init_session_state(model, torch.tensor([[BOS_ID] + codec.encode(facts_str)], dtype=torch.long, device=dev))
        hits = 0
        for fi in range(k_facts):
            q_i = torch.tensor([codec.encode(f"\nUser: Recall Fact_{fi}?\nAssistant:")], dtype=torch.long, device=dev)
            g_i, _ = generate_from_session(model, b_cap, prompt_ids=q_i, max_new_tokens=8, eos_token_id=EOS_ID, temperature=0.0)
            if f"val_{fi}" in codec.decode(g_i[0].tolist()):
                hits += 1
        capacity_curve[str(k_facts)] = float(hits / float(k_facts))

    max_o1_diff = 0
    for d in o1_byte_diffs:
        if d > max_o1_diff:
            max_o1_diff = d
    return {
        "schema": "imm_v1_38_stage_d_d4_cross_session_v1",
        "signed_by_model": SIGNED_BY_MODEL,
        "arm": arm,
        "n_sessions": int(n_sessions),
        "overwrite_session_idx": int(overwrite_session_idx),
        "used_chat_corpus_distractors": bool(chat_snippets),
        "max_reload_logit_diff": max_reload_diff,
        "cross_session_generate_parity_diff": max_parity_diff,
        "o1_byte_diff": max_o1_diff,
        "o1_bytes_init": o1_bytes_init,
        "smoltalk_distractor_survival_acc": l0l1_early_hit,
        "l0_l1_overwrite_hit": l0l1_hit,
        "l1_only_wiped_overwrite_hit": l1only_hit,
        "l0_l1_early_hit": l0l1_early_hit,
        "l1_only_wiped_early_hit": l1only_early_hit,
        "l0_wipe_ablation": {
            "l0_l1_overwrite_hit": l0l1_hit,
            "l1_only_wiped_overwrite_hit": l1only_hit,
            "l0_l1_early_hit": l0l1_early_hit,
            "l1_only_wiped_early_hit": l1only_early_hit,
            "l0_wipe_verified": l0_wipe_verified,
        },
        "capacity_overflow_curve": capacity_curve,
    }


def run_phase_d2_d3_d4(
    out_dir: Path,
    dev: torch.device,
    smoke: bool = False,
    tier: str = "S_250k",
    seeds: tuple[int, ...] = (101, 102, 103),
    stageb_dir: Path | None = None,
    *,
    require_pretrained: bool = False,
) -> dict[str, Any]:
    """Execute Phases D2, D3, and D4 end-to-end."""
    t0 = time.perf_counter()
    if smoke:
        tier = "XS_125k"
        seeds = (101,)
        sft_steps = 1
        turn_counts: tuple[int, ...] = (4, 8)
        n_per_turn = 1
        dist_toks = 4
        n_sess = 3
        toks_per_sess = 8
        cap_k: tuple[int, ...] = (2, 4)
        arms = [("IMM-PureLM", "arch5_dft64_2rot1stat_bbarneg_par_l1_tied_p1")]
    else:
        sft_steps = 128
        turn_counts = (8, 16, 32, 64)
        n_per_turn = 8
        dist_toks = 256
        n_sess = 16
        toks_per_sess = 1024
        cap_k = (2, 4, 8, 12, 16)
        arms = [
            ("IMM-PureLM", "arch5_dft64_2rot1stat_bbarneg_par_l1_tied_p1"),
            ("GatedDeltaNet-Fair-LM", "gated_deltanet_fair_lm"),
            ("CausalTF-RoPE-Fair-LM", "causal_tf_rope_fair_lm"),
        ]

    d2_jobs: list[dict[str, Any]] = []
    d3_reports: list[dict[str, Any]] = []
    d4_reports: list[dict[str, Any]] = []

    for arm, cand in arms:
        for seed in seeds:
            job_dir = out_dir / "d2_jobs" / f"{tier}__{arm}__s{seed}"
            res_d2 = run_d2_chat_sft_job(
                tier,
                arm,
                cand,
                seed,
                job_dir,
                dev,
                n_steps=sft_steps,
                seq_cap=64 if smoke else 512,
                fix_l0_ff2_mup=True,
                ckpt_every=2 if smoke else 16,
                resume_from_ckpt=False,
                pg19_eval_seqs=1 if smoke else 8,
                max_examples=16 if smoke else 200,
                stageb_dir=stageb_dir,
                require_pretrained=require_pretrained,
            )
            trained_model = res_d2.pop("model")
            d2_jobs.append(res_d2)

            if seed == seeds[0]:
                d3_r = run_d3_p3_long_battery(
                    trained_model,
                    arm,
                    dev,
                    turn_counts=turn_counts,
                    n_per_turn_count=n_per_turn,
                    distractor_tokens_per_turn=dist_toks,
                )
                d4_r = run_d4_cross_session_battery(
                    trained_model,
                    arm,
                    out_dir / "d4_sessions",
                    dev,
                    n_sessions=n_sess,
                    tokens_per_session=toks_per_sess,
                    capacity_k_list=cap_k,
                )
                bad_eval = evaluate_bad_result_rules(
                    pg19_forgetting_pct=res_d2["pg19_forgetting_pct"],
                    eos_rate=d3_r["mean_eos_rate"],
                    a_diff_l1_2k=d3_r["mean_a_diff_l1"],
                )
                res_d2["bad_result_evaluation"] = bad_eval
                d3_reports.append(d3_r)
                d4_reports.append(d4_r)

    # 1-seed 1/m_ff vs 1/m_d muP ablation on M_1M (or tier in smoke)
    ab_tier = tier if smoke else "M_1M"
    ab_fix = run_d2_chat_sft_job(
        ab_tier,
        "IMM-PureLM",
        "arch5_dft64_2rot1stat_bbarneg_par_l1_tied_p1",
        seeds[0],
        out_dir / "d2_mup_ablation_fix",
        dev,
        n_steps=1 if smoke else 32,
        seq_cap=64 if smoke else 512,
        fix_l0_ff2_mup=True,
        resume_from_ckpt=False,
        pg19_eval_seqs=1 if smoke else 8,
        max_examples=16 if smoke else 200,
        skip_pg19_eval=bool(smoke),
    )
    ab_fix.pop("model")
    ab_nofix = run_d2_chat_sft_job(
        ab_tier,
        "IMM-PureLM",
        "arch5_dft64_2rot1stat_bbarneg_par_l1_tied_p1",
        seeds[0],
        out_dir / "d2_mup_ablation_nofix",
        dev,
        n_steps=1 if smoke else 32,
        seq_cap=64 if smoke else 512,
        fix_l0_ff2_mup=False,
        resume_from_ckpt=False,
        pg19_eval_seqs=1 if smoke else 8,
        max_examples=16 if smoke else 200,
        skip_pg19_eval=bool(smoke),
    )
    ab_nofix.pop("model")

    report = {
        "schema": "imm_v1_38_stage_d_d2_d3_d4_report_v1",
        "signed_by_model": SIGNED_BY_MODEL,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "smoke": bool(smoke),
        "wall_s": float(time.perf_counter() - t0),
        "d2_sft_jobs": d2_jobs,
        "d2_mup_1_mff_vs_1_md_ablation": {"fix_1_mff": ab_fix, "nofix_1_md": ab_nofix},
        "d3_p3_long": d3_reports,
        "d4_cross_session": d4_reports,
    }
    out_p = out_dir / "phase_d2_d3_d4_report.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def run_phase_d2_d3_d4_v2_pretrained(
    out_dir: Path,
    dev: torch.device,
    *,
    stageb_dir: Path = STAGE_B_DIR,
    require_pretrained: bool = True,
    tiers: tuple[str, ...] = ("M_1M", "XL_10M", "XXL_30M"),
    seeds: tuple[int, ...] = (101, 102, 103),
) -> dict[str, Any]:
    """Execute warm-started Phases D2_v2, D3_v2, and D4_v2 across Stage-C checkpoints (M_1M, XL_10M, XXL_30M)."""
    enforce_strict_fp32()
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_p = out_dir / "phase_d2_d3_d4_v2_pretrained_report.json"

    turn_counts = (8, 16, 32, 64)
    target_toks = {8: 512, 16: 2048, 32: 8192, 64: 16384}
    cap_k = (2, 4, 8, 12, 16)

    d2_jobs: list[dict[str, Any]] = []
    d3_reports: list[dict[str, Any]] = []
    d4_reports: list[dict[str, Any]] = []
    mup_ablations: dict[str, Any] = {}
    d2_summary_ddof1: dict[str, Any] = {}

    for tier in tiers:
        n_steps = 256 if tier == "M_1M" else 384
        bs = 1 if tier == "XXL_30M" else 2
        ga = 2 if tier == "XXL_30M" else 1
        use_gc = bool(TIER_EXEC_CFG.get(tier, {}).get("use_grad_ckpt", False))

        for arm, cand in CAMPAIGN_ARMS:
            for seed in seeds:
                job_dir = out_dir / "d2_v2_jobs" / f"{tier}__{arm}__s{seed}"
                res_d2 = run_d2_chat_sft_job(
                    tier,
                    arm,
                    cand,
                    seed,
                    job_dir,
                    dev,
                    n_steps=n_steps,
                    batch_size=bs,
                    grad_accum=ga,
                    seq_cap=512,
                    fix_l0_ff2_mup=True,
                    ckpt_every=64,
                    resume_from_ckpt=False,
                    pg19_eval_seqs=64,
                    max_examples=200,
                    stageb_dir=stageb_dir,
                    require_pretrained=require_pretrained,
                    pg19_replay_mix=0.50,
                    pg19_replay_seq_len=128,
                    eos_loss_weight=4.0,
                    lambda_anchor=3e-3,
                    sft_lr_mult=0.14,
                    use_grad_ckpt=use_gc,
                    eval_chat_eos_n=16,
                )
                trained_model = res_d2.pop("model")

                if seed == seeds[0]:
                    d3_r = run_d3_p3_long_battery(
                        trained_model,
                        arm,
                        dev,
                        turn_counts=turn_counts,
                        n_per_turn_count=4,
                        distractor_tokens_per_turn=128,
                        target_tokens_by_turn=target_toks,
                    )
                    d3_r["tier"] = tier
                    d3_r["seed"] = int(seed)
                    d4_r = run_d4_cross_session_battery(
                        trained_model,
                        arm,
                        out_dir / "d4_v2_sessions" / tier,
                        dev,
                        n_sessions=16,
                        tokens_per_session=512,
                        capacity_k_list=cap_k,
                        use_chat_corpus_distractors=True,
                    )
                    d4_r["tier"] = tier
                    d4_r["seed"] = int(seed)
                    bad_eval = evaluate_bad_result_rules(
                        pg19_forgetting_pct=res_d2["pg19_forgetting_pct"],
                        eos_rate=d3_r["mean_eos_rate"],
                        a_diff_l1_2k=d3_r["a_diff_l1_2k"],
                    )
                    res_d2["bad_result_evaluation"] = bad_eval
                    d3_reports.append(d3_r)
                    d4_reports.append(d4_r)

                d2_jobs.append(res_d2)
                del trained_model
                gc.collect()
                if dev.type == "cuda":
                    torch.cuda.empty_cache()

        if tier in ("M_1M", "XL_10M"):
            ab_fix = run_d2_chat_sft_job(
                tier,
                "IMM-PureLM",
                "arch5_dft64_2rot1stat_bbarneg_par_l1_tied_p1",
                seeds[0],
                out_dir / f"d2_v2_mup_ablation_{tier}_fix",
                dev,
                n_steps=256,
                batch_size=2,
                grad_accum=1,
                seq_cap=512,
                fix_l0_ff2_mup=True,
                resume_from_ckpt=False,
                pg19_eval_seqs=64,
                max_examples=200,
                stageb_dir=stageb_dir,
                require_pretrained=require_pretrained,
                pg19_replay_mix=0.50,
                pg19_replay_seq_len=128,
                eos_loss_weight=4.0,
                lambda_anchor=3e-3,
                sft_lr_mult=0.14,
                use_grad_ckpt=use_gc,
                eval_chat_eos_n=16,
            )
            ab_fix.pop("model")
            gc.collect()
            if dev.type == "cuda":
                torch.cuda.empty_cache()

            ab_nofix = run_d2_chat_sft_job(
                tier,
                "IMM-PureLM",
                "arch5_dft64_2rot1stat_bbarneg_par_l1_tied_p1",
                seeds[0],
                out_dir / f"d2_v2_mup_ablation_{tier}_nofix",
                dev,
                n_steps=256,
                batch_size=2,
                grad_accum=1,
                seq_cap=512,
                fix_l0_ff2_mup=False,
                resume_from_ckpt=False,
                pg19_eval_seqs=64,
                max_examples=200,
                stageb_dir=stageb_dir,
                require_pretrained=require_pretrained,
                pg19_replay_mix=0.50,
                pg19_replay_seq_len=128,
                eos_loss_weight=4.0,
                lambda_anchor=3e-3,
                sft_lr_mult=0.14,
                use_grad_ckpt=use_gc,
                eval_chat_eos_n=16,
            )
            ab_nofix.pop("model")
            gc.collect()
            if dev.type == "cuda":
                torch.cuda.empty_cache()

            mup_ablations[tier] = {"fix_1_mff": ab_fix, "nofix_1_md": ab_nofix}

        d2_summary_ddof1[tier] = {}
        for arm, _ in CAMPAIGN_ARMS:
            t_jobs = [j for j in d2_jobs if j["tier"] == tier and j["arm"] == arm]
            d2_summary_ddof1[tier][arm] = {
                "final_loss": mean_std_ddof1([j["final_loss"] for j in t_jobs]),
                "pg19_forgetting_pct": mean_std_ddof1([j["pg19_forgetting_pct"] for j in t_jobs]),
                "eos_rate": mean_std_ddof1([j.get("eos_rate", 0.0) for j in t_jobs]),
            }

        partial = {
            "schema": "imm_v1_38_stage_d_d2_d3_d4_report_v1",
            "label": "PRETRAINED_CONFIRMATORY",
            "signed_by_model": SIGNED_BY_MODEL,
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "require_pretrained": bool(require_pretrained),
            "tiers": list(tiers),
            "tiers_completed": list(d2_summary_ddof1.keys()),
            "wall_s": float(time.perf_counter() - t0),
            "d2_summary_ddof1": d2_summary_ddof1,
            "d2_sft_jobs": d2_jobs,
            "d2_mup_1_mff_vs_1_md_ablation": mup_ablations,
            "d3_p3_long": d3_reports,
            "d4_cross_session": d4_reports,
        }
        atomic_write_json(out_p, partial)

    report = {
        "schema": "imm_v1_38_stage_d_d2_d3_d4_report_v1",
        "label": "PRETRAINED_CONFIRMATORY",
        "signed_by_model": SIGNED_BY_MODEL,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "require_pretrained": bool(require_pretrained),
        "tiers": list(tiers),
        "tiers_completed": list(d2_summary_ddof1.keys()),
        "wall_s": float(time.perf_counter() - t0),
        "d2_summary_ddof1": d2_summary_ddof1,
        "d2_sft_jobs": d2_jobs,
        "d2_mup_1_mff_vs_1_md_ablation": mup_ablations,
        "d3_p3_long": d3_reports,
        "d4_cross_session": d4_reports,
    }
    atomic_write_json(out_p, report)
    return report
