"""Phases D2, D3, D4: Chat SFT + Atomic Resume + P3-Long + P3-CrossSession Persistence."""

from __future__ import annotations

import copy
from datetime import datetime, timezone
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
from imm_v1_38_precursor.run_multiday_pure_lm_campaign import PG19_CORPUS_DIR, _eval_pg19_split, _load_pg19_memmaps
from imm_v1_38_precursor.telemetry_1_38 import mean_std_ddof1
from imm_v1_38_stage_d import SIGNED_BY_MODEL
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
    encoded: list[tuple[torch.Tensor, torch.Tensor]] = []
    ordered = [r for r in rows if int(r.get("n_tokens", 0)) <= int(seq_cap)]
    if not ordered:
        ordered = sorted(rows, key=lambda r: int(r.get("n_tokens", 999999)))
    for row in ordered:
        enc = codec.encode_chat_turns(row["turns"])
        full_ids = enc["full_ids"]
        full_mask = enc["assistant_only_loss_mask"]
        if len(full_ids) <= seq_cap:
            ids, mask = full_ids, full_mask
        else:
            # Slice window covering the final assistant answer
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
    seq_cap: int = 512,
    fix_l0_ff2_mup: bool = True,
    ckpt_every: int = 8,
    stop_after_step: int | None = None,
    resume_from_ckpt: bool = True,
    pg19_eval_seqs: int = 8,
    max_examples: int = 200,
    skip_pg19_eval: bool = False,
) -> dict[str, Any]:
    """Phase D2: Long-context-safe Chat SFT with assistant-only loss mask & atomic rolling resume."""
    enforce_strict_fp32()
    configure_determinism(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    codec = StageDTokenizerCodec()
    pg_mms = None if skip_pg19_eval else _load_pg19_memmaps(PG19_CORPUS_DIR)

    tr_rows = _load_chat_jsonl("train", limit=(64 if skip_pg19_eval else 800))
    tr_data = _prepare_chat_tensors(tr_rows, codec, seq_cap=seq_cap, max_examples=max_examples)
    model = build_v138_model(candidate, tier_name=tier, device=dev)
    lr_base = float(V138_TIERS[tier]["lr_base"]) * 0.5
    opt = build_stage_d_optimizer(model, lr_base=lr_base, weight_decay=0.01, fix_l0_ff2_mup=fix_l0_ff2_mup)
    is_imm = hasattr(model, "layers") and len(getattr(model, "layers", [])) > 0

    if skip_pg19_eval:
        pg_pre = {"ppl": 1.0}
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
    for step_idx in range(start_step, int(n_steps)):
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

        opt.zero_grad(set_to_none=True)
        lg, _ = model.forward_lm(inp)
        pred = lg[:, :-1, :].reshape(-1, lg.shape[-1])
        tgt = inp[:, 1:].reshape(-1)
        m_flat = mask[:, 1:].reshape(-1) & (tgt != PAD_ID)
        loss = F.cross_entropy(pred[m_flat], tgt[m_flat])
        if is_imm:
            loss = loss + compute_aux_mse_v136(model, 0.15, 0.0) + compute_beta_sparsity_loss_v136(model)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step_losses.append(float(loss.item()))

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

    model.eval()
    if skip_pg19_eval:
        pg_post = {"ppl": 1.0}
    else:
        pg_post = _eval_pg19_split(model, pg_mms["val"], seq_len=64, n_seqs=pg19_eval_seqs, batch_size=2, seed_offset=seed * 17, dev=dev)
    pg19_forgetting_pct = 100.0 * (float(pg_post["ppl"]) - float(pg_pre["ppl"])) / (float(pg_pre["ppl"]) + 1e-8)

    return {
        "schema": "imm_v1_38_stage_d_d2_job_v1",
        "signed_by_model": SIGNED_BY_MODEL,
        "tier": tier,
        "arm": arm,
        "seed": int(seed),
        "fix_l0_ff2_mup": bool(fix_l0_ff2_mup),
        "steps_done": len(step_losses),
        "step_losses": step_losses,
        "final_loss": float(step_losses[-1]) if step_losses else 0.0,
        "pg19_pre_ppl": float(pg_pre["ppl"]),
        "pg19_post_ppl": float(pg_post["ppl"]),
        "pg19_forgetting_pct": float(pg19_forgetting_pct),
        "ckpt_latest_path": str(ckpt_latest),
        "model": model,
    }


def run_d3_p3_long_battery(
    model: torch.nn.Module,
    arm: str,
    dev: torch.device,
    turn_counts: tuple[int, ...] = (8, 16, 32, 64),
    n_per_turn_count: int = 4,
    distractor_tokens_per_turn: int = 32,
) -> dict[str, Any]:
    """Phase D3 (P3-Long): 8..64-turn incremental .generate() battery + a_diff_L1 + latency/VRAM curve."""
    enforce_strict_fp32()
    model.eval()
    codec = StageDTokenizerCodec()
    is_imm = isinstance(model, type(model)) and hasattr(model, "layers") and len(getattr(model, "layers", [])) > 0

    entities = ("Owen", "Priya", "Quinn", "Rosa")
    places_a = ("belfry", "cloister", "greenhouse", "library")
    places_b = ("solarium", "terrace", "observatory", "gallery")

    per_turn_stats: dict[str, Any] = {}
    all_eos: list[float] = []
    all_a_diffs: list[float] = []

    for nt in turn_counts:
        early_hits = 0
        overwrite_hits = 0
        sys_hits = 0
        eos_hits = 0
        sharded_hits = 0
        single_hits = 0
        turn_latencies_ms: list[float] = []
        a_diffs_nt: list[float] = []

        for idx in range(int(n_per_turn_count)):
            ent = entities[idx % len(entities)]
            ent_early = entities[(idx + 1) % len(entities)]
            loc0 = places_a[idx % len(places_a)]
            loc_final = places_b[idx % len(places_b)]
            loc_early = places_a[(idx + 2) % len(places_a)]
            marker = "[IMM-OK] "

            sys_txt = f"System: Always start replies with '{marker.strip()}'.\n"
            t0_txt = f"User: {ent_early} is at {loc_early}. {ent} starts at {loc0}.\nAssistant:"
            init_ids = torch.tensor([BOS_ID] + codec.encode(sys_txt + t0_txt), dtype=torch.long, device=dev).unsqueeze(0)
            bundle = init_session_state(model, init_ids)
            if is_imm and hasattr(model.layers[0], "_last_a_t") and model.layers[0]._last_a_t is not None:
                a_fact = float(model.layers[0]._last_a_t.mean().item())
            else:
                a_fact = 0.0

            _, _, bundle = generate_from_session(model, bundle, max_new_tokens=6, eos_token_id=EOS_ID, temperature=0.0, return_logits=True)

            # Turn 1: overwrite + sharded constraints
            t_ow = f"\nUser: Update: {ent} moved to {loc_final}. Keep output concise.\nAssistant:"
            _, bundle = advance_session_prefix(model, bundle, torch.tensor([codec.encode(t_ow)], dtype=torch.long, device=dev))
            _, _, bundle = generate_from_session(model, bundle, max_new_tokens=6, eos_token_id=EOS_ID, temperature=0.0, return_logits=True)

            # Intermediate distractor turns up to nt - 2
            pad_txt = " ".join(["archive"] * (distractor_tokens_per_turn // 2))
            for turn_i in range(2, nt - 1):
                t_start = time.perf_counter()
                u_t = f"\nUser: Turn {turn_i} note: {pad_txt}.\nAssistant:"
                _, bundle = advance_session_prefix(model, bundle, torch.tensor([codec.encode(u_t)], dtype=torch.long, device=dev))
                if turn_i == 2 and is_imm and model.layers[0]._last_a_t is not None:
                    a_dist = float(model.layers[0]._last_a_t.mean().item())
                    a_diffs_nt.append(abs(a_fact - a_dist))
                _, _, bundle = generate_from_session(model, bundle, max_new_tokens=4, eos_token_id=EOS_ID, temperature=0.0, return_logits=True)
                turn_latencies_ms.append((time.perf_counter() - t_start) * 1000.0)

            # Final queries: early fact & overwritten fact
            q_ow = f"\nUser: Where is {ent} now?\nAssistant:"
            gen_ow, bundle = generate_from_session(
                model,
                bundle,
                prompt_ids=torch.tensor([codec.encode(q_ow)], dtype=torch.long, device=dev),
                max_new_tokens=12,
                eos_token_id=EOS_ID,
                temperature=0.0,
            )
            ow_list = gen_ow[0].tolist()
            if EOS_ID in ow_list:
                eos_hits += 1
            ow_str = codec.decode(ow_list)
            if marker.strip() in ow_str:
                sys_hits += 1
            if loc_final in ow_str:
                overwrite_hits += 1
                sharded_hits += 1

            q_early = f"\nUser: Where is {ent_early}?\nAssistant:"
            gen_early, _ = generate_from_session(
                model,
                bundle,
                prompt_ids=torch.tensor([codec.encode(q_early)], dtype=torch.long, device=dev),
                max_new_tokens=12,
                eos_token_id=EOS_ID,
                temperature=0.0,
            )
            if loc_early in codec.decode(gen_early[0].tolist()):
                early_hits += 1

            # Single-turn baseline parity check
            single_prompt = torch.tensor(
                [[BOS_ID] + codec.encode(f"User: {ent} is at {loc_final}. Where is {ent}?\nAssistant:")],
                dtype=torch.long,
                device=dev,
            )
            single_out = model.generate(single_prompt, max_new_tokens=12, eos_token_id=EOS_ID, temperature=0.0)
            if loc_final in codec.decode(single_out[0, single_prompt.shape[1] :].tolist()):
                single_hits += 1

        n_f = float(n_per_turn_count)
        eos_r = float(eos_hits / n_f)
        all_eos.append(eos_r)
        a_diff_mean = float(sum(a_diffs_nt) / len(a_diffs_nt)) if a_diffs_nt else 0.0
        all_a_diffs.append(a_diff_mean)
        single_rate = single_hits / n_f
        denom_single = single_rate if single_rate > 1e-6 else 1e-6
        n_lat = len(turn_latencies_ms) if len(turn_latencies_ms) > 0 else 1
        per_turn_stats[str(nt)] = {
            "n_turns": int(nt),
            "early_fact_recall": float(early_hits / n_f),
            "late_overwrite_acc": float(overwrite_hits / n_f),
            "system_adherence_rate": float(sys_hits / n_f),
            "eos_clean_stop_rate": eos_r,
            "sharded_vs_single_ratio": float((sharded_hits / n_f) / denom_single),
            "a_diff_l1_mean": a_diff_mean,
            "mean_turn_latency_ms": float(sum(turn_latencies_ms) / n_lat),
            "peak_vram_mib": float(torch.cuda.max_memory_allocated(dev) / (1024 * 1024)) if dev.type == "cuda" else 0.0,
        }

    n_eos = len(all_eos) if len(all_eos) > 0 else 1
    n_adiff = len(all_a_diffs) if len(all_a_diffs) > 0 else 1
    return {
        "schema": "imm_v1_38_stage_d_d3_p3long_v1",
        "signed_by_model": SIGNED_BY_MODEL,
        "arm": arm,
        "mean_eos_rate": float(sum(all_eos) / n_eos),
        "mean_a_diff_l1": float(sum(all_a_diffs) / n_adiff),
        "by_turn_count": per_turn_stats,
    }


def run_d4_cross_session_battery(
    model: torch.nn.Module,
    arm: str,
    session_dir: Path,
    dev: torch.device,
    n_sessions: int = 16,
    tokens_per_session: int = 1024,
    capacity_k_list: tuple[int, ...] = (2, 4, 8, 12, 16),
) -> dict[str, Any]:
    """Phase D4 (P3-CrossSession): multi-session persistence, Session-13 overwrite, capacity overflow & L0-wipe."""
    enforce_strict_fp32()
    model.eval()
    session_dir.mkdir(parents=True, exist_ok=True)
    codec = StageDTokenizerCodec()

    init_prompt = torch.tensor([[BOS_ID] + codec.encode("User: Key_0 = alpha. Remember this.\nAssistant: Okay.")], dtype=torch.long, device=dev)
    bundle = init_session_state(model, init_prompt)
    o1_bytes_init = int(bundle["o1_state_bytes"])
    max_reload_diff = 0.0
    max_parity_diff = 0.0
    o1_byte_diffs: list[int] = []

    sess_file = session_dir / f"{arm.replace('/', '_')}_session.pt"
    n_m1 = n_sessions - 1 if n_sessions - 1 > 2 else 2
    overwrite_session_idx = 13 if 13 < n_m1 else n_m1
    n_fill = tokens_per_session // 2 if tokens_per_session // 2 > 4 else 4
    filler_txt = " ".join(["manuscript"] * n_fill)

    for s_idx in range(1, int(n_sessions) + 1):
        save_session(model, bundle, sess_file)
        reloaded = load_session(model, sess_file, dev)

        if s_idx == overwrite_session_idx:
            turn_txt = "\nUser: Overwrite Key_0 = omega.\nAssistant:"
        else:
            turn_txt = f"\nUser: Session {s_idx} filler {filler_txt}.\nAssistant:"
        turn_ids = torch.tensor([codec.encode(turn_txt)], dtype=torch.long, device=dev)

        _, lg_mem, _ = generate_from_session(model, bundle, prompt_ids=turn_ids, max_new_tokens=4, eos_token_id=None, temperature=0.0, return_logits=True)
        _, lg_rel, next_b = generate_from_session(model, reloaded, prompt_ids=turn_ids, max_new_tokens=4, eos_token_id=None, temperature=0.0, return_logits=True)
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

    # L0-wipe vs L0+L1 probe
    q_final = torch.tensor([codec.encode("\nUser: What is Key_0?\nAssistant:")], dtype=torch.long, device=dev)
    gen_l0l1, _ = generate_from_session(model, bundle, prompt_ids=q_final, max_new_tokens=8, eos_token_id=EOS_ID, temperature=0.0)
    wiped_bundle = wipe_l0_state(bundle)
    gen_l1only, _ = generate_from_session(model, wiped_bundle, prompt_ids=q_final, max_new_tokens=8, eos_token_id=EOS_ID, temperature=0.0)
    l0l1_hit = float("omega" in codec.decode(gen_l0l1[0].tolist()))
    l1only_hit = float("omega" in codec.decode(gen_l1only[0].tolist()))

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
        "max_reload_logit_diff": max_reload_diff,
        "cross_session_generate_parity_diff": max_parity_diff,
        "o1_byte_diff": max_o1_diff,
        "o1_bytes_init": o1_bytes_init,
        "l0_l1_overwrite_hit": l0l1_hit,
        "l1_only_wiped_overwrite_hit": l1only_hit,
        "capacity_overflow_curve": capacity_curve,
    }


def run_phase_d2_d3_d4(
    out_dir: Path,
    dev: torch.device,
    smoke: bool = False,
    tier: str = "S_250k",
    seeds: tuple[int, ...] = (101, 102, 103),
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
