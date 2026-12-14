"""Stage 1.38 Precursor Suite (P1..P4): Token-Level Lag, Causality, Stateful Gen, and PG-19 Scaling."""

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
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

from imm_v1_11_1_stress.stats_utils import configure_determinism, device_report, set_device
from imm_v1_19_ext.datasets_1_19 import BOS_ID, DEFAULT_DATASET_DIR, EOS_ID, PAD_ID, ROOMS, SEP_ID
from imm_v1_20_bwd.datasets_1_20 import DEFAULT_PG19_DISTRACTORS_PATH
from imm_v1_36_scaling.micro_pools_1_36 import (
    _build_warmup_cosine_scheduler,
    compute_aux_mse_v136,
    compute_beta_sparsity_loss_v136,
)
from imm_v1_38_precursor.models_1_38 import (
    V138_TIERS,
    active_non_emb_params,
    apply_vram_fraction_from_env,
    build_v138_model,
    build_v138_optimizer,
    check_ast_zero_scaffold_v138_models,
    enforce_strict_fp32,
)
from imm_v1_38_precursor.telemetry_1_38 import (
    benchmark_prefill_decode_latency,
    compute_rep_4gram_rate,
    extract_imm_layer_diagnostics_lm,
    mean_std_ddof1,
    measure_o1_state_bytes,
    probe_grad_rms_lm,
    summarize_calibrated_metrics,
)

enforce_strict_fp32()

SIGNED_BY_MODEL = "Gemini 4 Hydrogen High (gemini-4-hydrogen-tiered-high)"
INVARIANTS_PATH = (
    Path(__file__).resolve().parent.parent.parent
    / "public"
    / "data"
    / "v1_38_precursor"
    / "IMMUTABLE_PRECURSOR_INVARIANTS.json"
)
ACTORS: tuple[str, ...] = ("Mary", "John", "Sandra", "Daniel")
VERBS: tuple[str, ...] = ("went", "moved", "travelled", "journeyed")


def load_invariants() -> tuple[dict[str, Any], str]:
    raw = INVARIANTS_PATH.read_bytes()
    return json.loads(raw.decode("utf-8")), hashlib.sha256(raw).hexdigest()


def _load_tokenizer_and_pg19() -> tuple[Tokenizer, dict[str, Any], list[int]]:
    tok = Tokenizer.from_file(str(DEFAULT_DATASET_DIR / "tokenizer_1_19.json"))
    pg19 = json.loads(DEFAULT_PG19_DISTRACTORS_PATH.read_text(encoding="utf-8"))
    room_space_ids: list[int] = []
    for r in ROOMS:
        ids = tok.encode(" " + r).ids
        assert len(ids) == 1, f"Expected single token for ' {r}', got {ids}"
        room_space_ids.append(int(ids[0]))
    return tok, pg19, room_space_ids


# ---------------------------------------------------------------------------
# P1: Token-Level Lag & Block-Seam Probe
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class P1Example:
    input_ids: tuple[int, ...]
    t_target: int
    lag_d: int
    phase: int
    is_single_block_lt16: bool


def _build_p1_dataset(
    lags_d: list[int],
    phases: list[int],
    seed: int,
    n_per_pair: int,
    n_single_block_lt16: int,
) -> list[P1Example]:
    rng = np.random.default_rng(int(seed))
    val_lo, val_hi = 32, 64  # 32 value tokens
    cue_base = 10  # 10..19 for 10 lags
    examples: list[P1Example] = []

    for lag_idx, d in enumerate(lags_d):
        cue_tok = cue_base + lag_idx
        for ph in phases:
            for k in range(n_per_pair):
                blk_base = 32 if (k % 2 == 0) else 48
                t_target = blk_base + int(ph)
                seq = [BOS_ID] + [int(x) for x in rng.integers(val_lo, val_hi, size=t_target)]
                if d == 1:
                    seq[t_target - 2] = cue_tok
                    v = int(rng.integers(val_lo, val_hi))
                    seq[t_target - 1] = v
                    seq[t_target] = v
                else:
                    seq[t_target - 1] = cue_tok
                    seq[t_target] = seq[t_target - d]
                examples.append(
                    P1Example(
                        input_ids=tuple(seq),
                        t_target=t_target,
                        lag_d=int(d),
                        phase=int(ph),
                        is_single_block_lt16=False,
                    )
                )

    lt16_specs = [
        (14, 14, [1, 2, 4, 6, 9, 12]),
        (7, 7, [1, 2, 4, 6]),
        (13, 13, [1, 2, 4, 6, 9]),
    ]
    for idx in range(n_single_block_lt16):
        t_target, _ph, valid_lags = lt16_specs[idx % len(lt16_specs)]
        d = valid_lags[idx % len(valid_lags)]
        lag_idx = lags_d.index(d)
        cue_tok = cue_base + lag_idx
        seq = [BOS_ID] + [int(x) for x in rng.integers(val_lo, val_hi, size=t_target)]
        if d == 1:
            seq[t_target - 2] = cue_tok
            v = int(rng.integers(val_lo, val_hi))
            seq[t_target - 1] = v
            seq[t_target] = v
        else:
            seq[t_target - 1] = cue_tok
            seq[t_target] = seq[t_target - d]
        assert len(seq) < 16
        examples.append(
            P1Example(
                input_ids=tuple(seq),
                t_target=t_target,
                lag_d=int(d),
                phase=int(t_target % 16),
                is_single_block_lt16=True,
            )
        )
    return examples


def _collate_p1(batch: list[P1Example], dev: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    max_len = max(len(e.input_ids) for e in batch)
    arr = np.full((len(batch), max_len), PAD_ID, dtype=np.int64)
    t_pos = np.zeros((len(batch),), dtype=np.int64)
    tgt = np.zeros((len(batch),), dtype=np.int64)
    for i, e in enumerate(batch):
        arr[i, : len(e.input_ids)] = e.input_ids
        t_pos[i] = e.t_target - 1
        tgt[i] = e.input_ids[e.t_target]
    return (
        torch.from_numpy(arr).to(dev),
        torch.from_numpy(t_pos).to(dev),
        torch.from_numpy(tgt).to(dev),
    )


def run_p1_seed(candidate: str, seed: int, inv: dict[str, Any], dev: torch.device) -> dict[str, Any]:
    cfg = inv["gates"]["P1"]
    lags_d = [int(d) for d in cfg["lags_d"]]
    phases = [int(p) for p in cfg["block_phases_mod16"]]
    configure_determinism(int(seed) + 100)
    enforce_strict_fp32()

    model = build_v138_model(candidate, tier_name=str(cfg["tier"]), device=dev)
    tr_exs = _build_p1_dataset(lags_d, phases, seed=seed * 101 + 1, n_per_pair=24, n_single_block_lt16=240)
    va_exs = _build_p1_dataset(lags_d, phases, seed=seed * 101 + 999, n_per_pair=10, n_single_block_lt16=60)

    epochs = 12
    batch_size = 64
    lr_base = float(V138_TIERS[str(cfg["tier"])]["lr_base"])
    opt = build_v138_optimizer(model, lr_base=lr_base, weight_decay=0.01)
    steps_per_ep = (len(tr_exs) + batch_size - 1) // batch_size
    sched = _build_warmup_cosine_scheduler(opt, total_steps=epochs * steps_per_ep, warmup_frac=0.05, min_lr_ratio=0.1)

    t0 = time.perf_counter()
    rng = np.random.default_rng(int(seed) * 1009 + 7)
    is_imm = hasattr(model, "layers") and len(getattr(model, "layers", [])) > 0

    for _ep in range(epochs):
        model.train()
        perm = rng.permutation(len(tr_exs))
        for off in range(0, len(tr_exs), batch_size):
            batch = [tr_exs[int(idx)] for idx in perm[off : off + batch_size]]
            inp, t_pos, tgt = _collate_p1(batch, dev)
            opt.zero_grad(set_to_none=True)
            logits, _ = model.forward_lm(inp)
            b_idx = torch.arange(len(batch), device=dev)
            pred_lg = logits[b_idx, t_pos, :]
            loss = F.cross_entropy(pred_lg, tgt)
            if is_imm:
                loss = loss + compute_aux_mse_v136(model, 0.15, 0.0) + compute_beta_sparsity_loss_v136(model)
            assert torch.isfinite(loss).all()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

    train_wall_s = float(time.perf_counter() - t0)
    model.eval()
    all_lg: list[np.ndarray] = []
    all_tgt: list[int] = []
    with torch.no_grad():
        for off in range(0, len(va_exs), batch_size):
            batch = va_exs[off : off + batch_size]
            inp, t_pos, tgt = _collate_p1(batch, dev)
            logits, _ = model.forward_lm(inp)
            b_idx = torch.arange(len(batch), device=dev)
            pred_lg = logits[b_idx, t_pos, :]
            all_lg.append(pred_lg.cpu().numpy())
            all_tgt.extend(int(x) for x in tgt.cpu().tolist())

    lg_arr = np.concatenate(all_lg, axis=0)
    tgt_arr = np.asarray(all_tgt, dtype=np.int64)
    preds = lg_arr.argmax(axis=-1)
    cal_m = summarize_calibrated_metrics(lg_arr, tgt_arr)

    mx = lg_arr.max(axis=-1, keepdims=True)
    log_z = mx[:, 0] + np.log(np.exp(lg_arr - mx).sum(axis=-1))
    sample_nll = log_z - lg_arr[np.arange(len(tgt_arr)), tgt_arr]

    lag_acc_by_d: dict[str, float] = {}
    for d in lags_d:
        idxs = [i for i, e in enumerate(va_exs) if e.lag_d == d]
        lag_acc_by_d[str(d)] = float((preds[idxs] == tgt_arr[idxs]).mean())

    acc_by_phase: dict[str, float] = {}
    nll_by_phase: dict[str, float] = {}
    for ph in phases:
        idxs = [i for i, e in enumerate(va_exs) if (not e.is_single_block_lt16) and e.phase == ph]
        acc_by_phase[str(ph)] = float((preds[idxs] == tgt_arr[idxs]).mean())
        nll_by_phase[str(ph)] = float(sample_nll[idxs].mean())

    lt16_idxs = [i for i, e in enumerate(va_exs) if e.is_single_block_lt16]
    lt16_acc = float((preds[lt16_idxs] == tgt_arr[lt16_idxs]).mean())
    lt16_nll = float(sample_nll[lt16_idxs].mean())

    seam_nll = float(np.mean([nll_by_phase["0"], nll_by_phase["1"]]))
    interior_nll = float(np.mean([nll_by_phase["7"], nll_by_phase["14"], nll_by_phase["15"]]))
    seam_nll_ratio = float(seam_nll / (interior_nll if interior_nll > 1e-6 else 1e-6))
    phase_nll_vals = list(nll_by_phase.values())
    phase_max_over_min_nll = float(max(phase_nll_vals) / max(min(phase_nll_vals), 1e-6))

    min_lag_acc = float(min(lag_acc_by_d.values()))
    passed = (min_lag_acc >= float(cfg["min_acc_every_lag"])) and (seam_nll_ratio <= float(cfg["max_seam_nll_ratio"]))

    return {
        "seed": int(seed),
        "tier": str(cfg["tier"]),
        "params": active_non_emb_params(model),
        "train_wall_s": train_wall_s,
        "acc": cal_m["acc"],
        "nll": cal_m["nll"],
        "cal_nll": cal_m["cal_nll"],
        "ece_15": cal_m["ece_15"],
        "t_star": cal_m["t_star"],
        "lag_acc_by_d": lag_acc_by_d,
        "min_lag_acc": min_lag_acc,
        "acc_by_phase": acc_by_phase,
        "nll_by_phase": nll_by_phase,
        "single_block_lt16_acc": lt16_acc,
        "single_block_lt16_nll": lt16_nll,
        "seam_nll_ratio": seam_nll_ratio,
        "phase_max_over_min_nll": phase_max_over_min_nll,
        "passed": bool(passed),
    }


# ---------------------------------------------------------------------------
# P2: Causality, .generate() Equivalence & O(1) State Probe
# ---------------------------------------------------------------------------

def _eval_p2_once(candidate: str, seed: int, inv: dict[str, Any], dev: torch.device) -> dict[str, Any]:
    cfg = inv["gates"]["P2"]
    t_cuts = [int(t) for t in cfg["t_cuts"]]
    rollover_toks = int(cfg["generate_rollover_tokens"])
    configure_determinism(int(seed) + 200)
    enforce_strict_fp32()

    model = build_v138_model(candidate, tier_name=str(cfg["tier"]), device=dev)
    model.eval()

    # 1. Causality / future_token_peek_max across all t_cuts
    seq_len = max(max(t_cuts) + 17, 64)
    gen = torch.Generator(device=dev).manual_seed(int(seed) * 313 + 5)
    base_ids = torch.randint(4, 2000, (4, seq_len), device=dev, generator=gen, dtype=torch.long)
    future_token_peek_max = 0.0
    with torch.no_grad():
        lg_orig, _ = model.forward_lm(base_ids)
        for tc in t_cuts:
            pert = base_ids.clone()
            pert[:, tc:] = torch.randint(4, 2000, (4, seq_len - tc), device=dev, generator=gen, dtype=torch.long)
            lg_pert, _ = model.forward_lm(pert)
            diff = float((lg_orig[:, :tc, :] - lg_pert[:, :tc, :]).abs().amax().item())
            if diff > future_token_peek_max:
                future_token_peek_max = diff

    # 2. .generate() vs parallel forward_lm equivalence across 64 tokens (4 block rollovers)
    # Test both block-aligned (len=16) and unaligned (len=11) prompts
    gen_vs_par_diffs: list[float] = []
    sample_gen_logits: list[torch.Tensor] = []
    with torch.no_grad():
        for p_len in (16, 11):
            prompt = base_ids[:2, :p_len]
            gen_ids, gen_logits = model.generate(
                prompt,
                max_new_tokens=rollover_toks,
                eos_token_id=None,
                temperature=0.0,
                return_logits=True,
            )
            par_logits, _ = model.forward_lm(gen_ids)
            par_slice = par_logits[:, p_len - 1 : p_len - 1 + rollover_toks, :]
            d_max = float((gen_logits - par_slice).abs().amax().item())
            gen_vs_par_diffs.append(d_max)
            sample_gen_logits.append(gen_logits)

    gen_vs_parallel_max_logit_diff = float(max(gen_vs_par_diffs))

    # 3. O(1) state bytes at len_a=16 vs len_b=4096
    o1_info = measure_o1_state_bytes(model, dev, len_a=int(cfg["o1_len_a"]), len_b=int(cfg["o1_len_b"]))

    # 4. Latency benchmark
    lat = benchmark_prefill_decode_latency(model, base_ids[:4, :64], gen_tokens=rollover_toks, dev=dev)

    return {
        "params": active_non_emb_params(model),
        "future_token_peek_max": future_token_peek_max,
        "gen_vs_parallel_max_logit_diff": gen_vs_parallel_max_logit_diff,
        "gen_vs_parallel_by_prompt_len": {"16": gen_vs_par_diffs[0], "11": gen_vs_par_diffs[1]},
        **o1_info,
        **lat,
        "_sig_tensor": sample_gen_logits[1].cpu(),
    }


def run_p2_seed(candidate: str, seed: int, inv: dict[str, Any], dev: torch.device) -> dict[str, Any]:
    cfg = inv["gates"]["P2"]
    r1 = _eval_p2_once(candidate, seed, inv, dev)
    r2 = _eval_p2_once(candidate, seed, inv, dev)
    repeat_diff = float((r1.pop("_sig_tensor") - r2.pop("_sig_tensor")).abs().amax().item())
    passed = (
        (r1["future_token_peek_max"] <= float(cfg["max_future_token_peek"]))
        and (r1["gen_vs_parallel_max_logit_diff"] <= float(cfg["max_gen_vs_parallel_logit_diff"]))
        and (r1["o1_byte_diff"] <= int(cfg["max_o1_byte_diff"]))
        and (repeat_diff <= float(cfg["max_repeat_diff"]))
    )
    return {
        "seed": int(seed),
        "tier": str(cfg["tier"]),
        **r1,
        "future_peek_max": r1["future_token_peek_max"],
        "repeat_diff": repeat_diff,
        "passed": bool(passed),
    }


# ---------------------------------------------------------------------------
# P3: Synthetic Multi-Turn Stateful Generation & Memory Utilization Probe
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class P3Episode:
    full_ids: tuple[int, ...]
    prompt_ids: tuple[int, ...]
    answer_ids: tuple[int, ...]
    ans_tok_mask: tuple[bool, ...]
    target_room: str
    target_room_idx: int
    recency_room_idx: int
    fact_block_mask: tuple[bool, ...]
    dist_block_mask: tuple[bool, ...]
    fact_tok_mask: tuple[bool, ...]
    dist_tok_mask: tuple[bool, ...]
    fact_end_tok_mask: tuple[bool, ...]


def _build_p3_split(
    n_items: int,
    turns: int,
    max_tokens: int,
    tok: Tokenizer,
    pg19_sents: list[str],
    seed: int,
) -> list[P3Episode]:
    assert turns == 8, f"Spec-aligned P3 requires turns=8, got {turns}"
    rng = np.random.default_rng(int(seed))
    pg_enc = [e.ids for e in tok.encode_batch(pg19_sents)]
    user_first_ids = tok.encode("User: ").ids
    user_next_ids = tok.encode("\nUser: ").ids
    asst_prefix_ids = tok.encode("\nAssistant:").ids
    ack_ids = tok.encode(" Okay.").ids + [EOS_ID]
    space_tok = tok.encode(" ").ids

    episodes: list[P3Episode] = []
    for _ in range(n_items):
        q_actor = ACTORS[int(rng.integers(0, len(ACTORS)))]
        other_actors = [a for a in ACTORS if a != q_actor]
        other1 = other_actors[int(rng.integers(0, len(other_actors)))]
        other2_pool = [a for a in other_actors if a != other1]
        other2 = other2_pool[int(rng.integers(0, len(other2_pool)))]

        actor_loc: dict[str, str] = {}
        last_mentioned_room = ROOMS[0]
        raw_ids: list[int] = [BOS_ID]
        tok_kinds: list[int] = [0]  # 0=role/special/recall, 1=fact, 2=PG-19 chitchat/distractor
        ans_tok_mask_list: list[bool] = [False]
        fact_end_indices: set[int] = set()

        def _append_turn_user_prefix(turn_idx: int) -> None:
            p_ids = user_first_ids if turn_idx == 0 else user_next_ids
            raw_ids.extend(p_ids)
            tok_kinds.extend([0] * len(p_ids))
            ans_tok_mask_list.extend([False] * len(p_ids))

        def _append_fact_sent(actor: str, room: str, leading_space: bool = False) -> None:
            nonlocal last_mentioned_room
            verb = VERBS[int(rng.integers(0, len(VERBS)))]
            actor_loc[actor] = room
            last_mentioned_room = room
            sent = f"{actor} {verb} to the {room}."
            f_ids = tok.encode((" " + sent) if leading_space else sent).ids
            raw_ids.extend(f_ids)
            tok_kinds.extend([1] * len(f_ids))
            ans_tok_mask_list.extend([False] * len(f_ids))
            fact_end_indices.add(len(tok_kinds) - 1)

        def _append_pg19_snippet(max_pg_tok: int, leading_space: bool = False) -> None:
            d_idx = int(rng.integers(0, len(pg_enc)))
            raw_pg = pg_enc[d_idx]
            if len(raw_pg) > max_pg_tok:
                cut = max_pg_tok
                for idx_c in range(max_pg_tok, 7, -1):
                    t_str = tok.id_to_token(int(raw_pg[idx_c])) or ""
                    if t_str.startswith("\u0120"):
                        cut = idx_c
                        break
                d_ids = list(raw_pg[:cut])
            else:
                d_ids = list(raw_pg)
            if leading_space:
                d_ids = space_tok + d_ids
            raw_ids.extend(d_ids)
            tok_kinds.extend([2] * len(d_ids))
            ans_tok_mask_list.extend([False] * len(d_ids))

        def _append_asst_reply(reply_ids: list[int]) -> None:
            raw_ids.extend(asst_prefix_ids)
            tok_kinds.extend([0] * len(asst_prefix_ids))
            ans_tok_mask_list.extend([False] * len(asst_prefix_ids))
            raw_ids.extend(reply_ids)
            tok_kinds.extend([0] * len(reply_ids))
            ans_tok_mask_list.extend([True] * len(reply_ids))

        # Mix 2 or 3 mid-dialogue assistant recall turns across Turns 0..6,
        # guaranteeing q_actor's latest fact update is at turn <= 4 (>= 3 turns before Turn 7)
        # with both PG-19 chitchat and other-actor updates between it and Turn 7.
        n_mid_recall = int(rng.integers(2, 4))  # 2 or 3
        r_q0 = ROOMS[int(rng.integers(0, len(ROOMS)))]
        r_q1_pool = [r for r in ROOMS if r != r_q0]
        r_q1 = r_q1_pool[int(rng.integers(0, len(r_q1_pool)))]
        r_o1 = ROOMS[int(rng.integers(0, len(ROOMS)))]
        r_o2 = ROOMS[int(rng.integers(0, len(ROOMS)))]

        if n_mid_recall == 2:
            # Turns 0..4: q_actor init, other1 init, recall 1, q_actor overwrite (at t=3), recall 2
            # Turns 5..6: other2 fact update + PG-19 chitchat turn (shuffled order)
            tail_order = ("other_fact", "chitchat") if float(rng.random()) < 0.5 else ("chitchat", "other_fact")
            schedule = ["q_init", "o1_init", "recall_any", "q_overwrite", "recall_o1", tail_order[0], tail_order[1]]
        else:
            # 3 mid-dialogue recalls:
            # t=0: q_init, t=1: recall q, t=2: q_overwrite, t=3: recall q,
            # t=4: o1_init (+ PG-19), t=5: recall o1, t=6: pure PG-19 chitchat
            schedule = ["q_init", "recall_q", "q_overwrite", "recall_q", "o1_init_pg", "recall_o1", "chitchat"]

        for t, kind in enumerate(schedule):
            _append_turn_user_prefix(t)
            if kind == "q_init":
                _append_fact_sent(q_actor, r_q0, leading_space=False)
                if n_mid_recall == 2 and float(rng.random()) < 0.5:
                    _append_pg19_snippet(max_pg_tok=20, leading_space=True)
                _append_asst_reply(ack_ids)
            elif kind == "o1_init":
                _append_fact_sent(other1, r_o1, leading_space=False)
                _append_asst_reply(ack_ids)
            elif kind == "o1_init_pg":
                _append_pg19_snippet(max_pg_tok=22, leading_space=False)
                _append_fact_sent(other1, r_o1, leading_space=True)
                _append_asst_reply(ack_ids)
            elif kind == "q_overwrite":
                _append_fact_sent(q_actor, r_q1, leading_space=False)
                _append_asst_reply(ack_ids)
            elif kind == "other_fact":
                _append_fact_sent(other2, r_o2, leading_space=False)
                _append_asst_reply(ack_ids)
            elif kind == "chitchat":
                _append_pg19_snippet(max_pg_tok=28, leading_space=False)
                _append_asst_reply(ack_ids)
            elif kind == "recall_q":
                q_mid = tok.encode(f"Where is {q_actor}?").ids
                raw_ids.extend(q_mid)
                tok_kinds.extend([0] * len(q_mid))
                ans_tok_mask_list.extend([False] * len(q_mid))
                r_ans = tok.encode(" " + actor_loc[q_actor]).ids + [EOS_ID]
                _append_asst_reply(r_ans)
            elif kind == "recall_o1":
                q_mid = tok.encode(f"Where is {other1}?").ids
                raw_ids.extend(q_mid)
                tok_kinds.extend([0] * len(q_mid))
                ans_tok_mask_list.extend([False] * len(q_mid))
                r_ans = tok.encode(" " + actor_loc[other1]).ids + [EOS_ID]
                _append_asst_reply(r_ans)
            elif kind == "recall_any":
                r_actor = q_actor if float(rng.random()) < 0.5 else other1
                q_mid = tok.encode(f"Where is {r_actor}?").ids
                raw_ids.extend(q_mid)
                tok_kinds.extend([0] * len(q_mid))
                ans_tok_mask_list.extend([False] * len(q_mid))
                r_ans = tok.encode(" " + actor_loc[r_actor]).ids + [EOS_ID]
                _append_asst_reply(r_ans)

        # Turn 7: final query for q_actor
        target_room = actor_loc[q_actor]
        target_room_idx = ROOMS.index(target_room)
        recency_room_idx = ROOMS.index(last_mentioned_room)
        _append_turn_user_prefix(turns - 1)
        q_final_ids = tok.encode(f"Where is {q_actor}?").ids + asst_prefix_ids
        raw_ids.extend(q_final_ids)
        tok_kinds.extend([0] * len(q_final_ids))
        ans_tok_mask_list.extend([False] * len(q_final_ids))

        prompt_ids = list(raw_ids)
        ans_ids = tok.encode(" " + target_room).ids + [EOS_ID]
        full_ids = prompt_ids + ans_ids
        full_ans_mask = ans_tok_mask_list + ([True] * len(ans_ids))
        assert len(full_ids) <= max_tokens, f"len={len(full_ids)} > {max_tokens}"

        # Build 16-token block and token-level diagnostic masks (strictly for post-eval telemetry)
        n_blk = (len(prompt_ids) + 15) // 16
        f_mask: list[bool] = []
        d_mask: list[bool] = []
        for bi in range(n_blk):
            seg = tok_kinds[bi * 16 : (bi + 1) * 16]
            has_f = any(k == 1 for k in seg)
            has_d = any(k == 2 for k in seg)
            f_mask.append(has_f and not has_d)
            d_mask.append(has_d and not has_f)

        f_tok_mask = tuple(k == 1 for k in tok_kinds)
        d_tok_mask = tuple(k == 2 for k in tok_kinds)
        f_end_mask = tuple(idx in fact_end_indices for idx in range(len(prompt_ids)))

        episodes.append(
            P3Episode(
                full_ids=tuple(full_ids),
                prompt_ids=tuple(prompt_ids),
                answer_ids=tuple(ans_ids),
                ans_tok_mask=tuple(full_ans_mask),
                target_room=target_room,
                target_room_idx=target_room_idx,
                recency_room_idx=recency_room_idx,
                fact_block_mask=tuple(f_mask),
                dist_block_mask=tuple(d_mask),
                fact_tok_mask=f_tok_mask,
                dist_tok_mask=d_tok_mask,
                fact_end_tok_mask=f_end_mask,
            )
        )
    return episodes


def _collate_p3_train(
    batch: list[P3Episode], dev: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    max_len = max(len(e.full_ids) for e in batch)
    arr = np.full((len(batch), max_len), PAD_ID, dtype=np.int64)
    ans_mask = np.zeros((len(batch), max_len), dtype=bool)
    non_pad = np.zeros((len(batch), max_len), dtype=bool)
    for i, e in enumerate(batch):
        n = len(e.full_ids)
        arr[i, :n] = e.full_ids
        non_pad[i, :n] = True
        ans_mask[i, :n] = e.ans_tok_mask
    return (
        torch.from_numpy(arr).to(dev),
        torch.from_numpy(ans_mask).to(dev),
        torch.from_numpy(non_pad).to(dev),
    )


def _train_p3_model(
    candidate: str,
    tier_name: str,
    tr_exs: list[P3Episode],
    epochs: int,
    seed: int,
    dev: torch.device,
) -> tuple[torch.nn.Module, float]:
    configure_determinism(int(seed) + 300)
    enforce_strict_fp32()
    model = build_v138_model(candidate, tier_name=tier_name, device=dev)
    lr_base = float(V138_TIERS[tier_name]["lr_base"])
    opt = build_v138_optimizer(model, lr_base=lr_base, weight_decay=0.01)
    batch_size = 8
    steps_per_ep = (len(tr_exs) + batch_size - 1) // batch_size
    sched = _build_warmup_cosine_scheduler(opt, total_steps=epochs * steps_per_ep, warmup_frac=0.05, min_lr_ratio=0.1)
    rng = np.random.default_rng(int(seed) * 2027 + 11)
    is_imm = hasattr(model, "layers") and len(getattr(model, "layers", [])) > 0

    t0 = time.perf_counter()
    for _ep in range(epochs):
        model.train()
        perm = rng.permutation(len(tr_exs))
        for off in range(0, len(tr_exs), batch_size):
            batch = [tr_exs[int(idx)] for idx in perm[off : off + batch_size]]
            inp, ans_mask, _ = _collate_p3_train(batch, dev)
            opt.zero_grad(set_to_none=True)
            logits, _ = model.forward_lm(inp)
            pred = logits[:, :-1, :].reshape(-1, logits.shape[-1])
            tgt = inp[:, 1:].reshape(-1)
            a_m = ans_mask[:, 1:].reshape(-1) & (tgt != PAD_ID)
            loss_ans = F.cross_entropy(pred[a_m], tgt[a_m])
            loss = loss_ans
            if is_imm:
                loss = loss + compute_aux_mse_v136(model, 0.15, 0.0) + compute_beta_sparsity_loss_v136(model)
            assert torch.isfinite(loss).all()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
    return model, float(time.perf_counter() - t0)


@torch.no_grad()
def _eval_p3_generation(
    model: torch.nn.Module,
    va_exs: list[P3Episode],
    tok: Tokenizer,
    room_space_ids: list[int],
    dev: torch.device,
) -> dict[str, Any]:
    model.eval()
    exact_hits = 0
    eos_stops = 0
    room_logits_list: list[np.ndarray] = []
    room_targets: list[int] = []
    room_preds: list[int] = []
    samples: list[dict[str, str]] = []

    for idx, ex in enumerate(va_exs):
        p_t = torch.tensor(ex.prompt_ids, dtype=torch.long, device=dev).unsqueeze(0)
        lg, _ = model.forward_lm(p_t)
        first_lg = lg[0, -1, room_space_ids].cpu().numpy()
        room_logits_list.append(first_lg)
        room_targets.append(ex.target_room_idx)
        room_preds.append(int(np.argmax(first_lg)))

        out_ids = model.generate(p_t, max_new_tokens=16, eos_token_id=EOS_ID, temperature=0.0)
        gen_tail = out_ids[0, len(ex.prompt_ids) :].tolist()
        if EOS_ID in gen_tail:
            eos_stops += 1
            cut = gen_tail.index(EOS_ID)
            ans_toks = gen_tail[:cut]
        else:
            ans_toks = gen_tail
        pred_str = tok.decode(ans_toks).strip()
        if pred_str == ex.target_room:
            exact_hits += 1
        if idx < 4:
            samples.append(
                {
                    "prompt_tail": tok.decode(list(ex.prompt_ids[-32:])).strip(),
                    "target": ex.target_room,
                    "generated": pred_str,
                    "clean_eos": bool(EOS_ID in gen_tail),
                }
            )

    n = len(va_exs)
    return {
        "free_gen_exact_match": float(exact_hits / float(n)),
        "eos_clean_stop_rate": float(eos_stops / float(n)),
        "room_logits": np.stack(room_logits_list, axis=0),
        "room_targets": np.asarray(room_targets, dtype=np.int64),
        "room_preds": room_preds,
        "verbatim_prose_samples": samples,
    }


def run_p3_seed(candidate: str, seed: int, inv: dict[str, Any], dev: torch.device) -> dict[str, Any]:
    cfg = inv["gates"]["P3"]
    tier = str(cfg["tier"])
    tok, pg19, room_space_ids = _load_tokenizer_and_pg19()

    tr_exs = _build_p3_split(
        int(cfg["n_train"]), int(cfg["turns"]), int(cfg["max_tokens"]), tok, pg19["train_sentences"], seed=seed * 503 + 1
    )
    va_exs = _build_p3_split(
        int(cfg["n_val"]), int(cfg["turns"]), int(cfg["max_tokens"]), tok, pg19["val_sentences"], seed=seed * 503 + 999
    )

    cand_mod, train_wall_s = _train_p3_model(candidate, tier, tr_exs, int(cfg["epochs"]), seed=seed, dev=dev)
    memless_mod, memless_wall_s = _train_p3_model(
        "memoryless_single_turn_lm", tier, tr_exs, int(cfg["epochs"]), seed=seed + 17, dev=dev
    )

    cand_eval = _eval_p3_generation(cand_mod, va_exs, tok, room_space_ids, dev)
    mem_eval = _eval_p3_generation(memless_mod, va_exs, tok, room_space_ids, dev)

    cal_m = summarize_calibrated_metrics(cand_eval["room_logits"], cand_eval["room_targets"])
    gain_pp = float((cand_eval["free_gen_exact_match"] - mem_eval["free_gen_exact_match"]) * 100.0)

    # Full IMM telemetry + grad_rms on P3 val
    tr_counts = np.bincount(np.asarray([e.target_room_idx for e in tr_exs], dtype=np.int64), minlength=len(ROOMS))
    maj_cls = int(np.argmax(tr_counts))
    recency_preds = [e.recency_room_idx for e in va_exs]

    blk_sz = int(getattr(cand_mod, "block_size", 16))
    inp_chunks: list[torch.Tensor] = []
    fb_chunks: list[torch.Tensor] = []
    db_chunks: list[torch.Tensor] = []
    fe_chunks: list[torch.Tensor] = []
    bs_ev = 32
    for off in range(0, len(va_exs), bs_ev):
        sub = va_exs[off : off + bs_ev]
        max_p = max(len(e.prompt_ids) for e in sub)
        pad_p = ((max_p + 15) // 16) * 16
        arr = np.full((len(sub), pad_p), PAD_ID, dtype=np.int64)
        if blk_sz == 1:
            fb = np.zeros((len(sub), pad_p), dtype=bool)
            db = np.zeros((len(sub), pad_p), dtype=bool)
            fe = np.zeros((len(sub), pad_p), dtype=bool)
            for i, e in enumerate(sub):
                n_p = len(e.prompt_ids)
                arr[i, :n_p] = e.prompt_ids
                fb[i, :n_p] = e.fact_tok_mask
                db[i, :n_p] = e.dist_tok_mask
                fe[i, :n_p] = e.fact_end_tok_mask
            fe_chunks.append(torch.from_numpy(fe).to(dev))
        else:
            max_blk = pad_p // 16
            fb = np.zeros((len(sub), max_blk), dtype=bool)
            db = np.zeros((len(sub), max_blk), dtype=bool)
            for i, e in enumerate(sub):
                arr[i, : len(e.prompt_ids)] = e.prompt_ids
                nb = len(e.fact_block_mask)
                fb[i, :nb] = e.fact_block_mask
                db[i, :nb] = e.dist_block_mask
        inp_chunks.append(torch.from_numpy(arr).to(dev))
        fb_chunks.append(torch.from_numpy(fb).to(dev))
        db_chunks.append(torch.from_numpy(db).to(dev))

    imm_diag = extract_imm_layer_diagnostics_lm(
        cand_mod,
        inp_chunks,
        fb_chunks,
        db_chunks,
        cand_eval["room_preds"],
        [e.target_room_idx for e in va_exs],
        recency_preds,
        maj_cls,
        block_size=blk_sz,
        fact_ret_masks=(fe_chunks if blk_sz == 1 else None),
    )
    probe_inp, probe_ans_mask, _ = _collate_p3_train(va_exs[:32], dev)
    grad_rms = probe_grad_rms_lm(cand_mod, probe_inp, target_mask=probe_ans_mask)
    lat = benchmark_prefill_decode_latency(cand_mod, inp_chunks[0][:4, :128], gen_tokens=16, dev=dev)
    o1_info = measure_o1_state_bytes(cand_mod, dev, len_a=16, len_b=4096)

    gs = imm_diag.get("gate_stats", {})
    sh = imm_diag.get("slot_health", {})
    et = imm_diag.get("error_taxonomy", {})
    a_diff_l1 = float(gs.get("a_diff_L1", 0.0))
    dead_frac = float(sh.get("corpus_dead_slots_frac", 1.0))
    err_unw = float(et.get("err_unwritten_or_evicted_frac", 1.0))

    passed = (
        (cand_eval["free_gen_exact_match"] >= float(cfg["min_free_gen_exact_match"]))
        and (gain_pp >= float(cfg["min_gain_over_memoryless_pp"]))
        and (cand_eval["eos_clean_stop_rate"] >= float(cfg["min_eos_clean_stop_rate"]))
        and (a_diff_l1 >= float(cfg["min_a_diff_L1"]))
        and (dead_frac <= float(cfg["max_corpus_dead_slots_frac"]))
        and (err_unw <= float(cfg["max_err_unwritten_or_evicted_frac"]))
    )

    return {
        "seed": int(seed),
        "tier": tier,
        "params": active_non_emb_params(cand_mod),
        "memoryless_params": active_non_emb_params(memless_mod),
        "train_wall_s": train_wall_s,
        "memoryless_train_wall_s": memless_wall_s,
        "free_gen_exact_match": cand_eval["free_gen_exact_match"],
        "memoryless_baseline_exact_match": mem_eval["free_gen_exact_match"],
        "gain_over_memoryless_pp": gain_pp,
        "eos_clean_stop_rate": cand_eval["eos_clean_stop_rate"],
        "memoryless_eos_clean_stop_rate": mem_eval["eos_clean_stop_rate"],
        "acc": cal_m["acc"],
        "nll": cal_m["nll"],
        "cal_nll": cal_m["cal_nll"],
        "ece_15": cal_m["ece_15"],
        "t_star": cal_m["t_star"],
        **o1_info,
        **lat,
        "gate_stats": gs,
        "fire_marshal_telemetry": imm_diag.get("fire_marshal_telemetry", {}),
        "slot_health": sh,
        "error_taxonomy": et,
        "grad_rms": grad_rms,
        "verbatim_prose_samples": cand_eval["verbatim_prose_samples"],
        "passed": bool(passed),
    }


# ---------------------------------------------------------------------------
# P4: PG-19 Scaling & Open-Ended Generation Sanity Probe
# ---------------------------------------------------------------------------

def _build_pg19_lm_chunks(
    sentences: list[str], tok: Tokenizer, n_chunks: int, seq_len: int
) -> np.ndarray:
    stream: list[int] = []
    for enc in tok.encode_batch(sentences):
        stream.extend(enc.ids)
        stream.append(EOS_ID)
    n_tok = len(stream)
    max_start = n_tok - int(seq_len)
    assert max_start > 0, f"Stream too short ({n_tok}) for seq_len={seq_len}"
    starts = np.linspace(0, max_start, num=int(n_chunks), dtype=np.int64)
    chunks = np.empty((int(n_chunks), int(seq_len)), dtype=np.int64)
    stream_arr = np.asarray(stream, dtype=np.int64)
    for i, s in enumerate(starts):
        chunks[i] = stream_arr[s : s + int(seq_len)]
    return chunks


def _run_p4_tier(
    candidate: str,
    tier_name: str,
    tr_chunks: np.ndarray,
    va_chunks: np.ndarray,
    tok: Tokenizer,
    cfg: dict[str, Any],
    seed: int,
    dev: torch.device,
) -> dict[str, Any]:
    configure_determinism(int(seed) + 400 + (0 if tier_name == "XS_125k" else 50))
    enforce_strict_fp32()
    model = build_v138_model(candidate, tier_name=tier_name, device=dev)
    lr_base = float(V138_TIERS[tier_name]["lr_base"])
    opt = build_v138_optimizer(model, lr_base=lr_base, weight_decay=0.01)

    epochs = int(cfg["epochs"])
    batch_size = 32
    steps_per_ep = (len(tr_chunks) + batch_size - 1) // batch_size
    sched = _build_warmup_cosine_scheduler(opt, total_steps=epochs * steps_per_ep, warmup_frac=0.05, min_lr_ratio=0.1)
    rng = np.random.default_rng(int(seed) * 3001 + (13 if tier_name == "XS_125k" else 29))
    is_imm = hasattr(model, "layers") and len(getattr(model, "layers", [])) > 0

    t0 = time.perf_counter()
    has_nan_inf = False
    for _ep in range(epochs):
        model.train()
        perm = rng.permutation(len(tr_chunks))
        for off in range(0, len(tr_chunks), batch_size):
            batch_np = tr_chunks[perm[off : off + batch_size]]
            inp = torch.from_numpy(batch_np).to(dev)
            opt.zero_grad(set_to_none=True)
            logits, _ = model.forward_lm(inp)
            pred = logits[:, :-1, :].reshape(-1, logits.shape[-1])
            tgt = inp[:, 1:].reshape(-1)
            loss = F.cross_entropy(pred, tgt, ignore_index=PAD_ID)
            if is_imm:
                loss = loss + compute_aux_mse_v136(model, 0.15, 0.0) + compute_beta_sparsity_loss_v136(model)
            if not bool(torch.isfinite(loss).all()):
                has_nan_inf = True
                break
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        if has_nan_inf:
            break

    train_wall_s = float(time.perf_counter() - t0)
    model.eval()
    nll_sum = 0.0
    tok_cnt = 0
    with torch.no_grad():
        for off in range(0, len(va_chunks), batch_size):
            inp = torch.from_numpy(va_chunks[off : off + batch_size]).to(dev)
            logits, _ = model.forward_lm(inp)
            if not bool(torch.isfinite(logits).all()):
                has_nan_inf = True
            pred = logits[:, :-1, :].reshape(-1, logits.shape[-1])
            tgt = inp[:, 1:].reshape(-1)
            nll_sum += float(F.cross_entropy(pred, tgt, ignore_index=PAD_ID, reduction="sum").item())
            tok_cnt += int((tgt != PAD_ID).sum().item())

    val_ce = float(nll_sum / float(tok_cnt if tok_cnt > 0 else 1))
    tok_ppl = float(math.exp(val_ce)) if (not has_nan_inf and val_ce < 50.0) else float("inf")

    # Open-ended generation sample (64 tokens, temp=0.8, top_p=0.9) on 8 val prompts
    n_gen_prompts = 8
    prompt_len = 32
    gen_tokens = int(cfg["gen_sample_tokens"])
    prompts = torch.from_numpy(va_chunks[:n_gen_prompts, :prompt_len]).to(dev)
    gen_rng = torch.Generator(device=dev).manual_seed(int(seed) * 777 + 19)
    with torch.no_grad():
        out_ids = model.generate(
            prompts,
            max_new_tokens=gen_tokens,
            eos_token_id=None,
            temperature=float(cfg["gen_temp"]),
            top_p=float(cfg["gen_top_p"]),
            generator=gen_rng,
        )
    gen_seqs = [out_ids[i, prompt_len:].cpu().tolist() for i in range(n_gen_prompts)]
    rep_4gram_rate = compute_rep_4gram_rate(gen_seqs)
    samples = [
        {
            "prompt": tok.decode(va_chunks[i, :prompt_len].tolist()),
            "continuation": tok.decode(gen_seqs[i]),
        }
        for i in range(min(3, n_gen_prompts))
    ]
    lat = benchmark_prefill_decode_latency(model, prompts[:4], gen_tokens=gen_tokens, dev=dev)
    return {
        "tier": tier_name,
        "params": active_non_emb_params(model),
        "train_wall_s": train_wall_s,
        "val_ce": val_ce,
        "tok_ppl": tok_ppl,
        "rep_4gram_rate": rep_4gram_rate,
        "has_nan_inf": bool(has_nan_inf),
        "verbatim_prose_samples": samples,
        **lat,
    }


def _compact_p4_ref(rep: dict[str, Any]) -> dict[str, Any]:
    return {
        "tier": rep["tier"],
        "params": rep["params"],
        "train_wall_s": rep["train_wall_s"],
        "val_ce": rep["val_ce"],
        "tok_ppl": rep["tok_ppl"],
        "rep_4gram_rate": rep["rep_4gram_rate"],
        "has_nan_inf": rep["has_nan_inf"],
        "prefill_tok_s": rep["prefill_tok_s"],
        "decode_tok_s": rep["decode_tok_s"],
    }


def run_p4_seed(candidate: str, seed: int, inv: dict[str, Any], dev: torch.device) -> dict[str, Any]:
    cfg = inv["gates"]["P4"]
    tok, pg19, _ = _load_tokenizer_and_pg19()
    tr_chunks = _build_pg19_lm_chunks(pg19["train_sentences"], tok, int(cfg["n_train"]), int(cfg["seq_len"]))
    va_chunks = _build_pg19_lm_chunks(pg19["val_sentences"], tok, int(cfg["n_val"]), int(cfg["seq_len"]))

    tier_reports: dict[str, Any] = {}
    for tier_name in cfg["tiers"]:
        tier_reports[str(tier_name)] = _run_p4_tier(
            candidate, str(tier_name), tr_chunks, va_chunks, tok, cfg, seed, dev
        )

    gdn_rep = _run_p4_tier("gated_deltanet_fair_lm", "S_250k", tr_chunks, va_chunks, tok, cfg, seed, dev)
    tf_rep = _run_p4_tier("causal_tf_rope_fair_lm", "S_250k", tr_chunks, va_chunks, tok, cfg, seed, dev)

    xs_rep = tier_reports["XS_125k"]
    s_rep = tier_reports["S_250k"]
    ppl_drops = float(s_rep["tok_ppl"]) < float(xs_rep["tok_ppl"])
    no_nan = (not xs_rep["has_nan_inf"]) and (not s_rep["has_nan_inf"])
    rep_ok = (float(xs_rep["rep_4gram_rate"]) <= float(cfg["max_rep_4gram_rate"])) and (
        float(s_rep["rep_4gram_rate"]) <= float(cfg["max_rep_4gram_rate"])
    )
    passed = ppl_drops and no_nan and rep_ok

    return {
        "seed": int(seed),
        "XS_125k": xs_rep,
        "S_250k": s_rep,
        "baselines_S_250k": {
            "GatedDeltaNet-Fair-LM": _compact_p4_ref(gdn_rep),
            "CausalTF-RoPE-Fair-LM": _compact_p4_ref(tf_rep),
        },
        "tok_ppl_xs125k": xs_rep["tok_ppl"],
        "tok_ppl_s250k": s_rep["tok_ppl"],
        "s250k_lt_xs125k": bool(ppl_drops),
        "rep_4gram_rate_s250k": s_rep["rep_4gram_rate"],
        "tok_ppl_gdn_s250k": gdn_rep["tok_ppl"],
        "rep_4gram_rate_gdn_s250k": gdn_rep["rep_4gram_rate"],
        "tok_ppl_tf_rope_s250k": tf_rep["tok_ppl"],
        "rep_4gram_rate_tf_rope_s250k": tf_rep["rep_4gram_rate"],
        "s250k_beats_gdn": bool(float(s_rep["tok_ppl"]) <= float(gdn_rep["tok_ppl"])),
        "s250k_beats_tf_rope": bool(float(s_rep["tok_ppl"]) <= float(tf_rep["tok_ppl"])),
        "has_nan_inf": not no_nan,
        "passed": bool(passed),
    }


# ---------------------------------------------------------------------------
# Aggregation & CLI
# ---------------------------------------------------------------------------

def _aggregate_probe(probe_name: str, per_seed: list[dict[str, Any]]) -> dict[str, Any]:
    all_passed = all(bool(r["passed"]) for r in per_seed)
    agg: dict[str, Any] = {
        "probe": probe_name,
        "seeds": [int(r["seed"]) for r in per_seed],
        "passed": bool(all_passed),
        "pass_count": sum(1 for r in per_seed if r["passed"]),
        "n_seeds": len(per_seed),
    }
    if probe_name == "P1":
        agg["acc"] = mean_std_ddof1([r["acc"] for r in per_seed])
        agg["cal_nll"] = mean_std_ddof1([r["cal_nll"] for r in per_seed])
        agg["min_lag_acc"] = mean_std_ddof1([r["min_lag_acc"] for r in per_seed])
        agg["seam_nll_ratio"] = mean_std_ddof1([r["seam_nll_ratio"] for r in per_seed])
        agg["single_block_lt16_acc"] = mean_std_ddof1([r["single_block_lt16_acc"] for r in per_seed])
        agg["lag_acc_by_d_mean"] = {
            k: float(np.mean([r["lag_acc_by_d"][k] for r in per_seed]))
            for k in per_seed[0]["lag_acc_by_d"]
        }
        agg["nll_by_phase_mean"] = {
            k: float(np.mean([r["nll_by_phase"][k] for r in per_seed]))
            for k in per_seed[0]["nll_by_phase"]
        }
    elif probe_name == "P2":
        agg["future_token_peek_max"] = float(max(r["future_token_peek_max"] for r in per_seed))
        agg["gen_vs_parallel_max_logit_diff"] = float(max(r["gen_vs_parallel_max_logit_diff"] for r in per_seed))
        agg["o1_state_bytes"] = int(per_seed[0]["o1_state_bytes"])
        agg["o1_byte_diff"] = int(max(r["o1_byte_diff"] for r in per_seed))
        agg["repeat_diff"] = float(max(r["repeat_diff"] for r in per_seed))
        agg["prefill_tok_s"] = mean_std_ddof1([r["prefill_tok_s"] for r in per_seed])
        agg["decode_tok_s"] = mean_std_ddof1([r["decode_tok_s"] for r in per_seed])
    elif probe_name == "P3":
        for k in (
            "free_gen_exact_match",
            "memoryless_baseline_exact_match",
            "gain_over_memoryless_pp",
            "eos_clean_stop_rate",
            "acc",
            "cal_nll",
            "ece_15",
            "prefill_tok_s",
            "decode_tok_s",
        ):
            agg[k] = mean_std_ddof1([r[k] for r in per_seed])
        agg["a_diff_L1"] = mean_std_ddof1([float(r["gate_stats"].get("a_diff_L1", 0.0)) for r in per_seed])
        agg["corpus_dead_slots_frac"] = mean_std_ddof1(
            [float(r["slot_health"].get("corpus_dead_slots_frac", 0.0)) for r in per_seed]
        )
        agg["active_write_dead_slots_frac"] = mean_std_ddof1(
            [float(r["slot_health"].get("active_write_dead_slots_frac", 0.0)) for r in per_seed]
        )
        agg["err_unwritten_or_evicted_frac"] = mean_std_ddof1(
            [float(r["error_taxonomy"].get("err_unwritten_or_evicted_frac", 0.0)) for r in per_seed]
        )
    elif probe_name == "P4":
        agg["tok_ppl_xs125k"] = mean_std_ddof1([r["tok_ppl_xs125k"] for r in per_seed])
        agg["tok_ppl_s250k"] = mean_std_ddof1([r["tok_ppl_s250k"] for r in per_seed])
        agg["rep_4gram_rate_s250k"] = mean_std_ddof1([r["rep_4gram_rate_s250k"] for r in per_seed])
        agg["s250k_lt_xs125k_all"] = all(bool(r["s250k_lt_xs125k"]) for r in per_seed)
        agg["tok_ppl_gdn_s250k"] = mean_std_ddof1([r["tok_ppl_gdn_s250k"] for r in per_seed])
        agg["rep_4gram_rate_gdn_s250k"] = mean_std_ddof1([r["rep_4gram_rate_gdn_s250k"] for r in per_seed])
        agg["tok_ppl_tf_rope_s250k"] = mean_std_ddof1([r["tok_ppl_tf_rope_s250k"] for r in per_seed])
        agg["rep_4gram_rate_tf_rope_s250k"] = mean_std_ddof1([r["rep_4gram_rate_tf_rope_s250k"] for r in per_seed])
        agg["s250k_beats_gdn_all"] = all(bool(r["s250k_beats_gdn"]) for r in per_seed)
        agg["s250k_beats_tf_rope_all"] = all(bool(r["s250k_beats_tf_rope"]) for r in per_seed)
    agg["per_seed"] = per_seed
    return agg


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Stage 1.38 Precursor Probes (P1..P4)")
    parser.add_argument("--candidate", default="baseline_v136_dual_speed")
    parser.add_argument("--probe", default="all", choices=["P1", "P2", "P3", "P4", "all"])
    parser.add_argument("--seeds", default="71,72")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--allow-eval-seed", action="store_true")
    args = parser.parse_args(argv)

    inv, inv_sha = load_invariants()
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    eval_seed = int(inv["determinism"]["eval_seed"])
    if (eval_seed in seeds) and (not args.allow_eval_seed):
        raise RuntimeError(f"eval_seed={eval_seed} is strictly reserved for Verifier; pass dev_seeds={inv['determinism']['dev_seeds']}")

    dev = set_device(args.device)
    vram_frac = apply_vram_fraction_from_env(dev)
    ast_check = check_ast_zero_scaffold_v138_models()
    if not ast_check["passed"]:
        raise RuntimeError(f"AST banned ops found in models_1_38.py: {ast_check['violations']}")

    probe_list = ["P1", "P2", "P3", "P4"] if args.probe == "all" else [args.probe]
    runners = {"P1": run_p1_seed, "P2": run_p2_seed, "P3": run_p3_seed, "P4": run_p4_seed}

    results: dict[str, Any] = {}
    for pname in probe_list:
        per_seed = [runners[pname](args.candidate, sd, inv, dev) for sd in seeds]
        agg = _aggregate_probe(pname, per_seed)
        results[pname] = agg
        print(f"[{args.candidate}] {pname}: passed={agg['passed']} ({agg['pass_count']}/{agg['n_seeds']})")

    payload = {
        "schema": "imm_v1_38_precursor_probe_report_v1",
        "signed_by_model": SIGNED_BY_MODEL,
        "candidate": args.candidate,
        "seeds": seeds,
        "invariants_sha256": inv_sha,
        "ast_zero_scaffold": ast_check,
        "vram_fraction_applied": vram_frac,
        "device": device_report(),
        "probes": results,
        "all_passed": all(bool(results[p]["passed"]) for p in probe_list),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
