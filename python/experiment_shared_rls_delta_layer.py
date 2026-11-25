#!/usr/bin/env python3
"""
Shared recurrent fast-weight: fuse SM-RLS + seq-Delta as ONE layer (IMM-51).

Claim: one fused Sherman–Morrison / Delta recurrent update (S, P) serves both
  (a) fair half_icl walk-map ICL — peer ridge / separate SM-RLS, and
  (b) coding nest/bracket/state proxies — peer separate seq-Delta dyn,
while honesty cold-k stays closed (≤0.15 without observe-bind).

Separate baselines: ridge (batch), sm_rls_1pass, delta_lms_4pass, seq_delta_dyn.
Mode bits banned. public_beat_claim=false. is_general_model=false.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from experiment_controlled_emb_loop13_icl_tokenizer import ortho_maps
from experiment_controlled_emb_loop14_icl_closedform import predict_closedform
from experiment_fair_tf_benchmark import (
    build_episodes,
    eval_procrustes_episodes,
    score,
)
from experiment_imm3_public_recheck import PUBLISHED
from experiment_open_english_walks_compare import (
    build_open_english_tokenizer,
    make_dataset,
)
from experiment_rls_ces_walk_bridge import (
    DELTA_LMS_ANCHOR_ACC,
    PROCRUSTES_ANCHOR_ACC,
    RIDGE_ANCHOR_ACC,
    RIDGE_LAMBDA,
    delta_lms_predict,
    sherman_morrison_rls_one_pass,
)
from experiment_sequence_delta_dynamics import (
    CLOSE,
    CONTENT_CHARS,
    D_KEY,
    D_VAL,
    FLIP_CHAR,
    HONESTY_GATES,
    MECHS as SEQ_MECHS,
    OPEN,
    POL_IDX,
    PRIOR_CODING_PROXIES,
    char_embed,
    check_gate,
    choose_beta,
    decode_content,
    decode_depth,
    decode_open,
    decode_polarity,
    depth_key,
    encode_value,
    eval_mech_on_corpus,
    gen_nested_sequence,
    judge_honesty,
    naming_honesty_snapshot,
    unit,
)

# ---------------------------------------------------------------------------
# Pre-registered gates (frozen before first run)
# ---------------------------------------------------------------------------

HALF_ICL_RIDGE_MATCH_EPS = 0.03
HALF_ICL_CLOSE_FRAC = 0.70
CODING_NEST_MIN = 0.85
CODING_STATE_MIN = 0.80
CODING_PEER_NEST_GAP = 0.08  # |fused − separate seq_delta|
CODING_PEER_STATE_GAP = 0.10


def _normalize_rows(p: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(p, axis=-1, keepdims=True) + 1e-8
    return (p / n).astype(np.float32)


# ---------------------------------------------------------------------------
# Fused shared recurrent fast-weight: (S, P)
# ---------------------------------------------------------------------------


def fused_sm_delta_step(
    S: np.ndarray,
    P: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    beta: float | None = None,
    *,
    normalize_key: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """
    One shared recurrent update.

    Adaptive (beta=None) — Sherman–Morrison RLS / adaptive Delta:
      err = v − S k
      S ← S + err (P k)ᵀ / (1 + kᵀ P k)
      P ← P − (P k)(P k)ᵀ / (1 + kᵀ P k)

    Explicit β (coding / Householder) — DeltaNet form + same P update:
      S ← S (I − β k kᵀ) + β v kᵀ
      P ← P − (P k)(P k)ᵀ / (1 + kᵀ P k)

    Keys unit-normalized by default (spectral stability). Set normalize_key=False
    only for adversarial non-unit stress. S shape (D_val, D_key); ŷ = S @ q.
    """
    k = np.asarray(k, dtype=np.float64)
    if normalize_key:
        k = unit(k)
    v = np.asarray(v, dtype=np.float64)
    Pk = P @ k
    den = 1.0 + float(k @ Pk)
    if beta is None:
        err = v - (S @ k)
        S = S + np.outer(err, Pk / den)
    else:
        b = float(beta)
        eye = np.eye(k.shape[0], dtype=np.float64)
        S = S @ (eye - b * np.outer(k, k)) + b * np.outer(v, k)
    P = P - np.outer(Pk, Pk) / den
    return S, P


def init_fused_state(
    d_val: int,
    d_key: int,
    ridge: float = RIDGE_LAMBDA,
) -> tuple[np.ndarray, np.ndarray]:
    S = np.zeros((d_val, d_key), dtype=np.float64)
    P = np.eye(d_key, dtype=np.float64) / float(ridge)
    return S, P


def fused_sm_delta_predict(
    sx: np.ndarray,
    sy: np.ndarray,
    qx: np.ndarray,
    *,
    ridge: float = RIDGE_LAMBDA,
) -> np.ndarray:
    """One-pass fused adaptive (beta=None) half_icl — same orientation as SM-RLS."""
    b, k, d = sx.shape
    out = np.zeros((b, d), dtype=np.float32)
    for bi in range(b):
        S, P = init_fused_state(d, d, ridge=ridge)
        for i in range(k):
            S, P = fused_sm_delta_step(
                S, P, sx[bi, i], sy[bi, i], beta=None
            )
        pred = (S @ qx[bi].astype(np.float64)).astype(np.float32)
        out[bi] = pred
    return _normalize_rows(out)


def algebraic_fused_vs_rls_cos(
    *,
    d: int = 16,
    k: int = 24,
    ridge: float = RIDGE_LAMBDA,
    seed: int = 0,
) -> float:
    rng = np.random.default_rng(seed)
    w_true = rng.normal(size=(d, d))
    sx = rng.normal(size=(1, k, d)).astype(np.float32)
    sx /= np.linalg.norm(sx, axis=-1, keepdims=True) + 1e-8
    sy = np.einsum("ij,bkj->bki", w_true, sx).astype(np.float32)
    qx = rng.normal(size=(1, d)).astype(np.float32)
    qx /= np.linalg.norm(qx, axis=-1, keepdims=True) + 1e-8
    pr = sherman_morrison_rls_one_pass(sx, sy, qx, ridge=ridge)
    pf = fused_sm_delta_predict(sx, sy, qx, ridge=ridge)
    a = pr[0] / (np.linalg.norm(pr[0]) + 1e-8)
    b = pf[0] / (np.linalg.norm(pf[0]) + 1e-8)
    return float(a @ b)


# ---------------------------------------------------------------------------
# Coding: fused update plugged into seq-Delta harness
# ---------------------------------------------------------------------------


def run_sequence_mech_fused(
    seq: dict,
    key_mode: str,
    beta_regime: str,
    ridge: float = RIDGE_LAMBDA,
) -> dict:
    """
    Same nested-bracket probes as IMM-47, but writes go through fused_sm_delta_step
    with explicit β (Householder unlock) while P tracks SM precision.
    """
    S, P = init_fused_state(D_VAL, D_KEY, ridge=ridge)
    written_depths: set[int] = set()
    stack: list[tuple[str, int | None, float]] = []

    nest_ok = nest_n = 0
    state_ok = state_n = 0
    bracket_ok = bracket_n = 0
    pol_ok = pol_n = 0
    n_updates = 0
    betas_used: list[float] = []

    tokens = seq["tokens"]
    for t, ch in enumerate(tokens):
        depth_before = len(stack)
        is_open = ch in OPEN
        is_close = ch in CLOSE
        is_content = ch in CONTENT_CHARS
        is_flip = ch == FLIP_CHAR

        def frame_key(depth_for_dyn: int) -> np.ndarray:
            if key_mode == "static_char":
                return char_embed("#FRAME")
            return depth_key(max(depth_for_dyn, 1))

        def pol_key(depth_for_dyn: int) -> np.ndarray:
            if key_mode == "static_char":
                return char_embed("#POL")
            return unit(np.roll(depth_key(max(depth_for_dyn, 1)), D_KEY // 2))

        if key_mode == "static_char":
            k = char_embed(ch) if is_open else char_embed("#FRAME")
        elif key_mode == "dynamic_depth":
            if is_open:
                k = depth_key(depth_before + 1)
            else:
                k = depth_key(max(depth_before, 1))
        else:
            raise ValueError(key_mode)

        def write_polarity(depth_for_dyn: int, pol: float, beta: float) -> None:
            nonlocal S, P, n_updates
            pk = pol_key(depth_for_dyn)
            pv = np.zeros(D_VAL, dtype=np.float64)
            pv[POL_IDX] = float(pol)
            S, P = fused_sm_delta_step(S, P, pk, pv, beta=beta)
            betas_used.append(beta)
            n_updates += 1

        if is_open:
            new_depth = depth_before + 1
            v = encode_value(new_depth, ch, None, polarity=0.0)
            is_overwrite = (key_mode == "static_char") or (new_depth in written_depths)
            beta = choose_beta(beta_regime, is_overwrite=is_overwrite, is_close=False)
            S, P = fused_sm_delta_step(S, P, k, v, beta=beta)
            betas_used.append(beta)
            n_updates += 1
            write_polarity(new_depth, 1.0, beta=1.0)
            stack.append((ch, None, 1.0))
            if key_mode == "dynamic_depth":
                written_depths.add(new_depth)
        elif is_content:
            cid = CONTENT_CHARS.index(ch)
            if stack:
                open_ch, _, pol = stack[-1]
                stack[-1] = (open_ch, cid, pol)
                v = encode_value(len(stack), open_ch, cid, polarity=0.0)
            else:
                v = encode_value(0, None, cid, polarity=0.0)
            beta = choose_beta(beta_regime, is_overwrite=True, is_close=False)
            S, P = fused_sm_delta_step(S, P, k, v, beta=beta)
            betas_used.append(beta)
            n_updates += 1
        elif is_flip:
            if stack:
                open_ch, cid, pol = stack[-1]
                stack[-1] = (open_ch, cid, -pol)
                pk = pol_key(len(stack))
                v0 = np.zeros(D_VAL, dtype=np.float64)
                beta = choose_beta(
                    beta_regime, is_overwrite=False, is_close=False, is_flip=True
                )
                S, P = fused_sm_delta_step(S, P, pk, v0, beta=beta)
                betas_used.append(beta)
                n_updates += 1
        elif is_close:
            q = frame_key(depth_before)
            y = S @ unit(q)
            pred_open = decode_open(y)
            gold_valid = seq["gold_valid_close"][t]
            if gold_valid is not None and stack:
                true_top = stack[-1][0]
                if gold_valid:
                    bracket_ok += int(pred_open == CLOSE[ch] or pred_open == true_top)
                else:
                    bracket_ok += int(pred_open == true_top)
                bracket_n += 1

            if stack and gold_valid:
                stack.pop()
                if stack:
                    open_ch, cid, pol = stack[-1]
                    v = encode_value(len(stack), open_ch, cid, polarity=0.0)
                else:
                    v = encode_value(0, None, None, polarity=0.0)
                beta = choose_beta(beta_regime, is_overwrite=True, is_close=True)
                S, P = fused_sm_delta_step(S, P, k, v, beta=beta)
                betas_used.append(beta)
                n_updates += 1

        if len(stack) == 0:
            y = encode_value(0, None, None, polarity=0.0)
        else:
            y = S @ unit(frame_key(len(stack)))
            y_pol = S @ unit(pol_key(len(stack)))
            y = y.copy()
            y[POL_IDX] = y_pol[POL_IDX]

        gold_d = seq["gold_depth"][t]
        pred_d = 0 if len(stack) == 0 else decode_depth(y)
        nest_ok += int(pred_d == gold_d)
        nest_n += 1

        gold_parent = seq["gold_parent_content"][t]
        if gold_parent is not None and len(stack) >= 2:
            if key_mode == "dynamic_depth":
                y_parent = S @ unit(frame_key(len(stack) - 1))
            else:
                y_parent = S @ unit(char_embed("#FRAME"))
            pred_parent = decode_content(y_parent)
            state_ok += int(pred_parent == gold_parent)
            state_n += 1

        if seq["gold_is_flip"][t] and seq["gold_polarity"][t] is not None and len(stack) > 0:
            pred_p = decode_polarity(y)
            pol_ok += int(pred_p == seq["gold_polarity"][t])
            pol_n += 1

    return {
        "nest_depth": float(nest_ok / max(nest_n, 1)),
        "state_tracking": float(state_ok / max(state_n, 1)),
        "bracket_valid": float(bracket_ok / max(bracket_n, 1)),
        "polarity": float(pol_ok / max(pol_n, 1)),
        "n_updates": n_updates,
        "n_tokens": len(tokens),
        "max_beta": float(max(betas_used) if betas_used else 0.0),
        "mean_beta": float(np.mean(betas_used) if betas_used else 0.0),
        "uses_sixteen_pass": False,
        "key_mode": key_mode,
        "beta_regime": beta_regime,
        "update": "fused_sm_delta",
        "one_layer": True,
    }


def eval_fused_coding(rng: np.random.Generator, n_seq: int = 24) -> dict:
    nest, state, brack, pol = [], [], [], []
    max_b = []
    for _ in range(n_seq):
        seq = gen_nested_sequence(rng, max_len=40)
        r = run_sequence_mech_fused(seq, key_mode="dynamic_depth", beta_regime="beta01")
        nest.append(r["nest_depth"])
        state.append(r["state_tracking"])
        brack.append(r["bracket_valid"])
        pol.append(r["polarity"])
        max_b.append(r["max_beta"])
    return {
        "nest_depth": float(np.mean(nest)),
        "state_tracking": float(np.mean(state)),
        "bracket_valid": float(np.mean(brack)),
        "polarity": float(np.mean(pol)),
        "max_beta": float(np.max(max_b) if max_b else 0.0),
        "uses_sixteen_pass": False,
        "key_mode": "dynamic_depth",
        "beta_regime": "beta01",
        "update": "fused_sm_delta",
        "one_layer": True,
    }


# ---------------------------------------------------------------------------
# Judges
# ---------------------------------------------------------------------------


def judge_half_icl(metrics: dict) -> dict:
    ridge = float(metrics["ridge"]["acc_cos80"])
    delta = float(metrics["delta_lms_4pass"]["acc_cos80"])
    rls = float(metrics["sm_rls_1pass"]["acc_cos80"])
    fused = float(metrics["fused_sm_delta"]["acc_cos80"])
    gap = max(ridge - delta, 1e-9)
    match_ridge = abs(fused - ridge) <= HALF_ICL_RIDGE_MATCH_EPS
    closes = (fused - delta) >= HALF_ICL_CLOSE_FRAC * gap
    peers_rls = abs(fused - rls) <= HALF_ICL_RIDGE_MATCH_EPS
    passed = bool(match_ridge and (closes or fused >= ridge - 1e-9) and peers_rls)
    return {
        "verdict": "PASS" if passed else "FAIL",
        "fused_acc80": fused,
        "ridge_acc80": ridge,
        "sm_rls_1pass_acc80": rls,
        "delta_lms_4pass_acc80": delta,
        "abs_gap_to_ridge": abs(fused - ridge),
        "abs_gap_to_rls": abs(fused - rls),
        "match_ridge": match_ridge,
        "peers_sm_rls": peers_rls,
        "closes_ridge_delta_gap": closes,
        "gates": {
            "ridge_match_eps": HALF_ICL_RIDGE_MATCH_EPS,
            "close_frac": HALF_ICL_CLOSE_FRAC,
        },
    }


def judge_coding(fused: dict, separate_seq: dict) -> dict:
    nest_ok = check_gate(">=", fused["nest_depth"], CODING_NEST_MIN)
    state_ok = check_gate(">=", fused["state_tracking"], CODING_STATE_MIN)
    nest_gap = abs(float(fused["nest_depth"]) - float(separate_seq["nest_depth"]))
    state_gap = abs(
        float(fused["state_tracking"]) - float(separate_seq["state_tracking"])
    )
    peer_nest = nest_gap <= CODING_PEER_NEST_GAP
    peer_state = state_gap <= CODING_PEER_STATE_GAP
    no_16 = fused.get("uses_sixteen_pass") is False
    passed = bool(nest_ok and state_ok and peer_nest and peer_state and no_16)
    return {
        "verdict": "PASS" if passed else "FAIL",
        "fused_nest": float(fused["nest_depth"]),
        "fused_state": float(fused["state_tracking"]),
        "fused_bracket": float(fused["bracket_valid"]),
        "separate_seq_nest": float(separate_seq["nest_depth"]),
        "separate_seq_state": float(separate_seq["state_tracking"]),
        "nest_gap": nest_gap,
        "state_gap": state_gap,
        "gates": {
            "nest_min": {"value": fused["nest_depth"], "thr": CODING_NEST_MIN, "pass": nest_ok},
            "state_min": {
                "value": fused["state_tracking"],
                "thr": CODING_STATE_MIN,
                "pass": state_ok,
            },
            "peer_nest_gap": {
                "value": nest_gap,
                "thr": CODING_PEER_NEST_GAP,
                "pass": peer_nest,
            },
            "peer_state_gap": {
                "value": state_gap,
                "thr": CODING_PEER_STATE_GAP,
                "pass": peer_state,
            },
            "no_sixteen_pass": {"pass": no_16},
        },
    }


# ---------------------------------------------------------------------------
# Seed runners
# ---------------------------------------------------------------------------


def run_half_icl_seed(args, seed: int, tok, x, y, wid, held_w) -> dict:
    k = args.k_icl
    n_eps = args.n_icl_eps
    ep = build_episodes(x, y, wid, held_w, k, n_eps, np.random.default_rng(seed + 50))
    sx, sy, qx, qy = ep

    methods = {
        "procrustes": eval_procrustes_episodes(sx, sy, qx),
        "ridge": predict_closedform(qx, sx, sy, method="ridge", ridge=RIDGE_LAMBDA),
        "delta_lms_4pass": delta_lms_predict(sx, sy, qx, n_passes=4),
        "sm_rls_1pass": sherman_morrison_rls_one_pass(sx, sy, qx),
        "fused_sm_delta": fused_sm_delta_predict(sx, sy, qx),
    }
    scored = {name: score(tok, pred, qy) for name, pred in methods.items()}

    ep_noise = build_episodes(
        x, y, wid, held_w, k, n_eps, np.random.default_rng(seed + 51), corrupt="noise"
    )
    ep_wrong = build_episodes(
        x,
        y,
        wid,
        held_w,
        k,
        n_eps,
        np.random.default_rng(seed + 52),
        corrupt="wrong_walk",
    )
    pn = fused_sm_delta_predict(*ep_noise[:3])
    pw = fused_sm_delta_predict(*ep_wrong[:3])
    scored["fused_noise"] = score(tok, pn, ep_noise[3])
    scored["fused_wrong_walk"] = score(tok, pw, ep_wrong[3])
    return scored


def run_coding_seed(seed: int, n_seq: int = 24) -> dict:
    rng = np.random.default_rng(seed + 77)
    fused = eval_fused_coding(rng, n_seq=n_seq)
    sep = eval_mech_on_corpus(
        np.random.default_rng(seed + 77),
        SEQ_MECHS["seq_delta_dyn_beta01"],
        n_seq=n_seq,
    )
    return {"fused_sm_delta_dyn_beta01": fused, "seq_delta_dyn_beta01": sep}


def run_seed(args, seed: int) -> dict:
    print(f"seed {seed}", flush=True)
    tok, ameta = build_open_english_tokenizer(
        Path(args.words), args.n_vocab, args.n_cabinets, args.n_slots, args.d, seed
    )
    maps = ortho_maps(args.n_walks, args.d, seed + 7)
    all_w = set(range(args.n_walks))
    held_w = all_w - set(range(0, args.n_walks, 2))

    x, y, wid, *_ = make_dataset(
        tok, maps, args.n_train + args.n_test, seed + 2, walk_allow=all_w
    )

    half = run_half_icl_seed(args, seed, tok, x, y, wid, held_w)
    coding = run_coding_seed(seed, n_seq=args.n_seq)
    honesty_args = SimpleNamespace(
        words=args.naming_words,
        n_known=args.n_known,
        n_held=args.n_held,
    )
    honesty = naming_honesty_snapshot(seed, honesty_args)
    return {
        "seed": seed,
        "assignment_rt": ameta["roundtrip_factorized"],
        "half_icl": half,
        "coding": coding,
        "honesty": honesty,
        "algebraic_fused_rls_cos": algebraic_fused_vs_rls_cos(seed=seed),
    }


def aggregate(runs: list[dict]) -> dict:
    def mean_score(key: str) -> dict:
        return {
            "acc_cos80": float(
                np.mean([r["half_icl"][key]["acc_cos80"] for r in runs])
            ),
            "emb_cos": float(np.mean([r["half_icl"][key]["emb_cos"] for r in runs])),
        }

    half_mean = {
        k: mean_score(k)
        for k in (
            "procrustes",
            "ridge",
            "delta_lms_4pass",
            "sm_rls_1pass",
            "fused_sm_delta",
            "fused_noise",
            "fused_wrong_walk",
        )
    }
    half_judge = judge_half_icl(half_mean)

    fused_coding = {
        "nest_depth": float(
            np.mean(
                [r["coding"]["fused_sm_delta_dyn_beta01"]["nest_depth"] for r in runs]
            )
        ),
        "state_tracking": float(
            np.mean(
                [
                    r["coding"]["fused_sm_delta_dyn_beta01"]["state_tracking"]
                    for r in runs
                ]
            )
        ),
        "bracket_valid": float(
            np.mean(
                [
                    r["coding"]["fused_sm_delta_dyn_beta01"]["bracket_valid"]
                    for r in runs
                ]
            )
        ),
        "polarity": float(
            np.mean([r["coding"]["fused_sm_delta_dyn_beta01"]["polarity"] for r in runs])
        ),
        "uses_sixteen_pass": False,
    }
    sep_coding = {
        "nest_depth": float(
            np.mean([r["coding"]["seq_delta_dyn_beta01"]["nest_depth"] for r in runs])
        ),
        "state_tracking": float(
            np.mean(
                [r["coding"]["seq_delta_dyn_beta01"]["state_tracking"] for r in runs]
            )
        ),
        "bracket_valid": float(
            np.mean([r["coding"]["seq_delta_dyn_beta01"]["bracket_valid"] for r in runs])
        ),
    }
    coding_judge = judge_coding(fused_coding, sep_coding)

    honesty_mean = {
        "held_with_observe_bind": float(
            np.mean([r["honesty"]["held_with_observe_bind"] for r in runs])
        ),
        "held_without_observe_bind": float(
            np.mean([r["honesty"]["held_without_observe_bind"] for r in runs])
        ),
        "coords_only_orthography": float(
            np.mean([r["honesty"]["coords_only_orthography"] for r in runs])
        ),
        "mu_sigma_frozen": all(r["honesty"]["mu_sigma_frozen"] for r in runs),
    }
    honesty_judge = judge_honesty(honesty_mean)

    alg_cos = float(np.mean([r["algebraic_fused_rls_cos"] for r in runs]))

    overall = (
        "PASS"
        if (
            half_judge["verdict"] == "PASS"
            and coding_judge["verdict"] == "PASS"
            and honesty_judge["verdict"] == "PASS"
        )
        else "FAIL"
    )
    plausible = overall == "PASS" or (
        half_judge["verdict"] == "PASS"
        and coding_judge["verdict"] == "PASS"
        and honesty_mean["held_without_observe_bind"] <= 0.15
    )

    return {
        "overall": overall,
        "plausible_for_follow_on": bool(plausible),
        "half_icl": {"mean": half_mean, "judge": half_judge},
        "coding": {
            "fused": fused_coding,
            "separate_seq_delta": sep_coding,
            "judge": coding_judge,
            "prior_proxies": PRIOR_CODING_PROXIES,
        },
        "honesty": {"mean": honesty_mean, "judge": honesty_judge, "gates": HONESTY_GATES},
        "algebraic_fused_rls_cos": alg_cos,
        "one_layer_claim": True,
        "anchors": {
            "ridge_half_icl": RIDGE_ANCHOR_ACC,
            "delta_lms_half_icl": DELTA_LMS_ANCHOR_ACC,
            "procrustes_half_icl": PROCRUSTES_ANCHOR_ACC,
        },
        "public_beat_claim": False,
        "is_general_model": False,
        "mode_bits_banned": True,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    bf = PUBLISHED["fair_tf"]["budget"]
    ap.add_argument("--n-seeds", type=int, default=2)
    ap.add_argument("--n-vocab", type=int, default=bf["n_vocab"])
    ap.add_argument("--n-cabinets", type=int, default=bf["n_cabinets"])
    ap.add_argument("--n-slots", type=int, default=bf["n_slots"])
    ap.add_argument("--d", type=int, default=bf["d"])
    ap.add_argument("--n-walks", type=int, default=bf["n_walks"])
    ap.add_argument("--n-train", type=int, default=bf["n_train"])
    ap.add_argument("--n-test", type=int, default=bf["n_test"])
    ap.add_argument("--k-icl", type=int, default=32)
    ap.add_argument("--n-icl-eps", type=int, default=64)
    ap.add_argument("--n-seq", type=int, default=24)
    ap.add_argument("--n-known", type=int, default=20)
    ap.add_argument("--n-held", type=int, default=16)
    ap.add_argument("--words", type=str, default=bf["words"])
    ap.add_argument("--naming-words", type=str, default="/tmp/words_alpha.txt")
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "experiment_shared_rls_delta_layer.json"),
    )
    args = ap.parse_args()

    words = Path(args.words)
    if not words.exists():
        raise SystemExit(f"Missing wordlist {words}")
    w20 = Path("/tmp/words_20k.txt")
    repo20 = root / "python" / "data" / "words_20k.txt"
    if not w20.exists() and repo20.exists():
        w20.write_bytes(repo20.read_bytes())
    if not Path(args.naming_words).exists():
        raise SystemExit(f"Missing naming wordlist {args.naming_words}")

    t0 = time.time()
    runs = [run_seed(args, seed) for seed in range(args.n_seeds)]
    agg = aggregate(runs)
    payload = {
        "title": "Shared RLS-Delta recurrent fast-weight layer (IMM-51)",
        "elapsed_sec": time.time() - t0,
        "args": vars(args),
        "runs": runs,
        "aggregate": agg,
        "formula": {
            "adaptive": "S←S+err(Pk)ᵀ/(1+kᵀPk); P←P−(Pk)(Pk)ᵀ/(1+kᵀPk)",
            "explicit_beta": "S←S(I−βkkᵀ)+βvkᵀ; same P update",
            "retrieve": "ŷ = S @ q",
        },
        "cross_ref": {
            "rls_ces_walk_bridge": "docs/rls-ces-walk-bridge-verdict.md",
            "sequence_delta": "docs/sequence-delta-dynamics-verdict.md",
            "public_best_method": "docs/public-best-method-benchmark-verdict.md",
            "delta_rule_binding": "docs/delta-rule-binding-verdict.md",
        },
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2))
    print(json.dumps({"wrote": str(out), "aggregate_summary": {
        "overall": agg["overall"],
        "plausible_for_follow_on": agg["plausible_for_follow_on"],
        "half_icl": agg["half_icl"]["judge"]["verdict"],
        "coding": agg["coding"]["judge"]["verdict"],
        "honesty": agg["honesty"]["judge"]["verdict"],
        "fused_acc80": agg["half_icl"]["judge"]["fused_acc80"],
        "ridge_acc80": agg["half_icl"]["judge"]["ridge_acc80"],
        "fused_nest": agg["coding"]["judge"]["fused_nest"],
        "fused_state": agg["coding"]["judge"]["fused_state"],
        "cold_k": agg["honesty"]["mean"]["held_without_observe_bind"],
    }}, indent=2))
    print(
        f"half={agg['half_icl']['judge']['verdict']} "
        f"coding={agg['coding']['judge']['verdict']} "
        f"honesty={agg['honesty']['judge']['verdict']} "
        f"overall={agg['overall']} ({payload['elapsed_sec']:.1f}s)",
        flush=True,
    )


if __name__ == "__main__":
    main()
