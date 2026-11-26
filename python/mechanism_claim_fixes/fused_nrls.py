#!/usr/bin/env python3
"""One fused fast-weight layer in which P is actually used (fix: "fused P actually used").

IMM-51's fused_sm_delta_step ran RLS when beta was None and DeltaNet otherwise,
carrying P along unused; coding always passed beta, so the "fused" coding
numbers were seq-Delta's (NaN-poisoned P changed nothing). The fixed layer is a
single branch-free rule, normalized RLS:

    g = P k / (k^T P k)               # P-preconditioned write direction, g^T k = 1
    S <- S + beta (v - S k) g^T       # beta=1 exact overwrite along k, beta=2 exact flip
    P <- P - P k k^T P / (1 + k^T P k)

With P frozen at I/lambda it is exactly DeltaNet S(I - beta k k^T) + beta v k^T, so
the P-frozen ablation isolates what P contributes. Polarity is read strictly:
|y[POL_IDX]| < 1e-3 abstains, so an erase can no longer score as a sign read.
"""

from __future__ import annotations

import argparse
import ast
import inspect
import json
import textwrap

import numpy as np

from gates import POOLED, PROTOCOL, SEEDS, judge
from half_icl_world import build_world, episode_sets, per_item, summarize
from paths import out_path
from stats import mcnemar, paired, rate

from experiment_controlled_emb_loop14_icl_closedform import predict_closedform
from experiment_rls_ces_walk_bridge import RIDGE_LAMBDA
from experiment_sequence_delta_dynamics import (
    CLOSE,
    CONTENT_CHARS,
    D_KEY,
    D_VAL,
    FLIP_CHAR,
    OPEN,
    POL_IDX,
    choose_beta,
    decode_content,
    decode_depth,
    decode_open,
    decode_polarity,
    depth_key,
    encode_value,
    gen_nested_sequence,
    seq_delta_step,
    unit,
)
from experiment_shared_rls_delta_layer import eval_fused_coding, fused_sm_delta_predict, fused_sm_delta_step

POL_TOL = 1e-3
N_SEQ = PROTOCOL["fused"]["coding"]["n_seq_per_seed"]
METRICS = ("nest_depth", "state_tracking", "bracket_valid", "polarity_strict")


def nrls_step(S: np.ndarray, P: np.ndarray, k: np.ndarray, v: np.ndarray, beta: float) -> tuple[np.ndarray, np.ndarray]:
    k = np.asarray(k, dtype=np.float64)
    k = k / (np.linalg.norm(k) + 1e-12)
    Pk = P @ k
    kPk = float(k @ Pk)
    S = S + beta * np.outer(np.asarray(v, dtype=np.float64) - S @ k, Pk / kPk)
    P = P - np.outer(Pk, Pk) / (1.0 + kPk)
    return S, P


def p_frozen_step(S, P, k, v, beta):
    return nrls_step(S, P, k, v, beta)[0], P


def published_fused_step(S, P, k, v, beta):
    return fused_sm_delta_step(S, P, k, v, beta=beta)


def seq_delta_as_step(S, P, k, v, beta):
    return seq_delta_step(S, k, v, beta), P


def init_state(d_val: int, d_key: int, nan_p: bool = False) -> tuple[np.ndarray, np.ndarray]:
    P = np.full((d_key, d_key), np.nan) if nan_p else np.eye(d_key) / RIDGE_LAMBDA
    return np.zeros((d_val, d_key)), P


def branch_nodes(fn) -> int:
    tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
    kinds = (ast.If, ast.IfExp, ast.Match, ast.BoolOp, ast.Try, ast.While, ast.For)
    return sum(isinstance(n, kinds) for n in ast.walk(tree))


def decode_polarity_strict(y: np.ndarray) -> float:
    v = float(y[POL_IDX])
    return 0.0 if not abs(v) >= POL_TOL else float(np.sign(v))


def run_sequence(seq: dict, beta_regime: str, step, nan_p: bool = False, flip_beta: float | None = None) -> dict:
    """IMM-51 run_sequence_mech_fused (dynamic_depth keys) with the write rule injected."""
    S, P = init_state(D_VAL, D_KEY, nan_p)
    written: set[int] = set()
    stack: list[tuple[str, int | None, float]] = []
    c = {k: 0 for k in ("nest_ok", "nest_n", "state_ok", "state_n", "br_ok", "br_n", "pol_ok", "pol_strict_ok", "pol_n")}
    pol_abs: list[float] = []

    def frame_key(depth: int) -> np.ndarray:
        return depth_key(max(depth, 1))

    def pol_key(depth: int) -> np.ndarray:
        return unit(np.roll(depth_key(max(depth, 1)), D_KEY // 2))

    def write(k, v, beta):
        nonlocal S, P
        S, P = step(S, P, k, v, beta)

    for t, ch in enumerate(seq["tokens"]):
        depth_before = len(stack)
        k = depth_key(depth_before + 1) if ch in OPEN else depth_key(max(depth_before, 1))
        if ch in OPEN:
            new_depth = depth_before + 1
            beta = choose_beta(beta_regime, is_overwrite=new_depth in written, is_close=False)
            write(k, encode_value(new_depth, ch, None, polarity=0.0), beta)
            pv = np.zeros(D_VAL)
            pv[POL_IDX] = 1.0
            write(pol_key(new_depth), pv, 1.0)
            stack.append((ch, None, 1.0))
            written.add(new_depth)
        elif ch in CONTENT_CHARS:
            cid = CONTENT_CHARS.index(ch)
            if stack:
                open_ch, _, pol = stack[-1]
                stack[-1] = (open_ch, cid, pol)
                v = encode_value(len(stack), open_ch, cid, polarity=0.0)
            else:
                v = encode_value(0, None, cid, polarity=0.0)
            write(k, v, choose_beta(beta_regime, is_overwrite=True, is_close=False))
        elif ch == FLIP_CHAR:
            if stack:
                open_ch, cid, pol = stack[-1]
                stack[-1] = (open_ch, cid, -pol)
                beta = choose_beta(beta_regime, is_overwrite=False, is_close=False, is_flip=True)
                write(pol_key(len(stack)), np.zeros(D_VAL), beta if flip_beta is None else flip_beta)
        elif ch in CLOSE:
            y = S @ unit(frame_key(depth_before))
            pred_open = decode_open(y)
            gold_valid = seq["gold_valid_close"][t]
            if gold_valid is not None and stack:
                true_top = stack[-1][0]
                c["br_ok"] += int(pred_open == CLOSE[ch] or pred_open == true_top) if gold_valid else int(pred_open == true_top)
                c["br_n"] += 1
            if stack and gold_valid:
                stack.pop()
                if stack:
                    open_ch, cid, _pol = stack[-1]
                    v = encode_value(len(stack), open_ch, cid, polarity=0.0)
                else:
                    v = encode_value(0, None, None, polarity=0.0)
                write(k, v, choose_beta(beta_regime, is_overwrite=True, is_close=True))

        if len(stack) == 0:
            y = encode_value(0, None, None, polarity=0.0)
        else:
            y = (S @ unit(frame_key(len(stack)))).copy()
            y[POL_IDX] = (S @ unit(pol_key(len(stack))))[POL_IDX]
        c["nest_ok"] += int((0 if len(stack) == 0 else decode_depth(y)) == seq["gold_depth"][t])
        c["nest_n"] += 1
        gold_parent = seq["gold_parent_content"][t]
        if gold_parent is not None and len(stack) >= 2:
            c["state_ok"] += int(decode_content(S @ unit(frame_key(len(stack) - 1))) == gold_parent)
            c["state_n"] += 1
        if seq["gold_is_flip"][t] and seq["gold_polarity"][t] is not None and len(stack) > 0:
            gold = seq["gold_polarity"][t]
            c["pol_ok"] += int(decode_polarity(y) == gold)
            c["pol_strict_ok"] += int(decode_polarity_strict(y) == gold)
            c["pol_n"] += 1
            pol_abs.append(abs(float(y[POL_IDX])))

    return {
        "nest_depth": c["nest_ok"] / max(c["nest_n"], 1),
        "state_tracking": c["state_ok"] / max(c["state_n"], 1),
        "bracket_valid": c["br_ok"] / max(c["br_n"], 1),
        "polarity": c["pol_ok"] / max(c["pol_n"], 1),
        "polarity_strict": c["pol_strict_ok"] / max(c["pol_n"], 1),
        "pol_abs": pol_abs,
        "S": S,
        "P": P,
    }


def coding_corpus(seed: int) -> list[dict]:
    rng = np.random.default_rng(seed + 77)
    return [gen_nested_sequence(rng, max_len=40) for _ in range(N_SEQ)]


def eval_coding(corpus: list[dict], regime: str, step, nan_p: bool = False, flip_beta: float | None = None) -> dict:
    with np.errstate(invalid="ignore"):
        rs = [run_sequence(s, regime, step, nan_p, flip_beta) for s in corpus]
    per_seq = {m: [float(r[m]) for r in rs] for m in METRICS + ("polarity",)}
    pol_abs = [a for r in rs for a in r["pol_abs"]]
    return {
        "mean": {m: float(np.mean(v)) for m, v in per_seq.items()},
        "per_seq": per_seq,
        "pol_abs_min": float(np.min(pol_abs)) if pol_abs else None,
        "pol_abs_median": float(np.median(pol_abs)) if pol_abs else None,
        "final_S": [r["S"] for r in rs],
        "final_P": [r["P"] for r in rs],
    }


def nrls_predict(sx: np.ndarray, sy: np.ndarray, qx: np.ndarray, step=nrls_step, nan_p: bool = False) -> np.ndarray:
    b, k, d = sx.shape
    out = np.zeros((b, d), dtype=np.float32)
    for i in range(b):
        S, P = init_state(d, d, nan_p)
        for j in range(k):
            S, P = step(S, P, sx[i, j], sy[i, j], 1.0)
        out[i] = (S @ qx[i].astype(np.float64)).astype(np.float32)
    return (out / (np.linalg.norm(out, axis=-1, keepdims=True) + 1e-8)).astype(np.float32)


def write_opnorms(corpus: list[dict]) -> dict:
    """||I - beta k g^T||_2 of every NRLS write in the beta02 coding regime (DeltaNet: max(1, |1 - beta|))."""
    norms = []

    def logging_step(S, P, k, v, beta):
        ku = np.asarray(k, dtype=np.float64) / (np.linalg.norm(k) + 1e-12)
        Pk = P @ ku
        g = Pk / float(ku @ Pk)
        norms.append(float(np.linalg.norm(np.eye(len(ku)) - beta * np.outer(ku, g), 2)))
        return nrls_step(S, P, k, v, beta)

    for s in corpus:
        run_sequence(s, "beta02", logging_step)
    return {"max": float(np.max(norms)), "median": float(np.median(norms)), "frac_gt_1": float(np.mean(np.asarray(norms) > 1 + 1e-9)), "n": len(norms)}


def run_seed(seed: int) -> dict:
    corpus = coding_corpus(seed)
    coding = {
        "nrls_beta01": eval_coding(corpus, "beta01", nrls_step),
        "nrls_beta02": eval_coding(corpus, "beta02", nrls_step),
        "p_frozen_beta01": eval_coding(corpus, "beta01", p_frozen_step),
        "p_frozen_beta02": eval_coding(corpus, "beta02", p_frozen_step),
        "seq_delta_beta02": eval_coding(corpus, "beta02", seq_delta_as_step),
        "published_fused_beta01": eval_coding(corpus, "beta01", published_fused_step),
        "nrls_beta02_nan_p": eval_coding(corpus, "beta02", nrls_step, nan_p=True),
        "published_fused_beta01_nan_p": eval_coding(corpus, "beta01", published_fused_step, nan_p=True),
    }
    for fb in PROTOCOL["fused"]["flip_beta_sweep"]:
        coding[f"nrls_flip_beta{fb}"] = eval_coding(corpus, "beta02", nrls_step, flip_beta=fb)
    vendored = eval_fused_coding(np.random.default_rng(seed + 77), n_seq=N_SEQ)

    w = build_world(seed)
    sets = episode_sets(w)
    tok = w["tok"]
    half = {}
    for name, ep in (("honest", sets["honest"]), ("published", sets["published"])):
        preds = {
            "nrls": nrls_predict(ep["sx"], ep["sy"], ep["qx"]),
            "nrls_p_frozen": nrls_predict(ep["sx"], ep["sy"], ep["qx"], step=p_frozen_step),
            "ridge": predict_closedform(ep["qx"], ep["sx"], ep["sy"], method="ridge", ridge=RIDGE_LAMBDA),
            "published_fused": fused_sm_delta_predict(ep["sx"], ep["sy"], ep["qx"]),
        }
        with np.errstate(invalid="ignore"):
            preds["nrls_nan_p"] = nrls_predict(ep["sx"], ep["sy"], ep["qx"], nan_p=True)
        half[name] = {a: per_item(tok, p, ep["qy"]) for a, p in preds.items()}

    p_dev = [float(np.linalg.norm(P / np.linalg.norm(P) - np.eye(D_KEY) / np.sqrt(D_KEY))) for P in coding["nrls_beta02"]["final_P"]]
    delta_gap = max(float(np.abs(a - b).max()) for a, b in zip(coding["p_frozen_beta02"]["final_S"], coding["seq_delta_beta02"]["final_S"]))
    return {
        "seed": seed,
        "coding": {k: {kk: vv for kk, vv in v.items() if kk not in ("final_S", "final_P")} for k, v in coding.items()},
        "vendored_published_fused": vendored,
        "half_icl": {e: {a: {"summary": summarize(it), "ok80": it["ok80"].tolist(), "ok_addr": it["ok_addr"].tolist()} for a, it in arms.items()} for e, arms in half.items()},
        "p_frozen_vs_delta_max_abs_state_diff": delta_gap,
        "nrls_final_P_dev_from_scaled_identity": {"min": min(p_dev), "median": float(np.median(p_dev))},
        "nan_p_leaves_coding_unchanged": int(coding["nrls_beta02_nan_p"]["mean"] == coding["nrls_beta02"]["mean"]),
        "published_nan_p_leaves_coding_unchanged": int(coding["published_fused_beta01_nan_p"]["mean"] == coding["published_fused_beta01"]["mean"]),
        "nan_p_leaves_half_icl_unchanged": int(np.array_equal(half["honest"]["nrls_nan_p"]["ok80"], half["honest"]["nrls"]["ok80"]) and np.array_equal(half["honest"]["nrls_nan_p"]["ok_addr"], half["honest"]["nrls"]["ok_addr"])),
        "write_opnorms_beta02": write_opnorms(corpus),
    }


def metrics(runs: list[dict]) -> dict:
    def seqs(arm: str, m: str) -> list[float]:
        return [x for r in runs for x in r["coding"][arm]["per_seq"][m]]

    def mean(arm: str, m: str) -> float:
        return float(np.mean(seqs(arm, m)))

    def cat(arm: str, key: str = "ok80") -> np.ndarray:
        return np.concatenate([np.asarray(r["half_icl"]["honest"][arm][key], dtype=bool) for r in runs])

    deltas = {m: mean("nrls_beta02", m) - mean("p_frozen_beta02", m) for m in METRICS}
    top = max(deltas, key=deltas.get)
    return {
        "nrls_step_branch_nodes": branch_nodes(nrls_step),
        "same_step_fn_both_tasks": int(nrls_predict.__defaults__[0] is nrls_step),
        "nan_p_leaves_coding_unchanged": int(any(r["nan_p_leaves_coding_unchanged"] for r in runs)),
        "nan_p_leaves_half_icl_unchanged": int(any(r["nan_p_leaves_half_icl_unchanged"] for r in runs)),
        "p_frozen_vs_delta_max_abs_state_diff": max(r["p_frozen_vs_delta_max_abs_state_diff"] for r in runs),
        "polarity_strict_beta01": mean("nrls_beta01", "polarity_strict"),
        "abs_nrls_minus_ridge_acc80": abs(float(cat("nrls").mean() - cat("ridge").mean())),
        "nest_beta01": mean("nrls_beta01", "nest_depth"),
        "state_beta01": mean("nrls_beta01", "state_tracking"),
        "polarity_strict_beta02": mean("nrls_beta02", "polarity_strict"),
        "p_live_min_metric_delta": min(deltas.values()),
        "p_live_max_metric_delta": max(deltas.values()),
        "p_live_max_metric": top,
        "p_live_max_metric_paired_p": paired(seqs("nrls_beta02", top), seqs("p_frozen_beta02", top))["p"],
        "p_live_deltas_beta02": deltas,
        "coding_means": {a: {m: mean(a, m) for m in METRICS + ("polarity",)} for a in runs[0]["coding"]},
        "half_icl_honest": {a: {"acc_cos80": rate(cat(a)), "addr_acc": rate(cat(a, "ok_addr"))} for a in ("nrls", "nrls_p_frozen", "ridge", "published_fused")},
        "nrls_vs_ridge_mcnemar": mcnemar(cat("nrls"), cat("ridge")),
        "nrls_vs_p_frozen_half_icl_mcnemar": mcnemar(cat("nrls"), cat("nrls_p_frozen")),
    }


def published_metrics(runs: dict) -> dict:
    ref = PUBLISHED_IMM51
    diffs_coding, diffs_half = [], []
    for s in SEEDS["published"]:
        r = runs[s]
        mine = r["coding"]["published_fused_beta01"]["mean"]
        vend = r["vendored_published_fused"]
        for m in ("nest_depth", "state_tracking", "bracket_valid"):
            diffs_coding.append(abs(mine[m] - ref[s]["coding"][m]))
            diffs_coding.append(abs(mine[m] - vend[m]))
        diffs_coding.append(abs(mine["polarity"] - vend["polarity"]))
        for m in ("acc_cos80", "addr_acc"):
            diffs_half.append(abs(r["half_icl"]["published"]["published_fused"]["summary"][m] - ref[s]["half_icl"][m]))
    return {"repro_coding_max_abs_diff": max(diffs_coding), "repro_half_icl_max_abs_diff": max(diffs_half)}


# IMM-51 public/data/experiment_shared_rls_delta_layer.json, runs[seed] (fused_sm_delta rows).
PUBLISHED_IMM51 = {
    0: {
        "coding": {"nest_depth": 0.9666666666666667, "state_tracking": 0.9246244902563049, "bracket_valid": 0.9377185314685313, "polarity": 0.125},
        "half_icl": {"acc_cos80": 0.734375, "addr_acc": 0.359375},
    },
    1: {
        "coding": {"nest_depth": 0.9562499999999999, "state_tracking": 0.8852973706833094, "bracket_valid": 0.9611742424242425, "polarity": 0.041666666666666664},
        "half_icl": {"acc_cos80": 0.734375, "addr_acc": 0.375},
    },
}


def to_jsonable(o):
    if isinstance(o, dict):
        return {str(k): to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return o


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="*", default=list(POOLED))
    ap.add_argument("--out", default="fused_nrls.json")
    args = ap.parse_args()
    runs = {s: run_seed(s) for s in args.seeds}
    for s, r in runs.items():
        print(s, {k: {m: round(v["mean"][m], 4) for m in METRICS} for k, v in r["coding"].items() if k.startswith(("nrls_beta", "p_frozen"))}, flush=True)
    payload = {"title": "Fused fast-weight layer with live P (normalized RLS)", "protocol": PROTOCOL["fused"], "seeds": args.seeds}
    if set(POOLED) <= set(runs):
        pooled = metrics([runs[s] for s in POOLED])
        blind = metrics([runs[s] for s in SEEDS["blind"]])
        published = published_metrics(runs)
        payload.update({"pooled": pooled, "blind": blind, "published": published, "judgement": judge("fused", {"pooled": pooled, "blind": blind, "published": published})})
        print(json.dumps(payload["judgement"]["claims"], indent=1))
    payload["per_seed"] = runs
    out_path(args.out).write_text(json.dumps(to_jsonable(payload), default=float))


if __name__ == "__main__":
    main()
