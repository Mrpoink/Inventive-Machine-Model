#!/usr/bin/env python3
"""Hostile forensics on IMM-51 fused (S,P) layer and the spectral/CES-optional follow-on.

Fused layer
  F1. Explicit-β (coding) path: is P ever read?  Poison P with NaN; compare metrics.
  F2. Adaptive path == ridge on unit-normalized keys (the only real diff vs SM-RLS).
  F3. The "algebraic fused↔SM-RLS cos≈1" probe pre-normalizes keys and is
      over-determined + noiseless, so any least-squares solver scores 1.0.

Spectral / CES
  S1. The "stable" arm is adaptive SM-RLS (beta=None) — no I−βkkᵀ at all.
      Run the actual in-bound Householder writes (unit keys, β∈{0.5,1,1.5,2})
      on the same unseen law / demos / queries.
  S2. Batch ridge on the same demos reproduces the "stable" arm.
  S3. hypernym_move on OrthoNormLattice is an exactly linear map (residual≈0).
  S4. "CES without law-id" is evaluated by feeding law-id 0 (= plus1): score
      CES against plus1 targets instead.
"""

from __future__ import annotations

import json

import numpy as np
import torch

from paths import WORDS, out_path

import experiment_shared_rls_delta_layer as fused_mod  # noqa: E402
from experiment_contractive_es_emit import (  # noqa: E402
    LAWS,
    OrthoNormLattice,
    apply_law_cs,
    make_parent,
)
from experiment_controlled_emb_loop13_icl_tokenizer import ortho_maps  # noqa: E402
from experiment_controlled_emb_loop14_icl_closedform import predict_closedform  # noqa: E402
from experiment_fair_tf_benchmark import build_episodes  # noqa: E402
from experiment_open_english_walks_compare import build_open_english_tokenizer, make_dataset  # noqa: E402
from public_forensics import BF, K, N_EPS  # noqa: E402
from experiment_rls_ces_walk_bridge import sherman_morrison_rls_one_pass  # noqa: E402
from experiment_spectral_stability_ces_optional import (  # noqa: E402
    DiscreteLawCES,
    addr_of,
    eval_rollout_arm,
    rollout_with_S,
    train_known_ces,
)


def f1_p_dead(seed: int) -> dict:
    base = fused_mod.eval_fused_coding(np.random.default_rng(seed + 77), n_seq=24)
    orig_init = fused_mod.init_fused_state

    def poisoned_init(d_val, d_key, ridge=fused_mod.RIDGE_LAMBDA):
        S, _P = orig_init(d_val, d_key, ridge)
        return S, np.full((d_key, d_key), np.nan)

    fused_mod.init_fused_state = poisoned_init
    try:
        pois = fused_mod.eval_fused_coding(np.random.default_rng(seed + 77), n_seq=24)
    finally:
        fused_mod.init_fused_state = orig_init
    sep = fused_mod.eval_mech_on_corpus(
        np.random.default_rng(seed + 77), fused_mod.SEQ_MECHS["seq_delta_dyn_beta01"], n_seq=24
    )
    keys = ("nest_depth", "state_tracking", "bracket_valid", "polarity")
    return {
        "fused": {k: base[k] for k in keys},
        "fused_with_P_all_NaN": {k: pois[k] for k in keys},
        "separate_seq_delta": {k: sep[k] for k in keys},
        "P_is_dead_in_coding_path": all(base[k] == pois[k] for k in keys),
    }


def f4_polarity_is_float_noise(seed: int) -> dict:
    """Record |y[POL_IDX]| at every polarity read of the fused (β≤1) coding run."""
    reads: list[float] = []
    orig = fused_mod.decode_polarity

    def recording_decode(v):
        reads.append(float(v[fused_mod.POL_IDX]))
        return orig(v)

    fused_mod.decode_polarity = recording_decode
    try:
        r = fused_mod.eval_fused_coding(np.random.default_rng(seed + 77), n_seq=24)
    finally:
        fused_mod.decode_polarity = orig
    a = np.abs(np.array(reads))
    return {
        "seed": seed,
        "polarity": r["polarity"],
        "max_beta": r.get("max_beta"),
        "n_polarity_reads": len(reads),
        "max_abs_y_pol": float(a.max()),
        "median_abs_y_pol": float(np.median(a)),
        "frac_y_pol_nonnegative": float(np.mean(np.array(reads) >= 0.0)),
    }


def f2_f3_fused_vs_ridge() -> dict:
    out = {}
    for seed in (0, 1):
        tok, _ = build_open_english_tokenizer(WORDS, BF["n_vocab"], BF["n_cabinets"], BF["n_slots"], BF["d"], seed)
        maps = ortho_maps(BF["n_walks"], BF["d"], seed + 7)
        all_w = set(range(BF["n_walks"]))
        held = all_w - set(range(0, BF["n_walks"], 2))
        x, y, wid, *_ = make_dataset(tok, maps, BF["n_train"] + BF["n_test"], seed + 2, walk_allow=all_w)
        sx, sy, qx, qy = build_episodes(x, y, wid, held, K, N_EPS, np.random.default_rng(seed + 50))
        pf = fused_mod.fused_sm_delta_predict(sx, sy, qx)
        sxn = sx / (np.linalg.norm(sx, axis=-1, keepdims=True) + 1e-12)
        pr_unit = predict_closedform(qx, sxn, sy, method="ridge", ridge=fused_mod.RIDGE_LAMBDA)
        pr_unit /= np.linalg.norm(pr_unit, axis=-1, keepdims=True) + 1e-8
        pr_raw = sherman_morrison_rls_one_pass(sx, sy, qx)
        out[f"seed{seed}"] = {
            "max_abs_fused_minus_ridge_on_unit_keys": float(np.abs(pf - pr_unit).max()),
            "max_abs_fused_minus_smrls_raw_keys": float(np.abs(pf - pr_raw).max()),
            "mean_key_norm": float(np.linalg.norm(sx, axis=-1).mean()),
        }
    rng = np.random.default_rng(0)
    d, k = 16, 24
    w_true = rng.normal(size=(d, d))
    sxa = rng.normal(size=(1, k, d)).astype(np.float32)
    sxa /= np.linalg.norm(sxa, axis=-1, keepdims=True) + 1e-8
    sya = np.einsum("ij,bkj->bki", w_true, sxa).astype(np.float32)
    qxa = rng.normal(size=(1, d)).astype(np.float32)
    qxa /= np.linalg.norm(qxa) + 1e-8
    truth = qxa[0] @ w_true.T
    truth /= np.linalg.norm(truth)
    pinv = (np.linalg.pinv(sxa[0].astype(np.float64)) @ sya[0].astype(np.float64)).T @ qxa[0]
    pinv /= np.linalg.norm(pinv)
    out["algebraic_probe"] = {
        "d": d, "k": k, "keys_prenormalized": True, "noiseless": True, "overdetermined": k > d,
        "cos_plain_pinv_vs_truth": float(pinv @ truth),
        "cos_fused_vs_smrls": fused_mod.algebraic_fused_vs_rls_cos(seed=0),
    }
    return out


def spectral(seed: int) -> dict:
    n_cab, n_slot, d, T = 32, 16, 64, 4
    lat = OrthoNormLattice(n_cab, n_slot, d, seed)
    parent = make_parent(n_cab)
    unseen = len(LAWS) - 1
    arms = {}
    common = dict(n_demos=128, n_queries=48, T=T)
    arms["adaptive_smrls(published_stable)"] = eval_rollout_arm(
        lat, parent, unseen, rng=np.random.default_rng(seed + 11), beta=None, unit_keys=True, **common
    )
    for b in (0.5, 1.0, 1.5, 2.0):
        arms[f"householder_unit_beta{b}"] = eval_rollout_arm(
            lat, parent, unseen, rng=np.random.default_rng(seed + 11), beta=b, unit_keys=True, **common
        )
    arms["beta3_unit(published_unstable)"] = eval_rollout_arm(
        lat, parent, unseen, rng=np.random.default_rng(seed + 11), beta=3.0, unit_keys=True, **common
    )

    # S2 batch ridge on identical demos/queries (replicate eval_rollout_arm RNG order)
    rng = np.random.default_rng(seed + 11)
    cabs, slots = np.arange(n_cab), np.arange(n_slot)
    dc = rng.choice(cabs, size=128)
    ds = rng.choice(slots, size=128)
    sx = lat.pack(dc, ds)
    yc, ys = zip(*[apply_law_cs(int(dc[i]), int(ds[i]), LAWS[unseen], parent, n_slot) for i in range(128)])
    sy = lat.pack(np.array(yc), np.array(ys))
    sxn = sx / (np.linalg.norm(sx, axis=-1, keepdims=True) + 1e-12)
    W = (np.linalg.solve(sxn.T.astype(np.float64) @ sxn + 1e-2 * np.eye(d), sxn.T.astype(np.float64) @ sy)).T
    ok4, covered = [], []
    for _ in range(48):
        c0, s0 = int(rng.choice(cabs)), int(rng.choice(slots))
        x0 = lat.pack(np.array([c0]), np.array([s0]))[0]
        pred = rollout_with_S(W, x0, T=T, unit_query=False)
        cc, ss = c0, s0
        chain = [c0]
        for _t in range(T):
            cc, ss = apply_law_cs(cc, ss, LAWS[unseen], parent, n_slot)
            chain.append(cc)
        ok4.append(int(addr_of(lat, pred[T]) == cc * n_slot + ss))
        covered.append(all(c in set(dc.tolist()) for c in chain[:-1]))
    ok4, covered = np.array(ok4), np.array(covered)

    # S3 linearity of unseen law on the full catalog
    allc = np.repeat(np.arange(n_cab), n_slot)
    alls = np.tile(np.arange(n_slot), n_cab)
    X = lat.pack(allc, alls).astype(np.float64)
    yc2, ys2 = zip(*[apply_law_cs(int(allc[i]), int(alls[i]), LAWS[unseen], parent, n_slot) for i in range(len(allc))])
    Y = lat.pack(np.array(yc2), np.array(ys2)).astype(np.float64)
    Wstar = np.linalg.lstsq(X, Y, rcond=None)[0]
    resid = float(np.linalg.norm(X @ Wstar - Y) / np.linalg.norm(Y))
    return {
        "seed": seed,
        "unseen_law": LAWS[unseen],
        "rollout_t4": {k: {"t4_addr": v["t4_addr"], "t4_path_cos": v["t4_path_cos"], "t1_addr": v["t1_addr"]} for k, v in arms.items()},
        "batch_ridge_unitkeys_t4_addr": float(ok4.mean()),
        "batch_ridge_t4_addr_if_chain_cabinets_in_demos": float(ok4[covered].mean()) if covered.any() else None,
        "batch_ridge_t4_addr_if_not_covered": float(ok4[~covered].mean()) if (~covered).any() else None,
        "frac_queries_chain_covered": float(covered.mean()),
        "unseen_law_linear_relative_residual": resid,
        "catalog_rank": int(np.linalg.matrix_rank(X)),
    }


def ces_wrong_law(seed: int) -> dict:
    n_cab, n_slot, d = 32, 16, 64
    rng = np.random.default_rng(seed)
    lat = OrthoNormLattice(n_cab, n_slot, d, seed)
    parent = make_parent(n_cab)
    unseen = len(LAWS) - 1
    known = list(range(unseen))
    xs, ys, ls = [], [], []
    for li in known:
        c = rng.integers(0, n_cab, size=2048 // len(known))
        s = rng.integers(0, n_slot, size=len(c))
        yc, ys_ = zip(*[apply_law_cs(int(c[i]), int(s[i]), LAWS[li], parent, n_slot) for i in range(len(c))])
        xs.append(lat.pack(c, s))
        ys.append(lat.pack(np.array(yc), np.array(ys_)))
        ls.append(np.full(len(c), li))
    torch.manual_seed(seed)
    ces = DiscreteLawCES(d, n_laws=len(LAWS), hidden=128)
    train_known_ces(ces, np.concatenate(xs), np.concatenate(ys), np.concatenate(ls), epochs=12, seed=seed + 3, device=torch.device("cpu"))
    c = rng.integers(0, n_cab, size=256)
    s = rng.integers(0, n_slot, size=256)
    x = lat.pack(c, s)
    with torch.no_grad():
        pred = ces.predict(torch.tensor(x), torch.zeros(256, dtype=torch.long)).numpy()
    tgt_unseen = [apply_law_cs(int(c[i]), int(s[i]), LAWS[unseen], parent, n_slot) for i in range(256)]
    tgt_plus1 = [apply_law_cs(int(c[i]), int(s[i]), LAWS[0], parent, n_slot) for i in range(256)]
    a = np.array([addr_of(lat, p) for p in pred])
    return {
        "seed": seed,
        "law_id_fed_for_no_law_eval": LAWS[0],
        "addr_acc_vs_unseen_hypernym_targets": float(np.mean(a == np.array([u * n_slot + v for u, v in tgt_unseen]))),
        "addr_acc_vs_plus1_targets": float(np.mean(a == np.array([u * n_slot + v for u, v in tgt_plus1]))),
    }


def main() -> None:
    torch.set_num_threads(2)
    out = {
        "F1_p_dead": [f1_p_dead(s) for s in (0, 1)],
        "F4_polarity_float_noise": [f4_polarity_is_float_noise(s) for s in (0, 1)],
        "F2_F3_fused_vs_ridge": f2_f3_fused_vs_ridge(),
        "S_spectral": [spectral(s) for s in (0, 1)],
        "S4_ces_wrong_law": [ces_wrong_law(s) for s in (0, 1)],
    }
    out_path("fused_spectral_forensics.json").write_text(json.dumps(out, indent=2, default=float))
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
