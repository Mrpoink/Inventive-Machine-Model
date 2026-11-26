#!/usr/bin/env python3
"""Hostile forensics on the IMM-49 public half_icl / walks claims.

Rebuilds the exact fair-budget episodes (seeds 0,1) used by
experiment_public_best_method_benchmark.run_fair_best_seed, asserts the
published ridge / Procrustes acc@0.8 reproduce bit-for-bit, then attacks:

  A. coverage   — is ridge success explained by "query cabinet appears in demos"?
  B. near-dup   — demos sharing the query's lattice address (same (c,s), new noise)
  C. baselines  — kNN-copy, Hebbian (= one untrained linear-attention layer),
                  OLS min-norm, ridge λ sweep; none contain any IMM component
  D. misspec    — truth W = 0.75Q + 0.25I is NOT orthogonal; with orthogonal truth
                  does Procrustes catch ridge? (is the "+0.172 beat" a DGP artifact?)
  E. stats      — Wilson CIs, McNemar ridge vs Procrustes, fused − ridge
  F. TF-ICL     — optimizer steps and distinct meta-train tasks the TF peer got
  G. walks TF   — fraction of test word-ids / addresses seen in training
"""

from __future__ import annotations

import json
import math

import numpy as np

from paths import WORDS, out_path

from experiment_controlled_emb_loop13_icl_tokenizer import ortho_maps  # noqa: E402
from experiment_controlled_emb_loop14_icl_closedform import predict_closedform  # noqa: E402
from experiment_fair_tf_benchmark import build_episodes, per_example_cos, score  # noqa: E402
from experiment_imm3_public_recheck import PUBLISHED  # noqa: E402
from experiment_open_english_walks_compare import (  # noqa: E402
    build_open_english_tokenizer,
    make_dataset,
)
from experiment_shared_rls_delta_layer import fused_sm_delta_predict  # noqa: E402

BF = PUBLISHED["fair_tf"]["budget"]
K = 32
N_EPS = 64
PUBLISHED_ACC = {  # experiment_public_best_method_fair.json, per seed
    0: {"ridge": 0.734375, "procrustes": 0.59375},
}
PUBLISHED_MEAN = {"ridge": 0.7265625, "procrustes": 0.5546875, "fused": 0.734375}


def wilson(p: float, n: int, z: float = 1.96) -> tuple[float, float]:
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def episodes_with_idx(wids, walk_set, k, n_eps, rng):
    """Replicates build_episodes RNG calls exactly, returning row indices."""
    pools = {w: [] for w in walk_set}
    for i in range(len(wids)):
        w = int(wids[i])
        if w in pools:
            pools[w].append(i)
    walks = [w for w in walk_set if len(pools[w]) >= k + 1]
    out = []
    for _ in range(n_eps):
        w = int(rng.choice(walks))
        idxs = rng.choice(pools[w], size=k + 1, replace=False)
        out.append((w, idxs[:-1], idxs[-1]))
    return out, pools


def norm_rows(p):
    return p / (np.linalg.norm(p, axis=-1, keepdims=True) + 1e-8)


def knn_copy(sx, sy, qx):
    out = []
    for b in range(len(qx)):
        sims = norm_rows(sx[b]) @ (qx[b] / (np.linalg.norm(qx[b]) + 1e-8))
        out.append(sy[b][int(np.argmax(sims))])
    return np.stack(out)


def hebbian(sx, sy, qx):
    # One linear-attention layer with identity W_K=W_Q=W_V: y_hat = Σ_i y_i (x_i·q)
    return np.einsum("bkd,bk->bd", sy, np.einsum("bkd,bd->bk", sx, qx))


def ols_minnorm(sx, sy, qx):
    out = []
    for b in range(len(qx)):
        w = np.linalg.pinv(sx[b].astype(np.float64)) @ sy[b].astype(np.float64)
        out.append(qx[b].astype(np.float64) @ w)
    return np.stack(out).astype(np.float32)


def run_seed(seed: int, orthogonal_truth: bool = False) -> dict:
    tok, ameta = build_open_english_tokenizer(
        WORDS, BF["n_vocab"], BF["n_cabinets"], BF["n_slots"], BF["d"], seed
    )
    maps = ortho_maps(BF["n_walks"], BF["d"], seed + 7)
    if orthogonal_truth:
        rng_q = np.random.default_rng(seed + 7)
        maps = []
        for _ in range(BF["n_walks"]):
            q, _ = np.linalg.qr(rng_q.normal(0, 1, size=(BF["d"], BF["d"])))
            maps.append(q.astype(np.float32))
    all_w = set(range(BF["n_walks"]))
    train_w = set(range(0, BF["n_walks"], 2))
    held_w = all_w - train_w
    x, y, wid, tids, ntids, w2i, i2w = make_dataset(
        tok, maps, BF["n_train"] + BF["n_test"], seed + 2, walk_allow=all_w
    )
    addr = np.array([tok.word_to_addr[i2w[int(t)]] for t in tids], dtype=np.int64)
    cab = addr // tok.n_slots
    slot = addr % tok.n_slots

    sx, sy, qx, qy = build_episodes(
        x, y, wid, held_w, K, N_EPS, np.random.default_rng(seed + 50)
    )
    eps, pools = episodes_with_idx(wid, held_w, K, N_EPS, np.random.default_rng(seed + 50))
    sx2 = np.stack([x[d] for _, d, _ in eps])
    qx2 = np.stack([x[q] for _, _, q in eps])
    assert np.array_equal(sx, sx2) and np.array_equal(qx, qx2), "episode replication drifted"

    preds = {
        "ridge_l1e-2(published IMM best)": predict_closedform(qx, sx, sy, method="ridge"),
        "procrustes(published prior geom)": predict_closedform(qx, sx, sy, method="procrustes"),
        "fused_sm_delta(IMM-51)": fused_sm_delta_predict(sx, sy, qx),
        "knn_copy(nearest demo y)": knn_copy(sx, sy, qx),
        "hebbian(untrained linear attention)": hebbian(sx, sy, qx),
        "ols_minnorm(pinv)": ols_minnorm(sx, sy, qx),
    }
    for lam in (1e-4, 1e-1, 1.0):
        preds[f"ridge_l{lam:g}"] = predict_closedform(qx, sx, sy, method="ridge", ridge=lam)
    scored = {k: score(tok, v, qy) for k, v in preds.items()}
    per_ep = {k: per_example_cos(v, qy) >= 0.8 for k, v in preds.items()}

    q_cab = np.array([cab[q] for _, _, q in eps])
    q_slot = np.array([slot[q] for _, _, q in eps])
    q_addr = np.array([addr[q] for _, _, q in eps])
    cab_cov = np.array([q_cab[i] in set(cab[d]) for i, (_, d, _) in enumerate(eps)])
    slot_cov = np.array([q_slot[i] in set(slot[d]) for i, (_, d, _) in enumerate(eps)])
    addr_dup = np.array([q_addr[i] in set(addr[d]) for i, (_, d, _) in enumerate(eps)])

    # B. near-dup control: same queries, demos resampled excluding same-address rows
    rng_b = np.random.default_rng(seed + 950)
    sx_nd, sy_nd = [], []
    for (w, _d, q) in eps:
        pool = [i for i in pools[w] if i != q and addr[i] != addr[q]]
        ch = rng_b.choice(pool, size=K, replace=False)
        sx_nd.append(x[ch])
        sy_nd.append(y[ch])
    sx_nd, sy_nd = np.stack(sx_nd), np.stack(sy_nd)
    nodup = {
        "ridge": score(tok, predict_closedform(qx, sx_nd, sy_nd, method="ridge"), qy),
        "procrustes": score(tok, predict_closedform(qx, sx_nd, sy_nd, method="procrustes"), qy),
    }

    # intrinsic rank of one held walk's lattice inputs
    w0 = sorted(held_w)[0]
    rows = np.array(pools[w0])
    uniq = np.unique(addr[rows])
    clean = np.stack([tok.mu[a // tok.n_slots] + tok.sigma[a % tok.n_slots] for a in uniq])
    sv = np.linalg.svd(clean - 0.0, compute_uv=False)
    rank = int((sv > 1e-3 * sv[0]).sum())

    ridge_ok = per_ep["ridge_l1e-2(published IMM best)"]
    proc_ok = per_ep["procrustes(published prior geom)"]
    fused_ok = per_ep["fused_sm_delta(IMM-51)"]
    return {
        "seed": seed,
        "orthogonal_truth": orthogonal_truth,
        "assignment_rt": ameta["roundtrip_factorized"],
        "scores": scored,
        "per_episode_ok": {k: v.astype(int).tolist() for k, v in per_ep.items()},
        "coverage": {
            "query_cabinet_in_demos_frac": float(cab_cov.mean()),
            "query_slot_in_demos_frac": float(slot_cov.mean()),
            "query_address_dup_in_demos_frac": float(addr_dup.mean()),
            "ridge_acc80_if_cab_covered": float(ridge_ok[cab_cov].mean()) if cab_cov.any() else None,
            "ridge_acc80_if_cab_not_covered": float(ridge_ok[~cab_cov].mean()) if (~cab_cov).any() else None,
            "n_cab_covered": int(cab_cov.sum()),
            "ridge_acc80_if_addr_dup": float(ridge_ok[addr_dup].mean()) if addr_dup.any() else None,
            "ridge_acc80_if_no_addr_dup": float(ridge_ok[~addr_dup].mean()) if (~addr_dup).any() else None,
            "procrustes_acc80_if_cab_covered": float(proc_ok[cab_cov].mean()) if cab_cov.any() else None,
            "procrustes_acc80_if_cab_not_covered": float(proc_ok[~cab_cov].mean()) if (~cab_cov).any() else None,
        },
        "nodup_resampled": nodup,
        "held_walk_lattice_rank": {"walk": int(w0), "n_unique_addr": int(len(uniq)), "rank": rank, "d": int(BF["d"])},
        "_ok": {"ridge": ridge_ok, "proc": proc_ok, "fused": fused_ok},
    }


def walks_id_overlap(seed: int) -> dict:
    """Walks protocol: TinyTransformerLM sees word ids; EmbMiddle sees x=mu_c+sigma_s."""
    tok, _ = build_open_english_tokenizer(
        WORDS, BF["n_vocab"], BF["n_cabinets"], BF["n_slots"], BF["d"], seed
    )
    maps = ortho_maps(BF["n_walks"], BF["d"], seed + 7)
    all_w = set(range(BF["n_walks"]))
    x, y, wid, tids, ntids, w2i, i2w = make_dataset(
        tok, maps, BF["n_train"] + BF["n_test"], seed + 2, walk_allow=all_w
    )
    rng = np.random.default_rng(seed + 3)
    perm = rng.permutation(len(x))
    tr, te = perm[: BF["n_train"]], perm[BF["n_train"]: BF["n_train"] + BF["n_test"]]
    held = set(range(1, BF["n_walks"], 2))
    te_held = te[np.isin(wid[te], list(held))]
    addr = np.array([tok.word_to_addr[i2w[int(t)]] for t in tids])
    tr_ids, tr_addr = set(tids[tr].tolist()), set(addr[tr].tolist())
    return {
        "seed": seed,
        "test_held_word_id_seen_in_train": float(np.mean([t in tr_ids for t in tids[te_held]])),
        "test_held_address_seen_in_train": float(np.mean([a in tr_addr for a in addr[te_held]])),
        "n_test_held": int(len(te_held)),
        "words_per_occupied_address": float(len(tok.word_to_addr) / max(1, len(set(tok.word_to_addr.values())))),
    }


def main() -> None:
    out: dict = {"protocol": "fair_budget_walks (n_walks=8, K=32, 64 eps/seed, seeds 0,1)"}
    runs = [run_seed(0), run_seed(1)]
    for r in runs:
        if r["seed"] in PUBLISHED_ACC:
            for k, key in (("ridge", "ridge_l1e-2(published IMM best)"), ("procrustes", "procrustes(published prior geom)")):
                assert abs(r["scores"][key]["acc_cos80"] - PUBLISHED_ACC[r["seed"]][k]) < 1e-12, (k, r["scores"][key])
    mean = {
        k: {
            m: float(np.mean([r["scores"][k][m] for r in runs]))
            for m in ("acc_cos80", "acc_cos50", "addr_acc", "emb_cos")
        }
        for k in runs[0]["scores"]
    }
    assert abs(mean["ridge_l1e-2(published IMM best)"]["acc_cos80"] - PUBLISHED_MEAN["ridge"]) < 1e-12
    assert abs(mean["procrustes(published prior geom)"]["acc_cos80"] - PUBLISHED_MEAN["procrustes"]) < 1e-12
    assert abs(mean["fused_sm_delta(IMM-51)"]["acc_cos80"] - PUBLISHED_MEAN["fused"]) < 1e-12
    out["reproduced_published_bitmatch"] = True
    out["mean_scores"] = mean

    ridge = np.concatenate([r["_ok"]["ridge"] for r in runs])
    proc = np.concatenate([r["_ok"]["proc"] for r in runs])
    fused = np.concatenate([r["_ok"]["fused"] for r in runs])
    n = len(ridge)
    b = int((ridge & ~proc).sum())
    c = int((~ridge & proc).sum())
    mcn_p = math.erfc(abs(b - c) / math.sqrt(max(b + c, 1)) / math.sqrt(2)) if (b + c) else 1.0
    out["stats"] = {
        "n_episodes_total": n,
        "ridge_acc80": float(ridge.mean()),
        "ridge_wilson95": wilson(float(ridge.mean()), n),
        "procrustes_acc80": float(proc.mean()),
        "procrustes_wilson95": wilson(float(proc.mean()), n),
        "mcnemar_ridge_only": b,
        "mcnemar_proc_only": c,
        "mcnemar_p_normal_approx": mcn_p,
        "fused_minus_ridge_episodes": int(fused.sum() - ridge.sum()),
        "fused_vs_ridge_discordant": int((fused != ridge).sum()),
    }
    out["coverage"] = [r["coverage"] for r in runs]
    out["nodup_resampled"] = [r["nodup_resampled"] for r in runs]
    out["held_walk_lattice_rank"] = [r["held_walk_lattice_rank"] for r in runs]

    orth = [run_seed(0, orthogonal_truth=True), run_seed(1, orthogonal_truth=True)]
    out["orthogonal_truth_control"] = {
        k: float(np.mean([r["scores"][k]["acc_cos80"] for r in orth]))
        for k in ("ridge_l1e-2(published IMM best)", "procrustes(published prior geom)", "hebbian(untrained linear attention)", "knn_copy(nearest demo y)")
    }

    out["tf_icl_budget"] = {
        "train_tf_icl_optimizer_steps": 8,
        "derivation": "train_tf_icl: one AdamW step per epoch on one batch of n_icl_train_eps=64 episodes; icl_epochs=8 (experiment_public_best_method_benchmark defaults) -> 8 steps",
        "distinct_meta_train_tasks": len(range(0, BF["n_walks"], 2)),
        "garg_style_claim_in_docstring": True,
        "fresh_task_per_episode": False,
        "beat_vs_tf_threshold": "best_imm_icl > published TF (0.0) + 0.01",
    }
    out["walks_id_overlap"] = [walks_id_overlap(0), walks_id_overlap(1)]
    for r in runs + orth:
        r.pop("_ok", None)
    out["runs"] = runs
    out["orthogonal_truth_runs"] = orth
    out_path("public_forensics.json").write_text(json.dumps(out, indent=2, default=float))
    print(json.dumps({k: out[k] for k in ("reproduced_published_bitmatch", "mean_scores", "stats", "coverage", "nodup_resampled", "held_walk_lattice_rank", "orthogonal_truth_control", "walks_id_overlap")}, indent=1, default=float))


if __name__ == "__main__":
    main()
