#!/usr/bin/env python3
"""Honest half_icl labeling (fix: ridge regression is a textbook method, not an IMM method).

IMM-49/51 reported `best_imm` on half_icl as the max over Procrustes, ridge, delta-LMS
and sequential delta-LMS; the winner was ridge, and "IMM beats the Transformer"
rested on it. Here every arm declares the components it uses at inference and its
family follows from them (an arm is "imm" only if it uses an IMM component), the
best arm is picked on validation episodes (train walks, fresh maps), and the
comparison with the Transformer uses the fairly trained peers of tf_icl_peers.py on
the same honest held episodes (no demo shares the query's x- or y-address).
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from fused_nrls import nrls_predict, to_jsonable
from gates import POOLED, PROTOCOL, SEEDS, judge
from half_icl_world import build_world, episode_sets, per_item, same_address_demos, summarize
from paths import HERE, out_path
from stats import mcnemar, rate

from experiment_controlled_emb_loop14_icl_closedform import predict_closedform
from experiment_fair_tf_benchmark import score
from experiment_shared_rls_delta_layer import fused_sm_delta_predict

HI = PROTOCOL["half_icl"]
IMM_COMPONENTS = frozenset({"lattice_snap", "law_bank", "invent_bind", "mu_birth"})
COMPONENTS = {
    "procrustes": ["procrustes"],
    "ridge": ["ridge"],
    "delta_lms": ["nlms"],
    "seq_delta_lms": ["nlms"],
    "sm_rls_imm51_fused": ["sherman_morrison_rls"],
    "nrls_fused_fixed": ["normalized_rls"],
    "knn_copy": ["nearest_neighbour"],
    "ridge_lattice_snap": ["ridge", "lattice_snap"],
    "law_bank_train_walks": ["law_bank"],
}
PUBLISHED_ARMS = ("procrustes", "ridge", "delta_lms", "seq_delta_lms")


def delta_lms_predict(sx, sy, qx, *, n_passes: int = 4, eta: float = 1.0, beta_max: float = 1.0) -> np.ndarray:
    """Copy of experiment_public_best_method_benchmark.delta_lms_predict (PR #37, 12ee93e)."""
    b, k, d = sx.shape
    out = np.zeros((b, d), dtype=np.float32)
    beta = float(min(max(eta, 0.0), beta_max))
    for bi in range(b):
        w = np.zeros((d, d), dtype=np.float64)
        for _ in range(n_passes):
            for i in range(k):
                x = sx[bi, i].astype(np.float64)
                y = sy[bi, i].astype(np.float64)
                w += beta * np.outer(y - (w @ x), x) / (float(x @ x) + 1e-12)
        pred = (w @ qx[bi].astype(np.float64)).astype(np.float32)
        out[bi] = pred / (float(np.linalg.norm(pred)) + 1e-8)
    return out


def knn_copy(sx, sy, qx) -> np.ndarray:
    sxn = sx / (np.linalg.norm(sx, axis=-1, keepdims=True) + 1e-8)
    qn = qx / (np.linalg.norm(qx, axis=-1, keepdims=True) + 1e-8)
    j = np.einsum("bkd,bd->bk", sxn, qn).argmax(-1)
    return sy[np.arange(len(sy)), j]


def lattice_snap(tok, pred: np.ndarray) -> np.ndarray:
    return tok.compose(tok.encode_vec(pred, method="factorized"))


def train_walk_maps(w: dict) -> np.ndarray:
    maps = []
    for t in sorted(w["train_w"]):
        rows = w["tr_half"][w["wid"][w["tr_half"]] == t]
        x, y = w["x"][rows].astype(np.float64), w["y"][rows].astype(np.float64)
        maps.append(np.linalg.solve(x.T @ x + 1e-2 * np.eye(x.shape[1]), x.T @ y).T)
    return np.stack(maps)


def law_bank_predict(bank: np.ndarray, sx, sy, qx) -> np.ndarray:
    """Pick the train-walk map that best fits the demos (IMM law bank), apply it to the query."""
    fit = np.einsum("mij,bkj->bmki", bank, sx)
    err = ((fit - sy[:, None]) ** 2).sum(axis=(-1, -2))
    best = err.argmin(-1)
    return np.einsum("bij,bj->bi", bank[best], qx).astype(np.float32)


def arm_registry(w: dict) -> dict:
    tok = w["tok"]
    bank = train_walk_maps(w)

    def ridge(sx, sy, qx):
        return predict_closedform(qx, sx, sy, method="ridge")

    return {
        "procrustes": lambda sx, sy, qx: predict_closedform(qx, sx, sy, method="procrustes"),
        "ridge": ridge,
        "delta_lms": lambda sx, sy, qx: delta_lms_predict(sx, sy, qx, n_passes=4),
        "seq_delta_lms": lambda sx, sy, qx: delta_lms_predict(sx, sy, qx, n_passes=2),
        "sm_rls_imm51_fused": fused_sm_delta_predict,
        "nrls_fused_fixed": nrls_predict,
        "knn_copy": knn_copy,
        "ridge_lattice_snap": lambda sx, sy, qx: lattice_snap(tok, ridge(sx, sy, qx)),
        "law_bank_train_walks": lambda sx, sy, qx: law_bank_predict(bank, sx, sy, qx),
    }


def family(components: list[str]) -> str:
    return "imm" if IMM_COMPONENTS & set(components) else "textbook"


def same_address_demos_by_vector(tok, ep: dict) -> dict:
    """Demos sharing the query's x- or y-address, read off the vectors (published episodes carry no row ids)."""
    ax = tok.encode_vec(ep["sx"].reshape(-1, ep["sx"].shape[-1]), method="factorized").reshape(ep["sx"].shape[:2])
    ay = tok.encode_vec(ep["sy"].reshape(-1, ep["sy"].shape[-1]), method="factorized").reshape(ep["sy"].shape[:2])
    qa = tok.encode_vec(ep["qx"], method="factorized")
    qb = tok.encode_vec(ep["qy"], method="factorized")
    hit = (ax == qa[:, None]) | (ay == qb[:, None])
    return {"demos": int(hit.sum()), "episodes_with_one": int(hit.any(-1).sum()), "episodes": int(len(hit))}


def run_seed(seed: int) -> dict:
    w = build_world(seed)
    sets = episode_sets(w)
    reg = arm_registry(w)
    out: dict = {"seed": seed, "arms": {}, "labels": {a: family(COMPONENTS[a]) for a in reg}, "components": COMPONENTS}
    for a, predict in reg.items():
        out["arms"][a] = {}
        for s, ep in sets.items():
            it = per_item(w["tok"], predict(ep["sx"], ep["sy"], ep["qx"]), ep["qy"])
            out["arms"][a][s] = {"summary": summarize(it), "ok80": it["ok80"].astype(np.int8).tolist(), "ok_addr": it["ok_addr"].astype(np.int8).tolist()}
    out["honest_same_address_demos"] = same_address_demos(w, sets["honest"])
    out["same_address_demos_by_vector"] = {s: same_address_demos_by_vector(w["tok"], sets[s]) for s in ("published", "honest")}
    val = sets["val"]
    out["held_rows_used_for_selection"] = int(np.isin(w["wid"][val["demo_rows"]], list(w["held_w"])).sum() + np.isin(w["wid"][val["query_rows"]], list(w["held_w"])).sum())
    if seed in SEEDS["published"]:
        ep = sets["published"]
        out["published_rows"] = {a: score(w["tok"], reg[a](ep["sx"], ep["sy"], ep["qx"]), ep["qy"]) for a in PUBLISHED_ARMS}
    return out


def load_tf(seeds) -> dict | None:
    runs = {}
    for s in seeds:
        p = out_path(f"tf_icl_peers_seed{s}.json")
        if not p.exists():
            return None
        runs[s] = json.loads(p.read_text())
    return runs


def metrics(runs: list[dict], tf_runs: list[dict] | None) -> dict:
    def cat(arm: str, s: str, key: str = "ok80", src: list[dict] = runs) -> np.ndarray:
        return np.concatenate([np.asarray(r["arms"][arm][s][key], dtype=bool) for r in src])

    labels = runs[0]["labels"]
    arms = list(runs[0]["arms"])
    val = {a: float(cat(a, "val").mean()) for a in arms}
    winner = max(arms, key=lambda a: val[a])
    best_imm = max((a for a in arms if labels[a] == "imm"), key=lambda a: val[a], default=None)
    best_textbook = max((a for a in arms if labels[a] == "textbook"), key=lambda a: val[a])
    m = {
        "honest_same_address_demos": sum(r["honest_same_address_demos"] for r in runs),
        "held_rows_used_for_selection": sum(r["held_rows_used_for_selection"] for r in runs),
        "n_textbook_arms_labeled_imm": sum(labels[a] == "imm" and not (IMM_COMPONENTS & set(runs[0]["components"][a])) for a in arms),
        "same_address_demos_by_vector": {s: sum(r["same_address_demos_by_vector"][s]["demos"] for r in runs) for s in ("published", "honest")},
        "max_closed_form_acc80_noise_demos": max(float(cat(a, "noise").mean()) for a in arms),
        "max_closed_form_acc80_wrong_walk": max(float(cat(a, "wrong").mean()) for a in arms),
        "val_acc80": val,
        "winner_by_val": winner,
        "winner_family": labels[winner],
        "best_imm_by_val": best_imm,
        "best_textbook_by_val": best_textbook,
        "labels": labels,
        "honest": {a: {"family": labels[a], "acc_cos80": rate(cat(a, "honest")), "addr_acc": rate(cat(a, "honest", "ok_addr"))} for a in arms},
        "published_episodes": {a: {"acc_cos80": rate(cat(a, "published")), "addr_acc": rate(cat(a, "published", "ok_addr"))} for a in arms},
        "imm_margin_acc80_over_best_tf": None,
        "imm_vs_best_tf_mcnemar_p": None,
    }
    if tf_runs is not None:
        peers = [p for p in PROTOCOL["tf_icl"]["peers"] if p != "composetf_published"]
        tf_val = {p: float(cat(p, "val", src=tf_runs).mean()) for p in peers}
        best_tf = max(peers, key=lambda p: tf_val[p])
        tf_ok = cat(best_tf, "honest", src=tf_runs)
        m["best_fair_tf"] = best_tf
        m["best_fair_tf_honest"] = rate(tf_ok)
        tb = cat(best_textbook, "honest")
        m["textbook_winner_vs_best_tf"] = {"arm": best_textbook, "margin": float(tb.mean() - tf_ok.mean()), "mcnemar": mcnemar(tb, tf_ok)}
        m["published_ridge_vs_published_tf"] = {
            "ridge_published_episodes": rate(cat("ridge", "published")),
            "composetf_published_published_episodes": rate(cat("composetf_published", "published", src=tf_runs)),
        }
        if best_imm is not None:
            im = cat(best_imm, "honest")
            m["best_imm_vs_best_tf"] = {"arm": best_imm, "margin": float(im.mean() - tf_ok.mean()), "mcnemar": mcnemar(im, tf_ok)}
        if labels[winner] == "imm":
            win = cat(winner, "honest")
            m["imm_margin_acc80_over_best_tf"] = float(win.mean() - tf_ok.mean())
            m["imm_vs_best_tf_mcnemar_p"] = mcnemar(win, tf_ok)["p"]
    return m


def published_metrics(runs: dict) -> dict:
    ref = json.loads((HERE / "review_reference.json").read_text())["imm49_public_best_half_icl"]["per_seed"]
    diffs = []
    for s in SEEDS["published"]:
        for a in PUBLISHED_ARMS:
            mine, theirs = runs[s]["published_rows"][a], ref[str(s)]["candidates"][a]
            diffs += [abs(mine[k] - theirs[k]) for k in ("acc_cos80", "acc_cos50", "addr_acc", "emb_cos")]
    return {
        "repro_max_abs_diff": max(diffs),
        "published_best_imm_who": {str(s): ref[str(s)]["best_imm_who"] for s in SEEDS["published"]},
        "published_best_imm_family": {str(s): family(COMPONENTS[ref[str(s)]["best_imm_who"]]) for s in SEEDS["published"]},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="*", default=list(POOLED))
    ap.add_argument("--out", default="half_icl_honest.json")
    args = ap.parse_args()
    runs = {s: run_seed(s) for s in args.seeds}
    payload = {"title": "Honest half_icl labeling", "protocol": HI, "seeds": args.seeds}
    if set(POOLED) <= set(runs):
        tf_all = load_tf(POOLED)
        pooled = metrics([runs[s] for s in POOLED], [tf_all[s] for s in POOLED] if tf_all else None)
        blind = metrics([runs[s] for s in SEEDS["blind"]], [tf_all[s] for s in SEEDS["blind"]] if tf_all else None)
        published = published_metrics(runs)
        payload.update({"pooled": pooled, "blind": blind, "published": published, "judgement": judge("half_icl", {"pooled": pooled, "blind": blind, "published": published})})
        print(json.dumps(payload["judgement"]["claims"], indent=1))
    else:
        tf = load_tf(args.seeds)
        m = metrics(list(runs.values()), list(tf.values()) if tf else None)
        print(json.dumps({k: v for k, v in m.items() if k not in ("honest", "published_episodes")}, indent=1, default=float))
        print(json.dumps({a: (v["family"], round(v["acc_cos80"]["p"], 3), round(v["addr_acc"]["p"], 3)) for a, v in m["honest"].items()}, indent=0))
    payload["per_seed"] = runs
    out_path(args.out).write_text(json.dumps(to_jsonable(payload), default=float))


if __name__ == "__main__":
    main()
