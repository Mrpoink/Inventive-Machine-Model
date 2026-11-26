#!/usr/bin/env python3
"""CES law-id fairness (fix: every learned arm gets the law-id; one parameter-free readout).

IMM-44 compared its law-id-conditioned contractive-ES candidate against baselines
that were denied the law-id (soft_snap mixes over laws; the point middle saw five
laws mixed with no law input). Here every learned arm is the same EnergyScoreHead
with the law-id as input, the readout is the parameter-free lattice decode for every
arm, the best point baseline is picked on validation starts, and the comparison is
repeated on starts outside the training cabinets / slots.
"""

from __future__ import annotations

import argparse
import inspect
import json

import numpy as np
import torch

from fused_nrls import to_jsonable
from gates import POOLED, PROTOCOL, SEEDS, judge
from paths import HERE, out_path
from stats import mcnemar, rate

from experiment_contractive_es_emit import (
    LAWS,
    CatalogEmit,
    EnergyScoreHead,
    OrthoNormLattice,
    acc,
    apply_law_cs,
    free_es_rollout,
    gold_rollout,
    make_law_batch,
    make_parent,
    make_unroll_batch,
    predict_addr,
    sample_cs,
    train_contractive_es_bptt,
    train_emit,
)

CE = PROTOCOL["ces"]
DEV = torch.device("cpu")
N_CAB, N_SLOT, D, T, HIDDEN = 32, 16, 64, 4, 256
TRAIN_CABS = np.arange(24)
TRAIN_SLOTS = np.arange(14)
N_LAWS = len(LAWS)


def uses_law_id(model: torch.nn.Module) -> bool:
    return "law_id" in inspect.signature(type(model).forward).parameters


def gold_next(c: np.ndarray, s: np.ndarray, law: np.ndarray, parent) -> tuple[np.ndarray, np.ndarray]:
    out = [apply_law_cs(int(a), int(b), LAWS[int(li)], parent, N_SLOT) for a, b, li in zip(c, s, law)]
    return np.array([o[0] for o in out]), np.array([o[1] for o in out])


def train_point(model: EnergyScoreHead, x, law, y, epochs: int, seed: int) -> None:
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    g = torch.Generator().manual_seed(seed)
    xt, lt, yt = torch.tensor(x), torch.tensor(law), torch.tensor(y)
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(len(xt), generator=g)
        for i in range(0, len(xt), 128):
            idx = perm[i : i + 128]
            loss = ((model.predict(xt[idx], lt[idx]) - yt[idx]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()


def train_bptt_mse(model: EnergyScoreHead, seqs, laws, tau: float, epochs: int, seed: int) -> None:
    """train_contractive_es_bptt with MSE on loc in place of the energy score."""
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    g = torch.Generator().manual_seed(seed)
    x0 = torch.tensor(seqs[0])
    targets = [torch.tensor(seqs[t]) for t in range(1, len(seqs))]
    lt = torch.tensor(laws, dtype=torch.long)
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(len(x0), generator=g)
        for i in range(0, len(x0), 128):
            idx = perm[i : i + 128]
            cur = x0[idx] + torch.randn_like(x0[idx]) * tau
            loss = 0.0
            for t in range(len(targets)):
                cur = model.predict(cur, lt[idx])
                loss = loss + ((cur - targets[t][idx]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()


@torch.no_grad()
def rollout_addrs(model: EnergyScoreHead, lat, x0, law, snap_between: bool) -> np.ndarray:
    """Exact address after each of T free steps, parameter-free lattice decode."""
    model.eval()
    x = x0.astype(np.float32)
    lid = torch.tensor(law, dtype=torch.long)
    out = []
    for _ in range(T):
        x = model.predict(torch.tensor(x), lid).numpy().astype(np.float32)
        if snap_between:
            x, _ = lat.snap(x)
        out.append(lat.encode(x)[0])
    return np.stack(out, axis=1)


def gold_addrs(lat, parent, c0, s0, law) -> np.ndarray:
    c, s, out = c0.copy(), s0.copy(), []
    for _ in range(T):
        c, s = gold_next(c, s, law, parent)
        out.append(c * N_SLOT + s)
    return np.stack(out, axis=1)


def eval_items(starts: tuple[np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    c, s = starts
    return np.repeat(c, N_LAWS), np.repeat(s, N_LAWS), np.tile(np.arange(N_LAWS), len(c))


def eval_sets(seed: int) -> dict:
    rng = np.random.default_rng(seed + 300)
    c_id, s_id = rng.choice(TRAIN_CABS, size=384), rng.choice(TRAIN_SLOTS, size=384)
    rng_v = np.random.default_rng(seed + 302)
    c_v, s_v = rng_v.choice(TRAIN_CABS, size=384), rng_v.choice(TRAIN_SLOTS, size=384)
    ood_slot = (np.repeat(TRAIN_CABS, 2), np.tile(np.array([14, 15]), len(TRAIN_CABS)))
    held = np.arange(24, N_CAB)
    ood_cab = (np.repeat(held, N_SLOT), np.tile(np.arange(N_SLOT), len(held)))
    return {"val": eval_items((c_v, s_v)), "id": eval_items((c_id, s_id)), "ood_slot": eval_items(ood_slot), "ood_cab": eval_items(ood_cab)}


def review_c1c2(seed: int) -> dict:
    """Reviewer's C1 law-id point middle on the published plus1 protocol (CatalogEmit readout)."""
    rng = np.random.default_rng(seed)
    lat = OrthoNormLattice(N_CAB, N_SLOT, D, seed)
    parent = make_parent(N_CAB)
    make_unroll_batch(lat, TRAIN_CABS, TRAIN_SLOTS, parent, 2048, T, rng, law_force=None)
    x_tr, law_tr, yaddr_tr, y_tr = make_law_batch(lat, TRAIN_CABS, TRAIN_SLOTS, 300, parent, rng)
    torch.manual_seed(seed + 2)
    emit = CatalogEmit(D, lat.catalog())
    train_emit(emit, y_tr, yaddr_tr, 25, seed + 2, DEV)
    plus1 = LAWS.index("plus1")
    x0, _c, _s, _a = sample_cs(lat, TRAIN_CABS, TRAIN_SLOTS, 384, rng)
    lid = np.full(len(x0), plus1, dtype=np.int64)
    _x1, a1 = gold_rollout(lat, parent, x0, lid, 1)
    _x4, a4 = gold_rollout(lat, parent, x0, lid, 4)
    torch.manual_seed(seed)
    point = EnergyScoreHead(D, n_laws=N_LAWS, hidden=HIDDEN)
    train_point(point, x_tr, law_tr, y_tr, epochs=20, seed=seed + 1)
    res = {}
    for name, snap in (("lawid_point_mse_snap_between", True), ("lawid_point_mse_free", False)):
        with torch.no_grad():
            xs = {}
            for t in (1, 4):
                x = x0.astype(np.float32)
                point.eval()
                for _ in range(t):
                    x = point.predict(torch.tensor(x), torch.tensor(lid)).numpy().astype(np.float32)
                    if snap:
                        x, _ = lat.snap(x)
                xs[t] = lat.snap(x)[0]
        res[name] = {
            "t1_addr": acc(predict_addr(emit, xs[1], DEV), a1),
            "t4_addr": acc(predict_addr(emit, xs[4], DEV), a4),
            "zero_addr": acc(predict_addr(emit, np.zeros_like(xs[1]), DEV), a1),
            "shuffle_addr": acc(predict_addr(emit, xs[1][rng.permutation(len(xs[1]))], DEV), a1),
        }
    return res


def run_seed(seed: int) -> dict:
    rng = np.random.default_rng(seed)
    lat = OrthoNormLattice(N_CAB, N_SLOT, D, seed)
    parent = make_parent(N_CAB)
    d_min = lat.min_pair_distance(sample=min(2048, N_CAB * N_SLOT), seed=seed)
    tau = 0.25 * d_min
    seqs, laws_u = make_unroll_batch(lat, TRAIN_CABS, TRAIN_SLOTS, parent, 2048, T, rng, law_force=None)
    x_tr, law_tr, yaddr_tr, y_tr = make_law_batch(lat, TRAIN_CABS, TRAIN_SLOTS, 300, parent, rng)

    models: dict[str, tuple[torch.nn.Module, bool]] = {}

    def fresh(torch_seed: int) -> EnergyScoreHead:
        torch.manual_seed(torch_seed)
        return EnergyScoreHead(D, n_laws=N_LAWS, hidden=HIDDEN)

    es = fresh(seed)
    train_contractive_es_bptt(es, seqs, laws_u, tau, 40, seed, DEV, M=8, T=T)
    models["ces_candidate"] = (es, False)
    point = fresh(seed + 1)
    train_point(point, x_tr, law_tr, y_tr, epochs=20, seed=seed + 1)
    models["point_mse_lawid_free"] = (point, False)
    models["point_mse_lawid_snap"] = (point, True)
    no_noise = fresh(seed)
    train_contractive_es_bptt(no_noise, seqs, laws_u, 0.0, 40, seed, DEV, M=8, T=T)
    models["ces_no_noise"] = (no_noise, False)
    mse_bptt = fresh(seed)
    train_bptt_mse(mse_bptt, seqs, laws_u, tau, 40, seed)
    models["ces_mse_bptt"] = (mse_bptt, False)
    one_step = fresh(seed)
    train_contractive_es_bptt(one_step, seqs[:2], laws_u, tau, 40, seed, DEV, M=8, T=1)
    models["ces_one_step"] = (one_step, False)
    seq_x = np.concatenate(seqs[:-1])
    seq_y = np.concatenate(seqs[1:])
    seq_law = np.tile(laws_u, T)
    seqdata = fresh(seed + 1)
    train_point(seqdata, seq_x, seq_law, seq_y, epochs=40, seed=seed + 1)
    models["point_mse_lawid_seqdata_free"] = (seqdata, False)

    sets = eval_sets(seed)
    rng_wrong = np.random.default_rng(seed + 303)
    res: dict = {"arms": {}, "uses_law_id": {a: uses_law_id(m) for a, (m, _s) in models.items()}}
    for set_name, (c0, s0, law) in sets.items():
        x0 = lat.pack(c0, s0)
        gold = gold_addrs(lat, parent, c0, s0, law)
        wrong = (law + 1 + rng_wrong.integers(0, N_LAWS - 1, size=len(law))) % N_LAWS
        for arm, (model, snap) in models.items():
            pred = rollout_addrs(model, lat, x0, law, snap)
            ok = pred == gold
            entry = res["arms"].setdefault(arm, {})
            entry[set_name] = {"t1": ok[:, 0].astype(np.int8).tolist(), "t4": ok[:, -1].astype(np.int8).tolist(), "law": law.tolist()}
            if set_name == "id":
                pw = rollout_addrs(model, lat, x0, wrong, snap)
                entry["wrong_lawid_t1_addr"] = float(np.mean(pw[:, 0] == gold[:, 0]))
        res.setdefault("n_items", {})[set_name] = int(len(c0))

    train_starts = set(zip(TRAIN_CABS.repeat(len(TRAIN_SLOTS)).tolist(), np.tile(TRAIN_SLOTS, len(TRAIN_CABS)).tolist()))
    seq_states = set()
    for t in range(1, T + 1):
        _a, c, s = lat.encode(seqs[t])
        seq_states |= set(zip(c.tolist(), s.tolist()))
    res["ood_start_overlap_with_train"] = int(
        sum((int(c), int(s)) in train_starts for name in ("ood_slot", "ood_cab") for c, s in zip(*sets[name][:2]))
    )
    res["ood_starts_seen_as_bptt_gold_states"] = {
        name: float(np.mean([(int(c), int(s)) in seq_states for c, s in zip(*sets[name][:2])])) for name in ("ood_slot", "ood_cab")
    }
    res["tau"] = tau
    if seed in SEEDS["published"]:
        res["review_c1c2"] = review_c1c2(seed)
        res["imm44_candidate_continuity"] = imm44_candidate(seed)
    return res


def imm44_candidate(seed: int) -> dict:
    """IMM-44 run_seed prefix: same rng order, published CatalogEmit readout, plus1 eval."""
    rng = np.random.default_rng(seed)
    lat = OrthoNormLattice(N_CAB, N_SLOT, D, seed)
    parent = make_parent(N_CAB)
    tau = 0.25 * lat.min_pair_distance(sample=min(2048, N_CAB * N_SLOT), seed=seed)
    seqs, laws_u = make_unroll_batch(lat, TRAIN_CABS, TRAIN_SLOTS, parent, 2048, T, rng, law_force=None)
    torch.manual_seed(seed)
    es = EnergyScoreHead(D, n_laws=N_LAWS, hidden=HIDDEN)
    train_contractive_es_bptt(es, seqs, laws_u, tau, 40, seed, DEV, M=8, T=T)
    _x_tr, _law_tr, yaddr_tr, y_tr = make_law_batch(lat, TRAIN_CABS, TRAIN_SLOTS, 300, parent, rng)
    torch.manual_seed(seed + 2)
    emit = CatalogEmit(D, lat.catalog())
    train_emit(emit, y_tr, yaddr_tr, 25, seed + 2, DEV)
    x0, _c, _s, _a = sample_cs(lat, TRAIN_CABS, TRAIN_SLOTS, 384, rng)
    lid = np.full(len(x0), LAWS.index("plus1"), dtype=np.int64)
    _x1, a1 = gold_rollout(lat, parent, x0, lid, 1)
    _x4, a4 = gold_rollout(lat, parent, x0, lid, 4)
    xf1, _af1, _r1 = free_es_rollout(es, lat, x0, lid, 1, DEV)
    xf4, _af4, _r4 = free_es_rollout(es, lat, x0, lid, 4, DEV)
    return {"t1_addr": acc(predict_addr(emit, xf1, DEV), a1), "t4_addr": acc(predict_addr(emit, xf4, DEV), a4)}


def metrics(runs: list[dict]) -> dict:
    def ok(arm: str, set_name: str, t: str = "t4") -> np.ndarray:
        return np.concatenate([np.asarray(r["arms"][arm][set_name][t]) for r in runs]).astype(bool)

    arms = list(runs[0]["arms"])
    point_pool = ("point_mse_lawid_free", "point_mse_lawid_snap")
    best_point = max(point_pool, key=lambda a: ok(a, "val").mean())
    m = {
        "learned_arms_without_lawid": sum(not u for r in runs for u in r["uses_law_id"].values()),
        "ood_start_overlap_with_train": sum(r["ood_start_overlap_with_train"] for r in runs),
        "max_wrong_lawid_t1_addr": max(r["arms"][a]["wrong_lawid_t1_addr"] for r in runs for a in arms),
        "best_point_baseline": best_point,
        "candidate_minus_best_point_t4_id": float(ok("ces_candidate", "id").mean() - ok(best_point, "id").mean()),
        "candidate_vs_best_point_mcnemar_p_id": mcnemar(ok("ces_candidate", "id"), ok(best_point, "id"))["p"],
        "candidate_t4_ood_cab": float(ok("ces_candidate", "ood_cab").mean()),
        "candidate_t4_ood_slot": float(ok("ces_candidate", "ood_slot").mean()),
    }
    m["table"] = {a: {s: {t: rate(ok(a, s, t)) for t in ("t1", "t4")} for s in ("val", "id", "ood_slot", "ood_cab")} for a in arms}
    m["per_law_t4_id"] = {
        a: {LAWS[li]: float(ok(a, "id")[np.concatenate([np.asarray(r["arms"][a]["id"]["law"]) for r in runs]) == li].mean()) for li in range(N_LAWS)}
        for a in arms
    }
    m["candidate_vs_best_point_mcnemar"] = {s: mcnemar(ok("ces_candidate", s), ok(best_point, s)) for s in ("id", "ood_slot", "ood_cab")}
    m["wrong_lawid_t1_addr"] = {a: [r["arms"][a]["wrong_lawid_t1_addr"] for r in runs] for a in arms}
    m["ood_starts_seen_as_bptt_gold_states"] = [r["ood_starts_seen_as_bptt_gold_states"] for r in runs]
    return m


def published_metrics(runs: dict) -> dict:
    ref = json.loads((HERE / "review_reference.json").read_text())
    diffs = []
    for i, s in enumerate(SEEDS["published"]):
        theirs = ref["C1_C2_ces_lawid_confound"][i]
        for arm, vals in runs[s]["review_c1c2"].items():
            diffs += [abs(vals[k] - theirs[arm][k]) for k in vals]
    pub = ref["imm44_published"]["arms"]["free_yhat_nn_snap"]
    return {
        "repro_review_lawid_point_max_abs_diff": max(diffs),
        "imm44_candidate_continuity": {
            str(s): {"rerun": runs[s]["imm44_candidate_continuity"], "published": pub[str(s)]} for s in SEEDS["published"]
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="*", default=list(POOLED))
    ap.add_argument("--out", default="ces_lawid_fair.json")
    args = ap.parse_args()
    torch.set_num_threads(2)
    runs = {s: run_seed(s) for s in args.seeds}
    payload = {"title": "CES law-id fairness", "protocol": CE, "seeds": args.seeds}
    if set(POOLED) <= set(runs):
        pooled = metrics([runs[s] for s in POOLED])
        blind = metrics([runs[s] for s in SEEDS["blind"]])
        published = published_metrics(runs)
        payload.update({"pooled": pooled, "blind": blind, "published": published, "judgement": judge("ces", {"pooled": pooled, "blind": blind, "published": published})})
        print(json.dumps(payload["judgement"]["claims"], indent=1))
    else:
        m = metrics(list(runs.values()))
        print(json.dumps({k: v for k, v in m.items() if k != "table"}, indent=1, default=float))
        print(json.dumps({a: {s: {t: round(v[t]["p"], 3) for t in v} for s, v in d.items()} for a, d in m["table"].items()}, indent=0))
    payload["per_seed"] = runs
    out_path(args.out).write_text(json.dumps(to_jsonable(payload), default=float))


if __name__ == "__main__":
    main()
