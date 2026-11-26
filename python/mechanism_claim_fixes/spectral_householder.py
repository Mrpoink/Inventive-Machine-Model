#!/usr/bin/env python3
"""Spectral Householder path (fix: the 'stable' arm is now the Householder write it was claimed to be).

IMM-51 credited unseen-law rollout stability to the spectral lemma
||I - beta k k^T||_2 <= 1 for unit k and beta in [0, 2], but its stable arm was
adaptive SM-RLS (beta=None), which makes no Householder write. Here:

  * the stable arm is S <- S(I - beta k k^T) + beta v k^T with unit keys, beta=1,
    and every write logs |k|, the write op-norm and that it is a Householder write;
  * every in-bound beta (0.5, 1, 1.5, 2) is scored, so the bound is tested as a cause;
  * conditions: A linear unseen law (published), B parity gait (nonlinear),
    C/D the same with demos drawn only from cabinets outside the query's chain.

The CES-optional "unseen CES without law-id = 0" control is re-scored with neutral
law inputs (mean known embedding, random known ids) and reported as forced by construction.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from fused_nrls import nrls_step, to_jsonable
from gates import POOLED, PROTOCOL, SEEDS, judge
from paths import HERE, out_path
from stats import mcnemar, mean_ci, rate

from experiment_contractive_es_emit import LAWS, OrthoNormLattice, apply_law_cs, cos_mean, make_parent
from experiment_rls_ces_walk_bridge import RIDGE_LAMBDA
from experiment_sequence_delta_dynamics import unit
from experiment_shared_rls_delta_layer import fused_sm_delta_step, init_fused_state
from experiment_spectral_stability_ces_optional import DiscreteLawCES, addr_of, eval_rollout_arm, rollout_with_S, train_known_ces

SP = PROTOCOL["spectral"]
N_CAB, N_SLOT, D, T = 32, 16, 64, SP["T"]
HYPERNYM = LAWS.index("hypernym_move")
INBOUND = tuple(SP["inbound_betas"])


def parity_gait(c: int, s: int) -> tuple[int, int]:
    """experiment_slot_spine.step_target(kind='parity'): even cabinets step +1, odd step +2."""
    return int(c), int((s + 1) % N_SLOT if c % 2 == 0 else (s + 2) % N_SLOT)


def law_fn(name: str, parent: np.ndarray):
    if name == "parity_gait":
        return parity_gait
    return lambda c, s: apply_law_cs(int(c), int(s), name, parent, N_SLOT)


def apply_batch(fn, c: np.ndarray, s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    out = [fn(int(a), int(b)) for a, b in zip(c, s)]
    return np.array([o[0] for o in out], dtype=np.int64), np.array([o[1] for o in out], dtype=np.int64)


class WriteLog:
    def __init__(self):
        self.key_norm_dev: list[float] = []
        self.opnorm: list[float] = []
        self.householder: list[bool] = []

    def summary(self) -> dict:
        return {
            "n_writes": len(self.opnorm),
            "max_key_norm_dev": float(max(self.key_norm_dev)) if self.key_norm_dev else None,
            "max_opnorm": float(max(self.opnorm)) if self.opnorm else None,
            "min_opnorm": float(min(self.opnorm)) if self.opnorm else None,
            "non_householder_writes": int(sum(not h for h in self.householder)),
        }


def bind_householder(sx, sy, beta: float, log: WriteLog, unit_keys: bool = True) -> np.ndarray:
    S = np.zeros((D, D))
    eye = np.eye(D)
    for i in range(len(sx)):
        k = sx[i].astype(np.float64)
        k = unit(k) if unit_keys else k * (2.5 + float(i % 3))
        M = eye - beta * np.outer(k, k)
        S = S @ M + beta * np.outer(sy[i].astype(np.float64), k)
        log.key_norm_dev.append(abs(float(np.linalg.norm(k)) - 1.0))
        log.opnorm.append(float(np.linalg.norm(M, 2)))
        log.householder.append(True)
    return S


def bind_sm_rls(sx, sy, log: WriteLog) -> np.ndarray:
    S, P = init_fused_state(D, D, ridge=RIDGE_LAMBDA)
    for i in range(len(sx)):
        k = unit(sx[i].astype(np.float64))
        Pk = P @ k
        g = Pk / (1.0 + float(k @ Pk))
        S, P = fused_sm_delta_step(S, P, sx[i], sy[i], beta=None)
        log.key_norm_dev.append(abs(float(np.linalg.norm(k)) - 1.0))
        log.opnorm.append(float(np.linalg.norm(np.eye(D) - np.outer(k, g), 2)))
        log.householder.append(False)
    return S


def bind_nrls(sx, sy, log: WriteLog) -> np.ndarray:
    S, P = np.zeros((D, D)), np.eye(D) / RIDGE_LAMBDA
    for i in range(len(sx)):
        k = unit(sx[i].astype(np.float64))
        Pk = P @ k
        g = Pk / float(k @ Pk)
        S, P = nrls_step(S, P, sx[i], sy[i], 1.0)
        log.key_norm_dev.append(abs(float(np.linalg.norm(k)) - 1.0))
        log.opnorm.append(float(np.linalg.norm(np.eye(D) - np.outer(k, g), 2)))
        log.householder.append(False)
    return S


def bind_ridge(sx, sy, log: WriteLog) -> np.ndarray:
    sxn = sx / (np.linalg.norm(sx, axis=-1, keepdims=True) + 1e-12)
    return np.linalg.solve(sxn.T.astype(np.float64) @ sxn + RIDGE_LAMBDA * np.eye(D), sxn.T.astype(np.float64) @ sy).T


ARMS = {
    **{f"householder_beta{b}": (lambda sx, sy, log, b=b: bind_householder(sx, sy, b, log), True) for b in INBOUND},
    "beta3_unit": (lambda sx, sy, log: bind_householder(sx, sy, 3.0, log), True),
    "nonunit_beta1": (lambda sx, sy, log: bind_householder(sx, sy, 1.0, log, unit_keys=False), True),
    "sm_rls_adaptive": (bind_sm_rls, False),
    "batch_ridge": (bind_ridge, False),
    "nrls_beta1": (bind_nrls, False),
}
STABLE = "householder_beta1.0"


def rollout_scores(S, lat, c0, s0, fn, unit_query: bool) -> dict:
    x0 = lat.pack(np.array([c0]), np.array([s0]))[0]
    pred = rollout_with_S(S, x0, T=T, unit_query=unit_query)
    c, s = c0, s0
    ok, cos, chain = [], [], [c0]
    for t in range(T):
        c, s = fn(c, s)
        chain.append(c)
        gold = lat.pack(np.array([c]), np.array([s]))[0]
        ok.append(int(addr_of(lat, pred[t + 1]) == c * N_SLOT + s))
        cos.append(cos_mean(pred[t + 1][None, :], gold[None, :]))
    return {"ok": ok, "cos": cos, "chain": chain}


def run_condition(lat, parent, law: str, rng: np.random.Generator, withhold_chain: bool) -> dict:
    fn = law_fn(law, parent)
    cabs, slots = np.arange(N_CAB), np.arange(N_SLOT)
    n_d, n_q = SP["n_demos"], SP["n_queries"]
    logs = {a: WriteLog() for a in ARMS}
    res = {a: {"ok": [], "cos": []} for a in ARMS}
    overlap, covered = 0, []

    def demos(allowed: np.ndarray):
        dc = rng.choice(allowed, size=n_d)
        ds = rng.choice(slots, size=n_d)
        yc, ys = apply_batch(fn, dc, ds)
        return dc, lat.pack(dc, ds), lat.pack(yc, ys)

    shared = None if withhold_chain else demos(cabs)
    if shared is not None:
        bound = {a: f(shared[1], shared[2], logs[a]) for a, (f, _u) in ARMS.items()}
    for _ in range(n_q):
        c0, s0 = int(rng.choice(cabs)), int(rng.choice(slots))
        c, s, chain = c0, s0, [c0]
        for _t in range(T):
            c, s = fn(c, s)
            chain.append(c)
        if withhold_chain:
            dc, sx, sy = demos(np.setdiff1d(cabs, chain))
            overlap += int(np.isin(dc, chain).sum())
            bound = {a: f(sx, sy, logs[a]) for a, (f, _u) in ARMS.items()}
        else:
            dc = shared[0]
        covered.append(bool(np.all(np.isin(chain[:-1], dc))))
        for a, (_f, uq) in ARMS.items():
            r = rollout_scores(bound[a], lat, c0, s0, fn, uq)
            res[a]["ok"].append(r["ok"])
            res[a]["cos"].append(r["cos"])
    return {
        "law": law,
        "withhold_chain": withhold_chain,
        "arms": {a: {"ok": np.asarray(v["ok"], dtype=np.int8).tolist(), "cos": np.asarray(v["cos"]).tolist()} for a, v in res.items()},
        "write_logs": {a: logs[a].summary() for a in ARMS},
        "demo_chain_overlap": overlap,
        "frac_chain_covered": float(np.mean(covered)),
    }


def ls_residual(lat, parent, law: str) -> float:
    fn = law_fn(law, parent)
    c = np.repeat(np.arange(N_CAB), N_SLOT)
    s = np.tile(np.arange(N_SLOT), N_CAB)
    X = lat.pack(c, s).astype(np.float64)
    yc, ys = apply_batch(fn, c, s)
    Y = lat.pack(yc, ys).astype(np.float64)
    W = np.linalg.lstsq(X, Y, rcond=None)[0]
    return float(np.linalg.norm(X @ W - Y) / np.linalg.norm(Y))


def review_replication(lat, parent, seed: int) -> dict:
    """The review's S_spectral numbers via the vendored eval_rollout_arm (rng seed+11, 48 queries)."""
    common = dict(n_demos=128, n_queries=48, T=T)
    arms = {"adaptive_smrls(published_stable)": eval_rollout_arm(lat, parent, HYPERNYM, rng=np.random.default_rng(seed + 11), beta=None, unit_keys=True, **common)}
    for b in INBOUND:
        arms[f"householder_unit_beta{b}"] = eval_rollout_arm(lat, parent, HYPERNYM, rng=np.random.default_rng(seed + 11), beta=b, unit_keys=True, **common)
    arms["beta3_unit(published_unstable)"] = eval_rollout_arm(lat, parent, HYPERNYM, rng=np.random.default_rng(seed + 11), beta=3.0, unit_keys=True, **common)
    return {k: {m: v[m] for m in ("t4_addr", "t4_path_cos", "t1_addr")} for k, v in arms.items()}


def ces_without_law_id(lat, parent, seed: int) -> dict:
    """Published CES-optional block, re-scored with neutral law inputs (diagnostic)."""
    rng = np.random.default_rng(seed)
    known = list(range(HYPERNYM))
    xs, ys, ls = [], [], []
    for li in known:
        c = rng.integers(0, N_CAB, size=2048 // len(known))
        s = rng.integers(0, N_SLOT, size=len(c))
        yc, ys_ = apply_batch(law_fn(LAWS[li], parent), c, s)
        xs.append(lat.pack(c, s))
        ys.append(lat.pack(yc, ys_))
        ls.append(np.full(len(c), li))
    torch.manual_seed(seed)
    ces = DiscreteLawCES(D, n_laws=len(LAWS), hidden=128)
    train_known_ces(ces, np.concatenate(xs), np.concatenate(ys), np.concatenate(ls), epochs=12, seed=seed + 3, device=torch.device("cpu"))
    c = rng.integers(0, N_CAB, size=256)
    s = rng.integers(0, N_SLOT, size=256)
    x = torch.tensor(lat.pack(c, s))
    tc, ts = apply_batch(law_fn("hypernym_move", parent), c, s)
    target = tc * N_SLOT + ts
    out = {}
    with torch.no_grad():
        mean_emb = ces.law_emb.weight[known].mean(0, keepdim=True).expand(len(x), -1)
        variants = {
            "law_id_0_as_published": ces.predict(x, torch.zeros(len(x), dtype=torch.long)),
            "mean_known_law_embedding": ces.loc(ces.trunk(torch.cat((x, mean_emb), dim=-1))),
            "random_known_law_ids": ces.predict(x, torch.tensor(np.random.default_rng(seed + 5).choice(known, size=len(x)))),
        }
    for name, pred in variants.items():
        a = np.array([addr_of(lat, p) for p in pred.numpy()])
        out[name] = float(np.mean(a == target))
    out["note"] = "No variant can match hypernym targets: the CES never saw that law; 0 is forced by construction, not evidence."
    return out


def run_seed(seed: int) -> dict:
    lat = OrthoNormLattice(N_CAB, N_SLOT, D, seed)
    parent = make_parent(N_CAB)
    conds = {
        "A": run_condition(lat, parent, "hypernym_move", np.random.default_rng(seed + 111), withhold_chain=False),
        "B": run_condition(lat, parent, "parity_gait", np.random.default_rng(seed + 112), withhold_chain=False),
        "C": run_condition(lat, parent, "hypernym_move", np.random.default_rng(seed + 113), withhold_chain=True),
        "D": run_condition(lat, parent, "parity_gait", np.random.default_rng(seed + 114), withhold_chain=True),
    }
    return {
        "seed": seed,
        "conditions": conds,
        "ls_rel_residual": {"hypernym_move": ls_residual(lat, parent, "hypernym_move"), "parity_gait": ls_residual(lat, parent, "parity_gait")},
        "review_replication": review_replication(lat, parent, seed) if seed in SEEDS["published"] else None,
        "ces_without_law_id": ces_without_law_id(lat, parent, seed),
    }


def metrics(runs: list[dict]) -> dict:
    def ok(cond: str, arm: str, t: int = T) -> np.ndarray:
        return np.concatenate([np.asarray(r["conditions"][cond]["arms"][arm]["ok"])[:, t - 1] for r in runs]).astype(bool)

    def cos(cond: str, arm: str, t: int = T) -> float:
        return float(np.mean(np.concatenate([np.asarray(r["conditions"][cond]["arms"][arm]["cos"])[:, t - 1] for r in runs])))

    logs = [r["conditions"][c]["write_logs"] for r in runs for c in "ABCD"]
    m = {
        "parity_gait_ls_rel_residual": min(r["ls_rel_residual"]["parity_gait"] for r in runs),
        "hypernym_ls_rel_residual": max(r["ls_rel_residual"]["hypernym_move"] for r in runs),
        "withheld_demo_chain_overlap": sum(r["conditions"][c]["demo_chain_overlap"] for r in runs for c in "CD"),
        "stable_arm_max_key_norm_dev": max(lg[STABLE]["max_key_norm_dev"] for lg in logs),
        "stable_arm_max_write_opnorm": max(lg[STABLE]["max_opnorm"] for lg in logs),
        "stable_arm_non_householder_writes": sum(lg[STABLE]["non_householder_writes"] for lg in logs),
        "beta3_min_write_opnorm": min(lg["beta3_unit"]["min_opnorm"] for lg in logs),
        "nrls_max_write_opnorm": max(lg["nrls_beta1"]["max_opnorm"] for lg in logs),
        "A_hh1_t4_path_cos": cos("A", STABLE),
        "A_hh1_t4_addr": float(ok("A", STABLE).mean()),
        "A_hh1_margin_vs_beta3": cos("A", STABLE) - cos("A", "beta3_unit"),
        "A_hh1_margin_vs_nonunit": cos("A", STABLE) - cos("A", "nonunit_beta1"),
        "A_min_inbound_t4_addr": min(float(ok("A", f"householder_beta{b}").mean()) for b in INBOUND),
        "A_min_inbound_t4_path_cos": min(cos("A", f"householder_beta{b}") for b in INBOUND),
        "B_hh1_t4_addr": float(ok("B", STABLE).mean()),
        "B_hh1_t4_path_cos": cos("B", STABLE),
        "C_hh1_t4_addr": float(ok("C", STABLE).mean()),
        "C_hh1_t4_path_cos": cos("C", STABLE),
    }
    m["table"] = {
        c: {a: {"t1_addr": rate(ok(c, a, 1)), "t4_addr": rate(ok(c, a)), "t4_path_cos": cos(c, a)} for a in ARMS} for c in "ABCD"
    }
    m["hh1_vs_ridge_t4_mcnemar"] = {c: mcnemar(ok(c, STABLE), ok(c, "batch_ridge")) for c in "ABCD"}
    m["frac_chain_covered"] = {c: mean_ci([r["conditions"][c]["frac_chain_covered"] for r in runs]) for c in "AB"}
    return m


def published_metrics(runs: dict) -> dict:
    ref = json.loads((HERE / "review_reference.json").read_text())["S_spectral"]
    diffs = []
    for s in SEEDS["published"]:
        mine = runs[s]["review_replication"]
        theirs = next(r for r in ref if r["seed"] == s)["rollout_t4"]
        for arm, vals in theirs.items():
            diffs += [abs(mine[arm][k] - vals[k]) for k in vals]
    return {"repro_review_spectral_max_abs_diff": max(diffs)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="*", default=list(POOLED))
    ap.add_argument("--out", default="spectral_householder.json")
    args = ap.parse_args()
    torch.set_num_threads(1)
    runs = {s: run_seed(s) for s in args.seeds}
    payload = {"title": "Spectral Householder path", "protocol": SP, "seeds": args.seeds}
    if set(POOLED) <= set(runs):
        pooled = metrics([runs[s] for s in POOLED])
        blind = metrics([runs[s] for s in SEEDS["blind"]])
        published = published_metrics(runs)
        payload.update({"pooled": pooled, "blind": blind, "published": published, "judgement": judge("spectral", {"pooled": pooled, "blind": blind, "published": published})})
        print(json.dumps(payload["judgement"]["claims"], indent=1))
    else:
        m = metrics(list(runs.values()))
        print(json.dumps({k: v for k, v in m.items() if k not in ("table",)}, indent=1, default=float))
    payload["per_seed"] = runs
    out_path(args.out).write_text(json.dumps(to_jsonable(payload), default=float))


if __name__ == "__main__":
    main()
