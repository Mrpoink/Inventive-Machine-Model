"""Scored runner for the sub-cabinet versus basin-encoder bakeoff.

The gate blob is hashed. A scored run refuses to start unless the
pre-registration file contains that hash.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from imm_subcabinet_basin.model import Transition, fit_linear_softmax, linear_predict, rollout, train_transition
from imm_subcabinet_basin.world import (
    D,
    N_LAWS,
    Lattice,
    history_features,
    sample_rows,
    self_check,
    unit_noise,
)

ROOT = Path(__file__).resolve().parents[2]
GATES_PATH = Path(__file__).resolve().parent / "gates.json"
PREREG_PATH = Path(
    "/cursor/stores/bc-2f2b707f-b5e4-489f-9f8c-a4db0006b184/docs/subcabinet-vs-basin-encoder-preregister.md"
)

# SHA-256 of the compact sorted gates blob. Frozen before the scored seeds.
EXPECTED_HASH = "72f248c2a0b86842ae4af6196bf75dd3c743c1ad57b270d9fecca68fb08cd4cb"


def load_gates() -> dict:
    return json.loads(GATES_PATH.read_text())


def gate_hash(gates: dict | None = None) -> str:
    blob = gates if gates is not None else load_gates()
    raw = json.dumps(blob, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def _rate(hits: int, n: int) -> float:
    return float(hits) / float(n) if n else float("nan")


def _address(lat: Lattice, x: np.ndarray) -> np.ndarray:
    addr, _, _ = lat.decode(x)
    return addr


def _acc(lat: Lattice, pred: np.ndarray, gold: np.ndarray) -> tuple[int, int]:
    hit = _address(lat, pred) == _address(lat, gold)
    return int(hit.sum()), int(hit.shape[0])


def _residual(lat: Lattice, x: np.ndarray) -> np.ndarray:
    _, c, s = lat.decode(x)
    q = lat.pack_cs(c, s)
    return np.linalg.norm(x - q, axis=1)


def fit_chooser(lat: Lattice, frames: np.ndarray, laws: np.ndarray, gates: dict, seed: int):
    hist = history_features(lat, frames)
    w_h, b_h = fit_linear_softmax(
        hist, laws, N_LAWS, int(gates["k_fit_steps"]), float(gates["k_lr"]), float(gates["history_weight_decay"]), seed
    )
    w_s, b_s = fit_linear_softmax(
        frames[:, 2], laws, N_LAWS, int(gates["k_fit_steps"]), float(gates["k_lr"]), float(gates["history_weight_decay"]), seed + 1
    )
    return (w_h, b_h), (w_s, b_s)


def _future_peek_ok(lat: Lattice, frames: np.ndarray, w, b) -> bool:
    base = linear_predict(history_features(lat, frames), w, b)
    scrambled = frames.copy()
    scrambled[:, 3:] = np.random.default_rng(0).normal(size=scrambled[:, 3:].shape)
    alt = linear_predict(history_features(lat, scrambled), w, b)
    return bool(np.array_equal(base, alt))


def _train_pair(
    lat: Lattice,
    kind: str,
    frames: np.ndarray,
    laws: np.ndarray,
    gates: dict,
    seed: int,
    *,
    basin: bool,
    commit: bool,
) -> Transition:
    rng_init = np.random.default_rng(seed)
    model = Transition(lat, kind, int(gates["hidden"]), rng_init, float(gates["init_std"]))
    train_transition(
        model,
        frames,
        laws,
        epochs=int(gates["epochs"]),
        batch=int(gates["batch"]),
        lr=float(gates["lr"]),
        clip=float(gates["clip"]),
        basin=basin,
        commit_weight=float(gates["commit_weight"]) if commit else 0.0,
        tau=float(lat.tau),
        rng=np.random.default_rng(seed + 17),
    )
    return model


def _per_law(lat: Lattice, pred: np.ndarray, gold: np.ndarray, laws: np.ndarray) -> dict[str, float]:
    pa = _address(lat, pred)
    ga = _address(lat, gold)
    out = {}
    for li in range(N_LAWS):
        m = laws == li
        hits = int(np.sum((pa == ga) & m))
        out[str(li)] = _rate(hits, int(m.sum()))
    return out


def _motion(
    lat: Lattice,
    model: Transition,
    frames: np.ndarray,
    k: np.ndarray,
    xi: np.ndarray,
    laws: np.ndarray | None = None,
) -> dict:
    x0 = frames[:, 2] + xi
    # second forward must match the first free state: no hidden replacement
    direct, _ = model.forward(x0, k)
    outs = rollout(model, x0, k, 4)
    snap_gap = float(np.max(np.abs(outs[0] - direct)))
    t1_h, t1_n = _acc(lat, outs[0], frames[:, 3])
    t4_h, t4_n = _acc(lat, outs[3], frames[:, 6])
    per_law = _per_law(lat, outs[0], frames[:, 3], laws) if laws is not None else None
    # how often an intermediate state is bitwise a code
    mid = np.concatenate(outs[:3], axis=0)
    resid = _residual(lat, mid)
    exact = float(np.mean(resid < 1e-8))
    return {
        "t1_hits": t1_h,
        "t1_n": t1_n,
        "t4_hits": t4_h,
        "t4_n": t4_n,
        "snap_gap": snap_gap,
        "intermediate_exact_code_frac": exact,
        "t1": _rate(t1_h, t1_n),
        "t4": _rate(t4_h, t4_n),
        "per_law_t1": per_law,
    }


def _hard_rail(lat: Lattice, frames: np.ndarray, laws: np.ndarray, xi: np.ndarray) -> dict:
    z = frames[:, 2] + xi
    hits = [0, 0]
    n = z.shape[0]
    gold_t = [frames[:, 3], frames[:, 6]]
    stored = None
    for t in range(4):
        _, c, s = lat.decode(z)
        c, s = lat.apply_law(c, s, laws)
        z = lat.pack_cs(c, s)
        if t == 0:
            stored = z
            hits[0] = int(np.sum(_address(lat, z) == _address(lat, gold_t[0])))
    hits[1] = int(np.sum(_address(lat, z) == _address(lat, gold_t[1])))
    return {"t1_hits": hits[0], "t4_hits": hits[1], "n": int(n), "t1": _rate(hits[0], n), "t4": _rate(hits[1], n), "state": stored}


def _gorilla(lat: Lattice) -> dict:
    ids = lat.gorilla_ids
    c = np.repeat(ids, 16)
    s = np.tile(np.arange(16), ids.shape[0])
    law = np.zeros(c.shape[0], dtype=np.int64)
    x = lat.pack_cs(c, s)
    _, cd, sd = lat.decode(x)
    c2, s2 = lat.apply_law(cd, sd, law)
    y = lat.pack_cs(c2, s2)
    # gold by applying the law to the true indices, not the decoded ones
    g2, gs = lat.apply_law(c, s, law)
    gold = lat.pack_cs(g2, gs)
    hits = int(np.sum(_address(lat, y) == _address(lat, gold)))
    n = int(c.shape[0])
    return {"hits": hits, "n": n, "acc": _rate(hits, n)}


def _sibling(lat: Lattice, model: Transition, gates: dict, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    n = int(gates["n_sibling"])
    c = rng.choice(lat.train_ids, size=n)
    s = rng.integers(0, 16, size=n)
    c1, c2 = np.divmod(c, 16)
    # one of the other 15 sub-indices, uniform
    jump = rng.integers(1, 16, size=n)
    c2_t = (c2 + jump) % 16
    alpha = float(gates["alpha_sibling"])
    base = lat.pack_cs(c, s)
    sib_c = c1 * 16 + c2_t
    sib = lat.pack_cs(sib_c, s)
    mixed = (1.0 - alpha) * base + alpha * sib
    xi = unit_noise(rng, n, lat.tau)
    mixed = mixed + xi
    k = np.zeros(n, dtype=np.int64)  # plus1, probe only
    y, _ = model.forward(mixed, k)
    _, pc, ps = lat.decode(y)
    pc1, pc2 = np.divmod(pc, 16)
    hit = (pc1 == c1) & (pc2 == c2_t)
    _, gc, _gs = lat.decode(mixed)
    gc1, gc2 = np.divmod(gc, 16)
    geo = (gc1 == c1) & (gc2 == c2_t)
    return {
        "hits": int(hit.sum()),
        "n": n,
        "hit": _rate(int(hit.sum()), n),
        "geometry_hits": int(geo.sum()),
        "geometry_hit": _rate(int(geo.sum()), n),
        "slot_hits": int(np.sum(ps == ((s + 1) % 16))),
    }


def _birth(lat: Lattice, model: Transition, gates: dict, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    n = 512
    thr = float(gates["birth_residual_factor"]) * lat.d_min
    legal_ids = np.concatenate([lat.train_ids, lat.birth_ids, lat.gorilla_ids])
    c = rng.choice(legal_ids, size=n)
    s = rng.integers(0, 16, size=n)
    x = lat.pack_cs(c, s) + unit_noise(rng, n, lat.tau)
    legal_resid = _residual(lat, x)
    false_birth = int(np.sum(legal_resid > thr))
    far = lat.novel_factor_x(n, rng)
    far_resid = _residual(lat, far)
    true_birth = int(np.sum(far_resid > thr))
    k = np.zeros(n, dtype=np.int64)
    y, _ = model.forward(far, k)
    out_resid = _residual(lat, y)
    false_lock = int(np.sum(out_resid <= thr))
    return {
        "threshold": thr,
        "false_birth_hits": false_birth,
        "true_birth_hits": true_birth,
        "false_lock_hits": false_lock,
        "n": n,
        "false_birth": _rate(false_birth, n),
        "true_birth": _rate(true_birth, n),
        "false_lock": _rate(false_lock, n),
        "mean_output_residual": float(out_resid.mean()),
    }


def _rho(lat: Lattice, model: Transition, frames: np.ndarray, laws: np.ndarray, khat: np.ndarray, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    # The eval list is stratified by law. Use every row so ρ is not the plus1 block.
    n = frames.shape[0]
    idx = np.arange(n)
    x = frames[idx, 2]
    y = frames[idx, 3]
    xi = unit_noise(rng, n, lat.tau)
    y_gold, _ = model.forward(x + xi, laws[idx])
    y_hat, _ = model.forward(x + xi, khat[idx])
    y_clean, _ = model.forward(x, laws[idx])
    den = np.linalg.norm(xi, axis=1) + 1e-12
    rho = np.linalg.norm(y_gold - y, axis=1) / den
    rho_k = np.linalg.norm(y_hat - y, axis=1) / den
    rho_lip = np.linalg.norm(y_gold - y_clean, axis=1) / den
    return {
        "rho": float(rho.mean()),
        "rho_median": float(np.median(rho)),
        "rho_khat": float(rho_k.mean()),
        "rho_lip": float(rho_lip.mean()),
    }


def _stress(lat: Lattice, model: Transition, uns: Transition, frames: np.ndarray, k: np.ndarray, gates: dict, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    out = {}
    base = rng.normal(size=(frames.shape[0], D))
    base /= np.linalg.norm(base, axis=1, keepdims=True)
    for scale in gates["stress_scales_report_only"]:
        xi = base * (float(scale) * lat.d_min)
        a = _motion(lat, model, frames, k, xi)
        b = _motion(lat, uns, frames, k, xi)
        out[str(scale)] = {"rail_t1": a["t1"], "rail_t4": a["t4"], "uns_t1": b["t1"], "uns_t4": b["t4"]}
    return out


def run_geometry(kind: str, seed: int, gates: dict, *, basin: bool, commit: bool, transition: str, do_sibling: bool, do_birth: bool) -> dict:
    lat = Lattice(kind, seed)
    checks = self_check(lat)
    if not checks["ok"]:
        return {"void": True, "void_reason": "geometry_self_check", "checks": checks, "seed": seed, "kind": kind}
    train_frames, train_laws = sample_rows(lat, lat.train_ids, int(gates["n_train"]), np.random.default_rng(seed + 21), 6)
    eval_frames, eval_laws = sample_rows(lat, lat.gorilla_ids, int(gates["n_eval"]), np.random.default_rng(seed + 22), 6)
    (w_h, b_h), (w_s, b_s) = fit_chooser(lat, train_frames, train_laws, gates, seed + 30)
    khat = linear_predict(history_features(lat, eval_frames), w_h, b_h)
    k_single = linear_predict(eval_frames[:, 2], w_s, b_s)
    k_train = linear_predict(history_features(lat, train_frames), w_h, b_h)
    peek_ok = _future_peek_ok(lat, eval_frames, w_h, b_h)
    xi = unit_noise(np.random.default_rng(seed + 40), eval_frames.shape[0], lat.tau)
    model = _train_pair(lat, transition, train_frames, train_laws, gates, seed + 50, basin=basin, commit=commit)
    uns = _train_pair(lat, "raw", train_frames, train_laws, gates, seed + 60, basin=False, commit=False)
    rail = _motion(lat, model, eval_frames, khat, xi, eval_laws)
    plain = _motion(lat, uns, eval_frames, khat, xi, eval_laws)
    # shuffled k at test, same noise
    shuffled = khat.copy()
    rng_sh = np.random.default_rng(seed + 70)
    rng_sh.shuffle(shuffled)
    shuf = _motion(lat, model, eval_frames, shuffled, xi)
    hard = _hard_rail(lat, eval_frames, eval_laws, xi)
    gorilla = _gorilla(lat)
    rho = _rho(lat, model, eval_frames, eval_laws, khat, seed + 80)
    stress = _stress(lat, model, uns, eval_frames, khat, gates, seed + 90)
    sibling = _sibling(lat, model, gates, seed + 100) if do_sibling else None
    birth = _birth(lat, model, gates, seed + 110) if do_birth else None
    # clean gold-k train fit, a diagnostic that the step was learned at all
    clean = _motion(lat, model, train_frames, train_laws, np.zeros((train_frames.shape[0], D)), train_laws)
    return {
        "void": False,
        "seed": seed,
        "kind": kind,
        "transition": transition,
        "basin": basin,
        "commit": commit,
        "checks": {k: checks[k] for k in ("d_min", "tau", "n_train", "n_gorilla", "n_birth", "ok")},
        "khat_hits": int(np.sum(khat == eval_laws)),
        "khat_n": int(eval_laws.shape[0]),
        "khat": _rate(int(np.sum(khat == eval_laws)), int(eval_laws.shape[0])),
        "khat_train": _rate(int(np.sum(k_train == train_laws)), int(train_laws.shape[0])),
        "single_hits": int(np.sum(k_single == eval_laws)),
        "single_n": int(eval_laws.shape[0]),
        "single": _rate(int(np.sum(k_single == eval_laws)), int(eval_laws.shape[0])),
        "future_peek_ok": peek_ok,
        "rail": rail,
        "unscaffolded": plain,
        "shuffled": shuf,
        "hard": {k: hard[k] for k in ("t1_hits", "t4_hits", "n", "t1", "t4")},
        "gorilla": gorilla,
        "rho": rho,
        "stress": stress,
        "sibling": sibling,
        "birth": birth,
        "clean_train_t1": clean["t1"],
        "t1_gap": rail["t1"] - plain["t1"],
        "t4_gap": rail["t4"] - plain["t4"],
        "snap_gap": rail["snap_gap"],
    }


def _pool_hits(rows: list[dict], path: tuple[str, ...], hits_key: str, n_key: str) -> tuple[int, int]:
    hits = 0
    n = 0
    for row in rows:
        cur = row
        for p in path:
            cur = cur[p]
        hits += int(cur[hits_key])
        n += int(cur[n_key])
    return hits, n


def judge_arm(name: str, rows: list[dict], gates: dict, *, extra: str) -> dict:
    if any(r["void"] for r in rows):
        return {"arm": name, "verdict": "VOID", "reason": "seed_void"}
    t1_h, t1_n = _pool_hits(rows, ("rail",), "t1_hits", "t1_n")
    t4_h, t4_n = _pool_hits(rows, ("rail",), "t4_hits", "t4_n")
    u1_h, u1_n = _pool_hits(rows, ("unscaffolded",), "t1_hits", "t1_n")
    u4_h, u4_n = _pool_hits(rows, ("unscaffolded",), "t4_hits", "t4_n")
    h1_h, h1_n = _pool_hits(rows, ("hard",), "t1_hits", "n")
    h4_h, h4_n = _pool_hits(rows, ("hard",), "t4_hits", "n")
    s_h = sum(int(r["single_hits"]) for r in rows)
    s_n = sum(int(r["single_n"]) for r in rows)
    k_h = sum(int(r["khat_hits"]) for r in rows)
    k_n = sum(int(r["khat_n"]) for r in rows)
    t1_gap = _rate(t1_h, t1_n) - _rate(u1_h, u1_n)
    t4_gap = _rate(t4_h, t4_n) - _rate(u4_h, u4_n)
    nonnegative = sum(1 for r in rows if r["t4_gap"] >= -1e-12)
    margin_ok = t1_gap >= float(gates["margin"]) - 1e-12 and t4_gap >= float(gates["margin"]) - 1e-12
    # The pre-registered count is four of the five scored seeds. A shorter
    # run (the blind seed) cannot meet a count of four; every seed it has
    # must be nonnegative, and the margin is the same 0.05.
    need = int(gates["min_seeds_t4_gap_nonnegative"])
    if len(rows) >= need:
        seed_ok = nonnegative >= need
    else:
        seed_ok = nonnegative == len(rows)
    primary = bool(margin_ok and seed_ok)
    detail = {
        "rail_t1": _rate(t1_h, t1_n),
        "rail_t4": _rate(t4_h, t4_n),
        "uns_t1": _rate(u1_h, u1_n),
        "uns_t4": _rate(u4_h, u4_n),
        "hard_t1": _rate(h1_h, h1_n),
        "hard_t4": _rate(h4_h, h4_n),
        "t1_gap": t1_gap,
        "t4_gap": t4_gap,
        "t1_hits": t1_h,
        "t1_n": t1_n,
        "t4_hits": t4_h,
        "t4_n": t4_n,
        "seeds_t4_nonnegative": nonnegative,
        "single": _rate(s_h, s_n),
        "single_hits": s_h,
        "single_n": s_n,
        "khat": _rate(k_h, k_n),
        "primary_pass": primary,
        "rho_mean": float(np.mean([r["rho"]["rho"] for r in rows])),
        "rho_lip_mean": float(np.mean([r["rho"]["rho_lip"] for r in rows])),
        "snap_gap_max": float(max(r["snap_gap"] for r in rows)),
        "future_peek_ok": all(r["future_peek_ok"] for r in rows),
        "per_seed": [
            {
                "seed": r["seed"],
                "rail_t1": r["rail"]["t1"],
                "rail_t4": r["rail"]["t4"],
                "uns_t1": r["unscaffolded"]["t1"],
                "uns_t4": r["unscaffolded"]["t4"],
                "t1_gap": r["t1_gap"],
                "t4_gap": r["t4_gap"],
                "single": r["single"],
                "khat": r["khat"],
                "rho": r["rho"]["rho"],
                "gorilla": r["gorilla"]["acc"],
                "hard_t1": r["hard"]["t1"],
                "hard_t4": r["hard"]["t4"],
            }
            for r in rows
        ],
    }
    reasons = []
    if not margin_ok:
        reasons.append("margin")
    if not seed_ok:
        reasons.append("seed_t4_gap")
    extra_pass = True
    if extra == "A":
        sib_h = sum(int(r["sibling"]["hits"]) for r in rows)
        sib_n = sum(int(r["sibling"]["n"]) for r in rows)
        geo_h = sum(int(r["sibling"]["geometry_hits"]) for r in rows)
        fb = sum(int(r["birth"]["false_birth_hits"]) for r in rows)
        tb = sum(int(r["birth"]["true_birth_hits"]) for r in rows)
        fl = sum(int(r["birth"]["false_lock_hits"]) for r in rows)
        bn = sum(int(r["birth"]["n"]) for r in rows)
        g_h = sum(int(r["gorilla"]["hits"]) for r in rows)
        g_n = sum(int(r["gorilla"]["n"]) for r in rows)
        detail["sibling_hit"] = _rate(sib_h, sib_n)
        detail["sibling_hits"] = sib_h
        detail["sibling_n"] = sib_n
        detail["geometry_sibling_hit"] = _rate(geo_h, sib_n)
        detail["false_birth"] = _rate(fb, bn)
        detail["true_birth"] = _rate(tb, bn)
        detail["false_lock"] = _rate(fl, bn)
        detail["gorilla_plus1"] = _rate(g_h, g_n)
        detail["gorilla_hits"] = g_h
        detail["gorilla_n"] = g_n
        if detail["sibling_hit"] < float(gates["sibling_hit_min"]) - 1e-12:
            extra_pass = False
            reasons.append("sibling")
        if detail["gorilla_plus1"] < float(gates["gorilla_plus1_min"]) - 1e-12:
            extra_pass = False
            reasons.append("gorilla")
        if detail["false_birth"] > float(gates["birth_false_birth_max"]) + 1e-12:
            extra_pass = False
            reasons.append("false_birth")
        if detail["true_birth"] < float(gates["birth_true_birth_min"]) - 1e-12:
            extra_pass = False
            reasons.append("true_birth")
        if detail["false_lock"] > float(gates["birth_false_lock_max"]) + 1e-12:
            extra_pass = False
            reasons.append("false_lock")
    verdict = "PASS" if primary and extra_pass else "FAIL"
    detail["extra_pass"] = extra_pass
    detail["reasons"] = reasons
    detail["verdict"] = verdict
    detail["arm"] = name
    return detail


def global_voids(rows: list[dict], gates: dict) -> list[str]:
    fails = []
    if any(r["void"] for r in rows):
        fails.append("geometry_self_check")
        return fails
    if any(not r["future_peek_ok"] for r in rows):
        fails.append("future_peek")
    if any(r["snap_gap"] > 1e-8 for r in rows):
        fails.append("hidden_snap")
    singles = [r["single"] for r in rows]
    pooled_h = sum(int(r["single_hits"]) for r in rows)
    pooled_n = sum(int(r["single_n"]) for r in rows)
    pooled = _rate(pooled_h, pooled_n)
    if pooled > float(gates["query_k_pooled_max"]) or pooled < float(gates["query_k_pooled_min"]):
        fails.append("single_frame_leak")
    if any(s > float(gates["query_k_seed_max"]) for s in singles):
        fails.append("single_frame_leak_seed")
    for r in rows:
        if r["rail"]["t1"] >= float(gates["shuffle_void_floor"]) and r["shuffled"]["t1"] >= r["rail"]["t1"] - float(gates["shuffle_void_slack"]):
            fails.append("shuffled_k_still_right")
            break
    if any(not np.isfinite(r["rho"]["rho"]) for r in rows):
        fails.append("rho_nonfinite")
    # rail-free above the hard rail is a scoring bug
    for r in rows:
        if r["rail"]["t1"] > r["hard"]["t1"] + 0.02:
            fails.append("rail_above_hard")
            break
    return fails


def digest_row(row: dict) -> str:
    parts = [
        np.asarray([row["rail"]["t1"], row["rail"]["t4"], row["unscaffolded"]["t1"], row["unscaffolded"]["t4"], row["khat"], row["single"]]),
    ]
    raw = b"".join(np.ascontiguousarray(p, dtype=np.float64).tobytes() for p in parts)
    return hashlib.sha256(raw).hexdigest()


def run_bakeoff(seeds: list[int], gates: dict, *, with_repeat: bool) -> dict:
    a_rows = []
    b_rows = []
    for seed in seeds:
        a_rows.append(
            run_geometry(
                "product",
                seed,
                gates,
                basin=False,
                commit=False,
                transition="product",
                do_sibling=True,
                do_birth=True,
            )
        )
        b_rows.append(
            run_geometry(
                "single",
                seed,
                gates,
                basin=True,
                commit=True,
                transition="raw",
                do_sibling=False,
                do_birth=False,
            )
        )
    repeat = None
    if with_repeat:
        again = run_geometry(
            "product",
            int(gates["repeat_seed"]),
            gates,
            basin=False,
            commit=False,
            transition="product",
            do_sibling=True,
            do_birth=True,
        )
        first = next(r for r in a_rows if r["seed"] == int(gates["repeat_seed"]))
        repeat = {"match": digest_row(first) == digest_row(again), "first": digest_row(first), "second": digest_row(again)}
    voids = global_voids(a_rows + b_rows, gates)
    if repeat is not None and not repeat["match"]:
        voids.append("bitwise_mismatch")
    arm_a = judge_arm("A_product", a_rows, gates, extra="A")
    arm_b = judge_arm("B_basin", b_rows, gates, extra="B")
    if voids:
        arm_a["verdict"] = "VOID"
        arm_b["verdict"] = "VOID"
        arm_a["reasons"] = list(arm_a.get("reasons", [])) + voids
        arm_b["reasons"] = list(arm_b.get("reasons", [])) + voids
    c_detail = {"verdict": "NOT_RUN", "reason": "A and B did not both clear"}
    c_rows = None
    if arm_a["verdict"] == "PASS" and arm_b["verdict"] == "PASS":
        c_rows = []
        for seed in seeds:
            c_rows.append(
                run_geometry(
                    "product",
                    seed,
                    gates,
                    basin=True,
                    commit=True,
                    transition="product",
                    do_sibling=True,
                    do_birth=True,
                )
            )
        c_voids = global_voids(c_rows, gates)
        c_detail = judge_arm("C_compose", c_rows, gates, extra="A")
        if c_voids:
            c_detail["verdict"] = "VOID"
            c_detail["reasons"] = list(c_detail.get("reasons", [])) + c_voids
            voids.extend(c_voids)
    overall = _overall(arm_a["verdict"], arm_b["verdict"], c_detail["verdict"], voids)
    return {
        "seeds": seeds,
        "gate_hash": gate_hash(gates),
        "arm_a": arm_a,
        "arm_b": arm_b,
        "arm_c": c_detail,
        "overall": overall,
        "hard_fails": voids,
        "repeat": repeat,
        "public_beat_claim": False,
        "is_general_model": False,
        "mode_bits": False,
        "rows_a": _slim(a_rows),
        "rows_b": _slim(b_rows),
        "rows_c": _slim(c_rows) if c_rows else None,
    }


def _overall(a: str, b: str, c: str, voids: list[str]) -> str:
    if voids or a == "VOID" or b == "VOID" or c == "VOID":
        return "VOID"
    passed = [v for v in (a, b) if v == "PASS"]
    if c == "PASS" and a == "PASS" and b == "PASS":
        return "PASS"
    if a == "PASS" and b == "PASS" and c == "FAIL":
        return "PARTIAL"
    if len(passed) == 1:
        return "PARTIAL"
    if len(passed) == 2 and c == "NOT_RUN":
        return "PASS"
    return "FAIL"


def _slim(rows: list[dict] | None) -> list[dict] | None:
    if rows is None:
        return None
    out = []
    for r in rows:
        item = {
            "seed": r["seed"],
            "kind": r["kind"],
            "checks": r["checks"],
            "khat": r["khat"],
            "khat_train": r["khat_train"],
            "single": r["single"],
            "future_peek_ok": r["future_peek_ok"],
            "rail": {
                "t1": r["rail"]["t1"],
                "t4": r["rail"]["t4"],
                "t1_hits": r["rail"]["t1_hits"],
                "t1_n": r["rail"]["t1_n"],
                "t4_hits": r["rail"]["t4_hits"],
                "t4_n": r["rail"]["t4_n"],
                "snap_gap": r["rail"]["snap_gap"],
                "intermediate_exact_code_frac": r["rail"]["intermediate_exact_code_frac"],
                "per_law_t1": r["rail"]["per_law_t1"],
            },
            "unscaffolded": {k: r["unscaffolded"][k] for k in ("t1", "t4", "t1_hits", "t4_n") if k in r["unscaffolded"] or k in ("t1", "t4")},
            "shuffled_t1": r["shuffled"]["t1"],
            "hard": r["hard"],
            "gorilla": r["gorilla"],
            "rho": r["rho"],
            "stress": r["stress"],
            "clean_train_t1": r["clean_train_t1"],
            "t1_gap": r["t1_gap"],
            "t4_gap": r["t4_gap"],
        }
        # unscaffolded hits for the pool live on the full row; keep them
        item["unscaffolded"] = {
            "t1": r["unscaffolded"]["t1"],
            "t4": r["unscaffolded"]["t4"],
            "t1_hits": r["unscaffolded"]["t1_hits"],
            "t1_n": r["unscaffolded"]["t1_n"],
            "t4_hits": r["unscaffolded"]["t4_hits"],
            "t4_n": r["unscaffolded"]["t4_n"],
        }
        if r["sibling"] is not None:
            item["sibling"] = r["sibling"]
        if r["birth"] is not None:
            item["birth"] = r["birth"]
        out.append(item)
    return out


def assert_preregistered(gates: dict) -> None:
    digest = gate_hash(gates)
    if EXPECTED_HASH and digest != EXPECTED_HASH:
        raise SystemExit(f"gates.json drifted from EXPECTED_HASH {EXPECTED_HASH} (now {digest})")
    if not PREREG_PATH.is_file():
        raise SystemExit(f"missing pre-registration at {PREREG_PATH}")
    text = PREREG_PATH.read_text()
    if digest not in text:
        raise SystemExit("pre-registration does not contain the gate hash; refusing scored run")
