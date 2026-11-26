"""half_icl world and episode sets shared by the closed-form, fused-layer and Transformer scripts.

The world is the IMM-49/IMM-51 one: English words hashed onto a 256x16 geometry
lattice (d=64), eight walks y = normalize(W x) with W = 0.75Q + 0.25I, even walks
train and odd walks held. Episode sets (see gates.PROTOCOL["half_icl"]):

  published  build_episodes(..., 64, rng(seed+50)) exactly as IMM-49/51 scored them
  honest     256 held episodes per seed; no demo shares the query's x- or y-address
  noise      honest-style episodes with N(0,1) demo targets
  wrong      demos from a different held walk than the query
  val        fresh-map episodes on train-split rows of train walks (the only selection set)
"""

from __future__ import annotations

import numpy as np

from paths import WORDS, pin_word_lists

from experiment_controlled_emb_loop13_icl_tokenizer import ortho_maps
from experiment_fair_tf_benchmark import build_episodes, per_example_cos
from experiment_imm3_public_recheck import PUBLISHED
from experiment_open_english_walks_compare import build_open_english_tokenizer, make_dataset

BF = PUBLISHED["fair_tf"]["budget"]
K = 32
N_HONEST = 256


def _unit_rows(a: np.ndarray) -> np.ndarray:
    return (a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-8)).astype(np.float32)


def fresh_maps(rng: np.random.Generator, n: int, d: int) -> np.ndarray:
    q, _ = np.linalg.qr(rng.normal(0, 1, size=(n, d, d)))
    return (0.75 * q + 0.25 * np.eye(d)[None]).astype(np.float32)


def build_world(seed: int) -> dict:
    pin_word_lists()
    tok, _ = build_open_english_tokenizer(WORDS, BF["n_vocab"], BF["n_cabinets"], BF["n_slots"], BF["d"], seed)
    maps = ortho_maps(BF["n_walks"], BF["d"], seed + 7)
    all_w = set(range(BF["n_walks"]))
    train_w = set(range(0, BF["n_walks"], 2))
    held_w = all_w - train_w
    x, y, wid, *_ = make_dataset(tok, maps, BF["n_train"] + BF["n_test"], seed + 2, walk_allow=all_w)
    perm = np.random.default_rng(seed + 3).permutation(len(x))
    tr = perm[: BF["n_train"]]
    return {
        "seed": seed,
        "tok": tok,
        "maps": maps,
        "x": x,
        "y": y,
        "wid": wid,
        "ax": tok.encode_vec(x, method="factorized").astype(np.int64),
        "ay": tok.encode_vec(y, method="factorized").astype(np.int64),
        "train_w": train_w,
        "held_w": held_w,
        "tr_half": tr[np.isin(wid[tr], list(train_w))],
        "held_rows": np.flatnonzero(np.isin(wid, list(held_w))),
    }


def _pack(w: dict, demos: list, queries: list, sy_override: list | None = None) -> dict:
    x, y = w["x"], w["y"]
    dem = np.stack(demos)
    q = np.asarray(queries, dtype=np.int64)
    sy = np.stack(sy_override) if sy_override is not None else y[dem]
    return {"sx": x[dem].copy(), "sy": sy.astype(np.float32), "qx": x[q].copy(), "qy": y[q].copy(), "demo_rows": dem, "query_rows": q}


def published_episodes(w: dict) -> dict:
    sx, sy, qx, qy = build_episodes(w["x"], w["y"], w["wid"], w["held_w"], K, 64, np.random.default_rng(w["seed"] + 50))
    return {"sx": sx, "sy": sy, "qx": qx, "qy": qy}


def held_episodes(w: dict, rng_offset: int, *, corrupt: str | None = None, n_eps: int = N_HONEST, exclude_same_address: bool = True) -> dict:
    rng = np.random.default_rng(w["seed"] + rng_offset)
    held = sorted(w["held_w"])
    pools = {h: w["held_rows"][w["wid"][w["held_rows"]] == h] for h in held}
    demos, queries, noise_y = [], [], []
    for _ in range(n_eps):
        h = int(rng.choice(held))
        q = int(rng.choice(pools[h]))
        src = h
        if corrupt == "wrong_walk":
            src = int(rng.choice([u for u in held if u != h]))
        pool = pools[src]
        keep = pool != q
        if exclude_same_address:
            keep &= (w["ax"][pool] != w["ax"][q]) & (w["ay"][pool] != w["ay"][q])
        demos.append(rng.choice(pool[keep], size=K, replace=False))
        queries.append(q)
        if corrupt == "noise":
            noise_y.append(rng.normal(0, 1, size=(K, w["x"].shape[1])).astype(np.float32))
    return _pack(w, demos, queries, noise_y if corrupt == "noise" else None)


def validation_episodes(w: dict, n_eps: int = N_HONEST) -> dict:
    """One train walk per episode, as held episodes use one held walk (a walk owns 32 cabinets)."""
    rng = np.random.default_rng(w["seed"] + 80)
    walks = sorted(w["train_w"])
    pools = {t: w["tr_half"][w["wid"][w["tr_half"]] == t] for t in walks}
    maps = fresh_maps(rng, n_eps, w["x"].shape[1])
    sx, sy, qx, qy, dr, qr = [], [], [], [], [], []
    for e in range(n_eps):
        rows = pools[int(rng.choice(walks))]
        q = int(rng.choice(rows))
        pool = rows[(rows != q) & (w["ax"][rows] != w["ax"][q])]
        dem = rng.choice(pool, size=K, replace=False)
        xs = w["x"][dem]
        sx.append(xs)
        sy.append(_unit_rows(xs @ maps[e].T))
        qx.append(w["x"][q])
        qy.append(_unit_rows((w["x"][q] @ maps[e].T)[None])[0])
        dr.append(dem)
        qr.append(q)
    return {"sx": np.stack(sx), "sy": np.stack(sy), "qx": np.stack(qx), "qy": np.stack(qy), "demo_rows": np.stack(dr), "query_rows": np.asarray(qr)}


def episode_sets(w: dict) -> dict:
    return {
        "published": published_episodes(w),
        "honest": held_episodes(w, 70),
        "noise": held_episodes(w, 71, corrupt="noise"),
        "wrong": held_episodes(w, 72, corrupt="wrong_walk"),
        "val": validation_episodes(w),
    }


def same_address_demos(w: dict, ep: dict) -> int:
    dr, qr = ep["demo_rows"], ep["query_rows"]
    return int(((w["ax"][dr] == w["ax"][qr][:, None]) | (w["ay"][dr] == w["ay"][qr][:, None])).sum())


def per_item(tok, pred: np.ndarray, gold: np.ndarray) -> dict:
    c = per_example_cos(pred, gold)
    pa = tok.encode_vec(pred, method="factorized")
    ga = tok.encode_vec(gold, method="factorized")
    return {"ok80": (c >= 0.8).astype(np.int8), "ok_addr": (pa == ga).astype(np.int8), "cos": c.astype(np.float64)}


def summarize(items: dict) -> dict:
    return {
        "acc_cos80": float(np.mean(items["ok80"])),
        "addr_acc": float(np.mean(items["ok_addr"])),
        "emb_cos": float(np.mean(items["cos"])),
        "n": int(len(items["ok80"])),
    }
