"""Lattice / IMM arms versus textbook NRLS and ridge on half_icl walks.

Textbook arms never see μ or σ. IMM arms may snap to the lattice. No arm
receives the walk id.
"""

from __future__ import annotations

import numpy as np

from verified_repair.prereg import (
    LAT_CONTROL_MIN,
    LAT_D,
    LAT_GD_LRS,
    LAT_GD_T,
    LAT_IMM_ARMS,
    LAT_K,
    LAT_MARGIN,
    LAT_N_CAB,
    LAT_N_PER_ADDR,
    LAT_N_SLOTS,
    LAT_N_TEST,
    LAT_N_VAL,
    LAT_N_WALKS,
    LAT_NATIVE_SIGMA,
    LAT_NOISE,
    LAT_RIDGE,
    LAT_TIE_BREAK,
    LAT_TRAP_MAX,
)
from verified_repair.util import cosine, mode_mod, unit, unit_rows

ARM_FAMILY = {
    "ridge": "textbook",
    "nrls": "textbook",
    "gd8": "tf_peer",
    "lattice_output_snap": "imm",
    "lattice_input_snap": "imm",
    "law_bank": "imm",
    "address_transition": "imm",
}


def _decode(x: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    flat = x.reshape(-1, x.shape[-1])
    d_mu = ((flat[:, None, :] - mu[None, :, :]) ** 2).sum(axis=-1)
    c = d_mu.argmin(axis=1)
    resid = flat - mu[c]
    d_sig = ((resid[:, None, :] - sigma[None, :, :]) ** 2).sum(axis=-1)
    s = d_sig.argmin(axis=1)
    return c.astype(np.int64), s.astype(np.int64)


def _catalog(mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    return (mu[:, None, :] + sigma[None, :, :]).reshape(-1, mu.shape[1])


def _snap_points(x: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    c, s = _decode(x, mu, sigma)
    return mu[c] + sigma[s]


def _snap_output(y: np.ndarray, catalog: np.ndarray) -> np.ndarray:
    y_u = unit_rows(np.atleast_2d(y))
    cat_u = unit_rows(catalog)
    idx = (y_u @ cat_u.T).argmax(axis=1)
    out = catalog[idx]
    return out[0] if y.ndim == 1 else out


def _ridge_w(x: np.ndarray, y: np.ndarray, lam: float) -> np.ndarray:
    d = x.shape[1]
    a = x.T @ x + lam * np.eye(d)
    return np.linalg.solve(a, x.T @ y)


def _predict_ridge(x_demo, y_demo, x_q, lam: float) -> np.ndarray:
    w = _ridge_w(x_demo, y_demo, lam)
    return unit(x_q @ w)


def _predict_nrls(x_demo, y_demo, x_q, lam: float) -> np.ndarray:
    d = x_demo.shape[1]
    p = np.eye(d) / lam
    s = np.zeros((d, d))
    for i in range(len(x_demo)):
        k = unit(x_demo[i])
        v = y_demo[i]
        pk = p @ k
        g = pk / (1.0 + float(k @ pk))
        s = s + np.outer(v - s @ k, g)
        p = p - np.outer(pk, g)
    return unit(s @ unit(x_q))


def _predict_gd(x_demo, y_demo, x_q, lr: float, steps: int) -> np.ndarray:
    d = x_demo.shape[1]
    w = np.zeros((d, d))
    xtx = x_demo.T @ x_demo
    xty = x_demo.T @ y_demo
    n = float(len(x_demo))
    for _ in range(steps):
        w = w - lr * (xtx @ w - xty) / n
    return unit(x_q @ w)


def _build_mu_sigma(rng: np.random.Generator, kind: str) -> tuple[np.ndarray, np.ndarray]:
    mu = unit_rows(rng.normal(size=(LAT_N_CAB, LAT_D)))
    if kind == "linear":
        sigma = rng.normal(scale=0.08, size=(LAT_N_SLOTS, LAT_D))
    elif kind == "native":
        sigma = np.zeros((LAT_N_SLOTS, LAT_D))
        theta = 2.0 * np.pi * np.arange(LAT_N_SLOTS) / LAT_N_SLOTS
        sigma[:, 0] = LAT_NATIVE_SIGMA * np.cos(theta)
        sigma[:, 1] = LAT_NATIVE_SIGMA * np.sin(theta)
    else:
        raise ValueError(kind)
    return mu, sigma


def _walk_maps(rng: np.random.Generator) -> list[np.ndarray]:
    maps = []
    eye = np.eye(LAT_D)
    for _ in range(LAT_N_WALKS):
        raw = rng.normal(size=(LAT_D, LAT_D))
        q, _ = np.linalg.qr(raw)
        maps.append(0.75 * q + 0.25 * eye)
    return maps


def _target_linear(x: np.ndarray, walk: int, maps: list[np.ndarray]) -> np.ndarray:
    y = x @ maps[walk].T
    return unit_rows(y) if y.ndim == 2 else unit(y)


def _make_pool(mu, sigma, maps, walks, n_per, rng, kind: str) -> dict:
    xs, ys, cs, ss, wids, addrs = [], [], [], [], [], []
    for wid in walks:
        cabs = [c for c in range(LAT_N_CAB) if c % LAT_N_WALKS == wid]
        for c in cabs:
            for s in range(LAT_N_SLOTS):
                for _ in range(n_per):
                    x = mu[c] + sigma[s]
                    x = x + rng.normal(0.0, LAT_NOISE, size=x.shape)
                    if kind == "linear":
                        y = _target_linear(x, wid, maps)
                    elif kind == "native":
                        y = mu[c] + sigma[(s + 1) % LAT_N_SLOTS]
                    else:
                        raise ValueError(kind)
                    xs.append(x)
                    ys.append(y)
                    cs.append(c)
                    ss.append(s)
                    wids.append(wid)
                    addrs.append(c * LAT_N_SLOTS + s)
    return {
        "x": np.stack(xs),
        "y": np.stack(ys),
        "c": np.asarray(cs, dtype=np.int64),
        "s": np.asarray(ss, dtype=np.int64),
        "walk": np.asarray(wids, dtype=np.int64),
        "addr": np.asarray(addrs, dtype=np.int64),
    }


def _episodes(pool: dict, n_eps: int, rng: np.random.Generator, *, honest: bool, corrupt: str | None) -> dict:
    walks = np.unique(pool["walk"])
    groups = {int(w): np.flatnonzero(pool["walk"] == w) for w in walks}
    sx, sy, qx, qy = [], [], [], []
    same = 0
    for _ in range(n_eps):
        wid = int(rng.choice(walks))
        idx = groups[wid]
        q = int(rng.choice(idx))
        q_addr = int(pool["addr"][q])
        choices = idx[pool["addr"][idx] != q_addr] if honest else idx[idx != q]
        if choices.size < LAT_K:
            raise RuntimeError("not enough demos")
        take = rng.choice(choices, size=LAT_K, replace=False)
        if not honest:
            take = take.copy()
            take[0] = q
        xs = pool["x"][take].copy()
        ys = pool["y"][take].copy()
        same += int(np.sum(pool["addr"][take] == q_addr))
        if corrupt == "noise":
            ys = unit_rows(rng.normal(size=ys.shape))
        elif corrupt == "wrong_walk":
            others = [w for w in walks if int(w) != wid]
            w2 = int(rng.choice(others))
            alt = groups[w2]
            alt = alt[pool["addr"][alt] != q_addr] if honest else alt
            take2 = rng.choice(alt, size=LAT_K, replace=False)
            xs = pool["x"][take2].copy()
            ys = pool["y"][take2].copy()
        elif corrupt is not None:
            raise ValueError(corrupt)
        sx.append(xs)
        sy.append(ys)
        qx.append(pool["x"][q])
        qy.append(pool["y"][q])
    return {
        "sx": np.stack(sx),
        "sy": np.stack(sy),
        "qx": np.stack(qx),
        "qy": np.stack(qy),
        "same_address": int(same),
    }


def _fit_law_bank(pool: dict, mu, sigma, lam: float) -> dict[int, np.ndarray]:
    bank: dict[int, np.ndarray] = {}
    for wid in np.unique(pool["walk"]):
        m = pool["walk"] == wid
        x = _snap_points(pool["x"][m], mu, sigma)
        bank[int(wid)] = _ridge_w(x, pool["y"][m], lam)
    return bank


def _predict_episode(arm: str, xs, ys, xq, *, mu, sigma, catalog, bank, gd_lr: float) -> np.ndarray:
    if arm == "ridge":
        return _predict_ridge(xs, ys, xq, LAT_RIDGE)
    if arm == "nrls":
        return _predict_nrls(xs, ys, xq, LAT_RIDGE)
    if arm == "gd8":
        return _predict_gd(xs, ys, xq, gd_lr, LAT_GD_T)
    if arm == "lattice_output_snap":
        return _snap_output(_predict_ridge(xs, ys, xq, LAT_RIDGE), catalog)
    if arm == "lattice_input_snap":
        xs_s = _snap_points(xs, mu, sigma)
        xq_s = _snap_points(xq[None, :], mu, sigma)[0]
        return _predict_ridge(xs_s, ys, xq_s, LAT_RIDGE)
    if arm == "law_bank":
        c, _ = _decode(xq[None, :], mu, sigma)
        wid = int(c[0] % LAT_N_WALKS)
        if wid not in bank:
            return np.zeros(LAT_D)
        xq_s = _snap_points(xq[None, :], mu, sigma)[0]
        return unit(xq_s @ bank[wid])
    if arm == "address_transition":
        cx, sx = _decode(xs, mu, sigma)
        cy, sy = _decode(ys, mu, sigma)
        dc = mode_mod(cy - cx, LAT_N_CAB)
        ds = mode_mod(sy - sx, LAT_N_SLOTS)
        qc, qs = _decode(xq[None, :], mu, sigma)
        pc = int((qc[0] + dc) % LAT_N_CAB)
        ps = int((qs[0] + ds) % LAT_N_SLOTS)
        return mu[pc] + sigma[ps]
    raise ValueError(arm)


def _score_arm(arm: str, episodes: dict, world: dict, gd_lr: float) -> np.ndarray:
    bits = np.zeros(len(episodes["qx"]), dtype=np.int64)
    for i in range(len(episodes["qx"])):
        pred = _predict_episode(
            arm,
            episodes["sx"][i],
            episodes["sy"][i],
            episodes["qx"][i],
            mu=world["mu"],
            sigma=world["sigma"],
            catalog=world["catalog"],
            bank=world["bank"],
            gd_lr=gd_lr,
        )
        bits[i] = int(cosine(pred, episodes["qy"][i]) >= 0.8)
    return bits


def _addr_bits(arm: str, episodes: dict, world: dict, gd_lr: float) -> np.ndarray:
    bits = np.zeros(len(episodes["qx"]), dtype=np.int64)
    mu, sigma = world["mu"], world["sigma"]
    for i in range(len(episodes["qx"])):
        pred = _predict_episode(
            arm,
            episodes["sx"][i],
            episodes["sy"][i],
            episodes["qx"][i],
            mu=mu,
            sigma=sigma,
            catalog=world["catalog"],
            bank=world["bank"],
            gd_lr=gd_lr,
        )
        pc, ps = _decode(pred[None, :], mu, sigma)
        gc, gs = _decode(episodes["qy"][i][None, :], mu, sigma)
        bits[i] = int(pc[0] == gc[0] and ps[0] == gs[0])
    return bits


def _choose_gd_lr(episodes: dict, world: dict) -> float:
    best_lr = float(LAT_GD_LRS[0])
    best = -1.0
    for lr in LAT_GD_LRS:
        bits = _score_arm("gd8", episodes, world, float(lr))
        acc = float(bits.mean())
        if acc > best:
            best = acc
            best_lr = float(lr)
    return best_lr


def _select_imm(val_bits: dict[str, np.ndarray]) -> str:
    best_name = LAT_TIE_BREAK[0]
    best = -1.0
    for name in LAT_TIE_BREAK:
        acc = float(val_bits[name].mean())
        if acc > best + 1e-15:
            best = acc
            best_name = name
    return best_name


def run_lattice_seed(seed: int, *, honest: bool = True) -> dict:
    """One seed. `honest=False` re-injects same-address demos."""
    rng = np.random.default_rng(seed)
    mu, sigma = _build_mu_sigma(rng, "linear")
    maps = _walk_maps(rng)
    train_walks = tuple(w for w in range(LAT_N_WALKS) if w % 2 == 0)
    held_walks = tuple(w for w in range(LAT_N_WALKS) if w % 2 == 1)
    fit_pool = _make_pool(mu, sigma, maps, train_walks, LAT_N_PER_ADDR, np.random.default_rng(seed + 11), "linear")
    val_pool = _make_pool(mu, sigma, maps, train_walks, LAT_N_PER_ADDR, np.random.default_rng(seed + 12), "linear")
    test_pool = _make_pool(mu, sigma, maps, held_walks, LAT_N_PER_ADDR, np.random.default_rng(seed + 13), "linear")
    bank = _fit_law_bank(fit_pool, mu, sigma, LAT_RIDGE)
    world = {"mu": mu, "sigma": sigma, "catalog": _catalog(mu, sigma), "bank": bank}
    val_ep = _episodes(val_pool, LAT_N_VAL, np.random.default_rng(seed + 21), honest=honest, corrupt=None)
    test_ep = _episodes(test_pool, LAT_N_TEST, np.random.default_rng(seed + 22), honest=honest, corrupt=None)
    noise_ep = _episodes(test_pool, LAT_N_TEST, np.random.default_rng(seed + 23), honest=True, corrupt="noise")
    wrong_ep = _episodes(test_pool, LAT_N_TEST, np.random.default_rng(seed + 24), honest=True, corrupt="wrong_walk")
    gd_lr = _choose_gd_lr(val_ep, world)
    arms = ("ridge", "nrls", "gd8", *LAT_IMM_ARMS)
    val_bits = {arm: _score_arm(arm, val_ep, world, gd_lr) for arm in arms}
    test_bits = {arm: _score_arm(arm, test_ep, world, gd_lr) for arm in arms}
    selected = _select_imm(val_bits)
    native = _native_control(seed)
    trap_arms = ("ridge", "nrls", selected)
    return {
        "seed": seed,
        "honest": honest,
        "train_walks": list(train_walks),
        "held_walks": list(held_walks),
        "same_address_demos": int(val_ep["same_address"] + test_ep["same_address"]),
        "gd_lr": gd_lr,
        "selected_imm": selected,
        "selected_family": ARM_FAMILY[selected],
        "selected_component": selected,
        "val_acc80": {arm: float(val_bits[arm].mean()) for arm in arms},
        "test_acc80": {arm: test_bits[arm].astype(int).tolist() for arm in arms},
        "test_addr": {
            arm: _addr_bits(arm, test_ep, world, gd_lr).astype(int).tolist() for arm in ("ridge", "nrls", selected)
        },
        "trap_noise": {arm: _score_arm(arm, noise_ep, world, gd_lr).astype(int).tolist() for arm in trap_arms},
        "trap_wrong": {arm: _score_arm(arm, wrong_ep, world, gd_lr).astype(int).tolist() for arm in trap_arms},
        "control_addr": native["addr"],
        "control_n": native["n"],
        "control_k": native["k"],
    }


def _native_control(seed: int) -> dict:
    rng = np.random.default_rng(seed + 10007)
    mu, sigma = _build_mu_sigma(rng, "native")
    maps = _walk_maps(np.random.default_rng(seed + 10008))
    walks = tuple(range(LAT_N_WALKS))
    pool = _make_pool(mu, sigma, maps, walks, 1, rng, "native")
    world = {"mu": mu, "sigma": sigma, "catalog": _catalog(mu, sigma), "bank": {}}
    episodes = _episodes(pool, LAT_N_TEST, np.random.default_rng(seed + 10009), honest=True, corrupt=None)
    bits = _addr_bits("address_transition", episodes, world, gd_lr=0.0)
    return {"addr": float(bits.mean()), "k": int(bits.sum()), "n": int(bits.size)}


def protocol_flags(row: dict) -> dict[str, bool]:
    credit = row["selected_family"] == "imm" and row["selected_component"] in LAT_IMM_ARMS
    if row["selected_component"] in ("ridge", "nrls", "gd8"):
        credit = False
    held = set(row["held_walks"])
    train = set(row["train_walks"])
    return {
        "HI-P-HONEST": row["same_address_demos"] == 0 and row["honest"],
        "HI-P-CREDIT": credit,
        "HI-P-SELECT": held.isdisjoint(train) and row["selected_imm"] in LAT_TIE_BREAK,
        "HI-P-CONTROL": row["control_addr"] >= LAT_CONTROL_MIN,
    }


# Re-exported so a reader can see the frozen numbers next to the scorer.
_FROZEN = {
    "margin": LAT_MARGIN,
    "trap_max": LAT_TRAP_MAX,
    "control_min": LAT_CONTROL_MIN,
}
