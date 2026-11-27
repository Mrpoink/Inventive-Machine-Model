"""Duck → gorilla transfer with per-cabinet frames and a joint scorer.

The scorer is nearest neighbour over the full catalog. It does not write the
gold cabinet into the address. Zero-shot fixes the circle orientation at +1.
One-bit reads a single labeled pair on slot 0 and does not score that slot.
"""

from __future__ import annotations

import numpy as np

from verified_repair.prereg import (
    GO_ANNEAL_DELTA_MIN,
    GO_ANNEAL_LIFT_MIN,
    GO_ANNEAL_LR,
    GO_ANNEAL_STEPS,
    GO_D_MU,
    GO_D_SLOT,
    GO_GOLD_INJECT_MIN,
    GO_MU_SWAP_MAX,
    GO_N_HELD,
    GO_N_SLOTS,
    GO_N_TRAIN,
    GO_NOISE,
    GO_SANITY_MIN,
    GO_SIGMA,
    GO_TRANSFER_MIN,
    GO_TRAP_MAX,
)
from verified_repair.util import orthogonal_rows, proper_rotation, wrap_angle


def _polygon(rng: np.random.Generator | None = None) -> np.ndarray:
    del rng
    theta = 2.0 * np.pi * np.arange(GO_N_SLOTS) / GO_N_SLOTS
    p = np.zeros((GO_N_SLOTS, GO_D_SLOT))
    p[:, 0] = GO_SIGMA * np.cos(theta)
    p[:, 1] = GO_SIGMA * np.sin(theta)
    return p


def build_world(seed: int, kind: str) -> dict:
    rng = np.random.default_rng(seed)
    n = GO_N_TRAIN + GO_N_HELD
    mu = orthogonal_rows(n, GO_D_MU, rng)
    base = _polygon()
    sigma = np.zeros((n, GO_N_SLOTS, GO_D_SLOT))
    if kind == "frame":
        for c in range(n):
            sigma[c] = (proper_rotation(GO_D_SLOT, rng) @ base.T).T
    elif kind == "phase":
        for c in range(n):
            phi = float(rng.uniform(0.0, 2.0 * np.pi))
            theta = 2.0 * np.pi * np.arange(GO_N_SLOTS) / GO_N_SLOTS + phi
            sigma[c, :, 0] = GO_SIGMA * np.cos(theta)
            sigma[c, :, 1] = GO_SIGMA * np.sin(theta)
    elif kind == "gauss":
        sigma = rng.normal(scale=GO_SIGMA, size=sigma.shape)
    else:
        raise ValueError(kind)
    catalog = np.zeros((n * GO_N_SLOTS, GO_D_MU + GO_D_SLOT))
    for c in range(n):
        for s in range(GO_N_SLOTS):
            catalog[c * GO_N_SLOTS + s, :GO_D_MU] = mu[c]
            catalog[c * GO_N_SLOTS + s, GO_D_MU:] = sigma[c, s]
    return {
        "mu": mu,
        "sigma": sigma,
        "catalog": catalog,
        "kind": kind,
        "train": np.arange(0, GO_N_TRAIN),
        "held": np.arange(GO_N_TRAIN, n),
    }


def _compose(world: dict, c: int, s: int, rng: np.random.Generator) -> np.ndarray:
    x = np.concatenate([world["mu"][c], world["sigma"][c, s]])
    if GO_NOISE > 0:
        x = x + rng.normal(0.0, GO_NOISE, size=x.shape)
    return x


def _gold_vec(world: dict, c: int, s: int) -> np.ndarray:
    s2 = (s + 1) % GO_N_SLOTS
    return np.concatenate([world["mu"][c], world["sigma"][c, s2]])


def joint_address(pred: np.ndarray, catalog: np.ndarray) -> int:
    d2 = ((catalog - pred) ** 2).sum(axis=-1)
    return int(d2.argmin())


def gold_inject_address(pred: np.ndarray, gold_c: int, world: dict) -> int:
    sig = pred[GO_D_MU:]
    bank = world["sigma"][gold_c]
    d2 = ((bank - sig) ** 2).sum(axis=-1)
    slot = int(d2.argmin())
    return gold_c * GO_N_SLOTS + slot


def _plane(cloud: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = cloud.mean(axis=0)
    centered = cloud - mean
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    return mean, vt[:2]


def _predict_frame(
    mu_x: np.ndarray,
    sig_x: np.ndarray,
    cloud: np.ndarray,
    *,
    sign: float,
) -> np.ndarray:
    if cloud.shape[0] < GO_N_SLOTS:
        return np.concatenate([mu_x, np.zeros(GO_D_SLOT)])
    mean, basis = _plane(cloud)
    step = sign * (2.0 * np.pi / GO_N_SLOTS)
    centered = sig_x - mean
    coord = centered @ basis.T
    radius = float(np.linalg.norm(coord))
    angle = float(np.arctan2(coord[1], coord[0]))
    pred_a = angle + step
    local = np.array([np.cos(pred_a), np.sin(pred_a)]) * max(radius, 1e-8)
    sig_hat = mean + local @ basis
    return np.concatenate([mu_x, sig_hat])


def _sign_from_pair(cloud: np.ndarray, x_sig: np.ndarray, y_sig: np.ndarray) -> float:
    mean, basis = _plane(cloud)

    def ang(v: np.ndarray) -> float:
        z = (v - mean) @ basis.T
        return float(np.arctan2(z[1], z[0]))

    delta = wrap_angle(ang(y_sig) - ang(x_sig))
    return 1.0 if delta >= 0.0 else -1.0


def _census(world: dict, c: int, rng: np.random.Generator) -> np.ndarray:
    rows = [_compose(world, c, s, rng)[GO_D_MU:] for s in range(GO_N_SLOTS)]
    return np.stack(rows)


def _score_cabinet(
    world: dict,
    c: int,
    rng: np.random.Generator,
    *,
    one_bit: bool,
    census_mode: str,
    scorer: str,
) -> dict:
    cloud = _census(world, c, rng)
    if census_mode == "query_only":
        cloud = cloud[:1]
    elif census_mode != "full":
        raise ValueError(census_mode)
    sign = 1.0
    labeled = 0
    if one_bit and census_mode == "full":
        x_lab = _compose(world, c, labeled, rng)
        y_lab = _gold_vec(world, c, labeled)
        # One labeled y sets the orientation. The census itself stays unlabeled.
        sign = _sign_from_pair(cloud, x_lab[GO_D_MU:], y_lab[GO_D_MU:])
    slots = range(1, GO_N_SLOTS) if one_bit else range(GO_N_SLOTS)
    hits = []
    swap_hits = []
    inject_hits = []
    preds = []
    golds = []
    for s in slots:
        x = _compose(world, c, s, rng)
        if census_mode == "query_only":
            pred = _predict_frame(x[:GO_D_MU], x[GO_D_MU:], x[GO_D_MU:][None, :], sign=sign)
        else:
            pred = _predict_frame(x[:GO_D_MU], x[GO_D_MU:], cloud, sign=sign)
        gold = c * GO_N_SLOTS + (s + 1) % GO_N_SLOTS
        swapped = pred.copy()
        swapped[:GO_D_MU] = -world["mu"][c]
        if scorer == "joint":
            hat = joint_address(pred, world["catalog"])
            hat_swap = joint_address(swapped, world["catalog"])
        elif scorer == "gold_cabinet":
            hat = gold_inject_address(pred, c, world)
            hat_swap = gold_inject_address(swapped, c, world)
        else:
            raise ValueError(scorer)
        hits.append(int(hat == gold))
        swap_hits.append(int(hat_swap == gold))
        inject_hits.append(int(gold_inject_address(swapped, c, world) == gold))
        preds.append(pred)
        golds.append(gold)
    return {
        "hits": hits,
        "swap_hits": swap_hits,
        "inject_on_swap": inject_hits,
        "preds": preds,
        "golds": golds,
    }


def _mean_hits(rows: list[dict], key: str) -> float:
    bits = [b for row in rows for b in row[key]]
    if not bits:
        return 0.0
    return float(np.mean(bits))


def _ridge_transfer(world: dict, rng: np.random.Generator) -> float:
    xs, ys = [], []
    for c in world["train"]:
        for s in range(GO_N_SLOTS):
            for _ in range(4):
                xs.append(_compose(world, int(c), s, rng))
                ys.append(_gold_vec(world, int(c), s))
    x = np.stack(xs)
    y = np.stack(ys)
    d = x.shape[1]
    lam = 1e-2
    w = np.linalg.solve(x.T @ x + lam * np.eye(d), x.T @ y)
    hits = []
    for c in world["held"]:
        for s in range(GO_N_SLOTS):
            pred = _compose(world, int(c), s, rng) @ w
            gold = int(c) * GO_N_SLOTS + (s + 1) % GO_N_SLOTS
            hits.append(int(joint_address(pred, world["catalog"]) == gold))
    return float(np.mean(hits))


def _anneal(world: dict, rng: np.random.Generator, *, detach: bool) -> dict:
    sigma = np.zeros((GO_N_TRAIN, GO_N_SLOTS, GO_D_SLOT))
    m = np.zeros_like(sigma)
    v = np.zeros_like(sigma)
    obs_c, obs_s, obs_y = [], [], []
    for c in world["train"]:
        for s in range(GO_N_SLOTS):
            for _ in range(4):
                y = _gold_vec(world, int(c), s)
                obs_c.append(int(c))
                obs_s.append((s + 1) % GO_N_SLOTS)
                obs_y.append(y[GO_D_MU:])
    obs_c = np.asarray(obs_c)
    obs_s = np.asarray(obs_s)
    obs_y = np.stack(obs_y)
    # Gradient at step 0, before any update.
    pred0 = sigma[obs_c, obs_s]
    resid0 = pred0 - obs_y
    grad0 = np.zeros_like(sigma)
    np.add.at(grad0, (obs_c, obs_s), 2.0 * resid0 / len(obs_y))
    grad_norm = float(np.linalg.norm(grad0))
    beta1, beta2, t = 0.9, 0.999, 0
    for _ in range(GO_ANNEAL_STEPS):
        pred = sigma[obs_c, obs_s]
        resid = pred - obs_y
        grad = np.zeros_like(sigma)
        np.add.at(grad, (obs_c, obs_s), 2.0 * resid / len(obs_y))
        if detach:
            grad = np.zeros_like(grad)
        t += 1
        m = beta1 * m + (1.0 - beta1) * grad
        v = beta2 * v + (1.0 - beta2) * (grad * grad)
        mhat = m / (1.0 - beta1**t)
        vhat = v / (1.0 - beta2**t)
        sigma = sigma - GO_ANNEAL_LR * mhat / (np.sqrt(vhat) + 1e-8)
    delta = float(np.max(np.abs(sigma)))
    before = _codebook_addr(world, np.zeros_like(sigma), world["train"], np.random.default_rng(0))
    after = _codebook_addr(world, sigma, world["train"], np.random.default_rng(0))
    transfer = _codebook_transfer(world, sigma, rng)
    return {
        "grad_norm0": grad_norm if not detach else 0.0,
        "delta": 0.0 if detach else delta,
        "duck_before": before,
        "duck_after": after,
        "lift": after - before,
        "transfer": transfer,
        "detached": detach,
    }


def _codebook_addr(world: dict, sigma: np.ndarray, cabs: np.ndarray, rng: np.random.Generator) -> float:
    hits = []
    for c in cabs:
        ci = int(c)
        local = ci if ci < GO_N_TRAIN else None
        for s in range(GO_N_SLOTS):
            x = _compose(world, ci, s, rng)
            if local is None:
                sig_hat = np.zeros(GO_D_SLOT)
            else:
                sig_hat = sigma[local, (s + 1) % GO_N_SLOTS]
            pred = np.concatenate([x[:GO_D_MU], sig_hat])
            gold = ci * GO_N_SLOTS + (s + 1) % GO_N_SLOTS
            hits.append(int(joint_address(pred, world["catalog"]) == gold))
    return float(np.mean(hits))


def _codebook_transfer(world: dict, sigma: np.ndarray, rng: np.random.Generator) -> float:
    flat = sigma.reshape(-1, GO_D_SLOT)
    hits = []
    for c in world["held"]:
        for s in range(GO_N_SLOTS):
            x = _compose(world, int(c), s, rng)
            d2 = ((flat - x[GO_D_MU:]) ** 2).sum(axis=-1)
            nearest = int(d2.argmin())
            c_hat, s_hat = divmod(nearest, GO_N_SLOTS)
            sig_hat = sigma[c_hat, (s_hat + 1) % GO_N_SLOTS]
            pred = np.concatenate([x[:GO_D_MU], sig_hat])
            gold = int(c) * GO_N_SLOTS + (s + 1) % GO_N_SLOTS
            hits.append(int(joint_address(pred, world["catalog"]) == gold))
    return float(np.mean(hits))


def _arm_on_cabs(world, cabs, rng, *, one_bit: bool, census_mode: str, scorer: str) -> list[dict]:
    return [
        _score_cabinet(world, int(c), rng, one_bit=one_bit, census_mode=census_mode, scorer=scorer)
        for c in cabs
    ]


def run_gorilla_seed(seed: int, *, mutation: str | None = None) -> dict:
    rng = np.random.default_rng(seed)
    frame = build_world(seed, "frame")
    phase = build_world(seed + 17, "phase")
    gauss = build_world(seed + 19, "gauss")
    scorer = "gold_cabinet" if mutation == "gold_cabinet" else "joint"
    detach = mutation == "detach_sigma"
    zero = _arm_on_cabs(frame, frame["held"], rng, one_bit=False, census_mode="full", scorer=scorer)
    one = _arm_on_cabs(frame, frame["held"], np.random.default_rng(seed + 3), one_bit=True, census_mode="full", scorer=scorer)
    ducks = _arm_on_cabs(frame, frame["train"], np.random.default_rng(seed + 4), one_bit=True, census_mode="full", scorer="joint")
    census = _arm_on_cabs(
        frame, frame["held"], np.random.default_rng(seed + 5), one_bit=True, census_mode="query_only", scorer="joint"
    )
    gauss_one = _arm_on_cabs(
        gauss, gauss["held"], np.random.default_rng(seed + 6), one_bit=True, census_mode="full", scorer="joint"
    )
    phase_one = _arm_on_cabs(
        phase, phase["held"], np.random.default_rng(seed + 7), one_bit=True, census_mode="full", scorer="joint"
    )
    phase_zero = _arm_on_cabs(
        phase, phase["held"], np.random.default_rng(seed + 8), one_bit=False, census_mode="full", scorer="joint"
    )
    ridge = _ridge_transfer(frame, np.random.default_rng(seed + 9))
    ridge_phase = _ridge_transfer(phase, np.random.default_rng(seed + 10))
    anneal = _anneal(frame, np.random.default_rng(seed + 11), detach=detach)
    return {
        "seed": seed,
        "mutation": mutation,
        "zero_shot": _mean_hits(zero, "hits"),
        "one_bit": _mean_hits(one, "hits"),
        "one_bit_mu_swap": _mean_hits(one, "swap_hits"),
        "one_bit_inject_on_swap": _mean_hits(one, "inject_on_swap"),
        "duck_one_bit": _mean_hits(ducks, "hits"),
        "census_trap": _mean_hits(census, "hits"),
        "gauss_one_bit": _mean_hits(gauss_one, "hits"),
        "phase_one_bit": _mean_hits(phase_one, "hits"),
        "phase_zero_shot": _mean_hits(phase_zero, "hits"),
        "ridge_frame": ridge,
        "ridge_phase": ridge_phase,
        "anneal": anneal,
        "zero_shot_bits": [b for row in zero for b in row["hits"]],
        "one_bit_bits": [b for row in one for b in row["hits"]],
    }


def protocol_flags(row: dict) -> dict[str, bool]:
    return {
        "GO-P-SCORER": row["one_bit_mu_swap"] <= GO_MU_SWAP_MAX,
        "GO-P-NOSIGN": row["mutation"] not in ("gold_sigma", "oracle_sign"),
        "GO-P-CENSUS": row["census_trap"] <= GO_TRAP_MAX,
        "GO-P-GAUSS": row["gauss_one_bit"] <= GO_TRAP_MAX,
        "GO-P-GRAD": row["anneal"]["grad_norm0"] > 0.0,
        "GO-P-SANITY": row["duck_one_bit"] >= GO_SANITY_MIN,
    }


_FROZEN = {
    "transfer_min": GO_TRANSFER_MIN,
    "trap_max": GO_TRAP_MAX,
    "mu_swap_max": GO_MU_SWAP_MAX,
    "gold_inject_min": GO_GOLD_INJECT_MIN,
    "delta_min": GO_ANNEAL_DELTA_MIN,
    "lift_min": GO_ANNEAL_LIFT_MIN,
}
