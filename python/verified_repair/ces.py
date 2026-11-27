"""Contractive energy-score rollout without a law id.

Context is K one-step pairs from other slots of the same cabinet. The
structured arm adds a μ delta and a 2×2 Procrustes map, then a residual MLP
trained with the energy score. Unconditioned CES sees x only. Hard
law+rebuild is the baseline and is the only arm that reads the law name.
"""

from __future__ import annotations

import numpy as np

from verified_repair.prereg import (
    CES_BATCH,
    CES_D_MU,
    CES_D_SLOT,
    CES_EPOCHS,
    CES_GAP_MAX,
    CES_HARD_MIN,
    CES_HIDDEN,
    CES_K,
    CES_LAWS,
    CES_LR,
    CES_M,
    CES_N_FIT,
    CES_N_HELD,
    CES_N_SLOTS,
    CES_N_TRAIN,
    CES_N_VAL,
    CES_NOISE,
    CES_RHO_COEF,
    CES_RHO_MAX,
    CES_RHO_TARGET,
    CES_SANITY_MIN,
    CES_SIGMA,
    CES_T,
    CES_T4_MIN,
    CES_TAU,
    CES_TRAP_MAX,
)
from verified_repair.util import kabsch, orthogonal_rows

D = CES_D_MU + CES_D_SLOT
FEAT = CES_D_MU + 4 + D
CTX_IN = D + FEAT
LAW_INDEX = {name: i for i, name in enumerate(CES_LAWS)}


def _sigma() -> np.ndarray:
    sigma = np.zeros((CES_N_SLOTS, CES_D_SLOT))
    theta = 2.0 * np.pi * np.arange(CES_N_SLOTS) / CES_N_SLOTS
    sigma[:, 0] = CES_SIGMA * np.cos(theta)
    sigma[:, 1] = CES_SIGMA * np.sin(theta)
    return sigma


def _cycles(ids: np.ndarray) -> dict[int, int]:
    out = {}
    for i, c in enumerate(ids.tolist()):
        out[int(c)] = int(ids[(i + 1) % len(ids)])
    return out


def build_world(seed: int) -> dict:
    rng = np.random.default_rng(seed)
    n = CES_N_FIT + CES_N_VAL + CES_N_HELD
    mu = orthogonal_rows(n, CES_D_MU, rng)
    fit = np.arange(0, CES_N_FIT)
    val = np.arange(CES_N_FIT, CES_N_FIT + CES_N_VAL)
    held = np.arange(CES_N_FIT + CES_N_VAL, n)
    group_of = {}
    for c in fit.tolist():
        group_of[int(c)] = "fit"
    for c in val.tolist():
        group_of[int(c)] = "val"
    for c in held.tolist():
        group_of[int(c)] = "held"
    return {
        "mu": mu,
        "sigma": _sigma(),
        "fit": fit,
        "val": val,
        "held": held,
        "group_of": group_of,
        "cycle": {"fit": _cycles(fit), "val": _cycles(val), "held": _cycles(held)},
    }


def _group(world: dict, c: int) -> str:
    return world["group_of"][int(c)]


def apply_law(world: dict, c: int, s: int, law: str) -> tuple[int, int]:
    if law == "plus1":
        return c, (s + 1) % CES_N_SLOTS
    if law == "plus3":
        return c, (s + 3) % CES_N_SLOTS
    if law == "mirror":
        return c, (-s) % CES_N_SLOTS
    if law == "hypernym":
        return world["cycle"][_group(world, c)][c], s
    raise ValueError(law)


def _compose(world: dict, c: int, s: int, rng: np.random.Generator | None, noise: float) -> np.ndarray:
    x = np.concatenate([world["mu"][c], world["sigma"][s]])
    if noise > 0 and rng is not None:
        x = x + rng.normal(0.0, noise, size=x.shape)
    return x


def _decode(world: dict, v: np.ndarray) -> tuple[int, int]:
    mu = world["mu"]
    c = int(((v[:CES_D_MU] - mu) ** 2).sum(axis=-1).argmin())
    resid = v[CES_D_MU:]
    s = int(((resid - world["sigma"]) ** 2).sum(axis=-1).argmin())
    return c, s


def _features(dx: np.ndarray, dy: np.ndarray, *, law_id: int | None) -> np.ndarray:
    mu_delta = (dy[:, :CES_D_MU] - dx[:, :CES_D_MU]).mean(axis=0)
    src = dx[:, CES_D_MU:CES_D_MU + 2]
    dst = dy[:, CES_D_MU:CES_D_MU + 2]
    rot = kabsch(src, dst, reflections=True).reshape(-1)
    feat = np.concatenate([mu_delta, rot, dy.mean(axis=0)])
    if law_id is None:
        return feat
    one = np.zeros(len(CES_LAWS))
    one[law_id] = 1.0
    return np.concatenate([feat, one])


def _demos(world, c, s, law, rng, *, corrupt: str | None) -> tuple[np.ndarray, np.ndarray]:
    others = [i for i in range(CES_N_SLOTS) if i != int(s)]
    pick = rng.choice(others, size=CES_K, replace=False)
    use_law = law
    if corrupt == "wrong_law":
        use_law = CES_LAWS[(LAW_INDEX[law] + 1) % len(CES_LAWS)]
    dx, dy = [], []
    for sp in pick:
        dx.append(_compose(world, c, int(sp), rng, CES_NOISE))
        c2, s2 = apply_law(world, c, int(sp), use_law)
        dy.append(_compose(world, c2, s2, None, 0.0))
    dy_a = np.stack(dy)
    if corrupt == "shuffle":
        dy_a = dy_a[rng.permutation(CES_K)]
    return np.stack(dx), dy_a


def gelu(z: np.ndarray) -> np.ndarray:
    return 0.5 * z * (1.0 + np.tanh(0.7978845608 * (z + 0.044715 * z**3)))


def gelu_grad(z: np.ndarray) -> np.ndarray:
    u = 0.7978845608 * (z + 0.044715 * z**3)
    t = np.tanh(u)
    du = 0.7978845608 * (1.0 + 3.0 * 0.044715 * z * z)
    return 0.5 * (1.0 + t) + 0.5 * z * (1.0 - t * t) * du


class MLP:
    def __init__(self, din: int, hidden: int, dout: int, rng: np.random.Generator):
        self.W1 = rng.normal(0.0, 1.0 / np.sqrt(din), size=(din, hidden))
        self.b1 = np.zeros(hidden)
        self.W2 = rng.normal(0.0, 0.01 / np.sqrt(hidden), size=(hidden, dout))
        self.b2 = np.zeros(dout)
        self.m = {k: np.zeros_like(v) for k, v in self._params().items()}
        self.v = {k: np.zeros_like(v) for k, v in self._params().items()}
        self.t = 0

    def _params(self) -> dict[str, np.ndarray]:
        return {"W1": self.W1, "b1": self.b1, "W2": self.W2, "b2": self.b2}

    def forward(self, x: np.ndarray) -> tuple[np.ndarray, dict]:
        z1 = x @ self.W1 + self.b1
        h = gelu(z1)
        out = h @ self.W2 + self.b2
        return out, {"x": x, "z1": z1, "h": h}

    def backward(self, grad_out: np.ndarray, cache: dict) -> dict[str, np.ndarray]:
        g_w2 = cache["h"].T @ grad_out
        g_b2 = grad_out.sum(axis=0)
        g_h = grad_out @ self.W2.T * gelu_grad(cache["z1"])
        g_w1 = cache["x"].T @ g_h
        g_b1 = g_h.sum(axis=0)
        return {"W1": g_w1, "b1": g_b1, "W2": g_w2, "b2": g_b2}

    def adam(self, grads: dict[str, np.ndarray], lr: float) -> None:
        self.t += 1
        params = self._params()
        for key, g in grads.items():
            g = np.clip(g, -5.0, 5.0)
            self.m[key] = 0.9 * self.m[key] + 0.1 * g
            self.v[key] = 0.999 * self.v[key] + 0.001 * (g * g)
            mhat = self.m[key] / (1.0 - 0.9**self.t)
            vhat = self.v[key] / (1.0 - 0.999**self.t)
            params[key][...] = params[key] - lr * mhat / (np.sqrt(vhat) + 1e-8)


def _es_grad(samples: np.ndarray, y: np.ndarray) -> np.ndarray:
    m = samples.shape[0]
    g = np.zeros_like(y)
    for i in range(m):
        diff = samples[i] - y
        nrm = np.linalg.norm(diff, axis=-1, keepdims=True) + 1e-8
        g += (diff / nrm) / m
        for j in range(m):
            if i == j:
                continue
            gap = samples[i] - samples[j]
            n = np.linalg.norm(gap, axis=-1, keepdims=True) + 1e-8
            g += -(gap / n) / (m * (m - 1))
    return g


def _structured_y(x: np.ndarray, feat: np.ndarray, corr: np.ndarray) -> np.ndarray:
    mu_delta = feat[:, :CES_D_MU]
    rot = feat[:, CES_D_MU:CES_D_MU + 4].reshape(-1, 2, 2)
    y = np.empty_like(x)
    y[:, :CES_D_MU] = x[:, :CES_D_MU] + mu_delta + corr[:, :CES_D_MU]
    sig = x[:, CES_D_MU:CES_D_MU + 2]
    # sig @ R, batched
    y[:, CES_D_MU:CES_D_MU + 2] = np.einsum("bi,bij->bj", sig, rot) + corr[:, CES_D_MU:CES_D_MU + 2]
    y[:, CES_D_MU + 2:] = x[:, CES_D_MU + 2:] + corr[:, CES_D_MU + 2:]
    return y


def _train(world: dict, kind: str, seed: int, *, law_id: bool) -> MLP:
    rng = np.random.default_rng(seed)
    din = D if kind == "uncond" else (CTX_IN + (len(CES_LAWS) if law_id else 0))
    mlp = MLP(din, CES_HIDDEN, D, rng)
    cabs = world["fit"]
    steps = int(np.ceil(CES_N_TRAIN / CES_BATCH))
    for _epoch in range(CES_EPOCHS):
        for _step in range(steps):
            b = CES_BATCH
            law_i = rng.integers(0, len(CES_LAWS), size=b)
            c = rng.choice(cabs, size=b)
            s = rng.integers(0, CES_N_SLOTS, size=b)
            x = np.stack([_compose(world, int(c[i]), int(s[i]), rng, CES_NOISE) for i in range(b)])
            y = np.stack([
                _compose(world, *apply_law(world, int(c[i]), int(s[i]), CES_LAWS[int(law_i[i])]), None, 0.0)
                for i in range(b)
            ])
            if kind == "uncond":
                _train_uncond_step(mlp, x, y, rng)
            else:
                feats = []
                for i in range(b):
                    dx, dy = _demos(world, int(c[i]), int(s[i]), CES_LAWS[int(law_i[i])], rng, corrupt=None)
                    lid = int(law_i[i]) if law_id else None
                    feats.append(_features(dx, dy, law_id=lid))
                feat = np.stack(feats)
                _train_ctx_step(mlp, x, feat, y, rng)
    return mlp


def _clip_grads(grads: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    total = float(np.sqrt(sum(np.sum(g * g) for g in grads.values())))
    if total > 5.0:
        scale = 5.0 / (total + 1e-12)
        return {k: v * scale for k, v in grads.items()}
    return grads


def _add_grads(a: dict[str, np.ndarray], b: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {k: a[k] + b[k] for k in a}


def _contraction_grads(y1: np.ndarray, cache1: dict, y2: np.ndarray, cache2: dict, xi_norm: float, mlp: MLP) -> dict[str, np.ndarray]:
    dy = y2 - y1
    nrm = np.linalg.norm(dy, axis=-1)
    rho = nrm / max(xi_norm, 1e-8)
    excess = np.maximum(rho - CES_RHO_TARGET, 0.0)
    unit_dy = dy / (nrm[:, None] + 1e-8)
    scale = CES_RHO_COEF * (2.0 * excess / len(y1)) / max(xi_norm, 1e-8)
    g2 = scale[:, None] * unit_dy
    g1 = -g2
    return _add_grads(mlp.backward(g1, cache1), mlp.backward(g2, cache2))


def _train_uncond_step(mlp: MLP, x: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> None:
    xi = rng.normal(size=x.shape)
    xi = xi / (np.linalg.norm(xi, axis=-1, keepdims=True) + 1e-8) * CES_TAU
    corr2, cache2 = mlp.forward(x + xi)
    y2 = (x + xi) + corr2
    corr1, cache1 = mlp.forward(x)
    y1 = x + corr1
    eps = rng.normal(size=(CES_M, *y1.shape))
    samples = y1[None] + CES_TAU * eps
    g_corr = _es_grad(samples, y)
    grads = mlp.backward(g_corr, cache1)
    grads = _add_grads(grads, _contraction_grads(y1, cache1, y2, cache2, CES_TAU, mlp))
    mlp.adam(_clip_grads(grads), CES_LR)


def _train_ctx_step(mlp: MLP, x: np.ndarray, feat: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> None:
    xi = rng.normal(size=x.shape)
    xi = xi / (np.linalg.norm(xi, axis=-1, keepdims=True) + 1e-8) * CES_TAU
    inp2 = np.concatenate([x + xi, feat], axis=1)
    inp1 = np.concatenate([x, feat], axis=1)
    corr2, cache2 = mlp.forward(inp2)
    y2 = _structured_y(x + xi, feat, corr2)
    corr1, cache1 = mlp.forward(inp1)
    y1 = _structured_y(x, feat, corr1)
    eps = rng.normal(size=(CES_M, *y1.shape))
    samples = y1[None] + CES_TAU * eps
    # Energy score is on the state, and the correction is the MLP output.
    # d(state)/d(corr) = I, so the state gradient is the correction gradient.
    g_corr = _es_grad(samples, y)
    grads = mlp.backward(g_corr, cache1)
    grads = _add_grads(grads, _contraction_grads(y1, cache1, y2, cache2, CES_TAU, mlp))
    mlp.adam(_clip_grads(grads), CES_LR)


def _roll(world, mlp: MLP | None, x0: np.ndarray, dx: np.ndarray, dy: np.ndarray, *, kind: str, law_id: int | None, zero_corr: bool) -> np.ndarray:
    feat = None if kind == "uncond" else _features(dx, dy, law_id=law_id)
    state = x0.copy()
    for _ in range(CES_T):
        state = _step(mlp, state, feat, kind=kind, zero_corr=zero_corr)
    return state


def _step(mlp: MLP | None, x: np.ndarray, feat: np.ndarray | None, *, kind: str, zero_corr: bool) -> np.ndarray:
    if kind == "uncond":
        if zero_corr or mlp is None:
            return x.copy()
        corr, _ = mlp.forward(x[None, :])
        return x + corr[0]
    assert feat is not None
    if zero_corr or mlp is None:
        corr = np.zeros((1, D))
    else:
        corr, _ = mlp.forward(np.concatenate([x, feat])[None, :])
    return _structured_y(x[None, :], feat[None, :], corr)[0]


def _eval_split(world, mlp, cabs, rng, *, kind: str, law_id: bool, zero_corr: bool, corrupt: str | None, steps: int) -> dict:
    per_law = {law: [] for law in CES_LAWS}
    for c in cabs:
        for s in range(CES_N_SLOTS):
            for law in CES_LAWS:
                x0 = _compose(world, int(c), int(s), rng, 0.0 if zero_corr else CES_NOISE)
                if kind == "uncond":
                    dx = dy = np.zeros((CES_K, D))
                else:
                    dx, dy = _demos(world, int(c), int(s), law, rng, corrupt=corrupt)
                lid = LAW_INDEX[law] if law_id else None
                if steps == 1 and zero_corr:
                    state = _step(None, x0, None if kind == "uncond" else _features(dx, dy, law_id=lid), kind=kind, zero_corr=True)
                else:
                    state = x0.copy()
                    feat = None if kind == "uncond" else _features(dx, dy, law_id=lid)
                    for _ in range(steps):
                        state = _step(mlp, state, feat, kind=kind, zero_corr=zero_corr)
                gc, gs = int(c), int(s)
                for _ in range(steps):
                    gc, gs = apply_law(world, gc, gs, law)
                pc, ps = _decode(world, state)
                per_law[law].append(int(pc == gc and ps == gs))
    flat = [b for law in CES_LAWS for b in per_law[law]]
    return {
        "bits": flat,
        "per_law": {law: float(np.mean(per_law[law])) if per_law[law] else 0.0 for law in CES_LAWS},
        "acc": float(np.mean(flat)) if flat else 0.0,
    }


def _rho(world, mlp, kind: str, rng: np.random.Generator, *, law_id: bool) -> float:
    rhos = []
    cabs = world["held"]
    for i in range(64):
        c = int(rng.choice(cabs))
        s = int(rng.integers(0, CES_N_SLOTS))
        law = CES_LAWS[int(rng.integers(0, len(CES_LAWS)))]
        x = _compose(world, c, s, rng, CES_NOISE)
        xi = rng.normal(size=x.shape)
        xi = xi / (np.linalg.norm(xi) + 1e-8) * CES_TAU
        if kind == "uncond":
            y1 = _step(mlp, x, None, kind=kind, zero_corr=False)
            y2 = _step(mlp, x + xi, None, kind=kind, zero_corr=False)
        else:
            dx, dy = _demos(world, c, s, law, rng, corrupt=None)
            feat = _features(dx, dy, law_id=LAW_INDEX[law] if law_id else None)
            y1 = _step(mlp, x, feat, kind=kind, zero_corr=False)
            y2 = _step(mlp, x + xi, feat, kind=kind, zero_corr=False)
        rhos.append(float(np.linalg.norm(y2 - y1) / CES_TAU))
    return float(np.mean(rhos))


def run_ces_seed(seed: int, *, mutation: str | None = None) -> dict:
    world = build_world(seed)
    law_id = mutation == "law_id"
    # Shape is fixed by the featurizer. A law-id mutation widens W1 and is
    # caught without waiting for a second full train when mutation is set:
    # we still train, so the channel is on the path that produces the weights.
    uncond = _train(world, "uncond", seed + 101, law_id=False)
    ctx = _train(world, "context", seed + 202, law_id=law_id)
    rng = np.random.default_rng(seed + 303)
    uncond_held = _eval_split(world, uncond, world["held"], rng, kind="uncond", law_id=False, zero_corr=False, corrupt=None, steps=CES_T)
    ctx_held = _eval_split(world, ctx, world["held"], np.random.default_rng(seed + 304), kind="context", law_id=law_id, zero_corr=False, corrupt=None, steps=CES_T)
    # Hard law+rebuild: table, then decode the rebuilt lattice point.
    hard_bits = []
    for c in world["held"]:
        for s in range(CES_N_SLOTS):
            for law in CES_LAWS:
                gc, gs = apply_n(world, int(c), int(s), law, CES_T)
                rebuilt = _compose(world, gc, gs, None, 0.0)
                pc, ps = _decode(world, rebuilt)
                hard_bits.append(int(pc == gc and ps == gs))
    sanity = _eval_split(
        world, None, world["fit"], np.random.default_rng(seed + 306),
        kind="context", law_id=False, zero_corr=True, corrupt=None, steps=1,
    )
    sanity_plus = sanity["per_law"]["plus1"]
    shuffle = _eval_split(
        world, ctx, world["held"], np.random.default_rng(seed + 307),
        kind="context", law_id=law_id, zero_corr=False, corrupt="shuffle", steps=CES_T,
    )
    wrong = _eval_split(
        world, ctx, world["held"], np.random.default_rng(seed + 308),
        kind="context", law_id=law_id, zero_corr=False, corrupt="wrong_law", steps=CES_T,
    )
    closed = _eval_split(
        world, None, world["held"], np.random.default_rng(seed + 309),
        kind="context", law_id=False, zero_corr=True, corrupt=None, steps=CES_T,
    )
    return {
        "seed": seed,
        "mutation": mutation,
        "fit": world["fit"].astype(int).tolist(),
        "val": world["val"].astype(int).tolist(),
        "held": world["held"].astype(int).tolist(),
        "uncond_w1_in": int(uncond.W1.shape[0]),
        "ctx_w1_in": int(ctx.W1.shape[0]),
        "expected_uncond_in": D,
        "expected_ctx_in": CTX_IN,
        "uncond_t4": uncond_held["acc"],
        "uncond_per_law": uncond_held["per_law"],
        "uncond_bits": uncond_held["bits"],
        "ctx_t4": ctx_held["acc"],
        "ctx_per_law": ctx_held["per_law"],
        "ctx_bits": ctx_held["bits"],
        "hard_t4": float(np.mean(hard_bits)),
        "closed_t4": closed["acc"],
        "closed_per_law": closed["per_law"],
        "sanity_plus1_t1": sanity_plus,
        "shuffle_t4": shuffle["acc"],
        "wrong_t4": wrong["acc"],
        "rho_uncond": _rho(world, uncond, "uncond", np.random.default_rng(seed + 310), law_id=False),
        "rho_ctx": _rho(world, ctx, "context", np.random.default_rng(seed + 311), law_id=law_id),
    }


def apply_n(world, c: int, s: int, law: str, steps: int) -> tuple[int, int]:
    for _ in range(steps):
        c, s = apply_law(world, c, s, law)
    return c, s


def protocol_flags(row: dict) -> dict[str, bool]:
    fit, val, held = set(row["fit"]), set(row["val"]), set(row["held"])
    disjoint = fit.isdisjoint(val) and fit.isdisjoint(held) and val.isdisjoint(held)
    nolaw = row["uncond_w1_in"] == row["expected_uncond_in"] and row["ctx_w1_in"] == row["expected_ctx_in"]
    return {
        "CE-P-HELD": disjoint,
        "CE-P-NOLAW": nolaw,
        "CE-P-HARD": row["hard_t4"] >= CES_HARD_MIN,
        "CE-P-SANITY": row["sanity_plus1_t1"] >= CES_SANITY_MIN,
    }


_FROZEN = {
    "t4_min": CES_T4_MIN,
    "gap_max": CES_GAP_MAX,
    "rho_max": CES_RHO_MAX,
    "trap_max": CES_TRAP_MAX,
}
