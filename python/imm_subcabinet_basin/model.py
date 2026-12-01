"""Residual MLPs, causal linear chooser, and the two training losses.

Rail-free rollouts return the network output. Nothing in this file rebuilds
a lattice point between steps.
"""

from __future__ import annotations

import numpy as np

from imm_subcabinet_basin.world import D, Lattice, N_LAWS

_GELU_C = float(np.sqrt(2.0 / np.pi))


def gelu(x: np.ndarray) -> np.ndarray:
    u = _GELU_C * (x + 0.044715 * x * x * x)
    return 0.5 * x * (1.0 + np.tanh(u))


def gelu_grad(x: np.ndarray) -> np.ndarray:
    u = _GELU_C * (x + 0.044715 * x * x * x)
    t = np.tanh(u)
    du = _GELU_C * (1.0 + 3.0 * 0.044715 * x * x)
    return 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * du


def one_hot(k: np.ndarray, n: int = N_LAWS) -> np.ndarray:
    out = np.zeros((k.shape[0], n), dtype=np.float64)
    out[np.arange(k.shape[0]), k] = 1.0
    return out


class Adam:
    def __init__(self, params: list[np.ndarray], lr: float, weight_decay: float = 0.0):
        self.params = params
        self.lr = lr
        self.wd = weight_decay
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.t = 0
        self.b1 = 0.9
        self.b2 = 0.999
        self.eps = 1e-8

    def step(self, grads: list[np.ndarray]) -> None:
        self.t += 1
        for p, g, m, v in zip(self.params, grads, self.m, self.v):
            if self.wd:
                g = g + self.wd * p
            m *= self.b1
            m += (1.0 - self.b1) * g
            v *= self.b2
            v += (1.0 - self.b2) * (g * g)
            mhat = m / (1.0 - self.b1**self.t)
            vhat = v / (1.0 - self.b2**self.t)
            p -= self.lr * mhat / (np.sqrt(vhat) + self.eps)


def _clip(grads: list[np.ndarray], limit: float) -> list[np.ndarray]:
    sq = 0.0
    for g in grads:
        sq += float(np.sum(g * g))
    norm = np.sqrt(sq)
    if norm > limit:
        scale = limit / (norm + 1e-12)
        return [g * scale for g in grads]
    return grads


class MLP:
    """Two-layer residual map. The skip is over the state, not the law one-hot."""

    def __init__(self, in_dim: int, hidden: int, out_dim: int, rng: np.random.Generator, std: float):
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.W1 = rng.normal(0.0, std, size=(in_dim, hidden))
        self.b1 = np.zeros(hidden)
        self.W2 = rng.normal(0.0, std, size=(hidden, out_dim))
        self.b2 = np.zeros(out_dim)

    def params(self) -> list[np.ndarray]:
        return [self.W1, self.b1, self.W2, self.b2]

    def forward(self, inp: np.ndarray) -> tuple[np.ndarray, tuple]:
        z1 = inp @ self.W1 + self.b1
        h = gelu(z1)
        delta = h @ self.W2 + self.b2
        return delta, (inp, z1, h)

    def backward(self, cache: tuple, d_delta: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
        inp, z1, h = cache
        dW2 = h.T @ d_delta
        db2 = d_delta.sum(axis=0)
        dh = d_delta @ self.W2.T
        dz1 = dh * gelu_grad(z1)
        dW1 = inp.T @ dz1
        db1 = dz1.sum(axis=0)
        d_inp = dz1 @ self.W1.T
        return d_inp, [dW1, db1, dW2, db2]


class Transition:
    """
    kind='raw': residual MLP on [x ; one-hot].
    kind='product': project to factor coefficients, residual MLP, synthesize.
    Synthesis is linear. It is not a nearest-code snap.
    """

    def __init__(self, lat: Lattice, kind: str, hidden: int, rng: np.random.Generator, std: float):
        if kind not in ("raw", "product"):
            raise ValueError(kind)
        self.lat = lat
        self.kind = kind
        if kind == "raw":
            self.mlp = MLP(D + N_LAWS, hidden, D, rng, std)
        else:
            if lat.kind != "product":
                raise ValueError("product transition needs the product lattice")
            self.mlp = MLP(16 + 16 + 2 + N_LAWS, hidden, 16 + 16 + 2, rng, std)

    def forward(self, x: np.ndarray, k: np.ndarray) -> tuple[np.ndarray, tuple]:
        oh = one_hot(k)
        if self.kind == "raw":
            delta, cache = self.mlp.forward(np.concatenate([x, oh], axis=1))
            return x + delta, ("raw", cache)
        coeff = self.lat.project(x)
        delta, cache = self.mlp.forward(np.concatenate([coeff, oh], axis=1))
        y = self.lat.synthesize_product(coeff + delta)
        return y, ("product", cache, coeff)

    def backward(self, cache_all: tuple, d_y: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
        tag = cache_all[0]
        if tag == "raw":
            cache = cache_all[1]
            d_inp, grads = self.mlp.backward(cache, d_y)
            d_x = d_y + d_inp[:, :D]
            return d_x, grads
        if tag != "product":
            raise ValueError(tag)
        cache, coeff = cache_all[1], cache_all[2]
        # d y / d coeff_out through the frozen bases
        d_a = d_y[:, :32] @ self.lat.mu1.T
        d_b = d_y[:, 32:] @ self.lat.mu2.T
        d_sig = d_y[:, :32] @ self.lat.U.T
        d_coeff = np.concatenate([d_a, d_b, d_sig], axis=1)
        d_inp, grads = self.mlp.backward(cache, d_coeff)
        d_coeff_in = d_coeff + d_inp[:, : coeff.shape[1]]
        d_x = np.zeros_like(d_y)
        a = d_coeff_in[:, :16]
        b = d_coeff_in[:, 16:32]
        sig = d_coeff_in[:, 32:34]
        d_x[:, :32] = a @ self.lat.mu1 + sig @ self.lat.U
        d_x[:, 32:] = b @ self.lat.mu2
        return d_x, grads


def _commit_code(lat: Lattice, z: np.ndarray) -> np.ndarray:
    """Nearest frozen code. Stop-gradient: the caller treats this as a constant."""
    _, c, s = lat.decode(z)
    return lat.pack_cs(c, s)


def train_transition(
    model: Transition,
    frames: np.ndarray,
    laws: np.ndarray,
    *,
    epochs: int,
    batch: int,
    lr: float,
    clip: float,
    basin: bool,
    commit_weight: float,
    tau: float,
    rng: np.random.Generator,
) -> float:
    """
    Unrolled T=4. Loss is the mean over steps of MSE to the clean future.
    Basin noise, when on, is added to x0 only.
    Commitment, when commit_weight > 0, pulls each free state toward its
    nearest frozen code and does not replace the state.
    """
    opt = Adam(model.mlp.params(), lr=lr)
    n, t_all, _ = frames.shape
    if t_all < 7:
        raise ValueError("need frames 0..6")
    x0 = frames[:, 2]
    targets = [frames[:, 3 + t] for t in range(4)]
    last = 0.0
    for _ in range(epochs):
        perm = rng.permutation(n)
        total = 0.0
        seen = 0
        for start in range(0, n, batch):
            idx = perm[start : start + batch]
            b = idx.shape[0]
            xb = x0[idx]
            kb = laws[idx]
            if basin:
                xi = rng.normal(size=xb.shape)
                xi /= np.linalg.norm(xi, axis=1, keepdims=True)
                xb = xb + xi * tau
            caches = []
            zs = []
            z = xb
            for _t in range(4):
                z, cache = model.forward(z, kb)
                caches.append(cache)
                zs.append(z)
            # grads at each free state, mean over batch and over the 4 steps
            d_here = []
            loss_step = 0.0
            for t in range(4):
                y = targets[t][idx]
                resid = zs[t] - y
                loss_step += float(np.mean(resid * resid))
                g = (2.0 / b) * resid
                if commit_weight:
                    q = _commit_code(model.lat, zs[t])
                    cr = zs[t] - q
                    loss_step += commit_weight * float(np.mean(cr * cr))
                    g = g + commit_weight * (2.0 / b) * cr
                d_here.append(g / 4.0)
            grads = [np.zeros_like(p) for p in model.mlp.params()]
            d_future = np.zeros_like(xb)
            for t in range(3, -1, -1):
                d_z, g_t = model.backward(caches[t], d_here[t] + d_future)
                for i in range(len(grads)):
                    grads[i] += g_t[i]
                d_future = d_z
            grads = _clip(grads, clip)
            opt.step(grads)
            total += loss_step
            seen += 1
        last = total / max(seen, 1)
    return last


def rollout(model: Transition, x0: np.ndarray, k: np.ndarray, steps: int) -> list[np.ndarray]:
    """Free rollout. The list entries are the raw outputs. No rebuild."""
    z = x0
    out = []
    for _ in range(steps):
        z, _cache = model.forward(z, k)
        out.append(z)
    return out


def fit_linear_softmax(
    x: np.ndarray,
    y: np.ndarray,
    n_class: int,
    steps: int,
    lr: float,
    weight_decay: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    # seed is recorded; the fit itself starts at zero, so the rng is unused on purpose
    del rng
    w = np.zeros((x.shape[1], n_class), dtype=np.float64)
    b = np.zeros(n_class, dtype=np.float64)
    opt = Adam([w, b], lr=lr, weight_decay=weight_decay)
    n = x.shape[0]
    for _ in range(steps):
        logits = x @ w + b
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        prob = exp / exp.sum(axis=1, keepdims=True)
        oh = np.zeros_like(prob)
        oh[np.arange(n), y] = 1.0
        d_logits = (prob - oh) / n
        opt.step([x.T @ d_logits, d_logits.sum(axis=0)])
    return w, b


def linear_predict(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    logits = x @ w + b
    return logits.argmax(axis=1).astype(np.int64)
