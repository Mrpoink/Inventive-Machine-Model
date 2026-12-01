"""Two emissions. Basin noise and the commitment live in the trainers.

The slot arm returns x + Δσ, with Δσ in the frozen plane. The R64 arm
returns x + f(x, thought), with f a width-64 map into the ambient space.
Neither inference path reads a law index.
"""

from __future__ import annotations

import numpy as np

from imm_residual_slot_delta.lattice import Lattice, cabinet_residual, frozen_code

_GELU_C = float(np.sqrt(2.0 / np.pi))


def gelu(x: np.ndarray) -> np.ndarray:
    u = _GELU_C * (x + 0.044715 * x * x * x)
    return 0.5 * x * (1.0 + np.tanh(u))


def gelu_grad(x: np.ndarray) -> np.ndarray:
    u = _GELU_C * (x + 0.044715 * x * x * x)
    t = np.tanh(u)
    du = _GELU_C * (1.0 + 3.0 * 0.044715 * x * x)
    return 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * du


class Adam:
    def __init__(self, params: list[np.ndarray], lr: float):
        self.params = params
        self.lr = lr
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.t = 0
        self.b1 = 0.9
        self.b2 = 0.999
        self.eps = 1e-8

    def step(self, grads: list[np.ndarray]) -> None:
        self.t += 1
        for p, g, m, v in zip(self.params, grads, self.m, self.v):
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
    def __init__(self, in_dim: int, hidden: int, out_dim: int, rng: np.random.Generator, std: float):
        self.W1 = rng.normal(0.0, std, size=(in_dim, hidden))
        self.b1 = np.zeros(hidden)
        self.W2 = rng.normal(0.0, std, size=(hidden, out_dim))
        self.b2 = np.zeros(out_dim)

    def params(self) -> list[np.ndarray]:
        return [self.W1, self.b1, self.W2, self.b2]

    def forward(self, inp: np.ndarray) -> tuple[np.ndarray, tuple]:
        z1 = inp @ self.W1 + self.b1
        hidden = gelu(z1)
        out = hidden @ self.W2 + self.b2
        return out, (inp, z1, hidden)

    def backward(self, cache: tuple, d_out: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
        inp, z1, hidden = cache
        dW2 = hidden.T @ d_out
        db2 = d_out.sum(axis=0)
        dh = d_out @ self.W2.T
        dz1 = dh * gelu_grad(z1)
        dW1 = inp.T @ dz1
        db1 = dz1.sum(axis=0)
        d_inp = dz1 @ self.W1.T
        return d_inp, [dW1, db1, dW2, db2]


class SlotDelta:
    """Predict a 2-vector from the stripped slot coordinate and, optionally, the thought."""

    def __init__(self, in_dim: int, hidden: int, rng: np.random.Generator, std: float):
        self.in_dim = int(in_dim)
        self.out_dim = 2
        self.mlp = MLP(in_dim, hidden, 2, rng, std)

    def params(self) -> list[np.ndarray]:
        return self.mlp.params()

    def forward(self, residual: np.ndarray, feat: np.ndarray | None) -> tuple[np.ndarray, tuple]:
        if feat is None:
            inp = residual
        else:
            inp = np.concatenate([residual, feat], axis=1)
        if inp.shape[1] != self.in_dim:
            raise ValueError("slot arm saw an unexpected channel width")
        return self.mlp.forward(inp)

    def backward(self, cache: tuple, d_delta: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
        return self.mlp.backward(cache, d_delta)

    def finite(self) -> bool:
        return all(bool(np.isfinite(p).all()) for p in self.params())


class FullReemit:
    """Width-64 residual map. ŷ = x + f([x ; thought]). Ambient output."""

    def __init__(self, in_dim: int, hidden: int, out_dim: int, rng: np.random.Generator, std: float):
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.mlp = MLP(in_dim, hidden, out_dim, rng, std)

    def params(self) -> list[np.ndarray]:
        return self.mlp.params()

    def forward(self, x: np.ndarray, feat: np.ndarray | None) -> tuple[np.ndarray, tuple]:
        if feat is None:
            inp = x
        else:
            inp = np.concatenate([x, feat], axis=1)
        if inp.shape[1] != self.in_dim:
            raise ValueError("re-emit arm saw an unexpected channel width")
        delta, cache = self.mlp.forward(inp)
        return x + delta, cache

    def backward(self, cache: tuple, d_y: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
        d_inp, grads = self.mlp.backward(cache, d_y)
        d_x = d_y + d_inp[:, : self.out_dim]
        return d_x, grads

    def finite(self) -> bool:
        return all(bool(np.isfinite(p).all()) for p in self.params())


def _as_batch(x: np.ndarray, feat: np.ndarray | None) -> tuple[np.ndarray, np.ndarray | None, tuple[int, ...]]:
    if x.ndim == 1:
        feat_b = None if feat is None else feat[None, :]
        return x[None, :], feat_b, ()
    if x.ndim == 2:
        return x, feat, x.shape[:1]
    if x.ndim != 3:
        raise ValueError("x must be (dim), (batch, dim), or (batch, steps, dim)")
    batch, steps, dim = x.shape
    flat_x = np.reshape(x, (batch * steps, dim))
    if feat is None:
        flat_f = None
    else:
        flat_f = np.reshape(feat, (batch * steps, feat.shape[-1]))
    return flat_x, flat_f, (batch, steps)


def predict_slot(
    model: SlotDelta,
    x: np.ndarray,
    feat: np.ndarray | None,
    mu: np.ndarray,
    plane: np.ndarray,
) -> np.ndarray:
    """ŷ = x + plane @ Δ(r, thought). r is the plane coordinate of x − μ_ĉ."""
    flat_x, flat_f, leading = _as_batch(x, feat)
    residual = cabinet_residual(mu, plane, flat_x)
    delta, _cache = model.forward(residual, flat_f)
    y = flat_x + delta @ plane.T
    if leading == ():
        return y[0]
    if len(leading) == 1:
        return y
    return np.reshape(y, leading + (x.shape[-1],))


def predict_full(model: FullReemit, x: np.ndarray, feat: np.ndarray | None) -> np.ndarray:
    """ŷ = x + f(x, thought). Ambient residual map."""
    flat_x, flat_f, leading = _as_batch(x, feat)
    y, _cache = model.forward(flat_x, flat_f)
    if leading == ():
        return y[0]
    if len(leading) == 1:
        return y
    return np.reshape(y, leading + (x.shape[-1],))


def _element_grad(resid: np.ndarray, batch: int) -> np.ndarray:
    """Same factor the prior trainer used: 2/batch on an elementwise residual.

    The reported loss is the mean over elements. The update scale is the
    prior one's, so the R64 control is that procedure and not a retune.
    """
    return (2.0 / batch) * resid


def train_slot(
    model: SlotDelta,
    x: np.ndarray,
    feat: np.ndarray | None,
    target: np.ndarray,
    lattice: Lattice,
    *,
    epochs: int,
    batch: int,
    lr: float,
    clip: float,
    commit_weight: float,
    tau: float,
    rng: np.random.Generator,
) -> float:
    """Mean squared distance of x + Δσ to the clean next point, plus a stopped commitment."""
    opt = Adam(model.params(), lr=lr)
    n = x.shape[0]
    plane = lattice.plane
    mu = lattice.mu
    last = 0.0
    for _epoch in range(epochs):
        perm = rng.permutation(n)
        total = 0.0
        seen = 0
        for start in range(0, n, batch):
            idx = perm[start : start + batch]
            xb = x[idx]
            yb = target[idx]
            fb = None if feat is None else feat[idx]
            if tau > 0.0:
                xi = rng.normal(size=xb.shape)
                xi /= np.linalg.norm(xi, axis=1, keepdims=True)
                xb = xb + xi * tau
            residual = cabinet_residual(mu, plane, xb)
            delta, cache = model.forward(residual, fb)
            yhat = xb + delta @ plane.T
            b = xb.shape[0]
            resid = yhat - yb
            loss = float(np.mean(resid * resid))
            grad = _element_grad(resid, b)
            if commit_weight:
                code = frozen_code(lattice, yhat)
                gap = yhat - code
                loss += commit_weight * float(np.mean(gap * gap))
                grad = grad + commit_weight * _element_grad(gap, b)
            _d_inp, grads = model.backward(cache, grad @ plane)
            opt.step(_clip(grads, clip))
            total += loss
            seen += 1
        last = total / max(seen, 1)
    return last


def train_full(
    model: FullReemit,
    x: np.ndarray,
    feat: np.ndarray | None,
    target: np.ndarray,
    lattice: Lattice,
    *,
    epochs: int,
    batch: int,
    lr: float,
    clip: float,
    commit_weight: float,
    tau: float,
    rng: np.random.Generator,
) -> float:
    """Prior residual-map update. The commitment target is a stopped code."""
    opt = Adam(model.params(), lr=lr)
    n = x.shape[0]
    last = 0.0
    for _epoch in range(epochs):
        perm = rng.permutation(n)
        total = 0.0
        seen = 0
        for start in range(0, n, batch):
            idx = perm[start : start + batch]
            xb = x[idx]
            yb = target[idx]
            fb = None if feat is None else feat[idx]
            if tau > 0.0:
                xi = rng.normal(size=xb.shape)
                xi /= np.linalg.norm(xi, axis=1, keepdims=True)
                xb = xb + xi * tau
            yhat, cache = model.forward(xb, fb)
            b = xb.shape[0]
            resid = yhat - yb
            loss = float(np.mean(resid * resid))
            grad = _element_grad(resid, b)
            if commit_weight:
                code = frozen_code(lattice, yhat)
                gap = yhat - code
                loss += commit_weight * float(np.mean(gap * gap))
                grad = grad + commit_weight * _element_grad(gap, b)
            _dx, grads = model.backward(cache, grad)
            opt.step(_clip(grads, clip))
            total += loss
            seen += 1
        last = total / max(seen, 1)
    return last


def fit_linear_softmax(
    features: np.ndarray,
    labels: np.ndarray,
    n_class: int,
    steps: int,
    learning_rate: float,
    weight_decay: float,
    betas: tuple[float, float],
    epsilon: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Full-batch Adam from zeros. Coupled L2. float64. The query-k check."""
    count, width = features.shape
    weights = np.zeros((width, n_class), dtype=np.float64)
    bias = np.zeros(n_class, dtype=np.float64)
    mom_w = np.zeros_like(weights)
    vel_w = np.zeros_like(weights)
    mom_b = np.zeros_like(bias)
    vel_b = np.zeros_like(bias)
    beta1, beta2 = betas
    for step in range(1, steps + 1):
        logits = features @ weights + bias
        logits -= np.max(logits, axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
        one_hot = np.zeros_like(probs)
        one_hot[np.arange(count), labels] = 1.0
        grad_logits = (probs - one_hot) / count
        grad_w = features.T @ grad_logits + weight_decay * weights
        grad_b = np.sum(grad_logits, axis=0) + weight_decay * bias
        mom_w = beta1 * mom_w + (1.0 - beta1) * grad_w
        vel_w = beta2 * vel_w + (1.0 - beta2) * grad_w * grad_w
        mom_b = beta1 * mom_b + (1.0 - beta1) * grad_b
        vel_b = beta2 * vel_b + (1.0 - beta2) * grad_b * grad_b
        weights -= learning_rate * (mom_w / (1.0 - beta1**step)) / (
            np.sqrt(vel_w / (1.0 - beta2**step)) + epsilon
        )
        bias -= learning_rate * (mom_b / (1.0 - beta1**step)) / (
            np.sqrt(vel_b / (1.0 - beta2**step)) + epsilon
        )
    return weights, bias


def linear_argmax(features: np.ndarray, weights: np.ndarray, bias: np.ndarray) -> np.ndarray:
    logits = features @ weights + bias
    return np.argmax(logits, axis=1).astype(np.int64)
