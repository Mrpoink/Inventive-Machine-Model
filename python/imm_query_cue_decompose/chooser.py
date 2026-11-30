"""One-hidden-layer softmax chooser, trained with Adam in numpy."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from imm_query_cue_decompose.gates import GATES, N_LAWS


@dataclass
class Chooser:
    w1: np.ndarray
    b1: np.ndarray
    w2: np.ndarray
    b2: np.ndarray

    def logits(self, f: np.ndarray) -> np.ndarray:
        h = np.maximum(f @ self.w1 + self.b1, 0.0)
        return h @ self.w2 + self.b2

    def predict(self, f: np.ndarray) -> np.ndarray:
        return self.logits(f).argmax(axis=1).astype(np.int64)


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def train_chooser(f: np.ndarray, k: np.ndarray, seed: int) -> Chooser:
    rng = np.random.default_rng(seed)
    n_in = f.shape[1]
    hidden = int(GATES["hidden"])
    params = {
        "w1": rng.normal(scale=np.sqrt(2.0 / max(n_in, 1)), size=(n_in, hidden)),
        "b1": np.zeros(hidden),
        "w2": rng.normal(scale=np.sqrt(1.0 / hidden), size=(hidden, N_LAWS)),
        "b2": np.zeros(N_LAWS),
    }
    m = {name: np.zeros_like(p) for name, p in params.items()}
    v = {name: np.zeros_like(p) for name, p in params.items()}
    lr = float(GATES["lr"])
    wd = float(GATES["weight_decay"])
    b1m, b2m, eps = 0.9, 0.999, 1e-8
    batch = int(GATES["batch"])
    onehot = np.eye(N_LAWS)[k]
    step = 0
    for _ in range(int(GATES["epochs"])):
        order = rng.permutation(len(k))
        for lo in range(0, len(k), batch):
            idx = order[lo : lo + batch]
            fb, yb = f[idx], onehot[idx]
            pre = fb @ params["w1"] + params["b1"]
            h = np.maximum(pre, 0.0)
            p = _softmax(h @ params["w2"] + params["b2"])
            g_out = (p - yb) / len(idx)
            grads = {
                "w2": h.T @ g_out + wd * params["w2"],
                "b2": g_out.sum(axis=0),
            }
            g_h = (g_out @ params["w2"].T) * (pre > 0)
            grads["w1"] = fb.T @ g_h + wd * params["w1"]
            grads["b1"] = g_h.sum(axis=0)
            step += 1
            for name in params:
                m[name] = b1m * m[name] + (1 - b1m) * grads[name]
                v[name] = b2m * v[name] + (1 - b2m) * grads[name] ** 2
                mh = m[name] / (1 - b1m**step)
                vh = v[name] / (1 - b2m**step)
                params[name] = params[name] - lr * mh / (np.sqrt(vh) + eps)
    return Chooser(**params)
