"""Linear softmax chooser, full-batch Adam from zeros, float64."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Linear:
    weight: np.ndarray
    bias: np.ndarray

    def logits(self, features: np.ndarray) -> np.ndarray:
        return features @ self.weight.T + self.bias

    def predict(self, features: np.ndarray) -> np.ndarray:
        return self.logits(features).argmax(axis=1).astype(np.int64)


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def fit_linear(features: np.ndarray, labels: np.ndarray, n_classes: int, opt: dict) -> Linear:
    x = np.asarray(features, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    n, width = x.shape
    onehot = np.zeros((n, n_classes), dtype=np.float64)
    onehot[np.arange(n), y] = 1.0
    params = np.zeros((n_classes, width + 1), dtype=np.float64)
    moment = np.zeros_like(params)
    second = np.zeros_like(params)
    xb = np.concatenate([x, np.ones((n, 1), dtype=np.float64)], axis=1)
    lr = float(opt["lr"])
    b1 = float(opt["beta1"])
    b2 = float(opt["beta2"])
    eps = float(opt["eps"])
    wd = float(opt["weight_decay"])
    for step in range(1, int(opt["steps"]) + 1):
        probs = softmax(xb @ params.T)
        grad = (probs - onehot).T @ xb / n + wd * params
        moment = b1 * moment + (1.0 - b1) * grad
        second = b2 * second + (1.0 - b2) * grad * grad
        moment_hat = moment / (1.0 - b1**step)
        second_hat = second / (1.0 - b2**step)
        params = params - lr * moment_hat / (np.sqrt(second_hat) + eps)
    return Linear(weight=params[:, :width].copy(), bias=params[:, width].copy())
