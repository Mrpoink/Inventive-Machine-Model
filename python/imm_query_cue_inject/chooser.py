"""Full-batch linear softmax. The only inputs are a feature matrix and integer labels."""

from __future__ import annotations

import numpy as np


def fit_linear(features: np.ndarray, labels: np.ndarray, gates: dict) -> tuple[np.ndarray, np.ndarray]:
    opt = gates["opt"]
    if opt["name"] != "adam" or opt["init"] != "zeros" or opt["batch"] != "full":
        raise RuntimeError("optimizer does not match the lock")
    if opt["weight_decay_mode"] != "coupled_in_gradient":
        raise RuntimeError("weight decay mode does not match the lock")
    if features.ndim != 2 or features.shape[1] != int(gates["d"]):
        raise RuntimeError("feature width is not the locked embedding")
    labels = np.asarray(labels, dtype=np.int64)
    n_laws = int(gates["n_laws"])
    if labels.size and (int(labels.min()) < 0 or int(labels.max()) >= n_laws):
        raise RuntimeError("label outside the law set")
    n_rows, width = features.shape
    weights = np.zeros((n_laws, width), dtype=np.float64)
    bias = np.zeros(n_laws, dtype=np.float64)
    moment_w = np.zeros_like(weights)
    moment_b = np.zeros_like(bias)
    second_w = np.zeros_like(weights)
    second_b = np.zeros_like(bias)
    lr = float(opt["lr"])
    beta1 = float(opt["beta1"])
    beta2 = float(opt["beta2"])
    eps = float(opt["eps"])
    decay = float(opt["weight_decay"])
    steps = int(opt["steps"])
    one_hot = np.zeros((n_rows, n_laws), dtype=np.float64)
    one_hot[np.arange(n_rows), labels] = 1.0
    scale = float(n_rows)
    for step in range(1, steps + 1):
        logits = features @ weights.T + bias
        logits -= logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        resid = (probs - one_hot) / scale
        grad_w = resid.T @ features + decay * weights
        grad_b = resid.sum(axis=0)
        moment_w = beta1 * moment_w + (1.0 - beta1) * grad_w
        moment_b = beta1 * moment_b + (1.0 - beta1) * grad_b
        second_w = beta2 * second_w + (1.0 - beta2) * (grad_w * grad_w)
        second_b = beta2 * second_b + (1.0 - beta2) * (grad_b * grad_b)
        correct1 = 1.0 - beta1**step
        correct2 = 1.0 - beta2**step
        weights -= lr * (moment_w / correct1) / (np.sqrt(second_w / correct2) + eps)
        bias -= lr * (moment_b / correct1) / (np.sqrt(second_b / correct2) + eps)
    return weights, bias


def score_split(
    weights: np.ndarray,
    bias: np.ndarray,
    features: np.ndarray,
    labels: np.ndarray,
) -> dict:
    labels = np.asarray(labels, dtype=np.int64)
    logits = features @ weights.T + bias
    pred = np.argmax(logits, axis=1)
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    probs = exp / exp.sum(axis=1, keepdims=True)
    rows = np.arange(len(labels))
    chosen = probs[rows, pred]
    masked = probs.copy()
    masked[rows, pred] = -np.inf
    runner = masked.max(axis=1)
    margins = chosen - runner
    correct = int(np.sum(pred == labels))
    n_rows = int(len(labels))
    return {
        "n": n_rows,
        "correct": correct,
        "accuracy": correct / n_rows,
        "margin_sum": float(np.sum(margins)),
        "mean_margin": float(np.mean(margins)),
    }
