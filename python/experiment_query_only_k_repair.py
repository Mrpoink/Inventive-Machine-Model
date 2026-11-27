#!/usr/bin/env python3
"""Query-only law index k: can any honest readout recover k from x alone?

Observation model (frozen before scoring):
    x = [μ_c ; σ_s] exactly, k ~ uniform and independent of (c, s).
    Emit, when a k-hat exists, is apply_law then rebuild. μ and σ stay frozen.

Eligible attempts see one vector x. Demos, unlabeled orbits, and mode bits are
controls. They are not eligible to close the hole. Debug seed 100 is excluded.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(1)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass
torch.use_deterministic_algorithms(True)
torch.backends.mkldnn.enabled = False

ROOT = Path(__file__).resolve().parents[1]

LAW_NAMES = ("plus1", "plus3", "mirror", "stay", "hypernym")
N_LAWS = len(LAW_NAMES)

GATES: dict[str, object] = {
    "open_k_min": 0.50,
    "open_t1_min": 0.50,
    "open_t4_min": 0.40,
    "wrong_law_t1_max": 0.25,
    "trap_k_max": 0.35,
    "train_ceiling_slack": 0.05,
    "mode_bits_k_min": 0.95,
    "oracle_t1_min": 0.90,
    "oracle_wrong_t1_max": 0.25,
    "one_demo_k_min": 0.80,
    "orbit_k_min": 0.90,
    "mismatch_demo_min": 0.70,
    "mismatch_gold_max": 0.25,
    "mi_gap_max": 0.10,
    "n_mi_shuffles": 20,
    "constant_prior_k_max": 0.35,
    "chance": 0.20,
    "n_laws": N_LAWS,
    "n_slots": 16,
    "d_mu": 56,
    "d_slot": 8,
    "n_train_cab": 24,
    "n_held_cab": 8,
    "train_reps": 6,
    "test_reps": 8,
    "epochs": 30,
    "hidden": 128,
    "rank": 32,
    "lr": 2e-3,
    "weight_decay": 0.01,
    "batch": 256,
    "seeds": [0, 1, 2, 3],
    "blind_seeds": [2, 3],
    "fresh_seed": 7,
    "attack_salt": 11,
    "noise_rng_salt": 1011,
    "debug_seed_excluded": 100,
    "slot_scale": 0.35,
    "noise_trap_std": 1.0,
    "emit": "law_rebuild",
    "mu_sigma": "frozen",
    "k_sampling": "uniform_independent_of_address",
    "within_iso_pass_min": 0.60,
    "within_iso_fail_max": 0.45,
    "within_iso_trap_max": 0.40,
    "wrong_label_max": 0.25,
    "class_balanced_min": 0.70,
    "class_balanced_trap_max": 0.45,
    "iso_laws": [0, 1, 2],
    "identity_law": 3,
    "cabinet_law": 4,
    "invariant_feature_dim": 27,
    "eligible": [
        "meta_selector",
        "deltanet_fw",
        "energy_consistency",
        "enumerate_snap",
        "bayes_address",
        "invariant_symmetry",
    ],
}


def _d() -> int:
    return int(GATES["d_mu"]) + int(GATES["d_slot"])


def build_arm_spec() -> dict[str, dict[str, object]]:
    d = _d()
    n_laws = int(GATES["n_laws"])
    return {
        "meta_selector": {
            "eligible": True,
            "query_only": True,
            "open_k": True,
            "observation": "x",
            "context_tokens": 1,
            "input_dim": d,
            "contains_k": False,
            "role": "attempt",
            "family": "prototype selector over the law bank, query x only",
        },
        "deltanet_fw": {
            "eligible": True,
            "query_only": True,
            "open_k": True,
            "observation": "x",
            "context_tokens": 1,
            "input_dim": d,
            "contains_k": False,
            "role": "attempt",
            "family": "one-token DeltaNet fast weight, no write sequence",
        },
        "energy_consistency": {
            "eligible": True,
            "query_only": True,
            "open_k": True,
            "observation": "x",
            "context_tokens": 1,
            "input_dim": d,
            "contains_k": False,
            "role": "attempt",
            "family": "energy over enumerated law rebuilds of x",
        },
        "enumerate_snap": {
            "eligible": True,
            "query_only": True,
            "open_k": True,
            "observation": "x",
            "context_tokens": 1,
            "input_dim": d,
            "contains_k": False,
            "role": "attempt",
            "family": "MSE x to y, snap to nearest law rebuild",
        },
        "bayes_address": {
            "eligible": True,
            "query_only": True,
            "open_k": True,
            "observation": "x",
            "context_tokens": 1,
            "input_dim": d,
            "contains_k": False,
            "role": "attempt",
            "family": "address-conditional mode, the ceiling for any f(x)",
        },
        "invariant_symmetry": {
            "eligible": True,
            "query_only": True,
            "open_k": True,
            "observation": "x",
            "context_tokens": 1,
            "input_dim": d,
            "contains_k": False,
            "role": "attempt",
            "family": "mu/sigma residuals, fixed sets, and per-law orbit signatures of x",
            "feature_dim": int(GATES["invariant_feature_dim"]),
            "iso_laws": [0, 1, 2],
        },
        "constant_prior": {
            "eligible": False,
            "query_only": True,
            "open_k": False,
            "observation": "none",
            "context_tokens": 0,
            "input_dim": 0,
            "contains_k": False,
            "role": "chance_control",
            "family": "always law 0",
        },
        "mode_bits": {
            "eligible": False,
            "query_only": False,
            "open_k": False,
            "observation": "x+mode",
            "context_tokens": 1,
            "input_dim": d + n_laws,
            "contains_k": True,
            "role": "oracle_control",
            "family": "closed-form argmax of a one-hot law channel",
        },
        "oracle_rebuild": {
            "eligible": False,
            "query_only": False,
            "open_k": False,
            "observation": "oracle_k",
            "context_tokens": 0,
            "input_dim": 0,
            "contains_k": True,
            "role": "oracle_control",
            "family": "gold k, then law+rebuild",
        },
        "one_demo": {
            "eligible": False,
            "query_only": False,
            "open_k": False,
            "observation": "one_labeled_demo",
            "context_tokens": 2,
            "input_dim": 2 * d,
            "contains_k": False,
            "role": "demo_control",
            "family": "closed-form law match on one (x, y) demo",
        },
        "meta_support": {
            "eligible": False,
            "query_only": False,
            "open_k": False,
            "observation": "one_labeled_demo",
            "context_tokens": 3,
            "input_dim": 3 * d,
            "contains_k": False,
            "role": "demo_control",
            "family": "MLP selector on one labeled demo plus query",
        },
        "orbit_delta": {
            "eligible": False,
            "query_only": False,
            "open_k": False,
            "observation": "unlabeled_orbit",
            "context_tokens": 2,
            "input_dim": 2 * d,
            "contains_k": False,
            "role": "orbit_control",
            "family": "closed-form slot/cabinet delta on one unlabeled step",
        },
        "deltanet_orbit": {
            "eligible": False,
            "query_only": False,
            "open_k": False,
            "observation": "unlabeled_orbit",
            "context_tokens": 4,
            "input_dim": d,
            "contains_k": False,
            "role": "orbit_control",
            "family": "DeltaNet fast weight on a 4-point unlabeled orbit",
        },
    }


ARM_SPEC = build_arm_spec()

BASE_COUNTS = (
    "k_correct",
    "t1_correct",
    "t4_correct",
    "wrong_t1_correct",
    "zero_correct",
    "shuffle_correct",
    "noise_correct",
    "n",
    "train_correct",
    "train_n",
)


def gate_blob() -> str:
    payload = {"gates": GATES, "arms": ARM_SPEC}
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def gate_hash() -> str:
    return hashlib.sha256(gate_blob().encode()).hexdigest()


def preregister_markdown() -> str:
    blob = gate_blob()
    digest = gate_hash()
    lines = [
        "# Query-only k repair — pre-registration",
        "",
        "Written before seeds 0, 1, 2, 3 and fresh seed 7. Debug seed 100 is excluded.",
        "",
        f"gate_hash: `{digest}`",
        "",
        "## Claim",
        "",
        "Recover law index k from one query x, with μ/σ frozen and emit = law then rebuild.",
        "No labeled demos, no unlabeled orbit, no mode bits, no oracle law id.",
        "k is drawn uniformly and independently of the address (c, s). x = [μ_c ; σ_s] exactly.",
        "",
        "A query-only arm PASSes only if pooled seeds 0–3, blind seeds 2–3, and fresh seed 7",
        "all clear k≥0.50, t1≥0.50, t4≥0.40, wrong-law t1≤0.25, wrong-label k≤0.25,",
        "zero/shuffle/noise k≤0.35, and within-isometry accuracy ≥0.60 with its shuffle and noise ≤0.40.",
        "Train-label accuracy must not beat the Bayes address ceiling by more than 0.05.",
        "plus1, plus3, and mirror are one residual class (μ fixed, σ a circle isometry).",
        "Stay is the identity. Hypernym moves μ. Separating only those classes is not an open-k win.",
        "within_iso ≤0.45 means the shared isometries failed the separation gate.",
        "within_iso ≥0.60 with traps collapsed is the only separation PASS.",
        "A class-balanced accuracy ≥0.70 is a separate claim and does not close open-k.",
        "If within_iso >0.45 and the shuffled features stay >0.45, the run is VOID.",
        "Winner is the passing eligible arm with the highest pooled k. If none pass, winner is NONE.",
        "That NONE is a FAIL. It is not a general-model result.",
        "",
        "## Eligible (observation = x)",
        "",
        ", ".join(str(name) for name in GATES["eligible"]),
        "",
        "## Not eligible",
        "",
        "constant_prior (chance), mode_bits and oracle_rebuild (oracle k),",
        "one_demo and meta_support (labeled demo), orbit_delta and deltanet_orbit (unlabeled step).",
        "",
        "## Protocol VOID if",
        "",
        "- clean decode of x is not exact, or μ/σ hashes change during training",
        "- oracle t1 < 0.90, or oracle wrong-law t1 > 0.25",
        "- mode-bit k < 0.95, mode channel shuffled > 0.35, or geometry-noise+mode < 0.95",
        "- one-demo k < 0.80, or its zero/noise/shuffle traps exceed 0.35",
        "- one-demo mismatch fails to track the demo (≥0.70 demo, ≤0.25 gold)",
        "- orbit-delta k < 0.90, or its shuffle/zero/noise traps exceed 0.35",
        "- constant-prior k > 0.35",
        "- plugin MI gap I(k; address) − I(k_shuf; address) on seeds 0–3 exceeds 0.10 bits",
        "- an eligible arm separates shared isometries (within_iso > 0.45) and the shuffled features still do",
        "",
        "## Gate blob",
        "",
        "```json",
        blob,
        "```",
        "",
    ]
    return "\n".join(lines)


def _jsonify(obj: object) -> object:
    if isinstance(obj, dict):
        return {str(k): _jsonify(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonify(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


def _sha(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def _pred_sha(k_hat: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(k_hat, dtype=np.int16).tobytes()).hexdigest()


def build_world(seed: int) -> dict[str, object]:
    rng = np.random.default_rng(seed)
    n_train = int(GATES["n_train_cab"])
    n_held = int(GATES["n_held_cab"])
    n = n_train + n_held
    d_mu = int(GATES["d_mu"])
    if n > d_mu:
        raise ValueError("cabinets must fit in an orthogonal μ bank")
    raw = rng.normal(size=(d_mu, n))
    q, r = np.linalg.qr(raw)
    q = q[:, :n] * np.sign(np.diag(r)[:n])
    mu = np.ascontiguousarray(q.T, dtype=np.float32)
    n_slots = int(GATES["n_slots"])
    d_slot = int(GATES["d_slot"])
    sigma = np.zeros((n_slots, d_slot), dtype=np.float32)
    ang = 2.0 * np.pi * np.arange(n_slots) / n_slots
    scale = float(GATES["slot_scale"])
    sigma[:, 0] = scale * np.cos(ang)
    sigma[:, 1] = scale * np.sin(ang)
    return {
        "mu": mu,
        "sigma": sigma,
        "train_c": np.arange(0, n_train, dtype=np.int64),
        "held_c": np.arange(n_train, n, dtype=np.int64),
        "n_cab": n,
        "seed": seed,
    }


def rebuild(world: dict[str, object], c: np.ndarray, s: np.ndarray) -> np.ndarray:
    mu = world["mu"]
    sigma = world["sigma"]
    assert isinstance(mu, np.ndarray) and isinstance(sigma, np.ndarray)
    return np.concatenate((mu[c], sigma[s]), axis=-1).astype(np.float32)


def nearest(block: np.ndarray, bank: np.ndarray) -> np.ndarray:
    d2 = ((block[:, None, :] - bank[None, :, :]) ** 2).sum(axis=-1)
    return d2.argmin(axis=-1).astype(np.int64)


def decode(world: dict[str, object], x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = world["mu"]
    sigma = world["sigma"]
    assert isinstance(mu, np.ndarray) and isinstance(sigma, np.ndarray)
    d_mu = mu.shape[1]
    return nearest(x[:, :d_mu], mu), nearest(x[:, d_mu:], sigma)


def apply_law(c: np.ndarray, s: np.ndarray, k: np.ndarray, n_cab: int) -> tuple[np.ndarray, np.ndarray]:
    k = np.asarray(k, dtype=np.int64)
    known = (k == 0) | (k == 1) | (k == 2) | (k == 3) | (k == 4)
    if not np.all(known):
        raise ValueError("unhandled law index")
    n_slots = int(GATES["n_slots"])
    c2 = c.astype(np.int64, copy=True)
    s2 = s.astype(np.int64, copy=True)
    plus1 = k == 0
    plus3 = k == 1
    mirror = k == 2
    hyper = k == 4
    s2[plus1] = (s2[plus1] + 1) % n_slots
    s2[plus3] = (s2[plus3] + 3) % n_slots
    s2[mirror] = (n_slots - s2[mirror]) % n_slots
    c2[hyper] = (c2[hyper] + 1) % n_cab
    return c2, s2


def rollout(c: np.ndarray, s: np.ndarray, k: np.ndarray, steps: int, n_cab: int) -> tuple[np.ndarray, np.ndarray]:
    cc = c.astype(np.int64, copy=True)
    ss = s.astype(np.int64, copy=True)
    kk = np.asarray(k, dtype=np.int64)
    for _ in range(steps):
        cc, ss = apply_law(cc, ss, kk, n_cab)
    return cc, ss


def sample_grid(
    world: dict[str, object],
    cabs: np.ndarray,
    reps: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    slots = np.arange(int(GATES["n_slots"]), dtype=np.int64)
    c = np.repeat(cabs, len(slots) * reps)
    s = np.tile(np.repeat(slots, reps), len(cabs))
    k = rng.integers(0, N_LAWS, size=c.shape[0])
    x = rebuild(world, c, s)
    return x, c.astype(np.int64), s.astype(np.int64), k.astype(np.int64)


def trajectory(world: dict[str, object], c: np.ndarray, s: np.ndarray, k: np.ndarray, steps: int) -> np.ndarray:
    n_cab = int(world["n_cab"])
    frames = [rebuild(world, c, s)]
    cc, ss = c, s
    for _ in range(steps):
        cc, ss = apply_law(cc, ss, k, n_cab)
        frames.append(rebuild(world, cc, ss))
    return np.stack(frames, axis=1)


def identify_transition(c: np.ndarray, s: np.ndarray, c2: np.ndarray, s2: np.ndarray, n_cab: int) -> np.ndarray:
    hits = []
    for law in range(N_LAWS):
        ck, sk = apply_law(c, s, np.full(len(c), law, dtype=np.int64), n_cab)
        hits.append((ck == c2) & (sk == s2))
    table = np.stack(hits, axis=1)
    weight = (N_LAWS - np.arange(N_LAWS, dtype=np.int64))[None, :]
    score = table.astype(np.int64) * weight
    k_hat = score.argmax(axis=1).astype(np.int64)
    return np.where(table.any(axis=1), k_hat, np.zeros(len(c), dtype=np.int64))


def demo_pair(
    world: dict[str, object],
    c: np.ndarray,
    s: np.ndarray,
    k: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    n_cab = int(world["n_cab"])
    n = len(c)
    cd = rng.integers(0, n_cab, size=n)
    sd = rng.integers(0, int(GATES["n_slots"]), size=n)
    same = (cd == c) & (sd == s)
    sd = sd.copy()
    sd[same] = (sd[same] + 1) % int(GATES["n_slots"])
    x_d = rebuild(world, cd, sd)
    c2, s2 = apply_law(cd, sd, k, n_cab)
    y_d = rebuild(world, c2, s2)
    return x_d, y_d


def path_hits(c: np.ndarray, s: np.ndarray, k_hat: np.ndarray, k_gold: np.ndarray, steps: int, n_cab: int) -> np.ndarray:
    hc, hs = rollout(c, s, k_hat, steps, n_cab)
    gc, gs = rollout(c, s, k_gold, steps, n_cab)
    return (hc == gc) & (hs == gs)


def confusion(k_gold: np.ndarray, k_hat: np.ndarray) -> list[list[int]]:
    table = np.zeros((N_LAWS, N_LAWS), dtype=np.int64)
    np.add.at(table, (k_gold.astype(np.int64), k_hat.astype(np.int64)), 1)
    return table.tolist()


def iso_mask(k: np.ndarray) -> np.ndarray:
    mask = np.zeros(len(k), dtype=bool)
    for law in GATES["iso_laws"]:  # type: ignore[union-attr]
        mask |= k.astype(np.int64) == int(law)
    return mask


def residual_class(k: np.ndarray) -> np.ndarray:
    """0 shared slot isometry, 1 identity, 2 cabinet move. Exhaustive and disjoint."""
    kk = k.astype(np.int64)
    iso = iso_mask(kk)
    ident = kk == int(GATES["identity_law"])
    cab = kk == int(GATES["cabinet_law"])
    if not np.all(iso | ident | cab):
        raise ValueError("law missing a residual class")
    if np.any((iso & ident) | (iso & cab) | (ident & cab)):
        raise ValueError("residual classes overlap")
    out = np.zeros(len(kk), dtype=np.int64)
    out[ident] = 1
    out[cab] = 2
    return out


def _class_hits(k_hat: np.ndarray, k: np.ndarray) -> tuple[list[int], list[int]]:
    gold = residual_class(k)
    pred = residual_class(k_hat)
    correct: list[int] = []
    totals: list[int] = []
    for cls in range(3):
        mask = gold == cls
        totals.append(int(mask.sum()))
        correct.append(int((pred[mask] == cls).sum()))
    return correct, totals


def pack_arm(
    k_hat: np.ndarray,
    k: np.ndarray,
    c: np.ndarray,
    s: np.ndarray,
    n_cab: int,
    k_zero: np.ndarray,
    k_shuffle: np.ndarray,
    k_noise: np.ndarray,
    k_train: np.ndarray,
    k_train_gold: np.ndarray,
    extra: dict[str, int] | None = None,
) -> dict[str, object]:
    k_hat = k_hat.astype(np.int64)
    k = k.astype(np.int64)
    k_zero = k_zero.astype(np.int64)
    k_shuffle = k_shuffle.astype(np.int64)
    k_noise = k_noise.astype(np.int64)
    iso = iso_mask(k)
    class_correct, class_n = _class_hits(k_hat, k)
    class_shuffle, _ = _class_hits(k_shuffle, k)
    class_noise, _ = _class_hits(k_noise, k)
    record: dict[str, object] = {
        "k_correct": int((k_hat == k).sum()),
        "t1_correct": int(path_hits(c, s, k_hat, k, 1, n_cab).sum()),
        "t4_correct": int(path_hits(c, s, k_hat, k, 4, n_cab).sum()),
        "wrong_t1_correct": int(path_hits(c, s, k_hat, (k + 1) % N_LAWS, 1, n_cab).sum()),
        "wrong_label_correct": int((k_hat == (k + 1) % N_LAWS).sum()),
        "zero_correct": int((k_zero == k).sum()),
        "shuffle_correct": int((k_shuffle == k).sum()),
        "noise_correct": int((k_noise == k).sum()),
        "n": int(len(k)),
        "train_correct": int((k_train.astype(np.int64) == k_train_gold.astype(np.int64)).sum()),
        "train_n": int(len(k_train_gold)),
        "iso_n": int(iso.sum()),
        "iso_correct": int((k_hat[iso] == k[iso]).sum()),
        "iso_shuffle_correct": int((k_shuffle[iso] == k[iso]).sum()),
        "iso_noise_correct": int((k_noise[iso] == k[iso]).sum()),
        "class0_correct": class_correct[0],
        "class1_correct": class_correct[1],
        "class2_correct": class_correct[2],
        "class0_n": class_n[0],
        "class1_n": class_n[1],
        "class2_n": class_n[2],
        "class0_shuffle_correct": class_shuffle[0],
        "class1_shuffle_correct": class_shuffle[1],
        "class2_shuffle_correct": class_shuffle[2],
        "class0_noise_correct": class_noise[0],
        "class1_noise_correct": class_noise[1],
        "class2_noise_correct": class_noise[2],
        "confusion": confusion(k, k_hat),
        "pred_sha256": _pred_sha(k_hat),
    }
    if extra:
        record.update(extra)
    return record


class MLP(nn.Module):
    def __init__(self, n_in: int, n_out: int, hidden: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_in, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_out),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class LawSelector(nn.Module):
    """Learned law prototypes. The query embedding is a function of x only."""

    def __init__(self, n_in: int, n_laws: int, hidden: int) -> None:
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(n_in, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
        )
        self.proto = nn.Parameter(torch.randn(n_laws, hidden) * 0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.normalize(self.enc(x), dim=-1)
        p = F.normalize(self.proto, dim=-1)
        return h @ p.T


class DeltaNet(nn.Module):
    """Normalized delta-rule fast weight. T=1 is a query-only map. T>1 reads an orbit."""

    def __init__(self, n_in: int, n_out: int, rank: int) -> None:
        super().__init__()
        self.q = nn.Linear(n_in, rank, bias=False)
        self.k = nn.Linear(n_in, rank, bias=False)
        self.v = nn.Linear(n_in, rank, bias=False)
        self.beta = nn.Linear(n_in, 1)
        self.w0 = nn.Parameter(torch.zeros(rank, rank))
        self.out = nn.Linear(rank, n_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            x = x.unsqueeze(1)
        q = self.q(x)
        k = self.k(x)
        k = k / (k.norm(dim=-1, keepdim=True) + 1e-6)
        v = self.v(x)
        beta = torch.sigmoid(self.beta(x))
        work = self.w0.unsqueeze(0) + torch.zeros(x.shape[0], 1, 1, device=x.device, dtype=x.dtype)
        for t in range(x.shape[1]):
            kt = k[:, t]
            vt = v[:, t]
            bt = beta[:, t]
            wk = torch.einsum("bij,bj->bi", work, kt)
            err = vt - wk
            work = work + bt[:, :, None] * err[:, :, None] * kt[:, None, :]
        read = torch.einsum("bij,bj->bi", work, q[:, -1])
        return self.out(read)


def _batches(n: int, batch: int, rng: np.random.Generator) -> list[np.ndarray]:
    order = rng.permutation(n)
    return [order[i : i + batch] for i in range(0, n, batch)]


def train_ce(model: nn.Module, x: np.ndarray, y: np.ndarray, seed: int) -> None:
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=float(GATES["lr"]),
        weight_decay=float(GATES["weight_decay"]),
    )
    rng = np.random.default_rng(seed)
    xt = torch.tensor(np.ascontiguousarray(x), dtype=torch.float32)
    yt = torch.tensor(np.ascontiguousarray(y), dtype=torch.long)
    batch = int(GATES["batch"])
    model.train()
    for _ in range(int(GATES["epochs"])):
        for idx in _batches(len(y), batch, rng):
            logits = model(xt[idx])
            loss = F.cross_entropy(logits, yt[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()


def train_bce(model: nn.Module, x: np.ndarray, y: np.ndarray, seed: int) -> None:
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=float(GATES["lr"]),
        weight_decay=float(GATES["weight_decay"]),
    )
    rng = np.random.default_rng(seed)
    xt = torch.tensor(np.ascontiguousarray(x), dtype=torch.float32)
    yt = torch.tensor(np.ascontiguousarray(y), dtype=torch.float32)
    batch = int(GATES["batch"])
    model.train()
    for _ in range(int(GATES["epochs"])):
        for idx in _batches(len(y), batch, rng):
            logit = model(xt[idx]).squeeze(-1)
            loss = F.binary_cross_entropy_with_logits(logit, yt[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()


def train_mse(model: nn.Module, x: np.ndarray, y: np.ndarray, seed: int) -> None:
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=float(GATES["lr"]),
        weight_decay=float(GATES["weight_decay"]),
    )
    rng = np.random.default_rng(seed)
    xt = torch.tensor(np.ascontiguousarray(x), dtype=torch.float32)
    yt = torch.tensor(np.ascontiguousarray(y), dtype=torch.float32)
    batch = int(GATES["batch"])
    model.train()
    for _ in range(int(GATES["epochs"])):
        for idx in _batches(len(y), batch, rng):
            pred = model(xt[idx])
            loss = ((pred - yt[idx]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()


@torch.no_grad()
def mlp_labels(model: nn.Module, x: np.ndarray) -> np.ndarray:
    model.eval()
    logits = model(torch.tensor(np.ascontiguousarray(x), dtype=torch.float32))
    return logits.argmax(-1).numpy().astype(np.int64)


def _seed_model(seed: int, salt: int) -> None:
    torch.manual_seed(int(seed) + 1000 + salt)


def energy_features(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.concatenate((x, y, y - x), axis=-1).astype(np.float32)


def make_energy_predict(model: nn.Module, world: dict[str, object]):
    n_cab = int(world["n_cab"])

    @torch.no_grad()
    def predict(x: np.ndarray) -> np.ndarray:
        model.eval()
        c, s = decode(world, x)
        scores = []
        xt = None
        for law in range(N_LAWS):
            ck, sk = apply_law(c, s, np.full(len(c), law, dtype=np.int64), n_cab)
            feat = energy_features(x, rebuild(world, ck, sk))
            logit = model(torch.tensor(feat)).squeeze(-1).numpy()
            scores.append(logit)
            xt = feat
        del xt
        return np.stack(scores, axis=1).argmax(axis=1).astype(np.int64)

    return predict


def make_snap_predict(model: nn.Module, world: dict[str, object]):
    n_cab = int(world["n_cab"])

    @torch.no_grad()
    def predict(x: np.ndarray) -> np.ndarray:
        model.eval()
        y_hat = model(torch.tensor(np.ascontiguousarray(x), dtype=torch.float32)).numpy()
        c, s = decode(world, x)
        dist = []
        for law in range(N_LAWS):
            ck, sk = apply_law(c, s, np.full(len(c), law, dtype=np.int64), n_cab)
            yk = rebuild(world, ck, sk)
            dist.append(((y_hat - yk) ** 2).sum(axis=-1))
        return np.stack(dist, axis=1).argmin(axis=1).astype(np.int64)

    return predict


def make_bayes(world: dict[str, object], c_tr: np.ndarray, s_tr: np.ndarray, k_tr: np.ndarray):
    n_cab = int(world["n_cab"])
    counts = np.zeros((n_cab, int(GATES["n_slots"]), N_LAWS), dtype=np.int64)
    np.add.at(counts, (c_tr, s_tr, k_tr), 1)
    prior = counts.sum(axis=(0, 1))

    def predict(x: np.ndarray) -> np.ndarray:
        c, s = decode(world, x)
        row = counts[c, s].copy()
        empty = row.sum(axis=1) == 0
        row[empty] = prior
        return row.argmax(axis=1).astype(np.int64)

    return predict


def orbit_periods(c: np.ndarray, s: np.ndarray, law: int, n_cab: int) -> np.ndarray:
    n_slots = int(GATES["n_slots"])
    limit = n_cab * n_slots
    cc = c.astype(np.int64, copy=True)
    ss = s.astype(np.int64, copy=True)
    period = np.zeros(len(c), dtype=np.int64)
    alive = np.ones(len(c), dtype=bool)
    kk = np.full(len(c), law, dtype=np.int64)
    for step in range(1, limit + 1):
        if not np.any(alive):
            break
        cc, ss = apply_law(cc, ss, kk, n_cab)
        back = alive & (cc == c) & (ss == s)
        period[back] = step
        alive[back] = False
    if np.any(alive):
        raise RuntimeError("law orbit did not close")
    return period


def invariant_features(world: dict[str, object], x: np.ndarray) -> np.ndarray:
    """Residuals, fixed-set bits, and orbit signatures. A function of x and the known bank only."""
    mu = world["mu"]
    sigma = world["sigma"]
    assert isinstance(mu, np.ndarray) and isinstance(sigma, np.ndarray)
    n_cab = int(world["n_cab"])
    c, s = decode(world, x)
    d_mu = mu.shape[1]
    mu_resid = np.linalg.norm(x[:, :d_mu] - mu[c], axis=1, keepdims=True)
    sig_resid = np.linalg.norm(x[:, d_mu:] - sigma[s], axis=1, keepdims=True)
    cols: list[np.ndarray] = [mu_resid.astype(np.float32), sig_resid.astype(np.float32)]
    for law in range(N_LAWS):
        kk = np.full(len(c), law, dtype=np.int64)
        ck, sk = apply_law(c, s, kk, n_cab)
        fixed = ((ck == c) & (sk == s)).astype(np.float32)[:, None]
        period = orbit_periods(c, s, law, n_cab).astype(np.float32)[:, None]
        disp = np.linalg.norm(rebuild(world, ck, sk) - x, axis=1, keepdims=True).astype(np.float32)
        mu_moved = (ck != c).astype(np.float32)[:, None]
        sig_moved = (sk != s).astype(np.float32)[:, None]
        cols.extend((fixed, period, disp, mu_moved, sig_moved))
    feats = np.concatenate(cols, axis=1)
    if feats.shape[1] != int(GATES["invariant_feature_dim"]):
        raise RuntimeError(f"invariant width {feats.shape[1]} != registered {GATES['invariant_feature_dim']}")
    return np.ascontiguousarray(feats, dtype=np.float32)


def fit_query_models(
    world: dict[str, object],
    x_tr: np.ndarray,
    c_tr: np.ndarray,
    s_tr: np.ndarray,
    k_tr: np.ndarray,
    seed: int,
) -> dict[str, object]:
    d = x_tr.shape[1]
    hidden = int(GATES["hidden"])
    n_cab = int(world["n_cab"])
    _seed_model(seed, 1)
    selector = LawSelector(d, N_LAWS, hidden)
    train_ce(selector, x_tr, k_tr, seed + 11)

    _seed_model(seed, 2)
    delta = DeltaNet(d, N_LAWS, int(GATES["rank"]))
    train_ce(delta, x_tr, k_tr, seed + 12)

    y_pos_c, y_pos_s = apply_law(c_tr, s_tr, k_tr, n_cab)
    y_pos = rebuild(world, y_pos_c, y_pos_s)
    feat_rows = [energy_features(x_tr, y_pos)]
    labels = [np.ones(len(x_tr), dtype=np.float32)]
    for shift in range(1, N_LAWS):
        y_c, y_s = apply_law(c_tr, s_tr, (k_tr + shift) % N_LAWS, n_cab)
        feat_rows.append(energy_features(x_tr, rebuild(world, y_c, y_s)))
        labels.append(np.zeros(len(x_tr), dtype=np.float32))
    _seed_model(seed, 3)
    energy = MLP(feat_rows[0].shape[1], 1, hidden)
    train_bce(energy, np.concatenate(feat_rows), np.concatenate(labels), seed + 13)

    _seed_model(seed, 4)
    snap = MLP(d, d, hidden)
    train_mse(snap, x_tr, y_pos, seed + 14)

    demo_rng = np.random.default_rng(seed + 23)
    x_d, y_d = demo_pair(world, c_tr, s_tr, k_tr, demo_rng)
    support_x = np.concatenate((x_d, y_d, x_tr), axis=-1)
    _seed_model(seed, 5)
    support = MLP(support_x.shape[1], N_LAWS, hidden)
    train_ce(support, support_x, k_tr, seed + 15)

    orbit = trajectory(world, c_tr, s_tr, k_tr, 3)
    _seed_model(seed, 6)
    delta_orbit = DeltaNet(d, N_LAWS, int(GATES["rank"]))
    train_ce(delta_orbit, orbit, k_tr, seed + 16)

    inv_tr = invariant_features(world, x_tr)
    _seed_model(seed, 7)
    invariant = MLP(inv_tr.shape[1], N_LAWS, hidden)
    train_ce(invariant, inv_tr, k_tr, seed + 17)

    return {
        "selector": selector,
        "delta": delta,
        "energy": energy,
        "snap": snap,
        "support": support,
        "delta_orbit": delta_orbit,
        "invariant": invariant,
        "bayes": make_bayes(world, c_tr, s_tr, k_tr),
        "energy_predict": make_energy_predict(energy, world),
        "snap_predict": make_snap_predict(snap, world),
    }


def _trap_views(x: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(x)
    shuffle_rng = np.random.default_rng(seed + int(GATES["attack_salt"]))
    noise_rng = np.random.default_rng(seed + int(GATES["noise_rng_salt"]))
    perm = shuffle_rng.permutation(n)
    noise = noise_rng.normal(0.0, float(GATES["noise_trap_std"]), size=x.shape).astype(np.float32)
    return x[perm], x + noise, perm


def run_seed(seed: int) -> dict[str, object]:
    started = time.perf_counter()
    world = build_world(seed)
    mu = world["mu"]
    sigma = world["sigma"]
    assert isinstance(mu, np.ndarray) and isinstance(sigma, np.ndarray)
    mu_hash = _sha(mu)
    sigma_hash = _sha(sigma)
    n_cab = int(world["n_cab"])
    data_rng = np.random.default_rng(seed)
    train_c = world["train_c"]
    held_c = world["held_c"]
    assert isinstance(train_c, np.ndarray) and isinstance(held_c, np.ndarray)
    x_tr, c_tr, s_tr, k_tr = sample_grid(world, train_c, int(GATES["train_reps"]), data_rng)
    x_te, c_te, s_te, k_te = sample_grid(world, held_c, int(GATES["test_reps"]), data_rng)
    dec_c, dec_s = decode(world, x_te)
    decode_correct = int(((dec_c == c_te) & (dec_s == s_te)).sum())
    if decode_correct != len(x_te):
        raise RuntimeError("clean decode of held x is not exact")

    models = fit_query_models(world, x_tr, c_tr, s_tr, k_tr, seed)
    x_shuf, x_noise, _perm = _trap_views(x_te, seed)
    zeros = np.zeros_like(x_te)

    selector = models["selector"]
    delta = models["delta"]
    support = models["support"]
    delta_orbit = models["delta_orbit"]
    invariant = models["invariant"]
    bayes = models["bayes"]
    energy_predict = models["energy_predict"]
    snap_predict = models["snap_predict"]
    assert isinstance(selector, nn.Module)
    assert isinstance(delta, nn.Module)
    assert isinstance(support, nn.Module)
    assert isinstance(delta_orbit, nn.Module)
    assert isinstance(invariant, nn.Module)
    assert callable(bayes) and callable(energy_predict) and callable(snap_predict)

    def arm_from_predict(predict, x_train: np.ndarray, k_train: np.ndarray) -> dict[str, object]:
        return pack_arm(
            predict(x_te),
            k_te,
            c_te,
            s_te,
            n_cab,
            predict(zeros),
            predict(x_shuf),
            predict(x_noise),
            predict(x_train),
            k_train,
        )

    arms: dict[str, dict[str, object]] = {
        "meta_selector": arm_from_predict(lambda x: mlp_labels(selector, x), x_tr, k_tr),
        "deltanet_fw": arm_from_predict(lambda x: mlp_labels(delta, x), x_tr, k_tr),
        "energy_consistency": arm_from_predict(energy_predict, x_tr, k_tr),
        "enumerate_snap": arm_from_predict(snap_predict, x_tr, k_tr),
        "bayes_address": arm_from_predict(bayes, x_tr, k_tr),
        "constant_prior": arm_from_predict(lambda x: np.zeros(len(x), dtype=np.int64), x_tr, k_tr),
    }
    inv_te = invariant_features(world, x_te)
    inv_tr = invariant_features(world, x_tr)
    inv_perm = np.random.default_rng(seed + int(GATES["attack_salt"])).permutation(len(x_te))
    arms["invariant_symmetry"] = pack_arm(
        mlp_labels(invariant, inv_te),
        k_te,
        c_te,
        s_te,
        n_cab,
        mlp_labels(invariant, invariant_features(world, zeros)),
        mlp_labels(invariant, inv_te[inv_perm]),
        mlp_labels(invariant, invariant_features(world, x_noise)),
        mlp_labels(invariant, inv_tr),
        k_tr,
    )

    k_oracle = k_te.copy()
    arms["oracle_rebuild"] = pack_arm(
        k_oracle,
        k_te,
        c_te,
        s_te,
        n_cab,
        k_oracle,
        k_oracle,
        k_oracle,
        k_tr.copy(),
        k_tr,
    )
    oracle_hits = int(arms["oracle_rebuild"]["t1_correct"])
    if oracle_hits != len(k_te):
        raise RuntimeError("oracle law+rebuild t1 is not exact")

    mode = np.eye(N_LAWS, dtype=np.float32)[k_te]
    mode_zero = np.zeros_like(mode)
    mode_perm = np.random.default_rng(seed + int(GATES["attack_salt"])).permutation(len(k_te))
    mode_shuf = mode[mode_perm]
    k_mode = mode.argmax(1).astype(np.int64)
    k_mode_zero = mode_zero.argmax(1).astype(np.int64)
    k_mode_shuf = mode_shuf.argmax(1).astype(np.int64)
    arms["mode_bits"] = pack_arm(
        k_mode,
        k_te,
        c_te,
        s_te,
        n_cab,
        k_mode_zero,
        k_mode_shuf,
        k_mode,
        np.eye(N_LAWS, dtype=np.float32)[k_tr].argmax(1).astype(np.int64),
        k_tr,
        extra={"shuffle_geom_correct": int((k_mode == k_te).sum())},
    )

    demo_rng = np.random.default_rng(seed + 23 + 1)
    x_d, y_d = demo_pair(world, c_te, s_te, k_te, demo_rng)
    c_d, s_d = decode(world, x_d)
    c_y, s_y = decode(world, y_d)
    k_demo = identify_transition(c_d, s_d, c_y, s_y, n_cab)
    z = np.zeros_like(x_d)
    k_demo_zero = identify_transition(*decode(world, z), *decode(world, z), n_cab)
    demo_perm = np.random.default_rng(seed + int(GATES["attack_salt"])).permutation(len(k_te))
    k_demo_shuf = k_demo[demo_perm]
    noise_rng = np.random.default_rng(seed + int(GATES["noise_rng_salt"]))
    noisy_d = x_d + noise_rng.normal(0.0, float(GATES["noise_trap_std"]), size=x_d.shape).astype(np.float32)
    noisy_y = y_d + noise_rng.normal(0.0, float(GATES["noise_trap_std"]), size=y_d.shape).astype(np.float32)
    k_demo_noise = identify_transition(*decode(world, noisy_d), *decode(world, noisy_y), n_cab)
    k_mis = (k_te + 1) % N_LAWS
    mis_rng = np.random.default_rng(seed + 29)
    x_m, y_m = demo_pair(world, c_te, s_te, k_mis, mis_rng)
    k_mismatch = identify_transition(*decode(world, x_m), *decode(world, y_m), n_cab)
    arms["one_demo"] = pack_arm(
        k_demo,
        k_te,
        c_te,
        s_te,
        n_cab,
        k_demo_zero,
        k_demo_shuf,
        k_demo_noise,
        k_tr,
        k_tr,
        extra={
            "mismatch_demo_correct": int((k_mismatch == k_mis).sum()),
            "mismatch_gold_correct": int((k_mismatch == k_te).sum()),
        },
    )

    x_ds, y_ds = demo_pair(world, c_te, s_te, k_te, np.random.default_rng(seed + 31))
    x_tr_d, y_tr_d = demo_pair(world, c_tr, s_tr, k_tr, np.random.default_rng(seed + 32))

    def support_on(xd: np.ndarray, yd: np.ndarray, xq: np.ndarray) -> np.ndarray:
        feat = np.concatenate((xd, yd, xq), axis=-1)
        return mlp_labels(support, feat)

    k_sup = support_on(x_ds, y_ds, x_te)
    k_sup_zero = support_on(np.zeros_like(x_ds), np.zeros_like(y_ds), x_te)
    k_sup_shuf = support_on(x_ds[demo_perm], y_ds[demo_perm], x_te)
    k_sup_noise = support_on(
        x_ds + noise_rng.normal(0.0, float(GATES["noise_trap_std"]), size=x_ds.shape).astype(np.float32),
        y_ds + noise_rng.normal(0.0, float(GATES["noise_trap_std"]), size=y_ds.shape).astype(np.float32),
        x_te,
    )
    x_ms, y_ms = demo_pair(world, c_te, s_te, k_mis, np.random.default_rng(seed + 33))
    k_sup_mis = support_on(x_ms, y_ms, x_te)
    arms["meta_support"] = pack_arm(
        k_sup,
        k_te,
        c_te,
        s_te,
        n_cab,
        k_sup_zero,
        k_sup_shuf,
        k_sup_noise,
        support_on(x_tr_d, y_tr_d, x_tr),
        k_tr,
        extra={
            "mismatch_demo_correct": int((k_sup_mis == k_mis).sum()),
            "mismatch_gold_correct": int((k_sup_mis == k_te).sum()),
        },
    )

    c1, s1 = apply_law(c_te, s_te, k_te, n_cab)
    k_orbit = identify_transition(c_te, s_te, c1, s1, n_cab)
    c_tr1, s_tr1 = apply_law(c_tr, s_tr, k_tr, n_cab)
    k_orbit_train = identify_transition(c_tr, s_tr, c_tr1, s_tr1, n_cab)
    shuf_c1, shuf_s1 = c1[demo_perm], s1[demo_perm]
    k_orbit_shuf = identify_transition(c_te, s_te, shuf_c1, shuf_s1, n_cab)
    zc, zs = decode(world, zeros)
    k_orbit_zero = identify_transition(zc, zs, zc, zs, n_cab)
    noisy_x = x_te + noise_rng.normal(0.0, float(GATES["noise_trap_std"]), size=x_te.shape).astype(np.float32)
    y1 = rebuild(world, c1, s1)
    noisy_y = y1 + noise_rng.normal(0.0, float(GATES["noise_trap_std"]), size=y1.shape).astype(np.float32)
    k_orbit_noise = identify_transition(*decode(world, noisy_x), *decode(world, noisy_y), n_cab)
    arms["orbit_delta"] = pack_arm(
        k_orbit,
        k_te,
        c_te,
        s_te,
        n_cab,
        k_orbit_zero,
        k_orbit_shuf,
        k_orbit_noise,
        k_orbit_train,
        k_tr,
    )

    def orbit_labels(frames: np.ndarray) -> np.ndarray:
        return mlp_labels(delta_orbit, frames)

    frames_te = trajectory(world, c_te, s_te, k_te, 3)
    frames_tr = trajectory(world, c_tr, s_tr, k_tr, 3)
    frames_zero = np.zeros_like(frames_te)
    frames_shuf = frames_te.copy()
    frames_shuf[:, 1:] = frames_te[demo_perm, 1:]
    frames_noise = frames_te + noise_rng.normal(0.0, float(GATES["noise_trap_std"]), size=frames_te.shape).astype(np.float32)
    arms["deltanet_orbit"] = pack_arm(
        orbit_labels(frames_te),
        k_te,
        c_te,
        s_te,
        n_cab,
        orbit_labels(frames_zero),
        orbit_labels(frames_shuf),
        orbit_labels(frames_noise),
        orbit_labels(frames_tr),
        k_tr,
    )

    mu_after = world["mu"]
    sigma_after = world["sigma"]
    assert isinstance(mu_after, np.ndarray) and isinstance(sigma_after, np.ndarray)
    if _sha(mu_after) != mu_hash or _sha(sigma_after) != sigma_hash:
        raise RuntimeError("μ/σ changed during the seed")

    held0 = int(GATES["n_train_cab"])
    local_addr = ((c_te - held0) * int(GATES["n_slots"]) + s_te).astype(np.int64)
    missing = [name for name in ARM_SPEC if name not in arms]
    if missing:
        raise KeyError("arms not scored: " + ", ".join(missing))
    return {
        "seed": seed,
        "mu_hash": mu_hash,
        "sigma_hash": sigma_hash,
        "mu_hash_after": _sha(mu_after),
        "sigma_hash_after": _sha(sigma_after),
        "decode_correct": decode_correct,
        "decode_n": int(len(x_te)),
        "n_train": int(len(x_tr)),
        "addr": local_addr.tolist(),
        "k": k_te.astype(np.int64).tolist(),
        "arms": arms,
        "elapsed_sec": round(time.perf_counter() - started, 3),
    }


def plugin_mi(addr: np.ndarray, k: np.ndarray, n_addr: int, n_k: int) -> float:
    joint = np.zeros((n_addr, n_k), dtype=np.float64)
    np.add.at(joint, (addr, k), 1.0)
    total = float(joint.sum())
    if total <= 0.0:
        return 0.0
    pa = joint.sum(axis=1) / total
    pk = joint.sum(axis=0) / total
    mi = 0.0
    for a in range(n_addr):
        for j in range(n_k):
            pij = joint[a, j] / total
            if pij <= 0.0 or pa[a] <= 0.0 or pk[j] <= 0.0:
                continue
            mi += pij * (np.log2(pij) - np.log2(pa[a]) - np.log2(pk[j]))
    return float(mi)


def mi_gap_from_seeds(records: list[dict[str, object]]) -> dict[str, float]:
    addr = np.concatenate([np.asarray(r["addr"], dtype=np.int64) for r in records])
    k = np.concatenate([np.asarray(r["k"], dtype=np.int64) for r in records])
    n_addr = int(GATES["n_held_cab"]) * int(GATES["n_slots"])
    raw = plugin_mi(addr, k, n_addr, N_LAWS)
    rng = np.random.default_rng(int(GATES["attack_salt"]))
    shuf_vals = []
    for _ in range(int(GATES["n_mi_shuffles"])):
        shuf_vals.append(plugin_mi(addr, rng.permutation(k), n_addr, N_LAWS))
    shuf_mean = float(np.mean(shuf_vals))
    return {"mi_bits": raw, "mi_shuffle_bits": shuf_mean, "mi_gap": raw - shuf_mean}


def pool_counts(records: list[dict[str, object]], arm: str) -> dict[str, object]:
    first = records[0]["arms"]
    assert isinstance(first, dict)
    keys = [key for key in first[arm] if key == "n" or key.endswith("_correct") or key.endswith("_n")]
    pooled: dict[str, object] = {}
    for key in keys:
        pooled[key] = int(sum(int(r["arms"][arm][key]) for r in records))  # type: ignore[index]
    conf = np.zeros((N_LAWS, N_LAWS), dtype=np.int64)
    for record in records:
        arms = record["arms"]
        assert isinstance(arms, dict)
        conf += np.asarray(arms[arm]["confusion"], dtype=np.int64)
    pooled["confusion"] = conf.tolist()
    return pooled


def rates_from_counts(counts: dict[str, object]) -> dict[str, float]:
    n = int(counts["n"])
    train_n = int(counts["train_n"])
    out = {
        "k": int(counts["k_correct"]) / n,
        "t1": int(counts["t1_correct"]) / n,
        "t4": int(counts["t4_correct"]) / n,
        "wrong_law_t1": int(counts["wrong_t1_correct"]) / n,
        "zero_k": int(counts["zero_correct"]) / n,
        "shuffle_k": int(counts["shuffle_correct"]) / n,
        "noise_k": int(counts["noise_correct"]) / n,
        "train_label": int(counts["train_correct"]) / train_n,
        "n": float(n),
        "train_n": float(train_n),
        "wrong_label": int(counts["wrong_label_correct"]) / n,
        "within_iso": int(counts["iso_correct"]) / int(counts["iso_n"]),
        "within_iso_shuffle": int(counts["iso_shuffle_correct"]) / int(counts["iso_n"]),
        "within_iso_noise": int(counts["iso_noise_correct"]) / int(counts["iso_n"]),
        "class_balanced": _balanced(counts, "correct"),
        "class_balanced_shuffle": _balanced(counts, "shuffle_correct"),
        "class_balanced_noise": _balanced(counts, "noise_correct"),
    }
    if "mismatch_demo_correct" in counts:
        out["mismatch_demo"] = int(counts["mismatch_demo_correct"]) / n
        out["mismatch_gold"] = int(counts["mismatch_gold_correct"]) / n
    if "shuffle_geom_correct" in counts:
        out["shuffle_geom_k"] = int(counts["shuffle_geom_correct"]) / n
    return out


def _balanced(counts: dict[str, object], suffix: str) -> float:
    recalls = []
    for cls in range(3):
        total = int(counts[f"class{cls}_n"])
        if total <= 0:
            raise RuntimeError(f"residual class {cls} has no rows")
        recalls.append(int(counts[f"class{cls}_{suffix}"]) / total)
    return float(np.mean(recalls))


def open_gates_clear(metrics: dict[str, float]) -> bool:
    return (
        metrics["k"] >= float(GATES["open_k_min"])
        and metrics["t1"] >= float(GATES["open_t1_min"])
        and metrics["t4"] >= float(GATES["open_t4_min"])
        and metrics["wrong_law_t1"] <= float(GATES["wrong_law_t1_max"])
        and metrics["wrong_label"] <= float(GATES["wrong_label_max"])
        and metrics["zero_k"] <= float(GATES["trap_k_max"])
        and metrics["shuffle_k"] <= float(GATES["trap_k_max"])
        and metrics["noise_k"] <= float(GATES["trap_k_max"])
        and metrics["within_iso"] >= float(GATES["within_iso_pass_min"])
        and metrics["within_iso_shuffle"] <= float(GATES["within_iso_trap_max"])
        and metrics["within_iso_noise"] <= float(GATES["within_iso_trap_max"])
    )


def iso_separation_clear(metrics: dict[str, float]) -> bool:
    return (
        metrics["within_iso"] >= float(GATES["within_iso_pass_min"])
        and metrics["within_iso_shuffle"] <= float(GATES["within_iso_trap_max"])
        and metrics["within_iso_noise"] <= float(GATES["within_iso_trap_max"])
    )


def class_claim_clear(metrics: dict[str, float]) -> bool:
    return (
        metrics["class_balanced"] >= float(GATES["class_balanced_min"])
        and metrics["class_balanced_shuffle"] <= float(GATES["class_balanced_trap_max"])
        and metrics["class_balanced_noise"] <= float(GATES["class_balanced_trap_max"])
    )


def train_within_ceiling(metrics: dict[str, float], bayes_train: float) -> bool:
    return metrics["train_label"] <= bayes_train + float(GATES["train_ceiling_slack"])


def eligible_pass(
    pooled: dict[str, float],
    blind: dict[str, float],
    fresh: dict[str, float],
    bayes_pooled_train: float,
    bayes_blind_train: float,
    bayes_fresh_train: float,
    spec: dict[str, object],
) -> bool:
    if not bool(spec.get("eligible")):
        return False
    return (
        open_gates_clear(pooled)
        and open_gates_clear(blind)
        and open_gates_clear(fresh)
        and train_within_ceiling(pooled, bayes_pooled_train)
        and train_within_ceiling(blind, bayes_blind_train)
        and train_within_ceiling(fresh, bayes_fresh_train)
        and bool(spec.get("query_only"))
        and bool(spec.get("open_k"))
        and spec.get("observation") == "x"
        and not bool(spec.get("contains_k"))
        and int(spec.get("context_tokens", 0)) == 1
        and int(spec.get("input_dim", 0)) == _d()
    )


def judge_campaign(records: list[dict[str, object]]) -> dict[str, object]:
    scored_ids = set(int(s) for s in GATES["seeds"])  # type: ignore[union-attr]
    blind_ids = set(int(s) for s in GATES["blind_seeds"])  # type: ignore[union-attr]
    fresh_id = int(GATES["fresh_seed"])
    by_seed = {int(r["seed"]): r for r in records}
    missing = [s for s in list(scored_ids) + [fresh_id] if s not in by_seed]
    voids: list[str] = []
    if missing:
        voids.append("missing seeds " + ",".join(str(s) for s in missing))
    scored = [by_seed[s] for s in GATES["seeds"] if s in by_seed]  # type: ignore[index]
    blind = [by_seed[s] for s in GATES["blind_seeds"] if s in by_seed]  # type: ignore[index]
    fresh = [by_seed[fresh_id]] if fresh_id in by_seed else []

    def pooled_rates(group: list[dict[str, object]], arm: str) -> dict[str, float]:
        return rates_from_counts(pool_counts(group, arm))

    arm_rows: dict[str, dict[str, object]] = {}
    if scored and blind and fresh:
        mi = mi_gap_from_seeds(scored)
        if mi["mi_gap"] > float(GATES["mi_gap_max"]):
            voids.append(f"mi_gap {mi['mi_gap']:.4f} exceeds {GATES['mi_gap_max']}")
        for record in records:
            if int(record["decode_correct"]) != int(record["decode_n"]):
                voids.append(f"decode failed on seed {record['seed']}")
            if record["mu_hash"] != record["mu_hash_after"] or record["sigma_hash"] != record["sigma_hash_after"]:
                voids.append(f"frozen bank moved on seed {record['seed']}")
        oracle = pooled_rates(scored, "oracle_rebuild")
        if oracle["t1"] < float(GATES["oracle_t1_min"]):
            voids.append("oracle t1 below gate")
        if oracle["wrong_law_t1"] > float(GATES["oracle_wrong_t1_max"]):
            voids.append("oracle wrong-law t1 above gate")
        mode = pooled_rates(scored, "mode_bits")
        fresh_mode = pooled_rates(fresh, "mode_bits")
        if mode["k"] < float(GATES["mode_bits_k_min"]) or fresh_mode["k"] < float(GATES["mode_bits_k_min"]):
            voids.append("mode bits below gate")
        if mode["shuffle_k"] > float(GATES["trap_k_max"]):
            voids.append("shuffled mode channel stayed informative")
        if mode["zero_k"] > float(GATES["trap_k_max"]):
            voids.append("zeroed mode channel stayed informative")
        if mode.get("shuffle_geom_k", 0.0) < float(GATES["mode_bits_k_min"]):
            voids.append("mode bits died when only geometry was shuffled")
        if mode["noise_k"] < float(GATES["mode_bits_k_min"]):
            voids.append("mode bits died under geometry noise")
        demo = pooled_rates(scored, "one_demo")
        if demo["k"] < float(GATES["one_demo_k_min"]):
            voids.append("one-demo control below gate")
        for trap in ("zero_k", "shuffle_k", "noise_k"):
            if demo[trap] > float(GATES["trap_k_max"]):
                voids.append(f"one-demo {trap} above trap max")
        if demo.get("mismatch_demo", 0.0) < float(GATES["mismatch_demo_min"]):
            voids.append("one-demo mismatch did not track the demo")
        if demo.get("mismatch_gold", 1.0) > float(GATES["mismatch_gold_max"]):
            voids.append("one-demo mismatch still matched gold")
        orbit = pooled_rates(scored, "orbit_delta")
        if orbit["k"] < float(GATES["orbit_k_min"]):
            voids.append("orbit delta below gate")
        for trap in ("zero_k", "shuffle_k", "noise_k"):
            if orbit[trap] > float(GATES["trap_k_max"]):
                voids.append(f"orbit {trap} above trap max")
        prior = pooled_rates(scored, "constant_prior")
        if prior["k"] > float(GATES["constant_prior_k_max"]):
            voids.append("constant prior above chance gate")
        if ARM_SPEC["mode_bits"]["query_only"] or ARM_SPEC["mode_bits"]["open_k"]:
            voids.append("mode bits marked open")
        if ARM_SPEC["one_demo"]["query_only"] or ARM_SPEC["orbit_delta"]["query_only"]:
            voids.append("demo or orbit marked query-only")
        for name in GATES["eligible"]:  # type: ignore[union-attr]
            spec = ARM_SPEC[str(name)]
            if spec["observation"] != "x" or spec["contains_k"] or int(spec["context_tokens"]) != 1:
                voids.append(f"eligible arm {name} is not query-only")
            if int(spec["input_dim"]) != _d():
                voids.append(f"eligible arm {name} input dim is not d")
            for label, group in (("pooled", scored), ("blind", blind), ("fresh", fresh)):
                block = pooled_rates(group, str(name))
                if (
                    block["within_iso"] > float(GATES["within_iso_fail_max"])
                    and block["within_iso_shuffle"] > float(GATES["within_iso_fail_max"])
                ):
                    voids.append(f"{name} {label} isometry separation survives feature shuffle")

        bayes_pool = pooled_rates(scored, "bayes_address")
        bayes_blind = pooled_rates(blind, "bayes_address")
        bayes_fresh = pooled_rates(fresh, "bayes_address")
        passes = []
        for name in ARM_SPEC:
            spec = ARM_SPEC[name]
            pooled = pooled_rates(scored, name)
            blind_m = pooled_rates(blind, name)
            fresh_m = pooled_rates(fresh, name)
            verdict = "FAIL"
            if spec["eligible"]:
                blocks = eligible_pass(
                    pooled,
                    blind_m,
                    fresh_m,
                    bayes_pool["train_label"],
                    bayes_blind["train_label"],
                    bayes_fresh["train_label"],
                    spec,
                )
                verdict = "PASS" if blocks else "FAIL"
                if blocks:
                    passes.append((name, pooled["k"]))
            elif name == "constant_prior":
                verdict = "PASS" if pooled["k"] <= float(GATES["constant_prior_k_max"]) else "FAIL"
            elif name == "mode_bits":
                verdict = "PASS" if not voids else "FAIL"
            elif name == "oracle_rebuild":
                verdict = "PASS" if oracle["t1"] >= float(GATES["oracle_t1_min"]) else "FAIL"
            elif name == "one_demo":
                verdict = "PASS" if demo["k"] >= float(GATES["one_demo_k_min"]) else "FAIL"
            elif name == "orbit_delta":
                verdict = "PASS" if orbit["k"] >= float(GATES["orbit_k_min"]) else "FAIL"
            else:
                verdict = "DIAGNOSTIC"
            splits = (pooled, blind_m, fresh_m)
            arm_rows[name] = {
                "verdict": verdict,
                "eligible": bool(spec["eligible"]),
                "query_only": bool(spec["query_only"]),
                "open_k": bool(spec["open_k"]),
                "role": spec["role"],
                "iso_separation": "PASS" if all(iso_separation_clear(part) for part in splits) else "FAIL",
                "class_claim": "PASS" if all(class_claim_clear(part) for part in splits) else "FAIL",
                "iso_indistinguishable": all(
                    part["within_iso"] <= float(GATES["within_iso_fail_max"]) for part in splits
                ),
                "pooled": pooled,
                "blind": blind_m,
                "fresh": fresh_m,
                "confusion": pool_counts(scored, name)["confusion"],
            }
        winner = "NONE"
        if not voids and passes:
            passes.sort(key=lambda item: (-item[1], item[0]))
            winner = str(passes[0][0])
        if voids:
            overall = "VOID"
            winner = "NONE"
            hole_closed = False
        elif winner == "NONE":
            overall = "FAIL"
            hole_closed = False
        else:
            overall = "PASS"
            hole_closed = True
        return {
            "overall": overall,
            "winner": winner,
            "hole_closed": hole_closed,
            "voids": voids,
            "mi": mi,
            "arms": arm_rows,
            "is_general_model": False,
        }
    return {
        "overall": "VOID",
        "winner": "NONE",
        "hole_closed": False,
        "voids": voids or ["incomplete"],
        "mi": {},
        "arms": arm_rows,
        "is_general_model": False,
    }


def _fmt(value: float) -> str:
    return f"{value:.3f}"


def _reading(judge: dict[str, object]) -> str:
    overall = str(judge["overall"])
    winner = str(judge["winner"])
    if overall == "VOID":
        return "Protocol void. The scientific call is withheld. " + ", ".join(str(v) for v in judge["voids"]) + "."
    inv = _invariant_line(judge)
    if overall == "PASS":
        return (
            f"Eligible winner {winner} cleared the pre-registered gates on pooled, blind, and fresh seeds. "
            "This is still not a general model. " + inv
        )
    return (
        "No eligible arm cleared the open gates. x is exactly the address, and k is drawn independently of that "
        "address, so every function of x is capped by the Bayes address mode. On held cabinets that mode is the "
        "training prior, which is chance. One labeled demo and one unlabeled transition both identify the law, "
        "up to the mirror/stay fixed points at slots 0 and 8. Those are different observations. Mode bits remain "
        "an oracle channel. " + inv + " The query-only hole is not repaired."
    )


def _invariant_line(judge: dict[str, object]) -> str:
    arms = judge.get("arms")
    if not isinstance(arms, dict) or "invariant_symmetry" not in arms:
        return ""
    row = arms["invariant_symmetry"]
    if not isinstance(row, dict):
        return ""
    pooled = row["pooled"]
    if not isinstance(pooled, dict):
        return ""
    return (
        f"invariant_symmetry open-k {row['verdict']}, iso_separation {row['iso_separation']}, "
        f"class_claim {row['class_claim']}, indistinguishable={str(row['iso_indistinguishable']).lower()}. "
        f"Pooled k={_fmt(float(pooled['k']))}, within_iso={_fmt(float(pooled['within_iso']))}, "
        f"class_balanced={_fmt(float(pooled['class_balanced']))}, "
        f"wrong_label={_fmt(float(pooled['wrong_label']))}."
    )


def results_markdown(payload: dict[str, object]) -> str:
    judge = payload["judgment"]
    assert isinstance(judge, dict)
    mi = judge["mi"]
    assert isinstance(mi, dict)
    lines = [
        "# Query-only k repair",
        "",
        f"**Overall: `{judge['overall']}`.** Winner: **{judge['winner']}**. Hole closed: **{str(judge['hole_closed']).lower()}**.",
        "Not a general model. μ/σ frozen. Emit is law then rebuild. Chance is 0.20 over five laws.",
        "",
        f"Gate hash `{payload['gate_hash']}`. MI gap on seeds 0–3: **{_fmt(float(mi.get('mi_gap', float('nan'))))}** bits "
        f"(raw {_fmt(float(mi.get('mi_bits', float('nan'))))}, shuffle {_fmt(float(mi.get('mi_shuffle_bits', float('nan'))))}).",
        "",
        "## Eligible attempts (pooled / blind 2–3 / fresh 7)",
        "",
        "| Arm | Verdict | k | t1 | t4 | within_iso | class_bal | wrong_label | zero | shuffle | noise |",
        "|-----|:-------:|--:|---:|---:|-----------:|----------:|------------:|-----:|--------:|------:|",
    ]
    arms = judge["arms"]
    assert isinstance(arms, dict)
    order = list(GATES["eligible"]) + [  # type: ignore[arg-type]
        "constant_prior",
        "mode_bits",
        "oracle_rebuild",
        "one_demo",
        "meta_support",
        "orbit_delta",
        "deltanet_orbit",
    ]
    for name in order:
        row = arms[name]
        assert isinstance(row, dict)
        pooled = row["pooled"]
        blind = row["blind"]
        fresh = row["fresh"]
        assert isinstance(pooled, dict) and isinstance(blind, dict) and isinstance(fresh, dict)
        lines.append(
            "| {name} | {verdict} | {k} | {t1} | {t4} | {iso} | {cls} | {wrong_label} | {zero} | {shuffle} | {noise} |".format(
                name=name,
                verdict=row["verdict"],
                k=f"{_fmt(float(pooled['k']))} / {_fmt(float(blind['k']))} / {_fmt(float(fresh['k']))}",
                t1=_fmt(float(pooled["t1"])),
                t4=_fmt(float(pooled["t4"])),
                iso=(
                    f"{_fmt(float(pooled['within_iso']))} / {_fmt(float(blind['within_iso']))} / "
                    f"{_fmt(float(fresh['within_iso']))} ({row['iso_separation']})"
                ),
                cls=f"{_fmt(float(pooled['class_balanced']))} ({row['class_claim']})",
                wrong_label=_fmt(float(pooled["wrong_label"])),
                zero=_fmt(float(pooled["zero_k"])),
                shuffle=_fmt(float(pooled["shuffle_k"])),
                noise=_fmt(float(pooled["noise_k"])),
            )
        )
    lines.extend(
        [
            "",
            "## Reading",
            "",
            _reading(judge),
            "",
            "Voids: " + (", ".join(judge["voids"]) if judge["voids"] else "none") + ".",
            "",
        ]
    )
    return "\n".join(lines)


def read_preregister_hash(path: Path) -> str:
    text = path.read_text()
    marker = "gate_hash: `"
    start = text.find(marker)
    if start < 0:
        raise RuntimeError("preregister is missing gate_hash")
    start += len(marker)
    end = text.find("`", start)
    return text[start:end]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", default="0,1,2,3,7")
    parser.add_argument("--out", default=str(ROOT / "public" / "data" / "experiment_query_only_k_repair.json"))
    parser.add_argument("--preregister", default=str(ROOT / "docs" / "query_only_k_repair_preregister.md"))
    parser.add_argument("--results", default=str(ROOT / "RESULTS_QUERY_ONLY_K_REPAIR.md"))
    parser.add_argument("--emit-preregister", action="store_true")
    parser.add_argument("--skip-preregister-check", action="store_true")
    args = parser.parse_args()
    preregister_path = Path(args.preregister)
    if args.emit_preregister:
        preregister_path.parent.mkdir(parents=True, exist_ok=True)
        preregister_path.write_text(preregister_markdown())
        print(f"wrote {preregister_path} {gate_hash()}")
        return
    seeds = [int(part) for part in args.seeds.split(",") if part]
    if args.skip_preregister_check and seeds != [int(GATES["debug_seed_excluded"])]:
        raise SystemExit("skip-preregister-check is only valid for debug seed 100")
    if not args.skip_preregister_check:
        recorded = read_preregister_hash(preregister_path)
        live = gate_hash()
        if recorded != live:
            raise SystemExit(f"preregister hash {recorded} != live {live}")
    records = []
    for seed in seeds:
        print(f"seed {seed}", flush=True)
        record = run_seed(seed)
        print(f"  done in {record['elapsed_sec']}s decode {record['decode_correct']}/{record['decode_n']}", flush=True)
        records.append(record)
    judgment = judge_campaign(records) if set(seeds) >= set(GATES["seeds"]) | {int(GATES["fresh_seed"])} else {  # type: ignore[arg-type]
        "overall": "PARTIAL_RUN",
        "winner": "NONE",
        "hole_closed": False,
        "voids": ["not a full gate run"],
        "mi": {},
        "arms": {},
        "is_general_model": False,
    }
    payload = {
        "gate_hash": gate_hash(),
        "gate_blob": gate_blob(),
        "law_names": list(LAW_NAMES),
        "claim": "Recover k from one query x with frozen mu/sigma and law+rebuild emit.",
        "is_general_model": False,
        "seeds": records,
        "judgment": judgment,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(_jsonify(payload), indent=2) + "\n")
    if judgment["overall"] in ("PASS", "FAIL", "VOID"):
        Path(args.results).write_text(results_markdown(payload))
    print(json.dumps({"overall": judgment["overall"], "winner": judgment["winner"], "voids": judgment["voids"]}, indent=2))


if __name__ == "__main__":
    main()
