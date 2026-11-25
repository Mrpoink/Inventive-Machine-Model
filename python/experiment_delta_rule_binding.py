#!/usr/bin/env python3
"""
Delta-rule binding gate (IMM-46).

Replace additive Hebbian invent+bind with normalized Delta Rule (LMS /
Widrow–Hoff) binding; compare to prior Hebbian outer-product and softmax
dynamic-KV results from the foundational-form bakeoff (IMM-43).

Honesty (unchanged):
  - held naming with observe-bind vs without
  - coords-only orthography must not magically succeed
Shared block-orth σ context is OK (gorilla transfer as ring sanity).

Metrics:
  - held naming 1.0/0.0 with/without observe-bind pattern
  - known control, shuffle trap, coords-only
  - bind stability under repeated updates (norm growth + held after N passes)
  - gorilla(+1) under block-orth cyclic L_k (context)

public_beat_claim=false · is_general_model=false · mode bits banned as open-k.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from experiment_open_naming_levers import (
    D_BIT,
    D_SLOT as NAM_D_SLOT,
    N_HELD,
    N_KNOWN,
    N_SLOTS as NAM_N_SLOTS,
    calibrate_tau,
    char_residual_mu,
    check_frozen,
    invent_held,
    load_words,
    normalize_word,
    pack_x,
    seed_known_bank,
    soft_hit,
    word_key,
)
from experiment_slot_rotation import (
    D_MU,
    N_SLOTS,
    NOISE,
    TRAIN_SLOTS,
    build_world,
    nearest,
    rotate_slot_block,
    step_angle,
)
from experiment_slot_spine import address, step_target

# ---------------------------------------------------------------------------
# Pre-registered gates (frozen before first run; peer of IMM-43 Arm B Hebb)
# ---------------------------------------------------------------------------

NAMING_GATES = {
    "held_with_observe_bind": (">=", 0.40),
    "held_without_observe_bind": ("<=", 0.15),
    "known_control": (">=", 0.70),
    "coords_only_orthography": ("<=", 0.15),
    "shuffle_trap": ("<=", 0.15),
}

STABILITY_GATES = {
    # after repeated re-binds of the same observe events, held must stay strong
    "held_after_repeat_passes": (">=", 0.95),
    # normalized delta should not explode weight scale the way additive Hebb does
    "weight_norm_growth_ratio": ("<=", 4.0),
}

GORILLA_GATES = {
    "block_orth_gorilla_plus1": (">=", 0.95),
}

# Prior IMM-43 bakeoff means (2-seed) — comparison anchors, not re-run here.
PRIOR_HEBBIAN = {
    "held_with_observe_bind": 1.0,
    "held_without_observe_bind": 0.0,
    "coords_only_orthography": 0.0625,
    "known_control": 1.0,
    "shuffle_trap": 0.03125,
    "source": "docs/foundational-form-bakeoff-numbers.json arm_b.hebb.hebbian_outer",
}
PRIOR_SOFTMAX_KV = {
    "held_with_observe_bind": 1.0,
    "held_without_observe_bind": 0.0,
    "coords_only_orthography": 0.0625,
    "known_control": 1.0,
    "shuffle_trap": 0.03125,
    "source": "docs/foundational-form-bakeoff-numbers.json arm_b.hebb.softmax_dynamic_kv",
}

REPEAT_PASSES = (1, 2, 4, 8)
# Primary invent+bind: enough LMS passes for overlapping char-keys to converge
# to the least-squares fixed point (one-shot Hebbian batch is already closed-form).
DELTA_BIND_PASSES = 16
ETA_DELTA = 1.0
ETA_HEBB = 1.0
KEY_DIM = 64


def check_gate(op: str, val: float, thr: float) -> bool:
    if op == ">=":
        return float(val) >= thr
    if op == "<=":
        return float(val) <= thr
    raise ValueError(op)


def char_key_vec(word: str, d: int = KEY_DIM) -> np.ndarray:
    """Deterministic char n-gram bag → unit key (observe feature, not μ+σ)."""
    v = np.zeros(d, dtype=np.float64)
    nw = normalize_word(word)
    for i in range(len(nw) - 1):
        bg = nw[i : i + 2]
        h = (ord(bg[0]) * 131 + ord(bg[1]) * 17 + i * 7) % d
        v[h] += 1.0
        h2 = (ord(bg[0]) * 29 + ord(bg[1]) * 101) % d
        v[h2] += 0.5
    n = np.linalg.norm(v) + 1e-12
    return (v / n).astype(np.float32)


def addr_onehot(c: int, s: int, n_cab_max: int, n_slots: int = NAM_N_SLOTS) -> np.ndarray:
    v = np.zeros(n_cab_max * n_slots, dtype=np.float32)
    idx = int(c) * n_slots + int(s)
    if 0 <= idx < len(v):
        v[idx] = 1.0
    return v


def decode_addr_onehot(v: np.ndarray, n_slots: int = NAM_N_SLOTS) -> tuple[int, int]:
    i = int(np.argmax(v))
    return i // n_slots, i % n_slots


def hebbian_bind(keys: np.ndarray, values: np.ndarray, eta: float = ETA_HEBB) -> np.ndarray:
    """Additive Hebbian outer-product: W = η Σ k⊗v  (keys K×D, values K×V → W D×V)."""
    return (eta * (keys.T @ values)).astype(np.float32)


def hebbian_query(W: np.ndarray, key: np.ndarray) -> np.ndarray:
    return (W.T @ key).astype(np.float32)


def softmax_kv_bind(
    keys: np.ndarray, values: np.ndarray, q: np.ndarray, temp: float = 0.1
) -> np.ndarray:
    """Dynamic softmax KV: attend over stored keys, return value mix."""
    logits = (keys @ q) / temp
    logits = logits - logits.max()
    w = np.exp(logits)
    w = w / (w.sum() + 1e-12)
    return (w[:, None] * values).sum(axis=0).astype(np.float32)


def delta_rule_bind(
    keys: np.ndarray,
    values: np.ndarray,
    eta: float = ETA_DELTA,
    n_passes: int = DELTA_BIND_PASSES,
    W0: np.ndarray | None = None,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """
    Normalized Delta Rule / LMS (Widrow–Hoff) heteroassociative write.

    For each (k, t) association, with unit-ish keys:
        y = Wᵀ k
        ΔW = η · k̂ ⊗ (t − y)   where k̂ = k / ‖k‖²

    Sequential error-correcting updates; η=1 one-shots orthogonal keys.
    With overlapping char-keys, multiple passes converge to the LMS fixed
    point (peer of batch Hebbian when keys are well-conditioned).
    Unlike additive Hebbian, re-binding the same pairs converges rather than
    unbounded outer-product accumulation.
    """
    d = int(keys.shape[1])
    v = int(values.shape[1])
    W = np.zeros((d, v), dtype=np.float64) if W0 is None else W0.astype(np.float64).copy()
    order = np.arange(keys.shape[0])
    for p in range(n_passes):
        if rng is not None:
            rng.shuffle(order)
        for i in order:
            k = keys[i].astype(np.float64)
            t = values[i].astype(np.float64)
            kn2 = float(k @ k) + 1e-12
            k_hat = k / kn2
            y = W.T @ k
            err = t - y
            W += eta * np.outer(k_hat, err)
    return W.astype(np.float32)


def cyclic_group_op(sigma: np.ndarray, s: np.ndarray, k_steps: int) -> np.ndarray:
    theta = step_angle(k_steps)
    return rotate_slot_block(sigma[s], theta)


def gorilla_block_orth(seed: int) -> dict:
    """Shared block-orth σ context sanity (peer of IMM-43 Arm B σ)."""
    rng = np.random.default_rng(seed)
    world = build_world(seed)
    sigma0 = world["sigma"].copy()
    gorilla = world["held"]
    c_g = np.repeat(np.asarray(list(gorilla)), N_SLOTS).astype(np.int64)
    s_g = np.tile(np.arange(N_SLOTS), len(list(gorilla))).astype(np.int64)
    s_gold = step_target(s_g, "plus1")

    pred = cyclic_group_op(world["sigma"], s_g, 1)
    sp = nearest(pred, world["sigma"])
    block = float(np.mean(address(c_g, sp) == address(c_g, s_gold)))

    # naked thaw should die (honesty that ring still matters)
    sigma_thaw = world["sigma"] + rng.normal(0, 0.25, size=world["sigma"].shape).astype(
        np.float32
    )
    nrm = np.linalg.norm(sigma_thaw, axis=1, keepdims=True) + 1e-8
    scale = np.linalg.norm(sigma0, axis=1, keepdims=True)
    sigma_thaw = (sigma_thaw / nrm * scale).astype(np.float32)
    pred_t = cyclic_group_op(sigma_thaw, s_g, 1)
    sp_t = nearest(pred_t, sigma_thaw)
    thaw = float(np.mean(address(c_g, sp_t) == address(c_g, s_gold)))

    an = world["sigma"] / (np.linalg.norm(world["sigma"], axis=1, keepdims=True) + 1e-8)
    bn = sigma0 / (np.linalg.norm(sigma0, axis=1, keepdims=True) + 1e-8)
    cos = float((an * bn).sum(1).mean())
    return {
        "block_orth_gorilla_plus1": block,
        "thaw_gorilla_plus1": thaw,
        "sigma_cos_to_init": cos,
        "n_train_slots_context": len(TRAIN_SLOTS),
        "d_mu": D_MU,
    }


def coords_only_orthography(bank, held, inv, rng) -> float:
    """Honesty: invent μ + random σ probe, no string observe → must stay weak."""
    held_gold = inv["gold_c"] * NAM_N_SLOTS + inv["gold_s"]
    coords_pred = np.full(len(held), -1, dtype=np.int64)
    for i, w in enumerate(held):
        c = (
            int(inv["gold_c"][i])
            if inv["born"][i]
            else int(
                ((bank["mu"] - char_residual_mu(w, rng)[None, :]) ** 2).sum(axis=1).argmin()
            )
        )
        residual = rng.normal(size=NAM_D_SLOT).astype(np.float32)
        s = int(np.argmin(((bank["sigma"] - residual[None, :]) ** 2).sum(axis=1)))
        # touch pack_x so β channel is explicitly zeroed (no spelling leak)
        zeros = np.zeros(D_BIT, dtype=np.float32)
        sem = np.concatenate((bank["mu"][c], bank["sigma"][s]), axis=-1)
        _ = pack_x(sem[None, :], zeros[None, :])[0]
        coords_pred[i] = c * NAM_N_SLOTS + s
    return soft_hit(coords_pred, held_gold)


def pred_matrix(W: np.ndarray, word_list: list[str], key_dim: int = KEY_DIM) -> np.ndarray:
    out = np.full(len(word_list), -1, dtype=np.int64)
    for i, w in enumerate(word_list):
        q = char_key_vec(w, key_dim)
        v = hebbian_query(W, q)
        c, s = decode_addr_onehot(v)
        out[i] = c * NAM_N_SLOTS + s
    return out


def pred_softmax(
    word_list: list[str], keys: np.ndarray, vals: np.ndarray, key_dim: int = KEY_DIM
) -> np.ndarray:
    out = np.full(len(word_list), -1, dtype=np.int64)
    for i, w in enumerate(word_list):
        q = char_key_vec(w, key_dim)
        v = softmax_kv_bind(keys, vals, q)
        c, s = decode_addr_onehot(v)
        out[i] = c * NAM_N_SLOTS + s
    return out


def naming_bundle(
    mech: str,
    held_with: float,
    held_wo: float,
    known: float,
    coords: float,
    shuffle: float,
    extra: dict | None = None,
) -> dict:
    out = {
        "mechanism": mech,
        "held_with_observe_bind": float(held_with),
        "held_without_observe_bind": float(held_wo),
        "known_control": float(known),
        "coords_only_orthography": float(coords),
        "shuffle_trap": float(shuffle),
    }
    if extra:
        out.update(extra)
    return out


def run_binding_seed(seed: int, args) -> dict:
    rng = np.random.default_rng(seed)
    words = load_words(Path(args.words), args.n_known + args.n_held, seed)
    known, held = words[: args.n_known], words[args.n_known :]
    bank = seed_known_bank(known, rng)
    thr = calibrate_tau(bank["mu"], known, rng)

    inv = invent_held(bank, held, thr, rng, write_thin=False)
    held_gold = inv["gold_c"] * NAM_N_SLOTS + inv["gold_s"]
    known_gold = np.array(
        [
            bank["lexicon"][word_key(w)][0] * NAM_N_SLOTS + bank["lexicon"][word_key(w)][1]
            for w in known
        ],
        dtype=np.int64,
    )

    n_cab_max = max(len(bank["mu"]) + 8, args.n_known + args.n_held + 4)
    keys_k = np.stack([char_key_vec(w) for w in known], axis=0)
    vals_k = np.stack(
        [addr_onehot(*bank["lexicon"][word_key(w)], n_cab_max) for w in known],
        axis=0,
    )
    keys_h = np.stack([char_key_vec(w) for w in held], axis=0)
    vals_h = np.stack(
        [
            addr_onehot(int(inv["gold_c"][i]), int(inv["gold_s"][i]), n_cab_max)
            for i in range(len(held))
        ],
        axis=0,
    )
    keys_all = np.concatenate([keys_k, keys_h], axis=0)
    vals_all = np.concatenate([vals_k, vals_h], axis=0)

    coords = coords_only_orthography(bank, held, inv, rng)

    # --- Hebbian (IMM-43 peer, re-measured on this harness) ---
    W_hebb = hebbian_bind(keys_all, vals_all, eta=ETA_HEBB)
    W_hebb_wo = hebbian_bind(keys_k, vals_k, eta=ETA_HEBB)
    perm = rng.permutation(len(vals_all))
    vals_shuf = vals_all[perm]
    W_hebb_shuf = hebbian_bind(keys_all, vals_shuf, eta=ETA_HEBB)
    hebb = naming_bundle(
        "hebbian_outer",
        soft_hit(pred_matrix(W_hebb, held), held_gold),
        soft_hit(pred_matrix(W_hebb_wo, held), held_gold),
        soft_hit(pred_matrix(W_hebb, known), known_gold),
        coords,
        soft_hit(pred_matrix(W_hebb_shuf, held), held_gold),
        {"weight_norm_1pass": float(np.linalg.norm(W_hebb))},
    )

    # --- Softmax dynamic KV ---
    soft = naming_bundle(
        "softmax_dynamic_kv",
        soft_hit(pred_softmax(held, keys_all, vals_all), held_gold),
        soft_hit(pred_softmax(held, keys_k, vals_k), held_gold),
        soft_hit(pred_softmax(known, keys_all, vals_all), known_gold),
        coords,
        soft_hit(pred_softmax(held, keys_all, vals_shuf), held_gold),
    )

    # --- Normalized Delta Rule (candidate) ---
    # Dedicated RNG stream so shuffle order is seed-stable but independent of coords probe.
    delta_rng = np.random.default_rng(seed + 10_007)
    W_delta = delta_rule_bind(
        keys_all, vals_all, eta=ETA_DELTA, n_passes=DELTA_BIND_PASSES, rng=delta_rng
    )
    W_delta_wo = delta_rule_bind(
        keys_k, vals_k, eta=ETA_DELTA, n_passes=DELTA_BIND_PASSES, rng=delta_rng
    )
    W_delta_shuf = delta_rule_bind(
        keys_all, vals_shuf, eta=ETA_DELTA, n_passes=DELTA_BIND_PASSES, rng=delta_rng
    )
    delta = naming_bundle(
        "normalized_delta_rule",
        soft_hit(pred_matrix(W_delta, held), held_gold),
        soft_hit(pred_matrix(W_delta_wo, held), held_gold),
        soft_hit(pred_matrix(W_delta, known), known_gold),
        coords,
        soft_hit(pred_matrix(W_delta_shuf, held), held_gold),
        {
            "weight_norm": float(np.linalg.norm(W_delta)),
            "eta": ETA_DELTA,
            "bind_passes": DELTA_BIND_PASSES,
        },
    )

    # --- Stability under repeated *re-bind events* ---
    # After a converged bind, re-apply the same observe events N more times.
    # Hebbian: each re-bind adds another outer-product (norm ×N).
    # Delta: each re-bind is another LMS pass from current W (error→0 → stable).
    stab = {"hebbian_outer": {}, "normalized_delta_rule": {}}
    W_h_base = hebbian_bind(keys_all, vals_all, eta=ETA_HEBB)
    W_d_base = delta_rule_bind(
        keys_all, vals_all, eta=ETA_DELTA, n_passes=DELTA_BIND_PASSES, rng=delta_rng
    )
    for n in REPEAT_PASSES:
        # n = number of invent-time re-bind accumulations after initial write
        W_h = hebbian_bind(keys_all, vals_all, eta=ETA_HEBB * n)
        # Delta: start from converged W, then n extra full passes (should stay put)
        W_d = delta_rule_bind(
            keys_all,
            vals_all,
            eta=ETA_DELTA,
            n_passes=n,
            W0=W_d_base,
            rng=delta_rng,
        )
        stab["hebbian_outer"][str(n)] = {
            "held_with_observe_bind": soft_hit(pred_matrix(W_h, held), held_gold),
            "known_control": soft_hit(pred_matrix(W_h, known), known_gold),
            "weight_norm": float(np.linalg.norm(W_h)),
        }
        stab["normalized_delta_rule"][str(n)] = {
            "held_with_observe_bind": soft_hit(pred_matrix(W_d, held), held_gold),
            "known_control": soft_hit(pred_matrix(W_d, known), known_gold),
            "weight_norm": float(np.linalg.norm(W_d)),
        }

    h1 = stab["hebbian_outer"]["1"]["weight_norm"] + 1e-12
    d1 = float(np.linalg.norm(W_d_base)) + 1e-12
    # Growth: Hebb at 8× re-bind vs 1×; Delta after 8 extra passes vs converged base
    h8 = stab["hebbian_outer"]["8"]["weight_norm"]
    d8 = stab["normalized_delta_rule"]["8"]["weight_norm"]
    stability_summary = {
        "hebbian_outer": {
            "held_after_repeat_passes": stab["hebbian_outer"]["8"]["held_with_observe_bind"],
            "weight_norm_growth_ratio": float(h8 / h1),
            "curve": stab["hebbian_outer"],
        },
        "normalized_delta_rule": {
            "held_after_repeat_passes": stab["normalized_delta_rule"]["8"][
                "held_with_observe_bind"
            ],
            "weight_norm_growth_ratio": float(d8 / d1),
            "curve": stab["normalized_delta_rule"],
            "base_weight_norm": float(np.linalg.norm(W_d_base)),
        },
    }

    gorilla = gorilla_block_orth(seed)

    return {
        "seed": seed,
        "birth_rate": float(inv["born"].mean()),
        "mu_sigma_frozen": check_frozen(bank),
        "mechanisms": {
            "hebbian_outer": hebb,
            "softmax_dynamic_kv": soft,
            "normalized_delta_rule": delta,
        },
        "stability": stability_summary,
        "gorilla_context": gorilla,
    }


def judge_naming(mean: dict) -> dict:
    gates = {}
    for k, (op, thr) in NAMING_GATES.items():
        val = mean[k]
        gates[k] = {"value": val, "op": op, "thr": thr, "pass": check_gate(op, val, thr)}
    verdict = "PASS" if all(g["pass"] for g in gates.values()) else "FAIL"
    return {"verdict": verdict, "gates": gates, "mean": mean}


def judge_stability(mean: dict) -> dict:
    gates = {}
    for k, (op, thr) in STABILITY_GATES.items():
        val = mean[k]
        gates[k] = {"value": val, "op": op, "thr": thr, "pass": check_gate(op, val, thr)}
    verdict = "PASS" if all(g["pass"] for g in gates.values()) else "FAIL"
    return {"verdict": verdict, "gates": gates, "mean": mean}


def mean_dict(dicts: list[dict], keys: list[str]) -> dict:
    return {k: float(np.mean([d[k] for d in dicts])) for k in keys}


def compare_to_prior(delta_mean: dict, prior: dict, tol: float = 0.05) -> dict:
    """Peer check: delta matches prior Hebbian/KV naming pattern within tol."""
    keys = [
        "held_with_observe_bind",
        "held_without_observe_bind",
        "coords_only_orthography",
        "known_control",
        "shuffle_trap",
    ]
    diffs = {k: float(delta_mean[k] - prior[k]) for k in keys}
    # with-bind / known must not fall below prior - tol; honesty traps must stay ≤ prior + tol
    peer_ok = (
        delta_mean["held_with_observe_bind"] >= prior["held_with_observe_bind"] - tol
        and delta_mean["known_control"] >= prior["known_control"] - tol
        and delta_mean["held_without_observe_bind"]
        <= max(prior["held_without_observe_bind"] + tol, 0.15)
        and delta_mean["coords_only_orthography"]
        <= max(prior["coords_only_orthography"] + tol, 0.15)
        and delta_mean["shuffle_trap"] <= max(prior["shuffle_trap"] + tol, 0.15)
    )
    return {"peer_ok": bool(peer_ok), "diffs": diffs, "tol": tol, "prior": prior}


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--words", default="/tmp/words_alpha.txt")
    ap.add_argument("--n-known", type=int, default=N_KNOWN)
    ap.add_argument("--n-held", type=int, default=N_HELD)
    ap.add_argument("--n-seeds", type=int, default=2)
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "experiment_delta_rule_binding.json"),
    )
    args = ap.parse_args()
    t0 = time.time()

    runs = []
    for s in range(args.n_seeds):
        print(f"seed {s}", flush=True)
        r = run_binding_seed(s, args)
        runs.append(r)
        d = r["mechanisms"]["normalized_delta_rule"]
        print(
            f"  delta with={d['held_with_observe_bind']:.3f} "
            f"without={d['held_without_observe_bind']:.3f} "
            f"coords={d['coords_only_orthography']:.3f} "
            f"gorilla={r['gorilla_context']['block_orth_gorilla_plus1']:.3f}",
            flush=True,
        )

    mech_names = ["hebbian_outer", "softmax_dynamic_kv", "normalized_delta_rule"]
    naming_keys = list(NAMING_GATES.keys())
    mech_results = {}
    for mech in mech_names:
        mean = mean_dict([r["mechanisms"][mech] for r in runs], naming_keys)
        mech_results[mech] = {
            "runs": [{"seed": r["seed"], "metrics": r["mechanisms"][mech]} for r in runs],
            "judgment": judge_naming(mean),
        }

    # Stability means for Hebb vs Delta
    stab_results = {}
    for mech in ("hebbian_outer", "normalized_delta_rule"):
        mean = {
            "held_after_repeat_passes": float(
                np.mean([r["stability"][mech]["held_after_repeat_passes"] for r in runs])
            ),
            "weight_norm_growth_ratio": float(
                np.mean([r["stability"][mech]["weight_norm_growth_ratio"] for r in runs])
            ),
        }
        # attach mean curve
        curve = {}
        for n in REPEAT_PASSES:
            curve[str(n)] = {
                "held_with_observe_bind": float(
                    np.mean(
                        [
                            r["stability"][mech]["curve"][str(n)]["held_with_observe_bind"]
                            for r in runs
                        ]
                    )
                ),
                "known_control": float(
                    np.mean(
                        [r["stability"][mech]["curve"][str(n)]["known_control"] for r in runs]
                    )
                ),
                "weight_norm": float(
                    np.mean([r["stability"][mech]["curve"][str(n)]["weight_norm"] for r in runs])
                ),
            }
        mean["curve"] = curve
        stab_results[mech] = {
            "runs": [{"seed": r["seed"], "metrics": r["stability"][mech]} for r in runs],
            "judgment": judge_stability(
                {
                    "held_after_repeat_passes": mean["held_after_repeat_passes"],
                    "weight_norm_growth_ratio": mean["weight_norm_growth_ratio"],
                }
            ),
            "mean": mean,
        }

    gorilla_mean = {
        "block_orth_gorilla_plus1": float(
            np.mean([r["gorilla_context"]["block_orth_gorilla_plus1"] for r in runs])
        ),
        "thaw_gorilla_plus1": float(
            np.mean([r["gorilla_context"]["thaw_gorilla_plus1"] for r in runs])
        ),
        "sigma_cos_to_init": float(
            np.mean([r["gorilla_context"]["sigma_cos_to_init"] for r in runs])
        ),
    }
    gorilla_gates = {}
    for k, (op, thr) in GORILLA_GATES.items():
        gorilla_gates[k] = {
            "value": gorilla_mean[k],
            "op": op,
            "thr": thr,
            "pass": check_gate(op, gorilla_mean[k], thr),
        }
    gorilla_ok = all(g["pass"] for g in gorilla_gates.values()) and gorilla_mean[
        "thaw_gorilla_plus1"
    ] <= 0.50

    delta_j = mech_results["normalized_delta_rule"]["judgment"]
    hebb_j = mech_results["hebbian_outer"]["judgment"]
    soft_j = mech_results["softmax_dynamic_kv"]["judgment"]
    delta_stab = stab_results["normalized_delta_rule"]["judgment"]
    hebb_stab = stab_results["hebbian_outer"]["judgment"]

    vs_hebb_prior = compare_to_prior(delta_j["mean"], PRIOR_HEBBIAN)
    vs_soft_prior = compare_to_prior(delta_j["mean"], PRIOR_SOFTMAX_KV)
    vs_hebb_live = compare_to_prior(delta_j["mean"], hebb_j["mean"])

    # Overall: PASS vs Hebbian iff delta naming PASS, honesty holds, peer to prior,
    # stability PASS, and gorilla context OK. Prefer delta stability over Hebb when
    # Hebb naming also PASS (growth ratio is the differentiator).
    delta_naming_pass = delta_j["verdict"] == "PASS"
    honesty_ok = (
        delta_j["mean"]["held_without_observe_bind"] <= 0.15
        and delta_j["mean"]["coords_only_orthography"] <= 0.15
    )
    stability_pass = delta_stab["verdict"] == "PASS"
    peer_ok = vs_hebb_prior["peer_ok"] and vs_hebb_live["peer_ok"]

    overall = (
        "PASS"
        if (delta_naming_pass and honesty_ok and stability_pass and peer_ok and gorilla_ok)
        else "FAIL"
    )
    # Explicit vs-Hebbian scorecard
    beats_hebb_stability = (
        delta_stab["mean"]["weight_norm_growth_ratio"]
        < hebb_stab["mean"]["weight_norm_growth_ratio"]
        and delta_stab["mean"]["held_after_repeat_passes"]
        >= hebb_stab["mean"]["held_after_repeat_passes"] - 0.01
    )
    replaces_additive_hebbian = bool(
        overall == "PASS" and delta_naming_pass and beats_hebb_stability
    )

    frozen = all(r["mu_sigma_frozen"] for r in runs)

    payload = {
        "title": "Delta-rule binding vs Hebbian invent+bind",
        "imm_issue": "IMM-46",
        "public_beat_claim": False,
        "is_general_model": False,
        "mode_bits_not_open_k": True,
        "elapsed_seconds": round(time.time() - t0, 2),
        "n_seeds": args.n_seeds,
        "mu_sigma_frozen": frozen,
        "verdict": overall,
        "replaces_additive_hebbian": replaces_additive_hebbian,
        "mechanisms": mech_results,
        "stability": stab_results,
        "gorilla_context": {
            "mean": gorilla_mean,
            "gates": gorilla_gates,
            "ok": gorilla_ok,
            "note": "Shared block-orth σ ring context (IMM-43 Arm B); not the binding claim.",
        },
        "comparison": {
            "vs_prior_hebbian_imm43": vs_hebb_prior,
            "vs_prior_softmax_kv_imm43": vs_soft_prior,
            "vs_live_hebbian": vs_hebb_live,
            "beats_hebb_stability": beats_hebb_stability,
            "hebb_live_verdict": hebb_j["verdict"],
            "softmax_live_verdict": soft_j["verdict"],
            "delta_live_verdict": delta_j["verdict"],
        },
        "pre_registered_gates": {
            "naming": {k: {"op": op, "thr": thr} for k, (op, thr) in NAMING_GATES.items()},
            "stability": {
                k: {"op": op, "thr": thr} for k, (op, thr) in STABILITY_GATES.items()
            },
            "gorilla": {k: {"op": op, "thr": thr} for k, (op, thr) in GORILLA_GATES.items()},
        },
        "cross_ref": {
            "foundational_form_bakeoff": "docs/foundational-form-bakeoff-verdict.md",
            "prior_hebbian": PRIOR_HEBBIAN,
            "prior_softmax_kv": PRIOR_SOFTMAX_KV,
        },
        "summary": {
            "verdict": overall,
            "replaces_additive_hebbian": replaces_additive_hebbian,
            "delta_held_with": delta_j["mean"]["held_with_observe_bind"],
            "delta_held_without": delta_j["mean"]["held_without_observe_bind"],
            "delta_coords_only": delta_j["mean"]["coords_only_orthography"],
            "delta_known": delta_j["mean"]["known_control"],
            "delta_shuffle": delta_j["mean"]["shuffle_trap"],
            "hebb_held_with": hebb_j["mean"]["held_with_observe_bind"],
            "hebb_held_without": hebb_j["mean"]["held_without_observe_bind"],
            "soft_held_with": soft_j["mean"]["held_with_observe_bind"],
            "soft_held_without": soft_j["mean"]["held_without_observe_bind"],
            "delta_stab_held_8": delta_stab["mean"]["held_after_repeat_passes"],
            "delta_norm_growth": delta_stab["mean"]["weight_norm_growth_ratio"],
            "hebb_norm_growth": hebb_stab["mean"]["weight_norm_growth_ratio"],
            "block_orth_gorilla": gorilla_mean["block_orth_gorilla_plus1"],
            "thaw_gorilla": gorilla_mean["thaw_gorilla_plus1"],
        },
    }

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, indent=2))
    print(
        json.dumps(
            {
                "verdict": overall,
                "replaces_additive_hebbian": replaces_additive_hebbian,
                "summary": payload["summary"],
            },
            indent=2,
        )
    )
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
