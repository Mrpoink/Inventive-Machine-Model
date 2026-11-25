#!/usr/bin/env python3
"""
Content-free slot rotation.

Lattice is block-factored:
  x = [μ_c ; σ_s] + ε
  μ lives in the first d_mu dims, σ in the last d_slot dims.
  σ_s are equally spaced on a circle in the first two slot dims.

Law (generator): (c, s) -> (c, s+1 mod S). Cabinet vector is copied.
Angle arm: same law conditioned on (cos θ, sin θ), trained only at +1 and +2
slot steps.

Claims are gates in judge(). They are allowed to fail.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from experiment_controlled_emb_loop14_icl_closedform import predict_closedform


D_MU = 56
D_SLOT = 8
D = D_MU + D_SLOT
N_SLOTS = 16
SLOT_SCALE = 0.35
NOISE = 0.01
TRAIN_SLOTS = np.arange(0, 12)
HELD_SLOTS = np.arange(12, 16)


class FreeMiddle(nn.Module):
    def __init__(self, d: int = D, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, d),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class AngleMiddle(nn.Module):
    def __init__(self, d: int = D, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d + 2, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, d),
        )

    def forward(self, x: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
        cs = torch.stack((torch.cos(theta), torch.sin(theta)), dim=-1)
        return self.net(torch.cat((x, cs), dim=-1))


def step_angle(k: int) -> float:
    return float(k) * (2.0 * np.pi / N_SLOTS)


def rotate_slot_block(slot: np.ndarray, theta: float) -> np.ndarray:
    """Rotate the first two coordinates of the slot block by theta."""
    out = np.array(slot, dtype=np.float32, copy=True)
    c = np.float32(np.cos(theta))
    s = np.float32(np.sin(theta))
    xy = out[..., :2]
    rot = np.empty_like(xy)
    rot[..., 0] = c * xy[..., 0] - s * xy[..., 1]
    rot[..., 1] = s * xy[..., 0] + c * xy[..., 1]
    out[..., :2] = rot
    return out


def build_world(seed: int, n_train: int = 24, n_held: int = 8, n_spawn: int = 8) -> dict:
    rng = np.random.default_rng(seed)
    n = n_train + n_held + n_spawn
    if n > D_MU:
        raise ValueError("need n cabinets ≤ d_mu so they can be mutually orthogonal")
    raw = rng.normal(size=(D_MU, n))
    q, r = np.linalg.qr(raw)
    q = q[:, :n] * np.sign(np.diag(r)[:n])
    mu = q.T.astype(np.float32)
    sigma = np.zeros((N_SLOTS, D_SLOT), dtype=np.float32)
    ang = 2.0 * np.pi * np.arange(N_SLOTS) / N_SLOTS
    sigma[:, 0] = SLOT_SCALE * np.cos(ang)
    sigma[:, 1] = SLOT_SCALE * np.sin(ang)
    return {
        "mu": mu,
        "sigma": sigma,
        "train": np.arange(0, n_train),
        "held": np.arange(n_train, n_train + n_held),
        "spawn": np.arange(n_train + n_held, n),
        "seed": seed,
    }


def compose(world: dict, c: np.ndarray, s: np.ndarray, rng: np.random.Generator, noise: float) -> np.ndarray:
    mu = world["mu"][c]
    sig = world["sigma"][s]
    x = np.concatenate((mu, sig), axis=-1).astype(np.float32)
    if noise > 0:
        x = x + rng.normal(0, noise, size=x.shape).astype(np.float32)
    return x


def target_step(world: dict, c: np.ndarray, s: np.ndarray, k: int) -> np.ndarray:
    s2 = (s + k) % N_SLOTS
    return np.concatenate((world["mu"][c], world["sigma"][s2]), axis=-1).astype(np.float32)


def target_theta(world: dict, c: np.ndarray, s: np.ndarray, theta: float) -> np.ndarray:
    sig = rotate_slot_block(world["sigma"][s], theta)
    return np.concatenate((world["mu"][c], sig), axis=-1).astype(np.float32)


def sample_pairs(
    world: dict,
    cabs: np.ndarray,
    slots: np.ndarray,
    k: int,
    n_rep: int,
    rng: np.random.Generator,
    noise: float = NOISE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    c = np.repeat(cabs, len(slots) * n_rep)
    s = np.tile(np.repeat(slots, n_rep), len(cabs))
    x = compose(world, c, s, rng, noise)
    y = target_step(world, c, s, k)
    return x, y, c.astype(np.int64), s.astype(np.int64)


def nearest(block: np.ndarray, bank: np.ndarray) -> np.ndarray:
    d2 = ((block[:, None, :] - bank[None, :, :]) ** 2).sum(axis=-1)
    return d2.argmin(axis=-1).astype(np.int64)


def slot_cos(pred: np.ndarray, gold_slot: np.ndarray) -> float:
    p = pred[:, D_MU:]
    g = gold_slot
    pn = p / (np.linalg.norm(p, axis=-1, keepdims=True) + 1e-8)
    gn = g / (np.linalg.norm(g, axis=-1, keepdims=True) + 1e-8)
    return float((pn * gn).sum(axis=-1).mean())


def mu_cos(pred: np.ndarray, gold_mu: np.ndarray) -> float:
    p = pred[:, :D_MU]
    pn = p / (np.linalg.norm(p, axis=-1, keepdims=True) + 1e-8)
    gn = gold_mu / (np.linalg.norm(gold_mu, axis=-1, keepdims=True) + 1e-8)
    return float((pn * gn).sum(axis=-1).mean())


def vec_cos(a: np.ndarray, b: np.ndarray) -> float:
    an = a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-8)
    bn = b / (np.linalg.norm(b, axis=-1, keepdims=True) + 1e-8)
    return float((an * bn).sum(axis=-1).mean())


def train_mse(model: nn.Module, x: np.ndarray, y: np.ndarray, epochs: int, seed: int, device: torch.device, extra: np.ndarray | None = None) -> None:
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    g = torch.Generator().manual_seed(seed)
    xt = torch.tensor(x)
    yt = torch.tensor(y)
    et = torch.tensor(extra) if extra is not None else None
    model.train()
    for _ in range(epochs):
        if et is None:
            loader = DataLoader(TensorDataset(xt, yt), batch_size=256, shuffle=True, generator=g)
            for xb, yb in loader:
                xb, yb = xb.to(device), yb.to(device)
                loss = ((model(xb) - yb) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
        else:
            loader = DataLoader(TensorDataset(xt, yt, et), batch_size=256, shuffle=True, generator=g)
            for xb, yb, eb in loader:
                xb, yb, eb = xb.to(device), yb.to(device), eb.to(device)
                loss = ((model(xb, eb) - yb) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()


@torch.no_grad()
def predict_free(model: FreeMiddle, x: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    return model(torch.tensor(x, device=device)).cpu().numpy()


@torch.no_grad()
def predict_angle(model: AngleMiddle, x: np.ndarray, theta: float, device: torch.device) -> np.ndarray:
    model.eval()
    th = torch.full((len(x),), theta, device=device)
    return model(torch.tensor(x, device=device), th).cpu().numpy()


def score_step(pred: np.ndarray, world: dict, c: np.ndarray, s: np.ndarray, k: int) -> dict[str, float]:
    gold_s = (s + k) % N_SLOTS
    hat_c = nearest(pred[:, :D_MU], world["mu"])
    hat_s = nearest(pred[:, D_MU:], world["sigma"])
    return {
        "cab": float((hat_c == c).mean()),
        "slot": float((hat_s == gold_s).mean()),
        "mu_cos": mu_cos(pred, world["mu"][c]),
        "slot_cos": slot_cos(pred, world["sigma"][gold_s]),
    }


def geometry_facts(world: dict) -> dict[str, float]:
    sigma = world["sigma"]
    err = np.max(np.abs(rotate_slot_block(sigma, step_angle(1)) - np.roll(sigma, -1, axis=0)))
    mu = world["mu"]
    gram = mu @ mu.T
    off = gram - np.eye(len(mu), dtype=np.float32)
    return {
        "rotate_matches_next_slot_maxabs": float(err),
        "mu_offdiag_maxabs": float(np.max(np.abs(off))),
    }


def run_seed(seed: int, epochs: int, device: torch.device) -> dict:
    rng = np.random.default_rng(seed)
    world = build_world(seed)
    facts = geometry_facts(world)

    x_tr, y_tr, _, _ = sample_pairs(world, world["train"], TRAIN_SLOTS, k=1, n_rep=32, rng=rng)
    torch.manual_seed(seed)
    gen = FreeMiddle().to(device)
    train_mse(gen, x_tr, y_tr, epochs, seed, device)

    # shuffled-label control: same x, slot target is a random drawer, μ copied
    y_shuf = y_tr.copy()
    rand_s = rng.integers(0, N_SLOTS, size=len(y_tr))
    y_shuf[:, D_MU:] = world["sigma"][rand_s]
    torch.manual_seed(seed + 17)
    shuf_model = FreeMiddle().to(device)
    train_mse(shuf_model, x_tr, y_shuf, epochs, seed + 17, device)

    # angle-conditioned: train k=1 and k=2 only
    xs, ys, thetas = [], [], []
    for k in (1, 2):
        xk, yk, _, _ = sample_pairs(world, world["train"], TRAIN_SLOTS, k=k, n_rep=24, rng=rng)
        xs.append(xk)
        ys.append(yk)
        thetas.append(np.full(len(xk), step_angle(k), dtype=np.float32))
    x_ang = np.concatenate(xs)
    y_ang = np.concatenate(ys)
    th_ang = np.concatenate(thetas)
    torch.manual_seed(seed + 3)
    ang = AngleMiddle().to(device)
    train_mse(ang, x_ang, y_ang, epochs, seed + 3, device, extra=th_ang)

    def eval_gen(cabs: np.ndarray, slots: np.ndarray, k: int = 1, n_rep: int = 8) -> dict[str, float]:
        x, _, c, s = sample_pairs(world, cabs, slots, k=k, n_rep=n_rep, rng=rng)
        pred = predict_free(gen, x, device)
        return score_step(pred, world, c, s, k)

    held = eval_gen(world["held"], np.arange(N_SLOTS))
    # Diagnostics (not gates): where unseen μ goes, and whether slot-shuffle
    # only kills the move when the cabinet was one the model has seen.
    x_diag, _, c_diag, s_diag = sample_pairs(world, world["held"], np.arange(N_SLOTS), k=1, n_rep=4, rng=rng)
    pred_diag = predict_free(gen, x_diag, device)
    hat_diag = nearest(pred_diag[:, :D_MU], world["mu"])
    train_set = set(int(i) for i in world["train"])
    x_seen, _, c_seen, s_seen = sample_pairs(world, world["train"], TRAIN_SLOTS, k=1, n_rep=2, rng=rng)
    seen_slot_x = x_seen.copy()
    seen_slot_x[:, D_MU:] = seen_slot_x[rng.permutation(len(x_seen)), D_MU:]
    shuf_slot_seen = score_step(predict_free(gen, seen_slot_x, device), world, c_seen, s_seen, 1)
    held_drawers = eval_gen(world["held"], HELD_SLOTS)
    train_drawers = eval_gen(world["train"], HELD_SLOTS)
    spawn = eval_gen(world["spawn"], np.arange(N_SLOTS))
    spawn_drawers = eval_gen(world["spawn"], HELD_SLOTS)
    seen = eval_gen(world["train"], TRAIN_SLOTS, n_rep=4)

    # traps on a fixed held batch
    x_h, _, c_h, s_h = sample_pairs(world, world["held"], np.arange(N_SLOTS), k=1, n_rep=4, rng=rng)
    zero = score_step(predict_free(gen, np.zeros_like(x_h), device), world, c_h, s_h, 1)
    shuf_slot_x = x_h.copy()
    shuf_slot_x[:, D_MU:] = shuf_slot_x[rng.permutation(len(x_h)), D_MU:]
    shuf_slot = score_step(predict_free(gen, shuf_slot_x, device), world, c_h, s_h, 1)
    shuf_mu_x = x_h.copy()
    shuf_mu_x[:, :D_MU] = shuf_mu_x[rng.permutation(len(x_h)), :D_MU]
    shuf_mu = score_step(predict_free(gen, shuf_mu_x, device), world, c_h, s_h, 1)

    # copy-x baseline on the same batch: identity prediction
    copy = score_step(x_h, world, c_h, s_h, 1)

    # shuffled-label model should not hit s+1
    shuf_score = score_step(predict_free(shuf_model, x_h, device), world, c_h, s_h, 1)

    # wrong law: rotate two μ coordinates, leave the slot. Agreement with that target.
    mu_part = x_h[:, :D_MU].copy()
    mu_rot = mu_part.copy()
    th = step_angle(1)
    cth, sth = np.cos(th), np.sin(th)
    mu_rot[:, 0] = cth * mu_part[:, 0] - sth * mu_part[:, 1]
    mu_rot[:, 1] = sth * mu_part[:, 0] + cth * mu_part[:, 1]
    y_wrong = np.concatenate((mu_rot, x_h[:, D_MU:]), axis=-1).astype(np.float32)
    pred_h = predict_free(gen, x_h, device)
    hat_c = nearest(pred_h[:, :D_MU], world["mu"])
    hat_s = nearest(pred_h[:, D_MU:], world["sigma"])
    wrong_c = nearest(y_wrong[:, :D_MU], world["mu"])
    wrong_s = nearest(y_wrong[:, D_MU:], world["sigma"])
    wrong_agree = float(((hat_c == wrong_c) & (hat_s == wrong_s)).mean())

    # full-space orthogonal map: slot-g must fail; Procrustes on demos must recover it
    a = rng.normal(size=(D, D))
    q, r = np.linalg.qr(a)
    w = (q * np.sign(np.diag(r))).astype(np.float32)
    x_w, _, _, _ = sample_pairs(world, world["held"], np.arange(N_SLOTS), k=1, n_rep=2, rng=rng)
    y_w = (x_w @ w.T).astype(np.float32)
    y_w = y_w / (np.linalg.norm(y_w, axis=-1, keepdims=True) + 1e-8)
    pred_w = predict_free(gen, x_w, device)
    full_w_cos = vec_cos(pred_w, y_w)
    x_sup, _, _, _ = sample_pairs(world, world["train"], np.arange(N_SLOTS), k=1, n_rep=2, rng=rng)
    take = rng.choice(len(x_sup), size=128, replace=False)
    xs, xq = x_sup[take], x_w[:200]
    ys = (xs @ w.T).astype(np.float32)
    ys = ys / (np.linalg.norm(ys, axis=-1, keepdims=True) + 1e-8)
    yq = (xq @ w.T).astype(np.float32)
    yq = yq / (np.linalg.norm(yq, axis=-1, keepdims=True) + 1e-8)
    icl = predict_closedform(xq, xs, ys, method="procrustes")
    procrustes_cos = vec_cos(icl, yq)

    # horizon: unroll the generator, gold is the clean lattice point at step t
    x0, _, c0, s0 = sample_pairs(world, world["held"], np.arange(N_SLOTS), k=1, n_rep=2, rng=rng)
    horizon = {}
    pred = x0
    for t in range(1, 5):
        pred = predict_free(gen, pred, device)
        horizon[t] = score_step(pred, world, c0, s0, k=t)

    def eval_angle(theta: float, slots: np.ndarray) -> dict[str, float]:
        cabs = world["held"]
        c = np.repeat(cabs, len(slots) * 4)
        s = np.tile(np.repeat(slots, 4), len(cabs))
        x = compose(world, c, s, rng, NOISE)
        pred = predict_angle(ang, x, theta, device)
        gold = target_theta(world, c, s, theta)
        # nearest slot is meaningful only when theta lands on the lattice
        hat_c = nearest(pred[:, :D_MU], world["mu"])
        return {
            "cab": float((hat_c == c).mean()),
            "mu_cos": mu_cos(pred, world["mu"][c]),
            "slot_cos": slot_cos(pred, gold[:, D_MU:]),
            "slot": float((nearest(pred[:, D_MU:], world["sigma"]) == nearest(gold[:, D_MU:], world["sigma"])).mean()),
        }

    angle_k3 = eval_angle(step_angle(3), np.arange(N_SLOTS))
    angle_40 = eval_angle(np.deg2rad(40.0), np.arange(N_SLOTS))
    angle_15 = eval_angle(np.deg2rad(15.0), np.arange(N_SLOTS))
    angle_trained = eval_angle(step_angle(1), TRAIN_SLOTS)

    # one numeric sample from a held cabinet, unseen drawer
    c_ex = int(world["held"][0])
    s_ex = int(HELD_SLOTS[0])
    x_ex = compose(world, np.array([c_ex]), np.array([s_ex]), rng, NOISE)
    y_ex = target_step(world, np.array([c_ex]), np.array([s_ex]), 1)
    p_ex = predict_free(gen, x_ex, device)[0]
    example = {
        "c": c_ex,
        "s": s_ex,
        "s_next": (s_ex + 1) % N_SLOTS,
        "x_mu8": [round(float(v), 4) for v in x_ex[0, :8]],
        "x_slot": [round(float(v), 4) for v in x_ex[0, D_MU:]],
        "y_slot": [round(float(v), 4) for v in y_ex[0, D_MU:]],
        "pred_slot": [round(float(v), 4) for v in p_ex[D_MU:]],
        "pred_cab": int(nearest(p_ex[None, :D_MU], world["mu"])[0]),
        "pred_slot_id": int(nearest(p_ex[None, D_MU:], world["sigma"])[0]),
    }

    metrics = {
        "seen_cab": seen["cab"],
        "seen_slot": seen["slot"],
        "held_cab": held["cab"],
        "held_slot": held["slot"],
        "held_mu_cos": held["mu_cos"],
        "held_pred_cab_in_train": float(np.mean([int(i) in train_set for i in hat_diag])),
        "held_cos_to_chosen_train_mu": mu_cos(pred_diag, world["mu"][hat_diag]),
        "seen_shuf_slot_cab": shuf_slot_seen["cab"],
        "seen_shuf_slot_slot": shuf_slot_seen["slot"],
        "held_unseen_drawer_slot": held_drawers["slot"],
        "held_unseen_drawer_cab": held_drawers["cab"],
        "train_unseen_drawer_slot": train_drawers["slot"],
        "spawn_cab": spawn["cab"],
        "spawn_slot": spawn["slot"],
        "spawn_unseen_drawer_slot": spawn_drawers["slot"],
        "spawn_unseen_drawer_cab": spawn_drawers["cab"],
        "zero_cab": zero["cab"],
        "zero_slot": zero["slot"],
        "shuf_slot_cab": shuf_slot["cab"],
        "shuf_slot_slot": shuf_slot["slot"],
        "shuf_mu_cab": shuf_mu["cab"],
        "shuf_mu_slot": shuf_mu["slot"],
        "copy_slot": copy["slot"],
        "copy_cab": copy["cab"],
        "shuffle_train_slot": shuf_score["slot"],
        "shuffle_train_cab": shuf_score["cab"],
        "wrong_law_agree": wrong_agree,
        "full_w_cos": full_w_cos,
        "procrustes_w_cos": procrustes_cos,
        "t1_cab": horizon[1]["cab"],
        "t1_slot": horizon[1]["slot"],
        "t2_slot": horizon[2]["slot"],
        "t3_slot": horizon[3]["slot"],
        "t4_cab": horizon[4]["cab"],
        "t4_slot": horizon[4]["slot"],
        "angle_trained_slot": angle_trained["slot"],
        "angle_k3_slot": angle_k3["slot"],
        "angle_k3_cab": angle_k3["cab"],
        "angle_k3_slot_cos": angle_k3["slot_cos"],
        "angle_40_slot_cos": angle_40["slot_cos"],
        "angle_40_cab": angle_40["cab"],
        "angle_15_slot_cos": angle_15["slot_cos"],
        "angle_15_cab": angle_15["cab"],
    }
    return {"seed": seed, "facts": facts, "metrics": metrics, "example": example, "judgment": judge(metrics)}


def judge(m: dict) -> dict:
    """Pre-registered gates. Do not edit these to chase a result."""
    operator = {
        "held_cabinet_kept": m["held_cab"] >= 0.95,
        "held_slot_advanced": m["held_slot"] >= 0.90,
        "unseen_drawer_on_held_cab": m["held_unseen_drawer_slot"] >= 0.85,
        "spawn_cabinet_kept": m["spawn_cab"] >= 0.95,
        "spawn_slot_advanced": m["spawn_slot"] >= 0.90,
        "spawn_unseen_drawer": m["spawn_unseen_drawer_slot"] >= 0.80,
        "zero_cab_collapses": m["zero_cab"] <= 0.12,
        "zero_slot_collapses": m["zero_slot"] <= 0.20,
        "shuffle_slot_keeps_cab": m["shuf_slot_cab"] >= 0.90,
        "shuffle_slot_kills_move": m["shuf_slot_slot"] <= 0.25,
        "shuffle_mu_kills_cab": m["shuf_mu_cab"] <= 0.15,
        "shuffle_mu_keeps_move": m["shuf_mu_slot"] >= 0.85,
        "copy_does_not_count_as_move": m["copy_slot"] <= 0.05,
        "shuffled_labels_fail": m["shuffle_train_slot"] <= 0.25,
        "wrong_mu_rotation_disagrees": m["wrong_law_agree"] <= 0.10,
        "full_space_walk_fails": m["full_w_cos"] <= 0.20,
        "procrustes_recovers_full_walk": m["procrustes_w_cos"] >= 0.75,
        "horizon_t4_cab": m["t4_cab"] >= 0.85,
        "horizon_t4_slot": m["t4_slot"] >= 0.70,
    }
    circle = {
        "trained_angle_slot": m["angle_trained_slot"] >= 0.90,
        "held_step_k3": m["angle_k3_slot"] >= 0.70,
        "interp_40_slot_cos": m["angle_40_slot_cos"] >= 0.85,
        "interp_40_cab": m["angle_40_cab"] >= 0.90,
        "extrap_15_slot_cos": m["angle_15_slot_cos"] >= 0.85,
        "extrap_15_cab": m["angle_15_cab"] >= 0.90,
    }
    op_ok = all(operator.values())
    circ_ok = all(circle.values())
    if op_ok and circ_ok:
        overall = "SLOT_ROTATION_PASS"
    elif op_ok:
        overall = "SLOT_OPERATOR_PASS_CIRCLE_FAIL"
    elif operator["held_cabinet_kept"] and operator["held_slot_advanced"]:
        overall = "SLOT_ROTATION_PARTIAL"
    else:
        overall = "SLOT_ROTATION_FAIL"
    return {"overall": overall, "operator": operator, "circle": circle}


def main() -> None:
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--seed", type=int, default=None, help="single seed; default runs 0 and 1")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--out", default=str(root / "public" / "data" / "experiment_slot_rotation.json"))
    args = ap.parse_args()
    device = torch.device("cpu")
    t0 = time.time()
    seeds = [args.seed] if args.seed is not None else [0, 1]
    runs = [run_seed(s, args.epochs, device) for s in seeds]
    # mean metrics across seeds for the headline; per-seed judgments stay intact
    keys = runs[0]["metrics"].keys()
    mean = {k: float(np.mean([r["metrics"][k] for r in runs])) for k in keys}
    payload = {
        "title": "Content-free slot rotation",
        "config": {
            "d_mu": D_MU,
            "d_slot": D_SLOT,
            "n_slots": N_SLOTS,
            "slot_scale": SLOT_SCALE,
            "noise": NOISE,
            "train_slots": TRAIN_SLOTS.tolist(),
            "held_slots": HELD_SLOTS.tolist(),
            "epochs": args.epochs,
            "law": "(c, s) -> (c, s+1); angle arm trained at k=1,2 only",
        },
        "runs": runs,
        "mean_metrics": mean,
        "mean_judgment": judge(mean),
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    Path(args.out).write_text(json.dumps(payload, indent=2))
    print(json.dumps({"out": args.out, "per_seed": [r["judgment"]["overall"] for r in runs], "mean": payload["mean_judgment"]["overall"], "mean_metrics": {k: round(mean[k], 4) for k in ("held_cab", "held_slot", "spawn_slot", "spawn_unseen_drawer_slot", "full_w_cos", "procrustes_w_cos", "t4_slot", "t4_cab", "angle_k3_slot", "angle_40_slot_cos", "angle_15_slot_cos", "shuf_slot_slot", "shuf_mu_slot", "shuffle_train_slot")}}, indent=2))


if __name__ == "__main__":
    main()
