#!/usr/bin/env python3
"""Hostile forensics on IMM-44 contractive-ES emit, gorilla/σ scaffolds, anneal arm 4.

C1. Law-id confound: every failing emit baseline in IMM-44 is denied the law-id
    (soft_snap mixes over laws; point middle is trained on 5 laws mixed with no
    law input). Train the plain point middle WITH law-id (MSE, no basin noise,
    no Energy Score, no BPTT) and roll it out with snap-between-steps (the
    "prior FAIL form") and free (snap at readout only).
C2. Eval addresses/laws are the training addresses/laws (in-distribution).
G1. Gorilla transfer is by construction: SlotReg only sees x[:, D_MU:], and the
    scored address uses the GOLD cabinet. Replace held-cabinet μ by zeros /
    random / a duck's μ and re-score.
G2. Anneal arm 4 / shared_cab_prior: σ_p only gets gradient from 5·||σ_p−σ0||²
    and starts at σ0; loss_mu is multiplied by 0.0. Measure ||σ_anneal−σ0||.
Q1. Query-only k: in make_law_batch x is sampled independently of the law, so
    Bayes-optimal accuracy from x alone is 1/5 by construction.
"""

from __future__ import annotations

import json

import numpy as np
import torch
import torch.nn as nn

from paths import out_path

from experiment_contractive_es_emit import (  # noqa: E402
    LAWS,
    CatalogEmit,
    EnergyScoreHead,
    OrthoNormLattice,
    acc,
    apply_law_cs,
    gold_rollout,
    make_parent,
    make_unroll_batch,
    predict_addr,
    sample_cs,
    train_emit,
)
from experiment_slot_rotation import D_MU, N_SLOTS, NOISE, TRAIN_SLOTS, build_world, compose, nearest  # noqa: E402
from experiment_slot_spine import SlotReg, address, step_target, train_slot_reg  # noqa: E402

DEV = torch.device("cpu")


def make_law_batch(lat, cabs, slots, n_per_law, parent, rng):
    """Loop-fixed copy (as on composed-stack-pipe-7be1); the IMM-44 branch version crashes."""
    xs, laws, yaddr, yx = [], [], [], []
    for li, name in enumerate(LAWS):
        x, c, s, _ = sample_cs(lat, cabs, slots, n_per_law, rng)
        cp = np.empty_like(c)
        sp = np.empty_like(s)
        for i in range(n_per_law):
            cp[i], sp[i] = apply_law_cs(int(c[i]), int(s[i]), name, parent, lat.n_slots)
        xs.append(x)
        laws.append(np.full(n_per_law, li, dtype=np.int64))
        yaddr.append(cp * lat.n_slots + sp)
        yx.append(lat.rebuild(cp, sp))
    return np.concatenate(xs), np.concatenate(laws), np.concatenate(yaddr), np.concatenate(yx)


def train_lawid_point(model: EnergyScoreHead, x, law, y, epochs: int, seed: int) -> None:
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    g = torch.Generator().manual_seed(seed)
    xt, lt, yt = torch.tensor(x), torch.tensor(law), torch.tensor(y)
    n = len(xt)
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n, generator=g)
        for i in range(0, n, 128):
            idx = perm[i : i + 128]
            loss = ((model.predict(xt[idx], lt[idx]) - yt[idx]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()


@torch.no_grad()
def rollout(model, lat, x0, law_id, T, snap_between: bool):
    x = x0.astype(np.float32)
    lid = torch.tensor(law_id, dtype=torch.long)
    model.eval()
    for _ in range(T):
        x = model.predict(torch.tensor(x), lid).numpy().astype(np.float32)
        if snap_between:
            x, _ = lat.snap(x)
    xs, _a = lat.snap(x)
    return xs


def c1_c2(seed: int) -> dict:
    rng = np.random.default_rng(seed)
    lat = OrthoNormLattice(32, 16, 64, seed)
    parent = make_parent(lat.n_cabinets)
    ducks = np.arange(0, int(lat.n_cabinets * 0.75))
    slots = np.arange(0, max(1, lat.n_slots - 2))
    seqs, laws_u = make_unroll_batch(lat, ducks, slots, parent, 2048, 4, rng, law_force=None)
    x_tr, law_tr, yaddr_tr, y_tr = make_law_batch(lat, ducks, slots, 300, parent, rng)
    torch.manual_seed(seed + 2)
    emit = CatalogEmit(lat.d, lat.catalog())
    train_emit(emit, y_tr, yaddr_tr, 25, seed + 2, DEV)

    plus1 = LAWS.index("plus1")
    x0, c0, s0, a0 = sample_cs(lat, ducks, slots, 384, rng)
    lid = np.full(len(x0), plus1, dtype=np.int64)
    x1g, a1 = gold_rollout(lat, parent, x0, lid, 1)
    x4g, a4 = gold_rollout(lat, parent, x0, lid, 4)

    torch.manual_seed(seed)
    point = EnergyScoreHead(lat.d, n_laws=len(LAWS), hidden=256)
    train_lawid_point(point, x_tr, law_tr, y_tr, epochs=20, seed=seed + 1)
    res = {}
    for name, snap in (("lawid_point_mse_snap_between", True), ("lawid_point_mse_free", False)):
        xs1 = rollout(point, lat, x0, lid, 1, snap)
        xs4 = rollout(point, lat, x0, lid, 4, snap)
        res[name] = {
            "t1_addr": acc(predict_addr(emit, xs1, DEV), a1),
            "t4_addr": acc(predict_addr(emit, xs4, DEV), a4),
            "zero_addr": acc(predict_addr(emit, np.zeros_like(xs1), DEV), a1),
            "shuffle_addr": acc(predict_addr(emit, xs1[rng.permutation(len(xs1))], DEV), a1),
        }
    res["hard_law_rebuild_is_emit_on_gold"] = {
        "t1_addr": acc(predict_addr(emit, x1g, DEV), a1),
        "t4_addr": acc(predict_addr(emit, x4g, DEV), a4),
    }
    train_starts = set(lat.encode(seqs[0])[0].tolist())
    train_pairs = set(zip(lat.encode(x_tr)[0].tolist(), law_tr.tolist()))
    res["in_distribution"] = {
        "eval_start_addr_in_bptt_train_starts": float(np.mean([a in train_starts for a in a0.tolist()])),
        "eval_(addr,plus1)_in_point_train_pairs": float(np.mean([(a, plus1) in train_pairs for a in a0.tolist()])),
        "n_distinct_eval_start_addr": int(len(set(a0.tolist()))),
        "lattice_addresses": int(lat.n_cabinets * lat.n_slots),
    }
    return res


def gorilla_score(reg, world, sigma, rng, mu_override=None):
    mu = world["mu"].copy()
    gor = np.asarray(list(world["held"]))
    if mu_override is not None:
        mu[gor] = mu_override(mu, gor, rng)
    c_g = np.repeat(gor, N_SLOTS).astype(np.int64)
    s_g = np.tile(np.arange(N_SLOTS), len(gor)).astype(np.int64)
    x = np.concatenate((mu[c_g], sigma[s_g]), axis=-1).astype(np.float32)
    x = x + rng.normal(0, NOISE, size=x.shape).astype(np.float32)
    with torch.no_grad():
        pred = reg(torch.tensor(x[:, D_MU:])).numpy()
    sp = nearest(pred, sigma)
    return acc(address(c_g, sp), address(c_g, step_target(s_g, "plus1")))


def g1_g2(seed: int) -> dict:
    rng = np.random.default_rng(seed)
    world = build_world(seed)
    ducks = world["train"]
    sigma0 = world["sigma"].copy()
    n_rep = 16
    c_tr = np.repeat(ducks, len(TRAIN_SLOTS) * n_rep)
    s_tr = np.tile(np.repeat(TRAIN_SLOTS, n_rep), len(ducks))
    x_tr = compose(world, c_tr, s_tr, rng, NOISE)
    yslot = world["sigma"][step_target(s_tr, "plus1")]
    torch.manual_seed(seed)
    reg = SlotReg()
    train_slot_reg(reg, x_tr[:, D_MU:], yslot, 15, seed, DEV)
    out = {
        "slot_reg_input_dims": f"x[:, {D_MU}:] (σ block only; μ block never seen)",
        "scored_address_uses_gold_cabinet": True,
        "gorilla_true_mu": gorilla_score(reg, world, sigma0, np.random.default_rng(1)),
        "gorilla_mu_zeroed": gorilla_score(reg, world, sigma0, np.random.default_rng(1), lambda m, g, r: 0 * m[g]),
        "gorilla_mu_random": gorilla_score(
            reg, world, sigma0, np.random.default_rng(1), lambda m, g, r: r.normal(size=m[g].shape).astype(np.float32)
        ),
        "gorilla_mu_copied_from_duck0": gorilla_score(
            reg, world, sigma0, np.random.default_rng(1), lambda m, g, r: np.repeat(m[:1], len(g), 0)
        ),
    }
    prior_mu = nn.Parameter(torch.zeros(D_MU))
    sigma_p = nn.Parameter(torch.tensor(world["sigma"]))
    opt = torch.optim.AdamW([prior_mu, sigma_p] + list(reg.parameters()), lr=1e-3)
    sig0_t = torch.tensor(sigma0)
    xt = torch.tensor(x_tr[:, D_MU:])
    yt = torch.tensor(yslot)
    grad_sigma_from_reg = []
    for _ in range(15):
        pred = reg(xt)
        loss_reg = ((pred - yt) ** 2).mean()
        loss_sig = ((sigma_p - sig0_t) ** 2).mean()
        g_reg = torch.autograd.grad(loss_reg, sigma_p, allow_unused=True)[0]
        grad_sigma_from_reg.append(None if g_reg is None else float(g_reg.abs().max()))
        loss = loss_reg + 5.0 * loss_sig + 0.1 * (prior_mu ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    sa = sigma_p.detach().numpy()
    scale = np.linalg.norm(sigma0, axis=1, keepdims=True)
    sa_n = sa / (np.linalg.norm(sa, axis=1, keepdims=True) + 1e-8) * scale
    out["anneal_arm4"] = {
        "grad_on_sigma_from_task_loss": "None (sigma_p not in task graph)" if all(g is None for g in grad_sigma_from_reg) else grad_sigma_from_reg,
        "max_abs_sigma_anneal_minus_sigma0_raw": float(np.abs(sa - sigma0).max()),
        "max_abs_sigma_anneal_minus_sigma0_after_renorm": float(np.abs(sa_n - sigma0).max()),
        "prior_mu_norm": float(prior_mu.detach().norm()),
        "loss_mu_coefficient": 0.0,
    }
    return out


def q1(seed: int) -> dict:
    rng = np.random.default_rng(seed)
    lat = OrthoNormLattice(32, 16, 64, seed)
    parent = make_parent(lat.n_cabinets)
    ducks = np.arange(0, 24)
    slots = np.arange(0, 14)
    x, law, _, _ = make_law_batch(lat, ducks, slots, 20000, parent, rng)
    a = lat.encode(x)[0]
    joint = np.zeros((lat.n_cabinets * lat.n_slots, len(LAWS)))
    np.add.at(joint, (a, law), 1)
    p = joint / joint.sum()
    pa, pl = p.sum(1, keepdims=True), p.sum(0, keepdims=True)
    nz = p > 0
    mi = float((p[nz] * np.log2(p[nz] / (pa @ pl)[nz])).sum())
    occupied = int((joint.sum(1) > 0).sum())
    bias = (occupied - 1) * (len(LAWS) - 1) / (2 * joint.sum() * np.log(2))
    return {
        "x_sampled_independent_of_law": True,
        "empirical_MI_bits_addr_law": mi,
        "miller_madow_bias_bits": float(bias),
        "bayes_optimal_query_only_k_acc": 1.0 / len(LAWS),
    }


def main() -> None:
    torch.set_num_threads(2)
    out = {
        "C1_C2_ces_lawid_confound": [c1_c2(s) for s in (0, 1)],
        "G1_G2_gorilla_and_anneal": [g1_g2(s) for s in (0, 1)],
        "Q1_query_only_k": q1(0),
    }
    out_path("ces_gorilla_forensics.json").write_text(json.dumps(out, indent=2, default=float))
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
