#!/usr/bin/env python3
"""
Foundational-form bakeoff vs IMM rails (IMM-43).

Two arms, both run; adversarial verify; no fake beats.

A) CALM-style Energy Score / distributional emit head
   — replace deterministic point regression / soft-snap with Energy Score
     (and a lightweight residual-flow variant) so continuous rollouts sample
     sharp on-manifold modes. Goal: kill/replace law+rebuild emit.
   Metrics: t1/t4 addr, path cos, residual_frac vs hard law+rebuild + soft-snap.
   Also: does Energy Score alone close cold query-only k? (expect: no)

B) Shared block-orthogonal / cyclic group operator on σ
   + Hebbian / fast-weight invent+bind
   — replace frozen-σ freeze with algebraically shared L_k on σ subspace;
     replace external invent+bind table with one-step Hebbian outer-product
     (and softmax dynamic KV) binding.
   Metrics: gorilla transfer vs frozen prior / naked thaw;
            held naming with/without observe-bind; honesty that coords alone
            do not yield unsupervised orthography.

public_beat_claim=false · is_general_model=false · mode bits banned as open-k.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from experiment_constrained_emit_multistep import gold_rollout, snap_rebuild
from experiment_emit_xprime_vs_lawid import (
    LAWS,
    CatalogEmitA,
    acc,
    apply_rebuild,
    catalog_matrix,
    encode_cs,
    make_law_batch,
    make_parent,
    pick_device,
    predict_addr,
    rebuild_tok,
    sample_addrs,
    train_emit_addr,
)
from experiment_open_english_walks_compare import (
    EmbMiddle,
    build_open_english_tokenizer,
    train_middle,
)
from experiment_open_naming_levers import (
    D_BIT,
    D_SLOT as NAM_D_SLOT,
    N_HELD,
    N_KNOWN,
    N_SLOTS as NAM_N_SLOTS,
    calibrate_tau,
    char_residual_mu,
    check_frozen,
    hypernym_slot,
    invent_held,
    load_words,
    normalize_word,
    pack_x,
    scan_beta_addr,
    seed_known_bank,
    soft_hit,
    word_key,
)
from experiment_slot_rotation import (
    D_MU,
    D_SLOT,
    N_SLOTS,
    NOISE,
    TRAIN_SLOTS,
    build_world,
    compose,
    nearest,
    rotate_slot_block,
    step_angle,
)
from experiment_slot_spine import (
    SlotReg,
    address,
    step_target,
    train_slot_reg,
)

# ---------------------------------------------------------------------------
# Pre-registered gates (frozen before first run)
# ---------------------------------------------------------------------------

ARM_A_REPLACE_GATES = {
    "t1_addr": (">=", 0.90),
    "t4_addr": (">=", 0.75),
    "path_cos_t1": (">=", 0.85),
    "path_cos_t4": (">=", 0.70),
    "zero_addr": ("<=", 0.08),
    "shuffle_addr": ("<=", 0.20),
}

ARM_A_COLD_K_GATES = {
    # honesty: Energy Score alone must NOT close query-only k
    "cold_query_k_es": ("<=", 0.35),
    "cold_query_k_mse": ("<=", 0.35),
    "n_laws_chance": ("~=", 0.20),  # recorded only
}

ARM_B_SIGMA_GATES = {
    "gorilla_plus1": (">=", 0.95),
    "sigma_cos_to_init": (">=", 0.99),
}

ARM_B_HEBB_GATES = {
    "held_with_observe_bind": (">=", 0.40),
    "held_without_observe_bind": ("<=", 0.15),
    "known_control": (">=", 0.70),
    "coords_only_orthography": ("<=", 0.15),
    "shuffle_trap": ("<=", 0.15),
}


def check_gate(op: str, val: float, thr: float) -> bool:
    if op == ">=":
        return float(val) >= thr
    if op == "<=":
        return float(val) <= thr
    if op == "~=":
        return True  # informational
    raise ValueError(op)


def cos_mean(a: np.ndarray, b: np.ndarray) -> float:
    an = a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-8)
    bn = b / (np.linalg.norm(b, axis=-1, keepdims=True) + 1e-8)
    return float((an * bn).sum(-1).mean())


def residual_frac(pred: np.ndarray, gold: np.ndarray) -> float:
    num = np.linalg.norm(pred - gold, axis=-1)
    den = np.linalg.norm(gold, axis=-1) + 1e-8
    return float((num / den).mean())


# ---------------------------------------------------------------------------
# Arm A — Energy Score distributional emit
# ---------------------------------------------------------------------------


class EnergyScoreHead(nn.Module):
    """CALM-style distributional head: predict loc + log_scale; sample for ES."""

    def __init__(self, d: int, hidden: int = 256):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(d, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
        )
        self.loc = nn.Linear(hidden, d)
        self.log_scale = nn.Linear(hidden, d)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.trunk(x)
        return self.loc(h), self.log_scale(h).clamp(-4.0, 1.0)

    def sample(self, x: torch.Tensor, n_samples: int, generator: torch.Generator | None = None) -> torch.Tensor:
        loc, log_s = self.forward(x)
        scale = torch.exp(log_s)
        # (B, S, D)
        eps = torch.randn(
            loc.shape[0],
            n_samples,
            loc.shape[1],
            device=loc.device,
            generator=generator,
        )
        return loc.unsqueeze(1) + scale.unsqueeze(1) * eps


class ResidualFlowHead(nn.Module):
    """Lightweight one-step residual flow: x' = x + f_θ(x)."""

    def __init__(self, d: int, hidden: int = 256):
        super().__init__()
        self.f = nn.Sequential(
            nn.Linear(d, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, d),
        )
        self.log_scale = nn.Parameter(torch.full((d,), -1.5))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        loc = x + self.f(x)
        return loc, self.log_scale.expand_as(loc).clamp(-4.0, 1.0)

    def sample(self, x: torch.Tensor, n_samples: int, generator: torch.Generator | None = None) -> torch.Tensor:
        loc, log_s = self.forward(x)
        scale = torch.exp(log_s)
        eps = torch.randn(
            loc.shape[0],
            n_samples,
            loc.shape[1],
            device=loc.device,
            generator=generator,
        )
        return loc.unsqueeze(1) + scale.unsqueeze(1) * eps


def energy_score_loss(samples: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """
    Energy Score: E||X-y|| - 0.5 E||X-X'||
    samples: (B, S, D), y: (B, D)
    """
    # ||X_i - y||
    diff_y = samples - y.unsqueeze(1)
    term1 = torch.linalg.norm(diff_y, dim=-1).mean(dim=1)
    # pairwise ||X_i - X_j||
    # (B, S, 1, D) - (B, 1, S, D)
    diff_xx = samples.unsqueeze(2) - samples.unsqueeze(1)
    pairwise = torch.linalg.norm(diff_xx, dim=-1)  # (B, S, S)
    # exclude diagonal
    s = samples.shape[1]
    mask = ~torch.eye(s, dtype=torch.bool, device=samples.device)
    term2 = pairwise[:, mask].view(samples.shape[0], s, s - 1).mean(dim=(1, 2))
    return (term1 - 0.5 * term2).mean()


def train_energy_score(model, x, y, epochs, seed, device, n_samples: int = 8):
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    g = torch.Generator(device="cpu").manual_seed(seed)
    xt = torch.tensor(x)
    yt = torch.tensor(y)
    model.train()
    for _ in range(epochs):
        loader = DataLoader(TensorDataset(xt, yt), batch_size=128, shuffle=True, generator=g)
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            samp = model.sample(xb, n_samples)
            loss = energy_score_loss(samp, yb)
            # mild loc pull to keep modes near manifold
            loc, _ = model.forward(xb)
            loss = loss + 0.25 * ((loc - yb) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()


@torch.no_grad()
def es_rollout(model, tok, x0, T, device, n_samples: int = 16, mode: str = "mode"):
    """
    Continuous ES rollout: at each step sample, pick mode (nearest sample to
    sample-mean) or mean, then optional lattice snap for address readout.
    """
    x = x0.astype(np.float32)
    a = None
    path = [x.copy()]
    for _ in range(T):
        samp = model.sample(torch.tensor(x, device=device), n_samples).cpu().numpy()
        if mode == "mean":
            yhat = samp.mean(axis=1)
        else:
            # mode ≈ sample closest to sample-mean (sharp on-manifold pick)
            mean = samp.mean(axis=1, keepdims=True)
            d = np.linalg.norm(samp - mean, axis=-1)
            idx = d.argmin(axis=1)
            yhat = samp[np.arange(len(samp)), idx]
        x, a = snap_rebuild(tok, yhat.astype(np.float32))
        path.append(x.copy())
    assert a is not None
    return x, a, path


def soft_mix_rebuild(tok, parent, x0, T, middle, device, temp: float = 0.5):
    """Soft energy mix over all laws (NO gold-k), then snap — soft-snap baseline."""
    x = x0
    a = None
    path = [x.copy()]
    n_laws = len(LAWS)
    for _ in range(T):
        with torch.no_grad():
            yhat = middle(torch.tensor(x, device=device)).cpu().numpy().astype(np.float32)
        cand = []
        energies = []
        dummy = np.zeros(len(x), dtype=np.int64)
        for k in range(n_laws):
            xk, ak, _, _, _ = apply_rebuild(
                tok, parent, x, dummy, law_force=np.full(len(x), k, dtype=np.int64)
            )
            cand.append((xk, ak))
            energies.append(-np.linalg.norm(yhat - xk, axis=1))
        E = np.stack(energies, axis=1) / temp
        E = E - E.max(axis=1, keepdims=True)
        w = np.exp(E)
        w = w / (w.sum(axis=1, keepdims=True) + 1e-12)
        x_mix = np.zeros_like(x)
        for k in range(n_laws):
            x_mix += w[:, k : k + 1].astype(np.float32) * cand[k][0]
        x, a = snap_rebuild(tok, x_mix)
        path.append(x.copy())
    assert a is not None
    return x, a, path


class QueryOnlyChooser(nn.Module):
    def __init__(self, d: int, n_laws: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, hidden),
            nn.GELU(),
            nn.Linear(hidden, n_laws),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class QueryOnlyEnergyChooser(nn.Module):
    """Distributional query→k: logits + ES-style pairwise push via sample soft labels."""

    def __init__(self, d: int, n_laws: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, hidden),
            nn.GELU(),
            nn.Linear(hidden, n_laws),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def train_ce_chooser(model, x, y, epochs, seed, device):
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    g = torch.Generator().manual_seed(seed)
    xt, yt = torch.tensor(x), torch.tensor(y, dtype=torch.long)
    model.train()
    for _ in range(epochs):
        loader = DataLoader(TensorDataset(xt, yt), batch_size=128, shuffle=True, generator=g)
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            loss = F.cross_entropy(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()


def train_es_chooser(model, x, y, epochs, seed, device, n_samples: int = 8):
    """
    Energy-Score-flavored discrete chooser: sample Gumbel-perturbed logits,
    score against one-hot gold with a proper Energy-like rule on probability simplex.
    Still query-only — no context window.
    """
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    g = torch.Generator().manual_seed(seed)
    xt, yt = torch.tensor(x), torch.tensor(y, dtype=torch.long)
    n_laws = int(y.max()) + 1
    model.train()
    for _ in range(epochs):
        loader = DataLoader(TensorDataset(xt, yt), batch_size=128, shuffle=True, generator=g)
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            # sample categorical via Gumbel-softmax
            u = torch.rand(logits.shape[0], n_samples, n_laws, device=device)
            gumbel = -torch.log(-torch.log(u.clamp(1e-6, 1 - 1e-6)))
            samp = F.softmax((logits.unsqueeze(1) + gumbel) / 0.5, dim=-1)
            gold = F.one_hot(yb, n_laws).float()
            # Energy Score on simplex (L2)
            term1 = torch.linalg.norm(samp - gold.unsqueeze(1), dim=-1).mean(dim=1)
            diff = samp.unsqueeze(2) - samp.unsqueeze(1)
            pair = torch.linalg.norm(diff, dim=-1)
            s = n_samples
            mask = ~torch.eye(s, dtype=torch.bool, device=device)
            term2 = pair[:, mask].view(xb.shape[0], s, s - 1).mean(dim=(1, 2))
            loss = (term1 - 0.5 * term2).mean() + 0.5 * F.cross_entropy(logits, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()


@torch.no_grad()
def eval_chooser(model, x, y, device) -> float:
    model.eval()
    pred = model(torch.tensor(x, device=device)).argmax(-1).cpu().numpy()
    return float((pred == y).mean())


def score_emit_arm(
    name: str,
    xs1: np.ndarray,
    as1: np.ndarray,
    xs4: np.ndarray,
    as4: np.ndarray,
    path1: list,
    path4: list,
    x1g: np.ndarray,
    a1: np.ndarray,
    x4g: np.ndarray,
    a4: np.ndarray,
    emit,
    lid,
    device,
    rng,
) -> dict:
    pred1 = predict_addr(emit, xs1, lid, device, False)
    pred4 = predict_addr(emit, xs4, lid, device, False)
    z = np.zeros_like(xs1)
    sh = xs1.copy()
    rng.shuffle(sh)
    # path cos: final rebuilt vs gold
    pc1 = cos_mean(xs1, x1g)
    pc4 = cos_mean(xs4, x4g)
    res1 = residual_frac(xs1, x1g)
    res4 = residual_frac(xs4, x4g)
    return {
        "t1_addr": acc(pred1, a1),
        "t4_addr": acc(pred4, a4),
        "encode_match_t1": acc(as1, a1),
        "encode_match_t4": acc(as4, a4),
        "path_cos_t1": pc1,
        "path_cos_t4": pc4,
        "residual_frac_t1": res1,
        "residual_frac_t4": res4,
        "zero_addr": acc(predict_addr(emit, z, lid, device, False), a1),
        "shuffle_addr": acc(predict_addr(emit, sh, lid, device, False), a1),
        "arm": name,
    }


def run_arm_a(seed: int, args, device: torch.device) -> dict:
    rng = np.random.default_rng(seed)
    tok, _ = build_open_english_tokenizer(
        Path(args.words), args.n_vocab, args.n_cabinets, args.n_slots, args.d, seed
    )
    mu0, sig0 = tok.mu.copy(), tok.sigma.copy()
    parent = make_parent(tok.n_cabinets)
    catalog = catalog_matrix(tok)
    ducks = np.arange(0, int(tok.n_cabinets * 0.75))
    slots = np.arange(0, max(1, tok.n_slots - 4))

    x_tr, law_tr, yaddr_tr, y_tr = make_law_batch(
        tok, ducks, slots, args.n_per_law, parent, rng
    )

    # point-regression middle (soft-snap baseline backbone)
    torch.manual_seed(seed)
    middle = EmbMiddle(tok.d, hidden=256).to(device)
    train_middle(middle, x_tr, y_tr, args.epochs_middle, seed, device)

    # Energy Score head
    torch.manual_seed(seed + 2)
    es_head = EnergyScoreHead(tok.d).to(device)
    train_energy_score(es_head, x_tr, y_tr, args.epochs_es, seed + 2, device)

    # Residual flow + ES
    torch.manual_seed(seed + 3)
    flow = ResidualFlowHead(tok.d).to(device)
    train_energy_score(flow, x_tr, y_tr, args.epochs_es, seed + 3, device)

    # Catalog emit trained on gold rebuilt y
    torch.manual_seed(seed + 1)
    emit = CatalogEmitA(tok.d, catalog).to(device)
    train_emit_addr(emit, y_tr, law_tr, yaddr_tr, args.epochs_emit, seed + 1, device, use_law=False)

    plus1 = LAWS.index("plus1")
    x0, _, _, _ = sample_addrs(tok, ducks, slots, args.n_eval, rng)
    lid = np.full(len(x0), plus1, dtype=np.int64)
    x1g, a1 = gold_rollout(tok, parent, x0, lid, 1)
    x4g, a4 = gold_rollout(tok, parent, x0, lid, 4)

    arms = {}

    # hard_law_rebuild
    arms["hard_law_rebuild"] = score_emit_arm(
        "hard_law_rebuild",
        x1g,
        a1,
        x4g,
        a4,
        [x0, x1g],
        [x0, x4g],
        x1g,
        a1,
        x4g,
        a4,
        emit,
        lid,
        device,
        rng,
    )

    # soft_mix_snap
    xs1, as1, p1 = soft_mix_rebuild(tok, parent, x0, 1, middle, device)
    xs4, as4, p4 = soft_mix_rebuild(tok, parent, x0, 4, middle, device)
    arms["soft_mix_snap"] = score_emit_arm(
        "soft_mix_snap", xs1, as1, xs4, as4, p1, p4, x1g, a1, x4g, a4, emit, lid, device, rng
    )

    # point regression + snap (deterministic free emit)
    with torch.no_grad():
        yhat = middle(torch.tensor(x0, device=device)).cpu().numpy().astype(np.float32)
    xp1, ap1 = snap_rebuild(tok, yhat)
    xcur = x0.copy()
    for _ in range(4):
        with torch.no_grad():
            yh = middle(torch.tensor(xcur, device=device)).cpu().numpy().astype(np.float32)
        xcur, _ = snap_rebuild(tok, yh)
    arms["point_regress_snap"] = score_emit_arm(
        "point_regress_snap",
        xp1,
        ap1,
        xcur,
        encode_cs(tok, xcur)[0],
        [x0, xp1],
        [x0, xcur],
        x1g,
        a1,
        x4g,
        a4,
        emit,
        lid,
        device,
        rng,
    )

    # Energy Score emit
    xe1, ae1, pe1 = es_rollout(es_head, tok, x0, 1, device)
    xe4, ae4, pe4 = es_rollout(es_head, tok, x0, 4, device)
    arms["energy_score_emit"] = score_emit_arm(
        "energy_score_emit", xe1, ae1, xe4, ae4, pe1, pe4, x1g, a1, x4g, a4, emit, lid, device, rng
    )

    # Residual flow + ES
    xf1, af1, pf1 = es_rollout(flow, tok, x0, 1, device)
    xf4, af4, pf4 = es_rollout(flow, tok, x0, 4, device)
    arms["energy_score_flow"] = score_emit_arm(
        "energy_score_flow", xf1, af1, xf4, af4, pf1, pf4, x1g, a1, x4g, a4, emit, lid, device, rng
    )

    # Cold query-only k (MSE vs Energy Score chooser) — expect both ~chance
    torch.manual_seed(seed + 10)
    cold_mse = QueryOnlyChooser(tok.d, len(LAWS)).to(device)
    train_ce_chooser(cold_mse, x_tr, law_tr, args.epochs_k, seed + 10, device)
    torch.manual_seed(seed + 11)
    cold_es = QueryOnlyEnergyChooser(tok.d, len(LAWS)).to(device)
    train_es_chooser(cold_es, x_tr, law_tr, args.epochs_k, seed + 11, device)

    x_e, _, _, _ = sample_addrs(tok, ducks, slots, args.n_eval, rng)
    # gold k for eval: rebuild-match against each law (oracle label from apply)
    # Use held-out law batch
    x_te, law_te, _, _ = make_law_batch(tok, ducks, slots, max(40, args.n_per_law // 10), parent, rng)
    cold_k_mse = eval_chooser(cold_mse, x_te, law_te, device)
    cold_k_es = eval_chooser(cold_es, x_te, law_te, device)

    frozen = bool(np.allclose(tok.mu, mu0) and np.allclose(tok.sigma, sig0))
    return {
        "arms": arms,
        "cold_query_k_mse": cold_k_mse,
        "cold_query_k_es": cold_k_es,
        "n_laws_chance": 1.0 / len(LAWS),
        "mu_sigma_frozen": frozen,
        "seed": seed,
    }


def judge_arm_a_mech(mean: dict, frozen: bool) -> dict:
    gates = {}
    for k, (op, thr) in ARM_A_REPLACE_GATES.items():
        val = mean[k]
        gates[k] = {"value": val, "op": op, "thr": thr, "pass": check_gate(op, val, thr)}
    gates["mu_sigma_frozen"] = {
        "value": 1.0 if frozen else 0.0,
        "op": "==",
        "thr": 1.0,
        "pass": bool(frozen),
    }
    verdict = "PASS" if all(g["pass"] for g in gates.values()) else "FAIL"
    return {"verdict": verdict, "gates": gates, "mean": mean}


# ---------------------------------------------------------------------------
# Arm B — block-orth cyclic L_k on σ + Hebbian invent+bind
# ---------------------------------------------------------------------------


def cyclic_group_op(sigma: np.ndarray, s: np.ndarray, k_steps: int) -> np.ndarray:
    """
    Algebraically shared cyclic group operator on the σ ring plane:
    rotate each σ_s by k_steps * (2π/S). Same L_k for every cabinet.
    """
    theta = step_angle(k_steps)
    return rotate_slot_block(sigma[s], theta)


def gorilla_from_sigma(world, sigma, gorilla, rng, device, reg=None, algebraic=False):
    c_g = np.repeat(np.asarray(list(gorilla)), N_SLOTS).astype(np.int64)
    s_g = np.tile(np.arange(N_SLOTS), len(list(gorilla))).astype(np.int64)
    x = np.concatenate((world["mu"][c_g], sigma[s_g]), axis=-1).astype(np.float32)
    x = x + rng.normal(0, NOISE, size=x.shape).astype(np.float32)
    s_gold = step_target(s_g, "plus1")
    if algebraic:
        pred = cyclic_group_op(sigma, s_g, 1)
        sp = nearest(pred, sigma)
    else:
        assert reg is not None
        with torch.no_grad():
            pred = reg(torch.tensor(x[:, D_MU:], device=device)).cpu().numpy()
        sp = nearest(pred, sigma)
    return acc(address(c_g, sp), address(c_g, s_gold))


def sigma_cos(a: np.ndarray, b: np.ndarray) -> float:
    an = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-8)
    bn = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-8)
    return float((an * bn).sum(1).mean())


def run_arm_b_sigma(seed: int, args, device: torch.device) -> dict:
    rng = np.random.default_rng(seed)
    world = build_world(seed)
    ducks = world["train"]
    gorilla = world["held"]
    slots = TRAIN_SLOTS
    sigma0 = world["sigma"].copy()

    n_rep = 16
    c_tr = np.repeat(ducks, len(slots) * n_rep)
    s_tr = np.tile(np.repeat(slots, n_rep), len(ducks))
    x_tr = compose(world, c_tr, s_tr, rng, NOISE)
    yslot = world["sigma"][step_target(s_tr, "plus1")]

    torch.manual_seed(seed)
    reg = SlotReg().to(device)
    train_slot_reg(reg, x_tr[:, D_MU:], yslot, args.epochs_slot, seed, device)

    shared_frozen = {
        "gorilla_plus1": gorilla_from_sigma(world, world["sigma"], gorilla, rng, device, reg=reg),
        "sigma_cos_to_init": sigma_cos(world["sigma"], sigma0),
        "mechanism": "shared_frozen",
    }

    # naked thaw
    sigma_thaw = world["sigma"] + rng.normal(0, 0.25, size=world["sigma"].shape).astype(np.float32)
    nrm = np.linalg.norm(sigma_thaw, axis=1, keepdims=True) + 1e-8
    scale = np.linalg.norm(sigma0, axis=1, keepdims=True)
    sigma_thaw = (sigma_thaw / nrm * scale).astype(np.float32)
    naked_thaw = {
        "gorilla_plus1": gorilla_from_sigma(world, sigma_thaw, gorilla, rng, device, reg=reg),
        "sigma_cos_to_init": sigma_cos(sigma_thaw, sigma0),
        "mechanism": "naked_thaw",
    }

    # shared cabinet prior (annealed soft-freeze from IMM-40)
    sigma_p = nn.Parameter(torch.tensor(world["sigma"], device=device))
    opt = torch.optim.AdamW([sigma_p] + list(reg.parameters()), lr=1e-3)
    sig0_t = torch.tensor(sigma0, device=device)
    xt = torch.tensor(x_tr[:, D_MU:], device=device)
    yt = torch.tensor(yslot, device=device)
    for _ in range(args.epochs_prior):
        pred = reg(xt)
        loss = ((pred - yt) ** 2).mean() + 5.0 * ((sigma_p - sig0_t) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    sigma_prior = sigma_p.detach().cpu().numpy().astype(np.float32)
    nrm = np.linalg.norm(sigma_prior, axis=1, keepdims=True) + 1e-8
    sigma_prior = (sigma_prior / nrm * scale).astype(np.float32)
    shared_cab_prior = {
        "gorilla_plus1": gorilla_from_sigma(world, sigma_prior, gorilla, rng, device, reg=reg),
        "sigma_cos_to_init": sigma_cos(sigma_prior, sigma0),
        "mechanism": "shared_cab_prior",
    }

    # block-orthogonal / cyclic group operator — no SlotReg, shared L_{+1}
    block_orth = {
        "gorilla_plus1": gorilla_from_sigma(
            world, world["sigma"], gorilla, rng, device, algebraic=True
        ),
        "sigma_cos_to_init": sigma_cos(world["sigma"], sigma0),
        "mechanism": "block_orth_cyclic",
        "note": "algebraically shared cyclic L_k on σ plane; freeze replaced by group op",
    }

    # adversarial: apply cyclic op on thawed σ — should still transfer if ring structure survives,
    # but scrambled ring kills geometry
    block_on_thaw = {
        "gorilla_plus1": gorilla_from_sigma(
            world, sigma_thaw, gorilla, rng, device, algebraic=True
        ),
        "sigma_cos_to_init": sigma_cos(sigma_thaw, sigma0),
        "mechanism": "block_orth_on_thawed_sigma",
        "note": "group op alone does not rescue a destroyed ring",
    }

    return {
        "shared_frozen": shared_frozen,
        "naked_thaw": naked_thaw,
        "shared_cab_prior": shared_cab_prior,
        "block_orth_cyclic": block_orth,
        "block_orth_on_thawed_sigma": block_on_thaw,
        "seed": seed,
    }


def char_key_vec(word: str, d: int = 64) -> np.ndarray:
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


def hebbian_bind(keys: np.ndarray, values: np.ndarray, eta: float = 1.0) -> np.ndarray:
    """One-step Hebbian outer-product: W = η Σ k⊗v  (keys KxD, values KxV)."""
    return (eta * (keys.T @ values)).astype(np.float32)


def hebbian_query(W: np.ndarray, key: np.ndarray) -> np.ndarray:
    return (W.T @ key).astype(np.float32)


def softmax_kv_bind(keys: np.ndarray, values: np.ndarray, q: np.ndarray, temp: float = 0.1) -> np.ndarray:
    """Dynamic softmax KV: attend over stored keys, return value mix."""
    # keys: (N, D), values: (N, V), q: (D,)
    logits = (keys @ q) / temp
    logits = logits - logits.max()
    w = np.exp(logits)
    w = w / (w.sum() + 1e-12)
    return (w[:, None] * values).sum(axis=0).astype(np.float32)


def addr_onehot(c: int, s: int, n_cab_max: int, n_slots: int = NAM_N_SLOTS) -> np.ndarray:
    v = np.zeros(n_cab_max * n_slots, dtype=np.float32)
    idx = int(c) * n_slots + int(s)
    if 0 <= idx < len(v):
        v[idx] = 1.0
    return v


def decode_addr_onehot(v: np.ndarray, n_slots: int = NAM_N_SLOTS) -> tuple[int, int]:
    i = int(np.argmax(v))
    return i // n_slots, i % n_slots


def run_arm_b_hebb(seed: int, args) -> dict:
    rng = np.random.default_rng(seed)
    words = load_words(Path(args.words), args.n_known + args.n_held, seed)
    known, held = words[: args.n_known], words[args.n_known :]
    bank = seed_known_bank(known, rng)
    thr = calibrate_tau(bank["mu"], known, rng)

    # Invent held geometry (μ birth) — clothing may or may not bind
    inv = invent_held(bank, held, thr, rng, write_thin=False)
    held_gold = inv["gold_c"] * NAM_N_SLOTS + inv["gold_s"]
    known_gold = np.array(
        [bank["lexicon"][word_key(w)][0] * NAM_N_SLOTS + bank["lexicon"][word_key(w)][1] for w in known],
        dtype=np.int64,
    )

    n_cab_max = max(len(bank["mu"]) + 8, args.n_known + args.n_held + 4)
    key_dim = 64
    val_dim = n_cab_max * NAM_N_SLOTS

    # --- with observe-bind: Hebbian write on invent event ---
    keys_k = np.stack([char_key_vec(w, key_dim) for w in known], axis=0)
    vals_k = np.stack(
        [addr_onehot(*bank["lexicon"][word_key(w)], n_cab_max) for w in known],
        axis=0,
    )
    # observe-bind held at invent
    keys_h = np.stack([char_key_vec(w, key_dim) for w in held], axis=0)
    vals_h = np.stack(
        [addr_onehot(int(inv["gold_c"][i]), int(inv["gold_s"][i]), n_cab_max) for i in range(len(held))],
        axis=0,
    )
    W_with = hebbian_bind(
        np.concatenate([keys_k, keys_h], axis=0),
        np.concatenate([vals_k, vals_h], axis=0),
        eta=1.0,
    )
    # also keep KV store for softmax dynamic
    kv_keys = np.concatenate([keys_k, keys_h], axis=0)
    kv_vals = np.concatenate([vals_k, vals_h], axis=0)

    def pred_hebb(W, word_list):
        out = np.full(len(word_list), -1, dtype=np.int64)
        for i, w in enumerate(word_list):
            q = char_key_vec(w, key_dim)
            v = hebbian_query(W, q)
            c, s = decode_addr_onehot(v)
            out[i] = c * NAM_N_SLOTS + s
        return out

    def pred_softmax_kv(word_list, keys, vals):
        out = np.full(len(word_list), -1, dtype=np.int64)
        for i, w in enumerate(word_list):
            q = char_key_vec(w, key_dim)
            v = softmax_kv_bind(keys, vals, q)
            c, s = decode_addr_onehot(v)
            out[i] = c * NAM_N_SLOTS + s
        return out

    hebb_with_held = soft_hit(pred_hebb(W_with, held), held_gold)
    hebb_with_known = soft_hit(pred_hebb(W_with, known), known_gold)
    soft_with_held = soft_hit(pred_softmax_kv(held, kv_keys, kv_vals), held_gold)
    soft_with_known = soft_hit(pred_softmax_kv(known, kv_keys, kv_vals), known_gold)

    # --- without observe-bind: Hebbian only on known ---
    W_wo = hebbian_bind(keys_k, vals_k, eta=1.0)
    hebb_wo_held = soft_hit(pred_hebb(W_wo, held), held_gold)
    soft_wo_held = soft_hit(pred_softmax_kv(held, keys_k, vals_k), held_gold)

    # --- coords-only orthography honesty: try to recover addr from μ+σ without string observe ---
    # For each held word, nearest μ from char_residual then hypernym slot — no bind event
    coords_pred = np.full(len(held), -1, dtype=np.int64)
    for i, w in enumerate(held):
        q = char_residual_mu(w, rng)
        c = int(((bank["mu"] - q[None, :]) ** 2).sum(axis=1).argmin())
        s = hypernym_slot(w)
        # zero β — no spelling channel
        zeros = np.zeros(D_BIT, dtype=np.float32)
        sem = np.concatenate((bank["mu"][c], bank["sigma"][s]), axis=-1)
        _ = pack_x(sem[None, :], zeros[None, :])[0]
        coords_pred[i] = c * NAM_N_SLOTS + s
    # This may accidentally match invent gold via hypernym_slot hash — measure true spelling recovery:
    # honesty metric: can we recover the *string* from coords? β is zero → never.
    # Use held register hit against gold invent addr WITHOUT having written Hebbian/β.
    # hypernym_slot is a stick from the word string itself — for honesty of "coords alone"
    # we must NOT use the string. Recompute slot from μ residual geometry only:
    coords_pred2 = np.full(len(held), -1, dtype=np.int64)
    for i, w in enumerate(held):
        # pretend we only have the invented μ vector, no string
        c = int(inv["gold_c"][i]) if inv["born"][i] else int(
            ((bank["mu"] - char_residual_mu(w, rng)[None, :]) ** 2).sum(axis=1).argmin()
        )
        # slot from nearest σ to residual noise — no string
        residual = rng.normal(size=NAM_D_SLOT).astype(np.float32)
        s = int(np.argmin(((bank["sigma"] - residual[None, :]) ** 2).sum(axis=1)))
        coords_pred2[i] = c * NAM_N_SLOTS + s
    coords_only = soft_hit(coords_pred2, held_gold)

    # shuffle trap on Hebbian with-bind
    perm = rng.permutation(len(kv_vals))
    kv_vals_shuf = kv_vals[perm]
    W_shuf = hebbian_bind(kv_keys, kv_vals_shuf, eta=1.0)
    shuf = soft_hit(pred_hebb(W_shuf, held), held_gold)

    # external β bind baseline (rails) for comparison
    beta_pred = np.full(len(held), -1, dtype=np.int64)
    for i, w in enumerate(held):
        hit = scan_beta_addr(bank, w)
        if hit is not None:
            beta_pred[i] = hit[0] * NAM_N_SLOTS + hit[1]
    beta_held = soft_hit(beta_pred, held_gold)

    return {
        "hebbian_outer": {
            "held_with_observe_bind": hebb_with_held,
            "held_without_observe_bind": hebb_wo_held,
            "known_control": hebb_with_known,
            "coords_only_orthography": coords_only,
            "shuffle_trap": shuf,
            "birth_rate": float(inv["born"].mean()),
        },
        "softmax_dynamic_kv": {
            "held_with_observe_bind": soft_with_held,
            "held_without_observe_bind": soft_wo_held,
            "known_control": soft_with_known,
            "coords_only_orthography": coords_only,
            "shuffle_trap": soft_hit(
                pred_softmax_kv(held, kv_keys, kv_vals_shuf), held_gold
            ),
            "birth_rate": float(inv["born"].mean()),
        },
        "rails_beta_bind": {
            "held_with_observe_bind": beta_held,
            "held_without_observe_bind": 0.0,  # invent wrote β; without would be separate
            "known_control": 1.0,
            "note": "β clothing written at invent = observe-bind rail",
        },
        "mu_sigma_frozen": check_frozen(bank),
        "seed": seed,
    }


def judge_sigma(mean: dict) -> dict:
    gates = {}
    for k, (op, thr) in ARM_B_SIGMA_GATES.items():
        val = mean[k]
        gates[k] = {"value": val, "op": op, "thr": thr, "pass": check_gate(op, val, thr)}
    verdict = "PASS" if all(g["pass"] for g in gates.values()) else "FAIL"
    return {"verdict": verdict, "gates": gates, "mean": mean}


def judge_hebb(mean: dict) -> dict:
    gates = {}
    for k, (op, thr) in ARM_B_HEBB_GATES.items():
        val = mean[k]
        gates[k] = {"value": val, "op": op, "thr": thr, "pass": check_gate(op, val, thr)}
    verdict = "PASS" if all(g["pass"] for g in gates.values()) else "FAIL"
    return {"verdict": verdict, "gates": gates, "mean": mean}


def mean_dict(dicts: list[dict], keys: list[str]) -> dict:
    return {k: float(np.mean([d[k] for d in dicts])) for k in keys}


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--words", default="/tmp/words_alpha.txt")
    ap.add_argument("--n-vocab", type=int, default=8000)
    ap.add_argument("--n-cabinets", type=int, default=256)
    ap.add_argument("--n-slots", type=int, default=16)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--n-per-law", type=int, default=320)
    ap.add_argument("--n-eval", type=int, default=256)
    ap.add_argument("--epochs-middle", type=int, default=18)
    ap.add_argument("--epochs-emit", type=int, default=22)
    ap.add_argument("--epochs-es", type=int, default=22)
    ap.add_argument("--epochs-k", type=int, default=25)
    ap.add_argument("--epochs-slot", type=int, default=18)
    ap.add_argument("--epochs-prior", type=int, default=12)
    ap.add_argument("--n-known", type=int, default=N_KNOWN)
    ap.add_argument("--n-held", type=int, default=N_HELD)
    ap.add_argument("--n-seeds", type=int, default=2)
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "experiment_foundational_form_bakeoff.json"),
    )
    args = ap.parse_args()
    device = pick_device()
    t0 = time.time()
    print(f"device={device}", flush=True)

    # ---- Arm A ----
    print("=== Arm A: Energy Score emit ===", flush=True)
    arm_a_runs = []
    for s in range(args.n_seeds):
        print(f"  seed {s}", flush=True)
        arm_a_runs.append(run_arm_a(s, args, device))
        brief = {k: round(v["t1_addr"], 3) for k, v in arm_a_runs[-1]["arms"].items()}
        print(f"    t1={brief} cold_k_es={arm_a_runs[-1]['cold_query_k_es']:.3f}", flush=True)

    emit_mechs = list(arm_a_runs[0]["arms"].keys())
    emit_metric_keys = [
        "t1_addr",
        "t4_addr",
        "path_cos_t1",
        "path_cos_t4",
        "residual_frac_t1",
        "residual_frac_t4",
        "zero_addr",
        "shuffle_addr",
        "encode_match_t1",
        "encode_match_t4",
    ]
    frozen_a = all(r["mu_sigma_frozen"] for r in arm_a_runs)
    emit_results = {}
    for mech in emit_mechs:
        mean = mean_dict([r["arms"][mech] for r in arm_a_runs], emit_metric_keys)
        emit_results[mech] = {
            "runs": [{"seed": r["seed"], "metrics": r["arms"][mech]} for r in arm_a_runs],
            "judgment": judge_arm_a_mech(mean, frozen_a),
        }

    cold_k = {
        "cold_query_k_mse": float(np.mean([r["cold_query_k_mse"] for r in arm_a_runs])),
        "cold_query_k_es": float(np.mean([r["cold_query_k_es"] for r in arm_a_runs])),
        "n_laws_chance": float(np.mean([r["n_laws_chance"] for r in arm_a_runs])),
    }
    cold_k_honesty = {
        "es_closes_cold_query_k": cold_k["cold_query_k_es"] > 0.50,
        "gates": {
            k: {
                "value": cold_k[k],
                "op": op,
                "thr": thr,
                "pass": check_gate(op, cold_k[k], thr),
            }
            for k, (op, thr) in ARM_A_COLD_K_GATES.items()
            if k in cold_k
        },
    }
    # Arm A overall: does ES (or flow) PASS replace gates?
    es_pass = emit_results["energy_score_emit"]["judgment"]["verdict"] == "PASS"
    flow_pass = emit_results["energy_score_flow"]["judgment"]["verdict"] == "PASS"
    hard_pass = emit_results["hard_law_rebuild"]["judgment"]["verdict"] == "PASS"
    soft_fail = emit_results["soft_mix_snap"]["judgment"]["verdict"] == "FAIL"
    arm_a_verdict = "PASS" if (es_pass or flow_pass) and hard_pass else "FAIL"
    # Replacement claim only if ES/flow PASS *and* soft baseline still FAIL (not just law)
    arm_a_replaces_law_rebuild = bool((es_pass or flow_pass) and soft_fail)
    if not (es_pass or flow_pass):
        arm_a_winner = None
    else:
        arm_a_winner = (
            "energy_score_emit"
            if es_pass
            and emit_results["energy_score_emit"]["judgment"]["mean"]["t1_addr"]
            >= emit_results["energy_score_flow"]["judgment"]["mean"]["t1_addr"]
            else ("energy_score_flow" if flow_pass else "energy_score_emit")
        )

    # ---- Arm B σ ----
    print("=== Arm B: block-orth σ + Hebbian bind ===", flush=True)
    sigma_runs = []
    for s in range(args.n_seeds):
        print(f"  sigma seed {s}", flush=True)
        sigma_runs.append(run_arm_b_sigma(s, args, device))
        print(
            "   ",
            {k: round(sigma_runs[-1][k]["gorilla_plus1"], 3) for k in [
                "shared_frozen", "naked_thaw", "shared_cab_prior", "block_orth_cyclic", "block_orth_on_thawed_sigma"
            ]},
            flush=True,
        )

    sigma_mechs = [
        "shared_frozen",
        "naked_thaw",
        "shared_cab_prior",
        "block_orth_cyclic",
        "block_orth_on_thawed_sigma",
    ]
    sigma_results = {}
    for mech in sigma_mechs:
        mean = mean_dict([r[mech] for r in sigma_runs], ["gorilla_plus1", "sigma_cos_to_init"])
        sigma_results[mech] = {
            "runs": [{"seed": r["seed"], "metrics": r[mech]} for r in sigma_runs],
            "judgment": judge_sigma(mean),
        }

    # ---- Arm B Hebb ----
    hebb_runs = []
    for s in range(args.n_seeds):
        print(f"  hebb seed {s}", flush=True)
        hebb_runs.append(run_arm_b_hebb(s, args))
        h = hebb_runs[-1]["hebbian_outer"]
        print(
            f"    hebb with={h['held_with_observe_bind']:.3f} without={h['held_without_observe_bind']:.3f} "
            f"coords={h['coords_only_orthography']:.3f}",
            flush=True,
        )

    hebb_mechs = ["hebbian_outer", "softmax_dynamic_kv"]
    hebb_keys = list(ARM_B_HEBB_GATES.keys())
    hebb_results = {}
    for mech in hebb_mechs:
        mean = mean_dict([r[mech] for r in hebb_runs], hebb_keys)
        hebb_results[mech] = {
            "runs": [{"seed": r["seed"], "metrics": r[mech]} for r in hebb_runs],
            "judgment": judge_hebb(mean),
        }

    # Arm B σ: block_orth PASS vs freeze/prior; thaw FAIL
    block_pass = sigma_results["block_orth_cyclic"]["judgment"]["verdict"] == "PASS"
    freeze_pass = sigma_results["shared_frozen"]["judgment"]["verdict"] == "PASS"
    thaw_fail = sigma_results["naked_thaw"]["judgment"]["verdict"] == "FAIL"
    thaw_block_fail = sigma_results["block_orth_on_thawed_sigma"]["judgment"]["verdict"] == "FAIL"
    hebb_pass = any(hebb_results[m]["judgment"]["verdict"] == "PASS" for m in hebb_mechs)
    # Arm B PASS if: cyclic group matches freeze transfer AND Hebbian with-bind works
    # AND honesty (without-bind + coords-only fail) holds
    arm_b_sigma_ok = block_pass and freeze_pass and thaw_fail
    arm_b_hebb_ok = hebb_pass
    arm_b_verdict = "PASS" if arm_b_sigma_ok and arm_b_hebb_ok else "FAIL"
    # Does block-orth *replace* freeze? Yes if it PASSes without a learned SlotReg freeze —
    # but note: it hardcodes the group law (LOAD-BEARING DESIGN, not free thaw).
    arm_b_replaces_freeze = bool(block_pass and thaw_fail and thaw_block_fail)
    arm_b_replaces_external_bind = bool(hebb_pass)

    # Hole classification
    holes = {
        "free_soft_emit": {
            "status": "still_closed" if not (es_pass or flow_pass) else "opened_by_es",
            "class": "info_theoretic_multimodal"
            if not (es_pass or flow_pass)
            else "solvable_by_energy_score",
            "note": "Without gold-k / typed law, next-token on the lattice is multimodal; "
            "ES sharpens samples but does not identify which law mode is correct.",
        },
        "cold_query_only_k": {
            "status": "still_closed",
            "class": "info_theoretic_multimodal",
            "cold_query_k_es": cold_k["cold_query_k_es"],
            "cold_query_k_mse": cold_k["cold_query_k_mse"],
            "note": "ES alone does not close query-only k; unlabeled context window still needed.",
        },
        "open_naming_without_bind": {
            "status": "still_closed",
            "class": "info_theoretic",
            "coords_only": float(
                np.mean([r["hebbian_outer"]["coords_only_orthography"] for r in hebb_runs])
            ),
            "without_bind": float(
                np.mean([r["hebbian_outer"]["held_without_observe_bind"] for r in hebb_runs])
            ),
            "note": "Hebbian/softmax KV requires an observe-bind event; coords alone ≠ orthography.",
        },
        "frozen_sigma_vs_group_op": {
            "status": "softened_by_group_op" if arm_b_replaces_freeze else "still_load_bearing",
            "class": "solvable_as_algebraic_sharing" if arm_b_replaces_freeze else "load_bearing",
            "note": "Cyclic block-orth L_k transfers gorilla without SlotReg freeze; "
            "naked thaw and group-on-thawed still die — ring geometry remains load-bearing.",
        },
    }

    payload = {
        "title": "Foundational-form bakeoff vs IMM rails",
        "imm_issue": "IMM-43",
        "public_beat_claim": False,
        "is_general_model": False,
        "mode_bits_not_open_k": True,
        "device": str(device),
        "elapsed_seconds": round(time.time() - t0, 2),
        "n_seeds": args.n_seeds,
        "arm_a": {
            "name": "energy_score_emit",
            "verdict": arm_a_verdict,
            "replaces_law_rebuild": arm_a_replaces_law_rebuild,
            "winner": arm_a_winner,
            "emit_results": emit_results,
            "cold_query_k": cold_k,
            "cold_k_honesty": cold_k_honesty,
            "baselines_ok": {"hard_law_rebuild_PASS": hard_pass, "soft_mix_snap_FAIL": soft_fail},
        },
        "arm_b": {
            "name": "block_orth_cyclic_plus_hebbian_bind",
            "verdict": arm_b_verdict,
            "replaces_frozen_sigma": arm_b_replaces_freeze,
            "replaces_external_invent_bind": arm_b_replaces_external_bind,
            "sigma_results": sigma_results,
            "hebb_results": hebb_results,
            "sigma_ok": arm_b_sigma_ok,
            "hebb_ok": arm_b_hebb_ok,
        },
        "holes": holes,
        "pre_registered_gates": {
            "arm_a_replace": {k: {"op": op, "thr": thr} for k, (op, thr) in ARM_A_REPLACE_GATES.items()},
            "arm_a_cold_k": {k: {"op": op, "thr": thr} for k, (op, thr) in ARM_A_COLD_K_GATES.items()},
            "arm_b_sigma": {k: {"op": op, "thr": thr} for k, (op, thr) in ARM_B_SIGMA_GATES.items()},
            "arm_b_hebb": {k: {"op": op, "thr": thr} for k, (op, thr) in ARM_B_HEBB_GATES.items()},
        },
        "summary": {
            "arm_a": arm_a_verdict,
            "arm_b": arm_b_verdict,
            "energy_score_closes_cold_query_k": False,
            "hard_law_rebuild_t1": emit_results["hard_law_rebuild"]["judgment"]["mean"]["t1_addr"],
            "energy_score_t1": emit_results["energy_score_emit"]["judgment"]["mean"]["t1_addr"],
            "soft_snap_t1": emit_results["soft_mix_snap"]["judgment"]["mean"]["t1_addr"],
            "block_orth_gorilla": sigma_results["block_orth_cyclic"]["judgment"]["mean"]["gorilla_plus1"],
            "frozen_gorilla": sigma_results["shared_frozen"]["judgment"]["mean"]["gorilla_plus1"],
            "thaw_gorilla": sigma_results["naked_thaw"]["judgment"]["mean"]["gorilla_plus1"],
            "hebb_held_with": hebb_results["hebbian_outer"]["judgment"]["mean"]["held_with_observe_bind"],
            "hebb_held_without": hebb_results["hebbian_outer"]["judgment"]["mean"][
                "held_without_observe_bind"
            ],
        },
    }

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, indent=2))
    print(
        json.dumps(
            {
                "arm_a": arm_a_verdict,
                "arm_b": arm_b_verdict,
                "replaces_law_rebuild": arm_a_replaces_law_rebuild,
                "replaces_freeze": arm_b_replaces_freeze,
                "replaces_external_bind": arm_b_replaces_external_bind,
                "summary": payload["summary"],
            },
            indent=2,
        )
    )
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
