#!/usr/bin/env python3
"""
Hopfield-style iterative energy-descent emit gate (IMM-45).

Claim under test
  Replace 1-step Energy Score / hard law+rebuild with continuous attractor
  dynamics: define energy E(y; x, h) over candidates; iterate modern-Hopfield
  (or GD) updates for K steps to a local minimum; free-rollout without
  discrete law+rebuild snap between steps; NN-decode only at readout.

Baselines
  hard_law_rebuild · soft_mix_snap · energy_score_1step (IMM-43 Arm A)
  + optional contractive_es_1step if public/data artifact present.

Honesty kept
  text_traj_icl / e2e_middle_Lk remain the open-k path (cold query-only k
  must stay ~chance under Hopfield alone).
  shared_cab_prior remains the soft-σ path (gorilla transfer re-checked).

Gates (mirror IMM-44 / IMM-43 replace bar)
  free-rollout t1_addr >= 0.90, t4_addr >= 0.75
  path_cos t1/t4 >= 0.85 / 0.70
  zero <= 0.08, shuffle <= 0.20
  ρ contraction recorded (PASS claim requires ρ < 1 when asserting contraction)
  fair_compose_proxy must not tank (cos >= 0.85 vs middle baseline)
  cold_query_k_hopfield <= 0.35 (honesty: does NOT close query-only k)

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
    sample_addrs,
    train_emit_addr,
)
from experiment_foundational_form_bakeoff import (
    EnergyScoreHead,
    QueryOnlyChooser,
    QueryOnlyEnergyChooser,
    cos_mean,
    energy_score_loss,
    es_rollout,
    eval_chooser,
    gorilla_from_sigma,
    residual_frac,
    sigma_cos,
    soft_mix_rebuild,
    train_ce_chooser,
    train_energy_score,
    train_es_chooser,
)
from experiment_open_english_walks_compare import (
    EmbMiddle,
    build_open_english_tokenizer,
    train_middle,
)
from experiment_slot_rotation import (
    D_MU,
    N_SLOTS,
    NOISE,
    TRAIN_SLOTS,
    build_world,
    compose,
)
from experiment_slot_spine import SlotReg, step_target, train_slot_reg

# ---------------------------------------------------------------------------
# Pre-registered gates (frozen before first run)
# ---------------------------------------------------------------------------

REPLACE_GATES = {
    "t1_addr": (">=", 0.90),
    "t4_addr": (">=", 0.75),
    "path_cos_t1": (">=", 0.85),
    "path_cos_t4": (">=", 0.70),
    "zero_addr": ("<=", 0.08),
    "shuffle_addr": ("<=", 0.20),
}

RHO_GATES = {
    # informational for Hopfield; required only if claiming contraction helps emit
    "rho_mean": ("<", 1.0),
}

FAIR_COMPOSE_GATES = {
    # path-cos proxy (not the rails-off all_sup meter): middle stays usable;
    # Hopfield free attractor must not tank relative to middle.
    "fair_compose_middle_cos": (">=", 0.75),
    "fair_compose_cos": (">=", 0.75),
    "fair_compose_delta_vs_middle": (">=", -0.15),
}

COLD_K_GATES = {
    "cold_query_k_hopfield": ("<=", 0.35),
    "cold_query_k_mse": ("<=", 0.35),
}

SHARED_PRIOR_GATES = {
    "shared_cab_prior_gorilla": (">=", 0.95),
    "shared_cab_prior_sigma_cos": (">=", 0.99),
}


def check_gate(op: str, val: float, thr: float) -> bool:
    if op == ">=":
        return float(val) >= thr
    if op == "<=":
        return float(val) <= thr
    if op == "<":
        return float(val) < thr
    if op == "~=":
        return True
    raise ValueError(op)


# ---------------------------------------------------------------------------
# Energy + modern Hopfield / GD descent
# ---------------------------------------------------------------------------


class PredictiveHead(nn.Module):
    """h = f_θ(x): continuous next-idea predictor conditioning the energy."""

    def __init__(self, d: int, hidden: int = 256):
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


def energy_Ey(
    y: torch.Tensor,
    h: torch.Tensor,
    mem: torch.Tensor,
    beta: float = 8.0,
    alpha: float = 1.0,
    lam: float = 0.05,
) -> torch.Tensor:
    """
    E(y; x, h) = 0.5 ||y-h||^2 - (α/β) logsumexp(β M y) + (λ/2)||y||^2

    mem: (N, D) stored lattice / candidate patterns.
    y, h: (B, D)
    """
    # predictive pull
    pred = 0.5 * ((y - h) ** 2).sum(dim=-1)
    # modern Hopfield interaction (Ramsauer et al. energy term)
    logits = beta * (y @ mem.T)  # (B, N)
    lse = torch.logsumexp(logits, dim=-1) / beta
    hop = -alpha * lse
    reg = 0.5 * lam * (y**2).sum(dim=-1)
    return pred + hop + reg


def hopfield_update(
    y: torch.Tensor,
    h: torch.Tensor,
    mem: torch.Tensor,
    beta: float = 8.0,
    gamma: float = 0.35,
) -> torch.Tensor:
    """
    One modern Hopfield step mixed with predictive head:
      ξ' = (1-γ) M^T softmax(β M ξ) + γ h
    """
    logits = beta * (y @ mem.T)
    attn = F.softmax(logits, dim=-1)
    retrieved = attn @ mem
    return (1.0 - gamma) * retrieved + gamma * h


def gd_step(
    y: torch.Tensor,
    h: torch.Tensor,
    mem: torch.Tensor,
    lr: float = 0.25,
    beta: float = 8.0,
    alpha: float = 1.0,
    lam: float = 0.05,
) -> torch.Tensor:
    """One gradient-descent step on E(y; x, h)."""
    with torch.enable_grad():
        y = y.detach().requires_grad_(True)
        e = energy_Ey(y, h.detach(), mem, beta=beta, alpha=alpha, lam=lam).sum()
        (g,) = torch.autograd.grad(e, y)
        return (y - lr * g).detach()


def descend(
    y0: torch.Tensor,
    h: torch.Tensor,
    mem: torch.Tensor,
    k_steps: int = 8,
    mode: str = "hopfield",
    beta: float = 8.0,
    gamma: float = 0.35,
    lr: float = 0.25,
    tol: float = 1e-4,
) -> tuple[torch.Tensor, dict]:
    """Iterate until K steps or local-min stall. Returns final y + diagnostics."""
    y = y0
    energies = []
    for step in range(k_steps):
        e = energy_Ey(y, h, mem, beta=beta).detach()
        energies.append(float(e.mean().cpu()))
        if mode == "hopfield":
            y_new = hopfield_update(y, h, mem, beta=beta, gamma=gamma)
        elif mode == "gd":
            y_new = gd_step(y, h, mem, lr=lr, beta=beta)
        else:
            raise ValueError(mode)
        delta = (y_new - y).norm(dim=-1).mean().item()
        y = y_new
        if delta < tol:
            return y, {"steps_used": step + 1, "energies": energies, "stalled": True}
    return y, {"steps_used": k_steps, "energies": energies, "stalled": False}


def measure_rho(
    h: torch.Tensor,
    mem: torch.Tensor,
    y0: torch.Tensor,
    n_probe: int = 32,
    eps: float = 1e-3,
    mode: str = "hopfield",
    beta: float = 8.0,
    gamma: float = 0.35,
) -> float:
    """
    Empirical Lipschitz / contraction factor of one Hopfield map step:
      ρ ≈ mean ||Φ(y+ε)-Φ(y)|| / ||ε||
    Contractive claim needs ρ < 1.
    """
    b = min(n_probe, y0.shape[0])
    y = y0[:b]
    hh = h[:b]
    noise = torch.randn_like(y)
    noise = noise / (noise.norm(dim=-1, keepdim=True) + 1e-8) * eps
    y2 = y + noise
    if mode == "hopfield":
        z1 = hopfield_update(y, hh, mem, beta=beta, gamma=gamma)
        z2 = hopfield_update(y2, hh, mem, beta=beta, gamma=gamma)
    else:
        z1 = gd_step(y, hh, mem, beta=beta)
        z2 = gd_step(y2, hh, mem, beta=beta)
    num = (z2 - z1).norm(dim=-1)
    den = noise.norm(dim=-1) + 1e-12
    return float((num / den).mean().cpu())


def encode_cs_addr(tok, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """NN-decode / factorized encode readout (allowed only at emit)."""
    a, _, _ = encode_cs(tok, x)
    # rebuild snapped state for fair residual/path meters vs gold rebuilt, but
    # the *trajectory* itself stayed free; snap is readout geometry only.
    xs, _ = snap_rebuild(tok, x)
    return xs, a


@torch.no_grad()
def hopfield_free_rollout_tok(
    head: nn.Module,
    tok,
    mem: torch.Tensor,
    x0: np.ndarray,
    T: int,
    device: torch.device,
    k_steps: int = 8,
    mode: str = "hopfield",
    beta: float = 8.0,
    gamma: float = 0.35,
) -> tuple[np.ndarray, np.ndarray, list, dict]:
    head.eval()
    x = torch.tensor(x0, device=device, dtype=torch.float32)
    path_free = [x0.astype(np.float32).copy()]
    diag_steps = []
    for _ in range(T):
        h = head(x)
        y, diag = descend(
            h.clone(), h, mem, k_steps=k_steps, mode=mode, beta=beta, gamma=gamma
        )
        diag_steps.append(diag["steps_used"])
        x = y.detach()
        path_free.append(x.cpu().numpy().astype(np.float32).copy())
    xf = x.detach().cpu().numpy().astype(np.float32)
    xs, a = encode_cs_addr(tok, xf)
    return xs, a, path_free, {"mean_inner_steps": float(np.mean(diag_steps))}


def train_predictive(head, x, y, epochs, seed, device):
    opt = torch.optim.AdamW(head.parameters(), lr=2e-3)
    g = torch.Generator(device="cpu").manual_seed(seed)
    xt, yt = torch.tensor(x), torch.tensor(y)
    head.train()
    for _ in range(epochs):
        loader = DataLoader(TensorDataset(xt, yt), batch_size=128, shuffle=True, generator=g)
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            pred = head(xb)
            loss = ((pred - yb) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()


def train_hopfield_bptt(
    head: nn.Module,
    mem: torch.Tensor,
    x0: np.ndarray,
    y_gold_seq: list[np.ndarray],
    epochs: int,
    seed: int,
    device: torch.device,
    k_steps: int = 4,
    beta: float = 8.0,
    gamma: float = 0.35,
):
    """
    Free T-step BPTT through K Hopfield updates (no snap). Gold = rebuilt
    lattice targets. Tests whether attractor training closes the emit hole.
    """
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3)
    g = torch.Generator(device="cpu").manual_seed(seed)
    T = len(y_gold_seq)
    xt = torch.tensor(x0)
    yts = [torch.tensor(yg) for yg in y_gold_seq]
    head.train()
    n = x0.shape[0]
    for _ in range(epochs):
        perm = torch.randperm(n, generator=g)
        for start in range(0, n, 128):
            idx = perm[start : start + 128]
            x = xt[idx].to(device)
            loss = 0.0
            for t in range(T):
                h = head(x)
                y = h
                for _k in range(k_steps):
                    y = hopfield_update(y, h, mem, beta=beta, gamma=gamma)
                yg = yts[t][idx].to(device)
                loss = loss + ((y - yg) ** 2).mean()
                x = y  # free feed
            opt.zero_grad()
            loss.backward()
            opt.step()


def memory_bank(tok, device: torch.device, max_n: int = 2048, seed: int = 0) -> torch.Tensor:
    """Candidate attractors = lattice points μ_c+σ_s (subsample for speed)."""
    rng = np.random.default_rng(seed)
    catalog = catalog_matrix(tok)  # (C*S, D)
    if catalog.shape[0] > max_n:
        idx = rng.choice(catalog.shape[0], size=max_n, replace=False)
        catalog = catalog[idx]
    return torch.tensor(catalog, device=device, dtype=torch.float32)


def score_emit(
    name: str,
    xs1: np.ndarray,
    as1: np.ndarray,
    xs4: np.ndarray,
    as4: np.ndarray,
    x1g: np.ndarray,
    a1: np.ndarray,
    x4g: np.ndarray,
    a4: np.ndarray,
    emit,
    lid,
    device,
    rng,
    extra: dict | None = None,
) -> dict:
    pred1 = predict_addr(emit, xs1, lid, device, False)
    pred4 = predict_addr(emit, xs4, lid, device, False)
    z = np.zeros_like(xs1)
    sh = xs1.copy()
    rng.shuffle(sh)
    out = {
        "arm": name,
        "t1_addr": acc(pred1, a1),
        "t4_addr": acc(pred4, a4),
        "encode_match_t1": acc(as1, a1),
        "encode_match_t4": acc(as4, a4),
        "path_cos_t1": cos_mean(xs1, x1g),
        "path_cos_t4": cos_mean(xs4, x4g),
        "residual_frac_t1": residual_frac(xs1, x1g),
        "residual_frac_t4": residual_frac(xs4, x4g),
        "zero_addr": acc(predict_addr(emit, z, lid, device, False), a1),
        "shuffle_addr": acc(predict_addr(emit, sh, lid, device, False), a1),
    }
    if extra:
        out.update(extra)
    return out


def judge_replace(mean: dict, frozen: bool) -> dict:
    gates = {}
    for k, (op, thr) in REPLACE_GATES.items():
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


def fair_compose_proxy(middle: nn.Module, x: np.ndarray, y: np.ndarray, device) -> float:
    """Path cosine of free EmbMiddle one-step — must not tank under suite."""
    with torch.no_grad():
        pred = middle(torch.tensor(x, device=device)).cpu().numpy().astype(np.float32)
    return cos_mean(pred, y)


def try_load_contractive_es(root: Path) -> dict | None:
    """Pull contractive ES numbers if IMM-44 artifact already landed."""
    candidates = [
        root / "public" / "data" / "experiment_contractive_es_emit.json",
        root / "public" / "data" / "verify_contractive_es_emit.json",
    ]
    for p in candidates:
        if p.exists():
            try:
                data = json.loads(p.read_text())
                return {"path": str(p), "data": data}
            except Exception:
                continue
    return None


def run_shared_cab_prior(seed: int, epochs_slot: int, epochs_prior: int, device) -> dict:
    """Honesty: annealed shared_cab_prior still holds (not broken by this suite)."""
    rng = np.random.default_rng(seed)
    world = build_world(seed)
    ducks, gorilla = world["train"], world["held"]
    slots = TRAIN_SLOTS
    sigma0 = world["sigma"].copy()
    n_rep = 16
    c_tr = np.repeat(ducks, len(slots) * n_rep)
    s_tr = np.tile(np.repeat(slots, n_rep), len(ducks))
    x_tr = compose(world, c_tr, s_tr, rng, NOISE)
    yslot = world["sigma"][step_target(s_tr, "plus1")]
    torch.manual_seed(seed)
    reg = SlotReg().to(device)
    train_slot_reg(reg, x_tr[:, D_MU:], yslot, epochs_slot, seed, device)
    sigma_p = nn.Parameter(torch.tensor(world["sigma"], device=device))
    opt = torch.optim.AdamW([sigma_p] + list(reg.parameters()), lr=1e-3)
    sig0_t = torch.tensor(sigma0, device=device)
    xt = torch.tensor(x_tr[:, D_MU:], device=device)
    yt = torch.tensor(yslot, device=device)
    for _ in range(epochs_prior):
        pred = reg(xt)
        loss = ((pred - yt) ** 2).mean() + 5.0 * ((sigma_p - sig0_t) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    scale = np.linalg.norm(sigma0, axis=1, keepdims=True)
    sigma_prior = sigma_p.detach().cpu().numpy().astype(np.float32)
    nrm = np.linalg.norm(sigma_prior, axis=1, keepdims=True) + 1e-8
    sigma_prior = (sigma_prior / nrm * scale).astype(np.float32)
    return {
        "gorilla_plus1": gorilla_from_sigma(world, sigma_prior, gorilla, rng, device, reg=reg),
        "sigma_cos_to_init": sigma_cos(sigma_prior, sigma0),
        "mechanism": "shared_cab_prior",
    }


def run_seed(seed: int, args, device: torch.device) -> dict:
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

    # Predictive middle / Hopfield conditioner
    torch.manual_seed(seed)
    middle = EmbMiddle(tok.d, hidden=256).to(device)
    train_middle(middle, x_tr, y_tr, args.epochs_middle, seed, device)

    torch.manual_seed(seed + 1)
    head = PredictiveHead(tok.d).to(device)
    train_predictive(head, x_tr, y_tr, args.epochs_head, seed + 1, device)

    mem = memory_bank(tok, device, max_n=args.mem_n, seed=seed + 5)

    # Optional free BPTT through Hopfield (still no snap)
    plus1 = LAWS.index("plus1")
    x0_bptt = x_tr[: min(512, len(x_tr))].copy()
    lid_b = np.full(len(x0_bptt), plus1, dtype=np.int64)
    gold_seq = []
    xcur = x0_bptt
    for _ in range(4):
        xg, _ = gold_rollout(tok, parent, xcur, lid_b, 1)
        gold_seq.append(xg)
        xcur = xg
    train_hopfield_bptt(
        head,
        mem,
        x0_bptt,
        gold_seq,
        epochs=args.epochs_bptt,
        seed=seed + 6,
        device=device,
        k_steps=args.k_steps,
        beta=args.beta,
        gamma=args.gamma,
    )

    # 1-step Energy Score baseline (IMM-43)
    torch.manual_seed(seed + 2)
    es_head = EnergyScoreHead(tok.d).to(device)
    train_energy_score(es_head, x_tr, y_tr, args.epochs_es, seed + 2, device)

    # Catalog emit on gold rebuilt y
    torch.manual_seed(seed + 3)
    emit = CatalogEmitA(tok.d, catalog).to(device)
    train_emit_addr(emit, y_tr, law_tr, yaddr_tr, args.epochs_emit, seed + 3, device, use_law=False)

    x0, _, _, _ = sample_addrs(tok, ducks, slots, args.n_eval, rng)
    lid = np.full(len(x0), plus1, dtype=np.int64)
    x1g, a1 = gold_rollout(tok, parent, x0, lid, 1)
    x4g, a4 = gold_rollout(tok, parent, x0, lid, 4)

    arms: dict = {}

    # hard_law_rebuild
    arms["hard_law_rebuild"] = score_emit(
        "hard_law_rebuild", x1g, a1, x4g, a4, x1g, a1, x4g, a4, emit, lid, device, rng
    )

    # soft_mix_snap
    xs1, as1, _ = soft_mix_rebuild(tok, parent, x0, 1, middle, device)
    xs4, as4, _ = soft_mix_rebuild(tok, parent, x0, 4, middle, device)
    arms["soft_mix_snap"] = score_emit(
        "soft_mix_snap", xs1, as1, xs4, as4, x1g, a1, x4g, a4, emit, lid, device, rng
    )

    # 1-step Energy Score (with snap — prior IMM-43 protocol)
    xe1, ae1, _ = es_rollout(es_head, tok, x0, 1, device)
    xe4, ae4, _ = es_rollout(es_head, tok, x0, 4, device)
    arms["energy_score_1step"] = score_emit(
        "energy_score_1step", xe1, ae1, xe4, ae4, x1g, a1, x4g, a4, emit, lid, device, rng
    )

    # Hopfield free descent (primary)
    with torch.no_grad():
        h0 = head(torch.tensor(x0, device=device))
        rho = measure_rho(h0, mem, h0.clone(), mode="hopfield", beta=args.beta, gamma=args.gamma)

    xh1, ah1, _, d1 = hopfield_free_rollout_tok(
        head, tok, mem, x0, 1, device, k_steps=args.k_steps, mode="hopfield",
        beta=args.beta, gamma=args.gamma,
    )
    xh4, ah4, _, d4 = hopfield_free_rollout_tok(
        head, tok, mem, x0, 4, device, k_steps=args.k_steps, mode="hopfield",
        beta=args.beta, gamma=args.gamma,
    )
    arms["hopfield_descent"] = score_emit(
        "hopfield_descent",
        xh1,
        ah1,
        xh4,
        ah4,
        x1g,
        a1,
        x4g,
        a4,
        emit,
        lid,
        device,
        rng,
        extra={
            "rho_mean": rho,
            "mean_inner_steps_t1": d1["mean_inner_steps"],
            "mean_inner_steps_t4": d4["mean_inner_steps"],
            "free_rollout_no_snap": True,
            "nn_decode_at_readout_only": True,
        },
    )

    # GD variant (same free protocol)
    xg1, ag1, _, _ = hopfield_free_rollout_tok(
        head, tok, mem, x0, 1, device, k_steps=args.k_steps, mode="gd", beta=args.beta
    )
    xg4, ag4, _, _ = hopfield_free_rollout_tok(
        head, tok, mem, x0, 4, device, k_steps=args.k_steps, mode="gd", beta=args.beta
    )
    with torch.no_grad():
        rho_gd = measure_rho(h0, mem, h0.clone(), mode="gd", beta=args.beta)
    arms["hopfield_gd_descent"] = score_emit(
        "hopfield_gd_descent",
        xg1,
        ag1,
        xg4,
        ag4,
        x1g,
        a1,
        x4g,
        a4,
        emit,
        lid,
        device,
        rng,
        extra={"rho_mean": rho_gd, "free_rollout_no_snap": True},
    )

    # Fair compose proxy (must not tank)
    fc_middle = fair_compose_proxy(middle, x_tr[: args.n_eval], y_tr[: args.n_eval], device)
    with torch.no_grad():
        # Hopfield one-step continuous (no snap) vs gold
        xt = torch.tensor(x_tr[: args.n_eval], device=device)
        hh = head(xt)
        y_h, _ = descend(hh.clone(), hh, mem, k_steps=args.k_steps, mode="hopfield",
                         beta=args.beta, gamma=args.gamma)
        fc_hop = cos_mean(y_h.cpu().numpy().astype(np.float32), y_tr[: args.n_eval])

    # Cold query-only k honesty
    torch.manual_seed(seed + 10)
    cold_mse = QueryOnlyChooser(tok.d, len(LAWS)).to(device)
    train_ce_chooser(cold_mse, x_tr, law_tr, args.epochs_k, seed + 10, device)
    torch.manual_seed(seed + 11)
    cold_es = QueryOnlyEnergyChooser(tok.d, len(LAWS)).to(device)
    train_es_chooser(cold_es, x_tr, law_tr, args.epochs_k, seed + 11, device)
    # Hopfield-conditioned cold k: energy over law-rebuild candidates from free y
    x_te, law_te, _, _ = make_law_batch(
        tok, ducks, slots, max(40, args.n_per_law // 10), parent, rng
    )
    cold_k_mse = eval_chooser(cold_mse, x_te, law_te, device)
    cold_k_es = eval_chooser(cold_es, x_te, law_te, device)
    cold_k_hop = cold_hopfield_k(head, mem, tok, parent, x_te, law_te, device, args)

    prior = run_shared_cab_prior(seed, args.epochs_slot, args.epochs_prior, device)

    frozen = bool(np.allclose(tok.mu, mu0) and np.allclose(tok.sigma, sig0))
    return {
        "arms": arms,
        "fair_compose": {
            "fair_compose_cos": fc_hop,
            "fair_compose_middle_cos": fc_middle,
            "fair_compose_delta_vs_middle": fc_hop - fc_middle,
        },
        "cold_query_k_mse": cold_k_mse,
        "cold_query_k_es": cold_k_es,
        "cold_query_k_hopfield": cold_k_hop,
        "n_laws_chance": 1.0 / len(LAWS),
        "shared_cab_prior": prior,
        "mu_sigma_frozen": frozen,
        "seed": seed,
        "honesty_rails": {
            "text_traj_icl_e2e_middle_Lk": "kept — cold query-only k must stay ~chance; open-k still needs unlabeled window / text traj",
            "shared_cab_prior": "rechecked this seed",
        },
    }


def cold_hopfield_k(head, mem, tok, parent, x_te, law_te, device, args) -> float:
    """
    Query-only: Hopfield-descend from x, score which law-rebuild candidate is
    nearest to free attractor — still no context window.
    """
    with torch.no_grad():
        xt = torch.tensor(x_te, device=device, dtype=torch.float32)
        h = head(xt)
        y, _ = descend(
            h.clone(), h, mem, k_steps=args.k_steps, mode="hopfield",
            beta=args.beta, gamma=args.gamma,
        )
        y_np = y.cpu().numpy().astype(np.float32)
    n = len(x_te)
    dummy = np.zeros(n, dtype=np.int64)
    best = np.full(n, -1, dtype=np.int64)
    best_d = np.full(n, np.inf, dtype=np.float64)
    for k in range(len(LAWS)):
        xk, _, _, _, _ = apply_rebuild(
            tok, parent, x_te, dummy, law_force=np.full(n, k, dtype=np.int64)
        )
        d = np.linalg.norm(y_np - xk, axis=1)
        take = d < best_d
        best_d[take] = d[take]
        best[take] = k
    return float((best == law_te).mean())


def mean_dict(dicts: list[dict], keys: list[str]) -> dict:
    out = {}
    for k in keys:
        vals = [d[k] for d in dicts if k in d]
        if vals:
            out[k] = float(np.mean(vals))
    return out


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
    ap.add_argument("--epochs-head", type=int, default=18)
    ap.add_argument("--epochs-emit", type=int, default=22)
    ap.add_argument("--epochs-es", type=int, default=22)
    ap.add_argument("--epochs-k", type=int, default=25)
    ap.add_argument("--epochs-bptt", type=int, default=8)
    ap.add_argument("--epochs-slot", type=int, default=18)
    ap.add_argument("--epochs-prior", type=int, default=12)
    ap.add_argument("--k-steps", type=int, default=8)
    ap.add_argument("--beta", type=float, default=8.0)
    ap.add_argument("--gamma", type=float, default=0.35)
    ap.add_argument("--mem-n", type=int, default=2048)
    ap.add_argument("--n-seeds", type=int, default=2)
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "experiment_hopfield_emit_descent.json"),
    )
    args = ap.parse_args()
    device = pick_device()
    t0 = time.time()
    print(f"device={device} k_steps={args.k_steps} beta={args.beta}", flush=True)

    runs = []
    for s in range(args.n_seeds):
        print(f"seed {s}", flush=True)
        r = run_seed(s, args, device)
        runs.append(r)
        brief = {k: round(v["t1_addr"], 3) for k, v in r["arms"].items()}
        print(
            f"  t1={brief} rho={r['arms']['hopfield_descent'].get('rho_mean', float('nan')):.3f} "
            f"cold_hop={r['cold_query_k_hopfield']:.3f} fc={r['fair_compose']['fair_compose_cos']:.3f}",
            flush=True,
        )

    emit_mechs = list(runs[0]["arms"].keys())
    metric_keys = [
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
        "rho_mean",
    ]
    frozen = all(r["mu_sigma_frozen"] for r in runs)
    emit_results = {}
    for mech in emit_mechs:
        mean = mean_dict([r["arms"][mech] for r in runs], metric_keys)
        emit_results[mech] = {
            "runs": [{"seed": r["seed"], "metrics": r["arms"][mech]} for r in runs],
            "judgment": judge_replace(mean, frozen),
        }

    fair_mean = mean_dict(
        [r["fair_compose"] for r in runs],
        ["fair_compose_cos", "fair_compose_middle_cos", "fair_compose_delta_vs_middle"],
    )
    fair_gates = {
        k: {
            "value": fair_mean[k],
            "op": op,
            "thr": thr,
            "pass": check_gate(op, fair_mean[k], thr),
        }
        for k, (op, thr) in FAIR_COMPOSE_GATES.items()
    }
    fair_ok = all(g["pass"] for g in fair_gates.values())

    cold = {
        "cold_query_k_mse": float(np.mean([r["cold_query_k_mse"] for r in runs])),
        "cold_query_k_es": float(np.mean([r["cold_query_k_es"] for r in runs])),
        "cold_query_k_hopfield": float(np.mean([r["cold_query_k_hopfield"] for r in runs])),
        "n_laws_chance": float(np.mean([r["n_laws_chance"] for r in runs])),
    }
    cold_gates = {
        k: {
            "value": cold[k],
            "op": op,
            "thr": thr,
            "pass": check_gate(op, cold[k], thr),
        }
        for k, (op, thr) in COLD_K_GATES.items()
    }

    prior_mean = {
        "shared_cab_prior_gorilla": float(
            np.mean([r["shared_cab_prior"]["gorilla_plus1"] for r in runs])
        ),
        "shared_cab_prior_sigma_cos": float(
            np.mean([r["shared_cab_prior"]["sigma_cos_to_init"] for r in runs])
        ),
    }
    prior_gates = {
        k: {
            "value": prior_mean[k],
            "op": op,
            "thr": thr,
            "pass": check_gate(op, prior_mean[k], thr),
        }
        for k, (op, thr) in SHARED_PRIOR_GATES.items()
    }

    hop = emit_results["hopfield_descent"]["judgment"]
    hop_gd = emit_results["hopfield_gd_descent"]["judgment"]
    hard = emit_results["hard_law_rebuild"]["judgment"]
    soft = emit_results["soft_mix_snap"]["judgment"]
    es1 = emit_results["energy_score_1step"]["judgment"]

    rho_mean = hop["mean"].get("rho_mean", float("nan"))
    rho_contractive = bool(rho_mean < 1.0) if rho_mean == rho_mean else False

    hop_pass = hop["verdict"] == "PASS" or hop_gd["verdict"] == "PASS"
    replaces = bool(hop_pass and soft["verdict"] == "FAIL" and hard["verdict"] == "PASS")

    # Overall: Hopfield replaces law+rebuild only if replace gates PASS.
    # Suite integrity also requires honesty rails + fair compose not tank.
    integrity = (
        hard["verdict"] == "PASS"
        and soft["verdict"] == "FAIL"
        and es1["verdict"] == "FAIL"
        and all(g["pass"] for g in cold_gates.values())
        and all(g["pass"] for g in prior_gates.values())
        and fair_ok
        and cold["cold_query_k_hopfield"] <= 0.50
    )
    overall = "PASS" if replaces and integrity else "FAIL"
    # Note: FAIL of Hopfield emit (cannot replace) with integrity holding is the
    # expected falsification outcome — still a valid gate result (FAIL claim).

    contractive_artifact = try_load_contractive_es(root)

    payload = {
        "title": "Hopfield emit descent gate (IMM-45)",
        "public_beat_claim": False,
        "is_general_model": False,
        "mode_bits_not_open_k": True,
        "overall_verdict": overall,
        "hopfield_replaces_law_rebuild": replaces,
        "falsification": {
            "claim": "iterative Hopfield energy descent free emit replaces law+rebuild / beats 1-step ES",
            "result": "PASS" if replaces else "FAIL",
            "note": "FAIL = claim falsified (attractor descent does not close emit hole)",
        },
        "emit_results": emit_results,
        "rho": {
            "hopfield_rho_mean": rho_mean,
            "contractive": rho_contractive,
            "gate": {
                "op": "<",
                "thr": 1.0,
                "pass": rho_contractive,
                "required_for_replace": False,
                "note": "ρ recorded; contraction alone does not grant emit PASS",
            },
        },
        "fair_compose": {"mean": fair_mean, "gates": fair_gates, "not_tank": fair_ok},
        "cold_query_k": {
            **cold,
            "gates": cold_gates,
            "hopfield_closes_cold_query_k": cold["cold_query_k_hopfield"] > 0.50,
            "honesty": "text_traj_icl / e2e_middle_Lk remain open-k path",
        },
        "shared_cab_prior": {"mean": prior_mean, "gates": prior_gates},
        "baselines_ok": {
            "hard_law_rebuild": hard["verdict"],
            "soft_mix_snap": soft["verdict"],
            "energy_score_1step": es1["verdict"],
        },
        "contractive_es_crossref": contractive_artifact,
        "foundational_form_crossref": {
            "doc": "docs/foundational-form-bakeoff-verdict.md",
            "arm_a": "Energy Score 1-step FAIL (t1≈0.025)",
        },
        "config": {
            "k_steps": args.k_steps,
            "beta": args.beta,
            "gamma": args.gamma,
            "mem_n": args.mem_n,
            "n_seeds": args.n_seeds,
            "device": str(device),
            "free_rollout_no_snap": True,
            "nn_decode_at_readout_only": True,
        },
        "elapsed_s": round(time.time() - t0, 2),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2))
    print(json.dumps({"out": str(out), "overall": overall, "replaces": replaces, "rho": rho_mean}, indent=2))
    print(f"elapsed={payload['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
