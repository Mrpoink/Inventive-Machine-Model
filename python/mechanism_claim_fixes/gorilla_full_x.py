#!/usr/bin/env python3
"""Gorilla transfer with a full-address scorer (fix: the score no longer hands over the gold cabinet).

IMM-40/41/44 scored "gorilla" (held-cabinet) transfer with address(c_gold, s_pred) and a
regressor that only ever saw the 8-dim slot block, so the held cabinet's mu was never
read: zeroing, randomising or copying mu left the score at 1.0. The anneal arm's
sigma_p and prior_mu never entered the task loss. Here:

  * the scorer reads the cabinet from the predicted state (nearest mu over all 40
    cabinets) and the slot on that cabinet's ring;
  * regressors that read the full state are trained on the same rows;
  * the anneal builds its inputs and targets from sigma_p and mu + prior_mu inside
    the loop, and logs the task-loss gradient reaching both.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from fused_nrls import to_jsonable
from gates import POOLED, PROTOCOL, SEEDS, judge
from paths import HERE, out_path
from stats import mcnemar, rate

from experiment_slot_rotation import D_MU, N_SLOTS, NOISE, TRAIN_SLOTS, build_world, compose, nearest
from experiment_slot_spine import SlotReg, address, step_target, train_slot_reg

GO = PROTOCOL["gorilla"]
DEV = torch.device("cpu")
D_SLOT = 8
D = D_MU + D_SLOT
EPOCHS = GO["budget"]["epochs"]
DIAG_EPOCHS = GO["budget"]["diagnostic_epochs"]
ANNEAL_STEPS = 15
N_REP = 16


class FullX(nn.Module):
    def __init__(self, residual: bool):
        super().__init__()
        self.residual = residual
        self.net = nn.Sequential(nn.Linear(D, 256), nn.GELU(), nn.Linear(256, D))
        if residual:
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x) if self.residual else self.net(x)


class SigmaOnly(nn.Module):
    """Published SlotReg wrapped to emit a full state: the input mu block is carried through."""

    def __init__(self, reg: SlotReg):
        super().__init__()
        self.reg = reg

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat((x[:, :D_MU], self.reg(x[:, D_MU:])), dim=-1)


def train_full(model: FullX, x: np.ndarray, y: np.ndarray, epochs: int, seed: int) -> None:
    opt = torch.optim.AdamW(model.parameters(), lr=GO["budget"]["lr"])
    g = torch.Generator().manual_seed(seed)
    model.train()
    for _ in range(epochs):
        for xb, yb in DataLoader(TensorDataset(torch.tensor(x), torch.tensor(y)), batch_size=GO["budget"]["batch"], shuffle=True, generator=g):
            loss = ((model(xb) - yb) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()


@torch.no_grad()
def predict(model: nn.Module, x: np.ndarray) -> np.ndarray:
    model.eval()
    return model(torch.tensor(x, dtype=torch.float32)).numpy()


def full_address_ok(pred: np.ndarray, c_gold, s_gold, mu_bank: np.ndarray, rings: dict, default_ring: np.ndarray) -> np.ndarray:
    c_pred = nearest(pred[:, :D_MU], mu_bank)
    s_pred = np.array([nearest(pred[i : i + 1, D_MU:], rings.get(int(c), default_ring))[0] for i, c in enumerate(c_pred)])
    return address(c_pred, s_pred) == address(c_gold, s_gold)


def gold_cabinet_ok(pred: np.ndarray, c_gold, s_gold, mu_bank, rings, default_ring) -> np.ndarray:
    s_pred = nearest(pred[:, D_MU:], default_ring)
    return address(c_gold, s_pred) == address(c_gold, s_gold)


SCORERS = {"full_address": full_address_ok, "gold_cabinet": gold_cabinet_ok}


def held_items(world: dict) -> tuple[np.ndarray, np.ndarray]:
    held = np.asarray(world["held"])
    return np.repeat(held, N_SLOTS).astype(np.int64), np.tile(np.arange(N_SLOTS), len(held)).astype(np.int64)


MU_OVERRIDES = {
    "zeroed": lambda mu, c, rng: np.zeros((len(c), D_MU), dtype=np.float32),
    "random": lambda mu, c, rng: rng.normal(size=(len(c), D_MU)).astype(np.float32),
    "copied_from_cab0": lambda mu, c, rng: np.repeat(mu[:1], len(c), 0),
}


def score_held(model, world, rng, scorer: str = "full_address", mu_override: str | None = None, rings: dict | None = None, sigma=None, mu=None) -> np.ndarray:
    mu = world["mu"] if mu is None else mu
    sigma = world["sigma"] if sigma is None else sigma
    rings = rings or {}
    c, s = held_items(world)
    sig_in = np.stack([sigma[si] @ rings[int(ci)] if int(ci) in rings else sigma[si] for ci, si in zip(c, s)])
    mu_in = mu[c] if mu_override is None else MU_OVERRIDES[mu_override](mu, c, rng)
    x = np.concatenate((mu_in, sig_in), axis=-1).astype(np.float32)
    x = x + rng.normal(0, NOISE, size=x.shape).astype(np.float32)
    ring_banks = {ci: sigma @ R for ci, R in rings.items()}
    return SCORERS[scorer](predict(model, x), c, step_target(s, "plus1"), mu, ring_banks, sigma)


def novel_rings(world: dict, seed: int) -> dict:
    rng = np.random.default_rng(seed + 500)
    out = {}
    for c in np.asarray(world["held"]):
        q, r = np.linalg.qr(rng.normal(size=(D_SLOT, D_SLOT)))
        out[int(c)] = (q * np.sign(np.diag(r))).astype(np.float32)
    return out


def anneal(model: nn.Module, world: dict, c_tr, s_tr, noise_tr: np.ndarray, live: bool, sigma_only: bool = False) -> dict:
    """Joint steps over (model, sigma_p, prior_mu); live=False is the published arm-4 graph."""
    sigma0 = world["sigma"].copy()
    prior_mu = nn.Parameter(torch.zeros(D_MU))
    sigma_p = nn.Parameter(torch.tensor(sigma0))
    opt = torch.optim.AdamW([prior_mu, sigma_p] + list(model.parameters()), lr=GO["budget"]["lr"])
    mu_t, sig0_t = torch.tensor(world["mu"]), torch.tensor(sigma0)
    ct, st, st1 = (torch.tensor(a, dtype=torch.long) for a in (c_tr, s_tr, step_target(s_tr, "plus1")))
    noise_t = torch.tensor(noise_tr)
    x_fixed = torch.cat((mu_t[ct], sig0_t[st]), -1) + noise_t
    y_fixed = torch.cat((mu_t[ct], sig0_t[st1]), -1)
    g_sig, g_mu = [], []
    model.train()
    for _ in range(ANNEAL_STEPS):
        if live:
            x = torch.cat((mu_t[ct] + prior_mu, sigma_p[st]), -1) + noise_t
            y = torch.cat((mu_t[ct] + prior_mu, sigma_p[st1]), -1)
        else:
            x, y = x_fixed, y_fixed
        pred = model(x)
        task = ((pred[:, D_MU:] - y[:, D_MU:]) ** 2).mean() if sigma_only else ((pred - y) ** 2).mean()
        gs, gm = torch.autograd.grad(task, (sigma_p, prior_mu), retain_graph=True, allow_unused=True)
        g_sig.append(0.0 if gs is None else float(gs.norm()))
        g_mu.append(0.0 if gm is None else float(gm.norm()))
        loss = task + 5.0 * ((sigma_p - sig0_t) ** 2).mean() + 0.1 * (prior_mu**2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    sa = sigma_p.detach().numpy()
    scale = np.linalg.norm(sigma0, axis=1, keepdims=True)
    sa_n = (sa / (np.linalg.norm(sa, axis=1, keepdims=True) + 1e-8) * scale).astype(np.float32)
    return {
        "min_task_grad_sigma": min(g_sig),
        "min_task_grad_prior_mu": min(g_mu),
        "max_sigma_move": float(np.abs(sa - sigma0).max()),
        "max_sigma_move_after_renorm": float(np.abs(sa_n - sigma0).max()),
        "prior_mu_norm": float(prior_mu.detach().norm()),
        "sigma_annealed": sa_n,
        "mu_annealed": (world["mu"] + prior_mu.detach().numpy()).astype(np.float32),
    }


def review_g1g2(seed: int) -> dict:
    """Reviewer's G1/G2 forensics (gold-cabinet scorer, dead sigma_p), for the reproduction gate."""
    rng = np.random.default_rng(seed)
    world = build_world(seed)
    c_tr = np.repeat(world["train"], len(TRAIN_SLOTS) * N_REP)
    s_tr = np.tile(np.repeat(TRAIN_SLOTS, N_REP), len(world["train"]))
    x_tr = compose(world, c_tr, s_tr, rng, NOISE)
    yslot = world["sigma"][step_target(s_tr, "plus1")]
    torch.manual_seed(seed)
    reg = SlotReg()
    train_slot_reg(reg, x_tr[:, D_MU:], yslot, 15, seed, DEV)

    def gscore(override: str | None) -> float:
        r = np.random.default_rng(1)
        mu = world["mu"].copy()
        c, s = held_items(world)
        if override == "zeroed":
            mu[world["held"]] = 0 * mu[world["held"]]
        elif override == "random":
            mu[world["held"]] = r.normal(size=mu[world["held"]].shape).astype(np.float32)
        elif override == "copied":
            mu[world["held"]] = np.repeat(mu[:1], len(world["held"]), 0)
        x = np.concatenate((mu[c], world["sigma"][s]), axis=-1).astype(np.float32)
        x = x + r.normal(0, NOISE, size=x.shape).astype(np.float32)
        with torch.no_grad():
            pred = reg(torch.tensor(x[:, D_MU:])).numpy()
        return float(np.mean(address(c, nearest(pred, world["sigma"])) == address(c, step_target(s, "plus1"))))

    out = {
        "gorilla_true_mu": gscore(None),
        "gorilla_mu_zeroed": gscore("zeroed"),
        "gorilla_mu_random": gscore("random"),
        "gorilla_mu_copied_from_duck0": gscore("copied"),
    }
    prior_mu = nn.Parameter(torch.zeros(D_MU))
    sigma_p = nn.Parameter(torch.tensor(world["sigma"]))
    opt = torch.optim.AdamW([prior_mu, sigma_p] + list(reg.parameters()), lr=1e-3)
    sig0 = torch.tensor(world["sigma"].copy())
    xt, yt = torch.tensor(x_tr[:, D_MU:]), torch.tensor(yslot)
    for _ in range(15):
        loss = ((reg(xt) - yt) ** 2).mean() + 5.0 * ((sigma_p - sig0) ** 2).mean() + 0.1 * (prior_mu**2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    sa = sigma_p.detach().numpy()
    s0 = sig0.numpy()
    sa_n = sa / (np.linalg.norm(sa, axis=1, keepdims=True) + 1e-8) * np.linalg.norm(s0, axis=1, keepdims=True)
    out["anneal_arm4"] = {
        "max_abs_sigma_anneal_minus_sigma0_raw": float(np.abs(sa - s0).max()),
        "max_abs_sigma_anneal_minus_sigma0_after_renorm": float(np.abs(sa_n - s0).max()),
        "prior_mu_norm": float(prior_mu.detach().norm()),
    }
    return out


def build_regressors(world, x_tr, y_full, yslot, seed: int, epochs: int) -> dict:
    torch.manual_seed(seed)
    reg = SlotReg()
    train_slot_reg(reg, x_tr[:, D_MU:], yslot, epochs, seed, DEV)
    torch.manual_seed(seed + 1)
    mlp = FullX(residual=False)
    train_full(mlp, x_tr, y_full, epochs, seed + 1)
    torch.manual_seed(seed + 2)
    res = FullX(residual=True)
    train_full(res, x_tr, y_full, epochs, seed + 2)
    return {"slotreg_sigma_only": SigmaOnly(reg), "fullx_mlp": mlp, "fullx_residual": res}


def run_seed(seed: int, scorer: str = "full_address", live_anneal: bool = True) -> dict:
    rng = np.random.default_rng(seed)
    world = build_world(seed)
    c_tr = np.repeat(world["train"], len(TRAIN_SLOTS) * N_REP)
    s_tr = np.tile(np.repeat(TRAIN_SLOTS, N_REP), len(world["train"]))
    x_tr = compose(world, c_tr, s_tr, rng, NOISE)
    noise_tr = x_tr - compose(world, c_tr, s_tr, rng, 0.0)
    y_full = np.concatenate((world["mu"][c_tr], world["sigma"][step_target(s_tr, "plus1")]), axis=-1).astype(np.float32)
    yslot = world["sigma"][step_target(s_tr, "plus1")]
    regs = build_regressors(world, x_tr, y_full, yslot, seed, EPOCHS)
    out: dict = {"held": {}, "mu_override": {}, "novel_sigma": {}, "diag60": {}}
    rings = novel_rings(world, seed)
    for name, model in regs.items():
        out["held"][name] = score_held(model, world, np.random.default_rng(seed + 400), scorer).astype(np.int8).tolist()
        out["mu_override"][name] = {
            o: float(score_held(model, world, np.random.default_rng(seed + 401), scorer, mu_override=o).mean()) for o in MU_OVERRIDES
        }
        out["novel_sigma"][name] = float(score_held(model, world, np.random.default_rng(seed + 402), scorer, rings=rings).mean())
    for name, model in build_regressors(world, x_tr, y_full, yslot, seed, DIAG_EPOCHS).items():
        out["diag60"][name] = float(score_held(model, world, np.random.default_rng(seed + 400), scorer).mean())

    primary = regs["fullx_residual"]
    a = anneal(primary, world, c_tr, s_tr, noise_tr, live=live_anneal)
    out["anneal_fullx_residual"] = {k: v for k, v in a.items() if not k.endswith("annealed")}
    out["anneal_fullx_residual"]["held"] = score_held(
        primary, world, np.random.default_rng(seed + 403), scorer, sigma=a["sigma_annealed"], mu=a["mu_annealed"]
    ).astype(np.int8).tolist()
    slot_live = anneal(regs["slotreg_sigma_only"], world, c_tr, s_tr, noise_tr, live=live_anneal, sigma_only=True)
    out["anneal_slotreg_live"] = {k: v for k, v in slot_live.items() if not k.endswith("annealed")}
    out["anneal_slotreg_live"]["held_full_address"] = float(
        score_held(regs["slotreg_sigma_only"], world, np.random.default_rng(seed + 403), scorer, sigma=slot_live["sigma_annealed"], mu=slot_live["mu_annealed"]).mean()
    )
    if seed in SEEDS["published"]:
        out["review_g1g2"] = review_g1g2(seed)
    return out


def metrics(runs: list[dict]) -> dict:
    def held(name: str) -> np.ndarray:
        return np.concatenate([np.asarray(r["held"][name]) for r in runs]).astype(bool)

    names = list(runs[0]["held"])
    anneal_held = np.concatenate([np.asarray(r["anneal_fullx_residual"]["held"]) for r in runs]).astype(bool)
    m = {
        "max_mu_override_full_address": max(v for r in runs for d in r["mu_override"].values() for v in d.values()),
        "anneal_min_task_grad_sigma": min(r["anneal_fullx_residual"]["min_task_grad_sigma"] for r in runs),
        "anneal_min_task_grad_prior_mu": min(r["anneal_fullx_residual"]["min_task_grad_prior_mu"] for r in runs),
        "anneal_max_sigma_move": min(r["anneal_fullx_residual"]["max_sigma_move"] for r in runs),
        "fullx_residual_held_full_address": float(held("fullx_residual").mean()),
        "anneal_fullx_residual_held_full_address": float(anneal_held.mean()),
    }
    m["table"] = {
        n: {
            "held_full_address": rate(held(n)),
            "mu_override": {o: float(np.mean([r["mu_override"][n][o] for r in runs])) for o in MU_OVERRIDES},
            "novel_sigma": float(np.mean([r["novel_sigma"][n] for r in runs])),
            "diag60_held_full_address": float(np.mean([r["diag60"][n] for r in runs])),
        }
        for n in names
    }
    m["residual_vs_sigma_only_mcnemar"] = mcnemar(held("fullx_residual"), held("slotreg_sigma_only"))
    m["anneal_fullx_residual_rate"] = rate(anneal_held)
    m["anneal_slotreg_live"] = [r["anneal_slotreg_live"] for r in runs]
    return m


def published_metrics(runs: dict) -> dict:
    ref = json.loads((HERE / "review_reference.json").read_text())["G1_G2_gorilla_and_anneal"]
    diffs = []
    for i, s in enumerate(SEEDS["published"]):
        mine, theirs = runs[s]["review_g1g2"], ref[i]
        diffs += [abs(mine[k] - theirs[k]) for k in ("gorilla_true_mu", "gorilla_mu_zeroed", "gorilla_mu_random", "gorilla_mu_copied_from_duck0")]
        diffs += [abs(mine["anneal_arm4"][k] - theirs["anneal_arm4"][k]) for k in mine["anneal_arm4"]]
    return {"repro_review_gorilla_max_abs_diff": max(diffs)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="*", default=list(POOLED))
    ap.add_argument("--out", default="gorilla_full_x.json")
    args = ap.parse_args()
    torch.set_num_threads(2)
    runs = {s: run_seed(s) for s in args.seeds}
    payload = {"title": "Gorilla transfer, full-address scorer", "protocol": GO, "seeds": args.seeds}
    if set(POOLED) <= set(runs):
        pooled = metrics([runs[s] for s in POOLED])
        blind = metrics([runs[s] for s in SEEDS["blind"]])
        published = published_metrics(runs)
        payload.update({"pooled": pooled, "blind": blind, "published": published, "judgement": judge("gorilla", {"pooled": pooled, "blind": blind, "published": published})})
        print(json.dumps(payload["judgement"]["claims"], indent=1))
    else:
        m = metrics(list(runs.values()))
        print(json.dumps(m, indent=1, default=float))
    payload["per_seed"] = runs
    out_path(args.out).write_text(json.dumps(to_jsonable(payload), default=float))


if __name__ == "__main__":
    main()
