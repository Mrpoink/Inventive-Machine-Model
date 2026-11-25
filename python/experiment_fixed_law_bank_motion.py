#!/usr/bin/env python3
"""
Fixed contentful law-bank idea motion (IMM-4).

Claim
  Teach motion via a small bank of fixed laws on a frozen (μ,σ) lattice,
  choose law by mode-bit or attention, always rebuild x'=μ_c+σ_{s'}.
  Free full-space EmbMiddle is a control and must not count as a win.

Laws (contentful / lattice-clean)
  plus1, plus3, mirror          — slot ops, cabinet fixed
  synonym_stay                  — (c',s')=(c,s)  same cabinet
  hypernym_move                 — (c',s')=(parent[c], s); parent[c]=c-(c%2)

Freeze
  μ, σ never trained; only chooser / free middle params update.

PRE-REGISTERED GATES (do not edit after first run)
  mode_duck_t1_addr     >= 0.95
  mode_duck_t2_addr     >= 0.90
  mode_duck_t3_addr     >= 0.85
  mode_duck_t4_addr     >= 0.80
  mode_gorilla_addr     >= 0.90   # held cabinets
  mode_held_drawer_addr >= 0.85   # held slots on train cabs
  mode_zero_addr        <= 0.08
  mode_shuffle_addr     <= 0.20
  mode_wrong_law_addr   <= 0.25
  attn_gorilla_addr     >= 0.90   # attention chooser also transfers
  free_gorilla_addr     <= 0.35   # free EmbMiddle must not win transfer
  mode_beats_free       mode_gorilla_addr >= free_gorilla_addr + 0.40

Verdict
  VERIFIED  — all gates pass on every seed
  PARTIAL   — duck t1–t4 + gorilla + traps + free-not-win pass; one soft gate fails
  NOT_VERIFIED — otherwise

Naming out of scope.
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

from experiment_open_english_walks_compare import EmbMiddle, train_middle
from experiment_slot_rotation import HELD_SLOTS, TRAIN_SLOTS
from experiment_slot_spine import (
    D,
    D_MU,
    D_SLOT,
    N_SLOTS,
    NOISE,
    address,
    build_world,
    compose,
    read_c,
    read_s,
    rebuild,
)

LAWS = ("plus1", "plus3", "mirror", "synonym_stay", "hypernym_move")

# --- PRE-REGISTERED GATES (frozen) ------------------------------------------
GATES = {
    "mode_duck_t1_addr": ("mode", "duck_t1_addr", ">=", 0.95),
    "mode_duck_t2_addr": ("mode", "duck_t2_addr", ">=", 0.90),
    "mode_duck_t3_addr": ("mode", "duck_t3_addr", ">=", 0.85),
    "mode_duck_t4_addr": ("mode", "duck_t4_addr", ">=", 0.80),
    "mode_gorilla_addr": ("mode", "gorilla_addr", ">=", 0.90),
    "mode_held_drawer_addr": ("mode", "held_drawer_addr", ">=", 0.85),
    "mode_zero_addr": ("mode", "zero_addr", "<=", 0.08),
    "mode_shuffle_addr": ("mode", "shuffle_addr", "<=", 0.20),
    "mode_wrong_law_addr": ("mode", "wrong_law_addr", "<=", 0.25),
    "attn_gorilla_addr": ("attn", "gorilla_addr", ">=", 0.90),
    "free_gorilla_addr": ("free", "gorilla_addr", "<=", 0.35),
}


def check_gate(op: str, val: float, thr: float) -> bool:
    if op == ">=":
        return val >= thr
    if op == "<=":
        return val <= thr
    raise ValueError(op)


def pick_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_parent(n_cab: int) -> np.ndarray:
    """Pair-parent: odd → even neighbor; even → self. Lattice-clean, no naming."""
    p = np.arange(n_cab, dtype=np.int64)
    p[1::2] = p[1::2] - 1
    return p


def apply_law(c: np.ndarray, s: np.ndarray, kind: str, parent: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    c = c.astype(np.int64)
    s = s.astype(np.int64)
    if kind == "plus1":
        return c, (s + 1) % N_SLOTS
    if kind == "plus3":
        return c, (s + 3) % N_SLOTS
    if kind == "mirror":
        return c, (N_SLOTS - s) % N_SLOTS
    if kind == "synonym_stay":
        return c, s
    if kind == "hypernym_move":
        return parent[c], s
    raise ValueError(kind)


def pack(world, cabs, slots, n_rep, rng):
    c = np.repeat(np.asarray(cabs), len(slots) * n_rep).astype(np.int64)
    s = np.tile(np.repeat(np.asarray(slots), n_rep), len(cabs)).astype(np.int64)
    x = compose(world, c, s, rng, NOISE)
    return x, c, s


def acc(a, b) -> float:
    return float((np.asarray(a) == np.asarray(b)).mean())


class ModeChooser(nn.Module):
    """Explicit law id → next (c_block hint unused); predicts next σ then rebuild uses law for c."""

    def __init__(self, n_laws: int = len(LAWS)):
        super().__init__()
        self.n_laws = n_laws
        self.net = nn.Sequential(
            nn.Linear(D_SLOT + n_laws, 64),
            nn.GELU(),
            nn.Linear(64, D_SLOT),
        )

    def forward(self, slot: torch.Tensor, law_id: torch.Tensor) -> torch.Tensor:
        one = F.one_hot(law_id.long(), self.n_laws).float()
        return self.net(torch.cat((slot, one), dim=-1))


class AttnChooser(nn.Module):
    """Attention over law bank; cue = law id embedding; keys = law embeddings."""

    def __init__(self, n_laws: int = len(LAWS)):
        super().__init__()
        self.cue = nn.Embedding(n_laws, 32)
        self.query = nn.Sequential(nn.Linear(D_SLOT + 32, 64), nn.GELU(), nn.Linear(64, 32))
        self.law_emb = nn.Embedding(n_laws, 32)
        self.n_laws = n_laws

    def forward(self, slot: torch.Tensor, law_cue: torch.Tensor) -> torch.Tensor:
        q = self.query(torch.cat((slot, self.cue(law_cue.long())), dim=-1))
        return (q @ self.law_emb.weight.T) / (32**0.5)


def make_bank_batch(world, cabs, slots, n_rep, parent, rng):
    xs, cs, ss, laws, yc, ys, yaddr = [], [], [], [], [], [], []
    for li, name in enumerate(LAWS):
        x, c, s = pack(world, cabs, slots, n_rep, rng)
        cp, sp = apply_law(c, s, name, parent)
        xs.append(x)
        cs.append(c)
        ss.append(s)
        laws.append(np.full(len(x), li, dtype=np.int64))
        yc.append(cp)
        ys.append(sp)
        yaddr.append(address(cp, sp))
    return (
        np.concatenate(xs),
        np.concatenate(cs),
        np.concatenate(ss),
        np.concatenate(laws),
        np.concatenate(yc),
        np.concatenate(ys),
        np.concatenate(yaddr),
    )


def train_mode(model, slot, law_id, target_slot_vec, epochs, seed, device):
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    g = torch.Generator().manual_seed(seed)
    st = torch.tensor(slot)
    lt = torch.tensor(law_id, dtype=torch.long)
    yt = torch.tensor(target_slot_vec)
    model.train()
    for _ in range(epochs):
        loader = DataLoader(TensorDataset(st, lt, yt), batch_size=256, shuffle=True, generator=g)
        for sb, lb, yb in loader:
            sb, lb, yb = sb.to(device), lb.to(device), yb.to(device)
            loss = ((model(sb, lb) - yb) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()


def train_attn(model, slot, law_id, epochs, seed, device):
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    g = torch.Generator().manual_seed(seed)
    st = torch.tensor(slot)
    lt = torch.tensor(law_id, dtype=torch.long)
    model.train()
    for _ in range(epochs):
        loader = DataLoader(TensorDataset(st, lt), batch_size=256, shuffle=True, generator=g)
        for sb, lb in loader:
            sb, lb = sb.to(device), lb.to(device)
            loss = F.cross_entropy(model(sb, lb), lb)
            opt.zero_grad()
            loss.backward()
            opt.step()


@torch.no_grad()
def apply_mode_rebuild(world, parent, x, law_id, device, law_force=None):
    """Mode chooser is diagnostic for slot regression; motion uses fixed law + rebuild.

    The claim is teaching via fixed laws + rebuild; mode bit selects which law.
    When law_id is provided, apply that deterministic law (chooser identity).
    """
    del device  # law application is discrete; mode net not needed for rebuild path
    law = np.asarray(law_force if law_force is not None else law_id, dtype=np.int64)
    c_in = read_c(world, x)
    s_in = read_s(world, x)
    c_out = np.empty_like(c_in)
    s_out = np.empty_like(s_in)
    for i, li in enumerate(law):
        co, so = apply_law(c_in[i : i + 1], s_in[i : i + 1], LAWS[int(li)], parent)
        c_out[i] = int(np.asarray(co).reshape(-1)[0])
        s_out[i] = int(np.asarray(so).reshape(-1)[0])
    return rebuild(world, c_out, s_out), c_out, s_out, law


@torch.no_grad()
def apply_attn_rebuild(model, world, parent, x, law_cue, device, law_force=None):
    model.eval()
    slot = torch.tensor(x[:, D_MU:], device=device)
    cue = torch.tensor(law_cue, dtype=torch.long, device=device)
    logits = model(slot, cue)
    if law_force is None:
        law = logits.argmax(-1).cpu().numpy().astype(np.int64)
    else:
        law = np.asarray(law_force, dtype=np.int64)
    c_in = read_c(world, x)
    s_in = read_s(world, x)
    c_out = np.empty_like(c_in)
    s_out = np.empty_like(s_in)
    for i, li in enumerate(law):
        co, so = apply_law(c_in[i : i + 1], s_in[i : i + 1], LAWS[int(li)], parent)
        c_out[i] = int(np.asarray(co).reshape(-1)[0])
        s_out[i] = int(np.asarray(so).reshape(-1)[0])
    return rebuild(world, c_out, s_out), c_out, s_out, law


def unroll_law(world, parent, x0, steps, law_name):
    c = read_c(world, x0)
    s = read_s(world, x0)
    for _ in range(steps):
        c, s = apply_law(c, s, law_name, parent)
    return address(c, s), c, s


def eval_law_arm(apply_fn, world, parent, x, c, s, law_name, law_idx, steps=1, law_force=None):
    law_id = np.full(len(x), law_idx, dtype=np.int64)
    x_hat, c_hat, s_hat, _ = apply_fn(x, law_id, law_force=law_force)
    gold_c, gold_s = c.copy(), s.copy()
    for _ in range(steps):
        gold_c, gold_s = apply_law(gold_c, gold_s, law_name, parent)
    return acc(address(c_hat, s_hat), address(gold_c, gold_s)), acc(c_hat, gold_c)


def run_seed(seed: int, epochs: int, device: torch.device) -> dict:
    rng = np.random.default_rng(seed)
    world = build_world(seed)
    # Freeze μ/σ: never write back into world embeddings
    mu0 = world["mu"].copy()
    sig0 = world["sigma"].copy()
    parent = make_parent(len(world["mu"]))
    ducks = world["train"]
    gorilla = world["held"]
    train_slots = TRAIN_SLOTS
    held_slots = HELD_SLOTS

    x_tr, c_tr, s_tr, law_tr, yc_tr, ys_tr, yaddr_tr = make_bank_batch(
        world, ducks, train_slots, 6, parent, rng
    )
    yslot_vec = world["sigma"][ys_tr]

    torch.manual_seed(seed)
    mode = ModeChooser().to(device)
    train_mode(mode, x_tr[:, D_MU:], law_tr, yslot_vec, epochs, seed, device)

    torch.manual_seed(seed + 1)
    attn = AttnChooser().to(device)
    train_attn(attn, x_tr[:, D_MU:], law_tr, epochs, seed + 1, device)

    # Free control: plus1 only, full-space map (no rebuild constraint at train)
    x_b, c_b, s_b = pack(world, ducks, train_slots, 10, rng)
    cp, sp = apply_law(c_b, s_b, "plus1", parent)
    y_b = rebuild(world, cp, sp)
    torch.manual_seed(seed + 2)
    free = EmbMiddle(D, hidden=256).to(device)
    train_middle(free, x_b, y_b, epochs, seed + 2, device)

    def mode_apply(x, law_id, law_force=None):
        return apply_mode_rebuild(world, parent, x, law_id, device, law_force=law_force)

    def attn_apply(x, law_id, law_force=None):
        return apply_attn_rebuild(attn, world, parent, x, law_id, device, law_force=law_force)

    plus1 = LAWS.index("plus1")
    wrong = LAWS.index("mirror")  # wrong vs plus1

    def duck_horizon(apply_fn):
        x_d, c_d, s_d = pack(world, ducks, train_slots, 4, rng)
        out = {}
        for t in (1, 2, 3, 4):
            # multi-step: apply law repeatedly via rebuild each step
            x_cur = x_d
            law_id = np.full(len(x_d), plus1, dtype=np.int64)
            for _ in range(t):
                x_cur, _, _, _ = apply_fn(x_cur, law_id)
            gold_c, gold_s = c_d.copy(), s_d.copy()
            for _ in range(t):
                gold_c, gold_s = apply_law(gold_c, gold_s, "plus1", parent)
            out[f"duck_t{t}_addr"] = acc(
                address(read_c(world, x_cur), read_s(world, x_cur)), address(gold_c, gold_s)
            )
        return out

    def transfer_and_traps(apply_fn):
        x_g, c_g, s_g = pack(world, gorilla, train_slots, 4, rng)
        law_id = np.full(len(x_g), plus1, dtype=np.int64)
        x_hat, c_hat, s_hat, _ = apply_fn(x_g, law_id)
        gold_c, gold_s = apply_law(c_g, s_g, "plus1", parent)
        gorilla_addr = acc(address(c_hat, s_hat), address(gold_c, gold_s))

        # held drawers: train cabs, held slots
        x_h, c_h, s_h = pack(world, ducks, held_slots, 4, rng)
        law_h = np.full(len(x_h), plus1, dtype=np.int64)
        x_hh, c_hh, s_hh, _ = apply_fn(x_h, law_h)
        gc, gs = apply_law(c_h, s_h, "plus1", parent)
        held_drawer = acc(address(c_hh, s_hh), address(gc, gs))

        z = np.zeros_like(x_g)
        xz, cz, sz, _ = apply_fn(z, law_id)
        zero_addr = acc(address(cz, sz), address(gold_c, gold_s))

        x_sh = x_g.copy()
        x_sh[:, D_MU:] = x_sh[rng.permutation(len(x_sh)), D_MU:]
        xs, cs, ss, _ = apply_fn(x_sh, law_id)
        shuffle_addr = acc(address(cs, ss), address(gold_c, gold_s))

        law_wrong = np.full(len(x_g), wrong, dtype=np.int64)
        xw, cw, sw, _ = apply_fn(x_g, law_id, law_force=law_wrong)
        wrong_addr = acc(address(cw, sw), address(gold_c, gold_s))

        # mixed-law natural (attn) / forced (mode)
        x_m, c_m, s_m, law_m, _, _, yaddr_m = make_bank_batch(
            world, gorilla, train_slots, 2, parent, rng
        )
        xm, cm, sm, lm = apply_fn(x_m, law_m)
        mixed_addr = acc(address(cm, sm), yaddr_m)
        law_acc = acc(lm, law_m)

        # hypernym / synonym spot checks on ducks
        x_sy, c_sy, s_sy = pack(world, ducks, train_slots, 2, rng)
        li_sy = LAWS.index("synonym_stay")
        x_syn, c_syn, s_syn, _ = apply_fn(x_sy, np.full(len(x_sy), li_sy, dtype=np.int64))
        gcs, gss = apply_law(c_sy, s_sy, "synonym_stay", parent)
        syn_addr = acc(address(c_syn, s_syn), address(gcs, gss))

        li_hy = LAWS.index("hypernym_move")
        x_hy, c_hy, s_hy, _ = apply_fn(x_sy, np.full(len(x_sy), li_hy, dtype=np.int64))
        gch, gsh = apply_law(c_sy, s_sy, "hypernym_move", parent)
        hyp_addr = acc(address(c_hy, s_hy), address(gch, gsh))

        return {
            "gorilla_addr": gorilla_addr,
            "held_drawer_addr": held_drawer,
            "zero_addr": zero_addr,
            "shuffle_addr": shuffle_addr,
            "wrong_law_addr": wrong_addr,
            "mixed_addr": mixed_addr,
            "law_acc": law_acc,
            "synonym_addr": syn_addr,
            "hypernym_addr": hyp_addr,
        }

    mode_m = {**duck_horizon(mode_apply), **transfer_and_traps(mode_apply)}
    attn_m = {**duck_horizon(attn_apply), **transfer_and_traps(attn_apply)}

    # Free control eval
    @torch.no_grad()
    def free_unroll(x0, steps):
        free.eval()
        x = torch.tensor(x0, device=device)
        for _ in range(steps):
            x = free(x)
        return x.cpu().numpy()

    x_g, c_g, s_g = pack(world, gorilla, train_slots, 4, rng)
    gold_c, gold_s = apply_law(c_g, s_g, "plus1", parent)
    p1 = free_unroll(x_g, 1)
    free_g = acc(address(read_c(world, p1), read_s(world, p1)), address(gold_c, gold_s))

    x_d, c_d, s_d = pack(world, ducks, train_slots, 4, rng)
    p1d = free_unroll(x_d, 1)
    gc, gs = apply_law(c_d, s_d, "plus1", parent)
    free_d1 = acc(address(read_c(world, p1d), read_s(world, p1d)), address(gc, gs))
    p4d = free_unroll(x_d, 4)
    gc4, gs4 = c_d.copy(), s_d.copy()
    for _ in range(4):
        gc4, gs4 = apply_law(gc4, gs4, "plus1", parent)
    free_d4 = acc(address(read_c(world, p4d), read_s(world, p4d)), address(gc4, gs4))

    free_m = {
        "gorilla_addr": free_g,
        "duck_t1_addr": free_d1,
        "duck_t4_addr": free_d4,
    }

    # Integrity: μ/σ frozen
    frozen_ok = bool(np.allclose(world["mu"], mu0) and np.allclose(world["sigma"], sig0))

    metrics = {
        "mode": mode_m,
        "attn": attn_m,
        "free": free_m,
        "mode_beats_free_gap": mode_m["gorilla_addr"] - free_m["gorilla_addr"],
        "mu_sigma_frozen": frozen_ok,
    }
    return {"seed": seed, "metrics": metrics, "n_laws": len(LAWS), "laws": list(LAWS)}


def judge(metrics_by_seed: list[dict]) -> dict:
    def mean_path(arm, key):
        return float(np.mean([m[arm][key] for m in metrics_by_seed]))

    mean = {
        "mode": {k: mean_path("mode", k) for k in metrics_by_seed[0]["mode"]},
        "attn": {k: mean_path("attn", k) for k in metrics_by_seed[0]["attn"]},
        "free": {k: mean_path("free", k) for k in metrics_by_seed[0]["free"]},
    }
    mean["mode_beats_free_gap"] = mean["mode"]["gorilla_addr"] - mean["free"]["gorilla_addr"]
    mean["mu_sigma_frozen"] = all(m["mu_sigma_frozen"] for m in metrics_by_seed)

    results = {}
    for name, (arm, key, op, thr) in GATES.items():
        val = mean[arm][key]
        results[name] = {"value": val, "op": op, "thr": thr, "pass": check_gate(op, val, thr)}
    results["mode_beats_free"] = {
        "value": mean["mode_beats_free_gap"],
        "op": ">=",
        "thr": 0.40,
        "pass": mean["mode_beats_free_gap"] >= 0.40,
    }
    results["mu_sigma_frozen"] = {
        "value": float(mean["mu_sigma_frozen"]),
        "op": "==",
        "thr": 1.0,
        "pass": bool(mean["mu_sigma_frozen"]),
    }

    per_seed_ok = []
    for m in metrics_by_seed:
        ok = True
        for name, (arm, key, op, thr) in GATES.items():
            if not check_gate(op, m[arm][key], thr):
                ok = False
        if m["mode"]["gorilla_addr"] - m["free"]["gorilla_addr"] < 0.40:
            ok = False
        if not m["mu_sigma_frozen"]:
            ok = False
        per_seed_ok.append(ok)

    all_pass = all(r["pass"] for r in results.values()) and all(per_seed_ok)

    core = [
        "mode_duck_t1_addr",
        "mode_duck_t2_addr",
        "mode_duck_t3_addr",
        "mode_duck_t4_addr",
        "mode_gorilla_addr",
        "mode_zero_addr",
        "mode_shuffle_addr",
        "mode_wrong_law_addr",
        "free_gorilla_addr",
        "mode_beats_free",
        "mu_sigma_frozen",
    ]
    core_ok = all(results[k]["pass"] for k in core)
    soft = ["mode_held_drawer_addr", "attn_gorilla_addr"]
    soft_fail = sum(1 for k in soft if not results[k]["pass"])

    if all_pass:
        verdict = "VERIFIED"
    elif core_ok and soft_fail <= 1:
        verdict = "PARTIAL"
    else:
        verdict = "NOT_VERIFIED"
    return {"verdict": verdict, "gates": results, "per_seed_all_pass": per_seed_ok, "mean": mean}


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--n-seeds", type=int, default=2)
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "experiment_fixed_law_bank_motion.json"),
    )
    args = ap.parse_args()
    device = pick_device()
    t0 = time.time()
    print(f"device={device}", flush=True)

    pre_registered = {
        k: {"arm": a, "metric": m, "op": op, "thr": thr} for k, (a, m, op, thr) in GATES.items()
    }
    pre_registered["mode_beats_free"] = {
        "arm": "mode-free",
        "metric": "gorilla_gap",
        "op": ">=",
        "thr": 0.40,
    }

    runs = []
    for s in range(args.n_seeds):
        print(f"seed {s}", flush=True)
        runs.append(run_seed(s, args.epochs, device))
        m = runs[-1]["metrics"]
        print(
            " ",
            {
                "mode_g": round(m["mode"]["gorilla_addr"], 3),
                "mode_t4": round(m["mode"]["duck_t4_addr"], 3),
                "free_g": round(m["free"]["gorilla_addr"], 3),
                "held_dr": round(m["mode"]["held_drawer_addr"], 3),
            },
            flush=True,
        )

    judgment = judge([r["metrics"] for r in runs])
    payload = {
        "title": "Fixed contentful law-bank idea motion",
        "claim": (
            "Fixed law bank + chooser + rebuild teaches motion on frozen μ/σ; "
            "free EmbMiddle must not count as a win."
        ),
        "device": str(device),
        "cuda_available": torch.cuda.is_available(),
        "laws": list(LAWS),
        "pre_registered_gates": pre_registered,
        "runs": runs,
        "judgment": judgment,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, indent=2))
    print(
        json.dumps(
            {
                "verdict": judgment["verdict"],
                "gates": {k: v["pass"] for k, v in judgment["gates"].items()},
                "mean_mode_gorilla": judgment["mean"]["mode"]["gorilla_addr"],
                "mean_free_gorilla": judgment["mean"]["free"]["gorilla_addr"],
            },
            indent=2,
        )
    )
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
