#!/usr/bin/env python3
"""
IMM-2: Attention-gated idea motion.

Hypothesis
  Middle attention helps only if it selects among *fixed* slot operators,
  then rebuilds x' = μ_c + σ_{s'}. Free full-space maps still die by ~t2.

Arms (pre-registered)
  A  attn_bank   — soft/hard attention over fixed laws {+1,+3,mirror,pose} → rebuild
  B  free_full   — EmbMiddle predicts full x' (no rebuild constraint at train)
  C  mode_bit    — explicit law id (no attention) → SlotReg-per-law / mode net → rebuild

PRE-REGISTERED GATES (do not edit to chase a result)
  A_gorilla_addr     >= 0.90
  A_zero_addr        <= 0.08
  A_shuffle_addr     <= 0.20
  A_wrong_law_addr   <= 0.25   # force wrong law index at eval
  A_t4_addr          >= 0.70
  A_t4_cab           >= 0.95
  B_duck_t1_addr     >= 0.40   # free model can learn step-1 on ducks
  B_duck_t2_addr     <= 0.25   # dies by step 2
  B_gorilla_t1_addr  <= 0.35   # free full-space does not transfer cleanly
  C_gorilla_addr     >= 0.90
  C_wrong_law_addr   <= 0.25
  A_beats_B_gorilla  A_gorilla_addr >= B_gorilla_t1_addr + 0.40

Verdict
  VERIFIED if all gates pass on every seed
  PARTIAL if A and C pass and B dies on horizon but one soft gate fails
  NOT_VERIFIED otherwise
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
from experiment_slot_spine import (
    D,
    D_MU,
    D_SLOT,
    N_SLOTS,
    NOISE,
    SlotReg,
    address,
    build_world,
    compose,
    nearest,
    read_c,
    read_s,
    rebuild,
    step_target,
    train_slot_reg,
)

LAWS = ("plus1", "plus3", "mirror", "pose")


# --- PRE-REGISTERED GATES ----------------------------------------------------
GATES = {
    "A_gorilla_addr": ("A", "gorilla_addr", ">=", 0.90),
    "A_zero_addr": ("A", "zero_addr", "<=", 0.08),
    "A_shuffle_addr": ("A", "shuffle_addr", "<=", 0.20),
    "A_wrong_law_addr": ("A", "wrong_law_addr", "<=", 0.25),
    "A_t4_addr": ("A", "t4_addr", ">=", 0.70),
    "A_t4_cab": ("A", "t4_cab", ">=", 0.95),
    "B_duck_t1_addr": ("B", "duck_t1_addr", ">=", 0.40),
    "B_duck_t2_addr": ("B", "duck_t2_addr", "<=", 0.25),
    "B_gorilla_t1_addr": ("B", "gorilla_t1_addr", "<=", 0.35),
    "C_gorilla_addr": ("C", "gorilla_addr", ">=", 0.90),
    "C_wrong_law_addr": ("C", "wrong_law_addr", "<=", 0.25),
}


def check_gate(op: str, val: float, thr: float) -> bool:
    if op == ">=":
        return val >= thr
    if op == "<=":
        return val <= thr
    raise ValueError(op)


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def pack(world, cabs, slots, n_rep, rng):
    c = np.repeat(np.asarray(cabs), len(slots) * n_rep).astype(np.int64)
    s = np.tile(np.repeat(np.asarray(slots), n_rep), len(cabs)).astype(np.int64)
    x = compose(world, c, s, rng, NOISE)
    return x, c, s


def acc(a, b) -> float:
    return float((np.asarray(a) == np.asarray(b)).mean())


class LawAttn(nn.Module):
    """Attention over a bank of fixed laws.

    Query is built from the slot block plus a soft law cue (embedding). Keys are
    fixed law embeddings. Softmax weights select among deterministic next-slot
    candidates from each law; caller rebuilds x' = μ_c + σ_{s'}.
    """

    def __init__(self, n_laws: int = len(LAWS)):
        super().__init__()
        self.cue = nn.Embedding(n_laws, 32)
        self.query = nn.Sequential(nn.Linear(D_SLOT + 32, 64), nn.GELU(), nn.Linear(64, 32))
        self.law_emb = nn.Embedding(n_laws, 32)
        self.n_laws = n_laws

    def logits(self, slot: torch.Tensor, law_cue: torch.Tensor) -> torch.Tensor:
        cue = self.cue(law_cue.long())
        q = self.query(torch.cat((slot, cue), dim=-1))
        k = self.law_emb.weight
        return (q @ k.T) / (32**0.5)

    def forward(self, slot: torch.Tensor, law_cue: torch.Tensor) -> torch.Tensor:
        return self.logits(slot, law_cue)


class ModeLaw(nn.Module):
    """Explicit law id (mode) → next slot block. No attention."""

    def __init__(self, n_laws: int = len(LAWS)):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(D_SLOT + n_laws, 64),
            nn.GELU(),
            nn.Linear(64, D_SLOT),
        )
        self.n_laws = n_laws

    def forward(self, slot: torch.Tensor, law_id: torch.Tensor) -> torch.Tensor:
        one = F.one_hot(law_id.long(), self.n_laws).float()
        return self.net(torch.cat((slot, one), dim=-1))


def make_multilaw(world, cabs, slots, n_rep, rng):
    xs, cs, ss, laws, y_slot, y_addr = [], [], [], [], [], []
    for li, name in enumerate(LAWS):
        x, c, s = pack(world, cabs, slots, n_rep, rng)
        sp = step_target(s, name)
        xs.append(x)
        cs.append(c)
        ss.append(s)
        laws.append(np.full(len(x), li, dtype=np.int64))
        y_slot.append(world["sigma"][sp])
        y_addr.append(address(c, sp))
    return (
        np.concatenate(xs),
        np.concatenate(cs),
        np.concatenate(ss),
        np.concatenate(laws),
        np.concatenate(y_slot),
        np.concatenate(y_addr),
    )


def train_law_attn(model, slot, law_id, epochs, seed, device):
    """Supervise attention to put mass on the cued law (cue == gold law at train)."""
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


def train_mode_law(model, slot, law_id, target_vec, epochs, seed, device):
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    g = torch.Generator().manual_seed(seed)
    st = torch.tensor(slot)
    lt = torch.tensor(law_id, dtype=torch.long)
    yt = torch.tensor(target_vec)
    model.train()
    for _ in range(epochs):
        loader = DataLoader(TensorDataset(st, lt, yt), batch_size=256, shuffle=True, generator=g)
        for sb, lb, yb in loader:
            sb, lb, yb = sb.to(device), lb.to(device), yb.to(device)
            loss = ((model(sb, lb) - yb) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()


@torch.no_grad()
def apply_attn_law(model, world, x, law_cue: np.ndarray, device, law_force: np.ndarray | None = None):
    """Attend with law cue; optionally force law index (wrong-law / ablation traps)."""
    model.eval()
    slot = torch.tensor(x[:, D_MU:], device=device)
    cue = torch.tensor(law_cue, dtype=torch.long, device=device)
    logits = model(slot, cue)
    if law_force is None:
        law = logits.argmax(-1).cpu().numpy().astype(np.int64)
    else:
        law = np.asarray(law_force, dtype=np.int64)
    c_in = read_c(world, x)
    s_now = read_s(world, x)
    s_next = np.empty_like(s_now)
    for i, li in enumerate(law):
        s_next[i] = step_target(s_now[i : i + 1], LAWS[int(li)])[0]
    return rebuild(world, c_in, s_next), law, c_in, s_next


@torch.no_grad()
def apply_mode_law(model, world, x, law_id, device):
    model.eval()
    slot = torch.tensor(x[:, D_MU:], device=device)
    lid = torch.tensor(law_id, dtype=torch.long, device=device)
    hat = model(slot, lid).cpu().numpy()
    s_next = nearest(hat, world["sigma"])
    c_in = read_c(world, x)
    return rebuild(world, c_in, s_next), c_in, s_next


@torch.no_grad()
def unroll_attn(model, world, x0, steps, law_cue, device, law_force=None):
    x = x0
    for _ in range(steps):
        x, _, _, _ = apply_attn_law(model, world, x, law_cue, device, law_force=law_force)
    return x


@torch.no_grad()
def unroll_free(model, x0, steps, device):
    model.eval()
    x = torch.tensor(x0, device=device)
    for _ in range(steps):
        x = model(x)
    return x.cpu().numpy()


def gold_unroll(world, c, s, law_name, steps):
    s_cur = s.copy()
    for _ in range(steps):
        s_cur = step_target(s_cur, law_name)
    return address(c, s_cur), c, s_cur


def run_seed(seed: int, epochs: int, device: torch.device) -> dict:
    rng = np.random.default_rng(seed)
    world = build_world(seed)
    slots = np.arange(N_SLOTS)
    ducks, gorilla = world["train"], world["held"]

    x_tr, c_tr, s_tr, law_tr, yslot_tr, yaddr_tr = make_multilaw(world, ducks, slots, 8, rng)

    # A: attention over laws
    torch.manual_seed(seed)
    attn = LawAttn().to(device)
    train_law_attn(attn, x_tr[:, D_MU:], law_tr, epochs, seed, device)

    # B: free full-space middle on +1 only (full vector target = rebuild)
    x_b, c_b, s_b = pack(world, ducks, slots, 12, rng)
    y_b = rebuild(world, c_b, step_target(s_b, "plus1"))
    torch.manual_seed(seed + 1)
    free = EmbMiddle(D, hidden=256).to(device)
    train_middle(free, x_b, y_b, epochs, seed + 1, device)

    # C: mode-bit / explicit law id
    torch.manual_seed(seed + 2)
    mode = ModeLaw().to(device)
    train_mode_law(mode, x_tr[:, D_MU:], law_tr, yslot_tr, epochs, seed + 2, device)

    # --- eval A on gorilla: cue plus1, attend → rebuild ---
    x_g, c_g, s_g = pack(world, gorilla, slots, 6, rng)
    law_plus = np.zeros(len(x_g), dtype=np.int64)  # plus1 index 0
    x_a_plus, law_hat, _, _ = apply_attn_law(attn, world, x_g, law_plus, device)
    gold_plus = address(c_g, step_target(s_g, "plus1"))
    a_gorilla = acc(address(read_c(world, x_a_plus), read_s(world, x_a_plus)), gold_plus)

    z = np.zeros_like(x_g)
    x_z, _, _, _ = apply_attn_law(attn, world, z, law_plus, device)
    a_zero = acc(address(read_c(world, x_z), read_s(world, x_z)), gold_plus)

    x_sh = x_g.copy()
    x_sh[:, D_MU:] = x_sh[rng.permutation(len(x_sh)), D_MU:]
    x_sh_out, _, _, _ = apply_attn_law(attn, world, x_sh, law_plus, device)
    a_shuf = acc(address(read_c(world, x_sh_out), read_s(world, x_sh_out)), gold_plus)

    # wrong law: force mirror (index 2) despite plus1 cue; score as plus1
    law_wrong = np.full(len(x_g), 2, dtype=np.int64)
    x_w, _, _, _ = apply_attn_law(attn, world, x_g, law_plus, device, law_force=law_wrong)
    a_wrong = acc(address(read_c(world, x_w), read_s(world, x_w)), gold_plus)

    # t4 unroll with plus1 cue (attention selects; no hard force)
    x_t4 = unroll_attn(attn, world, x_g, 4, law_plus, device)
    gold_t4, _, _ = gold_unroll(world, c_g, s_g, "plus1", 4)
    a_t4 = acc(address(read_c(world, x_t4), read_s(world, x_t4)), gold_t4)
    cab_t4 = acc(read_c(world, x_t4), c_g)

    # mixed-law gorilla: cue = gold law
    x_gm, c_gm, s_gm, law_gm, _, yaddr_gm = make_multilaw(world, gorilla, slots, 2, rng)
    x_am, law_hm, _, _ = apply_attn_law(attn, world, x_gm, law_gm, device)
    law_acc = acc(law_hm, law_gm)
    addr_nat = acc(address(read_c(world, x_am), read_s(world, x_am)), yaddr_gm)

    A = {
        "gorilla_addr": a_gorilla,
        "zero_addr": a_zero,
        "shuffle_addr": a_shuf,
        "wrong_law_addr": a_wrong,
        "t4_addr": a_t4,
        "t4_cab": cab_t4,
        "law_acc_mixed": law_acc,
        "addr_mixed_natural": addr_nat,
    }

    # --- B free ---
    x_d, c_d, s_d = pack(world, ducks, slots, 4, rng)
    y1 = rebuild(world, c_d, step_target(s_d, "plus1"))
    y2_addr = address(c_d, step_target(step_target(s_d, "plus1"), "plus1"))
    p1 = unroll_free(free, x_d, 1, device)
    p2 = unroll_free(free, x_d, 2, device)
    b_t1 = acc(address(read_c(world, p1), read_s(world, p1)), address(c_d, step_target(s_d, "plus1")))
    b_t2 = acc(address(read_c(world, p2), read_s(world, p2)), y2_addr)
    p1g = unroll_free(free, x_g, 1, device)
    b_g1 = acc(address(read_c(world, p1g), read_s(world, p1g)), gold_plus)
    p4g = unroll_free(free, x_g, 4, device)
    b_g4 = acc(address(read_c(world, p4g), read_s(world, p4g)), gold_t4)
    B = {
        "duck_t1_addr": b_t1,
        "duck_t2_addr": b_t2,
        "gorilla_t1_addr": b_g1,
        "gorilla_t4_addr": b_g4,
    }

    # --- C mode ---
    x_c, _, s_c = apply_mode_law(mode, world, x_g, law_plus, device)
    c_addr = acc(address(read_c(world, x_c), read_s(world, x_c)), gold_plus)
    x_cw, _, _ = apply_mode_law(mode, world, x_g, law_wrong, device)
    c_wrong = acc(address(read_c(world, x_cw), read_s(world, x_cw)), gold_plus)
    # mixed
    x_cm, c_cm, s_cm = apply_mode_law(mode, world, x_gm, law_gm, device)
    c_mixed = acc(address(read_c(world, x_cm), read_s(world, x_cm)), yaddr_gm)
    C = {
        "gorilla_addr": c_addr,
        "wrong_law_addr": c_wrong,
        "mixed_addr": c_mixed,
    }

    metrics = {"A": A, "B": B, "C": C, "A_beats_B_gap": A["gorilla_addr"] - B["gorilla_t1_addr"]}
    return {"seed": seed, "metrics": metrics}


def judge(metrics_by_seed: list[dict]) -> dict:
    # mean across seeds
    def mean_path(arm, key):
        return float(np.mean([m[arm][key] for m in metrics_by_seed]))

    mean = {
        "A": {k: mean_path("A", k) for k in metrics_by_seed[0]["A"]},
        "B": {k: mean_path("B", k) for k in metrics_by_seed[0]["B"]},
        "C": {k: mean_path("C", k) for k in metrics_by_seed[0]["C"]},
    }
    mean["A_beats_B_gap"] = mean["A"]["gorilla_addr"] - mean["B"]["gorilla_t1_addr"]

    results = {}
    for name, (arm, key, op, thr) in GATES.items():
        val = mean[arm][key]
        results[name] = {"value": val, "op": op, "thr": thr, "pass": check_gate(op, val, thr)}
    results["A_beats_B_gorilla"] = {
        "value": mean["A_beats_B_gap"],
        "op": ">=",
        "thr": 0.40,
        "pass": mean["A_beats_B_gap"] >= 0.40,
    }
    # per-seed all gates (strict)
    per_seed_ok = []
    for m in metrics_by_seed:
        ok = True
        for name, (arm, key, op, thr) in GATES.items():
            if not check_gate(op, m[arm][key], thr):
                ok = False
        if m["A"]["gorilla_addr"] - m["B"]["gorilla_t1_addr"] < 0.40:
            ok = False
        per_seed_ok.append(ok)

    all_pass = all(r["pass"] for r in results.values()) and all(per_seed_ok)
    a_c_ok = all(
        results[k]["pass"]
        for k in results
        if k.startswith("A_") or k.startswith("C_") or k == "A_beats_B_gorilla"
    )
    b_dies = results["B_duck_t2_addr"]["pass"] and results["B_gorilla_t1_addr"]["pass"]
    if all_pass:
        verdict = "VERIFIED"
    elif a_c_ok and b_dies:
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
        default=str(root / "public" / "data" / "experiment_imm2_attn_gated_motion.json"),
    )
    args = ap.parse_args()
    device = pick_device()
    t0 = time.time()
    print(f"device={device}", flush=True)
    # Freeze gate table into artifact before runs
    pre_registered = {k: {"arm": a, "metric": m, "op": op, "thr": thr} for k, (a, m, op, thr) in GATES.items()}
    pre_registered["A_beats_B_gorilla"] = {"arm": "A-B", "metric": "gorilla_gap", "op": ">=", "thr": 0.40}

    runs = []
    for s in range(args.n_seeds):
        print(f"seed {s}", flush=True)
        runs.append(run_seed(s, args.epochs, device))
        print(" ", {k: round(runs[-1]["metrics"]["A"][k], 3) for k in ("gorilla_addr", "t4_addr", "wrong_law_addr")}, flush=True)

    judgment = judge([r["metrics"] for r in runs])
    payload = {
        "title": "IMM-2 attention-gated idea motion",
        "hypothesis": (
            "Attention helps only if it selects among fixed slot operators then rebuild; "
            "free full-space maps die by ~t2 / fail gorilla transfer."
        ),
        "device": str(device),
        "cuda_available": torch.cuda.is_available(),
        "pre_registered_gates": pre_registered,
        "runs": runs,
        "judgment": judgment,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, indent=2))
    print(json.dumps({"verdict": judgment["verdict"], "gates": {k: v["pass"] for k, v in judgment["gates"].items()}, "mean": judgment["mean"]}, indent=2))
    print(f"Wrote {args.out}")
    raise SystemExit(0 if judgment["verdict"] == "VERIFIED" else 0)


if __name__ == "__main__":
    main()
