#!/usr/bin/env python3
"""
English harness + fixed law-bank next-idea dynamics.

Claim
  On the open-English GeometryTokenizer lattice (frozen μ/σ), next-idea
  dynamics = choose a bank law → rebuild x'=μ_c+σ_s'. Mode/attn chooser
  beats free EmbMiddle on held cabinets; traps collapse; registered-word
  emit from predicted address works when the drawer is occupied.

Laws: plus1, plus3, mirror, synonym_stay, hypernym_move (pair-parent).

Compare
  - free EmbMiddle on the same (x → law-rebuild) pairs
  - prior open-walks baseline numbers (reference only; no public-beat claim
    unless continuity_with_published and no leak flags)

PRE-REGISTERED GATES (do not edit after first run)
  mode_duck_t1_addr      >= 0.90
  mode_duck_t4_addr      >= 0.80
  mode_gorilla_addr      >= 0.85
  mode_held_drawer_addr  >= 0.80
  mode_duck_t1_word      >= 0.70   # registered canonical word @ predicted addr
  mode_zero_addr         <= 0.08
  mode_shuffle_addr      <= 0.20
  mode_wrong_law_addr    <= 0.25
  attn_gorilla_addr      >= 0.85
  free_gorilla_addr      <= 0.40   # free must not count as a win
  mode_beats_free        mode_gorilla >= free_gorilla + 0.40
  mu_sigma_frozen        true

Verdict
  VERIFIED — all gates every seed
  PARTIAL  — core (duck t1/t4, gorilla, traps, free-not-win) pass; ≤1 soft fail
  NOT_VERIFIED — otherwise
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

from experiment_open_english_walks_compare import (
    EmbMiddle,
    build_open_english_tokenizer,
    train_middle,
)

LAWS = ("plus1", "plus3", "mirror", "synonym_stay", "hypernym_move")

# Published open-walks headline (reference only)
OPEN_WALKS_PUBLISHED = {
    "all_held_cos": 0.8725821673870087,
    "half_held_cos": 0.06415608711540699,
    "half_icl_held_cos": 0.7965584993362427,
    "source": "public/data/experiment_open_english_walks_compare.published.json",
}

GATES = {
    "mode_duck_t1_addr": ("mode", "duck_t1_addr", ">=", 0.90),
    "mode_duck_t4_addr": ("mode", "duck_t4_addr", ">=", 0.80),
    "mode_gorilla_addr": ("mode", "gorilla_addr", ">=", 0.85),
    "mode_held_drawer_addr": ("mode", "held_drawer_addr", ">=", 0.80),
    "mode_duck_t1_word": ("mode", "duck_t1_word", ">=", 0.70),
    "mode_zero_addr": ("mode", "zero_addr", "<=", 0.08),
    "mode_shuffle_addr": ("mode", "shuffle_addr", "<=", 0.20),
    "mode_wrong_law_addr": ("mode", "wrong_law_addr", "<=", 0.25),
    "attn_gorilla_addr": ("attn", "gorilla_addr", ">=", 0.85),
    "free_gorilla_addr": ("free", "gorilla_addr", "<=", 0.40),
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
    p = np.arange(n_cab, dtype=np.int64)
    p[1::2] = p[1::2] - 1
    return p


def apply_law(c, s, kind, parent, n_slots):
    c = np.asarray(c, dtype=np.int64)
    s = np.asarray(s, dtype=np.int64)
    if kind == "plus1":
        return c, (s + 1) % n_slots
    if kind == "plus3":
        return c, (s + 3) % n_slots
    if kind == "mirror":
        return c, (n_slots - s) % n_slots
    if kind == "synonym_stay":
        return c, s
    if kind == "hypernym_move":
        return parent[c], s
    raise ValueError(kind)


def addr_of(c, s, n_slots):
    return (np.asarray(c, dtype=np.int64) * n_slots + np.asarray(s, dtype=np.int64)).astype(np.int64)


def rebuild_tok(tok, c, s):
    a = addr_of(c, s, tok.n_slots)
    return tok.compose(a, add_noise=False).astype(np.float32)


def encode_cs(tok, x):
    a = tok.encode_vec(x, method="factorized")
    c = a // tok.n_slots
    s = a % tok.n_slots
    return a.astype(np.int64), c.astype(np.int64), s.astype(np.int64)


def registered_word_acc(tok, pred_addr, gold_addr):
    """Canonical word match where gold address has a registered word."""
    ok, n = 0, 0
    for pa, ga in zip(pred_addr.tolist(), gold_addr.tolist()):
        gw = tok.addr_to_canonical.get(int(ga))
        if gw is None:
            continue
        n += 1
        pw = tok.addr_to_canonical.get(int(pa))
        if pw == gw:
            ok += 1
    return float(ok / n) if n else float("nan"), n


def acc(a, b) -> float:
    return float((np.asarray(a) == np.asarray(b)).mean())


class AttnChooser(nn.Module):
    def __init__(self, d_slot: int, n_laws: int = len(LAWS)):
        super().__init__()
        self.cue = nn.Embedding(n_laws, 32)
        self.query = nn.Sequential(nn.Linear(d_slot + 32, 64), nn.GELU(), nn.Linear(64, 32))
        self.law_emb = nn.Embedding(n_laws, 32)
        self.n_laws = n_laws

    def forward(self, slot: torch.Tensor, law_cue: torch.Tensor) -> torch.Tensor:
        q = self.query(torch.cat((slot, self.cue(law_cue.long())), dim=-1))
        return (q @ self.law_emb.weight.T) / (32**0.5)


def slot_features(tok, x, c):
    """Residual after subtracting μ_c — slot proxy on additive lattice."""
    return (x - tok.mu[c]).astype(np.float32)


def sample_addrs(tok, cabs, slots, n, rng):
    cabs = np.asarray(cabs, dtype=np.int64)
    slots = np.asarray(slots, dtype=np.int64)
    c = rng.choice(cabs, size=n)
    s = rng.choice(slots, size=n)
    a = addr_of(c, s, tok.n_slots)
    x = tok.compose(a, add_noise=True, rng=rng).astype(np.float32)
    return x, c, s, a


def make_law_batch(tok, cabs, slots, n_per_law, parent, rng):
    xs, cs, ss, laws, yaddr = [], [], [], [], []
    for li, name in enumerate(LAWS):
        x, c, s, _ = sample_addrs(tok, cabs, slots, n_per_law, rng)
        cp, sp = apply_law(c, s, name, parent, tok.n_slots)
        xs.append(x)
        cs.append(c)
        ss.append(s)
        laws.append(np.full(n_per_law, li, dtype=np.int64))
        yaddr.append(addr_of(cp, sp, tok.n_slots))
    return (
        np.concatenate(xs),
        np.concatenate(cs),
        np.concatenate(ss),
        np.concatenate(laws),
        np.concatenate(yaddr),
    )


def train_attn(model, slot, law_id, epochs, seed, device):
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    g = torch.Generator().manual_seed(seed)
    st, lt = torch.tensor(slot), torch.tensor(law_id, dtype=torch.long)
    model.train()
    for _ in range(epochs):
        loader = DataLoader(TensorDataset(st, lt), batch_size=256, shuffle=True, generator=g)
        for sb, lb in loader:
            sb, lb = sb.to(device), lb.to(device)
            loss = F.cross_entropy(model(sb, lb), lb)
            opt.zero_grad()
            loss.backward()
            opt.step()


def apply_mode(tok, parent, x, law_id, law_force=None):
    law = np.asarray(law_force if law_force is not None else law_id, dtype=np.int64)
    _, c, s = encode_cs(tok, x)
    c_out = np.empty_like(c)
    s_out = np.empty_like(s)
    for i, li in enumerate(law):
        co, so = apply_law(c[i : i + 1], s[i : i + 1], LAWS[int(li)], parent, tok.n_slots)
        c_out[i] = int(np.asarray(co).reshape(-1)[0])
        s_out[i] = int(np.asarray(so).reshape(-1)[0])
    return rebuild_tok(tok, c_out, s_out), addr_of(c_out, s_out, tok.n_slots), c_out, s_out, law


@torch.no_grad()
def apply_attn(model, tok, parent, x, law_cue, device, law_force=None):
    model.eval()
    _, c, s = encode_cs(tok, x)
    slot = torch.tensor(slot_features(tok, x, c), device=device)
    cue = torch.tensor(law_cue, dtype=torch.long, device=device)
    logits = model(slot, cue)
    law = (
        logits.argmax(-1).cpu().numpy().astype(np.int64)
        if law_force is None
        else np.asarray(law_force, dtype=np.int64)
    )
    c_out = np.empty_like(c)
    s_out = np.empty_like(s)
    for i, li in enumerate(law):
        co, so = apply_law(c[i : i + 1], s[i : i + 1], LAWS[int(li)], parent, tok.n_slots)
        c_out[i] = int(np.asarray(co).reshape(-1)[0])
        s_out[i] = int(np.asarray(so).reshape(-1)[0])
    return rebuild_tok(tok, c_out, s_out), addr_of(c_out, s_out, tok.n_slots), c_out, s_out, law


def run_seed(seed, args, device) -> dict:
    rng = np.random.default_rng(seed)
    tok, ameta = build_open_english_tokenizer(
        Path(args.words),
        args.n_vocab,
        args.n_cabinets,
        args.n_slots,
        args.d,
        seed,
    )
    mu0, sig0 = tok.mu.copy(), tok.sigma.copy()
    parent = make_parent(tok.n_cabinets)

    # Cabinet / drawer splits
    n_duck = int(tok.n_cabinets * 0.75)
    ducks = np.arange(0, n_duck)
    gorilla = np.arange(n_duck, tok.n_cabinets)
    train_slots = np.arange(0, max(1, tok.n_slots - 4))
    held_slots = np.arange(max(1, tok.n_slots - 4), tok.n_slots)
    if len(held_slots) == 0:
        held_slots = np.array([tok.n_slots - 1])

    n_per = args.n_per_law
    x_tr, c_tr, s_tr, law_tr, yaddr_tr = make_law_batch(
        tok, ducks, train_slots, n_per, parent, rng
    )

    # Attn chooser
    torch.manual_seed(seed)
    attn = AttnChooser(d_slot=tok.d, n_laws=len(LAWS)).to(device)
    train_attn(attn, slot_features(tok, x_tr, c_tr), law_tr, args.epochs, seed, device)

    # Free EmbMiddle control: plus1 rebuild targets only
    x_b, c_b, s_b, _ = sample_addrs(tok, ducks, train_slots, n_per * 3, rng)
    cp, sp = apply_law(c_b, s_b, "plus1", parent, tok.n_slots)
    y_b = rebuild_tok(tok, cp, sp)
    torch.manual_seed(seed + 2)
    free = EmbMiddle(tok.d, hidden=256).to(device)
    train_middle(free, x_b, y_b, args.epochs, seed + 2, device)

    plus1 = LAWS.index("plus1")
    wrong = LAWS.index("mirror")

    def mode_fn(x, law_id, law_force=None):
        return apply_mode(tok, parent, x, law_id, law_force=law_force)

    def attn_fn(x, law_id, law_force=None):
        return apply_attn(attn, tok, parent, x, law_id, device, law_force=law_force)

    def duck_horizon(apply_fn):
        x, c, s, _ = sample_addrs(tok, ducks, train_slots, args.n_eval, rng)
        out = {}
        for t in (1, 4):
            x_cur = x
            lid = np.full(len(x), plus1, dtype=np.int64)
            for _ in range(t):
                x_cur, _, _, _, _ = apply_fn(x_cur, lid)
            gc, gs = c.copy(), s.copy()
            for _ in range(t):
                gc, gs = apply_law(gc, gs, "plus1", parent, tok.n_slots)
            gold = addr_of(gc, gs, tok.n_slots)
            pred_a, _, _ = encode_cs(tok, x_cur)
            # after rebuild path, prefer returned addr — re-encode for honesty
            out[f"duck_t{t}_addr"] = acc(pred_a, gold)
            if t == 1:
                wacc, n_w = registered_word_acc(tok, pred_a, gold)
                out["duck_t1_word"] = wacc
                out["duck_t1_word_n"] = n_w
        return out

    def transfer_traps(apply_fn):
        x, c, s, _ = sample_addrs(tok, gorilla, train_slots, args.n_eval, rng)
        lid = np.full(len(x), plus1, dtype=np.int64)
        _, pred_a, _, _, _ = apply_fn(x, lid)
        gc, gs = apply_law(c, s, "plus1", parent, tok.n_slots)
        gold = addr_of(gc, gs, tok.n_slots)
        gorilla_addr = acc(pred_a, gold)
        wacc, n_w = registered_word_acc(tok, pred_a, gold)

        xh, ch, sh, _ = sample_addrs(tok, ducks, held_slots, args.n_eval, rng)
        _, pa_h, _, _, _ = apply_fn(xh, np.full(len(xh), plus1, dtype=np.int64))
        gch, gsh = apply_law(ch, sh, "plus1", parent, tok.n_slots)
        held_drawer = acc(pa_h, addr_of(gch, gsh, tok.n_slots))

        z = np.zeros_like(x)
        _, paz, _, _, _ = apply_fn(z, lid)
        zero_addr = acc(paz, gold)

        x_sh = x.copy()
        # shuffle residual / full x rows
        x_sh = x_sh[rng.permutation(len(x_sh))]
        _, pas, _, _, _ = apply_fn(x_sh, lid)
        shuffle_addr = acc(pas, gold)

        _, paw, _, _, _ = apply_fn(x, lid, law_force=np.full(len(x), wrong, dtype=np.int64))
        wrong_addr = acc(paw, gold)

        # synonym / hypernym spot
        xs, cs, ss, _ = sample_addrs(tok, ducks, train_slots, max(64, args.n_eval // 2), rng)
        syn_li = LAWS.index("synonym_stay")
        _, pa_syn, _, _, _ = apply_fn(xs, np.full(len(xs), syn_li, dtype=np.int64))
        gcs, gss = apply_law(cs, ss, "synonym_stay", parent, tok.n_slots)
        syn_addr = acc(pa_syn, addr_of(gcs, gss, tok.n_slots))
        hy_li = LAWS.index("hypernym_move")
        _, pa_hy, _, _, _ = apply_fn(xs, np.full(len(xs), hy_li, dtype=np.int64))
        gch2, gsh2 = apply_law(cs, ss, "hypernym_move", parent, tok.n_slots)
        hyp_addr = acc(pa_hy, addr_of(gch2, gsh2, tok.n_slots))

        return {
            "gorilla_addr": gorilla_addr,
            "gorilla_word": wacc,
            "gorilla_word_n": n_w,
            "held_drawer_addr": held_drawer,
            "zero_addr": zero_addr,
            "shuffle_addr": shuffle_addr,
            "wrong_law_addr": wrong_addr,
            "synonym_addr": syn_addr,
            "hypernym_addr": hyp_addr,
        }

    mode_m = {**duck_horizon(mode_fn), **transfer_traps(mode_fn)}
    attn_m = {**duck_horizon(attn_fn), **transfer_traps(attn_fn)}

    @torch.no_grad()
    def free_unroll(x0, steps):
        free.eval()
        xt = torch.tensor(x0, device=device)
        for _ in range(steps):
            xt = free(xt)
        return xt.cpu().numpy()

    xg, cg, sg, _ = sample_addrs(tok, gorilla, train_slots, args.n_eval, rng)
    p1 = free_unroll(xg, 1)
    pa, _, _ = encode_cs(tok, p1)
    gc, gs = apply_law(cg, sg, "plus1", parent, tok.n_slots)
    free_g = acc(pa, addr_of(gc, gs, tok.n_slots))

    xd, cd, sd, _ = sample_addrs(tok, ducks, train_slots, args.n_eval, rng)
    p1d = free_unroll(xd, 1)
    pad, _, _ = encode_cs(tok, p1d)
    gcd, gsd = apply_law(cd, sd, "plus1", parent, tok.n_slots)
    free_d1 = acc(pad, addr_of(gcd, gsd, tok.n_slots))
    p4d = free_unroll(xd, 4)
    pa4, _, _ = encode_cs(tok, p4d)
    gc4, gs4 = cd.copy(), sd.copy()
    for _ in range(4):
        gc4, gs4 = apply_law(gc4, gs4, "plus1", parent, tok.n_slots)
    free_d4 = acc(pa4, addr_of(gc4, gs4, tok.n_slots))
    free_w, free_wn = registered_word_acc(tok, pad, addr_of(gcd, gsd, tok.n_slots))

    free_m = {
        "gorilla_addr": free_g,
        "duck_t1_addr": free_d1,
        "duck_t4_addr": free_d4,
        "duck_t1_word": free_w,
        "duck_t1_word_n": free_wn,
    }

    frozen = bool(np.allclose(tok.mu, mu0) and np.allclose(tok.sigma, sig0))
    return {
        "seed": seed,
        "assignment_rt": ameta["roundtrip_factorized"],
        "occupancy": ameta["occupancy"],
        "metrics": {
            "mode": mode_m,
            "attn": attn_m,
            "free": free_m,
            "mode_beats_free_gap": mode_m["gorilla_addr"] - free_m["gorilla_addr"],
            "mu_sigma_frozen": frozen,
        },
    }


def judge(metrics_by_seed: list[dict]) -> dict:
    def mean_path(arm, key):
        vals = [m[arm][key] for m in metrics_by_seed if key in m[arm]]
        vals = [v for v in vals if v == v]  # drop nan
        return float(np.mean(vals)) if vals else float("nan")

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
        ok = all(check_gate(op, m[arm][key], thr) for _, (arm, key, op, thr) in GATES.items())
        if m["mode"]["gorilla_addr"] - m["free"]["gorilla_addr"] < 0.40:
            ok = False
        if not m["mu_sigma_frozen"]:
            ok = False
        per_seed_ok.append(ok)

    all_pass = all(r["pass"] for r in results.values()) and all(per_seed_ok)
    core = [
        "mode_duck_t1_addr",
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
    soft = ["mode_held_drawer_addr", "mode_duck_t1_word", "attn_gorilla_addr"]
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
    ap.add_argument("--words", default="/tmp/words_alpha.txt")
    ap.add_argument("--n-vocab", type=int, default=10000)
    ap.add_argument("--n-cabinets", type=int, default=256)
    ap.add_argument("--n-slots", type=int, default=16)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--n-per-law", type=int, default=400)
    ap.add_argument("--n-eval", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--n-seeds", type=int, default=2)
    ap.add_argument(
        "--out",
        default=str(root / "public" / "data" / "experiment_english_law_bank_dynamics.json"),
    )
    args = ap.parse_args()
    device = pick_device()
    t0 = time.time()
    print(f"device={device}", flush=True)

    # continuity: published open-walks used n_vocab=20000; we use args.n_vocab
    continuity = (
        args.n_vocab == 20000
        and args.n_cabinets == 256
        and args.n_slots == 16
        and args.d == 64
        and Path(args.words).exists()
    )

    pre = {k: {"arm": a, "metric": m, "op": op, "thr": thr} for k, (a, m, op, thr) in GATES.items()}
    pre["mode_beats_free"] = {"arm": "mode-free", "metric": "gorilla_gap", "op": ">=", "thr": 0.40}

    runs = []
    for s in range(args.n_seeds):
        print(f"seed {s}", flush=True)
        runs.append(run_seed(s, args, device))
        m = runs[-1]["metrics"]
        print(
            " ",
            {
                "mode_g": round(m["mode"]["gorilla_addr"], 3),
                "mode_t4": round(m["mode"]["duck_t4_addr"], 3),
                "mode_w": round(m["mode"]["duck_t1_word"], 3) if m["mode"]["duck_t1_word"] == m["mode"]["duck_t1_word"] else None,
                "free_g": round(m["free"]["gorilla_addr"], 3),
            },
            flush=True,
        )

    judgment = judge([r["metrics"] for r in runs])
    # Public-beat hygiene
    public_beat_claim = False  # never claim unless continuity + no leak; this task isn't a walks re-race

    payload = {
        "title": "English harness fixed law-bank next-idea dynamics",
        "claim": (
            "Frozen-μ/σ English lattice + law bank + rebuild teaches next-idea motion; "
            "free EmbMiddle must not win held transfer; registered-word eval included."
        ),
        "device": str(device),
        "cuda_available": torch.cuda.is_available(),
        "laws": list(LAWS),
        "budget": {
            "n_vocab": args.n_vocab,
            "n_cabinets": args.n_cabinets,
            "n_slots": args.n_slots,
            "d": args.d,
            "n_per_law": args.n_per_law,
            "epochs": args.epochs,
            "n_seeds": args.n_seeds,
            "words": args.words,
        },
        "continuity_with_published": continuity,
        "continuity_reason": (
            "Same n_vocab=20k / cabinets / slots / d as open-walks published"
            if continuity
            else "Reduced or mismatched budget vs open-walks published — do not claim public beat"
        ),
        "public_beat_claim": public_beat_claim,
        "open_walks_baseline_reference": OPEN_WALKS_PUBLISHED,
        "pre_registered_gates": pre,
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
                "continuity_with_published": continuity,
                "public_beat_claim": public_beat_claim,
                "gates": {k: v["pass"] for k, v in judgment["gates"].items()},
                "mean_mode_gorilla": judgment["mean"]["mode"]["gorilla_addr"],
                "mean_free_gorilla": judgment["mean"]["free"]["gorilla_addr"],
                "mean_mode_word": judgment["mean"]["mode"]["duck_t1_word"],
            },
            indent=2,
        )
    )
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
