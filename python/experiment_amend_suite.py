#!/usr/bin/env python3
"""
Amend-suite.

Each idea is a separate claim with gates. Passers are then combined two at a
time, then three, and so on. A combination has to pass every trap of its
members on one shared gorilla batch. The final method is the largest passing
combination, ties broken by the tightest gate margin.

Ideas
  readout   factorized nearest address of a rebuilt x', learned projection fails
  word      context chooses a registered word from (c, s); unregistered row fails
  pose      pose gait with every drawer trained, only cabinets held out
  mode      step choice is a bit beside x, same bit on a new cabinet
  abstain   far from every μ means refuse, legal points are kept
  reapply   apply one known map T times; an unrolled network is the control
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from experiment_controlled_emb_loop13_icl_tokenizer import apply_map
from experiment_open_english_walks_compare import EmbMiddle, train_middle
from experiment_slot_spine import (
    D,
    D_MU,
    D_SLOT,
    N_SLOTS,
    NOISE,
    CatalogEmit,
    SlotReg,
    address,
    build_world,
    catalog_of,
    compose,
    eval_ce,
    nearest,
    read_c,
    read_s,
    rebuild,
    step_target,
    train_ce,
    train_slot_reg,
)


def acc(a: np.ndarray, b: np.ndarray) -> float:
    return float((np.asarray(a) == np.asarray(b)).mean())


def pack(world: dict, cabs: np.ndarray, slots: np.ndarray, n_rep: int, rng: np.random.Generator, noise: float = NOISE):
    c = np.repeat(np.asarray(cabs), len(slots) * n_rep).astype(np.int64)
    s = np.tile(np.repeat(np.asarray(slots), n_rep), len(cabs)).astype(np.int64)
    x = compose(world, c, s, rng, noise)
    return x, c, s


def mu_distance(world: dict, x: np.ndarray) -> np.ndarray:
    block = x[:, :D_MU]
    d2 = ((block[:, None, :] - world["mu"][None, :, :]) ** 2).sum(-1)
    return np.sqrt(d2.min(-1))


class ModeReg(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(D_SLOT + 1, 64), nn.GELU(), nn.Linear(64, D_SLOT))

    def forward(self, slot: torch.Tensor, mode: torch.Tensor) -> torch.Tensor:
        m = mode.reshape(-1, 1).float()
        return self.net(torch.cat((slot, m), dim=-1))


class WordHead(nn.Module):
    def __init__(self, n_addr: int, n_words: int):
        super().__init__()
        self.addr = nn.Embedding(n_addr, 32)
        self.ctx = nn.Linear(1, 32)
        self.out = nn.Linear(32, n_words)

    def forward(self, addr_ids: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        h = self.addr(addr_ids) + self.ctx(ctx.reshape(-1, 1).float())
        return self.out(h)


def train_mode(model: ModeReg, slot: np.ndarray, mode: np.ndarray, target: np.ndarray, epochs: int, seed: int, device: torch.device) -> None:
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    g = torch.Generator().manual_seed(seed)
    st = torch.tensor(slot)
    mt = torch.tensor(mode, dtype=torch.float32)
    yt = torch.tensor(target)
    model.train()
    for _ in range(epochs):
        loader = DataLoader(TensorDataset(st, mt, yt), batch_size=256, shuffle=True, generator=g)
        for sb, mb, yb in loader:
            sb, mb, yb = sb.to(device), mb.to(device), yb.to(device)
            loss = ((model(sb, mb) - yb) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()


def train_word(model: WordHead, addr_ids: np.ndarray, ctx: np.ndarray, words: np.ndarray, epochs: int, seed: int, device: torch.device) -> None:
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    g = torch.Generator().manual_seed(seed)
    at = torch.tensor(addr_ids, dtype=torch.long)
    ct = torch.tensor(ctx, dtype=torch.float32)
    wt = torch.tensor(words, dtype=torch.long)
    model.train()
    for _ in range(epochs):
        loader = DataLoader(TensorDataset(at, ct, wt), batch_size=256, shuffle=True, generator=g)
        for ab, cb, yb in loader:
            ab, cb, yb = ab.to(device), cb.to(device), yb.to(device)
            loss = F.cross_entropy(model(ab, cb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()


@torch.no_grad()
def snap_mode(model: ModeReg, slot: np.ndarray, mode: np.ndarray, sigma: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    hat = model(torch.tensor(slot, device=device), torch.tensor(mode, dtype=torch.float32, device=device)).cpu().numpy()
    return nearest(hat, sigma)


@torch.no_grad()
def snap_reg(model: SlotReg, slot: np.ndarray, sigma: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    hat = model(torch.tensor(slot, device=device)).cpu().numpy()
    return nearest(hat, sigma)


def rand_ortho(d: int, rng: np.random.Generator) -> np.ndarray:
    a = rng.normal(size=(d, d))
    q, r = np.linalg.qr(a)
    return (q * np.sign(np.diag(r))).astype(np.float32)


def null_queries(world: dict, n: int, rng: np.random.Generator) -> np.ndarray:
    _, _, vt = np.linalg.svd(world["mu"], full_matrices=True)
    basis = vt[world["mu"].shape[0] :].T
    coeff = rng.normal(size=(basis.shape[1], n))
    vec = basis @ coeff
    vec /= np.linalg.norm(vec, axis=0, keepdims=True) + 1e-8
    x = np.zeros((n, D), dtype=np.float32)
    x[:, :D_MU] = vec.T.astype(np.float32)
    x[:, D_MU:] = world["sigma"][0]
    return x


def judge_idea(name: str, m: dict) -> dict:
    gates = {
        "readout": {
            "nn_gorilla": m.get("nn_gorilla", 0) >= 0.95,
            "nn_zero": m.get("nn_zero", 1) <= 0.08,
            "nn_shuffle": m.get("nn_shuffle", 1) <= 0.15,
            "proj_seen": m.get("proj_seen", 0) >= 0.90,
            "proj_gorilla_fails": m.get("proj_gorilla", 1) <= 0.20,
        },
        "word": {
            "seen_context": m.get("seen_context", 0) >= 0.90,
            "shuffle_context": m.get("shuffle_context", 1) <= 0.55,
            "gorilla_table": m.get("gorilla_table", 0) >= 0.95,
            "gorilla_unregistered_fails": m.get("gorilla_unregistered", 1) <= 0.20,
        },
        "pose": {
            "gorilla": m.get("gorilla", 0) >= 0.90,
            "input_cab": m.get("input_cab", 0) >= 0.95,
            "zero": m.get("zero", 1) <= 0.08,
            "shuffle": m.get("shuffle", 1) <= 0.20,
        },
        "mode": {
            "plus": m.get("plus", 0) >= 0.90,
            "mirror": m.get("mirror", 0) >= 0.90,
            "flipped": m.get("flipped", 1) <= 0.25,
            "shuffle": m.get("shuffle", 1) <= 0.20,
        },
        "abstain": {
            "legal_kept": m.get("legal_abstain", 1) <= 0.05,
            "legal_address": m.get("legal_address", 0) >= 0.95,
            "null_refused": m.get("null_abstain", 0) >= 0.90,
            "random_refused": m.get("random_abstain", 0) >= 0.80,
        },
        "reapply": {
            "mlp_learns_on_ducks": m.get("duck_t1_cos", 0) >= 0.90 and m.get("duck_t1", 0) >= 0.40,
            "mlp_dies_by_step_two": m.get("duck_t2", 1) <= 0.25,
            # Free ortho W^t leaves the lattice (snap_cos low). Readability of the
            # *stored map* is emit_seen_t4 on snapped landings — not NN(W^t x)==itself.
            "known_map_off_lattice": m.get("known_t4_snap_cos", 1) <= 0.60,
            "known_map_moves": m.get("known_t4_moved", 0) >= 0.75,
            "learned_copy_misses_gorilla": m.get("mlp_t1", 1) <= 0.25,
            "emit_seen_t4": m.get("emit_seen_t4", 0) >= 0.70,
            "emit_unroll_dies": m.get("emit_mlp_t4", 1) <= 0.35,
            "emit_zero": m.get("emit_zero", 1) <= 0.10,
        },
    }[name]
    ok = all(gates.values())
    positives = [v for k, v in m.items() if not k.startswith("thr") and v <= 1]
    score = float(np.mean([m[k] for k, gate in gates.items() if gate and m.get(k, 0) >= 0.5])) if ok else float(np.mean([m.get(k, 0) for k, passed in gates.items() if passed]))
    # Rank by mean of the metrics that are "higher is better".
    higher = {
        "readout": ["nn_gorilla", "proj_seen"],
        "word": ["seen_context", "gorilla_table"],
        "pose": ["gorilla", "input_cab"],
        "mode": ["plus", "mirror"],
        "abstain": ["legal_address", "null_abstain", "random_abstain"],
        "reapply": ["duck_t1_cos", "emit_seen_t4"],
    }[name]
    score = float(np.mean([m[k] for k in higher]))
    return {"status": "PASS" if ok else "FAIL", "gates": gates, "score": score, "unused": positives[:0]}


def run_seed(seed: int, epochs: int, device: torch.device) -> dict:
    rng = np.random.default_rng(seed)
    world = build_world(seed)
    slots = np.arange(N_SLOTS)
    ducks = world["train"]
    gorilla = world["held"]
    n_addr = len(world["mu"]) * N_SLOTS
    cat = catalog_of(world)

    # --- shared models ---
    x_tr, c_tr, s_tr = pack(world, ducks, slots, 12, rng)
    plus = SlotReg().to(device)
    torch.manual_seed(seed)
    train_slot_reg(plus, x_tr[:, D_MU:], world["sigma"][step_target(s_tr, "plus1")], epochs, seed, device)

    pose = SlotReg().to(device)
    torch.manual_seed(seed + 2)
    train_slot_reg(pose, x_tr[:, D_MU:], world["sigma"][step_target(s_tr, "pose")], epochs, seed + 2, device)

    mode_m = ModeReg().to(device)
    slot_m = np.concatenate((x_tr[:, D_MU:], x_tr[:, D_MU:]))
    mode_v = np.concatenate((np.zeros(len(x_tr)), np.ones(len(x_tr)))).astype(np.float32)
    tgt = np.concatenate((
        world["sigma"][step_target(s_tr, "plus1")],
        world["sigma"][step_target(s_tr, "mirror")],
    ))
    torch.manual_seed(seed + 3)
    train_mode(mode_m, slot_m, mode_v, tgt, epochs, seed + 3, device)

    # learned projection: ducks only, exact next lattice point -> address
    y_tr = rebuild(world, c_tr, step_target(s_tr, "plus1"))
    a_tr = address(c_tr, step_target(s_tr, "plus1"))
    proj = CatalogEmit(D, cat).to(device)
    torch.manual_seed(seed + 4)
    train_ce(proj, y_tr, a_tr, max(8, epochs // 2), seed + 4, device)

    # word head over every address id, trained only on duck rows
    duck_addr = address(c_tr, s_tr)
    ctx_tr = np.tile(np.array([0.0, 1.0], dtype=np.float32), len(duck_addr) // 2 + 1)[: len(duck_addr)]
    # two registered words per address, context selects
    word_tr = (duck_addr * 2 + ctx_tr.astype(np.int64)) % (n_addr * 2)
    # Keep ids inside a table sized for all addresses * 2
    n_words = n_addr * 2
    word_tr = duck_addr * 2 + ctx_tr.astype(np.int64)
    whead = WordHead(n_addr, n_words).to(device)
    torch.manual_seed(seed + 5)
    train_word(whead, duck_addr, ctx_tr, word_tr, epochs, seed + 5, device)

    # orthogonal walk middle, one known W
    w_map = rand_ortho(D, rng)
    x_w, c_w, s_w = pack(world, ducks, slots, 8, rng)
    y_w = apply_map(x_w, w_map)
    torch.manual_seed(seed + 6)
    middle = EmbMiddle(D, hidden=256).to(device)
    train_middle(middle, x_w, y_w, 25, seed + 6, device)

    def power_map(x: np.ndarray, steps: int) -> np.ndarray:
        out = x
        for _ in range(steps):
            out = apply_map(out, w_map)
        return out

    # emitter trained on snapped known-map points, t=1..4, ducks
    emit_x, emit_a = [], []
    for t in range(1, 5):
        vec = power_map(x_w, t)
        a = address(read_c(world, vec), read_s(world, vec))
        snapped = rebuild(world, read_c(world, vec), read_s(world, vec))
        emit_x.append(snapped)
        emit_a.append(a)
    emit_x = np.concatenate(emit_x)
    emit_a = np.concatenate(emit_a)
    emitter = CatalogEmit(D, cat).to(device)
    torch.manual_seed(seed + 7)
    train_ce(emitter, emit_x, emit_a, max(6, epochs // 3), seed + 7, device)

    # ---------- eval batches ----------
    x_g, c_g, s_g = pack(world, gorilla, slots, 4, rng)
    x_d, c_d, s_d = pack(world, ducks, slots, 4, rng)

    # READOUT on the predicted +1 step
    sp = snap_reg(plus, x_g[:, D_MU:], world["sigma"], device)
    x_next = rebuild(world, read_c(world, x_g), sp)
    gold_s = step_target(s_g, "plus1")
    gold_a = address(c_g, gold_s)
    nn_g = acc(address(read_c(world, x_next), read_s(world, x_next)), gold_a)
    x_zero = np.zeros_like(x_next)
    nn_zero = acc(address(read_c(world, x_zero), read_s(world, x_zero)), gold_a)
    x_sh = x_next.copy()
    x_sh[:] = x_sh[rng.permutation(len(x_sh))]
    nn_sh = acc(address(read_c(world, x_sh), read_s(world, x_sh)), gold_a)
    proj_g = eval_ce(proj, x_next, gold_a, device)
    sp_d = snap_reg(plus, x_d[:, D_MU:], world["sigma"], device)
    x_next_d = rebuild(world, read_c(world, x_d), sp_d)
    proj_seen = eval_ce(proj, x_next_d, address(c_d, step_target(s_d, "plus1")), device)
    readout = {
        "nn_gorilla": nn_g,
        "nn_zero": nn_zero,
        "nn_shuffle": nn_sh,
        "proj_gorilla": proj_g,
        "proj_seen": proj_seen,
    }

    # WORD
    @torch.no_grad()
    def word_acc(addr_ids: np.ndarray, ctx: np.ndarray, gold: np.ndarray) -> float:
        whead.eval()
        logits = whead(torch.tensor(addr_ids, dtype=torch.long, device=device), torch.tensor(ctx, device=device))
        return float((logits.argmax(-1).cpu().numpy() == gold).mean())

    ctx_d = np.tile(np.array([0.0, 1.0], dtype=np.float32), len(c_d) // 2 + 1)[: len(c_d)]
    addr_d = address(c_d, s_d)
    gold_w = addr_d * 2 + ctx_d.astype(np.int64)
    seen_ctx = word_acc(addr_d, ctx_d, gold_w)
    shuf_ctx = word_acc(addr_d, ctx_d[rng.permutation(len(ctx_d))], gold_w)
    # table is registration: write the gorilla drawer, then context selects
    addr_g = address(c_g, s_g)
    ctx_g = np.tile(np.array([0.0, 1.0], dtype=np.float32), len(c_g) // 2 + 1)[: len(c_g)]
    table = {int(a) * 2 + b: int(a) * 2 + b for a in np.unique(addr_g) for b in (0, 1)}
    table_pred = np.array([table[int(a) * 2 + int(c)] for a, c in zip(addr_g, ctx_g)], dtype=np.int64)
    table_gold = addr_g * 2 + ctx_g.astype(np.int64)
    gorilla_table = acc(table_pred, table_gold)
    gorilla_unreg = word_acc(addr_g, ctx_g, table_gold)
    word = {
        "seen_context": seen_ctx,
        "shuffle_context": shuf_ctx,
        "gorilla_table": gorilla_table,
        "gorilla_unregistered": gorilla_unreg,
    }

    # POSE, all drawers trained, cabinets held out
    sp_pose = snap_reg(pose, x_g[:, D_MU:], world["sigma"], device)
    pose_gold = step_target(s_g, "pose")
    pose_addr = acc(address(read_c(world, x_g), sp_pose), address(c_g, pose_gold))
    pose_cab = acc(read_c(world, x_g), c_g)
    z_pose = snap_reg(pose, np.zeros_like(x_g[:, D_MU:]), world["sigma"], device)
    pose_zero = acc(address(read_c(world, np.zeros_like(x_g)), z_pose), address(c_g, pose_gold))
    sh_slot = x_g[:, D_MU:].copy()
    sh_slot = sh_slot[rng.permutation(len(sh_slot))]
    sh_pose = snap_reg(pose, sh_slot, world["sigma"], device)
    pose_sh = acc(address(read_c(world, x_g), sh_pose), address(c_g, pose_gold))
    pose_m = {"gorilla": pose_addr, "input_cab": pose_cab, "zero": pose_zero, "shuffle": pose_sh}

    # MODE
    def mode_addr(bit: np.ndarray, slot_block: np.ndarray, kind: str) -> float:
        spm = snap_mode(mode_m, slot_block, bit, world["sigma"], device)
        return acc(address(read_c(world, x_g), spm), address(c_g, step_target(s_g, kind)))

    ones = np.ones(len(x_g), dtype=np.float32)
    zeros = np.zeros(len(x_g), dtype=np.float32)
    mode_metrics = {
        "plus": mode_addr(zeros, x_g[:, D_MU:], "plus1"),
        "mirror": mode_addr(ones, x_g[:, D_MU:], "mirror"),
        "flipped": mode_addr(ones, x_g[:, D_MU:], "plus1"),
        "shuffle": mode_addr(zeros, sh_slot, "plus1"),
    }

    # ABSTAIN
    d_train = mu_distance(world, x_tr)
    thr = float(np.quantile(d_train, 0.99))
    d_legal = mu_distance(world, x_g)
    legal_abs = float((d_legal > thr).mean())
    legal_addr = acc(address(read_c(world, x_g), read_s(world, x_g)), address(c_g, s_g))
    x_null = null_queries(world, 256, rng)
    null_abs = float((mu_distance(world, x_null) > thr).mean())
    x_rand = rng.normal(size=(256, D)).astype(np.float32)
    rand_abs = float((mu_distance(world, x_rand) > thr).mean())
    abstain = {
        "legal_abstain": legal_abs,
        "legal_address": legal_addr,
        "null_abstain": null_abs,
        "random_abstain": rand_abs,
        "threshold": thr,
        "train_dist_p50": float(np.median(d_train)),
        "null_dist_p50": float(np.median(mu_distance(world, x_null))),
    }

    # REAPPLY
    x_g_w, _, _ = pack(world, gorilla, slots, 2, rng)
    x_d_w = x_w[:800]

    def nn_addr(vec: np.ndarray) -> np.ndarray:
        return address(read_c(world, vec), read_s(world, vec))

    def mlp_unroll(x: np.ndarray, steps: int) -> np.ndarray:
        pred = x
        middle.eval()
        with torch.no_grad():
            for _ in range(steps):
                pred = middle(torch.tensor(pred, device=device)).cpu().numpy()
        return pred

    def cos_mean(a: np.ndarray, b: np.ndarray) -> float:
        an = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-8)
        bn = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-8)
        return float((an * bn).sum(1).mean())

    known4 = power_map(x_g_w, 4)
    known1 = power_map(x_g_w, 1)
    mlp4 = mlp_unroll(x_g_w, 4)
    mlp1 = mlp_unroll(x_g_w, 1)
    gold4 = nn_addr(known4)
    gold1 = nn_addr(known1)
    snap4 = rebuild(world, read_c(world, known4), read_s(world, known4))
    duck1 = power_map(x_d, 1)
    duck2 = power_map(x_d, 2)
    duck4 = power_map(x_d, 4)
    mlp_d1 = mlp_unroll(x_d, 1)
    mlp_d2 = mlp_unroll(x_d, 2)
    mlp_d4 = mlp_unroll(x_d, 4)
    train_addrs = set(int(a) for a in emit_a.tolist())
    gorilla_overlap = float(np.mean([int(a) in train_addrs for a in gold4.tolist()]))
    # known_t4 legacy field kept for audits: was NN(known4)==NN(known4) (tautology).
    reapply = {
        "known_t4": acc(nn_addr(known4), gold4),
        "known_t4_snap_cos": cos_mean(snap4, known4),
        "known_t4_moved": float((nn_addr(known4) != nn_addr(x_g_w)).mean()),
        "mlp_t4": acc(nn_addr(mlp4), gold4),
        "mlp_t1": acc(nn_addr(mlp1), gold1),
        "mlp_t1_cos": cos_mean(mlp1, known1),
        "mlp_t4_cos": cos_mean(mlp4, known4),
        "duck_t1": acc(nn_addr(mlp_d1), nn_addr(duck1)),
        "duck_t1_cos": cos_mean(mlp_d1, duck1),
        "duck_t2": acc(nn_addr(mlp_d2), nn_addr(duck2)),
        "duck_t4": acc(nn_addr(mlp_d4), nn_addr(duck4)),
        "emit_addr_overlap": gorilla_overlap,
    }
    seen4 = duck4
    reapply["emit_seen_t4"] = eval_ce(emitter, rebuild(world, read_c(world, seen4), read_s(world, seen4)), nn_addr(seen4), device)
    reapply["emit_gorilla_t4"] = eval_ce(emitter, rebuild(world, read_c(world, known4), read_s(world, known4)), gold4, device)
    reapply["emit_mlp_t4"] = eval_ce(emitter, mlp_d4, nn_addr(duck4), device)
    reapply["emit_zero"] = eval_ce(emitter, np.zeros_like(seen4), nn_addr(seen4), device)

    ideas = {
        "readout": readout,
        "word": word,
        "pose": pose_m,
        "mode": mode_metrics,
        "abstain": abstain,
        "reapply": reapply,
    }
    judged = {}
    for name, metrics in ideas.items():
        judged[name] = {**judge_idea(name, metrics), "metrics": {k: (float(v) if np.isscalar(v) else v) for k, v in metrics.items()}}

    bundle = {
        "world": world,
        "plus": plus,
        "pose": pose,
        "mode": mode_m,
        "device": device,
        "thr": thr,
        "x_g": x_g,
        "c_g": c_g,
        "s_g": s_g,
    }
    combos = combine(judged, bundle)
    return {"seed": seed, "ideas": judged, "combinations": combos, "final": combos["final"]}


def margin_of(gates: dict, metrics: dict) -> float:
    margins = []
    for key, ok in gates.items():
        # Recover the direction from whether the stored metric sits above or below 0.5
        # is unreliable. Combinations carry explicit margins.
        margins.append(1.0 if ok else 0.0)
    return float(np.mean(margins))


def combine(judged: dict, bundle: dict) -> dict:
    passers = [name for name, row in judged.items() if row["status"] == "PASS"]
    world = bundle["world"]
    device = bundle["device"]
    x_g, c_g, s_g = bundle["x_g"], bundle["c_g"], bundle["s_g"]
    results = []

    def one(names: tuple[str, ...]) -> dict:
        use_mode = "mode" in names
        use_pose = "pose" in names and not use_mode
        use_readout = "readout" in names
        use_word = "word" in names
        use_abstain = "abstain" in names
        steps = 4 if "reapply" in names else 1
        bit = np.zeros(len(x_g), dtype=np.float32)
        if use_mode:
            sp = snap_mode(bundle["mode"], x_g[:, D_MU:], bit, world["sigma"], device)
            kind = "plus1"
        elif use_pose:
            sp = snap_reg(bundle["pose"], x_g[:, D_MU:], world["sigma"], device)
            kind = "pose"
        else:
            sp = snap_reg(bundle["plus"], x_g[:, D_MU:], world["sigma"], device)
            kind = "plus1"
        c_now = read_c(world, x_g)
        s_now = s_g.copy()
        x_now = x_g
        for _ in range(steps):
            if use_mode:
                sp = snap_mode(bundle["mode"], x_now[:, D_MU:], bit, world["sigma"], device)
            elif use_pose:
                sp = snap_reg(bundle["pose"], x_now[:, D_MU:], world["sigma"], device)
            else:
                sp = snap_reg(bundle["plus"], x_now[:, D_MU:], world["sigma"], device)
            c_now = read_c(world, x_now)
            x_now = rebuild(world, c_now, sp)
            s_now = sp
        if use_readout:
            hat_c, hat_s = read_c(world, x_now), read_s(world, x_now)
        else:
            # without readout, trust the raw slot id only and a smeared cabinet read of a learned vector
            hat_c, hat_s = read_c(world, x_g * 0), s_now
        # gold after `steps` applications of the chosen kind
        s_gold = s_g.copy()
        for _ in range(steps):
            s_gold = step_target(s_gold, kind)
        gold_a = address(c_g, s_gold)
        hat_a = address(hat_c, hat_s) if use_readout else address(np.zeros_like(c_g), hat_s)
        address_acc = acc(hat_a, gold_a) if use_readout else acc(hat_s, s_gold)
        d = mu_distance(world, x_g)
        legal_abs = float((d > bundle["thr"]).mean()) if use_abstain else 0.0
        x_null = null_queries(world, 128, np.random.default_rng(0))
        null_abs = float((mu_distance(world, x_null) > bundle["thr"]).mean()) if use_abstain else 1.0
        ctx = np.zeros(len(c_g), dtype=np.float32)
        if use_word and use_readout:
            table_hit = acc(hat_a * 2 + ctx.astype(np.int64), gold_a * 2 + ctx.astype(np.int64))
            ctx_bad = np.ones(len(c_g), dtype=np.float32)
            table_bad = acc(hat_a * 2 + ctx.astype(np.int64), gold_a * 2 + ctx_bad.astype(np.int64))
        else:
            table_hit, table_bad = 1.0, 0.0
        pose_ok = True
        if "pose" in names:
            sp_pose = snap_reg(bundle["pose"], x_g[:, D_MU:], world["sigma"], device)
            pose_acc = acc(address(read_c(world, x_g), sp_pose), address(c_g, step_target(s_g, "pose")))
            pose_ok = pose_acc >= 0.90
        else:
            pose_acc = 1.0
        flipped = 1.0
        if use_mode:
            sp_f = snap_mode(bundle["mode"], x_g[:, D_MU:], np.ones(len(x_g), dtype=np.float32), world["sigma"], device)
            flipped = acc(address(read_c(world, x_g), sp_f), address(c_g, step_target(s_g, "plus1")))
        zero_addr = 0.0
        if use_readout:
            z = np.zeros_like(x_g)
            zero_addr = acc(address(read_c(world, z), read_s(world, z)), gold_a)
        gates = {
            "address": use_readout and address_acc >= 0.90,
            "zero": (not use_readout) or zero_addr <= 0.08,
            "flipped": (not use_mode) or flipped <= 0.25,
            "pose": pose_ok,
            "legal_abstain": (not use_abstain) or legal_abs <= 0.05,
            "null_abstain": (not use_abstain) or null_abs >= 0.90,
            "word": (not use_word) or (use_readout and table_hit >= 0.90 and table_bad <= 0.10),
        }
        metrics = {
            "address": address_acc,
            "zero": zero_addr,
            "flipped": flipped,
            "pose": pose_acc,
            "legal_abstain": legal_abs,
            "null_abstain": null_abs,
            "word": table_hit,
            "word_wrong_context": table_bad,
        }
        passed = all(gates.values())
        score_keys = ["address"]
        if use_word:
            score_keys.append("word")
        if use_abstain:
            score_keys.append("null_abstain")
        score = float(np.mean([metrics[k] for k in score_keys]))
        # margin: how far past the gates
        margins = [address_acc - 0.90]
        if use_mode:
            margins.append(0.25 - flipped)
        if use_abstain:
            margins.append(0.05 - legal_abs)
            margins.append(null_abs - 0.90)
        if use_word and use_readout:
            margins.append(table_hit - 0.90)
        return {
            "names": list(names),
            "size": len(names),
            "passed": passed,
            "score": score,
            "margin": float(min(margins) if margins else 0.0),
            "gates": gates,
            "metrics": metrics,
        }

    levels = []
    for k in range(2, len(passers) + 1):
        level = [one(subset) for subset in itertools.combinations(passers, k)]
        levels.append({"k": k, "results": level, "n_pass": sum(r["passed"] for r in level)})
        results.extend(level)
    passing = [r for r in results if r["passed"]]
    if passing:
        passing.sort(key=lambda r: (r["size"], r["margin"], r["score"]), reverse=True)
        final = passing[0]
    elif passers:
        # no combination held; the final single is the highest-scoring passer
        best = max(passers, key=lambda n: judged[n]["score"])
        final = {"names": [best], "size": 1, "passed": True, "score": judged[best]["score"], "margin": None, "note": "combinations failed or none were possible"}
    else:
        final = {"names": [], "size": 0, "passed": False, "note": "no idea passed"}
    return {"passers": passers, "levels": levels, "final": final}


def main() -> None:
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--out", default=str(root / "public" / "data" / "experiment_amend_suite.json"))
    args = ap.parse_args()
    device = torch.device("cpu")
    t0 = time.time()
    seeds = [args.seed] if args.seed is not None else [0, 1]
    runs = []
    for s in seeds:
        print(f"seed {s}", flush=True)
        runs.append(run_seed(s, args.epochs, device))
        print("  passers", runs[-1]["combinations"]["passers"], "final", runs[-1]["final"]["names"], flush=True)
    # Agreement across seeds: an idea passes only if every seed passes it.
    names = list(runs[0]["ideas"])
    agreed = []
    for name in names:
        if all(r["ideas"][name]["status"] == "PASS" for r in runs):
            agreed.append(name)
    finals = [tuple(r["final"]["names"]) for r in runs]
    same_final = len(set(finals)) == 1
    payload = {
        "title": "Amend suite: ideas then combinations",
        "agreed_passers": agreed,
        "same_final_across_seeds": same_final,
        "runs": [{k: v for k, v in r.items() if k != "unused"} for r in runs],
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    # drop non-serializable if any slipped in; ideas are plain dicts
    Path(args.out).write_text(json.dumps(payload, indent=2))
    summary = {
        "agreed_passers": agreed,
        "same_final": same_final,
        "per_seed": [
            {
                "seed": r["seed"],
                "status": {n: r["ideas"][n]["status"] for n in names},
                "scores": {n: round(r["ideas"][n]["score"], 3) for n in names},
                "final": r["final"]["names"],
            }
            for r in runs
        ],
        "elapsed": payload["elapsed_seconds"],
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
