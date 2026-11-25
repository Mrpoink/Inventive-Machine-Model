#!/usr/bin/env python3
"""
Wire the slot step into the spine.

After a step, the next idea is rebuilt as a legal lattice point
    x' = μ_c + σ_{s'}
with c read from the current idea (the gorilla's cabinet stays the one
in front of us) and s' predicted from the slot block.

Arms: reconstructed x', raw MLP smear, joint cabinet+slot head.
Then the old metrics on that x': emit, mix gap, T-step address, walks vs a
small Transformer, plus a reduced re-score of the orthogonal-walk emit world.

Gates are fixed in judge(). Continuity with the published English numbers is
a separate flag and starts false.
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

from experiment_controlled_emb_loop13_icl_tokenizer import apply_map, ortho_maps
from experiment_fair_tf_benchmark import ComposeTF, count_params
from experiment_open_english_walks_compare import (
    EmbMiddle,
    build_open_english_tokenizer,
    make_dataset,
    train_middle,
)
from experiment_slot_rotation import (
    D,
    D_MU,
    D_SLOT,
    HELD_SLOTS,
    N_SLOTS,
    NOISE,
    TRAIN_SLOTS,
    FreeMiddle,
    build_world,
    compose,
    nearest,
    predict_free,
    sample_pairs,
    target_step,
    train_mse,
)


class AddrEmit(nn.Module):
    def __init__(self, d: int, n_addr: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, n_addr)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def train_ce(model: nn.Module, x: np.ndarray, y: np.ndarray, epochs: int, seed: int, device: torch.device, batch: int = 128) -> None:
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    g = torch.Generator().manual_seed(seed)
    model.train()
    xt = torch.tensor(x)
    yt = torch.tensor(y, dtype=torch.long)
    for _ in range(epochs):
        loader = DataLoader(TensorDataset(xt, yt), batch_size=batch, shuffle=True, generator=g)
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            loss = F.cross_entropy(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()


@torch.no_grad()
def eval_ce(model: nn.Module, x: np.ndarray, y: np.ndarray, device: torch.device) -> float:
    model.eval()
    logits = model(torch.tensor(x, device=device))
    return float((logits.argmax(-1).cpu().numpy() == y).mean())


class SlotHead(nn.Module):
    """Closed 16-way lookup. Diagnostic only: it does not travel around the circle."""

    def __init__(self, n_slots: int = N_SLOTS):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(D_SLOT, 64),
            nn.GELU(),
            nn.Linear(64, n_slots),
        )

    def forward(self, slot: torch.Tensor) -> torch.Tensor:
        return self.net(slot)


class SlotReg(nn.Module):
    """Map the slot block to the next slot block. Snap to σ afterwards."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(D_SLOT, 64),
            nn.GELU(),
            nn.Linear(64, D_SLOT),
        )

    def forward(self, slot: torch.Tensor) -> torch.Tensor:
        return self.net(slot)


class JointHead(nn.Module):
    def __init__(self, n_cab: int, n_slots: int = N_SLOTS):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(D, 128), nn.GELU(), nn.Linear(128, 128), nn.GELU())
        self.cab = nn.Linear(128, n_cab)
        self.slot = nn.Linear(128, n_slots)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.trunk(x)
        return self.cab(h), self.slot(h)


class CatalogEmit(nn.Module):
    """Project x and score frozen legal lattice rows. Rows can be unseen ids."""

    def __init__(self, d: int, catalog: np.ndarray):
        super().__init__()
        self.proj = nn.Linear(d, d)
        self.register_buffer("catalog", torch.tensor(catalog, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = F.normalize(self.proj(x), dim=-1)
        bank = F.normalize(self.catalog, dim=-1)
        return z @ bank.T


def catalog_of(world: dict) -> np.ndarray:
    rows = []
    n = len(world["mu"])
    for c in range(n):
        for s in range(N_SLOTS):
            rows.append(np.concatenate((world["mu"][c], world["sigma"][s])))
    return np.stack(rows).astype(np.float32)


def address(c: np.ndarray, s: np.ndarray) -> np.ndarray:
    return (c.astype(np.int64) * N_SLOTS + s.astype(np.int64)).astype(np.int64)


def rebuild(world: dict, c: np.ndarray, s: np.ndarray) -> np.ndarray:
    return np.concatenate((world["mu"][c], world["sigma"][s]), axis=-1).astype(np.float32)


def read_c(world: dict, x: np.ndarray) -> np.ndarray:
    return nearest(x[:, :D_MU], world["mu"])


def read_s(world: dict, x: np.ndarray) -> np.ndarray:
    return nearest(x[:, D_MU:], world["sigma"])


def step_target(s: np.ndarray, kind: str, c: np.ndarray | None = None) -> np.ndarray:
    s = s.astype(np.int64)
    if kind == "plus1":
        return (s + 1) % N_SLOTS
    if kind == "plus3":
        return (s + 3) % N_SLOTS
    if kind == "mirror":
        return (N_SLOTS - s) % N_SLOTS
    if kind == "pose":
        # Left half of the circle steps +1, right half steps +2. Reads the pose, not the cabinet name.
        return np.where(s < 8, (s + 1) % N_SLOTS, (s + 2) % N_SLOTS).astype(np.int64)
    if kind == "parity":
        if c is None:
            raise ValueError("parity gait needs cabinet ids")
        return np.where(c % 2 == 0, (s + 1) % N_SLOTS, (s + 2) % N_SLOTS).astype(np.int64)
    raise ValueError(kind)


def train_slot_reg(reg: SlotReg, slot: np.ndarray, target_vec: np.ndarray, epochs: int, seed: int, device: torch.device) -> None:
    opt = torch.optim.AdamW(reg.parameters(), lr=1e-3)
    g = torch.Generator().manual_seed(seed)
    xt = torch.tensor(slot)
    yt = torch.tensor(target_vec)
    reg.train()
    for _ in range(epochs):
        loader = DataLoader(TensorDataset(xt, yt), batch_size=256, shuffle=True, generator=g)
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            loss = ((reg(xb) - yb) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()


def train_slot_head(head: SlotHead, slot: np.ndarray, target: np.ndarray, epochs: int, seed: int, device: torch.device) -> None:
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3)
    g = torch.Generator().manual_seed(seed)
    xt = torch.tensor(slot)
    yt = torch.tensor(target, dtype=torch.long)
    head.train()
    for _ in range(epochs):
        loader = DataLoader(TensorDataset(xt, yt), batch_size=256, shuffle=True, generator=g)
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            loss = F.cross_entropy(head(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()


def train_joint(head: JointHead, x: np.ndarray, c: np.ndarray, s: np.ndarray, epochs: int, seed: int, device: torch.device) -> None:
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3)
    g = torch.Generator().manual_seed(seed)
    xt = torch.tensor(x)
    ct = torch.tensor(c, dtype=torch.long)
    st = torch.tensor(s, dtype=torch.long)
    head.train()
    for _ in range(epochs):
        loader = DataLoader(TensorDataset(xt, ct, st), batch_size=256, shuffle=True, generator=g)
        for xb, cb, sb in loader:
            xb, cb, sb = xb.to(device), cb.to(device), sb.to(device)
            lc, ls = head(xb)
            loss = F.cross_entropy(lc, cb) + F.cross_entropy(ls, sb)
            opt.zero_grad()
            loss.backward()
            opt.step()


@torch.no_grad()
def pred_slot(head: SlotHead, slot: np.ndarray, device: torch.device) -> np.ndarray:
    head.eval()
    return head(torch.tensor(slot, device=device)).argmax(-1).cpu().numpy().astype(np.int64)


@torch.no_grad()
def pred_reg(reg: SlotReg, slot: np.ndarray, device: torch.device) -> np.ndarray:
    reg.eval()
    hat = reg(torch.tensor(slot, device=device)).cpu().numpy()
    return nearest(hat, reg.sigma_bank)


@torch.no_grad()
def pred_joint(head: JointHead, x: np.ndarray, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    head.eval()
    lc, ls = head(torch.tensor(x, device=device))
    return lc.argmax(-1).cpu().numpy().astype(np.int64), ls.argmax(-1).cpu().numpy().astype(np.int64)


def acc(a: np.ndarray, b: np.ndarray) -> float:
    return float((a == b).mean())


def pack(world: dict, cabs: np.ndarray, slots: np.ndarray, n_rep: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    c = np.repeat(cabs, len(slots) * n_rep)
    s = np.tile(np.repeat(slots, n_rep), len(cabs))
    x = compose(world, c, s, rng, NOISE)
    return x, c.astype(np.int64), s.astype(np.int64)


def icl_map(demo_s: np.ndarray, demo_sp: np.ndarray, query_s: np.ndarray) -> np.ndarray:
    table: dict[int, int] = {}
    for a, b in zip(demo_s.tolist(), demo_sp.tolist()):
        table[int(a)] = int(b)
    return np.array([table.get(int(q), -1) for q in query_s], dtype=np.int64)


def run_slot_seed(seed: int, epochs: int, device: torch.device) -> dict:
    rng = np.random.default_rng(seed)
    world = build_world(seed)
    n_cab = len(world["mu"])
    cat = catalog_of(world)

    x_tr, c_tr, s_tr = pack(world, world["train"], TRAIN_SLOTS, 24, rng)
    y_plus = step_target(s_tr, "plus1")
    torch.manual_seed(seed)
    plus = SlotReg().to(device)
    plus.sigma_bank = world["sigma"]
    train_slot_reg(plus, x_tr[:, D_MU:], world["sigma"][y_plus], epochs, seed, device)
    # Closed classifier is the lookup control, not the spine.
    torch.manual_seed(seed + 1)
    closed_slot = SlotHead().to(device)
    train_slot_head(closed_slot, x_tr[:, D_MU:], y_plus, epochs, seed + 1, device)

    y_p3 = step_target(s_tr, "plus3")
    torch.manual_seed(seed + 4)
    plus3 = SlotReg().to(device)
    plus3.sigma_bank = world["sigma"]
    train_slot_reg(plus3, x_tr[:, D_MU:], world["sigma"][y_p3], epochs, seed + 4, device)

    y_pose = step_target(s_tr, "pose")
    torch.manual_seed(seed + 5)
    pose = SlotReg().to(device)
    pose.sigma_bank = world["sigma"]
    train_slot_reg(pose, x_tr[:, D_MU:], world["sigma"][y_pose], epochs, seed + 5, device)

    y_par = step_target(s_tr, "parity", c_tr)
    torch.manual_seed(seed + 6)
    # Parity is a function of cabinet index. The head has to see μ.
    parity = nn.Sequential(nn.Linear(D, 64), nn.GELU(), nn.Linear(64, N_SLOTS)).to(device)
    opt = torch.optim.AdamW(parity.parameters(), lr=1e-3)
    g = torch.Generator().manual_seed(seed + 6)
    xt = torch.tensor(x_tr)
    yt = torch.tensor(y_par, dtype=torch.long)
    parity.train()
    for _ in range(epochs):
        loader = DataLoader(TensorDataset(xt, yt), batch_size=256, shuffle=True, generator=g)
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            loss = F.cross_entropy(parity(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()

    y_mir = step_target(s_tr, "mirror")
    torch.manual_seed(seed + 7)
    mirror = SlotReg().to(device)
    mirror.sigma_bank = world["sigma"]
    train_slot_reg(mirror, x_tr[:, D_MU:], world["sigma"][y_mir], epochs, seed + 7, device)

    # smear control: free MLP copies the whole vector, previous failure mode
    y_vec = rebuild(world, c_tr, y_plus)
    torch.manual_seed(seed + 8)
    smear = FreeMiddle().to(device)
    train_mse(smear, x_tr, y_vec, epochs, seed + 8, device)

    # joint head predicts cabinet id and slot id, then we compose
    torch.manual_seed(seed + 9)
    joint = JointHead(n_cab).to(device)
    train_joint(joint, x_tr, c_tr, y_plus, epochs, seed + 9, device)

    # shuffled-label control
    torch.manual_seed(seed + 11)
    shuf_head = SlotHead().to(device)
    train_slot_head(shuf_head, x_tr[:, D_MU:], rng.integers(0, N_SLOTS, size=len(x_tr)), epochs, seed + 11, device)

    def eval_kind(head_kind: str, cabs: np.ndarray, slots: np.ndarray) -> dict[str, float]:
        x, c, s = pack(world, cabs, slots, 6, rng)
        if head_kind == "plus1":
            sp = pred_reg(plus, x[:, D_MU:], device)
        elif head_kind == "plus3":
            sp = pred_reg(plus3, x[:, D_MU:], device)
        elif head_kind == "pose":
            sp = pred_reg(pose, x[:, D_MU:], device)
        elif head_kind == "mirror":
            sp = pred_reg(mirror, x[:, D_MU:], device)
        elif head_kind == "parity":
            parity.eval()
            with torch.no_grad():
                sp = parity(torch.tensor(x, device=device)).argmax(-1).cpu().numpy().astype(np.int64)
        else:
            raise ValueError(head_kind)
        gold = step_target(s, head_kind, c)
        c_in = read_c(world, x)
        x_rec = rebuild(world, c_in, sp)
        a_hat = address(c_in, sp)
        a_gold = address(c, gold)
        # raw smear only exists for plus1
        out = {
            "slot": acc(sp, gold),
            "cab_from_input": acc(c_in, c),
            "address": acc(a_hat, a_gold),
            "recon_equals_gold_vec": float(np.mean(np.linalg.norm(x_rec - rebuild(world, c, gold), axis=-1) < 1e-5)),
        }
        return out

    gorilla = world["held"]
    spawn = world["spawn"]
    all_slots = np.arange(N_SLOTS)
    m_plus = eval_kind("plus1", gorilla, all_slots)
    m_plus_drawer = eval_kind("plus1", gorilla, HELD_SLOTS)
    x_closed, c_closed, s_closed = pack(world, gorilla, all_slots, 4, rng)
    closed_sp = pred_slot(closed_slot, x_closed[:, D_MU:], device)
    closed_head_addr = acc(
        address(read_c(world, x_closed), closed_sp),
        address(c_closed, step_target(s_closed, "plus1")),
    )
    m_spawn = eval_kind("plus1", spawn, all_slots)
    m_seen = eval_kind("plus1", world["train"], TRAIN_SLOTS)
    m_p3 = eval_kind("plus3", gorilla, all_slots)
    m_p3_drawer = eval_kind("plus3", gorilla, HELD_SLOTS)
    m_pose = eval_kind("pose", gorilla, all_slots)
    m_pose_drawer = eval_kind("pose", gorilla, HELD_SLOTS)
    m_mirror = eval_kind("mirror", gorilla, all_slots)
    m_parity = eval_kind("parity", gorilla, all_slots)
    m_parity_seen = eval_kind("parity", world["train"], TRAIN_SLOTS)

    # +3 by snapping +1 three times
    x0, c0, s0 = pack(world, gorilla, all_slots, 4, rng)
    x_u = x0
    for _ in range(3):
        sp = pred_reg(plus, x_u[:, D_MU:], device)
        c_in = read_c(world, x_u)
        x_u = rebuild(world, c_in, sp)
    gold3 = step_target(s0, "plus3")
    unroll_addr = acc(address(read_c(world, x_u), read_s(world, x_u)), address(c0, gold3))
    unroll_slot = acc(read_s(world, x_u), gold3)
    unroll_cab = acc(read_c(world, x_u), c0)

    # t=4 horizon of legal addresses
    x_h = x0
    for _ in range(4):
        sp = pred_reg(plus, x_h[:, D_MU:], device)
        x_h = rebuild(world, read_c(world, x_h), sp)
    t4_addr = acc(address(read_c(world, x_h), read_s(world, x_h)), address(c0, step_target(s0, "plus1") * 0 + (s0 + 4) % N_SLOTS))
    # the multiply hack is ugly; compute directly
    t4_addr = acc(address(read_c(world, x_h), read_s(world, x_h)), address(c0, (s0 + 4) % N_SLOTS))
    t4_cab = acc(read_c(world, x_h), c0)

    # smear and joint on the same gorilla batch
    x_g, c_g, s_g = pack(world, gorilla, all_slots, 4, rng)
    gold_s = step_target(s_g, "plus1")
    raw = predict_free(smear, x_g, device)
    raw_c, raw_s = read_c(world, raw), read_s(world, raw)
    smear_addr = acc(address(raw_c, raw_s), address(c_g, gold_s))
    smear_slot = acc(raw_s, gold_s)
    smear_cab = acc(raw_c, c_g)
    jc, js = pred_joint(joint, x_g, device)
    joint_addr = acc(address(jc, js), address(c_g, gold_s))
    joint_slot = acc(js, gold_s)
    joint_cab = acc(jc, c_g)
    rec_s = pred_reg(plus, x_g[:, D_MU:], device)
    rec_c = read_c(world, x_g)
    rec_addr = acc(address(rec_c, rec_s), address(c_g, gold_s))

    # ablations on gorilla +1
    x_z = np.zeros_like(x_g)
    z_s = pred_reg(plus, x_z[:, D_MU:], device)
    z_c = read_c(world, x_z)
    zero_addr = acc(address(z_c, z_s), address(c_g, gold_s))
    x_sh = x_g.copy()
    x_sh[:, D_MU:] = x_sh[rng.permutation(len(x_sh)), D_MU:]
    sh_s = pred_reg(plus, x_sh[:, D_MU:], device)
    sh_addr = acc(address(read_c(world, x_sh), sh_s), address(c_g, gold_s))
    bad = pred_slot(shuf_head, x_g[:, D_MU:], device)
    shuf_label_addr = acc(address(read_c(world, x_g), bad), address(c_g, gold_s))

    # emit: closed head sees only duck addresses; catalog head can name any legal row
    y_gold_vec = rebuild(world, c_tr, y_plus)
    a_gold_tr = address(c_tr, y_plus)
    x_te, c_te, s_te = pack(world, world["train"], TRAIN_SLOTS, 8, rng)
    a_te = address(c_te, step_target(s_te, "plus1"))
    y_te = rebuild(world, c_te, step_target(s_te, "plus1"))
    sp_te = pred_reg(plus, x_te[:, D_MU:], device)
    y_rec_te = rebuild(world, read_c(world, x_te), sp_te)
    raw_te = predict_free(smear, x_te, device)

    torch.manual_seed(seed + 21)
    closed = AddrEmit(D, n_cab * N_SLOTS).to(device)
    train_ce(closed, y_gold_vec, a_gold_tr, max(8, epochs // 2), seed + 21, device)
    # mix gold legal y with reconstructed ŷ
    mix_x = np.concatenate((y_gold_vec, rebuild(world, c_tr, pred_reg(plus, x_tr[:, D_MU:], device))))
    mix_y = np.concatenate((a_gold_tr, a_gold_tr))
    torch.manual_seed(seed + 22)
    closed_mix = AddrEmit(D, n_cab * N_SLOTS).to(device)
    train_ce(closed_mix, mix_x, mix_y, max(8, epochs // 2), seed + 22, device)
    torch.manual_seed(seed + 23)
    catalog = CatalogEmit(D, cat).to(device)
    train_ce(catalog, y_gold_vec, a_gold_tr, max(8, epochs // 2), seed + 23, device)
    torch.manual_seed(seed + 24)
    catalog_mix = CatalogEmit(D, cat).to(device)
    train_ce(catalog_mix, mix_x, mix_y, max(8, epochs // 2), seed + 24, device)

    def emit_block(model: nn.Module, vec: np.ndarray, gold_a: np.ndarray) -> float:
        return eval_ce(model, vec, gold_a, device)

    y_g = rebuild(world, c_g, gold_s)
    y_g_rec = rebuild(world, rec_c, rec_s)
    emit = {
        "closed_gold_seen": emit_block(closed, y_te, a_te),
        "closed_recon_seen": emit_block(closed, y_rec_te, a_te),
        "closed_raw_seen": emit_block(closed, raw_te, a_te),
        "closed_x_seen": emit_block(closed, x_te, a_te),
        "closed_zero_seen": emit_block(closed, np.zeros_like(y_te), a_te),
        "closed_shuf_seen": emit_block(closed, y_te[rng.permutation(len(y_te))], a_te),
        "mix_closed_recon_seen": emit_block(closed_mix, y_rec_te, a_te),
        "mix_closed_raw_seen": emit_block(closed_mix, raw_te, a_te),
        "catalog_recon_gorilla": emit_block(catalog, y_g_rec, address(c_g, gold_s)),
        "catalog_raw_gorilla": emit_block(catalog, raw, address(c_g, gold_s)),
        "catalog_gold_gorilla": emit_block(catalog, y_g, address(c_g, gold_s)),
        "catalog_gold_seen": emit_block(catalog, y_te, a_te),
        "catalog_recon_seen": emit_block(catalog, y_rec_te, a_te),
        "closed_recon_gorilla": emit_block(closed, y_g_rec, address(c_g, gold_s)),
        "catalog_zero_gorilla": emit_block(catalog, np.zeros_like(y_g), address(c_g, gold_s)),
        "catalog_shuf_gorilla": emit_block(catalog, y_g[rng.permutation(len(y_g))], address(c_g, gold_s)),
        "mix_catalog_recon_gorilla": emit_block(catalog_mix, y_g_rec, address(c_g, gold_s)),
        "nn_recon_gorilla": rec_addr,
        "nn_raw_gorilla": smear_addr,
    }
    emit["mix_gap_seen"] = abs(emit["closed_gold_seen"] - emit["mix_closed_recon_seen"])
    emit["gold_only_gap_seen"] = abs(emit["closed_gold_seen"] - emit["closed_recon_seen"])

    # walks: +1 trained, mirror is the held motion
    mirror_untrained = eval_kind("plus1", gorilla, all_slots)
    # asking the +1 head to match a mirror target
    sp = pred_reg(plus, x_g[:, D_MU:], device)
    half_mirror_addr = acc(address(read_c(world, x_g), sp), address(c_g, step_target(s_g, "mirror")))
    # ICL mirror from duck demos
    demo_s = np.arange(N_SLOTS)
    demo_sp = step_target(demo_s, "mirror")
    q = s_g
    icl_s = icl_map(demo_s, demo_sp, q)
    icl_addr = acc(address(c_g, icl_s), address(c_g, step_target(s_g, "mirror")))
    noise_s = icl_map(demo_s, rng.integers(0, N_SLOTS, size=N_SLOTS), q)
    icl_noise_addr = acc(address(c_g, noise_s), address(c_g, step_target(s_g, "mirror")))

    # Transformer on the same pairs, single step, no token table
    def tf_address(train_x: np.ndarray, train_y: np.ndarray, test_x: np.ndarray, test_a: np.ndarray) -> float:
        torch.manual_seed(seed + 30)
        tf = ComposeTF(D, n_layers=2, n_heads=4, ff=128, max_len=4).to(device)
        opt_tf = torch.optim.AdamW(tf.parameters(), lr=1e-3)
        g_tf = torch.Generator().manual_seed(seed + 30)
        xt_ = torch.tensor(train_x)
        yt_ = torch.tensor(train_y)
        tf.train()
        for _ in range(max(6, epochs // 3)):
            loader = DataLoader(TensorDataset(xt_, yt_), batch_size=256, shuffle=True, generator=g_tf)
            for xb, yb in loader:
                xb, yb = xb.to(device), yb.to(device)
                pred = tf(xb[:, None, :])[:, 0, :]
                loss = ((pred - yb) ** 2).mean()
                opt_tf.zero_grad()
                loss.backward()
                opt_tf.step()
        tf.eval()
        with torch.no_grad():
            pred = tf(torch.tensor(test_x, device=device)[:, None, :])[:, 0, :].cpu().numpy()
        return acc(address(read_c(world, pred), read_s(world, pred)), test_a)

    y_mir_vec = rebuild(world, c_tr, y_mir)
    tf_plus = tf_address(x_tr, y_vec, x_g, address(c_g, gold_s))
    tf_mirror_held = tf_address(x_tr, y_vec, x_g, address(c_g, step_target(s_g, "mirror")))
    # all-motions TF: trained on +1 and mirror
    tf_all = tf_address(
        np.concatenate((x_tr, x_tr)),
        np.concatenate((y_vec, y_mir_vec)),
        x_g,
        address(c_g, step_target(s_g, "mirror")),
    )
    params = {
        "slot_head": count_params(plus),
        "free_middle": count_params(smear),
        "compose_tf": count_params(ComposeTF(D, n_layers=2, n_heads=4, ff=128, max_len=4)),
    }

    # labeling hole: synonyms share a cabinet. The step does not invent labels.
    rel_cos = []
    rnd_cos = []
    for c in world["train"][:12]:
        a = rebuild(world, np.array([c]), np.array([0]))[0]
        b = rebuild(world, np.array([c]), np.array([1]))[0]
        rel_cos.append(float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8)))
        other = int(world["train"][(int(c) + 3) % len(world["train"])])
        dvec = rebuild(world, np.array([other]), np.array([1]))[0]
        rnd_cos.append(float(np.dot(a, dvec) / (np.linalg.norm(a) * np.linalg.norm(dvec) + 1e-8)))
    label_gap = float(np.mean(rel_cos) - np.mean(rnd_cos))

    # one gorilla row for the whiteboard
    c_ex = int(gorilla[0])
    s_ex = int(HELD_SLOTS[0])
    x_ex = compose(world, np.array([c_ex]), np.array([s_ex]), rng, NOISE)
    sp_ex = int(pred_reg(plus, x_ex[:, D_MU:], device)[0])
    raw_ex = predict_free(smear, x_ex, device)[0]
    example = {
        "c": c_ex,
        "s": s_ex,
        "s_next": (s_ex + 1) % N_SLOTS,
        "pred_slot": sp_ex,
        "input_cab": int(read_c(world, x_ex)[0]),
        "recon_address": int(address(read_c(world, x_ex), np.array([sp_ex]))[0]),
        "gold_address": int(address(np.array([c_ex]), np.array([(s_ex + 1) % N_SLOTS]))[0]),
        "smear_cab": int(read_c(world, raw_ex[None, :])[0]),
        "smear_slot": int(read_s(world, raw_ex[None, :])[0]),
        "x_slot": [round(float(v), 4) for v in x_ex[0, D_MU:]],
        "recon_slot": [round(float(v), 4) for v in world["sigma"][sp_ex]],
    }

    metrics = {
        "seen_plus_address": m_seen["address"],
        "gorilla_plus_address": m_plus["address"],
        "gorilla_plus_slot": m_plus["slot"],
        "gorilla_plus_input_cab": m_plus["cab_from_input"],
        "gorilla_unseen_drawer_address": m_plus_drawer["address"],
        "closed_head_gorilla_address": closed_head_addr,
        "spawn_plus_address": m_spawn["address"],
        "smear_gorilla_address": smear_addr,
        "smear_gorilla_slot": smear_slot,
        "smear_gorilla_cab": smear_cab,
        "joint_gorilla_address": joint_addr,
        "joint_gorilla_slot": joint_slot,
        "joint_gorilla_cab": joint_cab,
        "zero_address": zero_addr,
        "shuffle_slot_address": sh_addr,
        "shuffle_label_address": shuf_label_addr,
        "plus3_address": m_p3["address"],
        "plus3_unseen_drawer_address": m_p3_drawer["address"],
        "plus3_unroll_address": unroll_addr,
        "plus3_unroll_slot": unroll_slot,
        "plus3_unroll_cab": unroll_cab,
        "pose_gorilla_address": m_pose["address"],
        "pose_unseen_drawer_address": m_pose_drawer["address"],
        "mirror_trained_gorilla_address": m_mirror["address"],
        "parity_seen_address": m_parity_seen["address"],
        "parity_gorilla_address": m_parity["address"],
        "t4_address": t4_addr,
        "t4_cab": t4_cab,
        "half_mirror_address": half_mirror_addr,
        "icl_mirror_address": icl_addr,
        "icl_noise_address": icl_noise_addr,
        "tf_plus_gorilla_address": tf_plus,
        "tf_half_mirror_address": tf_mirror_held,
        "tf_all_mirror_address": tf_all,
        "label_pair_gap": label_gap,
        "unused_mirror_check": mirror_untrained["address"],
    }
    metrics.update({f"emit_{k}": v for k, v in emit.items()})
    return {
        "seed": seed,
        "metrics": metrics,
        "example": example,
        "params": params,
        "judgment": judge(metrics),
    }


def run_old_rescore(seed: int, device: torch.device, words: Path) -> dict:
    """Reduced orthogonal-walk emit world. Budget is not the published one."""
    rng = np.random.default_rng(seed)
    tok, meta = build_open_english_tokenizer(words, 1500, 32, 16, 64, seed)
    maps = ortho_maps(4, 64, seed + 7)
    x, y, wid, *_ = make_dataset(tok, maps, 3000, seed + 2, walk_allow=set(range(4)))
    perm = rng.permutation(len(x))
    tr, te = perm[:2400], perm[2400:]
    addr_y = tok.encode_vec(y, method="factorized")
    torch.manual_seed(seed)
    middle = EmbMiddle(64).to(device)
    train_middle(middle, x[tr], y[tr], 8, seed, device)
    with torch.no_grad():
        yhat_te = middle(torch.tensor(x[te], device=device)).cpu().numpy()
        yhat_tr = middle(torch.tensor(x[tr], device=device)).cpu().numpy()
    snap_te = tok.compose(tok.encode_vec(yhat_te, method="factorized"), add_noise=False)
    snap_tr = tok.compose(tok.encode_vec(yhat_tr, method="factorized"), add_noise=False)
    torch.manual_seed(seed + 1)
    emit = AddrEmit(64, tok.n_addr).to(device)
    train_ce(emit, y[tr], addr_y[tr], 8, seed + 1, device)
    mix_x = np.concatenate((y[tr], snap_tr))
    mix_a = np.concatenate((addr_y[tr], addr_y[tr]))
    torch.manual_seed(seed + 2)
    emit_mix = AddrEmit(64, tok.n_addr).to(device)
    train_ce(emit_mix, mix_x, mix_a, 8, seed + 2, device)

    def eacc(model, vec):
        return eval_ce(model, vec, addr_y[te], device)

    # T-step: raw feedback vs snap feedback, address vs encode(W^t x)
    t_raw, t_snap = [], []
    take = te[:400]
    for t in range(1, 5):
        pred = x[take].copy()
        pred_s = x[take].copy()
        true = x[take].copy()
        for _k in range(t):
            with torch.no_grad():
                pred = middle(torch.tensor(pred, device=device)).cpu().numpy()
                pred_s = middle(torch.tensor(pred_s, device=device)).cpu().numpy()
            pred_s = tok.compose(tok.encode_vec(pred_s, method="factorized"), add_noise=False)
            true = apply_map(true, None) if False else true
            # apply each row's own W
            nxt = np.empty_like(true)
            for i, w in enumerate(wid[take]):
                nxt[i] = apply_map(true[i], maps[int(w)])
            true = nxt
        true_a = tok.encode_vec(true, method="factorized")
        raw_a = tok.encode_vec(pred, method="factorized")
        snap_a = tok.encode_vec(pred_s, method="factorized")
        t_raw.append(float((raw_a == true_a).mean()))
        t_snap.append(float((snap_a == true_a).mean()))

    gold = eacc(emit, y[te])
    raw = eacc(emit, yhat_te)
    snapped = eacc(emit, snap_te)
    zero = eacc(emit, np.zeros_like(yhat_te))
    shuf = yhat_te.copy()
    rng.shuffle(shuf)
    shuf_acc = eacc(emit, shuf)
    return {
        "budget": {
            "n_vocab": 1500,
            "n_cabinets": 32,
            "n_slots": 16,
            "n_samples": 3000,
            "epochs_middle": 8,
            "epochs_emit": 8,
            "words": "synthetic",
            "published_reference": "8000 vocab, 256x16, 10000 samples, 25/20 epochs, words_alpha",
        },
        "assignment_rt": meta["roundtrip_factorized"],
        "emit_gold": gold,
        "emit_raw_yhat": raw,
        "emit_snapped_yhat": snapped,
        "emit_zero": zero,
        "emit_shuf": shuf_acc,
        "gold_only_gap_raw": abs(gold - raw),
        "gold_only_gap_snapped": abs(gold - snapped),
        "mix_emit_raw": eacc(emit_mix, yhat_te),
        "mix_emit_snapped": eacc(emit_mix, snap_te),
        "t_raw_address": t_raw,
        "t_snap_address": t_snap,
        "continuity_with_published": False,
    }


def judge(m: dict) -> dict:
    operator = {
        "gorilla_address": m["gorilla_plus_address"] >= 0.95,
        "gorilla_input_cabinet": m["gorilla_plus_input_cab"] >= 0.95,
        "unseen_drawer": m["gorilla_unseen_drawer_address"] >= 0.90,
        "spawn_address": m["spawn_plus_address"] >= 0.95,
        "smear_address_dies": m["smear_gorilla_address"] <= 0.15,
        "joint_does_not_replace_rebuild": m["joint_gorilla_address"] <= 0.20,
        "zero_dies": m["zero_address"] <= 0.08,
        "shuffle_slot_dies": m["shuffle_slot_address"] <= 0.20,
        "shuffled_labels_die": m["shuffle_label_address"] <= 0.20,
        "plus3_direct": m["plus3_address"] >= 0.85,
        "plus3_unseen_drawer": m["plus3_unseen_drawer_address"] >= 0.80,
        "plus3_unroll": m["plus3_unroll_address"] >= 0.85,
        "pose_gait": m["pose_gorilla_address"] >= 0.85,
        "mirror_transfers": m["mirror_trained_gorilla_address"] >= 0.85,
        "t4_address": m["t4_address"] >= 0.80,
        "t4_cabinet": m["t4_cab"] >= 0.95,
        "half_mirror_fails": m["half_mirror_address"] <= 0.25,
        "icl_mirror_beats_half": m["icl_mirror_address"] >= m["half_mirror_address"] + 0.40,
        "icl_noise_dies": m["icl_noise_address"] <= 0.25,
        "catalog_emit_recon_gorilla": m["emit_catalog_recon_gorilla"] >= 0.80,
        "catalog_emit_beats_raw": m["emit_catalog_recon_gorilla"] >= m["emit_catalog_raw_gorilla"] + 0.40,
        "catalog_zero_dies": m["emit_catalog_zero_gorilla"] <= 0.10,
        "catalog_shuffle_dies": m["emit_catalog_shuf_gorilla"] <= 0.15,
        "closed_emit_seen_gold": m["emit_closed_gold_seen"] >= 0.80,
        "emit_prefers_next_over_now": m["emit_closed_recon_seen"] >= m["emit_closed_x_seen"] + 0.15,
    }
    # Identity-conditioned gait is a negative control, not a pass we chase.
    negative = {
        "parity_works_on_seen": m["parity_seen_address"] >= 0.80,
        "parity_fails_on_gorilla": m["parity_gorilla_address"] <= 0.50,
    }
    op_ok = all(operator.values())
    neg_ok = all(negative.values())
    if op_ok and neg_ok:
        overall = "SLOT_SPINE_PASS"
    elif op_ok:
        overall = "SLOT_SPINE_PARTIAL"
    elif operator["gorilla_address"] and operator["smear_address_dies"]:
        overall = "SLOT_SPINE_PARTIAL"
    else:
        overall = "SLOT_SPINE_FAIL"
    return {"overall": overall, "operator": operator, "negative_control": negative}


def write_words(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    words = []
    for i in range(400):
        words.append(f"idea{i}")
        words.append(f"walk{i}")
    path.write_text("\n".join(words) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--skip-old", action="store_true")
    ap.add_argument("--out", default=str(root / "public" / "data" / "experiment_slot_spine.json"))
    args = ap.parse_args()
    device = torch.device("cpu")
    t0 = time.time()
    seeds = [args.seed] if args.seed is not None else [0, 1]
    runs = [run_slot_seed(s, args.epochs, device) for s in seeds]
    keys = runs[0]["metrics"].keys()
    mean = {k: float(np.mean([r["metrics"][k] for r in runs])) for k in keys}
    old = None
    if not args.skip_old:
        words = root / "public" / "data" / "slot_spine_words.txt"
        write_words(words)
        old = run_old_rescore(seeds[0], device, words)
    published = {
        "motion_emit_gold": 0.662,
        "motion_emit_yhat": 0.383,
        "motion_emit_zero": 0.0,
        "mix_gap": 0.006,
        "gold_only_gap": 0.252,
        "open_walk_all_held_cos": 0.87,
        "open_walk_half_held_cos": 0.06,
        "open_walk_icl_held_cos": 0.80,
        "note": "Published figures are the orthogonal-walk English suite. This run is the slot spine plus a reduced orthogonal re-score. continuity_with_published stays false.",
    }
    payload = {
        "title": "Slot step wired into the spine",
        "continuity_with_published": False,
        "published_reference": published,
        "runs": runs,
        "mean_metrics": mean,
        "mean_judgment": judge(mean),
        "old_rescore": old,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    Path(args.out).write_text(json.dumps(payload, indent=2))
    show = [
        "gorilla_plus_address",
        "closed_head_gorilla_address",
        "gorilla_unseen_drawer_address",
        "smear_gorilla_address",
        "joint_gorilla_address",
        "plus3_address",
        "plus3_unroll_address",
        "pose_gorilla_address",
        "mirror_trained_gorilla_address",
        "parity_gorilla_address",
        "t4_address",
        "icl_mirror_address",
        "half_mirror_address",
        "emit_catalog_recon_gorilla",
        "emit_catalog_raw_gorilla",
        "emit_closed_gold_seen",
        "emit_gold_only_gap_seen",
    ]
    print(json.dumps({
        "per_seed": [r["judgment"]["overall"] for r in runs],
        "mean": payload["mean_judgment"]["overall"],
        "failed_mean": [k for k, v in {**payload["mean_judgment"]["operator"], **payload["mean_judgment"]["negative_control"]}.items() if not v],
        "metrics": {k: round(mean[k], 4) for k in show},
        "old_emit_raw": None if old is None else round(old["emit_raw_yhat"], 4),
        "old_emit_snapped": None if old is None else round(old["emit_snapped_yhat"], 4),
        "old_t_raw": None if old is None else [round(v, 4) for v in old["t_raw_address"]],
        "old_t_snap": None if old is None else [round(v, 4) for v in old["t_snap_address"]],
        "elapsed": payload["elapsed_seconds"],
    }, indent=2))


if __name__ == "__main__":
    main()
