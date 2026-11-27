"""Minimal train/eval smoke for the modular stack.

What this runs
    Closed-form fits that the methods already use (ridge map bank, NLMS
    bind) and algebraic readbacks of each write rule. No published suite is
    re-scored. A passing smoke means the refactor still implements those
    steps. It does not mean a general model, an open emit, or a public beat.

Plague-style check included
    Zeroing in-context targets collapses the ridge read toward cosine 0.
"""

from __future__ import annotations

import numpy as np

from imm.ces import DEFAULT_USE_CES, emit_mode, energy_score_beta1
from imm.delta_hebbian import (
    delta_rule_bind,
    hebbian_query,
    hebbian_step,
    householder_matrix,
    seq_delta_step,
    unit,
)
from imm.icl_chooser import predict_closedform
from imm.lattice import FactorLattice
from imm.law_bank import (
    LAWS,
    apply_law,
    fit_map_bank,
    law_bank_predict,
    make_parent,
    select_map,
    vote_discrete_law,
)
from imm.nrls import init_state, nrls_step, p_frozen_step
from imm.rebuild_emit import rebuild_emit
from imm.sequence_state import (
    D_KEY,
    SequenceMemory,
    choose_beta,
    decode_content,
    decode_depth,
    decode_open,
    decode_polarity,
    depth_key,
    encode_value,
)

Check = tuple[str, bool, str]


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return float(np.sum(a * b) / ((np.linalg.norm(a) + 1e-12) * (np.linalg.norm(b) + 1e-12)))


def check_lattice(seed: int) -> Check:
    lat = FactorLattice.build(8, 4, 32, seed)
    addrs = np.arange(lat.n_cabinets * lat.n_slots, dtype=np.int64)
    x = lat.compose_addr(addrs)
    fac = lat.encode(x, method="factorized")
    cat = lat.encode(x, method="catalog")
    ok = bool(np.array_equal(fac, addrs) and np.array_equal(cat, addrs))
    return ("lattice_roundtrip", ok, f"factorized_match={np.mean(fac == addrs):.3f}")


def check_laws(seed: int) -> Check:
    parent = make_parent(8)
    n_slots = 4
    cases = {
        "plus1": ((3, 2), (3, 3)),
        "plus3": ((3, 2), (3, 1)),
        "mirror": ((3, 1), (3, 3)),
        "synonym_stay": ((3, 1), (3, 1)),
        "hypernym_move": ((2, 1), (int(parent[2]), 1)),
    }
    law_ok = all(apply_law(c, s, name, parent, n_slots) == nxt for name, ((c, s), nxt) in cases.items())
    c = np.array([0, 1, 2, 3])
    s = np.array([0, 1, 2, 3])
    c2, s2 = c.copy(), (s + 1) % n_slots
    voted = vote_discrete_law(c, s, c2, s2, parent, n_slots)

    rng = np.random.default_rng(seed)
    d = 8
    n = 48
    maps = []
    pairs = []
    for _ in range(2):
        raw = rng.normal(size=(d, d))
        q, _ = np.linalg.qr(raw)
        maps.append(q)
        x = rng.normal(size=(n, d))
        pairs.append((x, x @ q.T))
    bank = fit_map_bank(pairs)
    x_demo = rng.normal(size=(1, 16, d))
    y_demo = np.einsum("ij,bkj->bki", maps[1], x_demo)
    chosen = int(select_map(bank, x_demo, y_demo)[0])
    q = rng.normal(size=(1, d))
    pred = law_bank_predict(bank, x_demo, y_demo, q)[0]
    cos = _cos(pred, q[0] @ maps[1].T)
    ok = law_ok and voted == "plus1" and chosen == 1 and cos > 0.99
    return ("law_bank", ok, f"vote={voted} map={chosen} cos={cos:.4f}")


def check_rebuild(seed: int) -> Check:
    lat = FactorLattice.build(8, 4, 32, seed + 1)
    parent = make_parent(lat.n_cabinets)
    c = np.array([1, 4, 6])
    s = np.array([0, 2, 3])
    y, addr, c2, s2 = rebuild_emit(lat, c, s, "plus1", parent)
    expect_c, expect_s = c, (s + 1) % lat.n_slots
    expect_addr = lat.address(expect_c, expect_s)
    y_ref = lat.compose_cs(expect_c, expect_s)
    back = lat.encode(y, method="factorized")
    ok = bool(np.array_equal(c2, expect_c) and np.array_equal(s2, expect_s) and np.array_equal(addr, expect_addr))
    ok = ok and bool(np.allclose(y, y_ref) and np.array_equal(back, expect_addr))
    return ("rebuild_emit", ok, f"addr={addr.tolist()}")


def check_icl(seed: int) -> Check:
    rng = np.random.default_rng(seed + 2)
    d = 16
    k = 48
    q, _ = np.linalg.qr(rng.normal(size=(d, d)))
    w = 0.75 * q + 0.25 * np.eye(d)
    x_sup = rng.normal(size=(k, d)).astype(np.float32)
    y_raw = x_sup @ w.T.astype(np.float32)
    y_sup = y_raw / (np.linalg.norm(y_raw, axis=-1, keepdims=True) + 1e-8)
    x_q = rng.normal(size=(8, d)).astype(np.float32)
    gold_raw = x_q @ w.T.astype(np.float32)
    gold = gold_raw / (np.linalg.norm(gold_raw, axis=-1, keepdims=True) + 1e-8)
    pred = predict_closedform(x_q, x_sup, y_sup, method="ridge")
    clean = float(np.mean(np.sum(pred * gold, axis=-1)))
    zeros = predict_closedform(x_q, x_sup, np.zeros_like(y_sup), method="ridge")
    zero_cos = float(np.mean(np.sum(zeros * gold, axis=-1)))
    proc = predict_closedform(x_q, x_sup, y_sup, method="procrustes")
    proc_ok = bool(np.all(np.isfinite(proc)) and np.allclose(np.linalg.norm(proc, axis=-1), 1.0, atol=1e-5))
    ok = clean > 0.9 and abs(zero_cos) < 0.05 and proc_ok
    return ("icl_chooser", ok, f"ridge_cos={clean:.4f} zero_cos={zero_cos:.4f}")


def check_delta(seed: int) -> Check:
    rng = np.random.default_rng(seed + 3)
    k = unit(rng.normal(size=8))
    v1 = rng.normal(size=4)
    v2 = rng.normal(size=4)
    s = seq_delta_step(np.zeros((4, 8)), k, v1, 1.0)
    s = seq_delta_step(s, k, v2, 1.0)
    delta_err = float(np.max(np.abs(s @ k - v2)))
    h = hebbian_step(np.zeros((4, 8)), k, v1)
    h = hebbian_step(h, k, v2)
    hebb = h @ k
    keys = np.eye(6, dtype=np.float64)
    values = rng.normal(size=(6, 3))
    w = delta_rule_bind(keys, values, n_passes=4, rng=None)
    read = np.stack([hebbian_query(w, keys[i]) for i in range(6)], axis=0)
    bind_err = float(np.max(np.abs(read - values)))
    flipped = seq_delta_step(np.outer(v1, k), k, np.zeros(4), 2.0)
    flip_err = float(np.max(np.abs(flipped @ k - (-v1))))
    op = float(np.linalg.norm(householder_matrix(k, 1.0), ord=2))
    ok = delta_err < 1e-8 and abs(_cos(hebb, v1 + v2) - 1.0) < 1e-8 and bind_err < 1e-5
    ok = ok and flip_err < 1e-8 and abs(op - 1.0) < 1e-8
    return ("delta_hebbian", ok, f"delta_err={delta_err:.2e} bind_err={bind_err:.2e} op={op:.6f}")


def check_nrls(seed: int) -> Check:
    rng = np.random.default_rng(seed + 4)
    d_key = 6
    d_val = 4
    s, p = init_state(d_val, d_key)
    p0 = p.copy()
    k1 = unit(rng.normal(size=d_key))
    k2 = k1.copy()
    k2[0], k2[1] = -k1[1], k1[0]
    k2 = unit(k2 - k1 * float(k1 @ k2))
    v1 = rng.normal(size=d_val)
    v2 = rng.normal(size=d_val)
    s, p = nrls_step(s, p, k1, v1, 1.0)
    s, p = nrls_step(s, p, k2, v2, 1.0)
    e1 = float(np.max(np.abs(s @ k1 - v1)))
    e2 = float(np.max(np.abs(s @ k2 - v2)))
    p_moved = float(np.max(np.abs(p - p0))) > 0.0
    s_fr, p_fr = p_frozen_step(np.zeros((d_val, d_key)), p0, k1, v1, 1.0)
    frozen_same = bool(np.array_equal(p_fr, p0))
    wrote = float(np.max(np.abs(s_fr @ k1 - v1))) < 1e-8
    ok = e1 < 1e-6 and e2 < 1e-6 and p_moved and frozen_same and wrote
    return ("nrls", ok, f"e1={e1:.2e} e2={e2:.2e} p_moved={p_moved}")


def check_ces() -> Check:
    y = np.zeros((2, 4), dtype=np.float64)
    y[0, 0] = 1.0
    y[1, 1] = 1.0
    samples = np.repeat(y[:, None, :], 4, axis=1)
    exact = energy_score_beta1(samples, y)
    offset = samples.copy()
    offset[:, :, :] = y[:, None, :] + np.array([1.0, 0.0, 0.0, 0.0])
    shifted = energy_score_beta1(offset, y)
    ok = abs(exact) < 1e-10 and abs(shifted - 1.0) < 1e-8
    ok = ok and emit_mode(None) == "hard_rebuild" and emit_mode(True) == "ces" and DEFAULT_USE_CES is False
    return ("ces_optional", ok, f"exact={exact:.2e} shifted={shifted:.4f} default={emit_mode(None)}")


def check_sequence() -> Check:
    if choose_beta("beta02", False, False, True) != 2.0:
        return ("sequence_state", False, "flip beta")
    if choose_beta("beta01", False, False, True) != 1.0:
        return ("sequence_state", False, "clipped flip")
    try:
        choose_beta("other", False, False)
    except ValueError:
        unknown_ok = True
    else:
        unknown_ok = False
    mem = SequenceMemory(writer="delta")
    y_open = mem.step("(", "beta02")
    y_body = mem.step("A", "beta02")
    y_flip = mem.step("!", "beta02")
    y_close = mem.step(")", "beta02")
    v = encode_value(2, "[", 3, polarity=-1.0)
    codec_ok = decode_depth(v) == 2 and decode_open(v) == "[" and decode_content(v) == 3
    codec_ok = codec_ok and decode_polarity(v) == -1.0
    keys_apart = abs(float(depth_key(0) @ depth_key(3))) < 0.5
    ok = unknown_ok and codec_ok and keys_apart
    ok = ok and decode_depth(y_open) == 1 and decode_open(y_open) == "("
    ok = ok and decode_depth(y_body) == 1 and decode_content(y_body) == 0 and decode_open(y_body) == "("
    ok = ok and decode_polarity(y_flip) == -1.0
    ok = ok and len(mem.stack) == 0 and decode_depth(y_close) == 0
    ok = ok and D_KEY == depth_key(1).shape[0]
    return ("sequence_state", ok, f"depth_after_open={decode_depth(y_open)} pol={decode_polarity(y_flip)}")


def run_smoke(seed: int = 0) -> dict:
    checks = [
        check_lattice(seed),
        check_laws(seed),
        check_rebuild(seed),
        check_icl(seed),
        check_delta(seed),
        check_nrls(seed),
        check_ces(),
        check_sequence(),
    ]
    return {
        "ok": all(ok for _name, ok, _detail in checks),
        "checks": [{"name": n, "ok": ok, "detail": d} for n, ok, d in checks],
        "n_laws": len(LAWS),
    }


def main() -> None:
    result = run_smoke(0)
    for row in result["checks"]:
        flag = "PASS" if row["ok"] else "FAIL"
        print(f"{row['name']} {flag} {row['detail']}")
    n_ok = sum(int(row["ok"]) for row in result["checks"])
    n = len(result["checks"])
    print(f"smoke {'PASS' if result['ok'] else 'FAIL'} {n_ok}/{n}")
    if not result["ok"]:
        raise SystemExit(1)
