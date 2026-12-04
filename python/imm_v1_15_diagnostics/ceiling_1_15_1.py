"""Stage 1.15:1 Exact Causal Combinatorial Bayes-Optimal Oracle Ceiling (S1..S5).

All Bayes-Oracle predictors take strictly masked (stream_tokens, reset_mask) inputs
(zero target/state/meta peeking) and update beliefs strictly causally step-by-step.
"""

from __future__ import annotations

import itertools
import math
from typing import Any

import numpy as np
import torch

from imm_v1_11_1_stress.stats_utils import nll_acc_from_logits
from imm_v1_11_1_stress.worlds_stress import (
    ACTION_PAIR_IDS,
    ALL_Z,
    N_HANDLES,
    N_STATES,
    STATE_PAIR_IDS,
    TOK_CO,
    TOK_ENT,
    TOK_FILL,
    TOK_HANDLE_START,
    TOK_IT,
    TOK_OBS,
    TOK_QUERY,
    _step_abelian,
    _step_by_law,
    _step_recon,
)
from imm_v1_14_native.active_s5 import A_CAND

_S0_MAP: dict[int, int] = {p[0]: s for s, p in enumerate(STATE_PAIR_IDS)}
_A0_MAP: dict[int, int] = {p[0]: a for a, p in enumerate(ACTION_PAIR_IDS)}
_ALL_Z_TUP: tuple[tuple[int, int, int, int], ...] = tuple(itertools.product((0, 1), repeat=4))


def _build_abelian_tables() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build deterministic & 0.80-noisy S1/S4 transition tables, 2-bit flip prior, and blip likelihood."""
    det = np.zeros((16, 10, N_STATES), dtype=np.int64)
    trans = np.zeros((16, 10, N_STATES, N_STATES), dtype=np.float64)
    for zi, z in enumerate(_ALL_Z_TUP):
        for a in range(10):
            for s in range(N_STATES):
                sn = s if a >= 8 else _step_abelian(s, a, z)
                det[zi, a, s] = sn
                if a >= 8:
                    trans[zi, a, s, s] = 1.0
                else:
                    trans[zi, a, s, :] = 0.20 / 7.0
                    trans[zi, a, s, sn] = 0.80

    f2bit = np.zeros((16, 16), dtype=np.float64)
    p_flip = 0.12
    for i, z1 in enumerate(_ALL_Z_TUP):
        for j, z2 in enumerate(_ALL_Z_TUP):
            hd = sum(int(a != b) for a, b in zip(z1, z2))
            if hd == 0:
                f2bit[i, j] = 1.0 - p_flip
            elif hd == 2:
                f2bit[i, j] = p_flip / 6.0

    l_blip = np.full((N_STATES, N_STATES), 1e-4, dtype=np.float64)
    for s_obs in range(N_STATES):
        l_blip[s_obs, s_obs] = 0.95
        l_blip[s_obs, (s_obs + 4) % N_STATES] = 0.05
    return det, trans, f2bit, l_blip


def _build_law48_table() -> np.ndarray:
    """Deterministic [48, 10, 8] lookup across 3 laws x 16 ALL_Z."""
    tbl = np.zeros((48, 10, N_STATES), dtype=np.int64)
    for law in range(3):
        for zi, z in enumerate(_ALL_Z_TUP):
            h = law * 16 + zi
            for a in range(10):
                for s in range(N_STATES):
                    tbl[h, a, s] = s if a >= 8 else _step_by_law(s, a, z, law)
    return tbl


def _build_recon64_table() -> np.ndarray:
    """Deterministic [64, 10, 8] lookup across 16 ALL_Z x 4 delta_ctx."""
    tbl = np.zeros((64, 10, N_STATES), dtype=np.int64)
    for zi, z in enumerate(_ALL_Z_TUP):
        for d in range(4):
            idx = zi * 4 + d
            for a in range(10):
                for s in range(N_STATES):
                    tbl[idx, a, s] = s if a >= 8 else _step_recon(s, a, z, d)
    return tbl


_DET_AB, _TRANS_AB, _F_2BIT, _L_BLIP = _build_abelian_tables()
_TBL_S2 = _build_law48_table()
_TBL_S3 = _build_recon64_table()


def parse_surface_clauses(stream_tokens: np.ndarray | torch.Tensor) -> dict[str, np.ndarray]:
    """Extract purely surface token facts from pre-masked stream_tokens (zero GT keys)."""
    tok = stream_tokens.detach().cpu().numpy() if isinstance(stream_tokens, torch.Tensor) else np.asarray(stream_tokens, dtype=np.int64)
    b, t_len, l_len = tok.shape
    h_end = TOK_HANDLE_START + N_HANDLES
    s_obs = np.full((b, t_len), -1, dtype=np.int64)
    a_obs = np.full((b, t_len), -1, dtype=np.int64)
    h_prim = np.full((b, t_len), -1, dtype=np.int64)
    h_part = np.full((b, t_len), -1, dtype=np.int64)
    is_it = (tok == TOK_IT).any(axis=-1)
    is_fill = (tok == TOK_FILL).any(axis=-1)
    is_query = (tok == TOK_QUERY).any(axis=-1)
    has_obs = (tok == TOK_OBS).any(axis=-1)

    for bi in range(b):
        for t in range(t_len):
            row = tok[bi, t]
            for j in range(l_len):
                ti = int(row[j])
                if ti in _S0_MAP:
                    s_obs[bi, t] = _S0_MAP[ti]
                elif ti in _A0_MAP:
                    a_obs[bi, t] = _A0_MAP[ti]
                elif TOK_HANDLE_START <= ti < h_end and j > 0:
                    prev_t = int(row[j - 1])
                    if prev_t == TOK_ENT and h_prim[bi, t] < 0:
                        h_prim[bi, t] = ti - TOK_HANDLE_START
                    elif prev_t == TOK_CO and h_part[bi, t] < 0:
                        h_part[bi, t] = ti - TOK_HANDLE_START
    return {
        "s_obs": s_obs,
        "a_obs": a_obs,
        "h_prim": h_prim,
        "h_part": h_part,
        "is_it": is_it,
        "is_fill": is_fill,
        "is_query": is_query,
        "has_obs": has_obs,
    }


def _probs_to_logits(probs: np.ndarray) -> np.ndarray:
    p = np.clip(probs, 1e-12, 1.0)
    p = p / p.sum(axis=-1, keepdims=True)
    return np.log(p)


def _evict_highest_entropy_drawer(handles: np.ndarray, p_slots: np.ndarray) -> int:
    """Evict drawer with highest posterior entropy H(z_d)."""
    best_d, best_h = 0, -1.0
    for d in range(len(handles)):
        z_m = p_slots[d].sum(axis=1)
        z_m = z_m / max(float(z_m.sum()), 1e-12)
        h = -float(np.sum(z_m * np.log(np.clip(z_m, 1e-12, 1.0))))
        if h > best_h:
            best_h = h
            best_d = d
    return best_d


def causal_bayes_s1(stream_tokens: np.ndarray | torch.Tensor, reset_mask: np.ndarray | torch.Tensor, k_drawers: int = 16) -> np.ndarray:
    """Exact causal joint (z in 16, s in 8) HMM Bayes-Oracle for S1 (unbounded 16 or 8 drawers)."""
    surf = parse_surface_clauses(stream_tokens)
    rm = reset_mask.detach().cpu().numpy() if isinstance(reset_mask, torch.Tensor) else np.asarray(reset_mask, dtype=bool)
    s_obs, a_obs, h_prim, is_it = surf["s_obs"], surf["a_obs"], surf["h_prim"], surf["is_it"]
    b, t_len = s_obs.shape
    out_probs = np.full((b, t_len, N_STATES), 1.0 / N_STATES, dtype=np.float64)

    for bi in range(b):
        handles = np.full((k_drawers,), -1, dtype=np.int64)
        p_slots = np.full((k_drawers, 16, N_STATES), 1.0 / (16.0 * N_STATES), dtype=np.float64)
        last_seen = np.full((k_drawers,), -1000, dtype=np.int64)
        last_exp_d = 0
        in_it = False
        it_shadows: dict[int, np.ndarray] = {}
        p_ref = np.zeros((k_drawers,), dtype=np.float64)

        for t in range(t_len):
            a_t = int(a_obs[bi, t])
            s_t = int(s_obs[bi, t])
            if a_t < 0:
                continue

            if not is_it[bi, t]:
                in_it = False
                hp = int(h_prim[bi, t])
                d = int(np.where(handles == hp)[0][0]) if (hp >= 0 and (handles == hp).any()) else -1
                if d < 0:
                    empty = np.where(handles < 0)[0]
                    if len(empty) > 0:
                        d = int(empty[0])
                        z_prior = np.full((16,), 1.0 / 16.0, dtype=np.float64)
                    else:
                        d = _evict_highest_entropy_drawer(handles, p_slots)
                        z_prior = np.full((16,), 1.0 / 16.0, dtype=np.float64)
                    handles[d] = hp
                    p_slots[d] = z_prior[:, None] * (np.eye(N_STATES)[s_t][None, :] if s_t >= 0 else 1.0 / N_STATES)
                elif rm[bi, t]:
                    z_prior = _F_2BIT @ p_slots[d].sum(axis=1)
                    z_prior /= max(float(z_prior.sum()), 1e-12)
                    p_slots[d] = z_prior[:, None] * (np.eye(N_STATES)[s_t][None, :] if s_t >= 0 else 1.0 / N_STATES)
                else:
                    if s_t >= 0:
                        p_slots[d] = p_slots[d] * _L_BLIP[s_t][None, :]
                        tot = float(p_slots[d].sum())
                        if tot > 0:
                            p_slots[d] /= tot

                # Propagate to t+1 and emit y_t prediction
                p_next = np.einsum("zs,zsx->zx", p_slots[d], _TRANS_AB[:, a_t])
                tot_n = float(p_next.sum())
                if tot_n > 0:
                    p_next /= tot_n
                out_probs[bi, t] = p_next.sum(axis=0)
                p_slots[d] = p_next
                last_seen[d] = t
                last_exp_d = d
            else:
                occ = [idx for idx in range(k_drawers) if handles[idx] >= 0]
                if not occ:
                    continue
                if not in_it:
                    in_it = True
                    it_shadows = {d: p_slots[d].copy() for d in occ}
                    p_ref.fill(0.0)
                    for d in occ:
                        p_ref[d] = math.exp(-0.5 * float(max(0, t - int(last_seen[d]))))
                    if p_ref.sum() <= 0:
                        p_ref[last_exp_d] = 1.0
                    p_ref /= p_ref.sum()

                pred_mix = np.zeros((N_STATES,), dtype=np.float64)
                if rm[bi, t]:
                    for d in occ:
                        zm = it_shadows[d].sum(axis=1)
                        zm /= max(float(zm.sum()), 1e-12)
                        it_shadows[d] = zm[:, None] * (np.eye(N_STATES)[s_t][None, :] if s_t >= 0 else 1.0 / N_STATES)
                elif s_t >= 0:
                    liks = np.zeros((k_drawers,), dtype=np.float64)
                    for d in occ:
                        cand = it_shadows[d] * _L_BLIP[s_t][None, :]
                        lik = float(cand.sum())
                        liks[d] = lik
                        if lik > 0:
                            it_shadows[d] = cand / lik
                    p_ref = p_ref * liks
                    if p_ref.sum() > 0:
                        p_ref /= p_ref.sum()
                    else:
                        p_ref[last_exp_d] = 1.0

                for d in occ:
                    pn = np.einsum("zs,zsx->zx", it_shadows[d], _TRANS_AB[:, a_t])
                    if pn.sum() > 0:
                        pn /= pn.sum()
                    it_shadows[d] = pn
                    pred_mix += p_ref[d] * pn.sum(axis=0)
                out_probs[bi, t] = pred_mix

    return _probs_to_logits(out_probs)


def causal_bayes_s2(stream_tokens: np.ndarray | torch.Tensor, reset_mask: np.ndarray | torch.Tensor) -> np.ndarray:
    """Exact discrete Bayes over 48 hypotheses (3 laws x 16 ALL_Z) strictly from surface (stream_tokens, reset_mask)."""
    surf = parse_surface_clauses(stream_tokens)
    rm = reset_mask.detach().cpu().numpy() if isinstance(reset_mask, torch.Tensor) else np.asarray(reset_mask, dtype=bool)
    s_obs, a_obs = surf["s_obs"], surf["a_obs"]
    b, t_len = s_obs.shape
    out_probs = np.full((b, t_len, N_STATES), 1.0 / N_STATES, dtype=np.float64)

    for bi in range(b):
        post = np.full((48,), 1.0 / 48.0, dtype=np.float64)
        s_prev, a_prev = -1, -1
        for t in range(t_len):
            s_t, a_t = int(s_obs[bi, t]), int(a_obs[bi, t])
            if a_t < 0 or s_t < 0:
                continue
            if t > 0 and (not rm[bi, t]) and s_prev >= 0 and a_prev >= 0:
                match = (_TBL_S2[:, a_prev, s_prev] == s_t).astype(np.float64) + 1e-9
                post *= match
                post /= post.sum()
            preds = _TBL_S2[:, a_t, s_t]
            prob = np.zeros((N_STATES,), dtype=np.float64)
            np.add.at(prob, preds, post)
            out_probs[bi, t] = prob
            s_prev, a_prev = s_t, a_t
    return _probs_to_logits(out_probs)


def causal_bayes_s3(stream_tokens: np.ndarray | torch.Tensor, reset_mask: np.ndarray | torch.Tensor) -> np.ndarray:
    """Exact causal graph connected-component pooling Bayes-Oracle for S3 8-hop reconsolidation."""
    surf = parse_surface_clauses(stream_tokens)
    rm = reset_mask.detach().cpu().numpy() if isinstance(reset_mask, torch.Tensor) else np.asarray(reset_mask, dtype=bool)
    s_obs, a_obs, h_prim, h_part = surf["s_obs"], surf["a_obs"], surf["h_prim"], surf["h_part"]
    b, t_len = s_obs.shape
    out_probs = np.full((b, t_len, N_STATES), 1.0 / N_STATES, dtype=np.float64)

    for bi in range(b):
        lik_h = np.ones((N_HANDLES, 16, 4), dtype=np.float64) / 64.0
        adj = np.zeros((N_HANDLES, N_HANDLES), dtype=bool)
        s_prev, a_prev, h_prev = -1, -1, -1

        for t in range(t_len):
            s_t, a_t = int(s_obs[bi, t]), int(a_obs[bi, t])
            hp, hc = int(h_prim[bi, t]), int(h_part[bi, t])
            if a_t < 0 or s_t < 0 or hp < 0:
                continue
            if hp >= 0 and hc >= 0:
                adj[hp, hc] = True
                adj[hc, hp] = True

            if t > 0 and (not rm[bi, t]) and hp == h_prev and s_prev >= 0 and a_prev >= 0:
                m_grid = (_TBL_S3[:, a_prev, s_prev] == s_t).reshape(16, 4).astype(np.float64) + 1e-6
                lik_h[hp] *= m_grid
                lik_h[hp] /= lik_h[hp].sum()

            # Connected component of hp through step t
            comp = {hp}
            queue = [hp]
            while queue:
                cur = queue.pop()
                for nxt in np.where(adj[cur])[0]:
                    ni = int(nxt)
                    if ni not in comp:
                        comp.add(ni)
                        queue.append(ni)

            delta_pool = np.ones((4,), dtype=np.float64)
            for node in comp:
                if node != hp:
                    dm = lik_h[node].sum(axis=0) + 1e-12
                    delta_pool *= dm
                    delta_pool /= delta_pool.sum()

            joint = lik_h[hp] * delta_pool[None, :]
            joint /= max(float(joint.sum()), 1e-12)
            preds = _TBL_S3[:, a_t, s_t]
            prob = np.zeros((N_STATES,), dtype=np.float64)
            np.add.at(prob, preds, joint.reshape(64))
            out_probs[bi, t] = prob
            s_prev, a_prev, h_prev = s_t, a_t, hp

    return _probs_to_logits(out_probs)


def causal_bayes_s4(stream_tokens: np.ndarray | torch.Tensor, reset_mask: np.ndarray | torch.Tensor, k_drawers: int = 16) -> np.ndarray:
    """Exact causal discrete elimination + silent deterministic propagation for S4 PyTrace."""
    surf = parse_surface_clauses(stream_tokens)
    rm = reset_mask.detach().cpu().numpy() if isinstance(reset_mask, torch.Tensor) else np.asarray(reset_mask, dtype=bool)
    s_obs, a_obs, h_prim = surf["s_obs"], surf["a_obs"], surf["h_prim"]
    b, t_len = s_obs.shape
    out_probs = np.full((b, t_len, N_STATES), 1.0 / N_STATES, dtype=np.float64)

    for bi in range(b):
        handles = np.full((k_drawers,), -1, dtype=np.int64)
        p_slots = np.full((k_drawers, 16, N_STATES), 1.0 / (16.0 * N_STATES), dtype=np.float64)

        for t in range(t_len):
            a_t = int(a_obs[bi, t])
            s_t = int(s_obs[bi, t])
            hp = int(h_prim[bi, t])
            if a_t < 0:
                continue

            d = int(np.where(handles == hp)[0][0]) if (hp >= 0 and (handles == hp).any()) else -1
            if d < 0:
                empty = np.where(handles < 0)[0]
                d = int(empty[0]) if len(empty) > 0 else _evict_highest_entropy_drawer(handles, p_slots)
                handles[d] = hp
                z_prior = np.full((16,), 1.0 / 16.0, dtype=np.float64)
                p_slots[d] = z_prior[:, None] * (np.eye(N_STATES)[s_t][None, :] if s_t >= 0 else 1.0 / N_STATES)
            elif rm[bi, t]:
                z_prior = p_slots[d].sum(axis=1)
                z_prior /= max(float(z_prior.sum()), 1e-12)
                p_slots[d] = z_prior[:, None] * (np.eye(N_STATES)[s_t][None, :] if s_t >= 0 else 1.0 / N_STATES)
            elif s_t >= 0:
                mask_s = np.full((N_STATES,), 1e-9, dtype=np.float64)
                mask_s[s_t] = 1.0
                p_slots[d] *= mask_s[None, :]
                p_slots[d] /= p_slots[d].sum()

            p_next = np.zeros((16, N_STATES), dtype=np.float64)
            nxt_s = _DET_AB[:, a_t, :]  # [16, 8]
            for zi in range(16):
                for sc in range(N_STATES):
                    p_next[zi, nxt_s[zi, sc]] += p_slots[d, zi, sc]
            p_next /= max(float(p_next.sum()), 1e-12)
            out_probs[bi, t] = p_next.sum(axis=0)
            p_slots[d] = p_next

    return _probs_to_logits(out_probs)


def eval_bayes_s5_ceiling(s5_split: dict[str, Any], s2_tokens_locked: torch.Tensor, budgets: tuple[int, ...] = (1, 2, 3, 4, 6)) -> dict[str, dict[str, float]]:
    """Exact discrete EIG Bayes-Oracle across 48 (law, z) hypotheses on S5 blind simulator."""
    surf2 = parse_surface_clauses(s2_tokens_locked)
    s2_s, s2_a = surf2["s_obs"], surf2["a_obs"]
    n, s2_len = s2_s.shape
    sim = s5_split["sim"]
    sp2 = s5_split["session2_split"]

    out: dict[str, dict[str, float]] = {}
    for b_lim in budgets:
        post = np.full((n, 48), 1.0 / 48.0, dtype=np.float64)
        s_cur = s5_split["s1_init_states"].copy()
        for _ in range(int(b_lim)):
            a_star = np.zeros((n,), dtype=np.int64)
            for bi in range(n):
                sc = int(s_cur[bi])
                best_a, best_h = A_CAND[0], -1.0
                for a in A_CAND:
                    p_sn = np.zeros((N_STATES,), dtype=np.float64)
                    np.add.at(p_sn, _TBL_S2[:, a, sc], post[bi])
                    h_val = -float(np.sum(p_sn * np.log(np.clip(p_sn, 1e-12, 1.0))))
                    if h_val > best_h + 1e-12:
                        best_h = h_val
                        best_a = int(a)
                a_star[bi] = best_a
            s_next = sim.step(s_cur, a_star)
            for bi in range(n):
                match = (_TBL_S2[:, int(a_star[bi]), int(s_cur[bi])] == int(s_next[bi])).astype(np.float64) + 1e-9
                post[bi] *= match
                post[bi] /= post[bi].sum()
            s_cur = s_next

        # Session 2 causal prediction strictly from s2_tokens_locked
        probs2 = np.zeros((n, s2_len, N_STATES), dtype=np.float64)
        for bi in range(n):
            p_b = post[bi].copy()
            for t in range(s2_len):
                st, at = int(s2_s[bi, t]), int(s2_a[bi, t])
                if t > 0:
                    match = (_TBL_S2[:, int(s2_a[bi, t - 1]), int(s2_s[bi, t - 1])] == st).astype(np.float64) + 1e-9
                    p_b *= match
                    p_b /= p_b.sum()
                pr = np.zeros((N_STATES,), dtype=np.float64)
                np.add.at(pr, _TBL_S2[:, at, st], p_b)
                probs2[bi, t] = pr
        logits2 = _probs_to_logits(probs2)
        m = nll_acc_from_logits(logits2, sp2.targets, mask=sp2.eval_mask)
        out[str(b_lim)] = {"acc": m["acc"], "nll": m["nll"]}
    return out


def compute_s4_noisy_step_bound(p1: float, prog_lengths: np.ndarray) -> float:
    """Analytical S4 bound under 1-step S2_abelian accuracy p_1: mean(p_1^L + (1 - p_1^L)/8)."""
    ls = np.asarray(prog_lengths, dtype=np.float64)
    p_l = np.power(float(p1), ls)
    return float(np.mean(p_l + (1.0 - p_l) / float(N_STATES)))


def build_headroom_scoreboard(
    slice_rows: dict[str, dict[str, float]],
    dominance_tol: float = 1e-3,
) -> dict[str, Any]:
    """Build 10-slice headroom scoreboard and assert Mathematical Dominance Law."""
    board: list[dict[str, Any]] = []
    violations: list[str] = []

    for sl_name, vals in slice_rows.items():
        maj = float(vals["0p_Majority"])
        am = float(vals["0p_ActionMarginal"])
        floor_0p = max(maj, am)
        ctf = float(vals["CausalTF-RoPE-Fair"])
        gdn = float(vals["GatedDeltaNet-Fair"])
        t4_n7 = float(vals["T4+N7"])
        u1_f0 = float(vals["U1+F0"])
        b8 = float(vals["Bayes_8Drawer"])
        bunb = float(vals["Bayes_Unbounded"])

        best_non_bayes = max(maj, am, ctf, gdn, t4_n7, u1_f0)
        if bunb < best_non_bayes - dominance_tol:
            violations.append(f"{sl_name}: Bayes_Unbounded={bunb:.4f} < best_non_bayes={best_non_bayes:.4f}")

        denom = max(bunb - floor_0p, 1e-6)
        captured_pct = float(100.0 * (t4_n7 - floor_0p) / denom) if bunb > floor_0p + 1e-6 else 100.0
        rem = float(bunb - t4_n7)
        board.append({
            "slice": sl_name,
            "0p_Majority": maj,
            "0p_ActionMarginal": am,
            "0p_floor": floor_0p,
            "CausalTF-RoPE-Fair": ctf,
            "GatedDeltaNet-Fair": gdn,
            "T4+N7": t4_n7,
            "U1+F0": u1_f0,
            "Bayes_8Drawer": b8,
            "Bayes_Unbounded": bunb,
            "Headroom_Captured_Pct": captured_pct,
            "Solvable_Headroom_Remaining": rem,
        })

    assert not violations, f"Mathematical Dominance Law violated: {violations}"
    board.sort(key=lambda r: r["Solvable_Headroom_Remaining"], reverse=True)
    return {"scoreboard": board, "dominance_violations": violations, "dominance_passed": True}
