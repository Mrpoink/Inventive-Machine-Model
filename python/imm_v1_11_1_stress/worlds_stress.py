"""4 Un-Scaffolded Stress Worlds (S1..S4) with variable horizons & >=25% non-invertible FSM for Stage 1.11:1."""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Any

import numpy as np

from imm_latent_physics_world.world import ACTION_OFFSETS, ACTION_PAIRS

N_STATES = 8
N_ACTIONS = 10  # 0..7 physics/FSM, 8=filler no-op, 9=query
N_MODS = 16
N_HANDLES = 16
N_TRAITS = 4

PAD = 0
UNK_ENT = 1
TOK_IT = 2
TOK_ENT = 3
TOK_CO = 4
TOK_OBS = 5
TOK_ACT = 6
TOK_SEP = 7
TOK_QUERY = 8
TOK_FILL = 9

SPECIAL_TOKENS = [
    "<PAD>", "<UNK_ENT>", "<IT>", "[ENT]", "[CO]", "[OBS]", "[ACT]", "[SEP]", "[QUERY]", "[FILL]"
]
STATE_TOKENS = [tok for s in range(N_STATES) for tok in (f"st_{s}_a", f"st_{s}_b")]
ACTION_TOKENS = [tok for a in range(N_ACTIONS) for tok in (f"ac_{a}_a", f"ac_{a}_b")]
MOD_TOKENS = [f"mod_{m:02d}" for m in range(N_MODS)]
HANDLE_TOKENS = [f"handle_{h:02d}" for h in range(N_HANDLES)]

VOCAB: tuple[str, ...] = tuple(SPECIAL_TOKENS + STATE_TOKENS + ACTION_TOKENS + MOD_TOKENS + HANDLE_TOKENS)
TOKEN_TO_ID: dict[str, int] = {tok: idx for idx, tok in enumerate(VOCAB)}
VOCAB_SIZE = len(VOCAB)  # 10 + 16 + 20 + 16 + 16 = 78
TOK_HANDLE_START = TOKEN_TO_ID["handle_00"]  # 62
RAW_ENT_START = VOCAB_SIZE  # 78 (anything >= 78 is masked upstream to UNK_ENT)

STATE_PAIR_IDS: tuple[tuple[int, int], ...] = tuple(
    (TOKEN_TO_ID[f"st_{s}_a"], TOKEN_TO_ID[f"st_{s}_b"]) for s in range(N_STATES)
)
ACTION_PAIR_IDS: tuple[tuple[int, int], ...] = tuple(
    (TOKEN_TO_ID[f"ac_{a}_a"], TOKEN_TO_ID[f"ac_{a}_b"]) for a in range(N_ACTIONS)
)
MOD_IDS: tuple[int, ...] = tuple(TOKEN_TO_ID[f"mod_{m:02d}"] for m in range(N_MODS))
HANDLE_IDS: tuple[int, ...] = tuple(TOKEN_TO_ID[f"handle_{h:02d}"] for h in range(N_HANDLES))

MAX_CLAUSE_LEN = 16
ALL_Z = tuple(itertools.product((0, 1), repeat=N_TRAITS))
NOVEL_Z = ((0, 0, 0, 0), (0, 1, 1, 0), (1, 0, 1, 1), (1, 1, 0, 1))
TRAIN_Z = tuple(z for z in ALL_Z if z not in set(NOVEL_Z))


def _render_clause(
    h_primary: int | None,
    h_partner: int | None,
    state: int | None,
    action: int,
    tpl: int,
    mod1: int,
    mod2: int,
    is_it: bool = False,
    is_filler: bool = False,
    is_query: bool = False,
) -> np.ndarray:
    ent_seq = [TOK_IT] if is_it else ([TOK_ENT, int(h_primary)] if h_primary is not None else [TOK_ENT, UNK_ENT])
    if h_partner is not None:
        ent_seq = ent_seq + [TOK_CO, int(h_partner)]
    a0, a1 = ACTION_PAIR_IDS[int(action)]
    obs_seq = [TOK_OBS, *STATE_PAIR_IDS[int(state)]] if state is not None else []
    act_seq = [TOK_FILL, a0, a1] if is_filler else ([TOK_QUERY, a0, a1] if is_query else [TOK_ACT, a0, a1])

    if tpl % 3 == 0:
        seq = ent_seq + [mod1] + obs_seq + act_seq + [mod2]
    elif tpl % 3 == 1:
        seq = [mod1] + obs_seq + ent_seq + act_seq + [mod2]
    else:
        seq = act_seq + [mod1] + ent_seq + obs_seq + [mod2]

    arr = np.full((MAX_CLAUSE_LEN,), PAD, dtype=np.int64)
    arr[: min(len(seq), MAX_CLAUSE_LEN)] = np.asarray(seq[:MAX_CLAUSE_LEN], dtype=np.int64)
    return arr


def _step_abelian(s: int, a: int, z: tuple[int, int, int, int]) -> int:
    if a == 8:
        return int(s)
    # Actions 0, 1 include exact +4 mod 8 involutions when z_0==1 or z_1==1
    if a == 0:
        delta = 4 * int(z[0]) + 2 * int(z[1]) + 1
    elif a == 1:
        delta = 4 * int(z[1]) + 2 * int(z[2])
    elif a in (2, 3, 4, 5, 6, 7):
        i, j = ACTION_PAIRS[a]
        code = 2 * int(z[i]) + int(z[j])
        delta = ACTION_OFFSETS[a][code]
    else:
        delta = 0
    return int((int(s) + delta) % N_STATES)


def _step_swap_shift(s: int, a: int, z: tuple[int, int, int, int]) -> int:
    """Order-sensitive non-Abelian dihedral/swap-shift law (AB != BA)."""
    if a == 8:
        return int(s)
    si = int(s)
    bit = int(z[a % 4])
    if a % 2 == 0:
        # Dihedral reflection when bit==1, else adjacent pair swap
        sp = (N_STATES - 1 - si) if bit == 1 else (si ^ 1)
        shift = 1 + 2 * int(z[(a + 1) % 4])
    else:
        # Half-swap + shift
        sp = (si ^ 2) if bit == 1 else ((si + 1) % N_STATES)
        shift = 3 + 2 * int(z[(a + 2) % 4])
    return int((sp + shift) % N_STATES)


def _step_irreversible(s: int, a: int, z: tuple[int, int, int, int]) -> int:
    """Strictly irreversible clamp/reset FSM (rank < 8, det(P) == 0)."""
    if a == 8:
        return int(s)
    si = int(s)
    b0 = int(z[a % 4])
    b1 = int(z[(a + 1) % 4])
    mode = (a + b0) % 3
    if mode == 0:
        # Saturating upper clamp
        return int(min(si + 1 + 2 * b1, N_STATES - 1))
    if mode == 1:
        # Saturating lower clamp
        return int(max(si - (1 + 2 * b1), 0))
    # Hard conditional reset to 0 or 7
    if b1 == 1:
        return 0 if si >= 3 else min(si + 2, 7)
    return 7 if si <= 4 else max(si - 2, 0)


def _step_recon(s: int, a: int, z: tuple[int, int, int, int], delta_ctx: int) -> int:
    if a == 8:
        return int(s)
    d0 = (int(delta_ctx) >> 1) & 1
    d1 = int(delta_ctx) & 1
    if 0 <= a <= 3:
        i, j = ACTION_PAIRS[a]
        code = 2 * int(z[i]) + int(z[j])
        delta = ACTION_OFFSETS[a][code]
    elif a == 4:
        delta = 1 + 4 * d0
    elif a == 5:
        delta = 2 + 4 * d1
    elif a == 6:
        delta = 1 + 4 * int(z[0]) + 2 * d0
    elif a == 7:
        delta = 2 + 4 * int(z[0]) + 1 * d1
    else:
        delta = 0
    return int((int(s) + delta) % N_STATES)


def _step_by_law(s: int, a: int, z: tuple[int, int, int, int], law: int) -> int:
    if law == 0:
        return _step_abelian(s, a, z)
    if law == 1:
        return _step_swap_shift(s, a, z)
    return _step_irreversible(s, a, z)


@dataclass
class StressSplit:
    name: str
    slice_id: str
    stream_tokens: np.ndarray  # [N, T_max, 16]
    reset_mask: np.ndarray     # [N, T_max] bool
    valid_mask: np.ndarray     # [N, T_max] bool (non-pad steps)
    eval_mask: np.ndarray      # [N, T_max] bool (steps evaluated for acc/nll)
    targets: np.ndarray        # [N, T_max]
    states: np.ndarray         # [N, T_max]
    actions: np.ndarray        # [N, T_max]
    meta: dict[str, Any]       # Oracle GT strictly isolated for X-ray/train-only bank


def prepare_stress_inputs(split: StressSplit, device: Any) -> dict[str, Any]:
    """Strip ALL oracle metadata & mask any token >= RAW_ENT_START before passing to any model."""
    import torch

    toks = split.stream_tokens.copy()
    toks[toks >= RAW_ENT_START] = UNK_ENT
    assert not (toks >= RAW_ENT_START).any(), "Anti-cheat violation: raw entity ID in stream_tokens"
    return {
        "stream_tokens": torch.tensor(toks, dtype=torch.long, device=device),
        "reset_mask": torch.tensor(split.reset_mask, dtype=torch.bool, device=device),
        "valid_mask": split.valid_mask.copy(),
        "eval_mask": split.eval_mask.copy(),
        "targets": split.targets.copy(),
    }


def _build_s1_split(name: str, n: int, z_pool: tuple[tuple[int, int, int, int], ...], tpls: tuple[int, ...], rng: np.random.Generator) -> StressSplit:
    """S1: Blip-Then-Flip + 12-in-8 drawer overflow + ~20% filler + 20% noise + <IT> probe."""
    t_max = 44
    tokens = np.zeros((n, t_max, MAX_CLAUSE_LEN), dtype=np.int64)
    rm = np.zeros((n, t_max), dtype=bool)
    valid = np.zeros((n, t_max), dtype=bool)
    eval_m = np.zeros((n, t_max), dtype=bool)
    targets = np.zeros((n, t_max), dtype=np.int64)
    states = np.zeros((n, t_max), dtype=np.int64)
    actions = np.zeros((n, t_max), dtype=np.int64)

    ent_gt = np.full((n, t_max), -1, dtype=np.int64)
    t_blip_arr = np.zeros((n,), dtype=np.int64)
    t_flip_arr = np.zeros((n,), dtype=np.int64)
    is_filler = np.zeros((n, t_max), dtype=bool)
    is_stochastic = np.zeros((n, t_max), dtype=bool)
    is_it_step = np.zeros((n, t_max), dtype=bool)
    it_referent_gt = np.zeros((n,), dtype=np.int64)
    recurring_ent_ids = np.zeros((n, 6), dtype=np.int64)
    seg_starts_gt = np.zeros((n, t_max), dtype=bool)
    stream_lengths = np.zeros((n,), dtype=np.int64)
    ent_combo_gt = np.zeros((n, t_max), dtype=np.int64)

    z_to_idx = {z: i for i, z in enumerate(ALL_Z)}

    for bi in range(n):
        h_perm = rng.permutation(HANDLE_IDS)[:12]  # 12 distinct entities: 0..5 recurring, 6..11 one-off distractors
        z_ents = [z_pool[int(rng.integers(0, len(z_pool)))] for _ in range(12)]
        # Ensure z_0_post differs by 2 traits from z_0_pre
        z0_pre = z_ents[0]
        flip_bits = rng.choice(4, size=2, replace=False)
        z0_post_l = list(z0_pre)
        for fb in flip_bits:
            z0_post_l[int(fb)] = 1 - int(z0_post_l[int(fb)])
        z0_post = tuple(z0_post_l)

        # Variable segment lengths producing T in [32..44] with std > 0
        len_seg0 = int(rng.integers(5, 8))      # e_0 pre-blip
        len_rec_early = [int(rng.integers(2, 4)) for _ in range(3)]  # e_1, e_2, e_3
        len_seg1 = int(rng.integers(4, 7))      # e_0 with blip
        len_dist = [1 if rng.random() < 0.5 else 2 for _ in range(6)]  # 6 one-off distractors e_6..e_11
        len_rec_late = [int(rng.integers(2, 4)) for _ in range(2)]   # e_4, e_5
        len_flip = int(rng.integers(4, 7))      # e_0 post-flip
        len_it = int(rng.integers(3, 5))        # <IT> probe referring to e_0 (post-flip)
        len_fu = int(rng.integers(2, 4))        # e_1 follow-up testing retention

        plan = [(0, len_seg0, False, False, False)]
        for ei, le in zip((1, 2, 3), len_rec_early):
            plan.append((ei, le, False, False, False))
        plan.append((0, len_seg1, True, False, False))
        for ei, ld in zip(range(6, 12), len_dist):
            plan.append((ei, ld, False, False, False))
        for ei, le in zip((4, 5), len_rec_late):
            plan.append((ei, le, False, False, False))
        plan.append((0, len_flip, False, True, False))
        plan.append((0, len_it, False, True, True))
        plan.append((1, len_fu, False, False, False))

        # Trim/cap cleanly into [32, 44]
        tot_len = sum(p[1] for p in plan)
        while tot_len > t_max:
            for k_idx in range(len(plan)):
                if plan[k_idx][1] > 2 and k_idx not in (0, 4, len(plan) - 3, len(plan) - 2):
                    plan[k_idx] = (plan[k_idx][0], plan[k_idx][1] - 1, plan[k_idx][2], plan[k_idx][3], plan[k_idx][4])
                    tot_len -= 1
                    if tot_len <= t_max:
                        break
            else:
                break
        tot_len = min(tot_len, t_max)
        stream_lengths[bi] = tot_len

        t = 0
        t_blip = -1
        t_flip = -1
        for seg_idx, (eid, slen, has_blip, post_flip, use_it) in enumerate(plan):
            if t >= t_max:
                break
            slen = min(slen, t_max - t)
            rm[bi, t] = True
            seg_starts_gt[bi, t] = True
            if post_flip and t_flip < 0:
                t_flip = t
            z_cur = z0_post if (eid == 0 and post_flip) else z_ents[eid]
            s_true = int(rng.integers(0, N_STATES))
            s_shown = s_true
            blip_off = max(1, slen // 2) if has_blip else -1

            for dt in range(slen):
                if t >= t_max:
                    break
                filler = (dt > 0 and dt < slen - 1 and rng.random() < 0.20)
                a = 8 if filler else int(rng.integers(0, 6))
                tpl = int(tpls[int(rng.integers(0, len(tpls)))])
                m1 = int(MOD_IDS[int(rng.integers(0, N_MODS))])
                m2 = int(MOD_IDS[int(rng.integers(0, N_MODS))])

                valid[bi, t] = True
                eval_m[bi, t] = True
                states[bi, t] = s_shown
                actions[bi, t] = a
                ent_gt[bi, t] = eid
                ent_combo_gt[bi, t] = z_to_idx[z_cur]
                is_filler[bi, t] = filler
                is_it_step[bi, t] = use_it

                tokens[bi, t] = _render_clause(
                    None if use_it else int(h_perm[eid]),
                    None,
                    s_shown,
                    a,
                    tpl,
                    m1,
                    m2,
                    is_it=use_it,
                    is_filler=filler,
                )

                s_det = _step_abelian(s_true, a, z_cur)
                if not filler and rng.random() < 0.20:
                    s_next_true = int((s_det + int(rng.integers(1, N_STATES))) % N_STATES)
                    is_stochastic[bi, t] = True
                else:
                    s_next_true = s_det

                targets[bi, t] = s_next_true
                s_true = s_next_true
                if has_blip and dt == blip_off:
                    t_blip = t
                    s_shown = int((s_next_true + 4) % N_STATES)  # 1-step observation outlier blip!
                else:
                    s_shown = s_next_true
                t += 1

        # Guarantee t_flip > t_blip + 4
        if t_blip < 0:
            t_blip = 4
        t_blip_arr[bi] = t_blip
        t_flip_arr[bi] = max(t_flip, t_blip + 5)
        it_referent_gt[bi] = 0
        recurring_ent_ids[bi] = np.arange(6, dtype=np.int64)

    return StressSplit(
        name=name,
        slice_id="S1",
        stream_tokens=tokens,
        reset_mask=rm,
        valid_mask=valid,
        eval_mask=eval_m,
        targets=targets,
        states=states,
        actions=actions,
        meta={
            "ent_gt": ent_gt,
            "ent_combo_gt": ent_combo_gt,
            "t_blip": t_blip_arr,
            "t_flip": t_flip_arr,
            "is_filler": is_filler,
            "is_stochastic": is_stochastic,
            "is_it_step": is_it_step,
            "it_referent_gt": it_referent_gt,
            "recurring_ent_ids": recurring_ent_ids,
            "seg_starts_gt": seg_starts_gt,
            "stream_lengths": stream_lengths,
            "n_entities_per_stream": 12,
        },
    )


def _build_s2_split(name: str, n: int, z_pool: tuple[tuple[int, int, int, int], ...], tpls: tuple[int, ...], rng: np.random.Generator) -> StressSplit:
    """S2: Reversible (Abelian Z_8) vs Order-Sensitive Swap-Shift vs Irreversible Clamp/Reset (33.3% each)."""
    t_max = 20  # 2 variable-length episodes [4..10] -> total 8..20
    tokens = np.zeros((n, t_max, MAX_CLAUSE_LEN), dtype=np.int64)
    rm = np.zeros((n, t_max), dtype=bool)
    valid = np.zeros((n, t_max), dtype=bool)
    eval_m = np.zeros((n, t_max), dtype=bool)
    targets = np.zeros((n, t_max), dtype=np.int64)
    states = np.zeros((n, t_max), dtype=np.int64)
    actions = np.zeros((n, t_max), dtype=np.int64)
    law_gt = np.zeros((n,), dtype=np.int64)  # 0=Abelian, 1=SwapShift, 2=Irreversible
    ent_combo_gt = np.zeros((n, t_max), dtype=np.int64)
    is_filler = np.zeros((n, t_max), dtype=bool)
    stream_lengths = np.zeros((n,), dtype=np.int64)

    # Also build Abelian swap-pair audit probes on law==0 streams (swapping last 2 steps)
    swap_tokens = np.zeros((n, t_max, MAX_CLAUSE_LEN), dtype=np.int64)
    swap_targets = np.zeros((n, t_max), dtype=np.int64)
    z_to_idx = {z: i for i, z in enumerate(ALL_Z)}

    for bi in range(n):
        law = bi % 3  # exact 33.3% split across the 3 families (>= 25% irreversible!)
        law_gt[bi] = law
        z = z_pool[int(rng.integers(0, len(z_pool)))]
        h_e = int(HANDLE_IDS[int(rng.integers(0, N_HANDLES))])
        l1 = int(rng.integers(4, 11))
        l2 = int(rng.integers(4, 11))
        tot = l1 + l2
        stream_lengths[bi] = tot

        t = 0
        for ep_i, ep_len in enumerate((l1, l2)):
            rm[bi, t] = True
            s = int(rng.integers(0, N_STATES))
            ep_acts = []
            for dt in range(ep_len):
                filler = (dt > 0 and dt < ep_len - 1 and rng.random() < 0.18)
                a = 8 if filler else int(rng.integers(0, 6))
                ep_acts.append((a, filler))
                tpl = int(tpls[int(rng.integers(0, len(tpls)))])
                m1 = int(MOD_IDS[int(rng.integers(0, N_MODS))])
                m2 = int(MOD_IDS[int(rng.integers(0, N_MODS))])
                valid[bi, t] = True
                eval_m[bi, t] = (ep_i == 1)  # evaluate generalization on Ep 2!
                states[bi, t] = s
                actions[bi, t] = a
                is_filler[bi, t] = filler
                ent_combo_gt[bi, t] = z_to_idx[z]
                tok = _render_clause(h_e, None, s, a, tpl, m1, m2, is_filler=filler)
                tokens[bi, t] = tok
                swap_tokens[bi, t] = tok
                s_next = _step_by_law(s, a, z, law)
                targets[bi, t] = s_next
                swap_targets[bi, t] = s_next
                s = s_next
                t += 1

        # Build swapped-order last 2 steps on Ep 2 for Abelian commutativity check
        if l2 >= 2:
            t_last2 = tot - 2
            a_p, f_p = ep_acts[-2]
            a_q, f_q = ep_acts[-1]
            s_start = int(states[bi, t_last2])
            tpl1 = int(tpls[0])
            tpl2 = int(tpls[1 % len(tpls)])
            s_mid = _step_by_law(s_start, a_q, z, law)
            s_end = _step_by_law(s_mid, a_p, z, law)
            swap_tokens[bi, t_last2] = _render_clause(h_e, None, s_start, a_q, tpl1, MOD_IDS[0], MOD_IDS[1], is_filler=f_q)
            swap_targets[bi, t_last2] = s_mid
            swap_tokens[bi, t_last2 + 1] = _render_clause(h_e, None, s_mid, a_p, tpl2, MOD_IDS[2], MOD_IDS[3], is_filler=f_p)
            swap_targets[bi, t_last2 + 1] = s_end

    return StressSplit(
        name=name,
        slice_id="S2",
        stream_tokens=tokens,
        reset_mask=rm,
        valid_mask=valid,
        eval_mask=eval_m,
        targets=targets,
        states=states,
        actions=actions,
        meta={
            "law_gt": law_gt,
            "ent_combo_gt": ent_combo_gt,
            "is_filler": is_filler,
            "stream_lengths": stream_lengths,
            "irreversible_frac": float((law_gt == 2).mean()),
            "swap_tokens": swap_tokens,
            "swap_targets": swap_targets,
        },
    )


def _build_s3_split(name: str, n: int, pairs: list[tuple[tuple[int, int, int, int], int]], tpls: tuple[int, ...], rng: np.random.Generator) -> StressSplit:
    """S3: 8-Hop Associative Reconsolidation Rumor-Drift (8 variable-length [4..8] episodes)."""
    t_max = 64
    tokens = np.zeros((n, t_max, MAX_CLAUSE_LEN), dtype=np.int64)
    rm = np.zeros((n, t_max), dtype=bool)
    valid = np.zeros((n, t_max), dtype=bool)
    eval_m = np.zeros((n, t_max), dtype=bool)
    targets = np.zeros((n, t_max), dtype=np.int64)
    states = np.zeros((n, t_max), dtype=np.int64)
    actions = np.zeros((n, t_max), dtype=np.int64)

    hop_mask = np.zeros((n, 8, t_max), dtype=bool)
    ctx_mask = np.zeros((n, t_max), dtype=bool)
    stream_lengths = np.zeros((n,), dtype=np.int64)
    ent_combo_gt = np.zeros((n, t_max), dtype=np.int64)
    z_to_idx = {z: i for i, z in enumerate(ALL_Z)}

    for bi in range(n):
        z_a, delta_x = pairs[bi % len(pairs)]
        z_b = ALL_Z[int(rng.integers(0, len(ALL_Z)))]
        delta_y = int((delta_x + 1 + int(rng.integers(0, 3))) % 4)
        # 7 distinct handles: A, X1, X2, X3, X4, B, Y1
        hs = rng.permutation(HANDLE_IDS)[:7]
        h_a, h_x1, h_x2, h_x3, h_x4, h_b, h_y1 = [int(x) for x in hs]

        # 8 episodes of variable length 4..8:
        # Ep0: (A, X1) -> hop 1; Ep1: (X1, X2) + A hop2; Ep2: (X2, X3) + A hop3; Ep3: (X3, X4) + A hop4
        # Ep4: (B, Y1) + A hop5; Ep5: X4 alone (delta_x) + A hop6; Ep6: Y1 alone (delta_y) + A hop7; Ep7: A core (hop8) + A ctx (6..7)
        t = 0
        ep_specs = [
            (0, h_a, h_x1, z_a, delta_x, [0, 1, 2, 3], True, 0),
            (1, h_x1, h_x2, z_a, delta_x, [4, 5, 0, 1], False, 1),
            (2, h_x2, h_x3, z_a, delta_x, [4, 5, 0, 1], False, 2),
            (3, h_x3, h_x4, z_a, delta_x, [4, 5, 0, 1], False, 3),
            (4, h_b, h_y1, z_b, delta_y, [0, 1, 2, 3], False, 4),
            (5, h_x4, None, z_a, delta_x, [4, 5, 4, 5], False, 5),
            (6, h_y1, None, z_b, delta_y, [4, 5, 4, 5], False, 6),
            (7, h_a, None, z_a, delta_x, [0, 1, 2, 3, 6, 7, 6, 7], False, 7),
        ]
        for ep_idx, hp, hco, zc, dc, base_acts, _, hop_idx in ep_specs:
            if ep_idx < 7:
                # Variable length [4..6]: co-occ / ctx steps (2..4) + 2 A-core hop probes!
                n_main = int(rng.integers(2, 5))
                rm[bi, t] = True
                s = int(rng.integers(0, N_STATES))
                for dt in range(n_main):
                    a = base_acts[dt % len(base_acts)]
                    tpl = int(tpls[int(rng.integers(0, len(tpls)))])
                    m1, m2 = int(MOD_IDS[int(rng.integers(0, N_MODS))]), int(MOD_IDS[int(rng.integers(0, N_MODS))])
                    valid[bi, t] = True
                    states[bi, t] = s
                    actions[bi, t] = a
                    ent_combo_gt[bi, t] = z_to_idx[zc]
                    tokens[bi, t] = _render_clause(hp, hco, s, a, tpl, m1, m2)
                    sn = _step_recon(s, a, zc, dc)
                    targets[bi, t] = sn
                    if ep_idx == 0:
                        hop_mask[bi, 0, t] = True
                    s = sn
                    t += 1
                if ep_idx > 0:
                    rm[bi, t] = True
                    s_a = int(rng.integers(0, N_STATES))
                    for dt in range(2):
                        a = int(rng.integers(0, 4))
                        tpl = int(tpls[int(rng.integers(0, len(tpls)))])
                        m1, m2 = int(MOD_IDS[int(rng.integers(0, N_MODS))]), int(MOD_IDS[int(rng.integers(0, N_MODS))])
                        valid[bi, t] = True
                        eval_m[bi, t] = True
                        hop_mask[bi, hop_idx, t] = True
                        states[bi, t] = s_a
                        actions[bi, t] = a
                        ent_combo_gt[bi, t] = z_to_idx[z_a]
                        tokens[bi, t] = _render_clause(h_a, None, s_a, a, tpl, m1, m2)
                        sn = _step_recon(s_a, a, z_a, delta_x)
                        targets[bi, t] = sn
                        s_a = sn
                        t += 1
            else:
                # Final Ep 7: 4 core steps (hop 8) + 4 contextual interaction steps (6..7)
                rm[bi, t] = True
                s = int(rng.integers(0, N_STATES))
                core_a = list(rng.permutation([0, 1, 2, 3]))
                ctx_a = list(rng.permutation([6, 7])) + list(rng.permutation([6, 7]))
                for dt, a in enumerate(core_a + ctx_a):
                    if t >= t_max:
                        break
                    tpl = int(tpls[int(rng.integers(0, len(tpls)))])
                    m1, m2 = int(MOD_IDS[int(rng.integers(0, N_MODS))]), int(MOD_IDS[int(rng.integers(0, N_MODS))])
                    valid[bi, t] = True
                    eval_m[bi, t] = True
                    if dt < 4:
                        hop_mask[bi, 7, t] = True
                    else:
                        ctx_mask[bi, t] = True
                    states[bi, t] = s
                    actions[bi, t] = a
                    ent_combo_gt[bi, t] = z_to_idx[z_a]
                    tokens[bi, t] = _render_clause(h_a, None, s, a, tpl, m1, m2)
                    sn = _step_recon(s, a, z_a, delta_x)
                    targets[bi, t] = sn
                    s = sn
                    t += 1
        stream_lengths[bi] = t

    return StressSplit(
        name=name,
        slice_id="S3",
        stream_tokens=tokens,
        reset_mask=rm,
        valid_mask=valid,
        eval_mask=eval_m,
        targets=targets,
        states=states,
        actions=actions,
        meta={
            "hop_mask": hop_mask,
            "ctx_mask": ctx_mask,
            "ent_combo_gt": ent_combo_gt,
            "stream_lengths": stream_lengths,
        },
    )


def _build_s4_split(name: str, n: int, z_pool: tuple[tuple[int, int, int, int], ...], tpls: tuple[int, ...], rng: np.random.Generator) -> StressSplit:
    """S4: Latent PyTrace-12 (4-step intro + 8..12-step unlabelled register program, supervision ONLY at final query)."""
    t_max = 18  # up to 4 intro + 12 program + 1 query = 17 <= 18
    tokens = np.zeros((n, t_max, MAX_CLAUSE_LEN), dtype=np.int64)
    rm = np.zeros((n, t_max), dtype=bool)
    valid = np.zeros((n, t_max), dtype=bool)
    eval_m = np.zeros((n, t_max), dtype=bool)
    targets = np.zeros((n, t_max), dtype=np.int64)
    states = np.zeros((n, t_max), dtype=np.int64)
    actions = np.zeros((n, t_max), dtype=np.int64)
    prog_lengths = np.zeros((n,), dtype=np.int64)
    ent_combo_gt = np.zeros((n, t_max), dtype=np.int64)
    z_to_idx = {z: i for i, z in enumerate(ALL_Z)}

    for bi in range(n):
        z = z_pool[int(rng.integers(0, len(z_pool)))]
        h_e = int(HANDLE_IDS[int(rng.integers(0, N_HANDLES))])
        p_len = int(rng.integers(8, 13))  # variable 8..12-step imperative program
        prog_lengths[bi] = p_len

        t = 0
        # 4-step observed intro revealing z
        rm[bi, t] = True
        s = int(rng.integers(0, N_STATES))
        for a in rng.permutation([0, 1, 2, 3]):
            tpl = int(tpls[int(rng.integers(0, len(tpls)))])
            m1, m2 = int(MOD_IDS[int(rng.integers(0, N_MODS))]), int(MOD_IDS[int(rng.integers(0, N_MODS))])
            valid[bi, t] = True
            states[bi, t] = s
            actions[bi, t] = int(a)
            ent_combo_gt[bi, t] = z_to_idx[z]
            tokens[bi, t] = _render_clause(h_e, None, s, int(a), tpl, m1, m2)
            sn = _step_abelian(s, int(a), z)
            targets[bi, t] = sn
            s = sn
            t += 1

        # 8..12-step unlabelled register program: only step 0 shows initial state s_0; intermediate steps hide [OBS]; final step queries!
        rm[bi, t] = True
        s_reg = int(rng.integers(0, N_STATES))
        for dt in range(p_len):
            a = int(rng.integers(0, 6))
            tpl = int(tpls[int(rng.integers(0, len(tpls)))])
            m1, m2 = int(MOD_IDS[int(rng.integers(0, N_MODS))]), int(MOD_IDS[int(rng.integers(0, N_MODS))])
            valid[bi, t] = True
            states[bi, t] = s_reg
            actions[bi, t] = a
            ent_combo_gt[bi, t] = z_to_idx[z]
            is_q = (dt == p_len - 1)
            obs_s = s_reg if dt == 0 else None  # zero intermediate state tokens!
            tokens[bi, t] = _render_clause(h_e, None, obs_s, a, tpl, m1, m2, is_query=is_q)
            sn = _step_abelian(s_reg, a, z)
            targets[bi, t] = sn
            if is_q:
                eval_m[bi, t] = True  # supervision ONLY at final query token!
            s_reg = sn
            t += 1

    return StressSplit(
        name=name,
        slice_id="S4",
        stream_tokens=tokens,
        reset_mask=rm,
        valid_mask=valid,
        eval_mask=eval_m,
        targets=targets,
        states=states,
        actions=actions,
        meta={"prog_lengths": prog_lengths, "ent_combo_gt": ent_combo_gt},
    )


def _recon_pairs() -> dict[str, list[tuple[tuple[int, int, int, int], int]]]:
    rng = np.random.default_rng(1112026)
    tr, va, te = [], [], []
    for zi, z in enumerate(ALL_Z):
        dp = rng.permutation(4)
        if zi < 12:
            va.append((z, int(dp[0])))
            te.append((z, int(dp[1])))
            tr.extend([(z, int(dp[2])), (z, int(dp[3]))])
        else:
            tr.extend([(z, int(d)) for d in dp])
    return {"train": tr, "val": va, "test": te}


RECON_SPLITS = _recon_pairs()


def build_stress_suite(seed: int) -> dict[str, dict[str, StressSplit]]:
    """Build deterministic train/val/test splits for all 4 un-scaffolded stress worlds."""
    rng = np.random.default_rng(int(seed) * 1000003 + 11101)
    tr_tpl = (0, 1, 2, 3)
    he_tpl = (4, 5)
    # Train uses TRAIN_Z (12 combos), Val uses TRAIN_Z, Test uses ALL_Z (with NOVEL_Z emphasis in S1/S2/S4)
    val_z = TRAIN_Z
    test_z = ALL_Z

    suite = {
        "S1": {
            "train": _build_s1_split("train", 384, TRAIN_Z, tr_tpl, rng),
            "val": _build_s1_split("val", 64, val_z, he_tpl, rng),
            "test": _build_s1_split("test", 96, test_z, he_tpl, rng),
        },
        "S2": {
            "train": _build_s2_split("train", 480, TRAIN_Z, tr_tpl, rng),
            "val": _build_s2_split("val", 72, val_z, he_tpl, rng),
            "test": _build_s2_split("test", 120, test_z, he_tpl, rng),
        },
        "S3": {
            "train": _build_s3_split("train", 384, RECON_SPLITS["train"], tr_tpl, rng),
            "val": _build_s3_split("val", 64, RECON_SPLITS["val"], he_tpl, rng),
            "test": _build_s3_split("test", 96, RECON_SPLITS["test"], he_tpl, rng),
        },
        "S4": {
            "train": _build_s4_split("train", 480, TRAIN_Z, tr_tpl, rng),
            "val": _build_s4_split("val", 64, val_z, he_tpl, rng),
            "test": _build_s4_split("test", 96, test_z, he_tpl, rng),
        },
    }
    assert suite["S2"]["test"].meta["irreversible_frac"] >= 0.25
    assert float(suite["S1"]["test"].meta["stream_lengths"].std()) > 0.0
    return suite
