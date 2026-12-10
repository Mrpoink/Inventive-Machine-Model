"""Deterministic 3-Episode Associative Reconsolidation World (Protocol B) for Stage 10a."""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Any

import numpy as np

from imm_latent_physics_world.world import ACTION_OFFSETS, ACTION_PAIRS

N_TRAITS = 4
N_CTX_BITS = 2
N_DELTAS = 4
N_STATES = 8
N_ACTIONS = 8
N_MODS = 16
N_HANDLES = 16
K_RECON = 24  # Ep1 (8) + Ep2 (8) + Ep3 (8)
MAX_LEN_RECON = 16

TRAIN_TEMPLATES = (0, 1, 2, 3)
HELD_TEMPLATES = (4, 5)

# Special & surface vocab (0..54), handles (55..70)
PAD = 0
UNK_ENT = 1
TOK_ENT = 2
TOK_OBS = 3
TOK_ACT = 4
TOK_SEP = 5
TOK_CO = 6

SPECIAL_TOKENS = ["<PAD>", "<UNK_ENT>", "[ENT]", "[OBS]", "[ACT]", "[SEP]", "[CO]"]
STATE_TOKENS = [tok for s in range(N_STATES) for tok in (f"st_{s}_a", f"st_{s}_b")]
ACTION_TOKENS = [tok for a in range(N_ACTIONS) for tok in (f"ac_{a}_a", f"ac_{a}_b")]
MOD_TOKENS = [f"mod_{m:02d}" for m in range(N_MODS)]
SURFACE_VOCAB = SPECIAL_TOKENS + STATE_TOKENS + ACTION_TOKENS + MOD_TOKENS

TOK_HANDLE_START = len(SURFACE_VOCAB)  # 7 + 16 + 16 + 16 = 55
HANDLE_TOKENS = [f"handle_{h:02d}" for h in range(N_HANDLES)]
VOCAB_RECON: tuple[str, ...] = tuple(SURFACE_VOCAB + HANDLE_TOKENS)
TOKEN_TO_ID_RECON: dict[str, int] = {tok: idx for idx, tok in enumerate(VOCAB_RECON)}
VOCAB_SIZE_RECON = len(VOCAB_RECON)  # 71
RECON_RAW_ENT_START = VOCAB_SIZE_RECON  # Any raw token >= 71 is masked upstream to UNK_ENT

STATE_PAIR_IDS: tuple[tuple[int, int], ...] = tuple(
    (TOKEN_TO_ID_RECON[f"st_{s}_a"], TOKEN_TO_ID_RECON[f"st_{s}_b"]) for s in range(N_STATES)
)
ACTION_PAIR_IDS: tuple[tuple[int, int], ...] = tuple(
    (TOKEN_TO_ID_RECON[f"ac_{a}_a"], TOKEN_TO_ID_RECON[f"ac_{a}_b"]) for a in range(N_ACTIONS)
)
MOD_IDS: tuple[int, ...] = tuple(TOKEN_TO_ID_RECON[f"mod_{m:02d}"] for m in range(N_MODS))
HANDLE_IDS: tuple[int, ...] = tuple(TOKEN_TO_ID_RECON[f"handle_{h:02d}"] for h in range(N_HANDLES))


def _build_disjoint_assignments() -> dict[str, list[tuple[tuple[int, int, int, int], int]]]:
    """Partition all 64 (z_A, delta_X) combinations into disjoint train (40), val (12), test (12)."""
    all_z = list(itertools.product((0, 1), repeat=N_TRAITS))
    all_pairs = [(z, d) for z in all_z for d in range(N_DELTAS)]
    rng = np.random.default_rng(2026001)
    # Latin-like balanced holdout: for each of 16 z, assign 1 delta to val or test, ensuring every z and delta in train
    train_pairs: list[tuple[tuple[int, int, int, int], int]] = []
    val_pairs: list[tuple[tuple[int, int, int, int], int]] = []
    test_pairs: list[tuple[tuple[int, int, int, int], int]] = []
    val_d = rng.permutation(16)
    for zi, z in enumerate(all_z):
        d_perm = rng.permutation(N_DELTAS)
        # 2 or 3 in train, 12 total in val, 12 total in test
        if zi < 12:
            val_pairs.append((z, int(d_perm[0])))
            test_pairs.append((z, int(d_perm[1])))
            train_pairs.append((z, int(d_perm[2])))
            train_pairs.append((z, int(d_perm[3])))
        else:
            for d in d_perm:
                train_pairs.append((z, int(d)))
    assert len(train_pairs) == 40 and len(val_pairs) == 12 and len(test_pairs) == 12
    assert set(train_pairs).isdisjoint(set(val_pairs))
    assert set(train_pairs).isdisjoint(set(test_pairs))
    assert set(val_pairs).isdisjoint(set(test_pairs))
    assert len(set(train_pairs) | set(val_pairs) | set(test_pairs)) == len(all_pairs)
    return {"train": train_pairs, "val": val_pairs, "test": test_pairs}


ASSIGNMENT_SPLITS = _build_disjoint_assignments()


def _render_recon_clause(
    h_primary: int,
    h_partner: int | None,
    state: int,
    action: int,
    template: int,
    mod1: int,
    mod2: int,
) -> np.ndarray:
    s0, s1 = STATE_PAIR_IDS[int(state)]
    a0, a1 = ACTION_PAIR_IDS[int(action)]
    if h_partner is None:
        if template == 0:
            seq = [TOK_ENT, h_primary, mod1, TOK_OBS, s0, s1, TOK_ACT, a0, a1, mod2]
        elif template == 1:
            seq = [mod1, TOK_OBS, s0, s1, TOK_ENT, h_primary, TOK_ACT, a0, a1, mod2]
        elif template == 2:
            seq = [TOK_ACT, a0, a1, mod1, TOK_ENT, h_primary, TOK_OBS, s0, s1, mod2]
        elif template == 3:
            seq = [TOK_ENT, h_primary, TOK_ACT, a0, a1, mod1, TOK_OBS, s0, s1, mod2]
        elif template == 4:
            seq = [mod1, TOK_ACT, a0, a1, TOK_OBS, s0, s1, TOK_ENT, h_primary, mod2]
        else:
            seq = [TOK_OBS, s0, s1, mod1, TOK_ACT, a0, a1, mod2, TOK_ENT, h_primary]
    else:
        if template == 0:
            seq = [TOK_ENT, h_primary, TOK_CO, h_partner, mod1, TOK_OBS, s0, s1, TOK_ACT, a0, a1, mod2]
        elif template == 1:
            seq = [mod1, TOK_OBS, s0, s1, TOK_ENT, h_primary, TOK_CO, h_partner, TOK_ACT, a0, a1, mod2]
        elif template == 2:
            seq = [TOK_ACT, a0, a1, TOK_CO, h_partner, TOK_ENT, h_primary, TOK_OBS, s0, s1, mod2]
        elif template == 3:
            seq = [TOK_ENT, h_primary, TOK_ACT, a0, a1, mod1, TOK_OBS, s0, s1, TOK_CO, h_partner, mod2]
        elif template == 4:
            seq = [mod1, TOK_ACT, a0, a1, TOK_OBS, s0, s1, TOK_CO, h_partner, TOK_ENT, h_primary, mod2]
        else:
            seq = [TOK_OBS, s0, s1, TOK_CO, h_partner, TOK_ACT, a0, a1, mod2, TOK_ENT, h_primary]
    arr = np.full((MAX_LEN_RECON,), PAD, dtype=np.int64)
    arr[: len(seq)] = np.asarray(seq, dtype=np.int64)
    return arr


def _step_recon_transition(
    state: int,
    action: int,
    z_core: tuple[int, int, int, int],
    delta_ctx: int,
) -> int:
    """Pure compositional physics transition for Protocol B."""
    a = int(action)
    d0 = (int(delta_ctx) >> 1) & 1
    d1 = int(delta_ctx) & 1
    if 0 <= a <= 3:
        i, j = ACTION_PAIRS[a]
        code = 2 * int(z_core[i]) + int(z_core[j])
        delta = ACTION_OFFSETS[a][code]
    elif a == 4:
        delta = 1 + 4 * d0
    elif a == 5:
        delta = 2 + 4 * d1
    elif a == 6:
        delta = 1 + 4 * int(z_core[0]) + 2 * d0
    elif a == 7:
        delta = 2 + 4 * int(z_core[0]) + 1 * d1
    else:
        raise ValueError(f"Unknown action {a}")
    return int((int(state) + delta) % N_STATES)


@dataclass
class ReconSplit:
    name: str
    stream_tokens: np.ndarray  # [N, 24, 16]
    reset_mask: np.ndarray     # [N, 24] bool
    targets: np.ndarray        # [N, 24]
    states: np.ndarray         # [N, 24]
    actions: np.ndarray        # [N, 24]
    z_a: np.ndarray            # [N, 4]
    delta_x: np.ndarray        # [N]
    z_b: np.ndarray            # [N, 4]
    delta_y: np.ndarray        # [N]


@dataclass
class ReconBundle:
    seed: int
    vocab_size: int
    handle_start: int
    n_handles: int
    train: ReconSplit
    val: ReconSplit
    test: ReconSplit


def _generate_recon_split(
    name: str,
    assignments: list[tuple[tuple[int, int, int, int], int]],
    streams_per_assignment: int,
    templates: tuple[int, ...],
    rng: np.random.Generator,
) -> ReconSplit:
    n = len(assignments) * int(streams_per_assignment)
    stream_tokens = np.zeros((n, K_RECON, MAX_LEN_RECON), dtype=np.int64)
    reset_mask = np.zeros((n, K_RECON), dtype=bool)
    targets = np.zeros((n, K_RECON), dtype=np.int64)
    states = np.zeros((n, K_RECON), dtype=np.int64)
    actions = np.zeros((n, K_RECON), dtype=np.int64)
    z_a_arr = np.zeros((n, N_TRAITS), dtype=np.int64)
    delta_x_arr = np.zeros((n,), dtype=np.int64)
    z_b_arr = np.zeros((n, N_TRAITS), dtype=np.int64)
    delta_y_arr = np.zeros((n,), dtype=np.int64)

    all_z = list(itertools.product((0, 1), repeat=N_TRAITS))
    idx = 0
    for z_a, delta_x in assignments:
        for _ in range(int(streams_per_assignment)):
            # Pick distractor B and Y != X
            z_b = all_z[int(rng.integers(0, len(all_z)))]
            delta_y_choices = [d for d in range(N_DELTAS) if d != delta_x]
            delta_y = int(delta_y_choices[int(rng.integers(0, len(delta_y_choices)))])

            # Freshly permute anonymous handles per episode-triple
            h_perm = rng.permutation(HANDLE_IDS)
            h_a, h_x, h_b, h_y = int(h_perm[0]), int(h_perm[1]), int(h_perm[2]), int(h_perm[3])

            # Reset boundaries: start of (A+X), (B+Y), (X), (Y), (A Ep3)
            rm = np.zeros((K_RECON,), dtype=bool)
            rm[[0, 4, 8, 12, 16]] = True
            reset_mask[idx] = rm

            # Action schedules:
            # Ep1 A+X (0..3): perm(0,1,2) + [3] -> 3 transitions identify all 4 z_A bits
            ep1_a_acts = list(rng.permutation([0, 1, 2])) + [3]
            ep1_b_acts = list(rng.permutation([0, 1, 2])) + [3]
            # Ep2 X (8..11): perm(4,5) + perm(4,5) -> identifies d0, d1
            ep2_x_acts = list(rng.permutation([4, 5])) + list(rng.permutation([4, 5]))
            ep2_y_acts = list(rng.permutation([4, 5])) + list(rng.permutation([4, 5]))
            # Ep3 A core (16..19): perm(0,1,2,3); A ctx (20..23): perm(6,7) + perm(6,7)
            ep3_core_acts = list(rng.permutation([0, 1, 2, 3]))
            ep3_ctx_acts = list(rng.permutation([6, 7])) + list(rng.permutation([6, 7]))

            segments = [
                (0, 4, h_a, h_x, z_a, delta_x, ep1_a_acts),
                (4, 8, h_b, h_y, z_b, delta_y, ep1_b_acts),
                (8, 12, h_x, None, (0, 0, 0, 0), delta_x, ep2_x_acts),
                (12, 16, h_y, None, (0, 0, 0, 0), delta_y, ep2_y_acts),
                (16, 20, h_a, None, z_a, delta_x, ep3_core_acts),
                (20, 24, h_a, None, z_a, delta_x, ep3_ctx_acts),
            ]
            s = int(rng.integers(0, N_STATES))
            for t0, t1, hp, hco, z_cur, d_cur, act_list in segments:
                if rm[t0]:
                    s = int(rng.integers(0, N_STATES))
                for k_off, a in enumerate(act_list):
                    t = t0 + k_off
                    tpl = int(templates[int(rng.integers(0, len(templates)))])
                    m1 = int(MOD_IDS[int(rng.integers(0, N_MODS))])
                    m2 = int(MOD_IDS[int(rng.integers(0, N_MODS))])
                    states[idx, t] = s
                    actions[idx, t] = int(a)
                    stream_tokens[idx, t] = _render_recon_clause(hp, hco, s, int(a), tpl, m1, m2)
                    s_next = _step_recon_transition(s, int(a), z_cur, d_cur)
                    targets[idx, t] = s_next
                    s = s_next

            z_a_arr[idx] = np.asarray(z_a, dtype=np.int64)
            delta_x_arr[idx] = int(delta_x)
            z_b_arr[idx] = np.asarray(z_b, dtype=np.int64)
            delta_y_arr[idx] = int(delta_y)
            idx += 1

    return ReconSplit(
        name=name,
        stream_tokens=stream_tokens,
        reset_mask=reset_mask,
        targets=targets,
        states=states,
        actions=actions,
        z_a=z_a_arr,
        delta_x=delta_x_arr,
        z_b=z_b_arr,
        delta_y=delta_y_arr,
    )


def build_recon_dataset(stream_seed: int) -> ReconBundle:
    """Build deterministic Protocol B dataset with seed = 2026 + stream_seed."""
    rng = np.random.default_rng(2026 + int(stream_seed) * 1000003 + 7919)
    train = _generate_recon_split(
        name="train",
        assignments=ASSIGNMENT_SPLITS["train"],
        streams_per_assignment=50,  # 40 * 50 = 2000 streams
        templates=TRAIN_TEMPLATES,
        rng=rng,
    )
    val = _generate_recon_split(
        name="val",
        assignments=ASSIGNMENT_SPLITS["val"],
        streams_per_assignment=16,  # 12 * 16 = 192 streams
        templates=HELD_TEMPLATES,
        rng=rng,
    )
    test = _generate_recon_split(
        name="test",
        assignments=ASSIGNMENT_SPLITS["test"],
        streams_per_assignment=24,  # 12 * 24 = 288 streams
        templates=HELD_TEMPLATES,
        rng=rng,
    )
    return ReconBundle(
        seed=2026 + int(stream_seed),
        vocab_size=VOCAB_SIZE_RECON,
        handle_start=TOK_HANDLE_START,
        n_handles=N_HANDLES,
        train=train,
        val=val,
        test=test,
    )
