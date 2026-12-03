"""Deterministic imm_mq_niah_world (seed=2026) for Stage 8a Verbatim MQ-NIAH (L=64..512)."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

WORLD_SEED = 2026

PAD = 0
BOS = 1
QUERY = 2

N_KEYS = 32
N_VALS = 32
N_FILLERS = 32

KEY_START = 3
VAL_START = KEY_START + N_KEYS       # 35..66
FILL_START = VAL_START + N_VALS      # 67..98
VOCAB_SIZE = FILL_START + N_FILLERS  # 99

K_Q = 4
K_DECOY = 4
LENGTHS: tuple[int, ...] = (64, 128, 256, 512)
TRAIN_LEN = 64

DEFAULT_SPLIT_COUNTS: dict[str, int] = {
    "train": 20000,
    "val": 400,
    "test_L64": 500,
    "test_L128": 500,
    "test_L256": 500,
    "test_L512": 500,
}

WORLD_FILE = Path(__file__).resolve()


def world_py_sha256() -> str:
    """Return exact SHA-256 hex digest of world.py."""
    return hashlib.sha256(WORLD_FILE.read_bytes()).hexdigest()


def assert_world_sha(expected_sha: str | None = None) -> str:
    """Verify world.py SHA-256 matches expected_sha (when provided) and return it."""
    actual = world_py_sha256()
    if expected_sha and actual != expected_sha:
        raise RuntimeError(f"world.py SHA-256 mismatch: expected {expected_sha}, got {actual}")
    return actual


@dataclass(frozen=True)
class MQNIAHSplit:
    name: str
    seq_len: int
    tokens: torch.Tensor      # [N, L] int64
    query_pos: torch.Tensor   # [N, K_Q] int64 positions of key_pi in query tail
    targets: torch.Tensor     # [N, K_Q] int64 target value indices in 0..N_VALS-1
    needle_pos: torch.Tensor  # [N, K_Q] int64 positions of val_i in prefix (for diagnostics)


@dataclass(frozen=True)
class MQNIAHBundle:
    world_seed: int
    world_sha: str
    data_sha: str
    splits: dict[str, MQNIAHSplit]


def _generate_split(
    name: str,
    seq_len: int,
    n_seqs: int,
    rng: np.random.Generator,
) -> MQNIAHSplit:
    total_pairs = K_Q + K_DECOY
    tail_len = 2 * K_Q
    prefix_len = seq_len - 1 - tail_len  # excl BOS at 0 and query tail at end
    if prefix_len < 2 * total_pairs:
        raise ValueError(f"seq_len={seq_len} too small for {total_pairs} pairs")

    # Stars-and-bars uniform non-overlapping 2-token pair starts inside [1 .. seq_len - 1 - tail_len]
    n_slots = prefix_len - total_pairs  # choose total_pairs slots from n_slots, then shift by +j
    tokens = np.empty((n_seqs, seq_len), dtype=np.int64)
    query_pos = np.empty((n_seqs, K_Q), dtype=np.int64)
    targets = np.empty((n_seqs, K_Q), dtype=np.int64)
    needle_pos = np.empty((n_seqs, K_Q), dtype=np.int64)

    base_q_pos = np.array([seq_len - tail_len + 2 * r + 1 for r in range(K_Q)], dtype=np.int64)

    for i in range(n_seqs):
        row = np.empty(seq_len, dtype=np.int64)
        row[0] = BOS
        row[1 : 1 + prefix_len] = FILL_START + rng.integers(0, N_FILLERS, size=prefix_len, dtype=np.int64)

        chosen = np.sort(rng.choice(n_slots, size=total_pairs, replace=False))
        starts = 1 + chosen + np.arange(total_pairs, dtype=np.int64)

        # Disjoint keys for target vs decoy pairs; i.i.d. uniform values for full 1/32 floor
        keys = rng.choice(N_KEYS, size=total_pairs, replace=False)
        vals = rng.integers(0, N_VALS, size=total_pairs, dtype=np.int64)
        role_perm = rng.permutation(total_pairs)
        target_slot_idx = role_perm[:K_Q]
        decoy_slot_idx = role_perm[K_Q:]

        t_keys = keys[:K_Q]
        t_vals = vals[:K_Q]
        d_keys = keys[K_Q:]
        d_vals = vals[K_Q:]

        for j, s_idx in enumerate(target_slot_idx):
            p = int(starts[s_idx])
            row[p] = KEY_START + int(t_keys[j])
            row[p + 1] = VAL_START + int(t_vals[j])
            needle_pos[i, j] = p + 1

        for j, s_idx in enumerate(decoy_slot_idx):
            p = int(starts[s_idx])
            row[p] = KEY_START + int(d_keys[j])
            row[p + 1] = VAL_START + int(d_vals[j])

        # Randomized query order at end: [QUERY, key_pi] -> predict val_pi
        q_order = rng.permutation(K_Q)
        for r, qi in enumerate(q_order):
            q_marker_pos = seq_len - tail_len + 2 * r
            row[q_marker_pos] = QUERY
            row[q_marker_pos + 1] = KEY_START + int(t_keys[qi])
            targets[i, r] = int(t_vals[qi])

        tokens[i] = row
        query_pos[i] = base_q_pos

    return MQNIAHSplit(
        name=name,
        seq_len=int(seq_len),
        tokens=torch.from_numpy(tokens),
        query_pos=torch.from_numpy(query_pos),
        targets=torch.from_numpy(targets),
        needle_pos=torch.from_numpy(needle_pos),
    )


def build_mq_niah_bundle(
    world_seed: int = WORLD_SEED,
    expected_world_sha: str | None = None,
    split_counts: dict[str, int] | None = None,
) -> MQNIAHBundle:
    """Build deterministic Stage 8a MQ-NIAH splits at L in {64, 128, 256, 512}."""
    w_sha = assert_world_sha(expected_world_sha)
    counts = dict(DEFAULT_SPLIT_COUNTS if split_counts is None else split_counts)

    split_specs = [
        ("train", 64, counts["train"], 101),
        ("val", 64, counts["val"], 202),
        ("test_L64", 64, counts["test_L64"], 303),
        ("test_L128", 128, counts["test_L128"], 404),
        ("test_L256", 256, counts["test_L256"], 505),
        ("test_L512", 512, counts["test_L512"], 606),
    ]

    h = hashlib.sha256()
    h.update(f"seed={int(world_seed)}|world_sha={w_sha}".encode("utf-8"))
    splits: dict[str, MQNIAHSplit] = {}
    for name, seq_len, n_seqs, offset in split_specs:
        rng = np.random.default_rng(int(world_seed) * 1000 + offset)
        sp = _generate_split(name=name, seq_len=seq_len, n_seqs=n_seqs, rng=rng)
        splits[name] = sp
        h.update(name.encode("utf-8"))
        h.update(sp.tokens.numpy().tobytes())
        h.update(sp.query_pos.numpy().tobytes())
        h.update(sp.targets.numpy().tobytes())

    return MQNIAHBundle(
        world_seed=int(world_seed),
        world_sha=w_sha,
        data_sha=h.hexdigest(),
        splits=splits,
    )


def summarize_bundle(bundle: MQNIAHBundle) -> dict[str, Any]:
    return {
        "world_seed": bundle.world_seed,
        "world_sha": bundle.world_sha,
        "data_sha": bundle.data_sha,
        "vocab_size": VOCAB_SIZE,
        "n_keys": N_KEYS,
        "n_vals": N_VALS,
        "n_fillers": N_FILLERS,
        "k_q": K_Q,
        "k_decoy": K_DECOY,
        "random_floor": 1.0 / float(N_VALS),
        "splits": {
            k: {"n": int(sp.tokens.shape[0]), "seq_len": int(sp.seq_len)}
            for k, sp in bundle.splits.items()
        },
    }
