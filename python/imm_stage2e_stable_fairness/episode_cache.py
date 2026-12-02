"""Pre-generate PR #74 random_distractor train episodes once per seed.

Fast-path for Stage 2c knockouts: materialize all 48 epochs of `train_epoch`
tensors on GPU once, then train without re-drawing the world stream. Seed 209
plumbing hard-fails unless the pre-cache matches the streaming draw bit-for-bit.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from imm_nonmultiset_world.world import MAX_LEN, N_CLAUSES, pad_batch, train_epoch
from imm_stage2e_stable_fairness.model import get_device


@dataclass
class EpochBatch:
    """One epoch of padded clause tokens + role/noun labels on device."""

    tokens: torch.Tensor  # (E, S, L)
    roles: torch.Tensor  # (E, S+1)
    nouns: torch.Tensor  # (E,)
    subject_indices: torch.Tensor  # (E, S)
    lengths: torch.Tensor  # (E, S)


def _episodes_to_batch(episodes: list[dict], device: torch.device) -> EpochBatch:
    n = len(episodes)
    roles = np.stack([ep["roles"] for ep in episodes]).astype(np.int64)
    nouns = np.asarray([ep["noun"] for ep in episodes], dtype=np.int64)
    subject = np.stack([ep["subject_indices"] for ep in episodes]).astype(np.int64)
    lengths = np.stack([ep["lengths"] for ep in episodes]).astype(np.int64)
    # Pad each clause independently then stack to (E, S, L).
    flat_clauses: list[np.ndarray] = []
    for ep in episodes:
        for step in range(N_CLAUSES):
            flat_clauses.append(np.asarray(ep["tokens"][step], dtype=np.int64))
    padded = pad_batch(flat_clauses)  # (E*S, L)
    tokens = padded.reshape(n, N_CLAUSES, -1)
    return EpochBatch(
        tokens=torch.tensor(tokens, dtype=torch.long, device=device),
        roles=torch.tensor(roles, dtype=torch.long, device=device),
        nouns=torch.tensor(nouns, dtype=torch.long, device=device),
        subject_indices=torch.tensor(subject, dtype=torch.long, device=device),
        lengths=torch.tensor(lengths, dtype=torch.long, device=device),
    )


def stream_epoch(seed: int, epoch: int, regime: str = "random_distractor") -> list[dict]:
    return train_epoch(int(seed), int(epoch), regime=str(regime))


def pregenerate_seed_epochs(
    seed: int,
    n_epochs: int = 48,
    regime: str = "random_distractor",
    device: torch.device | None = None,
) -> list[EpochBatch]:
    """Materialize all epochs once on `device` (default cuda:0 under the pin)."""
    device = device or get_device()
    out: list[EpochBatch] = []
    for epoch in range(int(n_epochs)):
        episodes = stream_epoch(seed, epoch, regime=regime)
        out.append(_episodes_to_batch(episodes, device))
    return out


def batch_to_cpu_numpy(batch: EpochBatch) -> dict[str, np.ndarray]:
    return {
        "tokens": batch.tokens.detach().cpu().numpy(),
        "roles": batch.roles.detach().cpu().numpy(),
        "nouns": batch.nouns.detach().cpu().numpy(),
        "subject_indices": batch.subject_indices.detach().cpu().numpy(),
        "lengths": batch.lengths.detach().cpu().numpy(),
    }


def verify_precache_equals_streaming(
    seed: int = 209,
    n_epochs: int = 48,
    regime: str = "random_distractor",
    device: torch.device | None = None,
) -> dict:
    """Hard-fail plumbing helper: pre-cache == streaming bit-for-bit on every field."""
    device = device or get_device()
    cached = pregenerate_seed_epochs(seed, n_epochs=n_epochs, regime=regime, device=device)
    mismatches: list[str] = []
    for epoch in range(int(n_epochs)):
        streamed = _episodes_to_batch(stream_epoch(seed, epoch, regime=regime), device)
        left = batch_to_cpu_numpy(cached[epoch])
        right = batch_to_cpu_numpy(streamed)
        for key in left:
            if not np.array_equal(left[key], right[key]):
                mismatches.append(f"epoch={epoch}:{key}")
    return {
        "seed": int(seed),
        "n_epochs": int(n_epochs),
        "regime": str(regime),
        "device": str(device),
        "max_len": int(MAX_LEN),
        "n_clauses": int(N_CLAUSES),
        "n_episodes_epoch0": int(cached[0].tokens.shape[0]),
        "pass": len(mismatches) == 0,
        "mismatches": mismatches[:32],
        "n_mismatches": len(mismatches),
    }


def slice_batch(batch: EpochBatch, start: int, end: int) -> EpochBatch:
    return EpochBatch(
        tokens=batch.tokens[start:end],
        roles=batch.roles[start:end],
        nouns=batch.nouns[start:end],
        subject_indices=batch.subject_indices[start:end],
        lengths=batch.lengths[start:end],
    )
