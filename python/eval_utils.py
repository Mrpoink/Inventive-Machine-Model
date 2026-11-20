"""Stricter evaluation helpers for Slotform experiments."""

from __future__ import annotations

from collections import Counter

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment


def hungarian_cluster_accuracy(
    true_cluster: np.ndarray, pred_cluster: np.ndarray, n_clusters: int
) -> float:
    """One-to-one cluster matching. Collapsed predictors cannot score ~100%."""
    cont = np.zeros((n_clusters, n_clusters), dtype=np.int64)
    for t, p in zip(true_cluster, pred_cluster):
        if 0 <= int(t) < n_clusters and 0 <= int(p) < n_clusters:
            cont[int(t), int(p)] += 1
    # Maximize matched count
    row_ind, col_ind = linear_sum_assignment(cont.max() - cont)
    correct = int(cont[row_ind, col_ind].sum())
    return float(correct / max(len(true_cluster), 1))


@torch.no_grad()
def encode_hard(encoder, x: torch.Tensor) -> dict:
    """Deterministic encode via argmax (no Gumbel noise at eval)."""
    if hasattr(encoder, "axis_heads") and hasattr(encoder, "cluster_head"):
        h = encoder.encoder(x)
        cluster_logits = encoder.cluster_head.proj(h)
        cluster_ids = cluster_logits.argmax(-1)
        cluster_probs = F.one_hot(cluster_ids, encoder.n_clusters).float()
        cluster_embedding = cluster_probs @ encoder.cluster_embed.weight
        axis_ids = []
        axis_probs = []
        for head in encoder.axis_heads:
            logits = head.proj(h)
            ids = logits.argmax(-1)
            axis_ids.append(ids)
            axis_probs.append(F.one_hot(ids, encoder.n_options).float())
        axis_ids_t = torch.stack(axis_ids, dim=1)
        axis_probs_t = torch.stack(axis_probs, dim=1)
        pos = encoder.position_embedding_from_probs(axis_probs_t)
        return {
            "embedding": cluster_embedding + pos,
            "cluster_ids": cluster_ids,
            "axis_ids": axis_ids_t,
        }
    if hasattr(encoder, "code_head"):
        h = encoder.encoder(x)
        logits = encoder.code_head.proj(h)
        ids = logits.argmax(-1)
        probs = F.one_hot(ids, encoder.n_codes).float()
        return {"embedding": probs @ encoder.code_embed.weight, "code_ids": ids}
    out = encoder.encode(x, temperature=0.5, hard=True)
    return {"embedding": out.embedding}


def evaluate_slotform_structure(encoder, world: dict, device: torch.device) -> dict:
    feats = torch.tensor(world["features"], device=device)
    out = encode_hard(encoder, feats)
    pred_cluster = out["cluster_ids"].cpu().numpy()
    pred_axes = out["axis_ids"].cpu().numpy()
    true_cluster = np.array([t["true_cluster"] for t in world["tokens"]])
    true_slot = np.array([t["true_slot"] for t in world["tokens"]])
    n_clusters = world["n_clusters"]

    cluster_acc = hungarian_cluster_accuracy(true_cluster, pred_cluster, n_clusters)
    on_diag = (pred_axes == pred_axes[:, :1]).all(axis=1)
    slot_from_code = pred_axes[:, 0]
    slot_acc = float(((slot_from_code == true_slot) & on_diag).mean())

    # Unsupervised models may permute which diagonal id means which true slot
    mapping: dict[int, int] = {}
    for s in range(world["n_slots"]):
        mask = (true_slot == s) & on_diag
        if mask.any():
            votes = slot_from_code[mask]
            mapping[s] = int(Counter(votes.tolist()).most_common(1)[0][0])
    mapped_ok = sum(
        1
        for i, s in enumerate(true_slot)
        if on_diag[i] and mapping.get(int(s), -999) == int(slot_from_code[i])
    )
    slot_acc_perm = float(mapped_ok / len(true_slot))

    return {
        "cluster_accuracy_hungarian": cluster_acc,
        "slot_accuracy": slot_acc,
        "slot_accuracy_perm": slot_acc_perm,
        "diagonal_rate": float(on_diag.mean()),
        "n_clusters_used": int(len(set(pred_cluster.tolist()))),
    }


def make_hard_sequences(
    world: dict,
    n_seq: int,
    seq_len: int,
    seed: int,
) -> torch.Tensor:
    """
    Hard LM data where repeat-token fails:
    dominant rule is (c,s) -> (c, (s+1)%S).
    """
    rng = np.random.default_rng(seed)
    n_clusters = world["n_clusters"]
    n_slots = world["n_slots"]
    seqs = np.zeros((n_seq, seq_len), dtype=np.int64)
    for i in range(n_seq):
        c = int(rng.integers(0, n_clusters))
        s = int(rng.integers(0, n_slots))
        for t in range(seq_len):
            seqs[i, t] = c * n_slots + s
            r = rng.random()
            if r < 0.80:
                s = (s + 1) % n_slots
            elif r < 0.92:
                c = int(rng.integers(0, n_clusters))
                s = (s + 1) % n_slots
            else:
                c = int(rng.integers(0, n_clusters))
                s = int(rng.integers(0, n_slots))
    return torch.tensor(seqs)


def repeat_token_accuracy(sequences: torch.Tensor) -> float:
    inp = sequences[:, :-1]
    tgt = sequences[:, 1:]
    return float((inp == tgt).float().mean().item())


def rotate_slot_accuracy(sequences: torch.Tensor, n_slots: int) -> float:
    inp = sequences[:, :-1]
    tgt = sequences[:, 1:]
    c = inp // n_slots
    s = inp % n_slots
    pred = c * n_slots + ((s + 1) % n_slots)
    return float((pred == tgt).float().mean().item())


def diagonal_agreement_loss(axis_probs: torch.Tensor) -> torch.Tensor:
    """
    Unsupervised prior: push all axes toward the same categorical distribution
    (soft diagonal), without knowing which slot id is correct.
    """
    # axis_probs: (B, A, V)
    target = axis_probs.mean(dim=1, keepdim=True).detach()  # (B,1,V)
    target = target.clamp_min(1e-8)
    p = axis_probs.clamp_min(1e-8)
    # mean KL(axis || mean)
    kl = (p * (p.log() - target.log())).sum(dim=-1).mean()
    return kl


def slot_usage_entropy(axis_probs: torch.Tensor) -> torch.Tensor:
    """Encourage using multiple diagonal slots (via mean axis distribution)."""
    # Approximate diagonal slot distribution by mean over axes then batch
    slot_p = axis_probs.mean(dim=1).mean(dim=0)  # (V,)
    slot_p = slot_p.clamp_min(1e-8)
    return -(slot_p * slot_p.log()).sum()
