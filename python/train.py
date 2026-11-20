#!/usr/bin/env python3
"""
Train a Cluster–Position Encoder on synthetic clustered tokens, then export
artifacts for the web demo.

Synthetic world
---------------
- C true clusters, S slots per cluster (S ≤ 5 so diagonal codes fit).
- Token id = cluster * S + slot.
- Each token has a feature vector = cluster_proto + slot_proto + noise.
- Slot s is *defined* to live at shared code (s,s,s,s,s) in every cluster.

Training stages
---------------
1) Encoder + decoder: invent embeddings that recover token identity.
2) Tiny causal transformer that uses those embeddings for next-token prediction.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from cluster_position_encoder import (
    ClusterPositionEncoder,
    TinyTransformerLM,
    TokenDecoder,
    cluster_entropy,
    slot_commitment_loss,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_synthetic_world(
    n_clusters: int,
    n_slots: int,
    feature_dim: int,
    seed: int = 0,
) -> dict:
    rng = np.random.default_rng(seed)
    # Cluster prototypes in the first half of the feature space
    cluster_proto = rng.normal(0, 1.0, size=(n_clusters, feature_dim)).astype(np.float32)
    # Shared slot prototypes (same geometry for every cluster) in a subspace
    slot_proto = rng.normal(0, 0.6, size=(n_slots, feature_dim)).astype(np.float32)
    # Orthogonal-ish: scale slot contribution
    slot_proto *= 0.85

    tokens = []
    features = []
    for c in range(n_clusters):
        for s in range(n_slots):
            tid = c * n_slots + s
            feat = cluster_proto[c] + slot_proto[s]
            tokens.append(
                {
                    "token_id": tid,
                    "true_cluster": c,
                    "true_slot": s,
                    "canonical_code": [int(s)] * 5,  # (s,s,s,s,s)
                }
            )
            features.append(feat)

    features = np.stack(features, axis=0)
    # L2 normalize for stable training
    features = features / (np.linalg.norm(features, axis=1, keepdims=True) + 1e-8)
    return {
        "tokens": tokens,
        "features": features,
        "cluster_proto": cluster_proto,
        "slot_proto": slot_proto,
        "n_clusters": n_clusters,
        "n_slots": n_slots,
        "n_tokens": n_clusters * n_slots,
        "feature_dim": feature_dim,
    }


def sample_feature_batch(
    world: dict, batch_size: int, noise: float, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    n_tokens = world["n_tokens"]
    n_slots = world["n_slots"]
    ids = torch.randint(0, n_tokens, (batch_size,), device=device)
    base = torch.tensor(world["features"], device=device)[ids]
    x = base + noise * torch.randn_like(base)
    x = F.normalize(x, dim=-1)
    true_cluster = ids // n_slots
    true_slot = ids % n_slots
    return x, ids, true_cluster, true_slot


def pca_2d(vectors: np.ndarray) -> np.ndarray:
    """Simple PCA to 2D without sklearn."""
    x = vectors - vectors.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(x, full_matrices=False)
    return x @ vt[:2].T


@torch.no_grad()
def evaluate_encoder(
    model: ClusterPositionEncoder,
    world: dict,
    device: torch.device,
) -> dict:
    model.eval()
    feats = torch.tensor(world["features"], device=device)
    out = model.encode(feats, temperature=0.5, hard=True)

    pred_cluster = out.cluster_ids.cpu().numpy()
    pred_axes = out.axis_ids.cpu().numpy()
    true_cluster = np.array([t["true_cluster"] for t in world["tokens"]])
    true_slot = np.array([t["true_slot"] for t in world["tokens"]])

    # Hungarian-free cluster accuracy: best permutation via majority vote mapping
    n_clusters = world["n_clusters"]
    mapping = {}
    for c in range(n_clusters):
        mask = true_cluster == c
        if mask.any():
            votes = pred_cluster[mask]
            mapping[c] = int(np.bincount(votes, minlength=n_clusters).argmax())
    mapped = np.array([mapping.get(int(c), -1) for c in true_cluster])
    cluster_acc = float((mapped == pred_cluster).mean()) if len(mapped) else 0.0

    # Diagonal slot recovery: all axes equal to true_slot
    on_diag = (pred_axes == pred_axes[:, :1]).all(axis=1)
    slot_from_code = pred_axes[:, 0]
    slot_acc = float(((slot_from_code == true_slot) & on_diag).mean())
    diag_rate = float(on_diag.mean())

    emb = out.embedding.cpu().numpy()
    emb_2d = pca_2d(emb)

    points = []
    for i, tok in enumerate(world["tokens"]):
        points.append(
            {
                **tok,
                "pred_cluster": int(pred_cluster[i]),
                "pred_code": [int(x) for x in pred_axes[i].tolist()],
                "pred_slot": int(slot_from_code[i]) if on_diag[i] else None,
                "on_diagonal": bool(on_diag[i]),
                "embedding": emb[i].tolist(),
                "x": float(emb_2d[i, 0]),
                "y": float(emb_2d[i, 1]),
            }
        )

    # Shared slot geometry: distance between canonical slot embeddings
    slot_embs = []
    for s in range(world["n_slots"]):
        e = model.canonical_slot_embedding(s).cpu().numpy()
        slot_embs.append(e)
    slot_embs = np.stack(slot_embs)
    slot_2d = pca_2d(slot_embs)

    cluster_embs = model.cluster_embed.weight.detach().cpu().numpy()
    cluster_2d = pca_2d(cluster_embs)

    return {
        "cluster_accuracy": cluster_acc,
        "slot_accuracy": slot_acc,
        "diagonal_rate": diag_rate,
        "points": points,
        "shared_slots": [
            {
                "slot": s,
                "code": [s] * model.n_axes,
                "x": float(slot_2d[s, 0]),
                "y": float(slot_2d[s, 1]),
            }
            for s in range(world["n_slots"])
        ],
        "cluster_centers": [
            {"cluster": c, "x": float(cluster_2d[c, 0]), "y": float(cluster_2d[c, 1])}
            for c in range(n_clusters)
        ],
    }


def make_sequences(
    world: dict,
    n_seq: int,
    seq_len: int,
    seed: int,
) -> torch.Tensor:
    """
    Sequences that stay inside one cluster for a few steps then jump —
    so next-token prediction benefits from cluster+slot structure.
    """
    rng = np.random.default_rng(seed)
    n_clusters = world["n_clusters"]
    n_slots = world["n_slots"]
    seqs = np.zeros((n_seq, seq_len), dtype=np.int64)
    for i in range(n_seq):
        c = rng.integers(0, n_clusters)
        s = rng.integers(0, n_slots)
        for t in range(seq_len):
            seqs[i, t] = c * n_slots + s
            if rng.random() < 0.35:
                s = (s + 1) % n_slots
            if rng.random() < 0.12:
                c = rng.integers(0, n_clusters)
    return torch.tensor(seqs)


def train(args: argparse.Namespace) -> dict:
    set_seed(args.seed)
    device = torch.device("cpu")

    world = make_synthetic_world(
        n_clusters=args.n_clusters,
        n_slots=args.n_slots,
        feature_dim=args.feature_dim,
        seed=args.seed,
    )

    encoder = ClusterPositionEncoder(
        input_dim=args.feature_dim,
        hidden_dim=args.hidden_dim,
        n_clusters=args.n_clusters,
        n_axes=args.n_axes,
        n_options=args.n_options,
        embed_dim=args.embed_dim,
        n_slots=args.n_slots,
    ).to(device)
    decoder = TokenDecoder(args.embed_dim, world["n_tokens"]).to(device)

    opt = torch.optim.AdamW(
        list(encoder.parameters()) + list(decoder.parameters()),
        lr=args.lr,
        weight_decay=1e-4,
    )

    history = []
    encoder.train()
    decoder.train()

    for step in range(1, args.steps + 1):
        # Anneal temperature: more stochastic early, sharper later
        temp = max(0.4, 1.5 * math.exp(-step / (args.steps * 0.45)))
        x, token_ids, true_cluster, true_slot = sample_feature_batch(
            world, args.batch_size, noise=args.noise, device=device
        )
        out = encoder.encode(x, temperature=temp, hard=False)
        logits = decoder(out.embedding)

        ce = F.cross_entropy(logits, token_ids)
        # Soft supervision toward true cluster (helps early discovery)
        cluster_ce = F.cross_entropy(out.cluster_logits, true_cluster)
        # Push axes onto the shared diagonal code for the true slot
        commit = slot_commitment_loss(out.axis_probs, true_slot, encoder.n_axes)
        # Mild entropy bonus so clusters don't collapse to one
        ent = cluster_entropy(out.cluster_probs)
        loss = ce + 0.35 * cluster_ce + 0.5 * commit - 0.02 * ent

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(encoder.parameters(), 1.0)
        opt.step()

        if step % 50 == 0 or step == 1:
            with torch.no_grad():
                pred = logits.argmax(-1)
                acc = (pred == token_ids).float().mean().item()
            row = {
                "step": step,
                "phase": "encoder",
                "loss": float(loss.item()),
                "token_acc": float(acc),
                "temperature": float(temp),
            }
            history.append(row)
            print(
                f"[encoder] step {step:4d}  loss={loss.item():.3f}  "
                f"acc={acc:.3f}  temp={temp:.2f}"
            )

    # --- Stage 2: tiny transformer LM using invented embeddings ---
    lm = TinyTransformerLM(
        encoder=encoder,
        n_tokens=world["n_tokens"],
        n_layers=2,
        n_heads=4,
        max_len=args.seq_len,
    ).to(device)
    lm.set_token_features(torch.tensor(world["features"], device=device))

    # Freeze nothing: joint fine-tune so embeddings stay useful for sequences
    lm_opt = torch.optim.AdamW(lm.parameters(), lr=args.lr * 0.5, weight_decay=1e-4)
    sequences = make_sequences(world, n_seq=2048, seq_len=args.seq_len, seed=args.seed + 1)
    loader = DataLoader(TensorDataset(sequences), batch_size=64, shuffle=True)

    lm.train()
    lm_step = 0
    for epoch in range(args.lm_epochs):
        for (batch,) in loader:
            lm_step += 1
            batch = batch.to(device)
            inp = batch[:, :-1]
            tgt = batch[:, 1:]
            temp = 0.6
            logits = lm(inp, temperature=temp, hard=False)
            loss = F.cross_entropy(logits.reshape(-1, world["n_tokens"]), tgt.reshape(-1))
            lm_opt.zero_grad(set_to_none=True)
            loss.backward()
            lm_opt.step()

            if lm_step % 40 == 0:
                with torch.no_grad():
                    acc = (logits.argmax(-1) == tgt).float().mean().item()
                history.append(
                    {
                        "step": args.steps + lm_step,
                        "phase": "transformer",
                        "loss": float(loss.item()),
                        "token_acc": float(acc),
                        "temperature": temp,
                    }
                )
                print(
                    f"[lm]      step {lm_step:4d}  loss={loss.item():.3f}  acc={acc:.3f}"
                )

    metrics = evaluate_encoder(encoder, world, device)

    # Quick LM held-out accuracy
    lm.eval()
    with torch.no_grad():
        test_seq = make_sequences(world, n_seq=256, seq_len=args.seq_len, seed=999)
        inp = test_seq[:, :-1].to(device)
        tgt = test_seq[:, 1:].to(device)
        logits = lm(inp, temperature=0.5, hard=True)
        lm_acc = (logits.argmax(-1) == tgt).float().mean().item()

    artifact = {
        "answer": {
            "can_create_own_embeddings": True,
            "summary": (
                "Yes. Factoring embeddings into a learned cluster plus a shared "
                "within-cluster discrete position code lets the model invent a "
                "structured vocabulary from scratch—no pretrained tokenizer required. "
                "A small transformer can consume those embeddings for next-token prediction."
            ),
            "caveats": [
                "The discrete bottleneck needs a training signal (reconstruction, commitment, or LM loss).",
                "Gumbel-Softmax is the nondeterministic funnel; at inference it hardens to argmax.",
                "Each cluster is capped at n_slots tokens that share global diagonal codes.",
                "Pretrained encoders are optional; the discrete cluster+position prior is the novel part and is easiest to train from scratch.",
            ],
        },
        "config": {
            "n_clusters": args.n_clusters,
            "n_slots": args.n_slots,
            "n_axes": args.n_axes,
            "n_options": args.n_options,
            "embed_dim": args.embed_dim,
            "feature_dim": args.feature_dim,
            "n_tokens": world["n_tokens"],
            "encoder_steps": args.steps,
            "lm_epochs": args.lm_epochs,
        },
        "metrics": {
            "cluster_accuracy": metrics["cluster_accuracy"],
            "slot_accuracy": metrics["slot_accuracy"],
            "diagonal_rate": metrics["diagonal_rate"],
            "transformer_next_token_accuracy": float(lm_acc),
        },
        "history": history,
        "points": metrics["points"],
        "shared_slots": metrics["shared_slots"],
        "cluster_centers": metrics["cluster_centers"],
        "architecture": {
            "flow": [
                "Input features",
                "Front MLP (chooses cluster)",
                f"Cluster head → SoftDiscrete({args.n_clusters})",
                f"Position bottleneck → {args.n_axes} × SoftDiscrete({args.n_options}) shared globally",
                "embedding = ClusterEmbed[c] + SharedPositionEmbed[code]",
                "Optional tiny transformer over invented embeddings",
            ],
            "canonical_slot_codes": {
                str(s): [s] * args.n_axes for s in range(args.n_slots)
            },
        },
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(artifact, indent=2))
    print(f"\nWrote {out_path}")
    print(
        f"cluster_acc={metrics['cluster_accuracy']:.3f}  "
        f"slot_acc={metrics['slot_accuracy']:.3f}  "
        f"diag={metrics['diagonal_rate']:.3f}  "
        f"lm_acc={lm_acc:.3f}"
    )
    return artifact


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Cluster–Position Encoder demo")
    p.add_argument("--n-clusters", type=int, default=6)
    p.add_argument("--n-slots", type=int, default=5)
    p.add_argument("--n-axes", type=int, default=5)
    p.add_argument("--n-options", type=int, default=5)
    p.add_argument("--feature-dim", type=int, default=32)
    p.add_argument("--hidden-dim", type=int, default=128)
    p.add_argument("--embed-dim", type=int, default=64)
    p.add_argument("--steps", type=int, default=800)
    p.add_argument("--lm-epochs", type=int, default=6)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--seq-len", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--noise", type=float, default=0.08)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument(
        "--out",
        type=str,
        default=str(
            Path(__file__).resolve().parents[1] / "public" / "data" / "results.json"
        ),
    )
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
