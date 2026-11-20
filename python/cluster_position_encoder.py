"""
Cluster–Position Encoder
========================

A from-scratch encoder that invents its own discrete embeddings by factoring
token identity into two parts that are *shared structure*, not a flat vocab:

1. **Cluster** — early layers soft-select which cluster the input belongs to.
2. **Within-cluster position** — a bottleneck of K categorical axes (default 5),
   each with V options (default 5). The *same* position codebook is used for
   every cluster. Slot s is anchored at the diagonal code (s, s, …, s).

Final embedding:

    e = ClusterEmbed[c] + SharedPositionEmbed[code]

Because position codes are global, the model can grow new clusters later while
reusing the same within-cluster slot geometry.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class EncodeResult:
    embedding: torch.Tensor
    cluster_logits: torch.Tensor
    cluster_probs: torch.Tensor
    cluster_ids: torch.Tensor
    axis_logits: torch.Tensor
    axis_probs: torch.Tensor
    axis_ids: torch.Tensor
    position_ids: torch.Tensor
    position_embedding: torch.Tensor
    cluster_embedding: torch.Tensor


class SoftDiscrete(nn.Module):
    """Linear → V options, sampled with Gumbel-Softmax (nondeterministic match)."""

    def __init__(self, in_dim: int, n_options: int):
        super().__init__()
        self.proj = nn.Linear(in_dim, n_options)
        self.n_options = n_options

    def forward(
        self, h: torch.Tensor, temperature: float = 1.0, hard: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits = self.proj(h)
        # Gumbel-Softmax: stochastic during train, argmax-like when hard=True
        probs = F.gumbel_softmax(logits, tau=temperature, hard=hard, dim=-1)
        ids = probs.argmax(dim=-1)
        return logits, probs, ids


class ClusterPositionEncoder(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        n_clusters: int = 8,
        n_axes: int = 5,
        n_options: int = 5,
        embed_dim: int = 64,
        n_slots: int = 5,
    ):
        super().__init__()
        if n_slots > n_options:
            raise ValueError("n_slots cannot exceed n_options for diagonal codes")

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.n_clusters = n_clusters
        self.n_axes = n_axes
        self.n_options = n_options
        self.embed_dim = embed_dim
        self.n_slots = n_slots

        # Front layers: continuous features → representation that chooses cluster
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )

        # Cluster choice (front of the bottleneck)
        self.cluster_head = SoftDiscrete(hidden_dim, n_clusters)
        self.cluster_embed = nn.Embedding(n_clusters, embed_dim)

        # Shared within-cluster position bottleneck:
        # K independent soft-discrete axes, same option set for ALL clusters.
        self.axis_heads = nn.ModuleList(
            [SoftDiscrete(hidden_dim, n_options) for _ in range(n_axes)]
        )
        # One embedding vector per option on each axis; summed → position emb
        self.axis_option_embed = nn.Parameter(
            torch.randn(n_axes, n_options, embed_dim) * 0.02
        )

        # Canonical diagonal slot codes: slot s ↔ (s,s,…,s) for all clusters
        slot_codes = torch.arange(n_slots).unsqueeze(1).expand(n_slots, n_axes)
        self.register_buffer("slot_codes", slot_codes, persistent=True)

    def position_embedding_from_probs(self, axis_probs: torch.Tensor) -> torch.Tensor:
        """
        axis_probs: (batch, n_axes, n_options)
        Soft (or hard one-hot) mix of the *shared* axis option embeddings.
        """
        # (n_axes, n_options, embed) × (batch, n_axes, n_options) → (batch, n_axes, embed)
        weighted = torch.einsum("aoe,bao->bae", self.axis_option_embed, axis_probs)
        return weighted.sum(dim=1)

    def position_embedding_from_ids(self, axis_ids: torch.Tensor) -> torch.Tensor:
        """axis_ids: (batch, n_axes) integer codes in [0, n_options)."""
        embeds = []
        for a in range(self.n_axes):
            embeds.append(self.axis_option_embed[a][axis_ids[:, a]])
        return torch.stack(embeds, dim=1).sum(dim=1)

    def encode(
        self,
        x: torch.Tensor,
        temperature: float = 1.0,
        hard: bool = False,
    ) -> EncodeResult:
        h = self.encoder(x)

        cluster_logits, cluster_probs, cluster_ids = self.cluster_head(
            h, temperature=temperature, hard=hard
        )
        # Soft cluster embedding (straight-through friendly via Gumbel hard mode)
        cluster_embedding = cluster_probs @ self.cluster_embed.weight

        axis_logits_list = []
        axis_probs_list = []
        axis_ids_list = []
        for head in self.axis_heads:
            logits, probs, ids = head(h, temperature=temperature, hard=hard)
            axis_logits_list.append(logits)
            axis_probs_list.append(probs)
            axis_ids_list.append(ids)

        axis_logits = torch.stack(axis_logits_list, dim=1)  # (B, A, V)
        axis_probs = torch.stack(axis_probs_list, dim=1)
        axis_ids = torch.stack(axis_ids_list, dim=1)  # (B, A)

        position_embedding = self.position_embedding_from_probs(axis_probs)
        # Compact integer id for the full code (base-V)
        powers = self.n_options ** torch.arange(
            self.n_axes - 1, -1, -1, device=x.device
        )
        position_ids = (axis_ids * powers).sum(dim=-1)

        embedding = cluster_embedding + position_embedding
        return EncodeResult(
            embedding=embedding,
            cluster_logits=cluster_logits,
            cluster_probs=cluster_probs,
            cluster_ids=cluster_ids,
            axis_logits=axis_logits,
            axis_probs=axis_probs,
            axis_ids=axis_ids,
            position_ids=position_ids,
            position_embedding=position_embedding,
            cluster_embedding=cluster_embedding,
        )

    def forward(
        self,
        x: torch.Tensor,
        temperature: float = 1.0,
        hard: bool = False,
    ) -> EncodeResult:
        return self.encode(x, temperature=temperature, hard=hard)

    def canonical_slot_embedding(self, slot: int) -> torch.Tensor:
        """Shared position embedding for diagonal code (s,s,…,s)."""
        code = self.slot_codes[slot]  # (n_axes,)
        ids = code.unsqueeze(0)
        return self.position_embedding_from_ids(ids).squeeze(0)

    def token_embedding(self, cluster: int, slot: int) -> torch.Tensor:
        """Embedding for (cluster, within-cluster slot) using shared slot geometry."""
        return self.cluster_embed.weight[cluster] + self.canonical_slot_embedding(slot)


class TokenDecoder(nn.Module):
    """Maps an invented embedding back to a flat token id (for training signal)."""

    def __init__(self, embed_dim: int, n_tokens: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, n_tokens),
        )

    def forward(self, emb: torch.Tensor) -> torch.Tensor:
        return self.net(emb)


class TinyTransformerLM(nn.Module):
    """
    Tiny transformer that *consumes* Cluster–Position embeddings instead of a
    learned nn.Embedding table — proving the invented embeddings are usable.
    """

    def __init__(
        self,
        encoder: ClusterPositionEncoder,
        n_tokens: int,
        n_layers: int = 2,
        n_heads: int = 4,
        max_len: int = 32,
    ):
        super().__init__()
        self.encoder = encoder
        d = encoder.embed_dim
        layer = nn.TransformerEncoderLayer(
            d_model=d,
            nhead=n_heads,
            dim_feedforward=d * 4,
            batch_first=True,
            activation="gelu",
        )
        self.blocks = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.pos = nn.Embedding(max_len, d)
        self.head = nn.Linear(d, n_tokens)
        self.max_len = max_len

        # Fixed token → feature table (the "tokenizer" surface the encoder sees)
        self.register_buffer(
            "token_features", torch.zeros(n_tokens, encoder.input_dim), persistent=True
        )

    def set_token_features(self, features: torch.Tensor) -> None:
        self.token_features.copy_(features)

    def embed_tokens(self, token_ids: torch.Tensor, temperature: float, hard: bool) -> torch.Tensor:
        feats = self.token_features[token_ids]  # (B, T, F)
        b, t, f = feats.shape
        flat = feats.reshape(b * t, f)
        result = self.encoder.encode(flat, temperature=temperature, hard=hard)
        return result.embedding.reshape(b, t, -1)

    def forward(
        self,
        token_ids: torch.Tensor,
        temperature: float = 1.0,
        hard: bool = False,
    ) -> torch.Tensor:
        b, t = token_ids.shape
        x = self.embed_tokens(token_ids, temperature=temperature, hard=hard)
        positions = torch.arange(t, device=token_ids.device).unsqueeze(0).expand(b, t)
        x = x + self.pos(positions)
        # Causal mask
        mask = nn.Transformer.generate_square_subsequent_mask(t, device=token_ids.device)
        h = self.blocks(x, mask=mask, is_causal=True)
        return self.head(h)


def diagonal_slot_for_code(axis_ids: torch.Tensor) -> torch.Tensor:
    """
    Map a K-axis code to the nearest diagonal slot index.
    If all axes equal s, returns s; else -1 (off-diagonal).
    """
    first = axis_ids[:, 0]
    on_diag = (axis_ids == first.unsqueeze(1)).all(dim=1)
    slots = torch.where(on_diag, first, torch.full_like(first, -1))
    return slots


def cluster_entropy(probs: torch.Tensor) -> torch.Tensor:
    """Mean entropy of cluster distribution (encourage using multiple clusters)."""
    p = probs.clamp_min(1e-8)
    return -(p * p.log()).sum(dim=-1).mean()


def axis_entropy(axis_probs: torch.Tensor) -> torch.Tensor:
    """Mean entropy across axes."""
    p = axis_probs.clamp_min(1e-8)
    return -(p * p.log()).sum(dim=-1).mean()


def slot_commitment_loss(
    axis_probs: torch.Tensor, true_slots: torch.Tensor, n_axes: int
) -> torch.Tensor:
    """
    Encourage the bottleneck to land on the canonical diagonal code for the
    true within-cluster slot: (s,s,…,s).
    """
    # true_slots: (B,) → target one-hot per axis
    loss = axis_probs.new_zeros(())
    for a in range(n_axes):
        loss = loss + F.cross_entropy(axis_probs[:, a].clamp_min(1e-8).log(), true_slots)
    return loss / n_axes
