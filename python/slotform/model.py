"""Structural LM: copy-cluster + shared Δslot, decode via lattice compose."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class StructuralSlotLM(nn.Module):
    def __init__(
        self,
        n_clusters: int,
        n_slots: int,
        feature_dim: int,
        embed_dim: int = 64,
        hidden_dim: int = 128,
        max_len: int = 32,
        n_layers: int = 2,
    ):
        super().__init__()
        self.n_clusters = n_clusters
        self.n_slots = n_slots
        self.feature_dim = feature_dim
        self.embed_dim = embed_dim
        self.max_len = max_len
        self.input_proj = nn.Sequential(
            nn.Linear(feature_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )
        n_heads = 4 if embed_dim % 4 == 0 else 2
        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=n_heads,
            dim_feedforward=hidden_dim,
            batch_first=True,
            activation="gelu",
        )
        self.blocks = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.pos = nn.Embedding(max_len, embed_dim)
        self.jump_head = nn.Linear(embed_dim, 2)
        self.cluster_head = nn.Linear(embed_dim, n_clusters)
        self.slot_embed = nn.Embedding(n_slots, embed_dim)
        self.delta_from_slot = nn.Linear(embed_dim, n_slots)
        self.emb_head = nn.Linear(embed_dim, feature_dim)

    def forward(self, ctx_emb: torch.Tensor, s_prev: torch.Tensor):
        b, t, _ = ctx_emb.shape
        if t > self.max_len:
            raise ValueError(f"sequence length {t} > max_len {self.max_len}")
        x = self.input_proj(ctx_emb)
        pos = torch.arange(t, device=ctx_emb.device).unsqueeze(0).expand(b, t)
        x = x + self.pos(pos)
        mask = nn.Transformer.generate_square_subsequent_mask(t, device=ctx_emb.device)
        h = self.blocks(x, mask=mask, is_causal=True)
        delta = self.delta_from_slot(self.slot_embed(s_prev))
        return self.jump_head(h), self.cluster_head(h), delta, self.emb_head(h)

    def expand_cluster_head(self, new_n_clusters: int) -> None:
        """Grow cluster classifier when lattice spawns a new μ."""
        if new_n_clusters <= self.n_clusters:
            return
        old = self.cluster_head
        new = nn.Linear(self.embed_dim, new_n_clusters)
        with torch.no_grad():
            new.weight[: self.n_clusters] = old.weight
            new.bias[: self.n_clusters] = old.bias
            nn.init.normal_(new.weight[self.n_clusters :], std=0.02)
            nn.init.zeros_(new.bias[self.n_clusters :])
        self.cluster_head = new
        self.n_clusters = new_n_clusters


def cosine_logits(pred: torch.Tensor, bank: torch.Tensor, temp: float = 0.07) -> torch.Tensor:
    p = F.normalize(pred, dim=-1)
    b = F.normalize(bank, dim=-1)
    return (p @ b.T) / temp
