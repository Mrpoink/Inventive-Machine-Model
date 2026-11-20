"""Alternative encoders for controlled comparisons."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from cluster_position_encoder import SoftDiscrete


@dataclass
class SimpleEncodeResult:
    embedding: torch.Tensor
    # Optional fields used by some trainers/evals
    cluster_logits: torch.Tensor | None = None
    cluster_probs: torch.Tensor | None = None
    cluster_ids: torch.Tensor | None = None
    axis_probs: torch.Tensor | None = None
    axis_ids: torch.Tensor | None = None
    code_logits: torch.Tensor | None = None
    code_ids: torch.Tensor | None = None


class ContinuousEncoder(nn.Module):
    """MLP → continuous embedding. No discrete bottleneck (strong unstructured baseline)."""

    def __init__(self, input_dim: int, hidden_dim: int, embed_dim: int):
        super().__init__()
        self.input_dim = input_dim
        self.embed_dim = embed_dim
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, embed_dim),
        )

    def encode(
        self, x: torch.Tensor, temperature: float = 1.0, hard: bool = False
    ) -> SimpleEncodeResult:
        del temperature, hard
        return SimpleEncodeResult(embedding=self.net(x))

    def forward(
        self, x: torch.Tensor, temperature: float = 1.0, hard: bool = False
    ) -> SimpleEncodeResult:
        return self.encode(x, temperature=temperature, hard=hard)


class FlatCodebookEncoder(nn.Module):
    """
    Single flat discrete codebook of size n_codes (≈ n_tokens).
    Invents embeddings, but without shared cluster/slot factorization.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        embed_dim: int,
        n_codes: int,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.embed_dim = embed_dim
        self.n_codes = n_codes
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.code_head = SoftDiscrete(hidden_dim, n_codes)
        self.code_embed = nn.Embedding(n_codes, embed_dim)

    def encode(
        self, x: torch.Tensor, temperature: float = 1.0, hard: bool = False
    ) -> SimpleEncodeResult:
        h = self.encoder(x)
        logits, probs, ids = self.code_head(h, temperature=temperature, hard=hard)
        emb = probs @ self.code_embed.weight
        return SimpleEncodeResult(
            embedding=emb,
            code_logits=logits,
            code_ids=ids,
        )

    def forward(
        self, x: torch.Tensor, temperature: float = 1.0, hard: bool = False
    ) -> SimpleEncodeResult:
        return self.encode(x, temperature=temperature, hard=hard)


class FeatureTransformerLM(nn.Module):
    """Causal LM that embeds tokens by encoding their feature vectors."""

    def __init__(
        self,
        encoder: nn.Module,
        n_tokens: int,
        embed_dim: int,
        input_dim: int,
        n_layers: int = 2,
        n_heads: int = 4,
        max_len: int = 32,
    ):
        super().__init__()
        self.encoder = encoder
        self.embed_dim = embed_dim
        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=n_heads,
            dim_feedforward=embed_dim * 4,
            batch_first=True,
            activation="gelu",
        )
        self.blocks = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.pos = nn.Embedding(max_len, embed_dim)
        self.head = nn.Linear(embed_dim, n_tokens)
        self.max_len = max_len
        self.register_buffer(
            "token_features", torch.zeros(n_tokens, input_dim), persistent=True
        )

    def set_token_features(self, features: torch.Tensor) -> None:
        self.token_features.copy_(features)

    def embed_tokens(
        self, token_ids: torch.Tensor, temperature: float, hard: bool
    ) -> torch.Tensor:
        feats = self.token_features[token_ids]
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
        mask = nn.Transformer.generate_square_subsequent_mask(t, device=token_ids.device)
        h = self.blocks(x, mask=mask, is_causal=True)
        return self.head(h)
