"""Encoders, the slot-delta head, and the matched causal transformer.

Arms 1-4 do not apply a law and do not rebuild. The slot-delta adds a vector
to the bridge output. The thought features are detached. Held-noun rows and
held-frame rows never take a gradient.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from imm_encoder_bridge_stage1.thought import empty_map, thought_features, write_map
from imm_encoder_bridge_stage1.world import (
    CLAUSE_LEN,
    D_MODEL,
    D_MU,
    D_SIGMA,
    N_CLAUSES,
    N_SLOTS,
    VOCAB,
    held_token_ids,
)

FF = 160
N_HEAD = 4
NOISE_STD = 0.05
INFO_TEMP = 0.2
COMMIT = 0.25


def _init(module: nn.Module) -> None:
    for param in module.parameters():
        if param.dim() >= 2:
            nn.init.normal_(param, mean=0.0, std=0.02)
        else:
            nn.init.zeros_(param)


class FactoredEncoder(nn.Module):
    """One transformer block over the clause, then disjoint mu and sigma heads."""

    def __init__(self, static: bool) -> None:
        super().__init__()
        self.static = static
        self.emb = nn.Embedding(VOCAB, D_MODEL)
        self.pos = nn.Embedding(CLAUSE_LEN, D_MODEL)
        self.wq = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.wk = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.wv = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.wo = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.ff1 = nn.Linear(D_MODEL, FF, bias=False)
        self.ff2 = nn.Linear(FF, D_MODEL, bias=False)
        self.w_mu = nn.Linear(D_MODEL, D_MU, bias=False)
        self.w_sigma = nn.Linear(D_MODEL, D_SIGMA, bias=False)
        _init(self)

    def encode(self, tokens: torch.Tensor) -> torch.Tensor:
        if self.static:
            return self.emb(tokens).mean(dim=1)
        positions = torch.arange(tokens.shape[1], device=tokens.device)
        hidden = self.emb(tokens) + self.pos(positions)
        query = self._heads(self.wq(hidden))
        key = self._heads(self.wk(hidden))
        value = self._heads(self.wv(hidden))
        scale = (D_MODEL // N_HEAD) ** 0.5
        weights = torch.softmax(query @ key.transpose(-1, -2) / scale, dim=-1)
        mixed = self.wo(self._merge(weights @ value))
        hidden = hidden + mixed
        hidden = hidden + self.ff2(torch.nn.functional.gelu(self.ff1(hidden)))
        return hidden.mean(dim=1)

    def forward(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        latent = self.encode(tokens)
        mu = self.w_mu(latent)
        mu = mu / mu.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        sigma = self.w_sigma(latent)
        return mu, sigma

    @staticmethod
    def _heads(tensor: torch.Tensor) -> torch.Tensor:
        batch, length, _ = tensor.shape
        head = D_MODEL // N_HEAD
        return tensor.view(batch, length, N_HEAD, head).transpose(1, 2)

    @staticmethod
    def _merge(tensor: torch.Tensor) -> torch.Tensor:
        batch, _, length, head = tensor.shape
        return tensor.transpose(1, 2).contiguous().view(batch, length, N_HEAD * head)


class UnfactoredEncoder(nn.Module):
    """Same block as the factored encoder. One ambient map, no unit constraint."""

    def __init__(self) -> None:
        super().__init__()
        self.emb = nn.Embedding(VOCAB, D_MODEL)
        self.pos = nn.Embedding(CLAUSE_LEN, D_MODEL)
        self.wq = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.wk = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.wv = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.wo = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.ff1 = nn.Linear(D_MODEL, FF, bias=False)
        self.ff2 = nn.Linear(FF, D_MODEL, bias=False)
        self.proj = nn.Linear(D_MODEL, D_MODEL, bias=False)
        _init(self)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        positions = torch.arange(tokens.shape[1], device=tokens.device)
        hidden = self.emb(tokens) + self.pos(positions)
        query = FactoredEncoder._heads(self.wq(hidden))
        key = FactoredEncoder._heads(self.wk(hidden))
        value = FactoredEncoder._heads(self.wv(hidden))
        scale = (D_MODEL // N_HEAD) ** 0.5
        weights = torch.softmax(query @ key.transpose(-1, -2) / scale, dim=-1)
        mixed = self.wo(FactoredEncoder._merge(weights @ value))
        hidden = hidden + mixed
        hidden = hidden + self.ff2(torch.nn.functional.gelu(self.ff1(hidden)))
        return self.proj(hidden.mean(dim=1))


class SlotDelta(nn.Module):
    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, D_MODEL),
            nn.GELU(),
            nn.Linear(D_MODEL, out_dim),
        )
        _init(self)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features)


class CausalPeer(nn.Module):
    """One causal transformer layer. Predicts the next role from clauses seen so far."""

    def __init__(self) -> None:
        super().__init__()
        self.emb = nn.Embedding(VOCAB, D_MODEL)
        self.pos = nn.Embedding(N_CLAUSES * CLAUSE_LEN, D_MODEL)
        self.block = nn.TransformerEncoderLayer(
            d_model=D_MODEL,
            nhead=N_HEAD,
            dim_feedforward=FF,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=False,
            bias=False,
        )
        self.head = nn.Linear(D_MODEL, N_SLOTS)
        _init(self.emb)
        _init(self.pos)
        _init(self.head)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        length = tokens.shape[1]
        positions = torch.arange(length, device=tokens.device)
        hidden = self.emb(tokens) + self.pos(positions)
        mask = torch.triu(torch.ones(length, length, dtype=torch.bool, device=tokens.device), diagonal=1)
        hidden = self.block(hidden, src_mask=mask)
        indices = [CLAUSE_LEN * step + (CLAUSE_LEN - 1) for step in range(N_CLAUSES)]
        return self.head(hidden[:, indices, :])


def param_count(module: nn.Module) -> int:
    return int(sum(param.numel() for param in module.parameters()))


def _zero_held(module: nn.Module) -> None:
    weight = module.emb.weight
    if weight.grad is None:
        return
    index = torch.tensor(held_token_ids(), device=weight.device)
    weight.grad[index] = 0.0


def _infonce(latent: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    z = latent / latent.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    logits = z @ z.transpose(0, 1) / INFO_TEMP
    eye = torch.eye(logits.shape[0], dtype=torch.bool, device=logits.device)
    logits = logits.masked_fill(eye, -1e9)
    same = labels[:, None].eq(labels[None, :]) & ~eye
    if int(same.sum()) == 0:
        return logits.sum() * 0.0
    log_prob = logits - torch.logsumexp(logits, dim=1, keepdim=True)
    return -(log_prob * same).sum() / same.sum()


def _mse(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Mean over the batch of the squared Euclidean distance. Not a mean over coordinates."""
    return (pred - target).pow(2).sum(dim=-1).mean()


def _noise(tensor: torch.Tensor) -> torch.Tensor:
    if not tensor.requires_grad:
        return tensor
    return tensor + torch.randn_like(tensor) * NOISE_STD


def train_factored(
    encoder: FactoredEncoder,
    delta: SlotDelta,
    episodes: list[dict],
    mu_codes: np.ndarray,
    sigma_codes: np.ndarray,
    optimizer: torch.optim.Optimizer,
    thought: bool,
    batch_episodes: int,
) -> float:
    encoder.train()
    delta.train()
    total = 0.0
    steps = 0
    mu_bank = torch.tensor(mu_codes, dtype=torch.float32)
    sig_bank = torch.tensor(sigma_codes, dtype=torch.float32)
    for start in range(0, len(episodes), batch_episodes):
        batch = episodes[start : start + batch_episodes]
        loss = _factored_loss(encoder, delta, batch, mu_bank, sig_bank, thought)
        if not torch.isfinite(loss):
            raise RuntimeError("nonfinite loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        _zero_held(encoder)
        nn.utils.clip_grad_norm_(list(encoder.parameters()) + list(delta.parameters()), 5.0)
        optimizer.step()
        total += float(loss.detach())
        steps += 1
    return total / max(steps, 1)


def _factored_loss(
    encoder: FactoredEncoder,
    delta: SlotDelta,
    batch: list[dict],
    mu_bank: torch.Tensor,
    sig_bank: torch.Tensor,
    thought: bool,
) -> torch.Tensor:
    tokens = torch.tensor(np.stack([ep["tokens"] for ep in batch]), dtype=torch.long)
    roles = torch.tensor(np.stack([ep["roles"] for ep in batch]), dtype=torch.long)
    nouns = torch.tensor([ep["noun"] for ep in batch], dtype=torch.long)
    batch_n, steps, length = tokens.shape
    mu, sigma = encoder(tokens.reshape(batch_n * steps, length))
    mu = mu.view(batch_n, steps, -1)
    sigma = sigma.view(batch_n, steps, -1)
    flat_mu = mu.reshape(batch_n * steps, -1)
    flat_sigma = sigma.reshape(batch_n * steps, -1)
    noun_labels = nouns[:, None].expand(batch_n, steps).reshape(-1)
    role_labels = roles[:, :steps].reshape(-1)
    loss = _infonce(flat_mu, noun_labels) + _infonce(flat_sigma, role_labels)
    mu_target = mu_bank[nouns]
    sig_target = sig_bank[roles[:, :steps]]
    loss = loss + COMMIT * _mse(_noise(mu), mu_target[:, None, :].expand_as(mu))
    loss = loss + COMMIT * _mse(_noise(sigma), sig_target)
    plane = sigma[:, :, :2]
    target_plane = sig_bank[roles[:, 1:]][:, :, :2]
    for step in range(steps):
        feats = _batch_features(plane[:, step, :].detach(), plane, step, thought)
        pred = plane[:, step, :] + delta(torch.cat([_noise(plane[:, step, :]), feats], dim=-1))
        loss = loss + _mse(pred, target_plane[:, step, :])
    return loss


def _batch_features(
    current: torch.Tensor,
    plane: torch.Tensor,
    step: int,
    thought: bool,
) -> torch.Tensor:
    batch_n = current.shape[0]
    rows = []
    current_np = current.detach().cpu().numpy()
    plane_np = plane.detach().cpu().numpy()
    for index in range(batch_n):
        state = empty_map()
        if thought:
            for prev in range(step):
                state = write_map(
                    state,
                    plane_np[index, prev],
                    plane_np[index, prev + 1],
                    0.0,
                )
        rows.append(thought_features(state, current_np[index]))
    return torch.tensor(np.stack(rows), dtype=torch.float32)


def train_unfactored(
    encoder: UnfactoredEncoder,
    delta: SlotDelta,
    episodes: list[dict],
    mu_codes: np.ndarray,
    sigma_codes: np.ndarray,
    optimizer: torch.optim.Optimizer,
    batch_episodes: int,
) -> float:
    encoder.train()
    delta.train()
    total = 0.0
    steps = 0
    mu_bank = torch.tensor(mu_codes, dtype=torch.float32)
    sig_bank = torch.tensor(sigma_codes, dtype=torch.float32)
    for start in range(0, len(episodes), batch_episodes):
        batch = episodes[start : start + batch_episodes]
        tokens = torch.tensor(np.stack([ep["tokens"] for ep in batch]), dtype=torch.long)
        roles = torch.tensor(np.stack([ep["roles"] for ep in batch]), dtype=torch.long)
        nouns = torch.tensor([ep["noun"] for ep in batch], dtype=torch.long)
        batch_n, n_steps, length = tokens.shape
        latent = encoder(tokens.reshape(batch_n * n_steps, length)).view(batch_n, n_steps, -1)
        mu = latent[:, :, :D_MU]
        sigma = latent[:, :, D_MU:]
        mu_n = mu / mu.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        loss = _infonce(mu_n.reshape(batch_n * n_steps, -1), nouns[:, None].expand(batch_n, n_steps).reshape(-1))
        loss = loss + _infonce(sigma.reshape(batch_n * n_steps, -1), roles[:, :n_steps].reshape(-1))
        loss = loss + COMMIT * _mse(_noise(mu_n), mu_bank[nouns][:, None, :].expand_as(mu_n))
        loss = loss + COMMIT * _mse(_noise(sigma), sig_bank[roles[:, :n_steps]])
        full_target = torch.cat(
            [mu_bank[nouns][:, None, :].expand(batch_n, n_steps, D_MU), sig_bank[roles[:, 1:]]],
            dim=-1,
        )
        # The next cabinet is the same noun. The next sigma is the next role.
        next_full = torch.cat([mu_bank[nouns][:, None, :].expand(batch_n, n_steps, D_MU), sig_bank[roles[:, 1:]]], dim=-1)
        del full_target
        for step in range(n_steps):
            plane = latent[:, step, D_MU : D_MU + 2]
            feats = _batch_features(plane.detach(), latent[:, :, D_MU : D_MU + 2], step, True)
            pred = latent[:, step, :] + delta(torch.cat([_noise(latent[:, step, :]), feats], dim=-1))
            loss = loss + _mse(pred, next_full[:, step, :])
        if not torch.isfinite(loss):
            raise RuntimeError("nonfinite loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        _zero_held(encoder)
        nn.utils.clip_grad_norm_(list(encoder.parameters()) + list(delta.parameters()), 5.0)
        optimizer.step()
        total += float(loss.detach())
        steps += 1
    return total / max(steps, 1)


def train_peer(
    peer: CausalPeer,
    episodes: list[dict],
    optimizer: torch.optim.Optimizer,
    batch_episodes: int,
) -> float:
    peer.train()
    total = 0.0
    steps = 0
    for start in range(0, len(episodes), batch_episodes):
        batch = episodes[start : start + batch_episodes]
        tokens = torch.tensor(np.stack([ep["tokens"] for ep in batch]), dtype=torch.long)
        roles = torch.tensor(np.stack([ep["roles"] for ep in batch]), dtype=torch.long)
        flat = tokens.reshape(tokens.shape[0], N_CLAUSES * CLAUSE_LEN)
        logits = peer(flat)
        loss = nn.functional.cross_entropy(logits.reshape(-1, N_SLOTS), roles[:, 1:].reshape(-1))
        if not torch.isfinite(loss):
            raise RuntimeError("nonfinite loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        _zero_held(peer)
        nn.utils.clip_grad_norm_(peer.parameters(), 5.0)
        optimizer.step()
        total += float(loss.detach())
        steps += 1
    return total / max(steps, 1)


@torch.no_grad()
def embed_factored(encoder: FactoredEncoder, tokens: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    encoder.eval()
    tensor = torch.tensor(tokens, dtype=torch.long)
    mu, sigma = encoder(tensor)
    return mu.numpy(), sigma.numpy()


@torch.no_grad()
def embed_unfactored(encoder: UnfactoredEncoder, tokens: np.ndarray) -> np.ndarray:
    encoder.eval()
    return encoder(torch.tensor(tokens, dtype=torch.long)).numpy()


@torch.no_grad()
def rollout_factored(
    encoder: FactoredEncoder,
    delta: SlotDelta,
    episodes: list[dict],
    thought: bool,
) -> dict[str, np.ndarray]:
    """Bridge planes, emissions, and mu. No law, no rebuild, no noise."""
    encoder.eval()
    delta.eval()
    mus = []
    planes = []
    emissions = []
    for episode in episodes:
        mu, sigma = embed_factored(encoder, episode["tokens"])
        state = empty_map()
        emit = np.empty((N_CLAUSES, 2), dtype=np.float64)
        for step in range(N_CLAUSES):
            feats = thought_features(state, sigma[step, :2])
            feat = torch.tensor(np.concatenate([sigma[step, :2], feats])[None, :], dtype=torch.float32)
            pred = sigma[step, :2] + delta(feat).numpy()[0]
            emit[step] = pred
            if thought and step + 1 < N_CLAUSES:
                state = write_map(state, sigma[step, :2], sigma[step + 1, :2], 0.0)
        mus.append(mu)
        planes.append(sigma[:, :2])
        emissions.append(emit)
    return {
        "mu": np.stack(mus),
        "plane": np.stack(planes),
        "emission": np.stack(emissions),
        "sigma": None,
    }


@torch.no_grad()
def rollout_unfactored(encoder: UnfactoredEncoder, delta: SlotDelta, episodes: list[dict]) -> dict[str, np.ndarray]:
    encoder.eval()
    delta.eval()
    mus = []
    planes = []
    emissions = []
    for episode in episodes:
        latent = embed_unfactored(encoder, episode["tokens"])
        state = empty_map()
        emit = np.empty((N_CLAUSES, D_MODEL), dtype=np.float64)
        for step in range(N_CLAUSES):
            feats = thought_features(state, latent[step, D_MU : D_MU + 2])
            feat = torch.tensor(
                np.concatenate([latent[step], feats])[None, :],
                dtype=torch.float32,
            )
            pred = latent[step] + delta(feat).numpy()[0]
            emit[step] = pred
            if step + 1 < N_CLAUSES:
                state = write_map(
                    state,
                    latent[step, D_MU : D_MU + 2],
                    latent[step + 1, D_MU : D_MU + 2],
                    0.0,
                )
        mu = latent[:, :D_MU]
        mu = mu / np.maximum(np.linalg.norm(mu, axis=1, keepdims=True), 1e-8)
        mus.append(mu)
        planes.append(latent[:, D_MU : D_MU + 2])
        emissions.append(emit[:, D_MU : D_MU + 2])
    return {"mu": np.stack(mus), "plane": np.stack(planes), "emission": np.stack(emissions)}


@torch.no_grad()
def rollout_peer(peer: CausalPeer, episodes: list[dict]) -> dict[str, np.ndarray]:
    peer.eval()
    probs = []
    preds = []
    for start in range(0, len(episodes), 64):
        batch = episodes[start : start + 64]
        tokens = torch.tensor(np.stack([ep["tokens"] for ep in batch]), dtype=torch.long)
        flat = tokens.reshape(tokens.shape[0], N_CLAUSES * CLAUSE_LEN)
        logits = peer(flat)
        prob = torch.softmax(logits, dim=-1).numpy()
        probs.append(prob)
        preds.append(np.argmax(prob, axis=-1))
    return {"prob": np.concatenate(probs), "pred": np.concatenate(preds)}


def future_stable_factored(encoder: FactoredEncoder, delta: SlotDelta, episode: dict, thought: bool) -> bool:
    """Altering clause t+1 must not change the emission at t."""
    base = rollout_factored(encoder, delta, [episode], thought)["emission"][0]
    tokens = episode["tokens"].copy()
    tokens[-1] = tokens[0]
    clone = dict(episode)
    clone["tokens"] = tokens
    alt = rollout_factored(encoder, delta, [clone], thought)["emission"][0]
    return bool(np.max(np.abs(base[:-1] - alt[:-1])) < 1e-6)


def embedding_unchanged(module: nn.Module, snapshot: torch.Tensor) -> bool:
    rows = held_token_ids()
    delta = (module.emb.weight.detach()[rows] - snapshot[rows]).abs().max().item()
    return bool(delta < 1e-8)
