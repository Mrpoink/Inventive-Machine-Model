"""Stage-1 encoders, plus the three stage-1b training fixes.

Fix 2. Token and position rows are drawn at std 0.2. Every other matrix stays
at std 0.02. After that draw, every token row and every position row is
projected onto one radius, the mean token-row norm. Held rows are projected
once and then frozen. Trained rows are projected again after every step, so a
frozen row is not shorter than a trained row.

Fix 3. Adjusted R² keeps the role label out of μ and the noun label out of σ.
A uniformity term on the noun prototypes of μ is the small extra the autopsy
allowed. Both role losses stay: σ InfoNCE and the slot-delta loss. Nothing is snapped.

The block, the clause, and the (h, S) write are the stage-1 ones.
"""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np
import torch
from torch import nn

from imm_encoder_bridge_stage1b.thought import empty_map, thought_features, write_map
from imm_encoder_bridge_stage1b.world import (
    CLAUSE_LEN,
    D_MODEL,
    D_MU,
    D_SIGMA,
    N_CLAUSES,
    N_SLOTS,
    VOCAB,
    held_token_ids,
    noun_id,
)

torch.set_num_threads(1)

FF = 160
N_HEAD = 4
NOISE_STD = 0.05
INFO_TEMP = 0.2
COMMIT = 0.25
EMB_STD = 0.2
OTHER_STD = 0.02


def _init_matrix(param: torch.Tensor, std: float) -> None:
    if param.dim() >= 2:
        nn.init.normal_(param, mean=0.0, std=std)
    else:
        nn.init.zeros_(param)


def _init_encoder(module: nn.Module) -> None:
    for name, param in module.named_parameters():
        if name.startswith("emb.") or name.startswith("pos."):
            _init_matrix(param, EMB_STD)
        else:
            _init_matrix(param, OTHER_STD)


def _project(weight: torch.Tensor, radius: float, skip: list[int]) -> None:
    with torch.no_grad():
        norms = weight.norm(dim=1, keepdim=True).clamp_min(1e-8)
        scaled = weight / norms * float(radius)
        if not skip:
            weight.copy_(scaled)
            return
        mask = torch.ones(weight.shape[0], dtype=torch.bool, device=weight.device)
        mask[torch.tensor(skip, device=weight.device)] = False
        weight[mask] = scaled[mask]


def bind_row_norm(module: nn.Module) -> float:
    """Project token and position rows onto the mean token-row norm. Returns that radius."""
    radius = float(module.emb.weight.detach().norm(dim=1).mean())
    _project(module.emb.weight, radius, [])
    _project(module.pos.weight, radius, [])
    module.row_radius = radius
    return radius


def restore_row_norm(module: nn.Module) -> None:
    """Pull trained rows back to the shared radius. Held rows are left untouched."""
    radius = float(module.row_radius)
    if module.emb.weight.requires_grad:
        _project(module.emb.weight, radius, held_token_ids())
    if module.pos.weight.requires_grad:
        _project(module.pos.weight, radius, [])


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
        _init_encoder(self)
        bind_row_norm(self)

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
        _init_encoder(self)
        bind_row_norm(self)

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
        for param in self.parameters():
            _init_matrix(param, OTHER_STD)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features)


class CausalPeer(nn.Module):
    """One causal transformer layer. Same token and position init as the bridge."""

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
        _init_matrix(self.emb.weight, EMB_STD)
        _init_matrix(self.pos.weight, EMB_STD)
        for param in self.head.parameters():
            _init_matrix(param, OTHER_STD)
        bind_row_norm(self)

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


def _label_r2(latent: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Adjusted fraction of variance the label explains.

    A label-determined vector scores 1. A batch of noise scores about 0.
    The raw ratio is biased up by about (k-1)/(n-1), and that bias is removed.
    """
    centered = latent - latent.mean(dim=0, keepdim=True)
    total = centered.pow(2).sum(dim=0).clamp_min(1e-8)
    explained = torch.zeros_like(total)
    uniq = torch.unique(labels)
    for label in uniq:
        block = centered[labels == label]
        mean = block.mean(dim=0)
        explained = explained + mean.pow(2) * float(block.shape[0])
    raw = explained / total
    n = int(latent.shape[0])
    k = int(uniq.numel())
    adjusted = 1.0 - (1.0 - raw) * float(n - 1) / float(max(n - k, 1))
    return adjusted.clamp_min(0.0).mean()


def _uniformity(mu: torch.Tensor, nouns: torch.Tensor) -> torch.Tensor:
    """Wang-Isola uniformity on one unit prototype per noun. Mentions of one noun are not pushed apart."""
    z = mu / mu.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    labels = torch.unique(nouns)
    if int(labels.numel()) < 2:
        return z.sum() * 0.0
    protos = []
    for label in labels:
        protos.append(z[nouns == label].mean(dim=0))
    proto = torch.stack(protos, dim=0)
    proto = proto / proto.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    gram = proto @ proto.transpose(0, 1)
    dist2 = (2.0 - 2.0 * gram).clamp_min(0.0)
    eye = torch.eye(dist2.shape[0], dtype=torch.bool, device=dist2.device)
    return dist2[~eye].mul(-2.0).exp().mean().clamp_min(1e-12).log()


def _content(
    mu: torch.Tensor,
    sigma: torch.Tensor,
    nouns: torch.Tensor,
    roles: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Role label out of μ, noun label out of σ, and a light uniformity on μ."""
    return _label_r2(mu, roles), _label_r2(sigma, nouns), _uniformity(mu, nouns)


def train_factored(
    encoder: FactoredEncoder,
    delta: SlotDelta,
    episodes: list[dict],
    mu_codes: np.ndarray,
    sigma_codes: np.ndarray,
    optimizer: torch.optim.Optimizer,
    thought: bool,
    batch_episodes: int,
    cross_weight: float,
    unif_weight: float,
) -> float:
    encoder.train()
    delta.train()
    total = 0.0
    steps = 0
    mu_bank = torch.tensor(mu_codes, dtype=torch.float32)
    sig_bank = torch.tensor(sigma_codes, dtype=torch.float32)
    for start in range(0, len(episodes), batch_episodes):
        batch = episodes[start : start + batch_episodes]
        loss = _factored_loss(
            encoder, delta, batch, mu_bank, sig_bank, thought, cross_weight, unif_weight
        )
        if not torch.isfinite(loss):
            raise RuntimeError("nonfinite loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        _zero_held(encoder)
        nn.utils.clip_grad_norm_(list(encoder.parameters()) + list(delta.parameters()), 5.0)
        optimizer.step()
        restore_row_norm(encoder)
        total += float(loss.detach())
        steps += 1
    return total / max(steps, 1)


def factored_parts(
    encoder: FactoredEncoder,
    delta: SlotDelta,
    batch: list[dict],
    mu_bank: torch.Tensor,
    sig_bank: torch.Tensor,
    thought: bool,
) -> dict[str, torch.Tensor]:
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
    mu_target = mu_bank[nouns]
    sig_target = sig_bank[roles[:, :steps]]
    plane = sigma[:, :, :2]
    target_plane = sig_bank[roles[:, 1:]][:, :, :2]
    # Noise order matches stage 1: both commitments, then the per-step plane noise.
    # The content terms draw no noise, so they do not shift that stream.
    infonce_mu = _infonce(flat_mu, noun_labels)
    infonce_sigma = _infonce(flat_sigma, role_labels)
    commit_mu = COMMIT * _mse(_noise(mu), mu_target[:, None, :].expand_as(mu))
    commit_sigma = COMMIT * _mse(_noise(sigma), sig_target)
    cross_role, cross_noun, uniform = _content(flat_mu, flat_sigma, noun_labels, role_labels)
    delta_loss = plane.sum() * 0.0
    for step in range(steps):
        feats = _batch_features(plane[:, step, :].detach(), plane, step, thought)
        pred = plane[:, step, :] + delta(torch.cat([_noise(plane[:, step, :]), feats], dim=-1))
        delta_loss = delta_loss + _mse(pred, target_plane[:, step, :])
    return {
        "infonce_mu": infonce_mu,
        "infonce_sigma": infonce_sigma,
        "commit_mu": commit_mu,
        "commit_sigma": commit_sigma,
        "delta": delta_loss,
        "cross_role": cross_role,
        "cross_noun": cross_noun,
        "uniformity": uniform,
    }


def _factored_loss(
    encoder: FactoredEncoder,
    delta: SlotDelta,
    batch: list[dict],
    mu_bank: torch.Tensor,
    sig_bank: torch.Tensor,
    thought: bool,
    cross_weight: float,
    unif_weight: float,
) -> torch.Tensor:
    parts = factored_parts(encoder, delta, batch, mu_bank, sig_bank, thought)
    return (
        parts["infonce_mu"]
        + parts["infonce_sigma"]
        + parts["commit_mu"]
        + parts["commit_sigma"]
        + parts["delta"]
        + float(cross_weight) * (parts["cross_role"] + parts["cross_noun"])
        + float(unif_weight) * parts["uniformity"]
    )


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
    cross_weight: float,
    unif_weight: float,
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
        noun_labels = nouns[:, None].expand(batch_n, n_steps).reshape(-1)
        role_labels = roles[:, :n_steps].reshape(-1)
        loss = _infonce(mu_n.reshape(batch_n * n_steps, -1), noun_labels)
        loss = loss + _infonce(sigma.reshape(batch_n * n_steps, -1), role_labels)
        loss = loss + COMMIT * _mse(_noise(mu_n), mu_bank[nouns][:, None, :].expand_as(mu_n))
        loss = loss + COMMIT * _mse(_noise(sigma), sig_bank[roles[:, :n_steps]])
        cross_role, cross_noun, uniform = _content(
            mu_n.reshape(batch_n * n_steps, -1),
            sigma.reshape(batch_n * n_steps, -1),
            noun_labels,
            role_labels,
        )
        loss = loss + float(cross_weight) * (cross_role + cross_noun) + float(unif_weight) * uniform
        next_full = torch.cat(
            [mu_bank[nouns][:, None, :].expand(batch_n, n_steps, D_MU), sig_bank[roles[:, 1:]]],
            dim=-1,
        )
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
        restore_row_norm(encoder)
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
        restore_row_norm(peer)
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
    sigmas = []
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
        sigmas.append(sigma)
        planes.append(sigma[:, :2])
        emissions.append(emit)
    return {
        "mu": np.stack(mus),
        "sigma": np.stack(sigmas),
        "plane": np.stack(planes),
        "emission": np.stack(emissions),
    }


@torch.no_grad()
def rollout_unfactored(encoder: UnfactoredEncoder, delta: SlotDelta, episodes: list[dict]) -> dict[str, np.ndarray]:
    encoder.eval()
    delta.eval()
    mus = []
    sigmas = []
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
        sigma = latent[:, D_MU:]
        mus.append(mu)
        sigmas.append(sigma)
        planes.append(latent[:, D_MU : D_MU + 2])
        emissions.append(emit[:, D_MU : D_MU + 2])
    return {
        "mu": np.stack(mus),
        "sigma": np.stack(sigmas),
        "plane": np.stack(planes),
        "emission": np.stack(emissions),
    }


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


def row_norm_report(module: nn.Module) -> dict[str, float]:
    weight = module.emb.weight.detach()
    held = held_token_ids()
    train = [noun_id(noun) for noun in range(24)]
    held_norm = weight[held].norm(dim=1)
    train_norm = weight[train].norm(dim=1)
    pos_norm = module.pos.weight.detach().norm(dim=1)
    return {
        "radius": float(module.row_radius),
        "held_mean": float(held_norm.mean()),
        "train_noun_mean": float(train_norm.mean()),
        "pos_mean": float(pos_norm.mean()),
        "held_train_gap": float(abs(held_norm.mean() - train_norm.mean())),
    }
