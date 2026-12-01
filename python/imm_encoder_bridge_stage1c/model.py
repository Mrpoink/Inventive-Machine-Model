"""Stage-1c encoders: staged bridge-then-stack, three role-from-μ leak kills.

Phase 1 trains the encoder alone for 48 epochs with canonical σ-ring alignment
and basin noise. The bridge is then frozen. Phase 2 trains only the slot delta
on unit-normalized planes plus (h, S). Planes are unit-normalized, not snapped.

Leak kills on the factored arms:
  pos — adjusted R² of role labels in μ (the stage-1b penalty)
  adv — adversarial role probe on μ with gradient reversal
  inv — squared cross-covariance of μ with a one-hot role

Tied row lengths and init 0.2 are the stage-1b ones. Nothing is snapped.
"""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np
import torch
from torch import nn
from torch.autograd import Function

from imm_encoder_bridge_stage1c.thought import empty_map, thought_features, write_map
from imm_encoder_bridge_stage1c.world import (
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
# Adjacent role chord on the unit circle is 2 sin(π/16). Basin length is a quarter of that.
BASIN_TAU = float(0.5 * np.sin(np.pi / float(N_SLOTS)))
ADV_LAMBDA = 1.0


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


class _GradReverse(Function):
    @staticmethod
    def forward(ctx, tensor: torch.Tensor, scale: float) -> torch.Tensor:
        ctx.scale = float(scale)
        return tensor.view_as(tensor)

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        return -ctx.scale * grad, None


def grad_reverse(tensor: torch.Tensor, scale: float = ADV_LAMBDA) -> torch.Tensor:
    return _GradReverse.apply(tensor, float(scale))


class FactoredEncoder(nn.Module):
    """One transformer block over the clause, then disjoint mu and sigma heads."""

    def __init__(self, static: bool = False) -> None:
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

    def forward(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns unit μ, σ, and the pre-norm μ vector (for residual energy)."""
        latent = self.encode(tokens)
        mu_raw = self.w_mu(latent)
        mu = mu_raw / mu_raw.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        sigma = self.w_sigma(latent)
        return mu, sigma, mu_raw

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


class RoleProbe(nn.Module):
    """Linear role probe used only by the adversarial leak-kill."""

    def __init__(self) -> None:
        super().__init__()
        self.head = nn.Linear(D_MU, N_SLOTS, bias=True)
        _init_matrix(self.head.weight, OTHER_STD)
        nn.init.zeros_(self.head.bias)

    def forward(self, mu: torch.Tensor) -> torch.Tensor:
        return self.head(mu)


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


def _basin_noise(tensor: torch.Tensor, tau: float = BASIN_TAU) -> torch.Tensor:
    """Isotropic direction of fixed length tau. Used only on the σ-ring commitment."""
    if not tensor.requires_grad or float(tau) <= 0.0:
        return tensor
    xi = torch.randn_like(tensor)
    xi = xi / xi.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    return tensor + xi * float(tau)


def unit_plane(plane: torch.Tensor) -> torch.Tensor:
    """Unit-normalize a 2-d plane vector. Not a snap: the angle is kept."""
    return plane / plane.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def _label_r2(latent: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Adjusted fraction of variance the label explains."""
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


def _cross_cov(latent: torch.Tensor, labels: torch.Tensor, n_class: int) -> torch.Tensor:
    """Squared Frobenius cross-covariance of centered latent with a one-hot label."""
    n = int(latent.shape[0])
    if n < 2:
        return latent.sum() * 0.0
    y = torch.nn.functional.one_hot(labels, num_classes=int(n_class)).to(dtype=latent.dtype)
    x = latent - latent.mean(dim=0, keepdim=True)
    y = y - y.mean(dim=0, keepdim=True)
    cov = (x.transpose(0, 1) @ y) / float(n - 1)
    return cov.pow(2).sum()


def _uniformity(mu: torch.Tensor, nouns: torch.Tensor) -> torch.Tensor:
    """Wang-Isola uniformity on one unit prototype per noun."""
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


def bridge_phase1_parts(
    encoder: FactoredEncoder,
    batch: list[dict],
    mu_bank: torch.Tensor,
    sig_bank: torch.Tensor,
    leak: str,
    probe: RoleProbe | None,
) -> dict[str, torch.Tensor]:
    tokens = torch.tensor(np.stack([ep["tokens"] for ep in batch]), dtype=torch.long)
    roles = torch.tensor(np.stack([ep["roles"] for ep in batch]), dtype=torch.long)
    nouns = torch.tensor([ep["noun"] for ep in batch], dtype=torch.long)
    batch_n, steps, length = tokens.shape
    mu, sigma, mu_raw = encoder(tokens.reshape(batch_n * steps, length))
    mu = mu.view(batch_n, steps, -1)
    sigma = sigma.view(batch_n, steps, -1)
    mu_raw = mu_raw.view(batch_n, steps, -1)
    flat_mu = mu.reshape(batch_n * steps, -1)
    flat_sigma = sigma.reshape(batch_n * steps, -1)
    flat_raw = mu_raw.reshape(batch_n * steps, -1)
    noun_labels = nouns[:, None].expand(batch_n, steps).reshape(-1)
    role_labels = roles[:, :steps].reshape(-1)
    mu_target = mu_bank[nouns]
    sig_target = sig_bank[roles[:, :steps]]
    infonce_mu = _infonce(flat_mu, noun_labels)
    infonce_sigma = _infonce(flat_sigma, role_labels)
    commit_mu = COMMIT * _mse(_noise(mu), mu_target[:, None, :].expand_as(mu))
    # Canonical σ-ring alignment with basin noise on the query.
    commit_sigma = COMMIT * _mse(_basin_noise(sigma), sig_target)
    cross_noun = _label_r2(flat_sigma, noun_labels)
    uniform = _uniformity(flat_mu, noun_labels)
    if leak == "pos":
        cross_role = _label_r2(flat_mu, role_labels)
        adv = flat_mu.sum() * 0.0
        inv = flat_mu.sum() * 0.0
    elif leak == "adv":
        if probe is None:
            raise RuntimeError("adv leak needs a role probe")
        logits = probe(grad_reverse(flat_mu, ADV_LAMBDA))
        adv = nn.functional.cross_entropy(logits, role_labels)
        cross_role = flat_mu.sum() * 0.0
        inv = flat_mu.sum() * 0.0
    elif leak == "inv":
        inv = _cross_cov(flat_mu, role_labels, N_SLOTS)
        cross_role = flat_mu.sum() * 0.0
        adv = flat_mu.sum() * 0.0
    else:
        raise ValueError(leak)
    energy = flat_raw.pow(2).sum(dim=-1).mean()
    return {
        "infonce_mu": infonce_mu,
        "infonce_sigma": infonce_sigma,
        "commit_mu": commit_mu,
        "commit_sigma": commit_sigma,
        "cross_role": cross_role,
        "cross_noun": cross_noun,
        "uniformity": uniform,
        "adv": adv,
        "inv": inv,
        "energy": energy,
    }


def _phase1_loss(
    parts: dict[str, torch.Tensor],
    leak: str,
    cross_weight: float,
    unif_weight: float,
    inv_weight: float,
) -> torch.Tensor:
    loss = (
        parts["infonce_mu"]
        + parts["infonce_sigma"]
        + parts["commit_mu"]
        + parts["commit_sigma"]
        + float(cross_weight) * parts["cross_noun"]
        + float(unif_weight) * parts["uniformity"]
    )
    if leak == "pos":
        loss = loss + float(cross_weight) * parts["cross_role"]
    elif leak == "adv":
        loss = loss + parts["adv"]
    elif leak == "inv":
        loss = loss + float(inv_weight) * parts["inv"]
    else:
        raise ValueError(leak)
    return loss


def train_bridge_phase1(
    encoder: FactoredEncoder,
    episodes: list[dict],
    mu_codes: np.ndarray,
    sigma_codes: np.ndarray,
    optimizer: torch.optim.Optimizer,
    leak: str,
    batch_episodes: int,
    cross_weight: float,
    unif_weight: float,
    inv_weight: float,
    probe: RoleProbe | None = None,
) -> float:
    encoder.train()
    if probe is not None:
        probe.train()
    total = 0.0
    steps = 0
    mu_bank = torch.tensor(mu_codes, dtype=torch.float32)
    sig_bank = torch.tensor(sigma_codes, dtype=torch.float32)
    for start in range(0, len(episodes), batch_episodes):
        batch = episodes[start : start + batch_episodes]
        parts = bridge_phase1_parts(encoder, batch, mu_bank, sig_bank, leak, probe)
        loss = _phase1_loss(parts, leak, cross_weight, unif_weight, inv_weight)
        if not torch.isfinite(loss):
            raise RuntimeError("nonfinite loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        _zero_held(encoder)
        params = list(encoder.parameters())
        if probe is not None:
            params = params + list(probe.parameters())
        nn.utils.clip_grad_norm_(params, 5.0)
        optimizer.step()
        restore_row_norm(encoder)
        total += float(loss.detach())
        steps += 1
    return total / max(steps, 1)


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


def train_bridge_phase2(
    encoder: FactoredEncoder,
    delta: SlotDelta,
    episodes: list[dict],
    sigma_codes: np.ndarray,
    optimizer: torch.optim.Optimizer,
    thought: bool,
    batch_episodes: int,
) -> float:
    """Frozen bridge. Slot delta reads unit planes plus (h, S)."""
    encoder.eval()
    for param in encoder.parameters():
        param.requires_grad_(False)
    delta.train()
    total = 0.0
    steps = 0
    sig_bank = torch.tensor(sigma_codes, dtype=torch.float32)
    for start in range(0, len(episodes), batch_episodes):
        batch = episodes[start : start + batch_episodes]
        tokens = torch.tensor(np.stack([ep["tokens"] for ep in batch]), dtype=torch.long)
        roles = torch.tensor(np.stack([ep["roles"] for ep in batch]), dtype=torch.long)
        batch_n, n_steps, length = tokens.shape
        with torch.no_grad():
            _mu, sigma, _raw = encoder(tokens.reshape(batch_n * n_steps, length))
            sigma = sigma.view(batch_n, n_steps, -1)
            plane = unit_plane(sigma[:, :, :2])
        target_plane = sig_bank[roles[:, 1:]][:, :, :2]
        loss = plane.sum() * 0.0
        for step in range(n_steps):
            current = plane[:, step, :]
            feats = _batch_features(current, plane, step, thought)
            pred = current + delta(torch.cat([_noise(current), feats], dim=-1))
            loss = loss + _mse(pred, target_plane[:, step, :])
        if not torch.isfinite(loss):
            raise RuntimeError("nonfinite loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(list(delta.parameters()), 5.0)
        optimizer.step()
        total += float(loss.detach())
        steps += 1
    return total / max(steps, 1)


def train_unfactored_phase1(
    encoder: UnfactoredEncoder,
    episodes: list[dict],
    mu_codes: np.ndarray,
    sigma_codes: np.ndarray,
    optimizer: torch.optim.Optimizer,
    batch_episodes: int,
    cross_weight: float,
    unif_weight: float,
) -> float:
    encoder.train()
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
        loss = loss + COMMIT * _mse(_basin_noise(sigma), sig_bank[roles[:, :n_steps]])
        cross_role = _label_r2(mu_n.reshape(batch_n * n_steps, -1), role_labels)
        cross_noun = _label_r2(sigma.reshape(batch_n * n_steps, -1), noun_labels)
        uniform = _uniformity(mu_n.reshape(batch_n * n_steps, -1), noun_labels)
        loss = loss + float(cross_weight) * (cross_role + cross_noun) + float(unif_weight) * uniform
        if not torch.isfinite(loss):
            raise RuntimeError("nonfinite loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        _zero_held(encoder)
        nn.utils.clip_grad_norm_(list(encoder.parameters()), 5.0)
        optimizer.step()
        restore_row_norm(encoder)
        total += float(loss.detach())
        steps += 1
    return total / max(steps, 1)


def train_unfactored_phase2(
    encoder: UnfactoredEncoder,
    delta: SlotDelta,
    episodes: list[dict],
    mu_codes: np.ndarray,
    sigma_codes: np.ndarray,
    optimizer: torch.optim.Optimizer,
    batch_episodes: int,
) -> float:
    encoder.eval()
    for param in encoder.parameters():
        param.requires_grad_(False)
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
        with torch.no_grad():
            latent = encoder(tokens.reshape(batch_n * n_steps, length)).view(batch_n, n_steps, -1)
            plane = unit_plane(latent[:, :, D_MU : D_MU + 2])
            # Keep ambient μ block; replace the plane coords with the unit plane for the write path.
            frozen = latent.clone()
            frozen[:, :, D_MU : D_MU + 2] = plane
        next_full = torch.cat(
            [mu_bank[nouns][:, None, :].expand(batch_n, n_steps, D_MU), sig_bank[roles[:, 1:]]],
            dim=-1,
        )
        loss = frozen.sum() * 0.0
        for step in range(n_steps):
            feats = _batch_features(plane[:, step, :].detach(), plane, step, True)
            pred = frozen[:, step, :] + delta(torch.cat([_noise(frozen[:, step, :]), feats], dim=-1))
            loss = loss + _mse(pred, next_full[:, step, :])
        if not torch.isfinite(loss):
            raise RuntimeError("nonfinite loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(list(delta.parameters()), 5.0)
        optimizer.step()
        total += float(loss.detach())
        steps += 1
    return total / max(steps, 1)


@torch.no_grad()
def embed_factored(encoder: FactoredEncoder, tokens: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    encoder.eval()
    tensor = torch.tensor(tokens, dtype=torch.long)
    mu, sigma, mu_raw = encoder(tensor)
    return mu.numpy(), sigma.numpy(), mu_raw.numpy()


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
    """Bridge planes (unit-normalized), emissions, and mu. No law, no rebuild, no noise."""
    encoder.eval()
    delta.eval()
    mus = []
    sigmas = []
    planes = []
    emissions = []
    energies = []
    for episode in episodes:
        mu, sigma, mu_raw = embed_factored(encoder, episode["tokens"])
        plane = sigma[:, :2]
        plane = plane / np.maximum(np.linalg.norm(plane, axis=1, keepdims=True), 1e-8)
        state = empty_map()
        emit = np.empty((N_CLAUSES, 2), dtype=np.float64)
        for step in range(N_CLAUSES):
            feats = thought_features(state, plane[step])
            feat = torch.tensor(np.concatenate([plane[step], feats])[None, :], dtype=torch.float32)
            pred = plane[step] + delta(feat).numpy()[0]
            emit[step] = pred
            if thought and step + 1 < N_CLAUSES:
                state = write_map(state, plane[step], plane[step + 1], 0.0)
        mus.append(mu)
        sigmas.append(sigma)
        planes.append(plane)
        emissions.append(emit)
        energies.append(np.sum(mu_raw * mu_raw, axis=1))
    return {
        "mu": np.stack(mus),
        "sigma": np.stack(sigmas),
        "plane": np.stack(planes),
        "emission": np.stack(emissions),
        "energy": np.stack(energies),
    }


@torch.no_grad()
def rollout_unfactored(encoder: UnfactoredEncoder, delta: SlotDelta, episodes: list[dict]) -> dict[str, np.ndarray]:
    encoder.eval()
    delta.eval()
    mus = []
    sigmas = []
    planes = []
    emissions = []
    energies = []
    for episode in episodes:
        latent = embed_unfactored(encoder, episode["tokens"])
        plane = latent[:, D_MU : D_MU + 2]
        plane = plane / np.maximum(np.linalg.norm(plane, axis=1, keepdims=True), 1e-8)
        state = empty_map()
        emit = np.empty((N_CLAUSES, D_MODEL), dtype=np.float64)
        frozen = latent.copy()
        frozen[:, D_MU : D_MU + 2] = plane
        for step in range(N_CLAUSES):
            feats = thought_features(state, plane[step])
            feat = torch.tensor(
                np.concatenate([frozen[step], feats])[None, :],
                dtype=torch.float32,
            )
            pred = frozen[step] + delta(feat).numpy()[0]
            emit[step] = pred
            if step + 1 < N_CLAUSES:
                state = write_map(state, plane[step], plane[step + 1], 0.0)
        mu = latent[:, :D_MU]
        energy = np.sum(mu * mu, axis=1)
        mu = mu / np.maximum(np.linalg.norm(mu, axis=1, keepdims=True), 1e-8)
        sigma = latent[:, D_MU:]
        mus.append(mu)
        sigmas.append(sigma)
        planes.append(plane)
        emissions.append(emit[:, D_MU : D_MU + 2])
        energies.append(energy)
    return {
        "mu": np.stack(mus),
        "sigma": np.stack(sigmas),
        "plane": np.stack(planes),
        "emission": np.stack(emissions),
        "energy": np.stack(energies),
    }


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
