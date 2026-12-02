"""Capacity-matched Unfactored bridge and Causal Transformer on PR #74.

Unfactored keeps ambient 64 with μ48/σ16 so the IMM calibrated law-softmax
readout stays on the same instrument as Stage-2 birth. FFN width 385 lands
near the OutlierRepel 85,570 budget. Causal TF is a 2-layer peer at the same
±2% band. Both report hard next-role accuracy and 16-way NLL.
"""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np
import torch
from torch import nn

from imm_nonmultiset_world.world import (
    D_MODEL,
    D_MU,
    D_SIGMA,
    MAX_LEN,
    N_CLAUSES,
    N_SLOTS,
    N_TRAIN_NOUNS,
    PAD,
    VOCAB,
    held_token_ids,
    pad_batch,
)
from imm_stage2b_baselines.thought import empty_map, thought_features, write_map

torch.set_num_threads(1)

UNF_FF = 385
N_HEAD = 4
CAUSAL_FF = 160
CAUSAL_LAYERS = 2
NOISE_STD = 0.05
INFO_TEMP = 0.2
COMMIT = 0.25
EMB_STD = 0.2
OTHER_STD = 0.02
BASIN_TAU = float(0.5 * np.sin(np.pi / float(N_SLOTS)))
MAX_POS = N_CLAUSES * MAX_LEN
PARAM_LO = 83859
PARAM_HI = 87281


def configure_cuda_determinism() -> None:
    """Pin CUDA BLAS / cuDNN for reproducible GPU draws on the assigned device."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if not torch.cuda.is_available():
        return
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except TypeError:
        torch.use_deterministic_algorithms(True)


def resolve_device(name: str | None = None) -> torch.device:
    """Device from IMM_DEVICE / gates default. Relative cuda:0 under CUDA_VISIBLE_DEVICES."""
    raw = (name or os.environ.get("IMM_DEVICE") or "cuda:0").strip()
    device = torch.device(raw)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(f"IMM_DEVICE={raw} but CUDA is unavailable")
        configure_cuda_determinism()
        torch.cuda.set_device(device)
    return device


def module_device(module: nn.Module) -> torch.device:
    try:
        return next(module.parameters()).device
    except StopIteration:
        return resolve_device()


def seed_torch(seed: int) -> None:
    """Deterministic torch RNG on CPU and every visible CUDA device."""
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def runtime_gpu_meta() -> dict:
    """Exact GPU / CUDA / torch metadata for preregister and numbers JSON."""
    device = resolve_device()
    is_cuda = bool(device.type == "cuda" and torch.cuda.is_available())
    gpu_name = torch.cuda.get_device_name(device) if is_cuda else None
    return {
        "is_cuda": is_cuda,
        "runtime_device": str(device),
        "gpu_name": gpu_name,
        "cuda_version": torch.version.cuda,
        "torch_version": torch.__version__,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
    }


def cabinets(seed: int) -> np.ndarray:
    rng = np.random.default_rng(int(seed))
    draw = rng.normal(size=(D_MU, N_TRAIN_NOUNS))
    q, _ = np.linalg.qr(draw)
    return np.ascontiguousarray(q[:, :N_TRAIN_NOUNS].T, dtype=np.float64)


def _init_matrix(param: torch.Tensor, std: float) -> None:
    if param.dim() >= 2:
        nn.init.normal_(param, mean=0.0, std=std)
    else:
        nn.init.zeros_(param)


def _init_named(module: nn.Module) -> None:
    for name, param in module.named_parameters():
        if ".emb." in name or name.startswith("emb.") or ".pos." in name or name.startswith("pos."):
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
    radius = float(module.emb.weight.detach().norm(dim=1).mean())
    _project(module.emb.weight, radius, [])
    _project(module.pos.weight, radius, [])
    module.row_radius = radius
    return radius


def restore_row_norm(module: nn.Module) -> None:
    radius = float(module.row_radius)
    if module.emb.weight.requires_grad:
        _project(module.emb.weight, radius, held_token_ids())
    if module.pos.weight.requires_grad:
        _project(module.pos.weight, radius, [])


def _heads(tensor: torch.Tensor) -> torch.Tensor:
    batch, length, _ = tensor.shape
    head = D_MODEL // N_HEAD
    return tensor.view(batch, length, N_HEAD, head).transpose(1, 2)


def _merge(tensor: torch.Tensor) -> torch.Tensor:
    batch, _, length, head = tensor.shape
    return tensor.transpose(1, 2).contiguous().view(batch, length, N_HEAD * head)


def _mean_pool(hidden: torch.Tensor, pad_mask: torch.Tensor | None) -> torch.Tensor:
    if pad_mask is None:
        return hidden.mean(dim=1)
    valid = (~pad_mask).to(dtype=hidden.dtype).unsqueeze(-1)
    summed = (hidden * valid).sum(dim=1)
    denom = valid.sum(dim=1).clamp_min(1.0)
    return summed / denom


class Trunk(nn.Module):
    def __init__(self, ff: int = UNF_FF) -> None:
        super().__init__()
        self.wq = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.wk = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.wv = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.wo = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.ff1 = nn.Linear(D_MODEL, ff, bias=False)
        self.ff2 = nn.Linear(ff, D_MODEL, bias=False)

    def forward(self, hidden: torch.Tensor, pad_mask: torch.Tensor | None = None) -> torch.Tensor:
        query = _heads(self.wq(hidden))
        key = _heads(self.wk(hidden))
        value = _heads(self.wv(hidden))
        scale = (D_MODEL // N_HEAD) ** 0.5
        logits = query @ key.transpose(-1, -2) / scale
        if pad_mask is not None:
            logits = logits.masked_fill(pad_mask[:, None, None, :], -1e9)
        weights = torch.softmax(logits, dim=-1)
        if pad_mask is not None:
            weights = weights.masked_fill(pad_mask[:, None, None, :], 0.0)
        mixed = self.wo(_merge(weights @ value))
        hidden = hidden + mixed
        hidden = hidden + self.ff2(torch.nn.functional.gelu(self.ff1(hidden)))
        return _mean_pool(hidden, pad_mask)


class UnfactoredEncoder(nn.Module):
    """Single ambient trunk. Capacity-matched via FFN width 385."""

    def __init__(self, ff: int = UNF_FF) -> None:
        super().__init__()
        self.emb = nn.Embedding(VOCAB, D_MODEL, padding_idx=PAD)
        self.pos = nn.Embedding(MAX_LEN, D_MODEL)
        self.trunk = Trunk(ff=ff)
        self.proj = nn.Linear(D_MODEL, D_MODEL, bias=False)
        _init_named(self)
        bind_row_norm(self)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        pad_mask = tokens.eq(PAD)
        positions = torch.arange(tokens.shape[1], device=tokens.device).clamp(max=MAX_LEN - 1)
        hidden = self.emb(tokens) + self.pos(positions)
        return self.proj(self.trunk(hidden, pad_mask))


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


class CausalBlock(nn.Module):
    """One bias-free causal transformer block (hand-rolled; matches Stage-1 peer form)."""

    def __init__(self, d_model: int = D_MODEL, ff: int = CAUSAL_FF, n_heads: int = N_HEAD) -> None:
        super().__init__()
        self.n_heads = int(n_heads)
        self.d_model = int(d_model)
        self.head_dim = int(d_model) // int(n_heads)
        self.wq = nn.Linear(d_model, d_model, bias=False)
        self.wk = nn.Linear(d_model, d_model, bias=False)
        self.wv = nn.Linear(d_model, d_model, bias=False)
        self.wo = nn.Linear(d_model, d_model, bias=False)
        self.ff1 = nn.Linear(d_model, ff, bias=False)
        self.ff2 = nn.Linear(ff, d_model, bias=False)

    def forward(self, hidden: torch.Tensor, pad_mask: torch.Tensor | None = None) -> torch.Tensor:
        batch, length, _ = hidden.shape
        query = self.wq(hidden).view(batch, length, self.n_heads, self.head_dim).transpose(1, 2)
        key = self.wk(hidden).view(batch, length, self.n_heads, self.head_dim).transpose(1, 2)
        value = self.wv(hidden).view(batch, length, self.n_heads, self.head_dim).transpose(1, 2)
        logits = query @ key.transpose(-1, -2) / (self.head_dim ** 0.5)
        causal = torch.triu(torch.ones(length, length, dtype=torch.bool, device=hidden.device), diagonal=1)
        logits = logits.masked_fill(causal[None, None], -1e9)
        if pad_mask is not None:
            logits = logits.masked_fill(pad_mask[:, None, None, :], -1e9)
        weights = torch.softmax(logits, dim=-1)
        if pad_mask is not None:
            weights = weights.masked_fill(pad_mask[:, None, None, :], 0.0)
        mixed = self.wo((weights @ value).transpose(1, 2).contiguous().view(batch, length, self.d_model))
        hidden = hidden + mixed
        return hidden + self.ff2(torch.nn.functional.gelu(self.ff1(hidden)))


class CausalTransformer(nn.Module):
    """Matched-capacity causal peer. Predicts next role from clauses seen so far."""

    def __init__(
        self,
        d_model: int = D_MODEL,
        ff: int = CAUSAL_FF,
        n_layers: int = CAUSAL_LAYERS,
        n_heads: int = N_HEAD,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.emb = nn.Embedding(VOCAB, d_model, padding_idx=PAD)
        self.pos = nn.Embedding(MAX_POS, d_model)
        self.blocks = nn.ModuleList(
            [CausalBlock(d_model=d_model, ff=ff, n_heads=n_heads) for _ in range(int(n_layers))]
        )
        self.head = nn.Linear(d_model, N_SLOTS)
        _init_named(self)

    def forward(self, tokens: torch.Tensor, clause_ends: torch.Tensor) -> torch.Tensor:
        """tokens: (B, T_flat). clause_ends: (B, N_CLAUSES) last valid index per clause."""
        batch, length = tokens.shape
        positions = torch.arange(length, device=tokens.device).clamp(max=MAX_POS - 1)
        hidden = self.emb(tokens) + self.pos(positions)
        pad_mask = tokens.eq(PAD)
        for block in self.blocks:
            hidden = block(hidden, pad_mask)
        gather = clause_ends.unsqueeze(-1).expand(batch, N_CLAUSES, self.d_model)
        pooled = hidden.gather(1, gather)
        return self.head(pooled)


def param_count(module: nn.Module) -> int:
    return int(sum(param.numel() for param in module.parameters()))


def assert_param_band(n: int, lo: int = PARAM_LO, hi: int = PARAM_HI, name: str = "arm") -> None:
    if not (int(lo) <= int(n) <= int(hi)):
        raise RuntimeError(f"{name} params {n} outside [{lo}, {hi}]")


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
    return (pred - target).pow(2).sum(dim=-1).mean()


def _noise(tensor: torch.Tensor) -> torch.Tensor:
    if not tensor.requires_grad:
        return tensor
    return tensor + torch.randn_like(tensor) * NOISE_STD


def _basin_noise(tensor: torch.Tensor, tau: float = BASIN_TAU) -> torch.Tensor:
    if not tensor.requires_grad or float(tau) <= 0.0:
        return tensor
    xi = torch.randn_like(tensor)
    xi = xi / xi.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    return tensor + xi * float(tau)


def _content(
    mu: torch.Tensor,
    sigma: torch.Tensor,
    nouns: torch.Tensor,
    roles: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """role-from-μ and noun-from-σ R² penalties plus Wang–Isola uniformity on μ."""
    def label_r2(latent: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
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

    cross_role = label_r2(mu, roles)
    cross_noun = label_r2(sigma, nouns)
    z = mu / mu.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    # uniformity across noun means
    means = []
    for label in torch.unique(nouns):
        means.append(z[nouns == label].mean(dim=0))
    if len(means) < 2:
        uniform = z.sum() * 0.0
    else:
        mat = torch.stack(means)
        mat = mat / mat.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        gram = mat @ mat.transpose(0, 1)
        eye = torch.eye(gram.shape[0], dtype=torch.bool, device=gram.device)
        off = gram.masked_fill(eye, 0.0)
        uniform = off.pow(2).sum() / float(gram.shape[0] * (gram.shape[0] - 1))
    return cross_role, cross_noun, uniform


def _pad_episode_tokens(
    batch: list[dict], device: torch.device | None = None
) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    flat = []
    lengths = []
    for ep in batch:
        for step in range(N_CLAUSES):
            tokens = np.asarray(ep["tokens"][step], dtype=np.int64)
            flat.append(tokens)
            lengths.append(int(tokens.shape[0]))
    padded = pad_batch(flat)
    dev = device or torch.device("cpu")
    return (
        torch.tensor(padded, dtype=torch.long, device=dev),
        torch.tensor(lengths, dtype=torch.long, device=dev),
        lengths,
    )


def _batch_features(
    current: torch.Tensor,
    plane: torch.Tensor,
    step: int,
) -> torch.Tensor:
    batch_n = current.shape[0]
    rows = []
    current_np = current.detach().cpu().numpy()
    plane_np = plane.detach().cpu().numpy()
    for index in range(batch_n):
        state = empty_map()
        for prev in range(step):
            state = write_map(state, plane_np[index, prev], plane_np[index, prev + 1], 0.0)
        rows.append(thought_features(state, current_np[index]))
    return torch.tensor(np.stack(rows), dtype=torch.float32, device=current.device)


def _flatten_episode(
    batch: list[dict], device: torch.device | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack variable-length clauses into a flat causal stream with clause-end indices."""
    rows = []
    ends = []
    for ep in batch:
        pieces = []
        end_idx = []
        cursor = 0
        for step in range(N_CLAUSES):
            tokens = np.asarray(ep["tokens"][step], dtype=np.int64)
            pieces.append(tokens)
            cursor += int(tokens.shape[0])
            end_idx.append(cursor - 1)
        flat = np.concatenate(pieces)
        if flat.shape[0] < MAX_POS:
            pad = np.full(MAX_POS - flat.shape[0], PAD, dtype=np.int64)
            flat = np.concatenate([flat, pad])
        else:
            flat = flat[:MAX_POS]
            end_idx = [min(e, MAX_POS - 1) for e in end_idx]
        rows.append(flat)
        ends.append(end_idx)
    dev = device or torch.device("cpu")
    return (
        torch.tensor(np.stack(rows), dtype=torch.long, device=dev),
        torch.tensor(np.stack(ends), dtype=torch.long, device=dev),
    )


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
    device = module_device(encoder)
    total = 0.0
    steps = 0
    mu_bank = torch.tensor(mu_codes, dtype=torch.float32, device=device)
    sig_bank = torch.tensor(sigma_codes, dtype=torch.float32, device=device)
    for start in range(0, len(episodes), batch_episodes):
        batch = episodes[start : start + batch_episodes]
        flat_tokens, _, _ = _pad_episode_tokens(batch, device=device)
        roles = torch.tensor(np.stack([ep["roles"] for ep in batch]), dtype=torch.long, device=device)
        nouns = torch.tensor([ep["noun"] for ep in batch], dtype=torch.long, device=device)
        batch_n = len(batch)
        n_steps = N_CLAUSES
        latent = encoder(flat_tokens).view(batch_n, n_steps, -1)
        mu = latent[:, :, :D_MU]
        sigma = latent[:, :, D_MU:]
        mu_n = mu / mu.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        noun_labels = nouns[:, None].expand(batch_n, n_steps).reshape(-1)
        role_labels = roles[:, :n_steps].reshape(-1)
        loss = _infonce(mu_n.reshape(batch_n * n_steps, -1), noun_labels)
        loss = loss + _infonce(sigma.reshape(batch_n * n_steps, -1), role_labels)
        loss = loss + COMMIT * _mse(_noise(mu_n), mu_bank[nouns][:, None, :].expand_as(mu_n))
        loss = loss + COMMIT * _mse(_basin_noise(sigma), sig_bank[roles[:, :n_steps]])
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
            feats = _batch_features(plane.detach(), latent[:, :, D_MU : D_MU + 2], step)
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
        total += float(loss.detach().cpu())
        steps += 1
    return total / max(steps, 1)


def train_causal(
    peer: CausalTransformer,
    episodes: list[dict],
    optimizer: torch.optim.Optimizer,
    batch_episodes: int,
) -> float:
    peer.train()
    device = module_device(peer)
    total = 0.0
    steps = 0
    for start in range(0, len(episodes), batch_episodes):
        batch = episodes[start : start + batch_episodes]
        tokens, ends = _flatten_episode(batch, device=device)
        roles = torch.tensor(np.stack([ep["roles"] for ep in batch]), dtype=torch.long, device=device)
        logits = peer(tokens, ends)
        loss = nn.functional.cross_entropy(logits.reshape(-1, N_SLOTS), roles[:, 1:].reshape(-1))
        if not torch.isfinite(loss):
            raise RuntimeError("nonfinite loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        _zero_held(peer)
        nn.utils.clip_grad_norm_(peer.parameters(), 5.0)
        optimizer.step()
        total += float(loss.detach().cpu())
        steps += 1
    return total / max(steps, 1)


def _as_token_batch(tokens: np.ndarray | list[np.ndarray]) -> np.ndarray:
    if isinstance(tokens, list):
        return pad_batch([np.asarray(row, dtype=np.int64) for row in tokens])
    array = np.asarray(tokens)
    if array.dtype == object:
        return pad_batch([np.asarray(row, dtype=np.int64) for row in array.tolist()])
    if array.ndim == 1:
        return array.reshape(1, -1)
    return array


@torch.no_grad()
def embed_unfactored(encoder: UnfactoredEncoder, tokens: np.ndarray | list[np.ndarray]) -> np.ndarray:
    encoder.eval()
    device = module_device(encoder)
    return encoder(torch.tensor(_as_token_batch(tokens), dtype=torch.long, device=device)).detach().cpu().numpy()


@torch.no_grad()
def rollout_unfactored(encoder: UnfactoredEncoder, delta: SlotDelta, episodes: list[dict]) -> dict[str, np.ndarray]:
    encoder.eval()
    delta.eval()
    device = module_device(encoder)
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
                device=device,
            )
            pred = latent[step] + delta(feat).detach().cpu().numpy()[0]
            emit[step] = pred
            if step + 1 < N_CLAUSES:
                state = write_map(
                    state,
                    latent[step, D_MU : D_MU + 2],
                    latent[step + 1, D_MU : D_MU + 2],
                    0.0,
                )
        mu_raw = latent[:, :D_MU]
        mu = mu_raw / np.maximum(np.linalg.norm(mu_raw, axis=1, keepdims=True), 1e-8)
        mus.append(mu)
        planes.append(latent[:, D_MU : D_MU + 2])
        emissions.append(emit[:, D_MU : D_MU + 2])
    return {
        "mu": np.stack(mus),
        "plane": np.stack(planes),
        "emission": np.stack(emissions),
    }


@torch.no_grad()
def rollout_causal(peer: CausalTransformer, episodes: list[dict]) -> dict[str, np.ndarray]:
    peer.eval()
    device = module_device(peer)
    probs = []
    preds = []
    logits_all = []
    for start in range(0, len(episodes), 64):
        batch = episodes[start : start + 64]
        tokens, ends = _flatten_episode(batch, device=device)
        logits = peer(tokens, ends)
        prob = torch.softmax(logits, dim=-1)
        probs.append(prob.detach().cpu().numpy())
        preds.append(torch.argmax(prob, dim=-1).detach().cpu().numpy())
        logits_all.append(logits.detach().cpu().numpy())
    return {
        "prob": np.concatenate(probs),
        "pred": np.concatenate(preds),
        "logits": np.concatenate(logits_all),
    }


def embedding_unchanged(module: nn.Module, snapshot: torch.Tensor) -> bool:
    rows = held_token_ids()
    delta = (module.emb.weight.detach()[rows] - snapshot[rows]).abs().max().item()
    return bool(delta < 1e-8)


def future_stable_unfactored(encoder: UnfactoredEncoder, delta: SlotDelta, episode: dict) -> bool:
    base = rollout_unfactored(encoder, delta, [episode])["emission"][0]
    tokens = [np.asarray(row).copy() for row in episode["tokens"]]
    tokens[-1] = tokens[0].copy()
    clone = dict(episode)
    clone["tokens"] = tokens
    alt = rollout_unfactored(encoder, delta, [clone])["emission"][0]
    return bool(np.max(np.abs(base[:-1] - alt[:-1])) < 1e-6)
