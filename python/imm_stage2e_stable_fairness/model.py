"""Stage-2c knockouts K3/K4 from the Coupled TwoView stack (PR #82).

Keeps Stage 1e SplitTrunk, (h, S) stream, slot-delta, 48-epoch joint budget
(τ ≈ 0.0975), 0.2 init, tied unit-norm embeddings, and the calibrated PR #68
scorer path. Arms knock out Coupled crutches one at a time:

- K1-NoCuratedNeg: μ∅ on empty/pad-only only; keep coupled two-view OOV,
  direct role CE, frozen QR M.
- K2-NoOracleOOV: no syn OOV / two-view / subject_idx; keep curated μ∅,
  direct role CE, frozen QR M.
- K5-NoCrutches: empty/pad μ∅; no syn OOV/subject_idx; no current-clause
  role CE / GT σ-ring; next-clause 16-way role CE steps 1–3; free learned
  unit-norm prototypes instead of frozen QR M.

Nothing is snapped. No apply_law / rebuild / snap on train/rollout.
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
    ADJ0,
    D_MODEL,
    D_MU,
    D_SIGMA,
    MAX_LEN,
    N_ADJ,
    N_CLAUSES,
    N_SLOTS,
    N_TRAIN_NOUNS,
    PAD,
    TRAIN_TEMPLATES,
    VOCAB,
    draw_clause_length,
    draw_prefix_len,
    held_token_ids,
    noun_id,
    pad_batch,
    render,
    render_expletive,
    render_subjectless_train,
)
from imm_stage2e_stable_fairness.thought import empty_map, thought_features, write_map

torch.set_num_threads(1)

FF = 160
N_HEAD = 4
NOISE_STD = 0.05
INFO_TEMP = 0.2
COMMIT = 0.25
EMB_STD = 0.2
OTHER_STD = 0.02
BASIN_TAU = float(0.5 * np.sin(np.pi / float(N_SLOTS)))
N_NULL = 1
N_SEEN_NULL = N_TRAIN_NOUNS + N_NULL

_DEVICE = torch.device("cpu")
_DEVICE_NAME = "cpu"


def get_device() -> torch.device:
    return _DEVICE


def get_device_name() -> str:
    return str(_DEVICE_NAME)


def set_device(device: str | torch.device = "cpu") -> torch.device:
    """Select compute device. Use cuda:0 for the RTX 5070 when visible."""
    global _DEVICE, _DEVICE_NAME
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    dev = torch.device(device)
    if dev.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("cuda requested but not available")
        # Bind name before any kernels so logs stay honest.
        _DEVICE_NAME = str(torch.cuda.get_device_name(dev))
        torch.cuda.set_device(dev)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)
    else:
        _DEVICE_NAME = "cpu"
    _DEVICE = dev
    return _DEVICE


def device_report() -> dict:
    """Exact GPU / CUDA / torch pins for preregister and numbers JSON."""
    report = {
        "device": str(_DEVICE),
        "gpu_name": str(_DEVICE_NAME),
        "torch": torch.__version__,
        "cuda_version": str(torch.version.cuda) if torch.version.cuda else None,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
    }
    if _DEVICE.type == "cuda" and torch.cuda.is_available():
        report["cuda_device_index"] = int(_DEVICE.index or 0)
        report["gpu_name"] = str(torch.cuda.get_device_name(_DEVICE))
    return report


def module_device(module: nn.Module) -> torch.device:
    try:
        return next(module.parameters()).device
    except StopIteration:
        return get_device()


def _t(data, dtype=None) -> torch.Tensor:
    if dtype is None:
        return torch.tensor(data, device=_DEVICE)
    return torch.tensor(data, dtype=dtype, device=_DEVICE)



def cabinets_with_null(seed: int) -> np.ndarray:
    """24 train cabinets plus one Null Sink μ_∅. Leaves 23 orthogonal dims empty."""
    rng = np.random.default_rng(int(seed))
    draw = rng.normal(size=(D_MU, N_SEEN_NULL))
    q, _ = np.linalg.qr(draw)
    return np.ascontiguousarray(q[:, :N_SEEN_NULL].T, dtype=np.float64)


def null_sink_row(mu_bank: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
    return mu_bank[-1]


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
    """Mean-pool over sequence. PAD positions (pad_mask True) are ignored."""
    if pad_mask is None:
        return hidden.mean(dim=1)
    valid = (~pad_mask).to(dtype=hidden.dtype).unsqueeze(-1)
    summed = (hidden * valid).sum(dim=1)
    denom = valid.sum(dim=1).clamp_min(1.0)
    return summed / denom


class Trunk(nn.Module):
    """One transformer block. Mean-pooled with PAD ignored. No shared sibling weights."""

    def __init__(self) -> None:
        super().__init__()
        self.wq = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.wk = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.wv = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.wo = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.ff1 = nn.Linear(D_MODEL, FF, bias=False)
        self.ff2 = nn.Linear(FF, D_MODEL, bias=False)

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


class SplitTrunkEncoder(nn.Module):
    """Disjoint μ and σ trunks. Zero shared trunk weights. pos emb width MAX_LEN."""

    def __init__(self, pos_free: bool) -> None:
        super().__init__()
        self.pos_free = bool(pos_free)
        self.emb = nn.Embedding(VOCAB, D_MODEL, padding_idx=PAD)
        self.pos = nn.Embedding(MAX_LEN, D_MODEL)
        self.mu_trunk = Trunk()
        self.sigma_trunk = Trunk()
        self.w_mu = nn.Linear(D_MODEL, D_MU, bias=False)
        self.w_sigma = nn.Linear(D_MODEL, D_SIGMA, bias=False)
        _init_named(self)
        bind_row_norm(self)
        assert_disjoint_trunks(self)

    def forward(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns unit μ, σ, and the pre-norm μ vector (for residual energy)."""
        pad_mask = tokens.eq(PAD)
        positions = torch.arange(tokens.shape[1], device=tokens.device).clamp(max=MAX_LEN - 1)
        emb = self.emb(tokens)
        pos = self.pos(positions)
        if self.pos_free:
            mu_in = emb
        else:
            mu_in = emb + pos
        sigma_in = emb + pos
        mu_lat = self.mu_trunk(mu_in, pad_mask)
        sigma_lat = self.sigma_trunk(sigma_in, pad_mask)
        mu_raw = self.w_mu(mu_lat)
        mu = mu_raw / mu_raw.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        sigma = self.w_sigma(sigma_lat)
        return mu, sigma, mu_raw


class UnfactoredEncoder(nn.Module):
    """Same block as a single trunk. One ambient map, no unit constraint."""

    def __init__(self) -> None:
        super().__init__()
        self.emb = nn.Embedding(VOCAB, D_MODEL, padding_idx=PAD)
        self.pos = nn.Embedding(MAX_LEN, D_MODEL)
        self.trunk = Trunk()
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


class FreePrototypeBank(nn.Module):
    """K4: free learned unit-norm prototypes (24, d_mu) + frozen curated μ∅.

    No ortho / QR lock. L2-norm each forward. Two-view projects against
    span(M_learned, μ∅).
    """

    def __init__(self, n_train: int = N_TRAIN_NOUNS, dim: int = D_MU, seed: int = 0) -> None:
        super().__init__()
        bank = cabinets_with_null(int(seed))
        if bank.shape[0] != N_SEEN_NULL:
            raise RuntimeError(f"expected {N_SEEN_NULL} curated rows, got {bank.shape}")
        self.raw = nn.Parameter(torch.tensor(bank[: int(n_train)], dtype=torch.float32))
        self.register_buffer("null_row", torch.tensor(bank[-1:], dtype=torch.float32), persistent=True)
        self._renorm()

    def _renorm(self) -> None:
        with torch.no_grad():
            norms = self.raw.norm(dim=1, keepdim=True).clamp_min(1e-8)
            self.raw.copy_(self.raw / norms)

    def forward(self) -> torch.Tensor:
        m = self.raw / self.raw.norm(dim=1, keepdim=True).clamp_min(1e-8)
        null = self.null_row / self.null_row.norm(dim=1, keepdim=True).clamp_min(1e-8)
        return torch.cat([m, null], dim=0)

    def learned_only(self) -> torch.Tensor:
        return self.raw / self.raw.norm(dim=1, keepdim=True).clamp_min(1e-8)

    def snapshot(self) -> torch.Tensor:
        return self.forward().detach()

    def gram_report(self) -> dict:
        m = self.learned_only().detach()
        gram = m @ m.T
        eye = torch.eye(gram.shape[0], device=gram.device, dtype=gram.dtype)
        off = gram - eye
        mask = ~torch.eye(gram.shape[0], dtype=torch.bool, device=gram.device)
        off_vals = off[mask].abs()
        # Effective rank via singular values of M_learned
        s = torch.linalg.svdvals(m)
        thresh = float(s.max()) * 1e-6
        eff_rank = int((s > thresh).sum().item())
        return {
            "n_learned": int(m.shape[0]),
            "offdiag_abs_cos_mean": float(off_vals.mean().item()) if off_vals.numel() else 0.0,
            "offdiag_abs_cos_max": float(off_vals.max().item()) if off_vals.numel() else 0.0,
            "effective_rank": eff_rank,
            "singular_min": float(s.min().item()),
            "singular_max": float(s.max().item()),
        }


class NextRoleHead(nn.Module):
    """Bias-free linear 16-way next-role head over the σ-plane (K3)."""

    def __init__(self, in_dim: int = 2, n_roles: int = N_SLOTS) -> None:
        super().__init__()
        self.proj = nn.Linear(int(in_dim), int(n_roles), bias=False)
        _init_matrix(self.proj.weight, OTHER_STD)

    def forward(self, plane: torch.Tensor) -> torch.Tensor:
        return self.proj(plane)


# Arms that must never read subject_indices during training.
_NO_SUBJECT_IDX_ARMS = frozenset()


def arm_allows_subject_idx(arm: str) -> bool:
    """K3/K4 both keep subject_idx (curated μ∅ + coupled two-view)."""
    return str(arm) not in _NO_SUBJECT_IDX_ARMS


def assert_disjoint_trunks(encoder: SplitTrunkEncoder) -> None:
    mu_ids = {id(param) for name, param in encoder.named_parameters() if "mu_trunk" in name or name == "w_mu.weight"}
    sigma_ids = {
        id(param) for name, param in encoder.named_parameters() if "sigma_trunk" in name or name == "w_sigma.weight"
    }
    if not mu_ids:
        raise RuntimeError("mu trunk params missing")
    if not sigma_ids:
        raise RuntimeError("sigma trunk params missing")
    if mu_ids & sigma_ids:
        raise RuntimeError("shared mu/sigma trunk weights")
    emb_ids = {id(param) for name, param in encoder.named_parameters() if name.startswith("emb.") or name.startswith("pos.")}
    if mu_ids & emb_ids or sigma_ids & emb_ids:
        raise RuntimeError("trunk weights aliased with emb/pos")


def architecture_audit(encoder: SplitTrunkEncoder) -> list[str]:
    failures: list[str] = []
    try:
        assert_disjoint_trunks(encoder)
    except RuntimeError as exc:
        failures.append(str(exc))
    return failures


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


def _label_r2(latent: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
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
    return _label_r2(mu, roles), _label_r2(sigma, nouns), _uniformity(mu, nouns)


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
    return _t(np.stack(rows), dtype=torch.float32)


def _isometry(encoder: SplitTrunkEncoder) -> torch.Tensor:
    weight = encoder.w_mu.weight
    gram = weight @ weight.transpose(0, 1)
    eye = torch.eye(gram.shape[0], dtype=gram.dtype, device=gram.device)
    return (gram - eye).pow(2).sum()


def _pad_episode_tokens(batch: list[dict]) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    """Pad variable-length clause lists into (B*S, L). Also return flat subject indices."""
    clauses: list[np.ndarray] = []
    subjects: list[int] = []
    for ep in batch:
        tokens = ep["tokens"]
        subj = ep.get("subject_indices")
        for step in range(N_CLAUSES):
            clauses.append(np.asarray(tokens[step], dtype=np.int64))
            if subj is not None:
                subjects.append(int(subj[step]))
            else:
                subjects.append(0)
    padded = pad_batch(clauses)
    return _t(padded, dtype=torch.long), _t(subjects, dtype=torch.long), subjects


def _encode_clause_list(encoder: SplitTrunkEncoder, clauses: list[np.ndarray]) -> torch.Tensor:
    padded = _t(pad_batch(clauses), dtype=torch.long)
    mu, _sigma, _raw = encoder(padded)
    return mu


def _mu_from_hidden(encoder: SplitTrunkEncoder, hidden: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
    mu_raw = encoder.w_mu(encoder.mu_trunk(hidden, pad_mask))
    return mu_raw / mu_raw.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def _pad_only_null_commit(
    encoder: SplitTrunkEncoder,
    n: int,
    length: int,
    null_target: torch.Tensor,
    null_commit: float,
) -> torch.Tensor:
    """Commit empty/pad-only clauses onto μ_∅ (K1 / K5). No curated negatives."""
    device = module_device(encoder)
    pad_only = torch.zeros((int(n), int(length)), dtype=torch.long, device=device)
    mu_pad, _s, _r = encoder(pad_only)
    target = null_target.view(1, -1).expand(int(n), -1)
    return float(null_commit) * _mse(_noise(mu_pad), target)


def _curated_null_commit_no_subject_idx(
    encoder: SplitTrunkEncoder,
    n: int,
    null_target: torch.Tensor,
    null_commit: float,
) -> torch.Tensor:
    """Curated μ∅ without reading batch subject_indices (K2).

    Subjectless + expletive + independently rendered adj-spike clauses.
    Never indexes into the train batch's subject_idx column.
    """
    subjectless = [
        render_subjectless_train(
            int(TRAIN_TEMPLATES[i % len(TRAIN_TEMPLATES)]),
            int(i % N_ADJ),
            int((i * 3) % N_ADJ),
            int(i),
        )
        for i in range(n)
    ]
    expletive = [
        render_expletive(
            int(TRAIN_TEMPLATES[i % len(TRAIN_TEMPLATES)]),
            int(i % N_ADJ),
            int(i),
            held_modifiers=False,
        )
        for i in range(n)
    ]
    # Adj-only spikes: reuse subjectless renders and overwrite the subject token
    # using each clause's own subject_index from the *rendered* negative, not
    # from the training batch's subject_indices.
    adj_clauses = []
    for i, row in enumerate(subjectless):
        tokens = np.asarray(row["tokens"], dtype=np.int64).copy()
        subj = int(row["subject_index"])
        tokens[subj] = int(ADJ0 + (i % N_ADJ))
        adj_clauses.append(tokens)
    mu_subj = _encode_clause_list(encoder, subjectless)
    mu_expl = _encode_clause_list(encoder, expletive)
    mu_adj = _encode_clause_list(encoder, adj_clauses)
    target = null_target.view(1, -1).expand(int(n), -1)
    loss = (
        _mse(_noise(mu_subj), target)
        + _mse(_noise(mu_expl), target)
        + _mse(_noise(mu_adj), target)
    ) / 3.0
    return float(null_commit) * loss


def _null_commit_loss(
    encoder: SplitTrunkEncoder,
    flat_tokens: torch.Tensor,
    subject_indices: torch.Tensor,
    null_target: torch.Tensor,
    null_commit: float,
) -> torch.Tensor:
    """Commit subjectless, expletive, and adj-only clauses onto μ_∅ (Coupled)."""
    n = int(flat_tokens.shape[0])
    subjectless = [
        render_subjectless_train(
            int(TRAIN_TEMPLATES[i % len(TRAIN_TEMPLATES)]),
            int(i % N_ADJ),
            int((i * 3) % N_ADJ),
            int(i),
        )
        for i in range(n)
    ]
    expletive = [
        render_expletive(
            int(TRAIN_TEMPLATES[i % len(TRAIN_TEMPLATES)]),
            int(i % N_ADJ),
            int(i),
            held_modifiers=False,
        )
        for i in range(n)
    ]
    mu_subj = _encode_clause_list(encoder, subjectless)
    mu_expl = _encode_clause_list(encoder, expletive)
    adj_tokens = flat_tokens.clone()
    rows = torch.arange(n, device=flat_tokens.device)
    safe_subj = subject_indices.clamp(min=0, max=flat_tokens.shape[1] - 1)
    adj_ids = torch.tensor(
        [ADJ0 + int(i % N_ADJ) for i in range(n)],
        dtype=torch.long,
        device=flat_tokens.device,
    )
    adj_tokens[rows, safe_subj] = adj_ids
    mu_adj, _s, _r = encoder(adj_tokens)
    target = null_target.view(1, -1).expand(n, -1)
    loss = (
        _mse(_noise(mu_subj), target)
        + _mse(_noise(mu_expl), target)
        + _mse(_noise(mu_adj), target)
    ) / 3.0
    return float(null_commit) * loss


def _synthetic_oov_parts(
    encoder: SplitTrunkEncoder,
    flat_tokens: torch.Tensor,
    subject_indices: torch.Tensor,
    m_all: torch.Tensor,
    n_syn: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """OOV complement projection + distinct-ID InfoNCE + uniformity on synthetic μ."""
    if int(n_syn) <= 0:
        zero = flat_tokens.sum() * 0.0
        return zero, zero, zero
    take = min(int(n_syn), int(flat_tokens.shape[0]))
    flat = flat_tokens[:take].clone()
    subj = subject_indices[:take].clamp(min=0, max=flat.shape[1] - 1)
    positions = torch.arange(flat.shape[1], device=flat.device).clamp(max=MAX_LEN - 1)
    emb = encoder.emb(flat)
    pos = encoder.pos(positions)
    syn = torch.randn(take, D_MODEL, device=flat.device)
    syn = syn / syn.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    syn = syn * float(encoder.row_radius)
    emb = emb.clone()
    rows = torch.arange(take, device=flat.device)
    emb[rows, subj, :] = syn
    pad_mask = flat.eq(PAD)
    if encoder.pos_free:
        hidden = emb
    else:
        hidden = emb + pos
    mu = _mu_from_hidden(encoder, hidden, pad_mask)
    proj = (mu @ m_all.transpose(0, 1)).pow(2).sum(dim=-1).mean()
    syn_ids = torch.arange(take, device=flat.device, dtype=torch.long)
    infonce = _infonce(mu, syn_ids)
    uniform = _uniformity(mu, syn_ids)
    return proj, infonce, uniform


def _draw_train_context(seed_key: int, regime: str = "random_distractor") -> dict:
    """One train-vocab context; varies template / prefix / adjectives / distractor."""
    rng = np.random.default_rng(int(seed_key) % (2**32 - 1))
    template = int(TRAIN_TEMPLATES[int(rng.integers(0, len(TRAIN_TEMPLATES)))])
    role = int(rng.integers(0, N_SLOTS))
    adj_a = int(rng.integers(0, N_ADJ))
    adj_b = int(rng.integers(0, N_ADJ))
    distractor = int(rng.integers(0, N_TRAIN_NOUNS))
    length = draw_clause_length(rng)
    prefix_len = draw_prefix_len(rng, length)
    # Placeholder noun 0 is overwritten by the synthetic subject embedding.
    return render(
        0,
        role,
        template,
        adj_a,
        adj_b,
        distractor,
        regime=str(regime),
        rng=rng,
        length=length,
        prefix_len=prefix_len,
    )


def _encode_syn_subjects(
    encoder: SplitTrunkEncoder,
    clauses: list[dict],
    syn: torch.Tensor,
    *,
    detach_context: bool = False,
) -> torch.Tensor:
    """Encode clauses with synthetic subject embeddings injected at subject_index.

    When detach_context is True (2b-TwoViewDetached), non-subject context
    embeddings and positional embeddings are detached before the μ trunk so the
    synthetic-OOV / two-view loss cannot write into shared encoder.emb / encoder.pos.
    The injected syn vector and μ trunk / w_mu still receive gradient.
    """
    tokens = pad_batch([np.asarray(row["tokens"], dtype=np.int64) for row in clauses])
    flat = torch.tensor(tokens, dtype=torch.long, device=syn.device)
    subj = torch.tensor(
        [int(row["subject_index"]) for row in clauses],
        dtype=torch.long,
        device=syn.device,
    ).clamp(min=0, max=flat.shape[1] - 1)
    positions = torch.arange(flat.shape[1], device=flat.device).clamp(max=MAX_LEN - 1)
    if detach_context:
        emb = encoder.emb(flat).detach().clone()
    else:
        emb = encoder.emb(flat).clone()
    rows = torch.arange(flat.shape[0], device=flat.device)
    emb[rows, subj, :] = syn
    pad_mask = flat.eq(PAD)
    if detach_context:
        pos = encoder.pos(positions).detach()
    else:
        pos = encoder.pos(positions)
    if encoder.pos_free:
        hidden = emb
    else:
        hidden = emb + pos
    return _mu_from_hidden(encoder, hidden, pad_mask)


def _synthetic_oov_twoview_parts(
    encoder: SplitTrunkEncoder,
    flat_tokens: torch.Tensor,
    m_all: torch.Tensor,
    n_syn: int,
    *,
    detach_context: bool = False,
    context_regime: str = "random_distractor",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Two-view Outlier: orthogonal push + InfoNCE + uniformity + positive pull.

    For each synthetic OOV, render two different train contexts (template /
    prefix / adjectives / distractor), inject the same synthetic subject, and
    pull μ_v1 toward μ_v2 with (1 − cos). Inter-OOV repulsion and complement
    projection stay. Does not touch μ_∅ or Gate C residual locking.
    """
    if int(n_syn) <= 0:
        zero = flat_tokens.sum() * 0.0
        return zero, zero, zero, zero
    take = int(n_syn)
    syn = torch.randn(take, D_MODEL, device=flat_tokens.device)
    syn = syn / syn.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    syn = syn * float(encoder.row_radius)
    # Derive context seeds from current RNG draw so torch.manual_seed still
    # governs the whole arm, without depending on batch token values.
    # CPU randint avoids a CUDA .item() sync in the train loop.
    base = int(torch.randint(0, 2**31 - 1, (1,), device="cpu").item())
    view1: list[dict] = []
    view2: list[dict] = []
    for index in range(take):
        left = _draw_train_context(base + 2 * index, regime=context_regime)
        right = _draw_train_context(base + 2 * index + 1, regime=context_regime)
        tries = 0
        while (
            int(left["template"]) == int(right["template"])
            and int(left["prefix_len"]) == int(right["prefix_len"])
            and int(left["adj_a"]) == int(right["adj_a"])
            and int(left["adj_b"]) == int(right["adj_b"])
            and int(left["distractor"]) == int(right["distractor"])
            and tries < 8
        ):
            tries += 1
            right = _draw_train_context(base + 2 * index + 1 + 97 * tries, regime=context_regime)
        view1.append(left)
        view2.append(right)
    mu1 = _encode_syn_subjects(encoder, view1, syn, detach_context=detach_context)
    mu2 = _encode_syn_subjects(encoder, view2, syn, detach_context=detach_context)
    cos = (mu1 * mu2).sum(dim=-1).clamp(-1.0, 1.0)
    pull = (1.0 - cos).mean()
    proj = 0.5 * (
        (mu1 @ m_all.transpose(0, 1)).pow(2).sum(dim=-1).mean()
        + (mu2 @ m_all.transpose(0, 1)).pow(2).sum(dim=-1).mean()
    )
    stacked = torch.cat([mu1, mu2], dim=0)
    syn_ids = torch.cat(
        [
            torch.arange(take, device=flat_tokens.device, dtype=torch.long),
            torch.arange(take, device=flat_tokens.device, dtype=torch.long),
        ],
        dim=0,
    )
    infonce = _infonce(stacked, syn_ids)
    uniform = _uniformity(stacked, syn_ids)
    return proj, infonce, uniform, pull


def factored_parts(
    encoder: SplitTrunkEncoder,
    delta: SlotDelta,
    batch: list[dict],
    mu_bank: torch.Tensor,
    sig_bank: torch.Tensor,
    thought: bool,
    *,
    null_commit: float = COMMIT,
    synthetic_oov: bool = False,
    synthetic_oov_per_batch: int = 0,
    synthetic_oov_weight: float = 0.0,
    oov_infonce_weight: float = 0.0,
    oov_uniformity_weight: float = 0.0,
    two_view_oov: bool = False,
    oov_twoview_weight: float = 0.0,
    detach_context: bool = False,
    context_regime: str = "random_distractor",
    knockout: str = "k3_no_direct_role_sup",
    role_head: NextRoleHead | None = None,
    allow_subject_idx: bool | None = None,
) -> dict[str, torch.Tensor]:
    """Knockout-aware Coupled parts for K3/K4.

    K3 zeros current-clause role CE / GT σ-ring and trains next-clause CE.
    K4 keeps direct role CE and learns free unit-norm M prototypes.
    """
    arm = str(knockout)
    if allow_subject_idx is None:
        allow_subject_idx = arm_allows_subject_idx(arm)
    if not allow_subject_idx:
        raise RuntimeError(f"{arm} must allow subject_idx")
    flat_tokens, subject_indices, _ = _pad_episode_tokens(batch)
    roles = _t(np.stack([ep["roles"] for ep in batch]), dtype=torch.long)
    nouns = _t([ep["noun"] for ep in batch], dtype=torch.long)
    batch_n = len(batch)
    steps = N_CLAUSES
    mu, sigma, mu_raw = encoder(flat_tokens)
    mu = mu.view(batch_n, steps, -1)
    sigma = sigma.view(batch_n, steps, -1)
    mu_raw = mu_raw.view(batch_n, steps, -1)
    flat_mu = mu.reshape(batch_n * steps, -1)
    flat_sigma = sigma.reshape(batch_n * steps, -1)
    flat_raw = mu_raw.reshape(batch_n * steps, -1)
    noun_labels = nouns[:, None].expand(batch_n, steps).reshape(-1)
    role_labels = roles[:, :steps].reshape(-1)
    mu_target = mu_bank[nouns]
    null_target = mu_bank[-1]
    sig_target = sig_bank[roles[:, :steps]]
    plane = sigma[:, :, :2]
    target_plane = sig_bank[roles[:, 1:]][:, :, :2]
    infonce_mu = _infonce(flat_mu, noun_labels)
    zero = flat_mu.sum() * 0.0
    # K3: zero current-clause role CE / GT σ-ring. K4: keep direct role CE.
    if arm == "k3_no_direct_role_sup":
        infonce_sigma = zero
        commit_sigma = zero
    elif arm == "k4_no_fixed_ortho_m":
        infonce_sigma = _infonce(flat_sigma, role_labels)
        commit_sigma = COMMIT * _mse(_basin_noise(sigma), sig_target)
    else:
        raise ValueError(arm)
    commit_mu = COMMIT * _mse(_noise(mu), mu_target[:, None, :].expand_as(mu))
    # Both arms keep curated μ∅ (subject_idx path).
    commit_null = _null_commit_loss(
        encoder,
        flat_tokens,
        subject_indices,
        null_target,
        null_commit,
    )
    isometry = _isometry(encoder)
    oov_twoview = zero
    # Both arms keep coupled two-view OOV against span(M, μ∅).
    if synthetic_oov and two_view_oov:
        proj, oov_nce, oov_unif, pull = _synthetic_oov_twoview_parts(
            encoder,
            flat_tokens,
            mu_bank,
            int(synthetic_oov_per_batch),
            detach_context=bool(detach_context),
            context_regime=str(context_regime),
        )
        oov = float(synthetic_oov_weight) * proj
        oov_infonce = float(oov_infonce_weight) * oov_nce
        oov_uniformity = float(oov_uniformity_weight) * oov_unif
        oov_twoview = float(oov_twoview_weight) * pull
    else:
        oov = zero
        oov_infonce = zero
        oov_uniformity = zero
    cross_role, cross_noun, uniform = _content(flat_mu, flat_sigma, noun_labels, role_labels)
    delta_loss = plane.sum() * 0.0
    next_role_ce = zero
    if arm == "k3_no_direct_role_sup":
        # Same signal as Causal TF: 16-way CE on next roles at steps 1–3.
        if role_head is None:
            raise RuntimeError("k3_no_direct_role_sup requires role_head")
        next_targets = roles[:, 1:steps]  # roles at steps 1,2,3
        ce_terms = []
        for step in range(steps - 1):  # emit at steps 0,1,2 → roles 1,2,3
            feats = _batch_features(plane[:, step, :].detach(), plane, step, thought)
            pred = plane[:, step, :] + delta(torch.cat([_noise(plane[:, step, :]), feats], dim=-1))
            logits = role_head(pred)
            ce_terms.append(nn.functional.cross_entropy(logits, next_targets[:, step]))
        next_role_ce = sum(ce_terms) / float(len(ce_terms))
        # No GT σ-ring delta MSE under K3.
    else:
        for step in range(steps):
            feats = _batch_features(plane[:, step, :].detach(), plane, step, thought)
            pred = plane[:, step, :] + delta(torch.cat([_noise(plane[:, step, :]), feats], dim=-1))
            delta_loss = delta_loss + _mse(pred, target_plane[:, step, :])
    energy = flat_raw.pow(2).sum(dim=-1).mean()
    return {
        "infonce_mu": infonce_mu,
        "infonce_sigma": infonce_sigma,
        "commit_mu": commit_mu,
        "commit_sigma": commit_sigma,
        "commit_null": commit_null,
        "isometry": isometry,
        "synthetic_oov": oov,
        "oov_infonce": oov_infonce,
        "oov_uniformity": oov_uniformity,
        "oov_twoview": oov_twoview,
        "delta": delta_loss,
        "next_role_ce": next_role_ce,
        "cross_role": cross_role,
        "cross_noun": cross_noun,
        "uniformity": uniform,
        "energy": energy,
    }


def _factored_loss(
    encoder: SplitTrunkEncoder,
    delta: SlotDelta,
    batch: list[dict],
    mu_bank: torch.Tensor,
    sig_bank: torch.Tensor,
    thought: bool,
    cross_weight: float,
    unif_weight: float,
    isometry_weight: float,
    null_commit: float,
    synthetic_oov: bool,
    synthetic_oov_per_batch: int,
    synthetic_oov_weight: float,
    oov_infonce_weight: float,
    oov_uniformity_weight: float,
    two_view_oov: bool = False,
    oov_twoview_weight: float = 0.0,
    detach_context: bool = False,
    context_regime: str = "random_distractor",
    knockout: str = "k3_no_direct_role_sup",
    role_head: NextRoleHead | None = None,
) -> torch.Tensor:
    parts = factored_parts(
        encoder,
        delta,
        batch,
        mu_bank,
        sig_bank,
        thought,
        null_commit=null_commit,
        synthetic_oov=synthetic_oov,
        synthetic_oov_per_batch=synthetic_oov_per_batch,
        synthetic_oov_weight=synthetic_oov_weight,
        oov_infonce_weight=oov_infonce_weight,
        oov_uniformity_weight=oov_uniformity_weight,
        two_view_oov=two_view_oov,
        oov_twoview_weight=oov_twoview_weight,
        detach_context=detach_context,
        context_regime=context_regime,
        knockout=knockout,
        role_head=role_head,
    )
    loss = (
        parts["infonce_mu"]
        + parts["infonce_sigma"]
        + parts["commit_mu"]
        + parts["commit_sigma"]
        + parts["commit_null"]
        + parts["delta"]
        + parts["next_role_ce"]
        + parts["synthetic_oov"]
        + parts["oov_infonce"]
        + parts["oov_uniformity"]
        + float(cross_weight) * (parts["cross_role"] + parts["cross_noun"])
        + float(unif_weight) * parts["uniformity"]
        + float(isometry_weight) * parts["isometry"]
    )
    if two_view_oov and str(knockout) in {"k3_no_direct_role_sup", "k4_no_fixed_ortho_m"}:
        loss = loss + parts["oov_twoview"]
    return loss


def _batch_dicts_from_tensors(
    tokens: torch.Tensor,
    roles: torch.Tensor,
    nouns: torch.Tensor,
    subject_indices: torch.Tensor | None,
    allow_subject_idx: bool,
) -> list[dict]:
    """Rebuild minimal episode dicts from a cached GPU slice (CPU lists for pad path)."""
    # Move once per microbatch for the Python pad path; labels stay on GPU via
    # factored_parts re-tensorizing — keep CPU numpy for pad_batch compatibility.
    tok_np = tokens.detach().cpu().numpy()
    roles_np = roles.detach().cpu().numpy()
    nouns_np = nouns.detach().cpu().numpy()
    subj_np = None
    if allow_subject_idx and subject_indices is not None:
        subj_np = subject_indices.detach().cpu().numpy()
    out: list[dict] = []
    for i in range(tok_np.shape[0]):
        ep = {
            "tokens": [tok_np[i, s] for s in range(N_CLAUSES)],
            "roles": roles_np[i],
            "noun": int(nouns_np[i]),
        }
        if subj_np is not None:
            ep["subject_indices"] = subj_np[i]
        out.append(ep)
    return out


def train_factored(
    encoder: SplitTrunkEncoder,
    delta: SlotDelta,
    episodes: list[dict],
    mu_codes: np.ndarray,
    sigma_codes: np.ndarray,
    optimizer: torch.optim.Optimizer,
    thought: bool,
    batch_episodes: int,
    cross_weight: float,
    unif_weight: float,
    *,
    isometry_weight: float = 0.05,
    null_commit: float = COMMIT,
    synthetic_oov: bool = False,
    synthetic_oov_per_batch: int = 0,
    synthetic_oov_weight: float = 0.0,
    oov_infonce_weight: float = 0.0,
    oov_uniformity_weight: float = 0.0,
    two_view_oov: bool = False,
    oov_twoview_weight: float = 0.0,
    detach_context: bool = False,
    context_regime: str = "random_distractor",
    knockout: str = "k3_no_direct_role_sup",
    role_head: NextRoleHead | None = None,
    free_mu: FreePrototypeBank | None = None,
) -> float:
    encoder.train()
    delta.train()
    if role_head is not None:
        role_head.train()
    if free_mu is not None:
        free_mu.train()
    device = module_device(encoder)
    # Accumulate on-device; single sync at epoch end (no per-step .item()).
    total = torch.zeros((), device=device)
    steps = 0
    if free_mu is not None:
        mu_bank = free_mu()
    else:
        mu_bank = _t(mu_codes, dtype=torch.float32)
    sig_bank = _t(sigma_codes, dtype=torch.float32)
    train_params = list(encoder.parameters()) + list(delta.parameters())
    if role_head is not None:
        train_params += list(role_head.parameters())
    if free_mu is not None:
        train_params += list(free_mu.parameters())
    for start in range(0, len(episodes), batch_episodes):
        batch = episodes[start : start + batch_episodes]
        loss = _factored_loss(
            encoder,
            delta,
            batch,
            mu_bank,
            sig_bank,
            thought,
            cross_weight,
            unif_weight,
            isometry_weight,
            null_commit,
            synthetic_oov,
            synthetic_oov_per_batch,
            synthetic_oov_weight,
            oov_infonce_weight,
            oov_uniformity_weight,
            two_view_oov,
            oov_twoview_weight,
            detach_context,
            context_regime,
            knockout,
            role_head,
        )
        if not torch.isfinite(loss):
            raise RuntimeError("nonfinite loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        _zero_held(encoder)
        nn.utils.clip_grad_norm_(train_params, 5.0)
        optimizer.step()
        restore_row_norm(encoder)
        if free_mu is not None:
            free_mu._renorm()
            mu_bank = free_mu()
        total = total + loss.detach()
        steps += 1
    return float(total.detach() / max(steps, 1))


def train_factored_cached(
    encoder: SplitTrunkEncoder,
    delta: SlotDelta,
    epoch_batch,
    mu_codes: np.ndarray,
    sigma_codes: np.ndarray,
    optimizer: torch.optim.Optimizer,
    thought: bool,
    batch_episodes: int,
    cross_weight: float,
    unif_weight: float,
    *,
    isometry_weight: float = 0.05,
    null_commit: float = COMMIT,
    synthetic_oov: bool = False,
    synthetic_oov_per_batch: int = 0,
    synthetic_oov_weight: float = 0.0,
    oov_infonce_weight: float = 0.0,
    oov_uniformity_weight: float = 0.0,
    two_view_oov: bool = False,
    oov_twoview_weight: float = 0.0,
    detach_context: bool = False,
    context_regime: str = "random_distractor",
    knockout: str = "k3_no_direct_role_sup",
    role_head: NextRoleHead | None = None,
    free_mu: FreePrototypeBank | None = None,
) -> float:
    """Train one pre-cached epoch. Avoids re-drawing the world stream."""
    allow = arm_allows_subject_idx(knockout)
    n = int(epoch_batch.tokens.shape[0])
    episodes = _batch_dicts_from_tensors(
        epoch_batch.tokens,
        epoch_batch.roles,
        epoch_batch.nouns,
        epoch_batch.subject_indices if allow else None,
        allow,
    )
    assert len(episodes) == n
    return train_factored(
        encoder,
        delta,
        episodes,
        mu_codes,
        sigma_codes,
        optimizer,
        thought,
        batch_episodes,
        cross_weight,
        unif_weight,
        isometry_weight=isometry_weight,
        null_commit=null_commit,
        synthetic_oov=synthetic_oov,
        synthetic_oov_per_batch=synthetic_oov_per_batch,
        synthetic_oov_weight=synthetic_oov_weight,
        oov_infonce_weight=oov_infonce_weight,
        oov_uniformity_weight=oov_uniformity_weight,
        two_view_oov=two_view_oov,
        oov_twoview_weight=oov_twoview_weight,
        detach_context=detach_context,
        context_regime=context_regime,
        knockout=knockout,
        role_head=role_head,
        free_mu=free_mu,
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
    total = 0.0
    steps = 0
    mu_bank = _t(mu_codes, dtype=torch.float32)
    sig_bank = _t(sigma_codes, dtype=torch.float32)
    for start in range(0, len(episodes), batch_episodes):
        batch = episodes[start : start + batch_episodes]
        flat_tokens, _subj, _ = _pad_episode_tokens(batch)
        roles = _t(np.stack([ep["roles"] for ep in batch]), dtype=torch.long)
        nouns = _t([ep["noun"] for ep in batch], dtype=torch.long)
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
def embed_factored(
    encoder: SplitTrunkEncoder,
    tokens: np.ndarray | list[np.ndarray],
    subject_indices: np.ndarray | list[int] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unit μ, σ, and pre-norm μ_raw. Accepts padded arrays or list-of-arrays."""
    del subject_indices  # API hook for callers; PAD mask is derived from tokens.
    encoder.eval()
    tensor = _t(_as_token_batch(tokens), dtype=torch.long)
    mu, sigma, mu_raw = encoder(tensor)
    return mu.detach().cpu().numpy(), sigma.detach().cpu().numpy(), mu_raw.detach().cpu().numpy()


@torch.no_grad()
def embed_unfactored(encoder: UnfactoredEncoder, tokens: np.ndarray | list[np.ndarray]) -> np.ndarray:
    encoder.eval()
    return encoder(_t(_as_token_batch(tokens), dtype=torch.long)).detach().cpu().numpy()


@torch.no_grad()
def rollout_factored(
    encoder: SplitTrunkEncoder,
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
    raws = []
    for episode in episodes:
        tokens = episode["tokens"]
        subj = episode.get("subject_indices")
        mu, sigma, mu_raw = embed_factored(encoder, tokens, subj)
        state = empty_map()
        emit = np.empty((N_CLAUSES, 2), dtype=np.float64)
        for step in range(N_CLAUSES):
            feats = thought_features(state, sigma[step, :2])
            feat = _t(np.concatenate([sigma[step, :2], feats])[None, :], dtype=torch.float32)
            pred = sigma[step, :2] + delta(feat).detach().cpu().numpy()[0]
            emit[step] = pred
            if thought and step + 1 < N_CLAUSES:
                state = write_map(state, sigma[step, :2], sigma[step + 1, :2], 0.0)
        mus.append(mu)
        sigmas.append(sigma)
        planes.append(sigma[:, :2])
        emissions.append(emit)
        raws.append(mu_raw)
    return {
        "mu": np.stack(mus),
        "sigma": np.stack(sigmas),
        "plane": np.stack(planes),
        "emission": np.stack(emissions),
        "mu_raw": np.stack(raws),
    }


@torch.no_grad()
def rollout_unfactored(encoder: UnfactoredEncoder, delta: SlotDelta, episodes: list[dict]) -> dict[str, np.ndarray]:
    encoder.eval()
    delta.eval()
    mus = []
    sigmas = []
    planes = []
    emissions = []
    raws = []
    for episode in episodes:
        latent = embed_unfactored(encoder, episode["tokens"])
        state = empty_map()
        emit = np.empty((N_CLAUSES, D_MODEL), dtype=np.float64)
        for step in range(N_CLAUSES):
            feats = thought_features(state, latent[step, D_MU : D_MU + 2])
            feat = _t(
                np.concatenate([latent[step], feats])[None, :],
                dtype=torch.float32,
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
        sigma = latent[:, D_MU:]
        mus.append(mu)
        sigmas.append(sigma)
        planes.append(latent[:, D_MU : D_MU + 2])
        emissions.append(emit[:, D_MU : D_MU + 2])
        raws.append(mu_raw)
    return {
        "mu": np.stack(mus),
        "sigma": np.stack(sigmas),
        "plane": np.stack(planes),
        "emission": np.stack(emissions),
        "mu_raw": np.stack(raws),
    }


def future_stable_factored(encoder: SplitTrunkEncoder, delta: SlotDelta, episode: dict, thought: bool) -> bool:
    base = rollout_factored(encoder, delta, [episode], thought)["emission"][0]
    tokens = [np.asarray(row, dtype=np.int64).copy() for row in episode["tokens"]]
    tokens[-1] = tokens[0].copy()
    clone = dict(episode)
    clone["tokens"] = tokens
    alt = rollout_factored(encoder, delta, [clone], thought)["emission"][0]
    return bool(np.max(np.abs(base[:-1] - alt[:-1])) < 1e-6)


def embedding_unchanged(module: nn.Module, snapshot: torch.Tensor) -> bool:
    rows = held_token_ids()
    weight = module.emb.weight.detach().cpu()
    snap = snapshot.detach().cpu()
    delta = (weight[rows] - snap[rows]).abs().max().item()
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
