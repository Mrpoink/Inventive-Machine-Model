"""Stage 3a ProPara encoders: IMM-AllCrutches, Unfactored, CausalTF.

PARAM_NOTES
-----------
Non-embedding param targets (bias-free Linear/FFN only; emb+pos excluded):
  imm_allcrutches : SplitTrunk FF=192 x2 + w_mu(64→48) + w_sigma(64→16)
                    + StateHead(64→5) + TransitionHead(64→4) = **86592**
  unfactored      : single Trunk FF=512 + proj(64→64)
                    + StateHead + TransitionHead               = **86592**
  causal_tf       : 2x CausalBlock FF=208 + StateHead + TransitionHead
                                                              = **86592**
±5% band enforced by assert_non_emb_match / assert_param_band against
NON_EMB_TARGET=86592 → [82262, 90922]. All three sit inside the Stage-3a
85k–150k non-emb envelope. Fit budget lock: epochs=12, batch=32, lr=0.002 Adam.
"""

from __future__ import annotations

import hashlib
import os
import time
from collections import defaultdict
from typing import Any, Literal, NoReturn

import numpy as np
import torch
from torch import nn

from imm_stage3a_realworld.dataset import (
    ENT,
    MAX_LEN,
    MAX_STEPS,
    N_STATE,
    N_TRANS,
    PAD,
    SEP,
    STATE_ABSENT,
    STATE_MOD_FRAG,
    STATE_NON_ENTITY,
    ProParaBundle,
    build_causal_prefix,
    iter_batches,
    pad_batch,
)
from imm_stage3a_realworld.thought import empty_map, thought_features

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
torch.set_num_threads(1)

D_MODEL = 64
D_MU = 48
D_SIGMA = 16
FF_SPLIT = 192
FF_UNF = 512
FF_CAUSAL = 208
CAUSAL_LAYERS = 2
N_HEAD = 4
MAX_POS = MAX_STEPS * MAX_LEN
EMB_STD = 0.2
OTHER_STD = 0.02
INFO_TEMP = 0.2
COMMIT = 0.25
EPOCHS = 12
BATCH = 32
LR = 0.002
NON_EMB_TARGET = 86592
NON_EMB_LO = int(round(NON_EMB_TARGET * 0.95))
NON_EMB_HI = int(round(NON_EMB_TARGET * 1.05))
MIN_FREE_VRAM_GB = 2.5
VRAM_RETRY_SLEEP = 5.0

ArmName = Literal["imm_allcrutches", "unfactored", "causal_tf"]

_DEVICE = torch.device("cpu")
_DEVICE_NAME = "cpu"
_PEAK_VRAM = 0.0


def assert_never(x: Any) -> NoReturn:
    raise AssertionError(f"non-exhaustive arm/value: {x!r}")


def configure_cuda_determinism() -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if not torch.cuda.is_available():
        return
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except TypeError:
        torch.use_deterministic_algorithms(True)


def set_device(device: str | torch.device | None = None) -> torch.device:
    global _DEVICE, _DEVICE_NAME
    raw = device if device is not None else os.environ.get("IMM_DEVICE", "cuda:0")
    dev = torch.device(str(raw))
    if dev.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(f"cuda requested ({raw}) but unavailable")
        configure_cuda_determinism()
        torch.cuda.set_device(dev)
        _DEVICE_NAME = str(torch.cuda.get_device_name(dev))
    else:
        _DEVICE_NAME = "cpu"
    _DEVICE = dev
    return _DEVICE


def get_device() -> torch.device:
    return _DEVICE


def get_device_name() -> str:
    return str(_DEVICE_NAME)


def module_device(module: nn.Module) -> torch.device:
    try:
        return next(module.parameters()).device
    except StopIteration:
        return get_device()


def seed_torch(seed: int) -> None:
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def free_vram_gb(device: torch.device | None = None) -> float:
    dev = device or get_device()
    if dev.type != "cuda" or not torch.cuda.is_available():
        return float("inf")
    idx = int(dev.index or 0)
    free_b, _total = torch.cuda.mem_get_info(idx)
    return float(free_b) / (1024.0 ** 3)


def wait_for_vram(min_gb: float = MIN_FREE_VRAM_GB, sleep_s: float = VRAM_RETRY_SLEEP) -> float:
    """Before each seed subprocess: require free VRAM else sleep/retry (share GPU1)."""
    while True:
        free = free_vram_gb()
        if free >= float(min_gb):
            return free
        time.sleep(float(sleep_s))


def reset_peak_vram() -> None:
    global _PEAK_VRAM
    _PEAK_VRAM = 0.0
    if get_device().type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(get_device())


def note_peak_vram() -> float:
    global _PEAK_VRAM
    if get_device().type == "cuda" and torch.cuda.is_available():
        peak = float(torch.cuda.max_memory_allocated(get_device())) / (1024.0 ** 3)
        _PEAK_VRAM = max(_PEAK_VRAM, peak)
    return float(_PEAK_VRAM)


def device_report() -> dict[str, Any]:
    report: dict[str, Any] = {
        "device": str(_DEVICE),
        "gpu_name": str(_DEVICE_NAME),
        "torch": torch.__version__,
        "cuda_version": str(torch.version.cuda) if torch.version.cuda else None,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "imm_device": os.environ.get("IMM_DEVICE"),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "max_workers": int(os.environ.get("IMM_MAX_WORKERS", "2")),
        "peak_vram_gb": float(_PEAK_VRAM),
        "threads": int(torch.get_num_threads()),
    }
    if _DEVICE.type == "cuda" and torch.cuda.is_available():
        report["cuda_device_index"] = int(_DEVICE.index or 0)
        report["gpu_name"] = str(torch.cuda.get_device_name(_DEVICE))
        report["free_vram_gb"] = free_vram_gb(_DEVICE)
    return report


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


def _project(weight: torch.Tensor, radius: float) -> None:
    with torch.no_grad():
        norms = weight.norm(dim=1, keepdim=True).clamp_min(1e-8)
        weight.copy_(weight / norms * float(radius))


def bind_row_norm(module: nn.Module) -> float:
    radius = float(module.emb.weight.detach().norm(dim=1).mean())
    _project(module.emb.weight, radius)
    if hasattr(module, "pos"):
        _project(module.pos.weight, radius)
    module.row_radius = radius
    return radius


def restore_row_norm(module: nn.Module) -> None:
    radius = float(module.row_radius)
    if module.emb.weight.requires_grad:
        _project(module.emb.weight, radius)
    if hasattr(module, "pos") and module.pos.weight.requires_grad:
        _project(module.pos.weight, radius)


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
    return (hidden * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1.0)


def param_count(module: nn.Module) -> int:
    return int(sum(p.numel() for p in module.parameters()))


def non_emb_param_count(module: nn.Module) -> int:
    total = 0
    for name, param in module.named_parameters():
        if name.endswith("emb.weight") or name.endswith("pos.weight"):
            continue
        total += int(param.numel())
    return int(total)


def assert_param_band(n: int, lo: int = NON_EMB_LO, hi: int = NON_EMB_HI, name: str = "arm") -> None:
    if not (int(lo) <= int(n) <= int(hi)):
        raise RuntimeError(f"{name} non-emb params {n} outside [{lo}, {hi}] (±5% of {NON_EMB_TARGET})")


def assert_non_emb_match(counts: dict[str, int], tol: float = 0.05) -> None:
    vals = list(counts.values())
    if not vals:
        return
    center = float(np.mean(vals))
    for name, n in counts.items():
        if abs(float(n) - center) > tol * center:
            raise RuntimeError(f"non-emb mismatch {name}={n} vs mean {center:.1f} (tol {tol})")


class Trunk(nn.Module):
    def __init__(self, ff: int) -> None:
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


class StateHead(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Linear(D_MODEL, N_STATE, bias=False)

    def forward(self, ambient: torch.Tensor) -> torch.Tensor:
        return self.net(ambient)


class TransitionHead(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Linear(D_MODEL, N_TRANS, bias=False)

    def forward(self, ambient: torch.Tensor) -> torch.Tensor:
        return self.net(ambient)


class SplitTrunkEncoder(nn.Module):
    """Disjoint μ48 / σ16 trunks; ambient 64 for state/transition heads."""

    def __init__(self, vocab_size: int, pos_free: bool = False) -> None:
        super().__init__()
        self.pos_free = bool(pos_free)
        self.emb = nn.Embedding(int(vocab_size), D_MODEL, padding_idx=PAD)
        self.pos = nn.Embedding(MAX_LEN, D_MODEL)
        self.mu_trunk = Trunk(FF_SPLIT)
        self.sigma_trunk = Trunk(FF_SPLIT)
        self.w_mu = nn.Linear(D_MODEL, D_MU, bias=False)
        self.w_sigma = nn.Linear(D_MODEL, D_SIGMA, bias=False)
        self.state_head = StateHead()
        self.trans_head = TransitionHead()
        _init_named(self)
        bind_row_norm(self)
        assert_disjoint_trunks(self)

    def encode(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        pad_mask = tokens.eq(PAD)
        positions = torch.arange(tokens.shape[1], device=tokens.device).clamp(max=MAX_LEN - 1)
        emb = self.emb(tokens)
        pos = self.pos(positions)
        mu_in = emb if self.pos_free else emb + pos
        sigma_in = emb + pos
        mu_lat = self.mu_trunk(mu_in, pad_mask)
        sigma_lat = self.sigma_trunk(sigma_in, pad_mask)
        mu_raw = self.w_mu(mu_lat)
        mu = mu_raw / mu_raw.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        sigma = self.w_sigma(sigma_lat)
        ambient = torch.cat([mu, sigma], dim=-1)
        return mu, sigma, mu_raw, ambient

    def forward(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        _mu, _sigma, _raw, ambient = self.encode(tokens)
        return self.state_head(ambient), self.trans_head(ambient)


class UnfactoredEncoder(nn.Module):
    """Matched-capacity single trunk + same state/transition heads."""

    def __init__(self, vocab_size: int, ff: int = FF_UNF) -> None:
        super().__init__()
        self.emb = nn.Embedding(int(vocab_size), D_MODEL, padding_idx=PAD)
        self.pos = nn.Embedding(MAX_LEN, D_MODEL)
        self.trunk = Trunk(ff=int(ff))
        self.proj = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.state_head = StateHead()
        self.trans_head = TransitionHead()
        _init_named(self)
        bind_row_norm(self)

    def encode(self, tokens: torch.Tensor) -> torch.Tensor:
        pad_mask = tokens.eq(PAD)
        positions = torch.arange(tokens.shape[1], device=tokens.device).clamp(max=MAX_LEN - 1)
        hidden = self.emb(tokens) + self.pos(positions)
        return self.proj(self.trunk(hidden, pad_mask))

    def forward(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        ambient = self.encode(tokens)
        return self.state_head(ambient), self.trans_head(ambient)


class CausalBlock(nn.Module):
    def __init__(self, d_model: int = D_MODEL, ff: int = FF_CAUSAL, n_heads: int = N_HEAD) -> None:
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
    """Causal TF over paragraph history; predicts y_{t+1} transition (+ state at t)."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = D_MODEL,
        ff: int = FF_CAUSAL,
        n_layers: int = CAUSAL_LAYERS,
        n_heads: int = N_HEAD,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.emb = nn.Embedding(int(vocab_size), d_model, padding_idx=PAD)
        self.pos = nn.Embedding(MAX_POS, d_model)
        self.blocks = nn.ModuleList(
            [CausalBlock(d_model=d_model, ff=ff, n_heads=n_heads) for _ in range(int(n_layers))]
        )
        self.state_head = StateHead()
        self.trans_head = TransitionHead()
        _init_named(self)
        bind_row_norm(self)

    def encode(self, tokens: torch.Tensor, step_ends: torch.Tensor) -> torch.Tensor:
        batch, length = tokens.shape
        positions = torch.arange(length, device=tokens.device).clamp(max=MAX_POS - 1)
        hidden = self.emb(tokens) + self.pos(positions)
        pad_mask = tokens.eq(PAD)
        for block in self.blocks:
            hidden = block(hidden, pad_mask)
        # Gather the last step-end hidden (current t) for prediction.
        idx = step_ends[:, -1].clamp(min=0, max=length - 1)
        gather = idx.view(batch, 1, 1).expand(batch, 1, self.d_model)
        return hidden.gather(1, gather).squeeze(1)

    def forward(self, tokens: torch.Tensor, step_ends: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        ambient = self.encode(tokens, step_ends)
        return self.state_head(ambient), self.trans_head(ambient)


def assert_disjoint_trunks(encoder: SplitTrunkEncoder) -> None:
    mu_ids = {id(p) for n, p in encoder.named_parameters() if "mu_trunk" in n or n == "w_mu.weight"}
    sigma_ids = {id(p) for n, p in encoder.named_parameters() if "sigma_trunk" in n or n == "w_sigma.weight"}
    if not mu_ids or not sigma_ids:
        raise RuntimeError("mu/sigma trunk params missing")
    if mu_ids & sigma_ids:
        raise RuntimeError("shared mu/sigma trunk weights")
    emb_ids = {id(p) for n, p in encoder.named_parameters() if n.startswith("emb.") or n.startswith("pos.")}
    if mu_ids & emb_ids or sigma_ids & emb_ids:
        raise RuntimeError("trunk weights aliased with emb/pos")


def cabinets_with_null(entity_names: list[str], seed: int) -> tuple[np.ndarray, dict[str, int]]:
    """Frozen QR M for top-K train entities + μ∅ as last row.

    Ambient μ is D_MU-dimensional, so at most D_MU orthonormal rows exist.
    Truncate entity_names to D_MU-1 and append the null sink.
    """
    names = list(entity_names)[: max(0, D_MU - 1)]
    n = len(names) + 1
    if n > D_MU:
        raise RuntimeError(f"cabinet rows {n} exceed D_MU={D_MU}")
    rng = np.random.default_rng(int(seed))
    draw = rng.normal(size=(D_MU, D_MU))
    q, _ = np.linalg.qr(draw)
    bank = np.ascontiguousarray(q[:, :n].T, dtype=np.float64)
    index = {name: i for i, name in enumerate(names)}
    index["__NULL__"] = n - 1
    return bank, index


def null_sink_row(mu_bank: np.ndarray) -> np.ndarray:
    return mu_bank[-1]


def frozen_oov_entity_row(entity: str, seed: int, radius: float = 1.0) -> np.ndarray:
    """Frozen random unit-norm row for an OOV entity string (syn two-view only)."""
    digest = hashlib.sha1(f"{seed}::{entity}".encode()).hexdigest()
    local = np.random.default_rng(int(digest[:16], 16))
    vec = local.normal(size=(D_MODEL,)).astype(np.float64)
    vec = vec / max(float(np.linalg.norm(vec)), 1e-8) * float(radius)
    return vec


def encode_tokens(module: nn.Module, tokens: torch.Tensor) -> torch.Tensor:
    """Ambient encoding used by probes; exhaustive on module type."""
    if isinstance(module, SplitTrunkEncoder):
        _mu, _sigma, _raw, ambient = module.encode(tokens)
        return ambient
    if isinstance(module, UnfactoredEncoder):
        return module.encode(tokens)
    if isinstance(module, CausalTransformer):
        raise RuntimeError("encode_tokens requires step_ends for CausalTransformer; use encode()")
    assert_never(type(module).__name__)


def forward_imm(encoder: SplitTrunkEncoder, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return encoder(tokens)


def forward_unfactored(encoder: UnfactoredEncoder, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return encoder(tokens)


def forward_causal(
    peer: CausalTransformer,
    tokens: torch.Tensor,
    step_ends: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    return peer(tokens, step_ends)


def _batch_tensors(batch: list[dict[str, Any]], device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    ids = pad_batch([np.asarray(r["token_ids"], dtype=np.int64) for r in batch], MAX_LEN)
    state = np.asarray([int(r["state"]) for r in batch], dtype=np.int64)
    trans = np.asarray([int(r["action_id"]) for r in batch], dtype=np.int64)
    return (
        torch.tensor(ids, dtype=torch.long, device=device),
        torch.tensor(state, dtype=torch.long, device=device),
        torch.tensor(trans, dtype=torch.long, device=device),
    )


def _ce(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return nn.functional.cross_entropy(logits, target)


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


def _entity_span_mask(tokens: torch.Tensor) -> torch.Tensor:
    """True on positions strictly between ENT and SEP (entity token span)."""
    batch, length = tokens.shape
    mask = torch.zeros(batch, length, dtype=torch.bool, device=tokens.device)
    for b in range(batch):
        row = tokens[b]
        ent_pos = (row == ENT).nonzero(as_tuple=False)
        sep_pos = (row == SEP).nonzero(as_tuple=False)
        if ent_pos.numel() == 0 or sep_pos.numel() == 0:
            continue
        start = int(ent_pos[0]) + 1
        end = int(sep_pos[0])
        if end > start:
            mask[b, start:end] = True
    return mask


def synthetic_oov_twoview(
    encoder: SplitTrunkEncoder,
    batch: list[dict[str, Any]],
    *,
    seed: int,
    detach_context: bool = False,
    n_syn: int = 8,
) -> torch.Tensor:
    """Coupled two-view syn OOV via oracle mention spans in two real train sentences.

    Policy: sample n_syn synthetic entity strings (not in batch entities), draw a
    frozen unit-norm row each, inject into the entity span of two distinct real
    sentences from the batch, encode μ for both views, pull with (1-cos) + InfoNCE.
    detach_context=False → coupled (grads into emb/pos); True → detached context.
    """
    device = module_device(encoder)
    take = min(int(n_syn), max(1, len(batch) // 2))
    if take < 1 or len(batch) < 2:
        return torch.zeros((), device=device)
    rng = np.random.default_rng(int(seed) % (2**32 - 1))
    losses = []
    radius = float(getattr(encoder, "row_radius", 1.0))
    for i in range(take):
        syn_name = f"__syn_oov_{seed}_{i}__"
        syn_vec = torch.tensor(
            frozen_oov_entity_row(syn_name, seed=seed + i, radius=radius),
            dtype=torch.float32,
            device=device,
        )
        i1 = int(rng.integers(0, len(batch)))
        i2 = int(rng.integers(0, len(batch)))
        while i2 == i1 and len(batch) > 1:
            i2 = int(rng.integers(0, len(batch)))
        views = []
        for idx in (i1, i2):
            tokens = torch.tensor(
                np.asarray(batch[idx]["token_ids"], dtype=np.int64)[None, :],
                dtype=torch.long,
                device=device,
            )
            pad_mask = tokens.eq(PAD)
            positions = torch.arange(tokens.shape[1], device=device).clamp(max=MAX_LEN - 1)
            if detach_context:
                emb = encoder.emb(tokens).detach().clone()
                pos = encoder.pos(positions).detach()
            else:
                emb = encoder.emb(tokens).clone()
                pos = encoder.pos(positions)
            span = _entity_span_mask(tokens)
            if bool(span.any()):
                emb[span] = syn_vec
            else:
                # Fallback: overwrite first non-special token after ENT.
                emb[0, min(1, tokens.shape[1] - 1)] = syn_vec
            hidden = emb if encoder.pos_free else emb + pos
            mu_lat = encoder.mu_trunk(hidden, pad_mask)
            mu_raw = encoder.w_mu(mu_lat)
            mu = mu_raw / mu_raw.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            views.append(mu)
        v1, v2 = views
        pull = 1.0 - (v1 * v2).sum(dim=-1).mean()
        stacked = torch.cat([v1, v2], dim=0)
        labels = torch.tensor([0, 0], dtype=torch.long, device=device)
        losses.append(pull + _infonce(stacked, labels))
    return torch.stack(losses).mean()


def _cabinet_commit_loss(
    mu: torch.Tensor,
    batch: list[dict[str, Any]],
    mu_bank: torch.Tensor,
    entity_index: dict[str, int],
) -> torch.Tensor:
    targets = []
    for row in batch:
        if row.get("is_negative") or row.get("is_mod_frag") or int(row["state"]) in (
            STATE_NON_ENTITY,
            STATE_MOD_FRAG,
            STATE_ABSENT,
        ):
            targets.append(entity_index["__NULL__"])
        else:
            targets.append(entity_index.get(row["entity"], entity_index["__NULL__"]))
    idx = torch.tensor(targets, dtype=torch.long, device=mu.device)
    return COMMIT * _mse(mu, mu_bank[idx])


def train_imm(
    encoder: SplitTrunkEncoder,
    rows: list[dict[str, Any]],
    mu_bank: np.ndarray,
    entity_index: dict[str, int],
    optimizer: torch.optim.Optimizer,
    *,
    epochs: int = EPOCHS,
    batch_size: int = BATCH,
    seed: int = 0,
    oov_weight: float = 0.1,
    detach_context: bool = False,
) -> dict[str, Any]:
    encoder.train()
    device = module_device(encoder)
    bank = torch.tensor(mu_bank, dtype=torch.float32, device=device)
    rng = np.random.default_rng(int(seed) + 3)
    history: list[float] = []
    t0 = time.perf_counter()
    reset_peak_vram()
    for epoch in range(int(epochs)):
        total = 0.0
        steps = 0
        for batch in iter_batches(rows, batch_size, rng):
            tokens, state_y, trans_y = _batch_tensors(batch, device)
            mu, _sigma, _raw, ambient = encoder.encode(tokens)
            state_logits = encoder.state_head(ambient)
            trans_logits = encoder.trans_head(ambient)
            loss = _ce(state_logits, state_y) + _ce(trans_logits, trans_y)
            loss = loss + _cabinet_commit_loss(mu, batch, bank, entity_index)
            loss = loss + float(oov_weight) * synthetic_oov_twoview(
                encoder,
                batch,
                seed=int(seed) * 1000 + epoch * 17 + steps,
                detach_context=bool(detach_context),
            )
            # Light thought scaffold: one-step map features (no law rails).
            plane = ambient[:, D_MU : D_MU + 2].detach()
            feats = []
            for i in range(plane.shape[0]):
                st = empty_map()
                feats.append(thought_features(st, plane[i].cpu().numpy()))
            _ = torch.tensor(np.stack(feats), dtype=torch.float32, device=device)
            if not torch.isfinite(loss):
                raise RuntimeError("nonfinite imm loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(encoder.parameters(), 5.0)
            optimizer.step()
            restore_row_norm(encoder)
            total += float(loss.detach().cpu())
            steps += 1
            note_peak_vram()
        history.append(total / max(steps, 1))
    return {
        "loss_history": history,
        "wall_clock_s": float(time.perf_counter() - t0),
        "peak_vram_gb": note_peak_vram(),
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "lr": LR,
    }


def train_unfactored(
    encoder: UnfactoredEncoder,
    rows: list[dict[str, Any]],
    optimizer: torch.optim.Optimizer,
    *,
    epochs: int = EPOCHS,
    batch_size: int = BATCH,
    seed: int = 0,
) -> dict[str, Any]:
    encoder.train()
    device = module_device(encoder)
    rng = np.random.default_rng(int(seed) + 5)
    history: list[float] = []
    t0 = time.perf_counter()
    reset_peak_vram()
    for _epoch in range(int(epochs)):
        total = 0.0
        steps = 0
        for batch in iter_batches(rows, batch_size, rng):
            tokens, state_y, trans_y = _batch_tensors(batch, device)
            state_logits, trans_logits = forward_unfactored(encoder, tokens)
            loss = _ce(state_logits, state_y) + _ce(trans_logits, trans_y)
            if not torch.isfinite(loss):
                raise RuntimeError("nonfinite unfactored loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(encoder.parameters(), 5.0)
            optimizer.step()
            restore_row_norm(encoder)
            total += float(loss.detach().cpu())
            steps += 1
            note_peak_vram()
        history.append(total / max(steps, 1))
    return {
        "loss_history": history,
        "wall_clock_s": float(time.perf_counter() - t0),
        "peak_vram_gb": note_peak_vram(),
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "lr": LR,
    }


def _causal_batch(
    batch: list[dict[str, Any]],
    para_index: dict[str, list[dict[str, Any]]],
    vocab: dict[str, int],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    flats = []
    ends = []
    state_y = []
    trans_y = []
    for row in batch:
        para_rows = para_index.get(row["para_id"], [row])
        flat, end_arr = build_causal_prefix(
            para_rows,
            row["entity"],
            int(row["step"]),
            vocab,
            MAX_POS,
        )
        flats.append(flat)
        ends.append(end_arr)
        state_y.append(int(row["state"]))
        # Predict next transition (= current action toward t+1 state).
        trans_y.append(int(row["action_id"]))
    return (
        torch.tensor(np.stack(flats), dtype=torch.long, device=device),
        torch.tensor(np.stack(ends), dtype=torch.long, device=device),
        torch.tensor(state_y, dtype=torch.long, device=device),
        torch.tensor(trans_y, dtype=torch.long, device=device),
    )


def train_causal(
    peer: CausalTransformer,
    rows: list[dict[str, Any]],
    para_index: dict[str, list[dict[str, Any]]],
    vocab: dict[str, int],
    optimizer: torch.optim.Optimizer,
    *,
    epochs: int = EPOCHS,
    batch_size: int = BATCH,
    seed: int = 0,
) -> dict[str, Any]:
    peer.train()
    device = module_device(peer)
    rng = np.random.default_rng(int(seed) + 7)
    history: list[float] = []
    t0 = time.perf_counter()
    reset_peak_vram()
    for _epoch in range(int(epochs)):
        total = 0.0
        steps = 0
        for batch in iter_batches(rows, batch_size, rng):
            tokens, ends, state_y, trans_y = _causal_batch(batch, para_index, vocab, device)
            state_logits, trans_logits = forward_causal(peer, tokens, ends)
            loss = _ce(state_logits, state_y) + _ce(trans_logits, trans_y)
            if not torch.isfinite(loss):
                raise RuntimeError("nonfinite causal loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(peer.parameters(), 5.0)
            optimizer.step()
            restore_row_norm(peer)
            total += float(loss.detach().cpu())
            steps += 1
            note_peak_vram()
        history.append(total / max(steps, 1))
    return {
        "loss_history": history,
        "wall_clock_s": float(time.perf_counter() - t0),
        "peak_vram_gb": note_peak_vram(),
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "lr": LR,
    }


def build_arm(name: ArmName, vocab_size: int) -> nn.Module:
    if name == "imm_allcrutches":
        return SplitTrunkEncoder(vocab_size)
    if name == "unfactored":
        return UnfactoredEncoder(vocab_size, ff=FF_UNF)
    if name == "causal_tf":
        return CausalTransformer(vocab_size, ff=FF_CAUSAL, n_layers=CAUSAL_LAYERS)
    assert_never(name)


def arm_param_report(vocab_size: int) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for name in ("imm_allcrutches", "unfactored", "causal_tf"):
        arm_name: ArmName
        if name == "imm_allcrutches":
            arm_name = "imm_allcrutches"
        elif name == "unfactored":
            arm_name = "unfactored"
        elif name == "causal_tf":
            arm_name = "causal_tf"
        else:
            assert_never(name)
        mod = build_arm(arm_name, vocab_size)
        total = param_count(mod)
        non_emb = non_emb_param_count(mod)
        assert_param_band(non_emb, name=arm_name)
        out[arm_name] = {"total": total, "non_emb": non_emb}
    assert_non_emb_match({k: v["non_emb"] for k, v in out.items()})
    return out


def fit_arm(
    name: ArmName,
    bundle: ProParaBundle,
    seed: int,
    *,
    epochs: int = EPOCHS,
    batch_size: int = BATCH,
    device: str | None = None,
) -> dict[str, Any]:
    wait_for_vram()
    set_device(device or os.environ.get("IMM_DEVICE", "cuda:0"))
    seed_torch(10_000 * int(seed) + {"imm_allcrutches": 1, "unfactored": 2, "causal_tf": 3}[name])
    mod = build_arm(name, bundle.vocab_size).to(get_device())
    non_emb = non_emb_param_count(mod)
    assert_param_band(non_emb, name=name)
    opt = torch.optim.Adam(mod.parameters(), lr=LR)
    train_rows = [r for r in bundle.train if not r.get("is_negative") or name == "imm_allcrutches"]
    # Keep synth negatives/spikes for IMM; baselines use gold+spikes lightly.
    if name != "imm_allcrutches":
        train_rows = [r for r in bundle.train if not r.get("is_negative")]

    if name == "imm_allcrutches":
        assert isinstance(mod, SplitTrunkEncoder)
        bank, index = cabinets_with_null(bundle.top_k_entities, seed=int(seed))
        fit = train_imm(mod, train_rows, bank, index, opt, epochs=epochs, batch_size=batch_size, seed=seed)
        payload = {"encoder": mod, "mu_bank": bank, "entity_index": index}
    elif name == "unfactored":
        assert isinstance(mod, UnfactoredEncoder)
        fit = train_unfactored(mod, train_rows, opt, epochs=epochs, batch_size=batch_size, seed=seed)
        payload = {"encoder": mod}
    elif name == "causal_tf":
        assert isinstance(mod, CausalTransformer)
        para_index: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in bundle.train:
            if row.get("is_negative") or row.get("is_mod_frag"):
                continue
            para_index[row["para_id"]].append(row)
        for pid in para_index:
            para_index[pid].sort(key=lambda r: (int(r["step"]), r["entity"]))
        fit = train_causal(
            mod,
            [r for r in train_rows if not r.get("is_mod_frag")],
            dict(para_index),
            bundle.vocab,
            opt,
            epochs=epochs,
            batch_size=batch_size,
            seed=seed,
        )
        payload = {"encoder": mod, "para_index": dict(para_index)}
    else:
        assert_never(name)

    return {
        "arm": name,
        "seed": int(seed),
        "params_total": param_count(mod),
        "params_non_emb": non_emb,
        "device_report": device_report(),
        "fit": fit,
        **payload,
    }


@torch.no_grad()
def predict_arm(
    name: ArmName,
    bundle_payload: dict[str, Any],
    rows: list[dict[str, Any]],
    vocab: dict[str, int],
) -> dict[str, np.ndarray]:
    mod = bundle_payload["encoder"]
    mod.eval()
    device = module_device(mod)
    state_logits_all = []
    trans_logits_all = []
    ambient_all = []
    mu_all = []
    sigma_all = []
    mu_raw_all = []

    if name == "imm_allcrutches":
        assert isinstance(mod, SplitTrunkEncoder)
        for start in range(0, len(rows), 64):
            batch = rows[start : start + 64]
            tokens, _, _ = _batch_tensors(batch, device)
            mu, sigma, mu_raw, ambient = mod.encode(tokens)
            s_log = mod.state_head(ambient)
            t_log = mod.trans_head(ambient)
            state_logits_all.append(s_log.cpu().numpy())
            trans_logits_all.append(t_log.cpu().numpy())
            ambient_all.append(ambient.cpu().numpy())
            mu_all.append(mu.cpu().numpy())
            sigma_all.append(sigma.cpu().numpy())
            mu_raw_all.append(mu_raw.cpu().numpy())
    elif name == "unfactored":
        assert isinstance(mod, UnfactoredEncoder)
        for start in range(0, len(rows), 64):
            batch = rows[start : start + 64]
            tokens, _, _ = _batch_tensors(batch, device)
            ambient = mod.encode(tokens)
            s_log, t_log = mod.state_head(ambient), mod.trans_head(ambient)
            state_logits_all.append(s_log.cpu().numpy())
            trans_logits_all.append(t_log.cpu().numpy())
            ambient_all.append(ambient.cpu().numpy())
            mu_all.append(ambient[:, :D_MU].cpu().numpy())
            sigma_all.append(ambient[:, D_MU:].cpu().numpy())
            mu_raw_all.append(ambient[:, :D_MU].cpu().numpy())
    elif name == "causal_tf":
        assert isinstance(mod, CausalTransformer)
        para_index = bundle_payload.get("para_index")
        if para_index is None:
            para_index = defaultdict(list)
            for row in rows:
                para_index[row["para_id"]].append(row)
        for start in range(0, len(rows), 64):
            batch = rows[start : start + 64]
            flats = []
            ends = []
            for row in batch:
                flat, end_arr = build_causal_prefix(
                    para_index.get(row["para_id"], [row]),
                    row["entity"],
                    int(row["step"]),
                    vocab,
                    MAX_POS,
                )
                flats.append(flat)
                ends.append(end_arr)
            tokens = torch.tensor(np.stack(flats), dtype=torch.long, device=device)
            step_ends = torch.tensor(np.stack(ends), dtype=torch.long, device=device)
            ambient = mod.encode(tokens, step_ends)
            s_log, t_log = mod.state_head(ambient), mod.trans_head(ambient)
            state_logits_all.append(s_log.cpu().numpy())
            trans_logits_all.append(t_log.cpu().numpy())
            ambient_all.append(ambient.cpu().numpy())
            mu_all.append(ambient[:, :D_MU].cpu().numpy())
            sigma_all.append(ambient[:, D_MU:].cpu().numpy())
            mu_raw_all.append(ambient[:, :D_MU].cpu().numpy())
    else:
        assert_never(name)

    state_logits = np.concatenate(state_logits_all)
    trans_logits = np.concatenate(trans_logits_all)
    return {
        "state_logits": state_logits,
        "trans_logits": trans_logits,
        "state_pred": np.argmax(state_logits, axis=1).astype(np.int64),
        "trans_pred": np.argmax(trans_logits, axis=1).astype(np.int64),
        "ambient": np.concatenate(ambient_all),
        "mu": np.concatenate(mu_all),
        "sigma": np.concatenate(sigma_all),
        "mu_raw": np.concatenate(mu_raw_all),
        "next_state_target": np.asarray([int(r["next_state"]) for r in rows], dtype=np.int64),
        "state_target": np.asarray([int(r["state"]) for r in rows], dtype=np.int64),
        "trans_target": np.asarray([int(r["action_id"]) for r in rows], dtype=np.int64),
    }
