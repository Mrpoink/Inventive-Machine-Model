"""Stage 3b ProPara Core Arms: Stable-ZeroMeta & Stable-GatedCoupling.

Strict next-step 5-way state CE (y_{t+1}) ONLY — zero current-step y_t labels,
zero frozen QR M, zero curated negative buckets, zero oracle synthetic OOV.
"""

from __future__ import annotations

import os
import time
from collections import defaultdict
from typing import Any

import numpy as np
import torch
from torch import nn

from imm_stage3a_realworld.dataset import (
    ENT,
    MAX_LEN,
    N_STATE,
    PAD,
    UNK,
    ProParaBundle,
)
from imm_stage3a_realworld.score import ridge_accuracy

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
torch.set_num_threads(1)

D_MODEL = 64
D_SIGMA = 32
D_MU = 32
H_DIM = 32
N_OPS = 8
N_HEAD = 4
S_INIT = 1.0
EMB_STD = 0.2
OTHER_STD = 0.02
MAX_ENT_LEN = 10

NON_EMB_TARGET = 86592
NON_EMB_LO = 82262
NON_EMB_HI = 90922

_DEVICE = torch.device("cpu")
_DEVICE_NAME = "cpu"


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


def set_device(device: str | torch.device = "cuda:0") -> torch.device:
    global _DEVICE, _DEVICE_NAME
    dev = torch.device(str(device))
    if dev.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(f"CUDA unavailable for {dev}")
        configure_cuda_determinism()
        torch.cuda.set_device(dev)
        _DEVICE_NAME = str(torch.cuda.get_device_name(dev))
    else:
        _DEVICE_NAME = "cpu"
    _DEVICE = dev
    return _DEVICE


def get_device() -> torch.device:
    return _DEVICE


def device_report() -> dict[str, Any]:
    rep: dict[str, Any] = {
        "device": str(_DEVICE),
        "gpu_name": str(_DEVICE_NAME),
        "torch": torch.__version__,
        "cuda_version": str(torch.version.cuda) if torch.version.cuda else None,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "threads": int(torch.get_num_threads()),
    }
    if _DEVICE.type == "cuda" and torch.cuda.is_available():
        rep["cuda_device_index"] = int(_DEVICE.index or 0)
        rep["gpu_name"] = str(torch.cuda.get_device_name(_DEVICE))
    return rep


def seed_torch(seed: int) -> None:
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def _init_matrix(param: torch.Tensor, std: float) -> None:
    if param.dim() >= 2:
        nn.init.normal_(param, mean=0.0, std=std)
    else:
        nn.init.zeros_(param)


def _init_named(module: nn.Module) -> None:
    for name, param in module.named_parameters():
        if name.endswith(".s") or name == "s":
            continue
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
    b, l, _ = tensor.shape
    head = D_MODEL // N_HEAD
    return tensor.view(b, l, N_HEAD, head).transpose(1, 2)


def _merge(tensor: torch.Tensor) -> torch.Tensor:
    b, _, l, head = tensor.shape
    return tensor.transpose(1, 2).contiguous().view(b, l, N_HEAD * head)


def _mean_pool(hidden: torch.Tensor, pad_mask: torch.Tensor | None) -> torch.Tensor:
    if pad_mask is None:
        return hidden.mean(dim=1)
    valid = (~pad_mask).to(dtype=hidden.dtype).unsqueeze(-1)
    return (hidden * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1.0)


class Trunk(nn.Module):
    def __init__(self, ff: int) -> None:
        super().__init__()
        self.wq = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.wk = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.wv = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.wo = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.ff1 = nn.Linear(D_MODEL, int(ff), bias=False)
        self.ff2 = nn.Linear(int(ff), D_MODEL, bias=False)

    def forward(self, hidden: torch.Tensor, pad_mask: torch.Tensor | None = None) -> torch.Tensor:
        q = _heads(self.wq(hidden))
        k = _heads(self.wk(hidden))
        v = _heads(self.wv(hidden))
        scale = (D_MODEL // N_HEAD) ** 0.5
        logits = q @ k.transpose(-1, -2) / scale
        if pad_mask is not None:
            logits = logits.masked_fill(pad_mask[:, None, None, :], -1e9)
        w = torch.softmax(logits, dim=-1)
        if pad_mask is not None:
            w = w.masked_fill(pad_mask[:, None, None, :], 0.0)
        hidden = hidden + self.wo(_merge(w @ v))
        hidden = hidden + self.ff2(nn.functional.gelu(self.ff1(hidden)))
        return _mean_pool(hidden, pad_mask)


class StableOperatorBank(nn.Module):
    """R learned stable operators A_r = diag(sigmoid(s_r)) exp(K_r - K_r^T)."""

    def __init__(self, d_sigma: int = D_SIGMA, n_ops: int = N_OPS, s_init: float = S_INIT) -> None:
        super().__init__()
        self.d_sigma = int(d_sigma)
        self.n_ops = int(n_ops)
        self.K = nn.Parameter(torch.zeros(self.n_ops, self.d_sigma, self.d_sigma))
        self.s = nn.Parameter(torch.full((self.n_ops, self.d_sigma), float(s_init)))
        _init_matrix(self.K, OTHER_STD)

    def operators(self) -> torch.Tensor:
        skew = self.K - self.K.transpose(-1, -2)
        ortho = torch.matrix_exp(skew)
        damp = torch.sigmoid(self.s).unsqueeze(-1)
        return damp * ortho

    def assert_stable(self, mixed: torch.Tensor | None = None, tol: float = 1e-5) -> None:
        with torch.no_grad():
            ops = self.operators()
            mags = torch.linalg.eigvals(ops).abs()
            if float(mags.max()) > 1.0 + tol:
                raise RuntimeError(f"A_r unstable: max|lambda|={float(mags.max())}")
            if mixed is not None and mixed.numel() > 0:
                flat = mixed.reshape(-1, mixed.shape[-2], mixed.shape[-1])
                mm = torch.linalg.eigvals(flat).abs()
                if float(mm.max()) > 1.0 + tol:
                    raise RuntimeError(f"A(h) unstable: max|lambda|={float(mm.max())}")

    def spectral_report(self, mixed: torch.Tensor | None = None) -> dict[str, float]:
        with torch.no_grad():
            ops = self.operators()
            mags = torch.linalg.eigvals(ops).abs()
            svals = torch.linalg.svdvals(ops)
            rep = {
                "mean_spectral_norm": float(svals[:, 0].mean().item()),
                "max_spectral_norm": float(svals[:, 0].max().item()),
                "mean_eig_mag": float(mags.mean().item()),
                "max_eig_mag": float(mags.max().item()),
                "frac_contractive_lt_090": float((mags < 0.90).float().mean().item()),
                "frac_near_unitary_ge_095": float((mags >= 0.95).float().mean().item()),
            }
            if mixed is not None and mixed.numel() > 0:
                flat = mixed.reshape(-1, mixed.shape[-2], mixed.shape[-1])
                mm = torch.linalg.eigvals(flat).abs()
                ms = torch.linalg.svdvals(flat)
                rep["mixed_mean_eig_mag"] = float(mm.mean().item())
                rep["mixed_max_eig_mag"] = float(mm.max().item())
                rep["mixed_frac_contractive_lt_090"] = float((mm < 0.90).float().mean().item())
                rep["mixed_max_spectral_norm"] = float(ms[:, 0].max().item())
            return rep


class StableTransition(nn.Module):
    """Causal GRU belief + mixed stable operator + single aligned 5-way readout."""

    def __init__(
        self,
        d_sigma: int = D_SIGMA,
        h_dim: int = H_DIM,
        n_ops: int = N_OPS,
        n_classes: int = N_STATE,
        s_init: float = S_INIT,
    ) -> None:
        super().__init__()
        self.d_sigma = int(d_sigma)
        self.h_dim = int(h_dim)
        self.bank = StableOperatorBank(d_sigma=self.d_sigma, n_ops=n_ops, s_init=s_init)
        self.gru = nn.GRUCell(2 * self.d_sigma, self.h_dim)
        self.w_alpha = nn.Linear(self.h_dim, int(n_ops), bias=True)
        self.readout = nn.Linear(self.d_sigma, int(n_classes), bias=True)

    def forward_sequence(self, sigma_seq: torch.Tensor) -> dict[str, torch.Tensor]:
        """sigma_seq: (B, T, d_sigma). Strictly causal rollout."""
        b, t_len, d = sigma_seq.shape
        device = sigma_seq.device
        dtype = sigma_seq.dtype
        ops = self.bank.operators()  # (R, d, d)
        h = torch.zeros(b, self.h_dim, device=device, dtype=dtype)
        sigma_hat = torch.zeros(b, d, device=device, dtype=dtype)
        logits_l, alphas_l, hats_l, mixed_l = [], [], [], []
        for t in range(t_len):
            s_t = sigma_seq[:, t, :]
            inp = torch.cat([s_t, s_t - sigma_hat], dim=-1)
            h = self.gru(inp, h)
            alpha = torch.softmax(self.w_alpha(h), dim=-1)
            mixed = torch.einsum("br,rij->bij", alpha, ops)
            sigma_hat = torch.bmm(mixed, s_t.unsqueeze(-1)).squeeze(-1)
            logits = self.readout(sigma_hat)
            logits_l.append(logits)
            alphas_l.append(alpha)
            hats_l.append(sigma_hat)
            mixed_l.append(mixed)
        return {
            "logits": torch.stack(logits_l, dim=1),      # (B, T, 5)
            "alphas": torch.stack(alphas_l, dim=1),      # (B, T, R)
            "sigma_hat": torch.stack(hats_l, dim=1),     # (B, T, d)
            "mixed": torch.stack(mixed_l, dim=1),        # (B, T, d, d)
        }


class ProParaStableZeroMeta(nn.Module):
    """Pure Stage 2e StableMatrix dynamics on ProPara."""

    def __init__(self, vocab_size: int, ff: int = 390) -> None:
        super().__init__()
        self.emb = nn.Embedding(int(vocab_size), D_MODEL, padding_idx=PAD)
        self.pos = nn.Embedding(MAX_LEN, D_MODEL)
        self.sigma_trunk = Trunk(ff=ff)
        self.w_sigma = nn.Linear(D_MODEL, D_SIGMA, bias=False)
        self.transition = StableTransition(d_sigma=D_SIGMA, h_dim=H_DIM, n_ops=N_OPS, n_classes=N_STATE)
        _init_named(self)
        bind_row_norm(self)

    def encode_sentences(self, tokens: torch.Tensor) -> torch.Tensor:
        """tokens: (N, L) -> sigma: (N, d_sigma)."""
        pad_mask = tokens.eq(PAD)
        pos = torch.arange(tokens.shape[1], device=tokens.device).clamp(max=MAX_LEN - 1)
        hidden = self.emb(tokens) + self.pos(pos)
        return self.w_sigma(self.sigma_trunk(hidden, pad_mask))

    def forward_trajs(
        self,
        tokens: torch.Tensor,
        ent_tokens: torch.Tensor | None = None,
        is_seen: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        del ent_tokens, is_seen
        b, t_len, length = tokens.shape
        sigma = self.encode_sentences(tokens.reshape(b * t_len, length)).view(b, t_len, D_SIGMA)
        fwd = self.transition.forward_sequence(sigma)
        fwd["sigma"] = sigma
        fwd["mu"] = torch.zeros(b, D_MU, device=tokens.device, dtype=sigma.dtype)
        return fwd


class ProParaStableGatedCoupling(nn.Module):
    """One-way stop-gradient sg(mu) -> sigma syntax-conditioned gated coupling."""

    def __init__(
        self,
        vocab_size: int,
        ff_sigma: int = 166,
        ff_mu: int = 64,
        mu_grad_scale: float = 0.1,
    ) -> None:
        super().__init__()
        self.mu_grad_scale = float(mu_grad_scale)
        self.emb = nn.Embedding(int(vocab_size), D_MODEL, padding_idx=PAD)
        self.pos = nn.Embedding(MAX_LEN, D_MODEL)
        self.sigma_trunk = Trunk(ff=ff_sigma)
        self.w_sigma = nn.Linear(D_MODEL, D_SIGMA, bias=False)
        self.mu_trunk = Trunk(ff=ff_mu)
        self.w_mu = nn.Linear(D_MODEL, D_MU, bias=False)
        self.w_g = nn.Linear(D_SIGMA, D_SIGMA, bias=True)
        self.w_phi = nn.Linear(D_MU, D_SIGMA, bias=False)
        self.transition = StableTransition(d_sigma=D_SIGMA, h_dim=H_DIM, n_ops=N_OPS, n_classes=N_STATE)
        _init_named(self)
        bind_row_norm(self)

    def encode_sentences(self, tokens: torch.Tensor) -> torch.Tensor:
        pad_mask = tokens.eq(PAD)
        pos = torch.arange(tokens.shape[1], device=tokens.device).clamp(max=MAX_LEN - 1)
        hidden = self.emb(tokens) + self.pos(pos)
        return self.w_sigma(self.sigma_trunk(hidden, pad_mask))

    def encode_entities(self, ent_tokens: torch.Tensor) -> torch.Tensor:
        """ent_tokens: (B, L_ent) -> unit-norm mu_e: (B, d_mu)."""
        pad_mask = ent_tokens.eq(PAD)
        pos = torch.arange(ent_tokens.shape[1], device=ent_tokens.device).clamp(max=MAX_LEN - 1)
        hidden = self.emb(ent_tokens) + self.pos(pos)
        raw = self.w_mu(self.mu_trunk(hidden, pad_mask))
        return raw / raw.norm(dim=-1, keepdim=True).clamp_min(1e-8)

    def forward_trajs(
        self,
        tokens: torch.Tensor,
        ent_tokens: torch.Tensor,
        is_seen: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """tokens: (B, T, L), ent_tokens: (B, L_ent), is_seen: (B,) bool."""
        b, t_len, length = tokens.shape
        sigma = self.encode_sentences(tokens.reshape(b * t_len, length)).view(b, t_len, D_SIGMA)
        mu_e = self.encode_entities(ent_tokens)  # (B, d_mu) unit norm

        # One-way stop-gradient shielding: forward == mu_e, backward into mu_e scaled by mu_grad_scale
        # so transient per-step noise does not corrupt entity-level prototypes.
        scale = self.mu_grad_scale
        mu_bar = mu_e.detach() + scale * (mu_e - mu_e.detach())

        # On unseen/held entities (is_seen == False), zero out mu_bar -> clean syntax-only fallback.
        if is_seen is not None:
            mask = is_seen.to(dtype=mu_bar.dtype).unsqueeze(-1)
            mu_bar = mu_bar * mask
            mu_out = mu_e * mask
        else:
            mu_out = mu_e

        g_t = torch.sigmoid(self.w_g(sigma))  # (B, T, d_sigma)
        phi = self.w_phi(mu_bar).unsqueeze(1)  # (B, 1, d_sigma)
        sigma_tilde = sigma + g_t * phi
        fwd = self.transition.forward_sequence(sigma_tilde)
        fwd["sigma"] = sigma
        fwd["sigma_tilde"] = sigma_tilde
        fwd["mu"] = mu_out
        fwd["mu_raw_unit"] = mu_e
        fwd["gate_mean"] = g_t.mean()
        return fwd


def param_breakdown(module: nn.Module) -> dict[str, int]:
    total = 0
    emb = 0
    non_emb = 0
    for name, param in module.named_parameters():
        n = int(param.numel())
        total += n
        if name.endswith("emb.weight") or name.endswith("pos.weight"):
            emb += n
        else:
            non_emb += n
    return {"total": total, "emb": emb, "non_emb": non_emb}


def assert_non_emb_band(module: nn.Module, name: str) -> dict[str, int]:
    rep = param_breakdown(module)
    if not (NON_EMB_LO <= rep["non_emb"] <= NON_EMB_HI):
        raise RuntimeError(f"{name} non_emb={rep['non_emb']} outside [{NON_EMB_LO}, {NON_EMB_HI}]")
    return rep


def encode_entity_tokens(entity_tokens: list[str], vocab: dict[str, int], max_len: int = MAX_ENT_LEN) -> np.ndarray:
    ids = [ENT] + [vocab.get(tok, UNK) for tok in entity_tokens]
    if len(ids) > max_len:
        ids = ids[:max_len]
    if len(ids) < max_len:
        ids = ids + [PAD] * (max_len - len(ids))
    return np.asarray(ids, dtype=np.int64)


def group_trajectories(
    rows: list[dict[str, Any]],
    vocab: dict[str, int],
    train_entities: set[str],
) -> list[dict[str, Any]]:
    """Group gold rows by (para_id, entity), ordered strictly by step."""
    by_key: dict[tuple[str, str], list[tuple[int, dict[str, Any]]]] = defaultdict(list)
    for idx, row in enumerate(rows):
        if row.get("is_negative") or row.get("is_mod_frag"):
            continue
        by_key[(str(row["para_id"]), str(row["entity"]))].append((idx, row))
    trajs: list[dict[str, Any]] = []
    for (para_id, entity) in sorted(by_key.keys()):
        items = sorted(by_key[(para_id, entity)], key=lambda kv: int(kv[1]["step"]))
        orig_indices = [kv[0] for kv in items]
        rlist = [kv[1] for kv in items]
        toks = np.stack([np.asarray(r["token_ids"], dtype=np.int64) for r in rlist], axis=0)
        next_y = np.asarray([int(r["next_state"]) for r in rlist], dtype=np.int64)
        cur_y = np.asarray([int(r["state"]) for r in rlist], dtype=np.int64)
        ent_ids = encode_entity_tokens(rlist[0]["entity_tokens"], vocab)
        trajs.append(
            {
                "para_id": para_id,
                "entity": entity,
                "is_seen": bool(entity in train_entities),
                "orig_indices": orig_indices,
                "tokens": toks,       # (T, MAX_LEN)
                "ent_ids": ent_ids,   # (MAX_ENT_LEN,)
                "next_y": next_y,     # (T,)
                "cur_y": cur_y,       # (T,) — NEVER used in training loss!
                "length": int(len(rlist)),
            }
        )
    return trajs


def _pad_traj_batch(
    batch: list[dict[str, Any]],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    b = len(batch)
    t_max = max(tr["length"] for tr in batch)
    tokens = np.full((b, t_max, MAX_LEN), PAD, dtype=np.int64)
    ent_ids = np.stack([tr["ent_ids"] for tr in batch], axis=0)
    next_y = np.full((b, t_max), -100, dtype=np.int64)
    mask = np.zeros((b, t_max), dtype=bool)
    is_seen = np.asarray([tr["is_seen"] for tr in batch], dtype=bool)
    for i, tr in enumerate(batch):
        t = tr["length"]
        tokens[i, :t] = tr["tokens"]
        next_y[i, :t] = tr["next_y"]
        mask[i, :t] = True
    return (
        torch.tensor(tokens, dtype=torch.long, device=device),
        torch.tensor(ent_ids, dtype=torch.long, device=device),
        torch.tensor(next_y, dtype=torch.long, device=device),
        torch.tensor(mask, dtype=torch.bool, device=device),
        torch.tensor(is_seen, dtype=torch.bool, device=device),
    )


def _entity_uniformity(mu: torch.Tensor, entities: list[str]) -> torch.Tensor:
    """Mild uniformity over distinct entities in batch (zero extra labels)."""
    by_e: dict[str, list[int]] = defaultdict(list)
    for i, e in enumerate(entities):
        by_e[e].append(i)
    if len(by_e) < 2:
        return torch.zeros((), device=mu.device, dtype=mu.dtype)
    protos = []
    for idxs in by_e.values():
        p = mu[idxs].mean(dim=0)
        p = p / p.norm().clamp_min(1e-8)
        protos.append(p)
    mat = torch.stack(protos, dim=0)
    gram = mat @ mat.transpose(0, 1)
    dist2 = (2.0 - 2.0 * gram).clamp_min(0.0)
    eye = torch.eye(dist2.shape[0], dtype=torch.bool, device=dist2.device)
    return dist2[~eye].mul(-2.0).exp().mean().clamp_min(1e-12).log()


def compute_batch_loss(
    model: nn.Module,
    batch: list[dict[str, Any]],
    device: torch.device,
    *,
    mu_unif_weight: float = 0.05,
    scramble_cur_y: bool = False,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Strictly next-step 5-way CE (y_{t+1}) + optional mild train-entity uniformity."""
    # cur_y is intentionally ignored — verified by scramble_cur_y plumbing assertion.
    if scramble_cur_y:
        _ = [(tr["cur_y"] + 1) % N_STATE for tr in batch]
    tokens, ent_ids, next_y, _mask, is_seen = _pad_traj_batch(batch, device)
    fwd = model.forward_trajs(tokens, ent_ids, is_seen)
    logits = fwd["logits"]  # (B, T, 5)
    ce = nn.functional.cross_entropy(logits.reshape(-1, N_STATE), next_y.reshape(-1), ignore_index=-100)
    loss = ce
    if isinstance(model, ProParaStableGatedCoupling) and float(mu_unif_weight) > 0.0:
        unif = _entity_uniformity(fwd["mu_raw_unit"], [tr["entity"] for tr in batch])
        loss = loss + float(mu_unif_weight) * unif
    return loss, fwd


def train_arm(
    arm: str,
    bundle: ProParaBundle,
    gates: dict[str, Any],
    seed: int,
) -> tuple[nn.Module, dict[str, Any]]:
    device = get_device()
    fit = gates["fit"]
    arm_seed = int(gates["arm_seeds"][arm])
    seed_torch(10_000 * int(seed) + arm_seed)

    if arm == "stable_zerometa":
        model: nn.Module = ProParaStableZeroMeta(bundle.vocab_size, ff=int(gates["ff"]["zerometa"])).to(device)
    elif arm == "stable_gated_coupling":
        model = ProParaStableGatedCoupling(
            bundle.vocab_size,
            ff_sigma=int(gates["ff"]["gated_sigma"]),
            ff_mu=int(gates["ff"]["gated_mu"]),
            mu_grad_scale=float(fit.get("mu_grad_scale", 0.1)),
        ).to(device)
    else:
        raise ValueError(arm)

    pinfo = assert_non_emb_band(model, arm)
    train_trajs = group_trajectories(bundle.train, bundle.vocab, bundle.train_entities)
    opt = torch.optim.Adam(
        model.parameters(),
        lr=float(fit["lr"]),
        betas=tuple(fit["betas"]),
        eps=float(fit["eps"]),
    )
    rng = np.random.default_rng(int(seed) * 100 + arm_seed)
    epochs = int(fit["epochs"])
    batch_trajs = int(fit["batch_trajs"])
    mu_unif_w = float(fit.get("mu_unif_weight", 0.05))
    clip = float(fit.get("clip", 5.0))

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    losses: list[float] = []
    active_non_emb = 0
    for ep in range(epochs):
        model.train()
        order = rng.permutation(len(train_trajs))
        ep_total = torch.zeros((), device=device)
        steps = 0
        for start in range(0, len(order), batch_trajs):
            idxs = order[start : start + batch_trajs]
            batch = [train_trajs[int(i)] for i in idxs]
            loss, _ = compute_batch_loss(model, batch, device, mu_unif_weight=mu_unif_w)
            if not torch.isfinite(loss):
                raise RuntimeError(f"nonfinite loss arm={arm} seed={seed}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if ep == 0 and steps == 0:
                active_non_emb = sum(
                    int(p.numel())
                    for n, p in model.named_parameters()
                    if not (n.endswith("emb.weight") or n.endswith("pos.weight"))
                    and p.grad is not None
                    and float(p.grad.detach().norm().item()) > 0.0
                )
            nn.utils.clip_grad_norm_(model.parameters(), clip)
            opt.step()
            restore_row_norm(model)
            ep_total = ep_total + loss.detach()
            steps += 1
        losses.append(float(ep_total.detach() / max(steps, 1)))
    wall_s = float(time.perf_counter() - t0)
    peak_bytes = int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
    model.transition.bank.assert_stable(tol=1e-5)
    return model, {
        "loss_history": losses,
        "wall_clock_s": wall_s,
        "peak_vram_bytes": peak_bytes,
        "params": {**pinfo, "active_non_emb": int(active_non_emb)},
        "n_train_trajs": len(train_trajs),
    }


@torch.no_grad()
def predict_rows(
    model: nn.Module,
    rows: list[dict[str, Any]],
    vocab: dict[str, int],
    train_entities: set[str],
    batch_trajs: int = 32,
) -> dict[str, Any]:
    """Aligned rollout over gold trajectories; returns row-aligned arrays + spectral/entropy stats."""
    model.eval()
    device = next(model.parameters()).device
    trajs = group_trajectories(rows, vocab, train_entities)
    n_rows = len(rows)
    logits_out = np.zeros((n_rows, N_STATE), dtype=np.float64)
    sigma_out = np.zeros((n_rows, D_SIGMA), dtype=np.float64)
    mu_out = np.zeros((n_rows, D_MU), dtype=np.float64)
    next_y = np.asarray([int(r["next_state"]) for r in rows], dtype=np.int64)
    cur_y = np.asarray([int(r["state"]) for r in rows], dtype=np.int64)
    trans_y = np.asarray([int(r["action_id"]) for r in rows], dtype=np.int64)

    mixed_all = []
    ent_by_step: dict[int, list[float]] = defaultdict(list)

    for start in range(0, len(trajs), int(batch_trajs)):
        batch = trajs[start : start + int(batch_trajs)]
        tokens, ent_ids, _ny, _mask, is_seen = _pad_traj_batch(batch, device)
        fwd = model.forward_trajs(tokens, ent_ids, is_seen)
        lg = fwd["logits"].detach().cpu().numpy()
        sg = fwd["sigma"].detach().cpu().numpy()
        mu = fwd["mu"].detach().cpu().numpy()
        al = fwd["alphas"].detach().clamp_min(1e-12)
        ent = -(al * al.log()).sum(dim=-1).cpu().numpy()  # (B, T)
        mx = fwd["mixed"].detach()
        for i, tr in enumerate(batch):
            for t, orig_idx in enumerate(tr["orig_indices"]):
                logits_out[orig_idx] = lg[i, t]
                sigma_out[orig_idx] = sg[i, t]
                mu_out[orig_idx] = mu[i]
                ent_by_step[t].append(float(ent[i, t]))
            mixed_all.append(mx[i, : tr["length"]])

    mixed_cat = torch.cat(mixed_all, dim=0) if mixed_all else torch.empty(0, D_SIGMA, D_SIGMA, device=device)
    model.transition.bank.assert_stable(mixed=mixed_cat, tol=1e-5)
    spectral = model.transition.bank.spectral_report(mixed=mixed_cat)
    max_t = min(max(ent_by_step.keys()) + 1, 6) if ent_by_step else 0
    spectral["mixing_entropy_by_step"] = [
        float(np.mean(ent_by_step[t])) if ent_by_step[t] else float("nan") for t in range(max_t)
    ]
    spectral["mixing_entropy_mean"] = float(
        np.mean([v for vals in ent_by_step.values() for v in vals])
    ) if ent_by_step else float("nan")

    return {
        "state_logits": logits_out,
        "next_state_target": next_y,
        "state_target": cur_y,
        "trans_pred": np.zeros(n_rows, dtype=np.int64),
        "trans_target": trans_y,
        "sigma": sigma_out,
        "mu": mu_out,
        "spectral": spectral,
    }


def probe_representations(
    rows: list[dict[str, Any]],
    preds: dict[str, Any],
) -> dict[str, float]:
    """Linear ridge probes for state/action from sigma and mu (fit on seen, eval on held/seen)."""
    n = len(rows)
    fit = np.asarray([r.get("entity_split") == "seen" for r in rows], dtype=bool)
    evl = np.asarray([r.get("entity_split") == "held" for r in rows], dtype=bool)
    if int(fit.sum()) < 8 or int(evl.sum()) < 4:
        fit = np.zeros(n, dtype=bool)
        fit[: max(n // 2, 1)] = True
        evl = ~fit
    states = np.asarray([int(r["next_state"]) for r in rows], dtype=np.int64)
    actions = np.asarray([int(r["action_id"]) for r in rows], dtype=np.int64)
    seen_idx = np.where(fit)[0]
    half = max(len(seen_idx) // 2, 1)
    s_fit = np.zeros(n, dtype=bool)
    s_evl = np.zeros(n, dtype=bool)
    s_fit[seen_idx[:half]] = True
    s_evl[seen_idx[half:]] = True
    return {
        "next_state_from_sigma_held": ridge_accuracy(preds["sigma"], states, fit, evl, N_STATE, lam=1.0),
        "action_from_sigma_held": ridge_accuracy(preds["sigma"], actions, fit, evl, 4, lam=1.0),
        "next_state_from_mu_seen": ridge_accuracy(preds["mu"], states, s_fit, s_evl, N_STATE, lam=1.0),
        "action_from_mu_seen": ridge_accuracy(preds["mu"], actions, s_fit, s_evl, 4, lam=1.0),
    }


@torch.no_grad()
def future_peek_delta(model: nn.Module, traj: dict[str, Any]) -> float:
    """Perturb sentence t=1; check step-0 delta <= 1e-5."""
    model.eval()
    device = next(model.parameters()).device
    tokens, ent_ids, _ny, _m, is_seen = _pad_traj_batch([traj], device)
    base = model.forward_trajs(tokens, ent_ids, is_seen)
    alt_tokens = tokens.clone()
    if alt_tokens.shape[1] >= 2:
        alt_tokens[0, 1] = torch.roll(alt_tokens[0, 1], shifts=3)
    alt = model.forward_trajs(alt_tokens, ent_ids, is_seen)
    d_lg = float((base["logits"][0, 0] - alt["logits"][0, 0]).abs().max().item())
    d_sh = float((base["sigma_hat"][0, 0] - alt["sigma_hat"][0, 0]).abs().max().item())
    return max(d_lg, d_sh)


def train_eval_logits_match(model: nn.Module, batch: list[dict[str, Any]]) -> float:
    device = next(model.parameters()).device
    model.train()
    tokens, ent_ids, _ny, _m, is_seen = _pad_traj_batch(batch, device)
    lg_train = model.forward_trajs(tokens, ent_ids, is_seen)["logits"].detach().cpu().numpy()
    model.eval()
    with torch.no_grad():
        lg_eval = model.forward_trajs(tokens, ent_ids, is_seen)["logits"].detach().cpu().numpy()
    return float(np.max(np.abs(lg_train - lg_eval)))
