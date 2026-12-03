"""Affine StableMatrix RLS Invention & Prequential MDL Birth on ProPara.

Exact affine parameterization in entity vector m in R^{d_mu}:
  sigma_hat_{t+1}(m) = b_t + B_t m
where b_t = A(h_t) sigma_t and B_t = A(h_t) diag(g_t) W_phi depend ONLY on sigma.
Closed-form causal Ridge invention at inference uses ZERO backprop and ZERO test labels.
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
    MAX_LEN,
    N_STATE,
    PAD,
    STATE_ABSENT,
    ProParaBundle,
)
from imm_stage3a_realworld.score import accuracy, auroc, macro_f1, nll_from_logits, score_predictions

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
torch.set_num_threads(1)

D_MODEL = 64
D_SIGMA = 32
D_MU = 16
H_DIM = 32
N_OPS = 8
N_HEAD = 4
S_INIT = 1.0
EMB_STD = 0.2
OTHER_STD = 0.02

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
    """Note: when CUDA_VISIBLE_DEVICES='1', physical GPU 1 appears as logical cuda:0."""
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
        if name.endswith(".s") or name == "s" or "entity_bank" in name:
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
    _project(module.pos.weight, radius)
    module.row_radius = radius
    return radius


def restore_row_norm(module: nn.Module) -> None:
    radius = float(module.row_radius)
    if module.emb.weight.requires_grad:
        _project(module.emb.weight, radius)
    if module.pos.weight.requires_grad:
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


class AffineStableRLSModel(nn.Module):
    """Strictly affine-in-m transition model enabling exact closed-form RLS invention."""

    def __init__(
        self,
        vocab_size: int,
        n_train_entities: int,
        ff: int = 378,
        d_sigma: int = D_SIGMA,
        d_mu: int = D_MU,
        h_dim: int = H_DIM,
        n_ops: int = N_OPS,
        s_init: float = S_INIT,
    ) -> None:
        super().__init__()
        self.d_sigma = int(d_sigma)
        self.d_mu = int(d_mu)
        self.emb = nn.Embedding(int(vocab_size), D_MODEL, padding_idx=PAD)
        self.pos = nn.Embedding(MAX_LEN, D_MODEL)
        self.sigma_trunk = Trunk(ff=ff)
        self.w_sigma = nn.Linear(D_MODEL, self.d_sigma, bias=False)
        self.w_g = nn.Linear(self.d_sigma, self.d_sigma, bias=True)
        self.w_phi = nn.Linear(self.d_mu, self.d_sigma, bias=False)
        self.transition = StableTransition(
            d_sigma=self.d_sigma, h_dim=h_dim, n_ops=n_ops, n_classes=N_STATE, s_init=s_init
        )
        # Train-only free entity prototypes (L2-normalized on forward).
        self.entity_bank = nn.Embedding(int(n_train_entities), self.d_mu)
        _init_named(self)
        nn.init.normal_(self.entity_bank.weight, mean=0.0, std=1.0)
        self._renorm_entities()
        bind_row_norm(self)

    def _renorm_entities(self) -> None:
        with torch.no_grad():
            nrm = self.entity_bank.weight.norm(dim=1, keepdim=True).clamp_min(1e-8)
            self.entity_bank.weight.copy_(self.entity_bank.weight / nrm)

    def normalized_entity_bank(self) -> torch.Tensor:
        w = self.entity_bank.weight
        return w / w.norm(dim=-1, keepdim=True).clamp_min(1e-8)

    def encode_sentences(self, tokens: torch.Tensor) -> torch.Tensor:
        pad_mask = tokens.eq(PAD)
        pos = torch.arange(tokens.shape[1], device=tokens.device).clamp(max=MAX_LEN - 1)
        hidden = self.emb(tokens) + self.pos(pos)
        raw = self.w_sigma(self.sigma_trunk(hidden, pad_mask))
        # Unit-normalize sigma_t so causal self-consistency MSE cannot explode when ||A(h_t)|| < 1.
        return raw / raw.norm(dim=-1, keepdim=True).clamp_min(1e-8)

    def affine_parts(self, tokens: torch.Tensor) -> dict[str, torch.Tensor]:
        """Compute strictly m-independent causal sequence parts: sigma, b_t, B_t, alphas, mixed."""
        b, t_len, length = tokens.shape
        sigma = self.encode_sentences(tokens.reshape(b * t_len, length)).view(b, t_len, self.d_sigma)
        g_t = torch.sigmoid(self.w_g(sigma))  # (B, T, d_sigma)
        ops = self.transition.bank.operators()  # (R, d_sigma, d_sigma)
        w_phi = self.w_phi.weight  # (d_sigma, d_mu)

        h = torch.zeros(b, self.transition.h_dim, device=tokens.device, dtype=sigma.dtype)
        b_prev = torch.zeros(b, self.d_sigma, device=tokens.device, dtype=sigma.dtype)
        b_list, B_list, alpha_list, mixed_list = [], [], [], []
        for t in range(t_len):
            s_t = sigma[:, t, :]
            inp = torch.cat([s_t, s_t - b_prev], dim=-1)
            h = self.transition.gru(inp, h)
            alpha = torch.softmax(self.transition.w_alpha(h), dim=-1)
            mixed = torch.einsum("br,rij->bij", alpha, ops)  # (B, d_sigma, d_sigma)
            b_t = torch.bmm(mixed, s_t.unsqueeze(-1)).squeeze(-1)  # (B, d_sigma)
            # B_t = A(h_t) diag(g_t) W_phi  -> (B, d_sigma, d_mu)
            scaled_phi = g_t[:, t, :].unsqueeze(-1) * w_phi.unsqueeze(0)  # (B, d_sigma, d_mu)
            B_t = torch.bmm(mixed, scaled_phi)  # (B, d_sigma, d_mu)
            b_prev = b_t
            b_list.append(b_t)
            B_list.append(B_t)
            alpha_list.append(alpha)
            mixed_list.append(mixed)

        return {
            "sigma": sigma,                           # (B, T, d_sigma)
            "b": torch.stack(b_list, dim=1),          # (B, T, d_sigma)
            "B": torch.stack(B_list, dim=1),          # (B, T, d_sigma, d_mu)
            "alphas": torch.stack(alpha_list, dim=1), # (B, T, R)
            "mixed": torch.stack(mixed_list, dim=1),  # (B, T, d_sigma, d_sigma)
        }

    def predict_with_m(self, b_t: torch.Tensor, B_t: torch.Tensor, m: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """b_t: (..., d_sigma), B_t: (..., d_sigma, d_mu), m: (..., d_mu) -> (sigma_hat, logits)."""
        sigma_hat = b_t + torch.einsum("...ij,...j->...i", B_t, m)
        logits = self.transition.readout(sigma_hat)
        return sigma_hat, logits


def param_breakdown(model: AffineStableRLSModel) -> dict[str, int]:
    total = 0
    emb = 0
    entity_bank = 0
    non_emb_trunk = 0
    for name, param in model.named_parameters():
        n = int(param.numel())
        total += n
        if name.endswith("emb.weight") or name.endswith("pos.weight"):
            emb += n
        elif "entity_bank" in name:
            entity_bank += n
        else:
            non_emb_trunk += n
    return {
        "total": total,
        "emb": emb,
        "entity_bank": entity_bank,
        "non_emb": non_emb_trunk,
    }


def assert_non_emb_band(model: AffineStableRLSModel) -> dict[str, int]:
    rep = param_breakdown(model)
    if not (NON_EMB_LO <= rep["non_emb"] <= NON_EMB_HI):
        raise RuntimeError(f"RLS non_emb={rep['non_emb']} outside [{NON_EMB_LO}, {NON_EMB_HI}]")
    return rep


def group_trajectories(
    rows: list[dict[str, Any]],
    entity_to_id: dict[str, int],
) -> list[dict[str, Any]]:
    by_key: dict[tuple[str, str], list[tuple[int, dict[str, Any]]]] = defaultdict(list)
    for idx, row in enumerate(rows):
        if row.get("is_negative") or row.get("is_mod_frag"):
            continue
        by_key[(str(row["para_id"]), str(row["entity"]))].append((idx, row))
    trajs: list[dict[str, Any]] = []
    for (para_id, entity) in sorted(by_key.keys(), key=lambda kv: (int(kv[0]) if kv[0].isdigit() else 0, kv[0], kv[1])):
        items = sorted(by_key[(para_id, entity)], key=lambda kv: int(kv[1]["step"]))
        orig_indices = [kv[0] for kv in items]
        rlist = [kv[1] for kv in items]
        toks = np.stack([np.asarray(r["token_ids"], dtype=np.int64) for r in rlist], axis=0)
        next_y = np.asarray([int(r["next_state"]) for r in rlist], dtype=np.int64)
        cur_y = np.asarray([int(r["state"]) for r in rlist], dtype=np.int64)
        ent_id = entity_to_id.get(entity, -1)
        trajs.append(
            {
                "para_id": para_id,
                "entity": entity,
                "ent_id": int(ent_id),
                "is_seen": bool(ent_id >= 0),
                "orig_indices": orig_indices,
                "tokens": toks,
                "next_y": next_y,
                "cur_y": cur_y,
                "length": int(len(rlist)),
            }
        )
    return trajs


def _pad_traj_batch(
    batch: list[dict[str, Any]],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    b = len(batch)
    t_max = max(tr["length"] for tr in batch)
    tokens = np.full((b, t_max, MAX_LEN), PAD, dtype=np.int64)
    next_y = np.full((b, t_max), -100, dtype=np.int64)
    mask = np.zeros((b, t_max), dtype=bool)
    ent_ids = np.asarray([tr["ent_id"] for tr in batch], dtype=np.int64)
    for i, tr in enumerate(batch):
        t = tr["length"]
        tokens[i, :t] = tr["tokens"]
        next_y[i, :t] = tr["next_y"]
        mask[i, :t] = True
    return (
        torch.tensor(tokens, dtype=torch.long, device=device),
        torch.tensor(next_y, dtype=torch.long, device=device),
        torch.tensor(mask, dtype=torch.bool, device=device),
        torch.tensor(ent_ids, dtype=torch.long, device=device),
    )


def compute_rls_train_loss(
    model: AffineStableRLSModel,
    batch: list[dict[str, Any]],
    device: torch.device,
    *,
    beta_self_cons: float = 0.25,
    scramble_cur_y: bool = False,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Train loss = next-step 5-way CE (y_{t+1}) + beta * MSE(sigma_hat_{t+1}(m_e), sg(sigma_{t+1}))."""
    if scramble_cur_y:
        _ = [(tr["cur_y"] + 1) % N_STATE for tr in batch]
    tokens, next_y, mask, ent_ids = _pad_traj_batch(batch, device)
    parts = model.affine_parts(tokens)
    bank = model.normalized_entity_bank()
    m_e = bank[ent_ids]  # (B, d_mu)
    m_seq = m_e.unsqueeze(1).expand(-1, tokens.shape[1], -1)  # (B, T, d_mu)
    sigma_hat, logits = model.predict_with_m(parts["b"], parts["B"], m_seq)
    ce = nn.functional.cross_entropy(logits.reshape(-1, N_STATE), next_y.reshape(-1), ignore_index=-100)

    # Causal latent self-consistency for t = 0..T-2 where step t+1 is valid.
    if tokens.shape[1] >= 2:
        valid_pair = mask[:, :-1] & mask[:, 1:]
        if bool(valid_pair.any()):
            pred_next = sigma_hat[:, :-1, :][valid_pair]
            target_next = parts["sigma"][:, 1:, :].detach()[valid_pair]
            sc_mse = (pred_next - target_next).pow(2).sum(dim=-1).mean()
        else:
            sc_mse = torch.zeros((), device=device, dtype=ce.dtype)
    else:
        sc_mse = torch.zeros((), device=device, dtype=ce.dtype)

    loss = ce + float(beta_self_cons) * sc_mse
    return loss, parts


def train_rls_model(
    bundle: ProParaBundle,
    gates: dict[str, Any],
    seed: int,
) -> tuple[AffineStableRLSModel, dict[str, int], dict[str, Any]]:
    device = get_device()
    fit = gates["fit"]
    arm_seed = int(gates["arm_seed"])
    seed_torch(10_000 * int(seed) + arm_seed)

    train_ents = sorted(bundle.train_entities)
    entity_to_id = {e: i for i, e in enumerate(train_ents)}
    model = AffineStableRLSModel(
        bundle.vocab_size,
        len(train_ents),
        ff=int(gates["ff"]),
        d_sigma=int(gates["d_sigma"]),
        d_mu=int(gates["d_mu"]),
        h_dim=int(gates["h_dim"]),
        n_ops=int(gates["n_ops"]),
        s_init=float(gates["s_init"]),
    ).to(device)
    pinfo = assert_non_emb_band(model)

    train_trajs = group_trajectories(bundle.train, entity_to_id)
    opt = torch.optim.Adam(
        model.parameters(),
        lr=float(fit["lr"]),
        betas=tuple(fit["betas"]),
        eps=float(fit["eps"]),
    )
    rng = np.random.default_rng(int(seed) * 100 + arm_seed)
    epochs = int(fit["epochs"])
    batch_trajs = int(fit["batch_trajs"])
    beta = float(fit["beta_self_cons"])
    clip = float(fit["clip"])

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    losses: list[float] = []
    for _ep in range(epochs):
        model.train()
        order = rng.permutation(len(train_trajs))
        ep_total = torch.zeros((), device=device)
        steps = 0
        for start in range(0, len(order), batch_trajs):
            idxs = order[start : start + batch_trajs]
            batch = [train_trajs[int(i)] for i in idxs]
            loss, _ = compute_rls_train_loss(model, batch, device, beta_self_cons=beta)
            if not torch.isfinite(loss):
                raise RuntimeError(f"nonfinite RLS train loss seed={seed}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), clip)
            opt.step()
            restore_row_norm(model)
            model._renorm_entities()
            ep_total = ep_total + loss.detach()
            steps += 1
        losses.append(float(ep_total.detach() / max(steps, 1)))
    wall_s = float(time.perf_counter() - t0)
    peak_bytes = int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
    model.transition.bank.assert_stable(tol=1e-5)
    return model, entity_to_id, {
        "loss_history": losses,
        "wall_clock_s": wall_s,
        "peak_vram_bytes": peak_bytes,
        "params": pinfo,
        "n_train_entities": len(train_ents),
    }


def _solve_ridge_np(G: np.ndarray, u: np.ndarray, gamma: float, clip_norm: float | None) -> np.ndarray:
    d = G.shape[0]
    m = np.linalg.solve(G + float(gamma) * np.eye(d, dtype=np.float64), u)
    if clip_norm is not None:
        nrm = float(np.linalg.norm(m))
        if nrm > float(clip_norm):
            m = m * (float(clip_norm) / max(nrm, 1e-12))
    return m


@torch.no_grad()
def extract_affine_trajectories(
    model: AffineStableRLSModel,
    rows: list[dict[str, Any]],
    entity_to_id: dict[str, int],
    batch_trajs: int = 32,
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    """Precompute frozen m-independent (sigma, b, B) arrays per trajectory + spectral report."""
    model.eval()
    device = next(model.parameters()).device
    trajs = group_trajectories(rows, entity_to_id)
    mixed_all = []
    ent_by_step: dict[int, list[float]] = defaultdict(list)

    out_trajs: list[dict[str, Any]] = []
    for start in range(0, len(trajs), int(batch_trajs)):
        batch = trajs[start : start + int(batch_trajs)]
        tokens, _ny, _mask, _eid = _pad_traj_batch(batch, device)
        parts = model.affine_parts(tokens)
        sg = parts["sigma"].detach().cpu().numpy().astype(np.float64)
        bt = parts["b"].detach().cpu().numpy().astype(np.float64)
        Bt = parts["B"].detach().cpu().numpy().astype(np.float64)
        al = parts["alphas"].detach().clamp_min(1e-12)
        ent = -(al * al.log()).sum(dim=-1).cpu().numpy()
        mx = parts["mixed"].detach()
        for i, tr in enumerate(batch):
            t_len = tr["length"]
            clone = dict(tr)
            clone["sigma"] = sg[i, :t_len]
            clone["b"] = bt[i, :t_len]
            clone["B"] = Bt[i, :t_len]
            clone["cur_states"] = [int(rows[idx]["state"]) for idx in tr["orig_indices"]]
            out_trajs.append(clone)
            for t in range(t_len):
                ent_by_step[t].append(float(ent[i, t]))
            mixed_all.append(mx[i, :t_len])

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
    return out_trajs, spectral


@torch.no_grad()
def run_rls_inference(
    model: AffineStableRLSModel,
    rows: list[dict[str, Any]],
    trajs: list[dict[str, Any]],
    *,
    mode: str,
    gamma: float,
    clip_norm: float | None,
    mdl_lambda: float = 0.0,
) -> dict[str, Any]:
    """Strictly backprop-free causal inference under rls_off / rls_on_episodic / rls_on_persistent."""
    assert mode in ("rls_off", "rls_on_episodic", "rls_on_persistent")
    model.eval()
    w_readout = model.transition.readout.weight.detach().cpu().numpy().astype(np.float64)  # (5, d_sigma)
    b_readout = model.transition.readout.bias.detach().cpu().numpy().astype(np.float64)    # (5,)
    train_bank = model.normalized_entity_bank().detach().cpu().numpy().astype(np.float64)

    n_rows = len(rows)
    logits_out = np.zeros((n_rows, N_STATE), dtype=np.float64)
    next_y = np.asarray([int(r["next_state"]) for r in rows], dtype=np.int64)
    cur_y = np.asarray([int(r["state"]) for r in rows], dtype=np.int64)
    trans_y = np.asarray([int(r["action_id"]) for r in rows], dtype=np.int64)

    # Persistent memory M_persist[entity] = (G, u, m_star)
    persist: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    seen_para_counts: dict[str, int] = defaultdict(int)
    para2_plus_held_indices: list[int] = []
    held_t_ge_1_indices: list[int] = []

    step_mdl_records: list[dict[str, Any]] = []
    para_mdl_records: list[dict[str, Any]] = []
    final_m_by_held: dict[str, np.ndarray] = {}

    for tr in trajs:
        t_len = tr["length"]
        ent = tr["entity"]
        is_seen = tr["is_seen"]
        sigma = tr["sigma"]
        b = tr["b"]
        B = tr["B"]
        cur_states = tr["cur_states"]

        if not is_seen:
            seen_para_counts[ent] += 1
            if seen_para_counts[ent] >= 2:
                para2_plus_held_indices.extend(tr["orig_indices"])
            if t_len >= 2:
                held_t_ge_1_indices.extend(tr["orig_indices"][1:])

        if is_seen:
            m_fixed = train_bank[tr["ent_id"]]
            for t, orig_idx in enumerate(tr["orig_indices"]):
                s_hat = b[t] + B[t] @ m_fixed
                logits_out[orig_idx] = w_readout @ s_hat + b_readout
            # Shadow causal RLS pass solely to score STATE_ABSENT steps for Stage-3a-matched MDL AUROC.
            if mode != "rls_off" and t_len >= 2:
                G_sh = np.zeros((D_MU, D_MU), dtype=np.float64)
                u_sh = np.zeros(D_MU, dtype=np.float64)
                m_sh = np.zeros(D_MU, dtype=np.float64)
                for t in range(1, t_len):
                    err_null = float(np.sum((sigma[t] - b[t - 1]) ** 2))
                    err_m = float(np.sum((sigma[t] - (b[t - 1] + B[t - 1] @ m_sh)) ** 2))
                    delta_mdl = err_null - err_m
                    r_prev = sigma[t] - b[t - 1]
                    G_sh = G_sh + B[t - 1].T @ B[t - 1]
                    u_sh = u_sh + B[t - 1].T @ r_prev
                    m_sh = _solve_ridge_np(G_sh, u_sh, gamma, clip_norm)
                    ridge_gain = float(np.dot(u_sh, m_sh))
                    if int(cur_states[t]) == int(STATE_ABSENT):
                        step_mdl_records.append(
                            {
                                "t": int(t),
                                "delta_mdl": delta_mdl,
                                "ridge_gain": ridge_gain,
                                "is_absent": True,
                                "is_held": False,
                            }
                        )
            continue

        # Held entity inference (strictly causal, ZERO test labels)
        if mode == "rls_off":
            m_zero = np.zeros(D_MU, dtype=np.float64)
            for t, orig_idx in enumerate(tr["orig_indices"]):
                s_hat = b[t] + B[t] @ m_zero
                logits_out[orig_idx] = w_readout @ s_hat + b_readout
            continue

        # Episodic or Persistent RLS
        if mode == "rls_on_persistent" and ent in persist:
            G_cur, u_cur, m_cur = (
                persist[ent][0].copy(),
                persist[ent][1].copy(),
                persist[ent][2].copy(),
            )
        else:
            G_cur = np.zeros((D_MU, D_MU), dtype=np.float64)
            u_cur = np.zeros(D_MU, dtype=np.float64)
            m_cur = np.zeros(D_MU, dtype=np.float64)

        para_mdls: list[float] = []
        para_has_present = False
        for t, orig_idx in enumerate(tr["orig_indices"]):
            if t >= 1:
                # 1) Score prequential MDL compression gain of m_{t-1}^* on unseen sentence x_t
                err_null = float(np.sum((sigma[t] - b[t - 1]) ** 2))
                err_m = float(np.sum((sigma[t] - (b[t - 1] + B[t - 1] @ m_cur)) ** 2))
                delta_mdl = err_null - err_m
                # Closed-form Ridge objective gain up to t-1: u^T m
                r_prev = sigma[t] - b[t - 1]
                G_cur = G_cur + B[t - 1].T @ B[t - 1]
                u_cur = u_cur + B[t - 1].T @ r_prev
                m_cur = _solve_ridge_np(G_cur, u_cur, gamma, clip_norm)
                ridge_gain = float(np.dot(u_cur, m_cur))
                is_absent = int(cur_states[t]) == int(STATE_ABSENT)
                if not is_absent:
                    para_has_present = True
                para_mdls.append(delta_mdl)
                step_mdl_records.append(
                    {
                        "t": int(t),
                        "delta_mdl": delta_mdl,
                        "ridge_gain": ridge_gain,
                        "is_absent": is_absent,
                        "is_held": True,
                    }
                )
            else:
                if int(cur_states[0]) != int(STATE_ABSENT):
                    para_has_present = True

            s_hat = b[t] + B[t] @ m_cur
            logits_out[orig_idx] = w_readout @ s_hat + b_readout

        if para_mdls:
            mean_mdl = float(np.mean(para_mdls))
            para_mdl_records.append({"entity": ent, "mean_mdl": mean_mdl, "has_present": para_has_present})
            if mode == "rls_on_persistent" and mean_mdl > float(mdl_lambda):
                persist[ent] = (G_cur, u_cur, m_cur)
        if float(np.linalg.norm(m_cur)) > 0.0:
            final_m_by_held[ent] = m_cur.copy()

    preds = {
        "state_logits": logits_out,
        "next_state_target": next_y,
        "state_target": cur_y,
        "trans_pred": np.zeros(n_rows, dtype=np.int64),
        "trans_target": trans_y,
    }
    scored = score_predictions(rows, preds)

    # Held t >= 1 slice
    if held_t_ge_1_indices:
        idx = np.asarray(held_t_ge_1_indices, dtype=np.int64)
        pr = np.argmax(logits_out[idx], axis=1).astype(np.int64)
        scored["slices"]["held_t_ge_1"] = {
            "acc": accuracy(pr, next_y[idx]),
            "macro_f1": macro_f1(pr, next_y[idx], N_STATE),
            "nll": nll_from_logits(logits_out[idx], next_y[idx]),
            "n": int(len(idx)),
        }
    else:
        scored["slices"]["held_t_ge_1"] = {"acc": float("nan"), "macro_f1": float("nan"), "nll": float("nan"), "n": 0}

    # Paragraph-2+ held slice
    if para2_plus_held_indices:
        idx2 = np.asarray(para2_plus_held_indices, dtype=np.int64)
        pr2 = np.argmax(logits_out[idx2], axis=1).astype(np.int64)
        scored["slices"]["held_para2_plus"] = {
            "acc": accuracy(pr2, next_y[idx2]),
            "macro_f1": macro_f1(pr2, next_y[idx2], N_STATE),
            "nll": nll_from_logits(logits_out[idx2], next_y[idx2]),
            "n": int(len(idx2)),
        }
    else:
        scored["slices"]["held_para2_plus"] = {"acc": float("nan"), "macro_f1": float("nan"), "nll": float("nan"), "n": 0}

    # MDL diagnostics
    mdl_stats: dict[str, Any] = {
        "n_multi_para_held_entities": int(sum(1 for c in seen_para_counts.values() if c >= 2)),
        "n_para2_plus_trajs": int(sum(max(0, c - 1) for c in seen_para_counts.values())),
        "n_persisted_entities": int(len(persist)),
    }
    if step_mdl_records:
        # Stage-3a-matched: held-entity present (is_held & ~is_absent) vs all entity-absent (is_absent).
        s1 = np.asarray([r["delta_mdl"] for r in step_mdl_records], dtype=np.float64)
        g1 = np.asarray([r["ridge_gain"] for r in step_mdl_records], dtype=np.float64)
        y1 = np.asarray([0 if r["is_absent"] else 1 for r in step_mdl_records], dtype=np.int64)
        mdl_stats["step_t_ge_1_mdl_auroc"] = auroc(s1, y1)
        mdl_stats["step_t_ge_1_ridge_gain_auroc"] = auroc(g1, y1)
        mdl_stats["n_step_t_ge_1_present"] = int(np.sum(y1 == 1))
        mdl_stats["n_step_t_ge_1_absent"] = int(np.sum(y1 == 0))

        # Held-only subset (held-present vs held-absent)
        h_recs = [r for r in step_mdl_records if r.get("is_held", True)]
        if h_recs:
            sh = np.asarray([r["delta_mdl"] for r in h_recs], dtype=np.float64)
            yh = np.asarray([0 if r["is_absent"] else 1 for r in h_recs], dtype=np.int64)
            mdl_stats["held_only_t_ge_1_mdl_auroc"] = auroc(sh, yh) if (np.any(yh == 1) and np.any(yh == 0)) else float("nan")

        t2 = [r for r in step_mdl_records if r["t"] >= 2]
        if t2:
            s2 = np.asarray([r["delta_mdl"] for r in t2], dtype=np.float64)
            y2 = np.asarray([0 if r["is_absent"] else 1 for r in t2], dtype=np.int64)
            mdl_stats["step_t_ge_2_mdl_auroc"] = auroc(s2, y2) if (np.any(y2 == 1) and np.any(y2 == 0)) else float("nan")
        else:
            mdl_stats["step_t_ge_2_mdl_auroc"] = float("nan")

        pos_scores = s1[y1 == 1]
        neg_scores = s1[y1 == 0]
        mdl_stats["birth_rate_at_lambda"] = float(np.mean(pos_scores > float(mdl_lambda))) if pos_scores.size else float("nan")
        mdl_stats["fp_rate_at_lambda"] = float(np.mean(neg_scores > float(mdl_lambda))) if neg_scores.size else float("nan")

    if para_mdl_records:
        pm = np.asarray([r["mean_mdl"] for r in para_mdl_records], dtype=np.float64)
        py = np.asarray([1 if r["has_present"] else 0 for r in para_mdl_records], dtype=np.int64)
        mdl_stats["para_mean_mdl_auroc"] = auroc(pm, py) if (np.any(py == 1) and np.any(py == 0)) else float("nan")
        mdl_stats["para_birth_rate_at_lambda"] = float(np.mean(pm > float(mdl_lambda)))

    return {
        "metrics": scored,
        "mdl": mdl_stats,
        "final_m_by_held": final_m_by_held,
        "step_mdl_records": step_mdl_records,
    }


def select_rls_on_dev(
    model: AffineStableRLSModel,
    dev_rows: list[dict[str, Any]],
    entity_to_id: dict[str, int],
    gates: dict[str, Any],
) -> dict[str, Any]:
    """Tune (gamma, clip_norm) and MDL threshold lambda strictly on ProPara dev split."""
    dev_trajs, _ = extract_affine_trajectories(model, dev_rows, entity_to_id)
    grid = gates["rls_grid"]
    best = None
    for gamma in grid["gammas"]:
        for c in grid["clip_norms"]:
            res = run_rls_inference(
                model,
                dev_rows,
                dev_trajs,
                mode="rls_on_episodic",
                gamma=float(gamma),
                clip_norm=float(c) if c is not None else None,
                mdl_lambda=0.0,
            )
            held_sl = res["metrics"]["slices"]["held"]
            score = (float(held_sl["acc"]), -float(held_sl["nll"]))
            if best is None or score > best[0]:
                best = (score, float(gamma), float(c) if c is not None else None, res)
    assert best is not None
    _, best_gamma, best_clip, best_res = best

    # Calibrate lambda on dev Youden's J (present vs absent on t >= 1)
    recs = best_res["step_mdl_records"]
    best_lam = 0.0
    if recs:
        vals = np.asarray([r["delta_mdl"] for r in recs], dtype=np.float64)
        ys = np.asarray([0 if r["is_absent"] else 1 for r in recs], dtype=np.int64)
        if np.any(ys == 1) and np.any(ys == 0):
            cands = np.quantile(vals, np.linspace(0.1, 0.9, 17))
            best_j = -1.0
            for lam in cands:
                tpr = float(np.mean(vals[ys == 1] > lam))
                fpr = float(np.mean(vals[ys == 0] > lam))
                j = tpr - fpr
                if j > best_j:
                    best_j = j
                    best_lam = float(lam)
    return {
        "gamma": best_gamma,
        "clip_norm": best_clip,
        "mdl_lambda": best_lam,
        "dev_held_acc": float(best_res["metrics"]["slices"]["held"]["acc"]),
        "dev_held_nll": float(best_res["metrics"]["slices"]["held"]["nll"]),
    }


def semantic_gist_check(
    model: AffineStableRLSModel,
    entity_to_id: dict[str, int],
    final_m_by_held: dict[str, np.ndarray],
    top_n_entities: int = 10,
    top_k_neighbors: int = 3,
) -> list[dict[str, Any]]:
    """Nearest train-entity prototypes for 10 invented held-entity vectors m*."""
    id_to_ent = {i: e for e, i in entity_to_id.items()}
    bank = model.normalized_entity_bank().detach().cpu().numpy().astype(np.float64)
    # Sort held entities deterministically by ||m*|| descending so informative entities appear.
    items = sorted(
        final_m_by_held.items(),
        key=lambda kv: (-float(np.linalg.norm(kv[1])), kv[0]),
    )[: int(top_n_entities)]
    out = []
    for ent, m_vec in items:
        nrm = float(np.linalg.norm(m_vec))
        m_u = m_vec / max(nrm, 1e-8)
        sims = bank @ m_u
        top_idx = np.argsort(-sims)[: int(top_k_neighbors)]
        out.append(
            {
                "held_entity": ent,
                "m_norm": nrm,
                "top_train_neighbors": [
                    {"entity": id_to_ent[int(idx)], "cosine": float(sims[int(idx)])}
                    for idx in top_idx
                ],
            }
        )
    return out


def verify_affine_identity(model: AffineStableRLSModel, trajs: list[dict[str, Any]], device: torch.device) -> float:
    """Assert max|sigma_hat(m) - (b_t + B_t m)| < 1e-5."""
    model.eval()
    tokens, _ny, _m, _eid = _pad_traj_batch(trajs[:4], device)
    with torch.no_grad():
        parts = model.affine_parts(tokens)
        m = torch.randn(tokens.shape[0], model.d_mu, device=device)
        m_seq = m.unsqueeze(1).expand(-1, tokens.shape[1], -1)
        s_hat, _ = model.predict_with_m(parts["b"], parts["B"], m_seq)
        manual = parts["b"] + torch.bmm(
            parts["B"].reshape(-1, model.d_sigma, model.d_mu),
            m_seq.reshape(-1, model.d_mu, 1),
        ).reshape_as(parts["b"])
        return float((s_hat - manual).abs().max().item())


def verify_y_test_invariance(
    model: AffineStableRLSModel,
    rows: list[dict[str, Any]],
    entity_to_id: dict[str, int],
) -> float:
    """Assert scrambling y_test leaves invented m_t^* bit-for-bit identical (gap == 0.0)."""
    trajs_a, _ = extract_affine_trajectories(model, rows, entity_to_id)
    res_a = run_rls_inference(model, rows, trajs_a, mode="rls_on_episodic", gamma=1.0, clip_norm=None)
    scrambled_rows = []
    for r in rows:
        clone = dict(r)
        clone["state"] = (int(r["state"]) + 2) % N_STATE
        clone["next_state"] = (int(r["next_state"]) + 3) % N_STATE
        scrambled_rows.append(clone)
    trajs_b, _ = extract_affine_trajectories(model, scrambled_rows, entity_to_id)
    res_b = run_rls_inference(model, scrambled_rows, trajs_b, mode="rls_on_episodic", gamma=1.0, clip_norm=None)
    gaps = [
        float(np.max(np.abs(res_a["final_m_by_held"][k] - res_b["final_m_by_held"][k])))
        for k in res_a["final_m_by_held"]
    ]
    return max(gaps) if gaps else 0.0


@torch.no_grad()
def future_peek_rls(
    model: AffineStableRLSModel,
    traj: dict[str, Any],
    device: torch.device,
) -> float:
    """Perturb sentence x_1 (t=1); check step-0 m_0^* and step-0 logits are unchanged <= 1e-5."""
    model.eval()
    t0, _ny, _m, _eid = _pad_traj_batch([traj], device)
    p0 = model.affine_parts(t0)
    _, l0 = model.predict_with_m(p0["b"][0, 0], p0["B"][0, 0], torch.zeros(model.d_mu, device=device))

    t1 = t0.clone()
    if t1.shape[1] >= 2:
        t1[0, 1] = torch.roll(t1[0, 1], shifts=3)
    p1 = model.affine_parts(t1)
    _, l1 = model.predict_with_m(p1["b"][0, 0], p1["B"][0, 0], torch.zeros(model.d_mu, device=device))
    return float((l0 - l1).abs().max().item())
