"""Models and evaluation for Stage 4a Baselines: 4a-CausalTF & 4a-Stable-ZeroMeta."""

from __future__ import annotations

import os
import time
from typing import Any

import numpy as np
import torch
from torch import nn

from imm_latent_physics_world.world import (
    ENT_ID_START,
    MAX_LEN,
    N_STATES,
    PAD,
    T_STEPS,
    UNK_ENT,
)

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
torch.set_num_threads(1)

D_MODEL = 64
D_SIGMA = 32
H_DIM = 32
N_OPS = 8
N_HEAD = 4
FF_CAUSAL = 203
FF_ZEROMETA = 382
S_INIT = 2.0
EMB_STD = 0.2
OTHER_STD = 0.02

NON_EMB_TARGET = 85750
NON_EMB_LO = 81500
NON_EMB_HI = 90000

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


class CausalBlock(nn.Module):
    def __init__(self, ff: int = FF_CAUSAL) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(D_MODEL)
        self.wq = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.wk = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.wv = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.wo = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.ln2 = nn.LayerNorm(D_MODEL)
        self.ff1 = nn.Linear(D_MODEL, int(ff), bias=False)
        self.ff2 = nn.Linear(int(ff), D_MODEL, bias=False)

    def forward(self, hidden: torch.Tensor, causal_pad_mask: torch.Tensor) -> torch.Tensor:
        x = self.ln1(hidden)
        q = _heads(self.wq(x))
        k = _heads(self.wk(x))
        v = _heads(self.wv(x))
        scale = (D_MODEL // N_HEAD) ** 0.5
        logits = (q @ k.transpose(-1, -2)) / scale
        logits = logits.masked_fill(causal_pad_mask, -1e9)
        w = torch.softmax(logits, dim=-1)
        hidden = hidden + self.wo(_merge(w @ v))
        y = self.ln2(hidden)
        hidden = hidden + self.ff2(nn.functional.gelu(self.ff1(y)))
        return hidden


class CausalTFModel(nn.Module):
    """2-layer Causal Transformer with clause-index positional encoding across <=12 clauses."""

    def __init__(self, vocab_size: int, ff: int = FF_CAUSAL) -> None:
        super().__init__()
        self.emb = nn.Embedding(int(vocab_size), D_MODEL, padding_idx=PAD)
        self.cpos = nn.Embedding(2 * T_STEPS, D_MODEL)
        self.blocks = nn.ModuleList([CausalBlock(ff=ff), CausalBlock(ff=ff)])
        self.readout = nn.Linear(D_MODEL, N_STATES, bias=True)

    def param_breakdown(self) -> dict[str, int]:
        total = sum(int(p.numel()) for p in self.parameters())
        emb = int(self.emb.weight.numel() + self.cpos.weight.numel())
        return {"total": total, "emb": emb, "non_emb": total - emb}

    def forward_clauses(self, seq: torch.Tensor) -> torch.Tensor:
        """seq: [B, K, L] -> logits [B, K, N_STATES] strictly clause-causal."""
        b, k, l = seq.shape
        cid = torch.arange(k, device=seq.device).view(1, k, 1)
        hidden = (self.emb(seq) + self.cpos(cid)).view(b, k * l, D_MODEL)

        c_idx = torch.arange(k, device=seq.device).repeat_interleave(l)
        causal_invalid = c_idx.unsqueeze(0) > c_idx.unsqueeze(1)
        pad_key = (seq.view(b, k * l) == PAD).unsqueeze(1).unsqueeze(2)
        mask = causal_invalid.unsqueeze(0).unsqueeze(0) | pad_key

        for blk in self.blocks:
            hidden = blk(hidden, mask)

        clause_tokens = hidden.view(b, k, l, D_MODEL)
        valid = (seq != PAD).to(dtype=hidden.dtype).unsqueeze(-1)
        pooled = (clause_tokens * valid).sum(dim=2) / valid.sum(dim=2).clamp_min(1.0)
        return self.readout(pooled)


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
        logits = (q @ k.transpose(-1, -2)) / scale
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
                raise RuntimeError(f"Unstable operator A_r: max|lambda|={float(mags.max())}")
            if mixed is not None and mixed.numel() > 0:
                mm = torch.linalg.eigvals(mixed.reshape(-1, self.d_sigma, self.d_sigma)).abs()
                if float(mm.max()) > 1.0 + tol:
                    raise RuntimeError(f"Unstable mixed A(h): max|lambda|={float(mm.max())}")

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
                flat = mixed.reshape(-1, self.d_sigma, self.d_sigma)
                mm = torch.linalg.eigvals(flat).abs()
                ms = torch.linalg.svdvals(flat)
                rep["mixed_mean_eig_mag"] = float(mm.mean().item())
                rep["mixed_max_eig_mag"] = float(mm.max().item())
                rep["mixed_frac_contractive_lt_090"] = float((mm < 0.90).float().mean().item())
                rep["mixed_max_spectral_norm"] = float(ms[:, 0].max().item())
            return rep


class StableZeroMetaModel(nn.Module):
    """Pure StableMatrix baseline with ZERO persistent entity memory bank."""

    def __init__(self, vocab_size: int, ff: int = FF_ZEROMETA) -> None:
        super().__init__()
        self.emb = nn.Embedding(int(vocab_size), D_MODEL, padding_idx=PAD)
        self.trunk = Trunk(ff=ff)
        self.w_sigma = nn.Linear(D_MODEL, D_SIGMA, bias=False)
        self.ln_sigma = nn.LayerNorm(D_SIGMA)
        self.bank = StableOperatorBank(d_sigma=D_SIGMA, n_ops=N_OPS, s_init=S_INIT)
        self.gru = nn.GRUCell(2 * D_SIGMA, H_DIM)
        self.w_alpha = nn.Linear(H_DIM, N_OPS, bias=True)
        self.readout = nn.Linear(D_SIGMA, N_STATES, bias=True)

    def param_breakdown(self) -> dict[str, int]:
        total = sum(int(p.numel()) for p in self.parameters())
        emb = int(self.emb.weight.numel())
        return {"total": total, "emb": emb, "non_emb": total - emb}

    def forward_para(self, seq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, t_len, l = seq.shape
        hidden = self.emb(seq).view(b * t_len, l, D_MODEL)
        flat_pad = (seq == PAD).view(b * t_len, l)
        sigma_seq = self.ln_sigma(self.w_sigma(self.trunk(hidden, flat_pad))).view(b, t_len, D_SIGMA)

        ops = self.bank.operators()
        h = torch.zeros(b, H_DIM, device=seq.device, dtype=sigma_seq.dtype)
        z_prev = torch.zeros(b, D_SIGMA, device=seq.device, dtype=sigma_seq.dtype)
        logits_list = []
        a_list = []
        alpha_list = []
        for t in range(t_len):
            s_t = sigma_seq[:, t, :]
            h = self.gru(torch.cat([s_t, s_t - z_prev], dim=-1), h)
            alpha_t = torch.softmax(self.w_alpha(h), dim=-1)
            a_t = torch.einsum("br,rij->bij", alpha_t, ops)
            z_next = torch.bmm(a_t, s_t.unsqueeze(-1)).squeeze(-1)
            logits_list.append(self.readout(z_next))
            a_list.append(a_t)
            alpha_list.append(alpha_t)
            z_prev = z_next
        return (
            torch.stack(logits_list, dim=1),
            torch.stack(a_list, dim=1),
            torch.stack(alpha_list, dim=1),
        )


def assert_param_band(breakdown: dict[str, int], label: str) -> None:
    ne = int(breakdown["non_emb"])
    if not (NON_EMB_LO <= ne <= NON_EMB_HI):
        raise AssertionError(
            f"{label} non_emb={ne} outside [{NON_EMB_LO}, {NON_EMB_HI}] (target {NON_EMB_TARGET})"
        )


def _mask_tokens_torch(tokens: torch.Tensor) -> torch.Tensor:
    out = tokens.clone()
    out[out >= ENT_ID_START] = UNK_ENT
    return out


def train_causaltf(
    vocab_size: int,
    p1_tok_gpu: torch.Tensor,
    p2_tok_gpu: torch.Tensor,
    p1_tgt_gpu: torch.Tensor,
    p2_tgt_gpu: torch.Tensor,
    seed: int,
    epochs: int = 80,
    batch_size: int = 64,
    lr: float = 0.003,
    lr_min: float = 0.0003,
    weight_decay: float = 0.001,
    mask_prob: float = 0.5,
) -> tuple[CausalTFModel, dict[str, float]]:
    seed_torch(seed)
    dev = get_device()
    model = CausalTFModel(vocab_size=vocab_size, ff=FF_CAUSAL).to(dev)
    assert_param_band(model.param_breakdown(), "4a-CausalTF")

    seq_full = torch.cat([p1_tok_gpu, p2_tok_gpu], dim=1)  # [N, 2T, L]
    tgt_full = torch.cat([p1_tgt_gpu, p2_tgt_gpu], dim=1)  # [N, 2T]
    n = seq_full.shape[0]

    opt = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=int(epochs), eta_min=float(lr_min))
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 911)

    t0 = time.perf_counter()
    loss_first = 0.0
    loss_last = 0.0
    for ep in range(int(epochs)):
        perm = torch.randperm(n, generator=gen).to(dev)
        ep_loss = 0.0
        nb = 0
        for s0 in range(0, n, int(batch_size)):
            idx = perm[s0 : s0 + int(batch_size)]
            xb = seq_full[idx].clone()
            yb = tgt_full[idx]
            mask_ep = torch.rand((xb.shape[0], 1, 1), generator=gen).to(dev) < float(mask_prob)
            xb = torch.where(mask_ep & (xb >= ENT_ID_START), torch.full_like(xb, UNK_ENT), xb)
            opt.zero_grad(set_to_none=True)
            logits = model.forward_clauses(xb)
            loss = nn.functional.cross_entropy(logits.reshape(-1, N_STATES), yb.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_loss += float(loss.item())
            nb += 1
        sched.step()
        if ep == 0:
            loss_first = ep_loss / max(nb, 1)
        loss_last = ep_loss / max(nb, 1)

    return model, {
        "loss_first": float(loss_first),
        "loss_last": float(loss_last),
        "wall_clock_s": float(time.perf_counter() - t0),
    }


def train_zerometa(
    vocab_size: int,
    p1_tok_gpu: torch.Tensor,
    p2_tok_gpu: torch.Tensor,
    p1_tgt_gpu: torch.Tensor,
    p2_tgt_gpu: torch.Tensor,
    seed: int,
    epochs: int = 80,
    batch_size: int = 64,
    lr: float = 0.003,
    lr_min: float = 0.0003,
    weight_decay: float = 0.0001,
    mask_prob: float = 0.25,
) -> tuple[StableZeroMetaModel, dict[str, float]]:
    seed_torch(seed)
    dev = get_device()
    model = StableZeroMetaModel(vocab_size=vocab_size, ff=FF_ZEROMETA).to(dev)
    assert_param_band(model.param_breakdown(), "4a-Stable-ZeroMeta")

    seq_all = torch.cat([p1_tok_gpu, p2_tok_gpu], dim=0)  # [2N, T, L]
    tgt_all = torch.cat([p1_tgt_gpu, p2_tgt_gpu], dim=0)  # [2N, T]
    n = seq_all.shape[0]

    opt = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=int(epochs), eta_min=float(lr_min))
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 912)

    t0 = time.perf_counter()
    loss_first = 0.0
    loss_last = 0.0
    for ep in range(int(epochs)):
        perm = torch.randperm(n, generator=gen).to(dev)
        ep_loss = 0.0
        nb = 0
        for s0 in range(0, n, int(batch_size)):
            idx = perm[s0 : s0 + int(batch_size)]
            xb = seq_all[idx].clone()
            yb = tgt_all[idx]
            mask_ep = torch.rand((xb.shape[0], 1, 1), generator=gen).to(dev) < float(mask_prob)
            xb = torch.where(mask_ep & (xb >= ENT_ID_START), torch.full_like(xb, UNK_ENT), xb)
            opt.zero_grad(set_to_none=True)
            logits, _, _ = model.forward_para(xb)
            loss = nn.functional.cross_entropy(logits.reshape(-1, N_STATES), yb.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_loss += float(loss.item())
            nb += 1
        sched.step()
        if ep == 0:
            loss_first = ep_loss / max(nb, 1)
        loss_last = ep_loss / max(nb, 1)

    return model, {
        "loss_first": float(loss_first),
        "loss_last": float(loss_last),
        "wall_clock_s": float(time.perf_counter() - t0),
    }


def _slice_stats(logits: np.ndarray, targets: np.ndarray) -> dict[str, float]:
    flat_l = logits.reshape(-1, N_STATES)
    flat_t = targets.reshape(-1)
    preds = flat_l.argmax(axis=-1)
    acc = float((preds == flat_t).mean())
    mx = flat_l.max(axis=-1, keepdims=True)
    log_z = mx[:, 0] + np.log(np.exp(flat_l - mx).sum(axis=-1))
    tgt_l = flat_l[np.arange(flat_t.shape[0]), flat_t]
    nll = float((log_z - tgt_l).mean())
    return {"acc": acc, "nll": nll, "n": int(flat_t.shape[0])}


def compute_split_slices(
    p1_logits: np.ndarray,
    p2_logits: np.ndarray,
    p1_tgt: np.ndarray,
    p2_tgt: np.ndarray,
) -> dict[str, dict[str, float]]:
    return {
        "p1_t0": _slice_stats(p1_logits[:, 0], p1_tgt[:, 0]),
        "p1_t2_5": _slice_stats(p1_logits[:, 2:], p1_tgt[:, 2:]),
        "p1_all": _slice_stats(p1_logits, p1_tgt),
        "p2_t0": _slice_stats(p2_logits[:, 0], p2_tgt[:, 0]),
        "p2_all": _slice_stats(p2_logits, p2_tgt),
        "all": _slice_stats(
            np.concatenate([p1_logits, p2_logits], axis=1),
            np.concatenate([p1_tgt, p2_tgt], axis=1),
        ),
    }


@torch.no_grad()
def eval_causaltf_modes(
    model: CausalTFModel,
    splits: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, bool]],
) -> tuple[dict[str, Any], dict[str, Any], float]:
    model.eval()
    single_res: dict[str, Any] = {}
    concat_res: dict[str, Any] = {}
    max_peek = 0.0

    for name, (p1_x, p2_x, p1_y, p2_y, mask_ent) in splits.items():
        x1 = _mask_tokens_torch(p1_x) if mask_ent else p1_x
        x2 = _mask_tokens_torch(p2_x) if mask_ent else p2_x

        l1_single = model.forward_clauses(x1).detach().cpu().numpy()
        l2_single = model.forward_clauses(x2).detach().cpu().numpy()

        x12 = torch.cat([x1, x2], dim=1)
        l12 = model.forward_clauses(x12)
        l1_cat = l12[:, :T_STEPS].detach().cpu().numpy()
        l2_cat = l12[:, T_STEPS:].detach().cpu().numpy()

        x12_pert = x12.clone()
        x12_pert[:, T_STEPS, :] = UNK_ENT
        l12_pert = model.forward_clauses(x12_pert)
        max_peek = max(max_peek, float((l12[:, :T_STEPS] - l12_pert[:, :T_STEPS]).abs().max().item()))

        y1_np = p1_y.detach().cpu().numpy()
        y2_np = p2_y.detach().cpu().numpy()
        single_res[name] = compute_split_slices(l1_single, l2_single, y1_np, y2_np)
        concat_res[name] = compute_split_slices(l1_cat, l2_cat, y1_np, y2_np)

    return single_res, concat_res, max_peek


@torch.no_grad()
def eval_zerometa(
    model: StableZeroMetaModel,
    splits: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, bool]],
) -> tuple[dict[str, Any], dict[str, float], float]:
    model.eval()
    res: dict[str, Any] = {}
    mixed_all = []
    alpha_all = []
    max_peek = 0.0

    for name, (p1_x, p2_x, p1_y, p2_y, mask_ent) in splits.items():
        x1 = _mask_tokens_torch(p1_x) if mask_ent else p1_x
        x2 = _mask_tokens_torch(p2_x) if mask_ent else p2_x
        l1, a1, al1 = model.forward_para(x1)
        l2, a2, al2 = model.forward_para(x2)
        mixed_all.extend([a1, a2])
        alpha_all.extend([al1, al2])

        x1_pert = x1.clone()
        x1_pert[:, -1, :] = UNK_ENT
        l1_pert, _, _ = model.forward_para(x1_pert)
        max_peek = max(max_peek, float((l1[:, :-1] - l1_pert[:, :-1]).abs().max().item()))

        res[name] = compute_split_slices(
            l1.detach().cpu().numpy(),
            l2.detach().cpu().numpy(),
            p1_y.detach().cpu().numpy(),
            p2_y.detach().cpu().numpy(),
        )

    mixed_cat = torch.cat(mixed_all, dim=0)
    model.bank.assert_stable(mixed_cat)
    spectral = model.bank.spectral_report(mixed_cat)
    alpha_cat = torch.cat(alpha_all, dim=0).clamp_min(1e-8)
    ent = -(alpha_cat * alpha_cat.log()).sum(dim=-1)
    spectral["mixing_entropy_mean"] = float(ent.mean().item())
    spectral["mixing_entropy_by_step"] = [float(x) for x in ent.mean(dim=0).cpu().tolist()]
    return res, spectral, max_peek
