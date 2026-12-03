"""Models, deterministic training, causal RLS inference, MDL audit, and Gist Check for Stage 5a FB15k-237."""

from __future__ import annotations

import os
import time
from typing import Any

import numpy as np
import torch
from torch import nn

from imm_stage5a_fb15k237.dataset import (
    K_TAILS,
    MAX_LEN,
    PAD,
    T1_STEPS,
    T2_STEPS,
    UNK_ENT,
    FB15k237Bundle,
    SessionSplit,
    load_entity2text,
)

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
torch.set_num_threads(1)

D_MODEL = 64
N_HEAD = 4
D_SIGMA = 48
D_MU = 24
H_DIM = 48
N_OPS = 8
MLP_HIDDEN = 64
S_INIT = 2.0
EMB_STD = 0.2
OTHER_STD = 0.02

FF_CAUSALTF = 307
FF_ZEROMETA = 381
FF_OBSRLS_SIGMA = 137
FF_OBSRLS_OBS = 64

NON_EMB_LO = 114000
NON_EMB_HI = 126000

_DEVICE = torch.device("cpu")
_DEVICE_NAME = "cpu"


def configure_cuda_determinism() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.set_num_threads(1)
    if not torch.cuda.is_available():
        return
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except TypeError:  # pragma: no cover
        torch.use_deterministic_algorithms(True)


def set_device(device: str | torch.device = "cuda:0") -> torch.device:
    global _DEVICE, _DEVICE_NAME
    configure_cuda_determinism()
    dev = torch.device(str(device))
    if dev.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(f"CUDA unavailable for {dev}")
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
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "mkl_num_threads": os.environ.get("MKL_NUM_THREADS"),
        "threads": int(torch.get_num_threads()),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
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
        if "ln_" in name or ".ln1." in name or ".ln2." in name:
            if name.endswith("weight"):
                nn.init.ones_(param)
            else:
                nn.init.zeros_(param)
            continue
        if name.startswith("emb.") or name.startswith("pos.") or name.startswith("cpos.") or "train_entity_bank" in name:
            _init_matrix(param, EMB_STD)
        else:
            _init_matrix(param, OTHER_STD)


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


def mask_entity_tokens_torch(seq: torch.Tensor, ent_tok_start: int) -> torch.Tensor:
    out = seq.clone()
    out[out >= int(ent_tok_start)] = UNK_ENT
    return out


class CausalBlock(nn.Module):
    def __init__(self, ff: int = FF_CAUSALTF) -> None:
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
    """5a-CausalTF: 2-layer clause-causal Transformer supporting SingleSession & ConcatICL."""

    def __init__(self, vocab_size: int, ff: int = FF_CAUSALTF) -> None:
        super().__init__()
        self.emb = nn.Embedding(int(vocab_size), D_MODEL, padding_idx=PAD)
        # Up to T1 + 1 (x_close) + T2 = 9 clauses
        self.cpos = nn.Embedding(T1_STEPS + 1 + T2_STEPS, D_MODEL)
        self.blocks = nn.ModuleList([CausalBlock(ff=ff), CausalBlock(ff=ff)])
        self.readout = nn.Linear(D_MODEL, K_TAILS, bias=True)
        _init_named(self)

    def param_breakdown(self) -> dict[str, int]:
        total = sum(int(p.numel()) for p in self.parameters())
        emb = int(self.emb.weight.numel() + self.cpos.weight.numel())
        return {"total": total, "emb": emb, "entity_bank": 0, "non_emb": total - emb}

    def forward_clauses(self, seq: torch.Tensor) -> torch.Tensor:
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


def make_mlp_out(d_sigma: int = D_SIGMA, mlp_hidden: int = MLP_HIDDEN, n_classes: int = K_TAILS) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(int(d_sigma), int(mlp_hidden)),
        nn.GELU(),
        nn.Linear(int(mlp_hidden), int(n_classes)),
    )


class StableZeroMetaModel(nn.Module):
    """5a-Stable-ZeroMeta: d_sigma=48, R=8, h_dim=48, shared 2-layer MLP_out, zero persistent bank."""

    def __init__(
        self,
        vocab_size: int,
        ff: int = FF_ZEROMETA,
        d_sigma: int = D_SIGMA,
        n_ops: int = N_OPS,
        h_dim: int = H_DIM,
        mlp_hidden: int = MLP_HIDDEN,
        s_init: float = S_INIT,
    ) -> None:
        super().__init__()
        self.d_sigma = int(d_sigma)
        self.h_dim = int(h_dim)
        self.emb = nn.Embedding(int(vocab_size), D_MODEL, padding_idx=PAD)
        self.pos = nn.Embedding(MAX_LEN, D_MODEL)
        self.trunk = Trunk(ff=ff)
        self.w_sigma = nn.Linear(D_MODEL, self.d_sigma, bias=False)
        self.ln_sigma = nn.LayerNorm(self.d_sigma)
        self.bank = StableOperatorBank(d_sigma=self.d_sigma, n_ops=n_ops, s_init=s_init)
        self.gru = nn.GRUCell(2 * self.d_sigma, self.h_dim)
        self.w_alpha = nn.Linear(self.h_dim, n_ops, bias=True)
        self.readout = make_mlp_out(self.d_sigma, mlp_hidden, K_TAILS)
        _init_named(self)

    def param_breakdown(self) -> dict[str, int]:
        total = sum(int(p.numel()) for p in self.parameters())
        emb = int(self.emb.weight.numel() + self.pos.weight.numel())
        return {"total": total, "emb": emb, "entity_bank": 0, "non_emb": total - emb}

    def forward_para(self, seq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, t_len, l = seq.shape
        pos_ids = torch.arange(l, device=seq.device).view(1, 1, l)
        hidden = (self.emb(seq) + self.pos(pos_ids)).view(b * t_len, l, D_MODEL)
        flat_pad = (seq == PAD).view(b * t_len, l)
        sigma_seq = self.ln_sigma(self.w_sigma(self.trunk(hidden, flat_pad))).view(b, t_len, self.d_sigma)

        ops = self.bank.operators()
        h = torch.zeros(b, self.h_dim, device=seq.device, dtype=sigma_seq.dtype)
        z_prev = torch.zeros(b, self.d_sigma, device=seq.device, dtype=sigma_seq.dtype)
        logits_list, a_list, alpha_list = [], [], []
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


class ObsRLSModel(nn.Module):
    """5a-ObsRLS: d_mu=24, d_sigma=48, full-clause E_obs, shared 2-layer MLP_out."""

    def __init__(
        self,
        vocab_size: int,
        n_train_entities: int,
        ent_tok_start: int,
        *,
        ff_sigma: int = FF_OBSRLS_SIGMA,
        ff_obs: int = FF_OBSRLS_OBS,
        d_sigma: int = D_SIGMA,
        d_mu: int = D_MU,
        h_dim: int = H_DIM,
        n_ops: int = N_OPS,
        mlp_hidden: int = MLP_HIDDEN,
        s_init: float = S_INIT,
    ) -> None:
        super().__init__()
        self.d_sigma = int(d_sigma)
        self.d_mu = int(d_mu)
        self.h_dim = int(h_dim)
        self.ent_tok_start = int(ent_tok_start)

        self.emb = nn.Embedding(int(vocab_size), D_MODEL, padding_idx=PAD)
        self.pos = nn.Embedding(MAX_LEN, D_MODEL)

        self.sigma_trunk = Trunk(ff=ff_sigma)
        self.w_sigma = nn.Linear(D_MODEL, self.d_sigma, bias=False)
        self.ln_sigma = nn.LayerNorm(self.d_sigma)

        self.obs_trunk = Trunk(ff=ff_obs)
        self.w_obs = nn.Linear(D_MODEL, self.d_sigma, bias=False)
        self.ln_obs = nn.LayerNorm(self.d_sigma)

        self.w_g = nn.Linear(self.d_sigma, self.d_sigma, bias=True)
        self.w_phi = nn.Linear(self.d_mu, self.d_sigma, bias=False)
        self.bank = StableOperatorBank(d_sigma=self.d_sigma, n_ops=n_ops, s_init=s_init)
        self.gru = nn.GRUCell(2 * self.d_sigma, self.h_dim)
        self.w_alpha = nn.Linear(self.h_dim, n_ops, bias=True)
        self.readout = make_mlp_out(self.d_sigma, mlp_hidden, K_TAILS)

        self.train_entity_bank = nn.Embedding(int(n_train_entities), self.d_mu)
        _init_named(self)

    def param_breakdown(self) -> dict[str, int]:
        total = sum(int(p.numel()) for p in self.parameters())
        emb = int(self.emb.weight.numel() + self.pos.weight.numel())
        ent_bank = int(self.train_entity_bank.weight.numel())
        return {
            "total": total,
            "emb": emb,
            "entity_bank": ent_bank,
            "non_emb": total - emb - ent_bank,
        }

    def encode_sigma(self, seq: torch.Tensor) -> torch.Tensor:
        masked = mask_entity_tokens_torch(seq, self.ent_tok_start)
        b, t_len, l = masked.shape
        pos_ids = torch.arange(l, device=seq.device).view(1, 1, l)
        hidden = (self.emb(masked) + self.pos(pos_ids)).view(b * t_len, l, D_MODEL)
        pad_mask = (masked == PAD).view(b * t_len, l)
        return self.ln_sigma(self.w_sigma(self.sigma_trunk(hidden, pad_mask))).view(b, t_len, self.d_sigma)

    def encode_obs_full(self, seq: torch.Tensor) -> torch.Tensor:
        """Full-clause E_obs encoder receiving ALL tokens with zero span/prefix masks."""
        b, t_len, l = seq.shape
        pos_ids = torch.arange(l, device=seq.device).view(1, 1, l)
        hidden = (self.emb(seq) + self.pos(pos_ids)).view(b * t_len, l, D_MODEL)
        pad_mask = (seq == PAD).view(b * t_len, l)
        return self.ln_obs(self.w_obs(self.obs_trunk(hidden, pad_mask))).view(b, t_len, self.d_sigma)

    def affine_rollout(
        self, query_seq: torch.Tensor, full_seq_for_obs: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        sigma_seq = self.encode_sigma(query_seq)
        b, t_len, _ = sigma_seq.shape
        ops = self.bank.operators()
        h = torch.zeros(b, self.h_dim, device=query_seq.device, dtype=sigma_seq.dtype)
        b_prev = torch.zeros(b, self.d_sigma, device=query_seq.device, dtype=sigma_seq.dtype)
        w_phi = self.w_phi.weight

        b_list, B_list, a_list, al_list = [], [], [], []
        for t in range(t_len):
            s_t = sigma_seq[:, t, :]
            h = self.gru(torch.cat([s_t, s_t - b_prev], dim=-1), h)
            alpha_t = torch.softmax(self.w_alpha(h), dim=-1)
            a_t = torch.einsum("br,rij->bij", alpha_t, ops)
            g_t = torch.sigmoid(self.w_g(s_t))
            b_t = torch.bmm(a_t, s_t.unsqueeze(-1)).squeeze(-1)
            gw = g_t.unsqueeze(-1) * w_phi.unsqueeze(0)
            B_t = torch.bmm(a_t, gw)
            b_list.append(b_t)
            B_list.append(B_t)
            a_list.append(a_t)
            al_list.append(alpha_t)
            b_prev = b_t

        obs_src = full_seq_for_obs if full_seq_for_obs is not None else query_seq
        obs_seq = self.encode_obs_full(obs_src)
        return (
            sigma_seq,
            torch.stack(b_list, dim=1),
            torch.stack(B_list, dim=1),
            obs_seq,
            torch.stack(a_list, dim=1),
            torch.stack(al_list, dim=1),
        )

    def predict_from_m(
        self, b_seq: torch.Tensor, B_seq: torch.Tensor, m: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        z_hat = b_seq + torch.einsum("btdm,bm->btd", B_seq, m)
        return z_hat, self.readout(z_hat)


def assert_param_band(breakdown: dict[str, int], label: str, lo: int = NON_EMB_LO, hi: int = NON_EMB_HI) -> None:
    ne = int(breakdown["non_emb"])
    if not (lo <= ne <= hi):
        raise AssertionError(f"{label} non_emb={ne} outside [{lo}, {hi}]")


def _reset_cuda_peak(dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)


def _get_cuda_peak(dev: torch.device) -> int:
    return int(torch.cuda.max_memory_allocated(dev)) if dev.type == "cuda" else 0


def train_causaltf(
    bundle: FB15k237Bundle,
    gates: dict[str, Any],
    seed: int,
) -> tuple[CausalTFModel, dict[str, Any]]:
    fit = gates["fit_baselines"]
    seed_torch(int(seed) * 100 + 11)
    dev = get_device()
    model = CausalTFModel(vocab_size=bundle.vocab_size, ff=int(gates["ff_causaltf"])).to(dev)
    pinfo = model.param_breakdown()
    assert_param_band(pinfo, "5a-CausalTF", int(gates["non_emb_lo"]), int(gates["non_emb_hi"]))

    s1_x = torch.tensor(bundle.train.s1_tokens, dtype=torch.long, device=dev)  # [N, 6, 5]
    s2_x = torch.tensor(bundle.train.s2_tokens[:, :T2_STEPS], dtype=torch.long, device=dev)  # [N, 3, 5]
    seq_full = torch.cat([s1_x, s2_x], dim=1)  # [N, 9, 5]

    s1_y = torch.tensor(bundle.train.s1_targets, dtype=torch.long, device=dev)  # [N, 5]
    s2_y = torch.tensor(bundle.train.s2_targets, dtype=torch.long, device=dev)  # [N, 3]
    close_y = torch.full((s1_y.shape[0], 1), -100, dtype=torch.long, device=dev)
    tgt_full = torch.cat([s1_y, close_y, s2_y], dim=1)  # [N, 9]

    n = seq_full.shape[0]
    epochs = int(fit["epochs"])
    batch_size = int(fit["batch_size"])
    mask_prob = float(fit["mask_prob_tf"])
    clip = float(fit["clip"])

    opt = torch.optim.AdamW(model.parameters(), lr=float(fit["lr"]), weight_decay=float(fit["weight_decay_tf"]))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=float(fit["lr_min"]))
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 911)

    _reset_cuda_peak(dev)
    t0 = time.perf_counter()
    loss_first = loss_last = 0.0
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n, generator=gen).to(dev)
        ep_loss = 0.0
        nb = 0
        for s0 in range(0, n, batch_size):
            idx = perm[s0 : s0 + batch_size]
            xb = seq_full[idx].clone()
            yb = tgt_full[idx]
            mask_ep = torch.rand((xb.shape[0], 1, 1), generator=gen).to(dev) < mask_prob
            xb = torch.where(mask_ep & (xb >= bundle.ent_tok_start), torch.full_like(xb, UNK_ENT), xb)

            opt.zero_grad(set_to_none=True)
            logits = model.forward_clauses(xb)
            loss = nn.functional.cross_entropy(logits.reshape(-1, K_TAILS), yb.reshape(-1), ignore_index=-100)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            opt.step()
            ep_loss += float(loss.item())
            nb += 1
        sched.step()
        if ep == 0:
            loss_first = ep_loss / max(nb, 1)
        loss_last = ep_loss / max(nb, 1)

    return model, {
        "params": pinfo,
        "loss_first": float(loss_first),
        "loss_last": float(loss_last),
        "wall_clock_s": float(time.perf_counter() - t0),
        "peak_vram_bytes": _get_cuda_peak(dev),
    }


def train_zerometa(
    bundle: FB15k237Bundle,
    gates: dict[str, Any],
    seed: int,
) -> tuple[StableZeroMetaModel, dict[str, Any]]:
    fit = gates["fit_baselines"]
    seed_torch(int(seed) * 100 + 22)
    dev = get_device()
    model = StableZeroMetaModel(
        vocab_size=bundle.vocab_size,
        ff=int(gates["ff_zerometa"]),
        d_sigma=int(gates["d_sigma"]),
        n_ops=int(gates["n_ops"]),
        h_dim=int(gates["h_dim"]),
        mlp_hidden=int(gates["mlp_hidden"]),
        s_init=float(gates["s_init"]),
    ).to(dev)
    pinfo = model.param_breakdown()
    assert_param_band(pinfo, "5a-Stable-ZeroMeta", int(gates["non_emb_lo"]), int(gates["non_emb_hi"]))

    s1_x = torch.tensor(bundle.train.s1_tokens[:, :T1_STEPS], dtype=torch.long, device=dev)  # [N, 5, 5]
    s1_y = torch.tensor(bundle.train.s1_targets, dtype=torch.long, device=dev)              # [N, 5]
    s2_x = torch.tensor(bundle.train.s2_tokens[:, :T2_STEPS], dtype=torch.long, device=dev) # [N, 3, 5]
    s2_y = torch.tensor(bundle.train.s2_targets, dtype=torch.long, device=dev)              # [N, 3]

    # Pad S2 to T1_STEPS with PAD / ignore_index=-100 so both sessions train uniformly
    n = s1_x.shape[0]
    s2_x_pad = torch.full((n, T1_STEPS, MAX_LEN), PAD, dtype=torch.long, device=dev)
    s2_x_pad[:, :T2_STEPS] = s2_x
    s2_y_pad = torch.full((n, T1_STEPS), -100, dtype=torch.long, device=dev)
    s2_y_pad[:, :T2_STEPS] = s2_y

    seq_all = torch.cat([s1_x, s2_x_pad], dim=0)
    tgt_all = torch.cat([s1_y, s2_y_pad], dim=0)
    total_n = seq_all.shape[0]

    epochs = int(fit["epochs"])
    batch_size = int(fit["batch_size"])
    mask_prob = float(fit["mask_prob_zm"])
    clip = float(fit["clip"])

    opt = torch.optim.AdamW(model.parameters(), lr=float(fit["lr"]), weight_decay=float(fit["weight_decay_zm"]))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=float(fit["lr_min"]))
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 912)

    _reset_cuda_peak(dev)
    t0 = time.perf_counter()
    loss_first = loss_last = 0.0
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(total_n, generator=gen).to(dev)
        ep_loss = 0.0
        nb = 0
        for s0 in range(0, total_n, batch_size):
            idx = perm[s0 : s0 + batch_size]
            xb = seq_all[idx].clone()
            yb = tgt_all[idx]
            mask_ep = torch.rand((xb.shape[0], 1, 1), generator=gen).to(dev) < mask_prob
            xb = torch.where(mask_ep & (xb >= bundle.ent_tok_start), torch.full_like(xb, UNK_ENT), xb)

            opt.zero_grad(set_to_none=True)
            logits, _, _ = model.forward_para(xb)
            loss = nn.functional.cross_entropy(logits.reshape(-1, K_TAILS), yb.reshape(-1), ignore_index=-100)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            opt.step()
            ep_loss += float(loss.item())
            nb += 1
        sched.step()
        if ep == 0:
            loss_first = ep_loss / max(nb, 1)
        loss_last = ep_loss / max(nb, 1)

    model.bank.assert_stable(tol=float(gates["eig_tol"]))
    return model, {
        "params": pinfo,
        "loss_first": float(loss_first),
        "loss_last": float(loss_last),
        "wall_clock_s": float(time.perf_counter() - t0),
        "peak_vram_bytes": _get_cuda_peak(dev),
    }


def train_obsrls(
    bundle: FB15k237Bundle,
    gates: dict[str, Any],
    seed: int,
) -> tuple[ObsRLSModel, dict[str, Any]]:
    fit = gates["fit_obsrls"]
    seed_torch(int(seed) * 100 + 33)
    dev = get_device()
    model = ObsRLSModel(
        vocab_size=bundle.vocab_size,
        n_train_entities=len(bundle.train_entities),
        ent_tok_start=bundle.ent_tok_start,
        ff_sigma=int(gates["ff_obsrls_sigma"]),
        ff_obs=int(gates["ff_obsrls_obs"]),
        d_sigma=int(gates["d_sigma"]),
        d_mu=int(gates["d_mu"]),
        h_dim=int(gates["h_dim"]),
        n_ops=int(gates["n_ops"]),
        mlp_hidden=int(gates["mlp_hidden"]),
        s_init=float(gates["s_init"]),
    ).to(dev)
    pinfo = model.param_breakdown()
    assert_param_band(pinfo, "5a-ObsRLS", int(gates["non_emb_lo"]), int(gates["non_emb_hi"]))

    s1_x_full = torch.tensor(bundle.train.s1_tokens, dtype=torch.long, device=dev)  # [N, 6, 5]
    s1_y = torch.tensor(bundle.train.s1_targets, dtype=torch.long, device=dev)      # [N, 5]
    s2_x_full = torch.tensor(bundle.train.s2_tokens, dtype=torch.long, device=dev)  # [N, 4, 5]
    s2_y = torch.tensor(bundle.train.s2_targets, dtype=torch.long, device=dev)      # [N, 3]
    ent_ids = torch.tensor(bundle.train.entity_local_ids, dtype=torch.long, device=dev)

    n = s1_x_full.shape[0]
    epochs = int(fit["epochs"])
    batch_size = int(fit["batch_size"])
    warmup = int(fit["nuc_warmup_epochs"])
    lambda_nuc = float(fit["lambda_nuc"])
    beta_b = float(fit["beta_b"])
    beta_obs = float(fit["beta_obs"])
    beta_sc = float(fit["beta_sc"])
    beta_m_reg = float(fit["beta_m_reg"])
    clip = float(fit["clip"])

    opt = torch.optim.Adam(model.parameters(), lr=float(fit["lr"]))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=float(fit["lr_min"]))
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 933)

    _reset_cuda_peak(dev)
    t0 = time.perf_counter()
    loss_first = loss_last = 0.0
    for ep in range(epochs):
        model.train()
        ramp = min(1.0, (ep + 1) / float(warmup)) if warmup > 0 else 1.0
        nuc_w = lambda_nuc * ramp
        perm = torch.randperm(n, generator=gen).to(dev)
        ep_loss = 0.0
        nb = 0
        for s0 in range(0, n, batch_size):
            idx = perm[s0 : s0 + batch_size]
            eb = ent_ids[idx]
            m_e = model.train_entity_bank(eb)

            opt.zero_grad(set_to_none=True)

            # Session 1 (T1=5 steps, 6 clauses including x_close)
            x1_f = s1_x_full[idx]
            y1 = s1_y[idx]
            _, b1, B1, o1_f, _, _ = model.affine_rollout(x1_f[:, :T1_STEPS], full_seq_for_obs=x1_f)
            z1, lg1_m = model.predict_from_m(b1, B1, m_e)
            lg1_b = model.readout(b1)
            o1_tgt_vec = o1_f[:, 1 : T1_STEPS + 1, :]
            lg1_obs = model.readout(o1_tgt_vec)

            # Session 2 (T2=3 steps, 4 clauses including x'_close for full training obs coverage)
            x2_f = s2_x_full[idx]
            y2 = s2_y[idx]
            _, b2, B2, o2_f, _, _ = model.affine_rollout(x2_f[:, :T2_STEPS], full_seq_for_obs=x2_f)
            z2, lg2_m = model.predict_from_m(b2, B2, m_e)
            lg2_b = model.readout(b2)
            o2_tgt_vec = o2_f[:, 1 : T2_STEPS + 1, :]
            lg2_obs = model.readout(o2_tgt_vec)

            ce_m = (
                nn.functional.cross_entropy(lg1_m.reshape(-1, K_TAILS), y1.reshape(-1)) * T1_STEPS
                + nn.functional.cross_entropy(lg2_m.reshape(-1, K_TAILS), y2.reshape(-1)) * T2_STEPS
            ) / float(T1_STEPS + T2_STEPS)
            ce_b = (
                nn.functional.cross_entropy(lg1_b.reshape(-1, K_TAILS), y1.reshape(-1)) * T1_STEPS
                + nn.functional.cross_entropy(lg2_b.reshape(-1, K_TAILS), y2.reshape(-1)) * T2_STEPS
            ) / float(T1_STEPS + T2_STEPS)
            ce_obs = (
                nn.functional.cross_entropy(lg1_obs.reshape(-1, K_TAILS), y1.reshape(-1)) * T1_STEPS
                + nn.functional.cross_entropy(lg2_obs.reshape(-1, K_TAILS), y2.reshape(-1)) * T2_STEPS
            ) / float(T1_STEPS + T2_STEPS)
            sc_mse = (
                nn.functional.mse_loss(z1, o1_tgt_vec.detach()) * T1_STEPS
                + nn.functional.mse_loss(z2, o2_tgt_vec.detach()) * T2_STEPS
            ) / float(T1_STEPS + T2_STEPS)
            reg_m = (m_e ** 2).mean()
            nuc = nuc_w * (
                torch.linalg.svdvals(model.train_entity_bank.weight).sum()
                + torch.linalg.svdvals(model.w_phi.weight).sum()
            )
            loss = ce_m + beta_b * ce_b + beta_obs * ce_obs + beta_sc * sc_mse + beta_m_reg * reg_m + nuc
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            opt.step()
            ep_loss += float(loss.item())
            nb += 1
        sched.step()
        if ep == 0:
            loss_first = ep_loss / max(nb, 1)
        loss_last = ep_loss / max(nb, 1)

    model.bank.assert_stable(tol=float(gates["eig_tol"]))
    return model, {
        "params": pinfo,
        "loss_first": float(loss_first),
        "loss_last": float(loss_last),
        "wall_clock_s": float(time.perf_counter() - t0),
        "peak_vram_bytes": _get_cuda_peak(dev),
    }


def _solve_ridge(G: torch.Tensor, u: torch.Tensor, gamma: float, m_clip: float | None) -> torch.Tensor:
    n, d, _ = G.shape
    eye = torch.eye(d, device=G.device, dtype=G.dtype).unsqueeze(0).expand(n, d, d)
    m = torch.linalg.solve(G + float(gamma) * eye, u.unsqueeze(-1)).squeeze(-1)
    if m_clip is not None:
        norms = m.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        scale = torch.clamp(float(m_clip) / norms, max=1.0)
        m = m * scale
    return m


def _score_block(logits: np.ndarray, targets: np.ndarray, valid_mask: np.ndarray) -> dict[str, float]:
    flat_l = logits.reshape(-1, K_TAILS)
    flat_y = targets.reshape(-1)
    flat_v = valid_mask.reshape(-1, K_TAILS)

    exact_top1 = float((np.argmax(flat_l, axis=1) == flat_y).mean())

    filt_l = flat_l.copy()
    # Mask out OTHER valid tails (leaving canonical target unmasked)
    other_valid = flat_v.copy()
    other_valid[np.arange(flat_y.shape[0]), flat_y] = False
    filt_l[other_valid] = -1e9
    filt_top1 = float((np.argmax(filt_l, axis=1) == flat_y).mean())
    top5 = np.argsort(-filt_l, axis=1)[:, :5]
    filt_top5 = float(np.mean(np.any(top5 == flat_y[:, None], axis=1)))

    mx = flat_l.max(axis=1, keepdims=True)
    log_z = mx[:, 0] + np.log(np.exp(flat_l - mx).sum(axis=1))
    nll = float((log_z - flat_l[np.arange(flat_y.shape[0]), flat_y]).mean())
    return {
        "filt_top1": filt_top1,
        "exact_top1": exact_top1,
        "filt_top5": filt_top5,
        "nll": nll,
        "n": int(flat_y.shape[0]),
    }


def compute_session_metrics(
    s1_logits: np.ndarray,
    s2_logits: np.ndarray,
    split: SessionSplit,
) -> dict[str, dict[str, float]]:
    return {
        "s1_t0": _score_block(s1_logits[:, 0:1], split.s1_targets[:, 0:1], split.s1_valid_mask[:, 0:1]),
        "s1_t2_4": _score_block(s1_logits[:, 2:], split.s1_targets[:, 2:], split.s1_valid_mask[:, 2:]),
        "s1_all": _score_block(s1_logits, split.s1_targets, split.s1_valid_mask),
        "s2_t0": _score_block(s2_logits[:, 0:1], split.s2_targets[:, 0:1], split.s2_valid_mask[:, 0:1]),
        "s2_all": _score_block(s2_logits, split.s2_targets, split.s2_valid_mask),
        "all": _score_block(
            np.concatenate([s1_logits, s2_logits], axis=1),
            np.concatenate([split.s1_targets, split.s2_targets], axis=1),
            np.concatenate([split.s1_valid_mask, split.s2_valid_mask], axis=1),
        ),
    }


@torch.no_grad()
def eval_causaltf(model: CausalTFModel, split: SessionSplit) -> tuple[dict[str, Any], dict[str, Any], float]:
    model.eval()
    dev = next(model.parameters()).device
    s1_x = torch.tensor(split.s1_tokens[:, :T1_STEPS], dtype=torch.long, device=dev)
    s1_close_x = torch.tensor(split.s1_tokens, dtype=torch.long, device=dev)  # [N, 6, 5]
    s2_x = torch.tensor(split.s2_tokens[:, :T2_STEPS], dtype=torch.long, device=dev)

    # SingleSession
    l1_single = model.forward_clauses(s1_x).cpu().numpy()
    l2_single = model.forward_clauses(s2_x).cpu().numpy()

    # ConcatICL: [S1 (0..4), x_close (5), S2 (6..8)]
    x12 = torch.cat([s1_close_x, s2_x], dim=1)
    l12 = model.forward_clauses(x12)
    l1_cat = l12[:, :T1_STEPS].cpu().numpy()
    l2_cat = l12[:, T1_STEPS + 1 :].cpu().numpy()

    # Future peek check: perturbing x_close / S2 must not change S1; perturbing S1[3] must not change S1[:3]
    x_pert1 = x12.clone()
    x_pert1[:, T1_STEPS:, :] = UNK_ENT
    l_pert1 = model.forward_clauses(x_pert1)
    peek1 = float((l12[:, :T1_STEPS] - l_pert1[:, :T1_STEPS]).abs().max().item())

    x_pert2 = x12.clone()
    x_pert2[:, 3, :] = UNK_ENT
    l_pert2 = model.forward_clauses(x_pert2)
    peek2 = float((l12[:, :3] - l_pert2[:, :3]).abs().max().item())

    return (
        compute_session_metrics(l1_single, l2_single, split),
        compute_session_metrics(l1_cat, l2_cat, split),
        max(peek1, peek2),
    )


@torch.no_grad()
def eval_zerometa(model: StableZeroMetaModel, split: SessionSplit) -> tuple[dict[str, Any], dict[str, Any], float]:
    model.eval()
    dev = next(model.parameters()).device
    s1_x = torch.tensor(split.s1_tokens[:, :T1_STEPS], dtype=torch.long, device=dev)
    s2_x = torch.tensor(split.s2_tokens[:, :T2_STEPS], dtype=torch.long, device=dev)

    l1, a1, al1 = model.forward_para(s1_x)
    l2, a2, al2 = model.forward_para(s2_x)

    x_pert = s1_x.clone()
    x_pert[:, 3, :] = UNK_ENT
    l_pert, _, _ = model.forward_para(x_pert)
    max_peek = float((l1[:, :3] - l_pert[:, :3]).abs().max().item())

    mixed_cat = torch.cat([a1.reshape(-1, model.d_sigma, model.d_sigma), a2.reshape(-1, model.d_sigma, model.d_sigma)], dim=0)
    model.bank.assert_stable(mixed_cat)
    spectral = model.bank.spectral_report(mixed_cat)
    al_cat = torch.cat([al1.reshape(-1, al1.shape[-1]), al2.reshape(-1, al2.shape[-1])], dim=0).clamp_min(1e-8)
    spectral["mixing_entropy_mean"] = float((-(al_cat * al_cat.log()).sum(dim=-1)).mean().item())

    return compute_session_metrics(l1.cpu().numpy(), l2.cpu().numpy(), split), spectral, max_peek


@torch.no_grad()
def infer_obsrls_split(
    model: ObsRLSModel,
    split: SessionSplit,
    *,
    gamma: float,
    m_clip: float | None,
    mdl_lambda: float,
) -> dict[str, Any]:
    """Run causal label-free RLS inference on Session 1 (with x_close) & Session 2."""
    model.eval()
    dev = next(model.parameters()).device
    s1_x_full = torch.tensor(split.s1_tokens, dtype=torch.long, device=dev)  # [N, 6, 5]
    s2_x = torch.tensor(split.s2_tokens[:, :T2_STEPS], dtype=torch.long, device=dev)  # [N, 3, 5]

    _, b1, B1, o1_f, a1, al1 = model.affine_rollout(s1_x_full[:, :T1_STEPS], full_seq_for_obs=s1_x_full)
    _, b2, B2, o2, a2, al2 = model.affine_rollout(s2_x, full_seq_for_obs=s2_x)

    n = s1_x_full.shape[0]
    d_mu = model.d_mu
    dtype = b1.dtype

    # S1 observations: o1_f[:, 1:6] reveals y_0..y_4 (where index 5 is x_close!)
    r1 = o1_f[:, 1 : T1_STEPS + 1, :] - b1  # [N, 5, d_sigma]
    btB1 = torch.matmul(B1.transpose(-1, -2), B1)  # [N, 5, d_mu, d_mu]
    btr1 = torch.matmul(B1.transpose(-1, -2), r1.unsqueeze(-1)).squeeze(-1)  # [N, 5, d_mu]

    # S2 observations: o2[:, 1:3] reveals y'_0, y'_1 (steps 0..1)
    r2 = o2[:, 1:T2_STEPS, :] - b2[:, :-1, :]  # [N, 2, d_sigma]
    btB2 = torch.matmul(B2[:, :-1].transpose(-1, -2), B2[:, :-1])  # [N, 2, d_mu, d_mu]
    btr2 = torch.matmul(B2[:, :-1].transpose(-1, -2), r2.unsqueeze(-1)).squeeze(-1)  # [N, 2, d_mu]

    # Label-free observed state proxy s_obs_t = argmax MLP_out(o_{t+1})
    s_obs1 = model.readout(o1_f[:, 1 : T1_STEPS + 1, :]).argmax(dim=-1)  # [N, 5]
    p_null1 = torch.log_softmax(model.readout(b1), dim=-1)                # [N, 5, K]

    G_ep = torch.zeros(n, d_mu, d_mu, device=dev, dtype=dtype)
    u_ep = torch.zeros(n, d_mu, device=dev, dtype=dtype)
    logits1_ep = []
    delta_mdl_nll = torch.zeros(n, device=dev, dtype=dtype)
    delta_mdl_res = torch.zeros(n, device=dev, dtype=dtype)

    for t in range(T1_STEPS):
        if t == 0:
            m_t = torch.zeros(n, d_mu, device=dev, dtype=dtype)
        else:
            G_ep = G_ep + btB1[:, t - 1]
            u_ep = u_ep + btr1[:, t - 1]
            m_t = _solve_ridge(G_ep, u_ep, gamma, m_clip)
        z_t = b1[:, t, :] + torch.bmm(B1[:, t], m_t.unsqueeze(-1)).squeeze(-1)
        lg_t = model.readout(z_t)
        logits1_ep.append(lg_t)

        # Prequential MDL gain on t=1..4 (predicting o1_{t+1} causally BEFORE updating with step t)
        if t >= 1:
            r_pred = torch.bmm(B1[:, t], m_t.unsqueeze(-1)).squeeze(-1)
            err_null = (r1[:, t] ** 2).sum(dim=-1)
            err_rls = ((r1[:, t] - r_pred) ** 2).sum(dim=-1)
            delta_mdl_res = delta_mdl_res + (err_null - err_rls)

            lp_rls = torch.log_softmax(lg_t, dim=-1)
            tgt_proxy = s_obs1[:, t].unsqueeze(-1)
            nll_null_t = -p_null1[:, t].gather(-1, tgt_proxy).squeeze(-1)
            nll_rls_t = -lp_rls.gather(-1, tgt_proxy).squeeze(-1)
            delta_mdl_nll = delta_mdl_nll + (nll_null_t - nll_rls_t)

    # Assimilate final S1 step (t=4, via x_close!) strictly AFTER y_4 prediction
    G_s1 = G_ep + btB1[:, T1_STEPS - 1]
    u_s1 = u_ep + btr1[:, T1_STEPS - 1]
    m_s1_star = _solve_ridge(G_s1, u_s1, gamma, m_clip)

    born = delta_mdl_nll > float(mdl_lambda)
    born_f = born.to(dtype=dtype).view(n, 1, 1)
    G2_per = G_s1 * born_f
    u2_per = u_s1 * born.to(dtype=dtype).view(n, 1)

    G2_ep = torch.zeros(n, d_mu, d_mu, device=dev, dtype=dtype)
    u2_ep = torch.zeros(n, d_mu, device=dev, dtype=dtype)
    logits2_ep, logits2_per = [], []
    m2_per = torch.zeros(n, d_mu, device=dev, dtype=dtype)

    for t in range(T2_STEPS):
        if t > 0:
            G2_ep = G2_ep + btB2[:, t - 1]
            u2_ep = u2_ep + btr2[:, t - 1]
            G2_per = G2_per + btB2[:, t - 1]
            u2_per = u2_per + btr2[:, t - 1]
        m2_ep = torch.zeros(n, d_mu, device=dev, dtype=dtype) if t == 0 else _solve_ridge(G2_ep, u2_ep, gamma, m_clip)
        m2_per = _solve_ridge(G2_per, u2_per, gamma, m_clip)
        if t == 0:
            m2_per = m2_per * born.to(dtype=dtype).view(n, 1)
        logits2_ep.append(model.readout(b2[:, t] + torch.bmm(B2[:, t], m2_ep.unsqueeze(-1)).squeeze(-1)))
        logits2_per.append(model.readout(b2[:, t] + torch.bmm(B2[:, t], m2_per.unsqueeze(-1)).squeeze(-1)))

    # Final unconditional S1+S2(t=0,1) m* for post-hoc gist check
    G_full = G_s1 + btB2.sum(dim=1)
    u_full = u_s1 + btr2.sum(dim=1)
    m_full_star = _solve_ridge(G_full, u_full, gamma, m_clip)

    l1_off = model.readout(b1).cpu().numpy()
    l2_off = model.readout(b2).cpu().numpy()
    l1_ep = torch.stack(logits1_ep, dim=1).cpu().numpy()
    l2_ep = torch.stack(logits2_ep, dim=1).cpu().numpy()
    l2_per = torch.stack(logits2_per, dim=1).cpu().numpy()

    return {
        "off": (l1_off, l2_off),
        "episodic": (l1_ep, l2_ep),
        "persistent": (l1_ep, l2_per),
        "m_s1_star": m_s1_star.cpu().numpy(),
        "m_full_star": m_full_star.cpu().numpy(),
        "delta_mdl_nll": delta_mdl_nll.cpu().numpy(),
        "delta_mdl_res": delta_mdl_res.cpu().numpy(),
        "born": born.cpu().numpy(),
        "a_cat": torch.cat([a1.reshape(-1, model.d_sigma, model.d_sigma), a2.reshape(-1, model.d_sigma, model.d_sigma)], dim=0),
        "alpha_cat": torch.cat([al1.reshape(-1, al1.shape[-1]), al2.reshape(-1, al2.shape[-1])], dim=0),
    }


def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    diff = pos[:, None] - neg[None, :]
    return float((diff > 0).mean() + 0.5 * (diff == 0).mean())


def select_rls_on_dev(
    model: ObsRLSModel,
    dev_split: SessionSplit,
    dev_noise_split: SessionSplit,
    gates: dict[str, Any],
) -> dict[str, Any]:
    grid = gates["rls_grid"]
    best_score: tuple[float, float] | None = None
    best_cfg: tuple[float, float | None] = (float(grid["gammas"][0]), grid["m_clips"][0])

    for gamma in grid["gammas"]:
        for m_clip in grid["m_clips"]:
            c_val = float(m_clip) if m_clip is not None else None
            out = infer_obsrls_split(model, dev_split, gamma=float(gamma), m_clip=c_val, mdl_lambda=0.0)
            l1_ep, l2_ep = out["episodic"]
            # Evaluate updated steps on Dev (S1 t=2..4 + S2 t=1..2)
            s1_u = _score_block(l1_ep[:, 2:], dev_split.s1_targets[:, 2:], dev_split.s1_valid_mask[:, 2:])
            s2_u = _score_block(l2_ep[:, 1:], dev_split.s2_targets[:, 1:], dev_split.s2_valid_mask[:, 1:])
            n_tot = s1_u["n"] + s2_u["n"]
            filt_acc = (s1_u["filt_top1"] * s1_u["n"] + s2_u["filt_top1"] * s2_u["n"]) / max(n_tot, 1)
            nll = (s1_u["nll"] * s1_u["n"] + s2_u["nll"] * s2_u["n"]) / max(n_tot, 1)
            sc = (float(filt_acc), -float(nll))
            if best_score is None or sc > best_score:
                best_score = sc
                best_cfg = (float(gamma), c_val)

    best_gamma, best_clip = best_cfg
    out_real = infer_obsrls_split(model, dev_split, gamma=best_gamma, m_clip=best_clip, mdl_lambda=0.0)
    out_noise = infer_obsrls_split(model, dev_noise_split, gamma=best_gamma, m_clip=best_clip, mdl_lambda=0.0)
    sc_all = np.concatenate([out_real["delta_mdl_nll"], out_noise["delta_mdl_nll"]])
    lb_all = np.concatenate([
        np.ones(len(out_real["delta_mdl_nll"]), dtype=np.int64),
        np.zeros(len(out_noise["delta_mdl_nll"]), dtype=np.int64),
    ])
    uniq = np.sort(np.unique(sc_all))
    cands = (
        [float(uniq[0] - 1e-3)]
        + [0.5 * float(uniq[i] + uniq[i + 1]) for i in range(len(uniq) - 1)]
        + [float(uniq[-1] + 1e-3)]
    )
    best_lam = 0.0
    best_bal = -1.0
    for lam in cands:
        tpr = float((out_real["delta_mdl_nll"] > lam).mean())
        tnr = float((out_noise["delta_mdl_nll"] <= lam).mean())
        bal = 0.5 * (tpr + tnr)
        if bal > best_bal + 1e-9 or (abs(bal - best_bal) <= 1e-9 and abs(lam) < abs(best_lam)):
            best_bal = bal
            best_lam = float(lam)

    assert best_score is not None
    return {
        "gamma": best_gamma,
        "m_clip": best_clip,
        "mdl_lambda": best_lam,
        "dev_updated_filt_top1": float(best_score[0]),
        "dev_updated_nll": float(-best_score[1]),
        "dev_mdl_auroc": auroc(sc_all, lb_all),
        "dev_bal_birth_acc": float(best_bal),
    }


def semantic_gist_check(
    model: ObsRLSModel,
    bundle: FB15k237Bundle,
    m_held: np.ndarray,
    n_entities: int = 12,
    top_k: int = 3,
) -> list[dict[str, Any]]:
    """Post-hoc Seed-51 Gist Check using entity2text.txt SOLELY for display."""
    e2t = load_entity2text()
    bank = model.train_entity_bank.weight.detach().cpu().numpy().astype(np.float64)
    bank_u = bank / np.maximum(np.linalg.norm(bank, axis=-1, keepdims=True), 1e-8)

    norms = np.linalg.norm(m_held, axis=-1)
    # Deterministic sort by descending ||m*|| then entity mid
    order = sorted(range(len(bundle.test_entities)), key=lambda i: (-float(norms[i]), bundle.test_entities[i]))[: int(n_entities)]
    out: list[dict[str, Any]] = []
    for idx in order:
        mid = bundle.test_entities[idx]
        nrm = float(norms[idx])
        m_u = m_held[idx] / max(nrm, 1e-8)
        sims = bank_u @ m_u
        top_tr = np.argsort(-sims)[: int(top_k)]
        out.append(
            {
                "held_mid": mid,
                "held_name": e2t.get(mid, mid),
                "m_norm": nrm,
                "top_train_neighbors": [
                    {
                        "train_mid": bundle.train_entities[int(ti)],
                        "train_name": e2t.get(bundle.train_entities[int(ti)], bundle.train_entities[int(ti)]),
                        "cosine": float(sims[int(ti)]),
                    }
                    for ti in top_tr
                ],
            }
        )
    return out
