"""Stage 4d models: Gated DeltaNet, TTT-Linear (pure-tensor causal inner loop), and RLS-ObsFiltered-BayesCal."""

from __future__ import annotations

import math
import os
import time
from typing import Any

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
torch.set_num_threads(1)

from imm_latent_physics_world.world import (  # noqa: E402
    ENT_ID_START,
    N_STATES,
    PAD,
    T_STEPS,
    UNK_ENT,
)
from imm_stage4a_rls.model import (  # noqa: E402
    D_MODEL,
    D_MU,
    D_SIGMA,
    EMB_STD,
    N_HEAD,
    OTHER_STD,
    AffineStableRLSModel,
    Trunk,
    _solve_ridge,
    assert_param_band,
    compute_split_slices,
    configure_cuda_determinism,
    device_report,
    get_device,
    mask_entity_tokens_torch,
    seed_torch,
    set_device,
    train_rls_model,
    tune_on_validation,
)

D_HEAD = D_MODEL // N_HEAD
FF_TRUNK = 128
FF_DN = 71
FF_TTT = 64


def _init_seq_model(module: nn.Module) -> None:
    """Initialize sequence models cleanly while preserving LayerNorm and TTT fast-weight scale."""
    for name, param in module.named_parameters():
        if "ttt_ln_w" in name or ("ln" in name and name.endswith("weight")):
            nn.init.ones_(param)
        elif "ttt_ln_b" in name or "b_0" in name or ("ln" in name and name.endswith("bias")):
            nn.init.zeros_(param)
        elif "W_0" in name:
            nn.init.normal_(param, mean=0.0, std=1.0 / math.sqrt(float(D_HEAD)))
        elif name.startswith("emb.") or name.startswith("cpos."):
            nn.init.normal_(param, mean=0.0, std=EMB_STD)
        elif param.dim() >= 2:
            nn.init.normal_(param, mean=0.0, std=OTHER_STD)
        else:
            nn.init.zeros_(param)


def _encode_clauses_with_trunk(
    emb: nn.Embedding,
    cpos: nn.Embedding,
    trunk: Trunk,
    seq: torch.Tensor,
) -> torch.Tensor:
    b, k, l = seq.shape
    cid = torch.arange(k, device=seq.device).view(1, k, 1)
    hidden = (emb(seq) + cpos(cid)).view(b * k, l, D_MODEL)
    pad_mask = (seq == PAD).view(b * k, l)
    return trunk(hidden, pad_mask).view(b, k, D_MODEL)


class GatedDeltaNetBlock(nn.Module):
    """Causal multi-head Gated DeltaNet block with L2-normalized keys and Householder-delta update."""

    def __init__(self, ff: int = FF_DN) -> None:
        super().__init__()
        self.d_h = D_HEAD
        self.ln1 = nn.LayerNorm(D_MODEL)
        self.wq = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.wk = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.wv = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.w_alpha = nn.Linear(D_MODEL, N_HEAD, bias=True)
        self.w_beta = nn.Linear(D_MODEL, N_HEAD, bias=True)
        self.wo = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.ln2 = nn.LayerNorm(D_MODEL)
        self.ff1 = nn.Linear(D_MODEL, int(ff), bias=False)
        self.ff2 = nn.Linear(int(ff), D_MODEL, bias=False)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        b, k_len, _ = hidden.shape
        x = self.ln1(hidden)
        q = self.wq(x).view(b, k_len, N_HEAD, self.d_h)
        k = F.normalize(self.wk(x).view(b, k_len, N_HEAD, self.d_h), p=2, dim=-1, eps=1e-6)
        v = self.wv(x).view(b, k_len, N_HEAD, self.d_h)
        alpha = torch.sigmoid(self.w_alpha(x))
        beta = 2.0 * torch.sigmoid(self.w_beta(x))

        state = torch.zeros(b, N_HEAD, self.d_h, self.d_h, device=hidden.device, dtype=hidden.dtype)
        outs = []
        for t in range(k_len):
            k_t = k[:, t]
            v_t = v[:, t]
            q_t = q[:, t]
            a_t = alpha[:, t].unsqueeze(-1).unsqueeze(-1)
            b_t = beta[:, t].unsqueeze(-1).unsqueeze(-1)

            sk = torch.einsum("bhij,bhj->bhi", state, k_t)
            state = a_t * (state - b_t * torch.einsum("bhi,bhj->bhij", sk, k_t)) + b_t * torch.einsum(
                "bhi,bhj->bhij", v_t, k_t
            )
            o_t = torch.einsum("bhij,bhj->bhi", state, q_t) / 4.0
            outs.append(o_t.reshape(b, D_MODEL))

        r_seq = torch.stack(outs, dim=1)
        hidden = hidden + self.wo(r_seq)
        hidden = hidden + self.ff2(F.gelu(self.ff1(self.ln2(hidden))))
        return hidden


class GatedDeltaNetModel(nn.Module):
    """4d-GatedDeltaNet: clause Trunk(ff=128) + 2 causal multi-head Gated DeltaNet blocks."""

    def __init__(self, vocab_size: int, ff_trunk: int = FF_TRUNK, ff_dn: int = FF_DN) -> None:
        super().__init__()
        self.emb = nn.Embedding(int(vocab_size), D_MODEL, padding_idx=PAD)
        self.cpos = nn.Embedding(2 * T_STEPS, D_MODEL)
        self.trunk = Trunk(ff=ff_trunk)
        self.blocks = nn.ModuleList([GatedDeltaNetBlock(ff=ff_dn), GatedDeltaNetBlock(ff=ff_dn)])
        self.readout = nn.Linear(D_MODEL, N_STATES, bias=True)
        _init_seq_model(self)

    def param_breakdown(self) -> dict[str, int]:
        total = sum(int(p.numel()) for p in self.parameters())
        emb = int(self.emb.weight.numel() + self.cpos.weight.numel())
        return {"total": total, "emb": emb, "non_emb": total - emb}

    def forward_clauses(self, seq: torch.Tensor) -> torch.Tensor:
        h = _encode_clauses_with_trunk(self.emb, self.cpos, self.trunk, seq)
        for blk in self.blocks:
            h = blk(h)
        return self.readout(h)


class TTTLinearBlock(nn.Module):
    """Causal multi-head TTT-Linear block with pure-tensor LayerNorm-Linear MSE gradient updates."""

    def __init__(self, ff: int = FF_TTT) -> None:
        super().__init__()
        self.d_h = D_HEAD
        self.eps = 1e-5
        self.ln1 = nn.LayerNorm(D_MODEL)
        self.wq = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.wk = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.wv = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.wo = nn.Linear(D_MODEL, D_MODEL, bias=False)

        self.W_0 = nn.Parameter(torch.empty(N_HEAD, self.d_h, self.d_h))
        self.b_0 = nn.Parameter(torch.zeros(N_HEAD, self.d_h))
        self.ttt_ln_w = nn.Parameter(torch.ones(N_HEAD, self.d_h))
        self.ttt_ln_b = nn.Parameter(torch.zeros(N_HEAD, self.d_h))
        self.w_eta = nn.Linear(D_MODEL, N_HEAD, bias=True)

        self.ln2 = nn.LayerNorm(D_MODEL)
        self.ff1 = nn.Linear(D_MODEL, int(ff), bias=False)
        self.ff2 = nn.Linear(int(ff), D_MODEL, bias=False)

    def _ttt_ln(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu = z.mean(dim=-1, keepdim=True)
        diff = z - mu
        var = (diff * diff).mean(dim=-1, keepdim=True)
        inv_std = torch.rsqrt(var + self.eps)
        zhat = diff * inv_std
        y = zhat * self.ttt_ln_w.unsqueeze(0) + self.ttt_ln_b.unsqueeze(0)
        return y, zhat, inv_std

    def forward(
        self, hidden: torch.Tensor, return_step5_delta: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, float]:
        b, k_len, _ = hidden.shape
        x = self.ln1(hidden)
        q = F.normalize(self.wq(x).view(b, k_len, N_HEAD, self.d_h), p=2, dim=-1, eps=1e-6)
        k = F.normalize(self.wk(x).view(b, k_len, N_HEAD, self.d_h), p=2, dim=-1, eps=1e-6)
        v = self.wv(x).view(b, k_len, N_HEAD, self.d_h)
        eta = torch.sigmoid(self.w_eta(x))  # [B, K, H]

        w_fast = self.W_0.unsqueeze(0).expand(b, -1, -1, -1).clone()
        b_fast = self.b_0.unsqueeze(0).expand(b, -1, -1).clone()
        step5_delta = 0.0

        outs = []
        for t in range(k_len):
            k_t = k[:, t]
            v_t = v[:, t]
            q_t = q[:, t]
            eta_t = eta[:, t]

            # Exact pure-tensor gradient of L = 0.5 * mean((LN(W k_t + b) - v_t)^2)
            z_k = torch.einsum("bhij,bhj->bhi", w_fast, k_t) + b_fast
            y_k, zhat_k, inv_std_k = self._ttt_ln(z_k)
            g_y = (y_k - v_t) / float(self.d_h)
            g_zhat = g_y * self.ttt_ln_w.unsqueeze(0)
            g_z = inv_std_k * (
                g_zhat
                - g_zhat.mean(dim=-1, keepdim=True)
                - zhat_k * (g_zhat * zhat_k).mean(dim=-1, keepdim=True)
            )
            w_fast = w_fast - eta_t.unsqueeze(-1).unsqueeze(-1) * torch.einsum("bhi,bhj->bhij", g_z, k_t)
            b_fast = b_fast - eta_t.unsqueeze(-1) * g_z

            if return_step5_delta and t == min(5, k_len - 1):
                with torch.no_grad():
                    diff_w = w_fast - self.W_0.unsqueeze(0)
                    step5_delta = float(torch.linalg.vector_norm(diff_w, dim=(-2, -1)).mean().item())

            z_q = torch.einsum("bhij,bhj->bhi", w_fast, q_t) + b_fast
            o_t, _, _ = self._ttt_ln(z_q)
            outs.append(o_t.reshape(b, D_MODEL))

        o_seq = torch.stack(outs, dim=1)
        hidden = hidden + self.wo(o_seq)
        hidden = hidden + self.ff2(F.gelu(self.ff1(self.ln2(hidden))))
        if return_step5_delta:
            return hidden, step5_delta
        return hidden


class TTTLinearModel(nn.Module):
    """4d-TTT-Linear: clause Trunk(ff=128) + 2 causal multi-head TTT-Linear blocks."""

    def __init__(self, vocab_size: int, ff_trunk: int = FF_TRUNK, ff_ttt: int = FF_TTT) -> None:
        super().__init__()
        self.emb = nn.Embedding(int(vocab_size), D_MODEL, padding_idx=PAD)
        self.cpos = nn.Embedding(2 * T_STEPS, D_MODEL)
        self.trunk = Trunk(ff=ff_trunk)
        self.blocks = nn.ModuleList([TTTLinearBlock(ff=ff_ttt), TTTLinearBlock(ff=ff_ttt)])
        self.readout = nn.Linear(D_MODEL, N_STATES, bias=True)
        _init_seq_model(self)

    def param_breakdown(self) -> dict[str, int]:
        total = sum(int(p.numel()) for p in self.parameters())
        emb = int(self.emb.weight.numel() + self.cpos.weight.numel())
        return {"total": total, "emb": emb, "non_emb": total - emb}

    def forward_clauses(self, seq: torch.Tensor) -> torch.Tensor:
        h = _encode_clauses_with_trunk(self.emb, self.cpos, self.trunk, seq)
        for blk in self.blocks:
            h = blk(h)
        return self.readout(h)

    @torch.no_grad()
    def fast_weight_delta_step5(self, seq: torch.Tensor) -> list[float]:
        """Returns mean ||W_5 - W_0||_F per block during eval() under torch.no_grad()."""
        h = _encode_clauses_with_trunk(self.emb, self.cpos, self.trunk, seq)
        deltas = []
        for blk in self.blocks:
            h, d = blk(h, return_step5_delta=True)
            deltas.append(float(d))
        return deltas


def train_seq_rival(
    model: GatedDeltaNetModel | TTTLinearModel,
    label: str,
    p1_tok_gpu: torch.Tensor,
    p2_tok_gpu: torch.Tensor,
    p1_tgt_gpu: torch.Tensor,
    p2_tgt_gpu: torch.Tensor,
    seed: int,
    seed_offset: int,
    epochs: int = 80,
    batch_size: int = 64,
    lr: float = 0.003,
    lr_min: float = 0.0003,
    weight_decay: float = 0.001,
    mask_prob: float = 0.5,
) -> dict[str, float]:
    dev = get_device()
    model = model.to(dev)
    assert_param_band(model.param_breakdown(), label)

    seq_full = torch.cat([p1_tok_gpu, p2_tok_gpu], dim=1)  # [N, 12, L]
    tgt_full = torch.cat([p1_tgt_gpu, p2_tgt_gpu], dim=1)  # [N, 12]
    n = seq_full.shape[0]

    opt = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=int(epochs), eta_min=float(lr_min))
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + int(seed_offset))

    t0 = time.perf_counter()
    loss_first = 0.0
    loss_last = 0.0
    model.train()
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
            loss = F.cross_entropy(logits.reshape(-1, N_STATES), yb.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_loss += float(loss.item())
            nb += 1
        sched.step()
        if ep == 0:
            loss_first = ep_loss / max(nb, 1)
        loss_last = ep_loss / max(nb, 1)

    return {
        "loss_first": float(loss_first),
        "loss_last": float(loss_last),
        "wall_clock_s": float(time.perf_counter() - t0),
    }


@torch.no_grad()
def eval_seq_rival_modes(
    model: GatedDeltaNetModel | TTTLinearModel,
    splits: dict[str, tuple[torch.Tensor, torch.Tensor, np.ndarray, np.ndarray, bool]],
) -> tuple[dict[str, Any], dict[str, Any], float]:
    """Evaluate SinglePara and ConcatICL (seen unmasked, held/noise masked to UNK_ENT)."""
    model.eval()
    single_res: dict[str, Any] = {}
    concat_res: dict[str, Any] = {}
    max_peek = 0.0

    for name, (p1_x, p2_x, p1_y, p2_y, mask_ent) in splits.items():
        x1 = mask_entity_tokens_torch(p1_x) if mask_ent else p1_x
        x2 = mask_entity_tokens_torch(p2_x) if mask_ent else p2_x

        l1_single = model.forward_clauses(x1).detach().cpu().numpy()
        l2_single = model.forward_clauses(x2).detach().cpu().numpy()

        x12 = torch.cat([x1, x2], dim=1)
        l12 = model.forward_clauses(x12)
        l1_cat = l12[:, :T_STEPS].detach().cpu().numpy()
        l2_cat = l12[:, T_STEPS:].detach().cpu().numpy()

        # Future-peek check at clause T_STEPS and clause 3
        x12_pert = x12.clone()
        x12_pert[:, T_STEPS, :] = UNK_ENT
        l12_pert = model.forward_clauses(x12_pert)
        max_peek = max(max_peek, float((l12[:, :T_STEPS] - l12_pert[:, :T_STEPS]).abs().max().item()))

        x12_pert3 = x12.clone()
        x12_pert3[:, 3, :] = UNK_ENT
        l12_pert3 = model.forward_clauses(x12_pert3)
        max_peek = max(max_peek, float((l12[:, :3] - l12_pert3[:, :3]).abs().max().item()))

        single_res[name] = compute_split_slices(l1_single, l2_single, p1_y, p2_y)
        concat_res[name] = compute_split_slices(l1_cat, l2_cat, p1_y, p2_y)

    return single_res, concat_res, max_peek


def _bayes_trace(G: torch.Tensor, B_t: torch.Tensor, gamma: float) -> torch.Tensor:
    """Compute trace(B_t Sigma_t B_t^T) where Sigma_t = (G + gamma I)^-1."""
    n, d_mu, _ = G.shape
    eye = torch.eye(d_mu, device=G.device, dtype=G.dtype).unsqueeze(0).expand(n, d_mu, d_mu)
    sigma_t = torch.linalg.solve(G + float(gamma) * eye, eye)
    b_sig = torch.bmm(B_t, sigma_t)
    return (b_sig * B_t).sum(dim=(-1, -2)).clamp_min(0.0)


@torch.no_grad()
def infer_rls_bayescal_episode_pair(
    model: AffineStableRLSModel,
    p1_x: torch.Tensor,
    p2_x: torch.Tensor,
    gamma: float,
    mdl_lambda: float,
    kappa: float = 0.0,
) -> dict[str, Any]:
    """Exact Stage 4a RLS rollout + posterior trace(B_t Sigma_t B_t^T) for BayesCal."""
    _, b1, B1, o1, a1, al1 = model.affine_rollout(p1_x)
    _, b2, B2, o2, a2, al2 = model.affine_rollout(p2_x)

    n = p1_x.shape[0]
    dev = p1_x.device
    dtype = b1.dtype

    r1 = o1[:, 1:, :] - b1[:, :-1, :]
    r2 = o2[:, 1:, :] - b2[:, :-1, :]

    btB1 = torch.matmul(B1[:, :-1].transpose(-1, -2), B1[:, :-1])
    btr1 = torch.matmul(B1[:, :-1].transpose(-1, -2), r1.unsqueeze(-1)).squeeze(-1)
    btB2 = torch.matmul(B2[:, :-1].transpose(-1, -2), B2[:, :-1])
    btr2 = torch.matmul(B2[:, :-1].transpose(-1, -2), r2.unsqueeze(-1)).squeeze(-1)

    s_obs1 = model.readout(o1[:, 1:, :]).argmax(dim=-1)
    p_null1 = torch.log_softmax(model.readout(b1[:, :-1, :]), dim=-1)

    G_ep = torch.zeros(n, D_MU, D_MU, device=dev, dtype=dtype)
    u_ep = torch.zeros(n, D_MU, device=dev, dtype=dtype)
    logits1_ep = []
    tr1_ep = []
    delta_mdl_nll = torch.zeros(n, device=dev, dtype=dtype)
    m_p1_star = torch.zeros(n, D_MU, device=dev, dtype=dtype)

    for t in range(T_STEPS):
        if t == 0:
            m_t = torch.zeros(n, D_MU, device=dev, dtype=dtype)
        else:
            G_ep = G_ep + btB1[:, t - 1]
            u_ep = u_ep + btr1[:, t - 1]
            m_t = _solve_ridge(G_ep, u_ep, gamma)
        m_p1_star = m_t
        z_t = b1[:, t, :] + torch.bmm(B1[:, t], m_t.unsqueeze(-1)).squeeze(-1)
        lg_t = model.readout(z_t)
        logits1_ep.append(lg_t)
        tr1_ep.append(_bayes_trace(G_ep, B1[:, t], gamma))

        if 1 <= t <= T_STEPS - 2:
            lp_rls = torch.log_softmax(lg_t, dim=-1)
            tgt_proxy = s_obs1[:, t].unsqueeze(-1)
            nll_null_t = -p_null1[:, t].gather(-1, tgt_proxy).squeeze(-1)
            nll_rls_t = -lp_rls.gather(-1, tgt_proxy).squeeze(-1)
            delta_mdl_nll = delta_mdl_nll + (nll_null_t - nll_rls_t)

    G_p1 = G_ep
    u_p1 = u_ep
    born = delta_mdl_nll > float(mdl_lambda)
    born_f = born.to(dtype=dtype).view(n, 1, 1)
    G_persist_base = G_p1 * born_f
    u_persist_base = u_p1 * born.to(dtype=dtype).view(n, 1)

    G2_ep = torch.zeros(n, D_MU, D_MU, device=dev, dtype=dtype)
    u2_ep = torch.zeros(n, D_MU, device=dev, dtype=dtype)
    G2_per = G_persist_base.clone()
    u2_per = u_persist_base.clone()

    logits2_ep = []
    logits2_per = []
    tr2_per = []
    for t in range(T_STEPS):
        if t > 0:
            G2_ep = G2_ep + btB2[:, t - 1]
            u2_ep = u2_ep + btr2[:, t - 1]
            G2_per = G2_per + btB2[:, t - 1]
            u2_per = u2_per + btr2[:, t - 1]
        m2_e = torch.zeros(n, D_MU, device=dev, dtype=dtype) if t == 0 else _solve_ridge(G2_ep, u2_ep, gamma)
        m2_p = _solve_ridge(G2_per, u2_per, gamma) * born.to(dtype=dtype).view(n, 1) if t == 0 else _solve_ridge(G2_per, u2_per, gamma)
        logits2_ep.append(model.readout(b2[:, t] + torch.bmm(B2[:, t], m2_e.unsqueeze(-1)).squeeze(-1)))
        logits2_per.append(model.readout(b2[:, t] + torch.bmm(B2[:, t], m2_p.unsqueeze(-1)).squeeze(-1)))
        tr2_per.append(_bayes_trace(G2_per, B2[:, t], gamma))

    logits1_off = model.readout(b1).cpu().numpy()
    logits2_off = model.readout(b2).cpu().numpy()
    l1_ep_t = torch.stack(logits1_ep, dim=1)
    l2_ep_t = torch.stack(logits2_ep, dim=1)
    l2_per_t = torch.stack(logits2_per, dim=1)
    tr1_t = torch.stack(tr1_ep, dim=1)  # [N, T]
    tr2_t = torch.stack(tr2_per, dim=1)  # [N, T]

    temp1 = torch.sqrt(1.0 + float(kappa) * tr1_t / float(D_SIGMA)).unsqueeze(-1)
    temp2 = torch.sqrt(1.0 + float(kappa) * tr2_t / float(D_SIGMA)).unsqueeze(-1)
    l1_bc = (l1_ep_t / temp1).cpu().numpy()
    l2_bc = (l2_per_t / temp2).cpu().numpy()

    l1_ep = l1_ep_t.cpu().numpy()
    l2_ep = l2_ep_t.cpu().numpy()
    l2_per = l2_per_t.cpu().numpy()

    return {
        "off": (logits1_off, logits2_off),
        "episodic": (l1_ep, l2_ep),
        "persistent_point": (l1_ep, l2_per),
        "persistent_bayescal": (l1_bc, l2_bc),
        "tr1_ep": tr1_t.cpu().numpy(),
        "tr2_per": tr2_t.cpu().numpy(),
        "l1_ep_t": l1_ep,
        "l2_per_t": l2_per,
        "m_p1_star": m_p1_star.cpu().numpy(),
        "delta_mdl_nll": delta_mdl_nll.cpu().numpy(),
        "born": born.cpu().numpy(),
        "a_cat": torch.cat([a1, a2], dim=0),
        "alpha_cat": torch.cat([al1, al2], dim=0),
    }


def calibrate_bayescal_kappa(
    model: AffineStableRLSModel,
    val_seen_x1: torch.Tensor,
    val_seen_x2: torch.Tensor,
    val_seen_y1: np.ndarray,
    val_seen_y2: np.ndarray,
    val_noise_x1: torch.Tensor,
    val_noise_x2: torch.Tensor,
    val_noise_y1: np.ndarray,
    val_noise_y2: np.ndarray,
    gamma: float,
    mdl_lambda: float,
    kappa_grid: list[float],
) -> tuple[float, dict[str, Any]]:
    """Calibrate BayesCal temperature kappa strictly on validation NLL (val_seen + val_noise)."""
    out_vs = infer_rls_bayescal_episode_pair(model, val_seen_x1, val_seen_x2, gamma=gamma, mdl_lambda=mdl_lambda, kappa=0.0)
    out_vn = infer_rls_bayescal_episode_pair(model, val_noise_x1, val_noise_x2, gamma=gamma, mdl_lambda=mdl_lambda, kappa=0.0)

    def _nll_for_kappa(k: float) -> tuple[float, float, float]:
        t1_vs = np.sqrt(1.0 + k * out_vs["tr1_ep"] / float(D_SIGMA))[..., None]
        t2_vs = np.sqrt(1.0 + k * out_vs["tr2_per"] / float(D_SIGMA))[..., None]
        t1_vn = np.sqrt(1.0 + k * out_vn["tr1_ep"] / float(D_SIGMA))[..., None]
        t2_vn = np.sqrt(1.0 + k * out_vn["tr2_per"] / float(D_SIGMA))[..., None]

        vs_l = np.concatenate([out_vs["l1_ep_t"] / t1_vs, out_vs["l2_per_t"] / t2_vs], axis=1)
        vs_y = np.concatenate([val_seen_y1, val_seen_y2], axis=1)
        vn_l = np.concatenate([out_vn["l1_ep_t"] / t1_vn, out_vn["l2_per_t"] / t2_vn], axis=1)
        vn_y = np.concatenate([val_noise_y1, val_noise_y2], axis=1)

        all_l = np.concatenate([vs_l, vn_l], axis=0)
        all_y = np.concatenate([vs_y, vn_y], axis=0)
        from imm_stage4a_rls.model import _slice_stats

        nll_vs = _slice_stats(vs_l, vs_y)["nll"]
        nll_vn = _slice_stats(vn_l, vn_y)["nll"]
        nll_comb = _slice_stats(all_l, all_y)["nll"]
        return nll_comb, nll_vs, nll_vn

    curve = []
    best_kappa = float(kappa_grid[0])
    best_nll = float("inf")
    for k in kappa_grid:
        kf = float(k)
        c_nll, vs_nll, vn_nll = _nll_for_kappa(kf)
        curve.append({"kappa": kf, "val_combined_nll": c_nll, "val_seen_nll": vs_nll, "val_noise_nll": vn_nll})
        if c_nll < best_nll - 1e-12 or (abs(c_nll - best_nll) <= 1e-12 and kf < best_kappa):
            best_nll = c_nll
            best_kappa = kf

    return best_kappa, {
        "kappa": best_kappa,
        "val_combined_nll": best_nll,
        "val_point_nll": curve[0]["val_combined_nll"] if curve and curve[0]["kappa"] == 0.0 else _nll_for_kappa(0.0)[0],
        "kappa_curve": curve,
    }
