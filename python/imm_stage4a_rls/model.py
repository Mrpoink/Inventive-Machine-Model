"""Affine StableMatrix RLS models, causal closed-form Ridge solver, MDL & trait probes."""

from __future__ import annotations

import os
import time
from typing import Any, Literal

import numpy as np
import torch
from torch import nn

from imm_latent_physics_world.world import (
    ENT_ID_START,
    MAX_LEN,
    N_STATES,
    N_TRAITS,
    PAD,
    T_STEPS,
    UNK_ENT,
)

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
torch.set_num_threads(1)

ArmName = Literal["raw", "obs_filtered"]

D_MODEL = 64
D_SIGMA = 32
D_MU = 16
H_DIM = 32
N_OPS = 8
N_HEAD = 4
FF_RAW = 370
FF_OBS_TRUNK = 162
FF_OBS_ENC = 64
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


def _init_named(module: nn.Module) -> None:
    for name, param in module.named_parameters():
        if name.endswith(".s") or name == "s":
            continue
        if "ln_" in name:
            if name.endswith("weight"):
                nn.init.ones_(param)
            else:
                nn.init.zeros_(param)
            continue
        if name.startswith("emb.") or name.startswith("pos.") or "train_entity_bank" in name:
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


def mask_entity_tokens_torch(seq: torch.Tensor) -> torch.Tensor:
    out = seq.clone()
    out[out >= ENT_ID_START] = UNK_ENT
    return out


class AffineStableRLSModel(nn.Module):
    """Affine-in-m StableMatrix model for Raw vs Observation-Filtered RLS falsification."""

    def __init__(self, vocab_size: int, arm: ArmName, n_train_entities: int = 24) -> None:
        super().__init__()
        self.arm: ArmName = arm
        self.emb = nn.Embedding(int(vocab_size), D_MODEL, padding_idx=PAD)
        self.pos = nn.Embedding(MAX_LEN, D_MODEL)

        ff_sig = FF_RAW if arm == "raw" else FF_OBS_TRUNK
        self.sigma_trunk = Trunk(ff=ff_sig)
        self.w_sigma = nn.Linear(D_MODEL, D_SIGMA, bias=False)
        self.ln_sigma = nn.LayerNorm(D_SIGMA)

        if arm == "obs_filtered":
            self.obs_trunk: Trunk | None = Trunk(ff=FF_OBS_ENC)
            self.w_obs: nn.Linear | None = nn.Linear(D_MODEL, D_SIGMA, bias=False)
            self.ln_obs: nn.LayerNorm | None = nn.LayerNorm(D_SIGMA)
        else:
            self.obs_trunk = None
            self.w_obs = None
            self.ln_obs = None

        self.w_g = nn.Linear(D_SIGMA, D_SIGMA, bias=True)
        self.w_phi = nn.Linear(D_MU, D_SIGMA, bias=False)
        self.bank = StableOperatorBank(d_sigma=D_SIGMA, n_ops=N_OPS, s_init=S_INIT)
        self.gru = nn.GRUCell(2 * D_SIGMA, H_DIM)
        self.w_alpha = nn.Linear(H_DIM, N_OPS, bias=True)
        self.readout = nn.Linear(D_SIGMA, N_STATES, bias=True)

        self.train_entity_bank = nn.Embedding(int(n_train_entities), D_MU)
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
            "non_emb_with_bank": total - emb,
        }

    def encode_sigma(self, seq: torch.Tensor) -> torch.Tensor:
        """Masks entity tokens to UNK_ENT so sigma/b/B never depend on entity IDs."""
        masked = mask_entity_tokens_torch(seq)
        b, t_len, l = masked.shape
        pos_ids = torch.arange(l, device=seq.device).view(1, 1, l)
        hidden = (self.emb(masked) + self.pos(pos_ids)).view(b * t_len, l, D_MODEL)
        pad_mask = (masked == PAD).view(b * t_len, l)
        return self.ln_sigma(self.w_sigma(self.sigma_trunk(hidden, pad_mask))).view(b, t_len, D_SIGMA)

    def encode_obs_raw_tokens(self, seq: torch.Tensor) -> torch.Tensor:
        """Full-clause E_obs encoder (ZERO span masks) used for RLS-ObsFiltered."""
        if self.obs_trunk is None or self.w_obs is None or self.ln_obs is None:
            raise RuntimeError("encode_obs_raw_tokens called on non-obs_filtered arm")
        b, t_len, l = seq.shape
        pos_ids = torch.arange(l, device=seq.device).view(1, 1, l)
        hidden = (self.emb(seq) + self.pos(pos_ids)).view(b * t_len, l, D_MODEL)
        pad_mask = (seq == PAD).view(b * t_len, l)
        return self.ln_obs(self.w_obs(self.obs_trunk(hidden, pad_mask))).view(b, t_len, D_SIGMA)

    def affine_rollout(
        self, seq: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns sigma, b_seq, B_seq, obs_target_seq, A_seq, alpha_seq."""
        sigma_seq = self.encode_sigma(seq)
        b, t_len, _ = sigma_seq.shape
        ops = self.bank.operators()
        h = torch.zeros(b, H_DIM, device=seq.device, dtype=sigma_seq.dtype)
        b_prev = torch.zeros(b, D_SIGMA, device=seq.device, dtype=sigma_seq.dtype)
        w_phi = self.w_phi.weight  # [D_SIGMA, D_MU]

        b_list = []
        B_list = []
        a_list = []
        al_list = []
        for t in range(t_len):
            s_t = sigma_seq[:, t, :]
            h = self.gru(torch.cat([s_t, s_t - b_prev], dim=-1), h)
            alpha_t = torch.softmax(self.w_alpha(h), dim=-1)
            a_t = torch.einsum("br,rij->bij", alpha_t, ops)
            g_t = torch.sigmoid(self.w_g(s_t))
            b_t = torch.bmm(a_t, s_t.unsqueeze(-1)).squeeze(-1)
            # B_t = A(h_t) @ diag(g_t) @ W_phi -> [B, D_SIGMA, D_MU]
            gw = g_t.unsqueeze(-1) * w_phi.unsqueeze(0)
            B_t = torch.bmm(a_t, gw)
            b_list.append(b_t)
            B_list.append(B_t)
            a_list.append(a_t)
            al_list.append(alpha_t)
            b_prev = b_t

        b_seq = torch.stack(b_list, dim=1)
        B_seq = torch.stack(B_list, dim=1)
        a_seq = torch.stack(a_list, dim=1)
        al_seq = torch.stack(al_list, dim=1)
        obs_seq = self.encode_obs_raw_tokens(seq) if self.arm == "obs_filtered" else sigma_seq
        return sigma_seq, b_seq, B_seq, obs_seq, a_seq, al_seq

    def predict_from_m(
        self, b_seq: torch.Tensor, B_seq: torch.Tensor, m: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact affine step: z_hat(m) = b_t + B_t m."""
        z_hat = b_seq + torch.einsum("btdm,bm->btd", B_seq, m)
        return z_hat, self.readout(z_hat)


def assert_param_band(breakdown: dict[str, int], label: str) -> None:
    ne = int(breakdown["non_emb"])
    if not (NON_EMB_LO <= ne <= NON_EMB_HI):
        raise AssertionError(
            f"{label} non_emb={ne} outside [{NON_EMB_LO}, {NON_EMB_HI}] (target {NON_EMB_TARGET})"
        )


def train_rls_model(
    vocab_size: int,
    arm: ArmName,
    p1_tok_gpu: torch.Tensor,
    p2_tok_gpu: torch.Tensor,
    p1_tgt_gpu: torch.Tensor,
    p2_tgt_gpu: torch.Tensor,
    ent_local_gpu: torch.Tensor,
    seed: int,
    epochs: int = 30,
    batch_size: int = 64,
    lr: float = 0.002,
    lr_min: float = 0.0002,
    beta_sc: float = 0.5,
    beta_b: float = 0.2,
    beta_m_reg: float = 0.001,
    beta_obs: float = 1.0,
) -> tuple[AffineStableRLSModel, dict[str, float]]:
    seed_torch(seed)
    dev = get_device()
    model = AffineStableRLSModel(vocab_size=vocab_size, arm=arm, n_train_entities=24).to(dev)
    assert_param_band(model.param_breakdown(), f"4a-Stable-RLS-{arm}")

    seq_all = torch.cat([p1_tok_gpu, p2_tok_gpu], dim=0)  # [2N, T, L]
    tgt_all = torch.cat([p1_tgt_gpu, p2_tgt_gpu], dim=0)  # [2N, T]
    ent_all = torch.cat([ent_local_gpu, ent_local_gpu], dim=0)  # [2N]
    n = seq_all.shape[0]

    opt = torch.optim.Adam(model.parameters(), lr=float(lr))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=int(epochs), eta_min=float(lr_min))
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + (921 if arm == "raw" else 922))

    t0 = time.perf_counter()
    loss_first = 0.0
    loss_last = 0.0
    for ep in range(int(epochs)):
        perm = torch.randperm(n, generator=gen).to(dev)
        ep_loss = 0.0
        nb = 0
        for s0 in range(0, n, int(batch_size)):
            idx = perm[s0 : s0 + int(batch_size)]
            xb = seq_all[idx]
            yb = tgt_all[idx]
            eb = ent_all[idx]

            opt.zero_grad(set_to_none=True)
            _, b_seq, B_seq, o_seq, _, _ = model.affine_rollout(xb)
            m_e = model.train_entity_bank(eb)
            z_hat, logits_m = model.predict_from_m(b_seq, B_seq, m_e)
            logits_b = model.readout(b_seq)

            ce_m = nn.functional.cross_entropy(logits_m.reshape(-1, N_STATES), yb.reshape(-1))
            ce_b = nn.functional.cross_entropy(logits_b.reshape(-1, N_STATES), yb.reshape(-1))
            sc_mse = nn.functional.mse_loss(z_hat[:, :-1, :], o_seq[:, 1:, :].detach())
            reg_m = (m_e ** 2).mean()
            loss = ce_m + float(beta_b) * ce_b + float(beta_sc) * sc_mse + float(beta_m_reg) * reg_m

            if arm == "obs_filtered":
                # Clause t=1..5 reveals state s_t = y_{t-1}
                obs_logits = model.readout(o_seq[:, 1:, :])
                ce_obs = nn.functional.cross_entropy(obs_logits.reshape(-1, N_STATES), yb[:, :-1].reshape(-1))
                loss = loss + float(beta_obs) * ce_obs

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


def _solve_ridge(G: torch.Tensor, u: torch.Tensor, gamma: float) -> torch.Tensor:
    """Solve (G + gamma I) m = u on batch [N, D, D], [N, D] -> [N, D]."""
    n, d, _ = G.shape
    eye = torch.eye(d, device=G.device, dtype=G.dtype).unsqueeze(0).expand(n, d, d)
    return torch.linalg.solve(G + float(gamma) * eye, u.unsqueeze(-1)).squeeze(-1)


@torch.no_grad()
def infer_rls_episode_pair(
    model: AffineStableRLSModel,
    p1_x: torch.Tensor,
    p2_x: torch.Tensor,
    gamma: float,
    mdl_lambda: float,
) -> dict[str, Any]:
    """Runs causal RLS rollout for Off / Episodic / Persistent using ZERO labels."""
    b1, B1, o1 = None, None, None
    _, b1, B1, o1, a1, al1 = model.affine_rollout(p1_x)
    _, b2, B2, o2, a2, al2 = model.affine_rollout(p2_x)

    n = p1_x.shape[0]
    dev = p1_x.device
    dtype = b1.dtype
    eye_d = torch.eye(D_MU, device=dev, dtype=dtype).unsqueeze(0)

    # Observed residuals r_j = o_{j+1} - b_j for j = 0..T-2 (5 transitions per para)
    r1 = o1[:, 1:, :] - b1[:, :-1, :]  # [N, 5, D_SIGMA]
    r2 = o2[:, 1:, :] - b2[:, :-1, :]  # [N, 5, D_SIGMA]

    # Precompute B_j^T B_j and B_j^T r_j per step
    btB1 = torch.matmul(B1[:, :-1].transpose(-1, -2), B1[:, :-1])  # [N, 5, D_MU, D_MU]
    btr1 = torch.matmul(B1[:, :-1].transpose(-1, -2), r1.unsqueeze(-1)).squeeze(-1)  # [N, 5, D_MU]
    btB2 = torch.matmul(B2[:, :-1].transpose(-1, -2), B2[:, :-1])
    btr2 = torch.matmul(B2[:, :-1].transpose(-1, -2), r2.unsqueeze(-1)).squeeze(-1)

    # Observed discrete state proxies s_obs_{j+1} = argmax W_out(o_{j+1}) (zero test labels!)
    s_obs1 = model.readout(o1[:, 1:, :]).argmax(dim=-1)  # [N, 5]
    p_null1 = torch.log_softmax(model.readout(b1[:, :-1, :]), dim=-1)  # [N, 5, 8]

    # Paragraph 1 rollout (shared between Episodic and Persistent)
    G_ep = torch.zeros(n, D_MU, D_MU, device=dev, dtype=dtype)
    u_ep = torch.zeros(n, D_MU, device=dev, dtype=dtype)
    m1_list = []
    logits1_ep = []
    delta_mdl_nll = torch.zeros(n, device=dev, dtype=dtype)
    delta_mdl_res = torch.zeros(n, device=dev, dtype=dtype)

    for t in range(T_STEPS):
        if t == 0:
            m_t = torch.zeros(n, D_MU, device=dev, dtype=dtype)
        else:
            G_ep = G_ep + btB1[:, t - 1]
            u_ep = u_ep + btr1[:, t - 1]
            m_t = _solve_ridge(G_ep, u_ep, gamma)
        m1_list.append(m_t)
        z_t = b1[:, t, :] + torch.bmm(B1[:, t], m_t.unsqueeze(-1)).squeeze(-1)
        lg_t = model.readout(z_t)
        logits1_ep.append(lg_t)

        # Evaluate prequential MDL gain at transition j = t BEFORE updating with step t's outcome (for j=1..4)
        if 1 <= t <= T_STEPS - 2:
            # Predict observation o1_{t+1} causally from m_t (fit only on 0..t-1)
            r_pred = torch.bmm(B1[:, t], m_t.unsqueeze(-1)).squeeze(-1)
            err_null = (r1[:, t] ** 2).sum(dim=-1)
            err_rls = ((r1[:, t] - r_pred) ** 2).sum(dim=-1)
            delta_mdl_res = delta_mdl_res + (err_null - err_rls)

            lp_rls = torch.log_softmax(lg_t, dim=-1)
            tgt_proxy = s_obs1[:, t].unsqueeze(-1)
            nll_null_t = -p_null1[:, t].gather(-1, tgt_proxy).squeeze(-1)
            nll_rls_t = -lp_rls.gather(-1, tgt_proxy).squeeze(-1)
            delta_mdl_nll = delta_mdl_nll + (nll_null_t - nll_rls_t)

    # Full Para 1 sufficient statistics (all 5 transitions 0..4)
    G_p1 = G_ep
    u_p1 = u_ep
    m_p1_star = m1_list[-1]  # step T_STEPS-1 already accumulated j=0..4

    # Birth decision for persistent bank
    born = delta_mdl_nll > float(mdl_lambda)  # [N] bool
    born_f = born.to(dtype=dtype).view(n, 1, 1)
    G_persist_base = G_p1 * born_f
    u_persist_base = u_p1 * born.to(dtype=dtype).view(n, 1)

    # Paragraph 2 rollout: Episodic vs Persistent
    G2_ep = torch.zeros(n, D_MU, D_MU, device=dev, dtype=dtype)
    u2_ep = torch.zeros(n, D_MU, device=dev, dtype=dtype)
    G2_per = G_persist_base.clone()
    u2_per = u_persist_base.clone()

    logits2_ep = []
    logits2_per = []
    m2_ep_list = []
    m2_per_list = []
    for t in range(T_STEPS):
        if t > 0:
            G2_ep = G2_ep + btB2[:, t - 1]
            u2_ep = u2_ep + btr2[:, t - 1]
            G2_per = G2_per + btB2[:, t - 1]
            u2_per = u2_per + btr2[:, t - 1]
        m2_e = torch.zeros(n, D_MU, device=dev, dtype=dtype) if t == 0 else _solve_ridge(G2_ep, u2_ep, gamma)
        m2_p = _solve_ridge(G2_per, u2_per, gamma) * born.to(dtype=dtype).view(n, 1) if t == 0 else _solve_ridge(G2_per, u2_per, gamma)
        m2_ep_list.append(m2_e)
        m2_per_list.append(m2_p)
        logits2_ep.append(model.readout(b2[:, t] + torch.bmm(B2[:, t], m2_e.unsqueeze(-1)).squeeze(-1)))
        logits2_per.append(model.readout(b2[:, t] + torch.bmm(B2[:, t], m2_p.unsqueeze(-1)).squeeze(-1)))

    # Final full 10-step unconditional Ridge estimate m_{p1+p2}^* (diagnostic for full trait recovery)
    G_full_10 = G_p1 + btB2.sum(dim=1)
    u_full_10 = u_p1 + btr2.sum(dim=1)
    m_full10_star = _solve_ridge(G_full_10, u_full_10, gamma)

    logits1_off = model.readout(b1)
    logits2_off = model.readout(b2)
    l1_ep = torch.stack(logits1_ep, dim=1)
    l2_ep = torch.stack(logits2_ep, dim=1)
    l2_per = torch.stack(logits2_per, dim=1)

    return {
        "off": (logits1_off.cpu().numpy(), logits2_off.cpu().numpy()),
        "episodic": (l1_ep.cpu().numpy(), l2_ep.cpu().numpy()),
        "persistent": (l1_ep.cpu().numpy(), l2_per.cpu().numpy()),
        "m_p1_star": m_p1_star.cpu().numpy(),
        "m_full10_star": m_full10_star.cpu().numpy(),
        "delta_mdl_nll": delta_mdl_nll.cpu().numpy(),
        "delta_mdl_res": delta_mdl_res.cpu().numpy(),
        "born": born.cpu().numpy(),
        "a_cat": torch.cat([a1, a2], dim=0),
        "alpha_cat": torch.cat([al1, al2], dim=0),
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


def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    diff = pos[:, None] - neg[None, :]
    return float(((diff > 0).mean() + 0.5 * (diff == 0).mean()))


def fit_trait_probe_and_eval(
    m_train: np.ndarray,  # [24, 16]
    train_traits: np.ndarray,  # [24, 4] in {0, 1}
    eval_m_by_split: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> dict[str, Any]:
    """Fit Ridge linear probe ONLY on M_train and test zero-shot trait decoding on held m*."""
    X_tr = np.concatenate([m_train, np.ones((m_train.shape[0], 1), dtype=np.float64)], axis=1)
    Y_tr = 2.0 * train_traits.astype(np.float64) - 1.0  # {-1, +1}
    reg = 1e-2 * np.eye(X_tr.shape[1], dtype=np.float64)
    reg[-1, -1] = 0.0
    W = np.linalg.solve(X_tr.T @ X_tr + reg, X_tr.T @ Y_tr)  # [17, 4]

    out: dict[str, Any] = {}
    # Also check train fit accuracy
    tr_pred = (X_tr @ W > 0).astype(np.int64)
    out["train_bit_acc"] = float((tr_pred == train_traits).mean())
    out["train_combo_acc"] = float((tr_pred == train_traits).all(axis=1).mean())

    for sp_name, (m_ep, ent_ids, traits_ep) in eval_m_by_split.items():
        X_ev = np.concatenate([m_ep, np.ones((m_ep.shape[0], 1), dtype=np.float64)], axis=1)
        ep_pred = (X_ev @ W > 0).astype(np.int64)
        ep_bit = float((ep_pred == traits_ep).mean())
        ep_combo = float((ep_pred == traits_ep).all(axis=1).mean())
        m_norm = float(np.linalg.norm(m_ep, axis=-1).mean())

        # Entity-pooled m* across episodes per unique held entity
        uniq_ids = np.unique(ent_ids)
        m_mean_list = []
        tr_mean_list = []
        for uid in uniq_ids:
            sel = ent_ids == uid
            m_mean_list.append(m_ep[sel].mean(axis=0))
            tr_mean_list.append(traits_ep[sel][0])
        m_ent = np.stack(m_mean_list, axis=0)
        tr_ent = np.stack(tr_mean_list, axis=0)
        X_ent = np.concatenate([m_ent, np.ones((m_ent.shape[0], 1), dtype=np.float64)], axis=1)
        ent_pred = (X_ent @ W > 0).astype(np.int64)
        out[sp_name] = {
            "mean_m_norm": m_norm,
            "episode_bit_acc": ep_bit,
            "episode_combo_acc": ep_combo,
            "entity_pooled_bit_acc": float((ent_pred == tr_ent).mean()),
            "entity_pooled_combo_acc": float((ent_pred == tr_ent).all(axis=1).mean()),
        }
    return out


def tune_on_validation(
    model: AffineStableRLSModel,
    val_seen_x1: torch.Tensor,
    val_seen_x2: torch.Tensor,
    val_seen_y1: np.ndarray,
    val_seen_y2: np.ndarray,
    val_noise_x1: torch.Tensor,
    val_noise_x2: torch.Tensor,
    gamma_grid: list[float],
) -> tuple[float, float, dict[str, Any]]:
    best_gamma = float(gamma_grid[0])
    best_acc = -1.0
    best_nll = 1e9
    for g in gamma_grid:
        out_vs = infer_rls_episode_pair(model, val_seen_x1, val_seen_x2, gamma=float(g), mdl_lambda=0.0)
        l1_ep, l2_ep = out_vs["episodic"]
        s1 = _slice_stats(l1_ep[:, 2:], val_seen_y1[:, 2:])
        s2 = _slice_stats(l2_ep[:, 2:], val_seen_y2[:, 2:])
        mean_acc = 0.5 * (s1["acc"] + s2["acc"])
        mean_nll = 0.5 * (s1["nll"] + s2["nll"])
        if mean_acc > best_acc + 1e-9 or (abs(mean_acc - best_acc) <= 1e-9 and mean_nll < best_nll):
            best_acc = mean_acc
            best_nll = mean_nll
            best_gamma = float(g)

    # Tune mdl_lambda on Val-SeenCombo vs Val-Noise using best_gamma
    out_vs = infer_rls_episode_pair(model, val_seen_x1, val_seen_x2, gamma=best_gamma, mdl_lambda=0.0)
    out_vn = infer_rls_episode_pair(model, val_noise_x1, val_noise_x2, gamma=best_gamma, mdl_lambda=0.0)
    sc = np.concatenate([out_vs["delta_mdl_nll"], out_vn["delta_mdl_nll"]])
    lb = np.concatenate([
        np.ones(out_vs["delta_mdl_nll"].shape[0], dtype=np.int64),
        np.zeros(out_vn["delta_mdl_nll"].shape[0], dtype=np.int64),
    ])
    uniq = np.sort(np.unique(sc))
    cands = [float(uniq[0] - 1e-3)] + [0.5 * float(uniq[i] + uniq[i + 1]) for i in range(len(uniq) - 1)] + [float(uniq[-1] + 1e-3)]
    best_lam = 0.0
    best_bal = -1.0
    for lam in cands:
        tpr = float((out_vs["delta_mdl_nll"] > lam).mean())
        tnr = float((out_vn["delta_mdl_nll"] <= lam).mean())
        bal = 0.5 * (tpr + tnr)
        if bal > best_bal + 1e-9 or (abs(bal - best_bal) <= 1e-9 and abs(lam) < abs(best_lam)):
            best_bal = bal
            best_lam = float(lam)

    val_auroc = auroc(sc, lb)
    return best_gamma, best_lam, {
        "gamma": best_gamma,
        "mdl_lambda": best_lam,
        "val_seen_ep_acc": best_acc,
        "val_seen_ep_nll": best_nll,
        "val_mdl_auroc": val_auroc,
        "val_bal_birth_acc": best_bal,
    }
