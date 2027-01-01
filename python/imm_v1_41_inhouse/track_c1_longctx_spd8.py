"""IMM v1.41 Track C1 (Pillar III): Mahalanobis Surprise Filtering, Directional SPD8 Downdates & Sparse Top-2 Routing.

Implements Gate G-C1 upgrades plugging cleanly into ``imm_v1_40_zero_crutch.models_1_40``:
  1. MahalanobisDeltaSPD8Cabinet(SPD8CabinetL1BlockV140):
     a) Mahalanobis innovation write filter:
        d_M^2(t) = (v_t - v_hat_b)^T Lambda_b (v_t - v_hat_b) >= 0,
        alpha_t  = sigmoid(w_m * log1p(d_M^2(t)) + b_m)
     b) Directional subspace precision downdate along unit key u_k:
        Lambda_erased = PDCholeskyFloor(
            Lambda_b - beta_t * (Lambda_b u_k)(Lambda_b u_k)^T / (u_k^T Lambda_b u_k + eps),
            Lambda_min,
        )
        with matching natural-parameter update eta_b = Lambda_b @ mu_b preserving orthogonal subspaces.
     c) Sparse Top-2 booth routing + centroid Gram orthogonality loss L_orth.
  2. Stateful TBPTT training (8k-32k carry, p_l0_reset=0.25) + 1k..64k multi-needle overwrite sweep
     + ablation falsification control + 20-fact x 10-permutation order-invariance audit.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import time
from typing import Any

import torch
from torch import nn
import torch.nn.functional as F
import torch.utils.checkpoint as cp

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

from imm_v1_38_stage_e.chat_session_cli import StageEPlainChatCodec, resolve_tok_path
from imm_v1_40_zero_crutch import BOS_ID, EOS_ID, PAD_ID, SEP_ID, VOCAB_SIZE_V140
from imm_v1_40_zero_crutch.models_1_40 import (
    HybridL0BlockV140,
    IMMPureLM_v1_40,
    SPD8CabinetL1BlockV140,
    V140ZeroCrutchWarmV139,
    V140_TIERS,
    _compute_birth_gates_and_pool,
    active_non_emb_params_v140,
    build_mup_optimizer_v1_40,
    build_v140_model,
)
from imm_v1_40_zero_crutch.run_zero_crutch_v_plus_1_sft import build_and_load_init_ckpt_v140
from imm_v1_40_zero_crutch.triton_kernels_1_40 import (
    fused_linear_marginal_ce,
    pack_tril_d,
    unpack_tril_d,
)

SIGNED_BY_MODEL = "Gemini 4 Flash"
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_TOK_PATH = REPO_ROOT / "public" / "data" / "v1_38_stage_e" / "tokenizer_1_38_bpe16k.json"

CANDIDATE_ENTITY_WORDS: tuple[str, ...] = (
    "Alice", "Bob", "John", "Mary", "David", "Sarah", "Tom", "Anna",
    "Mark", "Paul", "Jack", "Luke", "Alex", "Eric", "Adam", "Ben",
    "Sam", "Dan", "Jane", "Lisa", "Emma", "Mike", "Dave", "Chris",
)

CANDIDATE_VALUE_WORDS: tuple[str, ...] = (
    "archive", "bridge", "castle", "garden", "tunnel", "market", "temple", "forest",
    "island", "desert", "valley", "copper", "silver", "river", "falcon", "shadow",
    "spark", "frost", "stone", "crown", "ocean", "mountain", "tower", "office",
    "school", "church", "station", "kitchen", "library", "hospital", "factory", "village",
    "palace", "museum", "theater", "planet", "window", "camera", "engine", "ticket",
    "bottle", "basket", "pocket", "button", "needle", "pencil", "signal", "letter",
    "golden", "winter", "summer", "spring", "circle", "square",
)

CHITCHAT_FILLER_TEXT = (
    "The river is calm and the silver light shines over the quiet valley every morning. "
    "People walk past the stone bridge and greet their friends near the market square. "
)


def enforce_strict_fp32_v141() -> None:
    """Enforce strict IEEE FP32 matrix math across CUDA/cuDNN backends."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def pd_cholesky_floor_downdate(
    lambda_mat: torch.Tensor,
    beta_t: torch.Tensor,
    u_k: torch.Tensor,
    lambda_min: float = 1e-3,
    eps: float = 1e-6,
    eye: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Rank-1 subspace precision downdate floored strictly above lambda_min * I.

    Computes:
      Lambda_erased = PDCholeskyFloor(
          Lambda - beta_t * (Lambda u_k)(Lambda u_k)^T / (u_k^T Lambda u_k + eps),
          lambda_min,
      )
    without mutating directions Lambda-orthogonal to u_k, and guaranteeing zero
    Cholesky or NaN faults across arbitrary adversarial downdate sequences.
    """
    d_dim = int(lambda_mat.shape[-1])
    if eye is None:
        eye = torch.eye(d_dim, device=lambda_mat.device, dtype=lambda_mat.dtype)
    lam_sym = 0.5 * (lambda_mat + lambda_mat.transpose(-1, -2))

    q = torch.einsum("...ij,...j->...i", lam_sym, u_k)
    denom = (u_k * q).sum(dim=-1) + float(eps)

    # Analytic Loewner upper bound: lam_sym - beta * q q^T / denom >= (1.02 * lambda_min) * I
    excess = lam_sym - (float(lambda_min) * 1.02) * eye
    L_ex, info_ex = torch.linalg.cholesky_ex(excess)
    ok_ex = info_ex == 0
    L_ex_safe = torch.where(ok_ex.unsqueeze(-1).unsqueeze(-1), L_ex, eye)
    x_sol = torch.cholesky_solve(q.unsqueeze(-1), L_ex_safe).squeeze(-1)
    q_inv_q = F.relu((q * x_sol).sum(dim=-1)) + float(eps)
    ratio = denom / q_inv_q
    ones_like = ratio.new_ones(())
    zeros_like = ratio.new_zeros(())
    cap = torch.where(ok_ex, torch.where(ratio < 1.0, ratio, ones_like), zeros_like)
    beta_cur = beta_t * cap * 0.995

    outer_q = q.unsqueeze(-1) * q.unsqueeze(-2)
    lam_cand = lam_sym
    floor_target = float(lambda_min) * 1.0005
    passed_floor = False
    for _ in range(10):
        scale = beta_cur / denom
        cand_raw = lam_sym - scale.unsqueeze(-1).unsqueeze(-1) * outer_q
        lam_cand = 0.5 * (cand_raw + cand_raw.transpose(-1, -2))
        _, info_m = torch.linalg.cholesky_ex(lam_cand - floor_target * eye)
        if not bool((info_m != 0).any()):
            passed_floor = True
            break
        beta_cur = torch.where(info_m != 0, 0.5 * beta_cur, beta_cur)

    if not passed_floor:
        _, info_final = torch.linalg.cholesky_ex(lam_cand - floor_target * eye)
        if bool((info_final != 0).any()):
            beta_cur = torch.where(info_final != 0, beta_cur.new_zeros(()), beta_cur)
            scale = beta_cur / denom
            cand_raw = lam_sym - scale.unsqueeze(-1).unsqueeze(-1) * outer_q
            lam_cand = 0.5 * (cand_raw + cand_raw.transpose(-1, -2))

    L_erased = torch.linalg.cholesky(lam_cand)
    return lam_cand, L_erased, beta_cur, q, denom


def _c1_segment_forward(
    v_obs_c: torch.Tensor,
    v_obs2_c: torch.Tensor,
    u_k_read_c: torch.Tensor,
    u_k_write_c: torch.Tensor,
    w_read_logits_c: torch.Tensor,
    w_write_logits_c: torch.Tensor,
    p_bias_c: torch.Tensor,
    valid_c: torch.Tensor,
    mu_cur: torch.Tensor,
    L_cur: torch.Tensor,
    w_m: torch.Tensor,
    b_m: torch.Tensor,
    beta_base: torch.Tensor,
    write_scale: torch.Tensor,
    read_basis: torch.Tensor,
    lambda_min: float,
    ablation_uniform_decay: bool,
    uniform_rho: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run one segment of C1 Mahalanobis + Directional SPD8 + Top-2 routing updates."""
    b, c_len, h_l1, n_booths = w_write_logits_c.shape
    d_dim = int(v_obs_c.shape[-1])
    idx_d = torch.arange(d_dim, device=v_obs_c.device)
    eye_d = torch.eye(d_dim, device=v_obs_c.device, dtype=torch.float32)

    ro_list: list[torch.Tensor] = []
    dl_list: list[torch.Tensor] = []
    mh_list: list[torch.Tensor] = []
    alpha_list: list[torch.Tensor] = []

    zero_ro = v_obs_c.new_zeros((b, h_l1, 2 * d_dim))
    zero_sc = v_obs_c.new_zeros((b, h_l1))
    eps = 1e-6

    rb0 = F.normalize(read_basis[:, 0, :], p=2, dim=-1, eps=1e-6)  # [H, D]
    rb1 = F.normalize(read_basis[:, 1, :], p=2, dim=-1, eps=1e-6)  # [H, D]

    is_diag_ablation = False
    if ablation_uniform_decay:
        off_diag_err = (L_cur - torch.diag_embed(L_cur[..., idx_d, idx_d])).abs().sum()
        is_diag_ablation = float(off_diag_err.item()) < 1e-7

    for t in range(c_len):
        vt_valid = valid_c[:, t]
        v_obs_t = v_obs_c[:, t]        # [B, H, D]
        v_obs2_t = v_obs2_c[:, t]      # [B, H, D]
        u_kr_t = u_k_read_c[:, t]      # [B, H, D]
        u_kw_t = u_k_write_c[:, t]     # [B, H, D]
        wr_log_t = w_read_logits_c[:, t]   # [B, H, N_B]
        ww_log_t = w_write_logits_c[:, t]  # [B, H, N_B]
        pb_t = p_bias_c[:, t]          # [B, H, N_B]

        diag_cur = L_cur[..., idx_d, idx_d]  # [B, H, N_B, D]
        val_s1 = v_obs_t[..., 0]   # [B, H]
        val_s2 = v_obs2_t[..., 0]  # [B, H]
        pred_scalar_w = (u_kw_t.unsqueeze(2) * mu_cur).sum(dim=-1)  # [B, H, N_B]

        if ablation_uniform_decay:
            # Falsification baseline: full-vector innovation without filter + dense softmax + uniform scalar decay
            err_b = v_obs_t.unsqueeze(2) - mu_cur
            if is_diag_ablation:
                whitened = diag_cur * err_b
            else:
                whitened = torch.einsum("bhndc,bhnd->bhnc", L_cur, err_b)
            d_m2_b = F.relu((whitened * whitened).sum(dim=-1))
            p_read = torch.softmax(-0.5 * d_m2_b + pb_t, dim=-1)
            mahal_t = (p_read * d_m2_b).sum(dim=-1)

            ro_vec = torch.cat([mu_cur, diag_cur], dim=-1)
            ro_t = (p_read.unsqueeze(-1) * ro_vec).sum(dim=2)

            r_dense = torch.softmax(ww_log_t, dim=-1)
            alpha_t = r_dense.new_ones((b, h_l1))

            # Uniform scalar precision decay + isotropic precision write across all booths
            if is_diag_ablation:
                diag_sq_next = (
                    float(uniform_rho) * (diag_cur * diag_cur)
                    + (r_dense * write_scale.view(1, h_l1, 1)).unsqueeze(-1)
                    + float(lambda_min)
                )
                diag_after = torch.sqrt(diag_sq_next)
                L_cand = torch.diag_embed(diag_after)
            else:
                lam_cur = torch.matmul(L_cur, L_cur.transpose(-1, -2))
                lam_next = float(uniform_rho) * lam_cur + (
                    r_dense * write_scale.view(1, h_l1, 1)
                ).unsqueeze(-1).unsqueeze(-1) * eye_d.view(1, 1, 1, d_dim, d_dim)
                lam_floor = float(lambda_min) * eye_d.view(1, 1, 1, d_dim, d_dim)
                lam_next = 0.5 * (lam_next + lam_next.transpose(-1, -2)) + lam_floor
                L_cand = torch.linalg.cholesky(lam_next)
                diag_after = L_cand[..., idx_d, idx_d]

            mu_cand = mu_cur + r_dense.unsqueeze(-1) * err_b
            dl_b = 2.0 * (torch.log(diag_after) - torch.log(diag_cur)).sum(dim=-1)
            dlogdet_t = (r_dense * dl_b).sum(dim=-1)

            vm_b = vt_valid.view(b, 1, 1, 1)
            mu_next = torch.where(vm_b, mu_cand, mu_cur)
            L_next = torch.where(vm_b.unsqueeze(-1), L_cand, L_cur)
        else:
            # C1: Exact directional Mahalanobis innovation along key u_kw_t
            err_dir = (val_s1.unsqueeze(-1) - pred_scalar_w).unsqueeze(-1) * u_kw_t.unsqueeze(2)
            whitened = torch.einsum("bhndc,bhnd->bhnc", L_cur, err_dir)
            d_m2_b = F.relu((whitened * whitened).sum(dim=-1))  # [B, H, N_B]

            pred_scalar_r = (u_kr_t.unsqueeze(2) * mu_cur).sum(dim=-1)  # [B, H, N_B]
            p_read_full = torch.softmax(wr_log_t + pb_t, dim=-1)
            mahal_t = (p_read_full * d_m2_b).sum(dim=-1)

            # Top-2 read with entity-invariant basis readout (preserves both slot-0 and slot-1 scalars)
            r_top2_vals, r_top2_idx = torch.topk(wr_log_t + pb_t, k=2, dim=-1)
            r_top2_w = torch.softmax(r_top2_vals, dim=-1)
            pr_top2 = torch.gather(pred_scalar_r, 2, r_top2_idx)  # [B, H, 2]
            ro_first = (r_top2_w[..., 0:1] * pr_top2[..., 0:1]) * rb0.unsqueeze(0)
            diag_r = torch.gather(
                diag_cur, 2, r_top2_idx.unsqueeze(-1).expand(-1, -1, -1, d_dim)
            )
            ro_second = (
                0.2 * (r_top2_w.unsqueeze(-1) * diag_r).sum(dim=2)
                + (r_top2_w[..., 1:2] * pr_top2[..., 1:2]) * rb1.unsqueeze(0)
            )
            ro_t = torch.cat([ro_first, ro_second], dim=-1)

            # Sparse Top-2 routing: softmax over top-2 logits ONLY, zero on B-2 booths
            top2_vals, top2_idx = torch.topk(ww_log_t, k=2, dim=-1)
            top2_weights = torch.softmax(top2_vals, dim=-1)  # [B, H, 2]

            # Gather Top-2 booth states ONLY (unrouted B-2 booths are 100% untouched)
            idx_vec = top2_idx.unsqueeze(-1).expand(-1, -1, -1, d_dim)
            idx_mat = idx_vec.unsqueeze(-1).expand(-1, -1, -1, -1, d_dim)
            mu_top2 = torch.gather(mu_cur, 2, idx_vec)
            L_top2 = torch.gather(L_cur, 2, idx_mat)
            d_m2_top2 = torch.gather(d_m2_b, 2, top2_idx)

            # Learned per-head Mahalanobis innovation write filter
            alpha_top2 = torch.sigmoid(
                w_m.view(1, h_l1, 1) * torch.log1p(d_m2_top2) + b_m.view(1, h_l1, 1)
            )
            alpha_t = (top2_weights * alpha_top2).sum(dim=-1)

            top2_peak_norm = top2_weights / (top2_weights[..., 0:1] + eps)
            beta_top2 = beta_base.view(1, h_l1, 1) * alpha_top2 * top2_peak_norm
            w_top2 = write_scale.view(1, h_l1, 1) * top2_weights * alpha_top2

            # Directional subspace precision downdate + matching natural-parameter erasure
            lam_top2 = torch.matmul(L_top2, L_top2.transpose(-1, -2))
            eta_top2 = torch.einsum("bhkdj,bhkj->bhkd", lam_top2, mu_top2)
            u_k_top2 = u_kw_t.unsqueeze(2).expand(-1, -1, 2, -1)

            lam_erased, _, beta_eff, q_vec, denom = pd_cholesky_floor_downdate(
                lam_top2, beta_top2, u_k_top2, lambda_min=lambda_min, eps=eps, eye=eye_d
            )
            u_dot_eta = (u_k_top2 * eta_top2).sum(dim=-1)
            eta_erased = eta_top2 - (beta_eff * u_dot_eta / denom).unsqueeze(-1) * q_vec

            # Rank-1 subspace write along u_k (slot-0 gets val_s1, slot-1 gets val_s2)
            val_top2 = torch.stack([val_s1, val_s2], dim=-1)  # [B, H, 2]
            u_outer = u_k_top2.unsqueeze(-1) * u_k_top2.unsqueeze(-2)
            lam_written = lam_erased + w_top2.unsqueeze(-1).unsqueeze(-1) * u_outer
            lam_written = 0.5 * (lam_written + lam_written.transpose(-1, -2))
            eta_written = eta_erased + (w_top2 * val_top2).unsqueeze(-1) * u_k_top2

            L_cand_top2 = torch.linalg.cholesky(lam_written)
            mu_cand_top2 = torch.cholesky_solve(eta_written.unsqueeze(-1), L_cand_top2).squeeze(-1)

            diag_before_top2 = L_top2[..., idx_d, idx_d]
            diag_after_top2 = L_cand_top2[..., idx_d, idx_d]
            dl_top2 = 2.0 * (torch.log(diag_after_top2) - torch.log(diag_before_top2)).sum(dim=-1)
            dlogdet_t = (top2_weights * dl_top2).sum(dim=-1)

            vm_vec = vt_valid.view(b, 1, 1, 1)
            vm_mat = vt_valid.view(b, 1, 1, 1, 1)
            mu_cand_eff = torch.where(vm_vec, mu_cand_top2, mu_top2)
            L_cand_eff = torch.where(vm_mat, L_cand_top2, L_top2)

            mu_next = mu_cur.scatter(2, idx_vec, mu_cand_eff)
            L_next = L_cur.scatter(2, idx_mat, L_cand_eff)

        v_row = vt_valid.view(b, 1)
        ro_list.append(torch.where(v_row.unsqueeze(-1), ro_t, zero_ro))
        dl_list.append(torch.where(v_row, dlogdet_t, zero_sc))
        mh_list.append(torch.where(v_row, mahal_t, zero_sc))
        alpha_list.append(torch.where(v_row, alpha_t, zero_sc))

        mu_cur = mu_next
        L_cur = L_next

    return (
        torch.stack(ro_list, dim=1),
        torch.stack(dl_list, dim=1),
        torch.stack(mh_list, dim=1),
        torch.stack(alpha_list, dim=1),
        mu_cur,
        L_cur,
        v_obs_c.new_zeros((1,)),
    )


class MahalanobisDeltaSPD8Cabinet(SPD8CabinetL1BlockV140):
    """L1 SPD8 Precision-Memory Cabinet with Mahalanobis filtering, directional downdate & Top-2 routing."""

    def __init__(
        self,
        d_model: int,
        h_l1: int,
        n_booths: int,
        d_ff: int,
        n_layers_total: int = 1,
        prior_scale: float = 0.5,
        ckpt_stride: int = 32,
        spd_dim: int = 8,
        seq_window: int | None = None,
        lambda_min: float = 1e-3,
        lambda_orth: float = 0.05,
        ablation_uniform_decay: bool = False,
        uniform_rho: float = 0.99,
    ) -> None:
        super().__init__(
            d_model=d_model,
            h_l1=h_l1,
            n_booths=n_booths,
            d_ff=d_ff,
            n_layers_total=n_layers_total,
            prior_scale=prior_scale,
            ckpt_stride=ckpt_stride,
            spd_dim=spd_dim,
            seq_window=seq_window,
        )
        self.lambda_min = float(lambda_min)
        self.lambda_orth = float(lambda_orth)
        self.ablation_uniform_decay = bool(ablation_uniform_decay)
        self.uniform_rho = float(uniform_rho)
        self.route_scale = 8.0

        # Key projection u_k = k_t / (||k_t|| + eps) + 2-tap causal context + normalized router centroids
        self.key_proj = nn.Linear(self.d_model, self.v_dim, bias=True)
        self.key_prev_proj = nn.Linear(self.d_model, self.v_dim, bias=True)
        self.v_slot2_proj = nn.Linear(self.d_model, self.v_dim, bias=False)
        self.key_shift_logit = nn.Parameter(torch.full((self.h_l1,), -4.0))
        self.read_basis = nn.Parameter(torch.randn(self.h_l1, 2, self.d_booth))
        self.router_centroids = nn.Parameter(
            torch.randn(self.h_l1, self.n_booths, self.d_model) / math.sqrt(float(self.d_model))
        )
        # Per-head learned Mahalanobis write filter (w_m > 0, b_m) and erasure strength beta
        self.w_m_raw = nn.Parameter(torch.full((self.h_l1,), 6.0))
        self.b_m = nn.Parameter(torch.full((self.h_l1,), -6.5))
        self.beta_logit = nn.Parameter(torch.full((self.h_l1,), 3.5))
        self.write_scale_raw = nn.Parameter(torch.full((self.h_l1,), 8.0))

        self._last_alpha_t: torch.Tensor | None = None
        self._last_l_orth: torch.Tensor | None = None
        self._last_telemetry: dict[str, float] = {}
        self.post_init_c1()

    def post_init_c1(self, lm_causal_shift: bool = False) -> None:
        """Initialize C1 projections, read basis, and orthogonal router centroids cleanly."""
        inv_sqrt_d = 1.0 / math.sqrt(float(self.d_model))
        with torch.no_grad():
            if lm_causal_shift:
                nn.init.normal_(self.key_proj.weight, mean=0.0, std=0.01)
                nn.init.normal_(self.key_prev_proj.weight, mean=0.0, std=0.25)
                self.key_shift_logit.fill_(4.0)
                self.L_raw_0[..., : self.d_booth].fill_(1.8)
                self.w_m_raw.fill_(6.0)
                self.b_m.fill_(-8.0)
                self.write_scale_raw.fill_(8.0)
                nn.init.normal_(self.out_proj.weight, mean=0.0, std=0.25)
            else:
                nn.init.normal_(self.key_proj.weight, mean=0.0, std=inv_sqrt_d)
                nn.init.normal_(self.key_prev_proj.weight, mean=0.0, std=0.0)
                self.key_shift_logit.fill_(-4.0)
                self.w_m_raw.fill_(3.0)
                self.b_m.fill_(-2.5)
                self.write_scale_raw.fill_(4.0)
            self.key_proj.bias.zero_()
            self.key_prev_proj.bias.zero_()
            nn.init.normal_(self.v_slot2_proj.weight, mean=0.0, std=inv_sqrt_d)
            nn.init.normal_(self.read_basis, mean=0.0, std=1.0)
            nn.init.normal_(self.router_centroids, mean=0.0, std=inv_sqrt_d)
            self.beta_logit.fill_(3.5)

    def compute_router_orth_loss(self, lambda_orth: float | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute L_orth = lambda_orth * ||R_norm @ R_norm^T - I||_F^2 and off-diagonal cosine."""
        lam = self.lambda_orth if lambda_orth is None else float(lambda_orth)
        r_norm = F.normalize(self.router_centroids.float(), p=2, dim=-1, eps=1e-6)
        gram = torch.matmul(r_norm, r_norm.transpose(-1, -2))
        eye_b = torch.eye(self.n_booths, device=gram.device, dtype=gram.dtype)
        l_orth = lam * (gram - eye_b).pow(2).sum() / float(self.h_l1)
        off_mask = ~torch.eye(self.n_booths, dtype=torch.bool, device=gram.device)
        offdiag_cos = gram[..., off_mask].abs().mean()
        return l_orth, offdiag_cos

    def route_top2(self, x_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute router logits and sparse renormalized Top-2 write weights."""
        r_norm = F.normalize(self.router_centroids.float(), p=2, dim=-1, eps=1e-6)
        x_norm = F.normalize(x_in.float(), p=2, dim=-1, eps=1e-6)
        logits = torch.einsum("btd,hnd->bthn", x_norm, r_norm) * self.route_scale
        top2_vals, top2_idx = torch.topk(logits, k=2, dim=-1)
        top2_weights = torch.softmax(top2_vals, dim=-1)
        r_write = logits.new_zeros(logits.shape).scatter(-1, top2_idx, top2_weights)
        return logits, r_write, top2_idx

    def forward(
        self,
        hidden: torch.Tensor,
        valid_tok: torch.Tensor,
        mu_init: torch.Tensor | None = None,
        L_init: torch.Tensor | None = None,
        bf16_ffn: bool = False,
        debug_fp32: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        del debug_fp32
        b, t_len, _ = hidden.shape
        dev = hidden.device
        use_amp = bool(bf16_ffn and hidden.is_cuda)
        v_f = valid_tok.unsqueeze(-1).to(dtype=torch.float32)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            x_in = self.ln1(hidden * v_f) * v_f
            packed = self.in_proj(x_in)
            v_raw, _, p_bias_raw, _ = packed.split(
                [self.v_dim, self.route_dim, self.route_dim, self.h_l1], dim=-1
            )
            v2_raw = self.v_slot2_proj(x_in)
            x_prev = F.pad(x_in[:, :-1, :], (0, 0, 1, 0))
            x_prev2 = F.pad(x_prev[:, :-1, :], (0, 0, 1, 0))
            k_read_raw = self.key_proj(x_in) + self.key_prev_proj(x_prev)
            k_prev_raw = self.key_proj(x_prev) + self.key_prev_proj(x_prev2)

        with torch.amp.autocast(dev.type, enabled=False):
            x_f = x_in.to(dtype=torch.float32)
            x_prev_f = x_prev.to(dtype=torch.float32)
            x_prev2_f = x_prev2.to(dtype=torch.float32)
            v_obs = 3.0 * torch.tanh(
                v_raw.to(dtype=torch.float32).view(b, t_len, self.h_l1, self.d_booth)
            )
            v_obs2 = 3.0 * torch.tanh(
                v2_raw.to(dtype=torch.float32).view(b, t_len, self.h_l1, self.d_booth)
            )
            u_k_read = F.normalize(
                k_read_raw.to(dtype=torch.float32).view(b, t_len, self.h_l1, self.d_booth),
                p=2,
                dim=-1,
                eps=1e-6,
            )
            g_shift = torch.sigmoid(self.key_shift_logit.float()).view(1, 1, self.h_l1, 1)
            k_write_mix = (
                g_shift * k_prev_raw.to(dtype=torch.float32).view(b, t_len, self.h_l1, self.d_booth)
                + (1.0 - g_shift) * k_read_raw.to(dtype=torch.float32).view(b, t_len, self.h_l1, self.d_booth)
            )
            u_k_write = F.normalize(k_write_mix, p=2, dim=-1, eps=1e-6)

            g_s_mean = g_shift.mean()
            r_norm = F.normalize(self.router_centroids.float(), p=2, dim=-1, eps=1e-6)
            x_ctx_read = (1.0 - 0.95 * g_s_mean) * x_f + g_s_mean * x_prev_f
            x_ctx_prev = (1.0 - 0.95 * g_s_mean) * x_prev_f + g_s_mean * x_prev2_f
            x_route_read = F.normalize(x_ctx_read, p=2, dim=-1, eps=1e-6)
            x_route_prev = F.normalize(x_ctx_prev, p=2, dim=-1, eps=1e-6)
            w_read_logits = torch.einsum("btd,hnd->bthn", x_route_read, r_norm) * self.route_scale
            w_prev_logits = torch.einsum("btd,hnd->bthn", x_route_prev, r_norm) * self.route_scale
            w_write_logits = g_shift * w_prev_logits + (1.0 - g_shift) * w_read_logits
            p_read_bias = p_bias_raw.to(dtype=torch.float32).view(b, t_len, self.h_l1, self.n_booths)

            if mu_init is None:
                mu_cur = self.mu_0.unsqueeze(0).expand(b, -1, -1, -1).contiguous().to(dtype=torch.float32)
                L_cur = unpack_tril_d(
                    self.L_raw_0.unsqueeze(0).expand(b, -1, -1, -1).contiguous().to(dtype=torch.float32),
                    self.d_booth,
                    apply_softplus_diag=True,
                )
            else:
                assert L_init is not None
                mu_cur = mu_init.to(dtype=torch.float32)
                L_cur = unpack_tril_d(
                    L_init.to(dtype=torch.float32),
                    self.d_booth,
                    apply_softplus_diag=False,
                )

            w_m = F.softplus(self.w_m_raw.float())
            b_m = self.b_m.float()
            beta_base = torch.sigmoid(self.beta_logit.float())
            write_scale = F.softplus(self.write_scale_raw.float())
            r_basis = self.read_basis.float()

            stride = int(self.ckpt_stride)
            ro_chunks: list[torch.Tensor] = []
            dl_chunks: list[torch.Tensor] = []
            mh_chunks: list[torch.Tensor] = []
            al_chunks: list[torch.Tensor] = []

            for t0 in range(0, t_len, stride):
                t1 = t0 + stride
                if t1 > t_len:
                    t1 = t_len
                if self.training and (t_len > stride) and (v_obs.requires_grad or mu_cur.requires_grad or L_cur.requires_grad):
                    def _seg_fn(
                        v_s: torch.Tensor,
                        v2_s: torch.Tensor,
                        ukr_s: torch.Tensor,
                        ukw_s: torch.Tensor,
                        wrl_s: torch.Tensor,
                        wwl_s: torch.Tensor,
                        pb_s: torch.Tensor,
                        val_s: torch.Tensor,
                        mu_s: torch.Tensor,
                        L_s: torch.Tensor,
                        wm_p: torch.Tensor,
                        bm_p: torch.Tensor,
                        bt_p: torch.Tensor,
                        ws_p: torch.Tensor,
                        rb_p: torch.Tensor,
                    ) -> tuple[torch.Tensor, ...]:
                        return _c1_segment_forward(
                            v_s, v2_s, ukr_s, ukw_s, wrl_s, wwl_s, pb_s, val_s, mu_s, L_s,
                            wm_p, bm_p, bt_p, ws_p, rb_p,
                            self.lambda_min,
                            self.ablation_uniform_decay,
                            self.uniform_rho,
                        )

                    ro_c, dl_c, mh_c, al_c, mu_cur, L_cur, _ = cp.checkpoint(
                        _seg_fn,
                        v_obs[:, t0:t1],
                        v_obs2[:, t0:t1],
                        u_k_read[:, t0:t1],
                        u_k_write[:, t0:t1],
                        w_read_logits[:, t0:t1],
                        w_write_logits[:, t0:t1],
                        p_read_bias[:, t0:t1],
                        valid_tok[:, t0:t1],
                        mu_cur,
                        L_cur,
                        w_m,
                        b_m,
                        beta_base,
                        write_scale,
                        r_basis,
                        use_reentrant=False,
                    )
                else:
                    ro_c, dl_c, mh_c, al_c, mu_cur, L_cur, _ = _c1_segment_forward(
                        v_obs[:, t0:t1],
                        v_obs2[:, t0:t1],
                        u_k_read[:, t0:t1],
                        u_k_write[:, t0:t1],
                        w_read_logits[:, t0:t1],
                        w_write_logits[:, t0:t1],
                        p_read_bias[:, t0:t1],
                        valid_tok[:, t0:t1],
                        mu_cur,
                        L_cur,
                        w_m,
                        b_m,
                        beta_base,
                        write_scale,
                        r_basis,
                        self.lambda_min,
                        self.ablation_uniform_decay,
                        self.uniform_rho,
                    )
                ro_chunks.append(ro_c)
                dl_chunks.append(dl_c)
                mh_chunks.append(mh_c)
                al_chunks.append(al_c)

            booth_ro = torch.cat(ro_chunks, dim=1)
            delta_ld = torch.cat(dl_chunks, dim=1)
            mahal_innov = torch.cat(mh_chunks, dim=1)
            alpha_all = torch.cat(al_chunks, dim=1)
            L_final = pack_tril_d(L_cur, self.d_booth)
            l_orth, offdiag_cos = self.compute_router_orth_loss()

        self._last_booth_readout = booth_ro
        self._last_delta_logdet = delta_ld
        self._last_mahal_innov = mahal_innov
        self._last_alpha_t = alpha_all
        self._last_l_orth = l_orth

        with torch.no_grad():
            v_rw = valid_tok.view(b, t_len, 1).to(dtype=torch.float32)
            v_denom = v_rw.sum() * float(self.h_l1) + 1e-6
            mean_d_m2 = float(((mahal_innov * v_rw).sum() / v_denom).item())
            mean_alpha = float(((alpha_all * v_rw).sum() / v_denom).item())
            self._last_a_mean = (alpha_all * v_rw).sum() / v_denom

            eye_d = torch.eye(self.d_booth, device=L_cur.device, dtype=torch.float32)
            L_inv = torch.linalg.solve_triangular(
                L_cur,
                eye_d.view(1, 1, 1, self.d_booth, self.d_booth).expand_as(L_cur),
                upper=False,
            )
            tr_sigma_b = (L_inv * L_inv).sum(dim=(-1, -2))
            idx_d = torch.arange(self.d_booth, device=L_cur.device)
            logdet_sigma_b = -2.0 * torch.log(L_cur[..., idx_d, idx_d]).sum(dim=-1)
            self._last_telemetry = {
                "mean_d_m2": mean_d_m2,
                "mean_alpha_t": mean_alpha,
                "mean_tr_sigma": float(tr_sigma_b.mean().item()),
                "mean_logdet_sigma": float(logdet_sigma_b.mean().item()),
                "offdiag_router_cos": float(offdiag_cos.item()),
            }

        ro_flat = booth_ro.reshape(b, t_len, self.ro_dim)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            h_mid = (hidden + self.out_proj(self.ln_ro(ro_flat))) * v_f
            h_out = self._ffn_block(h_mid, v_f)
        return h_out.to(dtype=torch.float32), mu_cur, L_final, booth_ro, delta_ld, mahal_innov


def upgrade_v140_to_c1(
    model: IMMPureLM_v1_40,
    lambda_min: float = 1e-3,
    lambda_orth: float = 0.05,
    ckpt_stride: int = 256,
    ablation_uniform_decay: bool = False,
    fresh_init_lm: bool = False,
) -> IMMPureLM_v1_40:
    """Plug MahalanobisDeltaSPD8Cabinet into every L1 layer of an IMMPureLM_v1_40 model."""
    for li, mod in enumerate(model.layers):
        if isinstance(mod, SPD8CabinetL1BlockV140):
            c1_block = MahalanobisDeltaSPD8Cabinet(
                d_model=mod.d_model,
                h_l1=mod.h_l1,
                n_booths=mod.n_booths,
                d_ff=mod.d_ff,
                n_layers_total=mod.n_layers_total,
                prior_scale=mod.prior_scale,
                ckpt_stride=ckpt_stride,
                spd_dim=mod.d_booth,
                seq_window=mod.seq_window,
                lambda_min=lambda_min,
                lambda_orth=lambda_orth,
                ablation_uniform_decay=ablation_uniform_decay,
            ).to(device=next(mod.parameters()).device, dtype=torch.float32)
            # Transfer shared v1.40 L1 weights cleanly
            c1_block.load_state_dict(mod.state_dict(), strict=False)
            c1_block.post_init_c1(lm_causal_shift=True)
            if not fresh_init_lm:
                # Preserve pretrained v1.40 out_proj and L_raw_0 when warm-starting from checkpoint
                with torch.no_grad():
                    c1_block.out_proj.weight.copy_(mod.out_proj.weight)
                    c1_block.L_raw_0.copy_(mod.L_raw_0)
            model.layers[li] = c1_block
    return model


def build_v141_c1_model(
    tier_name: str = "XS_250k",
    device: torch.device | str = "cpu",
    vocab_size: int = VOCAB_SIZE_V140,
    p_l0_reset: float = 0.25,
    lambda_min: float = 1e-3,
    lambda_orth: float = 0.05,
    ckpt_stride: int = 256,
    ablation_uniform_decay: bool = False,
    fresh_init_lm: bool = True,
) -> IMMPureLM_v1_40:
    """Construct an IMMPureLM_v1_40 model upgraded with C1 Mahalanobis/Delta SPD8 cabinets."""
    enforce_strict_fp32_v141()
    base = build_v140_model(
        tier_name=tier_name,
        device=device,
        vocab_size=vocab_size,
        p_l0_reset=p_l0_reset,
    )
    if fresh_init_lm:
        # Keep untrained stem/L0 initial residuals gentle so L1 receives clean token embeddings at step 0
        with torch.no_grad():
            base.stem.dw_conv1.bias.zero_()
            base.stem.dw_conv2.bias.zero_()
            base.stem.dw_conv3.bias.zero_()
            base.stem.pw_proj.weight.mul_(0.01)
            for mod in base.layers:
                if isinstance(mod, HybridL0BlockV140):
                    mod.o_proj.weight.mul_(0.01)
                    mod.ff2.weight.mul_(0.01)
    return upgrade_v140_to_c1(
        base,
        lambda_min=lambda_min,
        lambda_orth=lambda_orth,
        ckpt_stride=ckpt_stride,
        ablation_uniform_decay=ablation_uniform_decay,
        fresh_init_lm=fresh_init_lm,
    )


def forward_lm_stateful(
    model: IMMPureLM_v1_40,
    input_ids: torch.Tensor,
    layer_states: tuple[tuple[torch.Tensor, ...], ...] | None = None,
    conv_ring_init: torch.Tensor | None = None,
    h_pool_init: torch.Tensor | None = None,
    l0_reset_mask: torch.Tensor | None = None,
    targets: torch.Tensor | None = None,
    ce_mask: torch.Tensor | None = None,
    lambda_mdl: float = 0.001,
    lambda_orth: float = 0.05,
    bf16_k1: bool = False,
    bf16_ffn: bool = False,
    debug_fp32: bool = True,
    return_logits: bool = True,
) -> tuple[torch.Tensor | None, dict[str, Any]]:
    """Stateful forward_lm supporting TBPTT state carry across chunks and L1 telemetry aggregation."""
    enforce_strict_fp32_v141()
    dev = input_ids.device
    valid_tok = input_ids != PAD_ID
    reset_eff = model._sample_l0_reset_mask(input_ids, valid_tok, l0_reset_mask)

    emb_seq = model.embed_tokens(input_ids) * valid_tok.unsqueeze(-1).to(dtype=model.emb.weight.dtype)
    with torch.amp.autocast(dev.type, enabled=False):
        h, conv_ring = model.stem.forward_with_state(
            emb_seq.to(dtype=torch.float32), valid_tok, conv_ring_init=conv_ring_init
        )

    next_states: list[tuple[torch.Tensor, ...]] = []
    last_ro: torch.Tensor | None = None
    last_dl: torch.Tensor | None = None
    last_mh: torch.Tensor | None = None
    orth_losses: list[torch.Tensor] = []
    tel_list: list[dict[str, float]] = []

    for li in range(model.n_layers):
        st_in = None if layer_states is None else layer_states[li]
        h, st_o, ro_o, dl_o, mh_o = model._run_layer(
            li, h, valid_tok, st_in, reset_eff, bf16_k1, bf16_ffn, debug_fp32
        )
        next_states.append(st_o)
        if ro_o is not None:
            last_ro, last_dl, last_mh = ro_o, dl_o, mh_o
        mod = model.layers[li]
        if isinstance(mod, MahalanobisDeltaSPD8Cabinet):
            l_o, _ = mod.compute_router_orth_loss(lambda_orth=lambda_orth)
            orth_losses.append(l_o)
            if mod._last_telemetry:
                tel_list.append(mod._last_telemetry)

    with torch.amp.autocast(dev.type, enabled=False):
        h_ln = model.ln_f(h.to(dtype=torch.float32))
        assert last_ro is not None and last_dl is not None and last_mh is not None
        _, g_bind, _, g_birth, h_pool = _compute_birth_gates_and_pool(
            model.birth_gate_proj,
            model.n_birth_gate_logits,
            last_dl,
            last_mh,
            h_ln,
            valid_tok,
            reset_mask=reset_eff,
            h_pool_init=h_pool_init,
        )
        v_sum = valid_tok.to(dtype=torch.float32).sum() + 1e-6
        mdl_loss = float(lambda_mdl) * g_birth.sum() / v_sum
        orth_loss = (
            torch.stack(orth_losses).mean()
            if orth_losses
            else h_ln.new_zeros(())
        )

        logits = model.compute_logits(h_ln) if return_logits else None

        ce_loss: torch.Tensor | None = None
        if targets is not None:
            mask_eff = (targets != PAD_ID) if ce_mask is None else ce_mask
            if logits is not None:
                flat_logits = logits.reshape(-1, logits.shape[-1])
                flat_tgts = targets.reshape(-1)
                flat_mask = mask_eff.reshape(-1)
                if bool(flat_mask.any()):
                    ce_loss = F.cross_entropy(flat_logits[flat_mask], flat_tgts[flat_mask])
                else:
                    ce_loss = h_ln.new_zeros(())
            else:
                ce_loss = fused_linear_marginal_ce(
                    h_ln,
                    model.emb.weight,
                    targets,
                    mask_eff,
                    lm_scale=model.lm_scale,
                    debug_fp32=debug_fp32,
                )

    agg_tel: dict[str, float] = {}
    if tel_list:
        for k in ("mean_d_m2", "mean_alpha_t", "mean_tr_sigma", "mean_logdet_sigma", "offdiag_router_cos"):
            agg_tel[k] = sum(t[k] for t in tel_list) / float(len(tel_list))

    return logits, {
        "h_ln": h_ln,
        "h_pool_final": h_pool[:, -1, :],
        "conv_ring": conv_ring,
        "layer_states": tuple(next_states),
        "g_bind": g_bind,
        "g_birth": g_birth,
        "mdl_loss": mdl_loss,
        "orth_loss": orth_loss,
        "ce_loss": ce_loss,
        "c1_telemetry": agg_tel,
    }


def _collect_single_token_vocab(codec: StageEPlainChatCodec) -> dict[str, Any]:
    """Select deterministic single-token entity, value, operator, and distractor IDs."""
    entities = [w for w in CANDIDATE_ENTITY_WORDS if len(codec.encode(" " + w)) == 1][:16]
    values = [w for w in CANDIDATE_VALUE_WORDS if len(codec.encode(" " + w)) == 1][:48]
    if len(entities) < 16 or len(values) < 48:
        raise RuntimeError(f"Insufficient single-token vocab: entities={len(entities)}, values={len(values)}")
    eq_ids = codec.encode(" =")
    if len(eq_ids) != 1:
        eq_ids = codec.encode(" is")
    eq_id = int(eq_ids[0])
    filler_ids = codec.encode(CHITCHAT_FILLER_TEXT)
    return {
        "entity_words": entities,
        "entity_ids": [int(codec.encode(" " + w)[0]) for w in entities],
        "value_words": values,
        "value_ids": [int(codec.encode(" " + w)[0]) for w in values],
        "eq_id": eq_id,
        "filler_ids": filler_ids,
    }


def _build_overwrite_episode(
    vocab_info: dict[str, Any],
    horizon_tokens: int,
    n_entities: int = 16,
    seed: int = 0,
) -> dict[str, Any]:
    """Build a horizon-H multi-needle 3-hop overwrite episode (v1 -> v2 -> v3) + queries."""
    rng = random.Random(seed)
    ent_ids = vocab_info["entity_ids"][:n_entities]
    val_pool = list(vocab_info["value_ids"])
    rng.shuffle(val_pool)
    eq_id = int(vocab_info["eq_id"])
    filler = vocab_info["filler_ids"]

    # Assign 3 distinct values (v1 -> v2 -> v3) to each entity
    triples: list[tuple[int, int, int, int]] = []
    for i, eid in enumerate(ent_ids):
        v1 = val_pool[(3 * i) % len(val_pool)]
        v2 = val_pool[(3 * i + 1) % len(val_pool)]
        v3 = val_pool[(3 * i + 2) % len(val_pool)]
        triples.append((eid, v1, v2, v3))

    # Reserve tail for final distractor gap and 16 queries
    query_tok_budget = n_entities * 4
    stream_budget = max(horizon_tokens - query_tok_budget, n_entities * 18)

    # 3 hops: place hop 1 early, hop 2 mid, hop 3 around 70% of stream_budget
    events: list[tuple[int, list[int]]] = []
    hop_anchors = [0.02, 0.35, 0.68]
    for hop_idx, anchor in enumerate(hop_anchors):
        order = list(range(n_entities))
        rng.shuffle(order)
        base_pos = int(anchor * stream_budget)
        span = max(int(0.24 * stream_budget), n_entities * 6)
        step = max(6, span // n_entities)
        for rank, ei in enumerate(order):
            eid, v1, v2, v3 = triples[ei]
            v_cur = (v1, v2, v3)[hop_idx]
            pos = min(base_pos + rank * step, stream_budget - 6)
            events.append((pos, [BOS_ID, eid, eq_id, v_cur, SEP_ID]))

    events.sort(key=lambda x: x[0])

    # Assemble token sequence with predictable chitchat filler
    seq: list[int] = []
    fill_cursor = 0
    for pos, fact_toks in events:
        while len(seq) < pos:
            seq.append(filler[fill_cursor % len(filler)])
            fill_cursor += 1
        seq.extend(fact_toks)
    while len(seq) < stream_budget:
        seq.append(filler[fill_cursor % len(filler)])
        fill_cursor += 1

    # Query block at end of horizon
    query_positions: list[dict[str, int]] = []
    for eid, v1, v2, v3 in triples:
        seq.extend([BOS_ID, eid, eq_id])
        q_pos = len(seq) - 1
        seq.append(v3)
        seq.append(SEP_ID)
        query_positions.append({"q_pos": q_pos, "eid": eid, "v1": v1, "v2": v2, "v3": v3})

    return {
        "tokens": torch.tensor(seq, dtype=torch.long),
        "queries": query_positions,
        "candidate_values": torch.tensor(vocab_info["value_ids"], dtype=torch.long),
        "triples": triples,
    }


def _build_training_chunk_batch(
    vocab_info: dict[str, Any],
    batch_size: int,
    seq_len: int,
    rng: random.Random,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate a training chunk with 3-hop overwrites, chitchat distractors, and query CE targets."""
    inp_rows: list[list[int]] = []
    tgt_rows: list[list[int]] = []
    mask_rows: list[list[bool]] = []
    eq_id = int(vocab_info["eq_id"])
    filler = vocab_info["filler_ids"]
    ent_ids = vocab_info["entity_ids"]
    val_ids = vocab_info["value_ids"]

    for _ in range(batch_size):
        # 4 active entities * 3 overwrite hops + predictable filler + 4 cold-L0 queries fits in 128 tokens
        n_act = min(4, len(ent_ids))
        chosen_ents = rng.sample(ent_ids, n_act)
        latest: dict[int, int] = {}
        toks: list[int] = []
        q_mask: list[bool] = []
        for hop in range(3):
            order = list(chosen_ents)
            rng.shuffle(order)
            for eid in order:
                if len(toks) + n_act * 5 + 10 >= seq_len:
                    break
                vid = rng.choice(val_ids)
                latest[eid] = vid
                toks.extend([BOS_ID, eid, eq_id, vid, SEP_ID])
                q_mask.extend([False, False, False, False, False])
                # Insert predictable chitchat filler gap so L1 learns alpha_t -> 0 on filler
                gap = rng.randint(1, 3)
                for g in range(gap):
                    if len(toks) + n_act * 5 + 8 >= seq_len:
                        break
                    toks.append(filler[(len(toks) + g) % len(filler)])
                    q_mask.append(False)

        # Pad chitchat distractor bridge before queries
        bridge = max(0, (seq_len - n_act * 5) - len(toks))
        for g in range(bridge):
            toks.append(filler[g % len(filler)])
            q_mask.append(False)

        # Queries at tail (predict value token after `=`)
        q_ents = list(latest.keys())
        rng.shuffle(q_ents)
        for eid in q_ents:
            if len(toks) + 4 > seq_len + 1:
                break
            toks.extend([BOS_ID, eid, eq_id, latest[eid], SEP_ID])
            # Predict latest[eid] at position of eq_id
            q_mask.extend([False, False, True, False, False])

        while len(toks) < seq_len + 1:
            toks.append(filler[len(toks) % len(filler)])
            q_mask.append(False)
        toks = toks[: seq_len + 1]
        q_mask = q_mask[: seq_len]

        inp_rows.append(toks[:-1])
        tgt_rows.append(toks[1:])
        mask_rows.append(q_mask)

    inp_t = torch.tensor(inp_rows, dtype=torch.long)
    tgt_t = torch.tensor(tgt_rows, dtype=torch.long)
    q_mask_t = torch.tensor(mask_rows, dtype=torch.bool)
    return inp_t, tgt_t, q_mask_t


def train_c1_tbptt(
    model: IMMPureLM_v1_40,
    vocab_info: dict[str, Any],
    steps: int,
    device: torch.device,
    tbptt_horizon: int = 8192,
    chunk_len: int = 128,
    batch_size: int = 12,
    lr: float = 0.015,
    lambda_orth: float = 0.05,
    seed: int = 101,
    fresh_init_lm: bool = True,
) -> dict[str, Any]:
    """Train under state-carry TBPTT with p_l0_reset=0.25 and L_orth active."""
    enforce_strict_fp32_v141()
    model.train()

    if fresh_init_lm:
        slow_ids: set[int] = {id(p) for p in model.stem.parameters()}
        for mod in model.layers:
            if isinstance(mod, HybridL0BlockV140):
                for p in mod.parameters():
                    slow_ids.add(id(p))
        fast_params = [p for p in model.parameters() if id(p) not in slow_ids]
        slow_params = [p for p in model.parameters() if id(p) in slow_ids]
        opt = torch.optim.AdamW(
            [
                {"params": fast_params, "lr": lr, "weight_decay": 0.01},
                {"params": slow_params, "lr": lr * 0.01, "weight_decay": 0.01},
            ]
        )
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    rng = random.Random(seed)
    chunks_per_episode = max(2, tbptt_horizon // chunk_len)

    layer_states: tuple[tuple[torch.Tensor, ...], ...] | None = None
    conv_ring: torch.Tensor | None = None
    h_pool: torch.Tensor | None = None

    last_loss = 0.0
    last_q_ce = 0.0
    last_q_acc = 0.0
    last_tel: dict[str, float] = {}
    t_start = time.perf_counter()

    for step in range(steps):
        if (step % chunks_per_episode) == 0:
            layer_states = None
            conv_ring = None
            h_pool = None

        inp_t, tgt_t, q_mask_t = _build_training_chunk_batch(
            vocab_info, batch_size=batch_size, seq_len=chunk_len, rng=rng
        )
        inp_t = inp_t.to(device)
        tgt_t = tgt_t.to(device)
        q_mask_t = q_mask_t.to(device)

        # Match cold-L0 evaluation at query BOS tokens + stochastic p_l0_reset on boundaries
        boundary = (inp_t == BOS_ID) | (inp_t == SEP_ID)
        rand_reset = torch.rand(inp_t.shape, device=device) < float(model.p_l0_reset)
        reset_mask = boundary & rand_reset
        if chunk_len > 2:
            reset_mask[:, :-2] = reset_mask[:, :-2] | q_mask_t[:, 2:]

        opt.zero_grad(set_to_none=True)
        _, out = forward_lm_stateful(
            model,
            inp_t,
            layer_states=layer_states,
            conv_ring_init=conv_ring,
            h_pool_init=h_pool,
            l0_reset_mask=reset_mask,
            targets=None,
            lambda_mdl=0.001,
            lambda_orth=lambda_orth,
            return_logits=False,
        )
        h_ln = out["h_ln"]
        if bool(q_mask_t.any()):
            q_logits = model.compute_logits(h_ln[q_mask_t])
            q_tgts = tgt_t[q_mask_t]
            ce_query = F.cross_entropy(q_logits, q_tgts)
            with torch.no_grad():
                last_q_acc = float((q_logits.argmax(dim=-1) == q_tgts).float().mean().item())
        else:
            ce_query = h_ln.new_zeros(())

        non_q_mask = ~q_mask_t
        if bool(non_q_mask.any()):
            nq_h = h_ln[non_q_mask]
            nq_t = tgt_t[non_q_mask]
            stride = max(1, int(nq_h.shape[0]) // 16)
            f_logits = model.compute_logits(nq_h[::stride][:16])
            ce_filler = F.cross_entropy(f_logits, nq_t[::stride][:16])
        else:
            ce_filler = h_ln.new_zeros(())

        alpha_terms = [
            mod._last_alpha_t.mean()
            for mod in model.layers
            if isinstance(mod, MahalanobisDeltaSPD8Cabinet) and mod._last_alpha_t is not None
        ]
        alpha_reg = torch.stack(alpha_terms).mean() if alpha_terms else h_ln.new_zeros(())

        loss = ce_query + 0.05 * ce_filler + out["mdl_loss"] + out["orth_loss"] + 0.02 * alpha_reg
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        # Carry detached state across TBPTT segments without calling .detach() in model math
        with torch.no_grad():
            layer_states = tuple(tuple(t.clone() for t in ls) for ls in out["layer_states"])
            conv_ring = out["conv_ring"].clone()
            h_pool = out["h_pool_final"].clone()
            if rng.random() < model.p_l0_reset:
                reset_layers = []
                for li, ls in enumerate(layer_states):
                    if li in model.l1_indices:
                        reset_layers.append(ls)
                    else:
                        reset_layers.append(tuple(torch.zeros_like(t) for t in ls))
                layer_states = tuple(reset_layers)
                conv_ring = torch.zeros_like(conv_ring)

        last_loss = float(loss.item())
        last_q_ce = float(ce_query.item())
        last_tel = dict(out["c1_telemetry"])

    return {
        "steps": int(steps),
        "final_loss": last_loss,
        "final_query_ce": last_q_ce,
        "final_query_acc": last_q_acc,
        "elapsed_sec": float(time.perf_counter() - t_start),
        "telemetry": last_tel,
    }


@torch.no_grad()
def evaluate_overwrite_horizon(
    model: IMMPureLM_v1_40,
    vocab_info: dict[str, Any],
    horizon_tokens: int,
    device: torch.device,
    seed: int = 42,
    chunk_eval: int = 1024,
) -> dict[str, Any]:
    """Evaluate 16-entity 3-hop overwrite recall and stale intrusion at horizon H."""
    enforce_strict_fp32_v141()
    model.eval()
    ep = _build_overwrite_episode(vocab_info, horizon_tokens=horizon_tokens, n_entities=16, seed=seed)
    toks = ep["tokens"].unsqueeze(0).to(device)
    cand_ids = ep["candidate_values"].to(device)
    queries = ep["queries"]
    total_len = int(toks.shape[1])

    # Stream prefix up to query region through stateful O(1) carry
    first_q = min(q["q_pos"] for q in queries) - 2
    layer_states: tuple[tuple[torch.Tensor, ...], ...] | None = None
    conv_ring: torch.Tensor | None = None
    h_pool: torch.Tensor | None = None

    faults = 0
    nan_count = 0
    t_ptr = 0
    while t_ptr < first_q:
        t_end = min(t_ptr + chunk_eval, first_q)
        _, out = forward_lm_stateful(
            model,
            toks[:, t_ptr:t_end],
            layer_states=layer_states,
            conv_ring_init=conv_ring,
            h_pool_init=h_pool,
            return_logits=False,
        )
        layer_states = out["layer_states"]
        conv_ring = out["conv_ring"]
        h_pool = out["h_pool_final"]
        for ls in layer_states:
            for t in ls:
                if not bool(torch.isfinite(t).all()):
                    nan_count += 1
        t_ptr = t_end

    # Wipe L0 cold before querying so L1 SPD8 state is solely tested across horizon H
    if layer_states is not None:
        wiped_layers = []
        for li, ls in enumerate(layer_states):
            if li in model.l1_indices:
                wiped_layers.append(ls)
            else:
                wiped_layers.append(tuple(torch.zeros_like(t) for t in ls))
        layer_states = tuple(wiped_layers)
        if conv_ring is not None:
            conv_ring = torch.zeros_like(conv_ring)

    # Evaluate all 16 queries in a single batched pass from the post-horizon L1 state
    n_q = len(queries)
    q_batch_toks = torch.stack([toks[0, q["q_pos"] - 2 : q["q_pos"] + 1] for q in queries], dim=0)
    assert layer_states is not None and conv_ring is not None and h_pool is not None
    b_states = tuple(
        tuple(t.expand(n_q, *([-1] * (t.ndim - 1))).contiguous() for t in ls)
        for ls in layer_states
    )
    b_conv = conv_ring.expand(n_q, -1, -1).contiguous()
    b_pool = h_pool.expand(n_q, -1).contiguous()

    q_logits, _ = forward_lm_stateful(
        model,
        q_batch_toks,
        layer_states=b_states,
        conv_ring_init=b_conv,
        h_pool_init=b_pool,
        return_logits=True,
    )
    assert q_logits is not None
    step_logits_all = q_logits[:, -1, :]
    if not bool(torch.isfinite(step_logits_all).all()):
        nan_count += 1
    cand_logits_all = step_logits_all[:, cand_ids]
    pred_indices = torch.argmax(cand_logits_all, dim=-1)

    v3_correct = 0
    stale_intrusion = 0
    for qi, q in enumerate(queries):
        pred_tok = int(cand_ids[int(pred_indices[qi].item())].item())
        if pred_tok == q["v3"]:
            v3_correct += 1
        elif pred_tok in (q["v1"], q["v2"]):
            stale_intrusion += 1

    # Check PD Cholesky validity on all L1 states
    if layer_states is not None:
        for li in model.l1_indices:
            L_packed = layer_states[li][1]
            L_mat = unpack_tril_d(L_packed, model.spd_dim, apply_softplus_diag=False)
            lam = torch.matmul(L_mat, L_mat.transpose(-1, -2))
            _, info = torch.linalg.cholesky_ex(lam)
            faults += int((info != 0).sum().item())

    n_q = float(len(queries))
    return {
        "horizon_tokens": int(horizon_tokens),
        "actual_tokens": int(total_len),
        "n_entities": len(queries),
        "v3_recall_pct": round(100.0 * float(v3_correct) / n_q, 2),
        "stale_intrusion_pct": round(100.0 * float(stale_intrusion) / n_q, 2),
        "cholesky_faults": int(faults),
        "nan_faults": int(nan_count),
    }


def _jsd_nats(p: torch.Tensor, q: torch.Tensor, eps: float = 1e-12) -> float:
    """Compute Jensen-Shannon divergence in nats between two probability vectors."""
    p_s = p / (p.sum() + eps)
    q_s = q / (q.sum() + eps)
    m = 0.5 * (p_s + q_s)
    kl_pm = (p_s * torch.log((p_s + eps) / (m + eps))).sum()
    kl_qm = (q_s * torch.log((q_s + eps) / (m + eps))).sum()
    return float(F.relu(0.5 * (kl_pm + kl_qm)).item())


@torch.no_grad()
def evaluate_order_invariance(
    model: IMMPureLM_v1_40,
    vocab_info: dict[str, Any],
    device: torch.device,
    n_facts: int = 20,
    n_perms: int = 10,
    seed: int = 77,
) -> dict[str, Any]:
    """Audit order invariance across 20 facts x 10 random permutations (JSD <= 0.05 nats)."""
    enforce_strict_fp32_v141()
    model.eval()
    rng = random.Random(seed)
    eq_id = int(vocab_info["eq_id"])
    ent_pool = vocab_info["entity_ids"]
    val_pool = vocab_info["value_ids"]

    facts: list[tuple[int, int]] = [
        (ent_pool[i % len(ent_pool)], val_pool[(i * 2) % len(val_pool)])
        for i in range(n_facts)
    ]
    probe_facts = facts[:min(8, n_facts)]
    cand_ids = torch.tensor(val_pool, dtype=torch.long, device=device)

    perm_probs: list[list[torch.Tensor]] = []
    for p_idx in range(n_perms):
        perm = list(facts)
        rng.shuffle(perm)
        seq: list[int] = []
        for eid, vid in perm:
            seq.extend([BOS_ID, eid, eq_id, vid, SEP_ID])
        toks = torch.tensor(seq, dtype=torch.long, device=device).unsqueeze(0)
        _, out = forward_lm_stateful(model, toks, return_logits=False)
        # Wipe L0 cold so L1 state carries facts without recency bias
        wiped_layers = []
        for li, ls in enumerate(out["layer_states"]):
            if li in model.l1_indices:
                wiped_layers.append(ls)
            else:
                wiped_layers.append(tuple(torch.zeros_like(t) for t in ls))
        l_states = tuple(wiped_layers)
        c_ring = torch.zeros_like(out["conv_ring"])
        h_p = out["h_pool_final"]

        probs_for_perm: list[torch.Tensor] = []
        for eid, _ in probe_facts:
            q_toks = torch.tensor([[BOS_ID, eid, eq_id]], dtype=torch.long, device=device)
            q_logits, _ = forward_lm_stateful(
                model,
                q_toks,
                layer_states=l_states,
                conv_ring_init=c_ring,
                h_pool_init=h_p,
                return_logits=True,
            )
            assert q_logits is not None
            probs_for_perm.append(torch.softmax(q_logits[0, -1, cand_ids], dim=-1).cpu())
        perm_probs.append(probs_for_perm)

    pairwise_jsds: list[float] = []
    for i in range(n_perms):
        for j in range(i + 1, n_perms):
            for f_idx in range(len(probe_facts)):
                pairwise_jsds.append(_jsd_nats(perm_probs[i][f_idx], perm_probs[j][f_idx]))

    offdiag_cos_vals: list[float] = []
    for mod in model.layers:
        if isinstance(mod, MahalanobisDeltaSPD8Cabinet):
            _, cos_val = mod.compute_router_orth_loss()
            offdiag_cos_vals.append(float(cos_val.item()))

    mean_jsd = sum(pairwise_jsds) / float(len(pairwise_jsds)) if pairwise_jsds else 0.0
    mean_offdiag_cos = (
        sum(offdiag_cos_vals) / float(len(offdiag_cos_vals)) if offdiag_cos_vals else 0.0
    )
    return {
        "n_facts": int(n_facts),
        "n_permutations": int(n_perms),
        "n_pairs": int(n_perms * (n_perms - 1) // 2),
        "mean_pairwise_jsd_nats": round(mean_jsd, 6),
        "offdiag_router_cos": round(mean_offdiag_cos, 6),
        "jsd_pass": mean_jsd <= 0.05,
        "router_cos_pass": mean_offdiag_cos <= 0.15,
    }


def run_gate_g_c1(args: argparse.Namespace) -> dict[str, Any]:
    """Run training, 1k..64k overwrite sweep, ablation control, order-invariance audit, and emit receipt."""
    enforce_strict_fp32_v141()
    torch.manual_seed(args.seed)
    dev = torch.device(args.device)

    tok_path = resolve_tok_path(args.tok_path)
    codec = StageEPlainChatCodec(tok_path)
    vocab_info = _collect_single_token_vocab(codec)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    fresh_init_lm = not bool(args.init_ckpt)
    if args.init_ckpt:
        ckpt_path = Path(args.init_ckpt)
        loaded_base, _, raw_v139_sd = build_and_load_init_ckpt_v140(
            tier=args.tier,
            device=dev,
            vocab_size=codec.vocab_size,
            p_l0_reset=0.25,
            init_ckpt=ckpt_path,
        )
        if isinstance(loaded_base, IMMPureLM_v1_40):
            model = upgrade_v140_to_c1(
                loaded_base,
                lambda_min=1e-3,
                lambda_orth=0.05,
                ckpt_stride=256,
                ablation_uniform_decay=False,
                fresh_init_lm=False,
            )
        else:
            fresh_init_lm = True
            model = build_v141_c1_model(
                tier_name=args.tier,
                device=str(dev),
                vocab_size=codec.vocab_size,
                p_l0_reset=0.25,
                lambda_min=1e-3,
                lambda_orth=0.05,
                ckpt_stride=256,
                ablation_uniform_decay=False,
                fresh_init_lm=True,
            )
            # Transfer shape-matching embeddings/birth weights from V140ZeroCrutchWarmV139
            src_sd = loaded_base.state_dict()
            cur_sd = model.state_dict()
            matched_sd = {
                k: v
                for k, v in src_sd.items()
                if k.startswith(("emb.", "birth_", "ln_f."))
                and k in cur_sd
                and cur_sd[k].shape == v.shape
            }
            model.load_state_dict(matched_sd, strict=False)
            del raw_v139_sd
    else:
        model = build_v141_c1_model(
            tier_name=args.tier,
            device=str(dev),
            vocab_size=codec.vocab_size,
            p_l0_reset=0.25,
            lambda_min=1e-3,
            lambda_orth=0.05,
            ckpt_stride=256,
            ablation_uniform_decay=False,
            fresh_init_lm=True,
        )

    steps_eff = int(args.steps)
    chunk_len = 128
    tbptt_horizon = 8192 if args.smoke else 16384
    train_stats = train_c1_tbptt(
        model,
        vocab_info,
        steps=steps_eff,
        device=dev,
        tbptt_horizon=tbptt_horizon,
        chunk_len=chunk_len,
        batch_size=8 if args.tier == "XS_250k" else 2,
        lr=0.015 if args.tier == "XS_250k" else 0.0028,
        lambda_orth=0.05,
        seed=args.seed,
        fresh_init_lm=fresh_init_lm,
    )

    horizons = [1000, 4000, 16000, 32000, 64000]
    sweep_c1: dict[str, Any] = {}
    for h_tok in horizons:
        sweep_c1[str(h_tok)] = evaluate_overwrite_horizon(
            model, vocab_info, horizon_tokens=h_tok, device=dev, seed=args.seed + h_tok
        )

    # Ablation falsification control: uniform scalar decay + dense softmax without Mahalanobis filter
    ablation_model = build_v141_c1_model(
        tier_name=args.tier,
        device=str(dev),
        vocab_size=codec.vocab_size,
        p_l0_reset=0.25,
        lambda_min=1e-3,
        lambda_orth=0.05,
        ckpt_stride=256,
        ablation_uniform_decay=True,
        fresh_init_lm=fresh_init_lm,
    )
    model_sd = model.state_dict()
    abl_sd = ablation_model.state_dict()
    ablation_model.load_state_dict(
        {k: v for k, v in model_sd.items() if k in abl_sd and abl_sd[k].shape == v.shape},
        strict=False,
    )
    for mod in ablation_model.layers:
        if isinstance(mod, MahalanobisDeltaSPD8Cabinet):
            mod.ablation_uniform_decay = True

    sweep_ablation: dict[str, Any] = {}
    for h_tok in [1000, 32000, 64000]:
        sweep_ablation[str(h_tok)] = evaluate_overwrite_horizon(
            ablation_model, vocab_info, horizon_tokens=h_tok, device=dev, seed=args.seed + h_tok
        )

    order_audit = evaluate_order_invariance(
        model, vocab_info, device=dev, n_facts=20, n_perms=10, seed=args.seed + 99
    )

    total_cholesky_faults = sum(int(v["cholesky_faults"]) for v in sweep_c1.values())
    total_nan_faults = sum(int(v["nan_faults"]) for v in sweep_c1.values())
    max_stale_intrusion = max(float(v["stale_intrusion_pct"]) for v in sweep_c1.values())
    recall_32k = float(sweep_c1["32000"]["v3_recall_pct"])
    recall_64k = float(sweep_c1["64000"]["v3_recall_pct"])
    ablation_64k = float(sweep_ablation["64000"]["v3_recall_pct"])

    gate_checks = {
        "recall_32k_ge_85": recall_32k >= 85.0,
        "recall_64k_ge_75": recall_64k >= 75.0,
        "stale_intrusion_le_5": max_stale_intrusion <= 5.0,
        "zero_cholesky_nan_faults": (total_cholesky_faults == 0) and (total_nan_faults == 0),
        "ablation_outperformed": recall_64k > ablation_64k,
        "order_jsd_le_0_05": bool(order_audit["jsd_pass"]),
        "router_cos_le_0_15": bool(order_audit["router_cos_pass"]),
    }

    receipt = {
        "gate": "G-C1",
        "track": "Track C1 (Mahalanobis Surprise Filtering, Directional SPD8 Downdates & Top-2 Routing)",
        "tier": args.tier,
        "smoke": bool(args.smoke),
        "param_counts": active_non_emb_params_v140(model),
        "o1_state_bytes": int(model.o1_state_bytes(batch_size=1)),
        "train_stats": train_stats,
        "multi_needle_overwrite_sweep": sweep_c1,
        "ablation_uniform_decay_control": sweep_ablation,
        "order_invariance_audit": order_audit,
        "gate_checks": gate_checks,
        "gate_passed": all(gate_checks.values()),
        "signed_by_model": SIGNED_BY_MODEL,
    }

    receipt_path = out_dir / "gate_g_c1_receipt.json"
    receipt_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    return receipt


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for Track C1."""
    parser = argparse.ArgumentParser(description="IMM v1.41 Track C1 Long-Context SPD8 Gate G-C1 Runner")
    parser.add_argument("--tier", type=str, default="XS_250k", choices=sorted(V140_TIERS.keys()))
    parser.add_argument("--init-ckpt", type=str, default="")
    parser.add_argument("--tok-path", type=str, default=str(DEFAULT_TOK_PATH))
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--smoke", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    receipt = run_gate_g_c1(args)
    print(json.dumps({"gate": receipt["gate"], "gate_passed": receipt["gate_passed"], "checks": receipt["gate_checks"]}, indent=2))
    return 0


__all__ = [
    "MahalanobisDeltaSPD8Cabinet",
    "SIGNED_BY_MODEL",
    "build_v141_c1_model",
    "enforce_strict_fp32_v141",
    "evaluate_order_invariance",
    "evaluate_overwrite_horizon",
    "forward_lm_stateful",
    "pd_cholesky_floor_downdate",
    "run_gate_g_c1",
    "train_c1_tbptt",
    "upgrade_v140_to_c1",
]


if __name__ == "__main__":
    raise SystemExit(main())
