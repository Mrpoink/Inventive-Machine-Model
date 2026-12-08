"""Stage 1.26 Unified J2-Lie + KV-Drawer + Micro-Ring Persistent Cabinet Models (Zero-Scaffold, muP, IEEE FP32)."""

from __future__ import annotations

import os

for _env_k in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_env_k] = "1"
os.environ["PYTHONHASHSEED"] = "0"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["TRITON_DEFAULT_FP_FUSION"] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import math
from typing import Any

import torch
from torch import nn
import torch.nn.functional as F

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

from imm_kernels.persistent_cabinet_snap_cuda import _ref_monoid_step, _ref_torus_generators  # noqa: E402

try:
    from imm_kernels.persistent_cabinet_v126_cuda import (
        D_KV,
        D_STATE,
        K_CAB,
        K_STAGES,
        R_LOCAL,
        compute_o1_state_bytes_v126,
        enforce_strict_fp32,
        micro_ring_v126_autograd,
        persistent_cabinet_v126_autograd,
        reference_cabinet_v126_rollout,
        reference_micro_ring_v126,
    )

    HAS_V126_KERNEL = True
except ImportError:
    D_STATE = 32
    K_STAGES = 8
    K_CAB = 8
    R_LOCAL = 4
    D_KV = 32
    HAS_V126_KERNEL = False

    def enforce_strict_fp32() -> None:
        """Enforce strict IEEE FP32 across CUDA matmul and cuDNN convolutions."""
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    def compute_o1_state_bytes_v126(h_cab: int, l_cab: int = 2) -> int:
        """Exact per-stream O(1) recurrent state bytes for L_cab x H_cab v1.26 unified cabinets."""
        return int(5953 * int(h_cab) * int(l_cab))

    persistent_cabinet_v126_autograd = None  # type: ignore[assignment]
    micro_ring_v126_autograd = None  # type: ignore[assignment]

    def reference_cabinet_v126_rollout(
        v_seq: torch.Tensor,
        v0_seq: torch.Tensor,
        v_cand: torch.Tensor,
        alpha: torch.Tensor,
        erase_logit: torch.Tensor,
        p_anc: torch.Tensor,
        route_lie: torch.Tensor,
        r_kv: torch.Tensor,
        q_read: torch.Tensor,
        valid_blk: torch.Tensor,
        torus_theta: torch.Tensor,
        g_roots: torch.Tensor,
        w_xattn_q: torch.Tensor,
        w_xattn_k: torch.Tensor,
        w_xattn_v: torch.Tensor,
        gamma_attn: torch.Tensor,
        theta_q: torch.Tensor,
        c_cb: torch.Tensor,
        p_cb: torch.Tensor,
        phi: torch.Tensor,
        psi: torch.Tensor,
        beta: torch.Tensor,
        init_state: tuple[torch.Tensor, ...] | None = None,
        gamma_prior: float = 0.3,
        lambda_eq: float = 0.30,
        damping: float = 0.02,
        ckpt_stride: int = 16,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """CPU reference matching v1.26 Op 1 (beta-gated J2-Ref Substate A + convex drawer Substate B)."""
        del ckpt_stride
        b, h_cab, t_len, d = v_seq.shape
        k_cab = r_kv.shape[-1]
        k_st = alpha.shape[-1]
        dev, dt = v_seq.device, v_seq.dtype
        eye_k = torch.eye(k_st, device=dev, dtype=dt)
        g_eye = float(gamma_prior) * eye_k.view(1, k_st, k_st)

        if init_state is None:
            v_prev_h = [torch.zeros(b, d, device=dev, dtype=dt) for _ in range(h_cab)]
            jac_prev_h = [torch.zeros(b, d, k_st, device=dev, dtype=dt) for _ in range(h_cab)]
            mu_slots_h = [torch.zeros(b, k_cab, k_st, device=dev, dtype=dt) for _ in range(h_cab)]
            lam_slots_h = [
                g_eye.unsqueeze(1).expand(b, k_cab, k_st, k_st).clone() for _ in range(h_cab)
            ]
            v_slots_h = [torch.zeros(b, k_cab, d, device=dev, dtype=dt) for _ in range(h_cab)]
            lam_last_h = [lam_slots_h[h][:, 0].clone() for h in range(h_cab)]
            d_prev_h = [torch.zeros(b, k_cab, device=dev, dtype=dt) for _ in range(h_cab)]
            started_h = [torch.zeros(b, dtype=torch.bool, device=dev) for _ in range(h_cab)]
        else:
            vp0, jp0, ll0, ms0, ls0, vs0, dp0, st0 = init_state
            v_prev_h = [vp0[:, h].clone() for h in range(h_cab)]
            jac_prev_h = [jp0[:, h].clone() for h in range(h_cab)]
            lam_last_h = [0.5 * (ll0[:, h] + ll0[:, h].transpose(-1, -2)) for h in range(h_cab)]
            mu_slots_h = [ms0[:, h].clone() for h in range(h_cab)]
            lam_slots_h = [0.5 * (ls0[:, h] + ls0[:, h].transpose(-1, -2)) for h in range(h_cab)]
            v_slots_h = [vs0[:, h].clone() for h in range(h_cab)]
            d_prev_h = [dp0[:, h].clone() for h in range(h_cab)]
            started_h = [st0[:, h].clone() for h in range(h_cab)]

        v_hat_all, v_read_all, mu_read_all, lam_diag_all = [], [], [], []
        for h in range(h_cab):
            vp = v_prev_h[h]
            jp = jac_prev_h[h]
            ll = lam_last_h[h]
            ms = mu_slots_h[h]
            ls = lam_slots_h[h]
            vs = v_slots_h[h]
            dp = d_prev_h[h]
            st = started_h[h]

            tq_h = theta_q[h]
            d_q = 0.5 * (1.0 + tq_h * torch.rsqrt(1.0 + tq_h * tq_h))

            v_hats_t, v_reads_t, mu_reads_t, lam_diags_t = [], [], [], []
            for t in range(t_len):
                val_t = valid_blk[:, t].to(dtype=torch.bool)
                vt = val_t.to(dtype=dt)
                beta_t = beta[:, h, t].reshape(b)
                beta_eff = beta_t * vt
                cont = st & val_t

                if bool(cont.any()):
                    lam_p_raw = torch.einsum("bd,bdkl->bkl", dp, ls)
                    lam_p_safe = torch.where(cont.view(b, 1, 1), lam_p_raw, g_eye)
                    d_eff = 1.0 - beta_eff.unsqueeze(-1) * (1.0 - d_q.unsqueeze(0))
                    lam_p = d_eff.unsqueeze(1) * lam_p_safe * d_eff.unsqueeze(2) + torch.diag_embed(
                        (1.0 - d_eff * d_eff) * float(lambda_eq)
                    )
                    lam_p = 0.5 * (lam_p + lam_p.transpose(-1, -2))

                    err = v_seq[:, h, t] - vp
                    jtr = beta_eff.unsqueeze(-1) * torch.einsum("bdk,bd->bk", jp, err)
                    jtj = beta_eff.view(b, 1, 1) * torch.einsum("bdk,bdl->bkl", jp, jp)
                    lam_upd = 0.5 * ((lam_p + jtj) + (lam_p + jtj).transpose(-1, -2))
                    delta = torch.linalg.solve(
                        lam_upd + float(damping) * eye_k.unsqueeze(0), jtr.unsqueeze(-1)
                    ).squeeze(-1)
                    ms_upd = ms + dp.unsqueeze(-1) * delta.unsqueeze(1)
                    ls_upd = ls + dp.view(b, k_cab, 1, 1) * (lam_upd - lam_p_raw).unsqueeze(1)
                    ms = torch.where(cont.view(b, 1, 1), ms_upd, ms)
                    ls = torch.where(cont.view(b, 1, 1, 1), ls_upd, ls)

                r_t = route_lie[:, h, t]
                mu_cur = torch.einsum("bd,bdk->bk", r_t, ms)
                lam_cur = torch.einsum("bd,bdkl->bkl", r_t, ls)

                v_hat, jac = _ref_monoid_step(
                    v0_seq[:, h, t],
                    alpha[:, h, t],
                    erase_logit[:, h, t],
                    p_anc[:, h, t],
                    mu_cur,
                    torus_theta[h],
                    g_roots[h],
                    w_xattn_q[h],
                    w_xattn_k[h],
                    w_xattn_v[h],
                    gamma_attn[h],
                    eta_crys=None,
                    lam_cur=lam_cur,
                    c_cb=c_cb[:, h, t],
                    p_cb=p_cb[:, h, t],
                    phi=phi[:, h, t],
                    psi=psi[:, h, t],
                    beta=beta_t,
                    mu_slots=ms,
                    use_u1_sinks=True,
                    use_mid_xattn=True,
                    use_bilinear_coupling=True,
                    use_cayley_schur=True,
                    use_josephson_snap=False,
                )

                g_kv = beta_eff.unsqueeze(-1) * r_kv[:, h, t]
                vs_new = (1.0 - g_kv.unsqueeze(-1)) * vs + g_kv.unsqueeze(-1) * v_cand[:, h, t].unsqueeze(2)
                vs = torch.where(val_t.view(b, 1, 1), vs_new, vs)

                qr = q_read[:, h, t]
                v_read_t = torch.einsum("bkd,bk->bd", vs, qr)
                mu_read_t = torch.einsum("bks,bk->bs", ms, qr)
                lam_diag_t = torch.einsum("bks,bk->bs", torch.diagonal(ls, dim1=-2, dim2=-1), qr)

                be_1 = beta_eff.view(b, 1)
                be_2 = beta_eff.view(b, 1, 1)
                vp = (1.0 - be_1) * vp + be_1 * v_hat
                jp = (1.0 - be_2) * jp + be_2 * jac
                dp = (1.0 - be_1) * dp + be_1 * r_t
                ll = (1.0 - be_2) * ll + be_2 * lam_cur
                st = st | val_t

                v_hats_t.append(torch.where(val_t.view(b, 1), v_hat, v_seq[:, h, t]))
                v_reads_t.append(v_read_t)
                mu_reads_t.append(mu_read_t)
                lam_diags_t.append(lam_diag_t)

            v_prev_h[h] = vp
            jac_prev_h[h] = jp
            lam_last_h[h] = 0.5 * (ll + ll.transpose(-1, -2))
            mu_slots_h[h] = ms
            lam_slots_h[h] = 0.5 * (ls + ls.transpose(-1, -2))
            v_slots_h[h] = vs
            d_prev_h[h] = dp
            started_h[h] = st

            v_hat_all.append(torch.stack(v_hats_t, dim=1))
            v_read_all.append(torch.stack(v_reads_t, dim=1))
            mu_read_all.append(torch.stack(mu_reads_t, dim=1))
            lam_diag_all.append(torch.stack(lam_diags_t, dim=1))

        return (
            torch.stack(v_hat_all, dim=1),
            torch.stack(v_read_all, dim=1),
            torch.stack(mu_read_all, dim=1),
            torch.stack(lam_diag_all, dim=1),
            torch.stack(v_prev_h, dim=1),
            torch.stack(jac_prev_h, dim=1),
            torch.stack(lam_last_h, dim=1),
            torch.stack(mu_slots_h, dim=1),
            torch.stack(lam_slots_h, dim=1),
            torch.stack(v_slots_h, dim=1),
            torch.stack(d_prev_h, dim=1),
            torch.stack(started_h, dim=1),
        )

    def reference_micro_ring_v126(
        q_all: torch.Tensor,
        k_all: torch.Tensor,
        v_all: torch.Tensor,
        g_all: torch.Tensor,
        valid_blk: torch.Tensor,
        k_tape_0: torch.Tensor,
        v_tape_0: torch.Tensor,
        filled_0: torch.Tensor,
        ptr_0: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """CPU reference matching v1.26 Op 2 (R_local=4 micro-ring)."""
        b, h_cab, t_len, d_kv = q_all.shape
        r_loc = k_tape_0.shape[2]
        inv_sqrt = 1.0 / math.sqrt(float(d_kv))
        bh = b * h_cab
        q_h = q_all.reshape(bh, t_len, d_kv)
        k_h = k_all.reshape(bh, t_len, d_kv)
        v_h = v_all.reshape(bh, t_len, d_kv)
        g_h = g_all.reshape(bh, t_len, 1)
        val_h = valid_blk.unsqueeze(1).expand(b, h_cab, t_len).reshape(bh, t_len)

        k_tape = k_tape_0.reshape(bh, r_loc, d_kv).clone()
        v_tape = v_tape_0.reshape(bh, r_loc, d_kv).clone()
        filled = filled_0.reshape(bh, r_loc).clone()
        ptr = ptr_0.reshape(bh, r_loc).clone()

        outs = []
        for t in range(t_len):
            f_safe = torch.where(filled > 1e-8, filled, filled.new_full((), 1e-8))
            scores = torch.bmm(q_h[:, t : t + 1, :], k_tape.transpose(-1, -2)).squeeze(1) * inv_sqrt
            scores = scores + torch.log(f_safe)
            attn = torch.softmax(scores, dim=-1)
            kv_t = torch.bmm(attn.unsqueeze(1), v_tape).squeeze(1)
            outs.append(kv_t)

            gt = g_h[:, t]
            w_t = gt * ptr
            w_exp = w_t.unsqueeze(-1)
            k_new = k_tape * (1.0 - w_exp) + w_exp * k_h[:, t : t + 1, :]
            v_new = v_tape * (1.0 - w_exp) + w_exp * v_h[:, t : t + 1, :]
            f_new = filled * (1.0 - w_t) + w_t
            p_new = (1.0 - gt) * ptr + gt * torch.roll(ptr, shifts=1, dims=-1)

            vt = val_h[:, t].to(dtype=torch.bool)
            k_tape = torch.where(vt.view(bh, 1, 1), k_new, k_tape)
            v_tape = torch.where(vt.view(bh, 1, 1), v_new, v_tape)
            filled = torch.where(vt.view(bh, 1), f_new, filled)
            ptr = torch.where(vt.view(bh, 1), p_new, ptr)

        return (
            torch.stack(outs, dim=1).view(b, h_cab, t_len, d_kv),
            k_tape.view(b, h_cab, r_loc, d_kv),
            v_tape.view(b, h_cab, r_loc, d_kv),
            filled.view(b, h_cab, r_loc),
            ptr.view(b, h_cab, r_loc),
        )


from imm_v1_11_1_stress.models import N_OPS, N_STATES, _init_weights, cayley_so
from imm_v1_11_1_stress.stats_utils import active_non_emb_params
from imm_v1_11_1_stress.worlds_stress import PAD as STRESS_PAD, VOCAB_SIZE as STRESS_VOCAB_SIZE
from imm_v1_19_ext.datasets_1_19 import PAD_ID, ROOMS, VOCAB_SIZE

enforce_strict_fp32()


def _alg_gate(u: torch.Tensor) -> torch.Tensor:
    """Smooth algebraic sigmoid s(u) = 0.5 * (1 + u * rsqrt(1 + u^2)) in (0, 1)."""
    return 0.5 * (1.0 + u * torch.rsqrt(1.0 + u * u))


class HeadLinear(nn.Module):
    """Batched independent per-head linear projection [H_cab, out_features, in_features] with zero loops."""

    def __init__(self, h_cab: int, in_features: int, out_features: int, bias: bool = True) -> None:
        super().__init__()
        self.h_cab = int(h_cab)
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.weight = nn.Parameter(torch.empty(self.h_cab, self.out_features, self.in_features))
        if bias:
            self.bias: nn.Parameter | None = nn.Parameter(torch.zeros(self.h_cab, self.out_features))
        else:
            self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4:
            y = torch.einsum("bhti,hoi->bhto", x, self.weight)
            if self.bias is not None:
                y = y + self.bias.view(1, self.h_cab, 1, self.out_features)
            return y
        y = torch.einsum("bhi,hoi->bho", x, self.weight)
        if self.bias is not None:
            y = y + self.bias.view(1, self.h_cab, self.out_features)
        return y


class HeadLayerNorm(nn.Module):
    """Batched independent per-head LayerNorm [H_cab, dim] with zero Python loops over H_cab."""

    def __init__(self, h_cab: int, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.h_cab = int(h_cab)
        self.dim = int(dim)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(self.h_cab, self.dim))
        self.bias = nn.Parameter(torch.zeros(self.h_cab, self.dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_norm = F.layer_norm(x, (self.dim,), eps=self.eps)
        if x.dim() == 4:
            return x_norm * self.weight.view(1, self.h_cab, 1, self.dim) + self.bias.view(1, self.h_cab, 1, self.dim)
        return x_norm * self.weight.view(1, self.h_cab, self.dim) + self.bias.view(1, self.h_cab, self.dim)


class ClauseRespectingLocalBlockStemMS(nn.Module):
    """Multi-scale causal local block stem (k=3 d=1 + k=3 d=2) supporting block_size in {8, 16, 32}."""

    def __init__(self, d_model: int, ff_stem: int, block_size: int = 16) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.block_size = int(block_size)
        self.ln1 = nn.LayerNorm(self.d_model)
        self.dw_conv1 = nn.Conv1d(
            self.d_model, self.d_model, kernel_size=3, dilation=1, padding=0, groups=self.d_model, bias=True
        )
        self.dw_conv2 = nn.Conv1d(
            self.d_model, self.d_model, kernel_size=3, dilation=2, padding=0, groups=self.d_model, bias=True
        )
        self.pw_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.pool_proj = nn.Linear(3 * self.d_model, self.d_model, bias=False)
        self.ln2 = nn.LayerNorm(self.d_model)
        self.ff1 = nn.Linear(self.d_model, int(ff_stem), bias=False)
        self.ff2 = nn.Linear(int(ff_stem), self.d_model, bias=False)

    def forward(
        self, emb_seq: torch.Tensor, input_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, t_tok, d = emb_seq.shape
        l = self.block_size
        assert t_tok % l == 0, f"Expected T_tok divisible by {l}, got {t_tok}"
        t_blk = t_tok // l
        valid_tok = (input_ids != PAD_ID).view(b * t_blk, l)
        valid_blk_flat = valid_tok.any(dim=-1)
        valid_blk = valid_blk_flat.view(b, t_blk)
        v_tok_f = valid_tok.unsqueeze(-1).to(dtype=emb_seq.dtype)

        hidden = emb_seq.view(b * t_blk, l, d) * v_tok_f
        x = self.ln1(hidden) * v_tok_f
        x_t = x.transpose(1, 2)
        c1 = self.dw_conv1(F.pad(x_t, (2, 0))).transpose(1, 2)
        c2 = self.dw_conv2(F.pad(x_t, (4, 0))).transpose(1, 2)
        hidden_tok = (hidden + self.pw_proj(c1 + c2)) * v_tok_f

        cnt = v_tok_f.sum(dim=1) + 1e-6
        h_mean = hidden_tok.sum(dim=1) / cnt
        neg_val = hidden_tok.new_full((), -1e4)
        h_pool_peak = torch.where(valid_tok.unsqueeze(-1), hidden_tok, neg_val).amax(dim=1)
        h_pool_peak = h_pool_peak - h_pool_peak.mean(dim=-1, keepdim=True)
        h_pool_peak = h_pool_peak * valid_blk_flat.unsqueeze(-1).to(dtype=hidden_tok.dtype)
        pos1 = torch.arange(1, l + 1, device=hidden_tok.device, dtype=torch.int64).unsqueeze(0)
        last_idx = torch.where(valid_tok, pos1, pos1.new_zeros(())).argmax(dim=1)
        h_last = hidden_tok.gather(1, last_idx.view(-1, 1, 1).expand(-1, 1, d)).squeeze(1)

        h_pool = self.pool_proj(torch.cat([h_mean, h_pool_peak, h_last], dim=-1))
        h_blk = h_pool + self.ff2(F.gelu(self.ff1(self.ln2(h_pool))))
        h_blk = h_blk.view(b, t_blk, d) * valid_blk.unsqueeze(-1).to(dtype=h_blk.dtype)
        return h_blk, valid_blk, hidden_tok.view(b, t_blk, l, d)


class ShiftInvTrunkCoreV126(nn.Module):
    """Position-free shift-invariant clause encoder mirroring ShiftInvTrunkSnap for Core_88k (AST-clean)."""

    def __init__(self, d_model: int = 64, ff_dim: int = 156) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.ln1 = nn.LayerNorm(self.d_model)
        self.conv = nn.Conv1d(self.d_model, self.d_model, kernel_size=3, padding=0, bias=True)
        self.ln2 = nn.LayerNorm(self.d_model)
        self.ff1 = nn.Linear(self.d_model, int(ff_dim), bias=False)
        self.ff2 = nn.Linear(int(ff_dim), self.d_model, bias=False)
        self.ln_pool = nn.LayerNorm(self.d_model)
        self.pool_attn = nn.Linear(self.d_model, 1, bias=True)

    def forward(self, hidden: torch.Tensor, is_pad: torch.Tensor) -> torch.Tensor:
        x = self.ln1(hidden)
        c_out = self.conv(F.pad(x.transpose(1, 2), (2, 0))).transpose(1, 2)
        hidden = hidden + c_out
        hidden = hidden + self.ff2(F.gelu(self.ff1(self.ln2(hidden))))
        hidden = torch.where(is_pad.unsqueeze(-1), hidden.new_zeros(()), hidden)
        scores_raw = self.pool_attn(self.ln_pool(hidden)).squeeze(-1)
        scores = torch.where(is_pad, scores_raw.new_full((), -1e9), scores_raw)
        w = torch.where(is_pad, scores_raw.new_zeros(()), torch.softmax(scores, dim=-1))
        return (hidden * w.unsqueeze(-1)).sum(dim=1)


def _encode_clauses_core(emb: nn.Embedding, trunk: ShiftInvTrunkCoreV126, stream_tokens: torch.Tensor) -> torch.Tensor:
    b, k, l = stream_tokens.shape
    d = emb.embedding_dim
    hidden = emb(stream_tokens).view(b * k, l, d)
    is_pad = (stream_tokens == STRESS_PAD).view(b * k, l)
    return trunk(hidden, is_pad).view(b, k, d)


class MicroRingHeadBlockV126(nn.Module):
    """Batched multi-head R_local=4 causal micro-ring block (AST-clean)."""

    def __init__(self, h_cab: int, d_kv: int = D_KV, ff_kv: int = 32) -> None:
        super().__init__()
        self.h_cab = int(h_cab)
        self.d_kv = int(d_kv)
        self.ln1 = HeadLayerNorm(self.h_cab, self.d_kv)
        self.w_g = HeadLinear(self.h_cab, 2 * self.d_kv, 1, bias=True)
        self.wk_tape = HeadLinear(self.h_cab, self.d_kv, self.d_kv, bias=False)
        self.wv_tape = HeadLinear(self.h_cab, self.d_kv, self.d_kv, bias=False)
        self.wq_tape = HeadLinear(self.h_cab, self.d_kv, self.d_kv, bias=False)
        self.wo_kv = HeadLinear(self.h_cab, self.d_kv, self.d_kv, bias=False)
        self.ln2 = HeadLayerNorm(self.h_cab, self.d_kv)
        self.ff1 = HeadLinear(self.h_cab, self.d_kv, int(ff_kv), bias=False)
        self.ff2 = HeadLinear(self.h_cab, int(ff_kv), self.d_kv, bias=False)


class IMMUnifiedCabinetLayerV126(nn.Module):
    """Unified J2-Lie + KV-Drawer + R_local=4 Micro-Ring cabinet layer shared identically by Core_88k and S_250k..XL_10M."""

    def __init__(
        self,
        d_model: int,
        h_cab: int,
        ff_dim: int,
        ff_kv: int = 32,
        k_stages: int = K_STAGES,
        k_cab: int = K_CAB,
        r_local: int = R_LOCAL,
        d_kv: int = D_KV,
        theta_q_init: float = 3.0,
        b_beta_init: float = 0.0,
        p_ring_drop: float = 0.5,
        gamma_prior: float = 0.3,
        lambda_eq: float = 0.30,
        damping: float = 0.02,
        ckpt_stride: int = 16,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.h_cab = int(h_cab)
        self.k_stages = int(k_stages)
        self.k_cab = int(k_cab)
        self.r_local = int(r_local)
        self.d_kv = int(d_kv)
        self.theta_q_init = float(theta_q_init)
        self.b_beta_init = float(b_beta_init)
        self.p_ring_drop = float(p_ring_drop)
        self.gamma_prior = float(gamma_prior)
        self.lambda_eq = float(lambda_eq)
        self.damping = float(damping)
        self.ckpt_stride = int(ckpt_stride)

        self.ln_in = nn.LayerNorm(self.d_model)
        self.w_state = nn.Linear(self.d_model, self.h_cab * D_STATE, bias=False)
        self.ln_state = HeadLayerNorm(self.h_cab, D_STATE)
        self.w_act = nn.Linear(self.d_model, self.h_cab * D_STATE, bias=False)
        self.ln_act = HeadLayerNorm(self.h_cab, D_STATE)

        # Substate A: J2-Ref Lie monoid + IEKF parameters
        self.base_skew = nn.Parameter(torch.zeros(self.h_cab, N_OPS, D_STATE, D_STATE))
        self.w_base = HeadLinear(self.h_cab, D_STATE, N_OPS, bias=True)
        self.torus_theta = nn.Parameter(torch.zeros(self.h_cab, 4, 16))
        self.root_skew = nn.Parameter(torch.zeros(self.h_cab, 4, D_STATE, D_STATE))
        self.w_gate = HeadLinear(self.h_cab, D_STATE, self.k_stages, bias=True)
        self.w_erase = HeadLinear(self.h_cab, D_STATE, self.k_stages, bias=True)
        self.anchor_bank = nn.Parameter(torch.zeros(self.h_cab, N_OPS, self.k_stages, D_STATE))
        self.w_anchor = HeadLinear(self.h_cab, D_STATE, N_OPS, bias=True)
        self.w_route = HeadLinear(self.h_cab, D_STATE, self.k_cab, bias=True)

        self.C_m = nn.Parameter(torch.zeros(self.h_cab, 4, self.k_stages))
        self.P_km = nn.Parameter(torch.zeros(self.h_cab, 4, self.k_stages, D_STATE))
        self.w_cluster = HeadLinear(self.h_cab, D_STATE, 4, bias=True)

        self.w_xattn_q = nn.Parameter(torch.empty(self.h_cab, 16, D_STATE))
        self.w_xattn_k = nn.Parameter(torch.empty(self.h_cab, 16, self.k_stages))
        self.w_xattn_v = nn.Parameter(torch.empty(self.h_cab, D_STATE, self.k_stages))
        self.gamma_attn = nn.Parameter(torch.full((self.h_cab,), 0.10))
        self.theta_q = nn.Parameter(torch.full((self.h_cab, self.k_stages), self.theta_q_init))

        self.phi_u = nn.Parameter(torch.zeros(self.h_cab, N_OPS, self.k_stages, 2))
        self.phi_v = nn.Parameter(torch.zeros(self.h_cab, N_OPS, 2, self.k_stages))
        self.w_phi_mix = HeadLinear(self.h_cab, D_STATE, N_OPS, bias=True)
        self.psi_u = nn.Parameter(torch.zeros(self.h_cab, N_OPS, self.k_stages, 2))
        self.psi_v = nn.Parameter(torch.zeros(self.h_cab, N_OPS, 2, self.k_stages))
        self.w_psi_mix = HeadLinear(self.h_cab, D_STATE, N_OPS, bias=True)

        # muP-scaled write-hazard gate beta = s(u_beta)^2
        self.w_beta_shared = nn.Parameter(torch.empty(self.d_model, 1))
        self.w_beta_head = nn.Parameter(torch.zeros(self.h_cab, D_STATE))
        self.b_beta = nn.Parameter(torch.full((1,), self.b_beta_init))

        # Substate B: shared normalized drawer_keys for softmax r_kv & q_read
        self.drawer_keys = nn.Parameter(torch.empty(self.h_cab, self.k_cab, D_STATE))
        self.log_temp = nn.Parameter(torch.zeros(self.h_cab))
        self.w_write_key = HeadLinear(self.h_cab, D_STATE, D_STATE, bias=True)
        self.w_read = HeadLinear(self.h_cab, D_STATE, D_STATE, bias=True)

        # R_local=4 micro-ring + mix
        self.kv_in = HeadLinear(self.h_cab, D_STATE, self.d_kv, bias=False)
        self.kv_mix = HeadLinear(self.h_cab, D_STATE, 1, bias=True)
        self.kv_ring = MicroRingHeadBlockV126(self.h_cab, self.d_kv, int(ff_kv))

        # 80*H output highway: cat([v_comb, v_read, mu_read, log1p(F.relu(lam_diag_read))]) -> out_proj + GELU FFN
        self.out_proj = nn.Linear((2 * D_STATE + 2 * self.k_stages) * self.h_cab, self.d_model, bias=False)
        self.ln_ff = nn.LayerNorm(self.d_model)
        self.ff1 = nn.Linear(self.d_model, int(ff_dim), bias=False)
        self.ff2 = nn.Linear(int(ff_dim), self.d_model, bias=False)

        self._last_beta: torch.Tensor | None = None
        self._last_beta_preact: torch.Tensor | None = None
        self._last_beta_mean: torch.Tensor = torch.zeros(())
        self._last_r_kv: torch.Tensor | None = None
        self._last_route_lie: torch.Tensor | None = None
        self._last_g_eff: torch.Tensor | None = None
        self._last_q_read: torch.Tensor | None = None
        self._last_lam_slots: torch.Tensor | None = None
        self._last_v_seq: torch.Tensor | None = None
        self._last_v_hat_seq: torch.Tensor | None = None
        self._last_u_seq: torch.Tensor | None = None
        self._last_valid_blk: torch.Tensor | None = None
        self._last_v_read: torch.Tensor | None = None

    def post_init_layer(self) -> None:
        with torch.no_grad():
            for name, param in self.named_parameters():
                if (
                    name.endswith(".weight")
                    and param.dim() >= 2
                    and "ln" not in name
                    and "skew" not in name
                    and "bank" not in name
                    and "w_beta" not in name
                    and "drawer_keys" not in name
                    and "phi_" not in name
                    and "psi_" not in name
                    and "w_xattn_" not in name
                    and name not in ("out_proj.weight", "ff1.weight", "ff2.weight")
                ):
                    if param.dim() == 2:
                        nn.init.xavier_uniform_(param)
                    elif param.dim() == 3:
                        for h_i in range(param.shape[0]):
                            nn.init.xavier_uniform_(param[h_i])
            nn.init.normal_(self.out_proj.weight, mean=0.0, std=1.0 / math.sqrt(float(self.out_proj.in_features)))
            nn.init.normal_(self.ff1.weight, mean=0.0, std=1.0 / math.sqrt(float(self.ff1.in_features)))
            nn.init.normal_(self.ff2.weight, mean=0.0, std=1.0 / math.sqrt(float(self.ff2.in_features)))
            nn.init.xavier_uniform_(self.w_xattn_q.view(-1, D_STATE))
            nn.init.xavier_uniform_(self.w_xattn_k.view(-1, self.k_stages))
            nn.init.xavier_uniform_(self.w_xattn_v.view(-1, self.k_stages))
            nn.init.normal_(self.torus_theta, mean=0.0, std=0.6)
            nn.init.normal_(self.root_skew, mean=0.0, std=0.25)
            nn.init.normal_(self.anchor_bank, mean=0.0, std=0.2)
            assert self.w_erase.bias is not None
            self.w_erase.bias.fill_(-1.5)
            assert self.kv_ring.w_g.bias is not None
            self.kv_ring.w_g.bias.fill_(-1.0)
            nn.init.normal_(self.P_km, mean=0.0, std=0.2)
            self.C_m.fill_(-0.5)
            self.gamma_attn.fill_(0.10)
            self.theta_q.fill_(self.theta_q_init)
            nn.init.normal_(self.phi_u, mean=0.0, std=0.05)
            nn.init.normal_(self.phi_v, mean=0.0, std=0.05)
            nn.init.normal_(self.psi_u, mean=0.0, std=0.05)
            nn.init.normal_(self.psi_v, mean=0.0, std=0.05)
            for h_i in range(self.h_cab):
                nn.init.orthogonal_(self.drawer_keys[h_i])
            self.log_temp.zero_()
            nn.init.normal_(self.w_beta_shared, mean=0.0, std=1.0)
            self.w_beta_head.zero_()
            self.b_beta.fill_(self.b_beta_init)

    def encode_dual(
        self, h_blk: torch.Tensor, valid_blk: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, t_len, _ = h_blk.shape
        v_f = valid_blk.unsqueeze(-1).to(dtype=h_blk.dtype)
        v_f_4d = valid_blk.view(b, 1, t_len, 1).to(dtype=h_blk.dtype)
        x = self.ln_in(h_blk) * v_f
        v_raw = self.w_state(x).view(b, t_len, self.h_cab, D_STATE).transpose(1, 2)
        u_raw = self.w_act(x).view(b, t_len, self.h_cab, D_STATE).transpose(1, 2)
        v_seq = self.ln_state(v_raw) * v_f_4d
        u_seq = self.ln_act(u_raw) * v_f_4d
        return v_seq, u_seq, x

    def compute_beta(self, u_seq: torch.Tensor, h_blk: torch.Tensor) -> torch.Tensor:
        """Compute muP-scaled write-hazard gate beta = s(u_beta)^2 with +b_beta (never subtracted)."""
        h_norm = F.layer_norm(h_blk, (self.d_model,), None, None, 1e-5)
        u_norm = F.layer_norm(u_seq.transpose(1, 2), (self.h_cab, D_STATE), None, None, 1e-5).transpose(1, 2)
        m_d = float(self.d_model) / 64.0
        z_beta_shared = (h_norm @ self.w_beta_shared) / math.sqrt(64.0)
        z_beta_head = torch.einsum("bhtd,hd->bht", u_norm, self.w_beta_head)
        u_beta = (
            z_beta_shared.transpose(1, 2) / math.sqrt(m_d)
            + z_beta_head / math.sqrt(float(D_STATE))
            + self.b_beta.view(1, 1, 1)
        )
        self._last_beta_preact = u_beta
        s_beta = _alg_gate(u_beta)
        return s_beta * s_beta

    def compute_kv_routing(self, u_seq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute softmax r_kv and q_read over shared normalized drawer_keys."""
        k_norm = F.normalize(self.drawer_keys, p=2, dim=-1, eps=1e-6)
        k_w = F.normalize(self.w_write_key(u_seq), p=2, dim=-1, eps=1e-6)
        q_r = F.normalize(self.w_read(u_seq), p=2, dim=-1, eps=1e-6)
        temp = (1.0 + F.softplus(self.log_temp)).view(1, self.h_cab, 1, 1)
        r_kv = torch.softmax(torch.einsum("bhtd,hkd->bhtk", k_w, k_norm) * temp, dim=-1)
        q_read = torch.softmax(torch.einsum("bhtd,hkd->bhtk", q_r, k_norm) * temp, dim=-1)
        return r_kv, q_read

    def _init_ring_state(
        self, b: int, dev: torch.device, dt: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.h_cab
        x_prev = torch.zeros(b, h, self.d_kv, device=dev, dtype=dt)
        k_tape = torch.zeros(b, h, self.r_local, self.d_kv, device=dev, dtype=dt)
        v_tape = torch.zeros(b, h, self.r_local, self.d_kv, device=dev, dtype=dt)
        filled = torch.zeros(b, h, self.r_local, device=dev, dtype=dt)
        ptr = torch.cat(
            [
                torch.ones(b, h, 1, device=dev, dtype=dt),
                torch.zeros(b, h, self.r_local - 1, device=dev, dtype=dt),
            ],
            dim=-1,
        )
        return x_prev, k_tape, v_tape, filled, ptr

    def _forward_ring(
        self,
        v_hat_seq: torch.Tensor,
        valid_blk: torch.Tensor,
        ring_init: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None,
        started_init: torch.Tensor,
        eager_reference: bool,
        stride: int,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        b, _, t_len, _ = v_hat_seq.shape
        dev, dt = v_hat_seq.device, v_hat_seq.dtype
        if ring_init is None:
            x_prev_0, k_tape_0, v_tape_0, filled_0, ptr_0 = self._init_ring_state(b, dev, dt)
        else:
            x_prev_0, k_tape_0, v_tape_0, filled_0, ptr_0 = ring_init

        kv_h = self.kv_in(v_hat_seq)
        x_all = self.kv_ring.ln1(kv_h)
        all_valid = bool(valid_blk.all())
        if all_valid and bool(started_init.all()):
            xp_all = torch.cat([x_prev_0.unsqueeze(2), x_all[:, :, :-1]], dim=2)
            x_prev_T = x_all[:, :, -1]
        elif all_valid and not bool(started_init.any()):
            xp_all = F.pad(x_all[:, :, :-1], (0, 0, 1, 0))
            x_prev_T = x_all[:, :, -1]
        else:
            xp_start = x_prev_0 * started_init.to(dtype=dt).unsqueeze(-1)
            buf = torch.cat([xp_start.unsqueeze(2), x_all], dim=2)
            pos = torch.arange(1, t_len + 1, device=dev, dtype=torch.int64).unsqueeze(0)
            valid_pos = torch.where(valid_blk, pos, pos.new_zeros(()))
            cum_last, _ = torch.cummax(valid_pos, dim=1)
            src_idx = F.pad(cum_last[:, :-1], (1, 0), value=0)
            xp_all = buf.gather(2, src_idx.view(b, 1, t_len, 1).expand(b, self.h_cab, t_len, self.d_kv))
            x_prev_T = buf.gather(
                2, cum_last[:, -1].view(b, 1, 1, 1).expand(b, self.h_cab, 1, self.d_kv)
            ).squeeze(2)

        g_all = torch.sigmoid(self.kv_ring.w_g(torch.cat([x_all, xp_all], dim=-1)))
        k_all = self.kv_ring.wk_tape(xp_all)
        v_all = self.kv_ring.wv_tape(x_all)
        q_all = self.kv_ring.wq_tape(x_all)

        if (not eager_reference) and q_all.is_cuda:
            if micro_ring_v126_autograd is None:
                raise RuntimeError("imm_kernels.persistent_cabinet_v126_cuda unavailable on CUDA")
            kv_seq, k_t, v_t, f_t, p_t = micro_ring_v126_autograd(
                q_all, k_all, v_all, g_all, valid_blk, k_tape_0, v_tape_0, filled_0, ptr_0, ckpt_stride=stride
            )
        else:
            kv_seq, k_t, v_t, f_t, p_t = reference_micro_ring_v126(
                q_all, k_all, v_all, g_all, valid_blk, k_tape_0, v_tape_0, filled_0, ptr_0
            )

        kv_h = kv_h + self.kv_ring.wo_kv(kv_seq)
        kv_h = kv_h + self.kv_ring.ff2(F.gelu(self.kv_ring.ff1(self.kv_ring.ln2(kv_h))))
        return kv_h, (x_prev_T, k_t, v_t, f_t, p_t)

    def forward(
        self,
        h_blk: torch.Tensor,
        valid_blk: torch.Tensor,
        init_state: tuple[Any, Any] | None = None,
        eager_reference: bool = False,
        ckpt_stride: int | None = None,
    ) -> tuple[torch.Tensor, tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]]:
        enforce_strict_fp32()
        b, t_len, _ = h_blk.shape
        stride = int(self.ckpt_stride if ckpt_stride is None else ckpt_stride)
        v_f = valid_blk.unsqueeze(-1).to(dtype=h_blk.dtype)
        v_f_4d = valid_blk.view(b, 1, t_len, 1).to(dtype=h_blk.dtype)

        v_seq, u_seq, _ = self.encode_dual(h_blk, valid_blk)
        v_cand = v_seq
        self._last_v_seq = v_seq
        self._last_u_seq = u_seq
        self._last_valid_blk = valid_blk

        base_ops = cayley_so(self.base_skew)
        bw = torch.softmax(self.w_base(u_seq), dim=-1)
        a0 = torch.einsum("bhtr,hrij->bhtij", bw, base_ops)
        v0_seq = torch.einsum("bhtij,bhtj->bhti", a0, v_seq)
        alpha = torch.sigmoid(self.w_gate(u_seq))
        erase_logit = self.w_erase(u_seq)
        aw = torch.softmax(self.w_anchor(u_seq), dim=-1)
        p_anc = torch.einsum("bhtr,hrkd->bhtkd", aw, self.anchor_bank)
        g_roots = self.root_skew - self.root_skew.transpose(-1, -2)

        route_idx = self.w_route(u_seq).argmax(dim=-1)
        route_lie = F.one_hot(route_idx, num_classes=self.k_cab).to(dtype=u_seq.dtype)
        r_kv, q_read = self.compute_kv_routing(u_seq)

        pi_m = torch.softmax(self.w_cluster(u_seq), dim=-1)
        c_cb = torch.einsum("bhtm,hmk->bhtk", pi_m, self.C_m)
        p_cb = torch.einsum("bhtm,hmkd->bhtkd", pi_m, self.P_km)

        phi_mat = torch.einsum("hrka,hral->hrkl", self.phi_u, self.phi_v)
        phi_mix = torch.softmax(self.w_phi_mix(u_seq), dim=-1)
        phi = torch.diag_embed(alpha) + torch.einsum("bhtr,hrkl->bhtkl", phi_mix, phi_mat)

        psi_mat = torch.einsum("hrka,hral->hrkl", self.psi_u, self.psi_v)
        psi_mix = torch.softmax(self.w_psi_mix(u_seq), dim=-1)
        psi = torch.einsum("bhtr,hrkl->bhtkl", psi_mix, psi_mat)

        beta = self.compute_beta(u_seq, h_blk)
        self._last_beta = beta
        self._last_r_kv = r_kv
        self._last_route_lie = route_lie
        self._last_g_eff = beta.unsqueeze(-1) * r_kv
        self._last_q_read = q_read
        if bool(valid_blk.any()):
            beta_mean = beta.transpose(1, 2)[valid_blk].mean()
        else:
            beta_mean = h_blk.new_zeros(())
        self._last_beta_mean = beta_mean

        if init_state is None:
            cab_init = None
            ring_init = None
            started_init = torch.zeros(b, self.h_cab, dtype=torch.bool, device=h_blk.device)
        else:
            cab_init, ring_init = init_state
            started_init = cab_init[7]

        if (not eager_reference) and v_seq.is_cuda:
            if persistent_cabinet_v126_autograd is None:
                raise RuntimeError("imm_kernels.persistent_cabinet_v126_cuda unavailable on CUDA")
            out_cab = persistent_cabinet_v126_autograd(
                v_seq,
                v0_seq,
                v_cand,
                alpha,
                erase_logit,
                p_anc,
                route_lie,
                r_kv,
                q_read,
                valid_blk,
                self.torus_theta,
                g_roots,
                self.w_xattn_q,
                self.w_xattn_k,
                self.w_xattn_v,
                self.gamma_attn,
                self.theta_q,
                c_cb,
                p_cb,
                phi,
                psi,
                beta,
                init_state=cab_init,
                gamma_prior=self.gamma_prior,
                lambda_eq=self.lambda_eq,
                damping=self.damping,
                ckpt_stride=stride,
            )
        else:
            out_cab = reference_cabinet_v126_rollout(
                v_seq,
                v0_seq,
                v_cand,
                alpha,
                erase_logit,
                p_anc,
                route_lie,
                r_kv,
                q_read,
                valid_blk,
                self.torus_theta,
                g_roots,
                self.w_xattn_q,
                self.w_xattn_k,
                self.w_xattn_v,
                self.gamma_attn,
                self.theta_q,
                c_cb,
                p_cb,
                phi,
                psi,
                beta,
                init_state=cab_init,
                gamma_prior=self.gamma_prior,
                lambda_eq=self.lambda_eq,
                damping=self.damping,
                ckpt_stride=stride,
            )

        (
            v_hat_seq,
            v_read_seq,
            mu_read_seq,
            lam_diag_read_seq,
            v_prev_T,
            jac_prev_T,
            lam_last_T,
            mu_slots_T,
            lam_slots_T,
            v_slots_T,
            d_prev_T,
            started_T,
        ) = out_cab

        self._last_v_hat_seq = v_hat_seq
        self._last_v_read = v_read_seq
        self._last_lam_slots = lam_slots_T

        kv_out, ring_state_T = self._forward_ring(
            v_hat_seq, valid_blk, ring_init, started_init, eager_reference=eager_reference, stride=stride
        )
        m_ring = (
            torch.bernoulli(h_blk.new_full((b, 1, 1, 1), 1.0 - self.p_ring_drop))
            if self.training
            else h_blk.new_ones((b, 1, 1, 1))
        )
        v_comb = (v_hat_seq + torch.sigmoid(self.kv_mix(v_hat_seq)) * (m_ring * kv_out)) * v_f_4d

        cat_feat = torch.cat([v_comb, v_read_seq, mu_read_seq, torch.log1p(F.relu(lam_diag_read_seq))], dim=-1)
        cab_flat = cat_feat.transpose(1, 2).reshape(b, t_len, (2 * D_STATE + 2 * self.k_stages) * self.h_cab)
        h_mid = h_blk + self.out_proj(cab_flat) * v_f
        h_out = h_mid + self.ff2(F.gelu(self.ff1(self.ln_ff(h_mid)))) * v_f
        cab_state_T = (
            v_prev_T,
            jac_prev_T,
            lam_last_T,
            mu_slots_T,
            lam_slots_T,
            v_slots_T,
            d_prev_T,
            started_T,
        )
        return h_out, (cab_state_T, ring_state_T)


class IMMUnifiedV126Model(nn.Module):
    """IMM-v126: L_cab stacked unified J2-Lie + KV-Drawer + Micro-Ring cabinets (S_250k..XL_10M)."""

    def __init__(
        self,
        d_model: int,
        h_cab: int,
        l_cab: int,
        ff_stem: int,
        ff_cab: int,
        ff_kv: int = 32,
        vocab_size: int = VOCAB_SIZE,
        block_size: int = 16,
        k_stages: int = K_STAGES,
        k_cab: int = K_CAB,
        r_local: int = R_LOCAL,
        d_kv: int = D_KV,
        theta_q_init: float = 3.0,
        b_beta_init: float = 0.0,
        p_ring_drop: float = 0.5,
        gamma_prior: float = 0.3,
        lambda_eq: float = 0.30,
        damping: float = 0.02,
        ckpt_stride: int = 16,
        task: str = "both",
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.h_cab = int(h_cab)
        self.l_cab = int(l_cab)
        self.k_stages = int(k_stages)
        self.k_cab = int(k_cab)
        self.r_local = int(r_local)
        self.d_kv = int(d_kv)
        self.block_size = int(block_size)
        self.task = str(task)

        self.emb = nn.Embedding(int(vocab_size), self.d_model, padding_idx=PAD_ID)
        self.stem = ClauseRespectingLocalBlockStemMS(self.d_model, ff_stem=ff_stem, block_size=self.block_size)
        self.layers = nn.ModuleList(
            [
                IMMUnifiedCabinetLayerV126(
                    d_model=self.d_model,
                    h_cab=self.h_cab,
                    ff_dim=int(ff_cab),
                    ff_kv=int(ff_kv),
                    k_stages=self.k_stages,
                    k_cab=self.k_cab,
                    r_local=self.r_local,
                    d_kv=self.d_kv,
                    theta_q_init=theta_q_init,
                    b_beta_init=b_beta_init,
                    p_ring_drop=p_ring_drop,
                    gamma_prior=gamma_prior,
                    lambda_eq=lambda_eq,
                    damping=damping,
                    ckpt_stride=ckpt_stride,
                )
                for _ in range(self.l_cab)
            ]
        )
        self.ln_out = nn.LayerNorm(self.d_model)
        if self.task in ("statebench", "both"):
            self.sb_score_head = nn.Linear(self.d_model, 1, bias=True)
        if self.task in ("babilong", "both"):
            self.bb_head = nn.Linear(self.d_model, len(ROOMS), bias=True)

        self._last_beta: torch.Tensor | None = None
        self._last_beta_mean: torch.Tensor = torch.zeros(())
        self._last_g_eff: torch.Tensor | None = None
        self._last_lam_slots: torch.Tensor | None = None

        _init_weights(self)
        with torch.no_grad():
            if hasattr(self, "bb_head"):
                nn.init.xavier_uniform_(self.bb_head.weight)
            if hasattr(self, "sb_score_head"):
                nn.init.xavier_uniform_(self.sb_score_head.weight)
        for layer in self.layers:
            assert isinstance(layer, IMMUnifiedCabinetLayerV126)
            layer.post_init_layer()

    def encode_blocks(self, input_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if input_ids.dim() == 3:
            b, t_blk, l = input_ids.shape
            flat_ids = input_ids.reshape(b, t_blk * l)
        else:
            flat_ids = input_ids
        return self.stem(self.emb(flat_ids), flat_ids)

    @torch.no_grad()
    def extract_beta_stats(
        self, input_ids: torch.Tensor, eager_reference: bool = False
    ) -> dict[str, torch.Tensor]:
        """Diagnostic-only helper returning beta_t and effective g = beta * r_kv across layers."""
        h_blk, valid_blk, _ = self.encode_blocks(input_ids)
        betas: list[torch.Tensor] = []
        routes: list[torch.Tensor] = []
        gs: list[torch.Tensor] = []
        h_cur = h_blk
        for layer in self.layers:
            assert isinstance(layer, IMMUnifiedCabinetLayerV126)
            h_cur, _ = layer(h_cur, valid_blk, init_state=None, eager_reference=eager_reference)
            assert layer._last_beta is not None and layer._last_r_kv is not None and layer._last_g_eff is not None
            betas.append(layer._last_beta)
            routes.append(layer._last_r_kv)
            gs.append(layer._last_g_eff)
        beta_layers = torch.stack(betas, dim=0)
        route_layers = torch.stack(routes, dim=0)
        g_layers = torch.stack(gs, dim=0)
        beta_heads = beta_layers.mean(dim=0)
        route_heads = route_layers.mean(dim=0)
        g_heads = g_layers.mean(dim=0)
        return {
            "beta": beta_heads.mean(dim=1),
            "beta_heads": beta_heads,
            "beta_by_layer": beta_layers,
            "r_kv": route_heads.mean(dim=1),
            "r_kv_heads": route_heads,
            "g_eff": g_heads.mean(dim=(1, 3)),
            "g_eff_sum": g_heads.sum(dim=-1).mean(dim=1),
            "g_eff_heads": g_heads,
            "g_eff_by_layer": g_layers,
            "valid_blk": valid_blk,
        }

    def _run_stack(
        self,
        h_blk: torch.Tensor,
        valid_blk: torch.Tensor,
        prefix_states: list[tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]] | None = None,
        eager_reference: bool = False,
        ckpt_stride: int | None = None,
    ) -> tuple[torch.Tensor, list[tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]], torch.Tensor]:
        next_states: list[tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]] = []
        beta_tot = h_blk.new_zeros(())
        h_cur = h_blk
        for li, layer in enumerate(self.layers):
            assert isinstance(layer, IMMUnifiedCabinetLayerV126)
            init_st = None if prefix_states is None else prefix_states[li]
            h_cur, st_l = layer(
                h_cur, valid_blk, init_state=init_st, eager_reference=eager_reference, ckpt_stride=ckpt_stride
            )
            next_states.append(st_l)
            beta_tot = beta_tot + layer._last_beta_mean

        beta_mean = beta_tot / float(self.l_cab)
        last_layer = self.layers[-1]
        assert isinstance(last_layer, IMMUnifiedCabinetLayerV126)
        self._last_beta = last_layer._last_beta
        self._last_beta_mean = beta_mean
        self._last_g_eff = last_layer._last_g_eff
        self._last_lam_slots = last_layer._last_lam_slots
        return h_cur, next_states, beta_mean

    def forward_babilong(
        self,
        input_ids: torch.Tensor,
        eager_reference: bool = False,
        ckpt_stride: int | None = None,
        compute_lm_loss: bool | None = None,
    ) -> torch.Tensor:
        del compute_lm_loss
        h_blk, valid_blk, _ = self.encode_blocks(input_ids)
        h_out, _, _ = self._run_stack(
            h_blk, valid_blk, prefix_states=None, eager_reference=eager_reference, ckpt_stride=ckpt_stride
        )
        return self.bb_head(self.ln_out(h_out[:, -1]))

    def encode_prefix(
        self,
        prefix_ids: torch.Tensor,
        eager_reference: bool = False,
        ckpt_stride: int | None = None,
        compute_lm_loss: bool | None = None,
    ) -> dict[str, Any]:
        del compute_lm_loss
        h_blk, valid_blk, _ = self.encode_blocks(prefix_ids)
        h_out, next_states, beta_mean = self._run_stack(
            h_blk, valid_blk, prefix_states=None, eager_reference=eager_reference, ckpt_stride=ckpt_stride
        )
        return {
            "layer_states": next_states,
            "mu_slots": torch.stack([st[0][3] for st in next_states], dim=0),
            "lam_slots": torch.stack([st[0][4] for st in next_states], dim=0),
            "v_slots": torch.stack([st[0][5] for st in next_states], dim=0),
            "h_last": h_out[:, -1],
            "last_beta_mean": beta_mean,
        }

    def score_choices(
        self,
        prefix_state: dict[str, Any],
        choices_ids: torch.Tensor,
        eager_reference: bool = False,
        ckpt_stride: int | None = None,
    ) -> torch.Tensor:
        b, n_ch, t_tok = choices_ids.shape

        def _exp_t(t: torch.Tensor) -> torch.Tensor:
            return t.unsqueeze(1).expand(b, n_ch, *t.shape[1:]).reshape(b * n_ch, *t.shape[1:]).clone()

        rep_states = [
            (tuple(_exp_t(x) for x in cab_s), tuple(_exp_t(x) for x in ring_s))
            for cab_s, ring_s in prefix_state["layer_states"]
        ]
        h_blk, valid_blk, _ = self.encode_blocks(choices_ids.reshape(b * n_ch, t_tok))
        h_out, _, beta_ch = self._run_stack(
            h_blk, valid_blk, prefix_states=rep_states, eager_reference=eager_reference, ckpt_stride=ckpt_stride
        )
        self._last_beta_mean = 0.5 * (prefix_state.get("last_beta_mean", h_out.new_zeros(())) + beta_ch)
        return self.sb_score_head(self.ln_out(h_out[:, -1])).view(b, n_ch)

    def forward_statebench(
        self,
        prefix_ids: torch.Tensor,
        choices_ids: torch.Tensor,
        eager_reference: bool = False,
        ckpt_stride: int | None = None,
        compute_lm_loss: bool | None = None,
    ) -> torch.Tensor:
        st = self.encode_prefix(
            prefix_ids, eager_reference=eager_reference, ckpt_stride=ckpt_stride, compute_lm_loss=compute_lm_loss
        )
        return self.score_choices(st, choices_ids, eager_reference=eager_reference, ckpt_stride=ckpt_stride)


class IMMCoreV126Model(nn.Module):
    """~88k Core IMM-v126 Model (L_cab=1, H_cab=1) sharing the exact IMMUnifiedCabinetLayerV126."""

    def __init__(
        self,
        vocab_size: int = STRESS_VOCAB_SIZE,
        d_model: int = 64,
        h_cab: int = 1,
        l_cab: int = 1,
        ff_trunk: int = 156,
        ff_cab: int = 144,
        ff_kv: int = 32,
        k_stages: int = K_STAGES,
        k_cab: int = K_CAB,
        r_local: int = R_LOCAL,
        d_kv: int = D_KV,
        theta_q_init: float = 3.0,
        b_beta_init: float = 0.0,
        p_ring_drop: float = 0.5,
        gamma_prior: float = 0.3,
        lambda_eq: float = 0.30,
        damping: float = 0.02,
        ckpt_stride: int = 16,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.h_cab = int(h_cab)
        self.l_cab = int(l_cab)
        self.k_stages = int(k_stages)
        self.k_cab = int(k_cab)
        self.r_local = int(r_local)
        self.d_kv = int(d_kv)

        self.emb = nn.Embedding(int(vocab_size), self.d_model, padding_idx=STRESS_PAD)
        self.trunk = ShiftInvTrunkCoreV126(d_model=self.d_model, ff_dim=int(ff_trunk))
        self.reset_proj = nn.Linear(1, self.d_model, bias=False)
        self.layers = nn.ModuleList(
            [
                IMMUnifiedCabinetLayerV126(
                    d_model=self.d_model,
                    h_cab=self.h_cab,
                    ff_dim=int(ff_cab),
                    ff_kv=int(ff_kv),
                    k_stages=self.k_stages,
                    k_cab=self.k_cab,
                    r_local=self.r_local,
                    d_kv=self.d_kv,
                    theta_q_init=theta_q_init,
                    b_beta_init=b_beta_init,
                    p_ring_drop=p_ring_drop,
                    gamma_prior=gamma_prior,
                    lambda_eq=lambda_eq,
                    damping=damping,
                    ckpt_stride=ckpt_stride,
                )
                for _ in range(self.l_cab)
            ]
        )
        self.ln_out = nn.LayerNorm(self.d_model)
        self.readout = nn.Linear(self.d_model, N_STATES, bias=True)
        self.obs_readout = nn.Linear(D_STATE, N_STATES, bias=True)
        self.act_head = nn.Linear(D_STATE, N_OPS, bias=True)
        self.adv_state_head = nn.Linear(D_STATE, N_STATES, bias=True)
        self.adv_act_head = nn.Linear(D_STATE, N_OPS, bias=True)

        self._last_beta: torch.Tensor | None = None
        self._last_beta_mean: torch.Tensor = torch.zeros(())
        self._last_g_eff: torch.Tensor | None = None
        self._last_lam_slots: torch.Tensor | None = None
        self._last_v_seq: torch.Tensor | None = None
        self._last_u_seq: torch.Tensor | None = None

        _init_weights(self)
        with torch.no_grad():
            nn.init.xavier_uniform_(self.readout.weight)
            nn.init.xavier_uniform_(self.obs_readout.weight)
        for layer in self.layers:
            assert isinstance(layer, IMMUnifiedCabinetLayerV126)
            layer.post_init_layer()

    @torch.no_grad()
    def extract_beta_stats(
        self, stream_tokens: torch.Tensor, eager_reference: bool = False
    ) -> dict[str, torch.Tensor]:
        """Diagnostic-only helper returning beta_t and effective g = beta * r_kv across layers."""
        valid_blk = (stream_tokens != STRESS_PAD).any(dim=-1)
        h_cur = _encode_clauses_core(self.emb, self.trunk, stream_tokens) * valid_blk.unsqueeze(-1).to(
            dtype=self.emb.weight.dtype
        )
        betas: list[torch.Tensor] = []
        routes: list[torch.Tensor] = []
        gs: list[torch.Tensor] = []
        for layer in self.layers:
            assert isinstance(layer, IMMUnifiedCabinetLayerV126)
            h_cur, _ = layer(h_cur, valid_blk, init_state=None, eager_reference=eager_reference)
            assert layer._last_beta is not None and layer._last_r_kv is not None and layer._last_g_eff is not None
            betas.append(layer._last_beta)
            routes.append(layer._last_r_kv)
            gs.append(layer._last_g_eff)
        beta_layers = torch.stack(betas, dim=0)
        route_layers = torch.stack(routes, dim=0)
        g_layers = torch.stack(gs, dim=0)
        beta_heads = beta_layers.mean(dim=0)
        route_heads = route_layers.mean(dim=0)
        g_heads = g_layers.mean(dim=0)
        return {
            "beta": beta_heads.mean(dim=1),
            "beta_heads": beta_heads,
            "beta_by_layer": beta_layers,
            "r_kv": route_heads.mean(dim=1),
            "r_kv_heads": route_heads,
            "g_eff": g_heads.mean(dim=(1, 3)),
            "g_eff_sum": g_heads.sum(dim=-1).mean(dim=1),
            "g_eff_heads": g_heads,
            "g_eff_by_layer": g_layers,
            "valid_blk": valid_blk,
        }

    def forward_stream(
        self,
        stream_tokens: torch.Tensor,
        reset_flag: torch.Tensor | None = None,
        eager_reference: bool = False,
        ckpt_stride: int | None = None,
        soft_routing: bool = False,
    ) -> torch.Tensor:
        del soft_routing
        valid_blk = (stream_tokens != STRESS_PAD).any(dim=-1)
        h_cur = _encode_clauses_core(self.emb, self.trunk, stream_tokens)
        if reset_flag is not None:
            h_cur = h_cur + self.reset_proj(reset_flag.to(dtype=h_cur.dtype).unsqueeze(-1))
        h_cur = h_cur * valid_blk.unsqueeze(-1).to(dtype=h_cur.dtype)

        beta_tot = h_cur.new_zeros(())
        for layer in self.layers:
            assert isinstance(layer, IMMUnifiedCabinetLayerV126)
            h_cur, _ = layer(
                h_cur, valid_blk, init_state=None, eager_reference=eager_reference, ckpt_stride=ckpt_stride
            )
            beta_tot = beta_tot + layer._last_beta_mean

        layer0 = self.layers[0]
        last_layer = self.layers[-1]
        assert isinstance(layer0, IMMUnifiedCabinetLayerV126) and isinstance(last_layer, IMMUnifiedCabinetLayerV126)
        assert layer0._last_v_seq is not None and layer0._last_u_seq is not None
        assert last_layer._last_beta is not None
        self._last_v_seq = layer0._last_v_seq[:, 0]
        self._last_u_seq = layer0._last_u_seq[:, 0]
        self._last_beta = last_layer._last_beta[:, 0].unsqueeze(-1)
        self._last_beta_mean = beta_tot / float(self.l_cab)
        self._last_g_eff = last_layer._last_g_eff
        self._last_lam_slots = last_layer._last_lam_slots
        return self.readout(self.ln_out(h_cur))


_CABINET_32D_SUBSTRINGS: tuple[str, ...] = (
    "base_skew",
    "w_base.",
    "torus_theta",
    "root_skew",
    "w_gate.",
    "w_erase.",
    "anchor_bank",
    "w_anchor.",
    "w_route.",
    "C_m",
    "P_km",
    "w_cluster.",
    "w_xattn_q",
    "w_xattn_k",
    "w_xattn_v",
    "gamma_attn",
    "theta_q",
    "phi_u",
    "phi_v",
    "w_phi_mix.",
    "psi_u",
    "psi_v",
    "w_psi_mix.",
    "drawer_keys",
    "log_temp",
    "w_write_key.",
    "w_read.",
    "kv_in.",
    "kv_mix.",
    "kv_ring.",
    "eta_crys",
)


def build_mup_optimizer_v126(
    model: nn.Module,
    lr_base: float,
    weight_decay: float = 0.01,
    beta_shared_power: float = 0.5,
) -> torch.optim.AdamW:
    """Build muP-compliant AdamW optimizer: 1/m_d for d_model matrices, lr_base for emb/norms/32D cabinets."""
    d_model = int(getattr(model, "d_model", 64))
    m_d = float(d_model) / 64.0
    lr_matrix = float(lr_base) / m_d
    lr_gate_shared = float(lr_base) / (m_d ** float(beta_shared_power))

    groups: dict[tuple[float, float], list[nn.Parameter]] = {}

    def _add(lr_v: float, wd_v: float, p: nn.Parameter) -> None:
        key = (float(lr_v), float(wd_v))
        if key not in groups:
            groups[key] = []
        groups[key].append(p)

    no_decay_tokens = ("bias", "ln", "theta_q", "gamma_attn", "eta_crys", "b_beta", "log_temp")
    gate_shared_tokens = ("w_beta_shared",)
    gate_head_tokens = ("w_beta_head", "b_beta")
    for pname, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_no_decay = any(tok in pname for tok in no_decay_tokens)
        wd_v = 0.0 if is_no_decay else float(weight_decay)

        if any(tok in pname for tok in gate_shared_tokens):
            _add(lr_gate_shared, wd_v, p)
        elif any(tok in pname for tok in gate_head_tokens):
            _add(float(lr_base), wd_v, p)
        elif pname == "emb.weight" or pname.endswith(".emb.weight"):
            _add(float(lr_base), wd_v, p)
        elif any(sub in pname for sub in _CABINET_32D_SUBSTRINGS):
            _add(float(lr_base), wd_v, p)
        elif pname.startswith("readout.") and int(getattr(model, "d_model", 64)) == 64:
            _add(float(lr_base), wd_v, p)
        elif p.dim() >= 2:
            _add(lr_matrix, wd_v, p)
        else:
            _add(float(lr_base), wd_v, p)

    param_groups = [
        {"params": ps, "lr": lr_v, "weight_decay": wd_v}
        for (lr_v, wd_v), ps in groups.items()
        if ps
    ]
    return torch.optim.AdamW(param_groups, lr=float(lr_base))


def assert_model_parity_v126(
    model: nn.Module,
    label: str,
    param_band: tuple[int, int] | None = None,
    d_ff_floor: int = 64,
    d_ff_kv_floor: int = 32,
) -> dict[str, int]:
    """Verify pos_emb == 0, d_ff >= d_ff_floor (and >= in_features), and active non_emb inside tier band."""
    for name, mod in model.named_modules():
        if "pos" in name and isinstance(mod, nn.Embedding):
            raise AssertionError(f"{label}: pos_emb forbidden ({name})")
        if hasattr(mod, "ff1") and hasattr(mod, "ff2"):
            ff1 = getattr(mod, "ff1")
            if isinstance(ff1, (nn.Linear, HeadLinear)):
                req = int(d_ff_kv_floor) if "kv" in name.lower() else int(d_ff_floor)
                bound = req if req > int(ff1.in_features) else int(ff1.in_features)
                if int(ff1.out_features) < bound:
                    raise AssertionError(f"{label}: {name}.ff1 out={ff1.out_features} < bound={bound}")
    bd = active_non_emb_params(model)
    if param_band is not None:
        lo, hi = int(param_band[0]), int(param_band[1])
        if not (lo <= bd["non_emb"] <= hi):
            raise AssertionError(f"{label}: non_emb={bd['non_emb']} outside [{lo}, {hi}]")
    return bd


def build_v126_model(
    arm_name: str,
    tier_name: str,
    gates: dict[str, Any],
    device: torch.device | str = "cpu",
    task: str = "both",
    block_size_override: int | None = None,
    enforce_band: bool = True,
) -> nn.Module:
    """Instantiate a Stage 1.26 neural model for (arm_name, tier_name) and enforce parity."""
    enforce_strict_fp32()
    tcfg = gates["tiers"][tier_name]
    block_size = int(gates.get("block_size", 16) if block_size_override is None else block_size_override)
    ckpt_stride = int(gates.get("ckpt_stride", 16))
    k_stages = int(gates.get("k_stages", K_STAGES))
    k_cab = int(gates.get("k_cab", K_CAB))
    r_local = int(gates.get("r_local", R_LOCAL))
    d_kv = int(gates.get("d_kv", D_KV))
    ff_kv = int(gates.get("ff_kv", 32))
    gamma_prior = float(gates.get("gamma_prior", 0.3))
    lambda_eq = float(gates.get("lambda_eq", 0.30))
    damping = float(gates.get("damping", 0.02))
    theta_q_init = float(gates.get("theta_q_init", 3.0))
    b_beta_init = float(gates.get("b_beta_init", 0.0))
    p_ring_drop = float(gates.get("p_ring_drop", 0.5))

    if tier_name == "Core_88k":
        core_vocab = int(gates.get("core_vocab_size", STRESS_VOCAB_SIZE))
        if arm_name == "IMM-v126-Core":
            l_cab_core = int(tcfg.get("L_cab", gates.get("L_cab_core", 1)))
            mod: nn.Module = IMMCoreV126Model(
                vocab_size=core_vocab,
                d_model=int(tcfg["d_model"]),
                h_cab=int(tcfg["H_cab"]),
                l_cab=l_cab_core,
                ff_trunk=int(tcfg["ff_trunk"]),
                ff_cab=int(tcfg["ff_cab"]),
                ff_kv=ff_kv,
                k_stages=k_stages,
                k_cab=k_cab,
                r_local=r_local,
                d_kv=d_kv,
                theta_q_init=theta_q_init,
                b_beta_init=b_beta_init,
                p_ring_drop=p_ring_drop,
                gamma_prior=gamma_prior,
                lambda_eq=lambda_eq,
                damping=damping,
                ckpt_stride=ckpt_stride,
            )
        else:
            from imm_v1_26_unify.baselines_1_26 import build_core_baseline_v126

            mod = build_core_baseline_v126(arm_name, gates)
    else:
        from imm_v1_26_unify.baselines_1_26 import (
            CausalTFRoPEFairV126,
            GatedDeltaNetFairV126,
            IMMControlV123,
        )

        vocab_size = int(gates.get("vocab_size", VOCAB_SIZE))
        d_model = int(tcfg["d_model"])
        n_head = int(tcfg["n_head"])
        h_cab = int(tcfg["H_cab"])
        ff_stem = int(tcfg["ff_stem"])
        use_lm = bool(gates.get("use_lm_aux", False))

        if arm_name == "IMM-v126":
            mod = IMMUnifiedV126Model(
                d_model=d_model,
                h_cab=h_cab,
                l_cab=int(tcfg.get("L_cab", gates.get("L_cab", 2))),
                ff_stem=ff_stem,
                ff_cab=int(tcfg["ff_cab"]),
                ff_kv=ff_kv,
                vocab_size=vocab_size,
                block_size=block_size,
                k_stages=k_stages,
                k_cab=k_cab,
                r_local=r_local,
                d_kv=d_kv,
                theta_q_init=theta_q_init,
                b_beta_init=b_beta_init,
                p_ring_drop=p_ring_drop,
                gamma_prior=gamma_prior,
                lambda_eq=lambda_eq,
                damping=damping,
                ckpt_stride=ckpt_stride,
                task=task,
            )
        elif arm_name == "IMM-v123-Control":
            ctrl_bs = int(gates.get("control_block_size", 32) if block_size_override is None else block_size_override)
            mod = IMMControlV123(
                d_model=d_model,
                h_cab=int(tcfg.get("H_cab_ctrl", 1)),
                n_trunk_layers=int(tcfg["n_trunk_ctrl"]),
                ff_stem=ff_stem,
                ff_trunk=int(tcfg["ff_trunk_ctrl"]),
                ff_head=int(tcfg["ff_head_ctrl"]),
                ff_kv=int(tcfg["ff_kv_ctrl"]),
                vocab_size=vocab_size,
                block_size=ctrl_bs,
                k_stages=k_stages,
                k_cab=k_cab,
                gamma_prior=gamma_prior,
                lambda_eq=lambda_eq,
                damping=damping,
                ckpt_stride=ckpt_stride,
                task=task,
            )
        elif arm_name == "GatedDeltaNet-Fair":
            mod = GatedDeltaNetFairV126(
                d_model=d_model,
                n_head=n_head,
                n_layers=int(tcfg["n_seq"]),
                ff_stem=ff_stem,
                ff_dn=int(tcfg["ff_dn"]),
                vocab_size=vocab_size,
                block_size=block_size,
                ckpt_stride=ckpt_stride,
                task=task,
                use_lm_aux=use_lm,
            )
        elif arm_name == "CausalTF-RoPE-Fair":
            mod = CausalTFRoPEFairV126(
                d_model=d_model,
                n_head=n_head,
                n_layers=int(tcfg["n_seq"]),
                ff_stem=ff_stem,
                ff_tf=int(tcfg["ff_tf"]),
                vocab_size=vocab_size,
                block_size=block_size,
                task=task,
                use_lm_aux=use_lm,
            )
        else:
            raise ValueError(f"Unknown 1.26 neural arm: {arm_name}")

    band = tuple(tcfg["band"]) if enforce_band else None
    assert_model_parity_v126(
        mod,
        f"{tier_name}/{arm_name}/{task}",
        band,
        int(gates.get("min_d_ff", 64)),
        int(gates.get("min_d_ff_kv", 32)),
    )
    return mod.to(device)


__all__ = [
    "D_KV",
    "D_STATE",
    "HAS_V126_KERNEL",
    "K_CAB",
    "K_STAGES",
    "R_LOCAL",
    "ClauseRespectingLocalBlockStemMS",
    "HeadLayerNorm",
    "HeadLinear",
    "IMMCoreV126Model",
    "IMMUnifiedCabinetLayerV126",
    "IMMUnifiedV126Model",
    "MicroRingHeadBlockV126",
    "ShiftInvTrunkCoreV126",
    "assert_model_parity_v126",
    "build_mup_optimizer_v126",
    "build_v126_model",
    "compute_o1_state_bytes_v126",
    "enforce_strict_fp32",
]
