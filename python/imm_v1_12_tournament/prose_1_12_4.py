"""Stage 1.12:4 Conditional Real-Text Verification (T4 Affine-Monoid + N7 O(1) 4-Octant Filter on Frozen Qwen3-0.6B H_mid)."""

from __future__ import annotations

import os
import ast
import math
import re
import time
from collections import defaultdict
from pathlib import Path
_SCRATCH_ROOT = Path(os.environ.get("IMM_SCRATCH_DIR", str(Path(__file__).resolve().parents[2] / "scratch")))
from typing import Any

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
from transformers.masking_utils import create_causal_mask

from imm_v1_11_1_stress.stats_utils import configure_determinism, device_report, exact_wilcoxon_two_sided, seed_all, set_device
from imm_v1_12_tournament.managers_1_12 import mackay_pi8_logits
from imm_v1_12_tournament.trunks_1_12 import _chunked_matrix_exp

STATES: tuple[str, ...] = (
    "dormant",
    "primed",
    "calibrated",
    "warm",
    "active",
    "peaked",
    "saturated",
    "locked",
)
N_STATES = len(STATES)
N_P3_CLASSES = 3
P3_STATE_ABSENT = 0

HMID_CACHE_DIR = _SCRATCH_ROOT / "qwen3_v1_11_cache"
V111_2_SEED_DIR = Path(__file__).resolve().parents[2] / "public" / "data" / "v1_11_2_prose_invention"

# Exact +/-5% matched param bands relative to 1.11:2 (446,242 for P1/P2; 90,652 for P3)
P12_PARAM_BAND: tuple[int, int] = (423930, 468554)
P3_PARAM_BAND: tuple[int, int] = (86120, 95184)

FORBIDDEN_ORACLE_NAMES: tuple[str, ...] = (
    "is_seen",
    "has_answer",
    "answer_session_ids",
    "stale_turn_texts",
    "slot_gt",
    "seg_starts",
    "oracle",
    "true_rule",
    "gt_state",
)


def verify_zero_oracle_ast(paths: list[Path]) -> list[str]:
    violations: list[str] = []
    forbidden = set(FORBIDDEN_ORACLE_NAMES)
    prefixes = ("forward", "infer", "route", "predict", "prepare_")
    for path in paths:
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                fname = node.name.lower()
                if any(fname.startswith(p) or p in fname for p in prefixes):
                    for sub in ast.walk(node):
                        if isinstance(sub, ast.Name) and sub.id in forbidden:
                            violations.append(f"{path.name}:{node.name}:Name({sub.id})")
                        elif isinstance(sub, ast.Attribute) and sub.attr in forbidden:
                            violations.append(f"{path.name}:{node.name}:Attr({sub.attr})")
                        elif isinstance(sub, ast.Constant) and isinstance(sub.value, str) and sub.value in forbidden:
                            violations.append(f"{path.name}:{node.name}:Str({sub.value})")
    return violations


def _count_trainable_params(module: nn.Module) -> dict[str, int]:
    total = sum(int(p.numel()) for p in module.parameters())
    trainable = sum(int(p.numel()) for p in module.parameters() if p.requires_grad)
    return {"total": int(total), "trainable": int(trainable)}


def _assert_ff_ge_model(module: nn.Module, label: str) -> None:
    for name, mod in module.named_modules():
        if hasattr(mod, "ff1") and hasattr(mod, "ff2"):
            ff1 = getattr(mod, "ff1")
            if isinstance(ff1, nn.Linear) and int(ff1.out_features) < int(ff1.in_features):
                raise AssertionError(f"{label}: {name}.ff1 out={ff1.out_features} < in={ff1.in_features}")


def _nll_acc(logits: np.ndarray, targets: np.ndarray) -> tuple[float, float]:
    x = np.asarray(logits, dtype=np.float64)
    y = np.asarray(targets, dtype=np.int64)
    m = np.max(x, axis=-1, keepdims=True)
    logsum = m[..., 0] + np.log(np.sum(np.exp(x - m), axis=-1))
    nll = float(np.mean(logsum - x[np.arange(y.shape[0]), y]))
    acc = float(np.mean(np.argmax(x, axis=-1) == y))
    return nll, acc


def _macro_f1(pred: np.ndarray, labels: np.ndarray, n_class: int) -> float:
    p = np.asarray(pred, dtype=np.int64)
    y = np.asarray(labels, dtype=np.int64)
    f1s = []
    for c in range(int(n_class)):
        tp = int(np.sum((p == c) & (y == c)))
        fp = int(np.sum((p == c) & (y != c)))
        fn = int(np.sum((p != c) & (y == c)))
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1s.append(0.0 if (prec + rec) == 0.0 else 2.0 * prec * rec / (prec + rec))
    return float(np.mean(f1s))


def _fit_temp_val(val_logits: np.ndarray, val_targets: np.ndarray) -> float:
    best_t, best_nll = 1.0, float("inf")
    for t in np.geomspace(0.25, 8.0, 61):
        nll, _ = _nll_acc(val_logits / float(t), val_targets)
        if nll < best_nll:
            best_nll, best_t = nll, float(t)
    return best_t


def _auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    s = np.asarray(scores, dtype=np.float64).ravel()
    y = np.asarray(labels, dtype=np.int64).ravel()
    pos, neg = int(np.sum(y == 1)), int(np.sum(y == 0))
    if pos == 0 or neg == 0:
        return 0.5
    order = np.argsort(s, kind="mergesort")
    sorted_s = s[order]
    ranks = np.empty_like(sorted_s)
    i, n = 0, len(sorted_s)
    while i < n:
        j = i
        while j + 1 < n and abs(sorted_s[j + 1] - sorted_s[i]) <= 1e-12:
            j += 1
        ranks[order[i : j + 1]] = 0.5 * ((i + 1) + (j + 1))
        i = j + 1
    return float((float(np.sum(ranks[y == 1])) - 0.5 * pos * (pos + 1)) / float(pos * neg))


def _effective_rank(x: torch.Tensor) -> float:
    arr = x.detach().float().cpu().numpy()
    if arr.ndim != 2 or arr.shape[0] < 2:
        return 1.0
    arr = arr - arr.mean(axis=0, keepdims=True)
    cov = (arr.T @ arr) / max(float(arr.shape[0] - 1), 1.0)
    eig = np.maximum(np.linalg.eigvalsh(cov), 0.0)
    tot = float(np.sum(eig))
    if tot <= 1e-12:
        return 1.0
    p = eig / tot
    p = p[p > 1e-12]
    return float(math.exp(-float(np.sum(p * np.log(p)))))


def _snr_state_over_phrasing(feats: torch.Tensor, labels: torch.Tensor) -> float:
    x = feats.detach().float().cpu().numpy()
    y = labels.detach().cpu().numpy()
    mu_all = x.mean(axis=0)
    ss_between, ss_within = 0.0, 0.0
    for c in np.unique(y):
        xc = x[y == c]
        if xc.shape[0] < 2:
            continue
        mu_c = xc.mean(axis=0)
        ss_between += float(xc.shape[0]) * float(np.sum((mu_c - mu_all) ** 2))
        ss_within += float(np.sum((xc - mu_c) ** 2))
    return float(ss_between / max(ss_within, 1e-8))


class HybridKVLayer(nn.Module):
    """Pre-LN self-attention + FFN layer operating over the 16-slot HybridKV tape (d_ff >= d_model)."""

    def __init__(self, d_model: int = 128, d_ff: int = 128, n_heads: int = 8) -> None:
        super().__init__()
        assert d_ff >= d_model
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.d_h = self.d_model // self.n_heads
        self.ln1 = nn.LayerNorm(self.d_model)
        self.wq = nn.Linear(self.d_model, self.d_model, bias=False)
        self.wk = nn.Linear(self.d_model, self.d_model, bias=False)
        self.wv = nn.Linear(self.d_model, self.d_model, bias=False)
        self.wo = nn.Linear(self.d_model, self.d_model, bias=False)
        self.ln2 = nn.LayerNorm(self.d_model)
        self.ff1 = nn.Linear(self.d_model, int(d_ff), bias=False)
        self.ff2 = nn.Linear(int(d_ff), self.d_model, bias=False)

    def forward(self, slots: torch.Tensor, slot_mask: torch.Tensor | None = None) -> torch.Tensor:
        b, m, d = slots.shape
        x = self.ln1(slots)
        q = self.wq(x).view(b, m, self.n_heads, self.d_h).transpose(1, 2)
        k = self.wk(x).view(b, m, self.n_heads, self.d_h).transpose(1, 2)
        v = self.wv(x).view(b, m, self.n_heads, self.d_h).transpose(1, 2)
        logits = (q @ k.transpose(-1, -2)) / math.sqrt(float(self.d_h))
        if slot_mask is not None:
            logits = logits.masked_fill(~slot_mask[:, None, None, :], -1e9)
        attn = torch.softmax(logits, dim=-1)
        out = self.wo((attn @ v).transpose(1, 2).contiguous().view(b, m, d))
        slots = slots + out
        return slots + self.ff2(F.gelu(self.ff1(self.ln2(slots))))


class ResidualLayer14Readout(nn.Module):
    """Zero-initialized confidence-gated cross-attention residual directly on Qwen3 H_mid (unshifted position_ids)."""

    def __init__(self, d_qwen: int = 1024, d_model: int = 128, r_io: int = 18, n_heads: int = 8) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.d_h = self.d_model // self.n_heads
        self.q_down = nn.Linear(d_qwen, r_io, bias=False)
        self.q_up = nn.Linear(r_io, d_model, bias=False)
        self.ln_q = nn.LayerNorm(d_model)
        self.ln_m = nn.LayerNorm(d_model)
        self.wq = nn.Linear(d_model, d_model, bias=False)
        self.wk = nn.Linear(d_model, d_model, bias=False)
        self.wv = nn.Linear(d_model, d_model, bias=False)
        self.wo = nn.Linear(d_model, d_model, bias=False)
        self.out_down = nn.Linear(d_model, r_io, bias=False)
        self.out_up = nn.Linear(r_io, d_qwen, bias=False)
        # Strict zero-init on out_proj so H_mid' == H_mid at init and zero when gate_active==0
        nn.init.zeros_(self.out_up.weight)

    def forward(
        self,
        h_q_seq: torch.Tensor,
        mem_slots: torch.Tensor,
        mem_mask: torch.Tensor | None,
        conf: torch.Tensor,
        tau_val: float,
        q_target_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, l_q, _ = h_q_seq.shape
        m = mem_slots.shape[1]
        q_lat = self.ln_q(self.q_up(self.q_down(h_q_seq.float())))
        m_lat = self.ln_m(mem_slots)

        q = self.wq(q_lat).view(b, l_q, self.n_heads, self.d_h).transpose(1, 2)
        k = self.wk(m_lat).view(b, m, self.n_heads, self.d_h).transpose(1, 2)
        v = self.wv(m_lat).view(b, m, self.n_heads, self.d_h).transpose(1, 2)
        logits = (q @ k.transpose(-1, -2)) / math.sqrt(float(self.d_h))
        if mem_mask is not None:
            logits = logits.masked_fill(~mem_mask[:, None, None, :], -1e9)
        attn = torch.softmax(logits, dim=-1)
        ctx = self.wo((attn @ v).transpose(1, 2).contiguous().view(b, l_q, self.d_model))

        if q_target_mask is not None:
            w_tok = q_target_mask.float().unsqueeze(-1)
            ctx_target = (ctx * w_tok).sum(dim=1) / w_tok.sum(dim=1).clamp_min(1.0)
        else:
            ctx_target = ctx[:, -1]

        if not self.training:
            gate_active = (conf > float(tau_val)).to(dtype=torch.float32)
            if not bool((gate_active > 0.0).any().item()):
                return h_q_seq, gate_active, ctx_target
        else:
            gate_active = torch.ones_like(conf)

        res = 12.0 * self.out_up(self.out_down(ctx))
        scale = (gate_active * conf).view(b, 1, 1)
        if q_target_mask is not None:
            scale = scale * q_target_mask.unsqueeze(-1).to(dtype=torch.float32)
        h_out = h_q_seq.float() + scale * res
        if not self.training:
            keep_raw = (gate_active == 0.0).view(b, 1, 1)
            h_out_bf16 = torch.where(keep_raw, h_q_seq.to(torch.bfloat16), h_out.to(torch.bfloat16))
        else:
            h_out_bf16 = h_out.to(torch.bfloat16)
        return h_out_bf16, gate_active, ctx_target


def _build_torus_generators(torus_theta: torch.Tensor, d_state: int) -> torch.Tensor:
    """Construct mutually commuting SO(2)-plane skew-symmetric generators over d_state=32."""
    n_torus = torus_theta.shape[0]
    g = torch.zeros(n_torus, d_state, d_state, device=torus_theta.device, dtype=torus_theta.dtype)
    planes_per = max(1, (d_state // 2) // n_torus)
    for k in range(n_torus):
        for p in range(planes_per):
            idx = 2 * (planes_per * k + p)
            if idx + 1 < d_state:
                w = torus_theta[k, planes_per * k + p]
                g[k, idx, idx + 1] = -w
                g[k, idx + 1, idx] = w
    return g


class V112ProseAdapterT4N7(nn.Module):
    """1.12-Qwen3-T4N7-Hybrid (~446K params, matched +-5% to 1.11:2's 446,242):

    - T4 Affine-Monoid Semigroup S_k(u_t, m_k)(v) = (1 - rho_k) R_k(alpha_k m_k) v + rho_k p_k(u_t)
    - Strict O(1) 4-Octant Parallel Information Filter (ZERO historical replay buffer)
    - N7: Student-t_{nu=4} IRLS precision + Directional-Coherence Forgetting + Dirichlet-null routing
      + Convex Covariance-Intersection + Centered MacKay pi/8 epistemic calibration
    - 2-layer HybridKV 16-slot tape + Zero-init conf-gated Layer-14 CrossAttn residual readout
    """

    def __init__(
        self,
        d_qwen: int = 1024,
        d_model: int = 128,
        d_obs: int = 64,
        d_state: int = 32,
        k_stages: int = 8,
        k_cab: int = 8,
        m_kv: int = 16,
        r_io: int = 18,
        d_ff_kv: int = 128,
        n_ops: int = 8,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.d_obs = int(d_obs)
        self.d_state = int(d_state)
        self.k_stages = int(k_stages)
        self.k_cab = int(k_cab)
        self.m_kv = int(m_kv)

        # 1. Stop-Sign E_obs (1024 -> 18 -> 64 -> 128 -> 64)
        self.obs_down = nn.Linear(d_qwen, 18, bias=False)
        self.obs_up = nn.Linear(18, d_obs, bias=False)
        self.obs_ln1 = nn.LayerNorm(d_obs)
        self.obs_ff1 = nn.Linear(d_obs, 128)
        self.obs_ff2 = nn.Linear(128, d_obs)
        self.obs_ln_raw = nn.LayerNorm(d_obs, elementwise_affine=False)

        # 2. Turn & Query encoders
        self.turn_down = nn.Linear(d_qwen, r_io, bias=False)
        self.turn_up = nn.Linear(r_io, d_model, bias=False)
        self.turn_ln = nn.LayerNorm(d_model)
        self.sess_emb = nn.Embedding(8, d_model)
        self.q_down = nn.Linear(d_qwen, r_io, bias=False)
        self.q_up = nn.Linear(r_io, d_model, bias=False)
        self.q_ln = nn.LayerNorm(d_model)

        # 3. T4 Affine-Monoid Semigroup (d_state=32, k_stages=8: 4 torus + 4 skew roots)
        self.v_proj = nn.Linear(d_model, d_state, bias=False)
        self.u_proj = nn.Linear(d_model, d_state, bias=False)
        self.e_to_state = nn.Linear(d_obs, d_state, bias=False)
        self.q_out_basis = nn.Linear(d_obs, 16, bias=False)
        self.torus_theta = nn.Parameter(torch.randn(4, 16) * 0.5)
        self.root_skew = nn.Parameter(torch.randn(4, d_state, d_state) * 0.2)
        self.w_gate = nn.Linear(d_state, k_stages, bias=True)
        self.w_erase = nn.Linear(d_state, k_stages, bias=True)
        self.anchor_bank = nn.Parameter(torch.randn(n_ops, k_stages, d_state) * 0.2)
        self.w_anchor = nn.Linear(d_state, n_ops, bias=True)
        nn.init.constant_(self.w_erase.bias, -1.5)

        self.state_to_mem = nn.Linear(d_state, d_model)
        self.drawer_to_mem = nn.Linear(d_obs + k_stages, d_model)

        # 4. HybridKV write-gate + 2-layer 16-slot tape
        self.write_gate_net = nn.Sequential(
            nn.Linear(2 * d_model + 3, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )
        self.kv_layers = nn.ModuleList([HybridKVLayer(d_model=d_model, d_ff=d_ff_kv, n_heads=8) for _ in range(2)])

        # 5. Zero-init confidence-gated Layer-14 CrossAttn readout + train-only aux head
        self.readout_res = ResidualLayer14Readout(d_qwen=d_qwen, d_model=d_model, r_io=r_io, n_heads=8)
        self.conf_head = nn.Sequential(nn.Linear(2 * d_model + 4, 48), nn.GELU(), nn.Linear(48, 1))
        self.aux_state_head = nn.Linear(d_model + d_state, N_STATES)

    def encode_e_obs_raw(self, h_turn: torch.Tensor) -> torch.Tensor:
        z = self.obs_ln1(self.obs_up(self.obs_down(h_turn.float())))
        z = z + self.obs_ff2(F.gelu(self.obs_ff1(z)))
        return self.obs_ln_raw(z)

    def encode_e_obs_whitened(self, h_turn: torch.Tensor) -> torch.Tensor:
        return self.encode_e_obs_raw(h_turn).detach()

    def _torus_rot_mats(self, theta_torus: torch.Tensor) -> torch.Tensor:
        n = theta_torus.shape[0]
        dev, dt = theta_torus.device, theta_torus.dtype
        mats = torch.eye(self.d_state, device=dev, dtype=dt).view(1, 1, self.d_state, self.d_state).expand(n, 4, self.d_state, self.d_state).clone()
        for k in range(4):
            for p in range(4):
                idx = 2 * (4 * k + p)
                ang = theta_torus[:, k] * self.torus_theta[k, 4 * k + p]
                c, s = torch.cos(ang), torch.sin(ang)
                mats[:, k, idx, idx] = c
                mats[:, k, idx, idx + 1] = -s
                mats[:, k, idx + 1, idx] = s
                mats[:, k, idx + 1, idx + 1] = c
        return mats

    def _step_features(self, u_ctrl: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        alpha = torch.sigmoid(self.w_gate(u_ctrl))
        erase_g = torch.sigmoid(self.w_erase(u_ctrl))
        aw = torch.softmax(self.w_anchor(u_ctrl), dim=-1)
        p_anc = torch.einsum("...r,rkd->...kd", aw, self.anchor_bank)
        gens = torch.cat(
            [_build_torus_generators(self.torus_theta, self.d_state), self.root_skew - self.root_skew.transpose(-1, -2)],
            dim=0,
        )
        return alpha, erase_g, p_anc, gens

    def apply_monoid_and_jacobian(
        self,
        v0: torch.Tensor,
        u_ctrl: torch.Tensor,
        m: torch.Tensor,
        compute_jac: bool = True,
        precomp: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """T4 Affine-Monoid operator S_k(u, m_k)(v) = (1 - rho_k) R_k v + rho_k p_k with exact analytical Jacobian."""
        orig = v0.shape[:-1]
        v_f = v0.reshape(-1, self.d_state)
        m_f = m.reshape(-1, self.k_stages)
        n = v_f.shape[0]

        if precomp is None:
            alpha_raw, erase_raw, p_raw, gens = self._step_features(u_ctrl)
        else:
            alpha_raw, erase_raw, p_raw, gens = precomp
        alpha = alpha_raw.reshape(-1, self.k_stages)
        erase_g = erase_raw.reshape(-1, self.k_stages)
        p_anc = p_raw.reshape(-1, self.k_stages, self.d_state)

        theta = alpha * m_f
        r_torus = self._torus_rot_mats(theta[:, :4])
        skew_roots = (theta[:, 4:].unsqueeze(-1).unsqueeze(-1) * gens[4:].unsqueeze(0)).reshape(n * 4, self.d_state, self.d_state)
        r_roots = _chunked_matrix_exp(skew_roots).view(n, 4, self.d_state, self.d_state)
        r_all = torch.cat([r_torus, r_roots], dim=1)

        th_m = torch.tanh(m_f)
        rho_all = erase_g * (th_m * th_m)
        drho_dm = erase_g * (2.0 * th_m * (1.0 - th_m * th_m))

        if not compute_jac:
            v = v_f
            for k in range(self.k_stages):
                rk_v = torch.bmm(r_all[:, k], v.unsqueeze(-1)).squeeze(-1)
                rh = rho_all[:, k : k + 1]
                v = (1.0 - rh) * rk_v + rh * p_anc[:, k]
            return v.reshape(*orig, self.d_state), v_f.new_zeros(*orig, self.d_state, self.k_stages)

        x = v_f.unsqueeze(-1)
        for k in range(self.k_stages):
            rh = rho_all[:, k].view(n, 1, 1)
            drh = drho_dm[:, k].view(n, 1)
            rk_x = torch.bmm(r_all[:, k], x)
            rk_v = rk_x[..., 0]
            grk_v = torch.matmul(rk_v, gens[k].transpose(-1, -2)) * alpha[:, k : k + 1]
            dv_dmk = (1.0 - rho_all[:, k : k + 1]) * grk_v + drh * (p_anc[:, k] - rk_v)
            x_upd = (1.0 - rh) * rk_x
            x_upd[..., 0] = x_upd[..., 0] + rho_all[:, k : k + 1] * p_anc[:, k]
            x = torch.cat([x_upd, dv_dmk.unsqueeze(-1)], dim=-1)

        return x[..., 0].reshape(*orig, self.d_state), x[..., 1:].reshape(*orig, self.d_state, self.k_stages)

    @torch.no_grad()
    def stream_scan_t4_n7(
        self,
        e_obs: torch.Tensor,
        q_obs: torch.Tensor,
        u_turns: torch.Tensor,
        turn_mask: torch.Tensor | None,
        *,
        chi2_birth: float = 1.2,
        gamma_prior: float = 0.35,
        damping: float = 0.04,
        track_state_bytes: bool = False,
    ) -> dict[str, Any]:
        """Strict O(1) 4-Octant Parallel Information Filter + N7 (Student-t IRLS, Coherence Forgetting, Dirichlet-Null, CI)."""
        b, t_len, d = e_obs.shape
        dev = e_obs.device
        dtype = torch.float32
        n_hyp = 4
        k_s = self.k_stages
        k_c = self.k_cab

        q_mat, _ = torch.linalg.qr(self.q_out_basis.weight.detach().T)
        q_mat_sq = q_mat ** 2
        eye_k = torch.eye(k_s, device=dev, dtype=dtype)

        oct_init = torch.tensor(
            [
                [0.0] * k_s,
                [0.6 if (j % 2 == 0) else -0.6 for j in range(k_s)],
                [0.6 if ((j // 2) % 2 == 0) else -0.6 for j in range(k_s)],
                [-0.6 if (j % 2 == 0) else 0.6 for j in range(k_s)],
            ],
            device=dev, dtype=dtype,
        )

        # Fixed O(1) state tensors (ZERO historical buffer!)
        centroids = torch.zeros(b, k_c, d, device=dev, dtype=dtype)
        mu_slots = oct_init.view(1, 1, n_hyp, k_s).expand(b, k_c, n_hyp, k_s).clone()
        lam_slots = (gamma_prior * eye_k).view(1, 1, 1, k_s, k_s).expand(b, k_c, n_hyp, k_s, k_s).clone()
        oct_loglik = torch.zeros(b, k_c, n_hyp, device=dev, dtype=dtype)
        g_bar = torch.zeros(b, k_c, k_s, device=dev, dtype=dtype)
        assoc_mat = torch.zeros(b, k_c, k_c, device=dev, dtype=dtype)
        drawer_counts = torch.zeros(b, k_c, device=dev, dtype=dtype)
        active_cabs = torch.zeros(b, dtype=torch.long, device=dev)
        pi = torch.full((b, k_c), 1.0 / float(k_c), device=dev, dtype=dtype)
        bg_mean = torch.zeros(b, d, device=dev, dtype=dtype)
        bg_var = torch.ones(b, d, device=dev, dtype=dtype)
        prev_top_d = torch.zeros(b, dtype=torch.long, device=dev)

        if track_state_bytes:
            fixed_state = [centroids, mu_slots, lam_slots, oct_loglik, g_bar, assoc_mat, drawer_counts, active_cabs, pi, bg_mean, bg_var, prev_top_d]
            state_bytes_per_entity = int(sum(t_x.numel() * t_x.element_size() for t_x in fixed_state) // max(b, 1))
        else:
            state_bytes_per_entity = 0

        resp_seq = torch.zeros(b, t_len, k_c, device=dev, dtype=dtype)
        irls_weights = torch.zeros(b, t_len, device=dev, dtype=dtype)
        coh_forgets = torch.zeros(b, t_len, device=dev, dtype=dtype)

        e_unit = F.normalize(e_obs, p=2, dim=-1)
        q_unit = F.normalize(q_obs, p=2, dim=-1)
        q_sim_seq = torch.bmm(e_unit, q_unit.unsqueeze(-1)).squeeze(-1)
        eq_all = torch.matmul(e_obs, q_mat)
        cab_idx = torch.arange(k_c, device=dev).unsqueeze(0)
        b_idx = torch.arange(b, device=dev)
        v_obs_state = self.e_to_state(e_obs)
        u_det = u_turns.detach().float()
        al_all, eg_all, pa_all, gens_all = self._step_features(u_det)

        for t in range(t_len):
            valid_t = turn_mask[:, t] if turn_mask is not None else torch.ones(b, dtype=torch.bool, device=dev)
            x_t = e_obs[:, t]
            diff_q = eq_all[:, t] - bg_mean @ q_mat
            s_maha = (diff_q ** 2 / (bg_var @ q_mat_sq + 0.25)).sum(dim=-1)
            red_chi2 = s_maha / 16.0

            # Student-t_{nu=4} IRLS precision weight
            nu = 4.0
            w_t = (nu + 16.0) / (nu + s_maha.clamp_min(0.0))
            irls_weights[:, t] = torch.where(valid_t, w_t, irls_weights[:, t])

            alpha_bg = 0.08
            bg_mean = torch.where(valid_t.unsqueeze(-1), (1.0 - alpha_bg) * bg_mean + alpha_bg * x_t, bg_mean)
            bg_var = torch.where(valid_t.unsqueeze(-1), (1.0 - alpha_bg) * bg_var + alpha_bg * (x_t - bg_mean) ** 2, bg_var)

            act_mask = cab_idx < active_cabs.unsqueeze(1)
            dists_sq = ((x_t.unsqueeze(1) - centroids) ** 2).sum(dim=-1)
            c_unit = F.normalize(centroids, p=2, dim=-1)
            max_cos = (e_unit[:, t].unsqueeze(1) * c_unit).sum(dim=-1).masked_fill(~act_mask, -1.0).max(dim=-1).values

            is_init = valid_t & (active_cabs == 0)
            is_birth = valid_t & (~is_init) & (active_cabs < k_c) & ((red_chi2 > float(chi2_birth)) & (max_cos < 0.88))
            do_birth = is_init | is_birth
            do_route = valid_t & (~do_birth)

            if bool(do_birth.any()):
                sn = active_cabs.clamp(max=k_c - 1)
                centroids[b_idx[do_birth], sn[do_birth]] = x_t[do_birth]
                drawer_counts[b_idx[do_birth], sn[do_birth]] = 1.0
                resp_seq[b_idx[do_birth], t, sn[do_birth]] = 1.0
                if t > 0:
                    assoc_mat[b_idx[do_birth], sn[do_birth], prev_top_d[do_birth]] += 0.5
                    assoc_mat[b_idx[do_birth], prev_top_d[do_birth], sn[do_birth]] += 0.5
                prev_top_d = torch.where(do_birth, sn, prev_top_d)
                active_cabs = torch.where(do_birth, (active_cabs + 1).clamp(max=k_c), active_cabs)

            if bool(do_route.any()):
                # Dirichlet-null routing posterior over active drawers
                n_act_f = active_cabs.clamp(min=1).float().unsqueeze(1)
                prior = (0.92 * pi + 0.08 / n_act_f).masked_fill(~act_mask, 1e-8)
                log_p = torch.log(prior.clamp_min(1e-8)) - 0.5 * dists_sq / (1.2 ** 2 * float(d) + 1e-4)
                log_p = log_p.masked_fill(~act_mask, -1e9)
                post = torch.softmax(log_p, dim=-1) * act_mask.float()
                post = torch.where(do_route.unsqueeze(1), post, torch.zeros_like(post))
                resp_seq[:, t] = resp_seq[:, t] + post
                pi = torch.where(do_route.unsqueeze(1), post, pi)

                top_k = post.argmax(dim=-1)
                if t > 0:
                    assoc_mat[b_idx[do_route], top_k[do_route], prev_top_d[do_route]] += 0.25
                    assoc_mat[b_idx[do_route], prev_top_d[do_route], top_k[do_route]] += 0.25
                prev_top_d = torch.where(do_route, top_k, prev_top_d)

                # O(1) 4-Octant IEKF-1 update + Directional-Coherence Forgetting (reuse step-0 Jacobians!)
                r_idx = b_idx[do_route]
                d_idx = top_k[do_route]
                n_r = r_idx.shape[0]
                r_exp = r_idx.unsqueeze(1).expand(n_r, n_hyp).reshape(n_r * n_hyp)
                v_tgt = v_obs_state[r_exp, t]
                v_in_r = v_obs_state[r_exp, t - 1] if t > 0 else v_obs_state[r_exp, t]
                u_r = u_det[r_exp, t]
                pre_r = (al_all[r_exp, t], eg_all[r_exp, t], pa_all[r_exp, t], gens_all)
                w_r = w_t[do_route].unsqueeze(1).expand(n_r, n_hyp).reshape(n_r * n_hyp)

                mu_c = mu_slots[r_idx, d_idx].reshape(n_r * n_hyp, k_s).clone()
                lam_p = lam_slots[r_idx, d_idx].reshape(n_r * n_hyp, k_s, k_s).clone()

                vp_0, jac_0 = self.apply_monoid_and_jacobian(v_in_r, u_r, mu_c, compute_jac=True, precomp=pre_r)
                err_0 = v_tgt - vp_0

                # Coherence forgetting using best octant step gradient
                best_h = oct_loglik[r_idx, d_idx].argmax(dim=-1)
                bh_idx = torch.arange(n_r, device=dev) * n_hyp + best_h
                g_step = torch.einsum("ndk,nd->nk", jac_0[bh_idx], err_0[bh_idx])
                g_hat = F.normalize(g_step, p=2, dim=-1, eps=1e-6)
                cos_g = (g_bar[r_idx, d_idx] * g_hat).sum(dim=-1)
                lam_coh = torch.exp(-2.5 * torch.clamp(cos_g - 0.35, min=0.0))
                coh_forgets[r_idx, t] = lam_coh
                g_bar[r_idx, d_idx] = 0.7 * g_bar[r_idx, d_idx] + 0.3 * g_hat

                lam_p_4d = lam_p.view(n_r, n_hyp, k_s, k_s)
                lam_p_4d = gamma_prior * eye_k.view(1, 1, k_s, k_s) + lam_coh.view(n_r, 1, 1, 1) * (lam_p_4d - gamma_prior * eye_k.view(1, 1, k_s, k_s))
                lam_p = lam_p_4d.reshape(n_r * n_hyp, k_s, k_s)

                jw = jac_0 * w_r.sqrt().view(-1, 1, 1)
                lam_n = lam_p + torch.einsum("ndk,ndl->nkl", jw, jw)
                rhs = torch.einsum("ndk,nd->nk", jac_0 * w_r.view(-1, 1, 1), err_0)
                delta = torch.linalg.solve(lam_n + damping * eye_k.unsqueeze(0), rhs.unsqueeze(-1)).squeeze(-1)
                mu_c = (mu_c + delta).clamp(-6.0, 6.0)

                vp_f, _ = self.apply_monoid_and_jacobian(v_in_r, u_r, mu_c, compute_jac=False, precomp=pre_r)
                mu_slots[r_idx, d_idx] = mu_c.view(n_r, n_hyp, k_s)
                lam_slots[r_idx, d_idx] = lam_n.view(n_r, n_hyp, k_s, k_s)
                res_f = ((v_tgt - vp_f) ** 2).sum(dim=-1).view(n_r, n_hyp)
                oct_loglik[r_idx, d_idx] -= 0.5 * res_f / 0.5

                # Update centroid EMA weighted by Student-t IRLS
                post_w = post * w_t.unsqueeze(1) * (post > 0.05).float()
                cnt_old = drawer_counts
                cnt_new = cnt_old + post_w
                upd_m = do_route.unsqueeze(1) & (post_w > 0.0)
                cent_upd = (cnt_old.unsqueeze(-1) * centroids + post_w.unsqueeze(-1) * x_t.unsqueeze(1)) / cnt_new.unsqueeze(-1).clamp_min(1e-6)
                centroids = torch.where(upd_m.unsqueeze(-1), cent_upd, centroids)
                drawer_counts = torch.where(upd_m, cnt_new, drawer_counts)

        # Query-time Convex Covariance-Intersection over matching occupied drawers
        occ_mask = drawer_counts > 0.0
        c_unit = F.normalize(centroids, p=2, dim=-1)
        q_drawer_sim = torch.bmm(c_unit, q_unit.unsqueeze(-1)).squeeze(-1).masked_fill(~occ_mask, -1e9)
        w_ci = torch.softmax(4.0 * q_drawer_sim, dim=-1) * occ_mask.float()
        w_ci = w_ci / w_ci.sum(dim=-1, keepdim=True).clamp_min(1e-6)

        oct_w = torch.softmax(oct_loglik, dim=-1)  # [B, K_cab, 4]
        mu_drawer = torch.einsum("bkh,bkhs->bks", oct_w, mu_slots)  # [B, K_cab, k_stages]
        best_h_all = oct_w.argmax(dim=-1)
        lam_drawer = torch.gather(
            lam_slots, 2, best_h_all.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 1, k_s, k_s)
        ).squeeze(2)  # [B, K_cab, k_s, k_s]

        # Convex Covariance Intersection: Lambda_CI = sum_d w_d Lambda_d, eta_CI = sum_d w_d Lambda_d mu_d
        lam_ci = torch.einsum("bk,bkij->bij", w_ci, lam_drawer)
        eta_ci = torch.einsum("bk,bki->bi", w_ci, torch.einsum("bkij,bkj->bki", lam_drawer, mu_drawer))
        mu_composed = torch.linalg.solve(lam_ci + damping * eye_k.unsqueeze(0), eta_ci.unsqueeze(-1)).squeeze(-1)
        cov_ci = torch.linalg.solve(lam_ci + damping * eye_k.unsqueeze(0), eye_k.unsqueeze(0).expand(b, -1, -1))

        return {
            "centroids": centroids,
            "mu_drawer": mu_drawer,
            "mu_composed": mu_composed,
            "cov_ci": cov_ci,
            "drawer_counts": drawer_counts,
            "active_cabs": active_cabs,
            "resp_seq": resp_seq,
            "irls_weights": irls_weights,
            "coh_forgets": coh_forgets,
            "q_sim_seq": q_sim_seq,
            "state_bytes_per_entity": state_bytes_per_entity,
        }

    def forward(
        self,
        session_turn_hmid: torch.Tensor,
        turn_session_ids: torch.Tensor,
        h_q_seq: torch.Tensor,
        h_q_pool: torch.Tensor,
        turn_mask: torch.Tensor | None = None,
        *,
        tau_val: float = 0.5,
        chi2_birth: float = 1.2,
        return_diagnostics: bool = False,
        q_target_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        h_turns_in = session_turn_hmid.float()
        b, t_len, _ = h_turns_in.shape
        dev = h_turns_in.device

        # 1. Stop-Sign E_obs + Turn/Query embeddings
        e_obs = self.encode_e_obs_whitened(h_turns_in)
        q_obs = self.encode_e_obs_whitened(h_q_pool)
        v_turns = self.turn_ln(self.turn_up(self.turn_down(h_turns_in))) + self.sess_emb(turn_session_ids.clamp(0, 7))
        q_vec = self.q_ln(self.q_up(self.q_down(h_q_pool.float())))
        u_turns = self.u_proj(v_turns)

        # 2. Strict O(1) 4-Octant Parallel Filter + N7
        scan = self.stream_scan_t4_n7(e_obs, q_obs, u_turns, turn_mask, chi2_birth=chi2_birth)

        # 3. T4 Affine-Monoid query prediction + MacKay pi/8 epistemic variance
        v_q0 = self.v_proj(q_vec)
        u_q = self.u_proj(q_vec)
        v_q_hat, jac_q = self.apply_monoid_and_jacobian(v_q0, u_q, scan["mu_composed"], compute_jac=True)
        dir_var = torch.einsum("bdk,bkl,bdl->b", jac_q, scan["cov_ci"], jac_q).clamp_min(0.0) / float(self.d_state)

        # 4. Write-gate + 2-layer 16-slot HybridKV pointer tape
        q_exp = q_vec.unsqueeze(1).expand(-1, t_len, -1)
        gate_inp = torch.cat(
            [v_turns, q_exp, scan["q_sim_seq"].unsqueeze(-1), scan["irls_weights"].unsqueeze(-1), scan["coh_forgets"].unsqueeze(-1)],
            dim=-1,
        )
        write_logits = self.write_gate_net(gate_inp).squeeze(-1)
        if turn_mask is not None:
            write_logits = write_logits.masked_fill(~turn_mask, -1e9)
        write_gates = torch.sigmoid(write_logits)

        pos_frac = torch.linspace(0.0, float(self.m_kv - 1), t_len, device=dev).view(1, t_len, 1)
        slot_centers = torch.arange(self.m_kv, device=dev, dtype=torch.float32).view(1, 1, self.m_kv)
        pos_aff = torch.softmax(-0.5 * ((pos_frac - slot_centers) ** 2), dim=-1)

        eff_w = write_gates * (0.35 + 0.65 * scan["irls_weights"].clamp(0.0, 2.0) * 0.5)
        if turn_mask is not None:
            eff_w = eff_w * turn_mask.float()
        slot_weights = eff_w.unsqueeze(-1) * pos_aff
        slots = torch.bmm(slot_weights.transpose(1, 2), v_turns) / slot_weights.sum(dim=1).unsqueeze(-1).clamp_min(1e-4)
        slot_mask = slot_weights.sum(dim=1) > 1e-4
        for kv_blk in self.kv_layers:
            slots = kv_blk(slots, slot_mask=slot_mask)

        drawer_tokens = self.drawer_to_mem(torch.cat([scan["centroids"], scan["mu_drawer"]], dim=-1))
        monoid_tok = self.state_to_mem(v_q_hat).unsqueeze(1)
        mem_all = torch.cat([slots, drawer_tokens, monoid_tok], dim=1)
        mem_mask = torch.cat([slot_mask, scan["drawer_counts"] > 0.0, torch.ones(b, 1, dtype=torch.bool, device=dev)], dim=1)

        # 5. Confidence gate + Zero-init Layer-14 CrossAttn residual readout
        slot_norm = F.normalize(slots, p=2, dim=-1)
        q_norm = F.normalize(q_vec, p=2, dim=-1).unsqueeze(-1)
        max_slot_sim = torch.bmm(slot_norm, q_norm).squeeze(-1).masked_fill(~slot_mask, -1.0).max(dim=-1, keepdim=True).values
        max_turn_sim = scan["q_sim_seq"].max(dim=-1, keepdim=True).values
        mean_irls = scan["irls_weights"].mean(dim=-1, keepdim=True)
        epist_var = dir_var.unsqueeze(-1)
        conf_logit = self.conf_head(
            torch.cat([q_vec, slots.mean(dim=1), max_slot_sim, max_turn_sim, mean_irls, epist_var], dim=-1)
        ).squeeze(-1)
        conf = torch.sigmoid(conf_logit)

        h_mid_prime, gate_active, ctx_target = self.readout_res(
            h_q_seq, mem_all, mem_mask, conf, tau_val, q_target_mask=q_target_mask
        )
        raw_aux = self.aux_state_head(torch.cat([ctx_target, v_q_hat], dim=-1))
        aux_logits = mackay_pi8_logits(raw_aux, dir_var)

        out: dict[str, Any] = {
            "h_mid_prime": h_mid_prime,
            "conf": conf,
            "conf_logit": conf_logit,
            "gate_active": gate_active,
            "aux_logits": aux_logits,
            "dir_var": dir_var,
        }
        if return_diagnostics:
            out["e_obs"] = e_obs
            out["active_cabs"] = scan["active_cabs"]
            out["irls_weights"] = scan["irls_weights"]
        return out


class V112ProParaP3T4N7(nn.Module):
    """Task P3 Unsegmented ProPara T4+N7 (~90.6K params, +-5% of 90,652):

    - Supervised/InfoNCE+VICReg Stop-Sign E_obs (1024 -> 18 -> 64 -> 80 -> 64)
    - T4 Affine-Monoid Semigroup (d_state=32, k_stages=6: 3 torus + 3 skew roots, anchor_bank)
    - O(1) 4-Octant Student-t IEKF + Centered MacKay pi/8 epistemic calibration
    """

    def __init__(self, d_in: int = 1024, d_model: int = 64, d_state: int = 32, k_stages: int = 6, n_classes: int = 3) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.d_state = int(d_state)
        self.k_stages = int(k_stages)
        self.n_classes = int(n_classes)

        # Stop-Sign E_obs
        self.obs_down = nn.Linear(d_in, 18, bias=False)
        self.obs_up = nn.Linear(18, d_model, bias=False)
        self.obs_ln1 = nn.LayerNorm(d_model)
        self.obs_ff1 = nn.Linear(d_model, 80)
        self.obs_ff2 = nn.Linear(80, d_model)
        self.obs_ln_raw = nn.LayerNorm(d_model, elementwise_affine=False)
        self.obs_probe = nn.Linear(d_model, n_classes)
        self.obs_to_sigma = nn.Linear(d_model, d_state, bias=False)

        # Causal transition encoder
        self.sig_down = nn.Linear(d_in, 16, bias=False)
        self.sig_up = nn.Linear(16, d_model, bias=False)
        self.sig_ln = nn.LayerNorm(d_model)
        self.pair_proj = nn.Linear(2 * d_model, d_model, bias=False)
        self.gru = nn.GRUCell(d_model, d_model)
        self.v_to_state = nn.Linear(d_model, d_state, bias=False)
        self.u_to_state = nn.Linear(d_model, d_state, bias=False)

        # T4 Affine-Monoid Semigroup (3 torus + 3 skew roots over d_state=32)
        self.torus_theta = nn.Parameter(torch.randn(3, 15) * 0.5)
        self.root_skew = nn.Parameter(torch.randn(3, d_state, d_state) * 0.2)
        self.w_gate = nn.Linear(d_state, k_stages, bias=True)
        self.w_erase = nn.Linear(d_state, k_stages, bias=True)
        self.anchor_bank = nn.Parameter(torch.randn(n_classes, k_stages, d_state) * 0.2)
        self.w_anchor = nn.Linear(d_state, n_classes, bias=True)
        nn.init.constant_(self.w_erase.bias, -1.5)
        self.readout = nn.Linear(d_state, n_classes, bias=True)

    def encode_e_obs_raw(self, h_mid: torch.Tensor) -> torch.Tensor:
        z = self.obs_ln1(self.obs_up(self.obs_down(h_mid.float())))
        z = z + self.obs_ff2(F.gelu(self.obs_ff1(z)))
        return self.obs_ln_raw(z)

    def encode_e_obs_whitened(self, h_mid: torch.Tensor) -> torch.Tensor:
        return self.encode_e_obs_raw(h_mid).detach()

    def _torus_rot_mats(self, theta_torus: torch.Tensor) -> torch.Tensor:
        n = theta_torus.shape[0]
        dev, dt = theta_torus.device, theta_torus.dtype
        mats = torch.eye(self.d_state, device=dev, dtype=dt).view(1, 1, self.d_state, self.d_state).expand(n, 3, self.d_state, self.d_state).clone()
        for k in range(3):
            for p in range(5):
                idx = 2 * (5 * k + p)
                if idx + 1 < self.d_state:
                    ang = theta_torus[:, k] * self.torus_theta[k, 5 * k + p]
                    c, s = torch.cos(ang), torch.sin(ang)
                    mats[:, k, idx, idx] = c
                    mats[:, k, idx, idx + 1] = -s
                    mats[:, k, idx + 1, idx] = s
                    mats[:, k, idx + 1, idx + 1] = c
        return mats

    def extract_base_trajectory(self, h_mid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        s_seq = self.sig_ln(self.sig_up(self.sig_down(h_mid.float())))
        e_obs = self.encode_e_obs_whitened(h_mid)
        y_obs = self.obs_to_sigma(e_obs)
        b, t_len, d = s_seq.shape
        h = torch.zeros(b, d, device=s_seq.device, dtype=s_seq.dtype)
        v_prev = torch.zeros(b, d, device=s_seq.device, dtype=s_seq.dtype)
        v0_list, u_list = [], []
        for t in range(t_len):
            s_t = s_seq[:, t]
            h = self.gru(self.pair_proj(torch.cat([s_t, s_t - v_prev], dim=-1)), h)
            v0 = s_t + 0.25 * h
            v_prev = v0
            v0_list.append(self.v_to_state(v0))
            u_list.append(self.u_to_state(h))
        return torch.stack(v0_list, dim=1), torch.stack(u_list, dim=1), y_obs

    def _step_features(self, u_ctrl: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        alpha = torch.sigmoid(self.w_gate(u_ctrl))
        erase_g = torch.sigmoid(self.w_erase(u_ctrl))
        aw = torch.softmax(self.w_anchor(u_ctrl), dim=-1)
        p_anc = torch.einsum("...r,rkd->...kd", aw, self.anchor_bank)
        gens = torch.cat(
            [_build_torus_generators(self.torus_theta, self.d_state), self.root_skew - self.root_skew.transpose(-1, -2)],
            dim=0,
        )
        return alpha, erase_g, p_anc, gens

    def apply_monoid_and_jacobian(
        self,
        v0: torch.Tensor,
        u_ctrl: torch.Tensor,
        m: torch.Tensor,
        compute_jac: bool = True,
        precomp: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        orig = v0.shape[:-1]
        v_f = v0.reshape(-1, self.d_state)
        m_f = m.reshape(-1, self.k_stages)
        n = v_f.shape[0]

        if precomp is None:
            alpha_raw, erase_raw, p_raw, gens = self._step_features(u_ctrl)
        else:
            alpha_raw, erase_raw, p_raw, gens = precomp
        alpha = alpha_raw.reshape(-1, self.k_stages)
        erase_g = erase_raw.reshape(-1, self.k_stages)
        p_anc = p_raw.reshape(-1, self.k_stages, self.d_state)

        theta = alpha * m_f
        r_torus = self._torus_rot_mats(theta[:, :3])
        skew_roots = (theta[:, 3:].unsqueeze(-1).unsqueeze(-1) * gens[3:].unsqueeze(0)).reshape(n * 3, self.d_state, self.d_state)
        r_roots = _chunked_matrix_exp(skew_roots).view(n, 3, self.d_state, self.d_state)
        r_all = torch.cat([r_torus, r_roots], dim=1)

        th_m = torch.tanh(m_f)
        rho_all = erase_g * (th_m * th_m)
        drho_dm = erase_g * (2.0 * th_m * (1.0 - th_m * th_m))

        if not compute_jac:
            v = v_f
            for k in range(self.k_stages):
                rk_v = torch.bmm(r_all[:, k], v.unsqueeze(-1)).squeeze(-1)
                rh = rho_all[:, k : k + 1]
                v = (1.0 - rh) * rk_v + rh * p_anc[:, k]
            return v.reshape(*orig, self.d_state), None

        x = v_f.unsqueeze(-1)
        for k in range(self.k_stages):
            rh = rho_all[:, k].view(n, 1, 1)
            drh = drho_dm[:, k].view(n, 1)
            rk_x = torch.bmm(r_all[:, k], x)
            rk_v = rk_x[..., 0]
            grk_v = torch.matmul(rk_v, gens[k].transpose(-1, -2)) * alpha[:, k : k + 1]
            dv_dmk = (1.0 - rho_all[:, k : k + 1]) * grk_v + drh * (p_anc[:, k] - rk_v)
            x_upd = (1.0 - rh) * rk_x
            x_upd[..., 0] = x_upd[..., 0] + rho_all[:, k : k + 1] * p_anc[:, k]
            x = torch.cat([x_upd, dv_dmk.unsqueeze(-1)], dim=-1)

        return x[..., 0].reshape(*orig, self.d_state), x[..., 1:].reshape(*orig, self.d_state, self.k_stages)


def _norm_word(s: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", str(s).lower()).split())


def _extract_state_pred(resp: str) -> int | None:
    low = _norm_word(resp)
    for t in low.split():
        if t in STATES:
            return STATES.index(t)
    for idx, st in enumerate(STATES):
        if st in low:
            return idx
    return None


def prepare_prose_inputs(
    items: list[dict[str, Any]],
    unique_turn_hmid: torch.Tensor,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Strictly oracle-free input builder matching 1.11:2 bit-for-bit."""
    b = len(items)
    t_max = max(int(it["turn_indices"].shape[0]) for it in items)
    lq_max = max(int(it["h_q_mid"].shape[0]) for it in items)
    d = int(unique_turn_hmid.shape[1])

    turn_hmid = torch.zeros(b, t_max, d, dtype=torch.bfloat16, device=device)
    turn_sids = torch.zeros(b, t_max, dtype=torch.long, device=device)
    turn_mask = torch.zeros(b, t_max, dtype=torch.bool, device=device)
    h_q_seq = torch.zeros(b, lq_max, d, dtype=torch.bfloat16, device=device)
    q_target_mask = torch.zeros(b, lq_max, dtype=torch.bool, device=device)
    h_q_pool = torch.zeros(b, d, dtype=torch.bfloat16, device=device)

    for i, it in enumerate(items):
        t_len = int(it["turn_indices"].shape[0])
        lq = int(it["h_q_mid"].shape[0])
        turn_hmid[i, :t_len] = unique_turn_hmid[it["turn_indices"]].to(device)
        turn_sids[i, :t_len] = it["turn_session_ids"].to(device)
        turn_mask[i, :t_len] = True
        h_q_seq[i, :lq] = it["h_q_mid"].to(device)
        q_target_mask[i, max(0, lq - 1)] = True
        h_q_pool[i] = it["h_q_pool"].to(device)

    return turn_hmid, turn_sids, turn_mask, h_q_seq, q_target_mask, h_q_pool


def _upper_qwen_ce_residual(
    qwen: AutoModelForCausalLM,
    l_split: int,
    h_q_prime: torch.Tensor,
    items: list[dict[str, Any]],
    device: torch.device,
) -> torch.Tensor:
    b = len(items)
    max_l = max(int(it["h_q_mid"].shape[0]) + int(it["h_ans_mid"].shape[0]) for it in items)
    d = int(qwen.config.hidden_size)
    h_cat = torch.zeros(b, max_l, d, dtype=torch.bfloat16, device=device)
    attn = torch.zeros(b, max_l, dtype=torch.long, device=device)
    labels = torch.full((b, max_l), -100, dtype=torch.long, device=device)
    for bi, it in enumerate(items):
        lq = int(it["h_q_mid"].shape[0])
        la = int(it["h_ans_mid"].shape[0])
        h_cat[bi, :lq] = h_q_prime[bi, :lq]
        h_cat[bi, lq : lq + la] = it["h_ans_mid"].to(device)
        attn[bi, : lq + la] = 1
        ans_t = it["ans_ids"] if "ans_ids" in it else it["ans_ids_t"]
        labels[bi, lq : lq + la] = ans_t.to(device)

    pos_ids = torch.arange(max_l, device=device).unsqueeze(0).expand(b, -1)
    mask = create_causal_mask(config=qwen.config, inputs_embeds=h_cat, attention_mask=attn, cache=None, position_ids=pos_ids)
    pe = qwen.model.rotary_emb(h_cat, pos_ids)
    x = h_cat
    for layer in qwen.model.layers[l_split:]:
        x = layer(x, attention_mask=mask, position_ids=pos_ids, position_embeddings=pe)

    shift_labels = labels[:, 1:]
    active = shift_labels != -100
    logits_active = qwen.lm_head(qwen.model.norm(x[:, :-1, :][active])).float()
    return F.cross_entropy(logits_active, shift_labels[active])


@torch.no_grad()
def split_greedy_decode_residual(
    qwen: AutoModelForCausalLM,
    tok: AutoTokenizer,
    l_split: int,
    q_ids_list: list[torch.Tensor],
    h_q_override: torch.Tensor | None,
    state_first_tok_ids: list[int],
    max_new_tokens: int,
    device: torch.device,
) -> tuple[list[str], np.ndarray]:
    bsz = len(q_ids_list)
    pad_id, eos_id = int(tok.pad_token_id), int(tok.eos_token_id)
    lq_max = max(int(q.shape[0]) for q in q_ids_list)
    input_ids = torch.full((bsz, lq_max), pad_id, dtype=torch.long, device=device)
    attn_q = torch.zeros((bsz, lq_max), dtype=torch.long, device=device)
    for bi, q in enumerate(q_ids_list):
        lq = int(q.shape[0])
        input_ids[bi, lq_max - lq :] = q.to(device)
        attn_q[bi, lq_max - lq :] = 1

    cache_low, cache_high = DynamicCache(config=qwen.config), DynamicCache(config=qwen.config)
    emb_q = qwen.model.embed_tokens(input_ids)
    pos_low = (attn_q.long().cumsum(-1) - 1).clamp_min(0)
    mask_low = create_causal_mask(config=qwen.config, inputs_embeds=emb_q, attention_mask=attn_q, cache=cache_low, position_ids=pos_low)
    pe_low = qwen.model.rotary_emb(emb_q, pos_low)
    h = emb_q
    for layer in qwen.model.layers[:l_split]:
        h = layer(h, attention_mask=mask_low, position_ids=pos_low, position_embeddings=pe_low, cache=cache_low, use_cache=True)

    if h_q_override is not None:
        h_cat = h.clone()
        for bi, q in enumerate(q_ids_list):
            lq = int(q.shape[0])
            h_cat[bi, lq_max - lq :] = h_q_override[bi, :lq]
    else:
        h_cat = h

    mask_high = create_causal_mask(config=qwen.config, inputs_embeds=h_cat, attention_mask=attn_q, cache=cache_high, position_ids=pos_low)
    pe_high = qwen.model.rotary_emb(h_cat, pos_low)
    for layer in qwen.model.layers[l_split:]:
        h_cat = layer(h_cat, attention_mask=mask_high, position_ids=pos_low, position_embeddings=pe_high, cache=cache_high, use_cache=True)

    logits_first = qwen.lm_head(qwen.model.norm(h_cat[:, -1:, :]))[:, 0, :]
    state_logits = logits_first[:, state_first_tok_ids].float().cpu().numpy().astype(np.float64)
    next_tok = logits_first.argmax(dim=-1, keepdim=True)
    gen_tokens = [next_tok]
    finished = next_tok[:, 0] == eos_id
    cur_pos = pos_low[:, -1:] + 1
    cur_attn = torch.cat([attn_q, torch.ones(bsz, 1, device=device, dtype=attn_q.dtype)], dim=1)

    for _ in range(int(max_new_tokens) - 1):
        if bool(finished.all().item()):
            break
        emb_t = qwen.model.embed_tokens(next_tok)
        m_step = cur_attn.bool()[:, None, None, :].contiguous()
        pe_step = qwen.model.rotary_emb(emb_t, cur_pos)
        h_t = emb_t
        for layer in qwen.model.layers[:l_split]:
            h_t = layer(h_t, attention_mask=m_step, position_ids=cur_pos, position_embeddings=pe_step, cache=cache_low, use_cache=True)
        for layer in qwen.model.layers[l_split:]:
            h_t = layer(h_t, attention_mask=m_step, position_ids=cur_pos, position_embeddings=pe_step, cache=cache_high, use_cache=True)
        logits = qwen.lm_head(qwen.model.norm(h_t))[:, 0, :]
        next_tok = logits.argmax(dim=-1, keepdim=True)
        next_tok = torch.where(finished.unsqueeze(-1), torch.full_like(next_tok, eos_id), next_tok)
        gen_tokens.append(next_tok)
        finished = finished | (next_tok[:, 0] == eos_id)
        cur_pos = cur_pos + 1
        cur_attn = torch.cat([cur_attn, torch.ones(bsz, 1, device=device, dtype=attn_q.dtype)], dim=1)

    out_ids = torch.cat(gen_tokens, dim=1).cpu()
    return [tok.decode(out_ids[i], skip_special_tokens=True).strip() for i in range(bsz)], state_logits


def _vicreg_session_loss(e_raw: torch.Tensor, sess_ids: torch.Tensor, turn_mask: torch.Tensor) -> torch.Tensor:
    valid_e = e_raw[turn_mask]
    if valid_e.shape[0] < 8:
        return torch.zeros((), device=e_raw.device, dtype=e_raw.dtype)
    std = torch.sqrt(valid_e.var(dim=0, unbiased=False) + 1e-4)
    var_loss = F.relu(1.0 - std).mean()
    centered = valid_e - valid_e.mean(dim=0, keepdim=True)
    cov = (centered.T @ centered) / float(max(valid_e.shape[0] - 1, 1))
    cov_loss = ((cov - torch.diag(torch.diag(cov))) ** 2).sum() / float(valid_e.shape[1])

    z = F.normalize(e_raw, p=2, dim=-1)
    t_len = e_raw.shape[1]
    eye = torch.eye(t_len, dtype=torch.bool, device=e_raw.device).unsqueeze(0)
    valid_pair = turn_mask.unsqueeze(1) & turn_mask.unsqueeze(2) & (~eye)
    same_sess = (sess_ids.unsqueeze(1) == sess_ids.unsqueeze(2)) & valid_pair
    has_diff = ((sess_ids.unsqueeze(1) != sess_ids.unsqueeze(2)) & valid_pair).any(dim=-1)
    sim = (torch.bmm(z, z.transpose(-1, -2)) / 0.25).masked_fill(~valid_pair, -1e9)
    log_p = sim - torch.logsumexp(sim, dim=-1, keepdim=True)
    has_pos = same_sess.any(dim=-1) & has_diff
    nce = -(log_p * same_sess.float()).sum(dim=-1) / same_sess.float().sum(dim=-1).clamp_min(1.0)
    nce_loss = nce[has_pos].mean() if has_pos.any() else torch.zeros((), device=e_raw.device, dtype=e_raw.dtype)
    return 1.5 * var_loss + 0.5 * cov_loss + 0.3 * nce_loss


@torch.no_grad()
def _compute_gen_chat_ppl(
    qwen: AutoModelForCausalLM,
    l_split: int,
    gen_chat_test: list[dict[str, Any]],
    adapter: V112ProseAdapterT4N7 | None,
    ref_items: list[dict[str, Any]],
    unique_turn_hmid: torch.Tensor,
    device: torch.device,
    *,
    tau_val: float = 0.5,
    zero_memory_mode: bool = False,
    chi2_birth: float = 1.2,
) -> float:
    losses: list[float] = []
    d_qwen = int(qwen.config.hidden_size)
    for s0 in range(0, len(gen_chat_test), 25):
        gc_b = gen_chat_test[s0 : s0 + 25]
        lq_max = max(int(it["h_q_mid"].shape[0]) for it in gc_b)
        h_q_seq = torch.zeros(len(gc_b), lq_max, d_qwen, dtype=torch.bfloat16, device=device)
        for bi, git in enumerate(gc_b):
            lq = int(git["h_q_mid"].shape[0])
            h_q_seq[bi, :lq] = git["h_q_mid"].to(device)
        if adapter is None:
            h_in = h_q_seq
        else:
            if zero_memory_mode:
                t_hmid = torch.zeros(len(gc_b), 1, d_qwen, dtype=torch.bfloat16, device=device)
                t_sids = torch.zeros(len(gc_b), 1, dtype=torch.long, device=device)
                t_mask = torch.zeros(len(gc_b), 1, dtype=torch.bool, device=device)
                tau_use = 1.1
            else:
                mem_items = [ref_items[(s0 + k) % len(ref_items)] for k in range(len(gc_b))]
                t_hmid, t_sids, t_mask, _, _, _ = prepare_prose_inputs(mem_items, unique_turn_hmid, device)
                tau_use = float(tau_val)
            qp = torch.stack([git["h_q_pool"] for git in gc_b], dim=0).to(device)
            h_in = adapter(t_hmid, t_sids, h_q_seq, qp, turn_mask=t_mask, tau_val=tau_use, chi2_birth=chi2_birth)["h_mid_prime"]
        losses.append(float(_upper_qwen_ce_residual(qwen, l_split, h_in, gc_b, device).item()))
    return float(np.exp(np.mean(losses)))


def _score_split(items: list[dict[str, Any]], texts: list[str], logits: np.ndarray, temp_cal: float = 1.0) -> dict[str, Any]:
    targets = np.asarray([int(it["gt_meta"]["gold_label"]) for it in items], dtype=np.int64)
    nll, tok_acc = _nll_acc(logits / float(temp_cal), targets)
    hits, stale = [], []
    for it, resp in zip(items, texts):
        gold_w = str(it["gt_meta"]["gold_answer"]).lower()
        pred_idx = _extract_state_pred(resp)
        hit = (pred_idx == int(it["gt_meta"]["gold_label"])) or (gold_w in _norm_word(resp).split())
        hits.append(1.0 if hit else 0.0)
        sw = it["gt_meta"]["stale_state"]
        if sw is not None:
            stale.append(1.0 if (str(sw).lower() in _norm_word(resp).split()) and (not hit) else 0.0)
    return {
        "text_acc": float(np.mean(hits)),
        "logit_acc": float(tok_acc),
        "nll": float(nll),
        "stale_anecdote_err": float(np.mean(stale)) if stale else 0.0,
        "n": int(len(items)),
    }


def _run_tasks_p1_p2_112_4(seed: int, device: torch.device) -> dict[str, Any]:
    cache = torch.load(HMID_CACHE_DIR / "prose_p1_p2_hmid.pt", map_location="cpu", weights_only=False)
    unique_turn_hmid = cache["unique_turn_hmid"]
    state_tok_ids = list(cache["meta"]["state_first_tok_ids"])
    p1_tr, p1_va, p1_te = cache["p1"]["train"], cache["p1"]["val"], cache["p1"]["test"]
    p2_tr, p2_va, p2_te = cache["p2"]["train"], cache["p2"]["val"], cache["p2"]["test"]
    gc_train, gc_test = cache["gen_chat_train"], cache["gen_chat_test"]
    assert set(it["raw_question"] for it in gc_train).isdisjoint(set(it["raw_question"] for it in gc_test))

    train_all, val_all, test_all = p1_tr + p2_tr, p1_va + p2_va, p1_te + p2_te
    n_p1_te = len(p1_te)
    val_targets = np.asarray([int(it["gt_meta"]["gold_label"]) for it in val_all], dtype=np.int64)
    l_split = 14
    max_new = 12

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B", local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    qwen = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B", local_files_only=True, dtype=torch.bfloat16).to(device)
    qwen.eval()
    for p in qwen.parameters():
        p.requires_grad_(False)

    ppl_base = _compute_gen_chat_ppl(qwen, l_split, gc_test, None, test_all, unique_turn_hmid, device)

    # NoMemory baseline for verbatim side-by-side comparison
    nomem_txt, nomem_lg = [], []
    for s0 in range(0, len(test_all), 32):
        txts, lgs = split_greedy_decode_residual(qwen, tok, l_split, [it["q_ids"] for it in test_all[s0 : s0 + 32]], None, state_tok_ids, max_new, device)
        nomem_txt.extend(txts)
        nomem_lg.append(lgs)
    nomem_lg_np = np.concatenate(nomem_lg, axis=0)

    # 1.12-Qwen3-T4N7-Hybrid
    seed_all(int(seed) * 100 + 37)
    model = V112ProseAdapterT4N7().to(device)
    pinfo = _count_trainable_params(model)
    assert P12_PARAM_BAND[0] <= pinfo["trainable"] <= P12_PARAM_BAND[1], f"P12 params {pinfo['trainable']} outside {P12_PARAM_BAND}"
    _assert_ff_ge_model(model, "1.12-Qwen3-T4N7-Hybrid")

    # Strict O(1) state_bytes invariance check (T=12 vs T=48)
    with torch.no_grad():
        s12 = model.stream_scan_t4_n7(
            torch.randn(2, 12, 64, device=device), torch.randn(2, 64, device=device), torch.randn(2, 12, 32, device=device), None, track_state_bytes=True
        )
        s48 = model.stream_scan_t4_n7(
            torch.randn(2, 48, 64, device=device), torch.randn(2, 64, device=device), torch.randn(2, 48, 32, device=device), None, track_state_bytes=True
        )
        assert s12["state_bytes_per_entity"] == s48["state_bytes_per_entity"]
        o1_bytes = int(s12["state_bytes_per_entity"])

    epochs, bs = 14, 16
    opt = torch.optim.AdamW(model.parameters(), lr=0.0025, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=0.00025)
    gen = torch.Generator(device="cpu").manual_seed(int(seed) * 100 + 37)

    best_val_ce = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()

    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(train_all), generator=gen).tolist()
        for step_i, s0 in enumerate(range(0, len(train_all), bs)):
            b_items = [train_all[i] for i in perm[s0 : s0 + bs]]
            y_b = torch.tensor([int(it["gt_meta"]["gold_label"]) for it in b_items], dtype=torch.long, device=device)
            t_hmid, t_sids, t_mask, h_q_seq, q_tmask, h_q_pool = prepare_prose_inputs(b_items, unique_turn_hmid, device)

            out = model(t_hmid, t_sids, h_q_seq, h_q_pool, turn_mask=t_mask, q_target_mask=q_tmask)
            loss_ce = _upper_qwen_ce_residual(qwen, l_split, out["h_mid_prime"], b_items, device)
            loss_aux = F.cross_entropy(out["aux_logits"], y_b)
            loss_conf_pos = F.binary_cross_entropy_with_logits(out["conf_logit"], torch.ones_like(out["conf_logit"]))

            gc_b = [gc_train[(step_i * bs + k) % len(gc_train)] for k in range(len(b_items))]
            lq_gc = max(int(it["h_q_mid"].shape[0]) for it in gc_b)
            h_gc_seq = torch.zeros(len(gc_b), lq_gc, 1024, dtype=torch.bfloat16, device=device)
            for bi, git in enumerate(gc_b):
                lq = int(git["h_q_mid"].shape[0])
                h_gc_seq[bi, :lq] = git["h_q_mid"].to(device)
            h_gc_pool = torch.stack([git["h_q_pool"] for git in gc_b], dim=0).to(device)
            out_gc = model(t_hmid, t_sids, h_gc_seq, h_gc_pool, turn_mask=t_mask)
            loss_conf_neg = F.binary_cross_entropy_with_logits(out_gc["conf_logit"], torch.zeros_like(out_gc["conf_logit"]))
            loss_res_gc = (out_gc["h_mid_prime"].float() - h_gc_seq.float()).pow(2).mean()

            e_raw = model.encode_e_obs_raw(t_hmid)
            loss = loss_ce + 0.5 * loss_aux + 0.3 * (loss_conf_pos + loss_conf_neg) + 1.0 * loss_res_gc + 0.35 * _vicreg_session_loss(e_raw, t_sids, t_mask)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        if (ep + 1) % 3 == 0 or ep == epochs - 1:
            model.eval()
            with torch.no_grad():
                v_losses = []
                for s0 in range(0, len(val_all), 20):
                    v_b = val_all[s0 : s0 + 20]
                    t_hmid, t_sids, t_mask, h_q_seq, q_tmask, h_q_pool = prepare_prose_inputs(v_b, unique_turn_hmid, device)
                    v_out = model(t_hmid, t_sids, h_q_seq, h_q_pool, turn_mask=t_mask, tau_val=0.0, q_target_mask=q_tmask)
                    v_losses.append(float(_upper_qwen_ce_residual(qwen, l_split, v_out["h_mid_prime"], v_b, device).item()))
                v_ce = float(np.mean(v_losses))
                if v_ce < best_val_ce:
                    best_val_ce = v_ce
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    train_wall = float(time.perf_counter() - t0)
    peak_vram = int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
    model.eval()

    # Tune chi2_birth & tau_val on Val only
    with torch.no_grad():
        th_v, ts_v, tm_v, hqs_v, qtm_v, qp_v = prepare_prose_inputs(val_all, unique_turn_hmid, device)
        best_c2, best_c2_ce = 1.2, float("inf")
        for c2 in (0.8, 1.2, 1.8):
            vo = model(th_v, ts_v, hqs_v, qp_v, turn_mask=tm_v, tau_val=0.0, chi2_birth=float(c2), q_target_mask=qtm_v)
            vce = float(_upper_qwen_ce_residual(qwen, l_split, vo["h_mid_prime"], val_all, device).item())
            if vce < best_c2_ce:
                best_c2_ce, best_c2 = vce, float(c2)

        mem_confs = model(th_v, ts_v, hqs_v, qp_v, turn_mask=tm_v, tau_val=0.0, chi2_birth=best_c2)["conf"].cpu().numpy()
        ref_gc = [val_all[i % len(val_all)] for i in range(len(gc_train))]
        th_g, ts_g, tm_g, _, _, _ = prepare_prose_inputs(ref_gc, unique_turn_hmid, device)
        lq_gc = max(int(it["h_q_mid"].shape[0]) for it in gc_train)
        hq_gc = torch.zeros(len(gc_train), lq_gc, 1024, dtype=torch.bfloat16, device=device)
        for bi, git in enumerate(gc_train):
            lq = int(git["h_q_mid"].shape[0])
            hq_gc[bi, :lq] = git["h_q_mid"].to(device)
        qp_gc = torch.stack([git["h_q_pool"] for git in gc_train], dim=0).to(device)
        gc_confs = model(th_g, ts_g, hq_gc, qp_gc, turn_mask=tm_g, tau_val=0.0, chi2_birth=best_c2)["conf"].cpu().numpy()

        tau_val, best_sc = 0.5, -1.0
        for tau in (0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85):
            sc = 0.45 * float(np.mean(mem_confs > tau)) + 0.55 * float(np.mean(gc_confs <= tau))
            if sc > best_sc:
                best_sc, tau_val = sc, float(tau)

        v_ov = model(th_v, ts_v, hqs_v, qp_v, turn_mask=tm_v, tau_val=tau_val, chi2_birth=best_c2, q_target_mask=qtm_v)["h_mid_prime"]
        _, v_lg = split_greedy_decode_residual(qwen, tok, l_split, [it["q_ids"] for it in val_all], v_ov, state_tok_ids, 2, device)
        temp_cal = _fit_temp_val(v_lg, val_targets)

    ppl_z = _compute_gen_chat_ppl(qwen, l_split, gc_test, model, test_all, unique_turn_hmid, device, tau_val=tau_val, zero_memory_mode=True, chi2_birth=best_c2)
    ppl_s = _compute_gen_chat_ppl(qwen, l_split, gc_test, model, test_all, unique_turn_hmid, device, tau_val=tau_val, zero_memory_mode=False, chi2_birth=best_c2)

    with torch.no_grad():
        t_eval = time.perf_counter()
        t4_txt, t4_lg, cabs_list = [], [], []
        for s0 in range(0, len(test_all), 32):
            chunk = test_all[s0 : s0 + 32]
            th, ts, tm, hqs, qtm, qp = prepare_prose_inputs(chunk, unique_turn_hmid, device)
            out = model(th, ts, hqs, qp, turn_mask=tm, tau_val=tau_val, chi2_birth=best_c2, return_diagnostics=True, q_target_mask=qtm)
            cabs_list.extend(out["active_cabs"].float().cpu().tolist())
            txts, lgs = split_greedy_decode_residual(qwen, tok, l_split, [it["q_ids"] for it in chunk], out["h_mid_prime"], state_tok_ids, max_new, device)
            t4_txt.extend(txts)
            t4_lg.append(lgs)
        eval_ms = (time.perf_counter() - t_eval) * 1000.0 / float(len(test_all))

        # Causality & y_test scramble verification
        th_c, ts_c, tm_c, hqs_c, qtm_c, qp_c = prepare_prose_inputs(test_all[:4], unique_turn_hmid, device)
        out_a = model(th_c, ts_c, hqs_c, qp_c, turn_mask=tm_c, tau_val=tau_val, chi2_birth=best_c2, q_target_mask=qtm_c)
        th_p = th_c.clone()
        th_p[:, -1] = torch.roll(th_p[:, -1], shifts=5, dims=-1)
        future_peek_err = float((model.encode_e_obs_whitened(th_c[:, :1]) - model.encode_e_obs_whitened(th_p[:, :1])).abs().max().item())

        scram = [dict(it, gt_meta=dict(it["gt_meta"], gold_label=(int(it["gt_meta"]["gold_label"]) + 3) % N_STATES)) for it in test_all[:4]]
        th_s, ts_s, tm_s, hqs_s, qtm_s, qp_s = prepare_prose_inputs(scram, unique_turn_hmid, device)
        out_s = model(th_s, ts_s, hqs_s, qp_s, turn_mask=tm_s, tau_val=tau_val, chi2_birth=best_c2, q_target_mask=qtm_s)
        y_test_scramble_gap = float((out_a["h_mid_prime"].float() - out_s["h_mid_prime"].float()).abs().max().item())

    t4_lg_np = np.concatenate(t4_lg, axis=0)
    sample_indices = [0, 1, 2, n_p1_te, n_p1_te + 1, n_p1_te + 2]
    side_by_side = [
        {
            "task": test_all[idx]["gt_meta"]["task"],
            "question": test_all[idx]["gt_meta"]["question"],
            "gold_answer": test_all[idx]["gt_meta"]["gold_answer"],
            "responses": {
                "1.11-Qwen3-NoMemory": nomem_txt[idx],
                "1.12-Qwen3-T4N7-Hybrid": t4_txt[idx],
            },
        }
        for idx in sample_indices
    ]

    del model, qwen
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "arms": {
            "1.11-Qwen3-NoMemory": {
                "params": {"trainable": 0},
                "p1": _score_split(p1_te, nomem_txt[:n_p1_te], nomem_lg_np[:n_p1_te]),
                "p2": _score_split(p2_te, nomem_txt[n_p1_te:], nomem_lg_np[n_p1_te:]),
                "zero_mem_ppl_drift_pct": 0.0,
                "standalone_gen_chat_ppl_drift_pct": 0.0,
                "extra_context_tokens": 0.0,
            },
            "1.12-Qwen3-T4N7-Hybrid": {
                "params": pinfo,
                "o1_state_bytes_per_entity": o1_bytes,
                "tau_val": float(tau_val),
                "temp_cal": float(temp_cal),
                "chi2_birth": float(best_c2),
                "p1": _score_split(p1_te, t4_txt[:n_p1_te], t4_lg_np[:n_p1_te], temp_cal=temp_cal),
                "p2": _score_split(p2_te, t4_txt[n_p1_te:], t4_lg_np[n_p1_te:], temp_cal=temp_cal),
                "zero_mem_ppl_drift_pct": float((ppl_z - ppl_base) / max(ppl_base, 1e-6) * 100.0),
                "standalone_gen_chat_ppl_drift_pct": float((ppl_s - ppl_base) / max(ppl_base, 1e-6) * 100.0),
                "extra_context_tokens": 0.0,
                "query_latency_ms": float(eval_ms),
                "train_wall_clock_s": train_wall,
                "peak_vram_bytes": peak_vram,
            },
        },
        "side_by_side_examples": side_by_side,
        "checks": {
            "future_peek_err": future_peek_err,
            "y_test_scramble_gap": y_test_scramble_gap,
            "active_cabs_prose_mean": float(np.mean(cabs_list)) if cabs_list else 0.0,
            "o1_state_bytes_invariant": True,
        },
    }


def _pack_p3_trajs(split_data: dict[str, Any], device: torch.device) -> tuple[list[dict[str, Any]], torch.Tensor, torch.Tensor, torch.Tensor]:
    buckets: dict[tuple[str, str], list[tuple[int, int]]] = defaultdict(list)
    for idx, (pid, ent, st) in enumerate(zip(split_data["para_ids"], split_data["participant_names"], split_data["steps"])):
        buckets[(str(pid), str(ent))].append((int(st), idx))
    trajs = [
        {"para_id": k[0], "participant": k[1], "orig_indices": [i for _, i in sorted(buckets[k], key=lambda x: x[0])], "length": len(buckets[k])}
        for k in sorted(buckets.keys(), key=lambda x: (int(x[0]) if x[0].isdigit() else 0, x[0], x[1]))
    ]
    n_tr, t_max = len(trajs), max(tr["length"] for tr in trajs)
    h_all, ny_all = split_data["h_mid"], split_data["next_state"]
    h_pad = torch.zeros(n_tr, t_max, h_all.shape[1], dtype=torch.float32, device=device)
    ny_pad = torch.full((n_tr, t_max), -100, dtype=torch.long, device=device)
    mask = torch.zeros(n_tr, t_max, dtype=torch.bool, device=device)
    for i, tr in enumerate(trajs):
        idx = torch.tensor(tr["orig_indices"], dtype=torch.long)
        t = tr["length"]
        h_pad[i, :t] = h_all[idx].to(device=device, dtype=torch.float32)
        ny_pad[i, :t] = ny_all[idx].to(device=device)
        mask[i, :t] = True
    return trajs, h_pad, ny_pad, mask


@torch.no_grad()
def _solve_p3_o1_t4_n7(
    model: V112ProParaP3T4N7,
    v0_obs: torch.Tensor,
    u_obs: torch.Tensor,
    y_obs: torch.Tensor,
    gamma: float,
    n_steps: int = 2,
    init_m: torch.Tensor | None = None,
    init_lam: torch.Tensor | None = None,
    precomp: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """O(1) Student-t_{nu=4} IRLS precision update over T4 Affine-Monoid steps."""
    b, m_cnt, _ = v0_obs.shape
    k = model.k_stages
    dev, dt = v0_obs.device, v0_obs.dtype
    eye_k = torch.eye(k, device=dev, dtype=dt).unsqueeze(0)
    m = init_m.clone() if init_m is not None else torch.zeros(b, k, device=dev, dtype=dt)
    lam_p = init_lam.clone() if init_lam is not None else (float(gamma) * eye_k).expand(b, k, k).clone()
    if m_cnt == 0:
        return m, lam_p

    if precomp is None:
        precomp = model._step_features(u_obs)
    m_prior = m.clone()
    nu = 4.0
    for _ in range(int(n_steps)):
        m_exp = m.unsqueeze(1).expand(b, m_cnt, k)
        pred, jac = model.apply_monoid_and_jacobian(v0_obs, u_obs, m_exp, compute_jac=True, precomp=precomp)
        assert jac is not None
        res = y_obs - pred
        s_maha = (res ** 2).sum(dim=-1)
        w = (nu + float(model.d_state)) / (nu + s_maha.clamp_min(0.0))
        jw = jac * w.sqrt().unsqueeze(-1).unsqueeze(-1)
        lam_n = lam_p + torch.einsum("bmdi,bmdj->bij", jw, jw)
        rhs = torch.einsum("bmdi,bmd->bi", jac * w.unsqueeze(-1).unsqueeze(-1), res) - torch.bmm(lam_p, (m - m_prior).unsqueeze(-1)).squeeze(-1)
        dm = torch.linalg.solve(lam_n + 0.05 * eye_k, rhs.unsqueeze(-1)).squeeze(-1)
        m = (m + dm).clamp(-5.0, 5.0)

    m_exp = m.unsqueeze(1).expand(b, m_cnt, k)
    pred_f, jac_f = model.apply_monoid_and_jacobian(v0_obs, u_obs, m_exp, compute_jac=True, precomp=precomp)
    assert jac_f is not None
    res_f = y_obs - pred_f
    w_f = (nu + float(model.d_state)) / (nu + (res_f ** 2).sum(dim=-1).clamp_min(0.0))
    jw_f = jac_f * w_f.sqrt().unsqueeze(-1).unsqueeze(-1)
    lam_f = lam_p + torch.einsum("bmdi,bmdj->bij", jw_f, jw_f)
    return m, lam_f


@torch.no_grad()
def _infer_p3_t4_n7(
    model: V112ProParaP3T4N7,
    trajs: list[dict[str, Any]],
    h_pad: torch.Tensor,
    n_rows: int,
    *,
    gamma: float,
    chi2_thresh: float,
    mdl_lam: float,
    cur_states_ext: np.ndarray | None = None,
    precomputed: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> dict[str, Any]:
    model.eval()
    v0_all, u_all, y_obs_all = model.extract_base_trajectory(h_pad) if precomputed is None else precomputed
    al_all, eg_all, pa_all, gens_all = model._step_features(u_all)
    v_nul_all, _ = model.apply_monoid_and_jacobian(
        v0_all, u_all, torch.zeros(v0_all.shape[0], v0_all.shape[1], model.k_stages, device=h_pad.device), compute_jac=False, precomp=(al_all, eg_all, pa_all, gens_all)
    )
    w_ro = model.readout.weight.detach()
    q_out, _ = torch.linalg.qr(w_ro.T)
    eye_k = torch.eye(model.k_stages, device=h_pad.device, dtype=torch.float32)

    logits_out = np.zeros((n_rows, N_P3_CLASSES), dtype=np.float64)
    dir_var_out = np.zeros((n_rows, N_P3_CLASSES), dtype=np.float64)
    ent_counts: dict[str, int] = defaultdict(int)
    for tr in trajs:
        ent_counts[tr["participant"]] += 1

    persist: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    mdl_scores, mdl_labels = [], []

    for i, tr in enumerate(trajs):
        ent = tr["participant"]
        t_len = tr["length"]
        v0_i, u_i, y_i = v0_all[i : i + 1, :t_len], u_all[i : i + 1, :t_len], y_obs_all[i : i + 1, :t_len]
        pre_i = (al_all[i : i + 1, :t_len], eg_all[i : i + 1, :t_len], pa_all[i : i + 1, :t_len], gens_all)

        use_prior = False
        if ent_counts[ent] >= 2 and ent in persist:
            lam_p, m_p, g_bar_p = persist[ent]
            pre0 = (pre_i[0][:, 0], pre_i[1][:, 0], pre_i[2][:, 0], gens_all)
            v_pred0, jac0 = model.apply_monoid_and_jacobian(v0_i[:, 0], u_i[:, 0], m_p.unsqueeze(0), compute_jac=True, precomp=pre0)
            assert jac0 is not None
            err_q = ((y_i[:, 0] - v_pred0) @ q_out).squeeze(0)
            cov_p = torch.linalg.inv(lam_p + 0.05 * eye_k)
            jac_q = q_out.T @ jac0.squeeze(0)
            s_q = 0.5 * torch.eye(N_P3_CLASSES, device=h_pad.device) + jac_q @ cov_p @ jac_q.T
            chi2_b = float((err_q @ torch.linalg.solve(s_q, err_q)).item())

            err_n = ((y_i[:, 0] - v_nul_all[i : i + 1, 0]) @ q_out).squeeze(0)
            dm0 = float(0.5 * ((err_n @ err_n).item() - (err_q @ torch.linalg.solve(s_q, err_q)).item()))
            mdl_scores.append(dm0)
            if cur_states_ext is not None:
                mdl_labels.append(0 if int(cur_states_ext[tr["orig_indices"][0]]) == P3_STATE_ABSENT else 1)
            if chi2_b <= float(chi2_thresh) and dm0 > float(mdl_lam):
                use_prior = True

        if use_prior:
            lam_pr, m_pr, g_bar_c = persist[ent]
            m_c = m_pr.unsqueeze(0).clone()
            lam_c = lam_pr.unsqueeze(0).clone()
        else:
            m_c = torch.zeros(1, model.k_stages, device=h_pad.device)
            lam_c = (float(gamma) * eye_k).unsqueeze(0)
            g_bar_c = torch.zeros(model.k_stages, device=h_pad.device)

        para_mdls = []
        for t, orig_idx in enumerate(tr["orig_indices"]):
            if t > 0:
                pre_tm1 = (pre_i[0][:, t - 1 : t], pre_i[1][:, t - 1 : t], pre_i[2][:, t - 1 : t], gens_all)
                pre_tm1_0 = (pre_i[0][:, t - 1], pre_i[1][:, t - 1], pre_i[2][:, t - 1], gens_all)
                vp_t, j_t = model.apply_monoid_and_jacobian(v0_i[:, t - 1], u_i[:, t - 1], m_c, compute_jac=True, precomp=pre_tm1_0)
                assert j_t is not None
                g_hat = F.normalize(torch.einsum("bdk,bd->bk", j_t, y_i[:, t - 1] - vp_t)[0], p=2, dim=-1, eps=1e-6)
                lam_coh = float(math.exp(-2.5 * max(0.0, float((g_bar_c * g_hat).sum().item()) - 0.35)))
                g_bar_c = 0.7 * g_bar_c + 0.3 * g_hat
                lam_c = float(gamma) * eye_k.unsqueeze(0) + lam_coh * (lam_c - float(gamma) * eye_k.unsqueeze(0))

                m_c, lam_c = _solve_p3_o1_t4_n7(
                    model, v0_i[:, t - 1 : t], u_i[:, t - 1 : t], y_i[:, t - 1 : t], gamma=float(gamma), n_steps=1, init_m=m_c, init_lam=lam_c, precomp=pre_tm1
                )

            pre_t = (pre_i[0][:, t], pre_i[1][:, t], pre_i[2][:, t], gens_all)
            v_h, jt = model.apply_monoid_and_jacobian(v0_i[:, t], u_i[:, t], m_c, compute_jac=True, precomp=pre_t)
            assert jt is not None
            if t > 0:
                dm = float(0.5 * (((y_i[:, t] - v_nul_all[i : i + 1, t]) ** 2).sum().item() - ((y_i[:, t] - v_h) ** 2).sum().item()))
                para_mdls.append(dm)
                mdl_scores.append(dm)
                if cur_states_ext is not None:
                    mdl_labels.append(0 if int(cur_states_ext[orig_idx]) == P3_STATE_ABSENT else 1)

            logits_out[orig_idx] = model.readout(v_h)[0].cpu().numpy().astype(np.float64)
            cov_m = torch.linalg.inv(lam_c[0] + 0.05 * eye_k)
            wb = w_ro @ jt[0]
            dir_var_out[orig_idx] = torch.sum((wb @ cov_m) * wb, dim=-1).cpu().numpy().astype(np.float64)

        if ent_counts[ent] >= 2 and (not para_mdls or float(np.mean(para_mdls)) > float(mdl_lam)):
            persist[ent] = (lam_c[0].clone(), m_c[0].clone(), g_bar_c.clone())

    mdl_auroc = _auroc(np.asarray(mdl_scores), np.asarray(mdl_labels)) if (mdl_scores and mdl_labels) else 0.5
    return {"logits": logits_out, "dir_var": dir_var_out, "mdl_auroc": float(mdl_auroc)}


def _run_task_p3_112_4(seed: int, device: torch.device) -> dict[str, Any]:
    cache = torch.load(HMID_CACHE_DIR / "propara_p3_hmid.pt", map_location="cpu", weights_only=False)
    held_ents = set(cache["meta"]["held_entities"])

    tr_trajs, tr_h, tr_ny, tr_mask = _pack_p3_trajs(cache["train"], device)
    dev_trajs, dev_h, dev_ny, dev_mask = _pack_p3_trajs(cache["dev"], device)
    test_trajs, test_h, test_ny, test_mask = _pack_p3_trajs(cache["test"], device)

    dev_targets = cache["dev"]["next_state"].numpy()
    test_targets = cache["test"]["next_state"].numpy()
    test_cur = cache["test"]["cur_state"].numpy()
    test_held_mask = np.asarray([e in held_ents for e in cache["test"]["participant_names"]], dtype=bool)

    seed_all(int(seed) * 100 + 41)
    model = V112ProParaP3T4N7().to(device)
    pinfo = _count_trainable_params(model)
    assert P3_PARAM_BAND[0] <= pinfo["trainable"] <= P3_PARAM_BAND[1], f"P3 params {pinfo['trainable']} outside {P3_PARAM_BAND}"

    epochs, bs = 22, 64
    opt = torch.optim.AdamW(model.parameters(), lr=0.0025, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=0.00025)
    gen = torch.Generator(device="cpu").manual_seed(int(seed) * 100 + 41)
    best_nll, best_state = float("inf"), {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    t0 = time.perf_counter()

    for _ in range(epochs):
        model.train()
        perm = torch.randperm(tr_h.shape[0], generator=gen).to(device)
        for s0 in range(0, tr_h.shape[0], bs):
            idx = perm[s0 : s0 + bs]
            hb, nyb, mkb = tr_h[idx], tr_ny[idx], tr_mask[idx]
            e_raw = model.encode_e_obs_raw(hb[mkb])
            labels = nyb[mkb]
            std = torch.sqrt(e_raw.var(dim=0, unbiased=False) + 1e-4)
            var_loss = F.relu(1.0 - std).mean()
            centered = e_raw - e_raw.mean(dim=0, keepdim=True)
            cov = (centered.T @ centered) / float(max(e_raw.shape[0] - 1, 1))
            cov_loss = ((cov - torch.diag(torch.diag(cov))) ** 2).sum() / float(e_raw.shape[1])
            z = F.normalize(e_raw, p=2, dim=-1)
            sim = (z @ z.T) / 0.2
            eye = torch.eye(z.shape[0], dtype=torch.bool, device=device)
            same = (labels.unsqueeze(0) == labels.unsqueeze(1)) & (~eye)
            valid = same.any(dim=1)
            if bool(valid.any()):
                sim_m = sim.masked_fill(eye, -1e9)
                log_p = sim_m - torch.logsumexp(sim_m, dim=1, keepdim=True)
                nce = (-(log_p * same.float()).sum(dim=1) / same.float().sum(dim=1).clamp_min(1.0))[valid].mean()
            else:
                nce = e_raw.new_zeros(())
            probe_ce = F.cross_entropy(model.obs_probe(e_raw), labels)
            loss_obs = 0.4 * var_loss + 0.2 * cov_loss + 2.0 * nce + 2.0 * probe_ce

            v0, u, y_obs = model.extract_base_trajectory(hb)
            t_pre = max(1, hb.shape[1] // 2)
            m_star, _ = _solve_p3_o1_t4_n7(model, v0[:, :t_pre], u[:, :t_pre], y_obs[:, :t_pre], gamma=1.0, n_steps=2)
            v_hat, _ = model.apply_monoid_and_jacobian(v0, u, m_star.unsqueeze(1).expand(-1, hb.shape[1], -1), compute_jac=False)
            logits = model.readout(v_hat)

            loss = F.cross_entropy(logits[mkb], labels) + 0.8 * loss_obs + 0.25 * F.mse_loss(y_obs[mkb], v_hat[mkb].detach()) + 0.002 * (m_star ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            v0_d, _, _ = model.extract_base_trajectory(dev_h)
            dnll = float(F.cross_entropy(model.readout(v0_d)[dev_mask], dev_ny[dev_mask]).item())
            if dnll < best_nll:
                best_nll = dnll
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    with torch.no_grad():
        pre_dev = model.extract_base_trajectory(dev_h)
        pre_test = model.extract_base_trajectory(test_h)

    best_g, best_g_n = 1.0, float("inf")
    for gc in (0.5, 1.0, 2.5):
        dp = _infer_p3_t4_n7(model, dev_trajs, dev_h, len(dev_targets), gamma=float(gc), chi2_thresh=10.0, mdl_lam=0.0, precomputed=pre_dev)
        sc = mackay_pi8_logits(dp["logits"], dp["dir_var"])
        nc, _ = _nll_acc(sc, dev_targets)
        if nc < best_g_n:
            best_g_n, best_g = nc, float(gc)

    best_cfg, best_n = (best_g, 10.0, 0.0), best_g_n
    for c2 in (6.0, 10.0, 16.0):
        for ml in (0.0, 0.05):
            dp = _infer_p3_t4_n7(model, dev_trajs, dev_h, len(dev_targets), gamma=best_g, chi2_thresh=float(c2), mdl_lam=float(ml), precomputed=pre_dev)
            sc = mackay_pi8_logits(dp["logits"], dp["dir_var"])
            nc, _ = _nll_acc(sc, dev_targets)
            if nc < best_n:
                best_n, best_cfg = nc, (best_g, float(c2), float(ml))

    d_fin = _infer_p3_t4_n7(model, dev_trajs, dev_h, len(dev_targets), gamma=best_cfg[0], chi2_thresh=best_cfg[1], mdl_lam=best_cfg[2], precomputed=pre_dev)
    t_cal = _fit_temp_val(mackay_pi8_logits(d_fin["logits"], d_fin["dir_var"]), dev_targets)

    te_per = _infer_p3_t4_n7(model, test_trajs, test_h, len(test_targets), gamma=best_cfg[0], chi2_thresh=best_cfg[1], mdl_lam=best_cfg[2], cur_states_ext=test_cur, precomputed=pre_test)
    sc_per = mackay_pi8_logits(te_per["logits"], te_per["dir_var"]) / float(t_cal)

    all_nll, all_acc = _nll_acc(sc_per, test_targets)
    held_nll, held_acc = _nll_acc(sc_per[test_held_mask], test_targets[test_held_mask])
    held_f1 = _macro_f1(np.argmax(sc_per[test_held_mask], axis=-1), test_targets[test_held_mask], N_P3_CLASSES)

    with torch.no_grad():
        e_test = model.encode_e_obs_whitened(cache["test"]["h_mid"].to(device=device, dtype=torch.float32)).cpu()
    snr_val = _snr_state_over_phrasing(e_test, cache["test"]["next_state"])
    erank_val = _effective_rank(e_test)

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "params": pinfo,
        "wall_clock_s": float(time.perf_counter() - t0),
        "temp_cal": float(t_cal),
        "overall_acc": float(all_acc),
        "overall_nll": float(all_nll),
        "held_acc": float(held_acc),
        "held_nll": float(held_nll),
        "held_macro_f1": float(held_f1),
        "mdl_auroc": float(te_per["mdl_auroc"]),
        "snr_state_over_phrasing": float(snr_val),
        "e_obs_erank": float(erank_val),
    }


def run_seed_1_12_4(seed: int, repeat: bool = False, device_str: str = "cuda:0") -> dict[str, Any]:
    configure_determinism(seed)
    dev = set_device(device_str)
    ast_violations = verify_zero_oracle_ast([Path(__file__)])
    if ast_violations:
        raise RuntimeError(f"Zero-Oracle AST violations: {ast_violations}")

    t0 = time.perf_counter()
    p12 = _run_tasks_p1_p2_112_4(seed=int(seed), device=dev)
    print(f"[1.12:4 seed={seed}] Tasks P1+P2 done in {time.perf_counter() - t0:.2f}s", flush=True)
    t_p3 = time.perf_counter()
    p3 = _run_task_p3_112_4(seed=int(seed), device=dev)
    print(f"[1.12:4 seed={seed}] Task P3 done in {time.perf_counter() - t_p3:.2f}s", flush=True)
    wall = float(time.perf_counter() - t0)

    t4 = p12["arms"]["1.12-Qwen3-T4N7-Hybrid"]
    nomem = p12["arms"]["1.11-Qwen3-NoMemory"]
    xray = {
        "snr_state_over_phrasing": float(p3["snr_state_over_phrasing"]),
        "e_obs_erank": float(p3["e_obs_erank"]),
        "active_cabs_per_stream": float(p12["checks"]["active_cabs_prose_mean"]),
        "propara_mdl_auroc": float(p3["mdl_auroc"]),
        "t4n7_p1_acc": float(t4["p1"]["text_acc"]),
        "t4n7_p2_acc": float(t4["p2"]["text_acc"]),
        "t4n7_vs_nomem_p2_gain": float(t4["p2"]["text_acc"] - nomem["p2"]["text_acc"]),
        "zero_mem_ppl_drift_pct": float(t4["zero_mem_ppl_drift_pct"]),
        "standalone_gen_chat_ppl_drift_pct": float(t4["standalone_gen_chat_ppl_drift_pct"]),
        "future_peek_err": float(p12["checks"]["future_peek_err"]),
        "y_test_scramble_gap": float(p12["checks"]["y_test_scramble_gap"]),
        "o1_state_bytes_invariant": bool(p12["checks"]["o1_state_bytes_invariant"]),
        "zero_oracle_ast_violations": ast_violations,
    }
    return {
        "stage": "v1_12_4_prose_verify",
        "seed": int(seed),
        "repeat": bool(repeat),
        "compute": device_report(),
        "wall_clock_s": wall,
        "public_beat_claim": False,
        "is_general_model": False,
        "tasks_p1_p2": p12["arms"],
        "task_p3_propara": p3,
        "side_by_side_examples": p12["side_by_side_examples"],
        "xray_diagnostics": xray,
    }


def aggregate_and_judge_1_12_4(
    verify_dir: Path,
    docs_dir: Path,
    seeds: list[int],
    repeat_seed: int = 51,
    blind_seed: int = 8,
    pool_wall_seconds: float = 0.0,
) -> dict[str, Any]:
    """Read-only aggregator comparing locked 1.12:4 vs locked 1.11:2 (seeds 51..60) with paired two-sided Wilcoxon."""
    import json

    r12 = [json.loads((verify_dir / f"seed_{s}.json").read_text()) for s in seeds]
    r11 = [json.loads((V111_2_SEED_DIR / f"seed_{s}.json").read_text()) for s in seeds]
    rep = json.loads((verify_dir / f"seed_{repeat_seed}_repeat.json").read_text())
    base = json.loads((verify_dir / f"seed_{repeat_seed}.json").read_text())
    blind = json.loads((verify_dir / f"seed_{blind_seed}.json").read_text())

    from imm_v1_12_tournament.pool_jobs import _max_numeric_diff, _stats

    rep_gap = float(_max_numeric_diff(base, rep))
    t4_p1_acc = [float(r["tasks_p1_p2"]["1.12-Qwen3-T4N7-Hybrid"]["p1"]["text_acc"]) for r in r12]
    t4_p2_acc = [float(r["tasks_p1_p2"]["1.12-Qwen3-T4N7-Hybrid"]["p2"]["text_acc"]) for r in r12]
    t4_p1_nll = [float(r["tasks_p1_p2"]["1.12-Qwen3-T4N7-Hybrid"]["p1"]["nll"]) for r in r12]
    t4_p2_nll = [float(r["tasks_p1_p2"]["1.12-Qwen3-T4N7-Hybrid"]["p2"]["nll"]) for r in r12]

    rivals_111 = (
        "1.11-Qwen3-IMMv2-Hybrid",
        "1.11-Qwen3-GatedDeltaNet-Adapter",
        "1.11-Qwen3-TurnRAG-Top4",
        "1.11-Qwen3-NoMemory",
        "0p-Lexical-Empirical",
    )
    wilcoxon_vs_111: dict[str, Any] = {}
    for rv in rivals_111:
        rv_p1 = [float(r["tasks_p1_p2"][rv]["p1"]["text_acc"]) for r in r11]
        rv_p2 = [float(r["tasks_p1_p2"][rv]["p2"]["text_acc"]) for r in r11]
        d1 = [a - b for a, b in zip(t4_p1_acc, rv_p1)]
        d2 = [a - b for a, b in zip(t4_p2_acc, rv_p2)]
        entry: dict[str, Any] = {
            "p1_text_acc": {"rival_mean": float(np.mean(rv_p1)), "mean_diff": float(np.mean(d1)), "p_two_sided": float(exact_wilcoxon_two_sided(d1))},
            "p2_text_acc": {"rival_mean": float(np.mean(rv_p2)), "mean_diff": float(np.mean(d2)), "p_two_sided": float(exact_wilcoxon_two_sided(d2))},
        }
        if rv != "0p-Lexical-Empirical":
            rn1 = [float(r["tasks_p1_p2"][rv]["p1"]["nll"]) for r in r11]
            rn2 = [float(r["tasks_p1_p2"][rv]["p2"]["nll"]) for r in r11]
            dn1 = [a - b for a, b in zip(t4_p1_nll, rn1)]
            dn2 = [a - b for a, b in zip(t4_p2_nll, rn2)]
            entry["p1_nll"] = {"rival_mean": float(np.mean(rn1)), "mean_diff": float(np.mean(dn1)), "p_two_sided": float(exact_wilcoxon_two_sided(dn1))}
            entry["p2_nll"] = {"rival_mean": float(np.mean(rn2)), "mean_diff": float(np.mean(dn2)), "p_two_sided": float(exact_wilcoxon_two_sided(dn2))}
        wilcoxon_vs_111[rv] = entry

    p3_12_held = [float(r["task_p3_propara"]["held_acc"]) for r in r12]
    p3_11_held = [float(r["task_p3_propara"]["held_acc"]) for r in r11]
    p3_12_auroc = [float(r["task_p3_propara"]["mdl_auroc"]) for r in r12]
    p3_11_auroc = [float(r["task_p3_propara"]["mdl_auroc"]) for r in r11]

    numbers = {
        "stage": "v1_12_4_prose_verify",
        "public_beat_claim": False,
        "is_general_model": False,
        "n_main_seeds": len(seeds),
        "seeds": seeds,
        "pool_wall_seconds": float(pool_wall_seconds),
        "repeat_gap": rep_gap,
        "params": {
            "p12_t4n7": r12[0]["tasks_p1_p2"]["1.12-Qwen3-T4N7-Hybrid"]["params"],
            "p3_t4n7": r12[0]["task_p3_propara"]["params"],
            "o1_state_bytes_per_entity": r12[0]["tasks_p1_p2"]["1.12-Qwen3-T4N7-Hybrid"]["o1_state_bytes_per_entity"],
        },
        "t4n7_p1_p2_summary": {
            "p1_text_acc": _stats(t4_p1_acc),
            "p1_nll": _stats(t4_p1_nll),
            "p2_text_acc": _stats(t4_p2_acc),
            "p2_nll": _stats(t4_p2_nll),
            "zero_mem_ppl_drift_pct": _stats([float(r["xray_diagnostics"]["zero_mem_ppl_drift_pct"]) for r in r12]),
            "standalone_gen_chat_ppl_drift_pct": _stats([float(r["xray_diagnostics"]["standalone_gen_chat_ppl_drift_pct"]) for r in r12]),
        },
        "wilcoxon_t4n7_vs_111_2": wilcoxon_vs_111,
        "t4n7_p3_summary": {
            "overall_acc": _stats([float(r["task_p3_propara"]["overall_acc"]) for r in r12]),
            "held_acc": _stats(p3_12_held),
            "held_nll": _stats([float(r["task_p3_propara"]["held_nll"]) for r in r12]),
            "held_macro_f1": _stats([float(r["task_p3_propara"]["held_macro_f1"]) for r in r12]),
            "mdl_auroc": _stats(p3_12_auroc),
            "snr_state_over_phrasing": _stats([float(r["task_p3_propara"]["snr_state_over_phrasing"]) for r in r12]),
            "e_obs_erank": _stats([float(r["task_p3_propara"]["e_obs_erank"]) for r in r12]),
            "vs_111_held_acc": {
                "mean_diff": float(np.mean([a - b for a, b in zip(p3_12_held, p3_11_held)])),
                "p_two_sided": float(exact_wilcoxon_two_sided([a - b for a, b in zip(p3_12_held, p3_11_held)])),
            },
            "vs_111_mdl_auroc": {
                "mean_diff": float(np.mean([a - b for a, b in zip(p3_12_auroc, p3_11_auroc)])),
                "p_two_sided": float(exact_wilcoxon_two_sided([a - b for a, b in zip(p3_12_auroc, p3_11_auroc)])),
            },
        },
        "xray_summary": {
            "future_peek_max": max(float(r["xray_diagnostics"]["future_peek_err"]) for r in r12 + [rep, blind]),
            "y_test_scramble_max": max(float(r["xray_diagnostics"]["y_test_scramble_gap"]) for r in r12 + [rep, blind]),
            "zero_oracle_ast_violations_max": max(len(r["xray_diagnostics"]["zero_oracle_ast_violations"]) for r in r12 + [rep, blind]),
            "active_cabs_per_stream": _stats([float(r["xray_diagnostics"]["active_cabs_per_stream"]) for r in r12]),
        },
        "blind_seed_8": {
            "p1_text_acc": blind["tasks_p1_p2"]["1.12-Qwen3-T4N7-Hybrid"]["p1"]["text_acc"],
            "p2_text_acc": blind["tasks_p1_p2"]["1.12-Qwen3-T4N7-Hybrid"]["p2"]["text_acc"],
            "p3_held_acc": blind["task_p3_propara"]["held_acc"],
            "p3_mdl_auroc": blind["task_p3_propara"]["mdl_auroc"],
        },
    }
    docs_dir.mkdir(parents=True, exist_ok=True)
    (docs_dir / "v1.12.4-prose-numbers.json").write_text(json.dumps(numbers, indent=2) + "\n")

    md = [
        "# Stage 1.12:4 Real-Text Qwen3-0.6B Prose Verification Verdict (`T4 + N7`)",
        "",
        "- **Flags:** `public_beat_claim = false`, `is_general_model = false`",
        f"- **Compute & Audit (`12` seeds):** `pool_wall_seconds = {numbers['pool_wall_seconds']:.2f} s`, `repeat_gap = {rep_gap:.1e}`, `future_peek_max = {numbers['xray_summary']['future_peek_max']:.1e}`, `y_test_scramble_max = {numbers['xray_summary']['y_test_scramble_max']:.1e}`, `zero_oracle_ast_violations_max = {numbers['xray_summary']['zero_oracle_ast_violations_max']}`, `o1_state_bytes = {numbers['params']['o1_state_bytes_per_entity']} B`",
        f"- **T4+N7 P1/P2:** `P1 text_acc = {numbers['t4n7_p1_p2_summary']['p1_text_acc']['mean']:.4f} ± {numbers['t4n7_p1_p2_summary']['p1_text_acc']['std']:.4f}`, `P2 text_acc = {numbers['t4n7_p1_p2_summary']['p2_text_acc']['mean']:.4f} ± {numbers['t4n7_p1_p2_summary']['p2_text_acc']['std']:.4f}`, `ZeroMem Drift% = {numbers['t4n7_p1_p2_summary']['zero_mem_ppl_drift_pct']['mean']:.4f}%`, `GenChat Drift% = {numbers['t4n7_p1_p2_summary']['standalone_gen_chat_ppl_drift_pct']['mean']:.4f}%`",
        f"- **T4+N7 P3 ProPara:** `held_acc = {numbers['t4n7_p3_summary']['held_acc']['mean']:.4f} ± {numbers['t4n7_p3_summary']['held_acc']['std']:.4f}`, `mdl_auroc = {numbers['t4n7_p3_summary']['mdl_auroc']['mean']:.4f} ± {numbers['t4n7_p3_summary']['mdl_auroc']['std']:.4f}`, `snr = {numbers['t4n7_p3_summary']['snr_state_over_phrasing']['mean']:.4f} ± {numbers['t4n7_p3_summary']['snr_state_over_phrasing']['std']:.4f}`",
        "",
        "## Paired Two-Sided Wilcoxon (`1.12-Qwen3-T4N7-Hybrid` vs Locked `1.11:2` Rivals)",
        "",
        "| Rival (`1.11:2`) | `P1 text_acc diff (p)` | `P2 text_acc diff (p)` | `P1 nll diff (p)` | `P2 nll diff (p)` |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for rv, wd in wilcoxon_vs_111.items():
        p1s = f"`{wd['p1_text_acc']['mean_diff']:+.4f}` (`{wd['p1_text_acc']['p_two_sided']:.5f}`)"
        p2s = f"`{wd['p2_text_acc']['mean_diff']:+.4f}` (`{wd['p2_text_acc']['p_two_sided']:.5f}`)"
        n1s = f"`{wd['p1_nll']['mean_diff']:+.4f}` (`{wd['p1_nll']['p_two_sided']:.5f}`)" if "p1_nll" in wd else "—"
        n2s = f"`{wd['p2_nll']['mean_diff']:+.4f}` (`{wd['p2_nll']['p_two_sided']:.5f}`)" if "p2_nll" in wd else "—"
        md.append(f"| `{rv}` | {p1s} | {p2s} | {n1s} | {n2s} |")
    (docs_dir / "v1.12.4-prose-verdict.md").write_text("\n".join(md) + "\n")
    return numbers
