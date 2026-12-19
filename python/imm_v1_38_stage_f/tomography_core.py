"""White-Box Mechanistic Tomography Core for IMM-PureLM (CPU-Only, Zero-Grad, Zero-Scaffold)."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
from typing import Any, Callable

import torch
from torch import nn
import torch.nn.functional as F
from tokenizers import Tokenizer

from imm_v1_11_1_stress.models import N_OPS
from imm_v1_36_scaling.models_1_36 import (
    D_KEY,
    D_STATE,
    D_VAL,
    K_CAB,
    K_STAGES,
    _alg_gate,
    enforce_strict_fp32,
    pack_spd8_upper,
    unpack_spd8_upper,
)
from imm_v1_38_precursor.models_1_38 import (
    _apply_rot_state,
    _apply_rot_vec,
    _fp64_head_linear,
    _fp64_linear,
    _fp64_tied_logits,
    _inv_unit_lower_16,
    build_v138_model,
)
from imm_v1_38_stage_d.tokenizer_codec import (
    DEFAULT_TOKENIZER_PATH as STAGE_D_TOKENIZER_PATH,
    StageDTokenizerCodec,
)
from imm_v1_38_stage_e import BOS_ID as E_BOS_ID, EOS_ID as E_EOS_ID, PAD_ID as E_PAD_ID, VOCAB_SIZE_E
from imm_v1_38_stage_e.e2_evaluators import compute_model_grad_sha256, compute_model_param_sha256
from imm_v1_38_stage_e.stage_e_corpus import DEFAULT_TOKENIZER_PUBLIC_PATH as STAGE_E_TOKENIZER_PATH

enforce_strict_fp32()

IMM_PURELM_CANDIDATE = "arch5_dft64_2rot1stat_bbarneg_par_l1_tied_p1"
PI_OVER_4 = 0.7853981633974483

CHECKPOINT_SPECS: dict[str, dict[str, Any]] = {
    "stage_c_M_1M": {
        "tier": "M_1M",
        "vocab_size": 2048,
        "stage": "stage_c",
        "path": "/data/imm_v1_38_stageb_run/jobs/M_1M__IMM-PureLM__s101/ckpt_latest.pt",
    },
    "stage_c_XL_10M": {
        "tier": "XL_10M",
        "vocab_size": 2048,
        "stage": "stage_c",
        "path": "/data/imm_v1_38_stageb_run/jobs/XL_10M__IMM-PureLM__s101/ckpt_latest.pt",
    },
    "stage_c_XXL_30M": {
        "tier": "XXL_30M",
        "vocab_size": 2048,
        "stage": "stage_c",
        "path": "/data/imm_v1_38_stageb_run/jobs/XXL_30M__IMM-PureLM__s101/ckpt_latest.pt",
    },
    "stage_e_M_1M": {
        "tier": "M_1M",
        "vocab_size": VOCAB_SIZE_E,
        "stage": "stage_e",
        "path": "/data/imm_v1_38_stage_e_run/jobs/e1_anchor_M1M_IMM-PureLM_s101/ckpts/ckpt_latest.pt",
    },
    "stage_e_XL_10M_50M": {
        "tier": "XL_10M",
        "vocab_size": VOCAB_SIZE_E,
        "stage": "stage_e",
        "path": "/data/imm_v1_38_stage_e_run/jobs/e1_anchor_XL10M_IMM-PureLM_s101/ckpts/ckpt_50M.pt",
    },
    "stage_e_XL_10M_100M": {
        "tier": "XL_10M",
        "vocab_size": VOCAB_SIZE_E,
        "stage": "stage_e",
        "path": "/data/imm_v1_38_stage_e_run/jobs/e1_anchor_XL10M_IMM-PureLM_s101/ckpts/ckpt_100M.pt",
    },
    "stage_e_XL_10M_200M": {
        "tier": "XL_10M",
        "vocab_size": VOCAB_SIZE_E,
        "stage": "stage_e",
        "path": "/data/imm_v1_38_stage_e_run/jobs/e1_anchor_XL10M_IMM-PureLM_s101/ckpts/ckpt_latest.pt",
    },
}

XRAY_ALLOWED_CHECKPOINTS: tuple[str, ...] = (
    "stage_e_M_1M",
    "stage_e_XL_10M_200M",
    "stage_c_M_1M",
    "stage_c_XL_10M",
)

BAND_RANGES: dict[str, tuple[int, int]] = {
    "low": (0, 11),
    "mid": (11, 21),
    "high": (21, 32),
}


class UnifiedTokenizerAdapter:
    """Unified deterministic tokenizer wrapper for both Stage C/D (2048) and Stage E (16384)."""

    def __init__(self, vocab_size: int) -> None:
        self.vocab_size = int(vocab_size)
        if self.vocab_size == 2048:
            self._kind = "stage_d"
            self._codec = StageDTokenizerCodec(STAGE_D_TOKENIZER_PATH)
            self._bpe: Tokenizer | None = None
            self.pad_id = 0
            self.bos_id = 1
            self.eos_id = 3
        elif self.vocab_size == VOCAB_SIZE_E:
            self._kind = "stage_e"
            self._codec = None
            if not STAGE_E_TOKENIZER_PATH.exists():
                raise FileNotFoundError(f"Stage E tokenizer missing: {STAGE_E_TOKENIZER_PATH}")
            self._bpe = Tokenizer.from_file(str(STAGE_E_TOKENIZER_PATH))
            self.pad_id = E_PAD_ID
            self.bos_id = E_BOS_ID
            self.eos_id = E_EOS_ID
        else:
            raise ValueError(f"Unsupported vocab_size={vocab_size}; expected 2048 or {VOCAB_SIZE_E}")

    def encode(self, text: str, add_bos: bool = False) -> list[int]:
        if self._kind == "stage_d":
            assert self._codec is not None
            ids = self._codec.encode(text)
        else:
            assert self._bpe is not None
            ids = [int(t) for t in self._bpe.encode(text).ids]
        if add_bos:
            return [self.bos_id] + ids
        return ids

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        if self._kind == "stage_d":
            assert self._codec is not None
            return self._codec.decode(ids, skip_special_tokens=skip_special_tokens)
        assert self._bpe is not None
        return self._bpe.decode([int(i) for i in ids], skip_special_tokens=skip_special_tokens)

    def id_to_token(self, tid: int) -> str:
        t = int(tid)
        if t == self.pad_id:
            return "<PAD>"
        if t == self.bos_id:
            return "<BOS>"
        if t == self.eos_id:
            return "<EOS>"
        if self._kind == "stage_d":
            assert self._codec is not None
            if 528 <= t < 784:
                b = bytes([t - 528])
                return repr(b.decode("utf-8", errors="replace"))[1:-1]
            s = self._codec.decode([t], skip_special_tokens=False)
            return s if s else f"<tok:{t}>"
        assert self._bpe is not None
        tok_s = self._bpe.id_to_token(t)
        if tok_s is None:
            return f"<tok:{t}>"
        decoded = self._bpe.decode([t], skip_special_tokens=False)
        return decoded if decoded else tok_s


@dataclass
class LoadedCheckpoint:
    checkpoint_id: str
    tier: str
    vocab_size: int
    stage: str
    ckpt_path: str
    ckpt_sha256: str
    param_sha256: str
    step: int
    tokens_done: int
    model: nn.Module
    tokenizer: UnifiedTokenizerAdapter
    strict_load: bool = True


@dataclass
class TomographyConfig:
    mode: str = "intact"
    mute_layer: int = 0
    mute_head: int = 0
    mute_booth: int = 0
    transplant_state: dict[str, torch.Tensor] | None = None
    transplant_layer: int = 0
    transplant_head: int = 0
    transplant_booth: int = 0
    ablate_band: str | None = None
    bypass_wy: bool = False
    record_per_token_cabinet: bool = True
    record_k_mem_seq: bool = False
    skip_l1: bool = False
    cached_h_l1: torch.Tensor | None = None
    compute_organ_logits: bool = True
    skip_logits: bool = False


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def load_imm_purelm_checkpoint(
    checkpoint_id: str,
    ckpt_path_override: Path | str | None = None,
) -> LoadedCheckpoint:
    """Strictly load a Stage C/D or Stage E IMM-PureLM checkpoint on CPU in eval/no_grad mode."""
    enforce_strict_fp32()
    if checkpoint_id not in CHECKPOINT_SPECS:
        raise ValueError(
            f"Unknown checkpoint_id={checkpoint_id!r}; expected one of {sorted(CHECKPOINT_SPECS.keys())}"
        )
    spec = CHECKPOINT_SPECS[checkpoint_id]
    ckpt_p = Path(ckpt_path_override) if ckpt_path_override is not None else Path(spec["path"])
    if not ckpt_p.exists():
        raise FileNotFoundError(f"Checkpoint not found for {checkpoint_id}: {ckpt_p}")

    ckpt_sha = _sha256_file(ckpt_p)
    raw = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    if not isinstance(raw, dict):
        raise RuntimeError(f"Unexpected checkpoint payload in {ckpt_p}")
    sd = raw.get("model_state_dict", raw.get("model", raw))
    if not isinstance(sd, dict):
        raise RuntimeError(f"Missing state_dict in {ckpt_p}")

    tier = str(spec["tier"])
    vocab_size = int(spec["vocab_size"])
    model = build_v138_model(
        IMM_PURELM_CANDIDATE,
        tier_name=tier,
        device="cpu",
        vocab_size=vocab_size,
        enforce_band=False,
    )
    model.load_state_dict(sd, strict=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    param_sha = compute_model_param_sha256(model)
    tokenizer = UnifiedTokenizerAdapter(vocab_size=vocab_size)
    return LoadedCheckpoint(
        checkpoint_id=checkpoint_id,
        tier=tier,
        vocab_size=vocab_size,
        stage=str(spec["stage"]),
        ckpt_path=str(ckpt_p),
        ckpt_sha256=ckpt_sha,
        param_sha256=param_sha,
        step=int(raw.get("step", -1)),
        tokens_done=int(raw.get("tokens_done", -1)),
        model=model,
        tokenizer=tokenizer,
        strict_load=True,
    )


def run_zero_grad_verified(
    model: nn.Module,
    fn: Callable[..., Any],
    *args: Any,
    **kwargs: Any,
) -> tuple[Any, dict[str, Any]]:
    """Execute fn strictly under torch.no_grad() and verify parameter SHA-256 is unchanged."""
    enforce_strict_fp32()
    was_training = bool(model.training)
    model.eval()
    if not all(p.grad is None for p in model.parameters()):
        raise RuntimeError("ZERO_GRAD_VIOLATION: non-None grad detected before tomography probe")
    sha_before = compute_model_param_sha256(model)
    grad_before = compute_model_grad_sha256(model)
    with torch.no_grad():
        if torch.is_grad_enabled():
            raise RuntimeError("ZERO_GRAD_VIOLATION: grad enabled inside torch.no_grad()")
        out = fn(*args, **kwargs)
    sha_after = compute_model_param_sha256(model)
    grad_after = compute_model_grad_sha256(model)
    if sha_before != sha_after:
        raise RuntimeError(f"ZERO_GRAD_VIOLATION: parameter SHA-256 mutated ({sha_before} != {sha_after})")
    if grad_before != grad_after:
        raise RuntimeError(f"ZERO_GRAD_VIOLATION: grad SHA-256 mutated ({grad_before} != {grad_after})")
    if was_training:
        model.train()
    return out, {"zero_grad_enforced": True, "param_sha256": sha_after}


def _apply_bandpass_mask_qk(
    q: torch.Tensor,
    k: torch.Tensor,
    ablate_band: str | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero selected SO(2) rotary frequency plane pairs on q and k (q/k shape [..., D_k])."""
    if ablate_band is None:
        return q, k
    if ablate_band not in BAND_RANGES:
        raise ValueError(f"Unknown ablate_band={ablate_band!r}; expected {tuple(BAND_RANGES.keys())}")
    lo, hi = BAND_RANGES[ablate_band]
    d_k = int(q.shape[-1])
    n_pairs = d_k // 2
    pair_idx = torch.arange(n_pairs, device=q.device)
    keep_pair = (pair_idx < lo) | (pair_idx >= hi)
    keep_dim = keep_pair.unsqueeze(-1).expand(n_pairs, 2).reshape(d_k)
    q_out = torch.where(keep_dim, q, q.new_zeros(()))
    k_out = torch.where(keep_dim, k, k.new_zeros(()))
    return q_out, k_out


def _instrumented_l0_rot(
    l0_mod: nn.Module,
    hidden: torch.Tensor,
    valid_tok: torch.Tensor,
    init_state: torch.Tensor | None,
    cfg: TomographyConfig,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Instrumented L0 rotary-monoid forward returning (h_l0, delta_l0_rot, delta_l0_ffn, s_next)."""
    b, t_len, d_model = hidden.shape
    dev = hidden.device
    dtype = hidden.dtype
    v_f = valid_tok.unsqueeze(-1).to(dtype=dtype)

    if cfg.mode == "l1_only_l0_wiped":
        zero_delta = torch.zeros_like(hidden)
        s_zero = torch.zeros((b, l0_mod.h_r, l0_mod.d_k, l0_mod.d_v), device=dev, dtype=dtype)
        return hidden * v_f, zero_delta, zero_delta, s_zero

    ablate_band = cfg.ablate_band
    if cfg.mode == "bandpass_l0" and ablate_band is None:
        ablate_band = "low"
    bypass_wy = bool(cfg.bypass_wy or (cfg.mode == "bypass_wy"))

    x_in = l0_mod.ln1(hidden * v_f) * v_f
    q = F.normalize(_fp64_linear(x_in, l0_mod.wq).view(b, t_len, l0_mod.h_r, l0_mod.d_k), p=2, dim=-1, eps=1e-6)
    k = F.normalize(_fp64_linear(x_in, l0_mod.wk).view(b, t_len, l0_mod.h_r, l0_mod.d_k), p=2, dim=-1, eps=1e-6)
    q, k = _apply_bandpass_mask_qk(q, k, ablate_band)
    v = _fp64_linear(x_in, l0_mod.wv).view(b, t_len, l0_mod.h_r, l0_mod.d_v)
    gamma = torch.sigmoid(_fp64_linear(x_in, l0_mod.w_gamma))
    beta_raw = torch.sigmoid(_fp64_linear(x_in, l0_mod.w_beta))
    beta = (2.0 * beta_raw) if l0_mod.delta_rule else beta_raw

    v_mask = valid_tok.unsqueeze(-1)
    gamma = torch.where(v_mask, gamma, gamma.new_ones(()))
    beta = torch.where(v_mask, beta, beta.new_zeros(()))
    q = q * v_mask.unsqueeze(-1).to(dtype=dtype)
    k = k * v_mask.unsqueeze(-1).to(dtype=dtype)
    v = v * v_mask.unsqueeze(-1).to(dtype=dtype)

    s_prev_fp32 = (
        torch.zeros((b, l0_mod.h_r, l0_mod.d_k, l0_mod.d_v), device=dev, dtype=dtype)
        if init_state is None
        else init_state
    )

    scan_dtype = torch.float64
    q64 = q.to(dtype=scan_dtype)
    k64 = k.to(dtype=scan_dtype)
    v64 = v.to(dtype=scan_dtype)
    gamma64 = gamma.to(dtype=scan_dtype)
    beta64 = beta.to(dtype=scan_dtype)
    s_prev = s_prev_fp32.to(dtype=scan_dtype)
    theta64 = l0_mod.rot_theta.to(dtype=scan_dtype)
    use_delta = bool(l0_mod.delta_rule and (not bypass_wy))

    if t_len == 1:
        c_step = valid_tok.to(dtype=scan_dtype).view(b, 1, 1)
        ang = c_step * theta64.unsqueeze(0)
        k_hat = _apply_rot_vec(k64[:, 0], -ang)
        q_hat = _apply_rot_vec(q64[:, 0], -ang)
        g0 = gamma64[:, 0].view(b, l0_mod.h_r, 1)
        b0 = beta64[:, 0].view(b, l0_mod.h_r, 1)
        v0 = v64[:, 0]
        if use_delta:
            ks = torch.einsum("bhk,bhkv->bhv", k_hat, s_prev)
            u0 = b0 * (v0 - g0 * ks)
        else:
            u0 = b0 * v0
        s_hat = g0.unsqueeze(-1) * s_prev + k_hat.unsqueeze(-1) * u0.unsqueeze(-2)
        o_step = torch.einsum("bhk,bhkv->bhv", q_hat, s_hat)
        s_next64 = _apply_rot_state(s_hat, ang)
        out_rot64 = o_step.unsqueeze(1).reshape(b, 1, l0_mod.h_r * l0_mod.d_v)
    else:
        c_sz = l0_mod.chunk_size
        rem = t_len % c_sz
        pad_r = (c_sz - rem) % c_sz
        if pad_r > 0:
            valid_p = F.pad(valid_tok, (0, pad_r), value=False)
            q_p = F.pad(q64, (0, 0, 0, 0, 0, pad_r), value=0.0)
            k_p = F.pad(k64, (0, 0, 0, 0, 0, pad_r), value=0.0)
            v_p = F.pad(v64, (0, 0, 0, 0, 0, pad_r), value=0.0)
            g_p = F.pad(gamma64, (0, 0, 0, pad_r), value=1.0)
            b_p = F.pad(beta64, (0, 0, 0, pad_r), value=0.0)
        else:
            valid_p, q_p, k_p, v_p, g_p, b_p = valid_tok, q64, k64, v64, gamma64, beta64

        n_c = int(valid_p.shape[1]) // c_sz
        valid_c = valid_p.view(b, n_c, c_sz)
        c_idx = torch.cumsum(valid_c.to(dtype=scan_dtype), dim=-1)
        angles_c = -(c_idx.view(b, n_c, 1, c_sz, 1) * theta64.view(1, 1, l0_mod.h_r, 1, -1))
        exit_angles = c_idx[:, :, -1].view(b, n_c, 1, 1) * theta64.view(1, 1, l0_mod.h_r, -1)

        q_c = _apply_rot_vec(q_p.view(b, n_c, c_sz, l0_mod.h_r, l0_mod.d_k).transpose(2, 3), angles_c)
        k_c = _apply_rot_vec(k_p.view(b, n_c, c_sz, l0_mod.h_r, l0_mod.d_k).transpose(2, 3), angles_c)
        v_c = v_p.view(b, n_c, c_sz, l0_mod.h_r, l0_mod.d_v).transpose(2, 3)
        g_c = g_p.view(b, n_c, c_sz, l0_mod.h_r).transpose(2, 3)
        b_c = b_p.view(b, n_c, c_sz, l0_mod.h_r).transpose(2, 3)

        log_g = torch.log(g_c + 1e-12)
        cs = torch.cumsum(log_g, dim=-1)
        diff = cs.unsqueeze(-1) - cs.unsqueeze(-2)
        g_mat = torch.exp(torch.where(l0_mod.tril_bool_16, diff, diff.new_zeros(()))) * l0_mod.tril_bool_16.to(
            dtype=scan_dtype
        )
        g_pref = torch.exp(cs)
        g_end = torch.exp(cs[..., -1:] - cs)
        g_tot = torch.exp(cs[..., -1])

        qk = torch.matmul(q_c, k_c.transpose(-1, -2))
        a_qk = qk * g_mat
        q_g = q_c * g_pref.unsqueeze(-1)
        k_end = k_c * g_end.unsqueeze(-1)

        if use_delta:
            g_strict = g_mat * l0_mod.tril_strict_16.to(dtype=scan_dtype)
            kk = torch.matmul(k_c, k_c.transpose(-1, -2))
            m_strict = b_c.unsqueeze(-1) * g_strict * kk
            t_inv = _inv_unit_lower_16(m_strict)
            w_all = torch.matmul(t_inv, b_c.unsqueeze(-1) * v_c)
            p_k = torch.matmul(t_inv, (b_c * g_pref).unsqueeze(-1) * k_c)
            outs_c: list[torch.Tensor] = []
            for ci in range(n_c):
                u_c = w_all[:, ci] - torch.matmul(p_k[:, ci], s_prev)
                o_c = torch.matmul(q_g[:, ci], s_prev) + torch.matmul(a_qk[:, ci], u_c)
                s_hat_last = g_tot[:, ci].unsqueeze(-1).unsqueeze(-1) * s_prev + torch.matmul(
                    k_end[:, ci].transpose(-1, -2), u_c
                )
                s_prev = _apply_rot_state(s_hat_last, exit_angles[:, ci])
                outs_c.append(o_c)
        else:
            bv_c = b_c.unsqueeze(-1) * v_c
            intra_all = torch.matmul(a_qk, bv_c)
            kv_end_all = torch.matmul(k_end.transpose(-1, -2), bv_c)
            outs_c = []
            for ci in range(n_c):
                o_c = torch.matmul(q_g[:, ci], s_prev) + intra_all[:, ci]
                s_hat_last = g_tot[:, ci].unsqueeze(-1).unsqueeze(-1) * s_prev + kv_end_all[:, ci]
                s_prev = _apply_rot_state(s_hat_last, exit_angles[:, ci])
                outs_c.append(o_c)

        s_next64 = s_prev
        out_full = torch.cat(outs_c, dim=2).transpose(1, 2).reshape(b, n_c * c_sz, l0_mod.h_r * l0_mod.d_v)
        out_rot64 = out_full[:, :t_len, :]

    out_rot = out_rot64.to(dtype=dtype)
    s_next = s_next64.to(dtype=dtype)
    delta_l0_rot = _fp64_linear(l0_mod.ln_rot(out_rot), l0_mod.wo) * v_f
    h_mid = (hidden + delta_l0_rot) * v_f
    delta_l0_ffn = l0_mod.ff2(F.gelu(l0_mod.ff1(l0_mod.ln2(h_mid)))) * v_f
    h_out = (h_mid + delta_l0_ffn) * v_f
    return h_out, delta_l0_rot, delta_l0_ffn, s_next


def _batched_monoid_step(
    v0: torch.Tensor,
    erase_logit: torch.Tensor,
    p_anc: torch.Tensor,
    m: torch.Tensor,
    torus_w: torch.Tensor,
    g_roots: torch.Tensor,
    w_xattn_q: torch.Tensor,
    w_xattn_k: torch.Tensor,
    w_xattn_v: torch.Tensor,
    gamma_attn: torch.Tensor,
    c_cb: torch.Tensor,
    p_cb: torch.Tensor,
    phi: torch.Tensor,
    psi: torch.Tensor,
    a_t: torch.Tensor,
    el_slots: torch.Tensor,
    mute_mask_b: torch.Tensor | None,
    eye_d: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Batched [N = B*H] FP64 exact J2 8-stage affine monoid + analytical torus + XAttn over el."""
    n = int(v0.shape[0])
    dev = v0.device
    dt = torch.float64

    a_v = a_t.view(n, 1)
    theta = a_v * torch.bmm(phi, m.unsqueeze(-1)).squeeze(-1)
    sig_e = torch.sigmoid(erase_logit + torch.bmm(psi, m.unsqueeze(-1)).squeeze(-1))
    erase_eff = a_v * sig_e

    th_m = torch.tanh(m)
    dth_dm = 1.0 - th_m * th_m
    half_a = 0.5 * a_v.unsqueeze(-1)
    p_eff = p_anc + half_a * th_m.unsqueeze(-1) * p_cb
    dp_dm = half_a * dth_dm.unsqueeze(-1) * p_cb
    sig_cb = torch.sigmoid(c_cb + (p_eff * p_cb).sum(dim=-1) / 8.0)
    dsig_dp_dot = sig_cb * (1.0 - sig_cb) * (p_cb * dp_dm).sum(dim=-1) / 8.0
    gate_base = 0.25 * sig_cb + 0.75 * (th_m * th_m)
    dgate_dm = 0.25 * dsig_dp_dot + 1.5 * th_m * dth_dm

    rho_eff = erase_eff * gate_base
    c_keep = 1.0 - rho_eff

    # Precompute Cayley operators for stages k = 4..7 in one batched linalg.solve
    ak_47 = theta[:, 4:8].view(n, 4, 1, 1) * g_roots  # [N, 4, 32, 32]
    r_47 = torch.linalg.solve(eye_d - 0.5 * ak_47, eye_d + 0.5 * ak_47)
    a_sq_47 = torch.matmul(ak_47, ak_47)
    inv_a_sq_47 = eye_d - 0.25 * a_sq_47  # [N, 4, 32, 32]

    eye_k = torch.eye(K_STAGES, device=dev, dtype=dt)
    x = torch.cat([v0.unsqueeze(-1), v0.new_zeros(n, D_STATE, K_STAGES)], dim=-1)  # [N, 32, 9]

    for k in range(K_STAGES):
        if k < 4:
            sl = 8 * k
            w_k = torus_w[:, k, :]  # [N, 4]
            ang_k = theta[:, k : k + 1] * w_k  # [N, 4]
            c_k = torch.cos(ang_k).unsqueeze(-1)  # [N, 4, 1]
            s_k = torch.sin(ang_k).unsqueeze(-1)  # [N, 4, 1]
            x_blk = x[:, sl : sl + 8, :].view(n, 4, 2, 9)
            xe = x_blk[:, :, 0, :]
            xo = x_blk[:, :, 1, :]
            ye = c_k * xe - s_k * xo
            yo = s_k * xe + c_k * xo
            rk_blk = torch.stack([ye, yo], dim=2).view(n, 8, 9)
            rk_x = torch.cat([x[:, :sl, :], rk_blk, x[:, sl + 8 :, :]], dim=1)
            r_v = rk_x[..., 0]
            rk_j = rk_x[..., 1:]
            rv_blk = r_v[:, sl : sl + 8].view(n, 4, 2)
            g_blk = torch.stack([-w_k * rv_blk[:, :, 1], w_k * rv_blk[:, :, 0]], dim=2).view(n, 8)
            u_k = torch.cat(
                [r_v.new_zeros(n, sl), g_blk, r_v.new_zeros(n, D_STATE - sl - 8)],
                dim=1,
            )
        else:
            k4 = k - 4
            rk_x = torch.bmm(r_47[:, k4], x)
            r_v = rk_x[..., 0]
            rk_j = rk_x[..., 1:]
            g_rv = torch.bmm(r_v.unsqueeze(1), g_roots[:, k4].transpose(-1, -2)).squeeze(1)
            u_k = torch.linalg.solve(inv_a_sq_47[:, k4], g_rv.unsqueeze(-1)).squeeze(-1)

        ek = eye_k[k]
        ee_k = erase_eff[:, k : k + 1]
        se_k = sig_e[:, k : k + 1]
        d_rho_k = ee_k * (1.0 - se_k) * psi[:, k, :] * gate_base[:, k : k + 1] + (
            ee_k * dgate_dm[:, k : k + 1]
        ) * ek.unsqueeze(0)
        d_theta_k = a_v * phi[:, k, :]

        ck_k = c_keep[:, k : k + 1]
        j_upd = (
            ck_k.unsqueeze(-1) * rk_j
            + (ck_k * u_k).unsqueeze(-1) * d_theta_k.unsqueeze(1)
            + (p_eff[:, k] - r_v).unsqueeze(-1) * d_rho_k.unsqueeze(1)
            + (rho_eff[:, k : k + 1] * dp_dm[:, k]).unsqueeze(-1) * ek.view(1, 1, K_STAGES)
        )
        v_upd = ck_k * r_v + rho_eff[:, k : k + 1] * p_eff[:, k]

        if k == 3:
            q = torch.einsum("nd,nqd->nq", v_upd, w_xattn_q)
            kp = torch.einsum("njd,nqd->njq", el_slots, w_xattn_k)
            vp = torch.einsum("njd,nvd->njv", el_slots, w_xattn_v)
            scores = torch.einsum("nq,njq->nj", q, kp) / 4.0
            if mute_mask_b is not None:
                scores = torch.where(mute_mask_b, scores.new_full((), -1e9), scores)
            attn_w = torch.softmax(scores, dim=-1)
            if mute_mask_b is not None:
                attn_w = torch.where(mute_mask_b, attn_w.new_zeros(()), attn_w)
            g_att = gamma_attn.view(n, 1)
            v_upd = v_upd + g_att * torch.einsum("nj,njv->nv", attn_w, vp)
            k_bar = (attn_w.unsqueeze(-1) * kp).sum(dim=1, keepdim=True)
            dk = kp - k_bar
            dq = torch.einsum("ndk,nqd->nkq", j_upd, w_xattn_q)
            d_score = torch.einsum("nkq,njq->nkj", dq, dk) / 4.0
            d_w = d_score * attn_w.unsqueeze(1)
            d_ctx = torch.einsum("nkj,njv->nvk", d_w, vp)
            j_upd = j_upd + g_att.unsqueeze(-1) * d_ctx
        x = torch.cat([v_upd.unsqueeze(-1), j_upd], dim=-1)
    return x[..., 0], x[..., 1:]


def _apply_spd8_intervention(
    lam: torch.Tensor,
    mode: str,
    eye8: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute Sigma = inv(Lambda) and apply F4 SPD8 covariance interventions cleanly with strict Cholesky validity."""
    dt = torch.float64
    n = int(lam.shape[0])
    lam_sym = 0.5 * (lam + lam.transpose(-1, -2)) + 1e-8 * eye8.unsqueeze(0)
    l_chol = torch.linalg.cholesky(lam_sym)
    sigma_raw = torch.cholesky_inverse(l_chol)
    sigma_sym = 0.5 * (sigma_raw + sigma_raw.transpose(-1, -2))

    if mode == "diag_spd8_only":
        diag_s = torch.diagonal(sigma_sym, dim1=-2, dim2=-1)
        diag_safe = torch.where(diag_s > 1e-6, diag_s, diag_s.new_full((), 1e-6))
        sigma_eff = torch.diag_embed(diag_safe)
        lam_eff = torch.diag_embed(1.0 / diag_safe)
    elif mode == "iso_spd8":
        tr_mean = torch.diagonal(sigma_sym, dim1=-2, dim2=-1).sum(dim=-1, keepdim=True) / float(K_STAGES)
        tr_safe = torch.where(tr_mean > 1e-6, tr_mean, tr_mean.new_full((), 1e-6))
        sigma_eff = tr_safe.unsqueeze(-1) * eye8.unsqueeze(0).expand(n, K_STAGES, K_STAGES)
        lam_eff = (1.0 / tr_safe).unsqueeze(-1) * eye8.unsqueeze(0).expand(n, K_STAGES, K_STAGES)
    elif mode == "identity_spd8":
        sigma_eff = eye8.unsqueeze(0).expand(n, K_STAGES, K_STAGES).clone()
        lam_eff = eye8.unsqueeze(0).expand(n, K_STAGES, K_STAGES).clone()
    else:
        sigma_eff = sigma_sym
        lam_eff = 0.5 * (lam + lam.transpose(-1, -2))

    l_eff = torch.linalg.cholesky(0.5 * (lam_eff + lam_eff.transpose(-1, -2)) + 1e-8 * eye8.unsqueeze(0))
    logdet_lam = 2.0 * torch.log(torch.diagonal(l_eff, dim1=-2, dim2=-1)).sum(dim=-1)
    return lam_eff.to(dtype=dt), sigma_eff.to(dtype=dt), logdet_lam.to(dtype=dt)


def _instrumented_l1_cabinet(
    l1_mod: nn.Module,
    h_blk: torch.Tensor,
    valid_blk: torch.Tensor,
    init_state: tuple[torch.Tensor, ...] | None,
    cfg: TomographyConfig,
    layer_idx: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, tuple[torch.Tensor, ...], dict[str, torch.Tensor]]:
    """Batched pure-PyTorch instrumented L1 SPD8 8-booth cabinet matching reference_cabinet_v136_rollout."""
    b, t_len, _ = h_blk.shape
    h_cab = int(l1_mod.h_cab)
    dev = h_blk.device
    out_dt = h_blk.dtype
    dt = torch.float64
    v_f = valid_blk.unsqueeze(-1).to(dtype=out_dt)
    v_f_4d = valid_blk.view(b, 1, t_len, 1).to(dtype=out_dt)

    if cfg.mode == "l0_only":
        zero_delta = torch.zeros_like(h_blk)
        state_out = init_state if init_state is not None else (
            torch.zeros(b, h_cab, device=dev, dtype=out_dt),
            torch.zeros(b, h_cab, K_CAB, device=dev, dtype=out_dt),
            l1_mod.K_anchor.unsqueeze(0).expand(b, h_cab, K_CAB, D_KEY).clone(),
            torch.zeros(b, h_cab, K_CAB, D_VAL, device=dev, dtype=out_dt),
            torch.zeros(b, h_cab, K_CAB, K_STAGES, device=dev, dtype=out_dt),
            torch.zeros(b, h_cab, K_STAGES, device=dev, dtype=out_dt),
            pack_spd8_upper(float(l1_mod.gamma_prior) * torch.eye(K_STAGES, device=dev, dtype=out_dt).view(1, 1, K_STAGES, K_STAGES).expand(b, h_cab, K_STAGES, K_STAGES)),
            torch.zeros(b, h_cab, D_STATE, device=dev, dtype=out_dt),
            torch.zeros(b, h_cab, D_STATE, K_STAGES, device=dev, dtype=out_dt),
            torch.zeros(b, h_cab, dtype=torch.bool, device=dev),
        )
        eye8_t = torch.eye(K_STAGES, device=dev, dtype=out_dt)
        telem = {
            "write_gate": torch.zeros(b, h_cab, t_len, device=dev, dtype=out_dt),
            "r_write": torch.zeros(b, h_cab, t_len, K_CAB, device=dev, dtype=out_dt),
            "p_read": torch.zeros(b, h_cab, t_len, K_CAB, device=dev, dtype=out_dt),
            "r_bar": torch.zeros(b, h_cab, t_len, device=dev, dtype=out_dt),
            "innovation_mahalanobis_sq": torch.zeros(b, h_cab, t_len, device=dev, dtype=out_dt),
            "delta_logdet_lambda": torch.zeros(b, h_cab, t_len, device=dev, dtype=out_dt),
            "vip_repulsion": torch.zeros(b, h_cab, t_len, device=dev, dtype=out_dt),
            "mu_8": torch.zeros(b, h_cab, t_len, K_STAGES, device=dev, dtype=out_dt),
            "mu_8x8": torch.zeros(b, h_cab, t_len, K_CAB, K_STAGES, device=dev, dtype=out_dt),
            "Sigma_8x8": eye8_t.view(1, 1, 1, K_STAGES, K_STAGES).expand(b, h_cab, t_len, K_STAGES, K_STAGES).clone(),
            "trace_sigma": torch.full((b, h_cab, t_len), float(K_STAGES), device=dev, dtype=out_dt),
            "occ_seq": torch.zeros(b, h_cab, t_len, K_CAB, device=dev, dtype=out_dt),
            "Sigma_T": eye8_t.view(1, 1, K_STAGES, K_STAGES).expand(b, h_cab, K_STAGES, K_STAGES).clone(),
            "mu_T": torch.zeros(b, h_cab, K_STAGES, device=dev, dtype=out_dt),
            "el_T": torch.zeros(b, h_cab, K_CAB, K_STAGES, device=dev, dtype=out_dt),
            "K_mem_T": state_out[2].clone(),
            "V_mem_T": state_out[3].clone(),
            "occ_T": state_out[1].clone(),
        }
        return h_blk * v_f, zero_delta, zero_delta, state_out, telem

    v_seq, u_seq, _ = l1_mod.encode_dual(h_blk, valid_blk)
    base_ops, g_roots_raw, phi_mat, psi_mat = l1_mod._get_stationary_tensors()

    bw = torch.softmax(_fp64_head_linear(u_seq, l1_mod.w_base), dim=-1)
    bw64 = bw.to(dtype=dt)
    v64 = v_seq.to(dtype=dt)
    base64 = base_ops.to(dtype=dt)
    v0_64 = bw64[..., 0:1] * torch.matmul(v64, base64[:, 0].transpose(-1, -2))
    for r_idx in range(1, N_OPS):
        v0_64 = v0_64 + bw64[..., r_idx : r_idx + 1] * torch.matmul(v64, base64[:, r_idx].transpose(-1, -2))
    v0_seq = v0_64.to(dtype=v_seq.dtype)

    alpha = torch.sigmoid(_fp64_head_linear(u_seq, l1_mod.w_gate))
    erase_logit = _fp64_head_linear(u_seq, l1_mod.w_erase)
    aw = torch.softmax(_fp64_head_linear(u_seq, l1_mod.w_anchor), dim=-1)
    p_anc = torch.einsum("bhtr,hrkd->bhtkd", aw.to(dtype=dt), l1_mod.anchor_bank.to(dtype=dt)).to(dtype=out_dt)
    route_lie = torch.softmax(_fp64_head_linear(u_seq, l1_mod.w_route), dim=-1)

    pi_m = torch.softmax(_fp64_head_linear(u_seq, l1_mod.w_cluster), dim=-1)
    pi64 = pi_m.to(dtype=dt)
    c_cb = torch.einsum("bhtm,hmk->bhtk", pi64, l1_mod.C_m.to(dtype=dt)).to(dtype=out_dt)
    p_cb = torch.einsum("bhtm,hmkd->bhtkd", pi64, l1_mod.P_km.to(dtype=dt)).to(dtype=out_dt)

    phi_mix = torch.softmax(_fp64_head_linear(u_seq, l1_mod.w_phi_mix), dim=-1)
    phi_dyn = (
        torch.diag_embed(alpha.to(dtype=dt))
        + torch.einsum("bhtr,hrkl->bhtkl", phi_mix.to(dtype=dt), phi_mat.to(dtype=dt))
    ).to(dtype=out_dt)

    psi_mix = torch.softmax(_fp64_head_linear(u_seq, l1_mod.w_psi_mix), dim=-1)
    psi_dyn = torch.einsum("bhtr,hrkl->bhtkl", psi_mix.to(dtype=dt), psi_mat.to(dtype=dt)).to(dtype=out_dt)

    z_patron = l1_mod.compute_patron_logit(h_blk)
    z_vip = _fp64_head_linear(u_seq, l1_mod.kv_w_vip).squeeze(-1)
    z_turn = _fp64_head_linear(u_seq, l1_mod.kv_w_turn).squeeze(-1)

    k_t = F.normalize(_fp64_head_linear(u_seq, l1_mod.kv_wk), p=2, dim=-1, eps=1e-6)
    q_t = F.normalize(_fp64_head_linear(u_seq, l1_mod.kv_wq), p=2, dim=-1, eps=1e-6)
    v_t = _fp64_head_linear(v_seq, l1_mod.kv_wv)
    z_slot_raw = _fp64_head_linear(u_seq, l1_mod.kv_wz)
    z_c = z_slot_raw - z_slot_raw.mean(dim=-1, keepdim=True)
    z_slot = z_c * torch.rsqrt(1.0 + (z_c / 3.0) * (z_c / 3.0))
    z_read = _fp64_head_linear(u_seq, l1_mod.kv_wz_read)
    gamma_t = _alg_gate(_fp64_head_linear(u_seq, l1_mod.kv_w_gamma).squeeze(-1))
    u_slot = _fp64_head_linear(u_seq, l1_mod.kv_w_u)

    n = b * h_cab
    eye_k = torch.eye(K_STAGES, device=dev, dtype=dt)
    eye_d = torch.eye(D_STATE, device=dev, dtype=dt).unsqueeze(0).unsqueeze(0)
    g_eye = float(l1_mod.gamma_prior) * eye_k.view(1, K_STAGES, K_STAGES)
    slot_angles = PI_OVER_4 * torch.arange(K_CAB, device=dev, dtype=dt).view(1, K_CAB)

    # Expand per-head parameters across batch -> [N = B*H_cab, ...]
    def _exp_h(x: torch.Tensor) -> torch.Tensor:
        return x.unsqueeze(0).expand(b, *x.shape).reshape(n, *x.shape[1:]).to(dtype=dt)

    rho_h = torch.sigmoid(_exp_h(l1_mod.theta_rho))
    kap64 = _exp_h(l1_mod.kappa_ptr)
    wkv2lie64 = _exp_h(l1_mod.W_kv2lie)
    c_h = 8.0 * torch.sigmoid(_exp_h(l1_mod.theta_C))
    kappa_m = torch.log1p(torch.exp(_exp_h(l1_mod.theta_kappa)))
    gamma_vip = torch.log1p(torch.exp(_exp_h(l1_mod.theta_vip)))
    eta_vip64 = _exp_h(l1_mod.eta_vip)
    b_bar64 = _exp_h(l1_mod.b_bar)
    b_open64 = _exp_h(l1_mod.b_open)
    theta_q64 = _exp_h(l1_mod.theta_q)
    gamma_attn64 = _exp_h(l1_mod.gamma_attn)
    w_xattn_q64 = _exp_h(l1_mod.w_xattn_q)
    w_xattn_k64 = _exp_h(l1_mod.w_xattn_k)
    w_xattn_v64 = _exp_h(l1_mod.w_xattn_v)
    g_roots64 = _exp_h(g_roots_raw)
    torus_w64 = torch.stack(
        [l1_mod.torus_theta[:, k_i, 4 * k_i : 4 * k_i + 4] for k_i in range(4)],
        dim=1,
    )
    torus_w64 = _exp_h(torus_w64)

    if init_state is None:
        phi_ptr = torch.zeros(n, device=dev, dtype=dt)
        occ = torch.zeros(n, K_CAB, device=dev, dtype=dt)
        k_mem = _exp_h(l1_mod.K_anchor).clone()
        v_mem = torch.zeros(n, K_CAB, D_VAL, device=dev, dtype=dt)
        el = torch.zeros(n, K_CAB, K_STAGES, device=dev, dtype=dt)
        mu = torch.zeros(n, K_STAGES, device=dev, dtype=dt)
        lam = g_eye.expand(n, K_STAGES, K_STAGES).clone()
        v_prev = torch.zeros(n, D_STATE, device=dev, dtype=dt)
        jac_prev = torch.zeros(n, D_STATE, K_STAGES, device=dev, dtype=dt)
        started = torch.zeros(n, dtype=torch.bool, device=dev)
    else:
        phi_0, occ_0, km_0, vm_0, el_0, mu_0, lam_in_0, vp_0, jp_0, st_0 = init_state
        lam_0 = unpack_spd8_upper(lam_in_0) if (lam_in_0.dim() >= 1 and lam_in_0.shape[-1] == 36) else lam_in_0
        phi_ptr = phi_0.reshape(n).to(dtype=dt).clone()
        occ = occ_0.reshape(n, K_CAB).to(dtype=dt).clone()
        k_mem = km_0.reshape(n, K_CAB, D_KEY).to(dtype=dt).clone()
        v_mem = vm_0.reshape(n, K_CAB, D_VAL).to(dtype=dt).clone()
        el = el_0.reshape(n, K_CAB, K_STAGES).to(dtype=dt).clone()
        mu = mu_0.reshape(n, K_STAGES).to(dtype=dt).clone()
        lam = lam_0.reshape(n, K_STAGES, K_STAGES).to(dtype=dt).clone()
        lam = 0.5 * (lam + lam.transpose(-1, -2))
        v_prev = vp_0.reshape(n, D_STATE).to(dtype=dt).clone()
        jac_prev = jp_0.reshape(n, D_STATE, K_STAGES).to(dtype=dt).clone()
        started = st_0.reshape(n).to(dtype=torch.bool).clone()

    # Optional mute_booth mask [N, 8]
    mute_mask_n: torch.Tensor | None = None
    if cfg.mode == "mute_booth" and int(cfg.mute_layer) == int(layer_idx):
        mh = int(cfg.mute_head)
        mb = int(cfg.mute_booth)
        m_bh = torch.zeros((b, h_cab, K_CAB), dtype=torch.bool, device=dev)
        if 0 <= mh < h_cab and 0 <= mb < K_CAB:
            m_bh[:, mh, mb] = True
            mute_mask_n = m_bh.reshape(n, K_CAB)
            occ = torch.where(mute_mask_n, occ.new_zeros(()), occ)
            v_mem = torch.where(mute_mask_n.unsqueeze(-1), v_mem.new_zeros(()), v_mem)
            el = torch.where(mute_mask_n.unsqueeze(-1), el.new_zeros(()), el)

    lam, sigma_cur, logdet_prev = _apply_spd8_intervention(lam, cfg.mode, eye_k)

    fp = float(l1_mod.rho_persist)
    fp2 = fp * fp
    alpha_p = 1.0 - fp
    one_m_fp2 = 1.0 - fp2
    k_anchor = _exp_h(l1_mod.K_anchor)
    lambda_eq = float(l1_mod.lambda_eq)
    damping = float(l1_mod.damping)
    temp_r = float(l1_mod.temp_r)

    # Flatten [B, H_cab, T, ...] -> [N, T, ...] in float64
    def _to_nt(x: torch.Tensor) -> torch.Tensor:
        return x.reshape(n, t_len, *x.shape[3:]).to(dtype=dt)

    v_seq_n = _to_nt(v_seq)
    v0_seq_n = _to_nt(v0_seq)
    erase_n = _to_nt(erase_logit)
    p_anc_n = _to_nt(p_anc)
    c_cb_n = _to_nt(c_cb)
    p_cb_n = _to_nt(p_cb)
    phi_n = _to_nt(phi_dyn)
    psi_n = _to_nt(psi_dyn)
    route_n = _to_nt(route_lie)
    z_pat_n = _to_nt(z_patron)
    z_vip_n = _to_nt(z_vip)
    z_turn_n = _to_nt(z_turn)
    k_n = _to_nt(k_t)
    q_n = _to_nt(q_t)
    v_n = _to_nt(v_t)
    zs_n = _to_nt(z_slot)
    zr_n = _to_nt(z_read)
    gam_n = _to_nt(gamma_t)
    us_n = _to_nt(u_slot)
    valid_nh = valid_blk.unsqueeze(1).expand(b, h_cab, t_len).reshape(n, t_len)

    v_hats: list[torch.Tensor] = []
    v_kvs: list[torch.Tensor] = []
    a_t_list: list[torch.Tensor] = []
    r_writes: list[torch.Tensor] = []
    p_reads: list[torch.Tensor] = []
    r_bars: list[torch.Tensor] = []
    maha_list: list[torch.Tensor] = []
    dlogdet_list: list[torch.Tensor] = []
    vip_rep_list: list[torch.Tensor] = []
    mu8_list: list[torch.Tensor] = []
    mu8x8_list: list[torch.Tensor] = []
    sigma_list: list[torch.Tensor] = []
    trace_sig_list: list[torch.Tensor] = []
    occ_list: list[torch.Tensor] = []
    k_mem_list: list[torch.Tensor] = []

    zero_n = torch.zeros(n, device=dev, dtype=dt)
    zero_slots = torch.zeros(n, K_CAB, device=dev, dtype=dt)
    tau_slot_angles = slot_angles

    for t in range(t_len):
        val_t = valid_nh[:, t]
        if not bool(val_t.any()):
            v_hats.append(v_seq_n[:, t])
            v_kvs.append(v_n[:, t])
            a_t_list.append(zero_n)
            r_writes.append(zero_slots)
            p_reads.append(zero_slots)
            r_bars.append(zero_n)
            maha_list.append(zero_n)
            dlogdet_list.append(zero_n)
            vip_rep_list.append(zero_n)
            trace_sig_list.append(torch.diagonal(sigma_cur, dim1=-2, dim2=-1).sum(dim=-1))
            occ_list.append(occ)
            if cfg.record_k_mem_seq:
                k_mem_list.append(k_mem)
            if cfg.record_per_token_cabinet:
                mu8_list.append(mu)
                mu8x8_list.append(el)
                sigma_list.append(sigma_cur)
            continue

        if fp < 1.0:
            v_faded = fp * v_mem
            occ_faded = fp * occ
            mu_faded = fp * mu
            el_faded = fp * el
            lam_faded = fp2 * lam + one_m_fp2 * (0.35 * eye_k.unsqueeze(0))
            k_mix = fp * k_mem + alpha_p * k_anchor
            k_inv_r = torch.rsqrt((k_mix * k_mix).sum(dim=-1, keepdim=True) + 1e-6)
            k_nrm = k_mix * k_inv_r
            k_faded = k_mem + alpha_p * (k_nrm - k_mem)
            occ = torch.where(val_t.view(n, 1), occ_faded, occ)
            v_mem = torch.where(val_t.view(n, 1, 1), v_faded, v_mem)
            k_mem = torch.where(val_t.view(n, 1, 1), k_faded, k_mem)
            mu = torch.where(val_t.view(n, 1), mu_faded, mu)
            el = torch.where(val_t.view(n, 1, 1), el_faded, el)
            lam = torch.where(val_t.view(n, 1, 1), lam_faded, lam)

        o_prev = occ.sum(dim=-1)
        p_prev = kappa_m * torch.log1p(torch.exp(o_prev - c_h))
        u_a = z_pat_n[:, t] + b_open64 - p_prev
        sig_ua = torch.sigmoid(u_a)
        a_raw = sig_ua * sig_ua
        at = (1.05 * a_raw * a_raw) / (a_raw + 0.05)

        phi_cand = phi_ptr + PI_OVER_4 * at * rho_h
        kt = k_n[:, t]
        qt = q_n[:, t]
        vt = v_n[:, t]
        zs_t = zs_n[:, t]
        zr_t = zr_n[:, t]
        gam_t = gam_n[:, t]
        ut = us_n[:, t]

        v_vip = torch.sigmoid(z_vip_n[:, t])
        occ_repulsion_booths = gamma_vip.unsqueeze(1) * occ  # [N, 8]
        logit_booth = (
            zs_t
            + kap64.unsqueeze(1) * torch.cos(phi_cand.unsqueeze(1) - tau_slot_angles)
            + eta_vip64.unsqueeze(1) * (2.0 * v_vip.unsqueeze(1) - 1.0)
            - occ_repulsion_booths
        )
        if mute_mask_n is not None:
            logit_booth = torch.where(mute_mask_n, logit_booth.new_full((), -1e9), logit_booth)
        probs9 = torch.softmax(torch.cat([logit_booth, b_bar64.unsqueeze(1)], dim=-1), dim=-1)
        r_s = probs9[:, :K_CAB]
        if mute_mask_n is not None:
            r_s = torch.where(mute_mask_n, r_s.new_zeros(()), r_s)
        r_bar = probs9[:, K_CAB]
        g_kv = at.unsqueeze(1) * r_s

        delta_turn = 0.25 * torch.sigmoid(z_turn_n[:, t])
        turn_s = at.unsqueeze(1) * delta_turn.unsqueeze(1) * (1.0 - r_s) * (1.0 - 0.85 * occ)
        o_tilde_s = (1.0 - turn_s) * occ
        occ_cand = o_tilde_s + g_kv * (1.0 - o_tilde_s)

        k_centered = kt - kt.mean(dim=-1, keepdim=True)
        k_unit = k_centered * torch.rsqrt((k_centered * k_centered).sum(dim=-1, keepdim=True) + 1e-6)
        k_blend = (1.0 - g_kv.unsqueeze(-1)) * k_mem + g_kv.unsqueeze(-1) * k_unit.unsqueeze(1)
        k_normed = k_blend * torch.rsqrt((k_blend * k_blend).sum(dim=-1, keepdim=True) + 1e-6)
        eta_k = (1.02 * g_kv) / (g_kv + 0.02)
        k_cand = k_mem + eta_k.unsqueeze(-1) * (k_normed - k_mem)

        tau = 0.5 * (at * gam_t).unsqueeze(1) * ut
        vp = v_mem.view(n, K_CAB, 16, 2)
        t_inv_sq = 1.0 / (1.0 + tau * tau)
        ca = (1.0 - tau * tau) * t_inv_sq
        sa = 2.0 * tau * t_inv_sq
        v_rot = torch.stack(
            [ca.unsqueeze(1) * vp[..., 0] - sa.unsqueeze(1) * vp[..., 1], sa.unsqueeze(1) * vp[..., 0] + ca.unsqueeze(1) * vp[..., 1]],
            dim=-1,
        ).view(n, K_CAB, D_VAL)
        v_cand = (1.0 - g_kv.unsqueeze(-1)) * v_rot + g_kv.unsqueeze(-1) * vt.unsqueeze(1)

        logit_r = torch.einsum("nd,nsd->ns", qt, k_cand) * temp_r + zr_t
        if mute_mask_n is not None:
            logit_r = torch.where(mute_mask_n, logit_r.new_full((), -1e9), logit_r)
        p_read = torch.softmax(logit_r, dim=-1)
        if mute_mask_n is not None:
            p_read = torch.where(mute_mask_n, p_read.new_zeros(()), p_read)
        v_kv_t = torch.einsum("ns,nsd->nd", p_read, v_cand)

        phi_ptr = torch.where(val_t, phi_cand, phi_ptr)
        occ = torch.where(val_t.view(n, 1), occ_cand, occ)
        k_mem = torch.where(val_t.view(n, 1, 1), k_cand, k_mem)
        v_mem = torch.where(val_t.view(n, 1, 1), v_cand, v_mem)
        if mute_mask_n is not None:
            occ = torch.where(mute_mask_n, occ.new_zeros(()), occ)
            v_mem = torch.where(mute_mask_n.unsqueeze(-1), v_mem.new_zeros(()), v_mem)

        v0_eff = v0_seq_n[:, t] + torch.einsum("ndj,nj->nd", wkv2lie64, v_kv_t)

        cont = started & val_t
        maha_t = zero_n
        dlogdet_t = zero_n
        if bool(cont.any()):
            lam_sym = 0.5 * (lam + lam.transpose(-1, -2))
            d_q = 0.5 * (1.0 + theta_q64 * torch.rsqrt(1.0 + theta_q64 * theta_q64))
            d_eff = 1.0 - at.unsqueeze(1) * (1.0 - d_q)
            lam_pred = d_eff.unsqueeze(1) * lam_sym * d_eff.unsqueeze(2)
            lam_pred = lam_pred + torch.diag_embed((1.0 - d_eff * d_eff) * lambda_eq)
            lam_pred = 0.5 * (lam_pred + lam_pred.transpose(-1, -2))

            err = v_seq_n[:, t] - v_prev
            jtr = at.unsqueeze(1) * torch.einsum("ndk,nd->nk", jac_prev, err)
            jtj = at.unsqueeze(1).unsqueeze(2) * torch.einsum("ndk,ndl->nkl", jac_prev, jac_prev)
            lam_raw = 0.5 * ((lam_pred + jtj) + (lam_pred + jtj).transpose(-1, -2))

            lam_eff, sigma_eff, logdet_cur = _apply_spd8_intervention(lam_raw, cfg.mode, eye_k)
            delta = torch.linalg.solve(lam_eff + damping * eye_k.unsqueeze(0), jtr.unsqueeze(-1)).squeeze(-1)
            maha_cand = (jtr * delta).sum(dim=-1)
            maha_t = torch.where(cont, maha_cand, zero_n)
            dlogdet_t = torch.where(cont, logdet_cur - logdet_prev, zero_n)

            rt = route_n[:, t]
            mu_upd = mu + delta
            el_upd = el + rt.unsqueeze(-1) * delta.unsqueeze(1)
            mu = torch.where(cont.view(n, 1), mu_upd, mu)
            el = torch.where(cont.view(n, 1, 1), el_upd, el)
            if mute_mask_n is not None:
                el = torch.where(mute_mask_n.unsqueeze(-1), el.new_zeros(()), el)
            lam = torch.where(cont.view(n, 1, 1), lam_eff, lam)
            sigma_cur = torch.where(cont.view(n, 1, 1), sigma_eff, sigma_cur)
            logdet_prev = torch.where(cont, logdet_cur, logdet_prev)

        v_hat, jac = _batched_monoid_step(
            v0_eff,
            erase_n[:, t],
            p_anc_n[:, t],
            mu,
            torus_w64,
            g_roots64,
            w_xattn_q64,
            w_xattn_k64,
            w_xattn_v64,
            gamma_attn64,
            c_cb_n[:, t],
            p_cb_n[:, t],
            phi_n[:, t],
            psi_n[:, t],
            at,
            el,
            mute_mask_n,
            eye_d,
        )

        v_prev = torch.where(val_t.view(n, 1), v_hat, v_prev)
        jac_prev = torch.where(val_t.view(n, 1, 1), jac, jac_prev)
        started = started | val_t

        v_hats.append(torch.where(val_t.view(n, 1), v_hat, v_seq_n[:, t]))
        v_kvs.append(torch.where(val_t.view(n, 1), v_kv_t, vt))
        a_t_list.append(torch.where(val_t, at, zero_n))
        r_writes.append(torch.where(val_t.view(n, 1), r_s, zero_slots))
        p_reads.append(torch.where(val_t.view(n, 1), p_read, zero_slots))
        r_bars.append(torch.where(val_t, r_bar, zero_n))
        maha_list.append(maha_t)
        dlogdet_list.append(dlogdet_t)
        vip_rep_t = occ_repulsion_booths.mean(dim=-1)
        vip_rep_list.append(torch.where(val_t, vip_rep_t, zero_n))
        trace_sig_list.append(torch.diagonal(sigma_cur, dim1=-2, dim2=-1).sum(dim=-1))
        occ_list.append(occ)
        if cfg.record_k_mem_seq:
            k_mem_list.append(k_mem)
        if cfg.record_per_token_cabinet:
            mu8_list.append(mu)
            mu8x8_list.append(el)
            sigma_list.append(sigma_cur)

    def _from_nt(seq_list: list[torch.Tensor], extra_shape: tuple[int, ...]) -> torch.Tensor:
        stacked = torch.stack(seq_list, dim=1)  # [N, T, ...]
        return stacked.view(b, h_cab, t_len, *extra_shape).to(dtype=out_dt)

    v_hat_seq = _from_nt(v_hats, (D_STATE,))
    v_kv_seq = _from_nt(v_kvs, (D_VAL,))
    lie_norm = l1_mod.rms_lie_out(v_hat_seq) * v_f_4d
    kv_norm = l1_mod.rms_kv_out(v_kv_seq) * v_f_4d
    lie_flat = lie_norm.transpose(1, 2).reshape(b, t_len, h_cab * D_STATE)
    kv_flat = kv_norm.transpose(1, 2).reshape(b, t_len, h_cab * l1_mod.d_val)
    lie_out = _fp64_linear(lie_flat, l1_mod.out_proj_lie) * v_f * l1_mod.out_proj_scale
    kv_out = _fp64_linear(kv_flat, l1_mod.out_proj_kv) * v_f * l1_mod.out_proj_scale
    delta_l1_cab = (lie_out + kv_out) * v_f

    h_mid = (h_blk + delta_l1_cab) * v_f
    if l1_mod.ff1 is not None and l1_mod.ff2 is not None and l1_mod.ln_ff is not None:
        delta_l1_ffn = l1_mod.ff2(F.gelu(l1_mod.ff1(l1_mod.ln_ff(h_mid)))) * v_f
        h_out = (h_mid + delta_l1_ffn) * v_f
    else:
        delta_l1_ffn = torch.zeros_like(h_blk)
        h_out = h_mid

    lam_sym_T = 0.5 * (lam + lam.transpose(-1, -2))
    lam_utri_T = pack_spd8_upper(lam_sym_T.view(b, h_cab, K_STAGES, K_STAGES).to(dtype=out_dt))
    state_T = (
        phi_ptr.view(b, h_cab).to(dtype=out_dt),
        occ.view(b, h_cab, K_CAB).to(dtype=out_dt),
        k_mem.view(b, h_cab, K_CAB, D_KEY).to(dtype=out_dt),
        v_mem.view(b, h_cab, K_CAB, D_VAL).to(dtype=out_dt),
        el.view(b, h_cab, K_CAB, K_STAGES).to(dtype=out_dt),
        mu.view(b, h_cab, K_STAGES).to(dtype=out_dt),
        lam_utri_T,
        v_prev.view(b, h_cab, D_STATE).to(dtype=out_dt),
        jac_prev.view(b, h_cab, D_STATE, K_STAGES).to(dtype=out_dt),
        started.view(b, h_cab),
    )

    telem: dict[str, torch.Tensor] = {
        "write_gate": _from_nt(a_t_list, ()),
        "r_write": _from_nt(r_writes, (K_CAB,)),
        "p_read": _from_nt(p_reads, (K_CAB,)),
        "r_bar": _from_nt(r_bars, ()),
        "innovation_mahalanobis_sq": _from_nt(maha_list, ()),
        "delta_logdet_lambda": _from_nt(dlogdet_list, ()),
        "vip_repulsion": _from_nt(vip_rep_list, ()),
        "trace_sigma": _from_nt(trace_sig_list, ()),
        "occ_seq": _from_nt(occ_list, (K_CAB,)),
        "Sigma_T": sigma_cur.view(b, h_cab, K_STAGES, K_STAGES).to(dtype=out_dt),
        "mu_T": mu.view(b, h_cab, K_STAGES).to(dtype=out_dt),
        "el_T": el.view(b, h_cab, K_CAB, K_STAGES).to(dtype=out_dt),
        "K_mem_T": k_mem.view(b, h_cab, K_CAB, D_KEY).to(dtype=out_dt),
        "V_mem_T": v_mem.view(b, h_cab, K_CAB, D_VAL).to(dtype=out_dt),
        "occ_T": occ.view(b, h_cab, K_CAB).to(dtype=out_dt),
    }
    if cfg.record_k_mem_seq:
        telem["K_mem_seq"] = _from_nt(k_mem_list, (K_CAB, D_KEY))
    if cfg.record_per_token_cabinet:
        telem["mu_8"] = _from_nt(mu8_list, (K_STAGES,))
        telem["mu_8x8"] = _from_nt(mu8x8_list, (K_CAB, K_STAGES))
        telem["Sigma_8x8"] = _from_nt(sigma_list, (K_STAGES, K_STAGES))
    return h_out, delta_l1_cab, delta_l1_ffn, state_T, telem


def _compute_head_logits_and_shares(
    model: nn.Module,
    h_stem: torch.Tensor,
    h_l0: torch.Tensor,
    h_l1: torch.Tensor,
    delta_l0_rot: torch.Tensor,
    delta_l1_cab: torch.Tensor,
    *,
    compute_organ_logits: bool = True,
    skip_logits: bool = False,
) -> dict[str, torch.Tensor]:
    """Compute exact final logits plus exact telescoping organ logit projections."""
    if skip_logits:
        empty = h_stem.new_zeros((h_stem.shape[0], h_stem.shape[1], int(model.vocab_size)))
        return {"logits_final": empty}

    ln_stem_0 = _fp64_linear(model.ln_stem(h_stem), model.stem_proj)
    ln_l0_full = _fp64_linear(model.ln_l0(h_l0), model.l0_proj)
    ln_l1_full = model.l1_scale * model.ln_out(h_l1)
    h_comb = ln_l1_full + ln_l0_full + ln_stem_0
    logits_final = _fp64_tied_logits(h_comb, model.emb.weight, model.lm_scale)

    ln_l0_base = _fp64_linear(model.ln_l0(h_stem), model.l0_proj)
    ln_l0_rot = _fp64_linear(model.ln_l0(h_stem + delta_l0_rot), model.l0_proj)
    ln_l1_base = model.l1_scale * model.ln_out(h_stem)
    ln_l1_cab = model.l1_scale * model.ln_out(h_stem + delta_l1_cab)

    h_base = ln_stem_0 + ln_l0_base + ln_l1_base
    d_l0_head = ln_l0_rot - ln_l0_base
    d_l1_head = ln_l1_cab - ln_l1_base
    d_ffn_head = (ln_l0_full - ln_l0_rot) + (ln_l1_full - ln_l1_cab)

    if not compute_organ_logits:
        return {
            "logits_final": logits_final,
            "h_base": h_base,
            "d_l0_head": d_l0_head,
            "d_l1_head": d_l1_head,
            "d_ffn_head": d_ffn_head,
            "h_comb": h_comb,
        }

    logits_base = _fp64_tied_logits(h_base, model.emb.weight, model.lm_scale)
    logits_l0 = _fp64_tied_logits(d_l0_head, model.emb.weight, model.lm_scale)
    logits_l1 = _fp64_tied_logits(d_l1_head, model.emb.weight, model.lm_scale)
    logits_ffn = _fp64_tied_logits(d_ffn_head, model.emb.weight, model.lm_scale)
    return {
        "logits_final": logits_final,
        "logits_base": logits_base,
        "logits_l0": logits_l0,
        "logits_l1": logits_l1,
        "logits_ffn": logits_ffn,
        "h_base": h_base,
        "d_l0_head": d_l0_head,
        "d_l1_head": d_l1_head,
        "d_ffn_head": d_ffn_head,
        "h_comb": h_comb,
    }


def clone_prefix_state(state: dict[str, Any]) -> dict[str, Any]:
    """Deep-clone O(1) prefix state without mutating source tensors."""
    cloned_layers: list[tuple[torch.Tensor, ...]] = []
    for l_st in state["layer_states"]:
        cloned_layers.append(tuple(t.clone() for t in l_st))
    return {
        "conv_ring": state["conv_ring"].clone(),
        "s_rot": state["s_rot"].clone(),
        "layer_states": cloned_layers,
        "h_l1_last": state["h_l1_last"].clone(),
        "h_l0_last": state["h_l0_last"].clone(),
        "h_stem_last": state["h_stem_last"].clone(),
    }


def transplant_booth_into_state(
    state_a: dict[str, Any],
    state_b: dict[str, Any],
    layer: int,
    head: int,
    booth: int,
    batch_index_a: int = 0,
) -> dict[str, Any]:
    """Clone state_b and inject booth (layer, head, booth) from state_a without mutating state_a."""
    out = clone_prefix_state(state_b)
    l_a = state_a["layer_states"][int(layer)]
    l_b = out["layer_states"][int(layer)]
    _, occ_a, k_a, v_a, el_a, *_ = l_a
    _, occ_b, k_b, v_b, el_b, *_ = l_b
    h_i = int(head)
    b_i = int(booth)
    a_bi = int(batch_index_a)
    occ_b[:, h_i, b_i].copy_(occ_a[a_bi : a_bi + 1, h_i, b_i].expand(occ_b.shape[0]))
    k_b[:, h_i, b_i, :].copy_(k_a[a_bi : a_bi + 1, h_i, b_i, :].expand(k_b.shape[0], -1))
    v_b[:, h_i, b_i, :].copy_(v_a[a_bi : a_bi + 1, h_i, b_i, :].expand(v_b.shape[0], -1))
    el_b[:, h_i, b_i, :].copy_(el_a[a_bi : a_bi + 1, h_i, b_i, :].expand(el_b.shape[0], -1))
    return out


def instrumented_forward(
    model: nn.Module,
    input_ids: torch.Tensor,
    cfg: TomographyConfig | None = None,
    init_state: dict[str, Any] | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Pure-PyTorch white-box forward pass exposing per-layer residual decomposition and per-token L1 telemetry."""
    enforce_strict_fp32()
    use_cfg = TomographyConfig() if cfg is None else cfg
    valid_tok = input_ids != int(getattr(model, "pad_id", 0) if hasattr(model, "pad_id") else 0)
    emb_seq = model.emb(input_ids) * valid_tok.unsqueeze(-1).to(dtype=model.emb.weight.dtype)

    if init_state is None:
        h_stem, conv_ring = model.stem.forward_with_state(emb_seq, valid_tok)
        s_rot_in = None
        l1_init_list = [None for _ in model.layers]
    else:
        conv_ring = init_state["conv_ring"].clone()
        t_len = int(input_ids.shape[1])
        h_stem_steps: list[torch.Tensor] = []
        for t in range(t_len):
            hs_t, conv_ring = model.stem.step(emb_seq[:, t : t + 1, :], valid_tok[:, t : t + 1], conv_ring)
            h_stem_steps.append(hs_t)
        h_stem = torch.cat(h_stem_steps, dim=1)
        s_rot_in = init_state["s_rot"].clone()
        l1_init_list = [tuple(x.clone() for x in st) for st in init_state["layer_states"]]

    h_l0, delta_l0_rot, delta_l0_ffn, s_rot_out = _instrumented_l0_rot(
        model.l0_rot, h_stem, valid_tok, init_state=s_rot_in, cfg=use_cfg
    )

    per_layer: list[dict[str, Any]] = []
    l1_states_out: list[tuple[torch.Tensor, ...]] = []
    l1_telem_last: dict[str, torch.Tensor] = {}

    h_cur = h_stem
    if use_cfg.skip_l1:
        h_cur = h_stem
        per_layer.append(
            {
                "layer": 0,
                "resid_in": h_cur,
                "delta_l0": delta_l0_rot,
                "delta_l1": torch.zeros_like(h_cur),
                "delta_ffn": delta_l0_ffn,
                "resid_out": h_cur + delta_l0_rot + delta_l0_ffn,
                "h_l0": h_l0,
                "h_l1": h_cur,
                "telemetry": {},
            }
        )
    elif use_cfg.cached_h_l1 is not None:
        h_cur = use_cfg.cached_h_l1
        per_layer.append(
            {
                "layer": 0,
                "resid_in": h_stem,
                "delta_l0": delta_l0_rot,
                "delta_l1": torch.zeros_like(h_stem),
                "delta_ffn": delta_l0_ffn,
                "resid_out": h_stem + delta_l0_rot + delta_l0_ffn,
                "h_l0": h_l0,
                "h_l1": h_cur,
                "telemetry": {},
            }
        )
    else:
        for li, l1_layer in enumerate(model.layers):
            h_l1, delta_l1_cab, delta_l1_ffn, st_l1, telem_l1 = _instrumented_l1_cabinet(
                l1_layer, h_cur, valid_tok, init_state=l1_init_list[li], cfg=use_cfg, layer_idx=li
            )
            l1_states_out.append(st_l1)
            l1_telem_last = telem_l1

            resid_in = h_cur
            delta_l0 = delta_l0_rot if li == 0 else torch.zeros_like(h_cur)
            delta_l1 = delta_l1_cab
            delta_ffn = (delta_l0_ffn + delta_l1_ffn) if li == 0 else delta_l1_ffn
            resid_out = resid_in + delta_l0 + delta_l1 + delta_ffn
            per_layer.append(
                {
                    "layer": int(li),
                    "resid_in": resid_in,
                    "delta_l0": delta_l0,
                    "delta_l1": delta_l1,
                    "delta_ffn": delta_ffn,
                    "resid_out": resid_out,
                    "h_l0": h_l0,
                    "h_l1": h_l1,
                    "telemetry": telem_l1,
                }
            )
            h_cur = h_l1

    logit_dict = _compute_head_logits_and_shares(
        model,
        h_stem,
        h_l0,
        h_cur,
        delta_l0_rot,
        per_layer[-1]["delta_l1"],
        compute_organ_logits=bool(use_cfg.compute_organ_logits),
        skip_logits=bool(use_cfg.skip_logits),
    )
    if "h_comb" in logit_dict and per_layer:
        per_layer[-1]["raw_resid_in"] = per_layer[-1]["resid_in"]
        per_layer[-1]["raw_delta_l0"] = per_layer[-1]["delta_l0"]
        per_layer[-1]["raw_delta_l1"] = per_layer[-1]["delta_l1"]
        per_layer[-1]["raw_delta_ffn"] = per_layer[-1]["delta_ffn"]
        per_layer[-1]["resid_in"] = logit_dict["h_base"]
        per_layer[-1]["delta_l0"] = logit_dict["d_l0_head"]
        per_layer[-1]["delta_l1"] = logit_dict["d_l1_head"]
        per_layer[-1]["delta_ffn"] = logit_dict["d_ffn_head"]
        per_layer[-1]["resid_out"] = logit_dict["h_comb"]
    logits = logit_dict["logits_final"]

    trace = {
        "valid_tok": valid_tok,
        "h_stem": h_stem,
        "h_l0": h_l0,
        "h_l1": h_cur,
        "conv_ring": conv_ring,
        "s_rot": s_rot_out,
        "layer_states": l1_states_out,
        "per_layer": per_layer,
        "telemetry": l1_telem_last,
        "head_logits": logit_dict,
    }
    return logits, trace


@torch.no_grad()
def instrumented_encode_prefix(
    model: nn.Module,
    prefix_ids: torch.Tensor,
    cfg: TomographyConfig | None = None,
) -> dict[str, Any]:
    """Encode prefix tokens with instrumented white-box forward pass and return O(1) state + trace."""
    logits, trace = instrumented_forward(model, prefix_ids, cfg=cfg, init_state=None)
    return {
        "conv_ring": trace["conv_ring"],
        "s_rot": trace["s_rot"],
        "layer_states": trace["layer_states"],
        "h_l1_last": trace["h_l1"][:, -1, :],
        "h_l0_last": trace["h_l0"][:, -1, :],
        "h_stem_last": trace["h_stem"][:, -1, :],
        "logits": logits,
        "trace": trace,
    }


@torch.no_grad()
def instrumented_query_from_state(
    model: nn.Module,
    query_ids: torch.Tensor,
    init_state: dict[str, Any],
    cfg: TomographyConfig | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Run query tokens continuing from an existing cloned/transplanted O(1) state."""
    return instrumented_forward(model, query_ids, cfg=cfg, init_state=init_state)


@torch.no_grad()
def decode_booth_vocabulary(
    model: nn.Module,
    tokenizer: UnifiedTokenizerAdapter,
    el_state: torch.Tensor,
    top_k: int = 10,
) -> list[dict[str, Any]]:
    """Decode each booth mu_b in R^8 through head output projection + ln_f + lm_head -> top-k tokens."""
    l1_layer = model.layers[0]
    h_cab = int(l1_layer.h_cab)
    d_model = int(model.d_model)
    el_b = el_state[0] if el_state.dim() == 4 else el_state  # [H_cab, 8, 8]
    results: list[dict[str, Any]] = []

    w_xv = l1_layer.w_xattn_v.to(dtype=torch.float64)  # [H, 32, 8]
    rms_w = l1_layer.rms_lie_out.weight.to(dtype=torch.float64)  # [H, 32]
    rms_eps = float(l1_layer.rms_lie_out.eps)
    w_out_lie = l1_layer.out_proj_lie.weight.to(dtype=torch.float64)  # [D, H*32]
    emb_w = model.emb.weight.to(dtype=torch.float64)
    lm_scale = float(model.lm_scale)
    l1_scale = float(model.l1_scale)

    for h in range(h_cab):
        mu_h = el_b[h].to(dtype=torch.float64)  # [8, 8]
        v_state_h = torch.einsum("dk,bk->bd", w_xv[h], mu_h)  # [8, 32]
        scale = torch.rsqrt((v_state_h * v_state_h).mean(dim=-1, keepdim=True) + rms_eps)
        v_norm_h = v_state_h * scale * rms_w[h].unsqueeze(0)
        w_slice = w_out_lie[:, h * D_STATE : (h + 1) * D_STATE]  # [D, 32]
        proj_d = F.linear(v_norm_h, w_slice).to(dtype=model.emb.weight.dtype)  # [8, D]
        h_ln = l1_scale * model.ln_out(proj_d)
        logits_b = F.linear(h_ln.to(dtype=torch.float64), emb_w) * lm_scale  # [8, V]
        vals, idxs = torch.topk(logits_b, k=int(top_k), dim=-1)
        booths_out: list[dict[str, Any]] = []
        for b_i in range(K_CAB):
            toks = [
                {
                    "token_id": int(idxs[b_i, k_j].item()),
                    "token": tokenizer.id_to_token(int(idxs[b_i, k_j].item())),
                    "score": float(vals[b_i, k_j].item()),
                }
                for k_j in range(int(top_k))
            ]
            booths_out.append({"booth": int(b_i), "top_tokens": toks})
        results.append({"layer": 0, "head": int(h), "booths": booths_out})
    return results
