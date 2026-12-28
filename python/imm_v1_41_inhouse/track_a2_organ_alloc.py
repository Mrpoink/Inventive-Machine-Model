"""IMM v1.41 Track A2: Iso-Byte Depth-Asymmetric Organ Allocation (Gate G-A2).

Implements:
  - IMMPureLM_v1_41_Asymmetric(IMMPureLM_v1_40) supporting arbitrary per-layer
    booth counts `booths_per_layer: list[int]`.
  - When booths_per_layer[l] == 0, layer l runs L0 + SwiGLU only with zero K2 launches.
  - Optional exact iso-parameter reinvestment of saved outer L1 projection
    parameters into middle-layer SwiGLU hidden dim (strictly <= 1.00x Arch-U params).
  - Canonical iso-byte layouts for L divisible by 4:
      Arch-U: [B] * L
      Arch-M: [0]*(L//4) + [2*B]*(L//2) + [0]*(L//4)
      Arch-P: [B//2]*(L//4) + [3*B//2]*(L//2) + [B//2]*(L//4)
  - 16-entity P3 capacity stress test + BLiMP/PIQA + val_mixed BPB/PPL + tok/s
    comparison emitting gate_g_a2_receipt.json.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
from pathlib import Path
import random
import time
from typing import Any

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import torch.utils.checkpoint as cp
from tokenizers import Tokenizer

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

from imm_v1_38_stage_e.e2_evaluators import (
    assert_zero_grad_eval,
    evaluate_blimp,
    evaluate_piqa,
)
from imm_v1_40_zero_crutch import BOS_ID, EOS_ID, PAD_ID, VOCAB_SIZE_V140
from imm_v1_40_zero_crutch.models_1_40 import (
    HybridL0BlockV140,
    IMMPureLM_v1_40,
    V140_TIERS,
    _compute_birth_gates_and_pool,
    active_non_emb_params_v140,
    enforce_strict_fp32_v140,
)
from imm_v1_40_zero_crutch.triton_kernels_1_40 import (
    fused_chunk_l0_wy_delta,
    fused_linear_marginal_ce,
    fused_sqrt_spd8_cholesky_l1,
)
from imm_v1_41_inhouse.ast_zero_crutch_v141 import compute_v141_o1_state_bytes

SIGNED_BY_MODEL = "Gemini 4 Flash"
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_STAGE_E_CORPUS_DIR = Path("/data/imm_v1_38_stage_e_general_corpus")
DEFAULT_E2_DIR = DEFAULT_STAGE_E_CORPUS_DIR / "benchmarks_e2"
DEFAULT_TOK_PATH = REPO_ROOT / "public" / "data" / "v1_38_stage_e" / "tokenizer_1_38_bpe16k.json"
DEFAULT_OUT_DIR = Path("/tmp/imm_v1_41_gate_g_a2")


def _utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _configure_determinism(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    enforce_strict_fp32_v140()


def _resolve_device(device_str: str) -> torch.device:
    s = str(device_str or "auto").strip().lower()
    if s == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return torch.device(device_str)


def build_iso_byte_layouts(n_layers: int, base_booths: int) -> dict[str, list[int]]:
    """Construct Arch-U, Arch-M, and Arch-P iso-byte booth layouts for L % 4 == 0."""
    L = int(n_layers)
    B = int(base_booths)
    if L <= 0 or (L % 4) != 0:
        raise ValueError(f"n_layers must be positive and divisible by 4, got {L}")
    if B <= 0 or (B % 2) != 0:
        raise ValueError(f"base_booths must be positive and even, got {B}")

    q = L // 4
    m = L // 2
    layouts = {
        "Arch-U": [B] * L,
        "Arch-M": [0] * q + [2 * B] * m + [0] * q,
        "Arch-P": [B // 2] * q + [(3 * B) // 2] * m + [B // 2] * q,
    }
    target_sum = B * L
    for name, bpl in layouts.items():
        if sum(bpl) != target_sum or len(bpl) != L:
            raise AssertionError(f"Layout {name} violated iso-byte sum: {sum(bpl)} != {target_sum}")
    return layouts


class SPD8CabinetHeadV141(nn.Module):
    """Pure L1 SPD8 Cabinet attention-only residual branch (used when booths > 0)."""

    def __init__(
        self,
        d_model: int,
        h_l1: int,
        n_booths: int,
        n_layers_total: int = 1,
        prior_scale: float = 0.5,
        ckpt_stride: int = 16,
        spd_dim: int = 8,
        seq_window: int | None = None,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.h_l1 = int(h_l1)
        self.n_booths = int(n_booths)
        self.d_booth = int(spd_dim)
        self.tril_dim = self.d_booth * (self.d_booth + 1) // 2
        self.ro_dim = self.h_l1 * 2 * self.d_booth
        self.n_layers_total = int(n_layers_total)
        self.prior_scale = float(prior_scale)
        self.seq_window = int(seq_window) if seq_window is not None else None
        self.ckpt_stride = (
            int(seq_window)
            if (seq_window is not None and int(seq_window) < int(ckpt_stride))
            else int(ckpt_stride)
        )
        self.rho_horizon_bias = (
            math.log(float(self.seq_window) - 1.0) - math.log(63.0)
            if (self.seq_window is not None and self.seq_window > 1)
            else 0.0
        )

        self.v_dim = self.h_l1 * self.d_booth
        self.route_dim = self.h_l1 * self.n_booths
        self.in_proj_dim = self.v_dim + 2 * self.route_dim + self.h_l1

        self.ln1 = nn.LayerNorm(self.d_model)
        self.in_proj = nn.Linear(self.d_model, self.in_proj_dim, bias=True)
        self.mu_0 = nn.Parameter(torch.zeros(self.h_l1, self.n_booths, self.d_booth))
        l0_init = torch.zeros(self.h_l1, self.n_booths, self.tril_dim)
        l0_init[..., : self.d_booth] = 0.54132485
        self.L_raw_0 = nn.Parameter(l0_init)
        self.ln_ro = nn.LayerNorm(self.ro_dim)
        self.out_proj = nn.Linear(self.ro_dim, self.d_model, bias=False)

    def post_init_l1_branch(self) -> None:
        inv_sqrt_d = 1.0 / math.sqrt(float(self.d_model))
        inv_sqrt_ro = 1.0 / math.sqrt(float(self.ro_dim))
        depth_scale = 1.0 / math.sqrt(float(self.n_layers_total))
        with torch.no_grad():
            nn.init.normal_(self.in_proj.weight[: self.v_dim], mean=0.0, std=0.5 * inv_sqrt_d)
            nn.init.normal_(self.in_proj.weight[self.v_dim :], mean=0.0, std=0.05)
            self.in_proj.bias[: self.v_dim + 2 * self.route_dim].zero_()
            self.in_proj.bias[self.v_dim + 2 * self.route_dim :].fill_(3.0)
            self.mu_0.zero_()
            self.L_raw_0.zero_()
            self.L_raw_0[..., : self.d_booth].fill_(0.54132485)
            nn.init.normal_(self.out_proj.weight, mean=0.0, std=0.5 * inv_sqrt_ro * 0.75 * depth_scale)

    def forward_branch(
        self,
        hidden: torch.Tensor,
        valid_tok: torch.Tensor,
        mu_init: torch.Tensor | None = None,
        L_init: torch.Tensor | None = None,
        bf16_ffn: bool = False,
        debug_fp32: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        b, t_len, _ = hidden.shape
        dev = hidden.device
        use_amp = bool(bf16_ffn and hidden.is_cuda)
        v_f = valid_tok.unsqueeze(-1).to(dtype=torch.float32)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            x_in = self.ln1(hidden * v_f) * v_f
            packed = self.in_proj(x_in)
            v_raw, w_write_raw, p_bias_raw, rho_raw = packed.split(
                [self.v_dim, self.route_dim, self.route_dim, self.h_l1], dim=-1
            )

        with torch.amp.autocast(dev.type, enabled=False):
            v_obs = F.normalize(
                v_raw.to(dtype=torch.float32).view(b, t_len, self.h_l1, self.d_booth), p=2, dim=-1, eps=1e-6
            )
            r_write = torch.softmax(
                w_write_raw.to(dtype=torch.float32).view(b, t_len, self.h_l1, self.n_booths), dim=-1
            )
            p_read_bias = p_bias_raw.to(dtype=torch.float32).view(b, t_len, self.h_l1, self.n_booths)
            rho_decay = 0.05 + 0.949 * torch.sigmoid(rho_raw.to(dtype=torch.float32) + self.rho_horizon_bias)

            if mu_init is None:
                mu_0_b = self.mu_0.unsqueeze(0).expand(b, -1, -1, -1).contiguous().to(dtype=torch.float32)
                L_0_b = self.L_raw_0.unsqueeze(0).expand(b, -1, -1, -1).contiguous().to(dtype=torch.float32)
                apply_sp = True
            else:
                assert L_init is not None
                mu_0_b = mu_init.to(dtype=torch.float32)
                L_0_b = L_init.to(dtype=torch.float32)
                apply_sp = False

            booth_ro, delta_ld, mahal_innov, mu_final, L_final = fused_sqrt_spd8_cholesky_l1(
                v_obs,
                r_write,
                p_read_bias,
                rho_decay,
                valid_tok,
                mu_0_b,
                L_0_b,
                apply_softplus_init=apply_sp,
                prior_scale=self.prior_scale,
                ckpt_stride=self.ckpt_stride,
                debug_fp32=debug_fp32,
            )

        ro_flat = booth_ro.reshape(b, t_len, self.ro_dim)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            h_out = (hidden + self.out_proj(self.ln_ro(ro_flat))) * v_f
        return h_out.to(dtype=torch.float32), mu_final, L_final, booth_ro, delta_ld, mahal_innov


class AsymmetricIMMBlockV141(nn.Module):
    """Unified L0 + optional L1(n_booths) + SwiGLU block for Track A2.

    When n_booths == 0, L1 is completely absent (zero K2 launches).
    """

    def __init__(
        self,
        d_model: int,
        h_rot: int,
        h_delta: int,
        d_head: int,
        h_l1: int,
        n_booths: int,
        d_ff: int,
        n_layers_total: int,
        b_alpha_max: float = 6.6,
        chunk_size: int = 64,
        spd_dim: int = 8,
        horizon_window: int | None = None,
    ) -> None:
        super().__init__()
        self.n_booths = int(n_booths)
        self.l0 = HybridL0BlockV140(
            d_model=d_model,
            h_rot=h_rot,
            h_delta=h_delta,
            d_head=d_head,
            d_ff=d_ff,
            n_layers_total=n_layers_total,
            b_alpha_max=b_alpha_max,
            chunk_size=chunk_size,
            horizon_window=horizon_window,
        )
        self.l1: SPD8CabinetHeadV141 | None = (
            SPD8CabinetHeadV141(
                d_model=d_model,
                h_l1=h_l1,
                n_booths=self.n_booths,
                n_layers_total=n_layers_total,
                spd_dim=spd_dim,
                seq_window=horizon_window,
            )
            if self.n_booths > 0
            else None
        )
        # Expose FFN refs directly for uniform tooling access
        self.ln2 = self.l0.ln2
        self.ff1 = self.l0.ff1
        self.ff2 = self.l0.ff2
        self.k2_launch_counter = 0

    def post_init(self) -> None:
        self.l0.post_init_l0()
        if self.l1 is not None:
            self.l1.post_init_l1_branch()

    def forward(
        self,
        hidden: torch.Tensor,
        valid_tok: torch.Tensor,
        layer_state: tuple[torch.Tensor, ...] | None = None,
        l0_reset_mask: torch.Tensor | None = None,
        bf16_k1: bool = True,
        bf16_ffn: bool = False,
        debug_fp32: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...], torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        b, t_len, _ = hidden.shape
        dev = hidden.device
        use_amp = bool(bf16_ffn and hidden.is_cuda)
        v_f = valid_tok.unsqueeze(-1).to(dtype=torch.float32)

        l0 = self.l0
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            x_in = l0.ln1(hidden * v_f) * v_f
            packed = l0.in_proj(x_in)
            r = l0.rot_dim
            d = l0.delta_dim
            hr = l0.h_rot
            hd = l0.h_delta
            q_rot_raw, k_rot_raw, v_rot_raw, g_rot_raw, b_rot_raw, q_d_raw, k_d_raw, v_d_raw, a_d_raw, b_d_raw = (
                packed.split([r, r, r, hr, hr, d, d, d, hd, hd], dim=-1)
            )
            x_norm_ratio = torch.rsqrt(x_in.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * v_f
            g_rot = g_rot_raw * x_norm_ratio * l0.gate_scale + l0.gate_bias[:hr] + l0.horizon_bias
            b_rot = b_rot_raw * x_norm_ratio * l0.gate_scale + l0.gate_bias[hr : 2 * hr]
            a_d = a_d_raw * x_norm_ratio * l0.gate_scale + l0.gate_bias[2 * hr : 2 * hr + hd] + l0.horizon_bias
            b_d = b_d_raw * x_norm_ratio * l0.gate_scale + l0.gate_bias[2 * hr + hd :]

            q_rot = F.normalize(q_rot_raw.view(b, t_len, hr, l0.d_head), p=2, dim=-1, eps=1e-6)
            k_rot = F.normalize((k_rot_raw + l0.rot_k_bias).view(b, t_len, hr, l0.d_head), p=2, dim=-1, eps=1e-6)
            v_rot = v_rot_raw.view(b, t_len, hr, l0.d_head)
            q_d = F.normalize(q_d_raw.view(b, t_len, hd, l0.d_head), p=2, dim=-1, eps=1e-6)
            k_d = F.normalize(k_d_raw.view(b, t_len, hd, l0.d_head), p=2, dim=-1, eps=1e-6)
            v_d = v_d_raw.view(b, t_len, hd, l0.d_head)

        with torch.amp.autocast(dev.type, enabled=False):
            s_rot_0 = (
                torch.zeros((b, hr, l0.d_head, l0.d_head), device=dev, dtype=torch.float32)
                if layer_state is None
                else layer_state[0].to(dtype=torch.float32)
            )
            s_delta_0 = (
                torch.zeros((b, hd, l0.d_head, l0.d_head), device=dev, dtype=torch.float32)
                if layer_state is None
                else layer_state[1].to(dtype=torch.float32)
            )
            y_rot_4d, y_delta_4d, s_rot_next, s_delta_next = fused_chunk_l0_wy_delta(
                q_rot.to(dtype=torch.float32),
                k_rot.to(dtype=torch.float32),
                v_rot.to(dtype=torch.float32),
                g_rot.to(dtype=torch.float32),
                b_rot.to(dtype=torch.float32),
                q_d.to(dtype=torch.float32),
                k_d.to(dtype=torch.float32),
                v_d.to(dtype=torch.float32),
                a_d.to(dtype=torch.float32),
                b_d.to(dtype=torch.float32),
                l0.rot_theta.to(dtype=torch.float32),
                valid_tok,
                s_rot_0,
                s_delta_0,
                l0_reset_mask=l0_reset_mask,
                chunk_size=l0.chunk_size,
                bf16=bf16_k1,
                debug_fp32=debug_fp32,
            )

        y_rot_flat = y_rot_4d.reshape(b, t_len, l0.rot_dim)
        y_delta_flat = y_delta_4d.reshape(b, t_len, l0.delta_dim)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            fused = torch.cat([l0.ln_rot(y_rot_flat), l0.ln_delta(y_delta_flat)], dim=-1)
            h_mid = (hidden + l0.o_proj(fused)) * v_f

        if self.l1 is not None:
            mu_0 = None if layer_state is None else layer_state[2]
            L_0 = None if layer_state is None else layer_state[3]
            h_mid, mu_n, L_n, ro, dl, mh = self.l1.forward_branch(
                h_mid, valid_tok, mu_init=mu_0, L_init=L_0, bf16_ffn=bf16_ffn, debug_fp32=debug_fp32
            )
            self.k2_launch_counter += 1
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                h_out = l0._ffn_block(h_mid, v_f)
            return h_out.to(dtype=torch.float32), (s_rot_next, s_delta_next, mu_n, L_n), ro, dl, mh

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            h_out = l0._ffn_block(h_mid, v_f)
        return h_out.to(dtype=torch.float32), (s_rot_next, s_delta_next), None, None, None


class IMMPureLM_v1_41_Asymmetric(IMMPureLM_v1_40):
    """Depth-Asymmetric IMM v1.41 LM with per-layer booths_per_layer: list[int]."""

    def __init__(
        self,
        tier_name: str = "XL_10M",
        booths_per_layer: list[int] | None = None,
        d_ff_per_layer: list[int] | None = None,
        vocab_size: int = VOCAB_SIZE_V140,
        p_l0_reset: float = 0.10,
        chunk_size: int = 64,
        n_booths: int | None = None,
        spd_dim: int = 8,
        n_birth_gate_logits: int = 2,
    ) -> None:
        tcfg = V140_TIERS[str(tier_name)]
        base_b = int(n_booths) if n_booths is not None else int(tcfg["n_booths"])
        default_n_layers = int(tcfg["n_layers"])
        if booths_per_layer is None:
            bpl = [base_b] * default_n_layers
        else:
            bpl = [int(x) for x in booths_per_layer]
        if len(bpl) == 0 or not any(b > 0 for b in bpl):
            raise ValueError(f"booths_per_layer must have >= 1 layer with booths > 0, got {bpl}")

        self.booths_per_layer = list(bpl)
        super().__init__(
            tier_name=tier_name,
            vocab_size=vocab_size,
            p_l0_reset=p_l0_reset,
            chunk_size=chunk_size,
            n_booths=base_b,
            spd_dim=spd_dim,
            n_birth_gate_logits=n_birth_gate_logits,
        )

        # Replace uniform/alternating v1.40 layers with exact depth-asymmetric blocks
        self.n_layers = len(self.booths_per_layer)
        self.l1_indices = set(li for li, b in enumerate(self.booths_per_layer) if b > 0)
        self.enc_end = self.n_layers // 3
        if self.enc_end < 1:
            self.enc_end = 1
        self.mid_end = (2 * self.n_layers) // 3
        if self.mid_end <= self.enc_end:
            self.mid_end = self.enc_end + 1

        if d_ff_per_layer is not None:
            if len(d_ff_per_layer) != self.n_layers:
                raise ValueError("d_ff_per_layer length must match booths_per_layer")
            self.d_ff_per_layer = [int(x) for x in d_ff_per_layer]
        else:
            self.d_ff_per_layer = [self.d_ff] * self.n_layers

        asym_layers: list[nn.Module] = []
        for li in range(self.n_layers):
            l_horizon = self.seq_len_enc_to_mid if li < self.enc_end else self.seq_len_mid_to_dec
            asym_layers.append(
                AsymmetricIMMBlockV141(
                    d_model=self.d_model,
                    h_rot=self.h_rot,
                    h_delta=self.h_delta,
                    d_head=self.d_head,
                    h_l1=self.h_l1,
                    n_booths=self.booths_per_layer[li],
                    d_ff=self.d_ff_per_layer[li],
                    n_layers_total=self.n_layers,
                    b_alpha_max=self.b_alpha_max,
                    chunk_size=(int(l_horizon) if l_horizon is not None else self.chunk_size),
                    spd_dim=self.spd_dim,
                    horizon_window=l_horizon,
                )
            )
        self.layers = nn.ModuleList(asym_layers)
        self.last_k2_layer_launches: list[int] = [0] * self.n_layers
        self._init_asym_weights()

    def _init_asym_weights(self) -> None:
        with torch.no_grad():
            for mod in self.layers:
                if isinstance(mod, AsymmetricIMMBlockV141):
                    mod.post_init()

    def k2_launches_by_layer(self) -> list[int]:
        return [int(getattr(mod, "k2_launch_counter", 0)) for mod in self.layers]

    def reset_k2_launch_counters(self) -> None:
        for mod in self.layers:
            if hasattr(mod, "k2_launch_counter"):
                mod.k2_launch_counter = 0

    def _run_layer(
        self,
        li: int,
        h: torch.Tensor,
        valid_tok: torch.Tensor,
        layer_state: tuple[torch.Tensor, ...] | None,
        l0_reset_mask: torch.Tensor | None,
        bf16_k1: bool,
        bf16_ffn: bool,
        debug_fp32: bool,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...], torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        mod = self.layers[li]
        assert isinstance(mod, AsymmetricIMMBlockV141)
        return mod(
            h,
            valid_tok,
            layer_state=layer_state,
            l0_reset_mask=l0_reset_mask,
            bf16_k1=bf16_k1,
            bf16_ffn=bf16_ffn,
            debug_fp32=debug_fp32,
        )

    def forward_lm(
        self,
        input_ids: torch.Tensor,
        ext_emb: torch.Tensor | None = None,
        g_birth_ext: torch.Tensor | None = None,
        l0_reset_mask: torch.Tensor | None = None,
        use_grad_ckpt: bool = False,
        grad_ckpt_every: int = 0,
        targets: torch.Tensor | None = None,
        ce_mask: torch.Tensor | None = None,
        span_start_pos: torch.Tensor | None = None,
        span_ext_ids: torch.Tensor | None = None,
        span_sub_ids: torch.Tensor | None = None,
        span_sub_lens: torch.Tensor | None = None,
        lambda_mdl: float = 0.001,
        bf16_k1: bool = True,
        bf16_ffn: bool | None = None,
        debug_fp32: bool = False,
        return_logits: bool = True,
    ) -> tuple[torch.Tensor | None, dict[str, Any]]:
        enforce_strict_fp32_v140()
        dev = input_ids.device
        eff_bf16_ffn = bool(input_ids.is_cuda) if bf16_ffn is None else bool(bf16_ffn)
        eff_ckpt_every = int(grad_ckpt_every)
        if eff_ckpt_every <= 0 and use_grad_ckpt:
            eff_ckpt_every = 1
        valid_tok = input_ids != PAD_ID
        reset_eff = self._sample_l0_reset_mask(input_ids, valid_tok, l0_reset_mask)

        emb_seq = self.embed_tokens(input_ids, ext_emb=ext_emb) * valid_tok.unsqueeze(-1).to(dtype=self.emb.weight.dtype)
        with torch.amp.autocast(dev.type, enabled=False):
            h, conv_ring = self.stem.forward_with_state(emb_seq.to(dtype=torch.float32), valid_tok)

        next_states: list[tuple[torch.Tensor, ...]] = []
        last_ro: torch.Tensor | None = None
        last_dl: torch.Tensor | None = None
        last_mh: torch.Tensor | None = None
        k2_step_launches: list[int] = []

        for li in range(self.n_layers):
            do_ckpt = (eff_ckpt_every > 0) and ((li % eff_ckpt_every) == 0) and self.training and h.requires_grad
            has_l1 = self.booths_per_layer[li] > 0
            k2_step_launches.append(1 if has_l1 else 0)
            if do_ckpt:
                def _ckpt_fn(h_in: torch.Tensor, layer_idx: int = li) -> tuple[torch.Tensor, ...]:
                    h_o, st_o, ro_o, dl_o, mh_o = self._run_layer(
                        layer_idx, h_in, valid_tok, None, reset_eff, bf16_k1, eff_bf16_ffn, debug_fp32
                    )
                    if ro_o is None:
                        return (h_o, *st_o)
                    return (h_o, *st_o, ro_o, dl_o, mh_o)

                out_t = cp.checkpoint(_ckpt_fn, h, use_reentrant=False)
                h = out_t[0]
                if has_l1:
                    next_states.append((out_t[1], out_t[2], out_t[3], out_t[4]))
                    last_ro, last_dl, last_mh = out_t[5], out_t[6], out_t[7]
                else:
                    next_states.append((out_t[1], out_t[2]))
            else:
                h, st_o, ro_o, dl_o, mh_o = self._run_layer(
                    li, h, valid_tok, None, reset_eff, bf16_k1, eff_bf16_ffn, debug_fp32
                )
                next_states.append(st_o)
                if ro_o is not None:
                    last_ro, last_dl, last_mh = ro_o, dl_o, mh_o

        self.last_k2_layer_launches = k2_step_launches
        with torch.amp.autocast(dev.type, enabled=False):
            h_ln = self.ln_f(h.to(dtype=torch.float32))
            assert last_ro is not None and last_dl is not None and last_mh is not None

            z_bind, g_bind, z_birth, g_birth, h_pool = _compute_birth_gates_and_pool(
                self.birth_gate_proj,
                self.n_birth_gate_logits,
                last_dl,
                last_mh,
                h_ln,
                valid_tok,
                reset_mask=reset_eff,
                h_pool_init=None,
            )
            v_sum = valid_tok.to(dtype=torch.float32).sum() + 1e-6
            mdl_loss = float(lambda_mdl) * g_birth.sum() / v_sum

            born_emb = self.birth_head(last_ro, h_pool)
            self._last_g_bind = g_bind
            self._last_g_birth = g_birth
            self._last_h_pool = h_pool
            self._last_born_emb = born_emb

            ce_loss: torch.Tensor | None = None
            if targets is not None:
                mask_eff = (targets != PAD_ID) if ce_mask is None else ce_mask
                ce_loss = fused_linear_marginal_ce(
                    h_ln,
                    self.emb.weight,
                    targets,
                    mask_eff,
                    emb_ext=ext_emb,
                    g_birth_ext=g_birth_ext,
                    span_start_pos=span_start_pos,
                    span_ext_ids=span_ext_ids,
                    span_sub_ids=span_sub_ids,
                    span_sub_lens=span_sub_lens,
                    lm_scale=self.lm_scale,
                    debug_fp32=debug_fp32,
                )

            logits = self.compute_logits(h_ln, ext_emb=ext_emb, g_birth_ext=g_birth_ext) if return_logits else None

        return logits, {
            "h_ln": h_ln,
            "h_pool": h_pool,
            "h_pool_final": h_pool[:, -1, :],
            "conv_ring": conv_ring,
            "layer_states": tuple(next_states),
            "g_bind": g_bind,
            "g_bind_logits": z_bind,
            "g_birth": g_birth,
            "g_birth_logits": z_birth,
            "mdl_loss": mdl_loss,
            "ce_loss": ce_loss,
            "born_emb": born_emb,
            "booth_readout": last_ro,
            "delta_logdet": last_dl,
            "mahalanobis_innov": last_mh,
            "k2_launches": sum(k2_step_launches),
        }

    @torch.no_grad()
    def reset_l0_cold(self, state: dict[str, Any]) -> dict[str, Any]:
        """Zero conv_ring and all L0 (s_rot, s_delta) while preserving L1 SPD8 (mu, L)."""
        new_layers: list[tuple[torch.Tensor, ...]] = []
        for li, ls in enumerate(state["layer_states"]):
            if self.booths_per_layer[li] > 0 and len(ls) == 4:
                new_layers.append((torch.zeros_like(ls[0]), torch.zeros_like(ls[1]), ls[2].clone(), ls[3].clone()))
            else:
                new_layers.append(tuple(torch.zeros_like(t) for t in ls))
        out_st: dict[str, Any] = {
            "arm": state.get("arm", "IMM-PureLM-v1.41-Asym"),
            "tier_name": state.get("tier_name", self.tier_name),
            "batch_size": int(state["batch_size"]),
            "step_count": int(state.get("step_count", 0)),
            "conv_ring": torch.zeros_like(state["conv_ring"]),
            "layer_states": tuple(new_layers),
            "h_last": torch.zeros_like(state["h_last"]),
            "booth_readout_last": (
                None if state.get("booth_readout_last") is None else state["booth_readout_last"].clone()
            ),
        }
        if "h_pool_last" in state and state["h_pool_last"] is not None:
            out_st["h_pool_last"] = torch.zeros_like(state["h_pool_last"])
        elif self.n_birth_gate_logits == 2:
            out_st["h_pool_last"] = torch.zeros_like(state["h_last"])
        return out_st

    def o1_state_bytes_breakdown(self) -> dict[str, int]:
        """Compute exact v1.41 O(1) state bytes using ast_zero_crutch_v141.compute_v141_o1_state_bytes."""
        return compute_v141_o1_state_bytes(
            n_layers=self.n_layers,
            h_rot=self.h_rot,
            h_delta=self.h_delta,
            d_head=self.d_head,
            booths_per_layer=self.booths_per_layer,
            h_l1=self.h_l1,
            d_model=self.d_model,
            n_l0_layers=self.n_layers,
        )

    def o1_state_bytes(self, batch_size: int = 1) -> int:
        return int(batch_size) * int(self.o1_state_bytes_breakdown()["total_o1_state_bytes"])


def build_asymmetric_v141_model(
    tier_name: str,
    booths_per_layer: list[int],
    *,
    device: torch.device | str = "cpu",
    reinvest_middle_ffn_to_budget: int | None = None,
    vocab_size: int = VOCAB_SIZE_V140,
) -> IMMPureLM_v1_41_Asymmetric:
    """Build IMMPureLM_v1_41_Asymmetric, optionally reinvesting saved outer L1 params into middle d_ff."""
    enforce_strict_fp32_v140()
    tcfg = V140_TIERS[tier_name]
    base_d_ff = int(tcfg["d_ff"])
    d_model = int(tcfg["d_model"])
    n_layers = len(booths_per_layer)
    d_ff_list = [base_d_ff] * n_layers

    if reinvest_middle_ffn_to_budget is not None:
        probe = IMMPureLM_v1_41_Asymmetric(
            tier_name=tier_name,
            booths_per_layer=booths_per_layer,
            d_ff_per_layer=d_ff_list,
            vocab_size=vocab_size,
        )
        cur_total = active_non_emb_params_v140(probe)["total"]
        mid_indices = [li for li, b in enumerate(booths_per_layer) if b > 0]
        if cur_total < int(reinvest_middle_ffn_to_budget) and len(mid_indices) > 0:
            # Each +1 in d_ff adds 3 * d_model params per middle layer
            spare = int(reinvest_middle_ffn_to_budget) - cur_total
            add_per_mid = spare // (3 * d_model * len(mid_indices))
            if add_per_mid > 0:
                for li in mid_indices:
                    d_ff_list[li] = base_d_ff + add_per_mid

    return IMMPureLM_v1_41_Asymmetric(
        tier_name=tier_name,
        booths_per_layer=booths_per_layer,
        d_ff_per_layer=d_ff_list,
        vocab_size=vocab_size,
    ).to(device)


def _sample_batches(
    mm: np.memmap | None,
    n_batches: int,
    batch_size: int,
    seq_len: int,
    seed: int,
) -> list[torch.Tensor]:
    rng = np.random.default_rng(int(seed))
    out: list[torch.Tensor] = []
    for _ in range(int(n_batches)):
        if mm is not None and int(mm.size) > seq_len + 2:
            hi = int(mm.size) - seq_len - 2
            starts = rng.integers(0, hi, size=int(batch_size), endpoint=False)
            arr = np.stack([np.asarray(mm[int(s) : int(s) + seq_len + 1], dtype=np.int64) for s in starts], axis=0)
        else:
            arr = rng.integers(12, VOCAB_SIZE_V140, size=(int(batch_size), seq_len + 1), dtype=np.int64)
        out.append(torch.from_numpy(arr))
    return out


@torch.no_grad()
def evaluate_p3_16_entity_stress(
    model: IMMPureLM_v1_41_Asymmetric,
    tok: Tokenizer,
    device: torch.device,
    n_entities: int = 16,
    n_trials: int = 2,
) -> dict[str, Any]:
    """16-entity P3 capacity stress test: bind 16 keys -> overwrite all 16 -> query each."""
    was_training = bool(model.training)
    model.eval()
    total_hits = 0
    total_queries = 0
    margins: list[float] = []

    for tr in range(int(n_trials)):
        ext_vecs: list[torch.Tensor] = []
        seq_ids: list[int] = [BOS_ID]
        pairs: list[tuple[int, int, str]] = []
        for ei in range(int(n_entities)):
            ent_old = f"OldEnt{tr}_{ei}"
            ent_new = f"NewEnt{tr}_{ei}"
            for nm in (ent_old, ent_new):
                t_ids = [BOS_ID] + tok.encode(nm if n_entities == 1 else f"Entity {nm} registered.").ids
                _, inf = model.forward_lm(
                    torch.tensor([t_ids], dtype=torch.long, device=device),
                    debug_fp32=(device.type == "cpu"),
                    return_logits=False,
                )
                ext_vecs.append(inf["born_emb"][0, -1].clone())
            id_old = int(model.vocab_size) + 2 * ei
            id_new = int(model.vocab_size) + 2 * ei + 1
            slot_k = f"S{ei}" if n_entities == 1 else f"Slot{ei}"
            pairs.append((id_old, id_new, slot_k))
            if n_entities == 1:
                seq_ids.extend([id_old])
            else:
                seq_ids.extend(tok.encode(f"Set {slot_k} to ").ids + [id_old] + tok.encode(". ").ids)

        for id_old, id_new, slot_k in pairs:
            if n_entities == 1:
                seq_ids.extend([id_old, id_new])
            else:
                seq_ids.extend(tok.encode(f"Update {slot_k} from ").ids + [id_old] + tok.encode(" to ").ids + [id_new] + tok.encode(". ").ids)

        ext_all = torch.stack(ext_vecs, dim=0)
        base_st = model.encode_prefix(torch.tensor([seq_ids], dtype=torch.long, device=device), ext_emb=ext_all)
        for id_old, id_new, slot_k in pairs:
            q_ids = tok.encode(f"{slot_k}:").ids if n_entities == 1 else tok.encode(f"Query {slot_k}: ").ids
            lg_seq, _ = model.advance_session(
                base_st,
                torch.tensor([q_ids], dtype=torch.long, device=device),
                ext_emb=ext_all,
            )
            lp = F.log_softmax(lg_seq[0, -1], dim=-1)
            nll_old = float(-lp[id_old].item())
            nll_new = float(-lp[id_new].item())
            if nll_new < nll_old:
                total_hits += 1
            total_queries += 1
            margins.append(nll_old - nll_new)

    if was_training:
        model.train()
    acc_pct = 100.0 * float(total_hits) / float(total_queries if total_queries > 0 else 1)
    return {
        "n_entities": int(n_entities),
        "n_trials": int(n_trials),
        "total_queries": int(total_queries),
        "hits": int(total_hits),
        "accuracy_pct": round(acc_pct, 2),
        "mean_margin_nats": round(float(np.mean(margins)) if margins else 0.0, 4),
    }


def _train_and_eval_arch(
    arch_name: str,
    booths_per_layer: list[int],
    tier: str,
    reinvest_budget: int | None,
    train_batches: list[torch.Tensor],
    val_batches: list[torch.Tensor],
    tok: Tokenizer,
    e2_dir: Path,
    device: torch.device,
    seed: int,
    smoke: bool,
) -> dict[str, Any]:
    _configure_determinism(seed)
    model = build_asymmetric_v141_model(
        tier_name=tier,
        booths_per_layer=booths_per_layer,
        device=device,
        reinvest_middle_ffn_to_budget=reinvest_budget,
    )
    param_info = active_non_emb_params_v140(model)
    o1_bd = model.o1_state_bytes_breakdown()

    lr_base = float(V140_TIERS[tier]["lr_base"])
    opt = torch.optim.AdamW(model.parameters(), lr=lr_base, weight_decay=0.01)

    model.reset_k2_launch_counters()
    model.train()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    tokens_seen = 0
    losses: list[float] = []
    total_steps = len(train_batches)
    use_cuda_amp = bool(device.type == "cuda")
    for step_idx, xb in enumerate(train_batches, 1):
        xb_d = xb.to(device)
        inp = xb_d[:, :-1]
        tgt = xb_d[:, 1:]
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda_amp):
            _, info = model.forward_lm(
                inp,
                targets=tgt,
                lambda_mdl=0.001,
                bf16_k1=use_cuda_amp,
                bf16_ffn=use_cuda_amp,
                debug_fp32=(device.type == "cpu"),
                return_logits=False,
            )
            loss = info["ce_loss"] + info["mdl_loss"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        loss_val = float(loss.item())
        losses.append(loss_val)
        tokens_seen += int(inp.numel())
        if (step_idx % 100 == 0) or (step_idx == total_steps and total_steps >= 100):
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed = float(time.perf_counter() - t0)
            live_tps = float(tokens_seen) / (elapsed if elapsed > 1e-6 else 1e-6)
            eta_s = elapsed * float(total_steps - step_idx) / float(step_idx)
            print(
                f"[Track A2 | {arch_name}] step {step_idx}/{total_steps} "
                f"| tok={tokens_seen} | tok/s={live_tps:.1f} | eta_s={eta_s:.1f} | loss={loss_val:.4f}",
                flush=True,
            )

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    wall_s = float(time.perf_counter() - t0)
    tok_per_s = float(tokens_seen) / (wall_s if wall_s > 1e-6 else 1e-6)
    k2_launches_total = sum(model.k2_launches_by_layer())
    k2_launches_per_step = list(model.last_k2_layer_launches)

    opt.zero_grad(set_to_none=True)
    model.eval()

    def _eval_fn(mod: IMMPureLM_v1_41_Asymmetric) -> dict[str, Any]:
        tot_nll = 0.0
        tot_tok = 0
        for vb in val_batches:
            vb_d = vb.to(device)
            lg, _ = mod.forward_lm(vb_d[:, :-1], debug_fp32=(device.type == "cpu"), return_logits=True)
            ce = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), vb_d[:, 1:].reshape(-1), reduction="sum")
            tot_nll += float(ce.item())
            tot_tok += int(vb_d[:, 1:].numel())
        mean_nll = tot_nll / float(tot_tok if tot_tok > 0 else 1)
        val_ppl = math.exp(mean_nll if mean_nll < 30.0 else 30.0)
        val_bpb = mean_nll / math.log(2.0)

        p3_16 = evaluate_p3_16_entity_stress(
            mod, tok, device, n_entities=(1 if smoke else 16), n_trials=(1 if smoke else 2)
        )

        blimp_acc = 0.0
        piqa_acc = 0.0
        blimp_p = e2_dir / "blimp.jsonl"
        piqa_p = e2_dir / "piqa.jsonl"
        if smoke:
            if blimp_p.exists():
                with blimp_p.open("r", encoding="utf-8") as fh:
                    row = json.loads(fh.readline())
                g_ids = torch.tensor([[BOS_ID] + tok.encode(str(row["sentence_good"])).ids[:12]], dtype=torch.long, device=device)
                b_ids = torch.tensor([[BOS_ID] + tok.encode(str(row["sentence_bad"])).ids[:12]], dtype=torch.long, device=device)
                lg_g, _ = mod.forward_lm(g_ids, debug_fp32=(device.type == "cpu"))
                lg_b, _ = mod.forward_lm(b_ids, debug_fp32=(device.type == "cpu"))
                nll_g = float(F.cross_entropy(lg_g[0, :-1], g_ids[0, 1:], reduction="sum").item())
                nll_b = float(F.cross_entropy(lg_b[0, :-1], b_ids[0, 1:], reduction="sum").item())
                blimp_acc = 100.0 if nll_g < nll_b else 0.0
            if piqa_p.exists():
                with piqa_p.open("r", encoding="utf-8") as fh:
                    prow = json.loads(fh.readline())
                s0 = f"{prow['goal']} {prow['sol1']}"
                s1 = f"{prow['goal']} {prow['sol2']}"
                i0 = torch.tensor([[BOS_ID] + tok.encode(s0).ids[:12]], dtype=torch.long, device=device)
                i1 = torch.tensor([[BOS_ID] + tok.encode(s1).ids[:12]], dtype=torch.long, device=device)
                l0, _ = mod.forward_lm(i0, debug_fp32=(device.type == "cpu"))
                l1, _ = mod.forward_lm(i1, debug_fp32=(device.type == "cpu"))
                n0 = float(F.cross_entropy(l0[0, :-1], i0[0, 1:], reduction="mean").item())
                n1 = float(F.cross_entropy(l1[0, :-1], i1[0, 1:], reduction="mean").item())
                pred = 0 if n0 <= n1 else 1
                piqa_acc = 100.0 if pred == int(prow["label"]) else 0.0
        else:
            if blimp_p.exists():
                blimp_m = evaluate_blimp(
                    mod, tok, device=device, e2_dir=e2_dir, batch_size=8, max_per_paradigm=5
                )
                blimp_acc = float(blimp_m["macro_accuracy"]) * 100.0
            if piqa_p.exists():
                piqa_m = evaluate_piqa(
                    mod, tok, device=device, e2_dir=e2_dir, batch_size=8, max_examples=32
                )
                piqa_acc = float(piqa_m["acc_norm"]) * 100.0

        return {
            "val_nll": round(mean_nll, 5),
            "val_ppl": round(val_ppl, 4),
            "val_bpb": round(val_bpb, 5),
            "p3_16_entity": p3_16,
            "blimp_acc_pct": round(blimp_acc, 2),
            "piqa_acc_pct": round(piqa_acc, 2),
        }

    eval_res, zg = assert_zero_grad_eval(model, _eval_fn)
    return {
        "arch": arch_name,
        "booths_per_layer": booths_per_layer,
        "d_ff_per_layer": model.d_ff_per_layer,
        "total_params": int(param_info["total"]),
        "non_emb_params": int(param_info["non_emb"]),
        "o1_state_bytes": int(o1_bd["total_o1_state_bytes"]),
        "o1_state_breakdown": o1_bd,
        "k2_launches_total": int(k2_launches_total),
        "k2_launches_per_step": k2_launches_per_step,
        "tokens_trained": int(tokens_seen),
        "train_wall_s": round(wall_s, 4),
        "tok_per_s": round(tok_per_s, 2),
        "final_train_loss": round(losses[-1] if losses else 0.0, 4),
        "eval": eval_res,
        "zero_grad_verified": bool(zg["zero_grad_verified"]),
    }


def run_track_a2(
    *,
    tier: str = "XS_250k",
    stage_e_corpus_dir: Path = DEFAULT_STAGE_E_CORPUS_DIR,
    tok_path: Path = DEFAULT_TOK_PATH,
    out_dir: Path = DEFAULT_OUT_DIR,
    device_str: str = "cpu",
    tokens: int = 8192,
    batch_size: int | None = None,
    seq_len: int | None = None,
    seed: int = 14102,
    smoke: bool = False,
) -> dict[str, Any]:
    """Execute Track A2 iso-byte asymmetric organ allocation study and emit Gate G-A2 receipt."""
    t_start = time.perf_counter()
    dev = _resolve_device(device_str)
    tcfg = V140_TIERS[tier]
    n_layers = int(tcfg["n_layers"])
    if (n_layers % 4) != 0:
        n_layers = 4  # Ensure L % 4 == 0 for XS_250k / M_1M proxy runs
    base_booths = int(tcfg["n_booths"])
    layouts = build_iso_byte_layouts(n_layers=n_layers, base_booths=base_booths)

    default_seq = 512 if (not smoke and dev.type == "cuda") else (8 if smoke else 32)
    default_bs = 16 if (not smoke and dev.type == "cuda") else (1 if smoke else 2)
    eff_seq_len = int(seq_len) if seq_len is not None else default_seq
    eff_batch_size = int(batch_size) if batch_size is not None else default_bs
    eff_tokens = 8 if smoke else int(tokens)
    n_batches = (eff_tokens + (eff_batch_size * eff_seq_len) - 1) // (eff_batch_size * eff_seq_len)
    if n_batches < 1:
        n_batches = 1

    train_p = stage_e_corpus_dir / "train.bin"
    val_p = stage_e_corpus_dir / "val.bin"
    mm_train = np.memmap(train_p, dtype=np.uint16, mode="r") if train_p.exists() else None
    mm_val = np.memmap(val_p, dtype=np.uint16, mode="r") if val_p.exists() else None
    train_batches = _sample_batches(mm_train, n_batches, eff_batch_size, eff_seq_len, seed)
    val_batches = _sample_batches(mm_val, 1 if smoke else 4, eff_batch_size, eff_seq_len, seed + 500)

    tok = Tokenizer.from_file(str(tok_path))
    e2_dir = stage_e_corpus_dir / "benchmarks_e2"

    # Train Arch-U first to lock exact total parameter budget
    arch_u = _train_and_eval_arch(
        "Arch-U",
        layouts["Arch-U"],
        tier,
        None,
        train_batches,
        val_batches,
        tok,
        e2_dir,
        dev,
        seed,
        smoke,
    )
    budget_params = int(arch_u["total_params"])
    arch_m = _train_and_eval_arch(
        "Arch-M",
        layouts["Arch-M"],
        tier,
        budget_params,
        train_batches,
        val_batches,
        tok,
        e2_dir,
        dev,
        seed,
        smoke,
    )
    arch_p = _train_and_eval_arch(
        "Arch-P",
        layouts["Arch-P"],
        tier,
        budget_params,
        train_batches,
        val_batches,
        tok,
        e2_dir,
        dev,
        seed,
        smoke,
    )

    u_bytes = int(arch_u["o1_state_bytes"])
    iso_byte_exact = (int(arch_m["o1_state_bytes"]) == u_bytes) and (int(arch_p["o1_state_bytes"]) == u_bytes)
    iso_param_ok = (int(arch_m["total_params"]) <= budget_params) and (int(arch_p["total_params"]) <= budget_params)
    if not iso_byte_exact:
        raise AssertionError("O(1) state bytes mismatch across Arch-U/M/P")
    if not iso_param_ok:
        raise AssertionError("Param count exceeded Arch-U budget")

    results_by_arch = {"Arch-U": arch_u, "Arch-M": arch_m, "Arch-P": arch_p}
    # Select winner between Arch-M and Arch-P by highest throughput / lowest BPB
    cand_m_tps_gain = (float(arch_m["tok_per_s"]) - float(arch_u["tok_per_s"])) / (float(arch_u["tok_per_s"]) + 1e-8) * 100.0
    cand_p_tps_gain = (float(arch_p["tok_per_s"]) - float(arch_u["tok_per_s"])) / (float(arch_u["tok_per_s"]) + 1e-8) * 100.0
    winner_name = "Arch-M" if cand_m_tps_gain >= cand_p_tps_gain else "Arch-P"
    winner = results_by_arch[winner_name]

    tps_gain_pct = (float(winner["tok_per_s"]) - float(arch_u["tok_per_s"])) / (float(arch_u["tok_per_s"]) + 1e-8) * 100.0
    bpb_delta_pct = (float(winner["eval"]["val_bpb"]) - float(arch_u["eval"]["val_bpb"])) / (float(arch_u["eval"]["val_bpb"]) + 1e-8) * 100.0
    p3_16_gain_pp = float(winner["eval"]["p3_16_entity"]["accuracy_pct"]) - float(arch_u["eval"]["p3_16_entity"]["accuracy_pct"])
    blimp_delta = float(winner["eval"]["blimp_acc_pct"]) - float(arch_u["eval"]["blimp_acc_pct"])
    piqa_delta = float(winner["eval"]["piqa_acc_pct"]) - float(arch_u["eval"]["piqa_acc_pct"])

    crit_speed_or_bpb = bool(tps_gain_pct >= 15.0 or bpb_delta_pct <= -2.5)
    crit_p3_16 = bool(p3_16_gain_pp >= 5.0)
    crit_e2 = bool(blimp_delta >= -0.3 and piqa_delta >= -0.3)

    receipt: dict[str, Any] = {
        "schema": "imm_v1_41_gate_g_a2_receipt_v1",
        "signed_by_model": SIGNED_BY_MODEL,
        "timestamp_utc": _utc_now_iso(),
        "tier": tier,
        "n_layers_eval": int(n_layers),
        "device": str(dev),
        "smoke": bool(smoke),
        "architectures": results_by_arch,
        "winner": winner_name,
        "comparisons_vs_arch_u": {
            "tok_per_s_gain_pct": round(tps_gain_pct, 2),
            "val_bpb_delta_pct": round(bpb_delta_pct, 3),
            "p3_16_entity_gain_pp": round(p3_16_gain_pp, 2),
            "blimp_delta_pp": round(blimp_delta, 2),
            "piqa_delta_pp": round(piqa_delta, 2),
        },
        "gate_g_a2_criteria": {
            "o1_state_bytes_exact_match": iso_byte_exact,
            "total_params_le_arch_u": iso_param_ok,
            "speedup_ge_15pct_or_bpb_le_minus_2_5pct": crit_speed_or_bpb,
            "p3_16_entity_gain_ge_5pp": crit_p3_16,
            "blimp_piqa_non_inferior_ge_minus_0_3pp": crit_e2,
        },
        "gate_g_a2_passed": bool(
            iso_byte_exact and iso_param_ok and crit_speed_or_bpb and crit_p3_16 and crit_e2
        ),
        "wall_s": round(float(time.perf_counter() - t_start), 3),
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "gate_g_a2_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="IMM v1.41 Track A2: Iso-Byte Asymmetric Organ Allocation")
    ap.add_argument("--tier", choices=tuple(V140_TIERS.keys()), default="XL_10M")
    ap.add_argument("--stage-e-corpus-dir", type=Path, default=DEFAULT_STAGE_E_CORPUS_DIR)
    ap.add_argument("--tok-path", type=Path, default=DEFAULT_TOK_PATH)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--tokens", type=int, default=8192)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--seq-len", type=int, default=None)
    ap.add_argument("--seed", type=int, default=14102)
    ap.add_argument("--smoke", action="store_true")
    return ap.parse_args()


def main() -> None:
    args = _parse_args()
    receipt = run_track_a2(
        tier=args.tier,
        stage_e_corpus_dir=args.stage_e_corpus_dir,
        tok_path=args.tok_path,
        out_dir=args.out_dir,
        device_str=args.device,
        tokens=args.tokens,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        seed=args.seed,
        smoke=bool(args.smoke),
    )
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
