"""Stage 1.38 Precursor Token LM Models: Node 0 (unmodified v1.36 DualSpeed) + Fair Baselines (IEEE FP32)."""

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

import ast
from collections.abc import Callable
import json
import math
import pathlib
from typing import Any

import torch
from torch import nn
import torch.nn.functional as F
import torch.utils.checkpoint as cp

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

from imm_kernels.gated_deltanet_v138_cuda import (
    gated_deltanet_step_autograd as gated_deltanet_step_autograd_v138,
    reference_gated_deltanet_step as reference_gated_deltanet_step_v138,
)
from imm_v1_11_1_stress.models import N_OPS, _init_weights
from imm_v1_11_1_stress.stats_utils import active_non_emb_params
from imm_v1_19_ext.datasets_1_19 import EOS_ID, PAD_ID, VOCAB_SIZE
from imm_v1_36_scaling.baselines_1_36 import (
    CausalNextTokenHead,
    GatedDeltaNetBlockV136,
    TrunkMLPBlock,
    _apply_rope_offset,
)
from imm_v1_36_scaling.models_1_36 import (
    D_KEY,
    D_STATE,
    D_VAL,
    K_CAB,
    K_STAGES,
    ClauseRespectingLocalBlockStemMS,
    IMMDualSpeedSingleKernelLayerV136,
    IMMDualSpeedV136Model,
    LayerRoleConfig,
    _alg_gate,
    assert_model_parity_v136,
    build_mup_optimizer_v136,
    compute_o1_state_bytes_v136,
    enforce_strict_fp32,
    fast_working_role,
    pack_spd8_upper,
    persistent_cabinet_v136_autograd,
    reference_cabinet_v136_rollout,
    slow_archival_role,
    unpack_spd8_upper,
)

enforce_strict_fp32()

_V136_GATES_PATH = pathlib.Path(__file__).resolve().parent.parent / "imm_v1_36_scaling" / "gates.json"

V138_TIERS: dict[str, dict[str, Any]] = {
    "XS_125k": {
        "target": 125000,
        "band": [121250, 128750],
        "d_model": 64,
        "n_head": 4,
        "H_cab": 1,
        "L_cab": 2,
        "ff_stem": 128,
        "ff_cab_node0": 68,
        "ff_cab": 174,
        "H_r": 1,
        "D_k_rot": 32,
        "D_v_rot": 16,
        "ff_cab_w2": 120,
        "ff_rot_lin": 460,
        "ff_rot_delta": 428,
        "H_r_w3": 2,
        "D_k_rot_w3": 32,
        "D_v_rot_w3": 16,
        "ff_cab_w3": 120,
        "ff_rot_w3": 413,
        "H_r_w4_s2": 2,
        "D_k_rot_w4_s2": 32,
        "D_v_rot_w4_s2": 16,
        "ff_rot_w4_s2": 344,
        "H_r_w4_s4": 2,
        "D_k_rot_w4_s4": 32,
        "D_v_rot_w4_s4": 16,
        "ff_rot_w4_s4": 344,
        "ff_cab_w4": 120,
        "ff_mix_w4": 64,
        "H_r_w5_s1": 2,
        "D_k_rot_w5_s1": 32,
        "D_v_rot_w5_s1": 16,
        "ff_rot_w5_s1": 346,
        "H_r_w5_s2": 2,
        "D_k_rot_w5_s2": 32,
        "D_v_rot_w5_s2": 16,
        "ff_rot_w5_s2": 346,
        "ff_cab_w5": 120,
        "H_r_w6": 2,
        "D_k_rot_w6": 32,
        "D_v_rot_w6": 32,
        "ff_rot_w6": 313,
        "ff_rot_w7": 247,
        "n_seq": 4,
        "ff_tf": 116,
        "ff_dn": 112,
        "lr_base": 0.0028,
    },
    "S_250k": {
        "target": 250000,
        "band": [242500, 257500],
        "d_model": 64,
        "n_head": 4,
        "H_cab": 2,
        "L_cab": 2,
        "ff_stem": 128,
        "ff_cab_node0": 303,
        "ff_cab": 402,
        "H_r": 2,
        "D_k_rot": 32,
        "D_v_rot": 32,
        "ff_cab_w2": 320,
        "ff_rot_lin": 890,
        "ff_rot_delta": 858,
        "H_r_w3": 4,
        "D_k_rot_w3": 32,
        "D_v_rot_w3": 16,
        "ff_cab_w3": 320,
        "ff_rot_w3": 822,
        "H_r_w4_s2": 2,
        "D_k_rot_w4_s2": 64,
        "D_v_rot_w4_s2": 32,
        "ff_rot_w4_s2": 756,
        "H_r_w4_s4": 4,
        "D_k_rot_w4_s4": 32,
        "D_v_rot_w4_s4": 32,
        "ff_rot_w4_s4": 689,
        "ff_cab_w4": 320,
        "ff_mix_w4": 64,
        "H_r_w5_s1": 3,
        "D_k_rot_w5_s1": 64,
        "D_v_rot_w5_s1": 24,
        "ff_rot_w5_s1": 683,
        "H_r_w5_s2": 4,
        "D_k_rot_w5_s2": 64,
        "D_v_rot_w5_s2": 16,
        "ff_rot_w5_s2": 626,
        "ff_cab_w5": 320,
        "H_r_w6": 3,
        "D_k_rot_w6": 64,
        "D_v_rot_w6": 32,
        "ff_rot_w6": 659,
        "ff_rot_w7": 593,
        "n_seq": 4,
        "ff_tf": 366,
        "ff_dn": 362,
        "ff_memless": 429,
        "n_memless": 4,
        "lr_base": 0.0028,
    },
    "M_1M": {
        "target": 1000000,
        "band": [970000, 1030000],
        "d_model": 128,
        "n_head": 8,
        "H_cab": 4,
        "L_cab": 2,
        "H_r_w6": 3,
        "D_k_rot_w6": 64,
        "D_v_rot_w6": 32,
        "ff_rot_w6": 1739,
        "ff_cab_w5": 937,
        "n_seq": 5,
        "ff_tf": 523,
        "ff_dn": 515,
        "lr_base": 0.0028,
    },
    "L_4M": {
        "target": 4000000,
        "band": [3880000, 4120000],
        "d_model": 256,
        "n_head": 16,
        "H_cab": 6,
        "L_cab": 2,
        "H_r_w6": 3,
        "D_k_rot_w6": 64,
        "D_v_rot_w6": 48,
        "ff_rot_w6": 4063,
        "ff_cab_w5": 2189,
        "n_seq": 6,
        "ff_tf": 788,
        "ff_dn": 772,
        "lr_base": 0.0028,
    },
    "XL_10M": {
        "target": 10000000,
        "band": [9700000, 10300000],
        "d_model": 384,
        "n_head": 24,
        "H_cab": 8,
        "L_cab": 2,
        "H_r_w6": 3,
        "D_k_rot_w6": 64,
        "D_v_rot_w6": 64,
        "ff_rot_w6": 7190,
        "ff_cab_w5": 3872,
        "n_seq": 7,
        "ff_tf": 1090,
        "ff_dn": 1066,
        "lr_base": 0.0028,
    },
    "XXL_30M": {
        "target": 30000000,
        "band": [29100000, 30900000],
        "d_model": 512,
        "n_head": 32,
        "H_cab": 8,
        "L_cab": 2,
        "H_r_w6": 3,
        "D_k_rot_w6": 64,
        "D_v_rot_w6": 96,
        "ff_rot_w6": 17585,
        "ff_cab_w5": 9469,
        "n_seq": 10,
        "ff_tf": 1904,
        "ff_dn": 1887,
        "lr_base": 0.0028,
    },
}


def apply_vram_fraction_from_env(device: torch.device | str) -> float | None:
    """Apply IMM_MAX_VRAM_FRACTION on startup when running on CUDA."""
    dev = torch.device(str(device))
    raw = os.environ.get("IMM_MAX_VRAM_FRACTION", "").strip()
    if not raw or dev.type != "cuda" or not torch.cuda.is_available():
        return None
    frac = float(raw)
    if 0.0 < frac <= 1.0:
        torch.cuda.set_per_process_memory_fraction(frac, 0 if dev.index is None else int(dev.index))
        return frac
    return None


def load_v136_gates() -> dict[str, Any]:
    """Load frozen Stage 1.36 gates config."""
    return json.loads(_V136_GATES_PATH.read_text(encoding="utf-8"))


def sample_next_token(
    logits: torch.Tensor,
    temperature: float = 0.0,
    top_p: float = 1.0,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample or greedily select next token ID [B, 1] without banned AST ops."""
    if float(temperature) <= 0.0:
        _, top_idx = torch.topk(logits, k=1, dim=-1)
        return top_idx
    scaled = logits / float(temperature)
    if float(top_p) < 1.0:
        sorted_logits, sorted_idx = torch.sort(scaled, descending=True, dim=-1)
        sorted_probs = torch.softmax(sorted_logits, dim=-1)
        cumprobs = torch.cumsum(sorted_probs, dim=-1)
        remove = (cumprobs - sorted_probs) > float(top_p)
        keep_first = torch.zeros_like(remove)
        keep_first[..., 0] = True
        remove = remove & (~keep_first)
        filtered = torch.where(remove, sorted_logits.new_full((), -1e9), sorted_logits)
        probs_sorted = torch.softmax(filtered, dim=-1)
        choice_sorted = torch.multinomial(probs_sorted, num_samples=1, generator=generator)
        return sorted_idx.gather(-1, choice_sorted)
    probs = torch.softmax(scaled, dim=-1)
    return torch.multinomial(probs, num_samples=1, generator=generator)


class Node0DualSpeedV136LM(nn.Module):
    """Node 0: Unmodified v1.36 DualSpeed (2,004 B/head) + ClauseRespectingLocalBlockStemMS + CausalNextTokenHead.

    Provides an honest diagnostic wrapper for non-16-divisible sequences (right-pad with PAD_ID)
    and O(1)-state incremental `.generate()` matching parallel `.forward_lm()` to <= 1e-5.
    """

    def __init__(
        self,
        tier_name: str = "S_250k",
        vocab_size: int = VOCAB_SIZE,
        gates: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.tier_name = str(tier_name)
        g = load_v136_gates() if gates is None else gates
        tcfg = V138_TIERS[self.tier_name]
        self.d_model = int(tcfg["d_model"])
        self.h_cab = int(tcfg["H_cab"])
        self.l_cab = int(tcfg["L_cab"])
        self.block_size = 16
        self.vocab_size = int(vocab_size)

        self.core = IMMDualSpeedV136Model(
            d_model=self.d_model,
            h_cab=self.h_cab,
            l_cab=self.l_cab,
            ff_stem=int(tcfg["ff_stem"]),
            ff_cab=int(tcfg.get("ff_cab_node0", tcfg["ff_cab"])),
            variant="IMM-DualSpeed",
            vocab_size=self.vocab_size,
            block_size=self.block_size,
            task="babilong",
            gates=g,
        )
        # Pure LM mode: remove unused 6-way room classifier head so 0 unused params exist.
        self.core.bb_head = None
        self.lm_head = CausalNextTokenHead(self.d_model, self.d_model)
        _init_weights(self.lm_head)
        self._last_a_mean: torch.Tensor = torch.zeros(())

    @property
    def layers(self) -> nn.ModuleList:
        return self.core.layers

    def _pad_right_to_block(self, input_ids: torch.Tensor) -> tuple[torch.Tensor, int]:
        t_orig = int(input_ids.shape[1])
        rem = t_orig % self.block_size
        pad_r = (self.block_size - rem) % self.block_size
        if pad_r > 0:
            return F.pad(input_ids, (0, pad_r), value=PAD_ID), t_orig
        return input_ids, t_orig

    def forward_lm(
        self,
        input_ids: torch.Tensor,
        eager_reference: bool = False,
        ckpt_stride: int | None = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        enforce_strict_fp32()
        padded_ids, t_orig = self._pad_right_to_block(input_ids)
        h_blk, valid_blk, hidden_tok = self.core.encode_blocks(padded_ids)
        h_out, next_states, a_mean = self.core._run_stack(
            h_blk,
            valid_blk,
            prefix_states=None,
            eager_reference=eager_reference,
            ckpt_stride=ckpt_stride,
        )
        self._last_a_mean = a_mean
        h_hist = self.core.ln_out(h_out)
        logits_full = self.lm_head.forward_logits(hidden_tok, h_hist, self.core.emb.weight)
        logits = logits_full[:, :t_orig, :]
        return logits, {
            "h_out": h_out,
            "h_hist": h_hist,
            "valid_blk": valid_blk,
            "next_states": next_states,
            "a_mean": a_mean,
        }

    @torch.no_grad()
    def encode_prefix(self, prefix_ids: torch.Tensor, compute_lm_loss: bool | None = None) -> dict[str, Any]:
        del compute_lm_loss
        padded_ids, _ = self._pad_right_to_block(prefix_ids)
        return self.core.encode_prefix(padded_ids, eager_reference=False)

    @torch.no_grad()
    def o1_state_tensors(self, prefix_ids: torch.Tensor) -> list[torch.Tensor]:
        """Return actual persistent O(1) state tensors for byte-count verification."""
        st = self.encode_prefix(prefix_ids)
        tensors: list[torch.Tensor] = []
        for l_state in st["layer_states"]:
            for t in l_state:
                tensors.append(t)
        return tensors

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int,
        eos_token_id: int | None = EOS_ID,
        temperature: float = 0.0,
        top_p: float = 1.0,
        generator: torch.Generator | None = None,
        return_logits: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """O(1)-state incremental generation matching parallel forward_lm() to <= 1e-5."""
        enforce_strict_fp32()
        b, l_p = prompt_ids.shape
        dev = prompt_ids.device
        dtype = self.core.emb.weight.dtype
        bs = self.block_size

        k_done = (int(l_p) - 1) // bs if int(l_p) > 0 else 0
        if k_done > 0:
            done_ids = prompt_ids[:, : k_done * bs]
            h_blk_d, valid_blk_d, _ = self.core.encode_blocks(done_ids)
            h_out_d, layer_states, _ = self.core._run_stack(
                h_blk_d, valid_blk_d, prefix_states=None, eager_reference=False
            )
            h_hist_prev = self.core.ln_out(h_out_d[:, -1, :])
        else:
            layer_states = None
            h_hist_prev = torch.zeros(b, self.d_model, device=dev, dtype=dtype)

        cur_blk_tokens = prompt_ids[:, k_done * bs :]
        generated: list[torch.Tensor] = []
        step_logits_list: list[torch.Tensor] = []
        finished = torch.zeros(b, dtype=torch.bool, device=dev)

        for _ in range(int(max_new_tokens)):
            cur_len = int(cur_blk_tokens.shape[1])
            pad_r = bs - cur_len
            blk_padded = F.pad(cur_blk_tokens, (0, pad_r), value=PAD_ID) if pad_r > 0 else cur_blk_tokens
            h_blk_c, valid_blk_c, hidden_tok_c = self.core.encode_blocks(blk_padded)
            tok_repr = hidden_tok_c[:, 0, cur_len - 1, :]
            h_ctx = self.lm_head.hist_proj(h_hist_prev)
            step_logits = F.linear(self.lm_head.ln_lm(tok_repr + h_ctx), self.core.emb.weight) * self.lm_head.lm_scale
            if return_logits:
                step_logits_list.append(step_logits)

            next_tok = sample_next_token(step_logits, temperature=temperature, top_p=top_p, generator=generator)
            if eos_token_id is not None:
                next_tok = torch.where(finished.unsqueeze(-1), next_tok.new_full((), int(eos_token_id)), next_tok)
                finished = finished | (next_tok.squeeze(-1) == int(eos_token_id))
            generated.append(next_tok)

            if cur_len == bs:
                h_out_c, layer_states, _ = self.core._run_stack(
                    h_blk_c, valid_blk_c, prefix_states=layer_states, eager_reference=False
                )
                h_hist_prev = self.core.ln_out(h_out_c[:, -1, :])
                cur_blk_tokens = next_tok
            else:
                cur_blk_tokens = torch.cat([cur_blk_tokens, next_tok], dim=1)

            if eos_token_id is not None and (not return_logits) and bool(finished.all()):
                break

        out_ids = torch.cat([prompt_ids] + generated, dim=1) if generated else prompt_ids
        if return_logits:
            lg_stack = torch.stack(step_logits_list, dim=1) if step_logits_list else torch.empty(b, 0, self.vocab_size, device=dev)
            return out_ids, lg_stack
        return out_ids


class CausalTFRoPEBlockLM(nn.Module):
    """AST-clean Causal RoPE Transformer block using torch.where (zero masked_fill)."""

    def __init__(self, d_model: int, n_head: int, ff_dim: int) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_head = int(n_head)
        assert self.d_model % self.n_head == 0
        self.d_h = self.d_model // self.n_head
        self.ln1 = nn.LayerNorm(self.d_model)
        self.wq = nn.Linear(self.d_model, self.d_model, bias=False)
        self.wk = nn.Linear(self.d_model, self.d_model, bias=False)
        self.wv = nn.Linear(self.d_model, self.d_model, bias=False)
        self.wo = nn.Linear(self.d_model, self.d_model, bias=False)
        self.ln2 = nn.LayerNorm(self.d_model)
        self.ff1 = nn.Linear(self.d_model, int(ff_dim), bias=False)
        self.ff2 = nn.Linear(int(ff_dim), self.d_model, bias=False)

    def forward(
        self,
        hidden: torch.Tensor,
        valid_q: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        pos_offset: int = 0,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        b, q_len, _ = hidden.shape
        x = self.ln1(hidden)
        q = _apply_rope_offset(_fp64_linear(x, self.wq).view(b, q_len, self.n_head, self.d_h).transpose(1, 2), pos_offset)
        k_new = _apply_rope_offset(_fp64_linear(x, self.wk).view(b, q_len, self.n_head, self.d_h).transpose(1, 2), pos_offset)
        v_new = _fp64_linear(x, self.wv).view(b, q_len, self.n_head, self.d_h).transpose(1, 2)

        if kv_cache is not None:
            k_pfx, v_pfx, valid_pfx = kv_cache
            k_all = torch.cat([k_pfx, k_new], dim=2)
            v_all = torch.cat([v_pfx, v_new], dim=2)
            valid_k = torch.cat([valid_pfx, valid_q], dim=1)
        else:
            k_all, v_all, valid_k = k_new, v_new, valid_q

        if kv_cache is None and bool(valid_q.all()):
            out = F.scaled_dot_product_attention(q, k_all, v_all, is_causal=True)
        else:
            t_pfx = 0 if kv_cache is None else kv_cache[0].shape[2]
            k_len = k_all.shape[2]
            q_pos = torch.arange(t_pfx, t_pfx + q_len, device=hidden.device).unsqueeze(1)
            k_pos = torch.arange(0, k_len, device=hidden.device).unsqueeze(0)
            causal = k_pos <= q_pos
            allow = causal.unsqueeze(0) & valid_k.unsqueeze(1)
            row_empty = ~allow.any(dim=-1, keepdim=True)
            if bool(row_empty.any()):
                allow_first = torch.zeros_like(allow)
                allow_first[:, :, 0:1] = row_empty
                allow = allow | allow_first
            out = F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=allow.unsqueeze(1))

        out = out.transpose(1, 2).contiguous().view(b, q_len, self.d_model)
        hidden = hidden + _fp64_linear(out, self.wo)
        hidden = hidden + self.ff2(F.gelu(self.ff1(self.ln2(hidden))))
        hidden = hidden * valid_q.unsqueeze(-1).to(dtype=hidden.dtype)
        return hidden, (k_all, v_all, valid_k)


class CausalTFRoPEFairLM(nn.Module):
    """Token-level iso-param Causal RoPE Transformer LM baseline (S_250k / XS_125k)."""

    def __init__(self, tier_name: str = "S_250k", vocab_size: int = VOCAB_SIZE) -> None:
        super().__init__()
        self.tier_name = str(tier_name)
        tcfg = V138_TIERS[self.tier_name]
        self.d_model = int(tcfg["d_model"])
        self.n_head = int(tcfg["n_head"])
        self.n_layers = int(tcfg["n_seq"])
        self.vocab_size = int(vocab_size)
        self.emb = nn.Embedding(self.vocab_size, self.d_model, padding_idx=PAD_ID)
        self.blocks = nn.ModuleList(
            [CausalTFRoPEBlockLM(self.d_model, self.n_head, int(tcfg["ff_tf"])) for _ in range(self.n_layers)]
        )
        self.ln_out = nn.LayerNorm(self.d_model)
        self.lm_scale = 8.0 / math.sqrt(float(self.d_model))
        self.use_grad_ckpt = False
        _init_weights(self)

    def forward_lm(self, input_ids: torch.Tensor) -> tuple[torch.Tensor, dict[str, Any]]:
        enforce_strict_fp32()
        valid = input_ids != PAD_ID
        h = self.emb(input_ids) * valid.unsqueeze(-1).to(dtype=self.emb.weight.dtype)
        kv_caches = []
        do_ckpt = bool(self.training and self.use_grad_ckpt)
        for blk in self.blocks:
            if do_ckpt:
                h, kv_c = cp.checkpoint(
                    lambda h_in, b_mod=blk: b_mod(h_in, valid, kv_cache=None, pos_offset=0),
                    h,
                    use_reentrant=False,
                )
            else:
                h, kv_c = blk(h, valid, kv_cache=None, pos_offset=0)
            kv_caches.append(kv_c)
        logits = _fp64_tied_logits(self.ln_out(h), self.emb.weight, self.lm_scale)
        return logits, {"kv_caches": kv_caches}

    @torch.no_grad()
    def encode_prefix(self, prefix_ids: torch.Tensor, compute_lm_loss: bool | None = None) -> dict[str, Any]:
        del compute_lm_loss
        _, aux = self.forward_lm(prefix_ids)
        return {"kv_caches": aux["kv_caches"]}

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int,
        eos_token_id: int | None = EOS_ID,
        temperature: float = 0.0,
        top_p: float = 1.0,
        generator: torch.Generator | None = None,
        return_logits: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        enforce_strict_fp32()
        b, l_p = prompt_ids.shape
        dev = prompt_ids.device
        valid = prompt_ids != PAD_ID
        h = self.emb(prompt_ids) * valid.unsqueeze(-1).to(dtype=self.emb.weight.dtype)
        kv_caches = []
        for blk in self.blocks:
            h, kv_c = blk(h, valid, kv_cache=None, pos_offset=0)
            kv_caches.append(kv_c)
        cur_h = h[:, -1:, :]
        pos_off = int(l_p)

        generated: list[torch.Tensor] = []
        step_logits_list: list[torch.Tensor] = []
        finished = torch.zeros(b, dtype=torch.bool, device=dev)

        for step_idx in range(int(max_new_tokens)):
            step_logits = _fp64_tied_logits(self.ln_out(cur_h[:, 0, :]), self.emb.weight, self.lm_scale)
            if return_logits:
                step_logits_list.append(step_logits)
            next_tok = sample_next_token(step_logits, temperature=temperature, top_p=top_p, generator=generator)
            if eos_token_id is not None:
                next_tok = torch.where(finished.unsqueeze(-1), next_tok.new_full((), int(eos_token_id)), next_tok)
                finished = finished | (next_tok.squeeze(-1) == int(eos_token_id))
            generated.append(next_tok)
            if eos_token_id is not None and (not return_logits) and bool(finished.all()):
                break
            if step_idx + 1 < int(max_new_tokens):
                v_next = next_tok != PAD_ID
                h_next = self.emb(next_tok) * v_next.unsqueeze(-1).to(dtype=self.emb.weight.dtype)
                new_caches = []
                for li, blk in enumerate(self.blocks):
                    h_next, kv_c = blk(h_next, v_next, kv_cache=kv_caches[li], pos_offset=pos_off)
                    new_caches.append(kv_c)
                kv_caches = new_caches
                cur_h = h_next
                pos_off += 1

        out_ids = torch.cat([prompt_ids] + generated, dim=1) if generated else prompt_ids
        if return_logits:
            lg_stack = torch.stack(step_logits_list, dim=1) if step_logits_list else torch.empty(b, 0, self.vocab_size, device=dev)
            return out_ids, lg_stack
        return out_ids


class _GatedDeltaNetBlockV138(GatedDeltaNetBlockV136):
    """Multi-GPU context-safe GatedDeltaNet block backed by gated_deltanet_v138_cuda."""

    def forward(
        self,
        hidden: torch.Tensor,
        valid_blk: torch.Tensor,
        init_state: torch.Tensor | None = None,
        eager_reference: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, k_len, _ = hidden.shape
        x = self.ln1(hidden)
        q = _fp64_linear(x, self.wq).view(b, k_len, self.n_head, self.d_h)
        k = F.normalize(_fp64_linear(x, self.wk).view(b, k_len, self.n_head, self.d_h), p=2, dim=-1, eps=1e-6)
        v = _fp64_linear(x, self.wv).view(b, k_len, self.n_head, self.d_h)
        alpha = torch.sigmoid(_fp64_linear(x, self.w_alpha))
        beta = 2.0 * torch.sigmoid(_fp64_linear(x, self.w_beta))

        if hidden.is_cuda and not eager_reference:
            o_seq, state = gated_deltanet_step_autograd_v138(
                q, k, v, alpha, beta, valid_blk, init_state=init_state, ckpt_stride=self.ckpt_stride
            )
        else:
            o_seq, state = reference_gated_deltanet_step_v138(
                q, k, v, alpha, beta, valid_blk, init_state=init_state
            )

        all_valid = bool(valid_blk.all())
        out_seq = _fp64_linear(o_seq.reshape(b, k_len, self.d_model), self.wo)
        if not all_valid:
            out_seq = out_seq * valid_blk.unsqueeze(-1).to(dtype=out_seq.dtype)
        hidden = hidden + out_seq
        ff_out = self.ff2(F.gelu(self.ff1(self.ln2(hidden))))
        if not all_valid:
            ff_out = ff_out * valid_blk.unsqueeze(-1).to(dtype=ff_out.dtype)
        hidden = hidden + ff_out
        return hidden, state


class GatedDeltaNetFairLM(nn.Module):
    """Token-level iso-param GatedDeltaNet LM baseline (S_250k / XS_125k)."""

    def __init__(self, tier_name: str = "S_250k", vocab_size: int = VOCAB_SIZE) -> None:
        super().__init__()
        self.tier_name = str(tier_name)
        tcfg = V138_TIERS[self.tier_name]
        self.d_model = int(tcfg["d_model"])
        self.n_head = int(tcfg["n_head"])
        self.n_layers = int(tcfg["n_seq"])
        self.vocab_size = int(vocab_size)
        self.emb = nn.Embedding(self.vocab_size, self.d_model, padding_idx=PAD_ID)
        self.blocks = nn.ModuleList(
            [
                _GatedDeltaNetBlockV138(self.d_model, self.n_head, int(tcfg["ff_dn"]), ckpt_stride=16)
                for _ in range(self.n_layers)
            ]
        )
        self.ln_out = nn.LayerNorm(self.d_model)
        self.lm_scale = 8.0 / math.sqrt(float(self.d_model))
        self.use_grad_ckpt = False
        _init_weights(self)

    def forward_lm(self, input_ids: torch.Tensor, eager_reference: bool = False) -> tuple[torch.Tensor, dict[str, Any]]:
        enforce_strict_fp32()
        valid = input_ids != PAD_ID
        h = self.emb(input_ids) * valid.unsqueeze(-1).to(dtype=self.emb.weight.dtype)
        states = []
        do_ckpt = bool(self.training and self.use_grad_ckpt and (not eager_reference))
        for blk in self.blocks:
            if do_ckpt:
                h, st = cp.checkpoint(
                    lambda h_in, b_mod=blk: b_mod(h_in, valid, init_state=None, eager_reference=False),
                    h,
                    use_reentrant=False,
                )
            else:
                h, st = blk(h, valid, init_state=None, eager_reference=eager_reference)
            states.append(st)
        logits = _fp64_tied_logits(self.ln_out(h), self.emb.weight, self.lm_scale)
        return logits, {"states": states}

    @torch.no_grad()
    def encode_prefix(self, prefix_ids: torch.Tensor, compute_lm_loss: bool | None = None) -> dict[str, Any]:
        del compute_lm_loss
        _, aux = self.forward_lm(prefix_ids)
        return {"states": aux["states"]}

    @torch.no_grad()
    def o1_state_tensors(self, prefix_ids: torch.Tensor) -> list[torch.Tensor]:
        st = self.encode_prefix(prefix_ids)
        return list(st["states"])

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int,
        eos_token_id: int | None = EOS_ID,
        temperature: float = 0.0,
        top_p: float = 1.0,
        generator: torch.Generator | None = None,
        return_logits: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        enforce_strict_fp32()
        b, _ = prompt_ids.shape
        dev = prompt_ids.device
        valid = prompt_ids != PAD_ID
        h = self.emb(prompt_ids) * valid.unsqueeze(-1).to(dtype=self.emb.weight.dtype)
        states = []
        for blk in self.blocks:
            h, st = blk(h, valid, init_state=None, eager_reference=False)
            states.append(st)
        cur_h = h[:, -1:, :]

        generated: list[torch.Tensor] = []
        step_logits_list: list[torch.Tensor] = []
        finished = torch.zeros(b, dtype=torch.bool, device=dev)

        for step_idx in range(int(max_new_tokens)):
            step_logits = _fp64_tied_logits(self.ln_out(cur_h[:, 0, :]), self.emb.weight, self.lm_scale)
            if return_logits:
                step_logits_list.append(step_logits)
            next_tok = sample_next_token(step_logits, temperature=temperature, top_p=top_p, generator=generator)
            if eos_token_id is not None:
                next_tok = torch.where(finished.unsqueeze(-1), next_tok.new_full((), int(eos_token_id)), next_tok)
                finished = finished | (next_tok.squeeze(-1) == int(eos_token_id))
            generated.append(next_tok)
            if eos_token_id is not None and (not return_logits) and bool(finished.all()):
                break
            if step_idx + 1 < int(max_new_tokens):
                v_next = next_tok != PAD_ID
                h_next = self.emb(next_tok) * v_next.unsqueeze(-1).to(dtype=self.emb.weight.dtype)
                new_states = []
                for li, blk in enumerate(self.blocks):
                    h_next, st = blk(h_next, v_next, init_state=states[li], eager_reference=False)
                    new_states.append(st)
                states = new_states
                cur_h = h_next

        out_ids = torch.cat([prompt_ids] + generated, dim=1) if generated else prompt_ids
        if return_logits:
            lg_stack = torch.stack(step_logits_list, dim=1) if step_logits_list else torch.empty(b, 0, self.vocab_size, device=dev)
            return out_ids, lg_stack
        return out_ids


class MemorylessSingleTurnLM(nn.Module):
    """Iso-param S_250k memoryless local-window LM (zero cross-turn / cross-block recurrence) for P3."""

    def __init__(self, tier_name: str = "S_250k", vocab_size: int = VOCAB_SIZE) -> None:
        super().__init__()
        self.tier_name = str(tier_name)
        tcfg = V138_TIERS[self.tier_name]
        self.d_model = int(tcfg["d_model"])
        self.block_size = 16
        self.vocab_size = int(vocab_size)
        self.emb = nn.Embedding(self.vocab_size, self.d_model, padding_idx=PAD_ID)
        self.stem = ClauseRespectingLocalBlockStemMS(self.d_model, ff_stem=int(tcfg["ff_stem"]), block_size=self.block_size)
        self.local_blocks = nn.ModuleList(
            [TrunkMLPBlock(self.d_model, ff_dim=int(tcfg["ff_memless"])) for _ in range(int(tcfg["n_memless"]))]
        )
        self.ln_out = nn.LayerNorm(self.d_model)
        self.lm_scale = 8.0 / math.sqrt(float(self.d_model))
        _init_weights(self)

    def _pad_right_to_block(self, input_ids: torch.Tensor) -> tuple[torch.Tensor, int]:
        t_orig = int(input_ids.shape[1])
        rem = t_orig % self.block_size
        pad_r = (self.block_size - rem) % self.block_size
        if pad_r > 0:
            return F.pad(input_ids, (0, pad_r), value=PAD_ID), t_orig
        return input_ids, t_orig

    def forward_lm(self, input_ids: torch.Tensor) -> tuple[torch.Tensor, dict[str, Any]]:
        enforce_strict_fp32()
        padded_ids, t_orig = self._pad_right_to_block(input_ids)
        _, _, hidden_tok = self.stem(self.emb(padded_ids), padded_ids)
        b, t_blk, l_blk, d = hidden_tok.shape
        h = hidden_tok.reshape(b, t_blk * l_blk, d)
        valid = (padded_ids != PAD_ID).unsqueeze(-1).to(dtype=h.dtype)
        for blk in self.local_blocks:
            h = blk(h) * valid
        logits = F.linear(self.ln_out(h), self.emb.weight) * self.lm_scale
        return logits[:, :t_orig, :], {}

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int,
        eos_token_id: int | None = EOS_ID,
        temperature: float = 0.0,
        top_p: float = 1.0,
        generator: torch.Generator | None = None,
        return_logits: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        enforce_strict_fp32()
        b, _ = prompt_ids.shape
        dev = prompt_ids.device
        cur_ids = prompt_ids
        generated: list[torch.Tensor] = []
        step_logits_list: list[torch.Tensor] = []
        finished = torch.zeros(b, dtype=torch.bool, device=dev)

        for _ in range(int(max_new_tokens)):
            logits, _ = self.forward_lm(cur_ids)
            step_logits = logits[:, -1, :]
            if return_logits:
                step_logits_list.append(step_logits)
            next_tok = sample_next_token(step_logits, temperature=temperature, top_p=top_p, generator=generator)
            if eos_token_id is not None:
                next_tok = torch.where(finished.unsqueeze(-1), next_tok.new_full((), int(eos_token_id)), next_tok)
                finished = finished | (next_tok.squeeze(-1) == int(eos_token_id))
            generated.append(next_tok)
            cur_ids = torch.cat([cur_ids, next_tok], dim=1)
            if eos_token_id is not None and (not return_logits) and bool(finished.all()):
                break

        if return_logits:
            lg_stack = torch.stack(step_logits_list, dim=1) if step_logits_list else torch.empty(b, 0, self.vocab_size, device=dev)
            return cur_ids, lg_stack
        return cur_ids


class CausalConvRingStem(nn.Module):
    """O(1) Causal Conv Ring (k=4, ring=[B, D, 3]) + pw_proj gated residual."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.ln1 = nn.LayerNorm(self.d_model)
        self.dw_conv = nn.Conv1d(
            self.d_model, self.d_model, kernel_size=4, padding=0, groups=self.d_model, bias=True
        )
        self.pw_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.pw_gate = nn.Linear(self.d_model, self.d_model, bias=True)

    def forward_with_state(
        self, emb_seq: torch.Tensor, valid_tok: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        v_f = valid_tok.unsqueeze(-1).to(dtype=emb_seq.dtype)
        hidden = emb_seq * v_f
        x_in = self.ln1(hidden) * v_f
        x_pad = F.pad(x_in.transpose(1, 2), (3, 0))
        c_out = self.dw_conv(x_pad).transpose(1, 2)
        gate = torch.sigmoid(self.pw_gate(x_in))
        h_out = (hidden + gate * self.pw_proj(F.gelu(c_out))) * v_f
        return h_out, x_pad[:, :, -3:]

    def forward(self, emb_seq: torch.Tensor, valid_tok: torch.Tensor) -> torch.Tensor:
        h_out, _ = self.forward_with_state(emb_seq, valid_tok)
        return h_out

    def step(
        self, emb_tok: torch.Tensor, valid_tok: torch.Tensor, conv_ring: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        v_f = valid_tok.unsqueeze(-1).to(dtype=emb_tok.dtype)
        hidden = emb_tok * v_f
        x_in = self.ln1(hidden) * v_f
        win = torch.cat([conv_ring, x_in.transpose(1, 2)], dim=2)
        c_out = self.dw_conv(win).transpose(1, 2)
        gate = torch.sigmoid(self.pw_gate(x_in))
        h_out = (hidden + gate * self.pw_proj(F.gelu(c_out))) * v_f
        return h_out, win[:, :, 1:]


class CausalMSConvRingStem(nn.Module):
    """O(1) Multi-Scale Causal Conv Ring (k=3 d=1 + k=3 d=2, ring=[B, D, 4]) + pw_proj gated residual."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.ln1 = nn.LayerNorm(self.d_model)
        self.dw_conv1 = nn.Conv1d(
            self.d_model, self.d_model, kernel_size=3, dilation=1, padding=0, groups=self.d_model, bias=True
        )
        self.dw_conv2 = nn.Conv1d(
            self.d_model, self.d_model, kernel_size=3, dilation=2, padding=0, groups=self.d_model, bias=True
        )
        self.pw_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.pw_gate = nn.Linear(self.d_model, self.d_model, bias=True)

    def forward_with_state(
        self, emb_seq: torch.Tensor, valid_tok: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        v_f = valid_tok.unsqueeze(-1).to(dtype=emb_seq.dtype)
        hidden = emb_seq * v_f
        x_in = self.ln1(hidden) * v_f
        x_pad = F.pad(x_in.transpose(1, 2), (4, 0))
        c1 = self.dw_conv1(x_pad[:, :, 2:]).transpose(1, 2)
        c2 = self.dw_conv2(x_pad).transpose(1, 2)
        gate = torch.sigmoid(self.pw_gate(x_in))
        h_out = (hidden + gate * self.pw_proj(F.gelu(c1 + c2))) * v_f
        return h_out, x_pad[:, :, -4:]

    def forward(self, emb_seq: torch.Tensor, valid_tok: torch.Tensor) -> torch.Tensor:
        h_out, _ = self.forward_with_state(emb_seq, valid_tok)
        return h_out

    def step(
        self, emb_tok: torch.Tensor, valid_tok: torch.Tensor, conv_ring: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        v_f = valid_tok.unsqueeze(-1).to(dtype=emb_tok.dtype)
        hidden = emb_tok * v_f
        x_in = self.ln1(hidden) * v_f
        win = torch.cat([conv_ring, x_in.transpose(1, 2)], dim=2)
        c1 = self.dw_conv1(win[:, :, 2:]).transpose(1, 2)
        c2 = self.dw_conv2(win).transpose(1, 2)
        gate = torch.sigmoid(self.pw_gate(x_in))
        h_out = (hidden + gate * self.pw_proj(F.gelu(c1 + c2))) * v_f
        return h_out, win[:, :, 1:]


def _fp64_linear(x: torch.Tensor, lin: nn.Linear) -> torch.Tensor:
    """Evaluate nn.Linear in FP64 so GEMM M-tiling cannot shift ULP rounding across sequence lengths."""
    b64 = lin.bias.to(dtype=torch.float64) if lin.bias is not None else None
    return F.linear(x.to(dtype=torch.float64), lin.weight.to(dtype=torch.float64), b64).to(dtype=x.dtype)


def _fp64_tied_logits(h_ln: torch.Tensor, emb_weight: torch.Tensor, lm_scale: float) -> torch.Tensor:
    """Evaluate tied LM head in FP64 so GEMM M-tiling never shifts logit ULP rounding across sequence lengths."""
    return F.linear(h_ln.to(dtype=torch.float64), emb_weight.to(dtype=torch.float64)).to(dtype=h_ln.dtype) * float(lm_scale)


def _fp64_head_linear(x: torch.Tensor, hl: Any) -> torch.Tensor:
    """Evaluate HeadLinear in FP64 so per-head GEMM M-tiling is invariant across parallel vs step."""
    x64 = x.to(dtype=torch.float64)
    w64 = hl.weight.to(dtype=torch.float64)
    if x.dim() == 4:
        y = torch.einsum("bhti,hoi->bhto", x64, w64)
        if hl.bias is not None:
            y = y + hl.bias.to(dtype=torch.float64).view(1, hl.h_cab, 1, hl.out_features)
        return y.to(dtype=x.dtype)
    y = torch.einsum("bhi,hoi->bho", x64, w64)
    if hl.bias is not None:
        y = y + hl.bias.to(dtype=torch.float64).view(1, hl.h_cab, hl.out_features)
    return y.to(dtype=x.dtype)


class CausalMSConvRing6Stem(nn.Module):
    """O(1) 6-Token Multi-Scale Causal Conv Ring (k=3 d=1,2,3; ring=[B, D, 6]) + pw_proj gated residual."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.ln1 = nn.LayerNorm(self.d_model)
        self.dw_conv1 = nn.Conv1d(
            self.d_model, self.d_model, kernel_size=3, dilation=1, padding=0, groups=self.d_model, bias=True
        )
        self.dw_conv2 = nn.Conv1d(
            self.d_model, self.d_model, kernel_size=3, dilation=2, padding=0, groups=self.d_model, bias=True
        )
        self.dw_conv3 = nn.Conv1d(
            self.d_model, self.d_model, kernel_size=3, dilation=3, padding=0, groups=self.d_model, bias=True
        )
        self.pw_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.pw_gate = nn.Linear(self.d_model, self.d_model, bias=True)

    def forward_with_state(
        self, emb_seq: torch.Tensor, valid_tok: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        v_f = valid_tok.unsqueeze(-1).to(dtype=emb_seq.dtype)
        hidden = emb_seq * v_f
        x_in = self.ln1(hidden) * v_f
        x_pad = F.pad(x_in.transpose(1, 2), (6, 0))
        c1 = self.dw_conv1(x_pad[:, :, 4:]).transpose(1, 2)
        c2 = self.dw_conv2(x_pad[:, :, 2:]).transpose(1, 2)
        c3 = self.dw_conv3(x_pad).transpose(1, 2)
        gate = torch.sigmoid(_fp64_linear(x_in, self.pw_gate))
        h_out = (hidden + gate * _fp64_linear(F.gelu(c1 + c2 + c3), self.pw_proj)) * v_f
        return h_out, x_pad[:, :, -6:]

    def forward(self, emb_seq: torch.Tensor, valid_tok: torch.Tensor) -> torch.Tensor:
        h_out, _ = self.forward_with_state(emb_seq, valid_tok)
        return h_out

    def step(
        self, emb_tok: torch.Tensor, valid_tok: torch.Tensor, conv_ring: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        v_f = valid_tok.unsqueeze(-1).to(dtype=emb_tok.dtype)
        hidden = emb_tok * v_f
        x_in = self.ln1(hidden) * v_f
        win = torch.cat([conv_ring, x_in.transpose(1, 2)], dim=2)
        c1 = self.dw_conv1(win[:, :, 4:]).transpose(1, 2)
        c2 = self.dw_conv2(win[:, :, 2:]).transpose(1, 2)
        c3 = self.dw_conv3(win).transpose(1, 2)
        gate = torch.sigmoid(_fp64_linear(x_in, self.pw_gate))
        h_out = (hidden + gate * _fp64_linear(F.gelu(c1 + c2 + c3), self.pw_proj)) * v_f
        return h_out, win[:, :, 1:]


class IMMDualSpeedTokenLayerV138(IMMDualSpeedSingleKernelLayerV136):
    """IMMDualSpeed 2,004 B/head layer with smooth (-3, +3) bounded zero-mean z_slot."""

    def encode_dual(
        self, h_blk: torch.Tensor, valid_blk: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, t_len, _ = h_blk.shape
        v_f = valid_blk.unsqueeze(-1).to(dtype=h_blk.dtype)
        v_f_4d = valid_blk.view(b, 1, t_len, 1).to(dtype=h_blk.dtype)
        x = self.ln_in(h_blk) * v_f
        v_raw = _fp64_linear(x, self.w_state).view(b, t_len, self.h_cab, D_STATE).transpose(1, 2)
        u_raw = _fp64_linear(x, self.w_act).view(b, t_len, self.h_cab, D_STATE).transpose(1, 2)
        v_seq = self.rms_state(v_raw) * v_f_4d
        u_seq = self.rms_act(u_raw) * v_f_4d
        return v_seq, u_seq, x

    def compute_patron_logit(self, h_blk: torch.Tensor) -> torch.Tensor:
        """Exact C3 muP width- and head-invariant patron logit with FP64 matmul."""
        x_gate = h_blk * torch.rsqrt(h_blk.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        inv_sqrt_d = 1.0 / math.sqrt(float(self.d_model))
        x64 = x_gate.to(dtype=torch.float64)
        z_shared = (x64 @ self.w_a_shared.to(dtype=torch.float64)) * inv_sqrt_d
        z_head = (x64 @ self.w_a_head.to(dtype=torch.float64)) * inv_sqrt_d
        z_patron = ((z_shared + z_head).transpose(1, 2)).to(dtype=h_blk.dtype)
        self._last_z_patron = z_patron
        return z_patron

    def forward(
        self,
        h_blk: torch.Tensor,
        valid_blk: torch.Tensor,
        init_state: tuple[torch.Tensor, ...] | None = None,
        eager_reference: bool = False,
        ckpt_stride: int | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        enforce_strict_fp32()
        b, t_len, _ = h_blk.shape
        if eager_reference:
            assert b <= 2 and t_len <= 32, f"eager_reference strictly limited to B<=2, T<=32; got B={b}, T={t_len}"
        stride = int(self.ckpt_stride if ckpt_stride is None else ckpt_stride)
        v_f = valid_blk.unsqueeze(-1).to(dtype=h_blk.dtype)
        v_f_4d = valid_blk.view(b, 1, t_len, 1).to(dtype=h_blk.dtype)

        v_seq, u_seq, _ = self.encode_dual(h_blk, valid_blk)
        self._last_v_seq = v_seq
        self._last_u_seq = u_seq
        self._last_valid_blk = valid_blk

        base_ops, g_roots, phi_mat, psi_mat = self._get_stationary_tensors()

        bw = torch.softmax(_fp64_head_linear(u_seq, self.w_base), dim=-1)
        bw64 = bw.to(dtype=torch.float64)
        v64 = v_seq.to(dtype=torch.float64)
        base64 = base_ops.to(dtype=torch.float64)
        v0_64 = bw64[..., 0:1] * torch.matmul(v64, base64[:, 0].transpose(-1, -2))
        for r_idx in range(1, N_OPS):
            v0_64 = v0_64 + bw64[..., r_idx : r_idx + 1] * torch.matmul(v64, base64[:, r_idx].transpose(-1, -2))
        v0_seq = v0_64.to(dtype=v_seq.dtype)

        alpha = torch.sigmoid(_fp64_head_linear(u_seq, self.w_gate))
        erase_logit = _fp64_head_linear(u_seq, self.w_erase)
        aw = torch.softmax(_fp64_head_linear(u_seq, self.w_anchor), dim=-1)
        p_anc = torch.einsum(
            "bhtr,hrkd->bhtkd", aw.to(dtype=torch.float64), self.anchor_bank.to(dtype=torch.float64)
        ).to(dtype=v_seq.dtype)
        route_lie = torch.softmax(_fp64_head_linear(u_seq, self.w_route), dim=-1)

        pi_m = torch.softmax(_fp64_head_linear(u_seq, self.w_cluster), dim=-1)
        pi64 = pi_m.to(dtype=torch.float64)
        c_cb = torch.einsum("bhtm,hmk->bhtk", pi64, self.C_m.to(dtype=torch.float64)).to(dtype=v_seq.dtype)
        p_cb = torch.einsum("bhtm,hmkd->bhtkd", pi64, self.P_km.to(dtype=torch.float64)).to(dtype=v_seq.dtype)

        phi_mix = torch.softmax(_fp64_head_linear(u_seq, self.w_phi_mix), dim=-1)
        phi = (
            torch.diag_embed(alpha.to(dtype=torch.float64))
            + torch.einsum("bhtr,hrkl->bhtkl", phi_mix.to(dtype=torch.float64), phi_mat.to(dtype=torch.float64))
        ).to(dtype=v_seq.dtype)

        psi_mix = torch.softmax(_fp64_head_linear(u_seq, self.w_psi_mix), dim=-1)
        psi = torch.einsum(
            "bhtr,hrkl->bhtkl", psi_mix.to(dtype=torch.float64), psi_mat.to(dtype=torch.float64)
        ).to(dtype=v_seq.dtype)

        z_patron = self.compute_patron_logit(h_blk)
        z_vip = _fp64_head_linear(u_seq, self.kv_w_vip).squeeze(-1)
        z_turn = _fp64_head_linear(u_seq, self.kv_w_turn).squeeze(-1)
        self._last_z_vip = z_vip
        self._last_z_turn = z_turn

        k_t = F.normalize(_fp64_head_linear(u_seq, self.kv_wk), p=2, dim=-1, eps=1e-6)
        q_t = F.normalize(_fp64_head_linear(u_seq, self.kv_wq), p=2, dim=-1, eps=1e-6)
        v_t = _fp64_head_linear(v_seq, self.kv_wv)
        z_slot_raw = _fp64_head_linear(u_seq, self.kv_wz)
        z_c = z_slot_raw - z_slot_raw.mean(dim=-1, keepdim=True)
        z_slot = z_c * torch.rsqrt(1.0 + (z_c / 3.0) * (z_c / 3.0))
        z_read = _fp64_head_linear(u_seq, self.kv_wz_read)
        gamma_t = _alg_gate(_fp64_head_linear(u_seq, self.kv_w_gamma).squeeze(-1))
        u_slot = _fp64_head_linear(u_seq, self.kv_w_u)

        self._last_gamma_t = gamma_t
        self._last_k_t = k_t
        self._last_route_lie = route_lie

        if init_state is None:
            phi_0: torch.Tensor | None = None
            occ_0: torch.Tensor | None = None
            cab_init: tuple[torch.Tensor, ...] | None = None
            k_mem_0 = self.K_anchor
            v_mem_0 = self.V_mem_0
        else:
            phi_0, occ_0, k_mem_0, v_mem_0, el_0, mu_0, lam_in_0, vp_0, jp_0, st_0 = init_state
            lam_0 = unpack_spd8_upper(lam_in_0) if (lam_in_0.dim() >= 1 and lam_in_0.shape[-1] == 36) else lam_in_0
            cab_init = (el_0, mu_0, lam_0, vp_0, jp_0, st_0)

        if (not eager_reference) and v_seq.is_cuda:
            if persistent_cabinet_v136_autograd is None:
                raise RuntimeError("imm_kernels.persistent_cabinet_v136_cuda unavailable on CUDA")
            out_cab = persistent_cabinet_v136_autograd(
                v_seq=v_seq,
                v0_seq=v0_seq,
                erase_logit=erase_logit,
                p_anc=p_anc,
                c_cb=c_cb,
                p_cb=p_cb,
                phi=phi,
                psi=psi,
                route_lie=route_lie,
                z_patron=z_patron,
                z_vip=z_vip,
                z_turn=z_turn,
                theta_C=self.theta_C,
                theta_kappa=self.theta_kappa,
                theta_vip=self.theta_vip,
                eta_vip=self.eta_vip,
                b_bar=self.b_bar,
                b_open=self.b_open,
                k_t=k_t,
                q_t=q_t,
                v_t=v_t,
                z_slot=z_slot,
                z_read=z_read,
                theta_rho=self.theta_rho,
                kappa_ptr=self.kappa_ptr,
                gamma_t=gamma_t,
                u_slot=u_slot,
                W_kv2lie=self.W_kv2lie,
                K_mem_0=k_mem_0,
                V_mem_0=v_mem_0,
                valid_blk=valid_blk,
                torus_theta=self.torus_theta,
                g_roots=g_roots,
                w_xattn_q=self.w_xattn_q,
                w_xattn_k=self.w_xattn_k,
                w_xattn_v=self.w_xattn_v,
                gamma_attn=self.gamma_attn,
                theta_q=self.theta_q,
                phi_0=phi_0,
                occ_0=occ_0,
                init_state=cab_init,
                gamma_prior=self.gamma_prior,
                lambda_eq=self.lambda_eq,
                damping=self.damping,
                temp_r=self.temp_r,
                ckpt_stride=stride,
                K_anchor=self.K_anchor,
                rho_persist=self.rho_persist,
            )
        else:
            assert reference_cabinet_v136_rollout is not None
            out_cab = reference_cabinet_v136_rollout(
                v_seq=v_seq,
                v0_seq=v0_seq,
                erase_logit=erase_logit,
                p_anc=p_anc,
                c_cb=c_cb,
                p_cb=p_cb,
                phi=phi,
                psi=psi,
                route_lie=route_lie,
                z_patron=z_patron,
                z_vip=z_vip,
                z_turn=z_turn,
                theta_C=self.theta_C,
                theta_kappa=self.theta_kappa,
                theta_vip=self.theta_vip,
                eta_vip=self.eta_vip,
                b_bar=self.b_bar,
                b_open=self.b_open,
                k_t=k_t,
                q_t=q_t,
                v_t=v_t,
                z_slot=z_slot,
                z_read=z_read,
                theta_rho=self.theta_rho,
                kappa_ptr=self.kappa_ptr,
                gamma_t=gamma_t,
                u_slot=u_slot,
                W_kv2lie=self.W_kv2lie,
                K_mem_0=k_mem_0,
                V_mem_0=v_mem_0,
                valid_blk=valid_blk,
                torus_theta=self.torus_theta,
                g_roots=g_roots,
                w_xattn_q=self.w_xattn_q,
                w_xattn_k=self.w_xattn_k,
                w_xattn_v=self.w_xattn_v,
                gamma_attn=self.gamma_attn,
                theta_q=self.theta_q,
                phi_0=phi_0,
                occ_0=occ_0,
                init_state=cab_init,
                gamma_prior=self.gamma_prior,
                lambda_eq=self.lambda_eq,
                damping=self.damping,
                temp_r=self.temp_r,
                ckpt_stride=stride,
                K_anchor=self.K_anchor,
                rho_persist=self.rho_persist,
            )

        (
            v_hat_seq,
            mu_read_seq,
            lam_diag_read_seq,
            v_kv_seq,
            phi_T,
            occ_T,
            k_mem_T,
            v_mem_T,
            el_T,
            mu_T,
            lam_T,
            v_prev_T,
            jac_prev_T,
            started_T,
            a_t_seq,
            r_write_seq,
            p_read_seq,
            backpressure_seq,
            r_bar_seq,
        ) = out_cab

        v_bht = valid_blk.unsqueeze(1).to(dtype=a_t_seq.dtype)
        a_mean = (a_t_seq * v_bht).sum() / (v_bht.sum() * float(self.h_cab) + 1e-6)

        self._last_a_t = a_t_seq
        self._last_a_mean = a_mean
        self._last_v_hat_seq = v_hat_seq
        self._last_mu_read_seq = mu_read_seq
        self._last_lam_diag_read_seq = lam_diag_read_seq
        self._last_v_kv_seq = v_kv_seq
        self._last_occ_T = occ_T
        self._last_r_write = r_write_seq
        self._last_p_read = p_read_seq
        self._last_backpressure = backpressure_seq
        self._last_r_bar = r_bar_seq
        self._last_K_mem_T = k_mem_T
        self._last_lam_T = lam_T

        lie_norm = self.rms_lie_out(v_hat_seq) * v_f_4d
        kv_norm = self.rms_kv_out(v_kv_seq) * v_f_4d
        lie_flat = lie_norm.transpose(1, 2).reshape(b, t_len, self.h_cab * D_STATE)
        kv_flat = kv_norm.transpose(1, 2).reshape(b, t_len, self.h_cab * self.d_val)

        lie_out = _fp64_linear(lie_flat, self.out_proj_lie) * v_f * self.out_proj_scale
        kv_out = _fp64_linear(kv_flat, self.out_proj_kv) * v_f * self.out_proj_scale
        self._last_lie_out = lie_out
        self._last_kv_out = kv_out

        h_mid = h_blk + lie_out + kv_out
        if self.ff1 is not None and self.ff2 is not None and self.ln_ff is not None:
            h_out = h_mid + self.ff2(F.gelu(self.ff1(self.ln_ff(h_mid)))) * v_f
        else:
            h_out = h_mid

        lam_utri_T = pack_spd8_upper(lam_T)
        state_T = (phi_T, occ_T, k_mem_T, v_mem_T, el_T, mu_T, lam_utri_T, v_prev_T, jac_prev_T, started_T)
        return h_out, state_T


def _build_wave1_roles(gates: dict[str, Any], l_cab: int) -> list[LayerRoleConfig]:
    presets = gates.get("role_presets", {})
    p_l0 = dict(presets.get("DualSpeed_L0") or {})
    p_l0["tau"] = 48.0
    p_l0["gamma_vip"] = 3.00
    p_l0["gamma_vip_trainable"] = False
    p_l0["b_open"] = 0.75
    p_l0["b_bar"] = -8.0
    p_l0["b_bar_trainable"] = False
    roles = [fast_working_role(out_proj_scale=1.0, block_size=1, tau=48.0, preset=p_l0)]
    p_l1 = presets.get("DualSpeed_L1")
    for _ in range(1, int(l_cab)):
        roles.append(slow_archival_role(out_proj_scale=1.0, preset=p_l1))
    return roles


class _TokenStepIMMDBaseLM(nn.Module):
    """Shared O(1) token-stepped (block_size=1) IMM-DualSpeed LM stack."""

    def __init__(
        self,
        stem: nn.Module,
        tier_name: str = "S_250k",
        vocab_size: int = VOCAB_SIZE,
        gates: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.tier_name = str(tier_name)
        g = load_v136_gates() if gates is None else gates
        tcfg = V138_TIERS[self.tier_name]
        self.d_model = int(tcfg["d_model"])
        self.h_cab = int(tcfg["H_cab"])
        self.l_cab = int(tcfg["L_cab"])
        self.block_size = 1
        self.vocab_size = int(vocab_size)

        roles = _build_wave1_roles(g, l_cab=self.l_cab)
        self.emb = nn.Embedding(self.vocab_size, self.d_model, padding_idx=PAD_ID)
        self.stem = stem
        self.layers = nn.ModuleList(
            [
                IMMDualSpeedTokenLayerV138(
                    d_model=self.d_model,
                    h_cab=self.h_cab,
                    ff_dim=int(tcfg["ff_cab"]),
                    role_cfg=roles[li],
                    k_stages=int(g.get("k_stages", K_STAGES)),
                    k_cab=int(g.get("k_cab", K_CAB)),
                    d_key=int(g.get("d_key", D_KEY)),
                    d_val=int(g.get("d_val", D_VAL)),
                    theta_q_init=float(g.get("theta_q_init", 3.0)),
                    z_patron_offset=float(g.get("z_patron_offset", 0.0)),
                    g_wa_init=float(g.get("g_wa_init", 0.95)),
                    rho_ptr_init=float(g.get("rho_ptr_init", 0.92)),
                    kappa_ptr_init=float(g.get("kappa_ptr_init", 1.25)),
                    gamma_rot_bias_init=float(g.get("gamma_rot_bias_init", 0.10)),
                    gamma_prior=float(g.get("gamma_prior", 0.3)),
                    lambda_eq=float(g.get("lambda_eq", 0.30)),
                    damping=float(g.get("damping", 0.02)),
                    temp_r=float(g.get("temp_r", 4.0)),
                    ckpt_stride=int(g.get("ckpt_stride", 16)),
                )
                for li in range(self.l_cab)
            ]
        )
        self.ln_out = nn.LayerNorm(self.d_model)
        self._last_a_t: torch.Tensor | None = None
        self._last_a_mean: torch.Tensor = torch.zeros(())
        self._last_lam_T: torch.Tensor | None = None

    def _init_imm_weights(self) -> None:
        _init_weights(self)
        with torch.no_grad():
            nn.init.normal_(self.emb.weight, mean=0.0, std=0.02)
            self.emb.weight[PAD_ID].zero_()
        for layer in self.layers:
            assert isinstance(layer, IMMDualSpeedTokenLayerV138)
            layer.post_init_layer()
            with torch.no_grad():
                layer.out_proj_lie.weight.mul_(0.75)
                layer.out_proj_kv.weight.mul_(0.75)
                if layer.ff2 is not None:
                    layer.ff2.weight.mul_(0.75)

    def _run_stack(
        self,
        h_stem: torch.Tensor,
        valid_tok: torch.Tensor,
        prefix_states: list[tuple[torch.Tensor, ...]] | None = None,
        eager_reference: bool = False,
        ckpt_stride: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, list[tuple[torch.Tensor, ...]], torch.Tensor]:
        next_states: list[tuple[torch.Tensor, ...]] = []
        a_tot = h_stem.new_zeros(())
        h_cur = h_stem
        h_l0 = h_stem
        for li, layer in enumerate(self.layers):
            assert isinstance(layer, IMMDualSpeedTokenLayerV138)
            init_st = None if prefix_states is None else prefix_states[li]
            h_cur, st_l = layer(
                h_cur,
                valid_tok,
                init_state=init_st,
                eager_reference=eager_reference,
                ckpt_stride=ckpt_stride,
            )
            if li == 0:
                h_l0 = h_cur
            next_states.append(st_l)
            a_tot = a_tot + layer._last_a_mean

        a_mean = a_tot / float(self.l_cab)
        last_layer = self.layers[-1]
        assert isinstance(last_layer, IMMDualSpeedTokenLayerV138)
        self._last_a_t = last_layer._last_a_t
        self._last_a_mean = a_mean
        self._last_lam_T = last_layer._last_lam_T
        return h_cur, h_l0, next_states, a_mean

    def _compute_logits(self, h_l1: torch.Tensor, h_l0: torch.Tensor, h_stem: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def forward_lm(
        self,
        input_ids: torch.Tensor,
        eager_reference: bool = False,
        ckpt_stride: int | None = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        enforce_strict_fp32()
        valid_tok = input_ids != PAD_ID
        emb_seq = self.emb(input_ids) * valid_tok.unsqueeze(-1).to(dtype=self.emb.weight.dtype)
        h_stem = self.stem(emb_seq, valid_tok)
        h_l1, h_l0, next_states, a_mean = self._run_stack(
            h_stem,
            valid_tok,
            prefix_states=None,
            eager_reference=eager_reference,
            ckpt_stride=ckpt_stride,
        )
        logits = self._compute_logits(h_l1, h_l0, h_stem)
        return logits, {
            "h_out": h_l1,
            "valid_blk": valid_tok,
            "next_states": next_states,
            "a_mean": a_mean,
        }

    @torch.no_grad()
    def encode_prefix(self, prefix_ids: torch.Tensor, compute_lm_loss: bool | None = None) -> dict[str, Any]:
        del compute_lm_loss
        enforce_strict_fp32()
        valid_tok = prefix_ids != PAD_ID
        emb_seq = self.emb(prefix_ids) * valid_tok.unsqueeze(-1).to(dtype=self.emb.weight.dtype)
        h_stem, conv_ring = self.stem.forward_with_state(emb_seq, valid_tok)
        h_l1, h_l0, next_states, a_mean = self._run_stack(h_stem, valid_tok, prefix_states=None)
        return {
            "conv_ring": conv_ring,
            "layer_states": next_states,
            "h_l1_last": h_l1[:, -1, :],
            "h_l0_last": h_l0[:, -1, :],
            "h_stem_last": h_stem[:, -1, :],
            "a_mean": a_mean,
        }

    @torch.no_grad()
    def o1_state_tensors(self, prefix_ids: torch.Tensor) -> list[torch.Tensor]:
        st = self.encode_prefix(prefix_ids)
        tensors: list[torch.Tensor] = [st["conv_ring"]]
        for l_state in st["layer_states"]:
            for t in l_state:
                tensors.append(t)
        return tensors

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int,
        eos_token_id: int | None = EOS_ID,
        temperature: float = 0.0,
        top_p: float = 1.0,
        generator: torch.Generator | None = None,
        return_logits: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        enforce_strict_fp32()
        b, _ = prompt_ids.shape
        dev = prompt_ids.device
        st = self.encode_prefix(prompt_ids)
        conv_ring = st["conv_ring"]
        layer_states = st["layer_states"]
        cur_h_l1 = st["h_l1_last"]
        cur_h_l0 = st["h_l0_last"]
        cur_h_stem = st["h_stem_last"]

        generated: list[torch.Tensor] = []
        step_logits_list: list[torch.Tensor] = []
        finished = torch.zeros(b, dtype=torch.bool, device=dev)

        for step_idx in range(int(max_new_tokens)):
            step_logits = self._compute_logits(cur_h_l1, cur_h_l0, cur_h_stem)
            if return_logits:
                step_logits_list.append(step_logits)
            next_tok = sample_next_token(step_logits, temperature=temperature, top_p=top_p, generator=generator)
            if eos_token_id is not None:
                next_tok = torch.where(finished.unsqueeze(-1), next_tok.new_full((), int(eos_token_id)), next_tok)
                finished = finished | (next_tok.squeeze(-1) == int(eos_token_id))
            generated.append(next_tok)
            if eos_token_id is not None and (not return_logits) and bool(finished.all()):
                break
            if step_idx + 1 < int(max_new_tokens):
                v_next = next_tok != PAD_ID
                emb_next = self.emb(next_tok) * v_next.unsqueeze(-1).to(dtype=self.emb.weight.dtype)
                h_stem_n, conv_ring = self.stem.step(emb_next, v_next, conv_ring)
                h_l1_n, h_l0_n, layer_states, _ = self._run_stack(
                    h_stem_n, v_next, prefix_states=layer_states, eager_reference=False
                )
                cur_h_l1 = h_l1_n[:, 0, :]
                cur_h_l0 = h_l0_n[:, 0, :]
                cur_h_stem = h_stem_n[:, 0, :]

        out_ids = torch.cat([prompt_ids] + generated, dim=1) if generated else prompt_ids
        if return_logits:
            lg_stack = torch.stack(step_logits_list, dim=1) if step_logits_list else torch.empty(b, 0, self.vocab_size, device=dev)
            return out_ids, lg_stack
        return out_ids


class TokenStepIMMDConvRingLM(_TokenStepIMMDBaseLM):
    """STRUCT_1_1: block_size=1 IMMDualSpeed (2,004 B/head) + O(1) k=4 Causal Conv Ring + clean unit-emb tied head."""

    def __init__(
        self,
        tier_name: str = "S_250k",
        vocab_size: int = VOCAB_SIZE,
        gates: dict[str, Any] | None = None,
    ) -> None:
        tcfg = V138_TIERS[str(tier_name)]
        super().__init__(
            stem=CausalConvRingStem(int(tcfg["d_model"])),
            tier_name=tier_name,
            vocab_size=vocab_size,
            gates=gates,
        )
        self.lm_scale = 8.0 / math.sqrt(float(self.d_model))
        self._init_imm_weights()

    def _compute_logits(self, h_l1: torch.Tensor, h_l0: torch.Tensor, h_stem: torch.Tensor) -> torch.Tensor:
        del h_l0, h_stem
        return F.linear(self.ln_out(h_l1), self.emb.weight) * self.lm_scale


class TokenStepIMMDMSConvNormHeadLM(_TokenStepIMMDBaseLM):
    """STRUCT_1_2: block_size=1 IMMDualSpeed + O(1) Multi-Scale Conv Ring + Residual Cosine-Stabilized Tied Head."""

    def __init__(
        self,
        tier_name: str = "S_250k",
        vocab_size: int = VOCAB_SIZE,
        gates: dict[str, Any] | None = None,
    ) -> None:
        tcfg = V138_TIERS[str(tier_name)]
        super().__init__(
            stem=CausalMSConvRingStem(int(tcfg["d_model"])),
            tier_name=tier_name,
            vocab_size=vocab_size,
            gates=gates,
        )
        self.ln_head_res = nn.LayerNorm(self.d_model)
        self.head_res_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.theta_lm = nn.Parameter(torch.full((), -1.0))
        self._init_imm_weights()
        with torch.no_grad():
            self.theta_lm.fill_(-1.0)
            nn.init.normal_(self.head_res_proj.weight, mean=0.0, std=0.5 / math.sqrt(float(self.d_model)))

    def _compute_logits(self, h_l1: torch.Tensor, h_l0: torch.Tensor, h_stem: torch.Tensor) -> torch.Tensor:
        h_head = self.ln_out(h_l1) + self.head_res_proj(self.ln_head_res(h_l0 + h_stem))
        h_dir = F.normalize(h_head, p=2, dim=-1, eps=1e-6)
        w_dir = F.normalize(self.emb.weight, p=2, dim=-1, eps=1e-6)
        tau_lm = 2.0 + 14.0 * _alg_gate(self.theta_lm)
        return F.linear(h_dir, w_dir) * tau_lm


def _apply_rot_vec(x: torch.Tensor, angles: torch.Tensor) -> torch.Tensor:
    """Apply block-diagonal 2x2 SO(D_k) rotation on the last dimension of x."""
    d_k = int(x.shape[-1])
    xv = x.view(*x.shape[:-1], d_k // 2, 2)
    c = torch.cos(angles)
    s = torch.sin(angles)
    xe = xv[..., 0]
    xo = xv[..., 1]
    ye = c * xe - s * xo
    yo = s * xe + c * xo
    return torch.stack([ye, yo], dim=-1).reshape(*x.shape)


def _apply_rot_state(state: torch.Tensor, angles: torch.Tensor) -> torch.Tensor:
    """Apply block-diagonal 2x2 SO(D_k) rotation on the D_k dimension of state [B, H_r, D_k, D_v]."""
    b, h_r, d_k, d_v = state.shape
    sv = state.view(b, h_r, d_k // 2, 2, d_v)
    c = torch.cos(angles).unsqueeze(-1)
    s = torch.sin(angles).unsqueeze(-1)
    se = sv[..., 0, :]
    so = sv[..., 1, :]
    ye = c * se - s * so
    yo = s * se + c * so
    return torch.stack([ye, yo], dim=-2).reshape(b, h_r, d_k, d_v)


def _inv_unit_lower_16(m_strict: torch.Tensor) -> torch.Tensor:
    """Exact pure-matmul inverse of (I + M) for 16x16 strictly lower-triangular M."""
    b_shape = m_strict.shape[:-2]
    eye16 = torch.eye(16, device=m_strict.device, dtype=m_strict.dtype)
    l_mat = eye16 + m_strict

    m2 = m_strict.view(*b_shape, 8, 2, 8, 2).diagonal(dim1=-4, dim2=-2).movedim(-1, -3)
    inv2 = torch.eye(2, device=m_strict.device, dtype=m_strict.dtype) - m2

    l4 = l_mat.view(*b_shape, 4, 4, 4, 4).diagonal(dim1=-4, dim2=-2).movedim(-1, -3)
    i2 = inv2.view(*b_shape, 4, 2, 2, 2)
    a00, a11 = i2[..., 0, :, :], i2[..., 1, :, :]
    b10 = -torch.matmul(a11, torch.matmul(l4[..., 2:4, 0:2], a00))
    inv4 = torch.cat(
        [torch.cat([a00, torch.zeros_like(b10)], dim=-1), torch.cat([b10, a11], dim=-1)],
        dim=-2,
    )

    l8 = l_mat.view(*b_shape, 2, 8, 2, 8).diagonal(dim1=-4, dim2=-2).movedim(-1, -3)
    i4 = inv4.view(*b_shape, 2, 2, 4, 4)
    c00, c11 = i4[..., 0, :, :], i4[..., 1, :, :]
    d10 = -torch.matmul(c11, torch.matmul(l8[..., 4:8, 0:4], c00))
    inv8 = torch.cat(
        [torch.cat([c00, torch.zeros_like(d10)], dim=-1), torch.cat([d10, c11], dim=-1)],
        dim=-2,
    )

    e00, e11 = inv8[..., 0, :, :], inv8[..., 1, :, :]
    f10 = -torch.matmul(e11, torch.matmul(l_mat[..., 8:16, 0:8], e00))
    return torch.cat(
        [torch.cat([e00, torch.zeros_like(f10)], dim=-1), torch.cat([f10, e11], dim=-1)],
        dim=-2,
    )


class RotaryMonoidAssociativeLayer(nn.Module):
    """O(1)-state L0_rot layer with exact chunk-16 vs step-1 SO(D_k) rotary-monoid equivalence."""

    def __init__(
        self,
        d_model: int,
        h_r: int,
        d_k: int,
        d_v: int,
        ff_rot: int,
        delta_rule: bool = False,
        gamma_bias_init: float | tuple[float, ...] | list[float] = 2.2,
        rot_schedule: str = "wave2",
        beta_bias_init: float | tuple[float, ...] | list[float] = 0.0,
        rot_n_pairs_per_head: tuple[int, ...] | list[int] | None = None,
        rot_schedule_per_head: tuple[str, ...] | list[str] | None = None,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.h_r = int(h_r)
        self.d_k = int(d_k)
        self.d_v = int(d_v)
        self.ff_rot = int(ff_rot)
        self.delta_rule = bool(delta_rule)
        if isinstance(gamma_bias_init, (tuple, list)):
            assert len(gamma_bias_init) == self.h_r, f"Expected {self.h_r} gamma biases, got {len(gamma_bias_init)}"
            self.gamma_bias_vec = [float(g) for g in gamma_bias_init]
        else:
            self.gamma_bias_vec = [float(gamma_bias_init)] * self.h_r
        if isinstance(beta_bias_init, (tuple, list)):
            assert len(beta_bias_init) == self.h_r, f"Expected {self.h_r} beta biases, got {len(beta_bias_init)}"
            self.beta_bias_vec = [float(b) for b in beta_bias_init]
        else:
            self.beta_bias_vec = [float(beta_bias_init)] * self.h_r
        self.rot_schedule = str(rot_schedule)
        self.chunk_size = 16

        self.ln1 = nn.LayerNorm(self.d_model)
        self.wq = nn.Linear(self.d_model, self.h_r * self.d_k, bias=False)
        self.wk = nn.Linear(self.d_model, self.h_r * self.d_k, bias=True)
        self.wv = nn.Linear(self.d_model, self.h_r * self.d_v, bias=False)
        self.w_gamma = nn.Linear(self.d_model, self.h_r, bias=True)
        self.w_beta = nn.Linear(self.d_model, self.h_r, bias=True)
        self.ln_rot = nn.LayerNorm(self.h_r * self.d_v)
        self.wo = nn.Linear(self.h_r * self.d_v, self.d_model, bias=False)

        self.ln2 = nn.LayerNorm(self.d_model)
        self.ff1 = nn.Linear(self.d_model, self.ff_rot, bias=False)
        self.ff2 = nn.Linear(self.ff_rot, self.d_model, bias=False)

        n_pairs = self.d_k // 2
        if rot_schedule_per_head is not None:
            assert len(rot_schedule_per_head) == self.h_r, (
                f"Expected {self.h_r} schedules, got {len(rot_schedule_per_head)}"
            )
            theta_mat: list[list[float]] = []
            for hi, sched_raw in enumerate(rot_schedule_per_head):
                sched_h = str(sched_raw)
                if sched_h == "dft64":
                    theta_mat.append(
                        [(math.pi * (2.0 * float(j) + 1.0) / float(2 * n_pairs)) for j in range(n_pairs)]
                    )
                elif sched_h == "wave2":
                    n_rot_h = int(rot_n_pairs_per_head[hi]) if rot_n_pairs_per_head is not None else (n_pairs // 2)
                    assert 0 <= n_rot_h <= n_pairs, f"Expected 0 <= n_rot_h <= {n_pairs}, got {n_rot_h}"
                    theta_mat.append(
                        [(math.pi * (0.5 ** (float(j) / 3.0))) if j < n_rot_h else 0.0 for j in range(n_pairs)]
                    )
                elif sched_h == "static":
                    theta_mat.append([0.0 for _ in range(n_pairs)])
                else:
                    raise ValueError(f"Unknown rot_schedule_per_head entry={sched_h!r}")
        elif rot_n_pairs_per_head is not None:
            assert len(rot_n_pairs_per_head) == self.h_r
            theta_mat: list[list[float]] = []
            for n_rot_raw in rot_n_pairs_per_head:
                n_rot_h = int(n_rot_raw)
                assert 0 <= n_rot_h <= n_pairs, f"Expected 0 <= n_rot_h <= {n_pairs}, got {n_rot_h}"
                theta_mat.append(
                    [(math.pi * (0.5 ** (float(j) / 3.0))) if j < n_rot_h else 0.0 for j in range(n_pairs)]
                )
        else:
            n_rot = self.d_k // 4
            if self.rot_schedule == "wave3":
                denom = float(n_rot - 1) if n_rot > 1 else 1.0
                theta_vals = [
                    (math.pi * (32.0 ** (-float(j) / denom))) if j < n_rot else 0.0
                    for j in range(n_pairs)
                ]
            else:
                theta_vals = [
                    (math.pi * (0.5 ** (float(j) / 3.0))) if j < n_rot else 0.0
                    for j in range(n_pairs)
                ]
            theta_mat = [list(theta_vals) for _ in range(self.h_r)]
        self.register_buffer("rot_theta", torch.tensor(theta_mat, dtype=torch.float32), persistent=False)
        tril_bool = torch.tril(torch.ones(16, 16, dtype=torch.bool))
        tril_strict = torch.tril(torch.ones(16, 16, dtype=torch.bool), diagonal=-1)
        self.register_buffer("tril_bool_16", tril_bool, persistent=False)
        self.register_buffer("tril_strict_16", tril_strict, persistent=False)

    def post_init_rot(self) -> None:
        with torch.no_grad():
            for hi, g_bias in enumerate(self.gamma_bias_vec):
                self.w_gamma.bias[hi].fill_(g_bias)
            for hi, b_bias in enumerate(self.beta_bias_vec):
                self.w_beta.bias[hi].fill_(b_bias)
            self.wk.bias.zero_()
            self.wo.weight.mul_(0.75)
            self.ff2.weight.mul_(0.75)

    def forward(
        self,
        hidden: torch.Tensor,
        valid_tok: torch.Tensor,
        init_state: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        enforce_strict_fp32()
        b, t_len, _ = hidden.shape
        dev = hidden.device
        dtype = hidden.dtype
        v_f = valid_tok.unsqueeze(-1).to(dtype=dtype)

        x_in = self.ln1(hidden * v_f) * v_f
        q = F.normalize(_fp64_linear(x_in, self.wq).view(b, t_len, self.h_r, self.d_k), p=2, dim=-1, eps=1e-6)
        k = F.normalize(_fp64_linear(x_in, self.wk).view(b, t_len, self.h_r, self.d_k), p=2, dim=-1, eps=1e-6)
        v = _fp64_linear(x_in, self.wv).view(b, t_len, self.h_r, self.d_v)
        gamma = torch.sigmoid(_fp64_linear(x_in, self.w_gamma))
        beta_raw = torch.sigmoid(_fp64_linear(x_in, self.w_beta))
        beta = (2.0 * beta_raw) if self.delta_rule else beta_raw

        v_mask = valid_tok.unsqueeze(-1)
        gamma = torch.where(v_mask, gamma, gamma.new_ones(()))
        beta = torch.where(v_mask, beta, beta.new_zeros(()))
        q = q * v_mask.unsqueeze(-1).to(dtype=dtype)
        k = k * v_mask.unsqueeze(-1).to(dtype=dtype)
        v = v * v_mask.unsqueeze(-1).to(dtype=dtype)

        s_prev_fp32 = (
            torch.zeros((b, self.h_r, self.d_k, self.d_v), device=dev, dtype=dtype)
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
        theta64 = self.rot_theta.to(dtype=scan_dtype)

        if t_len == 1:
            c_step = valid_tok.to(dtype=scan_dtype).view(b, 1, 1)
            ang = c_step * theta64.unsqueeze(0)
            k_hat = _apply_rot_vec(k64[:, 0], -ang)
            q_hat = _apply_rot_vec(q64[:, 0], -ang)
            g0 = gamma64[:, 0].view(b, self.h_r, 1)
            b0 = beta64[:, 0].view(b, self.h_r, 1)
            v0 = v64[:, 0]
            if self.delta_rule:
                ks = torch.einsum("bhk,bhkv->bhv", k_hat, s_prev)
                u0 = b0 * (v0 - g0 * ks)
            else:
                u0 = b0 * v0
            s_hat = g0.unsqueeze(-1) * s_prev + k_hat.unsqueeze(-1) * u0.unsqueeze(-2)
            o_step = torch.einsum("bhk,bhkv->bhv", q_hat, s_hat)
            s_next64 = _apply_rot_state(s_hat, ang)
            out_rot64 = o_step.unsqueeze(1).reshape(b, 1, self.h_r * self.d_v)
        else:
            c_sz = self.chunk_size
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
            angles_c = -(c_idx.view(b, n_c, 1, c_sz, 1) * theta64.view(1, 1, self.h_r, 1, -1))
            exit_angles = c_idx[:, :, -1].view(b, n_c, 1, 1) * theta64.view(1, 1, self.h_r, -1)

            q_c = _apply_rot_vec(q_p.view(b, n_c, c_sz, self.h_r, self.d_k).transpose(2, 3), angles_c)
            k_c = _apply_rot_vec(k_p.view(b, n_c, c_sz, self.h_r, self.d_k).transpose(2, 3), angles_c)
            v_c = v_p.view(b, n_c, c_sz, self.h_r, self.d_v).transpose(2, 3)
            g_c = g_p.view(b, n_c, c_sz, self.h_r).transpose(2, 3)
            b_c = b_p.view(b, n_c, c_sz, self.h_r).transpose(2, 3)

            log_g = torch.log(g_c + 1e-12)
            cs = torch.cumsum(log_g, dim=-1)
            diff = cs.unsqueeze(-1) - cs.unsqueeze(-2)
            g_mat = torch.exp(torch.where(self.tril_bool_16, diff, diff.new_zeros(()))) * self.tril_bool_16.to(dtype=scan_dtype)
            g_pref = torch.exp(cs)
            g_end = torch.exp(cs[..., -1:] - cs)
            g_tot = torch.exp(cs[..., -1])

            qk = torch.matmul(q_c, k_c.transpose(-1, -2))
            a_qk = qk * g_mat
            q_g = q_c * g_pref.unsqueeze(-1)
            k_end = k_c * g_end.unsqueeze(-1)

            if self.delta_rule:
                g_strict = g_mat * self.tril_strict_16.to(dtype=scan_dtype)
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
            out_full = torch.cat(outs_c, dim=2).transpose(1, 2).reshape(b, n_c * c_sz, self.h_r * self.d_v)
            out_rot64 = out_full[:, :t_len, :]

        out_rot = out_rot64.to(dtype=dtype)
        s_next = s_next64.to(dtype=dtype)
        h_mid = (hidden + _fp64_linear(self.ln_rot(out_rot), self.wo)) * v_f
        h_out = (h_mid + self.ff2(F.gelu(self.ff1(self.ln2(h_mid))))) * v_f
        return h_out, s_next


def _build_wave2_l1_role(gates: dict[str, Any]) -> LayerRoleConfig:
    presets = gates.get("role_presets", {})
    p_l1 = dict(presets.get("DualSpeed_L1") or {})
    p_l1["rho_persist"] = 1.0
    p_l1["b_open"] = 0.55
    p_l1["b_bar"] = -1.5
    p_l1["b_bar_trainable"] = True
    p_l1["gamma_vip"] = 2.2
    p_l1["gamma_vip_trainable"] = True
    p_l1["beta_sparsity"] = 0.0005
    p_l1["aux_mse"] = 0.0
    return slow_archival_role(out_proj_scale=1.0, preset=p_l1)


def _build_wave3_l1_role(gates: dict[str, Any]) -> LayerRoleConfig:
    presets = gates.get("role_presets", {})
    p_l1 = dict(presets.get("DualSpeed_L1") or {})
    p_l1["rho_persist"] = 1.0
    p_l1["C"] = 5.0
    p_l1["b_open"] = 0.0
    p_l1["b_bar"] = 0.0
    p_l1["b_bar_trainable"] = True
    p_l1["gamma_vip"] = 2.2
    p_l1["gamma_vip_trainable"] = True
    p_l1["eta_vip"] = 1.6
    p_l1["eta_vip_trainable"] = True
    p_l1["beta_sparsity"] = 0.001
    p_l1["aux_mse"] = 0.0
    return slow_archival_role(out_proj_scale=1.0, preset=p_l1)


class _Wave2RotaryIMMDualBaseLM(nn.Module):
    """Wave 2/3 O(1) Token LM: CausalMSConvRingStem -> L0_rot (chunk-16/step-1) -> L1_cab (2,004 B/head IMMDualSpeed)."""

    def __init__(
        self,
        delta_rule: bool,
        ff_rot_key: str,
        tier_name: str = "S_250k",
        vocab_size: int = VOCAB_SIZE,
        gates: dict[str, Any] | None = None,
        h_r_key: str = "H_r",
        d_k_key: str = "D_k_rot",
        d_v_key: str = "D_v_rot",
        ff_cab_key: str = "ff_cab_w2",
        rot_schedule: str = "wave2",
        gamma_bias_split: bool = False,
        l1_role_fn: Callable[[dict[str, Any]], LayerRoleConfig] = _build_wave2_l1_role,
    ) -> None:
        super().__init__()
        self.tier_name = str(tier_name)
        g = load_v136_gates() if gates is None else gates
        tcfg = V138_TIERS[self.tier_name]
        self.d_model = int(tcfg["d_model"])
        self.h_r = int(tcfg[h_r_key])
        self.d_k_rot = int(tcfg[d_k_key])
        self.d_v_rot = int(tcfg[d_v_key])
        self.h_cab = int(tcfg["H_cab"])
        self.l_cab = 1
        self.block_size = 1
        self.vocab_size = int(vocab_size)

        if gamma_bias_split:
            half_h = self.h_r // 2
            gamma_bias_cfg: float | tuple[float, ...] = tuple([1.6] * half_h + [3.5] * (self.h_r - half_h))
        else:
            gamma_bias_cfg = 2.2

        self.emb = nn.Embedding(self.vocab_size, self.d_model, padding_idx=PAD_ID)
        self.stem = CausalMSConvRingStem(self.d_model)
        self.l0_rot = RotaryMonoidAssociativeLayer(
            d_model=self.d_model,
            h_r=self.h_r,
            d_k=self.d_k_rot,
            d_v=self.d_v_rot,
            ff_rot=int(tcfg[ff_rot_key]),
            delta_rule=delta_rule,
            gamma_bias_init=gamma_bias_cfg,
            rot_schedule=rot_schedule,
        )
        role_l1 = l1_role_fn(g)
        self.layers = nn.ModuleList(
            [
                IMMDualSpeedTokenLayerV138(
                    d_model=self.d_model,
                    h_cab=self.h_cab,
                    ff_dim=int(tcfg[ff_cab_key]),
                    role_cfg=role_l1,
                    k_stages=int(g.get("k_stages", K_STAGES)),
                    k_cab=int(g.get("k_cab", K_CAB)),
                    d_key=int(g.get("d_key", D_KEY)),
                    d_val=int(g.get("d_val", D_VAL)),
                    theta_q_init=float(g.get("theta_q_init", 3.0)),
                    z_patron_offset=float(g.get("z_patron_offset", 0.0)),
                    g_wa_init=float(g.get("g_wa_init", 0.95)),
                    rho_ptr_init=float(g.get("rho_ptr_init", 0.92)),
                    kappa_ptr_init=float(g.get("kappa_ptr_init", 1.25)),
                    gamma_rot_bias_init=float(g.get("gamma_rot_bias_init", 0.10)),
                    gamma_prior=float(g.get("gamma_prior", 0.3)),
                    lambda_eq=float(g.get("lambda_eq", 0.30)),
                    damping=float(g.get("damping", 0.02)),
                    temp_r=float(g.get("temp_r", 4.0)),
                    ckpt_stride=int(g.get("ckpt_stride", 16)),
                )
            ]
        )
        self.ln_out = nn.LayerNorm(self.d_model)
        self._last_a_t: torch.Tensor | None = None
        self._last_a_mean: torch.Tensor = torch.zeros(())
        self._last_lam_T: torch.Tensor | None = None

    def _init_wave2_weights(self) -> None:
        _init_weights(self)
        with torch.no_grad():
            nn.init.normal_(self.emb.weight, mean=0.0, std=0.02)
            self.emb.weight[PAD_ID].zero_()
        self.l0_rot.post_init_rot()
        l1_layer = self.layers[0]
        assert isinstance(l1_layer, IMMDualSpeedTokenLayerV138)
        l1_layer.post_init_layer()
        with torch.no_grad():
            l1_layer.out_proj_lie.weight.mul_(0.75)
            l1_layer.out_proj_kv.weight.mul_(0.75)
            if l1_layer.ff2 is not None:
                l1_layer.ff2.weight.mul_(0.75)

    def _run_l1(
        self,
        h_l0: torch.Tensor,
        valid_tok: torch.Tensor,
        prefix_states: list[tuple[torch.Tensor, ...]] | None = None,
        eager_reference: bool = False,
        ckpt_stride: int | None = None,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, ...]], torch.Tensor]:
        l1_layer = self.layers[0]
        assert isinstance(l1_layer, IMMDualSpeedTokenLayerV138)
        init_st = None if prefix_states is None else prefix_states[0]
        h_l1, st_l1 = l1_layer(
            h_l0,
            valid_tok,
            init_state=init_st,
            eager_reference=eager_reference,
            ckpt_stride=ckpt_stride,
        )
        self._last_a_t = l1_layer._last_a_t
        self._last_a_mean = l1_layer._last_a_mean
        self._last_lam_T = l1_layer._last_lam_T
        return h_l1, [st_l1], l1_layer._last_a_mean

    def _compute_logits(self, h_l1: torch.Tensor, h_l0: torch.Tensor, h_stem: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def forward_lm(
        self,
        input_ids: torch.Tensor,
        eager_reference: bool = False,
        ckpt_stride: int | None = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        enforce_strict_fp32()
        valid_tok = input_ids != PAD_ID
        emb_seq = self.emb(input_ids) * valid_tok.unsqueeze(-1).to(dtype=self.emb.weight.dtype)
        h_stem = self.stem(emb_seq, valid_tok)
        h_l0, _ = self.l0_rot(h_stem, valid_tok, init_state=None)
        h_l1, next_states, a_mean = self._run_l1(
            h_l0,
            valid_tok,
            prefix_states=None,
            eager_reference=eager_reference,
            ckpt_stride=ckpt_stride,
        )
        logits = self._compute_logits(h_l1, h_l0, h_stem)
        return logits, {
            "h_out": h_l1,
            "valid_blk": valid_tok,
            "next_states": next_states,
            "a_mean": a_mean,
        }

    @torch.no_grad()
    def encode_prefix(self, prefix_ids: torch.Tensor, compute_lm_loss: bool | None = None) -> dict[str, Any]:
        del compute_lm_loss
        enforce_strict_fp32()
        valid_tok = prefix_ids != PAD_ID
        emb_seq = self.emb(prefix_ids) * valid_tok.unsqueeze(-1).to(dtype=self.emb.weight.dtype)
        h_stem, conv_ring = self.stem.forward_with_state(emb_seq, valid_tok)
        h_l0, s_rot = self.l0_rot(h_stem, valid_tok, init_state=None)
        h_l1, next_states, a_mean = self._run_l1(h_l0, valid_tok, prefix_states=None)
        return {
            "conv_ring": conv_ring,
            "s_rot": s_rot,
            "layer_states": next_states,
            "h_l1_last": h_l1[:, -1, :],
            "h_l0_last": h_l0[:, -1, :],
            "h_stem_last": h_stem[:, -1, :],
            "a_mean": a_mean,
        }

    @torch.no_grad()
    def o1_state_tensors(self, prefix_ids: torch.Tensor) -> list[torch.Tensor]:
        st = self.encode_prefix(prefix_ids)
        tensors: list[torch.Tensor] = [st["conv_ring"], st["s_rot"]]
        for l_state in st["layer_states"]:
            for t in l_state:
                tensors.append(t)
        return tensors

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int,
        eos_token_id: int | None = EOS_ID,
        temperature: float = 0.0,
        top_p: float = 1.0,
        generator: torch.Generator | None = None,
        return_logits: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        enforce_strict_fp32()
        b, _ = prompt_ids.shape
        dev = prompt_ids.device
        st = self.encode_prefix(prompt_ids)
        conv_ring = st["conv_ring"]
        s_rot = st["s_rot"]
        layer_states = st["layer_states"]
        cur_h_l1 = st["h_l1_last"]
        cur_h_l0 = st["h_l0_last"]
        cur_h_stem = st["h_stem_last"]

        generated: list[torch.Tensor] = []
        step_logits_list: list[torch.Tensor] = []
        finished = torch.zeros(b, dtype=torch.bool, device=dev)

        for step_idx in range(int(max_new_tokens)):
            step_logits = self._compute_logits(cur_h_l1, cur_h_l0, cur_h_stem)
            if return_logits:
                step_logits_list.append(step_logits)
            next_tok = sample_next_token(step_logits, temperature=temperature, top_p=top_p, generator=generator)
            if eos_token_id is not None:
                next_tok = torch.where(finished.unsqueeze(-1), next_tok.new_full((), int(eos_token_id)), next_tok)
                finished = finished | (next_tok.squeeze(-1) == int(eos_token_id))
            generated.append(next_tok)
            if eos_token_id is not None and (not return_logits) and bool(finished.all()):
                break
            if step_idx + 1 < int(max_new_tokens):
                v_next = next_tok != PAD_ID
                emb_next = self.emb(next_tok) * v_next.unsqueeze(-1).to(dtype=self.emb.weight.dtype)
                h_stem_n, conv_ring = self.stem.step(emb_next, v_next, conv_ring)
                h_l0_n, s_rot = self.l0_rot(h_stem_n, v_next, init_state=s_rot)
                h_l1_n, layer_states, _ = self._run_l1(
                    h_l0_n, v_next, prefix_states=layer_states, eager_reference=False
                )
                cur_h_l1 = h_l1_n[:, 0, :]
                cur_h_l0 = h_l0_n[:, 0, :]
                cur_h_stem = h_stem_n[:, 0, :]

        out_ids = torch.cat([prompt_ids] + generated, dim=1) if generated else prompt_ids
        if return_logits:
            lg_stack = torch.stack(step_logits_list, dim=1) if step_logits_list else torch.empty(b, 0, self.vocab_size, device=dev)
            return out_ids, lg_stack
        return out_ids


class RotaryMonoidGatedLinPlusV136L1LM(_Wave2RotaryIMMDualBaseLM):
    """STRUCT_2_1: MSConvRing -> L0_rot (Gated Linear Rotary-Monoid) -> L1_cab (2,004 B/head) -> Tied Head."""

    def __init__(
        self,
        tier_name: str = "S_250k",
        vocab_size: int = VOCAB_SIZE,
        gates: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(
            delta_rule=False,
            ff_rot_key="ff_rot_lin",
            tier_name=tier_name,
            vocab_size=vocab_size,
            gates=gates,
        )
        self.ln_l0_skip = nn.LayerNorm(self.d_model)
        self.lm_scale = 8.0 / math.sqrt(float(self.d_model))
        self._init_wave2_weights()

    def _compute_logits(self, h_l1: torch.Tensor, h_l0: torch.Tensor, h_stem: torch.Tensor) -> torch.Tensor:
        del h_stem
        h_skip = F.dropout(self.ln_l0_skip(h_l0), p=0.25, training=self.training)
        h_head = self.ln_out(h_l1) + 0.5 * h_skip
        return F.linear(h_head, self.emb.weight) * self.lm_scale


class RotaryMonoidGatedDeltaPlusV136L1LM(_Wave2RotaryIMMDualBaseLM):
    """STRUCT_2_2: MSConvRing -> L0_rot_delta (Gated Delta Rotary-Monoid) -> L1_cab (2,004 B/head) -> Cosine Norm Head."""

    def __init__(
        self,
        tier_name: str = "S_250k",
        vocab_size: int = VOCAB_SIZE,
        gates: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(
            delta_rule=True,
            ff_rot_key="ff_rot_delta",
            tier_name=tier_name,
            vocab_size=vocab_size,
            gates=gates,
        )
        self.ln_head_res = nn.LayerNorm(self.d_model)
        self.head_res_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.theta_lm = nn.Parameter(torch.full((), -1.0))
        self._init_wave2_weights()
        with torch.no_grad():
            self.theta_lm.fill_(-1.0)
            nn.init.normal_(self.head_res_proj.weight, mean=0.0, std=0.5 / math.sqrt(float(self.d_model)))

    def _compute_logits(self, h_l1: torch.Tensor, h_l0: torch.Tensor, h_stem: torch.Tensor) -> torch.Tensor:
        h_res = F.dropout(self.ln_head_res(h_l0 + h_stem), p=0.25, training=self.training)
        h_head = self.ln_out(h_l1) + self.head_res_proj(h_res)
        h_dir = F.normalize(h_head, p=2, dim=-1, eps=1e-6)
        w_dir = F.normalize(self.emb.weight, p=2, dim=-1, eps=1e-6)
        tau_lm = 2.0 + 14.0 * _alg_gate(self.theta_lm)
        return F.linear(h_dir, w_dir) * tau_lm


class Arch3RotaryDeltaOpenL1TiedLM(_Wave2RotaryIMMDualBaseLM):
    """STRUCT_3_1: CausalMSConvRing -> split-head L0_rot_delta (2..64 periods) -> open L1_cab -> PAD-safe tied head."""

    def __init__(
        self,
        tier_name: str = "S_250k",
        vocab_size: int = VOCAB_SIZE,
        gates: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(
            delta_rule=True,
            ff_rot_key="ff_rot_w3",
            tier_name=tier_name,
            vocab_size=vocab_size,
            gates=gates,
            h_r_key="H_r_w3",
            d_k_key="D_k_rot_w3",
            d_v_key="D_v_rot_w3",
            ff_cab_key="ff_cab_w3",
            rot_schedule="wave3",
            gamma_bias_split=True,
            l1_role_fn=_build_wave3_l1_role,
        )
        self.ln_l0_skip = nn.LayerNorm(self.d_model)
        self.lm_scale = 8.0 / math.sqrt(float(self.d_model))
        self._init_wave2_weights()

    def _compute_logits(self, h_l1: torch.Tensor, h_l0: torch.Tensor, h_stem: torch.Tensor) -> torch.Tensor:
        del h_stem
        h_skip = F.dropout(self.ln_l0_skip(h_l0), p=0.25, training=self.training)
        h_head = self.ln_out(h_l1) + 0.35 * h_skip
        return F.linear(h_head, self.emb.weight) * self.lm_scale


class Arch3RotaryDeltaOpenL1NormedLM(_Wave2RotaryIMMDualBaseLM):
    """STRUCT_3_2: CausalMSConvRing -> split-head L0_rot_delta (2..64 periods) -> open L1_cab -> PAD-safe RMS-clamped cosine head."""

    def __init__(
        self,
        tier_name: str = "S_250k",
        vocab_size: int = VOCAB_SIZE,
        gates: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(
            delta_rule=True,
            ff_rot_key="ff_rot_w3",
            tier_name=tier_name,
            vocab_size=vocab_size,
            gates=gates,
            h_r_key="H_r_w3",
            d_k_key="D_k_rot_w3",
            d_v_key="D_v_rot_w3",
            ff_cab_key="ff_cab_w3",
            rot_schedule="wave3",
            gamma_bias_split=True,
            l1_role_fn=_build_wave3_l1_role,
        )
        self.ln_l0_skip = nn.LayerNorm(self.d_model)
        self.theta_lm = nn.Parameter(torch.full((), -1.0))
        self._init_wave2_weights()
        with torch.no_grad():
            self.theta_lm.fill_(-1.0)

    def _compute_logits(self, h_l1: torch.Tensor, h_l0: torch.Tensor, h_stem: torch.Tensor) -> torch.Tensor:
        del h_stem
        h_skip = F.dropout(self.ln_l0_skip(h_l0), p=0.25, training=self.training)
        h_head = self.ln_out(h_l1) + 0.35 * h_skip
        h_dir = F.normalize(h_head, p=2, dim=-1, eps=1e-6)
        w_dir = self.emb.weight * torch.rsqrt((self.emb.weight * self.emb.weight).sum(dim=-1, keepdim=True) + 0.04)
        tau_lm = 4.0 + 16.0 * _alg_gate(self.theta_lm)
        return F.linear(h_dir, w_dir) * tau_lm


def _build_wave4_l1_role(gates: dict[str, Any]) -> LayerRoleConfig:
    presets = gates.get("role_presets", {})
    p_l1 = dict(presets.get("DualSpeed_L1") or {})
    p_l1["rho_persist"] = 1.0
    p_l1["C"] = 7.5
    p_l1["b_open"] = 0.25
    p_l1["b_bar"] = 1.0
    p_l1["b_bar_trainable"] = True
    p_l1["turn_bias"] = -1.5
    p_l1["eta_vip"] = 1.6
    p_l1["eta_vip_trainable"] = True
    p_l1["gamma_vip"] = 2.2
    p_l1["gamma_vip_trainable"] = True
    p_l1["beta_sparsity"] = 0.002
    p_l1["aux_mse"] = 0.0
    return slow_archival_role(out_proj_scale=1.0, preset=p_l1)


class _Wave4ParallelIMMDualBaseLM(nn.Module):
    """Wave 4 Parallel O(1) Token LM: CausalMSConvRing6Stem -> (L0_rot || L1_cab) -> Residual Mixer & Head."""

    def __init__(
        self,
        h_r_key: str,
        d_k_key: str,
        d_v_key: str,
        ff_rot_key: str,
        rot_n_pairs_per_head: tuple[int, ...],
        gamma_bias_vec: tuple[float, ...],
        beta_bias_vec: tuple[float, ...],
        tier_name: str = "S_250k",
        vocab_size: int = VOCAB_SIZE,
        gates: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.tier_name = str(tier_name)
        g = load_v136_gates() if gates is None else gates
        tcfg = V138_TIERS[self.tier_name]
        self.d_model = int(tcfg["d_model"])
        self.h_r = int(tcfg[h_r_key])
        self.d_k_rot = int(tcfg[d_k_key])
        self.d_v_rot = int(tcfg[d_v_key])
        self.h_cab = int(tcfg["H_cab"])
        self.l_cab = 1
        self.block_size = 1
        self.vocab_size = int(vocab_size)

        self.emb = nn.Embedding(self.vocab_size, self.d_model, padding_idx=PAD_ID)
        self.stem = CausalMSConvRing6Stem(self.d_model)
        self.l0_rot = RotaryMonoidAssociativeLayer(
            d_model=self.d_model,
            h_r=self.h_r,
            d_k=self.d_k_rot,
            d_v=self.d_v_rot,
            ff_rot=int(tcfg[ff_rot_key]),
            delta_rule=True,
            gamma_bias_init=gamma_bias_vec,
            rot_schedule="wave2",
            beta_bias_init=beta_bias_vec,
            rot_n_pairs_per_head=rot_n_pairs_per_head,
        )
        role_l1 = _build_wave4_l1_role(g)
        self.layers = nn.ModuleList(
            [
                IMMDualSpeedTokenLayerV138(
                    d_model=self.d_model,
                    h_cab=self.h_cab,
                    ff_dim=int(tcfg["ff_cab_w4"]),
                    role_cfg=role_l1,
                    k_stages=int(g.get("k_stages", K_STAGES)),
                    k_cab=int(g.get("k_cab", K_CAB)),
                    d_key=int(g.get("d_key", D_KEY)),
                    d_val=int(g.get("d_val", D_VAL)),
                    theta_q_init=float(g.get("theta_q_init", 3.0)),
                    z_patron_offset=float(g.get("z_patron_offset", 0.0)),
                    g_wa_init=float(g.get("g_wa_init", 0.95)),
                    rho_ptr_init=float(g.get("rho_ptr_init", 0.92)),
                    kappa_ptr_init=float(g.get("kappa_ptr_init", 1.25)),
                    gamma_rot_bias_init=float(g.get("gamma_rot_bias_init", 0.10)),
                    gamma_prior=float(g.get("gamma_prior", 0.3)),
                    lambda_eq=float(g.get("lambda_eq", 0.30)),
                    damping=float(g.get("damping", 0.02)),
                    temp_r=float(g.get("temp_r", 4.0)),
                    ckpt_stride=int(g.get("ckpt_stride", 16)),
                )
            ]
        )
        self.ln_out = nn.LayerNorm(self.d_model)
        self.ln_l0_skip = nn.LayerNorm(self.d_model)
        self.head_mlp = TrunkMLPBlock(self.d_model, int(tcfg["ff_mix_w4"]))
        self.ln_head = nn.LayerNorm(self.d_model)
        self._last_a_t: torch.Tensor | None = None
        self._last_a_mean: torch.Tensor = torch.zeros(())
        self._last_lam_T: torch.Tensor | None = None

    def _init_wave4_weights(self) -> None:
        _init_weights(self)
        with torch.no_grad():
            nn.init.normal_(self.emb.weight, mean=0.0, std=0.08)
            self.emb.weight[PAD_ID].zero_()
        self.l0_rot.post_init_rot()
        l1_layer = self.layers[0]
        assert isinstance(l1_layer, IMMDualSpeedTokenLayerV138)
        l1_layer.post_init_layer()
        with torch.no_grad():
            l1_layer.out_proj_lie.weight.mul_(0.75)
            l1_layer.out_proj_kv.weight.mul_(0.75)
            if l1_layer.ff2 is not None:
                l1_layer.ff2.weight.mul_(0.75)
            self.head_mlp.ff2.weight.mul_(0.75)

    def _run_l1(
        self,
        h_in: torch.Tensor,
        valid_tok: torch.Tensor,
        prefix_states: list[tuple[torch.Tensor, ...]] | None = None,
        eager_reference: bool = False,
        ckpt_stride: int | None = None,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, ...]], torch.Tensor]:
        l1_layer = self.layers[0]
        assert isinstance(l1_layer, IMMDualSpeedTokenLayerV138)
        init_st = None if prefix_states is None else prefix_states[0]
        h_l1, st_l1 = l1_layer(
            h_in,
            valid_tok,
            init_state=init_st,
            eager_reference=eager_reference,
            ckpt_stride=ckpt_stride,
        )
        self._last_a_t = l1_layer._last_a_t
        self._last_a_mean = l1_layer._last_a_mean
        self._last_lam_T = l1_layer._last_lam_T
        return h_l1, [st_l1], l1_layer._last_a_mean

    def _compute_logits(self, h_l1: torch.Tensor, h_l0: torch.Tensor, h_stem: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def forward_lm(
        self,
        input_ids: torch.Tensor,
        eager_reference: bool = False,
        ckpt_stride: int | None = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        enforce_strict_fp32()
        valid_tok = input_ids != PAD_ID
        emb_seq = self.emb(input_ids) * valid_tok.unsqueeze(-1).to(dtype=self.emb.weight.dtype)
        h_stem = self.stem(emb_seq, valid_tok)
        h_l0, _ = self.l0_rot(h_stem, valid_tok, init_state=None)
        h_l1, next_states, a_mean = self._run_l1(
            h_stem,
            valid_tok,
            prefix_states=None,
            eager_reference=eager_reference,
            ckpt_stride=ckpt_stride,
        )
        logits = self._compute_logits(h_l1, h_l0, h_stem)
        return logits, {
            "h_out": h_l1,
            "valid_blk": valid_tok,
            "next_states": next_states,
            "a_mean": a_mean,
        }

    @torch.no_grad()
    def encode_prefix(self, prefix_ids: torch.Tensor, compute_lm_loss: bool | None = None) -> dict[str, Any]:
        del compute_lm_loss
        enforce_strict_fp32()
        valid_tok = prefix_ids != PAD_ID
        emb_seq = self.emb(prefix_ids) * valid_tok.unsqueeze(-1).to(dtype=self.emb.weight.dtype)
        h_stem, conv_ring = self.stem.forward_with_state(emb_seq, valid_tok)
        h_l0, s_rot = self.l0_rot(h_stem, valid_tok, init_state=None)
        h_l1, next_states, a_mean = self._run_l1(h_stem, valid_tok, prefix_states=None)
        return {
            "conv_ring": conv_ring,
            "s_rot": s_rot,
            "layer_states": next_states,
            "h_l1_last": h_l1[:, -1, :],
            "h_l0_last": h_l0[:, -1, :],
            "h_stem_last": h_stem[:, -1, :],
            "a_mean": a_mean,
        }

    @torch.no_grad()
    def o1_state_tensors(self, prefix_ids: torch.Tensor) -> list[torch.Tensor]:
        st = self.encode_prefix(prefix_ids)
        tensors: list[torch.Tensor] = [st["conv_ring"], st["s_rot"]]
        for l_state in st["layer_states"]:
            for t in l_state:
                tensors.append(t)
        return tensors

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int,
        eos_token_id: int | None = EOS_ID,
        temperature: float = 0.0,
        top_p: float = 1.0,
        generator: torch.Generator | None = None,
        return_logits: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        enforce_strict_fp32()
        b, _ = prompt_ids.shape
        dev = prompt_ids.device
        st = self.encode_prefix(prompt_ids)
        conv_ring = st["conv_ring"]
        s_rot = st["s_rot"]
        layer_states = st["layer_states"]
        cur_h_l1 = st["h_l1_last"]
        cur_h_l0 = st["h_l0_last"]
        cur_h_stem = st["h_stem_last"]

        generated: list[torch.Tensor] = []
        step_logits_list: list[torch.Tensor] = []
        finished = torch.zeros(b, dtype=torch.bool, device=dev)

        for step_idx in range(int(max_new_tokens)):
            step_logits = self._compute_logits(cur_h_l1, cur_h_l0, cur_h_stem)
            if return_logits:
                step_logits_list.append(step_logits)
            next_tok = sample_next_token(step_logits, temperature=temperature, top_p=top_p, generator=generator)
            if eos_token_id is not None:
                next_tok = torch.where(finished.unsqueeze(-1), next_tok.new_full((), int(eos_token_id)), next_tok)
                finished = finished | (next_tok.squeeze(-1) == int(eos_token_id))
            generated.append(next_tok)
            if eos_token_id is not None and (not return_logits) and bool(finished.all()):
                break
            if step_idx + 1 < int(max_new_tokens):
                v_next = next_tok != PAD_ID
                emb_next = self.emb(next_tok) * v_next.unsqueeze(-1).to(dtype=self.emb.weight.dtype)
                h_stem_n, conv_ring = self.stem.step(emb_next, v_next, conv_ring)
                h_l0_n, s_rot = self.l0_rot(h_stem_n, v_next, init_state=s_rot)
                h_l1_n, layer_states, _ = self._run_l1(
                    h_stem_n, v_next, prefix_states=layer_states, eager_reference=False
                )
                cur_h_l1 = h_l1_n[:, 0, :]
                cur_h_l0 = h_l0_n[:, 0, :]
                cur_h_stem = h_stem_n[:, 0, :]

        out_ids = torch.cat([prompt_ids] + generated, dim=1) if generated else prompt_ids
        if return_logits:
            lg_stack = torch.stack(step_logits_list, dim=1) if step_logits_list else torch.empty(b, 0, self.vocab_size, device=dev)
            return out_ids, lg_stack
        return out_ids


class Arch4Split2Dk64ParL1TiedLM(_Wave4ParallelIMMDualBaseLM):
    """STRUCT_4_1: 6-tok ConvRing -> (Split-2 Dk=64 Rotary+Static L0 || Open L1_cab) -> TrunkMLP -> Tied Head."""

    def __init__(
        self,
        tier_name: str = "S_250k",
        vocab_size: int = VOCAB_SIZE,
        gates: dict[str, Any] | None = None,
    ) -> None:
        rot_pairs = (16, 0) if str(tier_name) == "S_250k" else (8, 0)
        super().__init__(
            h_r_key="H_r_w4_s2",
            d_k_key="D_k_rot_w4_s2",
            d_v_key="D_v_rot_w4_s2",
            ff_rot_key="ff_rot_w4_s2",
            rot_n_pairs_per_head=rot_pairs,
            gamma_bias_vec=(2.8, 4.5),
            beta_bias_vec=(0.0, -2.5),
            tier_name=tier_name,
            vocab_size=vocab_size,
            gates=gates,
        )
        self.lm_scale = 8.0 / math.sqrt(float(self.d_model))
        self._init_wave4_weights()

    def _compute_logits(self, h_l1: torch.Tensor, h_l0: torch.Tensor, h_stem: torch.Tensor) -> torch.Tensor:
        del h_stem
        h_skip = F.dropout(self.ln_l0_skip(h_l0), p=0.25, training=self.training)
        h_comb = self.ln_head(self.head_mlp(self.ln_out(h_l1) + h_skip))
        return F.linear(h_comb, self.emb.weight) * self.lm_scale


class Arch4Split2Dk64ParL1NormedLM(_Wave4ParallelIMMDualBaseLM):
    """STRUCT_4_2: 6-tok ConvRing -> (Split-2 Dk=64 Rotary+Static L0 || Open L1_cab) -> TrunkMLP -> Damped Cosine Head."""

    def __init__(
        self,
        tier_name: str = "S_250k",
        vocab_size: int = VOCAB_SIZE,
        gates: dict[str, Any] | None = None,
    ) -> None:
        rot_pairs = (16, 0) if str(tier_name) == "S_250k" else (8, 0)
        super().__init__(
            h_r_key="H_r_w4_s2",
            d_k_key="D_k_rot_w4_s2",
            d_v_key="D_v_rot_w4_s2",
            ff_rot_key="ff_rot_w4_s2",
            rot_n_pairs_per_head=rot_pairs,
            gamma_bias_vec=(2.8, 4.5),
            beta_bias_vec=(0.0, -2.5),
            tier_name=tier_name,
            vocab_size=vocab_size,
            gates=gates,
        )
        self.theta_lm = nn.Parameter(torch.full((), -1.0))
        self._init_wave4_weights()
        with torch.no_grad():
            self.theta_lm.fill_(-1.0)

    def _compute_logits(self, h_l1: torch.Tensor, h_l0: torch.Tensor, h_stem: torch.Tensor) -> torch.Tensor:
        h_skip = F.dropout(self.ln_l0_skip(h_l0), p=0.25, training=self.training)
        h_mix = h_stem + h_skip + self.ln_out(h_l1)
        h_head = self.ln_head(self.head_mlp(h_mix))
        h_dir = F.normalize(h_head, p=2, dim=-1, eps=1e-6)
        w_dir = self.emb.weight * torch.rsqrt((self.emb.weight * self.emb.weight).sum(dim=-1, keepdim=True) + 0.04)
        tau_lm = 2.0 + 14.0 * _alg_gate(self.theta_lm)
        return F.linear(h_dir, w_dir) * tau_lm


class Arch4Split4Dk32ParL1NormedLM(_Wave4ParallelIMMDualBaseLM):
    """STRUCT_4_3: 6-tok ConvRing -> (Split-4 Dk=32 2-Rot+2-Static L0 || Open L1_cab) -> TrunkMLP -> Damped Cosine Head."""

    def __init__(
        self,
        tier_name: str = "S_250k",
        vocab_size: int = VOCAB_SIZE,
        gates: dict[str, Any] | None = None,
    ) -> None:
        if str(tier_name) == "S_250k":
            rot_pairs: tuple[int, ...] = (16, 16, 0, 0)
            g_vec: tuple[float, ...] = (2.8, 2.8, 4.5, 4.5)
            b_vec: tuple[float, ...] = (0.0, 0.0, -2.5, -2.5)
        else:
            rot_pairs = (16, 0)
            g_vec = (2.8, 4.5)
            b_vec = (0.0, -2.5)
        super().__init__(
            h_r_key="H_r_w4_s4",
            d_k_key="D_k_rot_w4_s4",
            d_v_key="D_v_rot_w4_s4",
            ff_rot_key="ff_rot_w4_s4",
            rot_n_pairs_per_head=rot_pairs,
            gamma_bias_vec=g_vec,
            beta_bias_vec=b_vec,
            tier_name=tier_name,
            vocab_size=vocab_size,
            gates=gates,
        )
        self.theta_lm = nn.Parameter(torch.full((), -1.0))
        self._init_wave4_weights()
        with torch.no_grad():
            self.theta_lm.fill_(-1.0)

    def _compute_logits(self, h_l1: torch.Tensor, h_l0: torch.Tensor, h_stem: torch.Tensor) -> torch.Tensor:
        h_skip = F.dropout(self.ln_l0_skip(h_l0), p=0.25, training=self.training)
        h_mix = h_stem + h_skip + self.ln_out(h_l1)
        h_head = self.ln_head(self.head_mlp(h_mix))
        h_dir = F.normalize(h_head, p=2, dim=-1, eps=1e-6)
        w_dir = self.emb.weight * torch.rsqrt((self.emb.weight * self.emb.weight).sum(dim=-1, keepdim=True) + 0.04)
        tau_lm = 2.0 + 14.0 * _alg_gate(self.theta_lm)
        return F.linear(h_dir, w_dir) * tau_lm


def _build_wave5_l1_role(
    gates: dict[str, Any],
    c_marshal: float,
    b_open: float,
    b_bar: float,
    beta_sparsity: float,
) -> LayerRoleConfig:
    presets = gates.get("role_presets", {})
    p_l1 = dict(presets.get("DualSpeed_L1") or {})
    p_l1["rho_persist"] = 1.0
    p_l1["C"] = float(c_marshal)
    p_l1["b_open"] = float(b_open)
    p_l1["b_bar"] = float(b_bar)
    p_l1["b_bar_trainable"] = True
    p_l1["turn_bias"] = -1.5
    p_l1["eta_vip"] = 1.6
    p_l1["eta_vip_trainable"] = True
    p_l1["gamma_vip"] = 2.2
    p_l1["gamma_vip_trainable"] = True
    p_l1["beta_sparsity"] = float(beta_sparsity)
    p_l1["aux_mse"] = 0.0
    return slow_archival_role(out_proj_scale=1.0, preset=p_l1)


class _Wave5ParallelIMMDualBaseLM(nn.Module):
    """Wave 5 Parallel O(1) Token LM: 6-tok ConvRing -> nodrop (L0_rot_delta || L1_cab) -> Tied LN Head."""

    def __init__(
        self,
        h_r_key: str,
        d_k_key: str,
        d_v_key: str,
        ff_rot_key: str,
        rot_n_pairs_per_head: tuple[int, ...],
        gamma_bias_vec: tuple[float, ...],
        beta_bias_vec: tuple[float, ...],
        c_marshal: float,
        b_open: float,
        b_bar: float,
        beta_sparsity: float,
        temp_r: float = 6.0,
        tier_name: str = "S_250k",
        vocab_size: int = VOCAB_SIZE,
        gates: dict[str, Any] | None = None,
        l1_scale: float = 1.0,
        init_l0_proj_identity: bool = False,
        init_stem_proj_zero: bool = False,
        use_head_mlp: bool = False,
        rot_schedule_per_head: tuple[str, ...] | None = None,
    ) -> None:
        super().__init__()
        self.tier_name = str(tier_name)
        g = load_v136_gates() if gates is None else gates
        tcfg = V138_TIERS[self.tier_name]
        self.d_model = int(tcfg["d_model"])
        self.h_r = int(tcfg[h_r_key])
        self.d_k_rot = int(tcfg[d_k_key])
        self.d_v_rot = int(tcfg[d_v_key])
        self.h_cab = int(tcfg["H_cab"])
        self.l_cab = 1
        self.block_size = 1
        self.vocab_size = int(vocab_size)

        self.emb = nn.Embedding(self.vocab_size, self.d_model, padding_idx=PAD_ID)
        self.stem = CausalMSConvRing6Stem(self.d_model)
        self.l0_rot = RotaryMonoidAssociativeLayer(
            d_model=self.d_model,
            h_r=self.h_r,
            d_k=self.d_k_rot,
            d_v=self.d_v_rot,
            ff_rot=int(tcfg[ff_rot_key]),
            delta_rule=True,
            gamma_bias_init=gamma_bias_vec,
            rot_schedule="wave2",
            beta_bias_init=beta_bias_vec,
            rot_n_pairs_per_head=rot_n_pairs_per_head,
            rot_schedule_per_head=rot_schedule_per_head,
        )
        role_l1 = _build_wave5_l1_role(g, c_marshal=c_marshal, b_open=b_open, b_bar=b_bar, beta_sparsity=beta_sparsity)
        self.layers = nn.ModuleList(
            [
                IMMDualSpeedTokenLayerV138(
                    d_model=self.d_model,
                    h_cab=self.h_cab,
                    ff_dim=int(tcfg["ff_cab_w5"]),
                    role_cfg=role_l1,
                    k_stages=int(g.get("k_stages", K_STAGES)),
                    k_cab=int(g.get("k_cab", K_CAB)),
                    d_key=int(g.get("d_key", D_KEY)),
                    d_val=int(g.get("d_val", D_VAL)),
                    theta_q_init=float(g.get("theta_q_init", 3.0)),
                    z_patron_offset=float(g.get("z_patron_offset", 0.0)),
                    g_wa_init=float(g.get("g_wa_init", 0.95)),
                    rho_ptr_init=float(g.get("rho_ptr_init", 0.92)),
                    kappa_ptr_init=float(g.get("kappa_ptr_init", 1.25)),
                    gamma_rot_bias_init=float(g.get("gamma_rot_bias_init", 0.10)),
                    gamma_prior=float(g.get("gamma_prior", 0.3)),
                    lambda_eq=float(g.get("lambda_eq", 0.30)),
                    damping=float(g.get("damping", 0.02)),
                    temp_r=float(temp_r),
                    ckpt_stride=int(g.get("ckpt_stride", 16)),
                )
            ]
        )
        self.ln_out = nn.LayerNorm(self.d_model)
        self.ln_l0 = nn.LayerNorm(self.d_model)
        self.ln_stem = nn.LayerNorm(self.d_model)
        self.l0_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.stem_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.lm_scale = 8.0 / math.sqrt(float(self.d_model))
        self.use_grad_ckpt = False
        self.l1_scale = float(l1_scale)
        self.init_l0_proj_identity = bool(init_l0_proj_identity)
        self.init_stem_proj_zero = bool(init_stem_proj_zero)
        self.use_head_mlp = bool(use_head_mlp)
        if self.use_head_mlp:
            self.head_mlp = TrunkMLPBlock(self.d_model, 64)
            self.ln_head = nn.LayerNorm(self.d_model)
        self._last_a_t: torch.Tensor | None = None
        self._last_a_mean: torch.Tensor = torch.zeros(())
        self._last_lam_T: torch.Tensor | None = None
        self._init_wave5_weights()

    def _init_wave5_weights(self) -> None:
        _init_weights(self)
        with torch.no_grad():
            nn.init.normal_(self.emb.weight, mean=0.0, std=0.08)
            self.emb.weight[PAD_ID].zero_()
        self.l0_rot.post_init_rot()
        l1_layer = self.layers[0]
        assert isinstance(l1_layer, IMMDualSpeedTokenLayerV138)
        l1_layer.post_init_layer()
        with torch.no_grad():
            l1_layer.out_proj_lie.weight.mul_(0.75)
            l1_layer.out_proj_kv.weight.mul_(0.75)
            if l1_layer.ff2 is not None:
                l1_layer.ff2.weight.mul_(0.75)
            if self.init_l0_proj_identity:
                self.l0_proj.weight.copy_(torch.eye(self.d_model, dtype=self.l0_proj.weight.dtype))
            if self.init_stem_proj_zero:
                self.stem_proj.weight.zero_()
            if self.use_head_mlp:
                self.head_mlp.ff2.weight.mul_(0.75)

    def _run_l1(
        self,
        h_in: torch.Tensor,
        valid_tok: torch.Tensor,
        prefix_states: list[tuple[torch.Tensor, ...]] | None = None,
        eager_reference: bool = False,
        ckpt_stride: int | None = None,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, ...]], torch.Tensor]:
        l1_layer = self.layers[0]
        assert isinstance(l1_layer, IMMDualSpeedTokenLayerV138)
        init_st = None if prefix_states is None else prefix_states[0]
        h_l1, st_l1 = l1_layer(
            h_in,
            valid_tok,
            init_state=init_st,
            eager_reference=eager_reference,
            ckpt_stride=ckpt_stride,
        )
        self._last_a_t = l1_layer._last_a_t
        self._last_a_mean = l1_layer._last_a_mean
        self._last_lam_T = l1_layer._last_lam_T
        return h_l1, [st_l1], l1_layer._last_a_mean

    def _compute_logits(self, h_l1: torch.Tensor, h_l0: torch.Tensor, h_stem: torch.Tensor) -> torch.Tensor:
        h_comb = (
            self.l1_scale * self.ln_out(h_l1)
            + _fp64_linear(self.ln_l0(h_l0), self.l0_proj)
            + _fp64_linear(self.ln_stem(h_stem), self.stem_proj)
        )
        if self.use_head_mlp:
            h_comb = self.ln_head(self.head_mlp(h_comb))
        return _fp64_tied_logits(h_comb, self.emb.weight, self.lm_scale)

    def forward_lm(
        self,
        input_ids: torch.Tensor,
        eager_reference: bool = False,
        ckpt_stride: int | None = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        enforce_strict_fp32()
        valid_tok = input_ids != PAD_ID
        emb_seq = self.emb(input_ids) * valid_tok.unsqueeze(-1).to(dtype=self.emb.weight.dtype)
        h_stem = self.stem(emb_seq, valid_tok)
        h_l0, _ = self.l0_rot(h_stem, valid_tok, init_state=None)
        h_l1, next_states, a_mean = self._run_l1(
            h_stem,
            valid_tok,
            prefix_states=None,
            eager_reference=eager_reference,
            ckpt_stride=ckpt_stride,
        )
        logits = self._compute_logits(h_l1, h_l0, h_stem)
        return logits, {
            "h_out": h_l1,
            "valid_blk": valid_tok,
            "next_states": next_states,
            "a_mean": a_mean,
        }

    @torch.no_grad()
    def encode_prefix(self, prefix_ids: torch.Tensor, compute_lm_loss: bool | None = None) -> dict[str, Any]:
        del compute_lm_loss
        enforce_strict_fp32()
        valid_tok = prefix_ids != PAD_ID
        emb_seq = self.emb(prefix_ids) * valid_tok.unsqueeze(-1).to(dtype=self.emb.weight.dtype)
        h_stem, conv_ring = self.stem.forward_with_state(emb_seq, valid_tok)
        h_l0, s_rot = self.l0_rot(h_stem, valid_tok, init_state=None)
        h_l1, next_states, a_mean = self._run_l1(h_stem, valid_tok, prefix_states=None)
        return {
            "conv_ring": conv_ring,
            "s_rot": s_rot,
            "layer_states": next_states,
            "h_l1_last": h_l1[:, -1, :],
            "h_l0_last": h_l0[:, -1, :],
            "h_stem_last": h_stem[:, -1, :],
            "a_mean": a_mean,
        }

    @torch.no_grad()
    def o1_state_tensors(self, prefix_ids: torch.Tensor) -> list[torch.Tensor]:
        st = self.encode_prefix(prefix_ids)
        tensors: list[torch.Tensor] = [st["conv_ring"], st["s_rot"]]
        for l_state in st["layer_states"]:
            for t in l_state:
                tensors.append(t)
        return tensors

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int,
        eos_token_id: int | None = EOS_ID,
        temperature: float = 0.0,
        top_p: float = 1.0,
        generator: torch.Generator | None = None,
        return_logits: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        enforce_strict_fp32()
        b, _ = prompt_ids.shape
        dev = prompt_ids.device
        st = self.encode_prefix(prompt_ids)
        conv_ring = st["conv_ring"]
        s_rot = st["s_rot"]
        layer_states = st["layer_states"]
        cur_h_l1 = st["h_l1_last"]
        cur_h_l0 = st["h_l0_last"]
        cur_h_stem = st["h_stem_last"]

        generated: list[torch.Tensor] = []
        step_logits_list: list[torch.Tensor] = []
        finished = torch.zeros(b, dtype=torch.bool, device=dev)

        for step_idx in range(int(max_new_tokens)):
            step_logits = self._compute_logits(cur_h_l1, cur_h_l0, cur_h_stem)
            if return_logits:
                step_logits_list.append(step_logits)
            next_tok = sample_next_token(step_logits, temperature=temperature, top_p=top_p, generator=generator)
            if eos_token_id is not None:
                next_tok = torch.where(finished.unsqueeze(-1), next_tok.new_full((), int(eos_token_id)), next_tok)
                finished = finished | (next_tok.squeeze(-1) == int(eos_token_id))
            generated.append(next_tok)
            if eos_token_id is not None and (not return_logits) and bool(finished.all()):
                break
            if step_idx + 1 < int(max_new_tokens):
                v_next = next_tok != PAD_ID
                emb_next = self.emb(next_tok) * v_next.unsqueeze(-1).to(dtype=self.emb.weight.dtype)
                h_stem_n, conv_ring = self.stem.step(emb_next, v_next, conv_ring)
                h_l0_n, s_rot = self.l0_rot(h_stem_n, v_next, init_state=s_rot)
                h_l1_n, layer_states, _ = self._run_l1(
                    h_stem_n, v_next, prefix_states=layer_states, eager_reference=False
                )
                cur_h_l1 = h_l1_n[:, 0, :]
                cur_h_l0 = h_l0_n[:, 0, :]
                cur_h_stem = h_stem_n[:, 0, :]

        out_ids = torch.cat([prompt_ids] + generated, dim=1) if generated else prompt_ids
        if return_logits:
            lg_stack = torch.stack(step_logits_list, dim=1) if step_logits_list else torch.empty(b, 0, self.vocab_size, device=dev)
            return out_ids, lg_stack
        return out_ids


class Arch5Nodrop3hDk64Dv24ParL1TiedLM(_Wave5ParallelIMMDualBaseLM):
    """STRUCT_5_1: nodrop 3h(Dk=64,Dv=24) L0_rot_delta || open L1_cab (C=8.0, temp_r=6.0) -> Tied LN Head."""

    def __init__(
        self,
        tier_name: str = "S_250k",
        vocab_size: int = VOCAB_SIZE,
        gates: dict[str, Any] | None = None,
    ) -> None:
        if str(tier_name) == "S_250k":
            rot_pairs: tuple[int, ...] = (16, 16, 0)
            g_vec: tuple[float, ...] = (2.4, 3.2, 4.5)
            b_vec: tuple[float, ...] = (0.0, 0.0, -1.2)
        else:
            rot_pairs = (16, 0)
            g_vec = (2.8, 4.5)
            b_vec = (0.0, -1.2)
        super().__init__(
            h_r_key="H_r_w5_s1",
            d_k_key="D_k_rot_w5_s1",
            d_v_key="D_v_rot_w5_s1",
            ff_rot_key="ff_rot_w5_s1",
            rot_n_pairs_per_head=rot_pairs,
            gamma_bias_vec=g_vec,
            beta_bias_vec=b_vec,
            c_marshal=7.99,
            b_open=0.55,
            b_bar=0.5,
            beta_sparsity=5e-4,
            temp_r=6.0,
            tier_name=tier_name,
            vocab_size=vocab_size,
            gates=gates,
        )


class Arch5Nodrop4hDk64Dv16ParL1SelTiedLM(_Wave5ParallelIMMDualBaseLM):
    """STRUCT_5_2: nodrop 4h(Dk=64,Dv=16) L0_rot_delta || selective L1_cab (C=6.0, temp_r=6.0) -> Tied LN Head."""

    def __init__(
        self,
        tier_name: str = "S_250k",
        vocab_size: int = VOCAB_SIZE,
        gates: dict[str, Any] | None = None,
    ) -> None:
        if str(tier_name) == "S_250k":
            rot_pairs: tuple[int, ...] = (16, 16, 0, 0)
            g_vec: tuple[float, ...] = (2.4, 3.2, 4.2, 5.0)
            b_vec: tuple[float, ...] = (0.0, 0.0, -1.2, -2.0)
        else:
            rot_pairs = (16, 0)
            g_vec = (2.8, 4.5)
            b_vec = (0.0, -1.2)
        super().__init__(
            h_r_key="H_r_w5_s2",
            d_k_key="D_k_rot_w5_s2",
            d_v_key="D_v_rot_w5_s2",
            ff_rot_key="ff_rot_w5_s2",
            rot_n_pairs_per_head=rot_pairs,
            gamma_bias_vec=g_vec,
            beta_bias_vec=b_vec,
            c_marshal=6.0,
            b_open=0.35,
            b_bar=0.25,
            beta_sparsity=0.002,
            temp_r=6.0,
            tier_name=tier_name,
            vocab_size=vocab_size,
            gates=gates,
        )


class _Wave6Arch5Dv32BaseLM(_Wave5ParallelIMMDualBaseLM):
    """Wave 6 ARCH_5 helper: nodrop 3h(Dk=64,Dv=32) L0_rot_delta || L1_cab (l1_scale=0.35, l0_proj=I, stem_proj=0)."""

    def __init__(
        self,
        s_rot: tuple[int, ...],
        s_gamma: tuple[float, ...],
        s_beta: tuple[float, ...],
        xs_gamma: tuple[float, ...],
        xs_beta: tuple[float, ...],
        b_bar: float,
        tier_name: str = "S_250k",
        vocab_size: int = VOCAB_SIZE,
        gates: dict[str, Any] | None = None,
    ) -> None:
        if str(tier_name) == "S_250k":
            rot_pairs, g_vec, b_vec = s_rot, s_gamma, s_beta
        else:
            rot_pairs, g_vec, b_vec = (16, 0), xs_gamma, xs_beta
        super().__init__(
            h_r_key="H_r_w6",
            d_k_key="D_k_rot_w6",
            d_v_key="D_v_rot_w6",
            ff_rot_key="ff_rot_w6",
            rot_n_pairs_per_head=rot_pairs,
            gamma_bias_vec=g_vec,
            beta_bias_vec=b_vec,
            c_marshal=7.99,
            b_open=0.55,
            b_bar=float(b_bar),
            beta_sparsity=5e-4,
            temp_r=6.0,
            tier_name=tier_name,
            vocab_size=vocab_size,
            gates=gates,
            l1_scale=0.35,
            init_l0_proj_identity=True,
            init_stem_proj_zero=True,
        )


class Arch5Nodrop3hDk64Dv32IdParL1TiedLM(_Wave6Arch5Dv32BaseLM):
    """STRUCT_5_3: Wave 6 identity l0_proj=I, stem_proj=0, l1_scale=0.35, gamma=(2.4,3.8,4.5), beta=(0,0,-2.2)."""

    def __init__(self, tier_name: str = "S_250k", vocab_size: int = VOCAB_SIZE, gates: dict[str, Any] | None = None) -> None:
        super().__init__(
            s_rot=(16, 16, 0),
            s_gamma=(2.4, 3.8, 4.5),
            s_beta=(0.0, 0.0, -2.2),
            xs_gamma=(2.8, 4.5),
            xs_beta=(0.0, -2.2),
            b_bar=0.50,
            tier_name=tier_name,
            vocab_size=vocab_size,
            gates=gates,
        )


class Arch5Nodrop3hDk64Dv32SlowrotParL1TiedLM(_Wave6Arch5Dv32BaseLM):
    """STRUCT_5_4: Wave 6 slow rotary gamma=(2.8,4.2,4.8), beta=(0,0,-2.0), l0_proj=I, stem_proj=0, l1_scale=0.35."""

    def __init__(self, tier_name: str = "S_250k", vocab_size: int = VOCAB_SIZE, gates: dict[str, Any] | None = None) -> None:
        super().__init__(
            s_rot=(16, 16, 0),
            s_gamma=(2.8, 4.2, 4.8),
            s_beta=(0.0, 0.0, -2.0),
            xs_gamma=(2.8, 4.8),
            xs_beta=(0.0, -2.0),
            b_bar=0.50,
            tier_name=tier_name,
            vocab_size=vocab_size,
            gates=gates,
        )


class Arch5Nodrop3hDk64Dv32BbarnegParL1TiedLM(_Wave6Arch5Dv32BaseLM):
    """STRUCT_5_5: Wave 6 rot=(16,24,0), gamma=(2.4,4.0,4.8), beta=(0,0,-1.8), b_bar=-0.50, l0_proj=I, l1_scale=0.35."""

    def __init__(self, tier_name: str = "S_250k", vocab_size: int = VOCAB_SIZE, gates: dict[str, Any] | None = None) -> None:
        super().__init__(
            s_rot=(16, 24, 0),
            s_gamma=(2.4, 4.0, 4.8),
            s_beta=(0.0, 0.0, -1.8),
            xs_gamma=(2.8, 4.8),
            xs_beta=(0.0, -1.8),
            b_bar=-0.50,
            tier_name=tier_name,
            vocab_size=vocab_size,
            gates=gates,
        )


class _Wave7Arch5Dv32TrunkBaseLM(_Wave5ParallelIMMDualBaseLM):
    """Wave 7 ARCH_5 fallback: nodrop 3h(Dk=64,Dv=32) || L1_cab(b_bar=-0.50) + TrunkMLPBlock + ln_head."""

    def __init__(
        self,
        s_gamma: tuple[float, ...],
        s_beta: tuple[float, ...],
        xs_gamma: tuple[float, ...],
        xs_beta: tuple[float, ...],
        l1_scale: float,
        tier_name: str = "S_250k",
        vocab_size: int = VOCAB_SIZE,
        gates: dict[str, Any] | None = None,
    ) -> None:
        if str(tier_name) == "S_250k":
            rot_pairs: tuple[int, ...] = (16, 16, 0)
            g_vec, b_vec = s_gamma, s_beta
        else:
            rot_pairs = (16, 0)
            g_vec, b_vec = xs_gamma, xs_beta
        super().__init__(
            h_r_key="H_r_w6",
            d_k_key="D_k_rot_w6",
            d_v_key="D_v_rot_w6",
            ff_rot_key="ff_rot_w7",
            rot_n_pairs_per_head=rot_pairs,
            gamma_bias_vec=g_vec,
            beta_bias_vec=b_vec,
            c_marshal=7.99,
            b_open=0.55,
            b_bar=-0.50,
            beta_sparsity=5e-4,
            temp_r=6.0,
            tier_name=tier_name,
            vocab_size=vocab_size,
            gates=gates,
            l1_scale=float(l1_scale),
            init_l0_proj_identity=True,
            init_stem_proj_zero=True,
            use_head_mlp=True,
        )


class Arch5W7TrunkL1s20BbarnegParL1TiedLM(_Wave7Arch5Dv32TrunkBaseLM):
    """STRUCT_5_6: Wave 7 TrunkMLP + ln_head, l1_scale=0.20, gamma=(2.8,4.4,5.0), beta=(0,0,-2.0), b_bar=-0.50."""

    def __init__(self, tier_name: str = "S_250k", vocab_size: int = VOCAB_SIZE, gates: dict[str, Any] | None = None) -> None:
        super().__init__(
            s_gamma=(2.8, 4.4, 5.0),
            s_beta=(0.0, 0.0, -2.0),
            xs_gamma=(2.8, 4.8),
            xs_beta=(0.0, -2.0),
            l1_scale=0.20,
            tier_name=tier_name,
            vocab_size=vocab_size,
            gates=gates,
        )


class Arch5W7TrunkLowbetaL1s20ParL1TiedLM(_Wave7Arch5Dv32TrunkBaseLM):
    """STRUCT_5_7: Wave 7 TrunkMLP + ln_head, l1_scale=0.20, gamma=(2.8,4.6,5.0), beta=(0,-0.7,-2.0), b_bar=-0.50."""

    def __init__(self, tier_name: str = "S_250k", vocab_size: int = VOCAB_SIZE, gates: dict[str, Any] | None = None) -> None:
        super().__init__(
            s_gamma=(2.8, 4.6, 5.0),
            s_beta=(0.0, -0.7, -2.0),
            xs_gamma=(3.0, 4.8),
            xs_beta=(-0.4, -2.0),
            l1_scale=0.20,
            tier_name=tier_name,
            vocab_size=vocab_size,
            gates=gates,
        )


class Arch5W7Trunk2rotL1s15ParL1TiedLM(_Wave7Arch5Dv32TrunkBaseLM):
    """STRUCT_5_8: Wave 7 TrunkMLP + ln_head, l1_scale=0.15, gamma=(3.0,4.8,5.0), beta=(0,-0.8,-2.0), b_bar=-0.50."""

    def __init__(self, tier_name: str = "S_250k", vocab_size: int = VOCAB_SIZE, gates: dict[str, Any] | None = None) -> None:
        super().__init__(
            s_gamma=(3.0, 4.8, 5.0),
            s_beta=(0.0, -0.8, -2.0),
            xs_gamma=(3.2, 4.8),
            xs_beta=(-0.4, -2.0),
            l1_scale=0.15,
            tier_name=tier_name,
            vocab_size=vocab_size,
            gates=gates,
        )


class _Wave8Arch5Dft64BaseLM(_Wave5ParallelIMMDualBaseLM):
    """Wave 8 ARCH_5 helper: Orthonormal SO(64) DFT spectrum L0_rot_delta || STRUCT_5_5 L1_cab (b_bar=-0.50)."""

    def __init__(
        self,
        s_sched: tuple[str, ...],
        s_rot: tuple[int, ...],
        s_gamma: tuple[float, ...],
        s_beta: tuple[float, ...],
        xs_gamma: tuple[float, ...],
        xs_beta: tuple[float, ...],
        c_marshal: float = 7.99,
        beta_sparsity: float = 5e-4,
        l1_scale: float = 0.35,
        tier_name: str = "S_250k",
        vocab_size: int = VOCAB_SIZE,
        gates: dict[str, Any] | None = None,
    ) -> None:
        if str(tier_name) != "XS_125k":
            sched_vec, rot_pairs, g_vec, b_vec = s_sched, s_rot, s_gamma, s_beta
        else:
            sched_vec, rot_pairs, g_vec, b_vec = ("dft64", "static"), (16, 0), xs_gamma, xs_beta
        super().__init__(
            h_r_key="H_r_w6",
            d_k_key="D_k_rot_w6",
            d_v_key="D_v_rot_w6",
            ff_rot_key="ff_rot_w6",
            rot_n_pairs_per_head=rot_pairs,
            gamma_bias_vec=g_vec,
            beta_bias_vec=b_vec,
            c_marshal=float(c_marshal),
            b_open=0.55,
            b_bar=-0.50,
            beta_sparsity=float(beta_sparsity),
            temp_r=6.0,
            tier_name=tier_name,
            vocab_size=vocab_size,
            gates=gates,
            l1_scale=float(l1_scale),
            init_l0_proj_identity=True,
            init_stem_proj_zero=True,
            use_head_mlp=False,
            rot_schedule_per_head=sched_vec,
        )


class Arch5Dft642rot1statBbarnegParL1TiedLM(_Wave8Arch5Dft64BaseLM):
    """STRUCT_5_9: Wave 8 (dft64,dft64,static) L0_rot_delta || L1_cab(C=7.99,b_bar=-0.50) -> l0_proj=I, l1_scale=0.35."""

    def __init__(self, tier_name: str = "S_250k", vocab_size: int = VOCAB_SIZE, gates: dict[str, Any] | None = None) -> None:
        super().__init__(
            s_sched=("dft64", "dft64", "static"),
            s_rot=(32, 32, 0),
            s_gamma=(2.8, 4.2, 4.8),
            s_beta=(0.0, 0.0, -1.8),
            xs_gamma=(3.4, 4.8),
            xs_beta=(0.0, -1.8),
            tier_name=tier_name,
            vocab_size=vocab_size,
            gates=gates,
        )


class Arch5Dft64HybridBbarnegParL1TiedLM(_Wave8Arch5Dft64BaseLM):
    """STRUCT_5_10: Wave 8 hybrid (dft64,wave2,static) L0_rot_delta || L1_cab(C=7.99,b_bar=-0.50) -> l0_proj=I, l1_scale=0.35."""

    def __init__(self, tier_name: str = "S_250k", vocab_size: int = VOCAB_SIZE, gates: dict[str, Any] | None = None) -> None:
        super().__init__(
            s_sched=("dft64", "wave2", "static"),
            s_rot=(32, 16, 0),
            s_gamma=(4.2, 2.4, 4.8),
            s_beta=(0.0, 0.0, -1.8),
            xs_gamma=(3.6, 4.8),
            xs_beta=(0.0, -1.8),
            tier_name=tier_name,
            vocab_size=vocab_size,
            gates=gates,
        )


class Arch5Dft642rot1statBbarnegParL1TiedP1LM(_Wave8Arch5Dft64BaseLM):
    """STRUCT_5_9_patch1: 1-shot patch l1_scale=0.50, s_gamma=(2.2,3.6,4.8), C=7.99, beta_sp=5e-4."""

    def __init__(self, tier_name: str = "S_250k", vocab_size: int = VOCAB_SIZE, gates: dict[str, Any] | None = None) -> None:
        super().__init__(
            s_sched=("dft64", "dft64", "static"),
            s_rot=(32, 32, 0),
            s_gamma=(2.2, 3.6, 4.8),
            s_beta=(0.0, 0.0, -1.8),
            xs_gamma=(3.4, 4.8),
            xs_beta=(0.0, -1.8),
            c_marshal=7.99,
            beta_sparsity=5e-4,
            l1_scale=0.50,
            tier_name=tier_name,
            vocab_size=vocab_size,
            gates=gates,
        )


class Arch5Dft64HybridBbarnegParL1TiedP1LM(_Wave8Arch5Dft64BaseLM):
    """STRUCT_5_10_patch1: 1-shot patch l1_scale=0.55, C=7.2, beta_sp=1e-3, s_gamma=(3.6,2.2,4.8)."""

    def __init__(self, tier_name: str = "S_250k", vocab_size: int = VOCAB_SIZE, gates: dict[str, Any] | None = None) -> None:
        super().__init__(
            s_sched=("dft64", "wave2", "static"),
            s_rot=(32, 16, 0),
            s_gamma=(3.6, 2.2, 4.8),
            s_beta=(0.0, 0.0, -1.8),
            xs_gamma=(3.4, 4.8),
            xs_beta=(0.0, -1.8),
            c_marshal=7.2,
            beta_sparsity=1e-3,
            l1_scale=0.55,
            tier_name=tier_name,
            vocab_size=vocab_size,
            gates=gates,
        )


def build_v138_optimizer(model: nn.Module, lr_base: float, weight_decay: float = 0.01) -> torch.optim.AdamW:
    """Build deterministic AdamW (Exact C3 muP for IMM models, standard AdamW for baselines)."""
    if isinstance(model, Node0DualSpeedV136LM):
        return _build_node0_mup_opt(model, lr_base, weight_decay)
    if isinstance(
        model,
        (_TokenStepIMMDBaseLM, _Wave2RotaryIMMDualBaseLM, _Wave4ParallelIMMDualBaseLM, _Wave5ParallelIMMDualBaseLM),
    ):
        opt = build_mup_optimizer_v136(model, lr_base=lr_base, weight_decay=weight_decay)
        if hasattr(model, "theta_lm") and isinstance(getattr(model, "theta_lm"), nn.Parameter):
            theta_p = getattr(model, "theta_lm")
            for grp in opt.param_groups:
                grp["params"] = [p for p in grp["params"] if p is not theta_p]
            opt.param_groups = [g for g in opt.param_groups if g["params"]]
            opt.add_param_group({"params": [theta_p], "lr": float(lr_base), "weight_decay": 0.0})
        return opt
    decay_p, nodecay_p = [], []
    for pname, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if any(k in pname for k in ("bias", "ln", "rms")):
            nodecay_p.append(p)
        else:
            decay_p.append(p)
    d_model = int(getattr(model, "d_model", 64))
    lr_eff = float(lr_base) / math.sqrt(float(d_model) / 64.0) if d_model > 64 else float(lr_base)
    return torch.optim.AdamW(
        [{"params": decay_p, "weight_decay": float(weight_decay)}, {"params": nodecay_p, "weight_decay": 0.0}],
        lr=lr_eff,
    )


def _build_node0_mup_opt(model: Node0DualSpeedV136LM, lr_base: float, weight_decay: float) -> torch.optim.AdamW:
    core_opt = build_mup_optimizer_v136(model.core, lr_base=lr_base, weight_decay=weight_decay)
    head_decay, head_nodecay = [], []
    for pname, p in model.lm_head.named_parameters():
        if not p.requires_grad:
            continue
        if any(k in pname for k in ("bias", "ln")):
            head_nodecay.append(p)
        else:
            head_decay.append(p)
    if head_decay:
        core_opt.add_param_group({"params": head_decay, "lr": float(lr_base), "weight_decay": float(weight_decay)})
    if head_nodecay:
        core_opt.add_param_group({"params": head_nodecay, "lr": float(lr_base), "weight_decay": 0.0})
    return core_opt


def check_ast_zero_scaffold_v138_models() -> dict[str, Any]:
    """AST-scan models_1_38.py for banned ops (clamp/min/max/round/floor/masked_fill/logdet/slogdet/detach)."""
    src_path = pathlib.Path(__file__).resolve()
    src = src_path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=src_path.name)

    forbidden_attrs = {
        "clamp", "clamp_", "clamp_min", "clamp_min_", "clamp_max", "clamp_max_",
        "logdet", "slogdet", "masked_fill", "masked_fill_", "detach", "detach_",
        "round", "floor", "ceil", "trunc", "argmax",
    }
    forbidden_calls = {"min", "max", "round", "floor", "ceil", "trunc"}
    violations: list[str] = []
    for node in ast.walk(tree):
        ln = getattr(node, "lineno", 0)
        if isinstance(node, ast.Attribute) and node.attr in forbidden_attrs:
            violations.append(f"line {ln}: forbidden .{node.attr}")
        elif isinstance(node, ast.Name) and node.id in forbidden_calls:
            violations.append(f"line {ln}: forbidden builtin {node.id}")
    return {"passed": len(violations) == 0, "violations": violations, "violation_count": len(violations)}


def build_v138_model(
    candidate: str,
    tier_name: str = "S_250k",
    device: torch.device | str = "cpu",
    vocab_size: int = VOCAB_SIZE,
    enforce_band: bool = True,
) -> nn.Module:
    """Instantiate a v1.38 Precursor model and verify strict iso-param band & d_ff >= 64."""
    enforce_strict_fp32()
    tcfg = V138_TIERS[tier_name]
    if candidate == "baseline_v136_dual_speed":
        mod: nn.Module = Node0DualSpeedV136LM(tier_name=tier_name, vocab_size=vocab_size)
    elif candidate == "token_step_immd_conv_ring":
        mod = TokenStepIMMDConvRingLM(tier_name=tier_name, vocab_size=vocab_size)
    elif candidate == "token_step_immd_ms_conv_normhead":
        mod = TokenStepIMMDMSConvNormHeadLM(tier_name=tier_name, vocab_size=vocab_size)
    elif candidate == "rotary_monoid_gated_lin_plus_v136_l1":
        mod = RotaryMonoidGatedLinPlusV136L1LM(tier_name=tier_name, vocab_size=vocab_size)
    elif candidate == "rotary_monoid_gated_delta_plus_v136_l1":
        mod = RotaryMonoidGatedDeltaPlusV136L1LM(tier_name=tier_name, vocab_size=vocab_size)
    elif candidate == "arch3_rotary_delta_open_l1_tied":
        mod = Arch3RotaryDeltaOpenL1TiedLM(tier_name=tier_name, vocab_size=vocab_size)
    elif candidate == "arch3_rotary_delta_open_l1_normed":
        mod = Arch3RotaryDeltaOpenL1NormedLM(tier_name=tier_name, vocab_size=vocab_size)
    elif candidate == "arch4_split2_dk64_par_l1_tied":
        mod = Arch4Split2Dk64ParL1TiedLM(tier_name=tier_name, vocab_size=vocab_size)
    elif candidate == "arch4_split2_dk64_par_l1_normed":
        mod = Arch4Split2Dk64ParL1NormedLM(tier_name=tier_name, vocab_size=vocab_size)
    elif candidate == "arch4_split4_dk32_par_l1_normed":
        mod = Arch4Split4Dk32ParL1NormedLM(tier_name=tier_name, vocab_size=vocab_size)
    elif candidate == "arch5_nodrop_3h_dk64_dv24_par_l1_tied":
        mod = Arch5Nodrop3hDk64Dv24ParL1TiedLM(tier_name=tier_name, vocab_size=vocab_size)
    elif candidate == "arch5_nodrop_4h_dk64_dv16_par_l1_sel_tied":
        mod = Arch5Nodrop4hDk64Dv16ParL1SelTiedLM(tier_name=tier_name, vocab_size=vocab_size)
    elif candidate == "arch5_nodrop_3h_dk64_dv32_id_par_l1_tied":
        mod = Arch5Nodrop3hDk64Dv32IdParL1TiedLM(tier_name=tier_name, vocab_size=vocab_size)
    elif candidate == "arch5_nodrop_3h_dk64_dv32_slowrot_par_l1_tied":
        mod = Arch5Nodrop3hDk64Dv32SlowrotParL1TiedLM(tier_name=tier_name, vocab_size=vocab_size)
    elif candidate == "arch5_nodrop_3h_dk64_dv32_bbarneg_par_l1_tied":
        mod = Arch5Nodrop3hDk64Dv32BbarnegParL1TiedLM(tier_name=tier_name, vocab_size=vocab_size)
    elif candidate == "arch5_w7_trunk_l1s20_bbarneg_par_l1_tied":
        mod = Arch5W7TrunkL1s20BbarnegParL1TiedLM(tier_name=tier_name, vocab_size=vocab_size)
    elif candidate == "arch5_w7_trunk_lowbeta_l1s20_par_l1_tied":
        mod = Arch5W7TrunkLowbetaL1s20ParL1TiedLM(tier_name=tier_name, vocab_size=vocab_size)
    elif candidate == "arch5_w7_trunk_2rot_l1s15_par_l1_tied":
        mod = Arch5W7Trunk2rotL1s15ParL1TiedLM(tier_name=tier_name, vocab_size=vocab_size)
    elif candidate == "arch5_dft64_2rot1stat_bbarneg_par_l1_tied":
        mod = Arch5Dft642rot1statBbarnegParL1TiedLM(tier_name=tier_name, vocab_size=vocab_size)
    elif candidate == "arch5_dft64_hybrid_bbarneg_par_l1_tied":
        mod = Arch5Dft64HybridBbarnegParL1TiedLM(tier_name=tier_name, vocab_size=vocab_size)
    elif candidate == "arch5_dft64_2rot1stat_bbarneg_par_l1_tied_p1":
        mod = Arch5Dft642rot1statBbarnegParL1TiedP1LM(tier_name=tier_name, vocab_size=vocab_size)
    elif candidate == "arch5_dft64_hybrid_bbarneg_par_l1_tied_p1":
        mod = Arch5Dft64HybridBbarnegParL1TiedP1LM(tier_name=tier_name, vocab_size=vocab_size)
    elif candidate == "causal_tf_rope_fair_lm":
        mod = CausalTFRoPEFairLM(tier_name=tier_name, vocab_size=vocab_size)
    elif candidate == "gated_deltanet_fair_lm":
        mod = GatedDeltaNetFairLM(tier_name=tier_name, vocab_size=vocab_size)
    elif candidate == "memoryless_single_turn_lm":
        mod = MemorylessSingleTurnLM(tier_name=tier_name, vocab_size=vocab_size)
    else:
        raise ValueError(f"Unknown v1.38 candidate={candidate!r}")

    mod = mod.to(device)
    if enforce_band:
        band = tuple(int(x) for x in tcfg["band"])
        assert_model_parity_v136(
            mod,
            f"{tier_name}/{candidate}",
            param_band=(band[0], band[1]),
            d_ff_floor=64,
            d_ff_kv_floor=32,
        )
    return mod


__all__ = [
    "Arch3RotaryDeltaOpenL1NormedLM",
    "Arch3RotaryDeltaOpenL1TiedLM",
    "Arch4Split2Dk64ParL1NormedLM",
    "Arch4Split2Dk64ParL1TiedLM",
    "Arch4Split4Dk32ParL1NormedLM",
    "Arch5Dft642rot1statBbarnegParL1TiedLM",
    "Arch5Dft642rot1statBbarnegParL1TiedP1LM",
    "Arch5Dft64HybridBbarnegParL1TiedLM",
    "Arch5Dft64HybridBbarnegParL1TiedP1LM",
    "Arch5Nodrop3hDk64Dv24ParL1TiedLM",
    "Arch5Nodrop3hDk64Dv32BbarnegParL1TiedLM",
    "Arch5Nodrop3hDk64Dv32IdParL1TiedLM",
    "Arch5Nodrop3hDk64Dv32SlowrotParL1TiedLM",
    "Arch5Nodrop4hDk64Dv16ParL1SelTiedLM",
    "Arch5W7Trunk2rotL1s15ParL1TiedLM",
    "Arch5W7TrunkL1s20BbarnegParL1TiedLM",
    "Arch5W7TrunkLowbetaL1s20ParL1TiedLM",
    "CausalConvRingStem",
    "CausalMSConvRing6Stem",
    "CausalMSConvRingStem",
    "CausalTFRoPEFairLM",
    "GatedDeltaNetFairLM",
    "IMMDualSpeedTokenLayerV138",
    "MemorylessSingleTurnLM",
    "Node0DualSpeedV136LM",
    "RotaryMonoidAssociativeLayer",
    "RotaryMonoidGatedDeltaPlusV136L1LM",
    "RotaryMonoidGatedLinPlusV136L1LM",
    "TokenStepIMMDConvRingLM",
    "TokenStepIMMDMSConvNormHeadLM",
    "V138_TIERS",
    "active_non_emb_params",
    "apply_vram_fraction_from_env",
    "build_v138_model",
    "build_v138_optimizer",
    "check_ast_zero_scaffold_v138_models",
    "compute_o1_state_bytes_v136",
    "enforce_strict_fp32",
]
