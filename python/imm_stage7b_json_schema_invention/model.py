"""Stage 7b Models: CausalTF-RoPE, Mamba2-SSD, DeltaProduct, TTT-Linear, IMM-v1 + PrefixAR JSON Decoder."""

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

from imm_stage7b_json_schema_invention.world import (  # noqa: E402
    DIGIT_IDS,
    ENT_ID_START,
    EOS_ID,
    JSON_PREFIX_POS,
    MAX_LEN,
    N_ACTIONS,
    N_STATES,
    OUTCOME_JSON_LEN,
    OUTCOME_TARGET_LEN,
    P1_CLAUSES,
    P2_CLAUSES,
    PAD,
    T1_STEPS,
    T2_STEPS,
    TOK_COLON,
    TOK_COMMA,
    TOK_FALSE,
    TOK_JSON,
    TOK_KEY_ID,
    TOK_KEY_ITEMS,
    TOK_KEY_OK,
    TOK_LBRACE,
    TOK_LBRACK,
    TOK_RBRACE,
    TOK_RBRACK,
    TOK_SEP,
    TOK_TRUE,
    UNK_API,
    DEC_VOCAB_SIZE,
)

D_MODEL = 64
N_HEAD = 4
D_HEAD = D_MODEL // N_HEAD  # 16
D_SIGMA = 32
D_MU = 16
H_DIM = 32
N_OPS = 8
FF_TRUNK = 128
FF_OBS_TRUNK = 162
FF_OBS_ENC = 64
S_INIT = 2.0
EMB_STD = 0.2
OTHER_STD = 0.02

D_DEC = 28
N_HEAD_DEC = 4
P_PREFIX = 4
N_DEC_LAYERS = 2
MODE_JSON = 0

CORE_NON_EMB_LO = 85000
CORE_NON_EMB_HI = 92000
DEC_NON_EMB_LO = 26125
DEC_NON_EMB_HI = 28875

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


def assert_core_param_band(breakdown: dict[str, int], label: str) -> None:
    ne = int(breakdown["non_emb"])
    if not (CORE_NON_EMB_LO <= ne <= CORE_NON_EMB_HI):
        raise AssertionError(f"{label} core non_emb={ne} outside [{CORE_NON_EMB_LO}, {CORE_NON_EMB_HI}]")


def assert_dec_param_band(breakdown: dict[str, int], label: str) -> None:
    ne = int(breakdown["non_emb"])
    if not (DEC_NON_EMB_LO <= ne <= DEC_NON_EMB_HI):
        raise AssertionError(f"{label} dec non_emb={ne} outside [{DEC_NON_EMB_LO}, {DEC_NON_EMB_HI}]")


def mask_entity_tokens_torch(seq: torch.Tensor) -> torch.Tensor:
    out = seq.clone()
    out[out >= ENT_ID_START] = UNK_API
    return out


def build_json_outcome_lookup(device: torch.device) -> torch.Tensor:
    """Lookup [8, 16] mapping state s -> canonical Template 0 JSON tokens (15) + <EOS>."""
    rows = []
    for s in range(N_STATES):
        ok_tok = TOK_TRUE if (s % 2 == 0) else TOK_FALSE
        rows.append([
            TOK_LBRACE, TOK_KEY_ITEMS, TOK_COLON, TOK_LBRACK, TOK_LBRACE,
            TOK_KEY_ID, TOK_COLON, int(DIGIT_IDS[s]), TOK_COMMA, TOK_KEY_OK, TOK_COLON, int(ok_tok),
            TOK_RBRACE, TOK_RBRACK, TOK_RBRACE, EOS_ID,
        ])
    return torch.tensor(rows, dtype=torch.long, device=device)


def build_json_outcome_targets(states: torch.Tensor, lookup: torch.Tensor) -> torch.Tensor:
    return lookup[states]


def tokens_to_eobs_input(gen_tokens: torch.Tensor) -> torch.Tensor:
    """Convert PrefixAR-generated JSON tokens [N, 16] -> clean [N, MAX_LEN - JSON_PREFIX_POS] for E_obs.

    Prepends TOK_JSON at index 0 to match E_obs's [JSON] + json_tokens alignment, strips <EOS>,
    pads with PAD=0, and asserts TOK_SEP and entity/EOS IDs >= ENT_ID_START NEVER enter E_obs.
    """
    n, l_gen = gen_tokens.shape
    dev = gen_tokens.device
    eobs_len = MAX_LEN - JSON_PREFIX_POS
    body_len = min(eobs_len - 1, int(l_gen))
    body = gen_tokens[:, :body_len].clone()

    is_end = (body == EOS_ID) | (body == PAD)
    has_end = is_end.any(dim=1)
    first_end = torch.where(
        has_end,
        is_end.to(torch.long).argmax(dim=1),
        torch.full((n,), body_len, dtype=torch.long, device=dev),
    )
    pos = torch.arange(body_len, device=dev).unsqueeze(0)
    body = torch.where(pos < first_end.unsqueeze(1), body, torch.zeros_like(body))
    body = torch.where(body == TOK_SEP, torch.zeros_like(body), body)
    body = torch.where(body >= ENT_ID_START, torch.zeros_like(body), body)

    out = torch.zeros((n, eobs_len), dtype=torch.long, device=dev)
    out[:, 0] = TOK_JSON
    out[:, 1 : 1 + body_len] = body

    assert int((out == TOK_SEP).sum().item()) == 0, "TOK_SEP must never enter E_obs"
    assert int((out >= ENT_ID_START).sum().item()) == 0, "Entity/EOS IDs must never enter E_obs"
    return out


# ---------------------------------------------------------------------------
# Shared clause Trunk & initialization helpers
# ---------------------------------------------------------------------------

def _heads(tensor: torch.Tensor) -> torch.Tensor:
    b, l, _ = tensor.shape
    return tensor.view(b, l, N_HEAD, D_HEAD).transpose(1, 2)


def _merge(tensor: torch.Tensor) -> torch.Tensor:
    b, _, l, _ = tensor.shape
    return tensor.transpose(1, 2).contiguous().view(b, l, D_MODEL)


def _mean_pool(hidden: torch.Tensor, pad_mask: torch.Tensor | None) -> torch.Tensor:
    if pad_mask is None:
        return hidden.mean(dim=1)
    valid = (~pad_mask).to(dtype=hidden.dtype).unsqueeze(-1)
    return (hidden * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1.0)


class Trunk(nn.Module):
    def __init__(self, ff: int) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(D_MODEL)
        self.wq = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.wk = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.wv = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.wo = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.ln2 = nn.LayerNorm(D_MODEL)
        self.ff1 = nn.Linear(D_MODEL, int(ff), bias=False)
        self.ff2 = nn.Linear(int(ff), D_MODEL, bias=False)
        self.ln_pool = nn.LayerNorm(D_MODEL)
        self.w_pool = nn.Linear(D_MODEL, 1, bias=False)

    def forward(self, hidden: torch.Tensor, pad_mask: torch.Tensor | None = None) -> torch.Tensor:
        h = self.ln1(hidden)
        q = _heads(self.wq(h))
        k = _heads(self.wk(h))
        v = _heads(self.wv(h))
        logits = (q @ k.transpose(-1, -2)) / math.sqrt(D_HEAD)
        if pad_mask is not None:
            logits = logits.masked_fill(pad_mask[:, None, None, :], -1e9)
        w = torch.softmax(logits, dim=-1)
        if pad_mask is not None:
            w = w.masked_fill(pad_mask[:, None, None, :], 0.0)
        hidden = hidden + self.wo(_merge(w @ v))
        hidden = hidden + self.ff2(F.gelu(self.ff1(self.ln2(hidden))))
        hp = self.ln_pool(hidden)
        pool_logits = self.w_pool(hp).squeeze(-1)
        if pad_mask is not None:
            pool_logits = pool_logits.masked_fill(pad_mask, -1e9)
        pw = torch.softmax(pool_logits, dim=-1).unsqueeze(-1)
        return (hp * pw).sum(dim=1)


def _init_seq_model(module: nn.Module) -> None:
    for name, param in module.named_parameters():
        if "ttt_ln_w" in name or "ln_ssm.weight" in name or ("ln" in name and name.endswith("weight")):
            nn.init.ones_(param)
        elif "ttt_ln_b" in name or "b_0" in name or ("ln" in name and name.endswith("bias")):
            nn.init.zeros_(param)
        elif "D_skip" in name:
            nn.init.ones_(param)
        elif "W_0" in name:
            nn.init.normal_(param, mean=0.0, std=1.0 / math.sqrt(float(D_HEAD)))
        elif name.startswith("emb.") or name.startswith("pos.") or name.startswith("cpos."):
            nn.init.normal_(param, mean=0.0, std=EMB_STD)
        elif param.dim() >= 2:
            nn.init.normal_(param, mean=0.0, std=OTHER_STD)
        else:
            nn.init.zeros_(param)


def _init_imm_model(module: nn.Module) -> None:
    for name, param in module.named_parameters():
        if name.endswith(".s") or name == "s":
            continue
        if "ln_" in name:
            nn.init.ones_(param) if name.endswith("weight") else nn.init.zeros_(param)
        elif name.startswith("emb.") or name.startswith("pos.") or "train_entity_bank" in name:
            nn.init.normal_(param, mean=0.0, std=EMB_STD)
        elif param.dim() >= 2:
            nn.init.normal_(param, mean=0.0, std=OTHER_STD)
        else:
            nn.init.zeros_(param)


def _init_decoder(module: nn.Module) -> None:
    for name, param in module.named_parameters():
        if "ln" in name:
            nn.init.ones_(param) if name.endswith("weight") else nn.init.zeros_(param)
        elif "emb" in name:
            nn.init.normal_(param, mean=0.0, std=EMB_STD)
        elif param.dim() >= 2:
            nn.init.normal_(param, mean=0.0, std=OTHER_STD)
        else:
            nn.init.zeros_(param)


# ---------------------------------------------------------------------------
# 2-Layer Causal PrefixAR JSON Decoder (matched ~27,500 +/- 5% across ALL 5)
# ---------------------------------------------------------------------------

class CausalPrefixBlock(nn.Module):
    def __init__(self, d_dec: int = D_DEC, n_head: int = N_HEAD_DEC, ff: int = 59) -> None:
        super().__init__()
        self.d_dec = int(d_dec)
        self.n_head = int(n_head)
        self.head_dim = self.d_dec // self.n_head
        assert self.d_dec % self.n_head == 0

        self.ln1 = nn.LayerNorm(self.d_dec)
        self.sq = nn.Linear(self.d_dec, self.d_dec)
        self.sk = nn.Linear(self.d_dec, self.d_dec)
        self.sv = nn.Linear(self.d_dec, self.d_dec)
        self.so = nn.Linear(self.d_dec, self.d_dec)

        self.ln2 = nn.LayerNorm(self.d_dec)
        self.cq = nn.Linear(self.d_dec, self.d_dec)
        self.ck = nn.Linear(self.d_dec, self.d_dec)
        self.cv = nn.Linear(self.d_dec, self.d_dec)
        self.co = nn.Linear(self.d_dec, self.d_dec)

        self.ln3 = nn.LayerNorm(self.d_dec)
        self.ff1 = nn.Linear(self.d_dec, int(ff))
        self.ff2 = nn.Linear(int(ff), self.d_dec)

    def _split(self, x: torch.Tensor) -> torch.Tensor:
        b, l, _ = x.shape
        return x.view(b, l, self.n_head, self.head_dim).transpose(1, 2)

    def _merge(self, x: torch.Tensor) -> torch.Tensor:
        b, _, l, _ = x.shape
        return x.transpose(1, 2).contiguous().view(b, l, self.d_dec)

    def forward(self, x: torch.Tensor, mem: torch.Tensor) -> torch.Tensor:
        l = x.shape[1]
        scale = math.sqrt(self.head_dim)

        h1 = self.ln1(x)
        q = self._split(self.sq(h1))
        k = self._split(self.sk(h1))
        v = self._split(self.sv(h1))
        attn = (q @ k.transpose(-1, -2)) / scale
        causal = torch.triu(torch.ones((l, l), dtype=torch.bool, device=x.device), diagonal=1)
        attn = attn.masked_fill(causal.view(1, 1, l, l), -1e9)
        w = torch.softmax(attn, dim=-1)
        x = x + self.so(self._merge(w @ v))

        h2 = self.ln2(x)
        cq = self._split(self.cq(h2))
        ck = self._split(self.ck(mem))
        cv = self._split(self.cv(mem))
        cattn = (cq @ ck.transpose(-1, -2)) / scale
        cw = torch.softmax(cattn, dim=-1)
        x = x + self.co(self._merge(cw @ cv))

        h3 = self.ln3(x)
        x = x + self.ff2(F.gelu(self.ff1(h3)))
        return x


class PrefixARDecoder7b(nn.Module):
    """2-layer causal Transformer JSON decoder with P=4 virtual prefix tokens (~27,500 non_emb)."""

    def __init__(self, d_cond: int, ff_dec: int, detach_prefix: bool = False) -> None:
        super().__init__()
        self.d_cond = int(d_cond)
        self.d_dec = D_DEC
        self.p_prefix = P_PREFIX
        self.detach_prefix = bool(detach_prefix)

        self.tok_emb = nn.Embedding(DEC_VOCAB_SIZE, self.d_dec)
        self.pos_emb = nn.Embedding(24, self.d_dec)
        self.mode_emb = nn.Embedding(2, self.d_dec)

        self.w_pref = nn.Linear(self.d_cond, self.p_prefix * self.d_dec)
        self.ln_pref = nn.LayerNorm(self.d_dec)
        self.blocks = nn.ModuleList([CausalPrefixBlock(D_DEC, N_HEAD_DEC, ff=ff_dec) for _ in range(N_DEC_LAYERS)])
        self.ln_out = nn.LayerNorm(self.d_dec)
        self.head_proj = nn.Linear(self.d_dec, self.d_dec)
        self.lm_head = nn.Linear(self.d_dec, DEC_VOCAB_SIZE)
        _init_decoder(self)

    def param_breakdown(self) -> dict[str, int]:
        total = sum(int(p.numel()) for p in self.parameters())
        emb = int(self.tok_emb.weight.numel() + self.pos_emb.weight.numel() + self.mode_emb.weight.numel())
        return {"total": total, "emb": emb, "non_emb": total - emb}

    def encode_prefix(self, cond: torch.Tensor) -> torch.Tensor:
        c = cond.detach() if self.detach_prefix else cond
        pref = self.w_pref(c).view(c.shape[0], self.p_prefix, self.d_dec)
        return self.ln_pref(pref)

    def _decode_hidden(self, prefix_emb: torch.Tensor, mem: torch.Tensor) -> torch.Tensor:
        l = prefix_emb.shape[1]
        pos_ids = torch.arange(l, device=prefix_emb.device).unsqueeze(0)
        x = prefix_emb + self.pos_emb(pos_ids)
        for blk in self.blocks:
            x = blk(x, mem)
        x = self.ln_out(x)
        return self.lm_head(F.gelu(self.head_proj(x)))

    def forward_json(self, cond: torch.Tensor, tgt_tokens: torch.Tensor) -> torch.Tensor:
        """Teacher-forced logits [B, 16, DEC_VOCAB_SIZE] for canonical JSON + <EOS>."""
        mem = self.encode_prefix(cond)
        b = cond.shape[0]
        mode_vec = self.mode_emb(torch.full((b, 1), MODE_JSON, dtype=torch.long, device=cond.device))
        tok_in = self.tok_emb(tgt_tokens[:, :-1])  # [B, 15, d_dec]
        inp = torch.cat([mode_vec, tok_in], dim=1)  # [B, 16, d_dec]
        return self._decode_hidden(inp, mem)

    @torch.no_grad()
    def generate_greedy(self, cond: torch.Tensor, gen_len: int = OUTCOME_TARGET_LEN) -> tuple[torch.Tensor, torch.Tensor]:
        mem = self.encode_prefix(cond)
        b = cond.shape[0]
        dev = cond.device
        inp = self.mode_emb(torch.full((b, 1), MODE_JSON, dtype=torch.long, device=dev))
        gen_ids = []
        total_lp = torch.zeros((b,), dtype=cond.dtype, device=dev)
        for _ in range(int(gen_len)):
            logits = self._decode_hidden(inp, mem)[:, -1, :]
            logits[:, TOK_SEP] = -1e9
            lp = torch.log_softmax(logits, dim=-1)
            nxt = lp.argmax(dim=-1)
            total_lp = total_lp + lp.gather(-1, nxt.unsqueeze(-1)).squeeze(-1)
            gen_ids.append(nxt)
            inp = torch.cat([inp, self.tok_emb(nxt).unsqueeze(1)], dim=1)
        return torch.stack(gen_ids, dim=1), total_lp

    @torch.no_grad()
    def generate_beam_verified(
        self,
        core: "AffineStableRLSModel",
        cond: torch.Tensor,
        z_target: torch.Tensor,
        eta: float,
        beam_size: int = 4,
        gen_len: int = OUTCOME_TARGET_LEN,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """B=4 deterministic beam search reranked by ||z_target - E_obs(x_hat)||_2^2 - eta * log p(x_hat | C_t)."""
        mem = self.encode_prefix(cond)
        n = cond.shape[0]
        dev = cond.device
        dtype = cond.dtype
        v = DEC_VOCAB_SIZE
        bsz = int(beam_size)

        prompt = self.mode_emb(torch.full((n, 1), MODE_JSON, dtype=torch.long, device=dev))
        logits0 = self._decode_hidden(prompt, mem)[:, -1, :]
        logits0[:, TOK_SEP] = -1e9
        lp0 = torch.log_softmax(logits0, dim=-1)
        top_lp, top_id = torch.topk(lp0, k=bsz, dim=-1, largest=True, sorted=True)

        beam_seqs = top_id.unsqueeze(-1)
        beam_lps = top_lp
        beam_finished = top_id == EOS_ID

        mem_exp = mem.unsqueeze(1).expand(n, bsz, self.p_prefix, self.d_dec).reshape(n * bsz, self.p_prefix, self.d_dec)
        prompt_exp = prompt.unsqueeze(1).expand(n, bsz, 1, self.d_dec).reshape(n * bsz, 1, self.d_dec)

        for step in range(1, int(gen_len)):
            seq_emb = self.tok_emb(beam_seqs.reshape(n * bsz, step))
            inp = torch.cat([prompt_exp, seq_emb], dim=1)
            logits = self._decode_hidden(inp, mem_exp)[:, -1, :].view(n, bsz, v)
            logits[:, :, TOK_SEP] = -1e9
            lp = torch.log_softmax(logits, dim=-1)

            if beam_finished.any():
                fin_lp = torch.full((v,), -1e9, dtype=dtype, device=dev)
                fin_lp[PAD] = 0.0
                lp = torch.where(beam_finished.unsqueeze(-1), fin_lp.view(1, 1, v), lp)

            cand_scores = (beam_lps.unsqueeze(-1) + lp).view(n, bsz * v)
            best_scores, best_idx = torch.topk(cand_scores, k=bsz, dim=-1, largest=True, sorted=True)
            parent_b = best_idx // v
            tok_id = best_idx % v

            gather_idx = parent_b.unsqueeze(-1).expand(n, bsz, step)
            prev_seqs = torch.gather(beam_seqs, 1, gather_idx)
            beam_seqs = torch.cat([prev_seqs, tok_id.unsqueeze(-1)], dim=-1)
            beam_lps = best_scores
            prev_fin = torch.gather(beam_finished, 1, parent_b)
            beam_finished = prev_fin | (tok_id == EOS_ID)

        flat_seqs = beam_seqs.reshape(n * bsz, int(gen_len))
        eobs_inp = tokens_to_eobs_input(flat_seqs)
        eobs_vec = core.encode_obs_raw_tokens(eobs_inp.unsqueeze(1)).squeeze(1).view(n, bsz, D_SIGMA)
        l2_sq = ((z_target.unsqueeze(1) - eobs_vec) ** 2).sum(dim=-1)
        score = l2_sq - float(eta) * beam_lps
        best_b = score.argmin(dim=-1)
        chosen = torch.gather(beam_seqs, 1, best_b.view(n, 1, 1).expand(n, 1, int(gen_len))).squeeze(1)
        return chosen, beam_seqs, l2_sq, beam_lps


# ---------------------------------------------------------------------------
# Sequential Rivals: CausalTF-RoPE, Mamba2-SSD, DeltaProduct, TTT-Linear
# ---------------------------------------------------------------------------

def _encode_clauses_with_trunk(
    emb: nn.Embedding,
    pos: nn.Embedding,
    trunk: Trunk,
    seq: torch.Tensor,
    cpos: nn.Embedding | None = None,
) -> torch.Tensor:
    b, k, l = seq.shape
    pid = torch.arange(l, device=seq.device).view(1, 1, l)
    h = emb(seq) + pos(pid)
    if cpos is not None:
        cid = torch.arange(k, device=seq.device).view(1, k, 1)
        h = h + cpos(cid)
    hidden = h.view(b * k, l, D_MODEL)
    pad_mask = (seq == PAD).view(b * k, l)
    return trunk(hidden, pad_mask).view(b, k, D_MODEL)


def _apply_rope(x: torch.Tensor) -> torch.Tensor:
    """Apply 1D Rotary Position Embedding along sequence dim -2 for x: [B, H, K, D_HEAD]."""
    _, _, k_len, d_h = x.shape
    half = d_h // 2
    pos = torch.arange(k_len, device=x.device, dtype=x.dtype).unsqueeze(-1)
    freq = torch.exp(
        -math.log(10000.0) * torch.arange(half, device=x.device, dtype=x.dtype) / float(half)
    ).unsqueeze(0)
    ang = pos * freq  # [K, half]
    cos = torch.cos(ang).view(1, 1, k_len, half)
    sin = torch.sin(ang).view(1, 1, k_len, half)
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class CausalRoPEBlock(nn.Module):
    def __init__(self, ff: int = 75) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(D_MODEL)
        self.wq = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.wk = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.wv = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.wo = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.ln2 = nn.LayerNorm(D_MODEL)
        self.ff1 = nn.Linear(D_MODEL, int(ff), bias=False)
        self.ff2 = nn.Linear(int(ff), D_MODEL, bias=False)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        _, k_len, _ = hidden.shape
        x = self.ln1(hidden)
        q = _apply_rope(_heads(self.wq(x)))
        k = _apply_rope(_heads(self.wk(x)))
        v = _heads(self.wv(x))
        logits = (q @ k.transpose(-1, -2)) / math.sqrt(D_HEAD)
        causal = torch.triu(torch.ones((k_len, k_len), dtype=torch.bool, device=hidden.device), diagonal=1)
        logits = logits.masked_fill(causal.view(1, 1, k_len, k_len), -1e9)
        w = torch.softmax(logits, dim=-1)
        hidden = hidden + self.wo(_merge(w @ v))
        hidden = hidden + self.ff2(F.gelu(self.ff1(self.ln2(hidden))))
        return hidden


class CausalTFRoPEModel(nn.Module):
    """7b-CausalTF-RoPE: Trunk(ff=128) + 2 causal RoPE Transformer blocks."""

    def __init__(self, vocab_size: int, ff_trunk: int = FF_TRUNK, ff_tf: int = 75) -> None:
        super().__init__()
        self.emb = nn.Embedding(int(vocab_size), D_MODEL, padding_idx=PAD)
        self.pos = nn.Embedding(MAX_LEN, D_MODEL)
        self.trunk = Trunk(ff=ff_trunk)
        self.blocks = nn.ModuleList([CausalRoPEBlock(ff=ff_tf), CausalRoPEBlock(ff=ff_tf)])
        self.readout = nn.Linear(D_MODEL, N_STATES, bias=True)
        _init_seq_model(self)

    def param_breakdown(self) -> dict[str, int]:
        total = sum(int(p.numel()) for p in self.parameters())
        emb = int(self.emb.weight.numel() + self.pos.weight.numel())
        return {"total": total, "emb": emb, "non_emb": total - emb}

    def forward_hidden(self, seq: torch.Tensor) -> torch.Tensor:
        h = _encode_clauses_with_trunk(self.emb, self.pos, self.trunk, seq, cpos=None)
        for blk in self.blocks:
            h = blk(h)
        return h

    def forward_clauses(self, seq: torch.Tensor) -> torch.Tensor:
        return self.readout(self.forward_hidden(seq))


class Mamba2SSDBlock(nn.Module):
    """Causal multi-head Mamba-2 SSD block (scalar-identity decay a_t I + dt_t v_t k_t^T + D skip + SiLU gate)."""

    def __init__(self, ff: int = 36) -> None:
        super().__init__()
        self.d_h = D_HEAD
        self.ln1 = nn.LayerNorm(D_MODEL)
        self.wq = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.wk = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.wv = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.wg = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.w_a = nn.Linear(D_MODEL, N_HEAD, bias=True)
        self.w_dt = nn.Linear(D_MODEL, N_HEAD, bias=True)
        self.D_skip = nn.Parameter(torch.ones(N_HEAD, self.d_h))
        self.ln_ssm = nn.LayerNorm(D_MODEL)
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
        z_gate = self.wg(x)
        dt = F.softplus(self.w_dt(x))  # [B, K, H]
        a_decay = torch.exp(-dt * torch.sigmoid(self.w_a(x)))  # [B, K, H] in (0, 1)

        state = torch.zeros(b, N_HEAD, self.d_h, self.d_h, device=hidden.device, dtype=hidden.dtype)
        outs = []
        for t in range(k_len):
            a_t = a_decay[:, t].unsqueeze(-1).unsqueeze(-1)
            dt_t = dt[:, t].unsqueeze(-1).unsqueeze(-1)
            k_t = k[:, t]
            v_t = v[:, t]
            q_t = q[:, t]
            state = a_t * state + dt_t * torch.einsum("bhi,bhj->bhij", v_t, k_t)
            y_t = torch.einsum("bhij,bhj->bhi", state, q_t) / 4.0 + self.D_skip.unsqueeze(0) * v_t
            outs.append(y_t.reshape(b, D_MODEL))

        y_seq = self.ln_ssm(torch.stack(outs, dim=1)) * F.silu(z_gate)
        hidden = hidden + self.wo(y_seq)
        hidden = hidden + self.ff2(F.gelu(self.ff1(self.ln2(hidden))))
        return hidden


class Mamba2SSDModel(nn.Module):
    """7b-Mamba2-SSD: Trunk(ff=128) + 2 causal multi-head Mamba-2 SSD blocks."""

    def __init__(self, vocab_size: int, ff_trunk: int = FF_TRUNK, ff_mamba: int = 36) -> None:
        super().__init__()
        self.emb = nn.Embedding(int(vocab_size), D_MODEL, padding_idx=PAD)
        self.pos = nn.Embedding(MAX_LEN, D_MODEL)
        self.cpos = nn.Embedding(P1_CLAUSES + P2_CLAUSES, D_MODEL)
        self.trunk = Trunk(ff=ff_trunk)
        self.blocks = nn.ModuleList([Mamba2SSDBlock(ff=ff_mamba), Mamba2SSDBlock(ff=ff_mamba)])
        self.readout = nn.Linear(D_MODEL, N_STATES, bias=True)
        _init_seq_model(self)

    def param_breakdown(self) -> dict[str, int]:
        total = sum(int(p.numel()) for p in self.parameters())
        emb = int(self.emb.weight.numel() + self.pos.weight.numel() + self.cpos.weight.numel())
        return {"total": total, "emb": emb, "non_emb": total - emb}

    def forward_hidden(self, seq: torch.Tensor) -> torch.Tensor:
        h = _encode_clauses_with_trunk(self.emb, self.pos, self.trunk, seq, cpos=self.cpos)
        for blk in self.blocks:
            h = blk(h)
        return h

    def forward_clauses(self, seq: torch.Tensor) -> torch.Tensor:
        return self.readout(self.forward_hidden(seq))


class DeltaProductBlock(nn.Module):
    """Causal multi-head DeltaProduct block (n_h=2 sequential Householder-delta updates per step)."""

    def __init__(self, ff: int = 16) -> None:
        super().__init__()
        self.d_h = D_HEAD
        self.ln1 = nn.LayerNorm(D_MODEL)
        self.wq = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.wk1 = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.wk2 = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.wv1 = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.wv2 = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.w_alpha = nn.Linear(D_MODEL, N_HEAD, bias=True)
        self.w_beta1 = nn.Linear(D_MODEL, N_HEAD, bias=True)
        self.w_beta2 = nn.Linear(D_MODEL, N_HEAD, bias=True)
        self.wo = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.ln2 = nn.LayerNorm(D_MODEL)
        self.ff1 = nn.Linear(D_MODEL, int(ff), bias=False)
        self.ff2 = nn.Linear(int(ff), D_MODEL, bias=False)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        b, k_len, _ = hidden.shape
        x = self.ln1(hidden)
        q = self.wq(x).view(b, k_len, N_HEAD, self.d_h)
        k1 = F.normalize(self.wk1(x).view(b, k_len, N_HEAD, self.d_h), p=2, dim=-1, eps=1e-6)
        k2 = F.normalize(self.wk2(x).view(b, k_len, N_HEAD, self.d_h), p=2, dim=-1, eps=1e-6)
        v1 = self.wv1(x).view(b, k_len, N_HEAD, self.d_h)
        v2 = self.wv2(x).view(b, k_len, N_HEAD, self.d_h)
        alpha = torch.sigmoid(self.w_alpha(x))
        beta1 = 2.0 * torch.sigmoid(self.w_beta1(x))
        beta2 = 2.0 * torch.sigmoid(self.w_beta2(x))

        state = torch.zeros(b, N_HEAD, self.d_h, self.d_h, device=hidden.device, dtype=hidden.dtype)
        outs = []
        for t in range(k_len):
            a_t = alpha[:, t].unsqueeze(-1).unsqueeze(-1)
            b1_t = beta1[:, t].unsqueeze(-1).unsqueeze(-1)
            b2_t = beta2[:, t].unsqueeze(-1).unsqueeze(-1)
            k1_t, v1_t = k1[:, t], v1[:, t]
            k2_t, v2_t = k2[:, t], v2[:, t]
            q_t = q[:, t]

            sk1 = torch.einsum("bhij,bhj->bhi", state, k1_t)
            state = a_t * (state - b1_t * torch.einsum("bhi,bhj->bhij", sk1, k1_t)) + b1_t * torch.einsum(
                "bhi,bhj->bhij", v1_t, k1_t
            )
            sk2 = torch.einsum("bhij,bhj->bhi", state, k2_t)
            state = (state - b2_t * torch.einsum("bhi,bhj->bhij", sk2, k2_t)) + b2_t * torch.einsum(
                "bhi,bhj->bhij", v2_t, k2_t
            )
            o_t = torch.einsum("bhij,bhj->bhi", state, q_t) / 4.0
            outs.append(o_t.reshape(b, D_MODEL))

        hidden = hidden + self.wo(torch.stack(outs, dim=1))
        hidden = hidden + self.ff2(F.gelu(self.ff1(self.ln2(hidden))))
        return hidden


class DeltaProductModel(nn.Module):
    """7b-DeltaProduct: Trunk(ff=128) + 2 causal multi-head DeltaProduct (n_h=2) blocks."""

    def __init__(self, vocab_size: int, ff_trunk: int = FF_TRUNK, ff_dp: int = 16) -> None:
        super().__init__()
        self.emb = nn.Embedding(int(vocab_size), D_MODEL, padding_idx=PAD)
        self.pos = nn.Embedding(MAX_LEN, D_MODEL)
        self.cpos = nn.Embedding(P1_CLAUSES + P2_CLAUSES, D_MODEL)
        self.trunk = Trunk(ff=ff_trunk)
        self.blocks = nn.ModuleList([DeltaProductBlock(ff=ff_dp), DeltaProductBlock(ff=ff_dp)])
        self.readout = nn.Linear(D_MODEL, N_STATES, bias=True)
        _init_seq_model(self)

    def param_breakdown(self) -> dict[str, int]:
        total = sum(int(p.numel()) for p in self.parameters())
        emb = int(self.emb.weight.numel() + self.pos.weight.numel() + self.cpos.weight.numel())
        return {"total": total, "emb": emb, "non_emb": total - emb}

    def forward_hidden(self, seq: torch.Tensor) -> torch.Tensor:
        h = _encode_clauses_with_trunk(self.emb, self.pos, self.trunk, seq, cpos=self.cpos)
        for blk in self.blocks:
            h = blk(h)
        return h

    def forward_clauses(self, seq: torch.Tensor) -> torch.Tensor:
        return self.readout(self.forward_hidden(seq))


class TTTLinearBlock(nn.Module):
    """Causal multi-head TTT-Linear block with pure-tensor LayerNorm-Linear MSE inner gradient updates."""

    def __init__(self, ff: int = 64) -> None:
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
        self, hidden: torch.Tensor, return_step4_delta: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, float]:
        b, k_len, _ = hidden.shape
        x = self.ln1(hidden)
        q = F.normalize(self.wq(x).view(b, k_len, N_HEAD, self.d_h), p=2, dim=-1, eps=1e-6)
        k = F.normalize(self.wk(x).view(b, k_len, N_HEAD, self.d_h), p=2, dim=-1, eps=1e-6)
        v = self.wv(x).view(b, k_len, N_HEAD, self.d_h)
        eta = torch.sigmoid(self.w_eta(x))

        w_fast = self.W_0.unsqueeze(0).expand(b, -1, -1, -1).clone()
        b_fast = self.b_0.unsqueeze(0).expand(b, -1, -1).clone()
        step4_delta = 0.0

        outs = []
        for t in range(k_len):
            k_t, v_t, q_t, eta_t = k[:, t], v[:, t], q[:, t], eta[:, t]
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

            if return_step4_delta and t == min(4, k_len - 1):
                with torch.no_grad():
                    diff_w = w_fast - self.W_0.unsqueeze(0)
                    step4_delta = float(torch.linalg.vector_norm(diff_w, dim=(-2, -1)).mean().item())

            z_q = torch.einsum("bhij,bhj->bhi", w_fast, q_t) + b_fast
            o_t, _, _ = self._ttt_ln(z_q)
            outs.append(o_t.reshape(b, D_MODEL))

        hidden = hidden + self.wo(torch.stack(outs, dim=1))
        hidden = hidden + self.ff2(F.gelu(self.ff1(self.ln2(hidden))))
        if return_step4_delta:
            return hidden, step4_delta
        return hidden


class TTTLinearModel(nn.Module):
    """7b-TTT-Linear: Trunk(ff=128) + 2 causal multi-head TTT-Linear blocks."""

    def __init__(self, vocab_size: int, ff_trunk: int = FF_TRUNK, ff_ttt: int = 64) -> None:
        super().__init__()
        self.emb = nn.Embedding(int(vocab_size), D_MODEL, padding_idx=PAD)
        self.pos = nn.Embedding(MAX_LEN, D_MODEL)
        self.cpos = nn.Embedding(P1_CLAUSES + P2_CLAUSES, D_MODEL)
        self.trunk = Trunk(ff=ff_trunk)
        self.blocks = nn.ModuleList([TTTLinearBlock(ff=ff_ttt), TTTLinearBlock(ff=ff_ttt)])
        self.readout = nn.Linear(D_MODEL, N_STATES, bias=True)
        _init_seq_model(self)

    def param_breakdown(self) -> dict[str, int]:
        total = sum(int(p.numel()) for p in self.parameters())
        emb = int(self.emb.weight.numel() + self.pos.weight.numel() + self.cpos.weight.numel())
        return {"total": total, "emb": emb, "non_emb": total - emb}

    def forward_hidden(self, seq: torch.Tensor) -> torch.Tensor:
        h = _encode_clauses_with_trunk(self.emb, self.pos, self.trunk, seq, cpos=self.cpos)
        for blk in self.blocks:
            h = blk(h)
        return h

    def forward_clauses(self, seq: torch.Tensor) -> torch.Tensor:
        return self.readout(self.forward_hidden(seq))

    @torch.no_grad()
    def fast_weight_delta_step4(self, seq: torch.Tensor) -> list[float]:
        """Returns mean ||W_4 - W_0||_F per block during eval() under torch.no_grad()."""
        h = _encode_clauses_with_trunk(self.emb, self.pos, self.trunk, seq, cpos=self.cpos)
        deltas = []
        for blk in self.blocks:
            h, d = blk(h, return_step4_delta=True)
            deltas.append(float(d))
        return deltas


RivalModel = CausalTFRoPEModel | Mamba2SSDModel | DeltaProductModel | TTTLinearModel


def train_seq_rival_with_decoder(
    model: RivalModel,
    decoder: PrefixARDecoder7b,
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
    lambda_dec: float = 0.25,
) -> dict[str, float]:
    dev = get_device()
    model = model.to(dev)
    decoder = decoder.to(dev)
    assert_core_param_band(model.param_breakdown(), label)
    assert_dec_param_band(decoder.param_breakdown(), f"{label}-dec")

    lookup = build_json_outcome_lookup(dev)
    seq_full = torch.cat([p1_tok_gpu, p2_tok_gpu], dim=1)  # [N, 11, MAX_LEN]
    tgt_full = torch.cat([p1_tgt_gpu, p2_tgt_gpu], dim=1)  # [N, 10]
    n = seq_full.shape[0]
    scored_idx = torch.tensor([0, 1, 2, 3, 4, 6, 7, 8, 9, 10], dtype=torch.long, device=dev)

    params = list(model.parameters()) + list(decoder.parameters())
    opt = torch.optim.AdamW(params, lr=float(lr), weight_decay=float(weight_decay))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=int(epochs), eta_min=float(lr_min))
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + int(seed_offset))

    t0 = time.perf_counter()
    loss_first = 0.0
    loss_last = 0.0
    model.train()
    decoder.train()
    for ep in range(int(epochs)):
        perm = torch.randperm(n, generator=gen).to(dev)
        ep_loss = 0.0
        nb = 0
        for s0 in range(0, n, int(batch_size)):
            idx = perm[s0 : s0 + int(batch_size)]
            xb = seq_full[idx].clone()
            yb = tgt_full[idx]
            mask_ep = torch.rand((xb.shape[0], 1, 1), generator=gen).to(dev) < float(mask_prob)
            xb = torch.where(mask_ep & (xb >= ENT_ID_START), torch.full_like(xb, UNK_API), xb)

            opt.zero_grad(set_to_none=True)
            h_all = model.forward_hidden(xb)
            h_scored = h_all[:, scored_idx, :]  # [B, 10, D_MODEL]
            logits = model.readout(h_scored)
            l_core = F.cross_entropy(logits.reshape(-1, N_STATES), yb.reshape(-1))

            bs, t_len, _ = h_scored.shape
            json_tgt = build_json_outcome_targets(yb, lookup).reshape(bs * t_len, OUTCOME_TARGET_LEN)
            dec_lg = decoder.forward_json(h_scored.reshape(bs * t_len, D_MODEL), json_tgt)
            l_dec = F.cross_entropy(dec_lg.reshape(-1, DEC_VOCAB_SIZE), json_tgt.reshape(-1))

            loss = l_core + float(lambda_dec) * l_dec
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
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


# ---------------------------------------------------------------------------
# 7b-IMM-v1: StableMatrix + ObsFiltered RLS + BayesCal + Joint-PrefixAR + E_obs
# ---------------------------------------------------------------------------

class StableOperatorBank(nn.Module):
    def __init__(self, d_sigma: int = D_SIGMA, n_ops: int = N_OPS, s_init: float = S_INIT) -> None:
        super().__init__()
        self.d_sigma = int(d_sigma)
        self.n_ops = int(n_ops)
        self.K = nn.Parameter(torch.zeros(self.n_ops, self.d_sigma, self.d_sigma))
        self.s = nn.Parameter(torch.full((self.n_ops, self.d_sigma), float(s_init)))
        nn.init.normal_(self.K, mean=0.0, std=OTHER_STD)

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
            rep = {
                "mean_eig_mag": float(mags.mean().item()),
                "max_eig_mag": float(mags.max().item()),
            }
            if mixed is not None and mixed.numel() > 0:
                mm = torch.linalg.eigvals(mixed.reshape(-1, self.d_sigma, self.d_sigma)).abs()
                rep["mixed_mean_eig_mag"] = float(mm.mean().item())
                rep["mixed_max_eig_mag"] = float(mm.max().item())
            return rep


class AffineStableRLSModel(nn.Module):
    """Exact Stage 4a/6b ObsFiltered StableMatrix RLS core (non_emb = 85,872)."""

    def __init__(self, vocab_size: int, n_train_entities: int = 24) -> None:
        super().__init__()
        self.emb = nn.Embedding(int(vocab_size), D_MODEL, padding_idx=PAD)
        self.pos = nn.Embedding(MAX_LEN, D_MODEL)

        self.sigma_trunk = Trunk(ff=FF_OBS_TRUNK)
        self.w_sigma = nn.Linear(D_MODEL, D_SIGMA, bias=False)
        self.ln_sigma = nn.LayerNorm(D_SIGMA)

        self.obs_trunk = Trunk(ff=FF_OBS_ENC)
        self.w_obs = nn.Linear(D_MODEL, D_SIGMA, bias=False)
        self.ln_obs = nn.LayerNorm(D_SIGMA)

        self.w_g = nn.Linear(D_SIGMA, D_SIGMA, bias=True)
        self.w_phi = nn.Linear(D_MU, D_SIGMA, bias=False)
        self.bank = StableOperatorBank(d_sigma=D_SIGMA, n_ops=N_OPS, s_init=S_INIT)
        self.gru = nn.GRUCell(2 * D_SIGMA, H_DIM)
        self.w_alpha = nn.Linear(H_DIM, N_OPS, bias=True)
        self.readout = nn.Linear(D_SIGMA, N_STATES, bias=True)

        self.train_entity_bank = nn.Embedding(int(n_train_entities), D_MU)
        _init_imm_model(self)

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
        """Masks entity IDs to UNK_API everywhere in sigma_trunk."""
        masked = mask_entity_tokens_torch(seq)
        b, t_len, l = masked.shape
        pos_ids = torch.arange(l, device=seq.device).view(1, 1, l)
        hidden = (self.emb(masked) + self.pos(pos_ids)).view(b * t_len, l, D_MODEL)
        pad_mask = (masked == PAD).view(b * t_len, l)
        return self.ln_sigma(self.w_sigma(self.sigma_trunk(hidden, pad_mask))).view(b, t_len, D_SIGMA)

    def encode_obs_raw_tokens(self, seq: torch.Tensor) -> torch.Tensor:
        """E_obs reads ONLY the JSON slice starting at [JSON] (zero API IDs, zero TOK_SEP)."""
        json_seq = seq[..., JSON_PREFIX_POS:] if seq.shape[-1] == MAX_LEN else seq
        assert int((json_seq >= ENT_ID_START).sum().item()) == 0, "Entity/EOS IDs in E_obs"
        assert int((json_seq == TOK_SEP).sum().item()) == 0, "TOK_SEP in E_obs"
        b, t_len, l = json_seq.shape
        pos_ids = torch.arange(l, device=json_seq.device).view(1, 1, l)
        hidden = (self.emb(json_seq) + self.pos(pos_ids)).view(b * t_len, l, D_MODEL)
        pad_mask = (json_seq == PAD).view(b * t_len, l)
        return self.ln_obs(self.w_obs(self.obs_trunk(hidden, pad_mask))).view(b, t_len, D_SIGMA)

    def affine_rollout(
        self, seq: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        sigma_seq = self.encode_sigma(seq)
        b, t_len, _ = sigma_seq.shape
        ops = self.bank.operators()
        h = torch.zeros(b, H_DIM, device=seq.device, dtype=sigma_seq.dtype)
        b_prev = torch.zeros(b, D_SIGMA, device=seq.device, dtype=sigma_seq.dtype)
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

        b_seq = torch.stack(b_list, dim=1)
        B_seq = torch.stack(B_list, dim=1)
        a_seq = torch.stack(a_list, dim=1)
        al_seq = torch.stack(al_list, dim=1)
        obs_seq = self.encode_obs_raw_tokens(seq)
        return sigma_seq, b_seq, B_seq, obs_seq, a_seq, al_seq

    def predict_from_m(self, b_seq: torch.Tensor, B_seq: torch.Tensor, m: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z_hat = b_seq + torch.einsum("btdm,bm->btd", B_seq, m)
        return z_hat, self.readout(z_hat)


def train_imm_joint_prefix_ar(
    vocab_size: int,
    p1_tok_gpu: torch.Tensor,
    p2_tok_gpu: torch.Tensor,
    p1_obs_gpu: torch.Tensor,
    p2_obs_gpu: torch.Tensor,
    p1_tgt_gpu: torch.Tensor,
    p2_tgt_gpu: torch.Tensor,
    ent_local_gpu: torch.Tensor,
    seed: int,
    *,
    epochs: int = 50,
    batch_size: int = 64,
    lr: float = 0.003,
    lr_min: float = 0.0003,
    lambda_dec: float = 0.25,
    beta_sc: float = 0.5,
    beta_b: float = 0.2,
    beta_m_reg: float = 0.001,
    beta_obs: float = 1.0,
) -> tuple[AffineStableRLSModel, PrefixARDecoder7b, dict[str, Any]]:
    seed_torch(seed)
    dev = get_device()
    core = AffineStableRLSModel(vocab_size=vocab_size, n_train_entities=24).to(dev)
    assert_core_param_band(core.param_breakdown(), "7b-IMM-v1-core")
    decoder = PrefixARDecoder7b(d_cond=D_MU + D_SIGMA, ff_dec=59, detach_prefix=False).to(dev)
    assert_dec_param_band(decoder.param_breakdown(), "7b-IMM-v1-dec")

    lookup = build_json_outcome_lookup(dev)
    n = p1_tok_gpu.shape[0]
    params = list(core.parameters()) + list(decoder.parameters())
    opt = torch.optim.Adam(params, lr=float(lr))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=int(epochs), eta_min=float(lr_min))
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 961)

    t0 = time.perf_counter()
    loss_first = 0.0
    loss_last = 0.0
    core_loss_last = 0.0
    dec_loss_last = 0.0

    for ep in range(int(epochs)):
        core.train()
        decoder.train()
        perm = torch.randperm(n, generator=gen).to(dev)
        ep_loss = 0.0
        ep_core = 0.0
        ep_dec = 0.0
        nb = 0
        for s0 in range(0, n, int(batch_size)):
            idx = perm[s0 : s0 + int(batch_size)]
            x1 = p1_tok_gpu[idx]      # [B, 6, MAX_LEN] (0..4 action + 5 closing)
            x2 = p2_tok_gpu[idx]      # [B, 5, MAX_LEN]
            o1_st = p1_obs_gpu[idx]   # [B, 6]
            o2_st = p2_obs_gpu[idx]   # [B, 5]
            y1 = p1_tgt_gpu[idx]      # [B, 5]
            y2 = p2_tgt_gpu[idx]      # [B, 5]
            eb = ent_local_gpu[idx]   # [B]

            opt.zero_grad(set_to_none=True)
            m_e = core.train_entity_bank(eb)

            # Session 1: roll out x_0..x_4 for transitions, and encode x_5 for o1[:, 5]
            _, b1_act, B1_act, o1_act, _, _ = core.affine_rollout(x1[:, :T1_STEPS])
            o1_close = core.encode_obs_raw_tokens(x1[:, T1_STEPS : T1_STEPS + 1])  # [B, 1, D_SIGMA]
            o1_all = torch.cat([o1_act, o1_close], dim=1)  # [B, 6, D_SIGMA]
            z1_hat, lg1_m = core.predict_from_m(b1_act, B1_act, m_e)
            lg1_b = core.readout(b1_act)

            # Session 2: roll out x'_0..x'_4
            _, b2_act, B2_act, o2_act, _, _ = core.affine_rollout(x2)
            z2_hat, lg2_m = core.predict_from_m(b2_act, B2_act, m_e)
            lg2_b = core.readout(b2_act)

            ce_m = 0.5 * (
                F.cross_entropy(lg1_m.reshape(-1, N_STATES), y1.reshape(-1))
                + F.cross_entropy(lg2_m.reshape(-1, N_STATES), y2.reshape(-1))
            )
            ce_b = 0.5 * (
                F.cross_entropy(lg1_b.reshape(-1, N_STATES), y1.reshape(-1))
                + F.cross_entropy(lg2_b.reshape(-1, N_STATES), y2.reshape(-1))
            )
            # Self-consistency: z_hat_t -> o_{t+1} (5 transitions in S1 via x_5, 4 in S2)
            sc_mse = 0.5 * (
                F.mse_loss(z1_hat, o1_all[:, 1:, :].detach())
                + F.mse_loss(z2_hat[:, :-1, :], o2_act[:, 1:, :].detach())
            )
            reg_m = (m_e ** 2).mean()
            # E_obs state supervision on ALL observed JSON clauses (s_0..s_5 in S1, s'_0..s'_4 in S2)
            ce_obs = 0.5 * (
                F.cross_entropy(core.readout(o1_all).reshape(-1, N_STATES), o1_st.reshape(-1))
                + F.cross_entropy(core.readout(o2_act).reshape(-1, N_STATES), o2_st.reshape(-1))
            )
            l_core = (
                ce_m
                + float(beta_b) * ce_b
                + float(beta_sc) * sc_mse
                + float(beta_m_reg) * reg_m
                + float(beta_obs) * ce_obs
            )

            # Joint PrefixAR JSON decoder loss (NO sg) on all 10 scored steps
            bs = x1.shape[0]
            m_cat = m_e.unsqueeze(1).expand(bs, T1_STEPS + T2_STEPS, D_MU).reshape(bs * (T1_STEPS + T2_STEPS), D_MU)
            z_cat = torch.cat([z1_hat, z2_hat], dim=1).reshape(bs * (T1_STEPS + T2_STEPS), D_SIGMA)
            cond_cat = torch.cat([m_cat, z_cat], dim=-1)
            y_cat = torch.cat([y1, y2], dim=1)
            json_tgt = build_json_outcome_targets(y_cat, lookup).reshape(bs * (T1_STEPS + T2_STEPS), OUTCOME_TARGET_LEN)
            dec_lg = decoder.forward_json(cond_cat, json_tgt)
            l_dec = F.cross_entropy(dec_lg.reshape(-1, DEC_VOCAB_SIZE), json_tgt.reshape(-1))

            loss = l_core + float(lambda_dec) * l_dec
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()

            ep_loss += float(loss.item())
            ep_core += float(l_core.item())
            ep_dec += float(l_dec.item())
            nb += 1
        sched.step()
        if ep == 0:
            loss_first = ep_loss / max(nb, 1)
        loss_last = ep_loss / max(nb, 1)
        core_loss_last = ep_core / max(nb, 1)
        dec_loss_last = ep_dec / max(nb, 1)

    return core, decoder, {
        "loss_first": float(loss_first),
        "loss_last": float(loss_last),
        "core_loss_last": float(core_loss_last),
        "dec_loss_last": float(dec_loss_last),
        "wall_clock_s": float(time.perf_counter() - t0),
    }


def _solve_ridge(G: torch.Tensor, u: torch.Tensor, gamma: float) -> torch.Tensor:
    n, d, _ = G.shape
    eye = torch.eye(d, device=G.device, dtype=G.dtype).unsqueeze(0).expand(n, d, d)
    return torch.linalg.solve(G + float(gamma) * eye, u.unsqueeze(-1)).squeeze(-1)


def _bayes_trace(G: torch.Tensor, B_t: torch.Tensor, gamma: float) -> torch.Tensor:
    n, d_mu, _ = G.shape
    eye = torch.eye(d_mu, device=G.device, dtype=G.dtype).unsqueeze(0).expand(n, d_mu, d_mu)
    sigma_t = torch.linalg.solve(G + float(gamma) * eye, eye)
    b_sig = torch.bmm(B_t, sigma_t)
    return (b_sig * B_t).sum(dim=(-1, -2)).clamp_min(0.0)


@torch.no_grad()
def infer_rls_7b(
    model: AffineStableRLSModel,
    p1_x: torch.Tensor,  # [N, 6, MAX_LEN] (0..4 action + 5 closing feedback)
    p2_x: torch.Tensor,  # [N, 5, MAX_LEN]
    gamma: float,
    mdl_lambda: float,
    kappa: float = 0.0,
    perm_p1: tuple[int, ...] = (0, 1, 2, 3, 4),
) -> dict[str, Any]:
    """Causal RLS rollout for Stage 7b: Off / Episodic / Persistent-Point / Persistent-BayesCal.

    x_5 (closing feedback) is encoded by E_obs and accumulated ONLY AFTER Session-1 s_5 is scored.
    """
    _, b1, B1, o1_act, a1, al1 = model.affine_rollout(p1_x[:, :T1_STEPS])
    o1_close = model.encode_obs_raw_tokens(p1_x[:, T1_STEPS : T1_STEPS + 1])  # [N, 1, D_SIGMA]
    o1_all = torch.cat([o1_act, o1_close], dim=1)  # [N, 6, D_SIGMA]
    _, b2, B2, o2, a2, al2 = model.affine_rollout(p2_x)

    n = p1_x.shape[0]
    dev = p1_x.device
    dtype = b1.dtype

    # 5 Session-1 residuals (j = 0..4, where j = 4 uses closing feedback o1_close!)
    r1 = o1_all[:, 1:, :] - b1  # [N, 5, D_SIGMA]
    # 4 Session-2 residuals (j = 0..3)
    r2 = o2[:, 1:, :] - b2[:, :-1, :]  # [N, 4, D_SIGMA]

    btB1 = torch.matmul(B1.transpose(-1, -2), B1)  # [N, 5, D_MU, D_MU]
    btr1 = torch.matmul(B1.transpose(-1, -2), r1.unsqueeze(-1)).squeeze(-1)  # [N, 5, D_MU]
    btB2 = torch.matmul(B2[:, :-1].transpose(-1, -2), B2[:, :-1])  # [N, 4, D_MU, D_MU]
    btr2 = torch.matmul(B2[:, :-1].transpose(-1, -2), r2.unsqueeze(-1)).squeeze(-1)  # [N, 4, D_MU]

    # Observed state proxies for causal prequential MDL gain (only transitions 1..3 inside S1 before x_5)
    s_obs1 = model.readout(o1_act[:, 1:, :]).argmax(dim=-1)  # [N, 4] (s_1..s_4)
    p_null1 = torch.log_softmax(model.readout(b1[:, :-1, :]), dim=-1)  # [N, 4, 8]

    G_ep = torch.zeros(n, D_MU, D_MU, device=dev, dtype=dtype)
    u_ep = torch.zeros(n, D_MU, device=dev, dtype=dtype)
    m1_list, z1_list, logits1_ep, tr1_ep = [], [], [], []
    delta_mdl_nll = torch.zeros(n, device=dev, dtype=dtype)

    for t in range(T1_STEPS):
        if t == 0:
            m_t = torch.zeros(n, D_MU, device=dev, dtype=dtype)
        else:
            G_ep = G_ep + btB1[:, t - 1]
            u_ep = u_ep + btr1[:, t - 1]
            m_t = _solve_ridge(G_ep, u_ep, gamma)
        m1_list.append(m_t)
        z_t = b1[:, t, :] + torch.bmm(B1[:, t], m_t.unsqueeze(-1)).squeeze(-1)
        z1_list.append(z_t)
        lg_t = model.readout(z_t)
        logits1_ep.append(lg_t)
        tr1_ep.append(_bayes_trace(G_ep, B1[:, t], gamma))

        # Causal prequential MDL gain at steps t = 1, 2, 3 (before observing s_{t+1})
        if 1 <= t <= T1_STEPS - 2:
            lp_rls = torch.log_softmax(lg_t, dim=-1)
            tgt_proxy = s_obs1[:, t].unsqueeze(-1)
            nll_null_t = -p_null1[:, t].gather(-1, tgt_proxy).squeeze(-1)
            nll_rls_t = -lp_rls.gather(-1, tgt_proxy).squeeze(-1)
            delta_mdl_nll = delta_mdl_nll + (nll_null_t - nll_rls_t)

    # Strictly AFTER s_5 is scored: accumulate closing feedback transition j = 4 (or permuted)
    if tuple(perm_p1) == (0, 1, 2, 3, 4):
        G_p1 = G_ep + btB1[:, 4]
        u_p1 = u_ep + btr1[:, 4]
    else:
        G_p1 = torch.zeros(n, D_MU, D_MU, device=dev, dtype=dtype)
        u_p1 = torch.zeros(n, D_MU, device=dev, dtype=dtype)
        for j in perm_p1:
            G_p1 = G_p1 + btB1[:, int(j)]
            u_p1 = u_p1 + btr1[:, int(j)]

    m_p1_star = _solve_ridge(G_p1, u_p1, gamma)
    born = delta_mdl_nll > float(mdl_lambda)
    born_f = born.to(dtype=dtype).view(n, 1, 1)
    G_persist_base = G_p1 * born_f
    u_persist_base = u_p1 * born.to(dtype=dtype).view(n, 1)

    G2_ep = torch.zeros(n, D_MU, D_MU, device=dev, dtype=dtype)
    u2_ep = torch.zeros(n, D_MU, device=dev, dtype=dtype)
    G2_per = G_persist_base.clone()
    u2_per = u_persist_base.clone()

    logits2_ep, logits2_per, m2_per_list, z2_per_list, tr2_per = [], [], [], [], []
    for t in range(T2_STEPS):
        if t > 0:
            G2_ep = G2_ep + btB2[:, t - 1]
            u2_ep = u2_ep + btr2[:, t - 1]
            G2_per = G2_per + btB2[:, t - 1]
            u2_per = u2_per + btr2[:, t - 1]
        m2_e = torch.zeros(n, D_MU, device=dev, dtype=dtype) if t == 0 else _solve_ridge(G2_ep, u2_ep, gamma)
        m2_p = (
            _solve_ridge(G2_per, u2_per, gamma) * born.to(dtype=dtype).view(n, 1)
            if t == 0
            else _solve_ridge(G2_per, u2_per, gamma)
        )
        z2_e = b2[:, t] + torch.bmm(B2[:, t], m2_e.unsqueeze(-1)).squeeze(-1)
        z2_p = b2[:, t] + torch.bmm(B2[:, t], m2_p.unsqueeze(-1)).squeeze(-1)
        m2_per_list.append(m2_p)
        z2_per_list.append(z2_p)
        logits2_ep.append(model.readout(z2_e))
        logits2_per.append(model.readout(z2_p))
        tr2_per.append(_bayes_trace(G2_per, B2[:, t], gamma))

    # Full 9-transition Ridge estimate (5 S1 + 4 S2) for post-eval 4-rule Schema Probe
    G_full9 = G_p1 + btB2.sum(dim=1)
    u_full9 = u_p1 + btr2.sum(dim=1)
    m_full9_star = _solve_ridge(G_full9, u_full9, gamma)

    logits1_off = model.readout(b1).cpu().numpy()
    logits2_off = model.readout(b2).cpu().numpy()
    l1_ep_t = torch.stack(logits1_ep, dim=1)
    l2_ep_t = torch.stack(logits2_ep, dim=1)
    l2_per_t = torch.stack(logits2_per, dim=1)
    tr1_t = torch.stack(tr1_ep, dim=1)
    tr2_t = torch.stack(tr2_per, dim=1)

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
        "l1_ep_t": l1_ep,
        "l2_per_t": l2_per,
        "tr1_ep": tr1_t.cpu().numpy(),
        "tr2_per": tr2_t.cpu().numpy(),
        "m_p1": torch.stack(m1_list, dim=1),
        "z_p1": torch.stack(z1_list, dim=1),
        "m_p2": torch.stack(m2_per_list, dim=1),
        "z_p2": torch.stack(z2_per_list, dim=1),
        "m_p1_star": m_p1_star.cpu().numpy(),
        "m_p1_star_t": m_p1_star,
        "m_full9_star": m_full9_star.cpu().numpy(),
        "delta_mdl_nll": delta_mdl_nll.cpu().numpy(),
        "born": born.cpu().numpy(),
        "born_t": born,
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
        "s1_t0": _slice_stats(p1_logits[:, 0], p1_tgt[:, 0]),
        "s1_t2_4": _slice_stats(p1_logits[:, 2:5], p1_tgt[:, 2:5]),
        "s1_all": _slice_stats(p1_logits, p1_tgt),
        "s2_t0": _slice_stats(p2_logits[:, 0], p2_tgt[:, 0]),
        "s2_all": _slice_stats(p2_logits, p2_tgt),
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


def tune_rls_on_val(
    model: AffineStableRLSModel,
    val_seen_x1: torch.Tensor,
    val_seen_x2: torch.Tensor,
    val_seen_y1: np.ndarray,
    val_seen_y2: np.ndarray,
    val_noise_x1: torch.Tensor,
    val_noise_x2: torch.Tensor,
    val_noise_y1: np.ndarray,
    val_noise_y2: np.ndarray,
    gamma_grid: list[float],
    kappa_grid: list[float],
) -> tuple[float, float, float, dict[str, Any]]:
    best_gamma = float(gamma_grid[0])
    best_acc = -1.0
    best_nll = 1e9
    for g in gamma_grid:
        out_vs = infer_rls_7b(model, val_seen_x1, val_seen_x2, gamma=float(g), mdl_lambda=0.0, kappa=0.0)
        l1_ep, l2_ep = out_vs["episodic"]
        s1 = _slice_stats(l1_ep[:, 2:], val_seen_y1[:, 2:])
        s2 = _slice_stats(l2_ep[:, 2:], val_seen_y2[:, 2:])
        mean_acc = 0.5 * (s1["acc"] + s2["acc"])
        mean_nll = 0.5 * (s1["nll"] + s2["nll"])
        if mean_acc > best_acc + 1e-9 or (abs(mean_acc - best_acc) <= 1e-9 and mean_nll < best_nll):
            best_acc = mean_acc
            best_nll = mean_nll
            best_gamma = float(g)

    out_vs = infer_rls_7b(model, val_seen_x1, val_seen_x2, gamma=best_gamma, mdl_lambda=0.0, kappa=0.0)
    out_vn = infer_rls_7b(model, val_noise_x1, val_noise_x2, gamma=best_gamma, mdl_lambda=0.0, kappa=0.0)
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

    # Calibrate BayesCal kappa strictly on validation NLL (val_seen + val_noise)
    out_vs_k = infer_rls_7b(model, val_seen_x1, val_seen_x2, gamma=best_gamma, mdl_lambda=best_lam, kappa=0.0)
    out_vn_k = infer_rls_7b(model, val_noise_x1, val_noise_x2, gamma=best_gamma, mdl_lambda=best_lam, kappa=0.0)

    def _nll_for_kappa(k: float) -> float:
        t1_vs = np.sqrt(1.0 + k * out_vs_k["tr1_ep"] / float(D_SIGMA))[..., None]
        t2_vs = np.sqrt(1.0 + k * out_vs_k["tr2_per"] / float(D_SIGMA))[..., None]
        t1_vn = np.sqrt(1.0 + k * out_vn_k["tr1_ep"] / float(D_SIGMA))[..., None]
        t2_vn = np.sqrt(1.0 + k * out_vn_k["tr2_per"] / float(D_SIGMA))[..., None]
        vs_l = np.concatenate([out_vs_k["l1_ep_t"] / t1_vs, out_vs_k["l2_per_t"] / t2_vs], axis=1)
        vn_l = np.concatenate([out_vn_k["l1_ep_t"] / t1_vn, out_vn_k["l2_per_t"] / t2_vn], axis=1)
        all_l = np.concatenate([vs_l, vn_l], axis=0)
        all_y = np.concatenate([
            np.concatenate([val_seen_y1, val_seen_y2], axis=1),
            np.concatenate([val_noise_y1, val_noise_y2], axis=1),
        ], axis=0)
        return _slice_stats(all_l, all_y)["nll"]

    best_kappa = float(kappa_grid[0])
    best_cal_nll = float("inf")
    for k in kappa_grid:
        kf = float(k)
        c_nll = _nll_for_kappa(kf)
        if c_nll < best_cal_nll - 1e-12 or (abs(c_nll - best_cal_nll) <= 1e-12 and kf < best_kappa):
            best_cal_nll = c_nll
            best_kappa = kf

    return best_gamma, best_lam, best_kappa, {
        "gamma": best_gamma,
        "mdl_lambda": best_lam,
        "kappa": best_kappa,
        "val_seen_ep_acc": best_acc,
        "val_seen_ep_nll": best_nll,
        "val_mdl_auroc": auroc(sc, lb),
        "val_bal_birth_acc": best_bal,
        "val_point_nll": _nll_for_kappa(0.0),
        "val_bayescal_nll": best_cal_nll,
    }


def fit_schema_probe_and_eval(
    m_train: np.ndarray,
    train_rules: np.ndarray,
    eval_m_by_split: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> dict[str, Any]:
    """Fit Ridge linear probe ONLY on M_train and evaluate zero-shot 4-rule schema recovery."""
    X_tr = np.concatenate([m_train, np.ones((m_train.shape[0], 1), dtype=np.float64)], axis=1)
    Y_tr = 2.0 * train_rules.astype(np.float64) - 1.0
    reg = 1e-2 * np.eye(X_tr.shape[1], dtype=np.float64)
    reg[-1, -1] = 0.0
    W = np.linalg.solve(X_tr.T @ X_tr + reg, X_tr.T @ Y_tr)

    out: dict[str, Any] = {}
    tr_pred = (X_tr @ W > 0).astype(np.int64)
    out["train_bit_acc"] = float((tr_pred == train_rules).mean())
    out["train_combo_acc"] = float((tr_pred == train_rules).all(axis=1).mean())

    for sp_name, (m_ep, ent_ids, rules_ep) in eval_m_by_split.items():
        X_ev = np.concatenate([m_ep, np.ones((m_ep.shape[0], 1), dtype=np.float64)], axis=1)
        ep_pred = (X_ev @ W > 0).astype(np.int64)
        uniq_ids = np.unique(ent_ids)
        m_mean_list, r_mean_list = [], []
        for uid in uniq_ids:
            sel = ent_ids == uid
            m_mean_list.append(m_ep[sel].mean(axis=0))
            r_mean_list.append(rules_ep[sel][0])
        m_ent = np.stack(m_mean_list, axis=0)
        r_ent = np.stack(r_mean_list, axis=0)
        X_ent = np.concatenate([m_ent, np.ones((m_ent.shape[0], 1), dtype=np.float64)], axis=1)
        ent_pred = (X_ent @ W > 0).astype(np.int64)
        out[sp_name] = {
            "mean_m_norm": float(np.linalg.norm(m_ep, axis=-1).mean()),
            "episode_bit_acc": float((ep_pred == rules_ep).mean()),
            "episode_combo_acc": float((ep_pred == rules_ep).all(axis=1).mean()),
            "entity_pooled_bit_acc": float((ent_pred == r_ent).mean()),
            "entity_pooled_combo_acc": float((ent_pred == r_ent).all(axis=1).mean()),
        }
    return out
