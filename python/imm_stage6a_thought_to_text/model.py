"""Stage 6a Deterministic Thought-to-Text Decoder models, FSQ, and beam verifier."""

from __future__ import annotations

import math
import time
from typing import Any, Literal

import numpy as np
import torch
from torch import nn

from imm_latent_physics_world.world import (
    ENT_ID_START,
    MAX_LEN,
    MOD_IDS,
    N_STATES,
    PAD,
    STATE_PAIR_IDS,
    TOK_ENT,
    TOK_OBS,
    TOK_SEP,
    UNK_ENT,
)
from imm_stage4a_rls.model import (
    D_MU,
    D_SIGMA,
    OTHER_STD,
    AffineStableRLSModel,
    assert_param_band,
    get_device,
    mask_entity_tokens_torch,
    seed_torch,
)

Arm6aName = Literal["joint_posmlp", "detached_prefix_ar", "detached_prefix_ar_fsq_verified"]

EOS_ID = ENT_ID_START  # 54 (surface vocab is 0..53)
DEC_VOCAB_SIZE = ENT_ID_START + 1  # 55
MODE_OUTCOME = 0
MODE_INVERT = 1

OUTCOME_CLAUSE_LEN = 7
OUTCOME_TARGET_LEN = 8  # 7 surface tokens + <EOS>
INVERT_CUE_LEN = 2
INVERT_REM_LEN = 8
INVERT_TARGET_LEN = 9  # 8 remaining surface tokens + <EOS>

D_DEC = 28
N_HEAD_DEC = 4
FF_DEC = 54
P_PREFIX = 4
N_DEC_LAYERS = 2
POSMLP_HIDDEN = 90

DEC_NON_EMB_TARGET = 28000
DEC_NON_EMB_LO = 26600
DEC_NON_EMB_HI = 29400

_MOD_SET = frozenset(int(x) for x in MOD_IDS)
_STATE_PAIR_TO_ID: dict[tuple[int, int], int] = {
    (int(a), int(b)): s for s, (a, b) in enumerate(STATE_PAIR_IDS)
}


def build_outcome_lookup(device: torch.device) -> torch.Tensor:
    """Lookup [8, 8] mapping state s -> canonical 7-token outcome clause + <EOS>."""
    rows = []
    m0 = int(MOD_IDS[0])
    for s in range(N_STATES):
        s0, s1 = STATE_PAIR_IDS[s]
        rows.append([TOK_ENT, UNK_ENT, m0, TOK_OBS, int(s0), int(s1), m0, EOS_ID])
    return torch.tensor(rows, dtype=torch.long, device=device)


def build_outcome_targets(states: torch.Tensor, lookup: torch.Tensor) -> torch.Tensor:
    """Map discrete states [...] -> [..., 8] outcome clause + <EOS>."""
    return lookup[states]


def build_invert_cue_and_targets(seq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Mask entity tokens -> (2-token cue [..., 2], 9-token target [..., 9] incl <EOS>)."""
    masked = mask_entity_tokens_torch(seq)
    cue = masked[..., :INVERT_CUE_LEN]
    rem = masked[..., INVERT_CUE_LEN : INVERT_CUE_LEN + INVERT_REM_LEN]
    eos = torch.full(rem.shape[:-1] + (1,), EOS_ID, dtype=torch.long, device=seq.device)
    return cue, torch.cat([rem, eos], dim=-1)


def tokens_to_eobs_input(
    gen_tokens: torch.Tensor,
    cue: torch.Tensor | None = None,
    max_clause_len: int = OUTCOME_CLAUSE_LEN,
) -> torch.Tensor:
    """Convert decoder-generated tokens to clean MAX_LEN=16 surface clauses for frozen E_obs.

    Strips <EOS>, pads with PAD=0, and asserts untrained TOK_SEP=5 and entity IDs >= ENT_ID_START
    NEVER enter E_obs.
    """
    n, l_gen = gen_tokens.shape
    dev = gen_tokens.device
    body_len = min(int(max_clause_len), int(l_gen))
    body = gen_tokens[:, :body_len].clone()

    # Truncate at first EOS_ID or PAD along sequence
    is_end = (body == EOS_ID) | (body == PAD)
    has_end = is_end.any(dim=1)
    first_end = torch.where(
        has_end,
        is_end.to(torch.long).argmax(dim=1),
        torch.full((n,), body_len, dtype=torch.long, device=dev),
    )
    pos = torch.arange(body_len, device=dev).unsqueeze(0)
    keep_mask = pos < first_end.unsqueeze(1)
    body = torch.where(keep_mask, body, torch.zeros_like(body))
    body = torch.where(body == TOK_SEP, torch.zeros_like(body), body)
    body = torch.where(body >= ENT_ID_START, torch.zeros_like(body), body)

    out = torch.zeros((n, MAX_LEN), dtype=torch.long, device=dev)
    if cue is not None:
        c_clean = cue.clone()
        c_clean = torch.where(c_clean >= ENT_ID_START, torch.full_like(c_clean, UNK_ENT), c_clean)
        c_clean = torch.where(c_clean == TOK_SEP, torch.zeros_like(c_clean), c_clean)
        c_len = c_clean.shape[1]
        out[:, :c_len] = c_clean
        out[:, c_len : c_len + body_len] = body
    else:
        out[:, :body_len] = body

    assert int((out == TOK_SEP).sum().item()) == 0, "TOK_SEP=5 must never be fed to E_obs"
    assert int((out >= ENT_ID_START).sum().item()) == 0, "Entity/EOS IDs >= ENT_ID_START in E_obs"
    return out


def validate_and_parse_outcome(gen_tokens: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Check 7-token outcome clause + <EOS> syntax and extract discrete state s in 0..7."""
    arr = np.asarray(gen_tokens, dtype=np.int64)
    n = arr.shape[0]
    valid = np.zeros((n,), dtype=bool)
    states = np.full((n,), -1, dtype=np.int64)
    for i in range(n):
        row = arr[i]
        if row.shape[0] < OUTCOME_TARGET_LEN:
            continue
        if (
            int(row[0]) == TOK_ENT
            and int(row[1]) == UNK_ENT
            and int(row[2]) in _MOD_SET
            and int(row[3]) == TOK_OBS
            and int(row[6]) in _MOD_SET
            and int(row[7]) == EOS_ID
        ):
            st = _STATE_PAIR_TO_ID.get((int(row[4]), int(row[5])), -1)
            if st >= 0:
                valid[i] = True
                states[i] = st
    return valid, states


def fsq_5(x: torch.Tensor) -> torch.Tensor:
    """Parameter-free 5-level FSQ: round(2 * tanh(x / 2)) / 2 with straight-through estimator."""
    u = 2.0 * torch.tanh(0.5 * x)
    q = torch.round(u) * 0.5
    return 0.5 * u + (q - 0.5 * u).detach()


def assert_dec_param_band(breakdown: dict[str, int], label: str) -> None:
    ne = int(breakdown["non_emb"])
    if not (DEC_NON_EMB_LO <= ne <= DEC_NON_EMB_HI):
        raise AssertionError(
            f"{label} decoder non_emb={ne} outside [{DEC_NON_EMB_LO}, {DEC_NON_EMB_HI}] (target {DEC_NON_EMB_TARGET})"
        )


def _init_decoder(module: nn.Module) -> None:
    for name, param in module.named_parameters():
        if "ln" in name:
            if name.endswith("weight"):
                nn.init.ones_(param)
            else:
                nn.init.zeros_(param)
        elif "emb" in name:
            nn.init.normal_(param, mean=0.0, std=0.2)
        elif param.dim() >= 2:
            nn.init.normal_(param, mean=0.0, std=OTHER_STD)
        else:
            nn.init.zeros_(param)


class PosMLPDecoder(nn.Module):
    """Position-conditioned MLP ReconHead([mode_emb, m, z, cue_emb, pos_emb(k)]) -> logits."""

    def __init__(self, hidden: int = POSMLP_HIDDEN, d_dec: int = D_DEC) -> None:
        super().__init__()
        self.d_dec = int(d_dec)
        self.tok_emb = nn.Embedding(DEC_VOCAB_SIZE, self.d_dec)
        self.mode_emb = nn.Embedding(2, self.d_dec)
        self.pos_emb = nn.Embedding(INVERT_TARGET_LEN, self.d_dec)
        d_in = self.d_dec + D_MU + D_SIGMA + 2 * self.d_dec + self.d_dec  # 28+16+32+56+28 = 160
        self.fc1 = nn.Linear(d_in, int(hidden))
        self.fc2 = nn.Linear(int(hidden), int(hidden))
        self.fc3 = nn.Linear(int(hidden), DEC_VOCAB_SIZE)
        _init_decoder(self)

    def param_breakdown(self) -> dict[str, int]:
        total = sum(int(p.numel()) for p in self.parameters())
        emb = int(self.tok_emb.weight.numel() + self.mode_emb.weight.numel() + self.pos_emb.weight.numel())
        return {
            "total": total,
            "emb": emb,
            "non_emb": total - emb,
        }

    def forward_logits(
        self,
        m: torch.Tensor,
        z: torch.Tensor,
        mode: int,
        seq_len: int,
        cue_tokens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b = m.shape[0]
        dev = m.device
        dtype = m.dtype
        m_emb = self.mode_emb(torch.full((b,), int(mode), dtype=torch.long, device=dev))
        if cue_tokens is not None:
            c_emb = self.tok_emb(cue_tokens).reshape(b, 2 * self.d_dec)
        else:
            c_emb = torch.zeros((b, 2 * self.d_dec), dtype=dtype, device=dev)
        base = torch.cat([m_emb, m, z, c_emb], dim=-1)  # [B, 132]
        base_exp = base.unsqueeze(1).expand(b, int(seq_len), base.shape[-1])
        pos_ids = torch.arange(int(seq_len), device=dev).unsqueeze(0).expand(b, int(seq_len))
        h = torch.cat([base_exp, self.pos_emb(pos_ids)], dim=-1)
        h = nn.functional.gelu(self.fc1(h))
        h = nn.functional.gelu(self.fc2(h))
        return self.fc3(h)

    @torch.no_grad()
    def generate_greedy(
        self,
        m: torch.Tensor,
        z: torch.Tensor,
        mode: int,
        gen_len: int,
        cue_tokens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        logits = self.forward_logits(m, z, mode=mode, seq_len=gen_len, cue_tokens=cue_tokens)
        logits[..., TOK_SEP] = -1e9
        return logits.argmax(dim=-1)


class CausalPrefixBlock(nn.Module):
    """Deterministic causal self-attn + prefix cross-attn + GELU FFN block (dropout=0)."""

    def __init__(self, d_dec: int = D_DEC, n_head: int = N_HEAD_DEC, ff: int = FF_DEC) -> None:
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
        b, l, _ = x.shape
        scale = math.sqrt(self.head_dim)

        # Causal self-attention
        h1 = self.ln1(x)
        q = self._split(self.sq(h1))
        k = self._split(self.sk(h1))
        v = self._split(self.sv(h1))
        attn = (q @ k.transpose(-1, -2)) / scale
        causal = torch.triu(torch.ones((l, l), dtype=torch.bool, device=x.device), diagonal=1)
        attn = attn.masked_fill(causal.view(1, 1, l, l), -1e9)
        w = torch.softmax(attn, dim=-1)
        x = x + self.so(self._merge(w @ v))

        # Cross-attention to P=4 virtual prefix tokens C_t
        h2 = self.ln2(x)
        cq = self._split(self.cq(h2))
        ck = self._split(self.ck(mem))
        cv = self._split(self.cv(mem))
        cattn = (cq @ ck.transpose(-1, -2)) / scale
        cw = torch.softmax(cattn, dim=-1)
        x = x + self.co(self._merge(cw @ cv))

        # Feedforward
        h3 = self.ln3(x)
        x = x + self.ff2(nn.functional.gelu(self.ff1(h3)))
        return x


class PrefixARDecoder(nn.Module):
    """2-layer causal Transformer decoder with P=4 virtual prefix tokens C_t = W_pref([sg(m); sg(z)])."""

    def __init__(self, use_fsq: bool = False) -> None:
        super().__init__()
        self.use_fsq = bool(use_fsq)
        self.d_dec = D_DEC
        self.p_prefix = P_PREFIX

        self.tok_emb = nn.Embedding(DEC_VOCAB_SIZE, self.d_dec)
        self.pos_emb = nn.Embedding(16, self.d_dec)
        self.mode_emb = nn.Embedding(2, self.d_dec)

        self.w_pref = nn.Linear(D_MU + D_SIGMA, self.p_prefix * self.d_dec)
        self.ln_pref = nn.LayerNorm(self.d_dec)
        self.blocks = nn.ModuleList([CausalPrefixBlock(D_DEC, N_HEAD_DEC, FF_DEC) for _ in range(N_DEC_LAYERS)])
        self.ln_out = nn.LayerNorm(self.d_dec)
        self.head_proj = nn.Linear(self.d_dec, self.d_dec)
        self.lm_head = nn.Linear(self.d_dec, DEC_VOCAB_SIZE)
        _init_decoder(self)

    def param_breakdown(self) -> dict[str, int]:
        total = sum(int(p.numel()) for p in self.parameters())
        emb = int(self.tok_emb.weight.numel() + self.pos_emb.weight.numel() + self.mode_emb.weight.numel())
        return {
            "total": total,
            "emb": emb,
            "non_emb": total - emb,
        }

    def encode_prefix(self, m: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        mz = torch.cat([m.detach(), z.detach()], dim=-1)
        if self.use_fsq:
            mz = fsq_5(mz)
        pref = self.w_pref(mz).view(mz.shape[0], self.p_prefix, self.d_dec)
        return self.ln_pref(pref)

    def _decode_hidden(self, prefix_emb: torch.Tensor, mem: torch.Tensor) -> torch.Tensor:
        l = prefix_emb.shape[1]
        pos_ids = torch.arange(l, device=prefix_emb.device).unsqueeze(0)
        x = prefix_emb + self.pos_emb(pos_ids)
        for blk in self.blocks:
            x = blk(x, mem)
        x = self.ln_out(x)
        return self.lm_head(nn.functional.gelu(self.head_proj(x)))

    def forward_outcome(self, m: torch.Tensor, z: torch.Tensor, tgt_tokens: torch.Tensor) -> torch.Tensor:
        """Teacher-forced logits [B, 8, V] for [MODE_OUTCOME]."""
        mem = self.encode_prefix(m, z)
        b = m.shape[0]
        mode_vec = self.mode_emb(torch.full((b, 1), MODE_OUTCOME, dtype=torch.long, device=m.device))
        tok_in = self.tok_emb(tgt_tokens[:, :-1])  # [B, 7, d]
        inp = torch.cat([mode_vec, tok_in], dim=1)  # [B, 8, d]
        return self._decode_hidden(inp, mem)

    def forward_invert(
        self,
        m: torch.Tensor,
        q: torch.Tensor,
        cue_tokens: torch.Tensor,
        tgt_tokens: torch.Tensor,
    ) -> torch.Tensor:
        """Teacher-forced logits [B, 9, V] for [MODE_INVERT] conditioned on 2-token template cue."""
        mem = self.encode_prefix(m, q)
        b = m.shape[0]
        mode_vec = self.mode_emb(torch.full((b, 1), MODE_INVERT, dtype=torch.long, device=m.device))
        cue_vec = self.tok_emb(cue_tokens)  # [B, 2, d]
        tok_in = self.tok_emb(tgt_tokens[:, :-1])  # [B, 8, d]
        inp = torch.cat([mode_vec, cue_vec, tok_in], dim=1)  # [B, 11, d]
        logits_all = self._decode_hidden(inp, mem)  # [B, 11, V]
        return logits_all[:, 2:, :]  # positions corresponding to remaining 8 + <EOS>

    @torch.no_grad()
    def generate_greedy(
        self,
        m: torch.Tensor,
        z: torch.Tensor,
        mode: int,
        gen_len: int,
        cue_tokens: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mem = self.encode_prefix(m, z)
        b = m.shape[0]
        dev = m.device
        inp = self.mode_emb(torch.full((b, 1), int(mode), dtype=torch.long, device=dev))
        if cue_tokens is not None:
            inp = torch.cat([inp, self.tok_emb(cue_tokens)], dim=1)

        gen_ids = []
        total_lp = torch.zeros((b,), dtype=m.dtype, device=dev)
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
        core: AffineStableRLSModel,
        m: torch.Tensor,
        z: torch.Tensor,
        z_target: torch.Tensor,
        mode: int,
        gen_len: int,
        eta: float,
        cue_tokens: torch.Tensor | None = None,
        beam_size: int = 4,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Deterministic beam search (B=4) reranked by ||z_target - E_obs(x_hat)||_2^2 - eta * log p(x_hat | C_t)."""
        mem = self.encode_prefix(m, z)  # [N, P, d]
        n = m.shape[0]
        dev = m.device
        dtype = m.dtype
        v = DEC_VOCAB_SIZE
        bsz = int(beam_size)

        prompt = self.mode_emb(torch.full((n, 1), int(mode), dtype=torch.long, device=dev))
        if cue_tokens is not None:
            prompt = torch.cat([prompt, self.tok_emb(cue_tokens)], dim=1)

        # Step 0: expand 1 -> beam_size
        logits0 = self._decode_hidden(prompt, mem)[:, -1, :]
        logits0[:, TOK_SEP] = -1e9
        lp0 = torch.log_softmax(logits0, dim=-1)  # [N, V]
        top_lp, top_id = torch.topk(lp0, k=bsz, dim=-1, largest=True, sorted=True)  # [N, B]

        beam_seqs = top_id.unsqueeze(-1)  # [N, B, 1]
        beam_lps = top_lp  # [N, B]
        beam_finished = top_id == EOS_ID  # [N, B]

        mem_exp = mem.unsqueeze(1).expand(n, bsz, self.p_prefix, self.d_dec).reshape(n * bsz, self.p_prefix, self.d_dec)
        prompt_exp = prompt.unsqueeze(1).expand(n, bsz, prompt.shape[1], self.d_dec).reshape(n * bsz, prompt.shape[1], self.d_dec)

        for step in range(1, int(gen_len)):
            seq_emb = self.tok_emb(beam_seqs.reshape(n * bsz, step))
            inp = torch.cat([prompt_exp, seq_emb], dim=1)
            logits = self._decode_hidden(inp, mem_exp)[:, -1, :].view(n, bsz, v)
            logits[:, :, TOK_SEP] = -1e9
            lp = torch.log_softmax(logits, dim=-1)  # [N, B, V]

            # Frozen beams after <EOS> only transition to PAD with 0 log-prob penalty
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

        # Rerank all B=4 beams via frozen E_obs_state(x_hat)
        flat_seqs = beam_seqs.reshape(n * bsz, int(gen_len))
        cue_flat = (
            cue_tokens.unsqueeze(1).expand(n, bsz, INVERT_CUE_LEN).reshape(n * bsz, INVERT_CUE_LEN)
            if cue_tokens is not None
            else None
        )
        max_cl = OUTCOME_CLAUSE_LEN if mode == MODE_OUTCOME else INVERT_REM_LEN
        eobs_inp = tokens_to_eobs_input(flat_seqs, cue=cue_flat, max_clause_len=max_cl)
        eobs_vec = core.encode_obs_raw_tokens(eobs_inp.unsqueeze(1)).squeeze(1).view(n, bsz, D_SIGMA)
        l2_sq = ((z_target.unsqueeze(1) - eobs_vec) ** 2).sum(dim=-1)  # [N, B]
        score = l2_sq - float(eta) * beam_lps
        best_b = score.argmin(dim=-1)  # [N]
        chosen = torch.gather(
            beam_seqs, 1, best_b.view(n, 1, 1).expand(n, 1, int(gen_len))
        ).squeeze(1)
        return chosen, beam_seqs, l2_sq, beam_lps


def train_joint_posmlp(
    vocab_size: int,
    p1_tok_gpu: torch.Tensor,
    p2_tok_gpu: torch.Tensor,
    p1_tgt_gpu: torch.Tensor,
    p2_tgt_gpu: torch.Tensor,
    ent_local_gpu: torch.Tensor,
    seed: int,
    *,
    epochs: int = 50,
    batch_size: int = 64,
    lr: float = 0.003,
    lr_min: float = 0.0003,
    lambda_dec: float = 0.5,
    beta_sc: float = 0.5,
    beta_b: float = 0.2,
    beta_m_reg: float = 0.001,
    beta_obs: float = 1.0,
    posmlp_hidden: int = POSMLP_HIDDEN,
) -> tuple[AffineStableRLSModel, PosMLPDecoder, dict[str, Any]]:
    """Train Stage 4a core jointly (NO sg) with PosMLPDecoder (lambda_dec=0.5)."""
    seed_torch(seed)
    dev = get_device()
    core = AffineStableRLSModel(vocab_size=vocab_size, arm="obs_filtered", n_train_entities=24).to(dev)
    assert_param_band(core.param_breakdown(), "6a-Joint-PosMLP-core")
    decoder = PosMLPDecoder(hidden=int(posmlp_hidden), d_dec=D_DEC).to(dev)
    assert_dec_param_band(decoder.param_breakdown(), "6a-Joint-PosMLP-dec")

    lookup = build_outcome_lookup(dev)
    seq_all = torch.cat([p1_tok_gpu, p2_tok_gpu], dim=0)
    tgt_all = torch.cat([p1_tgt_gpu, p2_tgt_gpu], dim=0)
    ent_all = torch.cat([ent_local_gpu, ent_local_gpu], dim=0)
    n = seq_all.shape[0]

    params = list(core.parameters()) + list(decoder.parameters())
    opt = torch.optim.Adam(params, lr=float(lr))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=int(epochs), eta_min=float(lr_min))
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 961)

    t0 = time.perf_counter()
    loss_first = 0.0
    loss_last = 0.0
    for ep in range(int(epochs)):
        core.train()
        decoder.train()
        perm = torch.randperm(n, generator=gen).to(dev)
        ep_loss = 0.0
        nb = 0
        for s0 in range(0, n, int(batch_size)):
            idx = perm[s0 : s0 + int(batch_size)]
            xb = seq_all[idx]
            yb = tgt_all[idx]
            eb = ent_all[idx]

            opt.zero_grad(set_to_none=True)
            _, b_seq, B_seq, o_seq, _, _ = core.affine_rollout(xb)
            m_e = core.train_entity_bank(eb)
            z_hat, logits_m = core.predict_from_m(b_seq, B_seq, m_e)
            logits_b = core.readout(b_seq)

            ce_m = nn.functional.cross_entropy(logits_m.reshape(-1, N_STATES), yb.reshape(-1))
            ce_b = nn.functional.cross_entropy(logits_b.reshape(-1, N_STATES), yb.reshape(-1))
            sc_mse = nn.functional.mse_loss(z_hat[:, :-1, :], o_seq[:, 1:, :].detach())
            reg_m = (m_e ** 2).mean()
            obs_logits = core.readout(o_seq[:, 1:, :])
            ce_obs = nn.functional.cross_entropy(obs_logits.reshape(-1, N_STATES), yb[:, :-1].reshape(-1))
            l_core = ce_m + float(beta_b) * ce_b + float(beta_sc) * sc_mse + float(beta_m_reg) * reg_m + float(beta_obs) * ce_obs

            # Joint decoder losses (NO sg!)
            bs, t_len, _ = z_hat.shape
            m_flat = m_e.unsqueeze(1).expand(bs, t_len, D_MU).reshape(bs * t_len, D_MU)
            z_flat = z_hat.reshape(bs * t_len, D_SIGMA)
            q_flat = o_seq.reshape(bs * t_len, D_SIGMA)

            out_tgt = build_outcome_targets(yb, lookup).reshape(bs * t_len, OUTCOME_TARGET_LEN)
            out_lg = decoder.forward_logits(m_flat, z_flat, mode=MODE_OUTCOME, seq_len=OUTCOME_TARGET_LEN)
            l_out = nn.functional.cross_entropy(out_lg.reshape(-1, DEC_VOCAB_SIZE), out_tgt.reshape(-1))

            cue, inv_tgt = build_invert_cue_and_targets(xb)
            cue_flat = cue.reshape(bs * t_len, INVERT_CUE_LEN)
            inv_tgt_flat = inv_tgt.reshape(bs * t_len, INVERT_TARGET_LEN)
            inv_lg = decoder.forward_logits(
                m_flat, q_flat, mode=MODE_INVERT, seq_len=INVERT_TARGET_LEN, cue_tokens=cue_flat
            )
            l_inv = nn.functional.cross_entropy(inv_lg.reshape(-1, DEC_VOCAB_SIZE), inv_tgt_flat.reshape(-1))

            l_dec = 0.5 * (l_out + l_inv)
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

    return core, decoder, {
        "loss_first": float(loss_first),
        "loss_last": float(loss_last),
        "wall_clock_s": float(time.perf_counter() - t0),
    }


def train_detached_prefix_ar(
    frozen_core: AffineStableRLSModel,
    p1_tok_gpu: torch.Tensor,
    p2_tok_gpu: torch.Tensor,
    p1_tgt_gpu: torch.Tensor,
    p2_tgt_gpu: torch.Tensor,
    ent_local_gpu: torch.Tensor,
    seed: int,
    *,
    use_fsq: bool,
    epochs: int = 50,
    batch_size: int = 64,
    lr: float = 0.003,
    lr_min: float = 0.0003,
) -> tuple[PrefixARDecoder, dict[str, Any]]:
    """Train 2-layer causal PrefixAR decoder strictly with .detach() on frozen Stage 4a core."""
    dev = get_device()
    for p in frozen_core.parameters():
        p.requires_grad_(False)
    frozen_core.eval()

    dec_seed = int(seed) + (963 if use_fsq else 962)
    seed_torch(dec_seed)
    decoder = PrefixARDecoder(use_fsq=use_fsq).to(dev)
    label = "6a-Detached-PrefixAR-FSQ-Verified" if use_fsq else "6a-Detached-PrefixAR"
    assert_dec_param_band(decoder.param_breakdown(), label)

    lookup = build_outcome_lookup(dev)
    seq_all = torch.cat([p1_tok_gpu, p2_tok_gpu], dim=0)
    tgt_all = torch.cat([p1_tgt_gpu, p2_tgt_gpu], dim=0)
    ent_all = torch.cat([ent_local_gpu, ent_local_gpu], dim=0)
    n = seq_all.shape[0]

    # Precompute detached frozen core features once (deterministic & bit-identical to online .detach())
    with torch.no_grad():
        m_list, z_list, q_list = [], [], []
        for s0 in range(0, n, 256):
            xb = seq_all[s0 : s0 + 256]
            eb = ent_all[s0 : s0 + 256]
            _, b_seq, B_seq, o_seq, _, _ = frozen_core.affine_rollout(xb)
            m_e = frozen_core.train_entity_bank(eb)
            z_hat, _ = frozen_core.predict_from_m(b_seq, B_seq, m_e)
            m_list.append(m_e.unsqueeze(1).expand(-1, xb.shape[1], D_MU).detach())
            z_list.append(z_hat.detach())
            q_list.append(o_seq.detach())
        m_cache = torch.cat(m_list, dim=0)
        z_cache = torch.cat(z_list, dim=0)
        q_cache = torch.cat(q_list, dim=0)
        out_tgt_cache = build_outcome_targets(tgt_all, lookup)
        cue_cache, inv_tgt_cache = build_invert_cue_and_targets(seq_all)

    opt = torch.optim.Adam(decoder.parameters(), lr=float(lr))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=int(epochs), eta_min=float(lr_min))
    gen = torch.Generator(device="cpu").manual_seed(dec_seed)

    t0 = time.perf_counter()
    loss_first = 0.0
    loss_last = 0.0
    for ep in range(int(epochs)):
        decoder.train()
        perm = torch.randperm(n, generator=gen).to(dev)
        ep_loss = 0.0
        nb = 0
        for s0 in range(0, n, int(batch_size)):
            idx = perm[s0 : s0 + int(batch_size)]
            bs = idx.shape[0]
            t_len = seq_all.shape[1]
            m_b = m_cache[idx].reshape(bs * t_len, D_MU)
            z_b = z_cache[idx].reshape(bs * t_len, D_SIGMA)
            q_b = q_cache[idx].reshape(bs * t_len, D_SIGMA)
            out_t = out_tgt_cache[idx].reshape(bs * t_len, OUTCOME_TARGET_LEN)
            cue_b = cue_cache[idx].reshape(bs * t_len, INVERT_CUE_LEN)
            inv_t = inv_tgt_cache[idx].reshape(bs * t_len, INVERT_TARGET_LEN)

            opt.zero_grad(set_to_none=True)
            lg_out = decoder.forward_outcome(m_b, z_b, out_t)
            l_out = nn.functional.cross_entropy(lg_out.reshape(-1, DEC_VOCAB_SIZE), out_t.reshape(-1))

            lg_inv = decoder.forward_invert(m_b, q_b, cue_b, inv_t)
            l_inv = nn.functional.cross_entropy(lg_inv.reshape(-1, DEC_VOCAB_SIZE), inv_t.reshape(-1))

            loss = 0.5 * (l_out + l_inv)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(decoder.parameters(), 1.0)
            opt.step()
            ep_loss += float(loss.item())
            nb += 1
        sched.step()
        if ep == 0:
            loss_first = ep_loss / max(nb, 1)
        loss_last = ep_loss / max(nb, 1)

    return decoder, {
        "loss_first": float(loss_first),
        "loss_last": float(loss_last),
        "wall_clock_s": float(time.perf_counter() - t0),
    }
