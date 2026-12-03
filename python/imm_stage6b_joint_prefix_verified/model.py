"""Stage 6b PrefixAR decoder (zero FSQ, optional sg valve, state-token input dropout) and joint/detached trainers."""

from __future__ import annotations

import time
from typing import Any, Literal

import torch
from torch import nn

from imm_latent_physics_world.world import N_STATES, PAD, STATE_PAIR_IDS
from imm_stage4a_rls.model import D_MU, D_SIGMA, AffineStableRLSModel, assert_param_band, get_device, seed_torch
from imm_stage6a_thought_to_text.model import (
    DEC_VOCAB_SIZE,
    INVERT_CUE_LEN,
    INVERT_TARGET_LEN,
    MODE_INVERT,
    MODE_OUTCOME,
    OUTCOME_TARGET_LEN,
    PrefixARDecoder,
    assert_dec_param_band,
    build_invert_cue_and_targets,
    build_outcome_lookup,
    build_outcome_targets,
)

Arm6bName = Literal["detached_greedy", "detached_verified", "joint_greedy", "joint_verified"]

STATE_TOK_LO = min(t for pair in STATE_PAIR_IDS for t in pair)
STATE_TOK_HI = max(t for pair in STATE_PAIR_IDS for t in pair) + 1
assert (STATE_TOK_LO, STATE_TOK_HI) == (6, 22)


def drop_state_tokens_to_pad(
    tok_in: torch.Tensor,
    p_tok_drop: float,
    drop_gen: torch.Generator | None = None,
) -> torch.Tensor:
    """Replace teacher-forced st_X_a/st_X_b tokens in decoder input with PAD with prob p_tok_drop."""
    p = float(p_tok_drop)
    if p <= 0.0:
        return tok_in
    is_state = (tok_in >= STATE_TOK_LO) & (tok_in < STATE_TOK_HI)
    if not bool(is_state.any().item()):
        return tok_in
    if drop_gen is not None:
        rnd = torch.rand(tok_in.shape, generator=drop_gen, dtype=torch.float32).to(tok_in.device)
    else:
        rnd = torch.rand(tok_in.shape, device=tok_in.device, dtype=torch.float32)
    return torch.where(is_state & (rnd < p), torch.full_like(tok_in, PAD), tok_in)


class PrefixARDecoder6b(PrefixARDecoder):
    """Stage 6a PrefixARDecoder (use_fsq=False) with configurable sg valve and teacher-forced state-token dropout."""

    def __init__(self, detach_prefix: bool) -> None:
        super().__init__(use_fsq=False)
        self.detach_prefix = bool(detach_prefix)

    def encode_prefix(self, m: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        if self.detach_prefix:
            mz = torch.cat([m.detach(), z.detach()], dim=-1)
        else:
            mz = torch.cat([m, z], dim=-1)
        pref = self.w_pref(mz).view(mz.shape[0], self.p_prefix, self.d_dec)
        return self.ln_pref(pref)

    def forward_outcome(
        self,
        m: torch.Tensor,
        z: torch.Tensor,
        tgt_tokens: torch.Tensor,
        p_tok_drop: float = 0.0,
        drop_gen: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Teacher-forced logits [B, 8, V] for [MODE_OUTCOME], with optional st_X_a/b input dropout."""
        mem = self.encode_prefix(m, z)
        b = m.shape[0]
        mode_vec = self.mode_emb(torch.full((b, 1), MODE_OUTCOME, dtype=torch.long, device=m.device))
        tok_in_ids = tgt_tokens[:, :-1]
        if self.training and p_tok_drop > 0.0:
            tok_in_ids = drop_state_tokens_to_pad(tok_in_ids, p_tok_drop=p_tok_drop, drop_gen=drop_gen)
        tok_in = self.tok_emb(tok_in_ids)
        inp = torch.cat([mode_vec, tok_in], dim=1)
        return self._decode_hidden(inp, mem)

    def forward_invert(
        self,
        m: torch.Tensor,
        q: torch.Tensor,
        cue_tokens: torch.Tensor,
        tgt_tokens: torch.Tensor,
        p_tok_drop: float = 0.0,
        drop_gen: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Teacher-forced logits [B, 9, V] for [MODE_INVERT], with optional st_X_a/b input dropout."""
        mem = self.encode_prefix(m, q)
        b = m.shape[0]
        mode_vec = self.mode_emb(torch.full((b, 1), MODE_INVERT, dtype=torch.long, device=m.device))
        cue_vec = self.tok_emb(cue_tokens)
        tok_in_ids = tgt_tokens[:, :-1]
        if self.training and p_tok_drop > 0.0:
            tok_in_ids = drop_state_tokens_to_pad(tok_in_ids, p_tok_drop=p_tok_drop, drop_gen=drop_gen)
        tok_in = self.tok_emb(tok_in_ids)
        inp = torch.cat([mode_vec, cue_vec, tok_in], dim=1)
        logits_all = self._decode_hidden(inp, mem)
        return logits_all[:, 2:, :]


def train_joint_prefix_ar(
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
    p_tok_drop: float = 0.0,
    beta_sc: float = 0.5,
    beta_b: float = 0.2,
    beta_m_reg: float = 0.001,
    beta_obs: float = 1.0,
) -> tuple[AffineStableRLSModel, PrefixARDecoder6b, dict[str, Any]]:
    """Train Stage 4a ObsFiltered core jointly (NO sg) with PrefixARDecoder6b(detach_prefix=False)."""
    seed_torch(seed)
    dev = get_device()
    core = AffineStableRLSModel(vocab_size=vocab_size, arm="obs_filtered", n_train_entities=24).to(dev)
    assert_param_band(core.param_breakdown(), "6b-Joint-PrefixAR-core")
    decoder = PrefixARDecoder6b(detach_prefix=False).to(dev)
    assert_dec_param_band(decoder.param_breakdown(), "6b-Joint-PrefixAR-dec")

    lookup = build_outcome_lookup(dev)
    seq_all = torch.cat([p1_tok_gpu, p2_tok_gpu], dim=0)
    tgt_all = torch.cat([p1_tgt_gpu, p2_tgt_gpu], dim=0)
    ent_all = torch.cat([ent_local_gpu, ent_local_gpu], dim=0)
    n = seq_all.shape[0]

    params = list(core.parameters()) + list(decoder.parameters())
    opt = torch.optim.Adam(params, lr=float(lr))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=int(epochs), eta_min=float(lr_min))
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 961)
    drop_gen = torch.Generator(device="cpu").manual_seed(int(seed) + 965)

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
            l_core = (
                ce_m
                + float(beta_b) * ce_b
                + float(beta_sc) * sc_mse
                + float(beta_m_reg) * reg_m
                + float(beta_obs) * ce_obs
            )

            # Joint PrefixAR decoder losses (NO sg: gradients flow through C_t into m, z, q)
            bs, t_len, _ = z_hat.shape
            m_flat = m_e.unsqueeze(1).expand(bs, t_len, D_MU).reshape(bs * t_len, D_MU)
            z_flat = z_hat.reshape(bs * t_len, D_SIGMA)
            q_flat = o_seq.reshape(bs * t_len, D_SIGMA)

            out_tgt = build_outcome_targets(yb, lookup).reshape(bs * t_len, OUTCOME_TARGET_LEN)
            out_lg = decoder.forward_outcome(
                m_flat, z_flat, out_tgt, p_tok_drop=float(p_tok_drop), drop_gen=drop_gen
            )
            l_out = nn.functional.cross_entropy(out_lg.reshape(-1, DEC_VOCAB_SIZE), out_tgt.reshape(-1))

            cue, inv_tgt = build_invert_cue_and_targets(xb)
            cue_flat = cue.reshape(bs * t_len, INVERT_CUE_LEN)
            inv_tgt_flat = inv_tgt.reshape(bs * t_len, INVERT_TARGET_LEN)
            inv_lg = decoder.forward_invert(
                m_flat, q_flat, cue_flat, inv_tgt_flat, p_tok_drop=float(p_tok_drop), drop_gen=drop_gen
            )
            l_inv = nn.functional.cross_entropy(inv_lg.reshape(-1, DEC_VOCAB_SIZE), inv_tgt_flat.reshape(-1))

            l_dec = 0.5 * (l_out + l_inv)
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
        "lambda_dec": float(lambda_dec),
        "p_tok_drop": float(p_tok_drop),
        "wall_clock_s": float(time.perf_counter() - t0),
    }
