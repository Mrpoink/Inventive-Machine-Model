"""Training & spectral-rank diagnostics for Stage 4b Compositional Readout Fix."""

from __future__ import annotations

import time
from typing import Any, Literal

import numpy as np
import torch
from torch import nn

from imm_latent_physics_world.world import N_STATES
from imm_stage4a_rls.model import (
    AffineStableRLSModel,
    assert_param_band,
    get_device,
    seed_torch,
)

Arm4bName = Literal["nuc_norm", "nuc_drop"]


def spectral_rank_report(mat: np.ndarray) -> dict[str, Any]:
    """Effective rank exp(H(p)) and top-8 singular values of weight matrix mat."""
    sv = np.linalg.svd(np.asarray(mat, dtype=np.float64), compute_uv=False)
    total = float(sv.sum())
    if total <= 1e-12:
        eff_rank = 0.0
    else:
        p = sv / total
        p = p[p > 1e-12]
        eff_rank = float(np.exp(-np.sum(p * np.log(p))))
    top8 = [float(x) for x in sv[:8]]
    return {
        "eff_rank": eff_rank,
        "nuclear_norm": total,
        "top8_sv": top8,
    }


def train_stage4b_model(
    vocab_size: int,
    arm: Arm4bName,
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
    beta_sc: float = 0.5,
    beta_b: float = 0.2,
    beta_m_reg: float = 0.001,
    beta_obs: float = 1.0,
    lambda_nuc: float = 0.0003,
    nuc_warmup_epochs: int = 15,
    dropout_p: float = 0.2,
    l1_m: float = 0.01,
) -> tuple[AffineStableRLSModel, dict[str, Any]]:
    """Train regularized 4a-Stable-RLS-ObsFiltered without any trait/rank oracle."""
    seed_torch(seed)
    dev = get_device()
    model = AffineStableRLSModel(vocab_size=vocab_size, arm="obs_filtered", n_train_entities=24).to(dev)
    pinfo = model.param_breakdown()
    assert_param_band(pinfo, f"4b-{arm}")
    assert model.w_phi.in_features == 16, f"Expected d_mu=16, got {model.w_phi.in_features}"

    seq_all = torch.cat([p1_tok_gpu, p2_tok_gpu], dim=0)
    tgt_all = torch.cat([p1_tgt_gpu, p2_tgt_gpu], dim=0)
    ent_all = torch.cat([ent_local_gpu, ent_local_gpu], dim=0)
    n = seq_all.shape[0]

    opt = torch.optim.Adam(model.parameters(), lr=float(lr))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=int(epochs), eta_min=float(lr_min))
    gen_offset = 931 if arm == "nuc_norm" else 932
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + gen_offset)

    t0 = time.perf_counter()
    loss_first = 0.0
    loss_last = 0.0
    for ep in range(int(epochs)):
        model.train()
        ramp = min(1.0, (ep + 1) / float(nuc_warmup_epochs)) if int(nuc_warmup_epochs) > 0 else 1.0
        nuc_w = float(lambda_nuc) * ramp
        l1_w = float(l1_m) * ramp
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
            m_e_raw = model.train_entity_bank(eb)
            if arm == "nuc_drop":
                m_e = nn.functional.dropout(m_e_raw, p=float(dropout_p), training=True)
            else:
                m_e = m_e_raw

            z_hat, logits_m = model.predict_from_m(b_seq, B_seq, m_e)
            logits_b = model.readout(b_seq)

            ce_m = nn.functional.cross_entropy(logits_m.reshape(-1, N_STATES), yb.reshape(-1))
            ce_b = nn.functional.cross_entropy(logits_b.reshape(-1, N_STATES), yb.reshape(-1))
            sc_mse = nn.functional.mse_loss(z_hat[:, :-1, :], o_seq[:, 1:, :].detach())
            reg_m = (m_e_raw ** 2).mean()
            obs_logits = model.readout(o_seq[:, 1:, :])
            ce_obs = nn.functional.cross_entropy(obs_logits.reshape(-1, N_STATES), yb[:, :-1].reshape(-1))

            nuc = nuc_w * (
                torch.linalg.svdvals(model.train_entity_bank.weight).sum()
                + torch.linalg.svdvals(model.w_phi.weight).sum()
            )
            loss = (
                ce_m
                + float(beta_b) * ce_b
                + float(beta_sc) * sc_mse
                + float(beta_m_reg) * reg_m
                + float(beta_obs) * ce_obs
                + nuc
            )
            if arm == "nuc_drop":
                loss = loss + l1_w * model.train_entity_bank.weight.abs().mean()

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_loss += float(loss.item())
            nb += 1
        sched.step()
        if ep == 0:
            loss_first = ep_loss / max(nb, 1)
        loss_last = ep_loss / max(nb, 1)

    with torch.no_grad():
        m_spec = spectral_rank_report(model.train_entity_bank.weight.detach().cpu().numpy())
        phi_spec = spectral_rank_report(model.w_phi.weight.detach().cpu().numpy())

    return model, {
        "loss_first": float(loss_first),
        "loss_last": float(loss_last),
        "wall_clock_s": float(time.perf_counter() - t0),
        "m_train_spectrum": m_spec,
        "w_phi_spectrum": phi_spec,
    }
