"""Model & training loop for Stage 4c Nonlinear MLP_out Readout Fix."""

from __future__ import annotations

import time
from typing import Any, Literal

import numpy as np
import torch
from torch import nn

from imm_latent_physics_world.world import N_STATES
from imm_stage4a_rls.model import (
    D_SIGMA,
    AffineStableRLSModel,
    Trunk,
    _init_named,
    assert_param_band,
    get_device,
    seed_torch,
)

Arm4cName = Literal["mlp_out", "mlp_out_nuc"]

FF_SIG_4C = 144
MLP_HIDDEN_4C = 64


class MLPReadoutStableRLSModel(AffineStableRLSModel):
    """Affine-in-m StableMatrix RLS with shared nonlinear MLP_out readout and ff_sig=144."""

    def __init__(
        self,
        vocab_size: int,
        n_train_entities: int = 24,
        ff_sig: int = FF_SIG_4C,
        mlp_hidden: int = MLP_HIDDEN_4C,
    ) -> None:
        super().__init__(vocab_size=vocab_size, arm="obs_filtered", n_train_entities=n_train_entities)
        self.sigma_trunk = Trunk(ff=int(ff_sig))
        _init_named(self)
        self.readout = nn.Sequential(
            nn.Linear(D_SIGMA, int(mlp_hidden)),
            nn.GELU(),
            nn.Linear(int(mlp_hidden), N_STATES),
        )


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


def train_stage4c_model(
    vocab_size: int,
    arm: Arm4cName,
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
    lambda_nuc: float = 0.0,
    nuc_warmup_epochs: int = 15,
    ff_sig: int = FF_SIG_4C,
    mlp_hidden: int = MLP_HIDDEN_4C,
) -> tuple[MLPReadoutStableRLSModel, dict[str, Any]]:
    """Train Stage 4c ObsFiltered + shared MLP_out readout without any trait/rank oracle."""
    seed_torch(seed)
    dev = get_device()
    model = MLPReadoutStableRLSModel(
        vocab_size=vocab_size,
        n_train_entities=24,
        ff_sig=ff_sig,
        mlp_hidden=mlp_hidden,
    ).to(dev)
    pinfo = model.param_breakdown()
    assert_param_band(pinfo, f"4c-{arm}")
    assert model.w_phi.in_features == 16, f"Expected d_mu=16, got {model.w_phi.in_features}"

    seq_all = torch.cat([p1_tok_gpu, p2_tok_gpu], dim=0)
    tgt_all = torch.cat([p1_tgt_gpu, p2_tgt_gpu], dim=0)
    ent_all = torch.cat([ent_local_gpu, ent_local_gpu], dim=0)
    n = seq_all.shape[0]

    opt = torch.optim.Adam(model.parameters(), lr=float(lr))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=int(epochs), eta_min=float(lr_min))
    gen_offset = 941 if arm == "mlp_out" else 942
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + gen_offset)

    t0 = time.perf_counter()
    loss_first = 0.0
    loss_last = 0.0
    for ep in range(int(epochs)):
        model.train()
        ramp = min(1.0, (ep + 1) / float(nuc_warmup_epochs)) if int(nuc_warmup_epochs) > 0 else 1.0
        nuc_w = float(lambda_nuc) * ramp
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
            m_e = model.train_entity_bank(eb)

            z_hat, logits_m = model.predict_from_m(b_seq, B_seq, m_e)
            logits_b = model.readout(b_seq)

            ce_m = nn.functional.cross_entropy(logits_m.reshape(-1, N_STATES), yb.reshape(-1))
            ce_b = nn.functional.cross_entropy(logits_b.reshape(-1, N_STATES), yb.reshape(-1))
            sc_mse = nn.functional.mse_loss(z_hat[:, :-1, :], o_seq[:, 1:, :].detach())
            reg_m = (m_e ** 2).mean()
            obs_logits = model.readout(o_seq[:, 1:, :])
            ce_obs = nn.functional.cross_entropy(obs_logits.reshape(-1, N_STATES), yb[:, :-1].reshape(-1))

            loss = (
                ce_m
                + float(beta_b) * ce_b
                + float(beta_sc) * sc_mse
                + float(beta_m_reg) * reg_m
                + float(beta_obs) * ce_obs
            )
            if nuc_w > 0.0:
                nuc = nuc_w * (
                    torch.linalg.svdvals(model.train_entity_bank.weight).sum()
                    + torch.linalg.svdvals(model.w_phi.weight).sum()
                )
                loss = loss + nuc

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
