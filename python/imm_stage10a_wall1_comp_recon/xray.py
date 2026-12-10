"""Mechanistic X-Ray diagnostics for Stage 10a (strictly isolated from test predictions)."""

from __future__ import annotations

import itertools
import math
from typing import Any

import numpy as np
import torch

from imm_latent_physics_world.world import ALL_COMBOS, N_TRAITS
from imm_stage10a_wall1_comp_recon.models import (
    MultOpDisentangledModel,
    MultOpUnconstrainedModel,
    ObsRLSAdditiveModel,
)
from imm_stage10a_wall1_comp_recon.protocols import compute_proto_a_slices
from imm_stage10a_wall1_comp_recon.stats_utils import bayescal_dir_logits, nll_acc_from_logits


def _walsh_hadamard_16(m_by_combo: dict[tuple[int, int, int, int], np.ndarray]) -> dict[str, float]:
    """Exact 16-term Walsh-Hadamard decomposition of m*(z) over z in {-1, +1}^4."""
    assert len(m_by_combo) == 16, f"Expected all 16 combos, got {len(m_by_combo)}"
    d_m = next(iter(m_by_combo.values())).shape[0]
    zs = np.array(ALL_COMBOS, dtype=np.float64)  # [16, 4] in {0, 1}
    signs = 2.0 * zs - 1.0  # [16, 4] in {-1, +1}
    m_mat = np.stack([m_by_combo[c] for c in ALL_COMBOS], axis=0)  # [16, d_m]

    e_deg = {0: 0.0, 1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0}
    for mask in itertools.product((0, 1), repeat=N_TRAITS):
        deg = sum(mask)
        chi = np.ones((16,), dtype=np.float64)
        for bit_idx, include in enumerate(mask):
            if include:
                chi = chi * signs[:, bit_idx]
        w_s = (chi[:, None] * m_mat).mean(axis=0)  # [d_m]
        e_deg[deg] += float((w_s * w_s).sum())

    e_nonconst = max(e_deg[1] + e_deg[2] + e_deg[3] + e_deg[4], 1e-12)
    return {
        "wh_deg1_linear_frac": float(e_deg[1] / e_nonconst),
        "wh_deg2_pairwise_frac": float(e_deg[2] / e_nonconst),
        "wh_deg34_higher_frac": float((e_deg[3] + e_deg[4]) / e_nonconst),
        "wh_nonconst_energy": float(e_nonconst),
        "wh_const_energy": float(e_deg[0]),
        "d_m": int(d_m),
    }


def _commutator_ratio(q_stages: torch.Tensor) -> float:
    """Mean normalized commutator ||[Q_i, Q_j]||_F / (||Q_i||_F ||Q_j||_F) across i < j."""
    k = q_stages.shape[0]
    ratios = []
    with torch.no_grad():
        norms = [float(torch.linalg.norm(q_stages[i], ord="fro").item()) for i in range(k)]
        for i in range(k):
            for j in range(i + 1, k):
                comm = q_stages[i] @ q_stages[j] - q_stages[j] @ q_stages[i]
                cn = float(torch.linalg.norm(comm, ord="fro").item())
                ratios.append(cn / max(norms[i] * norms[j], 1e-12))
    return float(sum(ratios) / max(len(ratios), 1))


def _effective_rank(feats: torch.Tensor) -> float:
    """Roy-Vetterli spectral entropy effective rank of [N, D] representations."""
    x = feats - feats.mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(x)
    s = s[s > 1e-12]
    if s.numel() == 0:
        return 0.0
    p = s / s.sum()
    ent = -(p * torch.log(p)).sum()
    return float(torch.exp(ent).item())


def _snr_over_labels(feats: np.ndarray, labels: np.ndarray) -> float:
    """Between-class variance / within-class variance across discrete labels."""
    mu_all = feats.mean(axis=0, keepdims=True)
    between = 0.0
    within = 0.0
    n_tot = float(feats.shape[0])
    for c in np.unique(labels):
        sub = feats[labels == c]
        if sub.shape[0] == 0:
            continue
        mu_c = sub.mean(axis=0, keepdims=True)
        between += (sub.shape[0] / n_tot) * float(((mu_c - mu_all) ** 2).sum())
        within += (sub.shape[0] / n_tot) * float(((sub - mu_c) ** 2).sum(axis=1).mean())
    return float(between / max(within, 1e-9))


@torch.no_grad()
def xray_oracle_m_ceiling(
    dis_model: MultOpDisentangledModel,
    bundle: Any,
    eval_splits: dict[str, dict[str, Any]],
    cal_dis: dict[str, Any],
    gates: dict[str, Any],
) -> dict[str, Any]:
    """Strictly diagnostic X-Ray: oracle linear trait->m ceiling vs S=1 vs S=4 GN on Held-NovelCombo."""
    dis_model.eval()
    gamma = float(cal_dis["gamma"])
    t_val = float(cal_dis["t_val"])
    kappa = float(cal_dis["kappa"])

    # Fit diagnostic Ridge map z_train -> m_train_inferred ONLY from TRAIN_COMBOS
    seen_sp = eval_splits["seen"]
    out_seen = dis_model.infer_stream(
        seen_sp["stream_tokens"],
        seen_sp["reset_mask"],
        gamma=gamma,
        damping=float(gates["gn_damping"]),
        n_iters=int(gates["gn_iters"]),
        n_starts=int(gates["gn_starts"]),
    )
    m_seen_p1 = out_seen["m_traj"][:, 8, :].cpu().numpy()  # m* inferred from Session 1 before p2_t0
    z_seen = bundle.test_seen.traits.astype(np.float64)
    x_tr = np.concatenate([2.0 * z_seen - 1.0, np.ones((z_seen.shape[0], 1), dtype=np.float64)], axis=1)
    reg = 1e-2 * np.eye(x_tr.shape[1], dtype=np.float64)
    reg[-1, -1] = 0.0
    w_z2m = np.linalg.solve(x_tr.T @ x_tr + reg, x_tr.T @ m_seen_p1)  # [5, 6]

    # Oracle diagnostic prediction on Held-NovelCombo (never feeds into test predictions!)
    hn_sp = eval_splits["held_novel"]
    z_hn = bundle.test_held_novel.traits.astype(np.float64)
    x_hn = np.concatenate([2.0 * z_hn - 1.0, np.ones((z_hn.shape[0], 1), dtype=np.float64)], axis=1)
    m_oracle = torch.tensor(x_hn @ w_z2m, device=hn_sp["stream_tokens"].device, dtype=torch.float32)

    _, _, v0, alpha_seq, q_stages = dis_model.encode_stream_features(hn_sp["stream_tokens"])
    v_oracle, _ = dis_model.apply_stages_and_jacobian(v0, alpha_seq, m_oracle, q_stages)
    l_oracle = dis_model.readout(v_oracle).cpu().numpy()
    sl_oracle = compute_proto_a_slices(l_oracle, hn_sp["p1_targets"], hn_sp["p2_targets"])

    # Single-start (S=1) vs Multi-start (S=4) on Held-NovelCombo
    out_s1 = dis_model.infer_stream(
        hn_sp["stream_tokens"], hn_sp["reset_mask"],
        gamma=gamma, damping=float(gates["gn_damping"]), n_iters=int(gates["gn_iters"]), n_starts=1,
    )
    l_s1 = bayescal_dir_logits(out_s1["logits"].cpu().numpy(), t_val, kappa, out_s1["dir_var"].cpu().numpy())
    sl_s1 = compute_proto_a_slices(l_s1, hn_sp["p1_targets"], hn_sp["p2_targets"])

    out_s4 = dis_model.infer_stream(
        hn_sp["stream_tokens"], hn_sp["reset_mask"],
        gamma=gamma, damping=float(gates["gn_damping"]), n_iters=int(gates["gn_iters"]), n_starts=int(gates["gn_starts"]),
    )
    l_s4 = bayescal_dir_logits(out_s4["logits"].cpu().numpy(), t_val, kappa, out_s4["dir_var"].cpu().numpy())
    sl_s4 = compute_proto_a_slices(l_s4, hn_sp["p1_targets"], hn_sp["p2_targets"])

    return {
        "oracle_m_ceiling_acc": sl_oracle["p2_all"]["acc"],
        "oracle_m_ceiling_p2_t0": sl_oracle["p2_t0"]["acc"],
        "single_start_gn_acc": sl_s1["p2_all"]["acc"],
        "single_start_gn_p2_t0": sl_s1["p2_t0"]["acc"],
        "multistart_gn_acc": sl_s4["p2_all"]["acc"],
        "multistart_gn_p2_t0": sl_s4["p2_t0"]["acc"],
    }


@torch.no_grad()
def compute_xray_diagnostics(
    proto_a_out: dict[str, Any],
    proto_b_out: dict[str, Any],
    bundle: Any,
    gates: dict[str, Any],
) -> dict[str, Any]:
    """Compute all required Stage 10a Mechanistic X-Ray diagnostics."""
    models = proto_a_out["models"]
    eval_splits = proto_a_out["eval_splits"]
    cal = proto_a_out["calibration"]

    rls_model: ObsRLSAdditiveModel = models["rls_model"]
    unc_model: MultOpUnconstrainedModel = models["unc_model"]
    dis_model: MultOpDisentangledModel = models["dis_model"]

    # 1. Oracle ceiling vs S=1 vs S=4
    ceiling_stats = xray_oracle_m_ceiling(
        dis_model, bundle, eval_splits, cal["10a-MultOp-Disentangled"], gates
    )

    # 2. Exact 16-term Walsh-Hadamard decomposition of m*(z) across Additive, Unconstrained, Disentangled
    wh_decomp: dict[str, Any] = {}
    for name, mod, kw in (
        ("10a-ObsRLS-Additive", rls_model, {}),
        ("10a-MultOp-Unconstrained", unc_model, {"damping": float(gates["gn_damping"]), "n_iters": int(gates["gn_iters"])}),
        ("10a-MultOp-Disentangled", dis_model, {"damping": float(gates["gn_damping"]), "n_iters": int(gates["gn_iters"]), "n_starts": int(gates["gn_starts"])}),
    ):
        g_star = float(cal[name]["gamma"])
        combo_buckets: dict[tuple[int, int, int, int], list[np.ndarray]] = {c: [] for c in ALL_COMBOS}
        for sp_key, traits_arr in (
            ("seen", bundle.test_seen.traits),
            ("held_seen", bundle.test_held_seen.traits),
            ("held_novel", bundle.test_held_novel.traits),
        ):
            sp = eval_splits[sp_key]
            out_m = mod.infer_stream(sp["stream_tokens"], sp["reset_mask"], gamma=g_star, **kw)
            m_p1 = out_m["m_traj"][:, 8, :].cpu().numpy()  # Session-1 inferred m*
            for bi in range(m_p1.shape[0]):
                c = tuple(int(x) for x in traits_arr[bi])
                combo_buckets[c].append(m_p1[bi])
        m_by_combo = {c: np.stack(v, axis=0).mean(axis=0) for c, v in combo_buckets.items()}
        wh_decomp[name] = _walsh_hadamard_16(m_by_combo)

    # 3. Commutator ratio, Jacobian condition number, Nullspace energy frac, E_obs erank & SNR
    hn_sp = eval_splits["held_novel"]
    out_dis = dis_model.infer_stream(
        hn_sp["stream_tokens"], hn_sp["reset_mask"],
        gamma=float(cal["10a-MultOp-Disentangled"]["gamma"]),
        damping=float(gates["gn_damping"]), n_iters=int(gates["gn_iters"]), n_starts=int(gates["gn_starts"]),
    )
    out_unc = unc_model.infer_stream(
        hn_sp["stream_tokens"], hn_sp["reset_mask"],
        gamma=float(cal["10a-MultOp-Unconstrained"]["gamma"]),
        damping=float(gates["gn_damping"]), n_iters=int(gates["gn_iters"]),
    )

    comm_dis = _commutator_ratio(out_dis["q_stages"])
    comm_unc = _commutator_ratio(out_unc["q_stages"])

    # Session-1 Jacobian geometry at m* on held_novel
    m_p1_dis = out_dis["m_traj"][:, 8, :]  # [N, 6]
    _, j_p1 = dis_model.apply_stages_and_jacobian(
        out_dis["v0"][:, :6], out_dis["alpha_seq"][:, :6], m_p1_dis, out_dis["q_stages"]
    )  # [N, 6, 32, 6]
    j_flat = j_p1.reshape(j_p1.shape[0], -1, dis_model.k_stages)  # [N, 192, 6]
    u_svd, s_svd, vt_svd = torch.linalg.svd(j_flat, full_matrices=False)
    del u_svd
    s_max = s_svd[:, 0]
    s_min = s_svd[:, -1].clamp_min(1e-8)
    jac_cond = float(torch.median(s_max / s_min).item())

    null_mask = s_svd < (0.05 * s_max.unsqueeze(-1))  # [N, 6]
    m_proj = torch.einsum("nkd,nd->nk", vt_svd, m_p1_dis)  # [N, 6]
    m_norm2 = (m_p1_dis * m_p1_dis).sum(dim=-1).clamp_min(1e-12)
    null_e = ((m_proj * m_proj) * null_mask.to(m_proj.dtype)).sum(dim=-1) / m_norm2
    nullspace_energy_frac = float(null_e.mean().item())

    # E_obs erank & state-vs-syntax SNR on held_novel physics clauses (0..5, 8..13)
    v_phys = torch.cat([out_dis["v_seq"][:, :6], out_dis["v_seq"][:, 8:14]], dim=1).reshape(-1, 32)
    u_phys = torch.cat([out_dis["u_seq"][:, :6], out_dis["u_seq"][:, 8:14]], dim=1).reshape(-1, 32)
    s_labels = np.concatenate([bundle.test_held_novel.p1_states, bundle.test_held_novel.p2_states], axis=1).reshape(-1)
    a_labels = np.concatenate([bundle.test_held_novel.p1_actions, bundle.test_held_novel.p2_actions], axis=1).reshape(-1)

    eobs_erank = _effective_rank(v_phys)
    eobs_snr = _snr_over_labels(v_phys.cpu().numpy(), s_labels)
    eact_snr = _snr_over_labels(u_phys.cpu().numpy(), a_labels)

    return {
        **ceiling_stats,
        "walsh_hadamard": wh_decomp,
        "commutator_ratio": comm_dis,
        "commutator_ratio_unconstrained": comm_unc,
        "jac_cond_number": jac_cond,
        "nullspace_energy_frac": nullspace_energy_frac,
        "eobs_erank": eobs_erank,
        "eobs_snr_state_over_syntax": eobs_snr,
        "eact_snr_act_over_syntax": eact_snr,
        "transitive_transfer_gain": float(proto_b_out["transitive_transfer_gain"]),
        "core_physics_bleed": float(proto_b_out["core_physics_bleed"]),
    }
