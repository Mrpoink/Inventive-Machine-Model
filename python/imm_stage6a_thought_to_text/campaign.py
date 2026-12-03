"""Plumbing, causality/determinism checks, 10-seed pooling, Wilcoxon, and judge for Stage 6a."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from imm_latent_physics_world.world import (
    N_STATES,
    PAD,
    TOK_SEP,
    UNK_ENT,
    VOCAB,
    VOCAB_SIZE,
    assert_world_sha,
    build_dataset,
)
from imm_stage4a_rls.campaign import _bundle_to_gpu, exact_wilcoxon_two_sided
from imm_stage4a_rls.model import (
    D_MU,
    D_SIGMA,
    AffineStableRLSModel,
    _solve_ridge,
    assert_param_band,
    auroc,
    compute_split_slices,
    device_report,
    fit_trait_probe_and_eval,
    get_device,
    infer_rls_episode_pair,
    seed_torch,
    train_rls_model,
    tune_on_validation,
)
from imm_stage6a_thought_to_text.model import (
    DEC_VOCAB_SIZE,
    EOS_ID,
    INVERT_REM_LEN,
    INVERT_TARGET_LEN,
    MODE_INVERT,
    MODE_OUTCOME,
    OUTCOME_CLAUSE_LEN,
    OUTCOME_TARGET_LEN,
    Arm6aName,
    PosMLPDecoder,
    PrefixARDecoder,
    assert_dec_param_band,
    build_invert_cue_and_targets,
    build_outcome_lookup,
    tokens_to_eobs_input,
    train_detached_prefix_ar,
    train_joint_posmlp,
    validate_and_parse_outcome,
)

GATES_PATH = Path(__file__).resolve().parent / "gates.json"
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "public" / "data" / "stage6a_thought_to_text"
SCORECARD_PATH = REPO_ROOT / "public" / "data" / "experiment_stage6a_thought_to_text.json"
STORE_DOCS = Path(
    "/home/mrpoink/.local/state/cursor/agent-stores/cursor_agent_stores/"
    "bc-2f2b707f-b5e4-489f-9f8c-a4db0006b184/files/docs"
)


def load_gates() -> dict[str, Any]:
    return json.loads(GATES_PATH.read_text())


def gate_sha256() -> str:
    return hashlib.sha256(GATES_PATH.read_bytes()).hexdigest()


def _format_tokens(tok_ids: list[int] | np.ndarray) -> str:
    parts = []
    for tid in tok_ids:
        t = int(tid)
        if t == EOS_ID:
            parts.append("<EOS>")
            break
        parts.append(VOCAB[t] if 0 <= t < len(VOCAB) else f"<UNK:{t}>")
    return " ".join(parts)


@torch.no_grad()
def infer_rls_thoughts_persistent(
    model: AffineStableRLSModel,
    p1_x: torch.Tensor,
    p2_x: torch.Tensor,
    gamma: float,
    mdl_lambda: float,
    perm_p1: tuple[int, ...] = (0, 1, 2, 3, 4),
) -> dict[str, Any]:
    """Exact Stage 4a causal RLS rollout returning logits AND intermediate thought vectors (m_t, z_t, q_t)."""
    _, b1, B1, o1, a1, al1 = model.affine_rollout(p1_x)
    _, b2, B2, o2, a2, al2 = model.affine_rollout(p2_x)

    n, t_steps, _ = b1.shape
    dev = p1_x.device
    dtype = b1.dtype

    r1 = o1[:, 1:, :] - b1[:, :-1, :]
    r2 = o2[:, 1:, :] - b2[:, :-1, :]

    btB1 = torch.matmul(B1[:, :-1].transpose(-1, -2), B1[:, :-1])
    btr1 = torch.matmul(B1[:, :-1].transpose(-1, -2), r1.unsqueeze(-1)).squeeze(-1)
    btB2 = torch.matmul(B2[:, :-1].transpose(-1, -2), B2[:, :-1])
    btr2 = torch.matmul(B2[:, :-1].transpose(-1, -2), r2.unsqueeze(-1)).squeeze(-1)

    s_obs1 = model.readout(o1[:, 1:, :]).argmax(dim=-1)
    p_null1 = torch.log_softmax(model.readout(b1[:, :-1, :]), dim=-1)

    G_ep = torch.zeros(n, D_MU, D_MU, device=dev, dtype=dtype)
    u_ep = torch.zeros(n, D_MU, device=dev, dtype=dtype)
    m1_list = []
    z1_list = []
    logits1_ep = []
    delta_mdl_nll = torch.zeros(n, device=dev, dtype=dtype)
    delta_mdl_res = torch.zeros(n, device=dev, dtype=dtype)

    for t in range(t_steps):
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

        if 1 <= t <= t_steps - 2:
            r_pred = torch.bmm(B1[:, t], m_t.unsqueeze(-1)).squeeze(-1)
            err_null = (r1[:, t] ** 2).sum(dim=-1)
            err_rls = ((r1[:, t] - r_pred) ** 2).sum(dim=-1)
            delta_mdl_res = delta_mdl_res + (err_null - err_rls)

            lp_rls = torch.log_softmax(lg_t, dim=-1)
            tgt_proxy = s_obs1[:, t].unsqueeze(-1)
            nll_null_t = -p_null1[:, t].gather(-1, tgt_proxy).squeeze(-1)
            nll_rls_t = -lp_rls.gather(-1, tgt_proxy).squeeze(-1)
            delta_mdl_nll = delta_mdl_nll + (nll_null_t - nll_rls_t)

    # Order-permuted accumulation of Para 1 transitions (equal to G_ep, u_ep up to addition order)
    if tuple(perm_p1) == (0, 1, 2, 3, 4):
        G_p1, u_p1 = G_ep, u_ep
    else:
        G_p1 = torch.zeros(n, D_MU, D_MU, device=dev, dtype=dtype)
        u_p1 = torch.zeros(n, D_MU, device=dev, dtype=dtype)
        for j in perm_p1:
            G_p1 = G_p1 + btB1[:, int(j)]
            u_p1 = u_p1 + btr1[:, int(j)]

    m_p1_star = m1_list[-1] if tuple(perm_p1) == (0, 1, 2, 3, 4) else _solve_ridge(G_p1, u_p1, gamma)
    born = delta_mdl_nll > float(mdl_lambda)
    born_f = born.to(dtype=dtype).view(n, 1, 1)
    G_persist_base = G_p1 * born_f
    u_persist_base = u_p1 * born.to(dtype=dtype).view(n, 1)

    G2_ep = torch.zeros(n, D_MU, D_MU, device=dev, dtype=dtype)
    u2_ep = torch.zeros(n, D_MU, device=dev, dtype=dtype)
    G2_per = G_persist_base.clone()
    u2_per = u_persist_base.clone()

    logits2_ep, logits2_per = [], []
    m2_per_list, z2_per_list = [], []
    for t in range(t_steps):
        if t > 0:
            G2_ep = G2_ep + btB2[:, t - 1]
            u2_ep = u2_ep + btr2[:, t - 1]
            G2_per = G2_per + btB2[:, t - 1]
            u2_per = u2_per + btr2[:, t - 1]
        m2_e = torch.zeros(n, D_MU, device=dev, dtype=dtype) if t == 0 else _solve_ridge(G2_ep, u2_ep, gamma)
        m2_p = _solve_ridge(G2_per, u2_per, gamma) * born.to(dtype=dtype).view(n, 1) if t == 0 else _solve_ridge(G2_per, u2_per, gamma)
        z2_e = b2[:, t] + torch.bmm(B2[:, t], m2_e.unsqueeze(-1)).squeeze(-1)
        z2_p = b2[:, t] + torch.bmm(B2[:, t], m2_p.unsqueeze(-1)).squeeze(-1)
        m2_per_list.append(m2_p)
        z2_per_list.append(z2_p)
        logits2_ep.append(model.readout(z2_e))
        logits2_per.append(model.readout(z2_p))

    G_full_10 = G_p1 + btB2.sum(dim=1)
    u_full_10 = u_p1 + btr2.sum(dim=1)
    m_full10_star = _solve_ridge(G_full_10, u_full_10, gamma)

    logits1_off = model.readout(b1)
    logits2_off = model.readout(b2)
    l1_ep = torch.stack(logits1_ep, dim=1)
    l2_ep = torch.stack(logits2_ep, dim=1)
    l2_per = torch.stack(logits2_per, dim=1)

    return {
        "off": (logits1_off.cpu().numpy(), logits2_off.cpu().numpy()),
        "episodic": (l1_ep.cpu().numpy(), l2_ep.cpu().numpy()),
        "persistent": (l1_ep.cpu().numpy(), l2_per.cpu().numpy()),
        "m_p1": torch.stack(m1_list, dim=1),
        "z_p1": torch.stack(z1_list, dim=1),
        "q_p1": o1,
        "m_p2": torch.stack(m2_per_list, dim=1),
        "z_p2": torch.stack(z2_per_list, dim=1),
        "q_p2": o2,
        "b2": b2,
        "B2": B2,
        "m_p1_star": m_p1_star.cpu().numpy(),
        "m_p1_star_t": m_p1_star,
        "m_full10_star": m_full10_star.cpu().numpy(),
        "delta_mdl_nll": delta_mdl_nll.cpu().numpy(),
        "delta_mdl_res": delta_mdl_res.cpu().numpy(),
        "born": born.cpu().numpy(),
        "born_t": born,
        "a_cat": torch.cat([a1, a2], dim=0),
        "alpha_cat": torch.cat([al1, al2], dim=0),
    }


@torch.no_grad()
def _decode_mode_outcome(
    core: AffineStableRLSModel,
    decoder: PosMLPDecoder | PrefixARDecoder,
    arm: Arm6aName,
    m_seq: torch.Tensor,  # [N, T, D_MU]
    z_seq: torch.Tensor,  # [N, T, D_SIGMA]
    eta: float,
    beam_size: int,
) -> torch.Tensor:
    n, t_len, _ = m_seq.shape
    m_flat = m_seq.reshape(n * t_len, D_MU)
    z_flat = z_seq.reshape(n * t_len, D_SIGMA)
    if arm == "joint_posmlp":
        assert isinstance(decoder, PosMLPDecoder)
        toks = decoder.generate_greedy(m_flat, z_flat, mode=MODE_OUTCOME, gen_len=OUTCOME_TARGET_LEN)
    elif arm == "detached_prefix_ar":
        assert isinstance(decoder, PrefixARDecoder)
        toks, _ = decoder.generate_greedy(m_flat, z_flat, mode=MODE_OUTCOME, gen_len=OUTCOME_TARGET_LEN)
    else:
        assert isinstance(decoder, PrefixARDecoder)
        toks, _, _, _ = decoder.generate_beam_verified(
            core=core,
            m=m_flat,
            z=z_flat,
            z_target=z_flat,
            mode=MODE_OUTCOME,
            gen_len=OUTCOME_TARGET_LEN,
            eta=eta,
            beam_size=beam_size,
        )
    return toks.view(n, t_len, OUTCOME_TARGET_LEN)


@torch.no_grad()
def _decode_mode_invert(
    core: AffineStableRLSModel,
    decoder: PosMLPDecoder | PrefixARDecoder,
    arm: Arm6aName,
    m_seq: torch.Tensor,  # [N, T, D_MU]
    q_seq: torch.Tensor,  # [N, T, D_SIGMA]
    x_tokens: torch.Tensor,  # [N, T, MAX_LEN]
    eta: float,
    beam_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n, t_len, _ = m_seq.shape
    m_flat = m_seq.reshape(n * t_len, D_MU)
    q_flat = q_seq.reshape(n * t_len, D_SIGMA)
    cue, inv_tgt = build_invert_cue_and_targets(x_tokens)
    cue_flat = cue.reshape(n * t_len, 2)
    if arm == "joint_posmlp":
        assert isinstance(decoder, PosMLPDecoder)
        toks = decoder.generate_greedy(
            m_flat, q_flat, mode=MODE_INVERT, gen_len=INVERT_TARGET_LEN, cue_tokens=cue_flat
        )
    elif arm == "detached_prefix_ar":
        assert isinstance(decoder, PrefixARDecoder)
        toks, _ = decoder.generate_greedy(
            m_flat, q_flat, mode=MODE_INVERT, gen_len=INVERT_TARGET_LEN, cue_tokens=cue_flat
        )
    else:
        assert isinstance(decoder, PrefixARDecoder)
        toks, _, _, _ = decoder.generate_beam_verified(
            core=core,
            m=m_flat,
            z=q_flat,
            z_target=q_flat,
            mode=MODE_INVERT,
            gen_len=INVERT_TARGET_LEN,
            eta=eta,
            cue_tokens=cue_flat,
            beam_size=beam_size,
        )
    return toks.view(n, t_len, INVERT_TARGET_LEN), cue, inv_tgt


@torch.no_grad()
def _eval_outcome_metrics(
    core: AffineStableRLSModel,
    gen_toks: torch.Tensor,  # [N, T, 8]
    z_seq: torch.Tensor,  # [N, T, D_SIGMA]
    y_true: np.ndarray,  # [N, T]
) -> dict[str, dict[str, float]]:
    n, t_len, _ = gen_toks.shape
    flat_toks = gen_toks.reshape(n * t_len, OUTCOME_TARGET_LEN)
    flat_z = z_seq.reshape(n * t_len, D_SIGMA)

    eobs_inp = tokens_to_eobs_input(flat_toks, cue=None, max_clause_len=OUTCOME_CLAUSE_LEN)
    eobs_vec = core.encode_obs_raw_tokens(eobs_inp.unsqueeze(1)).squeeze(1)

    rt_l2 = ((flat_z - eobs_vec) ** 2).sum(dim=-1).view(n, t_len).cpu().numpy()
    s_thought = core.readout(flat_z).argmax(dim=-1).view(n, t_len).cpu().numpy()
    s_eobs = core.readout(eobs_vec).argmax(dim=-1).view(n, t_len).cpu().numpy()

    valid_np, parsed_np = validate_and_parse_outcome(flat_toks.cpu().numpy())
    valid_arr = valid_np.reshape(n, t_len)
    parsed_arr = parsed_np.reshape(n, t_len)

    def _slice(sl: slice | int) -> dict[str, float]:
        v = valid_arr[:, sl]
        p = parsed_arr[:, sl]
        yt = y_true[:, sl]
        st = s_thought[:, sl]
        se = s_eobs[:, sl]
        l2 = rt_l2[:, sl]
        return {
            "valid_grammar": float(v.mean()),
            "roundtrip_thought_match": float((se == st).mean()),
            "roundtrip_l2_mean": float(l2.mean()),
            "e2e_state_acc": float((v & (p == yt)).mean()),
            "e2e_eobs_state_acc": float((se == yt).mean()),
            "core_thought_acc": float((st == yt).mean()),
            "n": int(yt.size),
        }

    return {
        "p2_t0": _slice(0),
        "p2_all": _slice(slice(None)),
    }


@torch.no_grad()
def _eval_invert_metrics(
    core: AffineStableRLSModel,
    pred_toks: torch.Tensor,  # [N, T, 9]
    cue_toks: torch.Tensor,  # [N, T, 2]
    tgt_toks: torch.Tensor,  # [N, T, 9]
    q_seq: torch.Tensor,  # [N, T, D_SIGMA]
) -> dict[str, dict[str, float]]:
    n, t_len, _ = pred_toks.shape
    pred_flat = pred_toks.reshape(n * t_len, INVERT_TARGET_LEN)
    cue_flat = cue_toks.reshape(n * t_len, 2)
    q_flat = q_seq.reshape(n * t_len, D_SIGMA)

    eobs_inp = tokens_to_eobs_input(pred_flat, cue=cue_flat, max_clause_len=INVERT_REM_LEN)
    eobs_vec = core.encode_obs_raw_tokens(eobs_inp.unsqueeze(1)).squeeze(1)
    s_q = core.readout(q_flat).argmax(dim=-1).view(n, t_len).cpu().numpy()
    s_hat = core.readout(eobs_vec).argmax(dim=-1).view(n, t_len).cpu().numpy()

    p_np = pred_toks.cpu().numpy()
    t_np = tgt_toks.cpu().numpy()

    def _slice(sl: slice | int) -> dict[str, float]:
        pr = p_np[:, sl, :INVERT_REM_LEN]
        tg = t_np[:, sl, :INVERT_REM_LEN]
        pr_eos = p_np[:, sl, INVERT_REM_LEN]
        tg_eos = t_np[:, sl, INVERT_REM_LEN]
        sq = s_q[:, sl]
        sh = s_hat[:, sl]
        return {
            "tok_acc": float((pr == tg).mean()),
            "eos_acc": float((pr_eos == tg_eos).mean()),
            "exact_clause_acc": float((pr == tg).all(axis=-1).mean()),
            "roundtrip_state_match": float((sq == sh).mean()),
            "n_tokens": int(tg.size),
        }

    return {
        "p2_t0": _slice(0),
        "p2_all": _slice(slice(None)),
    }


@torch.no_grad()
def _eval_determinism(
    core: AffineStableRLSModel,
    decoder: PosMLPDecoder | PrefixARDecoder,
    arm: Arm6aName,
    sp_pack: dict[str, Any],
    gamma: float,
    mdl_lambda: float,
    eta: float,
    beam_size: int,
) -> dict[str, float]:
    """Order-permutation byte-for-byte determinism + cross-episode match on Para2 t=0."""
    out_a = infer_rls_thoughts_persistent(
        core, sp_pack["x1"], sp_pack["x2"], gamma=gamma, mdl_lambda=mdl_lambda, perm_p1=(0, 1, 2, 3, 4)
    )
    out_b = infer_rls_thoughts_persistent(
        core, sp_pack["x1"], sp_pack["x2"], gamma=gamma, mdl_lambda=mdl_lambda, perm_p1=(4, 2, 0, 3, 1)
    )

    m_a = out_a["m_p2"][:, :1, :]
    z_a = out_a["z_p2"][:, :1, :]
    m_b = out_b["m_p2"][:, :1, :]
    z_b = out_b["z_p2"][:, :1, :]

    tok_a = _decode_mode_outcome(core, decoder, arm, m_a, z_a, eta=eta, beam_size=beam_size).squeeze(1).cpu().numpy()
    tok_b = _decode_mode_outcome(core, decoder, arm, m_b, z_b, eta=eta, beam_size=beam_size).squeeze(1).cpu().numpy()
    perm_byte_match = float((tok_a == tok_b).all(axis=-1).mean())
    perm_l2_diff_m = float(torch.linalg.norm(m_a.squeeze(1) - m_b.squeeze(1), dim=-1).max().item())

    # Cross-episode match: pair distinct episodes (2k, 2k+1) of the same entity on identical Para2 t=0 query
    ent_ids = sp_pack["split"].entity_tok_ids
    b2_0 = out_a["b2"][:, 0, :]
    B2_0 = out_a["B2"][:, 0, :, :]
    m_p1_eff = out_a["m_p1_star_t"] * out_a["born_t"].to(dtype=b2_0.dtype).unsqueeze(-1)

    idx_a, idx_b = [], []
    for uid in np.unique(ent_ids):
        sel = np.where(ent_ids == uid)[0]
        for k in range(0, len(sel) - 1, 2):
            idx_a.append(int(sel[k]))
            idx_b.append(int(sel[k + 1]))

    ia = torch.tensor(idx_a, dtype=torch.long, device=b2_0.device)
    ib = torch.tensor(idx_b, dtype=torch.long, device=b2_0.device)
    q_b2 = b2_0[ia]
    q_B2 = B2_0[ia]
    m_ea = m_p1_eff[ia]
    m_eb = m_p1_eff[ib]
    z_ea = q_b2 + torch.bmm(q_B2, m_ea.unsqueeze(-1)).squeeze(-1)
    z_eb = q_b2 + torch.bmm(q_B2, m_eb.unsqueeze(-1)).squeeze(-1)

    ce_tok_a = _decode_mode_outcome(
        core, decoder, arm, m_ea.unsqueeze(1), z_ea.unsqueeze(1), eta=eta, beam_size=beam_size
    ).squeeze(1).cpu().numpy()
    ce_tok_b = _decode_mode_outcome(
        core, decoder, arm, m_eb.unsqueeze(1), z_eb.unsqueeze(1), eta=eta, beam_size=beam_size
    ).squeeze(1).cpu().numpy()

    cross_byte_match = float((ce_tok_a == ce_tok_b).all(axis=-1).mean())
    va, pa = validate_and_parse_outcome(ce_tok_a)
    vb, pb = validate_and_parse_outcome(ce_tok_b)
    cross_state_match = float((va & vb & (pa == pb)).mean())

    return {
        "perm_byte_match_p2_t0": perm_byte_match,
        "perm_l2_diff_m": perm_l2_diff_m,
        "cross_ep_byte_match_p2_t0": cross_byte_match,
        "cross_ep_state_match_p2_t0": cross_state_match,
        "n_cross_pairs": int(len(idx_a)),
    }


@torch.no_grad()
def tune_eta_on_val_seen(
    core: AffineStableRLSModel,
    decoder: PrefixARDecoder,
    val_seen_pack: dict[str, Any],
    gamma: float,
    mdl_lambda: float,
    eta_grid: list[float],
    beam_size: int,
) -> tuple[float, dict[str, Any]]:
    rls = infer_rls_thoughts_persistent(
        core, val_seen_pack["x1"], val_seen_pack["x2"], gamma=gamma, mdl_lambda=mdl_lambda
    )
    best_eta = float(eta_grid[0])
    best_score = -1e9
    best_stats: dict[str, Any] = {}
    for eta in eta_grid:
        out_toks = _decode_mode_outcome(
            core, decoder, "detached_prefix_ar_fsq_verified", rls["m_p2"], rls["z_p2"], eta=float(eta), beam_size=beam_size
        )
        om = _eval_outcome_metrics(core, out_toks, rls["z_p2"], val_seen_pack["y2"])["p2_all"]
        inv_toks, cue, inv_tgt = _decode_mode_invert(
            core,
            decoder,
            "detached_prefix_ar_fsq_verified",
            rls["m_p2"],
            rls["q_p2"],
            val_seen_pack["x2"],
            eta=float(eta),
            beam_size=beam_size,
        )
        im = _eval_invert_metrics(core, inv_toks, cue, inv_tgt, rls["q_p2"])["p2_all"]
        score = 0.5 * om["roundtrip_thought_match"] + 0.5 * om["valid_grammar"] + 0.1 * im["tok_acc"]
        if score > best_score + 1e-9:
            best_score = score
            best_eta = float(eta)
            best_stats = {
                "eta": float(eta),
                "val_outcome_grammar": om["valid_grammar"],
                "val_outcome_rt_match": om["roundtrip_thought_match"],
                "val_outcome_e2e_acc": om["e2e_state_acc"],
                "val_invert_tok_acc": im["tok_acc"],
            }
    return best_eta, best_stats


@torch.no_grad()
def _eval_arm_6a(
    core: AffineStableRLSModel,
    decoder: PosMLPDecoder | PrefixARDecoder,
    arm: Arm6aName,
    bundle: Any,
    splits: dict[str, Any],
    gates: dict[str, Any],
    cached_val_rls: tuple[float, float, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    core.eval()
    decoder.eval()
    if cached_val_rls is None:
        gamma, mdl_lam, val_info = tune_on_validation(
            model=core,
            val_seen_x1=splits["val_seen"]["x1"],
            val_seen_x2=splits["val_seen"]["x2"],
            val_seen_y1=splits["val_seen"]["y1"],
            val_seen_y2=splits["val_seen"]["y2"],
            val_noise_x1=splits["val_noise"]["x1"],
            val_noise_x2=splits["val_noise"]["x2"],
            gamma_grid=[float(g) for g in gates["gamma_grid"]],
        )
    else:
        gamma, mdl_lam, val_info = cached_val_rls[0], cached_val_rls[1], dict(cached_val_rls[2])

    eta = 0.0
    if arm == "detached_prefix_ar_fsq_verified":
        assert isinstance(decoder, PrefixARDecoder)
        eta, eta_info = tune_eta_on_val_seen(
            core=core,
            decoder=decoder,
            val_seen_pack=splits["val_seen"],
            gamma=gamma,
            mdl_lambda=mdl_lam,
            eta_grid=[float(e) for e in gates["eta_grid"]],
            beam_size=int(gates["beam_size"]),
        )
        val_info["eta_selection"] = eta_info

    test_names = ("seen", "held_seen", "held_novel", "noise")
    modes_slices: dict[str, dict[str, Any]] = {"off": {}, "episodic": {}, "persistent": {}}
    raw_outs: dict[str, dict[str, Any]] = {}
    mixed_all, alpha_all = [], []

    thought_to_text: dict[str, Any] = {}
    invert_held: dict[str, Any] = {}
    determinism_out: dict[str, Any] = {}
    samples_hn: list[dict[str, Any]] = []

    for sp_name in test_names:
        sp = splits[sp_name]
        out = infer_rls_thoughts_persistent(core, sp["x1"], sp["x2"], gamma=gamma, mdl_lambda=mdl_lam)
        raw_outs[sp_name] = out
        mixed_all.append(out["a_cat"])
        alpha_all.append(out["alpha_cat"])
        for mk in ("off", "episodic", "persistent"):
            l1, l2 = out[mk]
            modes_slices[mk][sp_name] = compute_split_slices(l1, l2, sp["y1"], sp["y2"])

        if sp_name in ("seen", "held_seen", "held_novel"):
            out_toks = _decode_mode_outcome(
                core, decoder, arm, out["m_p2"], out["z_p2"], eta=eta, beam_size=int(gates["beam_size"])
            )
            thought_to_text[sp_name] = _eval_outcome_metrics(core, out_toks, out["z_p2"], sp["y2"])

            inv_toks, cue, inv_tgt = _decode_mode_invert(
                core, decoder, arm, out["m_p2"], out["q_p2"], sp["x2"], eta=eta, beam_size=int(gates["beam_size"])
            )
            invert_held[sp_name] = _eval_invert_metrics(core, inv_toks, cue, inv_tgt, out["q_p2"])

            if sp_name in ("held_seen", "held_novel"):
                determinism_out[sp_name] = _eval_determinism(
                    core, decoder, arm, sp, gamma=gamma, mdl_lambda=mdl_lam, eta=eta, beam_size=int(gates["beam_size"])
                )

            if sp_name == "held_novel":
                # Collect 6 sample Held-NovelCombo sentences from Para2 t=0 covering all 4 NOVEL_COMBOS
                pick_indices = [0, 16, 32, 48, 1, 17]
                out_np = out_toks[:, 0, :].cpu().numpy()
                inv_np = inv_toks[:, 0, :].cpu().numpy()
                cue_np = cue[:, 0, :].cpu().numpy()
                tgt_inv_np = inv_tgt[:, 0, :].cpu().numpy()
                val_g, parsed_s = validate_and_parse_outcome(out_np[pick_indices])
                z_thought_s = core.readout(out["z_p2"][:, 0, :]).argmax(dim=-1).cpu().numpy()
                for j, idx in enumerate(pick_indices):
                    sp_obj = sp["split"]
                    samples_hn.append(
                        {
                            "episode_idx": int(idx),
                            "entity": VOCAB[int(sp_obj.entity_tok_ids[idx])],
                            "traits": [int(x) for x in sp_obj.traits[idx].tolist()],
                            "y_true": int(sp["y2"][idx, 0]),
                            "core_thought_pred": int(z_thought_s[idx]),
                            "outcome_text": _format_tokens(out_np[idx]),
                            "outcome_token_ids": [int(x) for x in out_np[idx].tolist()],
                            "outcome_valid_grammar": bool(val_g[j]),
                            "outcome_parsed_state": int(parsed_s[j]),
                            "invert_cue": _format_tokens(cue_np[idx]),
                            "invert_pred": _format_tokens(inv_np[idx]),
                            "invert_target": _format_tokens(tgt_inv_np[idx]),
                        }
                    )

    # Also evaluate train-template (0..3) reconstruction on 128 train episodes for contrast with held templates 4..5
    tr_x2 = torch.tensor(bundle.train.p2_tokens[:128], dtype=torch.long, device=splits["seen"]["x1"].device)
    tr_x1 = torch.tensor(bundle.train.p1_tokens[:128], dtype=torch.long, device=splits["seen"]["x1"].device)
    tr_rls = infer_rls_thoughts_persistent(core, tr_x1, tr_x2, gamma=gamma, mdl_lambda=mdl_lam)
    tr_inv_toks, tr_cue, tr_inv_tgt = _decode_mode_invert(
        core, decoder, arm, tr_rls["m_p2"], tr_rls["q_p2"], tr_x2, eta=eta, beam_size=int(gates["beam_size"])
    )
    invert_held["train_tpl_0_3"] = _eval_invert_metrics(core, tr_inv_toks, tr_cue, tr_inv_tgt, tr_rls["q_p2"])

    mixed_cat = torch.cat(mixed_all, dim=0)
    core.bank.assert_stable(mixed_cat)
    spectral = core.bank.spectral_report(mixed_cat)

    with torch.no_grad():
        m_train = core.train_entity_bank.weight.detach().cpu().numpy()
    probe_p12 = fit_trait_probe_and_eval(
        m_train,
        bundle.train_entity_traits,
        {
            sp_n: (
                raw_outs[sp_n]["m_full10_star"],
                splits[sp_n]["split"].entity_tok_ids,
                splits[sp_n]["split"].traits,
            )
            for sp_n in ("seen", "held_seen", "held_novel")
        },
    )

    phys_nll = np.concatenate([raw_outs["held_seen"]["delta_mdl_nll"], raw_outs["held_novel"]["delta_mdl_nll"]])
    noise_nll = raw_outs["noise"]["delta_mdl_nll"]
    labels = np.concatenate([np.ones(len(phys_nll), dtype=np.int64), np.zeros(len(noise_nll), dtype=np.int64)])
    mdl_audit = {
        "nll_auroc_held_vs_noise": auroc(np.concatenate([phys_nll, noise_nll]), labels),
        "birth_rate_held_seen": float(raw_outs["held_seen"]["born"].mean()),
        "birth_rate_held_novel": float(raw_outs["held_novel"]["born"].mean()),
        "fp_rate_noise": float(raw_outs["noise"]["born"].mean()),
    }

    # Affine & future_peek checks on held_seen subset
    b_sub = splits["held_seen"]["x1"][:16]
    b_sub2 = splits["held_seen"]["x2"][:16]
    with torch.no_grad():
        _, b_seq, B_seq, _, _, _ = core.affine_rollout(b_sub)
        m_rand = torch.randn((16, core.w_phi.in_features), device=b_sub.device)
        z1, _ = core.predict_from_m(b_seq, B_seq, m_rand)
        z2 = b_seq + torch.einsum("btdm,bm->btd", B_seq, m_rand)
        affine_err = float((z1 - z2).abs().max().item())

        ref_out = infer_rls_thoughts_persistent(core, b_sub, b_sub2, gamma=gamma, mdl_lambda=mdl_lam)
        b_sub_pert = b_sub.clone()
        b_sub_pert[:, 3, :] = UNK_ENT
        pert_out = infer_rls_thoughts_persistent(core, b_sub_pert, b_sub2, gamma=gamma, mdl_lambda=mdl_lam)
        future_peek_err = float(np.max(np.abs(ref_out["episodic"][0][:, :3, :] - pert_out["episodic"][0][:, :3, :])))

    return {
        "arm": arm,
        "core_params": core.param_breakdown(),
        "dec_params": decoder.param_breakdown(),
        "val_selection": val_info,
        "modes": modes_slices,
        "thought_to_text": thought_to_text,
        "invert_held": invert_held,
        "determinism": determinism_out,
        "sample_held_novel_sentences": samples_hn,
        "spectral": spectral,
        "trait_probe_p12": probe_p12,
        "mdl": mdl_audit,
        "checks": {
            "affine_identity_err": affine_err,
            "future_peek_err": future_peek_err,
            "max_eig_mag": spectral["max_eig_mag"],
        },
    }


def run_seed(seed: int, repeat: bool = False) -> dict[str, Any]:
    gates = load_gates()
    world_sha = assert_world_sha(gates["world_sha"])
    dev = get_device()
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    t0 = time.perf_counter()
    bundle, tr_gpu, splits = _bundle_to_gpu(seed)

    arms_out: dict[str, Any] = {}

    # Arm 1: 6a-Joint-PosMLP
    core_joint, dec_joint, tr_joint = train_joint_posmlp(
        vocab_size=bundle.vocab_size,
        p1_tok_gpu=tr_gpu["p1_x"],
        p2_tok_gpu=tr_gpu["p2_x"],
        p1_tgt_gpu=tr_gpu["p1_y"],
        p2_tgt_gpu=tr_gpu["p2_y"],
        ent_local_gpu=tr_gpu["ent"],
        seed=seed,
        epochs=int(gates["epochs"]),
        batch_size=int(gates["batch_size"]),
        lr=float(gates["lr"]),
        lr_min=float(gates["lr_min"]),
        lambda_dec=float(gates["lambda_dec"]),
        beta_sc=float(gates["beta_sc"]),
        beta_b=float(gates["beta_b"]),
        beta_m_reg=float(gates["beta_m_reg"]),
        beta_obs=float(gates["beta_obs"]),
        posmlp_hidden=int(gates["posmlp_hidden"]),
    )
    ev_joint = _eval_arm_6a(core_joint, dec_joint, "joint_posmlp", bundle, splits, gates)
    ev_joint["train"] = tr_joint
    arms_out["joint_posmlp"] = ev_joint

    # Train exact Stage 4a ObsFiltered core ONCE, shared frozen across both Detached arms
    core_4a, tr_4a = train_rls_model(
        vocab_size=bundle.vocab_size,
        arm="obs_filtered",
        p1_tok_gpu=tr_gpu["p1_x"],
        p2_tok_gpu=tr_gpu["p2_x"],
        p1_tgt_gpu=tr_gpu["p1_y"],
        p2_tgt_gpu=tr_gpu["p2_y"],
        ent_local_gpu=tr_gpu["ent"],
        seed=seed,
        epochs=int(gates["epochs"]),
        batch_size=int(gates["batch_size"]),
        lr=float(gates["lr"]),
        lr_min=float(gates["lr_min"]),
        beta_sc=float(gates["beta_sc"]),
        beta_b=float(gates["beta_b"]),
        beta_m_reg=float(gates["beta_m_reg"]),
        beta_obs=float(gates["beta_obs"]),
    )
    core_4a.eval()
    for p in core_4a.parameters():
        p.requires_grad_(False)
    core_snap = {k: v.detach().clone() for k, v in core_4a.state_dict().items()}

    gamma_4a, mdl_4a, val_4a = tune_on_validation(
        model=core_4a,
        val_seen_x1=splits["val_seen"]["x1"],
        val_seen_x2=splits["val_seen"]["x2"],
        val_seen_y1=splits["val_seen"]["y1"],
        val_seen_y2=splits["val_seen"]["y2"],
        val_noise_x1=splits["val_noise"]["x1"],
        val_noise_x2=splits["val_noise"]["x2"],
        gamma_grid=[float(g) for g in gates["gamma_grid"]],
    )

    # Arm 2: 6a-Detached-PrefixAR
    dec_ar, tr_ar = train_detached_prefix_ar(
        frozen_core=core_4a,
        p1_tok_gpu=tr_gpu["p1_x"],
        p2_tok_gpu=tr_gpu["p2_x"],
        p1_tgt_gpu=tr_gpu["p1_y"],
        p2_tgt_gpu=tr_gpu["p2_y"],
        ent_local_gpu=tr_gpu["ent"],
        seed=seed,
        use_fsq=False,
        epochs=int(gates["dec_epochs"]),
        batch_size=int(gates["batch_size"]),
        lr=float(gates["dec_lr"]),
        lr_min=float(gates["dec_lr_min"]),
    )
    ev_ar = _eval_arm_6a(
        core_4a, dec_ar, "detached_prefix_ar", bundle, splits, gates, cached_val_rls=(gamma_4a, mdl_4a, val_4a)
    )
    ev_ar["train"] = {"core": tr_4a, "decoder": tr_ar}
    arms_out["detached_prefix_ar"] = ev_ar

    # Arm 3: 6a-Detached-PrefixAR-FSQ-Verified
    dec_fsq, tr_fsq = train_detached_prefix_ar(
        frozen_core=core_4a,
        p1_tok_gpu=tr_gpu["p1_x"],
        p2_tok_gpu=tr_gpu["p2_x"],
        p1_tgt_gpu=tr_gpu["p1_y"],
        p2_tgt_gpu=tr_gpu["p2_y"],
        ent_local_gpu=tr_gpu["ent"],
        seed=seed,
        use_fsq=True,
        epochs=int(gates["dec_epochs"]),
        batch_size=int(gates["batch_size"]),
        lr=float(gates["dec_lr"]),
        lr_min=float(gates["dec_lr_min"]),
    )
    ev_fsq = _eval_arm_6a(
        core_4a,
        dec_fsq,
        "detached_prefix_ar_fsq_verified",
        bundle,
        splits,
        gates,
        cached_val_rls=(gamma_4a, mdl_4a, val_4a),
    )
    ev_fsq["train"] = {"core": tr_4a, "decoder": tr_fsq}
    arms_out["detached_prefix_ar_fsq_verified"] = ev_fsq

    # Verify frozen core was untouched (exact 0.0 drift) during detached decoder training & eval
    core_drift = max(float((core_4a.state_dict()[k] - v).abs().max().item()) for k, v in core_snap.items())
    assert core_drift == 0.0, f"Frozen core drifted by {core_drift}"

    for arm_name, ev in arms_out.items():
        assert ev["core_params"]["non_emb"] == int(gates["core_non_emb_expected"])
        assert_dec_param_band(ev["dec_params"], arm_name)
        assert ev["checks"]["affine_identity_err"] <= float(gates["affine_tol"])
        assert ev["checks"]["future_peek_err"] <= float(gates["future_peek_tol"])
        assert ev["checks"]["max_eig_mag"] <= 1.0 + 1e-5

    peak_vram = int(torch.cuda.max_memory_allocated(dev)) if dev.type == "cuda" else 0
    return {
        "seed": int(seed),
        "repeat": bool(repeat),
        "gate_hash": gate_sha256(),
        "world_sha": world_sha,
        "compute": device_report(),
        "peak_vram_bytes": peak_vram,
        "wall_clock_s": float(time.perf_counter() - t0),
        "frozen_core_drift": core_drift,
        "public_beat_claim": False,
        "is_general_model": False,
        "arms": arms_out,
    }


def run_plumbing() -> dict[str, Any]:
    gates = load_gates()
    p_seed = int(gates["plumbing_seed"])
    res = run_seed(p_seed, repeat=False)

    # Explicit verification checks on seed 209:
    # 1) Standalone Stage 4a core vs Detached core: exact 0.0 core delta!
    # 2) E_obs_state recovers ground-truth state >= 0.95 on seed 209 val_seen (both 10-tok and 7-tok clauses).
    # 3) torch.no_grad() active inside RLS inference AND FSQ-Verified beam reranker.
    # 4) TOK_SEP=5 never fed to E_obs.
    # 5) y_test_scramble_gap == 0.0, future_peek_max <= 1e-5.
    # 6) 100.0% token-ID repeatability on FSQ-Verified.
    bundle, tr_gpu, splits = _bundle_to_gpu(p_seed)
    dev = get_device()
    standalone_core, _ = train_rls_model(
        vocab_size=bundle.vocab_size,
        arm="obs_filtered",
        p1_tok_gpu=tr_gpu["p1_x"],
        p2_tok_gpu=tr_gpu["p2_x"],
        p1_tgt_gpu=tr_gpu["p1_y"],
        p2_tgt_gpu=tr_gpu["p2_y"],
        ent_local_gpu=tr_gpu["ent"],
        seed=p_seed,
        epochs=int(gates["epochs"]),
        batch_size=int(gates["batch_size"]),
        lr=float(gates["lr"]),
        lr_min=float(gates["lr_min"]),
        beta_sc=float(gates["beta_sc"]),
        beta_b=float(gates["beta_b"]),
        beta_m_reg=float(gates["beta_m_reg"]),
        beta_obs=float(gates["beta_obs"]),
    )
    standalone_core.eval()

    gamma_4a, mdl_4a, _ = tune_on_validation(
        model=standalone_core,
        val_seen_x1=splits["val_seen"]["x1"],
        val_seen_x2=splits["val_seen"]["x2"],
        val_seen_y1=splits["val_seen"]["y1"],
        val_seen_y2=splits["val_seen"]["y2"],
        val_noise_x1=splits["val_noise"]["x1"],
        val_noise_x2=splits["val_noise"]["x2"],
        gamma_grid=[float(g) for g in gates["gamma_grid"]],
    )
    ref_4a = infer_rls_episode_pair(
        standalone_core, splits["held_seen"]["x1"], splits["held_seen"]["x2"], gamma=gamma_4a, mdl_lambda=mdl_4a
    )
    our_4a = infer_rls_thoughts_persistent(
        standalone_core, splits["held_seen"]["x1"], splits["held_seen"]["x2"], gamma=gamma_4a, mdl_lambda=mdl_4a
    )
    rls_impl_delta = float(np.max(np.abs(ref_4a["persistent"][1] - our_4a["persistent"][1])))
    assert rls_impl_delta == 0.0, f"RLS implementation delta={rls_impl_delta}"

    # Verify exact 0.0 delta vs run_seed's Detached arms on Held-Seen p2_all & Held-Novel p2_all
    core_hs_delta = abs(
        res["arms"]["detached_prefix_ar"]["modes"]["persistent"]["held_seen"]["p2_all"]["acc"]
        - float((ref_4a["persistent"][1].argmax(-1) == splits["held_seen"]["y2"]).mean())
    )
    assert core_hs_delta == 0.0, f"Detached core Held-Seen delta={core_hs_delta}"
    core_fsq_delta = abs(
        res["arms"]["detached_prefix_ar_fsq_verified"]["modes"]["persistent"]["held_seen"]["p2_all"]["acc"]
        - res["arms"]["detached_prefix_ar"]["modes"]["persistent"]["held_seen"]["p2_all"]["acc"]
    )
    assert core_fsq_delta == 0.0

    # Check E_obs_state recovery >= 0.95 on val_seen (both full 10-tok and 7-tok canonical outcome clauses)
    with torch.no_grad():
        vs_x2 = splits["val_seen"]["x2"]
        vs_st2 = torch.tensor(bundle.val_seen.p2_states, dtype=torch.long, device=dev)
        o_full = standalone_core.encode_obs_raw_tokens(vs_x2)
        e_obs_val_10tok_acc = float((standalone_core.readout(o_full).argmax(-1) == vs_st2).float().mean().item())

        lookup = build_outcome_lookup(dev)
        vs_7tok = lookup[vs_st2.reshape(-1)][:, :OUTCOME_CLAUSE_LEN]
        vs_7tok_inp = tokens_to_eobs_input(vs_7tok, cue=None, max_clause_len=OUTCOME_CLAUSE_LEN)
        o_7 = standalone_core.encode_obs_raw_tokens(vs_7tok_inp.unsqueeze(1)).squeeze(1)
        e_obs_val_7tok_acc = float((standalone_core.readout(o_7).argmax(-1) == vs_st2.reshape(-1)).float().mean().item())
    assert e_obs_val_10tok_acc >= float(gates["e_obs_val_state_min"])
    assert e_obs_val_7tok_acc >= float(gates["e_obs_val_state_min"])

    # Hook checks: no_grad inside RLS and verifier + TOK_SEP never fed to E_obs
    grad_rls: list[bool] = []
    grad_ver: list[bool] = []
    sep_seen: list[int] = []
    h_rls = standalone_core.readout.register_forward_hook(lambda _m, _i, _o: grad_rls.append(torch.is_grad_enabled()))
    h_ver = standalone_core.obs_trunk.register_forward_hook(lambda _m, _i, _o: grad_ver.append(torch.is_grad_enabled()))
    h_emb = standalone_core.emb.register_forward_hook(
        lambda _m, inp, _o: sep_seen.append(int((inp[0] == TOK_SEP).sum().item()))
    )

    for p in standalone_core.parameters():
        p.requires_grad_(False)
    dec_chk, _ = train_detached_prefix_ar(
        frozen_core=standalone_core,
        p1_tok_gpu=tr_gpu["p1_x"],
        p2_tok_gpu=tr_gpu["p2_x"],
        p1_tgt_gpu=tr_gpu["p1_y"],
        p2_tgt_gpu=tr_gpu["p2_y"],
        ent_local_gpu=tr_gpu["ent"],
        seed=p_seed,
        use_fsq=True,
        epochs=2,
        batch_size=64,
        lr=0.003,
        lr_min=0.0003,
    )
    dec_chk.eval()

    try:
        with torch.enable_grad():
            inf_a = infer_rls_thoughts_persistent(
                standalone_core, splits["held_seen"]["x1"][:16], splits["held_seen"]["x2"][:16], gamma=1.0, mdl_lambda=0.0
            )
            grad_ver.clear()
            tok_run1, _, _, _ = dec_chk.generate_beam_verified(
                core=standalone_core,
                m=inf_a["m_p2"][:16, 0, :],
                z=inf_a["z_p2"][:16, 0, :],
                z_target=inf_a["z_p2"][:16, 0, :],
                mode=MODE_OUTCOME,
                gen_len=OUTCOME_TARGET_LEN,
                eta=0.25,
                beam_size=int(gates["beam_size"]),
            )
            tok_run2, _, _, _ = dec_chk.generate_beam_verified(
                core=standalone_core,
                m=inf_a["m_p2"][:16, 0, :],
                z=inf_a["z_p2"][:16, 0, :],
                z_target=inf_a["z_p2"][:16, 0, :],
                mode=MODE_OUTCOME,
                gen_len=OUTCOME_TARGET_LEN,
                eta=0.25,
                beam_size=int(gates["beam_size"]),
            )
    finally:
        h_rls.remove()
        h_ver.remove()
        h_emb.remove()

    assert grad_rls and not any(grad_rls), f"RLS ran with grad enabled: {grad_rls}"
    assert grad_ver and not any(grad_ver), f"Verifier ran with grad enabled: {grad_ver}"
    assert sum(sep_seen) == 0, f"TOK_SEP=5 entered core.emb {sum(sep_seen)} times!"
    fsq_repeat_pct = float((tok_run1 == tok_run2).float().mean().item() * 100.0)
    assert fsq_repeat_pct == 100.0, f"FSQ-Verified repeatability={fsq_repeat_pct}%"

    # y_test scramble invariance check
    splits["held_seen"]["y1"] = np.random.default_rng(123).permutation(splits["held_seen"]["y1"])
    inf_scram = infer_rls_thoughts_persistent(
        standalone_core, splits["held_seen"]["x1"][:16], splits["held_seen"]["x2"][:16], gamma=1.0, mdl_lambda=0.0
    )
    y_test_scramble_gap = float(np.max(np.abs(inf_a["m_p1_star"] - inf_scram["m_p1_star"])))
    assert y_test_scramble_gap == 0.0

    summary: dict[str, Any] = {
        "plumbing": "ok",
        "gate_hash": res["gate_hash"],
        "world_sha": res["world_sha"],
        "compute": res["compute"],
        "peak_vram_mib": float(res["peak_vram_bytes"] / (1024 * 1024)),
        "wall_clock_s": res["wall_clock_s"],
        "rls_impl_delta": rls_impl_delta,
        "detached_core_delta": float(max(core_hs_delta, core_fsq_delta)),
        "frozen_core_drift": res["frozen_core_drift"],
        "rls_no_grad_verified": True,
        "verifier_no_grad_verified": True,
        "tok_sep_never_fed_to_eobs": True,
        "y_test_scramble_gap": y_test_scramble_gap,
        "e_obs_val_10tok_acc": e_obs_val_10tok_acc,
        "e_obs_val_7tok_acc": e_obs_val_7tok_acc,
        "fsq_repeatability_pct": fsq_repeat_pct,
    }
    for ak in ("joint_posmlp", "detached_prefix_ar", "detached_prefix_ar_fsq_verified"):
        a = res["arms"][ak]
        summary[ak] = {
            "core_non_emb": a["core_params"]["non_emb"],
            "dec_non_emb": a["dec_params"]["non_emb"],
            "held_seen_p2_all": a["modes"]["persistent"]["held_seen"]["p2_all"]["acc"],
            "held_novel_p2_all": a["modes"]["persistent"]["held_novel"]["p2_all"]["acc"],
            "hs_p2_all_grammar": a["thought_to_text"]["held_seen"]["p2_all"]["valid_grammar"],
            "hs_p2_all_rt_match": a["thought_to_text"]["held_seen"]["p2_all"]["roundtrip_thought_match"],
            "hs_p2_all_e2e_acc": a["thought_to_text"]["held_seen"]["p2_all"]["e2e_state_acc"],
            "hn_p2_all_grammar": a["thought_to_text"]["held_novel"]["p2_all"]["valid_grammar"],
            "hn_p2_all_rt_match": a["thought_to_text"]["held_novel"]["p2_all"]["roundtrip_thought_match"],
            "hn_p2_all_e2e_acc": a["thought_to_text"]["held_novel"]["p2_all"]["e2e_state_acc"],
            "hs_invert_held_tok_acc": a["invert_held"]["held_seen"]["p2_all"]["tok_acc"],
            "hn_invert_held_tok_acc": a["invert_held"]["held_novel"]["p2_all"]["tok_acc"],
            "train_invert_tok_acc": a["invert_held"]["train_tpl_0_3"]["p2_all"]["tok_acc"],
            "hs_perm_byte_match": a["determinism"]["held_seen"]["perm_byte_match_p2_t0"],
            "hs_cross_ep_byte_match": a["determinism"]["held_seen"]["cross_ep_byte_match_p2_t0"],
            "eta": a["val_selection"].get("eta_selection", {}).get("eta", None),
            "checks": a["checks"],
        }
    return summary


def _seed_path(seed: int, repeat: bool = False) -> Path:
    suffix = f"seed_{seed}_repeat.json" if repeat else f"seed_{seed}.json"
    return DATA_DIR / suffix


def judge_scorecard() -> dict[str, Any]:
    gates = load_gates()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in gates["seeds"]]
    loaded = [json.loads(_seed_path(s).read_text()) for s in seeds]
    rep = json.loads(_seed_path(int(gates["repeat_seed"]), repeat=True).read_text())
    blind = json.loads(_seed_path(int(gates["blind_seed"])).read_text())
    s51 = loaded[0]

    arm_keys = ("joint_posmlp", "detached_prefix_ar", "detached_prefix_ar_fsq_verified")
    max_rep_gap = 0.0
    for arm_k in arm_keys:
        for sp_k in ("seen", "held_seen", "held_novel"):
            for sl_k in ("p2_t0", "p2_all"):
                for m_k in ("valid_grammar", "roundtrip_thought_match", "e2e_state_acc"):
                    a = float(s51["arms"][arm_k]["thought_to_text"][sp_k][sl_k][m_k])
                    b = float(rep["arms"][arm_k]["thought_to_text"][sp_k][sl_k][m_k])
                    max_rep_gap = max(max_rep_gap, abs(a - b))
                a_inv = float(s51["arms"][arm_k]["invert_held"][sp_k][sl_k]["tok_acc"])
                b_inv = float(rep["arms"][arm_k]["invert_held"][sp_k][sl_k]["tok_acc"])
                max_rep_gap = max(max_rep_gap, abs(a_inv - b_inv))
        for sp_k in ("seen", "held_seen", "held_novel", "noise"):
            for sl_k in ("p1_t2_5", "p2_t0", "p2_all"):
                a_c = float(s51["arms"][arm_k]["modes"]["persistent"][sp_k][sl_k]["acc"])
                b_c = float(rep["arms"][arm_k]["modes"]["persistent"][sp_k][sl_k]["acc"])
                max_rep_gap = max(max_rep_gap, abs(a_c - b_c))
    assert max_rep_gap <= float(gates["repeat_tol"]), f"repeat_gap={max_rep_gap} exceeded"

    # Load locked Stage 4a anchor (never retrain)
    a4_rls = json.loads((STORE_DOCS / "stage4a-rls-numbers.json").read_text())
    anc_4a_obs = a4_rls["pooled"]["arms"]["obs_filtered"]

    pooled_arms: dict[str, Any] = {}
    for arm_k in arm_keys:
        modes_out: dict[str, Any] = {}
        per_seed_modes: dict[str, Any] = {}
        for mk in ("off", "episodic", "persistent"):
            modes_out[mk] = {}
            per_seed_modes[mk] = {}
            for sp_k in ("seen", "held_seen", "held_novel", "noise"):
                modes_out[mk][sp_k] = {}
                per_seed_modes[mk][sp_k] = {}
                for sl_k in ("p1_t0", "p1_t2_5", "p1_all", "p2_t0", "p2_all", "all"):
                    accs = [float(r["arms"][arm_k]["modes"][mk][sp_k][sl_k]["acc"]) for r in loaded]
                    nlls = [float(r["arms"][arm_k]["modes"][mk][sp_k][sl_k]["nll"]) for r in loaded]
                    n_cnt = int(loaded[0]["arms"][arm_k]["modes"][mk][sp_k][sl_k]["n"])
                    modes_out[mk][sp_k][sl_k] = {
                        "acc": float(np.mean(accs)),
                        "acc_std": float(np.std(accs, ddof=1)),
                        "nll": float(np.mean(nlls)),
                        "nll_std": float(np.std(nlls, ddof=1)),
                        "n": n_cnt,
                    }
                    per_seed_modes[mk][sp_k][sl_k] = {"acc": accs, "nll": nlls}

        # Aggregate thought_to_text, invert_held, determinism
        t2t_out: dict[str, Any] = {}
        per_seed_t2t: dict[str, Any] = {}
        for sp_k in ("seen", "held_seen", "held_novel"):
            t2t_out[sp_k] = {}
            per_seed_t2t[sp_k] = {}
            for sl_k in ("p2_t0", "p2_all"):
                t2t_out[sp_k][sl_k] = {}
                per_seed_t2t[sp_k][sl_k] = {}
                for fld in (
                    "valid_grammar",
                    "roundtrip_thought_match",
                    "roundtrip_l2_mean",
                    "e2e_state_acc",
                    "e2e_eobs_state_acc",
                    "core_thought_acc",
                ):
                    vals = [float(r["arms"][arm_k]["thought_to_text"][sp_k][sl_k][fld]) for r in loaded]
                    t2t_out[sp_k][sl_k][fld] = float(np.mean(vals))
                    t2t_out[sp_k][sl_k][f"{fld}_std"] = float(np.std(vals, ddof=1))
                    per_seed_t2t[sp_k][sl_k][fld] = vals

        inv_out: dict[str, Any] = {}
        per_seed_inv: dict[str, Any] = {}
        for sp_k in ("seen", "held_seen", "held_novel", "train_tpl_0_3"):
            inv_out[sp_k] = {}
            per_seed_inv[sp_k] = {}
            for sl_k in ("p2_t0", "p2_all"):
                inv_out[sp_k][sl_k] = {}
                per_seed_inv[sp_k][sl_k] = {}
                for fld in ("tok_acc", "eos_acc", "exact_clause_acc", "roundtrip_state_match"):
                    vals = [float(r["arms"][arm_k]["invert_held"][sp_k][sl_k][fld]) for r in loaded]
                    inv_out[sp_k][sl_k][fld] = float(np.mean(vals))
                    inv_out[sp_k][sl_k][f"{fld}_std"] = float(np.std(vals, ddof=1))
                    per_seed_inv[sp_k][sl_k][fld] = vals

        det_out: dict[str, Any] = {}
        per_seed_det: dict[str, Any] = {}
        for sp_k in ("held_seen", "held_novel"):
            det_out[sp_k] = {}
            per_seed_det[sp_k] = {}
            for fld in (
                "perm_byte_match_p2_t0",
                "perm_l2_diff_m",
                "cross_ep_byte_match_p2_t0",
                "cross_ep_state_match_p2_t0",
            ):
                vals = [float(r["arms"][arm_k]["determinism"][sp_k][fld]) for r in loaded]
                det_out[sp_k][fld] = float(np.mean(vals))
                det_out[sp_k][f"{fld}_std"] = float(np.std(vals, ddof=1))
                per_seed_det[sp_k][fld] = vals

        mdl_keys = list(loaded[0]["arms"][arm_k]["mdl"].keys())
        mdl_agg = {k: float(np.mean([r["arms"][arm_k]["mdl"][k] for r in loaded])) for k in mdl_keys}

        pooled_arms[arm_k] = {
            "core_params": loaded[0]["arms"][arm_k]["core_params"],
            "dec_params": loaded[0]["arms"][arm_k]["dec_params"],
            "future_peek_max": float(max(r["arms"][arm_k]["checks"]["future_peek_err"] for r in loaded)),
            "affine_err_max": float(max(r["arms"][arm_k]["checks"]["affine_identity_err"] for r in loaded)),
            "max_eig_mag": float(max(r["arms"][arm_k]["checks"]["max_eig_mag"] for r in loaded)),
            "modes": modes_out,
            "per_seed_modes": per_seed_modes,
            "thought_to_text": t2t_out,
            "per_seed_t2t": per_seed_t2t,
            "invert_held": inv_out,
            "per_seed_inv": per_seed_inv,
            "determinism": det_out,
            "per_seed_det": per_seed_det,
            "mdl": mdl_agg,
            "val_selections": [r["arms"][arm_k]["val_selection"] for r in loaded],
            "sample_held_novel_sentences_seed51": s51["arms"][arm_k]["sample_held_novel_sentences"],
        }

    # Verify exact 0.0 core delta across all 10 seeds vs Stage 4a ObsFiltered anchor
    core_delta_vs_4a = {}
    for arm_k in arm_keys:
        max_d = 0.0
        for sp_k in ("held_seen", "held_novel"):
            for sl_k in ("p2_t0", "p2_all"):
                a = pooled_arms[arm_k]["modes"]["persistent"][sp_k][sl_k]["acc"]
                b = anc_4a_obs["modes"]["persistent"][sp_k][sl_k]["acc"]
                max_d = max(max_d, abs(a - b))
        core_delta_vs_4a[arm_k] = float(max_d)

    # Exact paired Wilcoxon signed-rank tests (n=10 seeds 51..60)
    def _wx(va_list: list[float], vb_list: list[float]) -> dict[str, Any]:
        va = np.asarray(va_list, dtype=np.float64)
        vb = np.asarray(vb_list, dtype=np.float64)
        return {
            "a_mean": float(va.mean()),
            "b_mean": float(vb.mean()),
            "delta": float((va - vb).mean()),
            "p_value": exact_wilcoxon_two_sided(va - vb),
            "wins": int((va > vb).sum()),
        }

    wilcoxon: dict[str, Any] = {
        "core_vs_4a_obs": {},
        "t2t_pairwise": {},
        "invert_pairwise": {},
        "determinism_pairwise": {},
    }

    # Joint-PosMLP vs Detached (== Stage 4a ObsFiltered) core preservation
    for sp_k in ("held_seen", "held_novel"):
        wilcoxon["core_vs_4a_obs"][sp_k] = {}
        for sl_k in ("p2_t0", "p2_all"):
            wilcoxon["core_vs_4a_obs"][sp_k][sl_k] = _wx(
                pooled_arms["joint_posmlp"]["per_seed_modes"]["persistent"][sp_k][sl_k]["acc"],
                pooled_arms["detached_prefix_ar"]["per_seed_modes"]["persistent"][sp_k][sl_k]["acc"],
            )

    pairs = [
        ("detached_prefix_ar_vs_joint_posmlp", "detached_prefix_ar", "joint_posmlp"),
        ("fsq_verified_vs_detached_prefix_ar", "detached_prefix_ar_fsq_verified", "detached_prefix_ar"),
        ("fsq_verified_vs_joint_posmlp", "detached_prefix_ar_fsq_verified", "joint_posmlp"),
    ]
    for pname, ak_a, ak_b in pairs:
        wilcoxon["t2t_pairwise"][pname] = {}
        wilcoxon["invert_pairwise"][pname] = {}
        wilcoxon["determinism_pairwise"][pname] = {}
        for sp_k in ("held_seen", "held_novel"):
            wilcoxon["t2t_pairwise"][pname][sp_k] = {}
            for sl_k in ("p2_t0", "p2_all"):
                wilcoxon["t2t_pairwise"][pname][sp_k][sl_k] = {
                    fld: _wx(
                        pooled_arms[ak_a]["per_seed_t2t"][sp_k][sl_k][fld],
                        pooled_arms[ak_b]["per_seed_t2t"][sp_k][sl_k][fld],
                    )
                    for fld in ("valid_grammar", "roundtrip_thought_match", "e2e_state_acc")
                }
            wilcoxon["invert_pairwise"][pname][sp_k] = {
                sl_k: _wx(
                    pooled_arms[ak_a]["per_seed_inv"][sp_k][sl_k]["tok_acc"],
                    pooled_arms[ak_b]["per_seed_inv"][sp_k][sl_k]["tok_acc"],
                )
                for sl_k in ("p2_t0", "p2_all")
            }
            wilcoxon["determinism_pairwise"][pname][sp_k] = {
                fld: _wx(
                    pooled_arms[ak_a]["per_seed_det"][sp_k][fld],
                    pooled_arms[ak_b]["per_seed_det"][sp_k][fld],
                )
                for fld in ("perm_byte_match_p2_t0", "cross_ep_byte_match_p2_t0")
            }

    all_runs = loaded + [rep, blind]
    peak_vram = max(int(r["peak_vram_bytes"]) for r in all_runs)
    total_wall = sum(float(r["wall_clock_s"]) for r in all_runs)
    pool_meta_path = DATA_DIR / "pool_meta.json"
    pool_wall = (
        float(json.loads(pool_meta_path.read_text())["wall_clock_seconds"])
        if pool_meta_path.exists()
        else total_wall
    )

    rep_comp = loaded[0]["compute"]
    scorecard = {
        "stage": gates["stage"],
        "gate_hash": gate_sha256(),
        "world_sha": gates["world_sha"],
        "seeds": seeds,
        "gpu_name": rep_comp["gpu_name"],
        "cuda_version": rep_comp["cuda_version"],
        "torch": rep_comp["torch"],
        "max_workers": 3,
        "threads": 1,
        "peak_vram_bytes": peak_vram,
        "peak_vram_mib": float(peak_vram / (1024 * 1024)),
        "wall_clock_seconds": float(pool_wall),
        "sum_seed_seconds": float(total_wall),
        "repeat_gap": float(max_rep_gap),
        "core_delta_vs_4a_obs": core_delta_vs_4a,
        "public_beat_claim": False,
        "is_general_model": False,
        "pooled": {
            "arms": pooled_arms,
            "wilcoxon": wilcoxon,
        },
        "blind": blind,
        "repeat": rep,
    }
    SCORECARD_PATH.parent.mkdir(parents=True, exist_ok=True)
    SCORECARD_PATH.write_text(json.dumps(scorecard, indent=2) + "\n")
    return scorecard
