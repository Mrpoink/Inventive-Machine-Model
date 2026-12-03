"""Sweep209, plumbing, causality/determinism checks, 10-seed pooling, Wilcoxon, and judge for Stage 6b."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from imm_latent_physics_world.world import (
    N_STATES,
    TOK_SEP,
    UNK_ENT,
    VOCAB,
    assert_world_sha,
)
from imm_stage4a_rls.campaign import _bundle_to_gpu, exact_wilcoxon_two_sided
from imm_stage4a_rls.model import (
    D_MU,
    D_SIGMA,
    AffineStableRLSModel,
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
from imm_stage6a_thought_to_text.campaign import (
    _eval_invert_metrics,
    _eval_outcome_metrics,
    _format_tokens,
    infer_rls_thoughts_persistent,
)
from imm_stage6a_thought_to_text.model import (
    DEC_VOCAB_SIZE,
    INVERT_CUE_LEN,
    INVERT_TARGET_LEN,
    MODE_INVERT,
    MODE_OUTCOME,
    OUTCOME_CLAUSE_LEN,
    OUTCOME_TARGET_LEN,
    PrefixARDecoder,
    assert_dec_param_band,
    build_invert_cue_and_targets,
    build_outcome_lookup,
    build_outcome_targets,
    tokens_to_eobs_input,
    train_detached_prefix_ar,
    validate_and_parse_outcome,
)
from imm_stage6b_joint_prefix_verified.model import (
    Arm6bName,
    PrefixARDecoder6b,
    train_joint_prefix_ar,
)

GATES_PATH = Path(__file__).resolve().parent / "gates.json"
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "public" / "data" / "stage6b_joint_prefix_verified"
SCORECARD_PATH = REPO_ROOT / "public" / "data" / "experiment_stage6b_joint_prefix_verified.json"
STORE_DOCS = Path(
    "/home/mrpoink/.local/state/cursor/agent-stores/cursor_agent_stores/"
    "bc-2f2b707f-b5e4-489f-9f8c-a4db0006b184/files/docs"
)


def load_gates() -> dict[str, Any]:
    return json.loads(GATES_PATH.read_text())


def gate_sha256() -> str:
    return hashlib.sha256(GATES_PATH.read_bytes()).hexdigest()


def _is_verified_arm(arm: Arm6bName) -> bool:
    return arm in ("detached_verified", "joint_verified")


@torch.no_grad()
def _decode_mode_outcome_6b(
    core: AffineStableRLSModel,
    decoder: PrefixARDecoder,
    verified: bool,
    m_seq: torch.Tensor,
    z_seq: torch.Tensor,
    eta: float,
    beam_size: int,
) -> torch.Tensor:
    n, t_len, _ = m_seq.shape
    m_flat = m_seq.reshape(n * t_len, D_MU)
    z_flat = z_seq.reshape(n * t_len, D_SIGMA)
    if not verified:
        toks, _ = decoder.generate_greedy(m_flat, z_flat, mode=MODE_OUTCOME, gen_len=OUTCOME_TARGET_LEN)
    else:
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
def _decode_mode_invert_6b(
    core: AffineStableRLSModel,
    decoder: PrefixARDecoder,
    verified: bool,
    m_seq: torch.Tensor,
    q_seq: torch.Tensor,
    x_tokens: torch.Tensor,
    eta: float,
    beam_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n, t_len, _ = m_seq.shape
    m_flat = m_seq.reshape(n * t_len, D_MU)
    q_flat = q_seq.reshape(n * t_len, D_SIGMA)
    cue, inv_tgt = build_invert_cue_and_targets(x_tokens)
    cue_flat = cue.reshape(n * t_len, INVERT_CUE_LEN)
    if not verified:
        toks, _ = decoder.generate_greedy(
            m_flat, q_flat, mode=MODE_INVERT, gen_len=INVERT_TARGET_LEN, cue_tokens=cue_flat
        )
    else:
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
def tune_eta_on_val_seen_6b(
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
        out_toks = _decode_mode_outcome_6b(
            core, decoder, True, rls["m_p2"], rls["z_p2"], eta=float(eta), beam_size=beam_size
        )
        om = _eval_outcome_metrics(core, out_toks, rls["z_p2"], val_seen_pack["y2"])["p2_all"]
        inv_toks, cue, inv_tgt = _decode_mode_invert_6b(
            core,
            decoder,
            True,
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
                "val_outcome_l2": om["roundtrip_l2_mean"],
                "val_invert_tok_acc": im["tok_acc"],
                "val_invert_rt_state_match": im["roundtrip_state_match"],
            }
    return best_eta, best_stats


@torch.no_grad()
def _eval_determinism_6b(
    core: AffineStableRLSModel,
    decoder: PrefixARDecoder,
    verified: bool,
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

    tok_a = _decode_mode_outcome_6b(core, decoder, verified, m_a, z_a, eta=eta, beam_size=beam_size).squeeze(1).cpu().numpy()
    tok_b = _decode_mode_outcome_6b(core, decoder, verified, m_b, z_b, eta=eta, beam_size=beam_size).squeeze(1).cpu().numpy()
    perm_byte_match = float((tok_a == tok_b).all(axis=-1).mean())
    perm_l2_diff_m = float(torch.linalg.norm(m_a.squeeze(1) - m_b.squeeze(1), dim=-1).max().item())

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

    ce_tok_a = _decode_mode_outcome_6b(
        core, decoder, verified, m_ea.unsqueeze(1), z_ea.unsqueeze(1), eta=eta, beam_size=beam_size
    ).squeeze(1).cpu().numpy()
    ce_tok_b = _decode_mode_outcome_6b(
        core, decoder, verified, m_eb.unsqueeze(1), z_eb.unsqueeze(1), eta=eta, beam_size=beam_size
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


def run_sweep209() -> dict[str, Any]:
    """Seed-209 validation-only sweep over p_tok_drop in {0.0, 0.3} x lambda_dec in {0.25, 0.5}.

    Strictly uses val_seen and val_noise ONLY (zero test splits touched).
    """
    gates = load_gates()
    assert_world_sha(gates["world_sha"])
    p_seed = int(gates["plumbing_seed"])
    bundle, tr_gpu, splits = _bundle_to_gpu(p_seed)

    # Zero test splits: only retain val_seen and val_noise
    val_seen = splits["val_seen"]
    val_noise = splits["val_noise"]
    del splits

    grid = [
        (0.0, 0.25),
        (0.0, 0.5),
        (0.3, 0.25),
        (0.3, 0.5),
    ]
    rows: list[dict[str, Any]] = []
    for p_drop, lam in grid:
        core, dec, tr_info = train_joint_prefix_ar(
            vocab_size=bundle.vocab_size,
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
            lambda_dec=float(lam),
            p_tok_drop=float(p_drop),
            beta_sc=float(gates["beta_sc"]),
            beta_b=float(gates["beta_b"]),
            beta_m_reg=float(gates["beta_m_reg"]),
            beta_obs=float(gates["beta_obs"]),
        )
        core.eval()
        dec.eval()
        with torch.no_grad():
            gamma, mdl_lam, val_info = tune_on_validation(
                model=core,
                val_seen_x1=val_seen["x1"],
                val_seen_x2=val_seen["x2"],
                val_seen_y1=val_seen["y1"],
                val_seen_y2=val_seen["y2"],
                val_noise_x1=val_noise["x1"],
                val_noise_x2=val_noise["x2"],
                gamma_grid=[float(g) for g in gates["gamma_grid"]],
            )
            rls_vs = infer_rls_thoughts_persistent(
                core, val_seen["x1"], val_seen["x2"], gamma=gamma, mdl_lambda=mdl_lam
            )
            rls_vn = infer_rls_thoughts_persistent(
                core, val_noise["x1"], val_noise["x2"], gamma=gamma, mdl_lambda=mdl_lam
            )
            vs_slices = compute_split_slices(
                rls_vs["persistent"][0], rls_vs["persistent"][1], val_seen["y1"], val_seen["y2"]
            )
            vs_nll = rls_vs["delta_mdl_nll"]
            vn_nll = rls_vn["delta_mdl_nll"]
            labels = np.concatenate([np.ones(len(vs_nll), dtype=np.int64), np.zeros(len(vn_nll), dtype=np.int64)])
            val_mdl_auroc = auroc(np.concatenate([vs_nll, vn_nll]), labels)

            m_train = core.train_entity_bank.weight.detach().cpu().numpy()
            vs_probe = fit_trait_probe_and_eval(
                m_train,
                bundle.train_entity_traits,
                {
                    "val_seen": (
                        rls_vs["m_full10_star"],
                        val_seen["split"].entity_tok_ids,
                        val_seen["split"].traits,
                    )
                },
            )

            # Greedy on val_seen
            g_out = _decode_mode_outcome_6b(
                core, dec, False, rls_vs["m_p2"], rls_vs["z_p2"], eta=0.0, beam_size=int(gates["beam_size"])
            )
            g_om = _eval_outcome_metrics(core, g_out, rls_vs["z_p2"], val_seen["y2"])
            g_inv, g_cue, g_itgt = _decode_mode_invert_6b(
                core, dec, False, rls_vs["m_p2"], rls_vs["q_p2"], val_seen["x2"], eta=0.0, beam_size=int(gates["beam_size"])
            )
            g_im = _eval_invert_metrics(core, g_inv, g_cue, g_itgt, rls_vs["q_p2"])

            # Verified on val_seen (eta tuned strictly on val_seen)
            eta, eta_info = tune_eta_on_val_seen_6b(
                core=core,
                decoder=dec,
                val_seen_pack=val_seen,
                gamma=gamma,
                mdl_lambda=mdl_lam,
                eta_grid=[float(e) for e in gates["eta_grid"]],
                beam_size=int(gates["beam_size"]),
            )
            v_out = _decode_mode_outcome_6b(
                core, dec, True, rls_vs["m_p2"], rls_vs["z_p2"], eta=eta, beam_size=int(gates["beam_size"])
            )
            v_om = _eval_outcome_metrics(core, v_out, rls_vs["z_p2"], val_seen["y2"])
            v_inv, v_cue, v_itgt = _decode_mode_invert_6b(
                core, dec, True, rls_vs["m_p2"], rls_vs["q_p2"], val_seen["x2"], eta=eta, beam_size=int(gates["beam_size"])
            )
            v_im = _eval_invert_metrics(core, v_inv, v_cue, v_itgt, rls_vs["q_p2"])

        rows.append(
            {
                "p_tok_drop": float(p_drop),
                "lambda_dec": float(lam),
                "train": tr_info,
                "gamma": float(gamma),
                "mdl_lambda": float(mdl_lam),
                "val_core_p2_t0_acc": vs_slices["p2_t0"]["acc"],
                "val_core_p2_all_acc": vs_slices["p2_all"]["acc"],
                "val_core_p2_all_nll": vs_slices["p2_all"]["nll"],
                "val_mdl_auroc": float(val_mdl_auroc),
                "val_birth_rate": float(rls_vs["born"].mean()),
                "val_noise_fp_rate": float(rls_vn["born"].mean()),
                "val_probe_ep_combo_acc": float(vs_probe["val_seen"]["episode_combo_acc"]),
                "val_probe_ent_combo_acc": float(vs_probe["val_seen"]["entity_pooled_combo_acc"]),
                "greedy": {
                    "outcome_p2_t0": g_om["p2_t0"],
                    "outcome_p2_all": g_om["p2_all"],
                    "invert_p2_all": g_im["p2_all"],
                },
                "verified": {
                    "eta": float(eta),
                    "outcome_p2_t0": v_om["p2_t0"],
                    "outcome_p2_all": v_om["p2_all"],
                    "invert_p2_all": v_im["p2_all"],
                },
            }
        )

    out = {"seed": p_seed, "splits_touched": ["train", "val_seen", "val_noise"], "configs": rows}
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    (DATA_DIR / "sweep209.json").write_text(json.dumps(out, indent=2) + "\n")
    return out


@torch.no_grad()
def _eval_arm_6b(
    core: AffineStableRLSModel,
    decoder: PrefixARDecoder,
    arm: Arm6bName,
    bundle: Any,
    splits: dict[str, Any],
    gates: dict[str, Any],
    cached_val_rls: tuple[float, float, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    core.eval()
    decoder.eval()
    verified = _is_verified_arm(arm)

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
    if verified:
        eta, eta_info = tune_eta_on_val_seen_6b(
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
            out_toks = _decode_mode_outcome_6b(
                core, decoder, verified, out["m_p2"], out["z_p2"], eta=eta, beam_size=int(gates["beam_size"])
            )
            thought_to_text[sp_name] = _eval_outcome_metrics(core, out_toks, out["z_p2"], sp["y2"])

            inv_toks, cue, inv_tgt = _decode_mode_invert_6b(
                core, decoder, verified, out["m_p2"], out["q_p2"], sp["x2"], eta=eta, beam_size=int(gates["beam_size"])
            )
            invert_held[sp_name] = _eval_invert_metrics(core, inv_toks, cue, inv_tgt, out["q_p2"])

            if sp_name in ("held_seen", "held_novel"):
                determinism_out[sp_name] = _eval_determinism_6b(
                    core,
                    decoder,
                    verified,
                    sp,
                    gamma=gamma,
                    mdl_lambda=mdl_lam,
                    eta=eta,
                    beam_size=int(gates["beam_size"]),
                )

            if sp_name == "held_novel":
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

    tr_x2 = torch.tensor(bundle.train.p2_tokens[:128], dtype=torch.long, device=splits["seen"]["x1"].device)
    tr_x1 = torch.tensor(bundle.train.p1_tokens[:128], dtype=torch.long, device=splits["seen"]["x1"].device)
    tr_rls = infer_rls_thoughts_persistent(core, tr_x1, tr_x2, gamma=gamma, mdl_lambda=mdl_lam)
    tr_inv_toks, tr_cue, tr_inv_tgt = _decode_mode_invert_6b(
        core, decoder, verified, tr_rls["m_p2"], tr_rls["q_p2"], tr_x2, eta=eta, beam_size=int(gates["beam_size"])
    )
    invert_held["train_tpl_0_3"] = _eval_invert_metrics(core, tr_inv_toks, tr_cue, tr_inv_tgt, tr_rls["q_p2"])

    mixed_cat = torch.cat(mixed_all, dim=0)
    core.bank.assert_stable(mixed_cat)
    spectral = core.bank.spectral_report(mixed_cat)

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

    hs_nll = raw_outs["held_seen"]["delta_mdl_nll"]
    hn_nll = raw_outs["held_novel"]["delta_mdl_nll"]
    phys_nll = np.concatenate([hs_nll, hn_nll])
    noise_nll = raw_outs["noise"]["delta_mdl_nll"]
    labels = np.concatenate([np.ones(len(phys_nll), dtype=np.int64), np.zeros(len(noise_nll), dtype=np.int64)])
    labels_hs = np.concatenate([np.ones(len(hs_nll), dtype=np.int64), np.zeros(len(noise_nll), dtype=np.int64)])
    labels_hn = np.concatenate([np.ones(len(hn_nll), dtype=np.int64), np.zeros(len(noise_nll), dtype=np.int64)])
    mdl_audit = {
        "nll_auroc_held_vs_noise": auroc(np.concatenate([phys_nll, noise_nll]), labels),
        "nll_auroc_held_seen_vs_noise": auroc(np.concatenate([hs_nll, noise_nll]), labels_hs),
        "nll_auroc_held_novel_vs_noise": auroc(np.concatenate([hn_nll, noise_nll]), labels_hn),
        "birth_rate_held_seen": float(raw_outs["held_seen"]["born"].mean()),
        "birth_rate_held_novel": float(raw_outs["held_novel"]["born"].mean()),
        "fp_rate_noise": float(raw_outs["noise"]["born"].mean()),
    }

    b_sub = splits["held_seen"]["x1"][:16]
    b_sub2 = splits["held_seen"]["x2"][:16]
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

    # Checkpoint 1: 6b-Detached-PrefixAR (exact Stage 4a ObsFiltered core + PrefixAR(use_fsq=False) with sg)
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

    dec_det, tr_det = train_detached_prefix_ar(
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
    core_drift = max(float((core_4a.state_dict()[k] - v).abs().max().item()) for k, v in core_snap.items())
    assert core_drift == 0.0, f"Frozen core drifted by {core_drift}"

    ev_det_g = _eval_arm_6b(
        core_4a, dec_det, "detached_greedy", bundle, splits, gates, cached_val_rls=(gamma_4a, mdl_4a, val_4a)
    )
    ev_det_g["train"] = {"core": tr_4a, "decoder": tr_det}
    arms_out["detached_greedy"] = ev_det_g

    ev_det_v = _eval_arm_6b(
        core_4a, dec_det, "detached_verified", bundle, splits, gates, cached_val_rls=(gamma_4a, mdl_4a, val_4a)
    )
    ev_det_v["train"] = {"core": tr_4a, "decoder": tr_det}
    arms_out["detached_verified"] = ev_det_v

    # Checkpoint 2: 6b-Joint-PrefixAR (zero FSQ, NO sg in encode_prefix, locked p_tok_drop & lambda_dec)
    core_joint, dec_joint, tr_joint = train_joint_prefix_ar(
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
        p_tok_drop=float(gates["p_tok_drop"]),
        beta_sc=float(gates["beta_sc"]),
        beta_b=float(gates["beta_b"]),
        beta_m_reg=float(gates["beta_m_reg"]),
        beta_obs=float(gates["beta_obs"]),
    )
    core_joint.eval()
    dec_joint.eval()

    gamma_j, mdl_j, val_j = tune_on_validation(
        model=core_joint,
        val_seen_x1=splits["val_seen"]["x1"],
        val_seen_x2=splits["val_seen"]["x2"],
        val_seen_y1=splits["val_seen"]["y1"],
        val_seen_y2=splits["val_seen"]["y2"],
        val_noise_x1=splits["val_noise"]["x1"],
        val_noise_x2=splits["val_noise"]["x2"],
        gamma_grid=[float(g) for g in gates["gamma_grid"]],
    )

    ev_j_g = _eval_arm_6b(
        core_joint, dec_joint, "joint_greedy", bundle, splits, gates, cached_val_rls=(gamma_j, mdl_j, val_j)
    )
    ev_j_g["train"] = tr_joint
    arms_out["joint_greedy"] = ev_j_g

    ev_j_v = _eval_arm_6b(
        core_joint, dec_joint, "joint_verified", bundle, splits, gates, cached_val_rls=(gamma_j, mdl_j, val_j)
    )
    ev_j_v["train"] = tr_joint
    arms_out["joint_verified"] = ev_j_v

    for arm_name, ev in arms_out.items():
        assert ev["core_params"]["non_emb"] == int(gates["core_non_emb_expected"])
        assert ev["dec_params"]["non_emb"] == int(gates["dec_non_emb_expected"])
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

    ref_hs_acc = float((ref_4a["persistent"][1].argmax(-1) == splits["held_seen"]["y2"]).mean())
    det_g_hs_delta = abs(res["arms"]["detached_greedy"]["modes"]["persistent"]["held_seen"]["p2_all"]["acc"] - ref_hs_acc)
    det_v_hs_delta = abs(res["arms"]["detached_verified"]["modes"]["persistent"]["held_seen"]["p2_all"]["acc"] - ref_hs_acc)
    assert det_g_hs_delta == 0.0 and det_v_hs_delta == 0.0

    # Check E_obs_state recovery >= 0.95 on val_seen (10-tok and 7-tok clauses)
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

    # Verify joint gradient flow through PrefixARDecoder6b(detach_prefix=False) into core (m, z, q)
    grad_chk_core = AffineStableRLSModel(vocab_size=bundle.vocab_size, arm="obs_filtered", n_train_entities=24).to(dev)
    grad_chk_dec = PrefixARDecoder6b(detach_prefix=False).to(dev)
    grad_chk_core.train()
    grad_chk_dec.train()
    xb = tr_gpu["p1_x"][:8]
    yb = tr_gpu["p1_y"][:8]
    eb = tr_gpu["ent"][:8]
    _, b_seq, B_seq, o_seq, _, _ = grad_chk_core.affine_rollout(xb)
    m_e = grad_chk_core.train_entity_bank(eb)
    z_hat, _ = grad_chk_core.predict_from_m(b_seq, B_seq, m_e)
    bs, t_len, _ = z_hat.shape
    m_flat = m_e.unsqueeze(1).expand(bs, t_len, D_MU).reshape(bs * t_len, D_MU)
    z_flat = z_hat.reshape(bs * t_len, D_SIGMA)
    q_flat = o_seq.reshape(bs * t_len, D_SIGMA)
    out_tgt = build_outcome_targets(yb, lookup).reshape(bs * t_len, OUTCOME_TARGET_LEN)
    cue, inv_tgt = build_invert_cue_and_targets(xb)
    l_out = nn.functional.cross_entropy(
        grad_chk_dec.forward_outcome(m_flat, z_flat, out_tgt).reshape(-1, DEC_VOCAB_SIZE), out_tgt.reshape(-1)
    )
    l_inv = nn.functional.cross_entropy(
        grad_chk_dec.forward_invert(
            m_flat, q_flat, cue.reshape(bs * t_len, INVERT_CUE_LEN), inv_tgt.reshape(bs * t_len, INVERT_TARGET_LEN)
        ).reshape(-1, DEC_VOCAB_SIZE),
        inv_tgt.reshape(-1),
    )
    (0.5 * (l_out + l_inv)).backward()
    joint_m_grad_norm = float(grad_chk_core.train_entity_bank.weight.grad.abs().max().item())
    joint_obs_grad_norm = max(
        float(p.grad.abs().max().item()) for p in grad_chk_core.obs_trunk.parameters() if p.grad is not None
    )
    assert joint_m_grad_norm > 0.0 and joint_obs_grad_norm > 0.0, "Joint PrefixAR gradients failed to reach core"

    # Hook checks: no_grad inside RLS and verifier + TOK_SEP never fed to E_obs + 100% repeat inference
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
        use_fsq=False,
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
                eta=1.0,
                beam_size=int(gates["beam_size"]),
            )
            tok_run2, _, _, _ = dec_chk.generate_beam_verified(
                core=standalone_core,
                m=inf_a["m_p2"][:16, 0, :],
                z=inf_a["z_p2"][:16, 0, :],
                z_target=inf_a["z_p2"][:16, 0, :],
                mode=MODE_OUTCOME,
                gen_len=OUTCOME_TARGET_LEN,
                eta=1.0,
                beam_size=int(gates["beam_size"]),
            )
    finally:
        h_rls.remove()
        h_ver.remove()
        h_emb.remove()

    assert grad_rls and not any(grad_rls), f"RLS ran with grad enabled: {grad_rls}"
    assert grad_ver and not any(grad_ver), f"Verifier ran with grad enabled: {grad_ver}"
    assert sum(sep_seen) == 0, f"TOK_SEP=5 entered core.emb {sum(sep_seen)} times!"
    verified_repeat_pct = float((tok_run1 == tok_run2).float().mean().item() * 100.0)
    assert verified_repeat_pct == 100.0, f"Verified repeatability={verified_repeat_pct}%"

    # y_test scramble invariance check
    splits["held_seen"]["y1"] = np.random.default_rng(123).permutation(splits["held_seen"]["y1"])
    inf_scram = infer_rls_thoughts_persistent(
        standalone_core, splits["held_seen"]["x1"][:16], splits["held_seen"]["x2"][:16], gamma=1.0, mdl_lambda=0.0
    )
    y_test_scramble_gap = float(np.max(np.abs(inf_a["m_p1_star"] - inf_scram["m_p1_star"])))
    assert y_test_scramble_gap == 0.0

    # Also verify full run_seed determinism on seed 209 (repeat=True)
    res_rep = run_seed(p_seed, repeat=True)
    rep_gap_209 = 0.0
    for ak in ("detached_greedy", "detached_verified", "joint_greedy", "joint_verified"):
        for sp_k in ("held_seen", "held_novel"):
            for sl_k in ("p2_t0", "p2_all"):
                for mk in ("valid_grammar", "roundtrip_thought_match", "e2e_state_acc"):
                    rep_gap_209 = max(
                        rep_gap_209,
                        abs(
                            float(res["arms"][ak]["thought_to_text"][sp_k][sl_k][mk])
                            - float(res_rep["arms"][ak]["thought_to_text"][sp_k][sl_k][mk])
                        ),
                    )
    assert rep_gap_209 == 0.0, f"Seed 209 repeat inference gap={rep_gap_209}"

    summary: dict[str, Any] = {
        "plumbing": "ok",
        "gate_hash": res["gate_hash"],
        "world_sha": res["world_sha"],
        "locked_lambda_dec": float(gates["lambda_dec"]),
        "locked_p_tok_drop": float(gates["p_tok_drop"]),
        "compute": res["compute"],
        "peak_vram_mib": float(res["peak_vram_bytes"] / (1024 * 1024)),
        "wall_clock_s": res["wall_clock_s"],
        "rls_impl_delta": rls_impl_delta,
        "detached_core_delta": float(max(det_g_hs_delta, det_v_hs_delta)),
        "frozen_core_drift": res["frozen_core_drift"],
        "joint_m_grad_max": joint_m_grad_norm,
        "joint_obs_grad_max": joint_obs_grad_norm,
        "rls_no_grad_verified": True,
        "verifier_no_grad_verified": True,
        "tok_sep_never_fed_to_eobs": True,
        "y_test_scramble_gap": y_test_scramble_gap,
        "e_obs_val_10tok_acc": e_obs_val_10tok_acc,
        "e_obs_val_7tok_acc": e_obs_val_7tok_acc,
        "verified_repeatability_pct": verified_repeat_pct,
        "seed209_repeat_gap": rep_gap_209,
    }
    for ak in ("detached_greedy", "detached_verified", "joint_greedy", "joint_verified"):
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


def _aggregate_trait_probe(loaded: list[dict[str, Any]], arm_k: str) -> tuple[dict[str, Any], dict[str, Any]]:
    out: dict[str, Any] = {}
    per_seed: dict[str, Any] = {}
    for top_k in ("train_bit_acc", "train_combo_acc"):
        vals = [float(r["arms"][arm_k]["trait_probe_p12"][top_k]) for r in loaded]
        out[top_k] = float(np.mean(vals))
        per_seed[top_k] = vals
    for sp_k in ("seen", "held_seen", "held_novel"):
        out[sp_k] = {}
        per_seed[sp_k] = {}
        for fld in (
            "mean_m_norm",
            "episode_bit_acc",
            "episode_combo_acc",
            "entity_pooled_bit_acc",
            "entity_pooled_combo_acc",
        ):
            vals = [float(r["arms"][arm_k]["trait_probe_p12"][sp_k][fld]) for r in loaded]
            out[sp_k][fld] = float(np.mean(vals))
            out[sp_k][f"{fld}_std"] = float(np.std(vals, ddof=1))
            per_seed[sp_k][fld] = vals
    return out, per_seed


def judge_scorecard() -> dict[str, Any]:
    gates = load_gates()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in gates["seeds"]]
    loaded = [json.loads(_seed_path(s).read_text()) for s in seeds]
    rep = json.loads(_seed_path(int(gates["repeat_seed"]), repeat=True).read_text())
    blind = json.loads(_seed_path(int(gates["blind_seed"])).read_text())
    s51 = loaded[0]

    arm_keys: tuple[Arm6bName, ...] = (
        "detached_greedy",
        "detached_verified",
        "joint_greedy",
        "joint_verified",
    )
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

    # Load locked Stage 4a & Stage 6a 10-seed anchors (NEVER retrain)
    a4_rls = json.loads((STORE_DOCS / "stage4a-rls-numbers.json").read_text())
    assert list(a4_rls["seeds"]) == seeds
    anc_4a_obs = a4_rls["pooled"]["arms"]["obs_filtered"]

    a6_t2t = json.loads((STORE_DOCS / "stage6a-thought-to-text-numbers.json").read_text())
    assert list(a6_t2t["seeds"]) == seeds
    anc_6a_arms = a6_t2t["pooled"]["arms"]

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
        mdl_agg: dict[str, float] = {}
        per_seed_mdl: dict[str, list[float]] = {}
        for k in mdl_keys:
            vals = [float(r["arms"][arm_k]["mdl"][k]) for r in loaded]
            mdl_agg[k] = float(np.mean(vals))
            mdl_agg[f"{k}_std"] = float(np.std(vals, ddof=1))
            per_seed_mdl[k] = vals

        probe_agg, per_seed_probe = _aggregate_trait_probe(loaded, arm_k)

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
            "per_seed_mdl": per_seed_mdl,
            "trait_probe_p12": probe_agg,
            "per_seed_trait_probe_p12": per_seed_probe,
            "val_selections": [r["arms"][arm_k]["val_selection"] for r in loaded],
            "sample_held_novel_sentences_seed51": s51["arms"][arm_k]["sample_held_novel_sentences"],
        }

    # Exact 0.0 core delta between Detached Greedy and Detached Verified (shared frozen core),
    # and record cross-GPU difference vs locked RTX 3060 Stage 4a ObsFiltered anchor.
    detached_internal_core_delta = 0.0
    for sp_k in ("seen", "held_seen", "held_novel", "noise"):
        for sl_k in ("p2_t0", "p2_all"):
            a = pooled_arms["detached_greedy"]["modes"]["persistent"][sp_k][sl_k]["acc"]
            b = pooled_arms["detached_verified"]["modes"]["persistent"][sp_k][sl_k]["acc"]
            detached_internal_core_delta = max(detached_internal_core_delta, abs(a - b))
    assert detached_internal_core_delta == 0.0

    core_delta_vs_4a = {}
    for arm_k in arm_keys:
        max_d = 0.0
        for sp_k in ("held_seen", "held_novel"):
            for sl_k in ("p2_t0", "p2_all"):
                a = pooled_arms[arm_k]["modes"]["persistent"][sp_k][sl_k]["acc"]
                b = anc_4a_obs["modes"]["persistent"][sp_k][sl_k]["acc"]
                max_d = max(max_d, abs(a - b))
        core_delta_vs_4a[arm_k] = float(max_d)

    # Check 6b-Detached Greedy vs locked 6a-Detached-PrefixAR delta
    detached_greedy_vs_6a_delta = 0.0
    for sp_k in ("held_seen", "held_novel"):
        for sl_k in ("p2_t0", "p2_all"):
            for mk in ("valid_grammar", "roundtrip_thought_match", "e2e_state_acc"):
                a = pooled_arms["detached_greedy"]["thought_to_text"][sp_k][sl_k][mk]
                b = anc_6a_arms["detached_prefix_ar"]["thought_to_text"][sp_k][sl_k][mk]
                detached_greedy_vs_6a_delta = max(detached_greedy_vs_6a_delta, abs(a - b))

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

    def _get_arm_dict(name: str) -> dict[str, Any]:
        if name in pooled_arms:
            return pooled_arms[name]
        if name.startswith("6a:"):
            return anc_6a_arms[name.split(":", 1)[1]]
        if name == "4a:obs_filtered":
            return anc_4a_obs
        raise KeyError(name)

    wilcoxon: dict[str, Any] = {
        "core_vs_4a_obs": {},
        "mdl_and_probe": {},
        "t2t_pairwise": {},
        "invert_pairwise": {},
        "determinism_pairwise": {},
    }

    # Core preservation & dynamics comparisons (vs 4a-RLS-ObsFiltered and 6a-Joint-PosMLP)
    for label, a_ref, b_ref in [
        ("6b_joint_vs_4a_obs", "joint_verified", "4a:obs_filtered"),
        ("6b_joint_vs_6a_joint_posmlp", "joint_verified", "6a:joint_posmlp"),
        ("6b_joint_vs_6a_detached_prefix_ar", "joint_verified", "6a:detached_prefix_ar"),
        ("6b_joint_vs_6b_detached", "joint_verified", "detached_verified"),
    ]:
        da = _get_arm_dict(a_ref)
        db = _get_arm_dict(b_ref)
        wilcoxon["core_vs_4a_obs"][label] = {}
        for sp_k in ("seen", "held_seen", "held_novel", "noise"):
            wilcoxon["core_vs_4a_obs"][label][sp_k] = {
                sl_k: {
                    "acc": _wx(
                        da["per_seed_modes"]["persistent"][sp_k][sl_k]["acc"],
                        db["per_seed_modes"]["persistent"][sp_k][sl_k]["acc"],
                    ),
                    "nll": _wx(
                        da["per_seed_modes"]["persistent"][sp_k][sl_k]["nll"],
                        db["per_seed_modes"]["persistent"][sp_k][sl_k]["nll"],
                    ),
                }
                for sl_k in ("p2_t0", "p2_all")
            }

    # MDL & Held-Novel Trait Probe vs 4a-RLS-ObsFiltered (and 6b-Detached)
    for label, a_ref, b_ref in [
        ("6b_joint_vs_4a_obs", "joint_verified", "4a:obs_filtered"),
        ("6b_joint_vs_6b_detached", "joint_verified", "detached_verified"),
    ]:
        da = _get_arm_dict(a_ref)
        db = _get_arm_dict(b_ref)
        mdl_cmp = {
            "nll_auroc_held_vs_noise": _wx(
                da["per_seed_mdl"]["nll_auroc_held_vs_noise"],
                db["per_seed_mdl"]["nll_auroc_held_vs_noise"],
            ),
            "birth_rate_held_seen": _wx(
                da["per_seed_mdl"]["birth_rate_held_seen"],
                db["per_seed_mdl"]["birth_rate_held_seen"],
            ),
            "birth_rate_held_novel": _wx(
                da["per_seed_mdl"]["birth_rate_held_novel"],
                db["per_seed_mdl"]["birth_rate_held_novel"],
            ),
            "fp_rate_noise": _wx(
                da["per_seed_mdl"]["fp_rate_noise"],
                db["per_seed_mdl"]["fp_rate_noise"],
            ),
        }
        if a_ref in pooled_arms and b_ref in pooled_arms:
            probe_cmp = {
                fld: _wx(
                    da["per_seed_trait_probe_p12"]["held_novel"][fld],
                    db["per_seed_trait_probe_p12"]["held_novel"][fld],
                )
                for fld in ("episode_bit_acc", "episode_combo_acc", "entity_pooled_bit_acc", "entity_pooled_combo_acc")
            }
        else:
            probe_cmp = {}
        wilcoxon["mdl_and_probe"][label] = {"mdl": mdl_cmp, "held_novel_probe": probe_cmp}

    # Thought-to-text, invert, determinism paired Wilcoxon tests (including required cross-stage & within-stage pairs)
    t2t_pairs = [
        ("6b_detached_verified_vs_6a_detached_prefix_ar", "detached_verified", "6a:detached_prefix_ar"),
        ("6b_detached_verified_vs_6a_fsq_verified", "detached_verified", "6a:detached_prefix_ar_fsq_verified"),
        ("6b_joint_verified_vs_6a_joint_posmlp", "joint_verified", "6a:joint_posmlp"),
        ("6b_joint_verified_vs_6a_detached_prefix_ar", "joint_verified", "6a:detached_prefix_ar"),
        ("6b_detached_verified_vs_6b_detached_greedy", "detached_verified", "detached_greedy"),
        ("6b_joint_verified_vs_6b_joint_greedy", "joint_verified", "joint_greedy"),
        ("6b_joint_verified_vs_6b_detached_verified", "joint_verified", "detached_verified"),
        ("6b_joint_greedy_vs_6b_detached_greedy", "joint_greedy", "detached_greedy"),
    ]
    for pname, ak_a, ak_b in t2t_pairs:
        da = _get_arm_dict(ak_a)
        db = _get_arm_dict(ak_b)
        wilcoxon["t2t_pairwise"][pname] = {}
        wilcoxon["invert_pairwise"][pname] = {}
        wilcoxon["determinism_pairwise"][pname] = {}
        for sp_k in ("held_seen", "held_novel"):
            wilcoxon["t2t_pairwise"][pname][sp_k] = {}
            for sl_k in ("p2_t0", "p2_all"):
                wilcoxon["t2t_pairwise"][pname][sp_k][sl_k] = {
                    fld: _wx(
                        da["per_seed_t2t"][sp_k][sl_k][fld],
                        db["per_seed_t2t"][sp_k][sl_k][fld],
                    )
                    for fld in ("valid_grammar", "roundtrip_thought_match", "roundtrip_l2_mean", "e2e_state_acc")
                }
            wilcoxon["invert_pairwise"][pname][sp_k] = {
                sl_k: {
                    fld: _wx(
                        da["per_seed_inv"][sp_k][sl_k][fld],
                        db["per_seed_inv"][sp_k][sl_k][fld],
                    )
                    for fld in ("tok_acc", "roundtrip_state_match")
                }
                for sl_k in ("p2_t0", "p2_all")
            }
            wilcoxon["determinism_pairwise"][pname][sp_k] = {
                fld: _wx(
                    da["per_seed_det"][sp_k][fld],
                    db["per_seed_det"][sp_k][fld],
                )
                for fld in ("perm_byte_match_p2_t0", "cross_ep_byte_match_p2_t0", "cross_ep_state_match_p2_t0")
            }

        # Also compare train_tpl_0_3 invert tok_acc
        wilcoxon["invert_pairwise"][pname]["train_tpl_0_3"] = {
            "p2_all": {
                fld: _wx(
                    da["per_seed_inv"]["train_tpl_0_3"]["p2_all"][fld],
                    db["per_seed_inv"]["train_tpl_0_3"]["p2_all"][fld],
                )
                for fld in ("tok_acc", "roundtrip_state_match")
            }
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
        "locked_lambda_dec": float(gates["lambda_dec"]),
        "locked_p_tok_drop": float(gates["p_tok_drop"]),
        "seeds": seeds,
        "gpu_name": rep_comp["gpu_name"],
        "cuda_version": rep_comp["cuda_version"],
        "torch": rep_comp["torch"],
        "max_workers": 4,
        "threads": 1,
        "peak_vram_bytes": peak_vram,
        "peak_vram_mib": float(peak_vram / (1024 * 1024)),
        "wall_clock_seconds": float(pool_wall),
        "sum_seed_seconds": float(total_wall),
        "repeat_gap": float(max_rep_gap),
        "core_delta_vs_4a_obs": core_delta_vs_4a,
        "detached_greedy_vs_6a_delta": float(detached_greedy_vs_6a_delta),
        "public_beat_claim": False,
        "is_general_model": False,
        "anchors_used": {
            "stage4a_obs_filtered": str(STORE_DOCS / "stage4a-rls-numbers.json"),
            "stage6a_thought_to_text": str(STORE_DOCS / "stage6a-thought-to-text-numbers.json"),
            "stage4a_gate_hash": a4_rls["gate_hash"],
            "stage6a_gate_hash": a6_t2t["gate_hash"],
        },
        "anchor_summaries": {
            "4a_obs_filtered": {
                "modes_persistent": anc_4a_obs["modes"]["persistent"],
                "mdl": anc_4a_obs["mdl"],
                "trait_probe_p12": anc_4a_obs["trait_probe_p12"],
            },
            "6a_joint_posmlp": {
                "modes_persistent": anc_6a_arms["joint_posmlp"]["modes"]["persistent"],
                "thought_to_text": anc_6a_arms["joint_posmlp"]["thought_to_text"],
                "invert_held": anc_6a_arms["joint_posmlp"]["invert_held"],
                "determinism": anc_6a_arms["joint_posmlp"]["determinism"],
                "mdl": anc_6a_arms["joint_posmlp"]["mdl"],
            },
            "6a_detached_prefix_ar": {
                "modes_persistent": anc_6a_arms["detached_prefix_ar"]["modes"]["persistent"],
                "thought_to_text": anc_6a_arms["detached_prefix_ar"]["thought_to_text"],
                "invert_held": anc_6a_arms["detached_prefix_ar"]["invert_held"],
                "determinism": anc_6a_arms["detached_prefix_ar"]["determinism"],
                "mdl": anc_6a_arms["detached_prefix_ar"]["mdl"],
            },
            "6a_fsq_verified": {
                "modes_persistent": anc_6a_arms["detached_prefix_ar_fsq_verified"]["modes"]["persistent"],
                "thought_to_text": anc_6a_arms["detached_prefix_ar_fsq_verified"]["thought_to_text"],
                "invert_held": anc_6a_arms["detached_prefix_ar_fsq_verified"]["invert_held"],
                "determinism": anc_6a_arms["detached_prefix_ar_fsq_verified"]["determinism"],
                "mdl": anc_6a_arms["detached_prefix_ar_fsq_verified"]["mdl"],
            },
        },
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
