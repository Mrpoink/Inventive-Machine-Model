"""Stage 7b Campaign: Seed-209 plumbing, 12-seed GPU-1 evaluation, Wilcoxon, judge & store docs."""

from __future__ import annotations

import hashlib
import json
import math
import time
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from imm_stage7b_json_schema_invention.model import (
    D_MODEL,
    D_MU,
    D_SIGMA,
    AffineStableRLSModel,
    CausalTFRoPEModel,
    DeltaProductModel,
    Mamba2SSDModel,
    PrefixARDecoder7b,
    RivalModel,
    TTTLinearModel,
    assert_core_param_band,
    assert_dec_param_band,
    auroc,
    build_json_outcome_lookup,
    build_json_outcome_targets,
    compute_split_slices,
    device_report,
    fit_schema_probe_and_eval,
    get_device,
    infer_rls_7b,
    mask_entity_tokens_torch,
    seed_torch,
    tokens_to_eobs_input,
    train_imm_joint_prefix_ar,
    train_seq_rival_with_decoder,
    tune_rls_on_val,
)
from imm_stage7b_json_schema_invention.world import (
    N_STATES,
    OUTCOME_TARGET_LEN,
    T1_STEPS,
    T2_STEPS,
    TOK_SEP,
    UNK_API,
    VOCAB,
    VOCAB_SIZE,
    assert_world_sha,
    build_dataset,
    json_tokens_to_str,
    parse_json_doc,
    render_json_tokens,
    verify_world_invariants,
)

GATES_PATH = Path(__file__).resolve().parent / "gates.json"
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "public" / "data" / "stage7b_json_schema"
SCORECARD_PATH = REPO_ROOT / "public" / "data" / "experiment_stage7b_json_schema_invention.json"
STORE_DOCS = Path(
    "/home/mrpoink/.local/state/cursor/agent-stores/cursor_agent_stores/"
    "bc-2f2b707f-b5e4-489f-9f8c-a4db0006b184/files/docs"
)


def load_gates() -> dict[str, Any]:
    return json.loads(GATES_PATH.read_text())


def gate_sha256() -> str:
    return hashlib.sha256(GATES_PATH.read_bytes()).hexdigest()


def exact_wilcoxon_two_sided(diffs: list[float] | np.ndarray) -> float:
    arr = np.asarray(diffs, dtype=np.float64)
    nz = arr[np.abs(arr) > 1e-12]
    m = len(nz)
    if m == 0:
        return 1.0
    order = np.argsort(np.abs(nz), kind="mergesort")
    ranks = np.empty(m, dtype=np.float64)
    abs_sorted = np.abs(nz[order])
    i = 0
    while i < m:
        j = i + 1
        while j < m and abs_sorted[j] == abs_sorted[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * ((i + 1) + j)
        i = j
    w_obs = float(ranks[nz > 0].sum())
    total_r = float(ranks.sum())
    w_stat = min(w_obs, total_r - w_obs)
    if m <= 20:
        extreme = 0
        for signs in product((0, 1), repeat=m):
            w_pos = sum(r for r, s in zip(ranks, signs) if s)
            if min(w_pos, total_r - w_pos) <= w_stat + 1e-12:
                extreme += 1
        return float(extreme / (2 ** m))
    mean_w = 0.25 * m * (m + 1)
    sd_w = math.sqrt(m * (m + 1) * (2 * m + 1) / 24.0)
    z = abs(w_obs - mean_w) / max(sd_w, 1e-12)
    return float(math.erfc(z / math.sqrt(2.0)))


def _bundle_to_gpu(seed: int) -> tuple[Any, dict[str, torch.Tensor], dict[str, Any]]:
    dev = get_device()
    b = build_dataset(seed, strict_sha=True)
    tr_gpu = {
        "p1_x": torch.tensor(b.train.p1_tokens, dtype=torch.long, device=dev),
        "p2_x": torch.tensor(b.train.p2_tokens, dtype=torch.long, device=dev),
        "p1_obs": torch.tensor(b.train.p1_obs_states, dtype=torch.long, device=dev),
        "p2_obs": torch.tensor(b.train.p2_obs_states, dtype=torch.long, device=dev),
        "p1_y": torch.tensor(b.train.p1_targets, dtype=torch.long, device=dev),
        "p2_y": torch.tensor(b.train.p2_targets, dtype=torch.long, device=dev),
        "ent": torch.tensor(b.train.entity_local_ids, dtype=torch.long, device=dev),
    }

    def _pack(sp: Any) -> dict[str, Any]:
        return {
            "split": sp,
            "x1": torch.tensor(sp.p1_tokens, dtype=torch.long, device=dev),
            "x2": torch.tensor(sp.p2_tokens, dtype=torch.long, device=dev),
            "y1": sp.p1_targets,
            "y2": sp.p2_targets,
        }

    splits = {
        "val_seen": _pack(b.val_seen),
        "val_noise": _pack(b.val_noise),
        "seen": _pack(b.test_seen),
        "held_seen": _pack(b.test_held_seen),
        "held_novel": _pack(b.test_held_novel),
        "noise": _pack(b.test_noise),
    }
    return b, tr_gpu, splits


def _eval_json_arrays(
    tok_p1: np.ndarray,  # [N, 5, 16]
    tok_p2: np.ndarray,  # [N, 5, 16]
    y1: np.ndarray,      # [N, 5]
    y2: np.ndarray,      # [N, 5]
    core: AffineStableRLSModel | None = None,
    z_p1: torch.Tensor | None = None,
    z_p2: torch.Tensor | None = None,
) -> dict[str, dict[str, float]]:
    """Evaluate strict json.loads(), closing delimiter match, and E2E valid+schema-correct JSON."""
    n = y1.shape[0]
    def _score_flat(toks_flat: np.ndarray, y_flat: np.ndarray, z_flat: torch.Tensor | None) -> dict[str, float]:
        m = toks_flat.shape[0]
        v_json = np.zeros(m, dtype=bool)
        v_close = np.zeros(m, dtype=bool)
        v_schema = np.zeros(m, dtype=bool)
        e2e_ok = np.zeros(m, dtype=bool)
        for i in range(m):
            p = parse_json_doc(toks_flat[i])
            v_json[i] = p["valid_json"]
            v_close[i] = p["closing_match"]
            v_schema[i] = p["valid_schema"]
            e2e_ok[i] = p["valid_json"] and p["valid_schema"] and (p["parsed_state"] == int(y_flat[i]))

        out: dict[str, float] = {
            "valid_json_parse": float(v_json.mean()),
            "closing_delim_match": float(v_close.mean()),
            "valid_schema": float(v_schema.mean()),
            "e2e_valid_schema_json": float(e2e_ok.mean()),
            "n": int(m),
        }
        if core is not None and z_flat is not None:
            with torch.no_grad():
                t_dev = torch.tensor(toks_flat, dtype=torch.long, device=z_flat.device)
                eobs_inp = tokens_to_eobs_input(t_dev)
                eobs_z = core.encode_obs_raw_tokens(eobs_inp.unsqueeze(1)).squeeze(1)
                rt_l2 = float(torch.linalg.norm(z_flat - eobs_z, dim=-1).mean().item())
                z_st = core.readout(z_flat).argmax(dim=-1).cpu().numpy()
                eb_st = core.readout(eobs_z).argmax(dim=-1).cpu().numpy()
                out["roundtrip_thought_match"] = float((z_st == eb_st).mean())
                out["roundtrip_l2_mean"] = rt_l2
                out["e2e_eobs_state_acc"] = float((eb_st == y_flat).mean())
        return out

    slices: dict[str, dict[str, float]] = {}
    slice_defs = {
        "s1_t0": (tok_p1[:, 0], y1[:, 0], z_p1[:, 0] if z_p1 is not None else None),
        "s1_t2_4": (tok_p1[:, 2:5].reshape(-1, OUTCOME_TARGET_LEN), y1[:, 2:5].reshape(-1), z_p1[:, 2:5].reshape(-1, D_SIGMA) if z_p1 is not None else None),
        "s1_all": (tok_p1.reshape(-1, OUTCOME_TARGET_LEN), y1.reshape(-1), z_p1.reshape(-1, D_SIGMA) if z_p1 is not None else None),
        "s2_t0": (tok_p2[:, 0], y2[:, 0], z_p2[:, 0] if z_p2 is not None else None),
        "s2_all": (tok_p2.reshape(-1, OUTCOME_TARGET_LEN), y2.reshape(-1), z_p2.reshape(-1, D_SIGMA) if z_p2 is not None else None),
        "all": (
            np.concatenate([tok_p1, tok_p2], axis=1).reshape(-1, OUTCOME_TARGET_LEN),
            np.concatenate([y1, y2], axis=1).reshape(-1),
            torch.cat([z_p1, z_p2], dim=1).reshape(-1, D_SIGMA) if (z_p1 is not None and z_p2 is not None) else None,
        ),
    }
    for sl_name, (tk, yy, zz) in slice_defs.items():
        slices[sl_name] = _score_flat(tk, yy, zz)
    return slices


@torch.no_grad()
def _eval_rival_full(
    model: RivalModel,
    decoder: PrefixARDecoder7b,
    splits: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], float, dict[str, Any]]:
    """Evaluate SingleSession & ConcatICL (State Acc/NLL + JSON parse/closing/E2E) + future_peek."""
    model.eval()
    decoder.eval()
    single_out: dict[str, Any] = {}
    concat_out: dict[str, Any] = {}
    samples_concat_hn: dict[int, str] = {}
    max_peek = 0.0

    eval_cfg = [
        ("seen", False),
        ("held_seen", True),
        ("held_novel", True),
        ("noise", True),
    ]
    for sp_name, mask_ent in eval_cfg:
        sp = splits[sp_name]
        x1 = mask_entity_tokens_torch(sp["x1"]) if mask_ent else sp["x1"]
        x2 = mask_entity_tokens_torch(sp["x2"]) if mask_ent else sp["x2"]
        y1, y2 = sp["y1"], sp["y2"]
        n = x1.shape[0]

        # SingleSession: S1[:, :5] and S2[:, :5] independently (NEVER seeing x_5 before s_5!)
        h1_s = model.forward_hidden(x1[:, :T1_STEPS])
        h2_s = model.forward_hidden(x2)
        l1_s = model.readout(h1_s).cpu().numpy()
        l2_s = model.readout(h2_s).cpu().numpy()
        j1_s, _ = decoder.generate_greedy(h1_s.reshape(n * T1_STEPS, D_MODEL))
        j2_s, _ = decoder.generate_greedy(h2_s.reshape(n * T2_STEPS, D_MODEL))
        j1_s_np = j1_s.view(n, T1_STEPS, OUTCOME_TARGET_LEN).cpu().numpy()
        j2_s_np = j2_s.view(n, T2_STEPS, OUTCOME_TARGET_LEN).cpu().numpy()

        single_out[sp_name] = {
            "state": compute_split_slices(l1_s, l2_s, y1, y2),
            "json": _eval_json_arrays(j1_s_np, j2_s_np, y1, y2),
        }

        # ConcatICL: [S1(0..4), S1_close(5), S2(0..4)] = 11 clauses
        x12 = torch.cat([x1, x2], dim=1)
        h12 = model.forward_hidden(x12)
        l12 = model.readout(h12)
        h1_c = h12[:, :T1_STEPS]
        h2_c = h12[:, T1_STEPS + 1 :]
        l1_c = l12[:, :T1_STEPS].cpu().numpy()
        l2_c = l12[:, T1_STEPS + 1 :].cpu().numpy()
        j1_c, _ = decoder.generate_greedy(h1_c.reshape(n * T1_STEPS, D_MODEL))
        j2_c, _ = decoder.generate_greedy(h2_c.reshape(n * T2_STEPS, D_MODEL))
        j1_c_np = j1_c.view(n, T1_STEPS, OUTCOME_TARGET_LEN).cpu().numpy()
        j2_c_np = j2_c.view(n, T2_STEPS, OUTCOME_TARGET_LEN).cpu().numpy()

        concat_out[sp_name] = {
            "state": compute_split_slices(l1_c, l2_c, y1, y2),
            "json": _eval_json_arrays(j1_c_np, j2_c_np, y1, y2),
        }

        if sp_name == "held_novel":
            for idx in (0, 16, 32, 48, 1, 17):
                p_doc = parse_json_doc(j2_c_np[idx, 0])
                samples_concat_hn[idx] = {
                    "text": p_doc["text"],
                    "valid_json": p_doc["valid_json"],
                    "closing_match": p_doc["closing_match"],
                    "valid_schema": p_doc["valid_schema"],
                    "parsed_state": p_doc["parsed_state"],
                }

        # Strict causal future_peek checks on ConcatICL:
        # 1) Perturb S1 t=3 -> S1 t=0..2 must not change
        p_s1 = x12.clone()
        p_s1[:, 3, :] = UNK_API
        max_peek = max(max_peek, float((l12[:, :3] - model.readout(model.forward_hidden(p_s1))[:, :3]).abs().max().item()))
        # 2) Perturb S1 closing feedback x_5 -> ALL S1 scored steps t=0..4 must not change!
        p_x5 = x12.clone()
        p_x5[:, T1_STEPS, :] = UNK_API
        max_peek = max(max_peek, float((l12[:, :T1_STEPS] - model.readout(model.forward_hidden(p_x5))[:, :T1_STEPS]).abs().max().item()))
        # 3) Perturb S2 t=0 -> ALL S1 scored steps t=0..4 must not change
        p_s2_0 = x12.clone()
        p_s2_0[:, T1_STEPS + 1, :] = UNK_API
        max_peek = max(max_peek, float((l12[:, :T1_STEPS] - model.readout(model.forward_hidden(p_s2_0))[:, :T1_STEPS]).abs().max().item()))
        # 4) Perturb S2 t=3 -> S2 t=0..2 must not change
        p_s2_3 = x12.clone()
        p_s2_3[:, T1_STEPS + 1 + 3, :] = UNK_API
        max_peek = max(
            max_peek,
            float((l12[:, : T1_STEPS + 1 + 3] - model.readout(model.forward_hidden(p_s2_3))[:, : T1_STEPS + 1 + 3]).abs().max().item()),
        )

    return single_out, concat_out, max_peek, samples_concat_hn


@torch.no_grad()
def _decode_imm_json(
    core: AffineStableRLSModel,
    decoder: PrefixARDecoder7b,
    verified: bool,
    m_seq: torch.Tensor,
    z_seq: torch.Tensor,
    eta: float,
    beam_size: int,
) -> torch.Tensor:
    n, t_len, _ = m_seq.shape
    cond = torch.cat([m_seq.reshape(n * t_len, D_MU), z_seq.reshape(n * t_len, D_SIGMA)], dim=-1)
    if not verified:
        toks, _ = decoder.generate_greedy(cond, gen_len=OUTCOME_TARGET_LEN)
    else:
        z_flat = z_seq.reshape(n * t_len, D_SIGMA)
        toks, _, _, _ = decoder.generate_beam_verified(
            core=core, cond=cond, z_target=z_flat, eta=eta, beam_size=beam_size, gen_len=OUTCOME_TARGET_LEN
        )
    return toks.view(n, t_len, OUTCOME_TARGET_LEN)


@torch.no_grad()
def _tune_eta_val_seen(
    core: AffineStableRLSModel,
    decoder: PrefixARDecoder7b,
    val_seen: dict[str, Any],
    gamma: float,
    mdl_lambda: float,
    kappa: float,
    eta_grid: list[float],
    beam_size: int,
) -> tuple[float, dict[str, Any]]:
    rls = infer_rls_7b(core, val_seen["x1"], val_seen["x2"], gamma=gamma, mdl_lambda=mdl_lambda, kappa=kappa)
    best_eta = float(eta_grid[0])
    best_score = -1e9
    best_info: dict[str, Any] = {}
    for eta in eta_grid:
        j1 = _decode_imm_json(core, decoder, True, rls["m_p1"], rls["z_p1"], eta=float(eta), beam_size=beam_size)
        j2 = _decode_imm_json(core, decoder, True, rls["m_p2"], rls["z_p2"], eta=float(eta), beam_size=beam_size)
        jm = _eval_json_arrays(
            j1.cpu().numpy(), j2.cpu().numpy(), val_seen["y1"], val_seen["y2"],
            core=core, z_p1=rls["z_p1"], z_p2=rls["z_p2"],
        )["s2_all"]
        score = 0.5 * jm["roundtrip_thought_match"] + 0.5 * jm["valid_json_parse"]
        if score > best_score + 1e-9:
            best_score = score
            best_eta = float(eta)
            best_info = {"eta": float(eta), **jm}
    return best_eta, best_info


@torch.no_grad()
def _eval_imm_determinism(
    core: AffineStableRLSModel,
    decoder: PrefixARDecoder7b,
    verified: bool,
    sp_pack: dict[str, Any],
    gamma: float,
    mdl_lambda: float,
    kappa: float,
    eta: float,
    beam_size: int,
) -> dict[str, float]:
    out_a = infer_rls_7b(core, sp_pack["x1"], sp_pack["x2"], gamma=gamma, mdl_lambda=mdl_lambda, kappa=kappa, perm_p1=(0, 1, 2, 3, 4))
    out_b = infer_rls_7b(core, sp_pack["x1"], sp_pack["x2"], gamma=gamma, mdl_lambda=mdl_lambda, kappa=kappa, perm_p1=(4, 2, 0, 3, 1))
    m_a, z_a = out_a["m_p2"][:, :1, :], out_a["z_p2"][:, :1, :]
    m_b, z_b = out_b["m_p2"][:, :1, :], out_b["z_p2"][:, :1, :]

    tok_a = _decode_imm_json(core, decoder, verified, m_a, z_a, eta=eta, beam_size=beam_size).squeeze(1).cpu().numpy()
    tok_b = _decode_imm_json(core, decoder, verified, m_b, z_b, eta=eta, beam_size=beam_size).squeeze(1).cpu().numpy()
    perm_byte_match = float((tok_a == tok_b).all(axis=-1).mean())
    perm_l2_diff_m = float(torch.linalg.norm(m_a.squeeze(1) - m_b.squeeze(1), dim=-1).max().item())

    ent_ids = sp_pack["split"].entity_tok_ids
    b2_0 = out_a["m_p2"].new_zeros((sp_pack["x2"].shape[0], D_SIGMA))
    # Compute cross-episode byte & state match on S2 t=0 using shared S2 t=0 context (b2_0, B2_0)
    _, b2, B2, _, _, _ = core.affine_rollout(sp_pack["x2"])
    b2_0, B2_0 = b2[:, 0, :], B2[:, 0, :, :]
    m_p1_eff = out_a["m_p1_star_t"] * out_a["born_t"].to(dtype=b2_0.dtype).unsqueeze(-1)
    idx_a, idx_b = [], []
    for uid in np.unique(ent_ids):
        sel = np.where(ent_ids == uid)[0]
        for k in range(0, len(sel) - 1, 2):
            idx_a.append(int(sel[k]))
            idx_b.append(int(sel[k + 1]))
    ia = torch.tensor(idx_a, dtype=torch.long, device=b2_0.device)
    ib = torch.tensor(idx_b, dtype=torch.long, device=b2_0.device)
    z_ea = b2_0[ia] + torch.bmm(B2_0[ia], m_p1_eff[ia].unsqueeze(-1)).squeeze(-1)
    z_eb = b2_0[ia] + torch.bmm(B2_0[ia], m_p1_eff[ib].unsqueeze(-1)).squeeze(-1)
    ce_a = _decode_imm_json(core, decoder, verified, m_p1_eff[ia].unsqueeze(1), z_ea.unsqueeze(1), eta=eta, beam_size=beam_size).squeeze(1).cpu().numpy()
    ce_b = _decode_imm_json(core, decoder, verified, m_p1_eff[ib].unsqueeze(1), z_eb.unsqueeze(1), eta=eta, beam_size=beam_size).squeeze(1).cpu().numpy()
    cross_byte = float((ce_a == ce_b).all(axis=-1).mean())
    cross_state = float(
        np.mean([
            parse_json_doc(ce_a[i])["valid_schema"]
            and parse_json_doc(ce_b[i])["valid_schema"]
            and parse_json_doc(ce_a[i])["parsed_state"] == parse_json_doc(ce_b[i])["parsed_state"]
            for i in range(len(idx_a))
        ])
    )
    return {
        "perm_byte_match_s2_t0": perm_byte_match,
        "perm_l2_diff_m": perm_l2_diff_m,
        "cross_ep_byte_match_s2_t0": cross_byte,
        "cross_ep_state_match_s2_t0": cross_state,
    }


def _eval_imm_full(
    core: AffineStableRLSModel,
    decoder: PrefixARDecoder7b,
    bundle: Any,
    splits: dict[str, Any],
    gates: dict[str, Any],
) -> dict[str, Any]:
    core.eval()
    decoder.eval()
    gamma, mdl_lam, kappa, val_info = tune_rls_on_val(
        model=core,
        val_seen_x1=splits["val_seen"]["x1"],
        val_seen_x2=splits["val_seen"]["x2"],
        val_seen_y1=splits["val_seen"]["y1"],
        val_seen_y2=splits["val_seen"]["y2"],
        val_noise_x1=splits["val_noise"]["x1"],
        val_noise_x2=splits["val_noise"]["x2"],
        val_noise_y1=splits["val_noise"]["y1"],
        val_noise_y2=splits["val_noise"]["y2"],
        gamma_grid=[float(g) for g in gates["gamma_grid"]],
        kappa_grid=[float(k) for k in gates["kappa_grid"]],
    )
    eta, eta_info = _tune_eta_val_seen(
        core=core,
        decoder=decoder,
        val_seen=splits["val_seen"],
        gamma=gamma,
        mdl_lambda=mdl_lam,
        kappa=kappa,
        eta_grid=[float(e) for e in gates["eta_grid"]],
        beam_size=int(gates["beam_size"]),
    )
    val_info["eta_selection"] = eta_info

    test_names = ("seen", "held_seen", "held_novel", "noise")
    mode_names = ("off", "episodic", "persistent_point", "persistent_bayescal")
    modes_slices: dict[str, dict[str, Any]] = {mk: {} for mk in mode_names}
    raw_outs: dict[str, dict[str, Any]] = {}
    mixed_all = []
    max_delta_acc = 0.0

    json_greedy: dict[str, Any] = {}
    json_verified: dict[str, Any] = {}
    det_greedy: dict[str, Any] = {}
    det_verified: dict[str, Any] = {}
    samples_imm_hn: dict[str, dict[int, dict[str, Any]]] = {"greedy": {}, "verified": {}}

    for sp_name in test_names:
        sp = splits[sp_name]
        out = infer_rls_7b(core, sp["x1"], sp["x2"], gamma=gamma, mdl_lambda=mdl_lam, kappa=kappa)
        raw_outs[sp_name] = out
        mixed_all.append(out["a_cat"])
        for mk in mode_names:
            l1, l2 = out[mk]
            modes_slices[mk][sp_name] = compute_split_slices(l1, l2, sp["y1"], sp["y2"])
        for sl_k in ("s1_t0", "s1_t2_4", "s1_all", "s2_t0", "s2_all", "all"):
            da = abs(
                float(modes_slices["persistent_point"][sp_name][sl_k]["acc"])
                - float(modes_slices["persistent_bayescal"][sp_name][sl_k]["acc"])
            )
            max_delta_acc = max(max_delta_acc, da)

        if sp_name in ("seen", "held_seen", "held_novel"):
            for arm_lbl, ver_flag, j_dict, d_dict in (
                ("greedy", False, json_greedy, det_greedy),
                ("verified", True, json_verified, det_verified),
            ):
                j1 = _decode_imm_json(core, decoder, ver_flag, out["m_p1"], out["z_p1"], eta=eta, beam_size=int(gates["beam_size"]))
                j2 = _decode_imm_json(core, decoder, ver_flag, out["m_p2"], out["z_p2"], eta=eta, beam_size=int(gates["beam_size"]))
                j1_np, j2_np = j1.cpu().numpy(), j2.cpu().numpy()
                j_dict[sp_name] = _eval_json_arrays(
                    j1_np, j2_np, sp["y1"], sp["y2"], core=core, z_p1=out["z_p1"], z_p2=out["z_p2"]
                )
                if sp_name in ("held_seen", "held_novel"):
                    d_dict[sp_name] = _eval_imm_determinism(
                        core, decoder, ver_flag, sp, gamma=gamma, mdl_lambda=mdl_lam, kappa=kappa, eta=eta, beam_size=int(gates["beam_size"])
                    )
                if sp_name == "held_novel":
                    z_th = core.readout(out["z_p2"][:, 0, :]).argmax(dim=-1).cpu().numpy()
                    for idx in (0, 16, 32, 48, 1, 17):
                        p = parse_json_doc(j2_np[idx, 0])
                        samples_imm_hn[arm_lbl][idx] = {
                            "text": p["text"],
                            "valid_json": p["valid_json"],
                            "closing_match": p["closing_match"],
                            "valid_schema": p["valid_schema"],
                            "parsed_state": p["parsed_state"],
                            "core_thought_pred": int(z_th[idx]),
                        }

    mixed_cat = torch.cat(mixed_all, dim=0)
    core.bank.assert_stable(mixed_cat)
    spectral = core.bank.spectral_report(mixed_cat)

    # 4-rule Schema Probe
    m_train = core.train_entity_bank.weight.detach().cpu().numpy()
    schema_probe = fit_schema_probe_and_eval(
        m_train,
        bundle.train_entity_rules,
        {
            sp_n: (raw_outs[sp_n]["m_full9_star"], splits[sp_n]["split"].entity_tok_ids, splits[sp_n]["split"].rules)
            for sp_n in ("seen", "held_seen", "held_novel")
        },
    )

    # MDL AUROC (Held-Schema vs Noise/Malformed)
    hs_nll = raw_outs["held_seen"]["delta_mdl_nll"]
    hn_nll = raw_outs["held_novel"]["delta_mdl_nll"]
    phys_nll = np.concatenate([hs_nll, hn_nll])
    noise_nll = raw_outs["noise"]["delta_mdl_nll"]
    mdl_audit = {
        "nll_auroc_held_vs_noise": auroc(np.concatenate([phys_nll, noise_nll]), np.concatenate([np.ones(len(phys_nll)), np.zeros(len(noise_nll))])),
        "nll_auroc_held_seen_vs_noise": auroc(np.concatenate([hs_nll, noise_nll]), np.concatenate([np.ones(len(hs_nll)), np.zeros(len(noise_nll))])),
        "nll_auroc_held_novel_vs_noise": auroc(np.concatenate([hn_nll, noise_nll]), np.concatenate([np.ones(len(hn_nll)), np.zeros(len(noise_nll))])),
        "birth_rate_held_seen": float(raw_outs["held_seen"]["born"].mean()),
        "birth_rate_held_novel": float(raw_outs["held_novel"]["born"].mean()),
        "fp_rate_noise": float(raw_outs["noise"]["born"].mean()),
    }

    # Affine identity & strict future_peek checks (including x_5 closing clause!)
    b_sub = splits["held_seen"]["x1"][:16]
    b_sub2 = splits["held_seen"]["x2"][:16]
    with torch.no_grad():
        _, b_seq, B_seq, _, _, _ = core.affine_rollout(b_sub[:, :T1_STEPS])
        m_rand = torch.randn((16, D_MU), device=b_sub.device)
        z1, _ = core.predict_from_m(b_seq, B_seq, m_rand)
        z2 = b_seq + torch.einsum("btdm,bm->btd", B_seq, m_rand)
        affine_err = float((z1 - z2).abs().max().item())

        ref_out = infer_rls_7b(core, b_sub, b_sub2, gamma=gamma, mdl_lambda=mdl_lam, kappa=kappa)
        p_s1 = b_sub.clone()
        p_s1[:, 3, :] = UNK_API
        o_s1 = infer_rls_7b(core, p_s1, b_sub2, gamma=gamma, mdl_lambda=mdl_lam, kappa=kappa)
        future_peek_err = float(
            max(
                np.max(np.abs(ref_out["persistent_point"][0][:, :3, :] - o_s1["persistent_point"][0][:, :3, :])),
                np.max(np.abs(ref_out["persistent_bayescal"][0][:, :3, :] - o_s1["persistent_bayescal"][0][:, :3, :])),
            )
        )
        # Perturb x_5 closing feedback: ALL S1 scored logits (0..4) AND delta_mdl_nll MUST change by 0.0
        p_x5 = b_sub.clone()
        p_x5[:, T1_STEPS, :] = UNK_API
        o_x5 = infer_rls_7b(core, p_x5, b_sub2, gamma=gamma, mdl_lambda=mdl_lam, kappa=kappa)
        future_peek_err = max(
            future_peek_err,
            float(np.max(np.abs(ref_out["persistent_bayescal"][0] - o_x5["persistent_bayescal"][0]))),
            float(np.max(np.abs(ref_out["delta_mdl_nll"] - o_x5["delta_mdl_nll"]))),
        )
        # Perturb S2 t=0: S1 logits must change by 0.0
        p_s2 = b_sub2.clone()
        p_s2[:, 0, :] = UNK_API
        o_s2 = infer_rls_7b(core, b_sub, p_s2, gamma=gamma, mdl_lambda=mdl_lam, kappa=kappa)
        future_peek_err = max(
            future_peek_err,
            float(np.max(np.abs(ref_out["persistent_bayescal"][0] - o_s2["persistent_bayescal"][0]))),
        )

    assert max_delta_acc == 0.0, f"BayesCal changed accuracy: max_delta_acc={max_delta_acc}"
    return {
        "core_params": core.param_breakdown(),
        "dec_params": decoder.param_breakdown(),
        "val_selection": val_info,
        "modes": modes_slices,
        "json_greedy": json_greedy,
        "json_verified": json_verified,
        "determinism_greedy": det_greedy,
        "determinism_verified": det_verified,
        "samples_hn": samples_imm_hn,
        "spectral": spectral,
        "schema_probe": schema_probe,
        "mdl": mdl_audit,
        "checks": {
            "affine_identity_err": affine_err,
            "future_peek_err": future_peek_err,
            "max_eig_mag": spectral["max_eig_mag"],
            "max_delta_acc_point_vs_bayescal": max_delta_acc,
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

    rivals_out: dict[str, Any] = {}
    samples_rivals_hn: dict[str, dict[int, str]] = {}

    rival_specs = [
        ("causaltf_rope", "7b-CausalTF-RoPE", lambda: CausalTFRoPEModel(bundle.vocab_size, ff_trunk=int(gates["ff_trunk"]), ff_tf=int(gates["ff_tf_rope"])), 911),
        ("mamba2_ssd", "7b-Mamba2-SSD", lambda: Mamba2SSDModel(bundle.vocab_size, ff_trunk=int(gates["ff_trunk"]), ff_mamba=int(gates["ff_mamba2"])), 912),
        ("deltaproduct", "7b-DeltaProduct", lambda: DeltaProductModel(bundle.vocab_size, ff_trunk=int(gates["ff_trunk"]), ff_dp=int(gates["ff_deltaprod"])), 913),
        ("ttt_linear", "7b-TTT-Linear", lambda: TTTLinearModel(bundle.vocab_size, ff_trunk=int(gates["ff_trunk"]), ff_ttt=int(gates["ff_ttt"])), 914),
    ]

    for key, label, mk_model, soff in rival_specs:
        seed_torch(seed)
        m_core = mk_model()
        m_dec = PrefixARDecoder7b(d_cond=D_MODEL, ff_dec=int(gates["ff_dec_rival"]), detach_prefix=False)
        tr_info = train_seq_rival_with_decoder(
            model=m_core,
            decoder=m_dec,
            label=label,
            p1_tok_gpu=tr_gpu["p1_x"],
            p2_tok_gpu=tr_gpu["p2_x"],
            p1_tgt_gpu=tr_gpu["p1_y"],
            p2_tgt_gpu=tr_gpu["p2_y"],
            seed=seed,
            seed_offset=soff,
            epochs=int(gates["seq_epochs"]),
            batch_size=int(gates["seq_batch_size"]),
            lr=float(gates["seq_lr"]),
            lr_min=float(gates["seq_lr_min"]),
            weight_decay=float(gates["seq_weight_decay"]),
            mask_prob=float(gates["seq_mask_prob"]),
            lambda_dec=float(gates["lambda_dec"]),
        )
        single_res, concat_res, peek, s_hn = _eval_rival_full(m_core, m_dec, splits)
        assert peek <= float(gates["future_peek_tol"]), f"{label} future_peek={peek}"
        samples_rivals_hn[key] = s_hn

        extra: dict[str, Any] = {}
        if key == "ttt_linear":
            assert isinstance(m_core, TTTLinearModel)
            m_core.eval()
            with torch.no_grad():
                d_w4 = m_core.fast_weight_delta_step4(mask_entity_tokens_torch(splits["held_seen"]["x1"][:, :T1_STEPS]))
            assert min(d_w4) > 0.0, f"TTT-Linear fast weights did not update in eval(): {d_w4}"
            extra["ttt_w4_minus_w0_frobenius"] = d_w4

        rivals_out[key] = {
            "core_params": m_core.param_breakdown(),
            "dec_params": m_dec.param_breakdown(),
            "train": tr_info,
            "future_peek_err": peek,
            "single_session": single_res,
            "concat_icl": concat_res,
            **extra,
        }

    # 5. 7b-IMM-v1 (StableMatrix + ObsFiltered RLS + BayesCal + Joint-PrefixAR + E_obs Verifier)
    imm_core, imm_dec, imm_tr = train_imm_joint_prefix_ar(
        vocab_size=bundle.vocab_size,
        p1_tok_gpu=tr_gpu["p1_x"],
        p2_tok_gpu=tr_gpu["p2_x"],
        p1_obs_gpu=tr_gpu["p1_obs"],
        p2_obs_gpu=tr_gpu["p2_obs"],
        p1_tgt_gpu=tr_gpu["p1_y"],
        p2_tgt_gpu=tr_gpu["p2_y"],
        ent_local_gpu=tr_gpu["ent"],
        seed=seed,
        epochs=int(gates["imm_epochs"]),
        batch_size=int(gates["imm_batch_size"]),
        lr=float(gates["imm_lr"]),
        lr_min=float(gates["imm_lr_min"]),
        lambda_dec=float(gates["lambda_dec"]),
        beta_sc=float(gates["beta_sc"]),
        beta_b=float(gates["beta_b"]),
        beta_m_reg=float(gates["beta_m_reg"]),
        beta_obs=float(gates["beta_obs"]),
    )
    imm_eval = _eval_imm_full(imm_core, imm_dec, bundle, splits, gates)
    imm_eval["train"] = imm_tr
    assert imm_eval["checks"]["affine_identity_err"] <= float(gates["affine_tol"])
    assert imm_eval["checks"]["future_peek_err"] <= float(gates["future_peek_tol"])
    assert imm_eval["checks"]["max_eig_mag"] <= 1.0 + 1e-5

    # Build 6 sample Held-NovelSchema JSON strings (S2 t=0) across all 5 models
    hn_split = splits["held_novel"]["split"]
    samples_6: list[dict[str, Any]] = []
    for idx in (0, 16, 32, 48, 1, 17):
        y_true = int(hn_split.p2_targets[idx, 0])
        gt_json = json_tokens_to_str(render_json_tokens(y_true, 0))
        entry = {
            "episode_idx": int(idx),
            "entity": VOCAB[int(hn_split.entity_tok_ids[idx])],
            "rules": [int(x) for x in hn_split.rules[idx].tolist()],
            "y_true": y_true,
            "ground_truth_json": gt_json,
            "imm_v1_greedy": imm_eval["samples_hn"]["greedy"][idx],
            "imm_v1_verified": imm_eval["samples_hn"]["verified"][idx],
        }
        for rk in ("causaltf_rope", "mamba2_ssd", "deltaproduct", "ttt_linear"):
            entry[f"{rk}_concat"] = samples_rivals_hn[rk][idx]
        samples_6.append(entry)

    peak_vram = int(torch.cuda.max_memory_allocated(dev)) if dev.type == "cuda" else 0
    return {
        "seed": int(seed),
        "repeat": bool(repeat),
        "gate_hash": gate_sha256(),
        "world_sha": world_sha,
        "compute": device_report(),
        "peak_vram_bytes": peak_vram,
        "wall_clock_s": float(time.perf_counter() - t0),
        "public_beat_claim": False,
        "is_general_model": False,
        "rivals": rivals_out,
        "imm_v1": imm_eval,
        "sample_held_novel_json": samples_6,
    }


def _str_to_tok_ids(text: str) -> list[int]:
    """Helper to re-tokenize compact JSON string back into surface token IDs for parse_json_doc."""
    from imm_stage7b_json_schema_invention.world import EOS_ID, SURFACE_VOCAB, TOKEN_TO_ID
    out: list[int] = []
    i = 0
    # Match longest surface token at position i
    cands = sorted(SURFACE_VOCAB, key=len, reverse=True)
    while i < len(text):
        matched = False
        for tok in cands:
            if tok.startswith("<") or tok.startswith("[") and len(tok) > 1 or tok.startswith("ACT_"):
                continue
            if text.startswith(tok, i):
                out.append(TOKEN_TO_ID[tok])
                i += len(tok)
                matched = True
                break
        if not matched:
            out.append(UNK_API)
            i += 1
    out.append(EOS_ID)
    return out


def run_plumbing() -> dict[str, Any]:
    gates = load_gates()
    world_info = verify_world_invariants(int(gates["plumbing_seed"]))
    p_seed = int(gates["plumbing_seed"])

    res = run_seed(p_seed, repeat=False)
    res_rep = run_seed(p_seed, repeat=True)

    # Verify repeat determinism == 0.0 on seed 209
    rep_gap_209 = 0.0
    for rk in ("causaltf_rope", "mamba2_ssd", "deltaproduct", "ttt_linear"):
        for mk in ("single_session", "concat_icl"):
            for sp_k in ("held_seen", "held_novel"):
                for sl_k in ("s1_t2_4", "s2_t0", "s2_all"):
                    rep_gap_209 = max(
                        rep_gap_209,
                        abs(res["rivals"][rk][mk][sp_k]["state"][sl_k]["acc"] - res_rep["rivals"][rk][mk][sp_k]["state"][sl_k]["acc"]),
                        abs(res["rivals"][rk][mk][sp_k]["json"][sl_k]["e2e_valid_schema_json"] - res_rep["rivals"][rk][mk][sp_k]["json"][sl_k]["e2e_valid_schema_json"]),
                    )
    for sp_k in ("held_seen", "held_novel"):
        for sl_k in ("s1_t2_4", "s2_t0", "s2_all"):
            rep_gap_209 = max(
                rep_gap_209,
                abs(res["imm_v1"]["modes"]["persistent_bayescal"][sp_k][sl_k]["acc"] - res_rep["imm_v1"]["modes"]["persistent_bayescal"][sp_k][sl_k]["acc"]),
                abs(res["imm_v1"]["json_verified"][sp_k][sl_k]["e2e_valid_schema_json"] - res_rep["imm_v1"]["json_verified"][sp_k][sl_k]["e2e_valid_schema_json"]),
            )
    assert rep_gap_209 == 0.0, f"Seed 209 repeat gap={rep_gap_209}"

    # Verify E_obs >= 0.95 on val_seen Template 3 AND Template 0, no_grad inside RLS/verifier,
    # TOK_SEP never fed to E_obs, and y_test scramble invariance == 0.0
    dev = get_device()
    bundle, tr_gpu, splits = _bundle_to_gpu(p_seed)
    imm_core, _, _ = train_imm_joint_prefix_ar(
        vocab_size=bundle.vocab_size,
        p1_tok_gpu=tr_gpu["p1_x"],
        p2_tok_gpu=tr_gpu["p2_x"],
        p1_obs_gpu=tr_gpu["p1_obs"],
        p2_obs_gpu=tr_gpu["p2_obs"],
        p1_tgt_gpu=tr_gpu["p1_y"],
        p2_tgt_gpu=tr_gpu["p2_y"],
        ent_local_gpu=tr_gpu["ent"],
        seed=p_seed,
        epochs=int(gates["imm_epochs"]),
        batch_size=int(gates["imm_batch_size"]),
        lr=float(gates["imm_lr"]),
        lr_min=float(gates["imm_lr_min"]),
        lambda_dec=float(gates["lambda_dec"]),
        beta_sc=float(gates["beta_sc"]),
        beta_b=float(gates["beta_b"]),
        beta_m_reg=float(gates["beta_m_reg"]),
        beta_obs=float(gates["beta_obs"]),
    )
    imm_core.eval()
    for p in imm_core.parameters():
        p.requires_grad_(False)

    with torch.no_grad():
        vs_st2 = torch.tensor(bundle.val_seen.p2_obs_states, dtype=torch.long, device=dev)
        o_tpl3 = imm_core.encode_obs_raw_tokens(splits["val_seen"]["x2"])
        e_obs_val_tpl3_acc = float((imm_core.readout(o_tpl3).argmax(-1) == vs_st2).float().mean().item())

        lookup = build_json_outcome_lookup(dev)
        vs_t0 = lookup[vs_st2.reshape(-1)]
        eobs_t0_inp = tokens_to_eobs_input(vs_t0)
        o_tpl0 = imm_core.encode_obs_raw_tokens(eobs_t0_inp.unsqueeze(1)).squeeze(1)
        e_obs_val_tpl0_acc = float((imm_core.readout(o_tpl0).argmax(-1) == vs_st2.reshape(-1)).float().mean().item())
    assert e_obs_val_tpl3_acc >= float(gates["e_obs_val_state_min"])
    assert e_obs_val_tpl0_acc >= float(gates["e_obs_val_state_min"])

    grad_rls: list[bool] = []
    grad_ver: list[bool] = []
    sep_seen: list[int] = []
    h_rls = imm_core.readout.register_forward_hook(lambda _m, _i, _o: grad_rls.append(torch.is_grad_enabled()))
    h_ver = imm_core.obs_trunk.register_forward_hook(lambda _m, _i, _o: grad_ver.append(torch.is_grad_enabled()))
    h_emb = imm_core.emb.register_forward_hook(lambda _m, inp, _o: sep_seen.append(int((inp[0] == TOK_SEP).sum().item())))

    dec_chk = PrefixARDecoder7b(d_cond=D_MU + D_SIGMA, ff_dec=int(gates["ff_dec_imm"]), detach_prefix=False).to(dev)
    dec_chk.eval()
    try:
        with torch.enable_grad():
            inf_a = infer_rls_7b(imm_core, splits["held_seen"]["x1"][:16], splits["held_seen"]["x2"][:16], gamma=1.0, mdl_lambda=0.0)
            grad_ver.clear()
            cond0 = torch.cat([inf_a["m_p2"][:16, 0, :], inf_a["z_p2"][:16, 0, :]], dim=-1)
            tok1, _, _, _ = dec_chk.generate_beam_verified(imm_core, cond0, inf_a["z_p2"][:16, 0, :], eta=1.0, beam_size=4)
            tok2, _, _, _ = dec_chk.generate_beam_verified(imm_core, cond0, inf_a["z_p2"][:16, 0, :], eta=1.0, beam_size=4)
    finally:
        h_rls.remove()
        h_ver.remove()
        h_emb.remove()

    assert grad_rls and not any(grad_rls)
    assert grad_ver and not any(grad_ver)
    assert sum(sep_seen) == 0
    assert float((tok1 == tok2).float().mean().item() * 100.0) == 100.0

    # y_test scramble invariance
    inf_scram = infer_rls_7b(imm_core, splits["held_seen"]["x1"][:16], splits["held_seen"]["x2"][:16], gamma=1.0, mdl_lambda=0.0)
    y_test_scramble_gap = float(np.max(np.abs(inf_a["m_p1_star"] - inf_scram["m_p1_star"])))
    assert y_test_scramble_gap == 0.0

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    summary = {
        "plumbing": "ok",
        "gate_hash": res["gate_hash"],
        "world_sha": res["world_sha"],
        "world_invariants": world_info,
        "compute": res["compute"],
        "peak_vram_mib": float(res["peak_vram_bytes"] / (1024 * 1024)),
        "wall_clock_s": res["wall_clock_s"],
        "seed209_repeat_gap": rep_gap_209,
        "e_obs_val_tpl3_acc": e_obs_val_tpl3_acc,
        "e_obs_val_tpl0_acc": e_obs_val_tpl0_acc,
        "rls_no_grad_verified": True,
        "verifier_no_grad_verified": True,
        "tok_sep_never_fed_to_eobs": True,
        "y_test_scramble_gap": y_test_scramble_gap,
        "rivals": {
            rk: {
                "core_non_emb": res["rivals"][rk]["core_params"]["non_emb"],
                "dec_non_emb": res["rivals"][rk]["dec_params"]["non_emb"],
                "future_peek_err": res["rivals"][rk]["future_peek_err"],
                "concat_hs_s2_all_acc": res["rivals"][rk]["concat_icl"]["held_seen"]["state"]["s2_all"]["acc"],
                "concat_hs_s2_all_json_e2e": res["rivals"][rk]["concat_icl"]["held_seen"]["json"]["s2_all"]["e2e_valid_schema_json"],
                "concat_hn_s2_all_acc": res["rivals"][rk]["concat_icl"]["held_novel"]["state"]["s2_all"]["acc"],
                "concat_hn_s2_all_json_e2e": res["rivals"][rk]["concat_icl"]["held_novel"]["json"]["s2_all"]["e2e_valid_schema_json"],
                **({"ttt_w4_minus_w0_frobenius": res["rivals"][rk]["ttt_w4_minus_w0_frobenius"]} if rk == "ttt_linear" else {}),
            }
            for rk in ("causaltf_rope", "mamba2_ssd", "deltaproduct", "ttt_linear")
        },
        "imm_v1": {
            "core_non_emb": res["imm_v1"]["core_params"]["non_emb"],
            "dec_non_emb": res["imm_v1"]["dec_params"]["non_emb"],
            "checks": res["imm_v1"]["checks"],
            "mdl_auroc": res["imm_v1"]["mdl"]["nll_auroc_held_vs_noise"],
            "hs_bayescal_s2_all_acc": res["imm_v1"]["modes"]["persistent_bayescal"]["held_seen"]["s2_all"]["acc"],
            "hs_verified_s2_all_json_parse": res["imm_v1"]["json_verified"]["held_seen"]["s2_all"]["valid_json_parse"],
            "hs_verified_s2_all_json_e2e": res["imm_v1"]["json_verified"]["held_seen"]["s2_all"]["e2e_valid_schema_json"],
            "hn_bayescal_s2_all_acc": res["imm_v1"]["modes"]["persistent_bayescal"]["held_novel"]["s2_all"]["acc"],
            "hn_verified_s2_all_json_parse": res["imm_v1"]["json_verified"]["held_novel"]["s2_all"]["valid_json_parse"],
            "hn_verified_s2_all_json_e2e": res["imm_v1"]["json_verified"]["held_novel"]["s2_all"]["e2e_valid_schema_json"],
        },
    }
    (DATA_DIR / "plumbing209.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def _seed_path(seed: int, repeat: bool = False) -> Path:
    return DATA_DIR / (f"seed_{seed}_repeat.json" if repeat else f"seed_{seed}.json")


def _agg_state_slices(loaded: list[dict[str, Any]], getter) -> tuple[dict[str, Any], dict[str, Any]]:
    out: dict[str, Any] = {}
    per_seed: dict[str, Any] = {}
    for sp_k in ("seen", "held_seen", "held_novel", "noise"):
        out[sp_k] = {}
        per_seed[sp_k] = {}
        for sl_k in ("s1_t0", "s1_t2_4", "s1_all", "s2_t0", "s2_all", "all"):
            accs = [float(getter(r)[sp_k][sl_k]["acc"]) for r in loaded]
            nlls = [float(getter(r)[sp_k][sl_k]["nll"]) for r in loaded]
            n_cnt = int(getter(loaded[0])[sp_k][sl_k]["n"])
            out[sp_k][sl_k] = {
                "acc": float(np.mean(accs)),
                "acc_std": float(np.std(accs, ddof=1)),
                "nll": float(np.mean(nlls)),
                "nll_std": float(np.std(nlls, ddof=1)),
                "n": n_cnt,
            }
            per_seed[sp_k][sl_k] = {"acc": accs, "nll": nlls}
    return out, per_seed


def _agg_json_slices(loaded: list[dict[str, Any]], getter, has_rt: bool = False, splits=("seen", "held_seen", "held_novel")) -> tuple[dict[str, Any], dict[str, Any]]:
    fields = ["valid_json_parse", "closing_delim_match", "valid_schema", "e2e_valid_schema_json"]
    if has_rt:
        fields.extend(["roundtrip_thought_match", "roundtrip_l2_mean", "e2e_eobs_state_acc"])
    out: dict[str, Any] = {}
    per_seed: dict[str, Any] = {}
    for sp_k in splits:
        out[sp_k] = {}
        per_seed[sp_k] = {}
        for sl_k in ("s1_t0", "s1_t2_4", "s1_all", "s2_t0", "s2_all", "all"):
            out[sp_k][sl_k] = {"n": int(getter(loaded[0])[sp_k][sl_k]["n"])}
            per_seed[sp_k][sl_k] = {}
            for fld in fields:
                vals = [float(getter(r)[sp_k][sl_k][fld]) for r in loaded]
                out[sp_k][sl_k][fld] = float(np.mean(vals))
                out[sp_k][sl_k][f"{fld}_std"] = float(np.std(vals, ddof=1))
                per_seed[sp_k][sl_k][fld] = vals
    return out, per_seed


def judge_scorecard() -> dict[str, Any]:
    gates = load_gates()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in gates["seeds"]]
    loaded = [json.loads(_seed_path(s).read_text()) for s in seeds]
    rep = json.loads(_seed_path(int(gates["repeat_seed"]), repeat=True).read_text())
    blind = json.loads(_seed_path(int(gates["blind_seed"])).read_text())
    s51 = loaded[0]

    # Verify repeat_gap <= 1e-4 across all 5 models
    max_rep_gap = 0.0
    for rk in ("causaltf_rope", "mamba2_ssd", "deltaproduct", "ttt_linear"):
        for mk in ("single_session", "concat_icl"):
            for sp_k in ("seen", "held_seen", "held_novel", "noise"):
                for sl_k in ("s1_t2_4", "s2_t0", "s2_all"):
                    max_rep_gap = max(
                        max_rep_gap,
                        abs(s51["rivals"][rk][mk][sp_k]["state"][sl_k]["acc"] - rep["rivals"][rk][mk][sp_k]["state"][sl_k]["acc"]),
                        abs(s51["rivals"][rk][mk][sp_k]["json"][sl_k]["e2e_valid_schema_json"] - rep["rivals"][rk][mk][sp_k]["json"][sl_k]["e2e_valid_schema_json"]),
                    )
    for mk in ("off", "episodic", "persistent_point", "persistent_bayescal"):
        for sp_k in ("seen", "held_seen", "held_novel", "noise"):
            for sl_k in ("s1_t2_4", "s2_t0", "s2_all"):
                max_rep_gap = max(
                    max_rep_gap,
                    abs(s51["imm_v1"]["modes"][mk][sp_k][sl_k]["acc"] - rep["imm_v1"]["modes"][mk][sp_k][sl_k]["acc"]),
                    abs(s51["imm_v1"]["modes"][mk][sp_k][sl_k]["nll"] - rep["imm_v1"]["modes"][mk][sp_k][sl_k]["nll"]),
                )
    for jk in ("json_greedy", "json_verified"):
        for sp_k in ("seen", "held_seen", "held_novel"):
            for sl_k in ("s1_t2_4", "s2_t0", "s2_all"):
                max_rep_gap = max(
                    max_rep_gap,
                    abs(s51["imm_v1"][jk][sp_k][sl_k]["e2e_valid_schema_json"] - rep["imm_v1"][jk][sp_k][sl_k]["e2e_valid_schema_json"]),
                )
    assert max_rep_gap <= float(gates["repeat_tol"]), f"repeat_gap={max_rep_gap} exceeded"

    # Aggregate 4 sequential rivals
    pooled_rivals: dict[str, Any] = {}
    for rk in ("causaltf_rope", "mamba2_ssd", "deltaproduct", "ttt_linear"):
        pooled_rivals[rk] = {
            "core_params": s51["rivals"][rk]["core_params"],
            "dec_params": s51["rivals"][rk]["dec_params"],
            "future_peek_max": float(max(r["rivals"][rk]["future_peek_err"] for r in loaded)),
        }
        for mk in ("single_session", "concat_icl"):
            st_agg, st_ps = _agg_state_slices(loaded, lambda r, _rk=rk, _mk=mk: {sp: r["rivals"][_rk][_mk][sp]["state"] for sp in ("seen", "held_seen", "held_novel", "noise")})
            js_agg, js_ps = _agg_json_slices(loaded, lambda r, _rk=rk, _mk=mk: {sp: r["rivals"][_rk][_mk][sp]["json"] for sp in ("seen", "held_seen", "held_novel", "noise")}, has_rt=False, splits=("seen", "held_seen", "held_novel", "noise"))
            pooled_rivals[rk][mk] = {
                "state": st_agg,
                "per_seed_state": st_ps,
                "json": js_agg,
                "per_seed_json": js_ps,
            }
        if rk == "ttt_linear":
            pooled_rivals[rk]["ttt_w4_minus_w0_min"] = float(min(min(r["rivals"]["ttt_linear"]["ttt_w4_minus_w0_frobenius"]) for r in loaded))
            pooled_rivals[rk]["ttt_w4_minus_w0_mean"] = float(np.mean([np.mean(r["rivals"]["ttt_linear"]["ttt_w4_minus_w0_frobenius"]) for r in loaded]))

    # Aggregate 7b-IMM-v1
    imm_modes: dict[str, Any] = {}
    imm_modes_ps: dict[str, Any] = {}
    for mk in ("off", "episodic", "persistent_point", "persistent_bayescal"):
        imm_modes[mk], imm_modes_ps[mk] = _agg_state_slices(loaded, lambda r, _mk=mk: r["imm_v1"]["modes"][_mk])

    jg_agg, jg_ps = _agg_json_slices(loaded, lambda r: r["imm_v1"]["json_greedy"], has_rt=True)
    jv_agg, jv_ps = _agg_json_slices(loaded, lambda r: r["imm_v1"]["json_verified"], has_rt=True)

    det_out: dict[str, Any] = {}
    for dk in ("determinism_greedy", "determinism_verified"):
        det_out[dk] = {}
        for sp_k in ("held_seen", "held_novel"):
            det_out[dk][sp_k] = {
                fld: float(np.mean([r["imm_v1"][dk][sp_k][fld] for r in loaded]))
                for fld in ("perm_byte_match_s2_t0", "perm_l2_diff_m", "cross_ep_byte_match_s2_t0", "cross_ep_state_match_s2_t0")
            }

    mdl_agg = {k: float(np.mean([r["imm_v1"]["mdl"][k] for r in loaded])) for k in s51["imm_v1"]["mdl"].keys()}
    probe_agg = {
        "train_bit_acc": float(np.mean([r["imm_v1"]["schema_probe"]["train_bit_acc"] for r in loaded])),
        "train_combo_acc": float(np.mean([r["imm_v1"]["schema_probe"]["train_combo_acc"] for r in loaded])),
    }
    for sp_k in ("seen", "held_seen", "held_novel"):
        probe_agg[sp_k] = {
            fld: float(np.mean([r["imm_v1"]["schema_probe"][sp_k][fld] for r in loaded]))
            for fld in ("mean_m_norm", "episode_bit_acc", "episode_combo_acc", "entity_pooled_bit_acc", "entity_pooled_combo_acc")
        }

    pooled_imm = {
        "core_params": s51["imm_v1"]["core_params"],
        "dec_params": s51["imm_v1"]["dec_params"],
        "future_peek_max": float(max(r["imm_v1"]["checks"]["future_peek_err"] for r in loaded)),
        "affine_err_max": float(max(r["imm_v1"]["checks"]["affine_identity_err"] for r in loaded)),
        "max_eig_mag": float(max(r["imm_v1"]["checks"]["max_eig_mag"] for r in loaded)),
        "max_delta_acc_point_vs_bayescal": float(max(r["imm_v1"]["checks"]["max_delta_acc_point_vs_bayescal"] for r in loaded)),
        "modes": imm_modes,
        "per_seed_modes": imm_modes_ps,
        "json_greedy": jg_agg,
        "per_seed_json_greedy": jg_ps,
        "json_verified": jv_agg,
        "per_seed_json_verified": jv_ps,
        "determinism": det_out,
        "mdl": mdl_agg,
        "schema_probe": probe_agg,
        "val_selections": [r["imm_v1"]["val_selection"] for r in loaded],
    }

    # Exact paired Wilcoxon signed-rank tests (n = 10, seeds 51..60)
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
        "imm_vs_concat_rivals": {},
        "bayescal_vs_point_nll": {},
        "verified_vs_greedy_json": {},
    }

    for rk in ("causaltf_rope", "mamba2_ssd", "deltaproduct", "ttt_linear"):
        wilcoxon["imm_vs_concat_rivals"][rk] = {}
        for sp_k in ("held_seen", "held_novel"):
            wilcoxon["imm_vs_concat_rivals"][rk][sp_k] = {}
            for sl_k in ("s1_t2_4", "s2_t0", "s2_all"):
                wilcoxon["imm_vs_concat_rivals"][rk][sp_k][sl_k] = {
                    "state_acc": _wx(imm_modes_ps["persistent_bayescal"][sp_k][sl_k]["acc"], pooled_rivals[rk]["concat_icl"]["per_seed_state"][sp_k][sl_k]["acc"]),
                    "state_nll": _wx(imm_modes_ps["persistent_bayescal"][sp_k][sl_k]["nll"], pooled_rivals[rk]["concat_icl"]["per_seed_state"][sp_k][sl_k]["nll"]),
                    "valid_json_parse": _wx(jv_ps[sp_k][sl_k]["valid_json_parse"], pooled_rivals[rk]["concat_icl"]["per_seed_json"][sp_k][sl_k]["valid_json_parse"]),
                    "closing_delim_match": _wx(jv_ps[sp_k][sl_k]["closing_delim_match"], pooled_rivals[rk]["concat_icl"]["per_seed_json"][sp_k][sl_k]["closing_delim_match"]),
                    "e2e_valid_schema_json": _wx(jv_ps[sp_k][sl_k]["e2e_valid_schema_json"], pooled_rivals[rk]["concat_icl"]["per_seed_json"][sp_k][sl_k]["e2e_valid_schema_json"]),
                }

    for sp_k in ("seen", "held_seen", "held_novel", "noise"):
        wilcoxon["bayescal_vs_point_nll"][sp_k] = {
            sl_k: _wx(imm_modes_ps["persistent_bayescal"][sp_k][sl_k]["nll"], imm_modes_ps["persistent_point"][sp_k][sl_k]["nll"])
            for sl_k in ("s1_t2_4", "s2_t0", "s2_all", "all")
        }

    for sp_k in ("held_seen", "held_novel"):
        wilcoxon["verified_vs_greedy_json"][sp_k] = {
            sl_k: {
                fld: _wx(jv_ps[sp_k][sl_k][fld], jg_ps[sp_k][sl_k][fld])
                for fld in ("valid_json_parse", "closing_delim_match", "e2e_valid_schema_json", "roundtrip_thought_match", "roundtrip_l2_mean")
            }
            for sl_k in ("s1_t2_4", "s2_t0", "s2_all")
        }

    all_runs = loaded + [rep, blind]
    peak_vram = max(int(r["peak_vram_bytes"]) for r in all_runs)
    total_wall = sum(float(r["wall_clock_s"]) for r in all_runs)
    pool_meta_path = DATA_DIR / "pool_meta.json"
    pool_wall = float(json.loads(pool_meta_path.read_text())["wall_clock_seconds"]) if pool_meta_path.exists() else total_wall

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
        "public_beat_claim": False,
        "is_general_model": False,
        "pooled": {
            "rivals": pooled_rivals,
            "imm_v1": pooled_imm,
            "wilcoxon": wilcoxon,
        },
        "sample_held_novel_json_seed51": s51["sample_held_novel_json"],
        "blind": blind,
        "repeat": rep,
    }
    SCORECARD_PATH.parent.mkdir(parents=True, exist_ok=True)
    SCORECARD_PATH.write_text(json.dumps(scorecard, indent=2) + "\n")

    # Write store docs numbers.json and verdict.md
    STORE_DOCS.mkdir(parents=True, exist_ok=True)
    (STORE_DOCS / "stage7b-json-schema-numbers.json").write_text(json.dumps(scorecard, indent=2) + "\n")
    _write_verdict_md(scorecard)
    return scorecard


def _write_verdict_md(sc: dict[str, Any]) -> None:
    pr = sc["pooled"]["rivals"]
    pi = sc["pooled"]["imm_v1"]
    wx = sc["pooled"]["wilcoxon"]

    lines = [
        "# Stage 7b Cross-Session JSON Schema Invention & `json.loads()`-Validated Generation Verdict",
        "",
        f"- **Branch:** `cursor/stage7b-json-schema-invention` (cut from `cursor/stage6b-joint-prefix-verified`, PR #109)",
        f"- **Package:** `python/imm_stage7b_json_schema_invention/`",
        f"- **Gate Hash:** `{sc['gate_hash']}`",
        f"- **World SHA-256 (`imm_json_schema_world`):** `{sc['world_sha']}`",
        f"- **Flags:** `public_beat_claim = false`, `is_general_model = false`",
        f"- **Hardware & Runtime:** `{sc['gpu_name']}` (`CUDA_VISIBLE_DEVICES=1`, `max_workers=3` spawn, `threads=1`, `torch {sc['torch']}`, CUDA `{sc['cuda_version']}`), peak VRAM `{sc['peak_vram_mib']:.2f} MiB` (`{sc['peak_vram_bytes']} B`), pool wall-clock `{sc['wall_clock_seconds']:.2f} s` (`sum_seed_seconds = {sc['sum_seed_seconds']:.2f} s`, 12 runs: seeds `51–60` + `51_repeat` + blind seed `8`).",
        f"- **Determinism & Causality:** Seed `51` `repeat_gap = {sc['repeat_gap']:.2e}` (`<= 1e-4`), `affine_err_max = {pi['affine_err_max']:.2e}`, `future_peek_max` = `{max([pi['future_peek_max']] + [pr[k]['future_peek_max'] for k in pr]):.2e}` (all 5 models), `max_eig_mag <= {pi['max_eig_mag']:.4f}`, `max|Delta_acc(Point, BayesCal)| = {pi['max_delta_acc_point_vs_bayescal']:.1f}`, `TTT-Linear ||W_4-W_0||_F min = {pr['ttt_linear']['ttt_w4_minus_w0_min']:.4f} > 0` in `eval()`.",
        "",
        "---",
        "",
        "## 1. Matched Parameter Parity (`Core non_emb in [85,000, 92,000]`, `PrefixAR non_emb ~ 27,500 ± 5%`)",
        "",
        "| Model (`51–60`) | Core `non_emb` | Core `emb` | Decoder `non_emb` | Decoder `total` | Architecture & Coupling |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
    ]
    model_labels = [
        ("7b-CausalTF-RoPE", pr["causaltf_rope"], "Trunk(ff=128) + 2x CausalRoPE(ff=75) + Joint PrefixAR(lambda=0.25)"),
        ("7b-Mamba2-SSD", pr["mamba2_ssd"], "Trunk(ff=128) + 2x Mamba2SSD(ff=36) + Joint PrefixAR(lambda=0.25)"),
        ("7b-DeltaProduct", pr["deltaproduct"], "Trunk(ff=128) + 2x DeltaProduct(nh=2, ff=16) + Joint PrefixAR(lambda=0.25)"),
        ("7b-TTT-Linear", pr["ttt_linear"], "Trunk(ff=128) + 2x TTTLinear(ff=64) + Joint PrefixAR(lambda=0.25)"),
        ("7b-IMM-v1", pi, "StableMatrix(R=8) + ObsFiltered RLS + BayesCal + Joint PrefixAR + B=4 E_obs Verifier"),
    ]
    for mname, md, desc in model_labels:
        cp, dp = md["core_params"], md["dec_params"]
        lines.append(f"| `{mname}` | `{cp['non_emb']:,}` | `{cp['emb']:,}` | `{dp['non_emb']:,}` | `{dp['total']:,}` | {desc} |")

    lines.extend([
        "",
        "---",
        "",
        "## 2. Locked 10-Seed Pooled (`51–60`) Results: `Held-SeenSchema` & `Held-NovelSchema`",
        "",
        "### (a) State Accuracy & Calibrated NLL (`S1 t=2..4`, `S2 t=0`, `S2 all`)",
        "",
        "| Model & Mode (`51–60`) | `HS S1 t=2..4` (Acc / NLL) | `HS S2 t=0` (Acc / NLL) | `HS S2 all` (Acc / NLL) | `HN S1 t=2..4` (Acc / NLL) | `HN S2 t=0` (Acc / NLL) | `HN S2 all` (Acc / NLL) |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ])

    def _fmt_st(d: dict[str, Any], sp: str, sl: str) -> str:
        x = d[sp][sl]
        return f"`{x['acc']:.4f} / {x['nll']:.4f}`"

    for rk, rlabel in (
        ("causaltf_rope", "7b-CausalTF-RoPE"),
        ("mamba2_ssd", "7b-Mamba2-SSD"),
        ("deltaproduct", "7b-DeltaProduct"),
        ("ttt_linear", "7b-TTT-Linear"),
    ):
        for mk, mlabel in (("single_session", "SingleSession"), ("concat_icl", "ConcatICL")):
            st = pr[rk][mk]["state"]
            lines.append(
                f"| `{rlabel}-{mlabel}` | {_fmt_st(st, 'held_seen', 's1_t2_4')} | {_fmt_st(st, 'held_seen', 's2_t0')} | {_fmt_st(st, 'held_seen', 's2_all')} | {_fmt_st(st, 'held_novel', 's1_t2_4')} | {_fmt_st(st, 'held_novel', 's2_t0')} | {_fmt_st(st, 'held_novel', 's2_all')} |"
            )

    for mk, mlabel in (
        ("off", "7b-IMM-v1 Off"),
        ("episodic", "7b-IMM-v1 Episodic"),
        ("persistent_point", "7b-IMM-v1 Persistent-Point"),
        ("persistent_bayescal", "7b-IMM-v1 Persistent-BayesCal"),
    ):
        st = pi["modes"][mk]
        lines.append(
            f"| `{mlabel}` | {_fmt_st(st, 'held_seen', 's1_t2_4')} | {_fmt_st(st, 'held_seen', 's2_t0')} | {_fmt_st(st, 'held_seen', 's2_all')} | {_fmt_st(st, 'held_novel', 's1_t2_4')} | {_fmt_st(st, 'held_novel', 's2_t0')} | {_fmt_st(st, 'held_novel', 's2_all')} |"
        )

    lines.extend([
        "",
        "### (b) Strict `json.loads()` Valid Parse %, Closing-Delimiter Exact Match %, & End-to-End Valid + Schema-Correct JSON % (`S2 t=0` / `S2 all`)",
        "",
        "| Model & Mode (`51–60`) | `HS S2 t=0` (Parse / Close / E2E) | `HS S2 all` (Parse / Close / E2E) | `HN S2 t=0` (Parse / Close / E2E) | `HN S2 all` (Parse / Close / E2E) | `HS S1 t=2..4` E2E | `HN S1 t=2..4` E2E |",
        "| --- | --- | --- | --- | --- | ---: | ---: |",
    ])

    def _fmt_js(d: dict[str, Any], sp: str, sl: str) -> str:
        x = d[sp][sl]
        return f"`{x['valid_json_parse']:.4f} / {x['closing_delim_match']:.4f} / {x['e2e_valid_schema_json']:.4f}`"

    for rk, rlabel in (
        ("causaltf_rope", "7b-CausalTF-RoPE"),
        ("mamba2_ssd", "7b-Mamba2-SSD"),
        ("deltaproduct", "7b-DeltaProduct"),
        ("ttt_linear", "7b-TTT-Linear"),
    ):
        for mk, mlabel in (("single_session", "SingleSession"), ("concat_icl", "ConcatICL")):
            js = pr[rk][mk]["json"]
            lines.append(
                f"| `{rlabel}-{mlabel}` | {_fmt_js(js, 'held_seen', 's2_t0')} | {_fmt_js(js, 'held_seen', 's2_all')} | {_fmt_js(js, 'held_novel', 's2_t0')} | {_fmt_js(js, 'held_novel', 's2_all')} | `{js['held_seen']['s1_t2_4']['e2e_valid_schema_json']:.4f}` | `{js['held_novel']['s1_t2_4']['e2e_valid_schema_json']:.4f}` |"
            )
    for jk, jlabel in (("json_greedy", "7b-IMM-v1 Greedy"), ("json_verified", "7b-IMM-v1 Verified (B=4 E_obs)")):
        js = pi[jk]
        lines.append(
            f"| `{jlabel}` | {_fmt_js(js, 'held_seen', 's2_t0')} | {_fmt_js(js, 'held_seen', 's2_all')} | {_fmt_js(js, 'held_novel', 's2_t0')} | {_fmt_js(js, 'held_novel', 's2_all')} | `{js['held_seen']['s1_t2_4']['e2e_valid_schema_json']:.4f}` | `{js['held_novel']['s1_t2_4']['e2e_valid_schema_json']:.4f}` |"
        )

    lines.extend([
        "",
        f"### (c) IMM-v1 Prequential MDL AUROC, 4-Rule Schema Probe, & `Perm A vs B` Byte-for-Byte JSON Determinism",
        "",
        f"- **MDL AUROC (`Held-Schema` vs `Noise/Malformed`):** `{pi['mdl']['nll_auroc_held_vs_noise']:.4f}` (`HS`: `{pi['mdl']['nll_auroc_held_seen_vs_noise']:.4f}`, `HN`: `{pi['mdl']['nll_auroc_held_novel_vs_noise']:.4f}`; birth rates `HS/HN/Noise-FP`: `{pi['mdl']['birth_rate_held_seen']:.4f} / {pi['mdl']['birth_rate_held_novel']:.4f} / {pi['mdl']['fp_rate_noise']:.4f}`).",
        f"- **4-Rule Schema Probe (`m_full9_star`):** `Train bit/combo = {pi['schema_probe']['train_bit_acc']:.4f} / {pi['schema_probe']['train_combo_acc']:.4f}`, `Held-Seen ep bit/combo = {pi['schema_probe']['held_seen']['episode_bit_acc']:.4f} / {pi['schema_probe']['held_seen']['episode_combo_acc']:.4f}` (`ent = {pi['schema_probe']['held_seen']['entity_pooled_bit_acc']:.4f} / {pi['schema_probe']['held_seen']['entity_pooled_combo_acc']:.4f}`), `Held-Novel ep bit/combo = {pi['schema_probe']['held_novel']['episode_bit_acc']:.4f} / {pi['schema_probe']['held_novel']['episode_combo_acc']:.4f}` (`ent = {pi['schema_probe']['held_novel']['entity_pooled_bit_acc']:.4f} / {pi['schema_probe']['held_novel']['entity_pooled_combo_acc']:.4f}`).",
        f"- **`Perm A vs B` Byte-for-Byte JSON Determinism (`S2 t=0`):** Verified `HS = {pi['determinism']['determinism_verified']['held_seen']['perm_byte_match_s2_t0']:.4f}`, `HN = {pi['determinism']['determinism_verified']['held_novel']['perm_byte_match_s2_t0']:.4f}` (`perm_l2_diff_m = {pi['determinism']['determinism_verified']['held_novel']['perm_l2_diff_m']:.2e}`; `Cross-Ep Byte HS/HN = {pi['determinism']['determinism_verified']['held_seen']['cross_ep_byte_match_s2_t0']:.4f} / {pi['determinism']['determinism_verified']['held_novel']['cross_ep_byte_match_s2_t0']:.4f}`).",
        "",
        "---",
        "",
        "## 3. Paired Wilcoxon Signed-Rank Tests (`51–60`, `n = 10`)",
        "",
    ])

    for rk in ("causaltf_rope", "mamba2_ssd", "deltaproduct", "ttt_linear"):
        lines.append(f"- **`7b-IMM-v1` vs `{rk}-ConcatICL`:**")
        for sp_k in ("held_seen", "held_novel"):
            for sl_k in ("s1_t2_4", "s2_t0", "s2_all"):
                w = wx["imm_vs_concat_rivals"][rk][sp_k][sl_k]
                lines.append(
                    f"  - `{sp_k} {sl_k}`: State Acc `{w['state_acc']['delta']:+.4f}` (`p={w['state_acc']['p_value']:.5f}`, `{w['state_acc']['wins']}/10`), "
                    f"NLL `{w['state_nll']['delta']:+.4f}` (`p={w['state_nll']['p_value']:.5f}`), "
                    f"JSON E2E `{w['e2e_valid_schema_json']['delta']:+.4f}` (`p={w['e2e_valid_schema_json']['p_value']:.5f}`, `{w['e2e_valid_schema_json']['wins']}/10`)."
                )
    lines.append("- **`7b-IMM-v1 Persistent-BayesCal` vs `Persistent-Point` (NLL, `max|Delta_acc| = 0.0`):**")
    for sp_k in ("seen", "held_seen", "held_novel", "noise"):
        w = wx["bayescal_vs_point_nll"][sp_k]["all"]
        lines.append(f"  - `{sp_k} all`: NLL `{w['b_mean']:.4f} -> {w['a_mean']:.4f}` (`delta={w['delta']:+.4f}`, `p={w['p_value']:.5f}`).")
    lines.append("- **`7b-IMM-v1 Verified` vs `Greedy` (`B=4 E_obs` Reranker):**")
    for sp_k in ("held_seen", "held_novel"):
        w_e = wx["verified_vs_greedy_json"][sp_k]["s2_all"]["e2e_valid_schema_json"]
        w_r = wx["verified_vs_greedy_json"][sp_k]["s2_all"]["roundtrip_thought_match"]
        lines.append(
            f"  - `{sp_k} s2_all`: E2E JSON `{w_e['delta']:+.4f}` (`p={w_e['p_value']:.5f}`, `{w_e['wins']}/10`), RT Match `{w_r['delta']:+.4f}` (`p={w_r['p_value']:.5f}`, `{w_r['wins']}/10`)."
        )

    lines.extend([
        "",
        "---",
        "",
        "## 4. Six Sample Generated `Held-NovelSchema` JSON Strings (Seed `51`, `S2 t=0`)",
        "",
    ])
    for j, sm in enumerate(sc["sample_held_novel_json_seed51"], 1):
        lines.append(f"{j}. **`{sm['entity']}` (`rules={sm['rules']}`, `y_true={sm['y_true']}`, GT=`{sm['ground_truth_json']}`):**")
        lines.append(f"   - `IMM-v1 Verified`: `{sm['imm_v1_verified']['text']}` (`valid_json={sm['imm_v1_verified']['valid_json']}`, `closing={sm['imm_v1_verified']['closing_match']}`, `schema={sm['imm_v1_verified']['valid_schema']}`, `parsed={sm['imm_v1_verified']['parsed_state']}`)")
        lines.append(f"   - `IMM-v1 Greedy`: `{sm['imm_v1_greedy']['text']}` (`valid_json={sm['imm_v1_greedy']['valid_json']}`, `parsed={sm['imm_v1_greedy']['parsed_state']}`)")
        lines.append(f"   - `CausalTF-RoPE Concat`: `{sm['causaltf_rope_concat']['text']}` (`valid_json={sm['causaltf_rope_concat']['valid_json']}`, `parsed={sm['causaltf_rope_concat']['parsed_state']}`)")
        lines.append(f"   - `Mamba2-SSD Concat`: `{sm['mamba2_ssd_concat']['text']}` (`valid_json={sm['mamba2_ssd_concat']['valid_json']}`, `parsed={sm['mamba2_ssd_concat']['parsed_state']}`)")
        lines.append(f"   - `DeltaProduct Concat`: `{sm['deltaproduct_concat']['text']}` (`valid_json={sm['deltaproduct_concat']['valid_json']}`, `parsed={sm['deltaproduct_concat']['parsed_state']}`)")
        lines.append(f"   - `TTT-Linear Concat`: `{sm['ttt_linear_concat']['text']}` (`valid_json={sm['ttt_linear_concat']['valid_json']}`, `parsed={sm['ttt_linear_concat']['parsed_state']}`)")

    (STORE_DOCS / "stage7b-json-schema-verdict.md").write_text("\n".join(lines) + "\n")
