"""Campaign runner, plumbing verification, 10-seed pooling, Wilcoxon, and judge for Stage 5a FB15k-237."""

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

from imm_stage5a_fb15k237.dataset import (
    T1_STEPS,
    T2_STEPS,
    UNK_ENT,
    FB15k237Bundle,
    SessionSplit,
    build_fb15k237_inductive_bundle,
    eval_relation_marginal_oracle,
)
from imm_stage5a_fb15k237.model import (
    auroc,
    compute_session_metrics,
    device_report,
    eval_causaltf,
    eval_zerometa,
    get_device,
    infer_obsrls_split,
    select_rls_on_dev,
    semantic_gist_check,
    train_causaltf,
    train_obsrls,
    train_zerometa,
)

ROOT = Path(__file__).resolve().parents[2]
GATES_PATH = Path(__file__).resolve().parent / "gates.json"
PUBLIC_PATH = ROOT / "public" / "data" / "experiment_stage5a_fb15k237.json"
SEED_DIR = ROOT / "public" / "data" / "stage5a_fb15k237"
STORE_DOCS = Path(
    "/home/mrpoink/.local/state/cursor/agent-stores/cursor_agent_stores/"
    "bc-2f2b707f-b5e4-489f-9f8c-a4db0006b184/files/docs"
)

SLICES = ("s1_t0", "s1_t2_4", "s1_all", "s2_t0", "s2_all", "all")
METRICS = ("filt_top1", "exact_top1", "filt_top5", "nll")


def load_gates() -> dict[str, Any]:
    return json.loads(GATES_PATH.read_text())


def gate_hash(gates: dict[str, Any] | None = None) -> str:
    blob = gates if gates is not None else load_gates()
    raw = json.dumps(blob, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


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


def _seed_path(seed: int, repeat: bool = False) -> Path:
    return SEED_DIR / (f"seed_{seed}_repeat.json" if repeat else f"seed_{seed}.json")


def _verify_split_invariants(bundle: FB15k237Bundle, gates: dict[str, Any]) -> None:
    tr_s = set(bundle.train_entities)
    dv_s = set(bundle.dev_entities)
    te_s = set(bundle.test_entities)
    assert tr_s.isdisjoint(dv_s) and tr_s.isdisjoint(te_s) and dv_s.isdisjoint(te_s)
    assert len(tr_s) >= 800
    assert len(te_s) >= 150
    for sp in (bundle.train, bundle.dev, bundle.test):
        for i in range(len(sp.entities)):
            r1 = set(int(x) for x in sp.s1_rel_ids[i])
            r2 = set(int(x) for x in sp.s2_rel_ids[i])
            assert len(r1) == T1_STEPS
            assert len(r2) == T2_STEPS
            assert r1.isdisjoint(r2)
    ora = bundle.split_diagnostics["oracle_test"]["all"]["filt_top1"]
    assert ora < float(gates["oracle_max_filt_top1"]), f"oracle filt_top1={ora} >= 0.55"


@torch.no_grad()
def _check_obsrls_causality_and_affine(
    model: Any,
    bundle: FB15k237Bundle,
    gamma: float,
    m_clip: float | None,
    mdl_lambda: float,
) -> dict[str, float]:
    dev = next(model.parameters()).device
    # 1) Affine identity check
    s1_sub = torch.tensor(bundle.test.s1_tokens[:16, :T1_STEPS], dtype=torch.long, device=dev)
    s1_full_sub = torch.tensor(bundle.test.s1_tokens[:16], dtype=torch.long, device=dev)
    _, b_seq, B_seq, _, _, _ = model.affine_rollout(s1_sub, full_seq_for_obs=s1_full_sub)
    m_rand = torch.randn(16, model.d_mu, device=dev)
    z1, _ = model.predict_from_m(b_seq, B_seq, m_rand)
    z2 = b_seq + torch.einsum("btdm,bm->btd", B_seq, m_rand)
    affine_err = float((z1 - z2).abs().max().item())

    # 2) Future peek check on ObsRLS (perturbing x_t at t=3 must NOT alter predictions at t=0,1,2)
    sp_sub = SessionSplit(
        name="sub",
        entities=bundle.test.entities[:16],
        s1_tokens=bundle.test.s1_tokens[:16].copy(),
        s1_targets=bundle.test.s1_targets[:16].copy(),
        s1_valid_mask=bundle.test.s1_valid_mask[:16].copy(),
        s1_rel_ids=bundle.test.s1_rel_ids[:16].copy(),
        s2_tokens=bundle.test.s2_tokens[:16].copy(),
        s2_targets=bundle.test.s2_targets[:16].copy(),
        s2_valid_mask=bundle.test.s2_valid_mask[:16].copy(),
        s2_rel_ids=bundle.test.s2_rel_ids[:16].copy(),
        entity_local_ids=bundle.test.entity_local_ids[:16].copy(),
    )
    out_ref = infer_obsrls_split(model, sp_sub, gamma=gamma, m_clip=m_clip, mdl_lambda=mdl_lambda)
    sp_pert = SessionSplit(
        name="sub_pert",
        entities=sp_sub.entities,
        s1_tokens=sp_sub.s1_tokens.copy(),
        s1_targets=sp_sub.s1_targets,
        s1_valid_mask=sp_sub.s1_valid_mask,
        s1_rel_ids=sp_sub.s1_rel_ids,
        s2_tokens=sp_sub.s2_tokens,
        s2_targets=sp_sub.s2_targets,
        s2_valid_mask=sp_sub.s2_valid_mask,
        s2_rel_ids=sp_sub.s2_rel_ids,
        entity_local_ids=sp_sub.entity_local_ids,
    )
    sp_pert.s1_tokens[:, 3, :] = UNK_ENT
    out_pert = infer_obsrls_split(model, sp_pert, gamma=gamma, m_clip=m_clip, mdl_lambda=mdl_lambda)
    peek_ep = float(np.max(np.abs(out_ref["episodic"][0][:, :3, :] - out_pert["episodic"][0][:, :3, :])))

    # Perturbing x_close or S2 must NOT alter S1 predictions
    sp_pert2 = SessionSplit(
        name="sub_pert2",
        entities=sp_sub.entities,
        s1_tokens=sp_sub.s1_tokens.copy(),
        s1_targets=sp_sub.s1_targets,
        s1_valid_mask=sp_sub.s1_valid_mask,
        s1_rel_ids=sp_sub.s1_rel_ids,
        s2_tokens=sp_sub.s2_tokens.copy(),
        s2_targets=sp_sub.s2_targets,
        s2_valid_mask=sp_sub.s2_valid_mask,
        s2_rel_ids=sp_sub.s2_rel_ids,
        entity_local_ids=sp_sub.entity_local_ids,
    )
    sp_pert2.s1_tokens[:, T1_STEPS, :] = UNK_ENT
    sp_pert2.s2_tokens[:, :, :] = UNK_ENT
    out_pert2 = infer_obsrls_split(model, sp_pert2, gamma=gamma, m_clip=m_clip, mdl_lambda=mdl_lambda)
    peek_close = float(np.max(np.abs(out_ref["episodic"][0] - out_pert2["episodic"][0])))

    # 3) y_test scramble gap == 0.0
    sp_scram = SessionSplit(
        name="sub_scram",
        entities=sp_sub.entities,
        s1_tokens=sp_sub.s1_tokens.copy(),
        s1_targets=(sp_sub.s1_targets + 17) % 128,
        s1_valid_mask=sp_sub.s1_valid_mask,
        s1_rel_ids=sp_sub.s1_rel_ids,
        s2_tokens=sp_sub.s2_tokens.copy(),
        s2_targets=(sp_sub.s2_targets + 29) % 128,
        s2_valid_mask=sp_sub.s2_valid_mask,
        s2_rel_ids=sp_sub.s2_rel_ids,
        entity_local_ids=sp_sub.entity_local_ids,
    )
    out_scram = infer_obsrls_split(model, sp_scram, gamma=gamma, m_clip=m_clip, mdl_lambda=mdl_lambda)
    y_gap = max(
        float(np.max(np.abs(out_ref["m_s1_star"] - out_scram["m_s1_star"]))),
        float(np.max(np.abs(out_ref["m_full_star"] - out_scram["m_full_star"]))),
        float(np.max(np.abs(out_ref["persistent"][1] - out_scram["persistent"][1]))),
    )

    # 4) Verify E_obs uses full unmasked clause tokens while sigma masks entity tokens
    tr_sub = torch.tensor(bundle.train.s1_tokens[:8, :T1_STEPS], dtype=torch.long, device=dev)
    tr_sub_ent_perm = tr_sub.clone()
    tr_sub_ent_perm[:, :, 4] = tr_sub_ent_perm[:, :, 4].roll(1, dims=0)
    sig_diff = float((model.encode_sigma(tr_sub) - model.encode_sigma(tr_sub_ent_perm)).abs().max().item())
    obs_diff = float((model.encode_obs_full(tr_sub) - model.encode_obs_full(tr_sub_ent_perm)).abs().max().item())
    assert sig_diff == 0.0, f"encode_sigma leaked entity token: sig_diff={sig_diff}"
    assert obs_diff > 1e-4, f"encode_obs_full did not read full clause tokens: obs_diff={obs_diff}"

    return {
        "affine_err": affine_err,
        "future_peek": max(peek_ep, peek_close),
        "y_test_scramble_gap": y_gap,
        "sigma_ent_mask_diff": sig_diff,
        "obs_full_clause_diff": obs_diff,
        "e_obs_full_clause_tokens": True,
    }


def run_seed(seed: int, repeat: bool = False) -> dict[str, Any]:
    gates = load_gates()
    bundle = build_fb15k237_inductive_bundle(expected_split_sha=str(gates["expected_split_sha"]))
    _verify_split_invariants(bundle, gates)

    t0_all = time.perf_counter()

    # 1) 5a-CausalTF (SingleSession & ConcatICL)
    tf_model, tf_fit = train_causaltf(bundle, gates, int(seed))
    tf_single_test, tf_concat_test, tf_peek = eval_causaltf(tf_model, bundle.test)
    tf_single_dev, tf_concat_dev, _ = eval_causaltf(tf_model, bundle.dev)
    assert tf_peek <= float(gates["future_peek_max"]), f"CausalTF future_peek={tf_peek}"
    del tf_model

    # 2) 5a-Stable-ZeroMeta
    zm_model, zm_fit = train_zerometa(bundle, gates, int(seed))
    zm_test, zm_spec, zm_peek = eval_zerometa(zm_model, bundle.test)
    zm_dev, _, _ = eval_zerometa(zm_model, bundle.dev)
    assert zm_peek <= float(gates["future_peek_max"]), f"ZeroMeta future_peek={zm_peek}"
    assert zm_spec["max_eig_mag"] <= 1.0 + float(gates["eig_tol"])
    assert zm_spec["mixed_max_eig_mag"] <= 1.0 + float(gates["eig_tol"])
    del zm_model

    # 3) 5a-ObsRLS
    rls_model, rls_fit = train_obsrls(bundle, gates, int(seed))
    dev_sel = select_rls_on_dev(rls_model, bundle.dev, bundle.dev_noise, gates)
    gamma = float(dev_sel["gamma"])
    m_clip = dev_sel["m_clip"]
    mdl_lambda = float(dev_sel["mdl_lambda"])

    rls_real = infer_obsrls_split(rls_model, bundle.test, gamma=gamma, m_clip=m_clip, mdl_lambda=mdl_lambda)
    rls_noise = infer_obsrls_split(rls_model, bundle.test_noise, gamma=gamma, m_clip=m_clip, mdl_lambda=mdl_lambda)

    mixed_cat = torch.cat([rls_real["a_cat"], rls_noise["a_cat"]], dim=0)
    rls_model.bank.assert_stable(mixed_cat, tol=float(gates["eig_tol"]))
    rls_spec = rls_model.bank.spectral_report(mixed_cat)
    al_cat = torch.cat([rls_real["alpha_cat"], rls_noise["alpha_cat"]], dim=0).clamp_min(1e-8)
    rls_spec["mixing_entropy_mean"] = float((-(al_cat * al_cat.log()).sum(dim=-1)).mean().item())

    rls_modes: dict[str, Any] = {}
    for mk in ("off", "episodic", "persistent"):
        l1, l2 = rls_real[mk]
        rls_modes[mk] = compute_session_metrics(l1, l2, bundle.test)

    # Prequential MDL AUROC (Real vs Shuffled-Noise on Held-Test)
    sc_nll = np.concatenate([rls_real["delta_mdl_nll"], rls_noise["delta_mdl_nll"]])
    sc_res = np.concatenate([rls_real["delta_mdl_res"], rls_noise["delta_mdl_res"]])
    lbs = np.concatenate([
        np.ones(len(rls_real["delta_mdl_nll"]), dtype=np.int64),
        np.zeros(len(rls_noise["delta_mdl_nll"]), dtype=np.int64),
    ])
    m_s1_norms = np.linalg.norm(rls_real["m_s1_star"], axis=-1)
    m_full_norms = np.linalg.norm(rls_real["m_full_star"], axis=-1)
    mdl_stats = {
        "mdl_auroc_nll": auroc(sc_nll, lbs),
        "mdl_auroc_res": auroc(sc_res, lbs),
        "birth_rate": float(rls_real["born"].mean()),
        "fp_rate": float(rls_noise["born"].mean()),
        "mean_delta_mdl_real": float(rls_real["delta_mdl_nll"].mean()),
        "mean_delta_mdl_noise": float(rls_noise["delta_mdl_nll"].mean()),
        "mean_m_s1_norm": float(m_s1_norms.mean()),
        "max_m_s1_norm": float(m_s1_norms.max()),
        "mean_m_full_norm": float(m_full_norms.mean()),
    }

    checks = _check_obsrls_causality_and_affine(rls_model, bundle, gamma, m_clip, mdl_lambda)
    assert checks["affine_err"] <= float(gates["affine_tol"]), f"affine_err={checks['affine_err']}"
    assert checks["future_peek"] <= float(gates["future_peek_max"]), f"ObsRLS future_peek={checks['future_peek']}"
    assert checks["y_test_scramble_gap"] == 0.0, f"y_test_scramble_gap={checks['y_test_scramble_gap']}"

    gist_check = (
        semantic_gist_check(rls_model, bundle, rls_real["m_full_star"], n_entities=12, top_k=3)
        if int(seed) in (51, int(gates["plumbing_seed"]))
        else []
    )

    with torch.no_grad():
        sv_m = torch.linalg.svdvals(rls_model.train_entity_bank.weight).cpu().numpy()
        sv_phi = torch.linalg.svdvals(rls_model.w_phi.weight).cpu().numpy()
    def _eff_rank(sv: np.ndarray) -> float:
        s = float(sv.sum())
        if s <= 1e-12:
            return 0.0
        p = sv / s
        p = p[p > 1e-12]
        return float(np.exp(-np.sum(p * np.log(p))))

    rls_spec["m_train_eff_rank"] = _eff_rank(sv_m)
    rls_spec["w_phi_eff_rank"] = _eff_rank(sv_phi)
    del rls_model

    # Parameter parity check (±5% around target 120k)
    ne_vals = [tf_fit["params"]["non_emb"], zm_fit["params"]["non_emb"], rls_fit["params"]["non_emb"]]
    assert (max(ne_vals) - min(ne_vals)) / float(np.mean(ne_vals)) <= 0.05

    oracle_test = eval_relation_marginal_oracle(bundle.test, bundle.rel_marginal_probs)
    peak_vram = max(tf_fit["peak_vram_bytes"], zm_fit["peak_vram_bytes"], rls_fit["peak_vram_bytes"])
    total_wall = float(time.perf_counter() - t0_all)

    return {
        "seed": int(seed),
        "repeat": bool(repeat),
        "gate_hash": gate_hash(gates),
        "split_sha256": bundle.split_sha256,
        "direction_mode": bundle.direction_mode,
        "vocab_size": bundle.vocab_size,
        "n_train_entities": len(bundle.train_entities),
        "n_dev_entities": len(bundle.dev_entities),
        "n_test_entities": len(bundle.test_entities),
        "compute": device_report(),
        "peak_vram_bytes": int(peak_vram),
        "wall_clock_s": total_wall,
        "public_beat_claim": False,
        "is_general_model": False,
        "oracle_test": oracle_test,
        "models": {
            "causaltf": {
                "params": tf_fit["params"],
                "loss_first": tf_fit["loss_first"],
                "loss_last": tf_fit["loss_last"],
                "wall_clock_s": tf_fit["wall_clock_s"],
                "peak_vram_bytes": tf_fit["peak_vram_bytes"],
                "future_peek": tf_peek,
                "dev": {"single_session": tf_single_dev, "concat_icl": tf_concat_dev},
                "modes": {"single_session": tf_single_test, "concat_icl": tf_concat_test},
            },
            "stable_zerometa": {
                "params": zm_fit["params"],
                "loss_first": zm_fit["loss_first"],
                "loss_last": zm_fit["loss_last"],
                "wall_clock_s": zm_fit["wall_clock_s"],
                "peak_vram_bytes": zm_fit["peak_vram_bytes"],
                "future_peek": zm_peek,
                "spectral": zm_spec,
                "dev": zm_dev,
                "modes": {"default": zm_test},
            },
            "obs_rls": {
                "params": rls_fit["params"],
                "loss_first": rls_fit["loss_first"],
                "loss_last": rls_fit["loss_last"],
                "wall_clock_s": rls_fit["wall_clock_s"],
                "peak_vram_bytes": rls_fit["peak_vram_bytes"],
                "dev_selection": dev_sel,
                "spectral": rls_spec,
                "checks": checks,
                "mdl": mdl_stats,
                "modes": rls_modes,
                "gist_check": gist_check,
            },
        },
    }


def run_plumbing() -> dict[str, Any]:
    gates = load_gates()
    seed = int(gates["plumbing_seed"])
    res = run_seed(seed, repeat=False)
    SEED_DIR.mkdir(parents=True, exist_ok=True)
    (SEED_DIR / f"plumbing_{seed}.json").write_text(json.dumps(res, indent=2) + "\n")

    tf_p = res["models"]["causaltf"]
    zm_p = res["models"]["stable_zerometa"]
    rls_p = res["models"]["obs_rls"]
    return {
        "plumbing": "ok",
        "gate_hash": res["gate_hash"],
        "split_sha256": res["split_sha256"],
        "direction_mode": res["direction_mode"],
        "n_train_entities": res["n_train_entities"],
        "n_dev_entities": res["n_dev_entities"],
        "n_test_entities": res["n_test_entities"],
        "oracle_all_filt_top1": res["oracle_test"]["all"]["filt_top1"],
        "oracle_s2_all_filt_top1": res["oracle_test"]["s2_all"]["filt_top1"],
        "non_emb": {
            "causaltf": tf_p["params"]["non_emb"],
            "stable_zerometa": zm_p["params"]["non_emb"],
            "obs_rls": rls_p["params"]["non_emb"],
        },
        "checks": {
            "causaltf_future_peek": tf_p["future_peek"],
            "zerometa_future_peek": zm_p["future_peek"],
            "zerometa_max_eig": zm_p["spectral"]["max_eig_mag"],
            "obs_rls_checks": rls_p["checks"],
            "obs_rls_max_eig": rls_p["spectral"]["max_eig_mag"],
            "obs_rls_mixed_max_eig": rls_p["spectral"]["mixed_max_eig_mag"],
        },
        "preview": {
            "causaltf_single_s2_all": tf_p["modes"]["single_session"]["s2_all"],
            "causaltf_concat_s2_all": tf_p["modes"]["concat_icl"]["s2_all"],
            "zerometa_s2_all": zm_p["modes"]["default"]["s2_all"],
            "obsrls_off_s2_all": rls_p["modes"]["off"]["s2_all"],
            "obsrls_ep_s2_all": rls_p["modes"]["episodic"]["s2_all"],
            "obsrls_per_s2_all": rls_p["modes"]["persistent"]["s2_all"],
            "obsrls_s1_t2_4": rls_p["modes"]["persistent"]["s1_t2_4"],
            "obsrls_s2_t0": rls_p["modes"]["persistent"]["s2_t0"],
            "obsrls_dev_selection": rls_p["dev_selection"],
            "obsrls_mdl": rls_p["mdl"],
        },
        "peak_vram_mib": float(res["peak_vram_bytes"] / (1024 * 1024)),
        "wall_clock_s": res["wall_clock_s"],
    }


def _pool_model_mode(loaded: list[dict[str, Any]], model_key: str, mode_key: str) -> dict[str, Any]:
    sl_sum: dict[str, Any] = {}
    per_seed: dict[str, dict[str, list[float]]] = {}
    for sl in SLICES:
        per_seed[sl] = {}
        sl_sum[sl] = {}
        for m in METRICS:
            vals = [float(r["models"][model_key]["modes"][mode_key][sl][m]) for r in loaded]
            per_seed[sl][m] = vals
            sl_sum[sl][m] = float(np.mean(vals))
            sl_sum[sl][f"{m}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        sl_sum[sl]["n"] = int(loaded[0]["models"][model_key]["modes"][mode_key][sl]["n"])
    return {"slices": sl_sum, "per_seed": per_seed}


def judge_scorecard() -> dict[str, Any]:
    gates = load_gates()
    seeds = [int(s) for s in gates["scored_seeds"]]
    loaded = [json.loads(_seed_path(s).read_text()) for s in seeds]
    rep = json.loads(_seed_path(int(gates["repeat_seed"]), repeat=True).read_text())
    blind = json.loads(_seed_path(int(gates["blind_seed"])).read_text())
    s51 = loaded[0]

    # Determinism repeat gap check across all models, modes, slices, metrics
    max_rep_gap = 0.0
    model_modes = (
        ("causaltf", ("single_session", "concat_icl")),
        ("stable_zerometa", ("default",)),
        ("obs_rls", ("off", "episodic", "persistent")),
    )
    for mk, modes in model_modes:
        for md in modes:
            for sl in SLICES:
                for m in METRICS:
                    va = float(s51["models"][mk]["modes"][md][sl][m])
                    vb = float(rep["models"][mk]["modes"][md][sl][m])
                    max_rep_gap = max(max_rep_gap, abs(va - vb))
    assert max_rep_gap <= float(gates["repeat_gap_max"]), f"repeat_gap={max_rep_gap}"

    # Verify all causality/stability bounds across all 12 runs
    all_runs = loaded + [rep, blind]
    for r in all_runs:
        assert r["models"]["causaltf"]["future_peek"] <= float(gates["future_peek_max"])
        assert r["models"]["stable_zerometa"]["future_peek"] <= float(gates["future_peek_max"])
        assert r["models"]["stable_zerometa"]["spectral"]["max_eig_mag"] <= 1.0 + float(gates["eig_tol"])
        chk = r["models"]["obs_rls"]["checks"]
        assert chk["future_peek"] <= float(gates["future_peek_max"])
        assert chk["affine_err"] <= float(gates["affine_tol"])
        assert chk["y_test_scramble_gap"] == 0.0
        assert chk["e_obs_full_clause_tokens"] is True
        assert r["models"]["obs_rls"]["spectral"]["max_eig_mag"] <= 1.0 + float(gates["eig_tol"])

    pooled = {
        "causaltf": {
            "params": s51["models"]["causaltf"]["params"],
            "future_peek_max": float(max(r["models"]["causaltf"]["future_peek"] for r in loaded)),
            "modes": {
                "single_session": _pool_model_mode(loaded, "causaltf", "single_session"),
                "concat_icl": _pool_model_mode(loaded, "causaltf", "concat_icl"),
            },
        },
        "stable_zerometa": {
            "params": s51["models"]["stable_zerometa"]["params"],
            "future_peek_max": float(max(r["models"]["stable_zerometa"]["future_peek"] for r in loaded)),
            "spectral": {
                k: float(np.max([r["models"]["stable_zerometa"]["spectral"][k] for r in loaded]) if "max" in k else np.mean([r["models"]["stable_zerometa"]["spectral"][k] for r in loaded]))
                for k in s51["models"]["stable_zerometa"]["spectral"]
            },
            "modes": {"default": _pool_model_mode(loaded, "stable_zerometa", "default")},
        },
        "obs_rls": {
            "params": s51["models"]["obs_rls"]["params"],
            "future_peek_max": float(max(r["models"]["obs_rls"]["checks"]["future_peek"] for r in loaded)),
            "affine_err_max": float(max(r["models"]["obs_rls"]["checks"]["affine_err"] for r in loaded)),
            "y_test_scramble_gap_max": float(max(r["models"]["obs_rls"]["checks"]["y_test_scramble_gap"] for r in loaded)),
            "spectral": {
                k: float(np.max([r["models"]["obs_rls"]["spectral"][k] for r in loaded]) if "max" in k else np.mean([r["models"]["obs_rls"]["spectral"][k] for r in loaded]))
                for k in s51["models"]["obs_rls"]["spectral"]
            },
            "mdl": {
                k: float(np.mean([r["models"]["obs_rls"]["mdl"][k] for r in loaded]))
                for k in s51["models"]["obs_rls"]["mdl"]
            },
            "dev_selections": [r["models"]["obs_rls"]["dev_selection"] for r in loaded],
            "modes": {
                "off": _pool_model_mode(loaded, "obs_rls", "off"),
                "episodic": _pool_model_mode(loaded, "obs_rls", "episodic"),
                "persistent": _pool_model_mode(loaded, "obs_rls", "persistent"),
            },
        },
    }

    # Paired Wilcoxon comparisons (n=10)
    per_per = pooled["obs_rls"]["modes"]["persistent"]["per_seed"]
    oracle_test = s51["oracle_test"]
    comparisons: dict[str, dict[str, list[float]]] = {
        "obsrls_off": pooled["obs_rls"]["modes"]["off"]["per_seed"],
        "obsrls_episodic": pooled["obs_rls"]["modes"]["episodic"]["per_seed"],
        "stable_zerometa": pooled["stable_zerometa"]["modes"]["default"]["per_seed"],
        "causaltf_single": pooled["causaltf"]["modes"]["single_session"]["per_seed"],
        "causaltf_concat": pooled["causaltf"]["modes"]["concat_icl"]["per_seed"],
    }

    wilcoxon_tests: dict[str, Any] = {}
    for ref_name, ref_per in comparisons.items():
        wilcoxon_tests[f"obsrls_persistent_vs_{ref_name}"] = {}
        for sl in ("s1_t0", "s1_t2_4", "s2_t0", "s2_all", "all"):
            wilcoxon_tests[f"obsrls_persistent_vs_{ref_name}"][sl] = {}
            for m in METRICS:
                ours = np.asarray(per_per[sl][m], dtype=np.float64)
                ref = np.asarray(ref_per[sl][m], dtype=np.float64)
                wilcoxon_tests[f"obsrls_persistent_vs_{ref_name}"][sl][m] = {
                    "ours_mean": float(ours.mean()),
                    "ref_mean": float(ref.mean()),
                    "delta": float(ours.mean() - ref.mean()),
                    "p_value": exact_wilcoxon_two_sided(ours - ref),
                    "wins": int(np.sum(ours < ref) if m == "nll" else np.sum(ours > ref)),
                }

    # Also compare Persistent vs Relation-Marginal Oracle
    wilcoxon_tests["obsrls_persistent_vs_oracle"] = {}
    for sl in ("s1_t0", "s1_t2_4", "s2_t0", "s2_all", "all"):
        wilcoxon_tests["obsrls_persistent_vs_oracle"][sl] = {}
        for m in METRICS:
            ours = np.asarray(per_per[sl][m], dtype=np.float64)
            oval = float(oracle_test[sl][m])
            wilcoxon_tests["obsrls_persistent_vs_oracle"][sl][m] = {
                "ours_mean": float(ours.mean()),
                "oracle": oval,
                "delta": float(ours.mean() - oval),
                "p_value": exact_wilcoxon_two_sided(ours - oval),
                "wins": int(np.sum(ours < oval) if m == "nll" else np.sum(ours > oval)),
            }

    peak_vram = max(int(r["peak_vram_bytes"]) for r in all_runs)
    sum_wall = sum(float(r["wall_clock_s"]) for r in all_runs)
    pool_meta_p = SEED_DIR / "pool_meta.json"
    pool_wall = float(json.loads(pool_meta_p.read_text())["wall_clock_seconds"]) if pool_meta_p.exists() else sum_wall
    comp = s51["compute"]

    scorecard = {
        "stage": gates["stage"],
        "gate_hash": gate_hash(gates),
        "split_sha256": s51["split_sha256"],
        "direction_mode": s51["direction_mode"],
        "dataset_summary": {
            "n_train_entities": s51["n_train_entities"],
            "n_dev_entities": s51["n_dev_entities"],
            "n_test_entities": s51["n_test_entities"],
            "vocab_size": s51["vocab_size"],
            "oracle_test": oracle_test,
        },
        "seeds": seeds,
        "gpu_name": comp["gpu_name"],
        "cuda_version": comp["cuda_version"],
        "torch": comp["torch"],
        "max_workers": int(gates["max_workers"]),
        "threads": int(gates["threads"]),
        "peak_vram_bytes": peak_vram,
        "peak_vram_mib": float(peak_vram / (1024 * 1024)),
        "wall_clock_seconds": pool_wall,
        "sum_seed_seconds": sum_wall,
        "repeat_gap": float(max_rep_gap),
        "public_beat_claim": False,
        "is_general_model": False,
        "pooled": pooled,
        "wilcoxon": wilcoxon_tests,
        "seed51_gist_check": s51["models"]["obs_rls"]["gist_check"],
        "blind": blind,
        "repeat": rep,
    }

    PUBLIC_PATH.parent.mkdir(parents=True, exist_ok=True)
    PUBLIC_PATH.write_text(json.dumps(scorecard, indent=2) + "\n")
    return scorecard
