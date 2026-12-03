"""Campaign runner, plumbing verification, 12-seed pooling, Wilcoxon, and judge for Stage 5b FB15k-237."""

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

from imm_stage5b_fb15k237.dataset import (
    K_TAILS,
    T1_STEPS,
    T2_STEPS,
    UNK_ENT,
    FB15k237Bundle,
    SessionSplit,
    build_fb15k237_dehubbed_bundle,
    eval_relation_marginal_oracle,
)
from imm_stage5b_fb15k237.model import (
    SetObsRLSModel,
    auroc,
    compute_session_metrics,
    device_report,
    eval_causal_seq_model,
    infer_setobsrls_split,
    select_rls_on_dev,
    semantic_gist_check,
    train_causaltf,
    train_gated_deltanet,
    train_setobsrls,
)

ROOT = Path(__file__).resolve().parents[2]
GATES_PATH = Path(__file__).resolve().parent / "gates.json"
PUBLIC_PATH = ROOT / "public" / "data" / "experiment_stage5b_fb15k237.json"
SEED_DIR = ROOT / "public" / "data" / "stage5b_fb15k237"

SLICES = ("s1_t0", "s1_t2_3", "s1_all", "s2_t0", "s2_all", "all")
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
    assert len(te_s) >= int(gates["min_test_entities"])
    for sp in (bundle.train, bundle.dev, bundle.test):
        for i in range(len(sp.entities)):
            r1 = set(int(x) for x in sp.s1_rel_ids[i])
            r2 = set(int(x) for x in sp.s2_rel_ids[i])
            assert len(r1) == T1_STEPS
            assert len(r2) == T2_STEPS
            assert r1.isdisjoint(r2)
    ora_s2 = bundle.split_diagnostics["oracle_test"]["s2_all"]["filt_top1"]
    assert ora_s2 <= float(gates["oracle_s2_max_filt_top1"]), f"oracle S2 all filt_top1={ora_s2} > 0.42"


@torch.no_grad()
def _check_setobsrls_invariants(
    model: SetObsRLSModel,
    bundle: FB15k237Bundle,
    gamma: float,
    m_clip: float | None,
    mdl_lambda: float,
    kappa: float,
) -> dict[str, Any]:
    dev = next(model.parameters()).device

    # 1) Affine identity check
    s1_rel_sub = torch.tensor(bundle.test.s1_rel_tokens[:16], dtype=torch.long, device=dev)
    _, b_seq, B_seq, _, _ = model.affine_query_map(s1_rel_sub)
    m_rand = torch.randn(16, model.d_mu, device=dev)
    z1, _ = model.predict_from_m(b_seq, B_seq, m_rand)
    z2 = b_seq + torch.einsum("btdm,bm->btd", B_seq, m_rand)
    affine_err = float((z1 - z2).abs().max().item())

    # 2) Order-invariance check on E_rel (permuting steps must permute b_t, B_t identically)
    perm_idx = torch.tensor([3, 1, 0, 2], dtype=torch.long, device=dev)
    _, b_perm, B_perm, _, _ = model.affine_query_map(s1_rel_sub[:, perm_idx])
    order_inv_err = max(
        float((b_perm - b_seq[:, perm_idx]).abs().max().item()),
        float((B_perm - B_seq[:, perm_idx]).abs().max().item()),
    )

    # 3) Future peek check (perturbing step 3 / S2 must NOT alter predictions at S1 t=0,1,2)
    sp_sub = SessionSplit(
        name="sub",
        entities=bundle.test.entities[:16],
        s1_causal_tokens=bundle.test.s1_causal_tokens[:16].copy(),
        s1_rel_tokens=bundle.test.s1_rel_tokens[:16].copy(),
        s1_fact_tokens=bundle.test.s1_fact_tokens[:16].copy(),
        s1_targets=bundle.test.s1_targets[:16].copy(),
        s1_valid_mask=bundle.test.s1_valid_mask[:16].copy(),
        s1_rel_ids=bundle.test.s1_rel_ids[:16].copy(),
        s2_causal_tokens=bundle.test.s2_causal_tokens[:16].copy(),
        s2_rel_tokens=bundle.test.s2_rel_tokens[:16].copy(),
        s2_fact_tokens=bundle.test.s2_fact_tokens[:16].copy(),
        s2_targets=bundle.test.s2_targets[:16].copy(),
        s2_valid_mask=bundle.test.s2_valid_mask[:16].copy(),
        s2_rel_ids=bundle.test.s2_rel_ids[:16].copy(),
        entity_local_ids=bundle.test.entity_local_ids[:16].copy(),
    )
    out_ref = infer_setobsrls_split(
        model, sp_sub, gamma=gamma, m_clip=m_clip, mdl_lambda=mdl_lambda, kappa=kappa
    )

    sp_pert = SessionSplit(
        name="sub_pert",
        entities=sp_sub.entities,
        s1_causal_tokens=sp_sub.s1_causal_tokens,
        s1_rel_tokens=sp_sub.s1_rel_tokens.copy(),
        s1_fact_tokens=sp_sub.s1_fact_tokens.copy(),
        s1_targets=sp_sub.s1_targets,
        s1_valid_mask=sp_sub.s1_valid_mask,
        s1_rel_ids=sp_sub.s1_rel_ids,
        s2_causal_tokens=sp_sub.s2_causal_tokens,
        s2_rel_tokens=sp_sub.s2_rel_tokens.copy(),
        s2_fact_tokens=sp_sub.s2_fact_tokens.copy(),
        s2_targets=sp_sub.s2_targets,
        s2_valid_mask=sp_sub.s2_valid_mask,
        s2_rel_ids=sp_sub.s2_rel_ids,
        entity_local_ids=sp_sub.entity_local_ids,
    )
    sp_pert.s1_rel_tokens[:, 3, :] = UNK_ENT
    sp_pert.s1_fact_tokens[:, 3, :] = UNK_ENT
    sp_pert.s2_rel_tokens[:, :, :] = UNK_ENT
    sp_pert.s2_fact_tokens[:, :, :] = UNK_ENT
    out_pert = infer_setobsrls_split(
        model, sp_pert, gamma=gamma, m_clip=m_clip, mdl_lambda=mdl_lambda, kappa=kappa
    )
    peek_s1 = float(np.max(np.abs(out_ref["episodic"][0][:, :3, :] - out_pert["episodic"][0][:, :3, :])))

    # Perturbing S1 fact at step 2 must NOT alter S1 predictions at steps 0,1,2
    sp_pert2 = SessionSplit(
        name="sub_pert2",
        entities=sp_sub.entities,
        s1_causal_tokens=sp_sub.s1_causal_tokens,
        s1_rel_tokens=sp_sub.s1_rel_tokens,
        s1_fact_tokens=sp_sub.s1_fact_tokens.copy(),
        s1_targets=sp_sub.s1_targets,
        s1_valid_mask=sp_sub.s1_valid_mask,
        s1_rel_ids=sp_sub.s1_rel_ids,
        s2_causal_tokens=sp_sub.s2_causal_tokens,
        s2_rel_tokens=sp_sub.s2_rel_tokens,
        s2_fact_tokens=sp_sub.s2_fact_tokens,
        s2_targets=sp_sub.s2_targets,
        s2_valid_mask=sp_sub.s2_valid_mask,
        s2_rel_ids=sp_sub.s2_rel_ids,
        entity_local_ids=sp_sub.entity_local_ids,
    )
    sp_pert2.s1_fact_tokens[:, 2, :] = UNK_ENT
    out_pert2 = infer_setobsrls_split(
        model, sp_pert2, gamma=gamma, m_clip=m_clip, mdl_lambda=mdl_lambda, kappa=kappa
    )
    peek_fact = float(np.max(np.abs(out_ref["episodic"][0][:, :3, :] - out_pert2["episodic"][0][:, :3, :])))

    # 4) y_test scramble gap == 0.0
    sp_scram = SessionSplit(
        name="sub_scram",
        entities=sp_sub.entities,
        s1_causal_tokens=sp_sub.s1_causal_tokens,
        s1_rel_tokens=sp_sub.s1_rel_tokens,
        s1_fact_tokens=sp_sub.s1_fact_tokens,
        s1_targets=(sp_sub.s1_targets + 17) % K_TAILS,
        s1_valid_mask=sp_sub.s1_valid_mask,
        s1_rel_ids=sp_sub.s1_rel_ids,
        s2_causal_tokens=sp_sub.s2_causal_tokens,
        s2_rel_tokens=sp_sub.s2_rel_tokens,
        s2_fact_tokens=sp_sub.s2_fact_tokens,
        s2_targets=(sp_sub.s2_targets + 29) % K_TAILS,
        s2_valid_mask=sp_sub.s2_valid_mask,
        s2_rel_ids=sp_sub.s2_rel_ids,
        entity_local_ids=sp_sub.entity_local_ids,
    )
    out_scram = infer_setobsrls_split(
        model, sp_scram, gamma=gamma, m_clip=m_clip, mdl_lambda=mdl_lambda, kappa=kappa
    )
    y_gap = max(
        float(np.max(np.abs(out_ref["m_s1_star"] - out_scram["m_s1_star"]))),
        float(np.max(np.abs(out_ref["m_full_star"] - out_scram["m_full_star"]))),
        float(np.max(np.abs(out_ref["persistent_point"][1] - out_scram["persistent_point"][1]))),
        float(np.max(np.abs(out_ref["persistent_bayescal"][1] - out_scram["persistent_bayescal"][1]))),
    )

    return {
        "affine_err": affine_err,
        "order_inv_err": order_inv_err,
        "future_peek": max(peek_s1, peek_fact),
        "y_test_scramble_gap": y_gap,
    }


def run_seed(seed: int, repeat: bool = False) -> dict[str, Any]:
    gates = load_gates()
    bundle = build_fb15k237_dehubbed_bundle(expected_split_sha=str(gates["expected_split_sha"]))
    _verify_split_invariants(bundle, gates)

    t0_all = time.perf_counter()

    # 1) 5b-CausalTF (SingleSession & ConcatICL)
    tf_model, tf_fit = train_causaltf(bundle, gates, int(seed))
    tf_single_test, tf_concat_test, tf_peek = eval_causal_seq_model(tf_model, bundle.test)
    tf_single_dev, tf_concat_dev, _ = eval_causal_seq_model(tf_model, bundle.dev)
    assert tf_peek <= float(gates["future_peek_max"]), f"CausalTF future_peek={tf_peek}"
    del tf_model

    # 2) 5b-GatedDeltaNet (SingleSession & ConcatICL)
    dn_model, dn_fit = train_gated_deltanet(bundle, gates, int(seed))
    dn_single_test, dn_concat_test, dn_peek = eval_causal_seq_model(dn_model, bundle.test)
    dn_single_dev, dn_concat_dev, _ = eval_causal_seq_model(dn_model, bundle.dev)
    assert dn_peek <= float(gates["future_peek_max"]), f"GatedDeltaNet future_peek={dn_peek}"
    del dn_model

    # 3) 5b-SetObsRLS (Off, Episodic, Persistent-Point, Persistent-BayesCal)
    rls_model, rls_fit = train_setobsrls(bundle, gates, int(seed))
    dev_sel = select_rls_on_dev(rls_model, bundle.dev, bundle.dev_noise, gates)
    gamma = float(dev_sel["gamma"])
    m_clip = dev_sel["m_clip"]
    mdl_lambda = float(dev_sel["mdl_lambda"])
    kappa = float(dev_sel["kappa"])

    rls_real = infer_setobsrls_split(
        rls_model, bundle.test, gamma=gamma, m_clip=m_clip, mdl_lambda=mdl_lambda, kappa=kappa
    )
    rls_noise = infer_setobsrls_split(
        rls_model, bundle.test_noise, gamma=gamma, m_clip=m_clip, mdl_lambda=mdl_lambda, kappa=kappa
    )

    mixed_cat = torch.cat([rls_real["a_cat"], rls_noise["a_cat"]], dim=0)
    rls_model.bank.assert_stable(mixed_cat, tol=float(gates["eig_tol"]))
    rls_spec = rls_model.bank.spectral_report(mixed_cat)
    al_cat = torch.cat([rls_real["alpha_cat"], rls_noise["alpha_cat"]], dim=0).clamp_min(1e-8)
    rls_spec["mixing_entropy_mean"] = float((-(al_cat * al_cat.log()).sum(dim=-1)).mean().item())

    rls_modes: dict[str, Any] = {}
    for mk in ("off", "episodic", "persistent_point", "persistent_bayescal"):
        l1, l2 = rls_real[mk]
        rls_modes[mk] = compute_session_metrics(l1, l2, bundle.test)

    # Assert max|Delta_acc(Point, BayesCal)| == 0.0 across ALL slices & rank metrics
    max_delta_acc = 0.0
    for sl in SLICES:
        for ak in ("filt_top1", "exact_top1", "filt_top5"):
            d = abs(
                float(rls_modes["persistent_point"][sl][ak])
                - float(rls_modes["persistent_bayescal"][sl][ak])
            )
            max_delta_acc = max(max_delta_acc, d)
    assert max_delta_acc == 0.0, f"max|Delta_acc(Point, BayesCal)|={max_delta_acc} != 0.0"

    # Prequential MDL AUROC (Held-Test vs Shuffled-Noise)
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

    checks = _check_setobsrls_invariants(rls_model, bundle, gamma, m_clip, mdl_lambda, kappa)
    checks["max_delta_acc_point_bayescal"] = max_delta_acc
    assert checks["affine_err"] <= float(gates["affine_tol"]), f"affine_err={checks['affine_err']}"
    assert checks["order_inv_err"] <= float(gates["affine_tol"]), f"order_inv_err={checks['order_inv_err']}"
    assert checks["future_peek"] <= float(gates["future_peek_max"]), f"SetObsRLS future_peek={checks['future_peek']}"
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
    ne_vals = [tf_fit["params"]["non_emb"], dn_fit["params"]["non_emb"], rls_fit["params"]["non_emb"]]
    assert (max(ne_vals) - min(ne_vals)) / float(np.mean(ne_vals)) <= 0.05

    oracle_test = eval_relation_marginal_oracle(bundle.test, bundle.rel_marginal_probs)
    peak_vram = max(tf_fit["peak_vram_bytes"], dn_fit["peak_vram_bytes"], rls_fit["peak_vram_bytes"])
    total_wall = float(time.perf_counter() - t0_all)

    return {
        "seed": int(seed),
        "repeat": bool(repeat),
        "gate_hash": gate_hash(gates),
        "split_sha256": bundle.split_sha256,
        "direction_mode": bundle.direction_mode,
        "vocab_size": bundle.vocab_size,
        "n_surviving_relations": bundle.n_surviving_relations,
        "min_rels_selected": bundle.min_rels_selected,
        "step_counts": bundle.step_counts,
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
            "gated_deltanet": {
                "params": dn_fit["params"],
                "loss_first": dn_fit["loss_first"],
                "loss_last": dn_fit["loss_last"],
                "wall_clock_s": dn_fit["wall_clock_s"],
                "peak_vram_bytes": dn_fit["peak_vram_bytes"],
                "future_peek": dn_peek,
                "dev": {"single_session": dn_single_dev, "concat_icl": dn_concat_dev},
                "modes": {"single_session": dn_single_test, "concat_icl": dn_concat_test},
            },
            "set_obs_rls": {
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
    dn_p = res["models"]["gated_deltanet"]
    rls_p = res["models"]["set_obs_rls"]
    return {
        "plumbing": "ok",
        "gate_hash": res["gate_hash"],
        "split_sha256": res["split_sha256"],
        "direction_mode": res["direction_mode"],
        "n_surviving_relations": res["n_surviving_relations"],
        "min_rels_selected": res["min_rels_selected"],
        "step_counts": res["step_counts"],
        "n_train_entities": res["n_train_entities"],
        "n_dev_entities": res["n_dev_entities"],
        "n_test_entities": res["n_test_entities"],
        "oracle_all_filt_top1": res["oracle_test"]["all"]["filt_top1"],
        "oracle_s2_all_filt_top1": res["oracle_test"]["s2_all"]["filt_top1"],
        "non_emb": {
            "causaltf": tf_p["params"]["non_emb"],
            "gated_deltanet": dn_p["params"]["non_emb"],
            "set_obs_rls": rls_p["params"]["non_emb"],
        },
        "checks": {
            "causaltf_future_peek": tf_p["future_peek"],
            "deltanet_future_peek": dn_p["future_peek"],
            "set_obs_rls_checks": rls_p["checks"],
            "set_obs_rls_max_eig": rls_p["spectral"]["max_eig_mag"],
            "set_obs_rls_mixed_max_eig": rls_p["spectral"]["mixed_max_eig_mag"],
        },
        "preview": {
            "causaltf_single_s2_all": tf_p["modes"]["single_session"]["s2_all"],
            "causaltf_concat_s2_all": tf_p["modes"]["concat_icl"]["s2_all"],
            "deltanet_single_s2_all": dn_p["modes"]["single_session"]["s2_all"],
            "deltanet_concat_s2_all": dn_p["modes"]["concat_icl"]["s2_all"],
            "setrls_off_s2_all": rls_p["modes"]["off"]["s2_all"],
            "setrls_ep_s2_all": rls_p["modes"]["episodic"]["s2_all"],
            "setrls_pt_s2_all": rls_p["modes"]["persistent_point"]["s2_all"],
            "setrls_bc_s2_all": rls_p["modes"]["persistent_bayescal"]["s2_all"],
            "setrls_bc_s1_t2_3": rls_p["modes"]["persistent_bayescal"]["s1_t2_3"],
            "setrls_bc_s2_t0": rls_p["modes"]["persistent_bayescal"]["s2_t0"],
            "setrls_dev_selection": rls_p["dev_selection"],
            "setrls_mdl": rls_p["mdl"],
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
        ("gated_deltanet", ("single_session", "concat_icl")),
        ("set_obs_rls", ("off", "episodic", "persistent_point", "persistent_bayescal")),
    )
    for mk, modes in model_modes:
        for md in modes:
            for sl in SLICES:
                for m in METRICS:
                    va = float(s51["models"][mk]["modes"][md][sl][m])
                    vb = float(rep["models"][mk]["modes"][md][sl][m])
                    max_rep_gap = max(max_rep_gap, abs(va - vb))
    assert max_rep_gap <= float(gates["repeat_gap_max"]), f"repeat_gap={max_rep_gap}"

    # Verify all causality/stability/parity bounds across all 12 runs
    all_runs = loaded + [rep, blind]
    for r in all_runs:
        assert r["models"]["causaltf"]["future_peek"] <= float(gates["future_peek_max"])
        assert r["models"]["gated_deltanet"]["future_peek"] <= float(gates["future_peek_max"])
        chk = r["models"]["set_obs_rls"]["checks"]
        assert chk["future_peek"] <= float(gates["future_peek_max"])
        assert chk["affine_err"] <= float(gates["affine_tol"])
        assert chk["order_inv_err"] <= float(gates["affine_tol"])
        assert chk["y_test_scramble_gap"] == 0.0
        assert chk["max_delta_acc_point_bayescal"] == 0.0
        assert r["models"]["set_obs_rls"]["spectral"]["max_eig_mag"] <= 1.0 + float(gates["eig_tol"])
        assert r["models"]["set_obs_rls"]["spectral"]["mixed_max_eig_mag"] <= 1.0 + float(gates["eig_tol"])

    pooled = {
        "causaltf": {
            "params": s51["models"]["causaltf"]["params"],
            "future_peek_max": float(max(r["models"]["causaltf"]["future_peek"] for r in loaded)),
            "modes": {
                "single_session": _pool_model_mode(loaded, "causaltf", "single_session"),
                "concat_icl": _pool_model_mode(loaded, "causaltf", "concat_icl"),
            },
        },
        "gated_deltanet": {
            "params": s51["models"]["gated_deltanet"]["params"],
            "future_peek_max": float(max(r["models"]["gated_deltanet"]["future_peek"] for r in loaded)),
            "modes": {
                "single_session": _pool_model_mode(loaded, "gated_deltanet", "single_session"),
                "concat_icl": _pool_model_mode(loaded, "gated_deltanet", "concat_icl"),
            },
        },
        "set_obs_rls": {
            "params": s51["models"]["set_obs_rls"]["params"],
            "future_peek_max": float(max(r["models"]["set_obs_rls"]["checks"]["future_peek"] for r in loaded)),
            "affine_err_max": float(max(r["models"]["set_obs_rls"]["checks"]["affine_err"] for r in loaded)),
            "order_inv_err_max": float(max(r["models"]["set_obs_rls"]["checks"]["order_inv_err"] for r in loaded)),
            "y_test_scramble_gap_max": float(max(r["models"]["set_obs_rls"]["checks"]["y_test_scramble_gap"] for r in loaded)),
            "max_delta_acc_point_bayescal": float(max(r["models"]["set_obs_rls"]["checks"]["max_delta_acc_point_bayescal"] for r in loaded)),
            "spectral": {
                k: float(
                    np.max([r["models"]["set_obs_rls"]["spectral"][k] for r in loaded])
                    if "max" in k
                    else np.mean([r["models"]["set_obs_rls"]["spectral"][k] for r in loaded])
                )
                for k in s51["models"]["set_obs_rls"]["spectral"]
            },
            "mdl": {
                k: float(np.mean([r["models"]["set_obs_rls"]["mdl"][k] for r in loaded]))
                for k in s51["models"]["set_obs_rls"]["mdl"]
            },
            "dev_selections": [r["models"]["set_obs_rls"]["dev_selection"] for r in loaded],
            "modes": {
                "off": _pool_model_mode(loaded, "set_obs_rls", "off"),
                "episodic": _pool_model_mode(loaded, "set_obs_rls", "episodic"),
                "persistent_point": _pool_model_mode(loaded, "set_obs_rls", "persistent_point"),
                "persistent_bayescal": _pool_model_mode(loaded, "set_obs_rls", "persistent_bayescal"),
            },
        },
    }

    # Paired Wilcoxon comparisons (n=10): Persistent-BayesCal vs baselines & Point
    per_bc = pooled["set_obs_rls"]["modes"]["persistent_bayescal"]["per_seed"]
    oracle_test = s51["oracle_test"]
    comparisons: dict[str, dict[str, list[float]]] = {
        "off": pooled["set_obs_rls"]["modes"]["off"]["per_seed"],
        "episodic": pooled["set_obs_rls"]["modes"]["episodic"]["per_seed"],
        "persistent_point": pooled["set_obs_rls"]["modes"]["persistent_point"]["per_seed"],
        "deltanet_single": pooled["gated_deltanet"]["modes"]["single_session"]["per_seed"],
        "deltanet_concat": pooled["gated_deltanet"]["modes"]["concat_icl"]["per_seed"],
        "causaltf_single": pooled["causaltf"]["modes"]["single_session"]["per_seed"],
        "causaltf_concat": pooled["causaltf"]["modes"]["concat_icl"]["per_seed"],
    }

    wilcoxon_tests: dict[str, Any] = {}
    for ref_name, ref_per in comparisons.items():
        wilcoxon_tests[f"bayescal_vs_{ref_name}"] = {}
        for sl in ("s1_t0", "s1_t2_3", "s2_t0", "s2_all", "all"):
            wilcoxon_tests[f"bayescal_vs_{ref_name}"][sl] = {}
            for m in METRICS:
                ours = np.asarray(per_bc[sl][m], dtype=np.float64)
                ref = np.asarray(ref_per[sl][m], dtype=np.float64)
                wilcoxon_tests[f"bayescal_vs_{ref_name}"][sl][m] = {
                    "ours_mean": float(ours.mean()),
                    "ref_mean": float(ref.mean()),
                    "delta": float(ours.mean() - ref.mean()),
                    "p_value": exact_wilcoxon_two_sided(ours - ref),
                    "wins": int(np.sum(ours < ref) if m == "nll" else np.sum(ours > ref)),
                }

    wilcoxon_tests["bayescal_vs_oracle"] = {}
    for sl in ("s1_t0", "s1_t2_3", "s2_t0", "s2_all", "all"):
        wilcoxon_tests["bayescal_vs_oracle"][sl] = {}
        for m in METRICS:
            ours = np.asarray(per_bc[sl][m], dtype=np.float64)
            oval = float(oracle_test[sl][m])
            wilcoxon_tests["bayescal_vs_oracle"][sl][m] = {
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
            "n_surviving_relations": s51["n_surviving_relations"],
            "min_rels_selected": s51["min_rels_selected"],
            "step_counts": s51["step_counts"],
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
        "seed51_gist_check": s51["models"]["set_obs_rls"]["gist_check"],
        "blind": blind,
        "repeat": rep,
    }

    PUBLIC_PATH.parent.mkdir(parents=True, exist_ok=True)
    PUBLIC_PATH.write_text(json.dumps(scorecard, indent=2) + "\n")
    return scorecard
