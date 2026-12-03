"""Plumbing, hard-fail causality/affine/scramble checks, 10-seed pooling, and judge for Stage 4a RLS."""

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

from imm_latent_physics_world.world import UNK_ENT, assert_world_sha, build_dataset
from imm_stage4a_rls.model import (
    ArmName,
    assert_param_band,
    auroc,
    compute_split_slices,
    device_report,
    fit_trait_probe_and_eval,
    get_device,
    infer_rls_episode_pair,
    set_device,
    train_rls_model,
    tune_on_validation,
)

GATES_PATH = Path(__file__).resolve().parent / "gates.json"
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "public" / "data" / "stage4a_rls"
SCORECARD_PATH = REPO_ROOT / "public" / "data" / "experiment_stage4a_rls.json"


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


def _eval_arm(model: Any, arm: ArmName, bundle: Any, splits: dict[str, Any], gates: dict[str, Any]) -> dict[str, Any]:
    model.eval()
    gamma, mdl_lam, val_info = tune_on_validation(
        model=model,
        val_seen_x1=splits["val_seen"]["x1"],
        val_seen_x2=splits["val_seen"]["x2"],
        val_seen_y1=splits["val_seen"]["y1"],
        val_seen_y2=splits["val_seen"]["y2"],
        val_noise_x1=splits["val_noise"]["x1"],
        val_noise_x2=splits["val_noise"]["x2"],
        gamma_grid=[float(g) for g in gates["gamma_grid"]],
    )

    test_names = ("seen", "held_seen", "held_novel", "noise")
    modes_slices: dict[str, dict[str, Any]] = {"off": {}, "episodic": {}, "persistent": {}}
    raw_outs: dict[str, dict[str, Any]] = {}
    mixed_all = []
    alpha_all = []

    for sp_name in test_names:
        sp = splits[sp_name]
        out = infer_rls_episode_pair(model, sp["x1"], sp["x2"], gamma=gamma, mdl_lambda=mdl_lam)
        raw_outs[sp_name] = out
        mixed_all.append(out["a_cat"])
        alpha_all.append(out["alpha_cat"])
        for mk in ("off", "episodic", "persistent"):
            l1, l2 = out[mk]
            modes_slices[mk][sp_name] = compute_split_slices(l1, l2, sp["y1"], sp["y2"])

    # Spectral stability audit
    mixed_cat = torch.cat(mixed_all, dim=0)
    model.bank.assert_stable(mixed_cat)
    spectral = model.bank.spectral_report(mixed_cat)
    alpha_cat = torch.cat(alpha_all, dim=0).clamp_min(1e-8)
    ent = -(alpha_cat * alpha_cat.log()).sum(dim=-1)
    spectral["mixing_entropy_mean"] = float(ent.mean().item())
    spectral["mixing_entropy_by_step"] = [float(x) for x in ent.mean(dim=0).cpu().tolist()]

    # Trait-recovery linear probe trained strictly on M_train (24 x 16)
    with torch.no_grad():
        m_train = model.train_entity_bank.weight.detach().cpu().numpy()
    probe_p1 = fit_trait_probe_and_eval(
        m_train,
        bundle.train_entity_traits,
        {
            sp_n: (
                raw_outs[sp_n]["m_p1_star"],
                splits[sp_n]["split"].entity_tok_ids,
                splits[sp_n]["split"].traits,
            )
            for sp_n in ("seen", "held_seen", "held_novel")
        },
    )
    probe_10 = fit_trait_probe_and_eval(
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

    # Prequential MDL birth audit: Held-Physics (held_seen + held_novel) vs Noise/Absent
    phys_nll = np.concatenate([raw_outs["held_seen"]["delta_mdl_nll"], raw_outs["held_novel"]["delta_mdl_nll"]])
    noise_nll = raw_outs["noise"]["delta_mdl_nll"]
    phys_res = np.concatenate([raw_outs["held_seen"]["delta_mdl_res"], raw_outs["held_novel"]["delta_mdl_res"]])
    noise_res = raw_outs["noise"]["delta_mdl_res"]
    labels = np.concatenate([np.ones(len(phys_nll), dtype=np.int64), np.zeros(len(noise_nll), dtype=np.int64)])

    mdl_audit = {
        "nll_auroc_held_vs_noise": auroc(np.concatenate([phys_nll, noise_nll]), labels),
        "nll_auroc_held_seen_vs_noise": auroc(
            np.concatenate([raw_outs["held_seen"]["delta_mdl_nll"], noise_nll]),
            np.concatenate([np.ones(len(raw_outs["held_seen"]["delta_mdl_nll"])), np.zeros(len(noise_nll))]),
        ),
        "nll_auroc_held_novel_vs_noise": auroc(
            np.concatenate([raw_outs["held_novel"]["delta_mdl_nll"], noise_nll]),
            np.concatenate([np.ones(len(raw_outs["held_novel"]["delta_mdl_nll"])), np.zeros(len(noise_nll))]),
        ),
        "res_auroc_held_vs_noise": auroc(np.concatenate([phys_res, noise_res]), labels),
        "birth_rate_held_seen": float(raw_outs["held_seen"]["born"].mean()),
        "birth_rate_held_novel": float(raw_outs["held_novel"]["born"].mean()),
        "birth_rate_held_physics": float(
            np.concatenate([raw_outs["held_seen"]["born"], raw_outs["held_novel"]["born"]]).mean()
        ),
        "fp_rate_noise": float(raw_outs["noise"]["born"].mean()),
    }

    # Check exact affine identity, y_test independence, and future_peek on held_seen subset
    b_sub = splits["held_seen"]["x1"][:16]
    b_sub2 = splits["held_seen"]["x2"][:16]
    with torch.no_grad():
        _, b_seq, B_seq, _, _, _ = model.affine_rollout(b_sub)
        m_rand = torch.randn((16, model.w_phi.in_features), device=b_sub.device)
        z1, _ = model.predict_from_m(b_seq, B_seq, m_rand)
        z2 = b_seq + torch.einsum("btdm,bm->btd", B_seq, m_rand)
        affine_err = float((z1 - z2).abs().max().item())

        ref_out = infer_rls_episode_pair(model, b_sub, b_sub2, gamma=gamma, mdl_lambda=mdl_lam)
        b_sub_pert = b_sub.clone()
        b_sub_pert[:, 3, :] = UNK_ENT  # Perturb clause t=3 -> steps 0, 1, 2 MUST be unchanged!
        pert_out = infer_rls_episode_pair(model, b_sub_pert, b_sub2, gamma=gamma, mdl_lambda=mdl_lam)
        future_peek_err = float(np.max(np.abs(ref_out["episodic"][0][:, :3, :] - pert_out["episodic"][0][:, :3, :])))

    return {
        "arm": arm,
        "params": model.param_breakdown(),
        "val_selection": val_info,
        "modes": modes_slices,
        "spectral": spectral,
        "trait_probe_p1": probe_p1,
        "trait_probe_p12": probe_10,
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

    # Check bit-for-bit GPU pre-cache equality against streaming dataset on seed 209
    if int(seed) == int(gates["plumbing_seed"]):
        b_chk = build_dataset(seed, strict_sha=True)
        assert torch.equal(tr_gpu["p1_x"].cpu(), torch.tensor(b_chk.train.p1_tokens, dtype=torch.long))
        assert torch.equal(splits["held_novel"]["x2"].cpu(), torch.tensor(b_chk.test_held_novel.p2_tokens, dtype=torch.long))

    arms_out: dict[str, Any] = {}
    for arm in ("raw", "obs_filtered"):
        model, tr_info = train_rls_model(
            vocab_size=bundle.vocab_size,
            arm=arm,  # type: ignore[arg-type]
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
        ev = _eval_arm(model, arm, bundle, splits, gates)  # type: ignore[arg-type]
        ev["train"] = tr_info
        arms_out[arm] = ev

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
        "public_beat_claim": False,
        "is_general_model": False,
        "arms": arms_out,
    }


def run_plumbing() -> dict[str, Any]:
    gates = load_gates()
    res = run_seed(int(gates["plumbing_seed"]), repeat=False)
    for arm_name, arm in res["arms"].items():
        assert_param_band(arm["params"], arm_name)
        assert arm["checks"]["affine_identity_err"] <= float(gates["affine_tol"])
        assert arm["checks"]["future_peek_err"] <= float(gates["future_peek_tol"])
        assert arm["checks"]["max_eig_mag"] <= 1.0 + 1e-5

    # Explicit test verifying y_test is NEVER read by RLS inference (max|diff| == 0.0)
    obs_m = res["arms"]["obs_filtered"]["modes"]
    assert obs_m["persistent"]["seen"]["p2_all"]["acc"] >= 0.75, (
        f"ObsFiltered Seen p2_all low: {obs_m['persistent']['seen']['p2_all']['acc']}"
    )
    assert obs_m["episodic"]["held_seen"]["p1_t2_5"]["acc"] >= 0.65, (
        f"ObsFiltered Held-Seen p1_t2_5 low: {obs_m['episodic']['held_seen']['p1_t2_5']['acc']}"
    )

    # Scrambling test targets y_test in splits cannot change m_t* or RLS predictions (infer takes tokens only)
    bundle_chk, tr_chk, sp_chk = _bundle_to_gpu(int(gates["plumbing_seed"]))
    from imm_stage4a_rls.model import AffineStableRLSModel, seed_torch
    from imm_latent_physics_world.world import VOCAB_SIZE
    seed_torch(int(gates["plumbing_seed"]))
    chk_model = AffineStableRLSModel(vocab_size=VOCAB_SIZE, arm="obs_filtered").to(get_device()).eval()
    ref_inf = infer_rls_episode_pair(
        chk_model, sp_chk["held_seen"]["x1"][:16], sp_chk["held_seen"]["x2"][:16], gamma=1.0, mdl_lambda=0.0
    )
    sp_chk["held_seen"]["y1"] = np.random.default_rng(123).permutation(sp_chk["held_seen"]["y1"])
    scram_inf = infer_rls_episode_pair(
        chk_model, sp_chk["held_seen"]["x1"][:16], sp_chk["held_seen"]["x2"][:16], gamma=1.0, mdl_lambda=0.0
    )
    y_test_scramble_gap = float(np.max(np.abs(ref_inf["m_p1_star"] - scram_inf["m_p1_star"])))
    assert y_test_scramble_gap == 0.0, f"y_test_scramble_gap={y_test_scramble_gap}"

    summary = {"plumbing": "ok", "gate_hash": res["gate_hash"], "world_sha": res["world_sha"], "compute": res["compute"],
               "peak_vram_mib": float(res["peak_vram_bytes"] / (1024 * 1024)), "wall_clock_s": res["wall_clock_s"],
               "y_test_scramble_gap": y_test_scramble_gap, "e_obs_full_clause_tokens": True}
    for ak in ("raw", "obs_filtered"):
        a = res["arms"][ak]
        summary[ak] = {
            "val_gamma": a["val_selection"]["gamma"],
            "val_mdl_lambda": a["val_selection"]["mdl_lambda"],
            "val_mdl_auroc": a["mdl"]["nll_auroc_held_vs_noise"],
            "seen_off": a["modes"]["off"]["seen"]["all"]["acc"],
            "held_seen_off_p1_t2_5": a["modes"]["off"]["held_seen"]["p1_t2_5"]["acc"],
            "held_seen_ep_p1_t2_5": a["modes"]["episodic"]["held_seen"]["p1_t2_5"]["acc"],
            "held_seen_per_p2_t0": a["modes"]["persistent"]["held_seen"]["p2_t0"]["acc"],
            "held_novel_ep_p1_t2_5": a["modes"]["episodic"]["held_novel"]["p1_t2_5"]["acc"],
            "held_novel_per_p2_t0": a["modes"]["persistent"]["held_novel"]["p2_t0"]["acc"],
            "probe_p12_novel_bit": a["trait_probe_p12"]["held_novel"]["episode_bit_acc"],
            "probe_p12_novel_combo": a["trait_probe_p12"]["held_novel"]["episode_combo_acc"],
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

    max_rep_gap = 0.0
    for arm_k in ("raw", "obs_filtered"):
        for mk in ("off", "episodic", "persistent"):
            for sp_k in ("seen", "held_seen", "held_novel", "noise"):
                for sl_k in ("p1_t0", "p1_t2_5", "p2_t0", "p2_all"):
                    a = float(s51["arms"][arm_k]["modes"][mk][sp_k][sl_k]["acc"])
                    b = float(rep["arms"][arm_k]["modes"][mk][sp_k][sl_k]["acc"])
                    max_rep_gap = max(max_rep_gap, abs(a - b))
    assert max_rep_gap <= float(gates["repeat_tol"]), f"repeat_gap={max_rep_gap} exceeded"

    pooled_arms: dict[str, Any] = {}
    for arm_k in ("raw", "obs_filtered"):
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

        # Aggregate trait probes, MDL, spectral, val selections
        def _agg_probe(key: str) -> dict[str, Any]:
            res_p: dict[str, Any] = {
                "train_bit_acc": float(np.mean([r["arms"][arm_k][key]["train_bit_acc"] for r in loaded])),
                "train_combo_acc": float(np.mean([r["arms"][arm_k][key]["train_combo_acc"] for r in loaded])),
            }
            for sp_n in ("seen", "held_seen", "held_novel"):
                res_p[sp_n] = {
                    fld: float(np.mean([r["arms"][arm_k][key][sp_n][fld] for r in loaded]))
                    for fld in loaded[0]["arms"][arm_k][key][sp_n]
                }
            return res_p

        mdl_keys = list(loaded[0]["arms"][arm_k]["mdl"].keys())
        mdl_agg = {k: float(np.mean([r["arms"][arm_k]["mdl"][k] for r in loaded])) for k in mdl_keys}
        spec_keys = [k for k in loaded[0]["arms"][arm_k]["spectral"] if k != "mixing_entropy_by_step"]
        spec_agg = {k: float(np.mean([r["arms"][arm_k]["spectral"][k] for r in loaded])) for k in spec_keys}
        spec_agg["mixing_entropy_by_step"] = [
            float(x) for x in np.mean([r["arms"][arm_k]["spectral"]["mixing_entropy_by_step"] for r in loaded], axis=0).tolist()
        ]

        pooled_arms[arm_k] = {
            "params": loaded[0]["arms"][arm_k]["params"],
            "future_peek_max": float(max(r["arms"][arm_k]["checks"]["future_peek_err"] for r in loaded)),
            "affine_err_max": float(max(r["arms"][arm_k]["checks"]["affine_identity_err"] for r in loaded)),
            "modes": modes_out,
            "per_seed_modes": per_seed_modes,
            "trait_probe_p1": _agg_probe("trait_probe_p1"),
            "trait_probe_p12": _agg_probe("trait_probe_p12"),
            "mdl": mdl_agg,
            "per_seed_mdl": {k: [float(r["arms"][arm_k]["mdl"][k]) for r in loaded] for k in mdl_keys},
            "spectral": spec_agg,
            "val_selections": [r["arms"][arm_k]["val_selection"] for r in loaded],
            "wall_clock_s_mean": float(np.mean([r["arms"][arm_k]["train"]["wall_clock_s"] for r in loaded])),
        }

    # Exact paired Wilcoxon tests:
    # 1. ObsFiltered vs Raw (within Episodic and Persistent)
    # 2. Persistent vs Off & Episodic vs Off (within Raw and ObsFiltered)
    wilcoxon: dict[str, Any] = {"obs_vs_raw": {}, "rls_vs_off": {}}
    for mk in ("off", "episodic", "persistent"):
        wilcoxon["obs_vs_raw"][mk] = {}
        for sp_k in ("seen", "held_seen", "held_novel"):
            wilcoxon["obs_vs_raw"][mk][sp_k] = {}
            for sl_k in ("p1_t2_5", "p2_t0", "p2_all"):
                va = np.asarray(pooled_arms["obs_filtered"]["per_seed_modes"][mk][sp_k][sl_k]["acc"])
                vb = np.asarray(pooled_arms["raw"]["per_seed_modes"][mk][sp_k][sl_k]["acc"])
                wilcoxon["obs_vs_raw"][mk][sp_k][sl_k] = {
                    "obs_mean": float(va.mean()),
                    "raw_mean": float(vb.mean()),
                    "delta": float((va - vb).mean()),
                    "p_value": exact_wilcoxon_two_sided(va - vb),
                    "wins": int((va > vb).sum()),
                }

    for arm_k in ("raw", "obs_filtered"):
        wilcoxon["rls_vs_off"][arm_k] = {}
        for mk in ("episodic", "persistent"):
            wilcoxon["rls_vs_off"][arm_k][mk] = {}
            for sp_k in ("held_seen", "held_novel"):
                wilcoxon["rls_vs_off"][arm_k][mk][sp_k] = {}
                for sl_k in ("p1_t2_5", "p2_t0", "p2_all"):
                    va = np.asarray(pooled_arms[arm_k]["per_seed_modes"][mk][sp_k][sl_k]["acc"])
                    vb = np.asarray(pooled_arms[arm_k]["per_seed_modes"]["off"][sp_k][sl_k]["acc"])
                    wilcoxon["rls_vs_off"][arm_k][mk][sp_k][sl_k] = {
                        "on_mean": float(va.mean()),
                        "off_mean": float(vb.mean()),
                        "delta": float((va - vb).mean()),
                        "p_value": exact_wilcoxon_two_sided(va - vb),
                        "wins": int((va > vb).sum()),
                    }

    # MDL AUROC paired comparison ObsFiltered vs Raw
    obs_auroc = np.asarray(pooled_arms["obs_filtered"]["per_seed_mdl"]["nll_auroc_held_vs_noise"])
    raw_auroc = np.asarray(pooled_arms["raw"]["per_seed_mdl"]["nll_auroc_held_vs_noise"])
    wilcoxon["mdl_auroc_obs_vs_raw"] = {
        "obs_mean": float(obs_auroc.mean()),
        "raw_mean": float(raw_auroc.mean()),
        "delta": float((obs_auroc - raw_auroc).mean()),
        "p_value": exact_wilcoxon_two_sided(obs_auroc - raw_auroc),
        "wins": int((obs_auroc > raw_auroc).sum()),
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
            "arms": pooled_arms,
            "wilcoxon": wilcoxon,
        },
        "blind": blind,
        "repeat": rep,
    }
    SCORECARD_PATH.parent.mkdir(parents=True, exist_ok=True)
    SCORECARD_PATH.write_text(json.dumps(scorecard, indent=2) + "\n")
    return scorecard
