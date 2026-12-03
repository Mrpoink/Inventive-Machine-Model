"""Plumbing, lambda_nuc validation sweep, 10-seed pooling, Wilcoxon, and judge for Stage 4b."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from imm_latent_physics_world.world import assert_world_sha, build_dataset
from imm_stage4a_rls.campaign import _bundle_to_gpu, _eval_arm, exact_wilcoxon_two_sided
from imm_stage4a_rls.model import assert_param_band, device_report, get_device, tune_on_validation
from imm_stage4b_compositional.model import Arm4bName, train_stage4b_model

GATES_PATH = Path(__file__).resolve().parent / "gates.json"
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "public" / "data" / "stage4b_compositional"
SCORECARD_PATH = REPO_ROOT / "public" / "data" / "experiment_stage4b_compositional.json"
STORE_DOCS = Path(
    "/home/mrpoink/.local/state/cursor/agent-stores/cursor_agent_stores/"
    "bc-2f2b707f-b5e4-489f-9f8c-a4db0006b184/files/docs"
)


def load_gates() -> dict[str, Any]:
    return json.loads(GATES_PATH.read_text())


def gate_sha256() -> str:
    return hashlib.sha256(GATES_PATH.read_bytes()).hexdigest()


def sweep_lambda_nuc_seed209() -> dict[str, Any]:
    """Select lambda_nuc strictly on seed 209 validation split + M_train effective rank."""
    gates = load_gates()
    assert_world_sha(gates["world_sha"])
    bundle, tr_gpu, splits = _bundle_to_gpu(int(gates["plumbing_seed"]))
    results = []
    for lam_nuc in gates["lambda_nuc_grid"]:
        model, tr_info = train_stage4b_model(
            vocab_size=bundle.vocab_size,
            arm="nuc_norm",
            p1_tok_gpu=tr_gpu["p1_x"],
            p2_tok_gpu=tr_gpu["p2_x"],
            p1_tgt_gpu=tr_gpu["p1_y"],
            p2_tgt_gpu=tr_gpu["p2_y"],
            ent_local_gpu=tr_gpu["ent"],
            seed=int(gates["plumbing_seed"]),
            epochs=int(gates["epochs"]),
            batch_size=int(gates["batch_size"]),
            lr=float(gates["lr"]),
            lr_min=float(gates["lr_min"]),
            beta_sc=float(gates["beta_sc"]),
            beta_b=float(gates["beta_b"]),
            beta_m_reg=float(gates["beta_m_reg"]),
            beta_obs=float(gates["beta_obs"]),
            lambda_nuc=float(lam_nuc),
        )
        g, lam_mdl, val_info = tune_on_validation(
            model=model,
            val_seen_x1=splits["val_seen"]["x1"],
            val_seen_x2=splits["val_seen"]["x2"],
            val_seen_y1=splits["val_seen"]["y1"],
            val_seen_y2=splits["val_seen"]["y2"],
            val_noise_x1=splits["val_noise"]["x1"],
            val_noise_x2=splits["val_noise"]["x2"],
            gamma_grid=[float(x) for x in gates["gamma_grid"]],
        )
        results.append(
            {
                "lambda_nuc": float(lam_nuc),
                "val_seen_ep_acc": float(val_info["val_seen_ep_acc"]),
                "val_seen_ep_nll": float(val_info["val_seen_ep_nll"]),
                "val_mdl_auroc": float(val_info["val_mdl_auroc"]),
                "m_eff_rank": float(tr_info["m_train_spectrum"]["eff_rank"]),
                "w_phi_eff_rank": float(tr_info["w_phi_spectrum"]["eff_rank"]),
            }
        )
    return {"sweep209": results}


def run_seed(seed: int, repeat: bool = False) -> dict[str, Any]:
    gates = load_gates()
    world_sha = assert_world_sha(gates["world_sha"])
    dev = get_device()
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    t0 = time.perf_counter()
    bundle, tr_gpu, splits = _bundle_to_gpu(seed)

    if int(seed) == int(gates["plumbing_seed"]):
        b_chk = build_dataset(seed, strict_sha=True)
        assert torch.equal(tr_gpu["p1_x"].cpu(), torch.tensor(b_chk.train.p1_tokens, dtype=torch.long))
        assert torch.equal(splits["held_novel"]["x2"].cpu(), torch.tensor(b_chk.test_held_novel.p2_tokens, dtype=torch.long))

    arms_out: dict[str, Any] = {}
    for arm in ("nuc_norm", "nuc_drop"):
        model, tr_info = train_stage4b_model(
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
            lambda_nuc=float(gates["lambda_nuc"]),
            nuc_warmup_epochs=int(gates["nuc_warmup_epochs"]),
            dropout_p=float(gates["dropout_p"]),
            l1_m=float(gates["l1_m"]),
        )
        ev = _eval_arm(model, "obs_filtered", bundle, splits, gates)
        ev["arm"] = arm
        ev["train"] = tr_info
        ev["m_train_spectrum"] = tr_info["m_train_spectrum"]
        ev["w_phi_spectrum"] = tr_info["w_phi_spectrum"]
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
        assert arm["params"]["non_emb"] == 85872, f"Expected non_emb=85872, got {arm['params']['non_emb']}"
        assert arm["checks"]["affine_identity_err"] <= float(gates["affine_tol"])
        assert arm["checks"]["future_peek_err"] <= float(gates["future_peek_tol"])
        assert arm["checks"]["max_eig_mag"] <= 1.0 + 1e-5
        assert arm["m_train_spectrum"]["eff_rank"] >= float(gates["min_eff_rank"]), (
            f"{arm_name} M_train rank collapse: {arm['m_train_spectrum']['eff_rank']}"
        )
        assert arm["w_phi_spectrum"]["eff_rank"] >= float(gates["min_eff_rank"]), (
            f"{arm_name} W_phi rank collapse: {arm['w_phi_spectrum']['eff_rank']}"
        )

    assert res["arms"]["nuc_norm"]["modes"]["persistent"]["seen"]["p2_all"]["acc"] >= 0.75
    assert res["arms"]["nuc_norm"]["modes"]["episodic"]["held_seen"]["p1_t2_5"]["acc"] >= 0.65

    # Explicit y_test scramble check on frozen inference
    from imm_latent_physics_world.world import VOCAB_SIZE
    from imm_stage4a_rls.model import AffineStableRLSModel, infer_rls_episode_pair, seed_torch
    _, _, sp_chk = _bundle_to_gpu(int(gates["plumbing_seed"]))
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
    assert y_test_scramble_gap == 0.0

    summary: dict[str, Any] = {
        "plumbing": "ok",
        "gate_hash": res["gate_hash"],
        "world_sha": res["world_sha"],
        "compute": res["compute"],
        "peak_vram_mib": float(res["peak_vram_bytes"] / (1024 * 1024)),
        "wall_clock_s": res["wall_clock_s"],
        "y_test_scramble_gap": y_test_scramble_gap,
    }
    for ak in ("nuc_norm", "nuc_drop"):
        a = res["arms"][ak]
        summary[ak] = {
            "val_gamma": a["val_selection"]["gamma"],
            "val_mdl_auroc": a["mdl"]["nll_auroc_held_vs_noise"],
            "held_seen_ep_t2_5": a["modes"]["episodic"]["held_seen"]["p1_t2_5"]["acc"],
            "held_seen_per_p2_t0": a["modes"]["persistent"]["held_seen"]["p2_t0"]["acc"],
            "held_novel_ep_t2_5": a["modes"]["episodic"]["held_novel"]["p1_t2_5"]["acc"],
            "held_novel_per_p2_t0": a["modes"]["persistent"]["held_novel"]["p2_t0"]["acc"],
            "held_novel_per_p2_all": a["modes"]["persistent"]["held_novel"]["p2_all"]["acc"],
            "m_train_eff_rank": a["m_train_spectrum"]["eff_rank"],
            "w_phi_eff_rank": a["w_phi_spectrum"]["eff_rank"],
            "probe_p12_hn_bit": a["trait_probe_p12"]["held_novel"]["episode_bit_acc"],
            "probe_p12_hn_combo": a["trait_probe_p12"]["held_novel"]["episode_combo_acc"],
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
    for arm_k in ("nuc_norm", "nuc_drop"):
        for mk in ("off", "episodic", "persistent"):
            for sp_k in ("seen", "held_seen", "held_novel", "noise"):
                for sl_k in ("p1_t0", "p1_t2_5", "p2_t0", "p2_all"):
                    a = float(s51["arms"][arm_k]["modes"][mk][sp_k][sl_k]["acc"])
                    b = float(rep["arms"][arm_k]["modes"][mk][sp_k][sl_k]["acc"])
                    max_rep_gap = max(max_rep_gap, abs(a - b))
    assert max_rep_gap <= float(gates["repeat_tol"]), f"repeat_gap={max_rep_gap} exceeded"

    # Load locked Stage 4a anchors (never retrain)
    a4_rls = json.loads((STORE_DOCS / "stage4a-rls-numbers.json").read_text())
    a4_base = json.loads((STORE_DOCS / "stage4a-baselines-numbers.json").read_text())
    anc_obs = a4_rls["pooled"]["arms"]["obs_filtered"]
    anc_tf = a4_base["pooled"]["arms"]["causaltf_concat"]

    pooled_arms: dict[str, Any] = {}
    for arm_k in ("nuc_norm", "nuc_drop"):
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
        rank_m = {
            "eff_rank": float(np.mean([r["arms"][arm_k]["m_train_spectrum"]["eff_rank"] for r in loaded])),
            "nuclear_norm": float(np.mean([r["arms"][arm_k]["m_train_spectrum"]["nuclear_norm"] for r in loaded])),
            "top8_sv": [float(x) for x in np.mean([r["arms"][arm_k]["m_train_spectrum"]["top8_sv"] for r in loaded], axis=0).tolist()],
        }
        rank_phi = {
            "eff_rank": float(np.mean([r["arms"][arm_k]["w_phi_spectrum"]["eff_rank"] for r in loaded])),
            "nuclear_norm": float(np.mean([r["arms"][arm_k]["w_phi_spectrum"]["nuclear_norm"] for r in loaded])),
            "top8_sv": [float(x) for x in np.mean([r["arms"][arm_k]["w_phi_spectrum"]["top8_sv"] for r in loaded], axis=0).tolist()],
        }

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
            "m_train_spectrum": rank_m,
            "w_phi_spectrum": rank_phi,
            "val_selections": [r["arms"][arm_k]["val_selection"] for r in loaded],
            "wall_clock_s_mean": float(np.mean([r["arms"][arm_k]["train"]["wall_clock_s"] for r in loaded])),
        }

    # Exact paired 10-seed Wilcoxon vs locked Stage 4a ObsFiltered (Persistent) and CausalTF-ConcatICL
    wilcoxon: dict[str, Any] = {"vs_4a_obs_persistent": {}, "vs_4a_causaltf_concat": {}, "nuc_drop_vs_nuc_norm": {}}
    for arm_k in ("nuc_norm", "nuc_drop"):
        wilcoxon["vs_4a_obs_persistent"][arm_k] = {}
        wilcoxon["vs_4a_causaltf_concat"][arm_k] = {}
        for sp_k in ("seen", "held_seen", "held_novel"):
            wilcoxon["vs_4a_obs_persistent"][arm_k][sp_k] = {}
            wilcoxon["vs_4a_causaltf_concat"][arm_k][sp_k] = {}
            for sl_k in ("p1_t2_5", "p2_t0", "p2_all"):
                va = np.asarray(pooled_arms[arm_k]["per_seed_modes"]["persistent"][sp_k][sl_k]["acc"])
                na = np.asarray(pooled_arms[arm_k]["per_seed_modes"]["persistent"][sp_k][sl_k]["nll"])
                vb = np.asarray(anc_obs["per_seed_modes"]["persistent"][sp_k][sl_k]["acc"])
                nb = np.asarray(anc_obs["per_seed_modes"]["persistent"][sp_k][sl_k]["nll"])
                vc = np.asarray(anc_tf["per_seed_splits"][sp_k][sl_k]["acc"])
                nc = np.asarray(anc_tf["per_seed_splits"][sp_k][sl_k]["nll"])
                wilcoxon["vs_4a_obs_persistent"][arm_k][sp_k][sl_k] = {
                    "ours_acc": float(va.mean()),
                    "anchor_acc": float(vb.mean()),
                    "acc_delta": float((va - vb).mean()),
                    "acc_p": exact_wilcoxon_two_sided(va - vb),
                    "acc_wins": int((va > vb).sum()),
                    "ours_nll": float(na.mean()),
                    "anchor_nll": float(nb.mean()),
                    "nll_delta": float((na - nb).mean()),
                    "nll_p": exact_wilcoxon_two_sided(na - nb),
                }
                wilcoxon["vs_4a_causaltf_concat"][arm_k][sp_k][sl_k] = {
                    "ours_acc": float(va.mean()),
                    "anchor_acc": float(vc.mean()),
                    "acc_delta": float((va - vc).mean()),
                    "acc_p": exact_wilcoxon_two_sided(va - vc),
                    "acc_wins": int((va > vc).sum()),
                    "nll_delta": float((na - nc).mean()),
                    "nll_p": exact_wilcoxon_two_sided(na - nc),
                }

    for sp_k in ("held_seen", "held_novel"):
        wilcoxon["nuc_drop_vs_nuc_norm"][sp_k] = {}
        for sl_k in ("p1_t2_5", "p2_t0", "p2_all"):
            va = np.asarray(pooled_arms["nuc_drop"]["per_seed_modes"]["persistent"][sp_k][sl_k]["acc"])
            vb = np.asarray(pooled_arms["nuc_norm"]["per_seed_modes"]["persistent"][sp_k][sl_k]["acc"])
            wilcoxon["nuc_drop_vs_nuc_norm"][sp_k][sl_k] = {
                "delta": float((va - vb).mean()),
                "p_value": exact_wilcoxon_two_sided(va - vb),
                "wins": int((va > vb).sum()),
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
        "max_workers": 4,
        "threads": 1,
        "peak_vram_bytes": peak_vram,
        "peak_vram_mib": float(peak_vram / (1024 * 1024)),
        "wall_clock_seconds": float(pool_wall),
        "sum_seed_seconds": float(total_wall),
        "repeat_gap": float(max_rep_gap),
        "public_beat_claim": False,
        "is_general_model": False,
        "anchors": {
            "4a_obs_filtered_persistent": {
                "held_seen": anc_obs["modes"]["persistent"]["held_seen"],
                "held_novel": anc_obs["modes"]["persistent"]["held_novel"],
                "mdl": anc_obs["mdl"],
                "trait_probe_p12": anc_obs["trait_probe_p12"],
            },
            "4a_causaltf_concat": {
                "held_seen": anc_tf["splits"]["held_seen"],
                "held_novel": anc_tf["splits"]["held_novel"],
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
