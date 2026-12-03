"""Campaign runner, plumbing, 10-seed pooling, Wilcoxon, and judge for Stage 3c ProPara."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from imm_stage3a_realworld.dataset import N_STATE, PAD, SEP, UNK, load_propara
from imm_stage3b_propara_rls.campaign import _wilcoxon_p, load_locked_stage3a_anchors
from imm_stage3b_propara_rls.model import _pad_traj_batch, device_report, get_device, group_trajectories
from imm_stage3c_propara_obs_rls.model import (
    Arm3cName,
    compute_loss_cached,
    extract_affine_trajs_3c,
    mask_entity_prefix_tokens,
    precache_trajs_gpu,
    run_rls_inference_3c,
    select_rls_on_dev_3c,
    semantic_gist_check_3c,
    train_arm_3c,
)

ROOT = Path(__file__).resolve().parents[2]
GATES_PATH = Path(__file__).resolve().parent / "gates.json"
STORE_DOCS = Path(
    "/home/mrpoink/.local/state/cursor/agent-stores/cursor_agent_stores/"
    "bc-2f2b707f-b5e4-489f-9f8c-a4db0006b184/files/docs"
)
PUBLIC_PATH = ROOT / "public" / "data" / "experiment_stage3c_propara_obs_rls.json"
SEED_DIR = ROOT / "public" / "data" / "stage3c_propara_obs_rls"
DEFAULT_RAW_DIR = Path("/home/mrpoink/Projects/CPA-stage3a-realworld/python/imm_stage3a_realworld/data/raw")

ARMS: tuple[Arm3cName, ...] = ("obs_rls", "obs_rls_entmasked")
MODES = ("rls_off", "rls_on_episodic", "rls_on_persistent")
ALL_SLICES = ("overall", "seen", "held", "held_t_ge_1", "held_para2_plus", "single", "multi", "active")


def load_gates() -> dict[str, Any]:
    return json.loads(GATES_PATH.read_text())


def gate_hash(gates: dict[str, Any] | None = None) -> str:
    blob = gates if gates is not None else load_gates()
    raw = json.dumps(blob, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def run_seed(seed: int, repeat: bool = False) -> dict[str, Any]:
    gates = load_gates()
    bundle = load_propara(raw_dir=DEFAULT_RAW_DIR, seed=int(seed), add_negatives=True, strict_sha=True)
    expected_sha = str(gates["dataset"]["expected_dataset_sha"])
    if bundle.dataset_sha != expected_sha:
        raise RuntimeError(f"dataset_sha mismatch: {bundle.dataset_sha} != {expected_sha}")

    # Verify GPU pre-cache equality against streaming trajectory builder on plumbing seed 209
    if int(seed) == int(gates["plumbing_seed"]):
        eid_map = {e: i for i, e in enumerate(sorted(bundle.train_entities))}
        tr = group_trajectories(bundle.train, eid_map)
        c_gpu = precache_trajs_gpu(tr, get_device())
        st_tok, st_ny, st_mk, st_eid = _pad_traj_batch(tr[:16], get_device())
        t_m = st_tok.shape[1]
        assert torch.equal(c_gpu["tokens"][:16, :t_m], st_tok)
        assert torch.equal(c_gpu["next_y"][:16, :t_m], st_ny)
        assert torch.equal(c_gpu["mask"][:16, :t_m], st_mk)
        assert torch.equal(c_gpu["ent_ids"][:16], st_eid)

    arms_out: dict[str, Any] = {}
    for arm in ARMS:
        model, entity_to_id, fit_info = train_arm_3c(bundle, arm, gates, int(seed))
        dev_sel = select_rls_on_dev_3c(model, bundle.dev, entity_to_id, gates)
        test_trajs, spectral = extract_affine_trajs_3c(model, bundle.test, entity_to_id)

        # Future peek + affine identity
        dev = get_device()
        held_trajs = [tr for tr in test_trajs if not tr["is_seen"] and tr["length"] >= 2]
        sample = held_trajs[0] if held_trajs else test_trajs[0]
        t0_tok, _, _, _ = _pad_traj_batch([sample], dev)
        with torch.no_grad():
            p0 = model.affine_parts(t0_tok)
            _, l0 = model.predict_with_m(p0["b"][0, 0], p0["B"][0, 0], torch.zeros(model.d_mu, device=dev))
            t1_tok = t0_tok.clone()
            t1_tok[0, 1] = torch.roll(t1_tok[0, 1], shifts=3)
            p1 = model.affine_parts(t1_tok)
            _, l1 = model.predict_with_m(p1["b"][0, 0], p1["B"][0, 0], torch.zeros(model.d_mu, device=dev))
            peek = float((l0 - l1).abs().max().item())

            m_r = torch.randn(1, t0_tok.shape[1], model.d_mu, device=dev)
            s_a, _ = model.predict_with_m(p0["b"], p0["B"], m_r)
            s_b = p0["b"] + torch.bmm(p0["B"].reshape(-1, model.d_sigma, model.d_mu), m_r.reshape(-1, model.d_mu, 1)).reshape_as(p0["b"])
            affine_err = float((s_a - s_b).abs().max().item())

        assert peek <= float(gates["future_peek_max"]), f"future_peek {peek}"
        assert affine_err <= float(gates["affine_tol"]), f"affine_err {affine_err}"

        modes_out: dict[str, Any] = {}
        gist_source = {}
        for mode in MODES:
            res = run_rls_inference_3c(
                model,
                bundle.test,
                test_trajs,
                mode=mode,
                gamma=float(dev_sel["gamma"]),
                clip_norm=dev_sel["clip_norm"],
                mdl_lambda=float(dev_sel["mdl_lambda"]),
            )
            modes_out[mode] = {"metrics": res["metrics"], "mdl": res["mdl"]}
            if mode == "rls_on_persistent":
                gist_source = res["final_m_by_held"]

        gist = semantic_gist_check_3c(model, entity_to_id, gist_source, top_n_entities=10, top_k_neighbors=3)
        arms_out[arm] = {
            "params": fit_info["params"],
            "n_train_entities": fit_info["n_train_entities"],
            "loss_first": float(fit_info["loss_history"][0]),
            "loss_last": float(fit_info["loss_history"][-1]),
            "wall_clock_s": float(fit_info["wall_clock_s"]),
            "peak_vram_bytes": int(fit_info["peak_vram_bytes"]),
            "dev_selection": dev_sel,
            "spectral": spectral,
            "future_peek": peek,
            "affine_err": affine_err,
            "modes": modes_out,
            "gist_check": gist,
        }
        del model

    return {
        "seed": int(seed),
        "repeat": bool(repeat),
        "gate_hash": gate_hash(gates),
        "dataset_sha": bundle.dataset_sha,
        "vocab_size": bundle.vocab_size,
        "compute": device_report(),
        "peak_vram_bytes": max(int(arms_out[a]["peak_vram_bytes"]) for a in ARMS),
        "wall_clock_s": float(sum(arms_out[a]["wall_clock_s"] for a in ARMS)),
        "public_beat_claim": False,
        "is_general_model": False,
        "arms": arms_out,
    }


def run_plumbing() -> dict[str, Any]:
    gates = load_gates()
    seed = int(gates["plumbing_seed"])
    res = run_seed(seed, repeat=False)

    # Explicit cur_y scramble + y_test scramble + prefix mask verification
    bundle = load_propara(raw_dir=DEFAULT_RAW_DIR, seed=seed, add_negatives=True, strict_sha=True)
    train_ents = sorted(bundle.train_entities)
    eid_map = {e: i for i, e in enumerate(train_ents)}
    dev = get_device()
    tr = group_trajectories(bundle.train, eid_map)[:8]
    c_tr = precache_trajs_gpu(tr, dev)

    from imm_stage3c_propara_obs_rls.model import ObsFilteredProParaRLSModel
    from imm_stage3b_propara_rls.model import seed_torch
    seed_torch(seed)
    m_chk = ObsFilteredProParaRLSModel(bundle.vocab_size, len(train_ents), ent_masked_sigma=True).to(dev).eval()
    l_clean = compute_loss_cached(m_chk, c_tr["tokens"], c_tr["next_y"], c_tr["cur_y"], c_tr["mask"], c_tr["ent_ids"], fit=gates["fit"], use_nuc=True)
    l_scram = compute_loss_cached(m_chk, c_tr["tokens"], c_tr["next_y"], c_tr["cur_y"], c_tr["mask"], c_tr["ent_ids"], fit=gates["fit"], use_nuc=True, scramble_cur_y=True)
    cur_y_train_scramble_gap = float(abs(l_clean.item() - l_scram.item()))
    assert cur_y_train_scramble_gap == 0.0

    # Verify y_test scramble leaves m* bit-for-bit identical
    test_tr, _ = extract_affine_trajs_3c(m_chk, bundle.test, eid_map)
    inf_a = run_rls_inference_3c(m_chk, bundle.test, test_tr, mode="rls_on_episodic", gamma=1.0, clip_norm=None)
    scram_rows = [dict(r, state=(int(r["state"]) + 2) % N_STATE, next_state=(int(r["next_state"]) + 3) % N_STATE) for r in bundle.test]
    test_tr_b, _ = extract_affine_trajs_3c(m_chk, scram_rows, eid_map)
    inf_b = run_rls_inference_3c(m_chk, scram_rows, test_tr_b, mode="rls_on_episodic", gamma=1.0, clip_norm=None)
    y_test_scramble_gap = max(float(np.max(np.abs(inf_a["final_m_by_held"][k] - inf_b["final_m_by_held"][k]))) for k in inf_a["final_m_by_held"])
    assert y_test_scramble_gap == 0.0

    # Verify prefix mask hides entity tokens between [ENT] and [SEP] while preserving sentence body
    sample_tok = c_tr["tokens"][:4, 0, :]
    masked_tok = mask_entity_prefix_tokens(sample_tok)
    sep_i = int((sample_tok[0] == SEP).to(torch.long).argmax().item())
    assert sep_i >= 1
    assert torch.equal(masked_tok[0, sep_i:], sample_tok[0, sep_i:])
    if sep_i > 1:
        assert bool((masked_tok[0, 1:sep_i] == UNK).all().item())

    out: dict[str, Any] = {
        "plumbing": "ok",
        "gate_hash": res["gate_hash"],
        "dataset_sha": res["dataset_sha"],
        "compute": res["compute"],
        "peak_vram_mib": float(res["peak_vram_bytes"] / (1024 * 1024)),
        "wall_clock_s": res["wall_clock_s"],
        "cur_y_train_scramble_gap": cur_y_train_scramble_gap,
        "y_test_scramble_gap": y_test_scramble_gap,
        "e_obs_full_clause_tokens": True,
        "prefix_mask_verified": True,
    }
    for ak in ARMS:
        a = res["arms"][ak]
        out[ak] = {
            "params": a["params"],
            "loss_first": a["loss_first"],
            "loss_last": a["loss_last"],
            "dev_selection": a["dev_selection"],
            "rls_off_held": a["modes"]["rls_off"]["metrics"]["slices"]["held"]["acc"],
            "rls_per_held": a["modes"]["rls_on_persistent"]["metrics"]["slices"]["held"]["acc"],
            "rls_per_para2": a["modes"]["rls_on_persistent"]["metrics"]["slices"]["held_para2_plus"]["acc"],
            "mdl_all_absent_auroc": a["modes"]["rls_on_persistent"]["mdl"]["step_t_ge_1_mdl_auroc"],
            "mdl_held_only_auroc": a["modes"]["rls_on_persistent"]["mdl"]["held_only_t_ge_1_mdl_auroc"],
            "mean_m_norm": a["modes"]["rls_on_persistent"]["mdl"]["mean_m_norm"],
            "future_peek": a["future_peek"],
            "affine_err": a["affine_err"],
            "max_eig_mag": a["spectral"]["max_eig_mag"],
        }
    return out


def _seed_path(seed: int, repeat: bool = False) -> Path:
    return SEED_DIR / (f"seed_{seed}_repeat.json" if repeat else f"seed_{seed}.json")


def judge_scorecard() -> dict[str, Any]:
    gates = load_gates()
    SEED_DIR.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in gates["scored_seeds"]]
    loaded = [json.loads(_seed_path(s).read_text()) for s in seeds]
    rep = json.loads(_seed_path(int(gates["repeat_seed"]), repeat=True).read_text())
    blind = json.loads(_seed_path(int(gates["blind_seed"])).read_text())
    s51 = loaded[0]

    max_rep_gap = 0.0
    for ak in ARMS:
        for mk in MODES:
            for sl in ALL_SLICES:
                va = float(s51["arms"][ak]["modes"][mk]["metrics"]["slices"][sl]["acc"])
                vb = float(rep["arms"][ak]["modes"][mk]["metrics"]["slices"][sl]["acc"])
                if not (np.isnan(va) and np.isnan(vb)):
                    max_rep_gap = max(max_rep_gap, abs(va - vb))
    assert max_rep_gap <= float(gates["repeat_gap_max"]), f"repeat_gap={max_rep_gap}"

    anchors_3a = load_locked_stage3a_anchors(seeds)
    s3b_core = json.loads((STORE_DOCS / "stage3b-propara-core-numbers.json").read_text())
    s3b_rls = json.loads((STORE_DOCS / "stage3b-propara-rls-numbers.json").read_text())
    zm_3b = s3b_core["pooled"]["stable_zerometa"]
    rls_raw_per = s3b_rls["pooled"]["modes"]["rls_on_persistent"]

    pooled_arms: dict[str, Any] = {}
    for ak in ARMS:
        pooled_modes: dict[str, Any] = {}
        for mk in MODES:
            sl_sum: dict[str, Any] = {}
            per_seed_sl: dict[str, dict[str, list[float]]] = {}
            for sl in ALL_SLICES:
                per_seed_sl[sl] = {}
                sl_sum[sl] = {}
                for m in ("acc", "macro_f1", "nll"):
                    vals = [float(r["arms"][ak]["modes"][mk]["metrics"]["slices"][sl][m]) for r in loaded]
                    per_seed_sl[sl][m] = vals
                    sl_sum[sl][m] = float(np.mean(vals))
                sl_sum[sl]["n"] = int(loaded[0]["arms"][ak]["modes"][mk]["metrics"]["slices"][sl]["n"])

            mdl_keys = list(loaded[0]["arms"][ak]["modes"][mk]["mdl"].keys())
            mdl_pool = {k: float(np.nanmean([float(r["arms"][ak]["modes"][mk]["mdl"][k]) for r in loaded])) for k in mdl_keys}

            # Wilcoxon vs Stage 3a + Stage 3b ZeroMeta + Stage 3b RLS-Raw
            wilc: dict[str, Any] = {}
            ref_sources: dict[str, dict[str, Any]] = {
                "3a_unfactored": anchors_3a["unfactored"]["per_seed"],
                "3a_causal_tf": anchors_3a["causal_tf"]["per_seed"],
                "3b_zerometa": zm_3b["per_seed_slices"],
                "3b_rls_raw_persistent": rls_raw_per["per_seed_slices"],
            }
            for rname, r_per in ref_sources.items():
                wilc[rname] = {}
                for sl in ("overall", "seen", "held", "multi", "active", "held_t_ge_1", "held_para2_plus"):
                    if sl not in r_per:
                        continue
                    wilc[rname][sl] = {}
                    for m in ("acc", "macro_f1", "nll"):
                        ours = per_seed_sl[sl][m]
                        ref = r_per[sl][m]
                        wilc[rname][sl][m] = {
                            "ours_mean": float(np.mean(ours)),
                            "ref_mean": float(np.mean(ref)),
                            "delta": float(np.mean(ours) - np.mean(ref)),
                            "p_value": _wilcoxon_p(ours, ref),
                            "wins": int(sum((o < x if m == "nll" else o > x) for o, x in zip(ours, ref))),
                        }

            pooled_modes[mk] = {
                "slices": sl_sum,
                "per_seed_slices": per_seed_sl,
                "mdl": mdl_pool,
                "wilcoxon_vs_anchors": wilc,
            }

        paired_vs_off: dict[str, Any] = {}
        for on_mk in ("rls_on_episodic", "rls_on_persistent"):
            paired_vs_off[on_mk] = {}
            for sl in ("overall", "held", "held_t_ge_1", "held_para2_plus", "multi", "active"):
                paired_vs_off[on_mk][sl] = {}
                for m in ("acc", "macro_f1", "nll"):
                    ov = pooled_modes[on_mk]["per_seed_slices"][sl][m]
                    fv = pooled_modes["rls_off"]["per_seed_slices"][sl][m]
                    paired_vs_off[on_mk][sl][m] = {
                        "on_mean": float(np.mean(ov)),
                        "off_mean": float(np.mean(fv)),
                        "delta": float(np.mean(ov) - np.mean(fv)),
                        "p_value": _wilcoxon_p(ov, fv),
                        "wins": int(sum((o < f if m == "nll" else o > f) for o, f in zip(ov, fv))),
                    }

        spec_keys = [k for k in loaded[0]["arms"][ak]["spectral"] if k != "mixing_entropy_by_step"]
        spec_pool = {
            k: float(np.max([r["arms"][ak]["spectral"][k] for r in loaded]) if ("max" in k) else np.mean([r["arms"][ak]["spectral"][k] for r in loaded]))
            for k in spec_keys
        }
        spec_pool["mixing_entropy_by_step"] = [
            float(np.mean([r["arms"][ak]["spectral"]["mixing_entropy_by_step"][t] for r in loaded]))
            for t in range(len(loaded[0]["arms"][ak]["spectral"]["mixing_entropy_by_step"]))
        ]

        pooled_arms[ak] = {
            "params": loaded[0]["arms"][ak]["params"],
            "future_peek_max": float(max(r["arms"][ak]["future_peek"] for r in loaded)),
            "affine_err_max": float(max(r["arms"][ak]["affine_err"] for r in loaded)),
            "modes": pooled_modes,
            "paired_vs_rls_off": paired_vs_off,
            "spectral": spec_pool,
            "dev_selections": [r["arms"][ak]["dev_selection"] for r in loaded],
        }

    all_runs = loaded + [rep, blind]
    peak_vram = max(int(r["peak_vram_bytes"]) for r in all_runs)
    sum_wall = sum(float(r["wall_clock_s"]) for r in all_runs)
    pool_meta = SEED_DIR / "pool_meta.json"
    pool_wall = float(json.loads(pool_meta.read_text())["wall_clock_seconds"]) if pool_meta.exists() else sum_wall
    comp = loaded[0]["compute"]

    scorecard = {
        "stage": gates["stage"],
        "gate_hash": gate_hash(gates),
        "dataset_sha": loaded[0]["dataset_sha"],
        "seeds": seeds,
        "gpu_name": comp["gpu_name"],
        "cuda_version": comp["cuda_version"],
        "torch": comp["torch"],
        "max_workers": 3,
        "threads": 1,
        "peak_vram_bytes": peak_vram,
        "peak_vram_mib": float(peak_vram / (1024 * 1024)),
        "wall_clock_seconds": pool_wall,
        "sum_seed_seconds": sum_wall,
        "repeat_gap": float(max_rep_gap),
        "public_beat_claim": False,
        "is_general_model": False,
        "pooled": {"arms": pooled_arms},
        "blind": blind,
        "repeat": rep,
    }
    PUBLIC_PATH.parent.mkdir(parents=True, exist_ok=True)
    PUBLIC_PATH.write_text(json.dumps(scorecard, indent=2) + "\n")
    return scorecard
