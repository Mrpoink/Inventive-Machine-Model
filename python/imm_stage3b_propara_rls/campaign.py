"""Campaign runner, pooling, and Wilcoxon scoring for Worker C (RLS Invention)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import wilcoxon

from imm_stage3a_realworld.dataset import load_propara
from imm_stage3b_propara_rls.model import (
    device_report,
    extract_affine_trajectories,
    future_peek_rls,
    get_device,
    group_trajectories,
    run_rls_inference,
    select_rls_on_dev,
    semantic_gist_check,
    train_rls_model,
)

ROOT = Path(__file__).resolve().parents[2]
GATES_PATH = Path(__file__).resolve().parent / "gates.json"
_STORE_DOCS = Path(
    "/home/mrpoink/.local/state/cursor/agent-stores/cursor_agent_stores/"
    "bc-2f2b707f-b5e4-489f-9f8c-a4db0006b184/files/docs"
)
PREREG_PATH = _STORE_DOCS / "stage3b-propara-rls-preregister.md"
PUBLIC_PATH = ROOT / "public" / "data" / "experiment_stage3b_propara_rls.json"
SEED_DIR = ROOT / "public" / "data" / "stage3b_propara_rls"
STAGE3A_POOLED_PATH = _STORE_DOCS / "stage3a-realworld-numbers.json"
STAGE3A_SEEDS_DIR = ROOT / "public" / "data" / "stage3a_realworld"
DEFAULT_RAW_DIR = Path("/home/mrpoink/Projects/CPA-stage3a-realworld/python/imm_stage3a_realworld/data/raw")

MODES = ("rls_off", "rls_on_episodic", "rls_on_persistent")
SLICES = ("overall", "seen", "held", "single", "multi", "active")
ALL_SLICES = ("overall", "seen", "held", "held_t_ge_1", "held_para2_plus", "single", "multi", "active")


def load_gates() -> dict[str, Any]:
    return json.loads(GATES_PATH.read_text())


def gate_hash(gates: dict[str, Any] | None = None) -> str:
    blob = gates if gates is not None else load_gates()
    raw = json.dumps(blob, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def require_preregistered() -> dict[str, Any]:
    gates = load_gates()
    digest = gate_hash(gates)
    if not PREREG_PATH.exists():
        raise RuntimeError(f"scored run refused: preregister missing at {PREREG_PATH}")
    if digest not in PREREG_PATH.read_text():
        raise RuntimeError("scored run refused: preregister does not contain current gate_hash")
    return gates


def load_locked_stage3a_anchors(scored_seeds: list[int]) -> dict[str, Any]:
    pooled_doc = json.loads(STAGE3A_POOLED_PATH.read_text())
    per_seed: dict[str, dict[str, dict[str, list[float]]]] = {}
    for arm in ("unfactored", "causal_tf", "imm_allcrutches"):
        per_seed[arm] = {sl: {"acc": [], "macro_f1": [], "nll": []} for sl in SLICES}
    for s in scored_seeds:
        sp = STAGE3A_SEEDS_DIR / f"seed_{int(s)}.json"
        rec = json.loads(sp.read_text())
        for arm in ("unfactored", "causal_tf", "imm_allcrutches"):
            sl_dict = rec["arms"][arm]["metrics"]["slices"]
            for sl in SLICES:
                for m in ("acc", "macro_f1", "nll"):
                    per_seed[arm][sl][m].append(float(sl_dict[sl][m]))
    out = {}
    for arm in ("unfactored", "causal_tf", "imm_allcrutches"):
        out[arm] = {
            "source": "docs/stage3a-realworld-numbers.json + public/data/stage3a_realworld/seed_{51..60}.json",
            "pr": 85,
            "params_non_emb": int(pooled_doc["params"][arm]["non_emb"]),
            "params_total": int(pooled_doc["params"][arm]["total"]),
            "slices": pooled_doc["pooled"][arm]["slices"],
            "per_seed": per_seed[arm],
        }
    return out


def run_seed(seed: int, gates: dict[str, Any], scored: bool = True) -> dict[str, Any]:
    if scored:
        require_preregistered()
    bundle = load_propara(raw_dir=DEFAULT_RAW_DIR, seed=int(seed), add_negatives=True, strict_sha=True)
    expected_sha = str(gates["dataset"]["expected_dataset_sha"])
    if bundle.dataset_sha != expected_sha:
        raise RuntimeError(f"dataset_sha mismatch: {bundle.dataset_sha} != {expected_sha}")

    model, entity_to_id, fit_info = train_rls_model(bundle, gates, int(seed))
    dev_sel = select_rls_on_dev(model, bundle.dev, entity_to_id, gates)
    test_trajs, spectral = extract_affine_trajectories(model, bundle.test, entity_to_id)
    held_trajs = [tr for tr in test_trajs if not tr["is_seen"] and tr["length"] >= 2]
    peek = future_peek_rls(model, held_trajs[0] if held_trajs else test_trajs[0], get_device())
    if peek > 1e-5:
        raise RuntimeError(f"future_peek_rls seed={seed} delta={peek}")

    modes_out: dict[str, Any] = {}
    gist_source = {}
    for mode in MODES:
        res = run_rls_inference(
            model,
            bundle.test,
            test_trajs,
            mode=mode,
            gamma=float(dev_sel["gamma"]),
            clip_norm=dev_sel["clip_norm"],
            mdl_lambda=float(dev_sel["mdl_lambda"]),
        )
        modes_out[mode] = {
            "metrics": res["metrics"],
            "mdl": res["mdl"],
        }
        if mode == "rls_on_persistent":
            gist_source = res["final_m_by_held"]

    gist = semantic_gist_check(model, entity_to_id, gist_source, top_n_entities=10, top_k_neighbors=3)
    del model
    return {
        "seed": int(seed),
        "scored": bool(scored),
        "dataset_sha": bundle.dataset_sha,
        "vocab_size": bundle.vocab_size,
        "params": fit_info["params"],
        "n_train_entities": fit_info["n_train_entities"],
        "loss_first": float(fit_info["loss_history"][0]),
        "loss_last": float(fit_info["loss_history"][-1]),
        "wall_clock_s": float(fit_info["wall_clock_s"]),
        "peak_vram_bytes": int(fit_info["peak_vram_bytes"]),
        "compute": device_report(),
        "dev_selection": dev_sel,
        "spectral": spectral,
        "future_peek": float(peek),
        "modes": modes_out,
        "gist_check": gist,
        "public_beat_claim": False,
        "is_general_model": False,
    }


def _wilcoxon_p(ours: list[float], ref: list[float]) -> float:
    a = np.asarray(ours, dtype=np.float64)
    b = np.asarray(ref, dtype=np.float64)
    if np.allclose(a - b, 0.0):
        return 1.0
    try:
        _stat, p = wilcoxon(a, b, alternative="two-sided", zero_method="wilcox")
        return float(p)
    except ValueError:
        return 1.0


def pool_seeds(records: list[dict[str, Any]], gates: dict[str, Any]) -> dict[str, Any]:
    anchors = load_locked_stage3a_anchors([int(s) for s in gates["scored_seeds"]])
    pooled_modes: dict[str, Any] = {}

    for mode in MODES:
        slice_summary: dict[str, Any] = {}
        per_seed_slices: dict[str, dict[str, list[float]]] = {}
        for sl in ALL_SLICES:
            per_seed_slices[sl] = {}
            slice_summary[sl] = {}
            for m in ("acc", "macro_f1", "nll"):
                vals = [float(rec["modes"][mode]["metrics"]["slices"][sl][m]) for rec in records]
                per_seed_slices[sl][m] = vals
                slice_summary[sl][m] = float(np.mean(vals))
            slice_summary[sl]["n"] = int(records[0]["modes"][mode]["metrics"]["slices"][sl]["n"])

        # MDL pooled
        mdl_keys = [
            "n_multi_para_held_entities",
            "n_para2_plus_trajs",
            "n_persisted_entities",
            "step_t_ge_1_mdl_auroc",
            "held_only_t_ge_1_mdl_auroc",
            "step_t_ge_1_ridge_gain_auroc",
            "step_t_ge_2_mdl_auroc",
            "birth_rate_at_lambda",
            "fp_rate_at_lambda",
            "para_mean_mdl_auroc",
            "para_birth_rate_at_lambda",
        ]
        mdl_pool = {}
        for k in mdl_keys:
            if k in records[0]["modes"][mode]["mdl"]:
                vals = [float(rec["modes"][mode]["mdl"][k]) for rec in records]
                mdl_pool[k] = float(np.nanmean(vals))

        # Wilcoxon vs locked Stage 3a anchors
        wilcoxon_vs_3a: dict[str, Any] = {}
        for ref_arm in ("unfactored", "causal_tf", "imm_allcrutches"):
            wilcoxon_vs_3a[ref_arm] = {}
            for sl in ("overall", "seen", "held", "multi", "active"):
                wilcoxon_vs_3a[ref_arm][sl] = {}
                for m in ("acc", "macro_f1", "nll"):
                    ours = per_seed_slices[sl][m]
                    ref = anchors[ref_arm]["per_seed"][sl][m]
                    wilcoxon_vs_3a[ref_arm][sl][m] = {
                        "mode_mean": float(np.mean(ours)),
                        "anchor_mean": float(np.mean(ref)),
                        "delta": float(np.mean(ours) - np.mean(ref)),
                        "p_value": _wilcoxon_p(ours, ref),
                        "wins": int(sum((o < r if m == "nll" else o > r) for o, r in zip(ours, ref))),
                    }

        pooled_modes[mode] = {
            "n_seeds": len(records),
            "slices": slice_summary,
            "per_seed_slices": per_seed_slices,
            "mdl": mdl_pool,
            "wilcoxon_vs_3a": wilcoxon_vs_3a,
        }

    # Paired Wilcoxon: RLS-ON-Episodic & RLS-ON-Persistent vs RLS-OFF on the exact same checkpoints
    paired_vs_off: dict[str, Any] = {}
    for on_mode in ("rls_on_episodic", "rls_on_persistent"):
        paired_vs_off[on_mode] = {}
        for sl in ("overall", "held", "held_t_ge_1", "held_para2_plus", "multi", "active"):
            paired_vs_off[on_mode][sl] = {}
            for m in ("acc", "macro_f1", "nll"):
                on_v = pooled_modes[on_mode]["per_seed_slices"][sl][m]
                off_v = pooled_modes["rls_off"]["per_seed_slices"][sl][m]
                paired_vs_off[on_mode][sl][m] = {
                    "on_mean": float(np.mean(on_v)),
                    "off_mean": float(np.mean(off_v)),
                    "delta": float(np.mean(on_v) - np.mean(off_v)),
                    "p_value": _wilcoxon_p(on_v, off_v),
                    "wins": int(sum((o < f if m == "nll" else o > f) for o, f in zip(on_v, off_v))),
                }

    # Spectral pooled
    spec_keys = [
        "mean_spectral_norm",
        "max_spectral_norm",
        "mean_eig_mag",
        "max_eig_mag",
        "frac_contractive_lt_090",
        "frac_near_unitary_ge_095",
        "mixed_mean_eig_mag",
        "mixed_max_eig_mag",
        "mixed_frac_contractive_lt_090",
        "mixed_max_spectral_norm",
        "mixing_entropy_mean",
    ]
    spectral_pool = {}
    for k in spec_keys:
        vals = [float(rec["spectral"][k]) for rec in records]
        spectral_pool[k] = float(np.max(vals) if k.startswith("max") or "mixed_max" in k else np.mean(vals))
    n_steps = len(records[0]["spectral"]["mixing_entropy_by_step"])
    spectral_pool["mixing_entropy_by_step"] = [
        float(np.mean([rec["spectral"]["mixing_entropy_by_step"][t] for rec in records]))
        for t in range(n_steps)
    ]

    return {
        "modes": pooled_modes,
        "paired_vs_rls_off": paired_vs_off,
        "spectral": spectral_pool,
        "params": records[0]["params"],
        "future_peek_max": float(max(rec["future_peek"] for rec in records)),
        "per_seed_future_peek": [float(rec["future_peek"]) for rec in records],
        "dev_selections": [rec["dev_selection"] for rec in records],
        "anchors": anchors,
    }
