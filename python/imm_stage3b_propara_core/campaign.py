"""Campaign runner, locked Stage 3a anchor loader, pooling, and Wilcoxon scoring for Worker B."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import wilcoxon

from imm_stage3a_realworld.dataset import load_propara
from imm_stage3a_realworld.score import accuracy, macro_f1, nll_from_logits, score_predictions
from imm_stage3b_propara_core.model import (
    device_report,
    future_peek_delta,
    group_trajectories,
    predict_rows,
    probe_representations,
    train_arm,
)

ROOT = Path(__file__).resolve().parents[2]
GATES_PATH = Path(__file__).resolve().parent / "gates.json"
_STORE_DOCS = Path(
    "/home/mrpoink/.local/state/cursor/agent-stores/cursor_agent_stores/"
    "bc-2f2b707f-b5e4-489f-9f8c-a4db0006b184/files/docs"
)
PREREG_PATH = _STORE_DOCS / "stage3b-propara-core-preregister.md"
PUBLIC_PATH = ROOT / "public" / "data" / "experiment_stage3b_propara_core.json"
SEED_DIR = ROOT / "public" / "data" / "stage3b_propara_core"
STAGE3A_POOLED_PATH = _STORE_DOCS / "stage3a-realworld-numbers.json"
STAGE3A_SEEDS_DIR = ROOT / "public" / "data" / "stage3a_realworld"
DEFAULT_RAW_DIR = Path("/home/mrpoink/Projects/CPA-stage3a-realworld/python/imm_stage3a_realworld/data/raw")

SLICES = ("overall", "seen", "held", "single", "multi", "active")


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
    """Load pooled Stage 3a anchors + exact per-seed arrays (51..60); never retrain."""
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


def _held_t_ge_1_metrics(
    rows: list[dict[str, Any]],
    preds: dict[str, Any],
    vocab: dict[str, int],
    train_entities: set[str],
) -> dict[str, float]:
    trajs = group_trajectories(rows, vocab, train_entities)
    idxs: list[int] = []
    for tr in trajs:
        if not tr["is_seen"]:
            idxs.extend(tr["orig_indices"][1:])
    if not idxs:
        return {"acc": float("nan"), "macro_f1": float("nan"), "nll": float("nan"), "n": 0}
    idx_arr = np.asarray(idxs, dtype=np.int64)
    lg = preds["state_logits"][idx_arr]
    pr = np.argmax(lg, axis=1).astype(np.int64)
    ny = preds["next_state_target"][idx_arr]
    return {
        "acc": accuracy(pr, ny),
        "macro_f1": macro_f1(pr, ny, 5),
        "nll": nll_from_logits(lg, ny),
        "n": int(len(idxs)),
    }


def run_seed(seed: int, gates: dict[str, Any], scored: bool = True) -> dict[str, Any]:
    if scored:
        require_preregistered()
    raw_dir = DEFAULT_RAW_DIR
    bundle = load_propara(raw_dir=raw_dir, seed=int(seed), add_negatives=True, strict_sha=True)
    expected_sha = str(gates["dataset"]["expected_dataset_sha"])
    if bundle.dataset_sha != expected_sha:
        raise RuntimeError(f"dataset_sha mismatch: {bundle.dataset_sha} != {expected_sha}")

    test_trajs = group_trajectories(bundle.test, bundle.vocab, bundle.train_entities)
    held_trajs = [tr for tr in test_trajs if not tr["is_seen"] and tr["length"] >= 2]
    probe_traj = held_trajs[0] if held_trajs else test_trajs[0]

    arms_out: dict[str, Any] = {}
    peak_vram = 0
    for arm in gates["arms"]:
        model, fit_info = train_arm(arm, bundle, gates, int(seed))
        preds = predict_rows(model, bundle.test, bundle.vocab, bundle.train_entities)
        metrics = score_predictions(bundle.test, preds)
        metrics["slices"]["held_t_ge_1"] = _held_t_ge_1_metrics(
            bundle.test, preds, bundle.vocab, bundle.train_entities
        )
        probes = probe_representations(bundle.test, preds)
        peek = future_peek_delta(model, probe_traj)
        if peek > 1e-5:
            raise RuntimeError(f"future_peek violation arm={arm} seed={seed} delta={peek}")
        peak_vram = max(peak_vram, int(fit_info["peak_vram_bytes"]))
        arms_out[arm] = {
            "arm": arm,
            "params": fit_info["params"],
            "loss_first": float(fit_info["loss_history"][0]),
            "loss_last": float(fit_info["loss_history"][-1]),
            "wall_clock_s": float(fit_info["wall_clock_s"]),
            "peak_vram_bytes": int(fit_info["peak_vram_bytes"]),
            "metrics": metrics,
            "spectral": preds["spectral"],
            "probes": probes,
            "future_peek": float(peek),
        }
        del model

    return {
        "seed": int(seed),
        "scored": bool(scored),
        "dataset_sha": bundle.dataset_sha,
        "vocab_size": bundle.vocab_size,
        "peak_vram_bytes": int(peak_vram),
        "compute": device_report(),
        "arms": arms_out,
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
    arms = list(gates["arms"])
    all_slices = list(SLICES) + ["held_t_ge_1"]
    pooled: dict[str, Any] = {}

    for arm in arms:
        slice_summary: dict[str, Any] = {}
        per_seed_slices: dict[str, dict[str, list[float]]] = {}
        for sl in all_slices:
            per_seed_slices[sl] = {}
            slice_summary[sl] = {}
            for m in ("acc", "macro_f1", "nll"):
                vals = [float(rec["arms"][arm]["metrics"]["slices"][sl][m]) for rec in records]
                per_seed_slices[sl][m] = vals
                slice_summary[sl][m] = float(np.mean(vals))
            slice_summary[sl]["n"] = int(records[0]["arms"][arm]["metrics"]["slices"][sl]["n"])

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
            vals = [float(rec["arms"][arm]["spectral"][k]) for rec in records]
            spectral_pool[k] = float(np.max(vals) if k.startswith("max") or "mixed_max" in k else np.mean(vals))
        n_steps = len(records[0]["arms"][arm]["spectral"]["mixing_entropy_by_step"])
        spectral_pool["mixing_entropy_by_step"] = [
            float(np.mean([rec["arms"][arm]["spectral"]["mixing_entropy_by_step"][t] for rec in records]))
            for t in range(n_steps)
        ]

        # Probes pooled
        probe_keys = list(records[0]["arms"][arm]["probes"].keys())
        probes_pool = {
            k: float(np.mean([rec["arms"][arm]["probes"][k] for rec in records])) for k in probe_keys
        }

        # Wilcoxon vs locked Stage 3a anchors across overall / seen / held / active
        wilcoxon_vs_3a: dict[str, Any] = {}
        for ref_arm in ("unfactored", "causal_tf", "imm_allcrutches"):
            wilcoxon_vs_3a[ref_arm] = {}
            for sl in ("overall", "seen", "held", "multi", "active"):
                wilcoxon_vs_3a[ref_arm][sl] = {}
                for m in ("acc", "macro_f1", "nll"):
                    ours = per_seed_slices[sl][m]
                    ref = anchors[ref_arm]["per_seed"][sl][m]
                    wilcoxon_vs_3a[ref_arm][sl][m] = {
                        "arm_mean": float(np.mean(ours)),
                        "anchor_mean": float(np.mean(ref)),
                        "delta": float(np.mean(ours) - np.mean(ref)),
                        "p_value": _wilcoxon_p(ours, ref),
                        "wins": int(sum((o < r if m == "nll" else o > r) for o, r in zip(ours, ref))),
                    }

        pooled[arm] = {
            "n_seeds": len(records),
            "params": records[0]["arms"][arm]["params"],
            "slices": slice_summary,
            "per_seed_slices": per_seed_slices,
            "spectral": spectral_pool,
            "probes": probes_pool,
            "future_peek_max": float(max(rec["arms"][arm]["future_peek"] for rec in records)),
            "per_seed_future_peek": [float(rec["arms"][arm]["future_peek"]) for rec in records],
            "wall_clock_s_mean": float(np.mean([rec["arms"][arm]["wall_clock_s"] for rec in records])),
            "wilcoxon_vs_3a": wilcoxon_vs_3a,
        }

    # Pairwise ZeroMeta vs GatedCoupling
    pairwise: dict[str, Any] = {}
    for sl in all_slices:
        pairwise[sl] = {}
        for m in ("acc", "macro_f1", "nll"):
            a = pooled["stable_zerometa"]["per_seed_slices"][sl][m]
            b = pooled["stable_gated_coupling"]["per_seed_slices"][sl][m]
            pairwise[sl][m] = {
                "zerometa_mean": float(np.mean(a)),
                "gated_mean": float(np.mean(b)),
                "gated_minus_zerometa": float(np.mean(b) - np.mean(a)),
                "p_value": _wilcoxon_p(a, b),
            }

    return {"arms": pooled, "pairwise_zerometa_vs_gated": pairwise, "anchors": anchors}
