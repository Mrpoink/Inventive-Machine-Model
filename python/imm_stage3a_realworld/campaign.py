"""Stage 3a Real-World ProPara campaign: fit, score, pool, judge."""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from imm_stage3a_realworld.dataset import EXPECTED_SHA, load_propara
from imm_stage3a_realworld.model import (
    ArmName,
    device_report,
    fit_arm,
    get_device,
    note_peak_vram,
    predict_arm,
    reset_peak_vram,
    set_device,
    wait_for_vram,
)
from imm_stage3a_realworld.score import score_arm

ROOT = Path(__file__).resolve().parents[2]
GATES_PATH = Path(__file__).resolve().parent / "gates.json"
_PREREG_CANDIDATES = (
    Path(
        "/cursor/stores/bc-2f2b707f-b5e4-489f-9f8c-a4db0006b184/docs/stage3a-realworld-preregister.md"
    ),
    Path(
        "/home/mrpoink/.local/state/cursor/agent-stores/cursor_agent_stores/"
        "bc-2f2b707f-b5e4-489f-9f8c-a4db0006b184/files/docs/stage3a-realworld-preregister.md"
    ),
)
PREREG_PATH = next((p for p in _PREREG_CANDIDATES if p.exists()), _PREREG_CANDIDATES[1])
PUBLIC_PATH = ROOT / "public" / "data" / "experiment_stage3a_realworld.json"
SEED_DIR = ROOT / "public" / "data" / "stage3a_realworld"

ARMS: tuple[ArmName, ...] = ("imm_allcrutches", "unfactored", "causal_tf")


def load_gates() -> dict:
    return json.loads(GATES_PATH.read_text())


def gate_hash(gates: dict | None = None) -> str:
    blob = gates if gates is not None else load_gates()
    raw = json.dumps(blob, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def require_preregistered() -> dict:
    gates = load_gates()
    digest = gate_hash(gates)
    if not PREREG_PATH.exists():
        raise RuntimeError("scored run refused: preregister is missing")
    text = PREREG_PATH.read_text()
    if digest not in text:
        raise RuntimeError("scored run refused: preregister does not contain the gate hash")
    raw_shas = gates["dataset"]["raw_shas"]
    for name, expected in EXPECTED_SHA.items():
        if raw_shas.get(name) != expected:
            raise RuntimeError(f"scored run refused: gates raw sha mismatch for {name}")
    return gates


def _metric_path(arm_record: dict, path: str) -> float:
    cur: Any = arm_record
    for part in path.split("."):
        cur = cur[part]
    return float(cur)


def _para_index(rows: list[dict]) -> dict[str, list[dict]]:
    index: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        if row.get("is_negative") or row.get("is_mod_frag"):
            continue
        index[row["para_id"]].append(row)
    for pid in index:
        index[pid].sort(key=lambda r: (int(r["step"]), r["entity"]))
    return dict(index)


def _eval_rows(bundle) -> list[dict]:
    """Test gold rows + a small non-entity/mod-frag FP pool drawn from train synth."""
    gold = [r for r in bundle.test if not r.get("is_negative") and not r.get("is_mod_frag")]
    synth = [r for r in bundle.train if r.get("is_negative") or r.get("is_mod_frag")]
    # Cap synth eval pool for Gate C FP / AUROC without dominating Acc.
    rng = np.random.default_rng(7)
    if len(synth) > 200:
        pick = rng.choice(len(synth), size=200, replace=False)
        synth = [synth[int(i)] for i in pick]
    return gold + synth


def score_fitted_arm(
    name: ArmName,
    fitted: dict[str, Any],
    bundle,
    gates: dict,
) -> dict[str, Any]:
    rows = _eval_rows(bundle)
    payload = dict(fitted)
    if name == "causal_tf":
        # History must come from the eval paragraphs themselves.
        payload = {**payload, "para_index": _para_index(rows)}
    preds = predict_arm(name, payload, rows, bundle.vocab)
    mu_bank = fitted.get("mu_bank")
    scored = score_arm(
        rows,
        preds,
        mu_bank=mu_bank if name == "imm_allcrutches" else None,
        held_entities=bundle.held_entities if name == "imm_allcrutches" else None,
    )
    # winner_metric is relative to metrics dict (e.g. slices.overall.acc).
    primary = _metric_path(scored["metrics"], gates["winner_metric"])
    return {
        "arm": name,
        "params_total": fitted["params_total"],
        "params_non_emb": fitted["params_non_emb"],
        "primary": primary,
        "metrics": scored["metrics"],
        "geometry": scored["geometry"],
        "gate_c": scored["gate_c"],
        "error_taxonomy": scored["error_taxonomy"],
        "fit": fitted["fit"],
        "device_report": fitted["device_report"],
        "n_eval_rows": len(rows),
        "n_test_gold": int(sum(1 for r in rows if not r.get("is_negative") and not r.get("is_mod_frag"))),
    }


def run_seed(seed: int, gates: dict | None = None, *, scored: bool = True) -> dict[str, Any]:
    gates = gates or (require_preregistered() if scored else load_gates())
    wait_for_vram(float(gates["min_free_vram_gb"]), float(gates["vram_retry_sleep_s"]))
    set_device(gates.get("torch_device", "cuda:0"))
    if not torch.cuda.is_available() or get_device().type != "cuda":
        raise RuntimeError(f"seed {seed} refused: CUDA required")
    reset_peak_vram()
    started = time.time()
    bundle = load_propara(
        vocab_cap=int(gates["dataset"]["vocab_cap"]),
        top_k_cabinets=int(gates["dataset"]["top_k_cabinets"]),
        seed=int(seed),
        add_negatives=True,
        strict_sha=True,
    )
    arms: dict[str, Any] = {}
    for name in ARMS:
        wait_for_vram(float(gates["min_free_vram_gb"]), float(gates["vram_retry_sleep_s"]))
        fitted = fit_arm(
            name,
            bundle,
            int(seed),
            epochs=int(gates["fit"]["epochs"]),
            batch_size=int(gates["fit"]["batch_size"]),
            device=gates.get("torch_device", "cuda:0"),
        )
        arms[name] = score_fitted_arm(name, fitted, bundle, gates)
        # Drop heavy tensors before next arm.
        fitted.clear()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    peak = note_peak_vram()
    compute = device_report()
    compute["peak_vram_gb"] = peak
    compute["max_workers"] = int(gates["max_workers"])
    compute["wall_clock_s"] = time.time() - started
    winner = max(ARMS, key=lambda a: float(arms[a]["primary"]))
    return {
        "seed": int(seed),
        "scored": bool(scored),
        "dataset_sha": bundle.dataset_sha,
        "dataset_fallback": bool(gates["dataset"]["dataset_fallback"]),
        "raw_shas": bundle.raw_shas,
        "counts": bundle.meta["counts"],
        "vocab_size": bundle.vocab_size,
        "held_entities": sorted(bundle.held_entities),
        "seen_entities": sorted(bundle.seen_entities),
        "arms": arms,
        "winner": winner,
        "winner_primary": float(arms[winner]["primary"]),
        "compute": compute,
        "public_beat_claim": False,
        "is_general_model": False,
        "gate_hash": gate_hash(gates),
    }


def pool_seeds(records: list[dict]) -> dict[str, Any]:
    by_arm: dict[str, list[dict]] = {a: [] for a in ARMS}
    for rec in records:
        if rec.get("repeat"):
            continue
        for arm in ARMS:
            by_arm[arm].append(rec["arms"][arm])

    def mean_path(arm_rows: list[dict], path: str) -> float:
        vals = []
        for row in arm_rows:
            try:
                vals.append(_metric_path(row, path))
            except (KeyError, TypeError, ValueError):
                continue
        return float(np.mean(vals)) if vals else float("nan")

    pooled = {}
    for arm in ARMS:
        rows = by_arm[arm]
        slices = {}
        for kind in ("overall", "seen", "held", "single", "multi", "active"):
            slices[kind] = {
                "acc": mean_path(rows, f"metrics.slices.{kind}.acc"),
                "macro_f1": mean_path(rows, f"metrics.slices.{kind}.macro_f1"),
                "nll": mean_path(rows, f"metrics.slices.{kind}.nll"),
            }
        geo_keys = [
            "role_from_mu_ridge",
            "state_from_mu_ridge",
            "entity_from_sigma_ridge",
            "inter_held_state_from_mu",
            "rperp_auroc_held_vs_absent",
            "nearest_cabinet_auroc_held_vs_absent",
        ]
        geometry = None
        gate_c = None
        if arm == "imm_allcrutches":
            geometry = {k: mean_path(rows, f"geometry.{k}") for k in geo_keys}
            gate_c = {
                "birth_rate": mean_path(rows, "gate_c.birth_rate"),
                "fp_rate": mean_path(rows, "gate_c.fp_rate"),
            }
        pooled[arm] = {
            "n_seeds": len(rows),
            "primary": mean_path(rows, "primary"),
            "slices": slices,
            "geometry": geometry,
            "gate_c": gate_c,
            "params_non_emb": rows[0]["params_non_emb"] if rows else None,
            "params_total": rows[0]["params_total"] if rows else None,
        }
    return pooled


def judge(assembled: dict, gates: dict | None = None) -> dict[str, Any]:
    gates = gates or load_gates()
    pooled = assembled["pooled"]
    escape_metric = gates["escape_metric"]
    escape_above = float(gates["escape_above"])
    escape_min = int(gates["escape_min_count"])

    seed_records = [r for r in assembled["seeds"] if not r.get("repeat") and not r.get("blind")]
    arm_verdicts = {}
    for arm in ARMS:
        escapes = 0
        for rec in seed_records:
            try:
                if escape_metric.startswith("metrics."):
                    val = _metric_path(rec["arms"][arm], escape_metric)
                else:
                    val = _metric_path(rec["arms"][arm]["metrics"], escape_metric)
            except Exception:
                val = float(rec["arms"][arm]["primary"])
            if val > escape_above:
                escapes += 1
        gate0 = "SURVIVE" if escapes >= escape_min else "FAIL"
        primary = float(pooled[arm]["primary"])
        gate_c_status = "N/A"
        if arm == "imm_allcrutches" and pooled[arm]["gate_c"]:
            birth = float(pooled[arm]["gate_c"]["birth_rate"])
            fp = float(pooled[arm]["gate_c"]["fp_rate"])
            if birth >= float(gates["gate_c"]["birth_min"]) and fp <= float(gates["gate_c"]["fp_max"]):
                gate_c_status = "SURVIVE"
            else:
                gate_c_status = "FAIL"
        # Soft overall: SURVIVE only if Gate0 and (Gate C if IMM).
        if gate0 == "SURVIVE" and gate_c_status in ("SURVIVE", "N/A"):
            overall = "SURVIVE"
        elif gate0 == "FAIL" and gate_c_status == "FAIL":
            overall = "FAIL"
        else:
            overall = "PARTIAL"
        arm_verdicts[arm] = {
            "overall": overall,
            "gate0": gate0,
            "escapes": escapes,
            "gate_c": gate_c_status,
            "primary": primary,
        }

    winner = max(ARMS, key=lambda a: float(pooled[a]["primary"]))
    statuses = {arm_verdicts[a]["overall"] for a in ARMS}
    if "SURVIVE" in statuses and statuses <= {"SURVIVE"}:
        campaign = "SURVIVE"
    elif statuses == {"FAIL"}:
        campaign = "FAIL"
    else:
        campaign = "PARTIAL"

    # Seed-51 repeat gap on winner primary.
    repeat_gap = None
    base51 = next((r for r in assembled["seeds"] if r.get("seed") == 51 and not r.get("repeat")), None)
    rep51 = next((r for r in assembled["seeds"] if r.get("seed") == 51 and r.get("repeat")), None)
    if base51 and rep51:
        repeat_gap = abs(float(base51["arms"][winner]["primary"]) - float(rep51["arms"][winner]["primary"]))
        if repeat_gap > float(gates["repeat_gap_max"]):
            campaign = "FAIL"
            assembled["repeat_void"] = True

    return {
        "campaign": campaign,
        "winner": winner,
        "arm_verdicts": arm_verdicts,
        "repeat_gap": repeat_gap,
        "public_beat_claim": False,
        "is_general_model": False,
        "dataset_fallback": bool(gates["dataset"]["dataset_fallback"]),
    }


def assemble_from_disk(gates: dict | None = None) -> dict[str, Any]:
    gates = gates or load_gates()
    SEED_DIR.mkdir(parents=True, exist_ok=True)
    records = []
    for path in sorted(SEED_DIR.glob("seed_*.json")):
        rec = json.loads(path.read_text())
        name = path.name
        if name.endswith("_repeat.json"):
            rec["repeat"] = True
        if "seed_8" in name or name == "seed_8.json":
            rec["blind"] = True
        records.append(rec)
    pooled = pool_seeds([r for r in records if not r.get("blind")])
    payload = {
        "gate_hash": gate_hash(gates),
        "gates": gates,
        "seeds": records,
        "pooled": pooled,
        "compute_summary": {
            "gpu_name": gates["gpu_name"],
            "cuda_version": gates["cuda_version"],
            "torch_version": gates["torch_version"],
            "max_workers": gates["max_workers"],
            "peak_vram_gb": max((float(r.get("compute", {}).get("peak_vram_gb") or 0) for r in records), default=0.0),
            "wall_clock_s": sum(float(r.get("compute", {}).get("wall_clock_s") or r.get("seconds") or 0) for r in records),
        },
    }
    payload["judge"] = judge(payload, gates)
    PUBLIC_PATH.parent.mkdir(parents=True, exist_ok=True)
    PUBLIC_PATH.write_text(json.dumps(payload, indent=2, sort_keys=True))
    return payload
