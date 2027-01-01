"""IMM v1.41 Unified H_150M Trunk Assembler & Friday Scoreboard Synthesizer.

Enforces the strict Two-Stage Promotion Rule across Gates G-A1..G-D3:
  - Reads Stage-1 (XL_10M) and Stage-2 (H_150M) receipts.
  - Promotes ONLY gate-passing modules into the unified H_150M trunk config.
  - Explicitly quarantines failed or sub-threshold ablations with deterministic
    fallbacks (e.g., quarantining chunked K2 if < 1.20x while promoting
    SinglePassWSDStreamer + WSD schedule and locking v1.40 384-CTA K2).
  - Computes and asserts exact H_150M O(1) state bytes <= 2,936,012 (<= 2.80 MiB)
    via ast_zero_crutch_v141.compute_v141_o1_state_bytes.
  - Emits sanitized v1_41_gate_scoreboard.json (zero /home/ path leaks)
    matching every key rendered by Friday (:8799) _ingest_v141_organs_readonly.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import re
from typing import Any, Callable, Sequence
import urllib.request

import torch

from imm_v1_40_zero_crutch.models_1_40 import (
    V140_TIERS,
    enforce_strict_fp32_v140,
)
from imm_v1_41_inhouse import (
    E_EXT_RING_MAX_BYTES_H150M,
    E_EXT_RING_MAX_SLOTS,
    O1_STATE_BYTES_MAX_H150M,
)
from imm_v1_41_inhouse.ast_zero_crutch_v141 import compute_v141_o1_state_bytes

SIGNED_BY_MODEL = "Gemini 4 Flash"
SCOREBOARD_SCHEMA = "imm_v1_41_inhouse_scoreboard_v1"
TRUNK_SCHEMA = "imm_v1_41_h150m_trunk_v1"
DEFAULT_FRIDAY_URL = "http://127.0.0.1:8799/api/gpu-dashboard/v141-organs"

_HOME_PATH_RE = re.compile(r"/home/[A-Za-z0-9._-]+")
_V139_CRUTCH_PREFIXES = ("_stationary_ema_steps", "stationary_mean_l0", "stationary_mean_srot")

V141_GATE_META: tuple[dict[str, str], ...] = (
    {
        "gate_id": "G-A1",
        "track_group": "A",
        "track": "A1 Zero-Replay Continual Learning",
        "receipt_file": "gate_g_a1_receipt.json",
        "module": "ActivationNullSpaceProjector + FisherCurvatureAnchor",
        "fallback": "standard_adamw_no_continual_anchor",
    },
    {
        "gate_id": "G-A2",
        "track_group": "A",
        "track": "A2 Iso-Byte Organ Allocation",
        "receipt_file": "gate_g_a2_receipt.json",
        "module": "IMMPureLM_v1_41_Asymmetric",
        "fallback": "v1_40_canonical_l1_indices",
    },
    {
        "gate_id": "G-A3",
        "track_group": "A",
        "track": "A3 Block-Assoc Tensor K2 + WSD",
        "receipt_file": "gate_g_a3_receipt.json",
        "module": "block_associative_spd8_k2 + SinglePassWSDStreamer",
        "fallback": "v1_40_384cta_fused_sqrt_spd8_cholesky_l1",
    },
    {
        "gate_id": "G-B1",
        "track_group": "B",
        "track": "B1 MDL Surprise Birth + Write-Only",
        "receipt_file": "gate_g_b1_receipt.json",
        "module": "NormShellProj + NormShellBirthHead + SessionMintController",
        "fallback": "v1_40_base_birth_head",
    },
    {
        "gate_id": "G-B2",
        "track_group": "B",
        "track": "B2 Bounded 256-Slot E_ext Ring",
        "receipt_file": "gate_g_b2_receipt.json",
        "module": "BoundedEExtRing (M=256, BF16)",
        "fallback": "fixed_empty_ext_vocab",
    },
    {
        "gate_id": "G-C1",
        "track_group": "C",
        "track": "C1 Mahalanobis + SPD8 Downdate",
        "receipt_file": "gate_g_c1_receipt.json",
        "module": "MahalanobisDeltaSPD8Cabinet",
        "fallback": "v1_40_spd8_cabinet_l1",
    },
    {
        "gate_id": "G-D1",
        "track_group": "D",
        "track": "D1 Bayesian L1 State Merging",
        "receipt_file": "gate_g_d1_receipt.json",
        "module": "bayesian_merge_l1_states",
        "fallback": "sequential_single_stream_prefill",
    },
    {
        "gate_id": "G-D2",
        "track_group": "D",
        "track": "D2 O(1) State-Fork & Ponder Ticks",
        "receipt_file": "gate_g_d2_receipt.json",
        "module": "StateForkPool + LearnedPonderHead",
        "fallback": "single_pass_greedy_decode",
    },
    {
        "gate_id": "G-D3",
        "track_group": "D",
        "track": "D3 SPD8 Calib, Sleep & Handoff",
        "receipt_file": "gate_g_d3_receipt.json",
        "module": "SPD8EpistemicHead + consolidate_session_state + IMMStatePacket",
        "fallback": "fp32_unpacked_state_only",
    },
)


def _utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sanitize_home_paths(value: Any) -> Any:
    """Recursively redact any /home/<user> path strings from JSON payloads."""
    if isinstance(value, str):
        return _HOME_PATH_RE.sub("<HOME>", value)
    if isinstance(value, dict):
        return {str(k): sanitize_home_paths(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize_home_paths(v) for v in value]
    return value


def _finite_float(val: Any) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, (int, float)):
        fv = float(val)
        return fv if math.isfinite(fv) else None
    if isinstance(val, str) and val.strip():
        try:
            fv = float(val.strip())
            return fv if math.isfinite(fv) else None
        except ValueError:
            return None
    return None


def _pick(*vals: Any) -> Any:
    for v in vals:
        if v is None:
            continue
        if isinstance(v, float) and not math.isfinite(v):
            continue
        if isinstance(v, str) and not v.strip():
            continue
        return v
    return None


def _atomic_write_json(path: Path, payload: Any) -> None:
    sanitized = sanitize_home_paths(payload)
    text = json.dumps(sanitized, indent=2) + "\n"
    if "/home/" in text:
        raise ValueError(f"Sanitization failed: /home/ leak detected in {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.tmp.{os.getpid()}"
    tmp_path.write_text(text, encoding="utf-8")
    os.replace(tmp_path, path)


def _read_json_safe(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def _infer_tier_tag(rc: dict[str, Any]) -> str:
    return str(rc.get("tier") or rc.get("model_tier") or "").upper()


def _load_stage_receipts(
    receipts_dir: Path,
    s2_dir: Path,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]], dict[str, Any]]:
    """Load Stage-1 (XL_10M) and Stage-2 (H_150M) receipts without mutating sources."""
    s1_receipts: dict[str, dict[str, Any]] = {}
    s2_receipts: dict[str, dict[str, Any]] = {}
    s1_subdir = receipts_dir / "stage1_xl10m"

    for meta in V141_GATE_META:
        gid = meta["gate_id"]
        fname = meta["receipt_file"]

        rc_s2 = _read_json_safe(s2_dir / fname)
        if rc_s2 is not None:
            s2_receipts[gid] = rc_s2

        rc_top = _read_json_safe(receipts_dir / fname)
        rc_sub = _read_json_safe(s1_subdir / fname)

        if rc_sub is not None:
            s1_receipts[gid] = rc_sub
        elif rc_top is not None:
            tier_tag = _infer_tier_tag(rc_top)
            if "150M" in tier_tag or "H_150M" in tier_tag:
                s2_receipts.setdefault(gid, rc_top)
            else:
                s1_receipts[gid] = rc_top

    pkt_s2 = _read_json_safe(s2_dir / "packet_health_telemetry.json")
    pkt_top = _read_json_safe(receipts_dir / "packet_health_telemetry.json")
    pkt_telemetry = pkt_s2 or pkt_top or {}
    return s1_receipts, s2_receipts, pkt_telemetry


def _extract_g_a1(rc: dict[str, Any]) -> dict[str, Any]:
    arms = rc.get("arms") if isinstance(rc.get("arms"), dict) else {}
    a1_full = arms.get("a1_full") if isinstance(arms.get("a1_full"), dict) else {}
    perm = arms.get("permuted_falsification") if isinstance(arms.get("permuted_falsification"), dict) else {}
    crit = rc.get("gate_g_a1_criteria") if isinstance(rc.get("gate_g_a1_criteria"), dict) else {}

    passed = bool(rc.get("gate_g_a1_passed", rc.get("passed", False)))
    forget_x = _finite_float(crit.get("forgetting_reduction_ratio"))
    drift_pct = _finite_float(a1_full.get("val_mixed_ppl_deg_pct"))
    task_a_pct = _finite_float(a1_full.get("task_a_retained_validity"))
    p3_pct = _finite_float(a1_full.get("p3_overwrite_acc_pct"))
    perm_drift_pct = _finite_float(perm.get("val_mixed_ppl_deg_pct"))

    falsif_delta: str | None = None
    perm_delta_val: float | None = None
    if perm_drift_pct is not None and drift_pct is not None:
        perm_delta_val = perm_drift_pct - drift_pct
        falsif_delta = f"{perm_delta_val:+.2f}% perm"
        if crit.get("permuted_falsification_degrades_ge_5pct") is False:
            falsif_delta += " (<5% gate)"

    parts = []
    if forget_x is not None:
        parts.append(f"{forget_x:.2f}x forget")
    if drift_pct is not None:
        parts.append(f"{drift_pct:.2f}% drift")
    if task_a_pct is not None:
        parts.append(f"{task_a_pct:.1f}% TaskA")

    return {
        "status": "PASS" if passed else "FAIL",
        "passed": passed,
        "key_metric": " · ".join(parts) if parts else None,
        "falsification_delta": falsif_delta,
        "metrics": {
            "forgetting_reduction_vs_adamw_x": forget_x,
            "val_mixed_drift_pct": drift_pct,
            "task_a_json_retained_pct": task_a_pct,
            "p3_overwrite_acc_pct": p3_pct,
            "permuted_falsification_degradation_pct": perm_delta_val,
        },
        "failure_reason": (
            "permuted_falsification_degrades_ge_5pct=false"
            if (not passed and crit.get("permuted_falsification_degrades_ge_5pct") is False)
            else ("gate_g_a1_criteria_failed" if not passed else None)
        ),
    }


def _extract_g_a2(rc: dict[str, Any]) -> dict[str, Any]:
    comp = rc.get("comparisons_vs_arch_u") if isinstance(rc.get("comparisons_vs_arch_u"), dict) else {}
    crit = rc.get("gate_g_a2_criteria") if isinstance(rc.get("gate_g_a2_criteria"), dict) else {}
    passed = bool(rc.get("gate_g_a2_passed", rc.get("passed", False)))

    tps_gain = _finite_float(comp.get("tok_per_s_gain_pct"))
    bpb_drop = _finite_float(comp.get("val_bpb_delta_pct"))
    p3_gain = _finite_float(comp.get("p3_16_entity_gain_pp"))
    blimp_d = _finite_float(comp.get("blimp_delta_pp"))
    piqa_d = _finite_float(comp.get("piqa_delta_pp"))

    winner = str(rc.get("winner") or "")
    arches = rc.get("architectures") if isinstance(rc.get("architectures"), dict) else {}
    win_arch = arches.get(winner) if isinstance(arches.get(winner), dict) else {}
    booths_per_layer = win_arch.get("booths_per_layer")

    falsif_delta: str | None = None
    if blimp_d is not None and piqa_d is not None:
        falsif_delta = f"BLiMP {blimp_d:+.2f}pp / PIQA {piqa_d:+.2f}pp"

    parts = []
    if tps_gain is not None:
        parts.append(f"{tps_gain:+.1f}% tok/s")
    if bpb_drop is not None:
        parts.append(f"{bpb_drop:+.2f}% BPB")
    if p3_gain is not None:
        parts.append(f"{p3_gain:+.1f}pp P3-16")

    return {
        "status": "PASS" if passed else "FAIL",
        "passed": passed,
        "key_metric": " · ".join(parts) if parts else None,
        "falsification_delta": falsif_delta,
        "winner": winner or None,
        "booths_per_layer": booths_per_layer if isinstance(booths_per_layer, list) else None,
        "metrics": {
            "tok_s_gain_pct": tps_gain,
            "val_bpb_drop_pct": bpb_drop,
            "p3_16ent_gain_pp": p3_gain,
            "blimp_piqa_delta_pct": min(blimp_d, piqa_d) if (blimp_d is not None and piqa_d is not None) else None,
            "o1_state_bytes_exact_match": crit.get("o1_state_bytes_exact_match"),
        },
        "failure_reason": None if passed else "gate_g_a2_criteria_failed",
    }


def _extract_g_a3(rc: dict[str, Any]) -> dict[str, Any]:
    ps = rc.get("parity_and_stress") if isinstance(rc.get("parity_and_stress"), dict) else {}
    bench = rc.get("bench_h150m") if isinstance(rc.get("bench_h150m"), dict) else {}
    wsd = rc.get("wsd_proxy") if isinstance(rc.get("wsd_proxy"), dict) else {}

    parity_ok = bool(ps.get("parity_passed", False)) and bool(ps.get("stress_passed", False))
    wsd_ok = bool(wsd.get("wsd_passed", False))
    bench_ok = bool(bench.get("bench_passed", False))
    overall_ok = bool(rc.get("gate_g_a3_passed", parity_ok and wsd_ok and bench_ok))

    max_err = _finite_float(ps.get("max_abs_err"))
    nan_faults = int(ps.get("nan_faults", 0) or 0)
    non_pd_faults = int(ps.get("non_pd_faults", 0) or 0)
    epochs = _finite_float(wsd.get("epochs_consumed"))
    speedup_x = _finite_float(bench.get("h150m_speedup_x"))
    tok_s = _finite_float(bench.get("h150m_tok_per_s"))
    base_tok_s = _finite_float(bench.get("baseline_h150m_tok_s"))

    s1_parts = []
    if wsd_ok and epochs is not None:
        s1_parts.append(f"WSD {epochs:.1e}ep (mono)")
    elif wsd:
        s1_parts.append("WSD FAIL" if not wsd_ok else "WSD PASS")
    if max_err is not None:
        s1_parts.append(f"err {max_err:.1e}")

    s2_parts = []
    if speedup_x is not None:
        s2_parts.append(f"{speedup_x:.2f}x K2")
    if tok_s is not None:
        s2_parts.append(f"{tok_s:.0f} tok/s")
    if base_tok_s is not None:
        s2_parts.append(f"base {base_tok_s:.0f}")

    return {
        "status": "PASS" if overall_ok else "FAIL",
        "passed": overall_ok,
        "s1_status": "PASS" if (parity_ok and wsd_ok) else "FAIL",
        "s1_passed": bool(parity_ok and wsd_ok),
        "s1_key_metric": " · ".join(s1_parts) if s1_parts else None,
        "s1_falsification_delta": (
            f"err {max_err:.1e}, {nan_faults + non_pd_faults} faults"
            if max_err is not None
            else None
        ),
        "s2_status": "PASS" if bench_ok else ("FAIL" if bench else "PENDING"),
        "s2_passed": bench_ok,
        "s2_key_metric": " · ".join(s2_parts) if s2_parts else None,
        "wsd_passed": wsd_ok,
        "k2_bench_passed": bench_ok,
        "parity_and_stress_passed": parity_ok,
        "metrics": {
            "h150m_speedup_x": speedup_x,
            "h150m_tok_per_s": tok_s,
            "baseline_h150m_tok_s": base_tok_s,
            "bf16_abs_err": max_err,
            "nan_nonpd_faults": nan_faults + non_pd_faults,
            "epochs_consumed": epochs,
        },
    }


def _extract_g_b1(rc: dict[str, Any]) -> dict[str, Any]:
    v1 = rc.get("v1_emission") if isinstance(rc.get("v1_emission"), dict) else {}
    v3 = rc.get("v3_ungated") if isinstance(rc.get("v3_ungated"), dict) else {}
    chat = rc.get("live_distractor_chat") if isinstance(rc.get("live_distractor_chat"), dict) else {}
    passed = bool(rc.get("passed", False))

    top5_r = _finite_float(v1.get("top5_rate"))
    top1_r = _finite_float(v1.get("top1_rate"))
    top5_pct = top5_r * 100.0 if top5_r is not None else None
    top1_pct = top1_r * 100.0 if top1_r is not None else None
    fp_pct = _finite_float(v3.get("fp_rate_pct"))
    drift_pct = _finite_float(v3.get("max_ppl_drift_pct"))

    parts = []
    if top5_pct is not None:
        parts.append(f"{top5_pct:.1f}% top5")
    if top1_pct is not None:
        parts.append(f"{top1_pct:.1f}% top1")
    if fp_pct is not None:
        parts.append(f"{fp_pct:.2f}% FP")

    falsif = None
    if drift_pct is not None:
        falsif = f"{drift_pct:.3f}% V3 drift"
        if chat.get("passed_runs") is not None and chat.get("total_runs") is not None:
            falsif += f" · {chat['passed_runs']}/{chat['total_runs']} chat"

    return {
        "status": "PASS" if passed else "FAIL",
        "passed": passed,
        "key_metric": " · ".join(parts) if parts else None,
        "falsification_delta": falsif,
        "metrics": {
            "v1_top5_pct": top5_pct,
            "v1_top1_pct": top1_pct,
            "v3_fp_rate_pct": fp_pct,
            "v3_ppl_drift_pct": drift_pct,
        },
        "failure_reason": None if passed else "gate_g_b1_criteria_failed",
    }


def _extract_g_b2(rc: dict[str, Any]) -> dict[str, Any]:
    cs = rc.get("crowding_soak") if isinstance(rc.get("crowding_soak"), dict) else {}
    tel = cs.get("telemetry") if isinstance(cs.get("telemetry"), dict) else {}
    hm = rc.get("horizon_multiplier") if isinstance(rc.get("horizon_multiplier"), dict) else {}
    passed = bool(rc.get("passed", False))

    surv_pct = _finite_float(cs.get("recurring_survival_pct"))
    oneoff_pct = _finite_float(cs.get("one_off_uuid_residency_pct"))
    ring_bytes = _finite_float(tel.get("ring_bytes"))
    ring_mib = _finite_float(_pick(tel.get("ring_mib"), cs.get("max_ring_mib")))
    active_slots = _finite_float(tel.get("active_slots"))
    max_slots = _finite_float(_pick(tel.get("max_slots"), rc.get("max_slots")))
    evictions = _finite_float(tel.get("evictions_total"))
    gen_red = _finite_float(hm.get("generation_step_reduction_pct"))
    l0_gain = _finite_float(hm.get("effective_horizon_gain_pct"))

    occ_pct = (
        round(100.0 * active_slots / max_slots, 2)
        if (active_slots is not None and max_slots is not None and max_slots > 0)
        else None
    )

    parts = []
    if surv_pct is not None:
        parts.append(f"{surv_pct:.1f}% surv")
    if oneoff_pct is not None:
        parts.append(f"{oneoff_pct:.1f}% 1-off")
    if ring_mib is not None:
        parts.append(f"{ring_mib:.2f} MiB")

    falsif = None
    if gen_red is not None and l0_gain is not None:
        falsif = f"-{gen_red:.1f}% steps · +{l0_gain:.1f}% L0"

    return {
        "status": "PASS" if passed else "FAIL",
        "passed": passed,
        "key_metric": " · ".join(parts) if parts else None,
        "falsification_delta": falsif,
        "metrics": {
            "active_slots": int(round(active_slots)) if active_slots is not None else None,
            "max_slots": int(round(max_slots)) if max_slots is not None else E_EXT_RING_MAX_SLOTS,
            "occupancy_pct": occ_pct,
            "e_ext_bytes": int(round(ring_bytes)) if ring_bytes is not None else None,
            "e_ext_mib": ring_mib,
            "recurring_survival_pct": surv_pct,
            "oneoff_uuid_residency_pct": oneoff_pct,
            "eviction_count": int(round(evictions)) if evictions is not None else None,
            "horizon_multiplier_reduction_pct": gen_red,
            "l0_horizon_gain_pct": l0_gain,
        },
        "failure_reason": None if passed else "gate_g_b2_criteria_failed",
    }


def _extract_g_c1(rc: dict[str, Any]) -> dict[str, Any]:
    sweep = rc.get("multi_needle_overwrite_sweep") if isinstance(rc.get("multi_needle_overwrite_sweep"), dict) else {}
    abl = rc.get("ablation_uniform_decay_control") if isinstance(rc.get("ablation_uniform_decay_control"), dict) else {}
    order = rc.get("order_invariance_audit") if isinstance(rc.get("order_invariance_audit"), dict) else {}
    train_stats = rc.get("train_stats") if isinstance(rc.get("train_stats"), dict) else {}
    train_tel = train_stats.get("telemetry") if isinstance(train_stats.get("telemetry"), dict) else {}
    passed = bool(rc.get("gate_passed", rc.get("passed", False)))

    s32 = sweep.get("32000") if isinstance(sweep.get("32000"), dict) else {}
    s64 = sweep.get("64000") if isinstance(sweep.get("64000"), dict) else {}
    a64 = abl.get("64000") if isinstance(abl.get("64000"), dict) else {}

    r32 = _finite_float(s32.get("v3_recall_pct"))
    r64 = _finite_float(s64.get("v3_recall_pct"))
    abl64 = _finite_float(a64.get("v3_recall_pct"))
    stale_vals = [
        _finite_float(v.get("stale_intrusion_pct"))
        for v in sweep.values()
        if isinstance(v, dict)
    ]
    stale_max = max((x for x in stale_vals if x is not None), default=None)
    jsd = _finite_float(order.get("mean_pairwise_jsd_nats"))
    router_cos = _finite_float(order.get("offdiag_router_cos"))

    chol_faults = sum(
        int(v["cholesky_faults"]) if v.get("cholesky_faults") is not None else 0
        for v in sweep.values()
        if isinstance(v, dict)
    )
    nan_faults = sum(
        int(v["nan_faults"]) if v.get("nan_faults") is not None else 0
        for v in sweep.values()
        if isinstance(v, dict)
    )

    mean_tr_sigma = _finite_float(_pick(train_tel.get("mean_tr_sigma"), rc.get("mean_tr_sigma")))
    max_tr_sigma = _finite_float(_pick(train_tel.get("max_tr_sigma"), rc.get("max_tr_sigma")))
    mean_d_m_sq = _finite_float(
        _pick(train_tel.get("mean_d_m_sq"), train_tel.get("mean_d_m2"), rc.get("mean_d_m_sq"), rc.get("mean_d_m2"))
    )
    p95_d_m_sq = _finite_float(_pick(train_tel.get("p95_d_m_sq"), rc.get("p95_d_m_sq")))

    parts = []
    if r32 is not None:
        parts.append(f"{r32:.1f}% @32k")
    if r64 is not None:
        parts.append(f"{r64:.1f}% @64k")
    if stale_max is not None:
        parts.append(f"{stale_max:.1f}% stale")

    falsif = None
    if r64 is not None and abl64 is not None:
        falsif = f"{r64 - abl64:+.1f}pp vs decay"
    elif jsd is not None:
        falsif = f"JSD {jsd:.4f}"

    return {
        "status": "PASS" if passed else "FAIL",
        "passed": passed,
        "key_metric": " · ".join(parts) if parts else None,
        "falsification_delta": falsif,
        "metrics": {
            "v3_recall_32k_pct": r32,
            "v3_recall_64k_pct": r64,
            "stale_intrusion_pct": stale_max,
            "order_invariance_jsd_nats": jsd,
            "offdiag_router_cos": router_cos,
            "mean_tr_sigma": mean_tr_sigma,
            "max_tr_sigma": max_tr_sigma,
            "mean_d_m_sq": mean_d_m_sq,
            "p95_d_m_sq": p95_d_m_sq,
            "cholesky_nan_faults": (chol_faults + nan_faults) if sweep else None,
            "o1_state_bytes": rc.get("o1_state_bytes"),
        },
        "failure_reason": None if passed else "gate_g_c1_criteria_failed",
    }


def _extract_g_d1(rc: dict[str, Any]) -> dict[str, Any]:
    crit = rc.get("criteria") if isinstance(rc.get("criteria"), dict) else {}
    s4 = rc.get("speed_4doc") if isinstance(rc.get("speed_4doc"), dict) else {}
    s2 = rc.get("speed_2doc") if isinstance(rc.get("speed_2doc"), dict) else {}
    passed = bool(rc.get("passed", False))

    ret_ratio = _finite_float(crit.get("min_retention_ratio"))
    ret_pct = ret_ratio * 100.0 if ret_ratio is not None else None
    spd2 = _finite_float(_pick(crit.get("speedup_2doc_x"), s2.get("speedup_x")))
    spd4 = _finite_float(_pick(crit.get("speedup_4doc_x"), s4.get("speedup_x")))
    gain_pp = _finite_float(crit.get("min_pp_gain_vs_naive"))
    pd_rate = _finite_float(crit.get("pd_cholesky_validity_rate"))
    pd_pct = pd_rate * 100.0 if pd_rate is not None else None

    parts = []
    if ret_pct is not None:
        parts.append(f"{ret_pct:.1f}% ret")
    if spd4 is not None:
        parts.append(f"{spd4:.2f}x 4doc")
    if gain_pp is not None:
        parts.append(f"{gain_pp:+.1f}pp")

    falsif = None
    if gain_pp is not None and pd_pct is not None:
        falsif = f"{gain_pp:+.1f}pp vs avg · {pd_pct:.0f}% PD"

    return {
        "status": "PASS" if passed else "FAIL",
        "passed": passed,
        "key_metric": " · ".join(parts) if parts else None,
        "falsification_delta": falsif,
        "metrics": {
            "seq_retention_pct": ret_pct,
            "speedup_2doc_x": spd2,
            "speedup_4doc_x": spd4,
            "gain_vs_naive_avg_pp": gain_pp,
            "pd_cholesky_valid_pct": pd_pct,
        },
        "failure_reason": None if passed else "gate_g_d1_criteria_failed",
    }


def _extract_g_d2(rc: dict[str, Any]) -> dict[str, Any]:
    crit = rc.get("criteria") if isinstance(rc.get("criteria"), dict) else {}
    fp = rc.get("fork_pool_benchmark") if isinstance(rc.get("fork_pool_benchmark"), dict) else {}
    pb = rc.get("ponder_best_of_8_benchmark") if isinstance(rc.get("ponder_best_of_8_benchmark"), dict) else {}
    passed = bool(rc.get("passed", False))

    commit_ms = _finite_float(_pick(crit.get("clone_plus_commit_median_ms"), fp.get("clone_plus_commit_median_ms")))
    lift_raw = _finite_float(_pick(crit.get("pass_rate_lift"), pb.get("pass_rate_lift")))
    lift_pct = lift_raw * 100.0 if lift_raw is not None else None
    mean_ticks = _finite_float(_pick(crit.get("mean_ticks_per_token"), pb.get("mean_ticks_per_token")))
    discard_diff = _finite_float(_pick(crit.get("discard_parent_max_abs_diff"), fp.get("discard_parent_max_abs_diff")))
    b16_mib = _finite_float(_pick(crit.get("h150m_b16_allocated_mib"), fp.get("h150m_b16_allocated_mib")))

    parts = []
    if commit_ms is not None:
        parts.append(f"{commit_ms:.2f} ms")
    if lift_pct is not None:
        parts.append(f"{lift_pct:+.1f}% mhop")
    if mean_ticks is not None:
        parts.append(f"{mean_ticks:.2f} ticks")

    falsif = None
    if discard_diff is not None and lift_pct is not None:
        falsif = f"{discard_diff:.1f} diff · {lift_pct:+.1f}% mhop"

    return {
        "status": "PASS" if passed else "FAIL",
        "passed": passed,
        "key_metric": " · ".join(parts) if parts else None,
        "falsification_delta": falsif,
        "metrics": {
            "clone_commit_ms": commit_ms,
            "multihop_lift_pct": lift_pct,
            "mean_ponder_ticks": mean_ticks,
            "discard_bitwise_parent_diff": discard_diff,
            "h150m_b16_allocated_mib": b16_mib,
        },
        "failure_reason": None if passed else "gate_g_d2_criteria_failed",
    }


def _extract_g_d3(rc: dict[str, Any]) -> dict[str, Any]:
    ec = rc.get("epistemic_calibration") if isinstance(rc.get("epistemic_calibration"), dict) else {}
    sc = rc.get("sleep_consolidation") if isinstance(rc.get("sleep_consolidation"), dict) else {}
    pq = rc.get("packet_and_quant_handoff") if isinstance(rc.get("packet_and_quant_handoff"), dict) else {}
    crit = rc.get("criteria") if isinstance(rc.get("criteria"), dict) else {}
    passed = bool(rc.get("passed", False))

    auroc = _finite_float(_pick(ec.get("stored_vs_unseen_auroc"), crit.get("epistemic_auroc")))
    hall_red_raw = _finite_float(_pick(ec.get("hallucination_reduction"), crit.get("hallucination_reduction")))
    hall_red_pct = hall_red_raw * 100.0 if hall_red_raw is not None else None
    sleep_ret_raw = _finite_float(_pick(sc.get("final_fact_retention"), crit.get("sleep_5cycle_fact_retention")))
    sleep_ret_pct = sleep_ret_raw * 100.0 if sleep_ret_raw is not None else None
    interf_raw = _finite_float(_pick(sc.get("interference_reduction"), crit.get("sleep_interference_reduction")))
    interf_pct = interf_raw * 100.0 if interf_raw is not None else None

    raw_mib = _finite_float(_pick(pq.get("h150m_raw_mib"), crit.get("h150m_raw_mib")))
    packed_mib = _finite_float(_pick(pq.get("h150m_packed_mib"), crit.get("h150m_packed_mib")))
    crc_int = pq.get("h150m_crc32")
    crc_hex = f"0x{int(crc_int):08x}" if isinstance(crc_int, int) and not isinstance(crc_int, bool) else None
    crc_rej = _finite_float(_pick(pq.get("crc32_bitflip_rejection_rate"), crit.get("crc32_rejection_rate")))
    int8_drift = _finite_float(_pick(pq.get("ppl_drift_int8"), crit.get("ppl_drift_int8")))
    int4_drift = _finite_float(_pick(pq.get("ppl_drift_int4"), crit.get("ppl_drift_int4")))
    int8_pct = int8_drift * 100.0 if int8_drift is not None else None
    int4_pct = int4_drift * 100.0 if int4_drift is not None else None
    cont_raw = _finite_float(_pick(pq.get("ten_turn_slot_continuity"), crit.get("ten_turn_slot_continuity")))
    cont_pct = cont_raw * 100.0 if cont_raw is not None else None

    parts = []
    if auroc is not None:
        parts.append(f"AUROC {auroc:.3f}")
    if hall_red_pct is not None:
        parts.append(f"-{hall_red_pct:.1f}% hall")
    if sleep_ret_pct is not None:
        parts.append(f"{sleep_ret_pct:.1f}% sleep")

    falsif = None
    if int8_pct is not None and int4_pct is not None:
        falsif = f"{int8_pct:.2f}% INT8 · {int4_pct:.2f}% INT4"

    return {
        "status": "PASS" if passed else "FAIL",
        "passed": passed,
        "key_metric": " · ".join(parts) if parts else None,
        "falsification_delta": falsif,
        "metrics": {
            "epistemic_auroc": auroc,
            "stored_vs_unseen_auroc": auroc,
            "hallucination_reduction_pct": hall_red_pct,
            "sleep_5cycle_retention_pct": sleep_ret_pct,
            "stale_interference_drop_pct": interf_pct,
            "mean_tr_sigma": _finite_float(_pick(ec.get("mean_tr_sigma"), rc.get("mean_tr_sigma"))),
            "max_tr_sigma": _finite_float(_pick(ec.get("max_tr_sigma"), rc.get("max_tr_sigma"))),
            "mean_d_m_sq": _finite_float(_pick(ec.get("mean_d_m2"), ec.get("mean_d_m_sq"), rc.get("mean_d_m2"), rc.get("mean_d_m_sq"))),
            "p95_d_m_sq": _finite_float(_pick(ec.get("p95_d_m_sq"), rc.get("p95_d_m_sq"))),
            "raw_mib": raw_mib,
            "packed_mib": packed_mib,
            "crc32_hex": crc_hex,
            "crc32_ok": bool(crc_rej == 1.0) if crc_rej is not None else None,
            "corrupt_crc32_deterministic_reject": bool(crc_rej == 1.0) if crc_rej is not None else None,
            "int8_ppl_drift_pct": int8_pct,
            "int4_ppl_drift_pct": int4_pct,
            "ten_turn_slot_continuity_pct": cont_pct,
        },
        "failure_reason": None if passed else "gate_g_d3_criteria_failed",
    }


_GATE_EXTRACTORS: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
    "G-A1": _extract_g_a1,
    "G-A2": _extract_g_a2,
    "G-A3": _extract_g_a3,
    "G-B1": _extract_g_b1,
    "G-B2": _extract_g_b2,
    "G-C1": _extract_g_c1,
    "G-D1": _extract_g_d1,
    "G-D2": _extract_g_d2,
    "G-D3": _extract_g_d3,
}


def _compute_h150m_booths_per_layer(a2_s2_ext: dict[str, Any] | None) -> tuple[list[int], int, str]:
    h_cfg = V140_TIERS["H_150M"]
    n_layers = int(h_cfg["n_layers"])
    n_booths = int(h_cfg["n_booths"])
    n_l1_canonical = len(h_cfg["l1_indices"])
    n_l0_canonical = n_layers - n_l1_canonical  # 12 L0 + 8 L1
    canonical_bpl = [0] * n_l0_canonical + [n_booths] * n_l1_canonical

    if a2_s2_ext is not None and a2_s2_ext.get("passed") and isinstance(a2_s2_ext.get("booths_per_layer"), list):
        cand = [int(x) for x in a2_s2_ext["booths_per_layer"]]
        if len(cand) == n_layers and any(b > 0 for b in cand):
            cand_l0 = sum(1 for b in cand if b == 0)
            n_l0 = cand_l0 if cand_l0 > 0 else n_l0_canonical
            return cand, n_l0, str(a2_s2_ext.get("winner") or "Arch-Asymmetric")
    return canonical_bpl, n_l0_canonical, "Canonical-H150M"


def _build_o1_state_payload(booths_per_layer: list[int], n_l0_layers: int = 12) -> dict[str, Any]:
    h_cfg = V140_TIERS["H_150M"]
    breakdown = compute_v141_o1_state_bytes(
        n_layers=int(h_cfg["n_layers"]),
        h_rot=int(h_cfg["H_rot"]),
        h_delta=int(h_cfg["H_delta"]),
        d_head=int(h_cfg["d_head"]),
        booths_per_layer=booths_per_layer,
        h_l1=int(h_cfg["H_L1"]),
        d_model=int(h_cfg["d_model"]),
        e_ext_slots=E_EXT_RING_MAX_SLOTS,
        e_ext_dtype_bytes=2,
        n_l0_layers=int(n_l0_layers),
    )
    total = int(breakdown["total_o1_state_bytes"])
    assert total <= O1_STATE_BYTES_MAX_H150M, (
        f"H_150M O(1) state bytes {total} exceeds ceiling {O1_STATE_BYTES_MAX_H150M}"
    )
    assert int(breakdown["e_ext_ring_bytes"]) <= E_EXT_RING_MAX_BYTES_H150M, (
        f"H_150M E_ext ring bytes {breakdown['e_ext_ring_bytes']} exceeds {E_EXT_RING_MAX_BYTES_H150M}"
    )
    budget = O1_STATE_BYTES_MAX_H150M
    return {
        "current_bytes": total,
        "current_mib": round(total / (1024.0 * 1024.0), 3),
        "budget_bytes": budget,
        "budget_mib": round(budget / (1024.0 * 1024.0), 2),
        "pct_of_budget": round(100.0 * total / budget, 2),
        "within_budget": total <= budget,
        "n_layers": int(h_cfg["n_layers"]),
        "n_l0_layers": int(n_l0_layers),
        "d_model": int(h_cfg["d_model"]),
        "booths_per_layer": list(booths_per_layer),
        **breakdown,
    }


def _evaluate_gates_and_promotions(
    s1_receipts: dict[str, dict[str, Any]],
    s2_receipts: dict[str, dict[str, Any]],
    o1_total_bytes: int,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, dict[str, Any]],
    dict[str, dict[str, Any]],
]:
    gates_out: list[dict[str, Any]] = []
    promoted: list[dict[str, Any]] = []
    pending_s2: list[dict[str, Any]] = []
    quarantined: list[dict[str, Any]] = []
    s1_ext_by_gate: dict[str, dict[str, Any]] = {}
    s2_ext_by_gate: dict[str, dict[str, Any]] = {}

    for meta in V141_GATE_META:
        gid = meta["gate_id"]
        rc_s1 = s1_receipts.get(gid)
        rc_s2 = s2_receipts.get(gid)
        ext_fn = _GATE_EXTRACTORS[gid]

        e1 = ext_fn(rc_s1) if rc_s1 is not None else None
        e2 = ext_fn(rc_s2) if rc_s2 is not None else None
        if e1 is not None:
            s1_ext_by_gate[gid] = e1
        if e2 is not None:
            s2_ext_by_gate[gid] = e2

        if gid == "G-A3":
            # G-A3 packs WSD proxy (12,288 tokens / 5.9e-5 ep) + H_150M K2 bench into one receipt.
            # Honest quarantine: never promote SinglePassWSDStreamer as a passing Stage-2 gate when G-A3 failed.
            src = e2 if e2 is not None else e1
            if src is not None:
                s1_entry = {
                    "status": src["s1_status"],
                    "key_metric": src["s1_key_metric"],
                    "falsification_delta": src["s1_falsification_delta"],
                    **src["metrics"],
                }
                s2_entry = {
                    "status": src["s2_status"],
                    "key_metric": src["s2_key_metric"],
                    **src["metrics"],
                }
                overall_status = "PASS" if src["passed"] else "FAIL"
                if src["passed"]:
                    promoted.append(
                        {
                            "gate_id": gid,
                            "module": "SinglePassWSDStreamer + wsd_lr_multiplier",
                            "track": meta["track"],
                            "tier_verified": "H_150M",
                            "status": "PROMOTED",
                            "evidence": src["s1_key_metric"],
                        }
                    )
                    promoted.append(
                        {
                            "gate_id": gid,
                            "module": "block_associative_spd8_k2",
                            "track": meta["track"],
                            "tier_verified": "H_150M",
                            "status": "PROMOTED",
                            "evidence": src["s2_key_metric"],
                        }
                    )
                else:
                    wsd_note = (
                        f"SinglePassWSDStreamer + WSD schedule are unit-verified infrastructure "
                        f"({src['s1_key_metric']}) awaiting multi-billion-token single-pass pretraining"
                        if src["wsd_passed"]
                        else "wsd_proxy_failed"
                    )
                    k2_note = (
                        f"h150m_speedup_below_1.20x ({src['s2_key_metric']})"
                        if (not src["k2_bench_passed"] and src["s2_key_metric"])
                        else ("k2_bench_failed" if not src["k2_bench_passed"] else "gate_g_a3_failed")
                    )
                    quarantined.append(
                        {
                            "gate_id": gid,
                            "module": "block_associative_spd8_k2",
                            "track": meta["track"],
                            "status": "QUARANTINED",
                            "reason": f"{k2_note}; {wsd_note}",
                            "fallback_module": meta["fallback"],
                            "fallback_note": "v1.40 384-CTA K2 remains active at 11,069 tok/s E2E",
                            "infrastructure_status": wsd_note,
                        }
                    )
            else:
                s1_entry = {"status": "PENDING", "key_metric": None, "falsification_delta": None}
                s2_entry = {"status": "PENDING", "key_metric": None}
                overall_status = "PENDING"
        else:
            s1_entry = (
                {
                    "status": e1["status"],
                    "key_metric": e1["key_metric"],
                    "falsification_delta": e1["falsification_delta"],
                    **e1["metrics"],
                }
                if e1 is not None
                else {"status": "PENDING", "key_metric": None, "falsification_delta": None}
            )
            s2_entry = (
                {
                    "status": e2["status"],
                    "key_metric": e2["key_metric"],
                    **e2["metrics"],
                }
                if e2 is not None
                else {"status": "PENDING", "key_metric": None}
            )

            s1_stat = s1_entry["status"]
            s2_stat = s2_entry["status"]
            if "FAIL" in (s1_stat, s2_stat):
                overall_status = "FAIL"
                fail_src = e2 if (e2 is not None and not e2["passed"]) else e1
                quarantined.append(
                    {
                        "gate_id": gid,
                        "module": meta["module"],
                        "track": meta["track"],
                        "status": "QUARANTINED",
                        "reason": (fail_src or {}).get("failure_reason") or "gate_criteria_failed",
                        "fallback_module": meta["fallback"],
                        "stage1_status": s1_stat,
                        "stage2_status": s2_stat,
                    }
                )
            elif s2_stat == "PASS" and s1_stat in ("PASS", "PENDING"):
                overall_status = "PASS"
                promoted.append(
                    {
                        "gate_id": gid,
                        "module": meta["module"],
                        "track": meta["track"],
                        "tier_verified": "H_150M",
                        "status": "PROMOTED",
                        "evidence": s2_entry["key_metric"],
                    }
                )
            elif s1_stat == "PASS" and s2_stat == "PENDING":
                overall_status = "PARTIAL"
                pending_s2.append(
                    {
                        "gate_id": gid,
                        "module": meta["module"],
                        "track": meta["track"],
                        "status": "AWAITING_H150M",
                        "stage1_evidence": s1_entry["key_metric"],
                    }
                )
            else:
                overall_status = "PENDING"

        raw_ts = _pick(
            (rc_s2 or {}).get("timestamp_utc"),
            (rc_s2 or {}).get("updated_at_utc"),
            (rc_s1 or {}).get("timestamp_utc"),
            (rc_s1 or {}).get("updated_at_utc"),
        )
        gates_out.append(
            {
                "gate_id": gid,
                "track": meta["track"],
                "track_group": meta["track_group"],
                "receipt_loaded": (rc_s1 is not None) or (rc_s2 is not None),
                "receipt_file": meta["receipt_file"] if ((rc_s1 is not None) or (rc_s2 is not None)) else None,
                "stage1_xl10m": s1_entry,
                "stage2_h150m": s2_entry,
                "overall_status": overall_status,
                "o1_state_bytes": o1_total_bytes,
                "updated_at_utc": raw_ts,
            }
        )

    return gates_out, promoted, pending_s2, quarantined, s1_ext_by_gate, s2_ext_by_gate


def _build_e_ext_ring_telemetry(
    s1_ext: dict[str, dict[str, Any]],
    s2_ext: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    b2 = s2_ext.get("G-B2") if s2_ext.get("G-B2") is not None else (s1_ext.get("G-B2") or {})
    m = b2.get("metrics") if isinstance(b2.get("metrics"), dict) else {}
    max_slots = m.get("max_slots")
    return {
        "active_slots": m.get("active_slots"),
        "max_slots": max_slots if max_slots is not None else E_EXT_RING_MAX_SLOTS,
        "occupancy_pct": m.get("occupancy_pct"),
        "bytes": m.get("e_ext_bytes"),
        "e_ext_bytes": m.get("e_ext_bytes"),
        "mib": m.get("e_ext_mib"),
        "e_ext_mib": m.get("e_ext_mib"),
        "max_mib": 0.40,
        "recurring_survival_pct": m.get("recurring_survival_pct"),
        "oneoff_uuid_residency_pct": m.get("oneoff_uuid_residency_pct"),
        "eviction_count": m.get("eviction_count"),
        "horizon_multiplier_reduction_pct": m.get("horizon_multiplier_reduction_pct"),
        "l0_horizon_gain_pct": m.get("l0_horizon_gain_pct"),
    }


def _build_spd8_telemetry(
    s1_ext: dict[str, dict[str, Any]],
    s2_ext: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    d3 = s2_ext.get("G-D3") if s2_ext.get("G-D3") is not None else (s1_ext.get("G-D3") or {})
    c1 = s2_ext.get("G-C1") if s2_ext.get("G-C1") is not None else (s1_ext.get("G-C1") or {})
    a3 = s2_ext.get("G-A3") if s2_ext.get("G-A3") is not None else (s1_ext.get("G-A3") or {})
    d3m = d3.get("metrics") if isinstance(d3.get("metrics"), dict) else {}
    c1m = c1.get("metrics") if isinstance(c1.get("metrics"), dict) else {}
    a3m = a3.get("metrics") if isinstance(a3.get("metrics"), dict) else {}

    chol_faults = _pick(c1m.get("cholesky_nan_faults"), a3m.get("nan_nonpd_faults"))
    return {
        "stored_vs_unseen_auroc": d3m.get("stored_vs_unseen_auroc"),
        "hallucination_reduction_pct": d3m.get("hallucination_reduction_pct"),
        "recall_32k_pct": c1m.get("v3_recall_32k_pct"),
        "recall_64k_pct": c1m.get("v3_recall_64k_pct"),
        "sleep_5cycle_retention_pct": d3m.get("sleep_5cycle_retention_pct"),
        "stale_interference_drop_pct": d3m.get("stale_interference_drop_pct"),
        "mean_tr_sigma": _pick(d3m.get("mean_tr_sigma"), c1m.get("mean_tr_sigma")),
        "max_tr_sigma": _pick(d3m.get("max_tr_sigma"), c1m.get("max_tr_sigma")),
        "mean_d_m_sq": _pick(d3m.get("mean_d_m_sq"), c1m.get("mean_d_m_sq"), c1m.get("mean_d_m2")),
        "p95_d_m_sq": _pick(d3m.get("p95_d_m_sq"), c1m.get("p95_d_m_sq")),
        "cholesky_nan_faults": int(chol_faults) if chol_faults is not None else None,
    }


def _build_packet_handoff_telemetry(
    s1_ext: dict[str, dict[str, Any]],
    s2_ext: dict[str, dict[str, Any]],
    pkt_tel: dict[str, Any],
) -> dict[str, Any]:
    d3 = s2_ext.get("G-D3") or s1_ext.get("G-D3") or {}
    d3m = d3.get("metrics") if isinstance(d3.get("metrics"), dict) else {}

    int8_from_pkt = _finite_float(pkt_tel.get("ppl_drift_int8"))
    int4_from_pkt = _finite_float(pkt_tel.get("ppl_drift_int4"))
    cont_from_pkt = _finite_float(pkt_tel.get("ten_turn_slot_continuity"))

    raw_mib = _pick(d3m.get("raw_mib"), _finite_float(pkt_tel.get("h150m_raw_mib")))
    packed_mib = _pick(d3m.get("packed_mib"), _finite_float(pkt_tel.get("h150m_packed_mib")))
    crc_ok = _pick(d3m.get("crc32_ok"), pkt_tel.get("crc32_verified"))
    crc_rej = _pick(d3m.get("corrupt_crc32_deterministic_reject"), pkt_tel.get("crc32_verified"))

    return {
        "raw_mib": raw_mib,
        "max_raw_mib": 2.5,
        "packed_mib": packed_mib,
        "max_packed_mib": 1.5,
        "crc32_ok": bool(crc_ok) if isinstance(crc_ok, bool) else None,
        "crc32_hex": d3m.get("crc32_hex"),
        "corrupt_crc32_deterministic_reject": bool(crc_rej) if isinstance(crc_rej, bool) else None,
        "int8_ppl_drift_pct": _pick(
            d3m.get("int8_ppl_drift_pct"),
            int8_from_pkt * 100.0 if int8_from_pkt is not None else None,
        ),
        "max_int8_ppl_drift_pct": 3.0,
        "int4_ppl_drift_pct": _pick(
            d3m.get("int4_ppl_drift_pct"),
            int4_from_pkt * 100.0 if int4_from_pkt is not None else None,
        ),
        "max_int4_ppl_drift_pct": 7.5,
        "ten_turn_slot_continuity_pct": _pick(
            d3m.get("ten_turn_slot_continuity_pct"),
            cont_from_pkt * 100.0 if cont_from_pkt is not None else None,
        ),
    }


def _inspect_base_checkpoint(base_ckpt: str | Path | None, device: str) -> dict[str, Any] | None:
    if base_ckpt is None:
        return None
    ckpt_path = Path(base_ckpt)
    if not ckpt_path.is_file():
        return {
            "provided": True,
            "exists": False,
            "ckpt_name": ckpt_path.name,
        }
    sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    sd: dict[str, Any] = {}
    if isinstance(payload, dict):
        if isinstance(payload.get("model_state_dict"), dict):
            sd = payload["model_state_dict"]
        elif isinstance(payload.get("state_dict"), dict):
            sd = payload["state_dict"]
        else:
            sd = {k: v for k, v in payload.items() if isinstance(v, torch.Tensor)}
    stripped = sorted(k for k in sd if any(p in k for p in _V139_CRUTCH_PREFIXES))
    return {
        "provided": True,
        "exists": True,
        "ckpt_name": ckpt_path.name,
        "ckpt_sha256": sha,
        "total_state_tensors": len(sd),
        "transferred_tensors": len(sd) - len(stripped),
        "stripped_crutch_keys": stripped,
    }


def assemble_v141_h150m_trunk(
    receipts_dir: str | Path,
    s2_dir: str | Path,
    base_ckpt: str | Path | None = None,
    device: str = "cpu",
) -> dict[str, Any]:
    """Assemble the unified H_150M v1.41 trunk spec under the Two-Stage Promotion Rule."""
    enforce_strict_fp32_v140()
    r_dir = Path(receipts_dir)
    stage2_dir = Path(s2_dir)

    s1_receipts, s2_receipts, pkt_telemetry = _load_stage_receipts(r_dir, stage2_dir)

    # Probe A2 layout promotion before computing final H_150M O(1) bytes
    a2_s2_ext = _extract_g_a2(s2_receipts["G-A2"]) if "G-A2" in s2_receipts else None
    booths_per_layer, n_l0_layers, layout_name = _compute_h150m_booths_per_layer(a2_s2_ext)
    o1_payload = _build_o1_state_payload(booths_per_layer, n_l0_layers=n_l0_layers)

    gates_out, promoted, pending_s2, quarantined, s1_ext, s2_ext = _evaluate_gates_and_promotions(
        s1_receipts,
        s2_receipts,
        int(o1_payload["total_o1_state_bytes"]),
    )

    promoted_names = {p["module"] for p in promoted}
    k2_kernel = (
        "v1_41_block_associative_spd8_k2"
        if "block_associative_spd8_k2" in promoted_names
        else "v1_40_384cta_fused_sqrt_spd8_cholesky_l1"
    )
    lr_schedule = (
        "SinglePassWSDStreamer+WSD"
        if "SinglePassWSDStreamer + wsd_lr_multiplier" in promoted_names
        else "v1_40_active_schedule (SinglePassWSDStreamer unit-verified, awaiting pretrain)"
    )

    h_cfg = V140_TIERS["H_150M"]
    trunk_config = {
        "tier": "H_150M",
        "d_model": int(h_cfg["d_model"]),
        "n_layers": int(h_cfg["n_layers"]),
        "H_rot": int(h_cfg["H_rot"]),
        "H_delta": int(h_cfg["H_delta"]),
        "d_head": int(h_cfg["d_head"]),
        "H_L1": int(h_cfg["H_L1"]),
        "d_ff": int(h_cfg["d_ff"]),
        "r_birth": int(h_cfg["r_birth"]),
        "layout_policy": layout_name,
        "booths_per_layer": list(booths_per_layer),
        "e_ext_max_slots": E_EXT_RING_MAX_SLOTS,
        "e_ext_dtype": "bfloat16",
        "k2_kernel": k2_kernel,
        "lr_schedule": lr_schedule,
        "o1_state_bytes": int(o1_payload["total_o1_state_bytes"]),
        "o1_budget_bytes": O1_STATE_BYTES_MAX_H150M,
        "strict_fp32": True,
        "allow_tf32": False,
        "promoted_modules": [p["module"] for p in promoted],
        "quarantined_modules": [q["module"] for q in quarantined],
    }

    e_ext_ring = _build_e_ext_ring_telemetry(s1_ext, s2_ext)
    spd8_calib = _build_spd8_telemetry(s1_ext, s2_ext)
    pkt_handoff = _build_packet_handoff_telemetry(s1_ext, s2_ext, pkt_telemetry)
    ckpt_info = _inspect_base_checkpoint(base_ckpt, device=device)

    result = {
        "schema": TRUNK_SCHEMA,
        "tier": "H_150M",
        "device": str(device),
        "signed_by_model": SIGNED_BY_MODEL,
        "updated_at_utc": _pick(*(g.get("updated_at_utc") for g in gates_out)) or _utc_now_iso(),
        "trunk_config": trunk_config,
        "o1_state_bytes": o1_payload,
        "e_ext_ring": e_ext_ring,
        "spd8_calibration": spd8_calib,
        "state_packet_handoff": pkt_handoff,
        "gates": gates_out,
        "promoted_modules": promoted,
        "pending_stage2_modules": pending_s2,
        "quarantined_modules": quarantined,
        "base_ckpt_info": ckpt_info,
    }
    return sanitize_home_paths(result)


def build_and_write_v141_scoreboard(
    receipts_dir: str | Path,
    s2_dir: str | Path,
    public_out_dir: str | Path,
) -> dict[str, Any]:
    """Synthesize v1_41_gate_scoreboard.json and write sanitized outputs atomically."""
    r_dir = Path(receipts_dir)
    stage2_dir = Path(s2_dir)
    pub_dir = Path(public_out_dir)

    trunk = assemble_v141_h150m_trunk(r_dir, stage2_dir, device="cpu")
    gates = trunk["gates"]
    statuses = [g["overall_status"] for g in gates]
    if all(s == "PASS" for s in statuses):
        overall = "PASS"
    elif any(s == "FAIL" for s in statuses):
        overall = "FAIL"
    elif any(s in ("PASS", "PARTIAL") for s in statuses):
        overall = "PARTIAL"
    else:
        overall = "PENDING"

    scoreboard = {
        "schema": SCOREBOARD_SCHEMA,
        "status": overall,
        "overall_status": overall,
        "signed_by_model": SIGNED_BY_MODEL,
        "updated_at_utc": trunk["updated_at_utc"],
        "gates": gates,
        "o1_state_bytes": trunk["o1_state_bytes"],
        "e_ext_ring": trunk["e_ext_ring"],
        "e_ext_ring_telemetry": trunk["e_ext_ring"],
        "spd8_calibration": trunk["spd8_calibration"],
        "spd8_epistemic_telemetry": trunk["spd8_calibration"],
        "state_packet_handoff": trunk["state_packet_handoff"],
        "imm_state_packet_telemetry": trunk["state_packet_handoff"],
        "promoted_modules": trunk["promoted_modules"],
        "pending_stage2_modules": trunk["pending_stage2_modules"],
        "quarantined_modules": trunk["quarantined_modules"],
        "trunk_config": trunk["trunk_config"],
    }
    scoreboard = sanitize_home_paths(scoreboard)

    # Atomic writes to primary receipts dir and public mirror dir
    _atomic_write_json(r_dir / "v1_41_gate_scoreboard.json", scoreboard)
    _atomic_write_json(pub_dir / "v1_41_gate_scoreboard.json", scoreboard)

    # Sanitized mirrors of individual gate_g_*.json receipts & packet_health_telemetry.json into public_out_dir
    for meta in V141_GATE_META:
        fname = meta["receipt_file"]
        src_top = _read_json_safe(r_dir / fname)
        src_s1 = _read_json_safe(r_dir / "stage1_xl10m" / fname)
        src_s2 = _read_json_safe(stage2_dir / fname)

        if src_top is not None:
            _atomic_write_json(pub_dir / fname, src_top)
        elif src_s1 is not None:
            _atomic_write_json(pub_dir / fname, src_s1)
        elif src_s2 is not None:
            _atomic_write_json(pub_dir / fname, src_s2)

        if src_s2 is not None:
            _atomic_write_json(pub_dir / "stage2_h150m" / fname, src_s2)

    pkt_top = _read_json_safe(r_dir / "packet_health_telemetry.json")
    pkt_s2 = _read_json_safe(stage2_dir / "packet_health_telemetry.json")
    if pkt_s2 is not None:
        _atomic_write_json(pub_dir / "stage2_h150m" / "packet_health_telemetry.json", pkt_s2)
        _atomic_write_json(pub_dir / "packet_health_telemetry.json", pkt_top if pkt_top is not None else pkt_s2)
    elif pkt_top is not None:
        _atomic_write_json(pub_dir / "packet_health_telemetry.json", pkt_top)

    return scoreboard


def verify_live_friday_endpoint(
    url: str = DEFAULT_FRIDAY_URL,
    timeout_s: float = 5.0,
) -> dict[str, Any]:
    """Query Friday (:8799) read-only and verify v1.41 scoreboard ingestion health."""
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        raw = resp.read().decode("utf-8")
    if "/home/" in raw:
        raise ValueError("Live Friday payload contains /home/ path leak")
    data = json.loads(raw)
    gates = data.get("gates") or []
    o1 = data.get("o1_state_bytes") or {}
    if len(gates) != 9:
        raise ValueError(f"Expected 9 gates from Friday, got {len(gates)}")
    if not o1.get("within_budget"):
        raise ValueError(f"Friday o1_state_bytes not within budget: {o1}")
    return {
        "friday_status": data.get("status"),
        "available": data.get("available"),
        "gates_count": len(gates),
        "o1_current_bytes": o1.get("current_bytes"),
        "o1_within_budget": o1.get("within_budget"),
        "e_ext_active_slots": (data.get("e_ext_ring") or {}).get("active_slots"),
        "spd8_auroc": (data.get("spd8_calibration") or {}).get("stored_vs_unseen_auroc"),
        "packet_crc32_ok": (data.get("state_packet_handoff") or {}).get("crc32_ok"),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="IMM v1.41 Unified H_150M Trunk Assembler & Scoreboard Synthesizer"
    )
    parser.add_argument(
        "--receipts-dir",
        type=Path,
        default=Path("/data/imm_v1_41_inhouse_run"),
        help="Primary run directory containing gate_g_*.json receipts.",
    )
    parser.add_argument(
        "--s2-dir",
        type=Path,
        default=Path("/data/imm_v1_41_inhouse_run/stage2_h150m"),
        help="Stage-2 H_150M receipts directory.",
    )
    parser.add_argument(
        "--public-out-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent.parent / "public" / "data" / "v1_41_inhouse",
        help="Public sanitized JSON mirror directory.",
    )
    parser.add_argument(
        "--base-ckpt",
        type=Path,
        default=None,
        help="Optional base H_150M checkpoint for metadata/crutch-strip audit.",
    )
    parser.add_argument(
        "--verify-live-friday",
        action="store_true",
        help="Read-only GET check against Friday (:8799) /api/gpu-dashboard/v141-organs.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.base_ckpt is not None:
        assemble_v141_h150m_trunk(
            args.receipts_dir,
            args.s2_dir,
            base_ckpt=args.base_ckpt,
            device="cpu",
        )
    sb = build_and_write_v141_scoreboard(
        args.receipts_dir,
        args.s2_dir,
        args.public_out_dir,
    )
    summary: dict[str, Any] = {
        "schema": sb["schema"],
        "status": sb["status"],
        "o1_state_bytes": sb["o1_state_bytes"]["current_bytes"],
        "o1_within_budget": sb["o1_state_bytes"]["within_budget"],
        "promoted_count": len(sb["promoted_modules"]),
        "pending_stage2_count": len(sb["pending_stage2_modules"]),
        "quarantined_count": len(sb["quarantined_modules"]),
        "signed_by_model": sb["signed_by_model"],
    }
    if args.verify_live_friday:
        summary["friday_verify"] = verify_live_friday_endpoint()
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
