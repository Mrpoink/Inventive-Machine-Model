"""Independent Adversarial Phase-4A Post-Pool Stat & Trap Verifier for Stage 10a & Stage 10b.

Recomputes every 10-seed mean, sample std (ddof=1), min/max, and exact two-sided Wilcoxon p-value
directly from raw seed_{51..60}.json files, verifies seed_51 vs seed_51_repeat exactness,
validates blind seed=8 separation and z-scores, independently verifies all gate verdicts,
governance flags, and raw seed trap invariants, and re-runs verify_stage10_prepool.py.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

CPA_ROOT = Path("/home/mrpoink/Projects/CPA")
WT_10A = CPA_ROOT / ".worktrees" / "stage10a"
WT_10B = CPA_ROOT / ".worktrees" / "stage10b"

DATA_10A = WT_10A / "public" / "data" / "stage10a_wall1_comp_recon"
DOCS_10A = WT_10A / "docs"
GATES_10A = WT_10A / "python" / "imm_stage10a_wall1_comp_recon" / "gates.json"

DATA_10B = WT_10B / "public" / "data" / "stage10b_wall2_qwen_text"
DOCS_10B = WT_10B / "docs"
GATES_10B = WT_10B / "python" / "imm_stage10b_wall2_qwen_text" / "gates.json"

PREPOOL_SCRIPT = CPA_ROOT / "python" / "verify_stage10_prepool.py"
PREPOOL_JSON = CPA_ROOT / "public" / "data" / "verify_stage10_prepool.json"
OUT_JSON = CPA_ROOT / "public" / "data" / "verify_stage10_postpool.json"
OUT_MD = CPA_ROOT / "VERIFY_STAGE10.md"
VENV_PY = CPA_ROOT / ".venv" / "bin" / "python"

IGNORE_REPEAT_KEYS = frozenset({
    "wall_clock_s",
    "train_wall_clock_s",
    "peak_vram_bytes",
    "peak_vram_mib",
    "query_latency_ms",
    "repeat",
    "elapsed_s",
    "ms",
})


def _add_failure(failures: list[str], msg: str) -> None:
    failures.append(msg)


def _check_no_nan_inf(obj: Any, path: str, failures: list[str]) -> None:
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        if not math.isfinite(float(obj)):
            _add_failure(failures, f"Non-finite value {obj!r} at {path}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _check_no_nan_inf(v, f"{path}.{k}", failures)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _check_no_nan_inf(v, f"{path}[{i}]", failures)


def _exact_wilcoxon_two_sided(x: list[float], y: list[float]) -> float:
    """Independent exact two-sided paired Wilcoxon signed-rank p-value via 2^m enumeration."""
    if len(x) != len(y):
        raise ValueError(f"Length mismatch: {len(x)} vs {len(y)}")
    diffs = [float(a) - float(b) for a, b in zip(x, y) if abs(float(a) - float(b)) > 1e-12]
    m = len(diffs)
    if m == 0:
        return 1.0
    if m > 20:
        raise ValueError(f"m={m} too large for exact enumeration")

    order = sorted(range(m), key=lambda i: abs(diffs[i]))
    ranks = [0.0] * m
    i = 0
    while i < m:
        j = i
        while j + 1 < m and abs(abs(diffs[order[j + 1]]) - abs(diffs[order[i]])) <= 1e-12:
            j += 1
        avg_r = 0.5 * ((i + 1) + (j + 1))
        for k in range(i, j + 1):
            ranks[order[k]] = avg_r
        i = j + 1

    w_pos_obs = sum(ranks[idx] for idx, d in enumerate(diffs) if d > 0.0)
    total_r = sum(ranks)
    obs_stat = min(w_pos_obs, total_r - w_pos_obs)

    extreme = 0
    for signs in itertools.product((0, 1), repeat=m):
        w_p = sum(r for r, s in zip(ranks, signs) if s)
        if min(w_p, total_r - w_p) <= obs_stat + 1e-9:
            extreme += 1
    return float(min(1.0, extreme / float(1 << m)))


def _stat_dict(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def _recursive_repeat_diff(a: Any, b: Any, path: str, diffs_out: list[str]) -> float:
    if isinstance(a, bool) or isinstance(b, bool):
        if a != b:
            diffs_out.append(f"Bool mismatch at {path}: {a!r} vs {b!r}")
        return 0.0
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b))
    if isinstance(a, str) and isinstance(b, str):
        if a != b:
            diffs_out.append(f"Str mismatch at {path}: {a!r} vs {b!r}")
        return 0.0
    if isinstance(a, dict) and isinstance(b, dict):
        mx = 0.0
        if set(a.keys()) != set(b.keys()):
            diffs_out.append(f"Key mismatch at {path}: {set(a.keys()) ^ set(b.keys())}")
        for k in a:
            if k in IGNORE_REPEAT_KEYS or k not in b:
                continue
            mx = max(mx, _recursive_repeat_diff(a[k], b[k], f"{path}.{k}", diffs_out))
        return mx
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            diffs_out.append(f"List length mismatch at {path}: {len(a)} vs {len(b)}")
            return 0.0
        mx = 0.0
        for i, (xa, xb) in enumerate(zip(a, b)):
            mx = max(mx, _recursive_repeat_diff(xa, xb, f"{path}[{i}]", diffs_out))
        return mx
    if a != b:
        diffs_out.append(f"Value mismatch at {path}: {a!r} vs {b!r}")
    return 0.0


def _cmp_num(
    reported: float,
    recomputed: float,
    label: str,
    max_err_box: list[float],
    failures: list[str],
    tol: float = 1e-12,
) -> None:
    err = abs(float(reported) - float(recomputed))
    if err > max_err_box[0]:
        max_err_box[0] = err
    if err > tol:
        _add_failure(failures, f"Recompute mismatch {label}: reported={reported!r}, recomputed={recomputed!r}, err={err:.3e}")


def _load_suite_raw(
    data_dir: Path,
    gates: dict[str, Any],
    suite_name: str,
    failures: list[str],
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any], dict[str, Any]]:
    seeds = [int(s) for s in gates["seeds"]]
    rep_seed = int(gates["repeat_seed"])
    blind_seed = int(gates["blind_seed"])

    if len(set(seeds)) != 10 or seeds != list(range(51, 61)):
        _add_failure(failures, f"{suite_name}: unexpected seeds list {seeds}")
    if blind_seed in set(seeds):
        _add_failure(failures, f"{suite_name}: blind_seed={blind_seed} found inside main seeds {seeds}")

    main_recs: list[dict[str, Any]] = []
    for s in seeds:
        p = data_dir / f"seed_{s}.json"
        if not p.is_file():
            _add_failure(failures, f"{suite_name}: missing {p}")
            continue
        rec = json.loads(p.read_text())
        _check_no_nan_inf(rec, f"{suite_name}/seed_{s}", failures)
        if int(rec.get("seed", -1)) != s or rec.get("repeat") is not False:
            _add_failure(failures, f"{suite_name}: seed_{s}.json header mismatch seed={rec.get('seed')}, repeat={rec.get('repeat')}")
        if rec.get("public_beat_claim") is not False or rec.get("is_general_model") is not False:
            _add_failure(failures, f"{suite_name}/seed_{s}.json governance flags must be false")
        main_recs.append(rec)

    p_rep = data_dir / f"seed_{rep_seed}_repeat.json"
    p_blind = data_dir / f"seed_{blind_seed}.json"
    p_meta = data_dir / "pool_meta.json"
    for p in (p_rep, p_blind, p_meta):
        if not p.is_file():
            _add_failure(failures, f"{suite_name}: missing {p}")
    rep_rec = json.loads(p_rep.read_text())
    blind_rec = json.loads(p_blind.read_text())
    pool_meta = json.loads(p_meta.read_text())
    _check_no_nan_inf(rep_rec, f"{suite_name}/seed_{rep_seed}_repeat", failures)
    _check_no_nan_inf(blind_rec, f"{suite_name}/seed_{blind_seed}", failures)
    _check_no_nan_inf(pool_meta, f"{suite_name}/pool_meta", failures)

    if int(rep_rec.get("seed", -1)) != rep_seed or rep_rec.get("repeat") is not True:
        _add_failure(failures, f"{suite_name}: repeat header invalid")
    if int(blind_rec.get("seed", -1)) != blind_seed or blind_rec.get("repeat") is not False:
        _add_failure(failures, f"{suite_name}: blind header invalid")
    for lbl, r in ((f"seed_{rep_seed}_repeat", rep_rec), (f"seed_{blind_seed}", blind_rec)):
        if r.get("public_beat_claim") is not False or r.get("is_general_model") is not False:
            _add_failure(failures, f"{suite_name}/{lbl} governance flags must be false")

    meta_results = pool_meta.get("results", [])
    if len(meta_results) != 12:
        _add_failure(failures, f"{suite_name}: pool_meta has {len(meta_results)} results, expected 12")
    return main_recs, rep_rec, blind_rec, pool_meta


# =============================================================================
# Stage 10a Post-Pool Verification
# =============================================================================


def verify_10a(failures: list[str]) -> dict[str, Any]:
    gates = json.loads(GATES_10A.read_text())
    numbers = json.loads((DOCS_10A / "stage10a-numbers.json").read_text())
    _check_no_nan_inf(numbers, "10a/numbers", failures)
    main_recs, rep_rec, blind_rec, pool_meta = _load_suite_raw(DATA_10A, gates, "10a", failures)

    gate_sha = hashlib.sha256(GATES_10A.read_bytes()).hexdigest()
    world_sha = gates["world_sha"]
    if numbers.get("gate_hash") != gate_sha or numbers.get("world_sha") != world_sha:
        _add_failure(failures, "10a: numbers.json gate_hash/world_sha mismatch")
    if gates.get("public_beat_claim") is not False or gates.get("is_general_model") is not False:
        _add_failure(failures, "10a/gates.json governance flags must be false")
    if numbers.get("public_beat_claim") is not False or numbers.get("is_general_model") is not False:
        _add_failure(failures, "10a/numbers.json governance flags must be false")

    max_err = [0.0]

    # Trap invariants across all 12 seeds
    max_peek_12 = 0.0
    max_scram_12 = 0.0
    for r in main_recs + [rep_rec, blind_rec]:
        s_id = f"{r['seed']}{'_repeat' if r['repeat'] else ''}"
        if r.get("gate_hash") != gate_sha or r.get("world_sha") != world_sha:
            _add_failure(failures, f"10a seed_{s_id}: gate_hash/world_sha mismatch")
        if not r.get("bayescal_monotonicity_check", {}).get("monotonic", False):
            _add_failure(failures, f"10a seed_{s_id}: bayescal_monotonicity_check failed")
        for proto in ("protocol_a", "protocol_b"):
            pk = float(r[proto]["future_peek_max"])
            sc = float(r[proto]["y_test_scramble_gap"])
            max_peek_12 = max(max_peek_12, pk)
            max_scram_12 = max(max_scram_12, sc)
            if pk > float(gates["future_peek_max"]):
                _add_failure(failures, f"10a seed_{s_id} {proto}: future_peek_max={pk}")
            if sc != float(gates["y_test_scramble_gap_exact"]):
                _add_failure(failures, f"10a seed_{s_id} {proto}: scramble_gap={sc}")

    # Repeatability seed_51 vs seed_51_repeat
    rep_diffs: list[str] = []
    repeat_gap = _recursive_repeat_diff(main_recs[0], rep_rec, "10a.seed51", rep_diffs)
    if rep_diffs or repeat_gap > float(gates["repeat_tol"]):
        _add_failure(failures, f"10a repeat mismatch: gap={repeat_gap}, diffs={rep_diffs}")
    _cmp_num(numbers["repeat_gap"], repeat_gap, "10a.repeat_gap", max_err, failures)
    _cmp_num(numbers["pool_wall_seconds"], pool_meta["wall_clock_seconds"], "10a.pool_wall_seconds", max_err, failures)
    _cmp_num(numbers["peak_vram_mib_max"], max(r["peak_vram_mib"] for r in main_recs + [rep_rec, blind_rec]), "10a.peak_vram_mib_max", max_err, failures)
    _cmp_num(numbers["future_peek_max"], max_peek_12, "10a.future_peek_max", max_err, failures)
    _cmp_num(numbers["y_test_scramble_gap"], max_scram_12, "10a.y_test_scramble_gap", max_err, failures)

    # Recompute Protocol A summary
    pa_sum = numbers["protocol_a_summary"]
    dis_hn_arr = [r["protocol_a"]["results"]["10a-MultOp-Disentangled"]["held_novel"]["p2_all"]["acc"] for r in main_recs]
    dis_t0_arr = [r["protocol_a"]["results"]["10a-MultOp-Disentangled"]["held_novel"]["p2_t0"]["acc"] for r in main_recs]
    _cmp_num(pa_sum["multop_disentangled_held_novel_p2_all_mean"], np.mean(dis_hn_arr), "10a.pa.dis_mean", max_err, failures)
    _cmp_num(pa_sum["multop_disentangled_held_novel_p2_all_std"], np.std(dis_hn_arr, ddof=1), "10a.pa.dis_std", max_err, failures)

    for arm, sp_dict in pa_sum["arms"].items():
        for sp, sl_dict in sp_dict.items():
            for sl, met_dict in sl_dict.items():
                for met, stats_rep in met_dict.items():
                    vals = [r["protocol_a"]["results"][arm][sp][sl][met] for r in main_recs]
                    st = _stat_dict(vals)
                    for k in ("mean", "std", "min", "max"):
                        _cmp_num(stats_rep[k], st[k], f"10a.pa.{arm}.{sp}.{sl}.{met}.{k}", max_err, failures)

    for rv, rep_w in pa_sum["wilcoxon_vs_rivals"].items():
        rv_arr = [r["protocol_a"]["results"][rv]["held_novel"]["p2_all"]["acc"] for r in main_recs]
        diffs = [d - x for d, x in zip(dis_hn_arr, rv_arr)]
        _cmp_num(rep_w["mean_diff"], np.mean(diffs), f"10a.pa.wilcoxon_rivals.{rv}.mean_diff", max_err, failures)
        _cmp_num(rep_w["p_two_sided"], _exact_wilcoxon_two_sided(dis_hn_arr, rv_arr), f"10a.pa.wilcoxon_rivals.{rv}.p", max_err, failures)

    for rv, rep_w in pa_sum["wilcoxon_vs_all_arms"].items():
        rv_arr = [r["protocol_a"]["results"][rv]["held_novel"]["p2_all"]["acc"] for r in main_recs]
        rv_t0 = [r["protocol_a"]["results"][rv]["held_novel"]["p2_t0"]["acc"] for r in main_recs]
        diffs = [d - x for d, x in zip(dis_hn_arr, rv_arr)]
        diffs_t0 = [d - x for d, x in zip(dis_t0_arr, rv_t0)]
        _cmp_num(rep_w["mean_diff"], np.mean(diffs), f"10a.pa.wilcoxon_all.{rv}.mean_diff", max_err, failures)
        _cmp_num(rep_w["std_diff"], np.std(diffs, ddof=1), f"10a.pa.wilcoxon_all.{rv}.std_diff", max_err, failures)
        _cmp_num(rep_w["p_two_sided"], _exact_wilcoxon_two_sided(dis_hn_arr, rv_arr), f"10a.pa.wilcoxon_all.{rv}.p", max_err, failures)
        _cmp_num(rep_w["wins"], sum(1 for d in diffs if d > 1e-12), f"10a.pa.wilcoxon_all.{rv}.wins", max_err, failures)
        _cmp_num(rep_w["p2_t0_mean_diff"], np.mean(diffs_t0), f"10a.pa.wilcoxon_all.{rv}.t0_mean_diff", max_err, failures)
        _cmp_num(rep_w["p2_t0_p_two_sided"], _exact_wilcoxon_two_sided(dis_t0_arr, rv_t0), f"10a.pa.wilcoxon_all.{rv}.t0_p", max_err, failures)

    # Recompute Protocol B summary
    pb_sum = numbers["protocol_b_summary"]
    rec_ctx = [r["protocol_b"]["results"]["10a-MultOp-Reconsolidate"]["contextual"]["acc"] for r in main_recs]
    iso_ctx = [r["protocol_b"]["results"]["10a-MultOp-Isolated"]["contextual"]["acc"] for r in main_recs]
    dn_ctx = [r["protocol_b"]["results"]["10a-GatedDeltaNet-Concat"]["contextual"]["acc"] for r in main_recs]
    fl_ctx = [r["protocol_b"]["results"]["0p-Recon-ActionMarginal"]["contextual"]["acc"] for r in main_recs]
    rec_core = [r["protocol_b"]["results"]["10a-MultOp-Reconsolidate"]["core_preservation"]["acc"] for r in main_recs]
    iso_core = [r["protocol_b"]["results"]["10a-MultOp-Isolated"]["core_preservation"]["acc"] for r in main_recs]
    dn_core = [r["protocol_b"]["results"]["10a-GatedDeltaNet-Concat"]["core_preservation"]["acc"] for r in main_recs]
    bleeds = [r["protocol_b"]["core_physics_bleed"] for r in main_recs]
    gains = [r["protocol_b"]["transitive_transfer_gain"] for r in main_recs]

    _cmp_num(pb_sum["reconsolidate_ctx_mean"], np.mean(rec_ctx), "10a.pb.recon_ctx_mean", max_err, failures)
    _cmp_num(pb_sum["isolated_ctx_mean"], np.mean(iso_ctx), "10a.pb.iso_ctx_mean", max_err, failures)
    _cmp_num(pb_sum["deltanet_ctx_mean"], np.mean(dn_ctx), "10a.pb.dn_ctx_mean", max_err, failures)
    _cmp_num(pb_sum["core_physics_bleed_mean"], np.mean(bleeds), "10a.pb.bleed_mean", max_err, failures)
    for k, v in _stat_dict(bleeds).items():
        _cmp_num(pb_sum["core_physics_bleed"][k], v, f"10a.pb.bleed.{k}", max_err, failures)
    for k, v in _stat_dict(gains).items():
        _cmp_num(pb_sum["transitive_transfer_gain"][k], v, f"10a.pb.gain.{k}", max_err, failures)

    for arm, sl_dict in pb_sum["arms"].items():
        for sl, met_dict in sl_dict.items():
            for met, stats_rep in met_dict.items():
                vals = [r["protocol_b"]["results"][arm][sl][met] for r in main_recs]
                st = _stat_dict(vals)
                for k in ("mean", "std", "min", "max"):
                    _cmp_num(stats_rep[k], st[k], f"10a.pb.{arm}.{sl}.{met}.{k}", max_err, failures)

    pb_pairs = {
        "vs_isolated_ctx": (rec_ctx, iso_ctx),
        "vs_deltanet_ctx": (rec_ctx, dn_ctx),
        "vs_floor_ctx": (rec_ctx, fl_ctx),
        "vs_isolated_core": (rec_core, iso_core),
        "vs_deltanet_core": (rec_core, dn_core),
    }
    for wkey, (xa, ya) in pb_pairs.items():
        rep_w = pb_sum["wilcoxon"][wkey]
        diffs = [a - b for a, b in zip(xa, ya)]
        _cmp_num(rep_w["mean_diff"], np.mean(diffs), f"10a.pb.wilcoxon.{wkey}.mean_diff", max_err, failures)
        _cmp_num(rep_w["p_two_sided"], _exact_wilcoxon_two_sided(xa, ya), f"10a.pb.wilcoxon.{wkey}.p", max_err, failures)
        if "std_diff" in rep_w:
            _cmp_num(rep_w["std_diff"], np.std(diffs, ddof=1), f"10a.pb.wilcoxon.{wkey}.std_diff", max_err, failures)
        if "wins" in rep_w:
            _cmp_num(rep_w["wins"], sum(1 for d in diffs if d > 1e-12), f"10a.pb.wilcoxon.{wkey}.wins", max_err, failures)

    # Recompute X-Ray summary
    xr_sum = numbers["xray_summary"]
    for key, stats_rep in xr_sum.items():
        if key == "walsh_hadamard":
            for arm, wh_dict in stats_rep.items():
                for wk, w_rep in wh_dict.items():
                    vals = [r["xray_diagnostics"]["walsh_hadamard"][arm][wk] for r in main_recs]
                    st = _stat_dict(vals)
                    for k in ("mean", "std", "min", "max"):
                        _cmp_num(w_rep[k], st[k], f"10a.xray.wh.{arm}.{wk}.{k}", max_err, failures)
        elif key == "basin_escape_gain":
            vals = [r["xray_diagnostics"]["multistart_gn_acc"] - r["xray_diagnostics"]["single_start_gn_acc"] for r in main_recs]
            st = _stat_dict(vals)
            for k in ("mean", "std", "min", "max"):
                _cmp_num(stats_rep[k], st[k], f"10a.xray.{key}.{k}", max_err, failures)
        elif key == "basin_escape_gain_p2_t0":
            vals = [r["xray_diagnostics"]["multistart_gn_p2_t0"] - r["xray_diagnostics"]["single_start_gn_p2_t0"] for r in main_recs]
            st = _stat_dict(vals)
            for k in ("mean", "std", "min", "max"):
                _cmp_num(stats_rep[k], st[k], f"10a.xray.{key}.{k}", max_err, failures)
        else:
            vals = [r["xray_diagnostics"][key] for r in main_recs]
            st = _stat_dict(vals)
            for k in ("mean", "std", "min", "max"):
                _cmp_num(stats_rep[k], st[k], f"10a.xray.{key}.{k}", max_err, failures)

    # Verify Blind Seed 8 matches raw seed_8.json + z-score sanity
    b8 = numbers["blind_seed_8"]
    _cmp_num(b8["proto_a_dis_held_novel_p2_all"], blind_rec["protocol_a"]["results"]["10a-MultOp-Disentangled"]["held_novel"]["p2_all"]["acc"], "10a.blind8.pa_dis", max_err, failures)
    _cmp_num(b8["proto_b_recon_ctx"], blind_rec["protocol_b"]["results"]["10a-MultOp-Reconsolidate"]["contextual"]["acc"], "10a.blind8.pb_ctx", max_err, failures)
    _cmp_num(b8["proto_b_core_bleed"], blind_rec["protocol_b"]["core_physics_bleed"], "10a.blind8.pb_bleed", max_err, failures)
    for arm, sp_map in b8["protocol_a"].items():
        for sp, val in sp_map.items():
            _cmp_num(val, blind_rec["protocol_a"]["results"][arm][sp]["p2_all"]["acc"], f"10a.blind8.pa.{arm}.{sp}", max_err, failures)
    for arm, sl_map in b8["protocol_b"].items():
        for sl, val in sl_map.items():
            _cmp_num(val, blind_rec["protocol_b"]["results"][arm][sl]["acc"], f"10a.blind8.pb.{arm}.{sl}", max_err, failures)

    z_a_dis = (b8["proto_a_dis_held_novel_p2_all"] - float(np.mean(dis_hn_arr))) / float(np.std(dis_hn_arr, ddof=1))
    z_b_ctx = (b8["proto_b_recon_ctx"] - float(np.mean(rec_ctx))) / float(np.std(rec_ctx, ddof=1))
    z_b_bleed = (b8["proto_b_core_bleed"] - float(np.mean(bleeds))) / float(np.std(bleeds, ddof=1))
    if max(abs(z_a_dis), abs(z_b_ctx), abs(z_b_bleed)) > 4.0:
        _add_failure(failures, f"10a blind seed 8 outlier z-scores: {(z_a_dis, z_b_ctx, z_b_bleed)}")

    # Independently recompute gate verdicts
    max_rival_p = max(pa_sum["wilcoxon_vs_rivals"][rv]["p_two_sided"] for rv in pa_sum["wilcoxon_vs_rivals"])
    gate_eval = {
        "proto_a_held_novel_min": float(np.mean(dis_hn_arr)) >= float(gates["proto_a_held_novel_min"]),
        "proto_a_must_beat_rivals_p_max": max_rival_p <= float(gates["proto_a_must_beat_rivals_p_max"]),
        "proto_b_ctx_transfer_min": float(np.mean(rec_ctx)) >= float(gates["proto_b_ctx_transfer_min"]),
        "proto_b_core_bleed_max": float(np.mean(bleeds)) <= float(gates["proto_b_core_bleed_max"]),
        "repeat_tol": repeat_gap <= float(gates["repeat_tol"]),
        "future_peek_max": max_peek_12 <= float(gates["future_peek_max"]),
        "y_test_scramble_gap_exact": max_scram_12 == float(gates["y_test_scramble_gap_exact"]),
    }
    for gk, gv in gate_eval.items():
        if numbers["gate_checks"][gk]["passed"] is not gv:
            _add_failure(failures, f"10a gate {gk}: reported={numbers['gate_checks'][gk]['passed']}, expected={gv}")
    expected_passed = all(gate_eval.values())
    if expected_passed is not False or numbers.get("gates_passed") is not False:
        _add_failure(failures, f"10a gates_passed expected False, got numbers={numbers.get('gates_passed')}, recomputed={expected_passed}")

    return {
        "max_recompute_err": max_err[0],
        "repeat_gap": repeat_gap,
        "future_peek_max": max_peek_12,
        "y_test_scramble_gap": max_scram_12,
        "blind_seed_8_z": {"proto_a_dis": z_a_dis, "proto_b_ctx": z_b_ctx, "proto_b_bleed": z_b_bleed},
        "gate_eval": gate_eval,
        "gates_passed": expected_passed,
    }


# =============================================================================
# Stage 10b Post-Pool Verification
# =============================================================================


def verify_10b(failures: list[str]) -> dict[str, Any]:
    gates = json.loads(GATES_10B.read_text())
    numbers = json.loads((DOCS_10B / "stage10b-numbers.json").read_text())
    _check_no_nan_inf(numbers, "10b/numbers", failures)
    main_recs, rep_rec, blind_rec, pool_meta = _load_suite_raw(DATA_10B, gates, "10b", failures)

    gate_sha_raw = hashlib.sha256(GATES_10B.read_bytes()).hexdigest()
    gate_sha_canon = hashlib.sha256(json.dumps(gates, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if numbers.get("gate_hash") not in {gate_sha_raw, gate_sha_canon}:
        _add_failure(failures, f"10b: numbers.json gate_hash mismatch ({numbers.get('gate_hash')} vs {gate_sha_canon})")
    if gates.get("public_beat_claim") is not False or gates.get("is_general_model") is not False:
        _add_failure(failures, "10b/gates.json governance flags must be false")
    if numbers.get("public_beat_claim") is not False or numbers.get("is_general_model") is not False:
        _add_failure(failures, "10b/numbers.json governance flags must be false")

    max_err = [0.0]

    # Trap invariants across all 12 seeds
    ast_max = 0
    zpref_max = 0.0
    for r in main_recs + [rep_rec, blind_rec]:
        s_id = f"{r['seed']}{'_repeat' if r['repeat'] else ''}"
        ast_v = r.get("zero_oracle_ast_violations", ["MISSING"])
        ast_max = max(ast_max, len(ast_v))
        if ast_v != []:
            _add_failure(failures, f"10b seed_{s_id}: zero_oracle_ast_violations={ast_v}")
        zp = float(r.get("zero_prefix_ce_diff", float("nan")))
        zpref_max = max(zpref_max, zp)
        if not math.isfinite(zp) or zp > 0.05:
            _add_failure(failures, f"10b seed_{s_id}: zero_prefix_ce_diff={zp}")

    # Repeatability seed_51 vs seed_51_repeat
    rep_diffs: list[str] = []
    repeat_gap = _recursive_repeat_diff(main_recs[0], rep_rec, "10b.seed51", rep_diffs)
    if rep_diffs or repeat_gap > float(gates["repeat_tol"]):
        _add_failure(failures, f"10b repeat mismatch: gap={repeat_gap}, diffs={rep_diffs}")
    _cmp_num(numbers["repeat_gap"], repeat_gap, "10b.repeat_gap", max_err, failures)
    _cmp_num(numbers["pool_wall_seconds"], pool_meta["wall_clock_seconds"], "10b.pool_wall_seconds", max_err, failures)
    _cmp_num(numbers["zero_oracle_ast_violations_max"], ast_max, "10b.ast_max", max_err, failures)
    _cmp_num(numbers["zero_prefix_ce_diff_max"], zpref_max, "10b.zpref_max", max_err, failures)

    # Recompute Task B1 summary
    b1_sum = numbers["task_b1_summary"]
    b1_field_map = {
        "held_acc": ("held", "acc"),
        "held_nll": ("held", "nll"),
        "held_macro_f1": ("held", "macro_f1"),
        "seen_acc": ("seen", "acc"),
        "held_t_ge_1_acc": ("held_t_ge_1", "acc"),
        "held_para2_plus_acc": ("held_para2_plus", "acc"),
    }
    for arm, arm_rep in b1_sum["arms"].items():
        _cmp_num(arm_rep["params_trainable"], main_recs[0]["task_b1_propara"][arm]["params"]["trainable"], f"10b.b1.{arm}.params", max_err, failures)
        for rep_k, (sl, met) in b1_field_map.items():
            vals = [r["task_b1_propara"][arm]["slices"][sl][met] for r in main_recs]
            st = _stat_dict(vals)
            for k in ("mean", "std", "min", "max"):
                _cmp_num(arm_rep[rep_k][k], st[k], f"10b.b1.{arm}.{rep_k}.{k}", max_err, failures)
        if "mdl_auroc" in arm_rep:
            vals = [r["task_b1_propara"][arm]["mdl_auroc"] for r in main_recs]
            st = _stat_dict(vals)
            for k in ("mean", "std", "min", "max"):
                _cmp_num(arm_rep["mdl_auroc"][k], st[k], f"10b.b1.{arm}.mdl_auroc.{k}", max_err, failures)

    for w_key, w_rep in b1_sum["wilcoxon_tests"].items():
        lhs, rhs = w_key.split("_vs_")
        for met_k, (sl, met) in (("held_acc", ("held", "acc")), ("held_nll", ("held", "nll"))):
            xa = [r["task_b1_propara"][lhs]["slices"][sl][met] for r in main_recs]
            ya = [r["task_b1_propara"][rhs]["slices"][sl][met] for r in main_recs]
            diffs = [a - b for a, b in zip(xa, ya)]
            _cmp_num(w_rep[met_k]["mean_diff"], np.mean(diffs), f"10b.b1.wilcoxon.{w_key}.{met_k}.mean_diff", max_err, failures)
            _cmp_num(w_rep[met_k]["p_two_sided"], _exact_wilcoxon_two_sided(xa, ya), f"10b.b1.wilcoxon.{w_key}.{met_k}.p", max_err, failures)

    # Recompute Task B2 summary
    b2_sum = numbers["task_b2_summary"]
    b2_scalar_fields = (
        "substring_recall",
        "token_f1",
        "stale_fact_intrusion_pct",
        "abstention_acc_pct",
        "balanced_abstention_acc_pct",
        "abstention_abs_recall_pct",
        "abstention_nonabs_spec_pct",
        "general_chat_ppl",
        "general_chat_ppl_drift_pct",
        "extra_context_tokens",
        "query_latency_ms",
    )
    for arm, arm_rep in b2_sum["arms"].items():
        _cmp_num(arm_rep["params_trainable"], main_recs[0]["task_b2_longmemeval"][arm]["params"]["trainable"], f"10b.b2.{arm}.params", max_err, failures)
        for fk in b2_scalar_fields:
            vals = [r["task_b2_longmemeval"][arm][fk] for r in main_recs]
            st = _stat_dict(vals)
            for k in ("mean", "std", "min", "max"):
                _cmp_num(arm_rep[fk][k], st[k], f"10b.b2.{arm}.{fk}.{k}", max_err, failures)
        for cat, cat_rep in arm_rep["per_category"].items():
            rec_vals = [r["task_b2_longmemeval"][arm]["per_category"][cat]["substring_recall"] for r in main_recs]
            f1_vals = [r["task_b2_longmemeval"][arm]["per_category"][cat]["token_f1"] for r in main_recs]
            _cmp_num(cat_rep["n"], main_recs[0]["task_b2_longmemeval"][arm]["per_category"][cat]["n"], f"10b.b2.{arm}.{cat}.n", max_err, failures)
            _cmp_num(cat_rep["substring_recall_mean"], np.mean(rec_vals), f"10b.b2.{arm}.{cat}.rec", max_err, failures)
            _cmp_num(cat_rep["token_f1_mean"], np.mean(f1_vals), f"10b.b2.{arm}.{cat}.f1", max_err, failures)

    for w_key, w_rep in b2_sum["wilcoxon_tests"].items():
        lhs, rhs = w_key.split("_vs_")
        for met_k, met_rep in w_rep.items():
            xa = [r["task_b2_longmemeval"][lhs][met_k] for r in main_recs]
            ya = [r["task_b2_longmemeval"][rhs][met_k] for r in main_recs]
            diffs = [a - b for a, b in zip(xa, ya)]
            _cmp_num(met_rep["mean_diff"], np.mean(diffs), f"10b.b2.wilcoxon.{w_key}.{met_k}.mean_diff", max_err, failures)
            _cmp_num(met_rep["p_two_sided"], _exact_wilcoxon_two_sided(xa, ya), f"10b.b2.wilcoxon.{w_key}.{met_k}.p", max_err, failures)

    # Recompute X-Ray summary
    for key, stats_rep in numbers["xray_summary"].items():
        vals = [r["xray_diagnostics"][key] for r in main_recs]
        st = _stat_dict(vals)
        for k in ("mean", "std"):
            _cmp_num(stats_rep[k], st[k], f"10b.xray.{key}.{k}", max_err, failures)

    # Blind seed 8 verification + z-scores
    b8 = numbers["blind_seed_8"]
    for arm, fields in b8["task_b1"].items():
        for fk, val in fields.items():
            if fk == "mdl_auroc":
                raw_val = blind_rec["task_b1_propara"][arm]["mdl_auroc"]
            else:
                sl, met = b1_field_map[fk]
                raw_val = blind_rec["task_b1_propara"][arm]["slices"][sl][met]
            _cmp_num(val, raw_val, f"10b.blind8.b1.{arm}.{fk}", max_err, failures)
    for arm, fields in b8["task_b2"].items():
        for fk, val in fields.items():
            _cmp_num(val, blind_rec["task_b2_longmemeval"][arm][fk], f"10b.blind8.b2.{arm}.{fk}", max_err, failures)

    b1_imm_vals = [r["task_b1_propara"]["10b-Qwen3-IMMv2-Persistent"]["slices"]["held"]["acc"] for r in main_recs]
    b2_imm_rec = [r["task_b2_longmemeval"]["10b-Qwen3-IMMv2-Hybrid"]["substring_recall"] for r in main_recs]
    b2_imm_f1 = [r["task_b2_longmemeval"]["10b-Qwen3-IMMv2-Hybrid"]["token_f1"] for r in main_recs]
    z_b1 = (b8["task_b1"]["10b-Qwen3-IMMv2-Persistent"]["held_acc"] - float(np.mean(b1_imm_vals))) / float(np.std(b1_imm_vals, ddof=1))
    z_b2_rec = (b8["task_b2"]["10b-Qwen3-IMMv2-Hybrid"]["substring_recall"] - float(np.mean(b2_imm_rec))) / float(np.std(b2_imm_rec, ddof=1))
    z_b2_f1 = (b8["task_b2"]["10b-Qwen3-IMMv2-Hybrid"]["token_f1"] - float(np.mean(b2_imm_f1))) / float(np.std(b2_imm_f1, ddof=1))
    if max(abs(z_b1), abs(z_b2_rec), abs(z_b2_f1)) > 4.0:
        _add_failure(failures, f"10b blind seed 8 outlier z-scores: {(z_b1, z_b2_rec, z_b2_f1)}")

    # Independently recompute 10b gate verdicts
    imm_b1 = b1_sum["arms"]["10b-Qwen3-IMMv2-Persistent"]
    imm_b2 = b2_sum["arms"]["10b-Qwen3-IMMv2-Hybrid"]
    gdn_b2 = b2_sum["arms"]["10b-Qwen3-GatedDeltaNet-Adapter"]
    w_maj = b1_sum["wilcoxon_tests"]["10b-Qwen3-IMMv2-Persistent_vs_0p-Majority-Present"]["held_acc"]
    w_act = b1_sum["wilcoxon_tests"]["10b-Qwen3-IMMv2-Persistent_vs_0p-ActionStep-Empirical"]["held_acc"]
    w_b2_nm = b2_sum["wilcoxon_tests"]["10b-Qwen3-IMMv2-Hybrid_vs_10b-Qwen3-NoMemory"]

    b1_p_max = float(gates["b1_must_beat_floors_p_max"])
    b2_p_max = float(gates["b2_must_beat_nomem_p_max"])
    p_b1 = [r["task_b1_propara"]["10b-Qwen3-IMMv2-Persistent"]["params"]["trainable"] for r in main_recs]
    gate_eval = {
        "repeat_determinism": repeat_gap <= float(gates["repeat_tol"]),
        "zero_oracle_ast": ast_max == 0,
        "param_parity_b1_b2": (
            all(int(gates["b1_param_lo"]) <= p <= int(gates["b1_param_hi"]) for p in p_b1)
            and int(gates["b2_param_lo"]) <= gdn_b2["params_trainable"] <= int(gates["b2_param_hi"])
            and int(gates["b2_param_lo"]) <= imm_b2["params_trainable"] <= int(gates["b2_param_hi"])
            and abs(gdn_b2["params_trainable"] - imm_b2["params_trainable"]) / float(max(gdn_b2["params_trainable"], imm_b2["params_trainable"])) <= 0.05
        ),
        "b1_held_acc_min": imm_b1["held_acc"]["mean"] >= float(gates["b1_held_acc_min"]),
        "b1_must_beat_floors": (w_maj["mean_diff"] > 0.0 and w_maj["p_two_sided"] <= b1_p_max and w_act["mean_diff"] > 0.0 and w_act["p_two_sided"] <= b1_p_max),
        "b1_mdl_auroc_min": imm_b1["mdl_auroc"]["mean"] >= float(gates["b1_mdl_auroc_min"]),
        "b2_substring_recall_min": imm_b2["substring_recall"]["mean"] >= float(gates["b2_substring_recall_min"]),
        "b2_token_f1_min": imm_b2["token_f1"]["mean"] >= float(gates["b2_token_f1_min"]),
        "b2_stale_intrusion_max": imm_b2["stale_fact_intrusion_pct"]["mean"] <= float(gates["b2_stale_intrusion_max"]),
        "b2_balanced_abstention_acc_min": imm_b2["balanced_abstention_acc_pct"]["mean"] >= float(gates["b2_balanced_abstention_acc_min"]),
        "b2_abs_recall_min": imm_b2["abstention_abs_recall_pct"]["mean"] >= float(gates["b2_abs_recall_min"]),
        "b2_gen_chat_ppl_abs_drift_max": abs(imm_b2["general_chat_ppl_drift_pct"]["mean"]) <= float(gates["b2_gen_chat_ppl_abs_drift_max"]),
        "b2_must_beat_nomem": (
            w_b2_nm["substring_recall"]["mean_diff"] > 0.0 and w_b2_nm["substring_recall"]["p_two_sided"] <= b2_p_max
            and w_b2_nm["token_f1"]["mean_diff"] > 0.0 and w_b2_nm["token_f1"]["p_two_sided"] <= b2_p_max
        ),
    }
    for gk, gv in gate_eval.items():
        if numbers["gate_checks"][gk]["passed"] is not gv:
            _add_failure(failures, f"10b gate {gk}: reported={numbers['gate_checks'][gk]['passed']}, expected={gv}")
    expected_passed = all(gate_eval.values())
    if expected_passed is not False or numbers.get("gates_passed") is not False:
        _add_failure(failures, f"10b gates_passed expected False, got numbers={numbers.get('gates_passed')}, recomputed={expected_passed}")

    return {
        "max_recompute_err": max_err[0],
        "repeat_gap": repeat_gap,
        "zero_oracle_ast_violations_max": ast_max,
        "zero_prefix_ce_diff_max": zpref_max,
        "blind_seed_8_z": {"b1_imm_held_acc": z_b1, "b2_imm_sub_recall": z_b2_rec, "b2_imm_token_f1": z_b2_f1},
        "gate_eval": gate_eval,
        "gates_passed": expected_passed,
    }


def _rerun_prepool(failures: list[str]) -> dict[str, Any]:
    env = dict(os.environ)
    env.setdefault("CUDA_VISIBLE_DEVICES", "0")
    proc = subprocess.run([str(VENV_PY), str(PREPOOL_SCRIPT)], capture_output=True, text=True, env=env)
    if proc.returncode != 0:
        _add_failure(failures, f"Pre-pool audit failed on re-run (rc={proc.returncode}): {proc.stdout}\n{proc.stderr}")
    pre = json.loads(PREPOOL_JSON.read_text())
    if pre.get("PRE_POOL_AUDIT") != "PASS" or pre.get("violation_count") != 0:
        _add_failure(failures, f"Pre-pool JSON reported {pre.get('PRE_POOL_AUDIT')} (violations={pre.get('violation_count')})")
    return {
        "returncode": proc.returncode,
        "PRE_POOL_AUDIT": pre.get("PRE_POOL_AUDIT"),
        "violation_count": pre.get("violation_count"),
    }


def _render_markdown(payload: dict[str, Any]) -> str:
    s10a = payload["stage10a"]
    s10b = payload["stage10b"]
    pre = payload["prepool_reaudit"]
    lines = [
        "# Stage 10 Independent Adversarial Peer-Review Verification (`Worker V`)",
        "",
        f"- **POST_POOL_AUDIT:** `{payload['POST_POOL_AUDIT']}` (`failures={payload['failure_count']}`)",
        f"- **PRE_POOL_AUDIT (Re-Run):** `{pre['PRE_POOL_AUDIT']}` (`violations={pre['violation_count']}`)",
        f"- **Global Max Recompute Error:** `{payload['max_recompute_err']:.3e}` (threshold `<= 1.0e-12`)",
        f"- **Governance Flags (all 24 raw seeds, both `gates.json`, both `numbers.json`):** `public_beat_claim == false`, `is_general_model == false`",
        "",
        "## 1. Stage 10a (`stage10a_wall1_comp_recon`) Post-Pool Audit",
        "",
        f"- **Raw Seeds Verified:** `51..60` (10 distinct), `51_repeat`, `8` (blind holdout, excluded from `51..60`), `pool_meta.json`",
        f"- **Max Recompute Error:** `{s10a['max_recompute_err']:.3e}`",
        f"- **Repeat Gap (`seed_51` vs `seed_51_repeat`):** `{s10a['repeat_gap']:.3e}` (gate `<= 1.0e-4`)",
        f"- **Causality & Scramble (all 12 seeds):** `future_peek_max = {s10a['future_peek_max']:.3e}`, `y_test_scramble_gap = {s10a['y_test_scramble_gap']:.3e}`",
        f"- **Blind Seed 8 z-scores:** `proto_a_dis={s10a['blind_seed_8_z']['proto_a_dis']:+.2f}`, `proto_b_ctx={s10a['blind_seed_8_z']['proto_b_ctx']:+.2f}`, `proto_b_bleed={s10a['blind_seed_8_z']['proto_b_bleed']:+.2f}`",
        f"- **`gates_passed`:** `{s10a['gates_passed']}` (honest mixed outcome: mechanism & Wilcoxon superiority gates PASS; absolute `0.65` thresholds MISS)",
        "",
        "## 2. Stage 10b (`stage10b_wall2_qwen_text`) Post-Pool Audit",
        "",
        f"- **Raw Seeds Verified:** `51..60` (10 distinct), `51_repeat`, `8` (blind holdout, excluded from `51..60`), `pool_meta.json`",
        f"- **Max Recompute Error:** `{s10b['max_recompute_err']:.3e}`",
        f"- **Repeat Gap (`seed_51` vs `seed_51_repeat`):** `{s10b['repeat_gap']:.3e}` (gate `<= 1.0e-4`)",
        f"- **Zero-Oracle AST Violations (all 12 seeds):** `{s10b['zero_oracle_ast_violations_max']}`",
        f"- **Zero-Prefix CE Alignment Max Diff (all 12 seeds):** `{s10b['zero_prefix_ce_diff_max']:.6f}`",
        f"- **Blind Seed 8 z-scores:** `b1_imm_held_acc={s10b['blind_seed_8_z']['b1_imm_held_acc']:+.2f}`, `b2_imm_sub_recall={s10b['blind_seed_8_z']['b2_imm_sub_recall']:+.2f}`, `b2_imm_token_f1={s10b['blind_seed_8_z']['b2_imm_token_f1']:+.2f}`",
        f"- **`gates_passed`:** `{s10b['gates_passed']}` (honest negative/mixed outcome: governance/repeat/parity/stale-intrusion PASS; B1 & B2 capability gates FAIL)",
        "",
        "## 3. Artifacts",
        "",
        f"- Pre-pool script & JSON: `{PREPOOL_SCRIPT}`, `{PREPOOL_JSON}`",
        f"- Post-pool script & JSON: `{CPA_ROOT / 'python' / 'verify_stage10_postpool.py'}`, `{OUT_JSON}`",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    failures: list[str] = []
    res_10a = verify_10a(failures)
    res_10b = verify_10b(failures)
    res_pre = _rerun_prepool(failures)

    max_err = max(res_10a["max_recompute_err"], res_10b["max_recompute_err"])
    status = "VERIFIED_CLEAN" if len(failures) == 0 else "FAIL"
    payload = {
        "POST_POOL_AUDIT": status,
        "failure_count": len(failures),
        "failures": failures,
        "max_recompute_err": max_err,
        "stage10a": res_10a,
        "stage10b": res_10b,
        "prepool_reaudit": res_pre,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n")
    OUT_MD.write_text(_render_markdown(payload))

    print(f"POST_POOL_AUDIT == {status} (failures={len(failures)})")
    print(f"  max_recompute_err = {max_err:.3e}")
    print(f"  10a repeat_gap    = {res_10a['repeat_gap']:.3e}")
    print(f"  10b repeat_gap    = {res_10b['repeat_gap']:.3e}")
    print(f"  prepool_reaudit   = {res_pre['PRE_POOL_AUDIT']} (violations={res_pre['violation_count']})")
    for idx, fmsg in enumerate(failures, 1):
        print(f"  [{idx}] {fmsg}")
    print(f"Wrote {OUT_JSON} and {OUT_MD}")
    return 0 if len(failures) == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
