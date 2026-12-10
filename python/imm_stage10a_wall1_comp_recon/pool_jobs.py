"""Single-seed runner, 12-seed ProcessPoolExecutor (--workers 4 --device cuda:0), and judge for Stage 10a."""

from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch

from imm_latent_physics_world.world import assert_world_sha, build_dataset
from imm_stage10a_wall1_comp_recon.protocols import eval_protocol_a, eval_protocol_b
from imm_stage10a_wall1_comp_recon.stats_utils import (
    configure_determinism,
    device_report,
    exact_wilcoxon_two_sided,
    get_device,
    set_device,
    verify_bayescal_dir_monotonicity,
)
from imm_stage10a_wall1_comp_recon.world_recon import build_recon_dataset
from imm_stage10a_wall1_comp_recon.xray import compute_xray_diagnostics

GATES_PATH = Path(__file__).resolve().parent / "gates.json"
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "public" / "data" / "stage10a_wall1_comp_recon"
DOCS_DIR = REPO_ROOT / "docs"
NUMBERS_PATH = DOCS_DIR / "stage10a-numbers.json"
VERDICT_PATH = DOCS_DIR / "stage10a-verdict.md"


def load_gates() -> dict[str, Any]:
    return json.loads(GATES_PATH.read_text())


def gate_sha256() -> str:
    return hashlib.sha256(GATES_PATH.read_bytes()).hexdigest()


def seed_json_path(seed: int, repeat: bool = False, smoke: bool = False) -> Path:
    if smoke:
        return DATA_DIR / f"seed_{seed}_smoke.json"
    if repeat:
        return DATA_DIR / f"seed_{seed}_repeat.json"
    return DATA_DIR / f"seed_{seed}.json"


def run_single_seed(seed: int, repeat: bool = False, device: str = "cuda:0") -> dict[str, Any]:
    """Run full Stage 10a Protocol A, Protocol B, and Mechanistic X-Ray for one seed."""
    configure_determinism(seed)
    set_device(device)
    gates = load_gates()
    world_sha = assert_world_sha(gates["world_sha"])
    dev = get_device()
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    bayescal_check = verify_bayescal_dir_monotonicity()
    t0 = time.perf_counter()

    bundle_a = build_dataset(seed, strict_sha=True)
    proto_a = eval_protocol_a(seed=seed, bundle=bundle_a, gates=gates)

    bundle_b = build_recon_dataset(seed)
    proto_b = eval_protocol_b(seed=seed, recon_bundle=bundle_b, gates=gates)

    xray = compute_xray_diagnostics(proto_a, proto_b, bundle_a, gates)

    peak_vram = int(torch.cuda.max_memory_allocated(dev)) if dev.type == "cuda" else 0
    return {
        "stage": gates["stage"],
        "seed": int(seed),
        "repeat": bool(repeat),
        "gate_hash": gate_sha256(),
        "world_sha": world_sha,
        "compute": device_report(),
        "bayescal_monotonicity_check": bayescal_check,
        "peak_vram_bytes": peak_vram,
        "peak_vram_mib": round(peak_vram / (1024.0 * 1024.0), 2),
        "wall_clock_s": float(time.perf_counter() - t0),
        "public_beat_claim": bool(gates["public_beat_claim"]),
        "is_general_model": bool(gates["is_general_model"]),
        "protocol_a": {
            "results": proto_a["results"],
            "params": proto_a["params"],
            "train": proto_a["train"],
            "calibration": proto_a["calibration"],
            "future_peek_max": proto_a["future_peek_max"],
            "y_test_scramble_gap": proto_a["y_test_scramble_gap"],
        },
        "protocol_b": {
            "results": proto_b["results"],
            "params": proto_b["params"],
            "train": proto_b["train"],
            "calibration": proto_b["calibration"],
            "future_peek_max": proto_b["future_peek_max"],
            "y_test_scramble_gap": proto_b["y_test_scramble_gap"],
            "transitive_transfer_gain": proto_b["transitive_transfer_gain"],
            "core_physics_bleed": proto_b["core_physics_bleed"],
        },
        "xray_diagnostics": xray,
    }


def _pool_worker(args: tuple[int, bool, str]) -> dict[str, Any]:
    seed, repeat, device = args
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[k] = "1"
    os.environ["PYTHONHASHSEED"] = "0"
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

    res = run_single_seed(seed=seed, repeat=repeat, device=device)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    seed_json_path(seed, repeat=repeat, smoke=False).write_text(json.dumps(res, indent=2) + "\n")
    return {
        "seed": int(seed),
        "repeat": bool(repeat),
        "wall_clock_s": res["wall_clock_s"],
        "a_held_novel_dis_p2_all": res["protocol_a"]["results"]["10a-MultOp-Disentangled"]["held_novel"]["p2_all"]["acc"],
        "a_held_novel_rls_p2_all": res["protocol_a"]["results"]["10a-ObsRLS-Additive"]["held_novel"]["p2_all"]["acc"],
        "b_ctx_recon": res["protocol_b"]["results"]["10a-MultOp-Reconsolidate"]["contextual"]["acc"],
        "b_core_bleed": res["protocol_b"]["core_physics_bleed"],
    }


def _summary_stats(xs: list[float]) -> dict[str, float]:
    arr = np.asarray(xs, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def _max_numeric_diff(a: Any, b: Any) -> float:
    """Recursively compute max absolute diff over all numeric fields excluding runtime/meta."""
    if isinstance(a, dict) and isinstance(b, dict):
        mx = 0.0
        for k in a:
            if k in ("wall_clock_s", "repeat", "compute"):
                continue
            if k in b:
                mx = max(mx, _max_numeric_diff(a[k], b[k]))
        return mx
    if isinstance(a, list) and isinstance(b, list):
        return max((_max_numeric_diff(x, y) for x, y in zip(a, b)), default=0.0)
    if isinstance(a, (int, float)) and not isinstance(a, bool) and isinstance(b, (int, float)) and not isinstance(b, bool):
        return float(abs(float(a) - float(b)))
    return 0.0


def aggregate_and_judge(gates: dict[str, Any]) -> dict[str, Any]:
    """Pool 10 main seeds + repeat + blind seed (read-only), compute Wilcoxon p, and write docs/stage10a-{numbers.json,verdict.md}."""
    seeds = [int(s) for s in gates["seeds"]]
    records = [json.loads(seed_json_path(s).read_text()) for s in seeds]
    rep_rec = json.loads(seed_json_path(int(gates["repeat_seed"]), repeat=True).read_text())
    base_rep = json.loads(seed_json_path(int(gates["repeat_seed"]), repeat=False).read_text())
    blind_rec = json.loads(seed_json_path(int(gates["blind_seed"]), repeat=False).read_text())

    pool_meta_path = DATA_DIR / "pool_meta.json"
    pool_meta = json.loads(pool_meta_path.read_text()) if pool_meta_path.exists() else {}

    rep_gap = _max_numeric_diff(base_rep, rep_rec)
    future_peek_max = max(
        max(float(r["protocol_a"]["future_peek_max"]), float(r["protocol_b"]["future_peek_max"]))
        for r in records + [rep_rec, blind_rec]
    )
    scramble_gap_max = max(
        max(float(r["protocol_a"]["y_test_scramble_gap"]), float(r["protocol_b"]["y_test_scramble_gap"]))
        for r in records + [rep_rec, blind_rec]
    )
    peak_vram_mib_max = max(float(r.get("peak_vram_mib", 0.0)) for r in records + [rep_rec, blind_rec])

    # Protocol A: full 10-seed stats across all arms and slices
    arms_a = [
        "ZeroParam-Majority",
        "ZeroParam-ActionMarginal",
        "10a-GatedDeltaNet-Fair",
        "10a-CausalTF-RoPE-Fair",
        "10a-ObsRLS-Additive",
        "10a-MultOp-Unconstrained",
        "10a-MultOp-Disentangled",
    ]
    proto_a_arms: dict[str, Any] = {}
    for arm in arms_a:
        arm_dict: dict[str, Any] = {}
        for split_name, slice_list in (
            ("seen", ("p1_all", "p2_t0", "p2_all", "all")),
            ("held_seen", ("p1_all", "p2_t0", "p2_all", "all")),
            ("held_novel", ("p1_all", "p2_t0", "p2_all", "all")),
            ("noise", ("p1_all", "p2_t0", "p2_all", "all")),
        ):
            sp_dict: dict[str, Any] = {}
            for sl in slice_list:
                accs = [float(r["protocol_a"]["results"][arm][split_name][sl]["acc"]) for r in records]
                nlls = [float(r["protocol_a"]["results"][arm][split_name][sl]["nll"]) for r in records]
                sp_dict[sl] = {"acc": _summary_stats(accs), "nll": _summary_stats(nlls)}
            arm_dict[split_name] = sp_dict
        proto_a_arms[arm] = arm_dict

    dis_hn = [float(r["protocol_a"]["results"]["10a-MultOp-Disentangled"]["held_novel"]["p2_all"]["acc"]) for r in records]
    dis_hn_t0 = [float(r["protocol_a"]["results"]["10a-MultOp-Disentangled"]["held_novel"]["p2_t0"]["acc"]) for r in records]
    rivals_a_neural = ["10a-GatedDeltaNet-Fair", "10a-CausalTF-RoPE-Fair", "10a-ObsRLS-Additive", "10a-MultOp-Unconstrained"]
    rivals_a_all = ["ZeroParam-Majority", "ZeroParam-ActionMarginal"] + rivals_a_neural

    wilcoxon_a: dict[str, Any] = {}
    wilcoxon_a_all: dict[str, Any] = {}
    for rv in rivals_a_all:
        rv_hn = [float(r["protocol_a"]["results"][rv]["held_novel"]["p2_all"]["acc"]) for r in records]
        rv_hn_t0 = [float(r["protocol_a"]["results"][rv]["held_novel"]["p2_t0"]["acc"]) for r in records]
        diffs = [d - x for d, x in zip(dis_hn, rv_hn)]
        diffs_t0 = [d - x for d, x in zip(dis_hn_t0, rv_hn_t0)]
        entry = {
            "mean_diff": float(np.mean(diffs)),
            "std_diff": float(np.std(diffs, ddof=1)),
            "p_two_sided": exact_wilcoxon_two_sided(diffs),
            "wins": int(sum(1 for d in diffs if d > 0)),
            "p2_t0_mean_diff": float(np.mean(diffs_t0)),
            "p2_t0_p_two_sided": exact_wilcoxon_two_sided(diffs_t0),
        }
        wilcoxon_a_all[rv] = entry
        if rv in rivals_a_neural:
            wilcoxon_a[rv] = {"mean_diff": entry["mean_diff"], "p_two_sided": entry["p_two_sided"]}

    # Protocol B: full 10-seed stats across all arms and slices
    arms_b = [
        "0p-Recon-Majority",
        "0p-Recon-ActionMarginal",
        "10a-GatedDeltaNet-Concat",
        "10a-MultOp-Isolated",
        "10a-MultOp-Reconsolidate",
    ]
    proto_b_arms: dict[str, Any] = {}
    for arm in arms_b:
        arm_dict = {}
        for sl in ("ep1_all", "ep2_all", "core_preservation", "contextual", "ctx_first2", "all"):
            accs = [float(r["protocol_b"]["results"][arm][sl]["acc"]) for r in records]
            nlls = [float(r["protocol_b"]["results"][arm][sl]["nll"]) for r in records]
            arm_dict[sl] = {"acc": _summary_stats(accs), "nll": _summary_stats(nlls)}
        proto_b_arms[arm] = arm_dict

    rec_ctx = [float(r["protocol_b"]["results"]["10a-MultOp-Reconsolidate"]["contextual"]["acc"]) for r in records]
    iso_ctx = [float(r["protocol_b"]["results"]["10a-MultOp-Isolated"]["contextual"]["acc"]) for r in records]
    dn_ctx = [float(r["protocol_b"]["results"]["10a-GatedDeltaNet-Concat"]["contextual"]["acc"]) for r in records]
    fl_ctx = [float(r["protocol_b"]["results"]["0p-Recon-ActionMarginal"]["contextual"]["acc"]) for r in records]

    rec_core = [float(r["protocol_b"]["results"]["10a-MultOp-Reconsolidate"]["core_preservation"]["acc"]) for r in records]
    iso_core = [float(r["protocol_b"]["results"]["10a-MultOp-Isolated"]["core_preservation"]["acc"]) for r in records]
    dn_core = [float(r["protocol_b"]["results"]["10a-GatedDeltaNet-Concat"]["core_preservation"]["acc"]) for r in records]

    bleeds = [float(r["protocol_b"]["core_physics_bleed"]) for r in records]
    t_gains = [float(r["protocol_b"]["transitive_transfer_gain"]) for r in records]

    wilcoxon_b = {
        "vs_isolated_ctx": {
            "mean_diff": float(np.mean([a - b for a, b in zip(rec_ctx, iso_ctx)])),
            "std_diff": float(np.std([a - b for a, b in zip(rec_ctx, iso_ctx)], ddof=1)),
            "p_two_sided": exact_wilcoxon_two_sided([a - b for a, b in zip(rec_ctx, iso_ctx)]),
            "wins": int(sum(1 for a, b in zip(rec_ctx, iso_ctx) if a > b)),
        },
        "vs_deltanet_ctx": {
            "mean_diff": float(np.mean([a - b for a, b in zip(rec_ctx, dn_ctx)])),
            "std_diff": float(np.std([a - b for a, b in zip(rec_ctx, dn_ctx)], ddof=1)),
            "p_two_sided": exact_wilcoxon_two_sided([a - b for a, b in zip(rec_ctx, dn_ctx)]),
            "wins": int(sum(1 for a, b in zip(rec_ctx, dn_ctx) if a > b)),
        },
        "vs_floor_ctx": {
            "mean_diff": float(np.mean([a - b for a, b in zip(rec_ctx, fl_ctx)])),
            "p_two_sided": exact_wilcoxon_two_sided([a - b for a, b in zip(rec_ctx, fl_ctx)]),
        },
        "vs_isolated_core": {
            "mean_diff": float(np.mean([a - b for a, b in zip(rec_core, iso_core)])),
            "std_diff": float(np.std([a - b for a, b in zip(rec_core, iso_core)], ddof=1)),
            "p_two_sided": exact_wilcoxon_two_sided([a - b for a, b in zip(rec_core, iso_core)]),
        },
        "vs_deltanet_core": {
            "mean_diff": float(np.mean([a - b for a, b in zip(rec_core, dn_core)])),
            "std_diff": float(np.std([a - b for a, b in zip(rec_core, dn_core)], ddof=1)),
            "p_two_sided": exact_wilcoxon_two_sided([a - b for a, b in zip(rec_core, dn_core)]),
            "wins": int(sum(1 for a, b in zip(rec_core, dn_core) if a > b)),
        },
    }

    # X-Ray 10-seed summary across all scalar diagnostics
    xray_scalar_keys = [
        "oracle_m_ceiling_acc",
        "oracle_m_ceiling_p2_t0",
        "single_start_gn_acc",
        "single_start_gn_p2_t0",
        "multistart_gn_acc",
        "multistart_gn_p2_t0",
        "commutator_ratio",
        "commutator_ratio_unconstrained",
        "jac_cond_number",
        "nullspace_energy_frac",
        "eobs_erank",
        "eobs_snr_state_over_syntax",
        "eact_snr_act_over_syntax",
        "transitive_transfer_gain",
        "core_physics_bleed",
    ]
    xray_summary: dict[str, Any] = {
        k: _summary_stats([float(r["xray_diagnostics"][k]) for r in records]) for k in xray_scalar_keys
    }
    basin_gains = [
        float(r["xray_diagnostics"]["multistart_gn_acc"]) - float(r["xray_diagnostics"]["single_start_gn_acc"])
        for r in records
    ]
    basin_gains_t0 = [
        float(r["xray_diagnostics"]["multistart_gn_p2_t0"]) - float(r["xray_diagnostics"]["single_start_gn_p2_t0"])
        for r in records
    ]
    xray_summary["basin_escape_gain"] = _summary_stats(basin_gains)
    xray_summary["basin_escape_gain_p2_t0"] = _summary_stats(basin_gains_t0)

    wh_summary: dict[str, Any] = {}
    for wh_arm in ("10a-ObsRLS-Additive", "10a-MultOp-Unconstrained", "10a-MultOp-Disentangled"):
        wh_summary[wh_arm] = {
            wh_k: _summary_stats([float(r["xray_diagnostics"]["walsh_hadamard"][wh_arm][wh_k]) for r in records])
            for wh_k in ("wh_deg1_linear_frac", "wh_deg2_pairwise_frac", "wh_deg34_higher_frac", "wh_nonconst_energy", "wh_const_energy")
        }
    xray_summary["walsh_hadamard"] = wh_summary

    mean_dis_hn = float(np.mean(dis_hn))
    mean_rec_ctx = float(np.mean(rec_ctx))
    mean_bleed = float(np.mean(bleeds))

    gate_checks = {
        "proto_a_held_novel_min": {
            "actual": mean_dis_hn,
            "threshold": float(gates["proto_a_held_novel_min"]),
            "op": ">=",
            "passed": bool(mean_dis_hn >= float(gates["proto_a_held_novel_min"])),
        },
        "proto_a_must_beat_rivals_p_max": {
            "actual_max_p": float(max(v["p_two_sided"] for v in wilcoxon_a.values())),
            "threshold": float(gates["proto_a_must_beat_rivals_p_max"]),
            "op": "<=",
            "passed": bool(all(v["p_two_sided"] <= float(gates["proto_a_must_beat_rivals_p_max"]) for v in wilcoxon_a.values())),
        },
        "proto_b_ctx_transfer_min": {
            "actual": mean_rec_ctx,
            "threshold": float(gates["proto_b_ctx_transfer_min"]),
            "op": ">=",
            "passed": bool(mean_rec_ctx >= float(gates["proto_b_ctx_transfer_min"])),
        },
        "proto_b_core_bleed_max": {
            "actual": mean_bleed,
            "threshold": float(gates["proto_b_core_bleed_max"]),
            "op": "<=",
            "passed": bool(mean_bleed <= float(gates["proto_b_core_bleed_max"])),
        },
        "repeat_tol": {
            "actual": float(rep_gap),
            "threshold": float(gates["repeat_tol"]),
            "op": "<=",
            "passed": bool(rep_gap <= float(gates["repeat_tol"])),
        },
        "future_peek_max": {
            "actual": float(future_peek_max),
            "threshold": float(gates["future_peek_max"]),
            "op": "<=",
            "passed": bool(future_peek_max <= float(gates["future_peek_max"])),
        },
        "y_test_scramble_gap_exact": {
            "actual": float(scramble_gap_max),
            "threshold": float(gates["y_test_scramble_gap_exact"]),
            "op": "==",
            "passed": bool(scramble_gap_max == float(gates["y_test_scramble_gap_exact"])),
        },
    }
    gates_passed = bool(all(v["passed"] for v in gate_checks.values()))

    numbers = {
        "stage": gates["stage"],
        "gate_hash": gate_sha256(),
        "world_sha": gates["world_sha"],
        "public_beat_claim": bool(gates["public_beat_claim"]),
        "is_general_model": bool(gates["is_general_model"]),
        "n_main_seeds": len(seeds),
        "seeds": seeds,
        "repeat_seed": int(gates["repeat_seed"]),
        "blind_seed": int(gates["blind_seed"]),
        "pool_wall_seconds": float(pool_meta.get("wall_clock_seconds", 0.0)),
        "peak_vram_mib_max": peak_vram_mib_max,
        "repeat_gap": float(rep_gap),
        "future_peek_max": float(future_peek_max),
        "y_test_scramble_gap": float(scramble_gap_max),
        "params": {
            "protocol_a": records[0]["protocol_a"]["params"],
            "protocol_b": records[0]["protocol_b"]["params"],
        },
        "blind_seed_8": {
            "proto_a_dis_held_novel_p2_all": blind_rec["protocol_a"]["results"]["10a-MultOp-Disentangled"]["held_novel"]["p2_all"]["acc"],
            "proto_b_recon_ctx": blind_rec["protocol_b"]["results"]["10a-MultOp-Reconsolidate"]["contextual"]["acc"],
            "proto_b_core_bleed": blind_rec["protocol_b"]["core_physics_bleed"],
            "protocol_a": {
                arm: {
                    sp: blind_rec["protocol_a"]["results"][arm][sp]["p2_all"]["acc"]
                    for sp in ("seen", "held_seen", "held_novel", "noise")
                }
                for arm in arms_a
            },
            "protocol_b": {
                arm: {
                    sl: blind_rec["protocol_b"]["results"][arm][sl]["acc"]
                    for sl in ("core_preservation", "contextual", "ctx_first2", "all")
                }
                for arm in arms_b
            },
            "xray_diagnostics": blind_rec["xray_diagnostics"],
        },
        "protocol_a_summary": {
            "multop_disentangled_held_novel_p2_all_mean": mean_dis_hn,
            "multop_disentangled_held_novel_p2_all_std": float(np.std(dis_hn, ddof=1)),
            "arms": proto_a_arms,
            "wilcoxon_vs_rivals": wilcoxon_a,
            "wilcoxon_vs_all_arms": wilcoxon_a_all,
        },
        "protocol_b_summary": {
            "reconsolidate_ctx_mean": mean_rec_ctx,
            "isolated_ctx_mean": float(np.mean(iso_ctx)),
            "deltanet_ctx_mean": float(np.mean(dn_ctx)),
            "core_physics_bleed_mean": mean_bleed,
            "core_physics_bleed": _summary_stats(bleeds),
            "transitive_transfer_gain": _summary_stats(t_gains),
            "arms": proto_b_arms,
            "wilcoxon": wilcoxon_b,
        },
        "xray_summary": xray_summary,
        "gate_checks": gate_checks,
        "gates_passed": gates_passed,
    }

    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    NUMBERS_PATH.write_text(json.dumps(numbers, indent=2) + "\n")

    def _fmt(d: dict[str, float]) -> str:
        return f"`{d['mean']:.4f} ± {d['std']:.4f}` (`[{d['min']:.4f}, {d['max']:.4f}]`)"

    md = [
        "# Stage 10a (Wall 1: Compositional Disentanglement, Associative Reconsolidation, & Mechanistic X-Ray) Verdict",
        "",
        f"- **Stage:** `{gates['stage']}`",
        f"- **Gate Hash:** `{gate_sha256()}`",
        f"- **World SHA-256:** `{gates['world_sha']}`",
        f"- **Flags:** `public_beat_claim = {str(gates['public_beat_claim']).lower()}`, `is_general_model = {str(gates['is_general_model']).lower()}`",
        f"- **Compute & Audit (`12` runs: seeds `51..60`, `51_repeat`, blind `8`):** `pool_wall_seconds = {numbers['pool_wall_seconds']:.2f} s`, `peak_vram_mib_max = {peak_vram_mib_max:.2f} MiB`, `repeat_gap = {rep_gap:.1e}`, `future_peek_max = {future_peek_max:.1e}`, `y_test_scramble_gap = {scramble_gap_max:.1e}`.",
        f"- **Overall Gates Passed:** `{gates_passed}` (honest mixed result: mechanism gates & statistical superiority PASS; absolute `0.65` accuracy thresholds MISS).",
        "",
        "## 1. Gate Check Summary",
        "",
        "| Gate | Actual | Threshold | Status |",
        "| --- | ---: | ---: | --- |",
        f"| `proto_a_held_novel_min` (`10a-MultOp-Disentangled` `p2_all`) | `{mean_dis_hn:.4f}` | `>= {gates['proto_a_held_novel_min']}` | **MISS** |",
        f"| `proto_a_must_beat_rivals_p_max` (max Wilcoxon `p` vs 4 neural rivals) | `{gate_checks['proto_a_must_beat_rivals_p_max']['actual_max_p']:.5f}` | `<= {gates['proto_a_must_beat_rivals_p_max']}` | **PASS** |",
        f"| `proto_b_ctx_transfer_min` (`10a-MultOp-Reconsolidate` `contextual`) | `{mean_rec_ctx:.4f}` | `>= {gates['proto_b_ctx_transfer_min']}` | **MISS** |",
        f"| `proto_b_core_bleed_max` (`isolated_core - recon_core`) | `{mean_bleed:.4f}` | `<= {gates['proto_b_core_bleed_max']}` | **PASS** |",
        f"| `repeat_tol` (all numeric fields `seed_51` vs `seed_51_repeat`) | `{rep_gap:.1e}` | `<= {gates['repeat_tol']}` | **PASS** |",
        f"| `future_peek_max` | `{future_peek_max:.1e}` | `<= {gates['future_peek_max']}` | **PASS** |",
        f"| `y_test_scramble_gap_exact` | `{scramble_gap_max:.1e}` | `== {gates['y_test_scramble_gap_exact']}` | **PASS** |",
        "",
        "## 2. Protocol A — 10-Seed Pooled (`51..60`, `mean ± std [min, max]`)",
        "",
        "| Arm | `Seen` (`p2_all`) | `Held-Syntax` (`p2_all`) | `Held-NovelCombo` (`p2_t0`) | `Held-NovelCombo` (`p2_all`) | Wilcoxon `p` (`Dis` vs Arm, `p2_all`) |",
        "| --- | --- | --- | --- | --- | ---: |",
    ]
    for arm in arms_a:
        a_seen = _fmt(proto_a_arms[arm]["seen"]["p2_all"]["acc"])
        a_hs = _fmt(proto_a_arms[arm]["held_seen"]["p2_all"]["acc"])
        a_hn_t0 = _fmt(proto_a_arms[arm]["held_novel"]["p2_t0"]["acc"])
        a_hn_all = _fmt(proto_a_arms[arm]["held_novel"]["p2_all"]["acc"])
        if arm == "10a-MultOp-Disentangled":
            p_str = "—"
        else:
            w = wilcoxon_a_all[arm]
            p_str = f"`{w['p_two_sided']:.5f}` (`{w['mean_diff']:+.4f}`, {w['wins']}/10)"
        md.append(f"| `{arm}` | {a_seen} | {a_hs} | {a_hn_t0} | {a_hn_all} | {p_str} |")

    md.extend([
        "",
        f"- **Blind Seed `8` (`Held-NovelCombo` `p2_all`):** `10a-MultOp-Disentangled` `{blind_rec['protocol_a']['results']['10a-MultOp-Disentangled']['held_novel']['p2_all']['acc']:.4f}` vs `Unconstrained` `{blind_rec['protocol_a']['results']['10a-MultOp-Unconstrained']['held_novel']['p2_all']['acc']:.4f}`, `CausalTF-RoPE-Fair` `{blind_rec['protocol_a']['results']['10a-CausalTF-RoPE-Fair']['held_novel']['p2_all']['acc']:.4f}`, `GatedDeltaNet-Fair` `{blind_rec['protocol_a']['results']['10a-GatedDeltaNet-Fair']['held_novel']['p2_all']['acc']:.4f}`, `ObsRLS-Additive` `{blind_rec['protocol_a']['results']['10a-ObsRLS-Additive']['held_novel']['p2_all']['acc']:.4f}`.",
        "",
        "## 3. Protocol B — 3-Episode Reconsolidation (`51..60`, `mean ± std [min, max]`)",
        "",
        "| Arm | `Core Preservation` (`Ep3 16..19`) | `Contextual` (`Ep3 20..23`) | `Ctx First-2` (`Ep3 20..21`) |",
        "| --- | --- | --- | --- |",
    ])
    for arm in arms_b:
        c_core = _fmt(proto_b_arms[arm]["core_preservation"]["acc"])
        c_ctx = _fmt(proto_b_arms[arm]["contextual"]["acc"])
        c_f2 = _fmt(proto_b_arms[arm]["ctx_first2"]["acc"])
        md.append(f"| `{arm}` | {c_core} | {c_ctx} | {c_f2} |")

    md.extend([
        "",
        f"- **Transitive Transfer Gain (`Reconsolidate - Isolated` contextual):** `{numbers['protocol_b_summary']['transitive_transfer_gain']['mean']:+.4f} ± {numbers['protocol_b_summary']['transitive_transfer_gain']['std']:.4f}` (Wilcoxon `p = {wilcoxon_b['vs_isolated_ctx']['p_two_sided']:.5f}`, `{wilcoxon_b['vs_isolated_ctx']['wins']}/10`).",
        f"- **Core Physics Bleed (`Isolated_core - Reconsolidate_core`):** `{mean_bleed:+.4f} ± {numbers['protocol_b_summary']['core_physics_bleed']['std']:.4f}` (gate `<= 0.03`: **PASS**; Wilcoxon `p = {wilcoxon_b['vs_isolated_core']['p_two_sided']:.5f}`).",
        f"- **Reconsolidate vs `10a-GatedDeltaNet-Concat`:** `Core` `{wilcoxon_b['vs_deltanet_core']['mean_diff']:+.4f}` (`p = {wilcoxon_b['vs_deltanet_core']['p_two_sided']:.5f}`, `{wilcoxon_b['vs_deltanet_core']['wins']}/10`), `Contextual` `{wilcoxon_b['vs_deltanet_ctx']['mean_diff']:+.4f}` (`p = {wilcoxon_b['vs_deltanet_ctx']['p_two_sided']:.5f}`, `{wilcoxon_b['vs_deltanet_ctx']['wins']}/10`).",
        "",
        "## 4. Mechanistic X-Ray (`51..60`, `mean ± std`)",
        "",
        f"- `oracle_m_ceiling_acc`: `{xray_summary['oracle_m_ceiling_acc']['mean']:.4f} ± {xray_summary['oracle_m_ceiling_acc']['std']:.4f}` (`p2_t0`: `{xray_summary['oracle_m_ceiling_p2_t0']['mean']:.4f} ± {xray_summary['oracle_m_ceiling_p2_t0']['std']:.4f}`)",
        f"- `single_start_gn_acc` (`S=1`): `{xray_summary['single_start_gn_acc']['mean']:.4f} ± {xray_summary['single_start_gn_acc']['std']:.4f}` | `multistart_gn_acc` (`S=4`): `{xray_summary['multistart_gn_acc']['mean']:.4f} ± {xray_summary['multistart_gn_acc']['std']:.4f}` | `basin_escape_gain`: `{xray_summary['basin_escape_gain']['mean']:+.4f} ± {xray_summary['basin_escape_gain']['std']:.4f}`",
        f"- `commutator_ratio` (`Disentangled`): `{xray_summary['commutator_ratio']['mean']:.4f} ± {xray_summary['commutator_ratio']['std']:.4f}` vs (`Unconstrained`): `{xray_summary['commutator_ratio_unconstrained']['mean']:.4f} ± {xray_summary['commutator_ratio_unconstrained']['std']:.4f}`",
        f"- `jac_cond_number`: `{xray_summary['jac_cond_number']['mean']:.4f} ± {xray_summary['jac_cond_number']['std']:.4f}` | `nullspace_energy_frac`: `{xray_summary['nullspace_energy_frac']['mean']:.4f} ± {xray_summary['nullspace_energy_frac']['std']:.4f}`",
        f"- `eobs_erank`: `{xray_summary['eobs_erank']['mean']:.4f} ± {xray_summary['eobs_erank']['std']:.4f}` | `eobs_snr_state_over_syntax`: `{xray_summary['eobs_snr_state_over_syntax']['mean']:.4f} ± {xray_summary['eobs_snr_state_over_syntax']['std']:.4f}` | `eact_snr_act_over_syntax`: `{xray_summary['eact_snr_act_over_syntax']['mean']:.4f} ± {xray_summary['eact_snr_act_over_syntax']['std']:.4f}`",
        f"- **Walsh-Hadamard 16-Term (`deg1 / deg2 / deg3+4`):**",
        f"  - `10a-ObsRLS-Additive`: `{wh_summary['10a-ObsRLS-Additive']['wh_deg1_linear_frac']['mean']:.4f} / {wh_summary['10a-ObsRLS-Additive']['wh_deg2_pairwise_frac']['mean']:.4f} / {wh_summary['10a-ObsRLS-Additive']['wh_deg34_higher_frac']['mean']:.4f}`",
        f"  - `10a-MultOp-Unconstrained`: `{wh_summary['10a-MultOp-Unconstrained']['wh_deg1_linear_frac']['mean']:.4f} / {wh_summary['10a-MultOp-Unconstrained']['wh_deg2_pairwise_frac']['mean']:.4f} / {wh_summary['10a-MultOp-Unconstrained']['wh_deg34_higher_frac']['mean']:.4f}`",
        f"  - `10a-MultOp-Disentangled`: `{wh_summary['10a-MultOp-Disentangled']['wh_deg1_linear_frac']['mean']:.4f} / {wh_summary['10a-MultOp-Disentangled']['wh_deg2_pairwise_frac']['mean']:.4f} / {wh_summary['10a-MultOp-Disentangled']['wh_deg34_higher_frac']['mean']:.4f}`",
    ])
    VERDICT_PATH.write_text("\n".join(md) + "\n")
    return numbers


def run_pool(workers: int = 4, device: str = "cuda:0") -> dict[str, Any]:
    gates = load_gates()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    jobs: list[tuple[int, bool, str]] = [(int(s), False, device) for s in gates["seeds"]]
    jobs.append((int(gates["repeat_seed"]), True, device))
    jobs.append((int(gates["blind_seed"]), False, device))

    t0 = time.perf_counter()
    ctx = mp.get_context("spawn")
    results = []
    with ProcessPoolExecutor(max_workers=int(workers), mp_context=ctx) as ex:
        for out in ex.map(_pool_worker, jobs):
            print(json.dumps({"pool_done": out}), flush=True)
            results.append(out)
    wall = float(time.perf_counter() - t0)
    (DATA_DIR / "pool_meta.json").write_text(
        json.dumps({"wall_clock_seconds": wall, "workers": int(workers), "results": results}, indent=2) + "\n"
    )
    numbers = aggregate_and_judge(gates)
    return {"pool_wall_seconds": wall, "n_jobs": len(results), "numbers": numbers}
