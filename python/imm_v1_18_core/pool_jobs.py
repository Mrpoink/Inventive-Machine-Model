"""Pool jobs, Val-only I* selection, Do-No-Harm judge, & read-only aggregation for Stage 1.18."""

from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from imm_v1_11_1_stress.stats_utils import exact_wilcoxon_two_sided
from imm_v1_18_core.models_1_18 import ARMS_1_18
from imm_v1_18_core.runner_1_18 import HORIZON_ARMS_1_18, run_seed_1_18_core

GATES_PATH = Path(__file__).resolve().parent / "gates.json"
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "public" / "data" / "v1_18_core"
DOCS_DIR = REPO_ROOT / "docs"
NUMBERS_PATH = DOCS_DIR / "v1.18-core-numbers.json"
VERDICT_PATH = DOCS_DIR / "v1.18-core-verdict.md"

_REPEAT_IGNORE_KEYS = frozenset({
    "samples_ms",
    "min_ms",
    "median_ms",
    "mean_ms",
    "std_ms",
    "ms_per_step",
    "ms_per_query",
    "by_split_ms",
    "by_split_vram_mib",
    "cuda_min_ms",
    "eager_min_ms",
    "total_s1_s4_ms",
    "wall_clock_s",
    "peak_vram_mib",
    "vram_ratio_vs_ctf",
    "ckpt_path",
    "v112_ckpt_path",
    "v114_ckpt_path",
    "v117_ckpt_path",
    "v118_ckpt_path",
    "v119_ckpt_path",
    "repeat",
    "compute",
    "speedup_vs_eager",
    "speedup_vs_gdn",
    "ratio_vs_ctf",
    "s_per_iter",
    "steps_per_s",
})


def load_gates() -> dict[str, Any]:
    return json.loads(GATES_PATH.read_text())


def gate_sha256() -> str:
    return hashlib.sha256(GATES_PATH.read_bytes()).hexdigest()


def seed_json_path(seed: int, phase_tag: str = "core", repeat: bool = False, smoke: bool = False) -> Path:
    if smoke:
        return DATA_DIR / f"seed_{seed}_{phase_tag}_smoke.json"
    if repeat:
        return DATA_DIR / f"seed_{seed}_{phase_tag}_repeat.json"
    return DATA_DIR / f"seed_{seed}_{phase_tag}.json"


def _max_json_diff(a: Any, b: Any, path: str = "") -> tuple[float, str]:
    if isinstance(a, dict) and isinstance(b, dict):
        ka = {k for k in a if k not in _REPEAT_IGNORE_KEYS}
        kb = {k for k in b if k not in _REPEAT_IGNORE_KEYS}
        if ka != kb:
            missing = sorted(ka ^ kb)
            return float("inf"), f"{path}.{missing[0]}"
        mx, mp_str = 0.0, ""
        for k in sorted(ka):
            d, p = _max_json_diff(a[k], b[k], f"{path}.{k}")
            if d > mx:
                mx, mp_str = d, p
        return mx, mp_str
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return float("inf"), path
        mx, mp_str = 0.0, ""
        for idx, (va, vb) in enumerate(zip(a, b)):
            d, p = _max_json_diff(va, vb, f"{path}[{idx}]")
            if d > mx:
                mx, mp_str = d, p
        return mx, mp_str
    if isinstance(a, bool) or isinstance(b, bool) or a is None or b is None or isinstance(a, str) or isinstance(b, str):
        if a != b or type(a) is not type(b):
            return float("inf"), path
        return 0.0, ""
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)), path
    return float("inf"), path


def _slice_extract(test_sl: dict[str, Any]) -> dict[str, float]:
    return {
        "S1_all": float(test_sl["S1"]["all"]["acc"]),
        "S1_post_flip": float(test_sl["S1"]["post_flip"]["acc"]),
        "S1_it_probe": float(test_sl["S1"]["it_probe"]["acc"]),
        "S2_all": float(test_sl["S2"]["all"]["acc"]),
        "S2_abelian": float(test_sl["S2"]["abelian"]["acc"]),
        "S2_swap_shift": float(test_sl["S2"]["swap_shift"]["acc"]),
        "S2_irrev": float(test_sl["S2"]["irreversible"]["acc"]),
        "S3_ctx": float(test_sl["S3"]["contextual"]["acc"]),
        "S3_hop8": float(test_sl["S3"]["hop8_core"]["acc"]),
        "S4_query": float(test_sl["S4"]["pytrace_query"]["acc"]),
    }


def _pool_worker(args: tuple[int, str, bool, str]) -> dict[str, Any]:
    seed, phase, repeat, device = args
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[k] = "1"
    os.environ["PYTHONHASHSEED"] = "0"
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    os.environ["TRITON_DEFAULT_FP_FUSION"] = "1"

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    out_summary: dict[str, Any] = {"seed": int(seed), "phase": phase, "repeat": bool(repeat)}

    if phase in ("core", "all"):
        res_core = run_seed_1_18_core(seed=seed, repeat=repeat, device=device)
        seed_json_path(seed, "core", repeat=repeat, smoke=False).write_text(
            json.dumps(res_core, indent=2, allow_nan=False) + "\n"
        )
        out_summary["core_wall_s"] = res_core["wall_clock_s"]
        out_summary["winner"] = res_core["seed_val_winner"]

    if phase in ("cuda", "all"):
        from imm_v1_18_core.bench_cuda_1_18_3 import run_cuda_bench_seed_1_18

        res_cuda = run_cuda_bench_seed_1_18(seed=seed, repeat=repeat, gates=load_gates(), device_str=device)
        seed_json_path(seed, "cuda", repeat=repeat, smoke=False).write_text(
            json.dumps(res_cuda, indent=2, allow_nan=False) + "\n"
        )
        out_summary["cuda_wall_s"] = res_cuda.get("wall_clock_s", 0.0)

    return out_summary


def run_smoke(phase: str = "core", device: str = "cuda:0") -> dict[str, Any]:
    """Run ONLY single smoke seed (209)."""
    gates = load_gates()
    smoke_seed = int(gates["smoke_seed"])
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    out: dict[str, Any] = {}
    if phase in ("core", "all"):
        res_c = run_seed_1_18_core(seed=smoke_seed, repeat=False, device=device)
        seed_json_path(smoke_seed, "core", repeat=False, smoke=True).write_text(
            json.dumps(res_c, indent=2, allow_nan=False) + "\n"
        )
        out["core"] = res_c
    if phase in ("cuda", "all"):
        from imm_v1_18_core.bench_cuda_1_18_3 import run_cuda_bench_seed_1_18

        res_k = run_cuda_bench_seed_1_18(seed=smoke_seed, repeat=False, gates=gates, device_str=device)
        seed_json_path(smoke_seed, "cuda", repeat=False, smoke=True).write_text(
            json.dumps(res_k, indent=2, allow_nan=False) + "\n"
        )
        out["cuda"] = res_k
    return out


def run_pool(
    phase: str = "core",
    seeds: list[int] | None = None,
    include_repeat: bool = False,
    workers: int = 1,
    device: str = "cuda:0",
) -> list[dict[str, Any]]:
    """Run spawned multi-seed pool across core/cuda phases."""
    gates = load_gates()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if seeds is None:
        jobs: list[tuple[int, str, bool, str]] = [(int(s), phase, False, device) for s in gates["seeds"]]
        if include_repeat:
            jobs.append((int(gates["repeat_seed"]), phase, True, device))
        jobs.append((int(gates["blind_seed"]), phase, False, device))
    else:
        jobs = [(int(s), phase, False, device) for s in seeds]

    if int(workers) <= 1:
        return [_pool_worker(j) for j in jobs]

    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=int(workers), mp_context=ctx) as ex:
        return list(ex.map(_pool_worker, jobs))


def aggregate_and_judge(gates: dict[str, Any] | None = None) -> dict[str, Any]:
    """Read-only aggregation over locked seed JSONs with strict Val-only I* selection & ddof=1 std."""
    if gates is None:
        gates = load_gates()
    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    main_seeds = [int(s) for s in gates["seeds"]]
    rep_seed = int(gates["repeat_seed"])
    blind_seed = int(gates["blind_seed"])

    core_main = [json.loads(seed_json_path(s, "core").read_text()) for s in main_seeds]
    core_rep = json.loads(seed_json_path(rep_seed, "core", repeat=True).read_text())
    core_blind = json.loads(seed_json_path(blind_seed, "core").read_text())
    core_orig_rep = next(r for r in core_main if int(r["seed"]) == rep_seed)
    repeat_gap, repeat_path = _max_json_diff(core_orig_rep, core_rep)

    arm_summary: dict[str, Any] = {}
    for arm in ARMS_1_18:
        val_cs = [float(r["stage_1_18_1"][arm]["val_composite"]) for r in core_main]
        tst_cs = [float(r["stage_1_18_1"][arm]["test_composite"]) for r in core_main]
        sl_dicts = [_slice_extract(r["stage_1_18_1"][arm]["test_slices"]) for r in core_main]
        sl_means = {k: float(np.mean([d[k] for d in sl_dicts])) for k in sl_dicts[0]}
        sl_stds = {k: float(np.std([d[k] for d in sl_dicts], ddof=1)) for k in sl_dicts[0]}
        arm_summary[arm] = {
            "val_composite_mean": float(np.mean(val_cs)),
            "val_composite_std": float(np.std(val_cs, ddof=1)),
            "test_composite_mean": float(np.mean(tst_cs)),
            "test_composite_std": float(np.std(tst_cs, ddof=1)),
            "test_slices_mean": sl_means,
            "test_slices_std": sl_stds,
            "post_flip_recovery_mean": float(
                np.mean([r["stage_1_18_1"][arm]["xray"]["post_flip_recovery_steps"] for r in core_main])
            ),
            "min_eig_lam_eff_min": float(
                np.min([r["stage_1_18_1"][arm]["xray"]["min_eig_lam_eff"] for r in core_main])
            ),
            "s3_min_eig_lam_eff_min": float(
                np.min([r["stage_1_18_1"][arm]["xray"]["s3_min_eig_lam_eff"] for r in core_main])
            ),
        }

    # Strict Val-only selection over I0..I4
    i_star = max(ARMS_1_18, key=lambda a: arm_summary[a]["val_composite_mean"])
    i0_test = np.array([float(r["stage_1_18_1"]["I0"]["test_composite"]) for r in core_main], dtype=np.float64)
    i1_test = np.array([float(r["stage_1_18_1"]["I1"]["test_composite"]) for r in core_main], dtype=np.float64)
    is_test = np.array([float(r["stage_1_18_1"][i_star]["test_composite"]) for r in core_main], dtype=np.float64)
    diffs_vs_i0 = (is_test - i0_test).tolist()
    diffs_vs_i1 = (is_test - i1_test).tolist()
    wilcoxon_p_vs_i0 = float(exact_wilcoxon_two_sided(is_test - i0_test)) if i_star != "I0" else 1.0
    wilcoxon_p_vs_i1 = float(exact_wilcoxon_two_sided(is_test - i1_test)) if i_star != "I1" else 1.0

    slice_diffs_vs_i0 = {
        k: float(arm_summary[i_star]["test_slices_mean"][k] - arm_summary["I0"]["test_slices_mean"][k])
        for k in arm_summary["I0"]["test_slices_mean"]
    }
    min_slice_diff_vs_i0 = float(min(slice_diffs_vs_i0.values()))
    min_slice_diff_4slice_vs_i0 = float(min(slice_diffs_vs_i0[k] for k in ("S1_all", "S2_all", "S3_ctx", "S4_query")))

    slice_diffs_vs_i1 = {
        k: float(arm_summary[i_star]["test_slices_mean"][k] - arm_summary["I1"]["test_slices_mean"][k])
        for k in arm_summary["I1"]["test_slices_mean"]
    }
    min_slice_diff_vs_i1 = float(min(slice_diffs_vs_i1.values()))
    min_slice_diff_4slice_vs_i1 = float(min(slice_diffs_vs_i1[k] for k in ("S1_all", "S2_all", "S3_ctx", "S4_query")))

    floor_slices = [
        {
            k: max(
                _slice_extract(r["baselines_ref"]["0p-Majority"]["slices"])[k],
                _slice_extract(r["baselines_ref"]["0p-ActionMarginal"]["slices"])[k],
            )
            for k in slice_diffs_vs_i0
        }
        for r in core_main
    ]
    bayes_slices = [_slice_extract(r["baselines_ref"]["Bayes-Oracle"]["slices"]) for r in core_main]
    headroom_captured: dict[str, Any] = {}
    for k in slice_diffs_vs_i0:
        f_m = float(np.mean([d[k] for d in floor_slices]))
        b_m = float(np.mean([d[k] for d in bayes_slices]))
        denom = max(b_m - f_m, 1e-6)
        headroom_captured[k] = {
            "0p_floor": f_m,
            "Bayes_Oracle": b_m,
            **{
                f"{arm}_pct": float(100.0 * (arm_summary[arm]["test_slices_mean"][k] - f_m) / denom)
                for arm in ARMS_1_18
            },
        }

    # Aggregate 1.18:2 (2C, 2A, 2B) across main_seeds
    l_sweep_summary: dict[str, dict[str, float]] = {}
    for l_sil in [str(int(l)) for l in gates.get("l_silent_sweep", [1, 2, 4, 8, 12, 24])]:
        keys_l = list(core_main[0]["stage_1_18_2"]["l_silent_sweep"][l_sil].keys())
        l_sweep_summary[l_sil] = {
            k: float(np.mean([r["stage_1_18_2"]["l_silent_sweep"][l_sil][k] for r in core_main]))
            for k in keys_l
        }

    t2a_summary: dict[str, Any] = {}
    all_2ab_keys = list(HORIZON_ARMS_1_18) + [
        "0p-Majority",
        "0p-ActionMarginal",
        "Bayes-Oracle",
        "GatedDeltaNet-Fair",
        "CausalTF-RoPE-Fair",
    ]
    for t_s in [str(int(t)) for t in gates.get("t_sweep", [32, 128, 512, 2048])]:
        row_t: dict[str, Any] = {}
        for arm_key in all_2ab_keys:
            vals_all = [
                float(r["stage_1_18_2"]["audit_2A_stream_length"][t_s]["arms"][arm_key]["all_acc"])
                for r in core_main
                if arm_key in r["stage_1_18_2"]["audit_2A_stream_length"][t_s]["arms"]
            ]
            vals_fq = [
                float(r["stage_1_18_2"]["audit_2A_stream_length"][t_s]["arms"][arm_key]["final_quarter_acc"])
                for r in core_main
                if arm_key in r["stage_1_18_2"]["audit_2A_stream_length"][t_s]["arms"]
            ]
            if vals_all:
                row_t[arm_key] = {"all_acc": float(np.mean(vals_all)), "final_quarter_acc": float(np.mean(vals_fq))}
        t2a_summary[t_s] = row_t

    h2b_summary: dict[str, Any] = {}
    for h_s in [str(int(h)) for h in gates.get("h_sweep", [4, 8, 16, 32])]:
        row_h: dict[str, Any] = {}
        for arm_key in all_2ab_keys:
            vals_all = [
                float(r["stage_1_18_2"]["audit_2B_hops"][h_s]["arms"][arm_key]["all_acc"])
                for r in core_main
                if arm_key in r["stage_1_18_2"]["audit_2B_hops"][h_s]["arms"]
            ]
            vals_ctx = [
                float(r["stage_1_18_2"]["audit_2B_hops"][h_s]["arms"][arm_key]["ctx_acc"])
                for r in core_main
                if arm_key in r["stage_1_18_2"]["audit_2B_hops"][h_s]["arms"]
            ]
            if vals_all:
                row_h[arm_key] = {"all_acc": float(np.mean(vals_all)), "ctx_acc": float(np.mean(vals_ctx))}
        h2b_summary[h_s] = row_h

    horizon_summary = {
        "l_silent_sweep": l_sweep_summary,
        "audit_2A_summary": t2a_summary,
        "audit_2B_summary": h2b_summary,
    }

    cuda_summary: dict[str, Any] | None = None
    if all(seed_json_path(s, "cuda").exists() for s in main_seeds):
        cuda_main = [json.loads(seed_json_path(s, "cuda").read_text()) for s in main_seeds]
        cuda_rep_p = seed_json_path(rep_seed, "cuda", repeat=True)
        cuda_rep_gap = 0.0
        cuda_rep_path = ""
        if cuda_rep_p.exists():
            cuda_rep = json.loads(cuda_rep_p.read_text())
            cuda_orig = next(r for r in cuda_main if int(r["seed"]) == rep_seed)
            cuda_rep_gap, cuda_rep_path = _max_json_diff(cuda_orig, cuda_rep)
        cuda_summary = {
            "n_seeds": len(cuda_main),
            "cuda_repeat_gap": float(cuda_rep_gap),
            "cuda_repeat_worst_path": cuda_rep_path,
            "seed_results": cuda_main,
        }

    promote_ok = (
        i_star != "I0"
        and float(np.mean(diffs_vs_i0)) > 0.0
        and wilcoxon_p_vs_i0 <= float(gates["promote_p_max"])
        and min_slice_diff_4slice_vs_i0 >= float(gates["promote_min_slice_diff"])
        and repeat_gap <= float(gates["repeat_tol"])
    )
    decision = f"PROMOTE_{i_star}" if promote_ok else "KEEP_H0_CONTROL"

    out_numbers = {
        "stage": gates["stage"],
        "gate_hash": gate_sha256(),
        "public_beat_claim": False,
        "is_general_model": False,
        "repeat_gap": float(repeat_gap),
        "repeat_worst_path": repeat_path,
        "val_selected_i_star": i_star,
        "arm_summary": arm_summary,
        "headroom_captured_pct": headroom_captured,
        "horizon_summary": horizon_summary,
        "cuda_summary": cuda_summary,
        "promotion_gate": {
            "decision": decision,
            "i_star": i_star,
            "mean_test_diff_vs_i0": float(np.mean(diffs_vs_i0)),
            "wilcoxon_p_vs_i0": wilcoxon_p_vs_i0,
            "min_slice_diff": min_slice_diff_vs_i0,
            "min_slice_diff_4slice": min_slice_diff_4slice_vs_i0,
            "slice_diffs_vs_i0": slice_diffs_vs_i0,
            "mean_test_diff_vs_i1": float(np.mean(diffs_vs_i1)),
            "wilcoxon_p_vs_i1": wilcoxon_p_vs_i1,
            "min_slice_diff_vs_i1": min_slice_diff_vs_i1,
            "min_slice_diff_4slice_vs_i1": min_slice_diff_4slice_vs_i1,
            "slice_diffs_vs_i1": slice_diffs_vs_i1,
            "blind_seed_diff_vs_i0": float(
                core_blind["stage_1_18_1"][i_star]["test_composite"]
                - core_blind["stage_1_18_1"]["I0"]["test_composite"]
            ),
            "blind_seed_diff_vs_i1": float(
                core_blind["stage_1_18_1"][i_star]["test_composite"]
                - core_blind["stage_1_18_1"]["I1"]["test_composite"]
            ),
        },
    }
    NUMBERS_PATH.write_text(json.dumps(out_numbers, indent=2, allow_nan=False) + "\n")

    lines = [
        "# Stage 1.18 Core Verdict",
        f"- Decision: **{decision}** (`I* = {i_star}` selected strictly on `Val`)",
        f"- Mean Held-Test Diff vs `I0` (T4+N7 Incumbent): `{np.mean(diffs_vs_i0):+.4f}` (`p = {wilcoxon_p_vs_i0:.6g}`, `min_slice_diff_4slice = {min_slice_diff_4slice_vs_i0:+.4f}`)",
        f"- Mean Held-Test Diff vs `I1` (H5 Ref): `{np.mean(diffs_vs_i1):+.4f}` (`p = {wilcoxon_p_vs_i1:.6g}`, `min_slice_diff_4slice = {min_slice_diff_4slice_vs_i1:+.4f}`)",
        f"- Blind seed (`seed={blind_seed}`) diff vs `I0`: `{out_numbers['promotion_gate']['blind_seed_diff_vs_i0']:+.4f}` (`vs I1`: `{out_numbers['promotion_gate']['blind_seed_diff_vs_i1']:+.4f}`)",
        f"- Repeat determinism gap (`seed={rep_seed}`): `{repeat_gap:.2e}`",
        "",
        "| Arm | Val Composite | Test Composite | S1_post_flip | S2_swap | S3_ctx | S4_query | MinEigEff |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm in ARMS_1_18:
        s = arm_summary[arm]
        tm = s["test_slices_mean"]
        lines.append(
            f"| `{arm}` | {s['val_composite_mean']:.4f} | {s['test_composite_mean']:.4f} | "
            f"{tm['S1_post_flip']:.4f} | {tm['S2_swap_shift']:.4f} | {tm['S3_ctx']:.4f} | "
            f"{tm['S4_query']:.4f} | {s['min_eig_lam_eff_min']:.3f} |"
        )
    VERDICT_PATH.write_text("\n".join(lines) + "\n")
    return out_numbers
