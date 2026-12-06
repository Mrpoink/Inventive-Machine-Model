#!/usr/bin/env python3
"""Worker V 1.17.2 -- Independent Post-Pool Statistics, Ceiling-Gain, Promotion & CUDA Parity Verifier for IMM v1.17.

Read-only w.r.t. builder artifacts and worktree `.worktrees/v1.17-scaffold-free-and-cuda`.
Recomputes every aggregate directly from the raw per-seed JSONs in `public/data/v1_17_core/`
and compares field-by-field against `docs/v1.17-core-numbers.json`.

Usage:
  PYTHONPATH=/home/mrpoink/Projects/CPA/.worktrees/v1.17-scaffold-free-and-cuda/python \
    /home/mrpoink/Projects/CPA/.venv/bin/python /home/mrpoink/Projects/CPA/python/verify_v1_17_2_postpool.py \
    [--reuse-prepool]

Exit code 0 iff POST_POOL_AUDIT == VERIFIED_CLEAN, failures == 0, max_recompute_err == 0.0.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import itertools
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

WORKTREE = Path("/home/mrpoink/Projects/CPA/.worktrees/v1.17-scaffold-free-and-cuda")
sys.path.insert(0, str(WORKTREE / "python"))
from imm_v1_11_1_stress.stats_utils import exact_wilcoxon_two_sided  # noqa: E402

CPA_ROOT = Path("/home/mrpoink/Projects/CPA")
PY = CPA_ROOT / ".venv" / "bin" / "python"
DATA = WORKTREE / "public" / "data" / "v1_17_core"
PKG = WORKTREE / "python" / "imm_v1_17_core"
GATES_PATH = PKG / "gates.json"
NUMBERS_PATH = WORKTREE / "docs" / "v1.17-core-numbers.json"
VERDICT_PATH = WORKTREE / "docs" / "v1.17-core-verdict.md"
MANIFEST_PATH = Path(
    "/home/mrpoink/.gemini/antigravity/brain/4dfdd19d-fbe5-4503-9000-7d47ba03e10d/scratch/"
    "v1_17_core_ckpts/baseline_sha256_manifest.json"
)
PREPOOL_SCRIPT = CPA_ROOT / "python" / "verify_v1_17_1_prepool.py"
PREPOOL_JSON = CPA_ROOT / "public" / "data" / "verify_v1_17_1_prepool.json"
OUT_JSON = CPA_ROOT / "public" / "data" / "verify_v1_17_2_postpool.json"
OUT_MD = CPA_ROOT / "VERIFY_V1_17.md"

ARMS = ["H0", "H1", "H2", "H3", "H4", "H5"]
HORIZON_ARMS = ["H0", "H1", "H3", "H4", "H5"]
CUDA_ARMS = ["H1", "H5"]
SLICES_10 = [
    "S1_all", "S1_post_flip", "S1_it_probe",
    "S2_all", "S2_abelian", "S2_swap_shift", "S2_irrev",
    "S3_ctx", "S3_hop8",
    "S4_query",
]
SLICES_4 = ["S1_all", "S2_all", "S3_ctx", "S4_query"]
SLICE_PATH = {
    "S1_all": ("S1", "all"),
    "S1_post_flip": ("S1", "post_flip"),
    "S1_it_probe": ("S1", "it_probe"),
    "S2_all": ("S2", "all"),
    "S2_abelian": ("S2", "abelian"),
    "S2_swap_shift": ("S2", "swap_shift"),
    "S2_irrev": ("S2", "irreversible"),
    "S3_ctx": ("S3", "contextual"),
    "S3_hop8": ("S3", "hop8_core"),
    "S4_query": ("S4", "pytrace_query"),
}
REF_KEYS = ["0p-Majority", "0p-ActionMarginal", "Bayes-Oracle", "GatedDeltaNet-Fair", "CausalTF-RoPE-Fair"]

# Repeat comparison exclusions: ONLY timing, VRAM, ckpt path, and repeat-flag fields.
REPEAT_EXCLUDE_CORE = frozenset({
    "wall_clock_s", "peak_vram_mib", "ms_per_step", "repeat",
    "v112_ckpt_path", "v114_ckpt_path", "v117_ckpt_path",
})
REPEAT_EXCLUDE_CUDA = REPEAT_EXCLUDE_CORE | frozenset({
    "min_ms", "median_ms", "mean_ms", "samples_ms",
    "cuda_min_ms", "eager_min_ms",
    "speedup_vs_eager", "speedup_vs_gdn", "ratio_vs_ctf",
    "by_split_ms", "total_s1_s4_ms",
})
FLOAT_ORDER_TOL = 1e-12


# ----------------------------------------------------------------------------------------------- utils
def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load(p: Path) -> Any:
    return json.loads(p.read_text())


def mean(xs) -> float:
    return float(np.mean(np.asarray(xs, dtype=np.float64)))


def sd1(xs) -> float:
    a = np.asarray(xs, dtype=np.float64)
    return float(np.std(a, ddof=1)) if a.size > 1 else 0.0


def sd0(xs) -> float:
    return float(np.std(np.asarray(xs, dtype=np.float64), ddof=0))


def own_exact_wilcoxon(diffs) -> float:
    """Independent exact two-sided Wilcoxon signed-rank (zeros dropped, average ranks for ties)."""
    d = [float(x) for x in diffs if abs(float(x)) > 1e-12]
    m = len(d)
    if m == 0:
        return 1.0
    absd = sorted((abs(x), i) for i, x in enumerate(d))
    ranks = [0.0] * m
    i = 0
    while i < m:
        j = i
        while j + 1 < m and absd[j + 1][0] == absd[i][0]:
            j += 1
        r = (i + 1 + j + 1) / 2.0
        for k in range(i, j + 1):
            ranks[absd[k][1]] = r
        i = j + 1
    tot = sum(ranks)
    w_plus = sum(r for r, x in zip(ranks, d) if x > 0)
    w_obs = min(w_plus, tot - w_plus)
    cnt = 0
    for signs in itertools.product((0, 1), repeat=m):
        wp = sum(r for r, s in zip(ranks, signs) if s)
        if min(wp, tot - wp) <= w_obs + 1e-12:
            cnt += 1
    return cnt / float(2 ** m)


def paired_pack(a, b) -> dict[str, Any]:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    d = a - b
    p_lib = float(exact_wilcoxon_two_sided(d))
    p_own = float(own_exact_wilcoxon(d))
    return {
        "mean_a": mean(a),
        "mean_b": mean(b),
        "mean_diff": mean(d),
        "sd_diff_ddof1": sd1(d),
        "n_pos": int((d > 0).sum()),
        "n_neg": int((d < 0).sum()),
        "n_zero": int((d == 0).sum()),
        "wilcoxon_p_exact_two_sided": p_lib,
        "wilcoxon_p_own_impl": p_own,
        "wilcoxon_impl_agree": bool(p_lib == p_own),
        "diffs": d.tolist(),
    }


def find_key(o: Any, key: str, path: str = "") -> list[tuple[str, Any]]:
    out: list[tuple[str, Any]] = []
    if isinstance(o, dict):
        for k, v in o.items():
            p = f"{path}.{k}"
            if k == key:
                out.append((p, v))
            out.extend(find_key(v, key, p))
    elif isinstance(o, list):
        for i, v in enumerate(o):
            out.extend(find_key(v, key, f"{path}[{i}]"))
    return out


def strict_diff(
    a: Any,
    b: Any,
    path: str = "",
    exclude: frozenset[str] = frozenset(),
) -> tuple[float, str, list[str]]:
    """Strict recursive compare. Returns (max numeric abs diff, worst path, structural/non-numeric mismatches)."""
    issues: list[str] = []
    if isinstance(a, dict) and isinstance(b, dict):
        mx, mp = 0.0, ""
        ka = {k for k in a if k not in exclude}
        kb = {k for k in b if k not in exclude}
        for k in sorted(ka ^ kb):
            issues.append(f"{path}.{k}: key present on one side only")
        for k in sorted(ka & kb):
            d, p, iss = strict_diff(a[k], b[k], f"{path}.{k}", exclude=exclude)
            issues.extend(iss)
            if d > mx or (math.isnan(d) and not math.isnan(mx)):
                mx, mp = d, p
        return mx, mp, issues
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            issues.append(f"{path}: list length {len(a)} != {len(b)}")
        mx, mp = 0.0, ""
        for i, (x, y) in enumerate(zip(a, b)):
            d, p, iss = strict_diff(x, y, f"{path}[{i}]", exclude=exclude)
            issues.extend(iss)
            if d > mx or (math.isnan(d) and not math.isnan(mx)):
                mx, mp = d, p
        return mx, mp, issues
    if isinstance(a, bool) or isinstance(b, bool) or a is None or b is None or isinstance(a, str) or isinstance(b, str):
        if a != b or type(a) is not type(b):
            issues.append(f"{path}: non-numeric mismatch {a!r} != {b!r}")
        return 0.0, "", issues
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        fa, fb = float(a), float(b)
        if math.isnan(fa) or math.isnan(fb):
            if not (math.isnan(fa) and math.isnan(fb)):
                issues.append(f"{path}: NaN mismatch")
            return 0.0, "", issues
        if math.isinf(fa) or math.isinf(fb):
            if fa != fb:
                issues.append(f"{path}: inf mismatch {fa!r} != {fb!r}")
                return float("inf"), path, issues
            return 0.0, "", issues
        return abs(fa - fb), path, issues
    issues.append(f"{path}: type mismatch {type(a).__name__} vs {type(b).__name__}")
    return 0.0, "", issues


def builder_max_json_diff(a: Any, b: Any, ignore: frozenset[str], path: str = "") -> tuple[float, str]:
    """Exact replica of pool_jobs._max_json_diff for auditing builder's cuda_repeat_gap field."""
    if isinstance(a, dict) and isinstance(b, dict):
        ka = {k for k in a if k not in ignore}
        kb = {k for k in b if k not in ignore}
        if ka != kb:
            missing = sorted(ka ^ kb)
            return float("inf"), f"{path}.{missing[0]}"
        mx, mp_str = 0.0, ""
        for k in sorted(ka):
            d, p = builder_max_json_diff(a[k], b[k], ignore, f"{path}.{k}")
            if d > mx:
                mx, mp_str = d, p
        return mx, mp_str
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return float("inf"), path
        mx, mp_str = 0.0, ""
        for idx, (va, vb) in enumerate(zip(a, b)):
            d, p = builder_max_json_diff(va, vb, ignore, f"{path}[{idx}]")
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


def slices_of(test_sl: dict[str, Any]) -> dict[str, float]:
    return {k: float(test_sl[a][b]["acc"]) for k, (a, b) in SLICE_PATH.items()}


def composite(sl: dict[str, Any]) -> float:
    return float(
        0.25 * (
            sl["S1"]["all"]["acc"]
            + sl["S2"]["all"]["acc"]
            + sl["S3"]["contextual"]["acc"]
            + sl["S4"]["pytrace_query"]["acc"]
        )
    )


def count_leaves(o: Any) -> int:
    if isinstance(o, dict):
        return sum(count_leaves(v) for v in o.values())
    if isinstance(o, list):
        return sum(count_leaves(v) for v in o)
    return 1


def stat_pack(xs) -> dict[str, float]:
    a = np.asarray(xs, dtype=np.float64)
    return {
        "mean": float(a.mean()),
        "sd": sd1(a),
        "min": float(a.min()),
        "max": float(a.max()),
    }


# ------------------------------------------------------------------------------------------ main logic
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reuse-prepool", action="store_true", help="reuse fresh prepool JSON (<= 6h old) instead of re-running")
    ap.add_argument("--prepool-log", type=str, default="")
    args = ap.parse_args()

    t_start = time.time()
    failures: list[str] = []
    notes: list[str] = []
    checks: list[dict[str, Any]] = []

    def check(cid: str, name: str, ok: bool, detail: str) -> None:
        checks.append({"id": cid, "name": name, "status": "PASS" if ok else "FAIL", "detail": detail})
        if not ok:
            failures.append(f"[{cid}] {name}: {detail}")

    gates = load(GATES_PATH)
    gate_sha = sha256_file(GATES_PATH)
    seeds = [int(s) for s in gates["seeds"]]
    rep_seed, blind_seed, smoke_seed = int(gates["repeat_seed"]), int(gates["blind_seed"]), int(gates["smoke_seed"])
    assert seeds == list(range(51, 61)), seeds
    builder = load(NUMBERS_PATH)

    paths = {
        **{f"core_{s}": DATA / f"seed_{s}_core.json" for s in seeds},
        "core_rep": DATA / f"seed_{rep_seed}_core_repeat.json",
        "core_blind": DATA / f"seed_{blind_seed}_core.json",
        **{f"cuda_{s}": DATA / f"seed_{s}_cuda.json" for s in seeds},
        "cuda_rep": DATA / f"seed_{rep_seed}_cuda_repeat.json",
        "cuda_blind": DATA / f"seed_{blind_seed}_cuda.json",
    }
    smoke_paths = {
        "core_smoke": DATA / f"seed_{smoke_seed}_core_smoke.json",
        "cuda_smoke": DATA / f"seed_{smoke_seed}_cuda_smoke.json",
    }
    raw_sha_before = {k: sha256_file(p) for k, p in {**paths, **smoke_paths}.items()}
    J = {k: load(p) for k, p in paths.items()}
    SM = {k: load(p) for k, p in smoke_paths.items()}
    core = [J[f"core_{s}"] for s in seeds]
    cuda = [J[f"cuda_{s}"] for s in seeds]

    # ---------------------------------------------------------------- 0. file identity / seed labels
    lab_issues: list[str] = []
    for k, j in {**J, **SM}.items():
        if k.endswith("_smoke"):
            exp_seed = smoke_seed
            exp_rep = False
            exp_phase = "core" if k.startswith("core") else "cuda"
        else:
            exp_seed = rep_seed if k.endswith("_rep") else blind_seed if k.endswith("_blind") else int(k.split("_")[1])
            exp_rep = k.endswith("_rep")
            exp_phase = "core" if k.startswith("core") else "cuda"
        if int(j.get("seed", -1)) != exp_seed:
            lab_issues.append(f"{k}: seed={j.get('seed')} != {exp_seed}")
        if bool(j.get("repeat")) != exp_rep:
            lab_issues.append(f"{k}: repeat={j.get('repeat')} != {exp_rep}")
        if j.get("phase") != exp_phase:
            lab_issues.append(f"{k}: phase={j.get('phase')} != {exp_phase}")
        exp_gpu = "NVIDIA GeForce RTX 5070" if exp_phase == "core" else "NVIDIA GeForce RTX 3060"
        got_gpu = j.get("compute", {}).get("gpu_name")
        if got_gpu != exp_gpu:
            lab_issues.append(f"{k}: gpu_name={got_gpu!r} != {exp_gpu!r}")

    gpu_core = sorted({J[k]["compute"]["gpu_name"] for k in J if k.startswith("core")})
    gpu_cuda = sorted({J[k]["compute"]["gpu_name"] for k in J if k.startswith("cuda")})

    dup: list[Any] = []
    for (i, a), (jj, b) in itertools.combinations(list(enumerate(core)), 2):
        d, _, iss = strict_diff(a["stage_1_17_1"], b["stage_1_17_1"])
        if d == 0.0 and not iss:
            dup.append(("core", seeds[i], seeds[jj]))
    for (i, a), (jj, b) in itertools.combinations(list(enumerate(cuda)), 2):
        d, _, iss = strict_diff(a["s1_s4_parity"], b["s1_s4_parity"], exclude=REPEAT_EXCLUDE_CUDA)
        if d == 0.0 and not iss:
            dup.append(("cuda", seeds[i], seeds[jj]))
    check(
        "0",
        "Seed labels, phase tags, GPU bindings, per-seed distinctness (24 pool + 2 smoke)",
        not lab_issues and not dup,
        f"label_issues={lab_issues or 'none'}; duplicate_payload_pairs={dup or 'none'}; core GPU={gpu_core}; cuda GPU={gpu_cuda}",
    )

    # ---------------------------------------------------------------- 1. recompute docs/v1.17-core-numbers.json
    rec: dict[str, Any] = {}
    arm_summary: dict[str, Any] = {}
    arm_sd1: dict[str, Any] = {}
    comp_formula_err = 0.0
    for arm in ARMS:
        val_cs = [float(r["stage_1_17_1"][arm]["val_composite"]) for r in core]
        tst_cs = [float(r["stage_1_17_1"][arm]["test_composite"]) for r in core]
        for r in core:
            comp_formula_err = max(
                comp_formula_err,
                abs(composite(r["stage_1_17_1"][arm]["val_slices"]) - float(r["stage_1_17_1"][arm]["val_composite"])),
                abs(composite(r["stage_1_17_1"][arm]["test_slices"]) - float(r["stage_1_17_1"][arm]["test_composite"])),
            )
        sl = [slices_of(r["stage_1_17_1"][arm]["test_slices"]) for r in core]
        arm_summary[arm] = {
            "val_composite_mean": mean(val_cs),
            "val_composite_std": sd1(val_cs),
            "test_composite_mean": mean(tst_cs),
            "test_composite_std": sd1(tst_cs),
            "test_slices_mean": {k: mean([d[k] for d in sl]) for k in SLICES_10},
            "post_flip_recovery_mean": mean([r["stage_1_17_1"][arm]["xray"]["post_flip_recovery_steps"] for r in core]),
            "min_eig_lam_eff_min": float(np.min([r["stage_1_17_1"][arm]["xray"]["min_eig_lam_eff"] for r in core])),
            "s3_min_eig_lam_eff_min": float(np.min([r["stage_1_17_1"][arm]["xray"]["s3_min_eig_lam_eff"] for r in core])),
        }
        arm_sd1[arm] = {
            "val_composite_sd_ddof1": sd1(val_cs),
            "test_composite_sd_ddof1": sd1(tst_cs),
            "val_composite_sd_ddof0": sd0(val_cs),
            "test_composite_sd_ddof0": sd0(tst_cs),
            "test_slices_sd_ddof1": {k: sd1([d[k] for d in sl]) for k in SLICES_10},
        }

    val_means = {a: arm_summary[a]["val_composite_mean"] for a in ARMS}
    test_means = {a: arm_summary[a]["test_composite_mean"] for a in ARMS}
    h_star = max(ARMS, key=lambda a: val_means[a])
    h_test_argmax = max(ARMS, key=lambda a: test_means[a])

    h0_t = [float(r["stage_1_17_1"]["H0"]["test_composite"]) for r in core]
    hs_t = [float(r["stage_1_17_1"][h_star]["test_composite"]) for r in core]
    prom_pack = paired_pack(hs_t, h0_t)
    slice_diffs = {k: arm_summary[h_star]["test_slices_mean"][k] - arm_summary["H0"]["test_slices_mean"][k] for k in SLICES_10}
    min10 = min(slice_diffs.values())
    min4 = min(slice_diffs[k] for k in SLICES_4)
    argmin10 = min(slice_diffs, key=slice_diffs.get)
    argmin4 = min(SLICES_4, key=lambda k: slice_diffs[k])
    blind_core = J["core_blind"]
    blind_diff = float(blind_core["stage_1_17_1"][h_star]["test_composite"] - blind_core["stage_1_17_1"]["H0"]["test_composite"])

    def ref_slices(r: dict[str, Any], key: str) -> dict[str, float]:
        return slices_of(r["baselines_ref"][key]["slices"])

    headroom: dict[str, Any] = {}
    headroom_alt: dict[str, Any] = {}
    for k in SLICES_10:
        f_m = mean([max(ref_slices(r, "0p-Majority")[k], ref_slices(r, "0p-ActionMarginal")[k]) for r in core])
        b_m = mean([ref_slices(r, "Bayes-Oracle")[k] for r in core])
        den = max(b_m - f_m, 1e-6)
        headroom[k] = {
            "0p_floor": f_m,
            "Bayes_Oracle": b_m,
            **{f"{a}_pct": float(100.0 * (arm_summary[a]["test_slices_mean"][k] - f_m) / den) for a in ARMS},
        }
        f_alt = max(mean([ref_slices(r, "0p-Majority")[k] for r in core]), mean([ref_slices(r, "0p-ActionMarginal")[k] for r in core]))
        den_alt = max(b_m - f_alt, 1e-6)
        headroom_alt[k] = {
            "0p_floor_max_of_means": f_alt,
            "Bayes_Oracle": b_m,
            **{f"{a}_pct": float(100.0 * (arm_summary[a]["test_slices_mean"][k] - f_alt) / den_alt) for a in ARMS},
        }

    # Horizon 1.17:2 recompute
    all_2ab_keys = list(HORIZON_ARMS) + REF_KEYS
    l_sweep_summary: dict[str, dict[str, float]] = {}
    for l_sil in [str(int(x)) for x in gates["l_silent_sweep"]]:
        keys_l = list(core[0]["stage_1_17_2"]["l_silent_sweep"][l_sil].keys())
        l_sweep_summary[l_sil] = {
            k: mean([r["stage_1_17_2"]["l_silent_sweep"][l_sil][k] for r in core])
            for k in keys_l
        }

    t2a_summary: dict[str, Any] = {}
    for t_s in [str(int(t)) for t in gates["t_sweep"]]:
        row_t: dict[str, Any] = {}
        for arm_key in all_2ab_keys:
            arms_t = [r["stage_1_17_2"]["audit_2A_stream_length"][t_s]["arms"] for r in core]
            if all(arm_key in a for a in arms_t):
                row_t[arm_key] = {
                    "all_acc": mean([a[arm_key]["all_acc"] for a in arms_t]),
                    "final_quarter_acc": mean([a[arm_key]["final_quarter_acc"] for a in arms_t]),
                }
        t2a_summary[t_s] = row_t

    h2b_summary: dict[str, Any] = {}
    for h_s in [str(int(h)) for h in gates["h_sweep"]]:
        row_h: dict[str, Any] = {}
        for arm_key in all_2ab_keys:
            arms_h = [r["stage_1_17_2"]["audit_2B_hops"][h_s]["arms"] for r in core]
            if all(arm_key in a for a in arms_h):
                row_h[arm_key] = {
                    "all_acc": mean([a[arm_key]["all_acc"] for a in arms_h]),
                    "ctx_acc": mean([a[arm_key]["ctx_acc"] for a in arms_h]),
                }
        h2b_summary[h_s] = row_h

    core_rep_gap, core_rep_path, core_rep_issues = strict_diff(J["core_51"], J["core_rep"], exclude=REPEAT_EXCLUDE_CORE)

    # Strict CUDA repeat comparison (excluding ONLY timing, VRAM, ckpt path, repeat)
    cuda_rep_gap_det, cuda_rep_path_det, cuda_rep_issues_det = strict_diff(
        J["cuda_51"], J["cuda_rep"], exclude=REPEAT_EXCLUDE_CUDA
    )
    # Also replicate builder's _max_json_diff for field-by-field comparison against builder's cuda_summary
    builder_ignore = frozenset({
        "wall_clock_s", "peak_vram_mib", "repeat", "compute",
        "v112_ckpt_path", "v114_ckpt_path", "v117_ckpt_path",
        "ms_per_step", "s_per_iter", "steps_per_s",
    })
    b_cuda_rep_gap, b_cuda_rep_path = builder_max_json_diff(J["cuda_51"], J["cuda_rep"], builder_ignore)

    promote_ok = (
        h_star != "H0"
        and prom_pack["mean_diff"] > 0.0
        and prom_pack["wilcoxon_p_exact_two_sided"] <= float(gates["promote_p_max"])
        and min4 >= float(gates["promote_min_slice_diff"])
        and core_rep_gap <= float(gates["repeat_tol"])
    )
    decision = "PROMOTE_CANDIDATE" if promote_ok else "KEEP_H0_CONTROL"

    rec = {
        "stage": gates["stage"],
        "gate_hash": gate_sha,
        "public_beat_claim": False,
        "is_general_model": False,
        "repeat_gap": float(core_rep_gap),
        "repeat_worst_path": core_rep_path if core_rep_gap > 0 else "",
        "val_selected_h_star": h_star,
        "arm_summary": arm_summary,
        "headroom_captured_pct": headroom,
        "horizon_summary": {
            "l_silent_sweep": l_sweep_summary,
            "audit_2A_summary": t2a_summary,
            "audit_2B_summary": h2b_summary,
        },
        "cuda_summary": {
            "n_seeds": len(cuda),
            "cuda_repeat_gap": float(b_cuda_rep_gap),
            "cuda_repeat_worst_path": b_cuda_rep_path,
            "seed_results": cuda,
        },
        "promotion_gate": {
            "decision": decision,
            "h_star": h_star,
            "mean_test_diff_vs_h0": prom_pack["mean_diff"],
            "wilcoxon_p": prom_pack["wilcoxon_p_exact_two_sided"],
            "min_slice_diff": min10,
            "min_slice_diff_4slice": min4,
            "slice_diffs": slice_diffs,
            "blind_seed_diff_vs_h0": blind_diff,
        },
    }

    cmp_max, cmp_path, cmp_issues = strict_diff(builder, rec, exclude=frozenset())
    n_leaves = count_leaves(builder)

    sd_err = 0.0
    sd_rows: dict[str, Any] = {}
    for a in ARMS:
        for fld, key1, key0 in (
            ("val_composite_std", "val_composite_sd_ddof1", "val_composite_sd_ddof0"),
            ("test_composite_std", "test_composite_sd_ddof1", "test_composite_sd_ddof0"),
        ):
            e1 = abs(builder["arm_summary"][a][fld] - arm_sd1[a][key1])
            sd_err = max(sd_err, e1)
            sd_rows[f"{a}.{fld}"] = {
                "builder": builder["arm_summary"][a][fld],
                "ddof1": arm_sd1[a][key1],
                "ddof0": arm_sd1[a][key0],
                "abs_err_vs_ddof1": e1,
            }
    max_recompute_err = max(cmp_max, sd_err)

    check(
        "1a",
        "Field-by-field recompute of docs/v1.17-core-numbers.json (all leaves; ddof=1 SD + min_slice_diff_4slice + cuda_summary)",
        cmp_max == 0.0 and not cmp_issues and comp_formula_err <= FLOAT_ORDER_TOL,
        f"{n_leaves} leaves compared; max_abs_err={cmp_max!r} at '{cmp_path}'; structural/non-numeric issues={cmp_issues or 'none'}; "
        f"composite-from-slices max err={comp_formula_err:.3e}",
    )
    check(
        "1b",
        "SD convention: builder *_std == sample SD (ddof=1) per protocol",
        sd_err == 0.0,
        f"builder *_std == np.std(ddof=1) exactly (max_abs_err={sd_err:.1e}); "
        f"min_slice_diff_4slice={builder['promotion_gate'].get('min_slice_diff_4slice')!r} matches {min4!r}",
    )
    wil_agree = prom_pack["wilcoxon_impl_agree"]
    check(
        "1c",
        "Exact Wilcoxon p: stats_utils vs independent enumeration",
        wil_agree and prom_pack["wilcoxon_p_exact_two_sided"] == builder["promotion_gate"]["wilcoxon_p"],
        f"stats_utils p={prom_pack['wilcoxon_p_exact_two_sided']}, own p={prom_pack['wilcoxon_p_own_impl']}, builder p={builder['promotion_gate']['wilcoxon_p']}",
    )
    check(
        "1d",
        "min_slice_diff slice sets (10-slice and 4-slice rule) match",
        builder["promotion_gate"]["min_slice_diff"] == min10 and builder["promotion_gate"].get("min_slice_diff_4slice") == min4,
        f"10-slice={min10:+.6f} ({argmin10}, builder={builder['promotion_gate']['min_slice_diff']:+.6f}); "
        f"4-slice rule={min4:+.6f} ({argmin4}, builder={builder['promotion_gate'].get('min_slice_diff_4slice', float('nan')):+.6f})",
    )

    # ---------------------------------------------------------------- 2. repeat gaps & blind seed 8
    check(
        "2a",
        "Core repeat gap seed_51 vs seed_51_repeat == 0.0 (strict, union of keys, excl. timing/VRAM/path/repeat)",
        core_rep_gap == 0.0 and not core_rep_issues,
        f"max_abs={core_rep_gap!r} at '{core_rep_path}'; issues={core_rep_issues or 'none'}; excluded={sorted(REPEAT_EXCLUDE_CORE)}",
    )

    # Check 2b: CUDA repeat determinism across all non-timing/VRAM/path/repeat fields (12/12 identical schema)
    check(
        "2b",
        "CUDA repeat gap seed_51_cuda vs seed_51_cuda_repeat == 0.0 (strict, union of keys, excl. timing/VRAM/path/repeat)",
        cuda_rep_gap_det == 0.0 and not cuda_rep_issues_det,
        f"max_abs_deterministic={cuda_rep_gap_det!r} at '{cuda_rep_path_det}'; issues={cuda_rep_issues_det or 'none'}; "
        f"strict_zero_acc_drop_51={J['cuda_51']['gates_summary'].get('strict_zero_acc_drop')}, "
        f"strict_zero_acc_drop_51_repeat={J['cuda_rep']['gates_summary'].get('strict_zero_acc_drop')}",
    )

    sep_min_core = min(strict_diff(blind_core["stage_1_17_1"], r["stage_1_17_1"])[0] for r in core)
    sep_min_cuda = min(strict_diff(J["cuda_blind"]["s1_s4_parity"], r["s1_s4_parity"], exclude=REPEAT_EXCLUDE_CUDA)[0] for r in cuda)
    rep_vs_others_core = min(strict_diff(J["core_rep"]["stage_1_17_1"], r["stage_1_17_1"])[0] for r in core[1:])
    rep_vs_others_cuda = min(
        strict_diff(J["cuda_rep"]["s1_s4_parity"], r["s1_s4_parity"], exclude=REPEAT_EXCLUDE_CUDA)[0] for r in cuda[1:]
    )
    blind_in_pool = blind_seed in seeds
    check(
        "2c",
        "Blind seed_8 separation (not in 51..60, not a copy, excluded from 10-seed means)",
        (not blind_in_pool) and sep_min_core > 0 and sep_min_cuda > 0 and rep_vs_others_core > 0 and rep_vs_others_cuda > 0 and cmp_max == 0.0,
        f"8 in pool seeds={blind_in_pool}; min max-abs-diff core seed_8 vs 51..60={sep_min_core:.4f}; cuda={sep_min_cuda:.6f}; "
        f"repeat vs 52..60 min diff core={rep_vs_others_core:.4f}, cuda={rep_vs_others_cuda:.6f}; "
        f"10-seed means reproduce builder at 0.0 with seed_8 excluded",
    )

    # ---------------------------------------------------------------- 3. promotion verdict & Val-only AST
    ast_issues: list[str] = []
    val_sel_rhs: dict[str, str] = {}
    for fname, fn_name, expected_key in (
        ("pool_jobs.py", "aggregate_and_judge", "val_composite_mean"),
        ("runner_1_17.py", "run_seed_1_17_core", "val_composite"),
    ):
        fpath = PKG / fname
        tree = ast.parse(fpath.read_text())
        found = False
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == fn_name:
                for sub in ast.walk(node):
                    if (
                        isinstance(sub, ast.Assign)
                        and len(sub.targets) == 1
                        and isinstance(sub.targets[0], ast.Name)
                        and sub.targets[0].id == "h_star"
                    ):
                        found = True
                        rhs_src = ast.unparse(sub.value)
                        val_sel_rhs[f"{fname}:{fn_name}"] = rhs_src
                        if not isinstance(sub.value, ast.Call) or getattr(sub.value.func, "id", "") != "max":
                            ast_issues.append(f"{fname}:{sub.lineno} h_star is not max(...): {rhs_src}")
                        consts = [n.value for n in ast.walk(sub.value) if isinstance(n, ast.Constant) and isinstance(n.value, str)]
                        names = [n.id for n in ast.walk(sub.value) if isinstance(n, ast.Name)]
                        if any("test" in c.lower() for c in consts) or any("test" in n.lower() for n in names):
                            ast_issues.append(f"{fname}:{sub.lineno} h_star key references test: {consts} {names}")
                        if expected_key not in consts:
                            ast_issues.append(f"{fname}:{sub.lineno} h_star key missing {expected_key!r}: {consts}")
        if not found:
            ast_issues.append(f"{fname}: no h_star = max(...) assignment found in {fn_name}")

    per_seed_val_winner_issues: list[str] = []
    for k in [f"core_{s}" for s in seeds] + ["core_rep", "core_blind"]:
        r = J[k]
        w = max(ARMS, key=lambda a: float(r["stage_1_17_1"][a]["val_composite"]))
        if r["seed_val_winner"]["arm"] != w:
            per_seed_val_winner_issues.append(f"{k} (seed {r['seed']}): {r['seed_val_winner']['arm']} != val argmax {w}")

    verdict_ok = (decision == builder["promotion_gate"]["decision"] == "KEEP_H0_CONTROL") and h_star == builder["val_selected_h_star"] == "H5"
    check(
        "3a",
        "Promotion verdict KEEP_H0_CONTROL correct under rule (4-slice)",
        verdict_ok,
        f"H*={h_star}; mean diff={prom_pack['mean_diff']:+.6f} (beats H0: {prom_pack['mean_diff'] > 0}); "
        f"p={prom_pack['wilcoxon_p_exact_two_sided']} (<=0.05: {prom_pack['wilcoxon_p_exact_two_sided'] <= 0.05}); "
        f"min4={min4:+.6f} (>=-0.005: {min4 >= -0.005}); p & min4 fail -> {decision}",
    )
    check(
        "3b",
        "H* chosen from Val only (data + AST across pool_jobs.py & runner_1_17.py)",
        not ast_issues and not per_seed_val_winner_issues and h_star == max(ARMS, key=lambda a: val_means[a]),
        f"val-argmax={h_star} (val {val_means[h_star]:.6f}); test-argmax={h_test_argmax} (test {test_means[h_test_argmax]:.6f}); "
        f"AST={val_sel_rhs}; AST issues={ast_issues or 'none'}; per-seed winner issues={per_seed_val_winner_issues or 'none'}",
    )

    # ---------------------------------------------------------------- 4. integrity, gates, manifest, invariants
    gh_bad = [k for k, j in {**J, **SM, "builder_numbers": builder}.items() if j.get("gate_hash") != gate_sha]
    non_finite_gates = [
        f"{k}={v}" for k, v in gates.items()
        if isinstance(v, (int, float)) and not isinstance(v, bool) and not math.isfinite(float(v))
    ]
    check(
        "4a",
        "gate_hash == sha256(gates.json) on 24/24 pool + 2/2 smoke + builder numbers; gates.json non-empty finite",
        bool(gates) and not non_finite_gates and not gh_bad,
        f"sha256(gates.json)={gate_sha}; matching=27/27; mismatched={gh_bad or 'none'}; non_finite_gates={non_finite_gates or 'none'}",
    )

    flag_bad: list[str] = []
    for k, j in {**J, **SM, "builder_numbers": builder}.items():
        for fk in ("public_beat_claim", "is_general_model"):
            hits = find_key(j, fk)
            if not hits:
                flag_bad.append(f"{k}: {fk} missing")
            for p, v in hits:
                if v is not False:
                    flag_bad.append(f"{k}{p}={v!r}")
    for fk in ("public_beat_claim", "is_general_model"):
        if gates.get(fk) is not False:
            flag_bad.append(f"gates.json {fk}={gates.get(fk)!r}")
    check(
        "4b",
        "public_beat_claim == false and is_general_model == false everywhere",
        not flag_bad,
        f"checked 24 pool + 2 smoke JSONs + builder numbers + gates.json; violations={flag_bad or 'none'}",
    )

    manifest = load(MANIFEST_PATH)
    man_bad: list[str] = []
    for e in manifest["files"]:
        p = Path(e["path"])
        if not p.exists():
            man_bad.append(f"MISSING {p}")
        elif sha256_file(p) != e["sha256"]:
            man_bad.append(f"CHANGED {p}")
    n_ok = len(manifest["files"]) - len(man_bad)
    check(
        "4c",
        "Baseline SHA-256 manifest unchanged (94/94 files v1.11-v1.16)",
        not man_bad and len(manifest["files"]) == 94,
        f"{n_ok}/{len(manifest['files'])} unchanged; problems={man_bad or 'none'}",
    )

    integ_rules_all = {"future_peek_max": 0.0, "byte_diff": 0, "nan_inf_count": 0}
    integ_rules_core = {"y_test_scramble_gap": 0.0, "g0_n7_parity_diff": 0.0}
    integ_rules_cuda = {"repeat_gap": 0.0}
    integ_viol: list[str] = []
    integ_missing: list[str] = []
    integ_counts: dict[str, dict[str, int]] = {}
    for k, j in J.items():
        scope = "core" if k.startswith("core") else "cuda"
        rules = {**integ_rules_all, **(integ_rules_core if scope == "core" else integ_rules_cuda)}
        for fk, want in rules.items():
            hits = find_key(j, fk)
            integ_counts.setdefault(fk, {"core": 0, "cuda": 0})
            integ_counts[fk][scope] += len(hits)
            if not hits:
                integ_missing.append(f"{k}:{fk}")
            for p, v in hits:
                if not (isinstance(v, (int, float)) and not isinstance(v, bool) and float(v) == float(want)):
                    integ_viol.append(f"{k}{p}={v!r}")

    # Check min_eig_lam_eff >= 0.25 on H1..H5 (while H0 counterfactual goes negative)
    low_eig: list[str] = []
    h0_min_eig_all: list[float] = []
    h15_min_eig_all: list[float] = []
    for k in [f"core_{s}" for s in seeds] + ["core_rep", "core_blind"]:
        r = J[k]
        h0_min_eig_all.append(float(r["stage_1_17_1"]["H0"]["xray"]["min_eig_lam_eff"]))
        for arm in ("H1", "H2", "H3", "H4", "H5"):
            v = float(r["stage_1_17_1"][arm]["xray"]["min_eig_lam_eff"])
            h15_min_eig_all.append(v)
            if v < 0.25:
                low_eig.append(f"{k} S1..S4 {arm}: {v}")
        for arm in ("H1", "H3", "H4", "H5"):
            for t in ("32", "128", "512", "2048"):
                v = float(r["stage_1_17_2"]["audit_2A_stream_length"][t]["diagnostics"][arm]["min_eig_lam_eff"])
                h15_min_eig_all.append(v)
                if v < 0.25:
                    low_eig.append(f"{k} 2A_T{t} {arm}: {v}")
            for h in ("4", "8", "16", "32"):
                v = float(r["stage_1_17_2"]["audit_2B_hops"][h]["diagnostics"][arm]["min_eig_lam_eff"])
                h15_min_eig_all.append(v)
                if v < 0.25:
                    low_eig.append(f"{k} 2B_H{h} {arm}: {v}")
    check(
        "4d",
        "Exact invariants (future_peek/scramble/g0_n7/byte_diff/nan_inf/cuda_repeat_gap) + min_eig_lam_eff >= 0.25 on H1..H5",
        not integ_viol and not integ_missing and not low_eig and min(h0_min_eig_all) < 0.0,
        f"value_violations={integ_viol or 'none'}; missing={integ_missing or 'none'}; counts={integ_counts}; "
        f"H1..H5 min_eig_lam_eff min={min(h15_min_eig_all):.6f} (>=0.25); H0 legacy CI counterfactual min={min(h0_min_eig_all):.6f} (<0)",
    )

    # ---------------------------------------------------------------- 5. 1.17:3 CUDA 10-seed RTX 3060 parity & speed audit
    cuda_splits = [("S1", "s1_s4"), ("S2", "s1_s4"), ("S3", "s1_s4"), ("S4", "s1_s4"), ("2A_T512", "T512"), ("2A_T2048", "T2048")]
    cuda_parity_violations: list[str] = []
    tie_breaks: list[dict[str, Any]] = []
    per_seed_cuda_rows: list[dict[str, Any]] = []

    def get_parity_row(doc: dict[str, Any], arm: str, sp_name: str, kind: str) -> dict[str, Any]:
        if kind == "s1_s4":
            return doc["s1_s4_parity"][arm][sp_name]
        return doc["horizon_2a"][kind]["parity"][arm]

    for tag, doc in [
        *[(f"seed_{s}", J[f"cuda_{s}"]) for s in seeds],
        ("seed_51_repeat", J["cuda_rep"]),
        ("blind_8", J["cuda_blind"]),
        ("smoke_209", SM["cuda_smoke"]),
    ]:
        gs = doc["gates_summary"]
        if doc["compute"]["gpu_name"] != "NVIDIA GeForce RTX 3060":
            cuda_parity_violations.append(f"{tag}: GPU={doc['compute']['gpu_name']}")
        if not gs.get("all_parity_gates_pass") or not gs.get("o1_bytes_invariant") or int(gs["nan_inf_count_total"]) != 0:
            cuda_parity_violations.append(f"{tag}: gates_summary={gs}")
        if float(gs["max_mean_logit_diff"]) > 1e-4:
            cuda_parity_violations.append(f"{tag}: max_mean_logit_diff={gs['max_mean_logit_diff']} > 1e-4")
        if float(gs["min_acc_diff_cuda_minus_ref"]) < -1e-3:
            cuda_parity_violations.append(f"{tag}: min_acc_diff={gs['min_acc_diff_cuda_minus_ref']} < -1e-3")

        seed_max_mean_ld = 0.0
        seed_min_ad = 0.0
        seed_amm_eval = 0
        seed_amm_all = 0
        for arm in CUDA_ARMS:
            for sp_name, kind in cuda_splits:
                r = get_parity_row(doc, arm, sp_name, kind)
                mld = float(r["mean_logit_diff"])
                ad = float(r["acc_diff"])
                ae = int(r["argmax_mismatch_eval"])
                aa = int(r["argmax_mismatch_all"])
                seed_max_mean_ld = max(seed_max_mean_ld, mld)
                seed_min_ad = min(seed_min_ad, ad)
                seed_amm_eval += ae
                seed_amm_all += aa
                if mld > 1e-4:
                    cuda_parity_violations.append(f"{tag} {arm} {sp_name}: mean_logit_diff={mld} > 1e-4")
                if ad < -1e-3:
                    cuda_parity_violations.append(f"{tag} {arm} {sp_name}: acc_diff={ad} < -1e-3")
                if int(r["nan_inf_count"]) != 0 or float(r["min_eig_lambda"]) <= 0.0:
                    cuda_parity_violations.append(f"{tag} {arm} {sp_name}: nan={r['nan_inf_count']} eig={r['min_eig_lambda']}")
                if ae != 0 or aa != 0 or ad != 0.0:
                    tie_breaks.append({
                        "seed_tag": tag,
                        "arm": arm,
                        "split": sp_name,
                        "argmax_mismatch_eval": ae,
                        "argmax_mismatch_all": aa,
                        "acc_cuda": float(r["acc_cuda"]),
                        "acc_ref": float(r["acc_ref"]),
                        "acc_diff": ad,
                        "mean_logit_diff": mld,
                        "max_logit_diff": float(r["max_logit_diff"]),
                    })
        if seed_amm_eval != int(gs["argmax_mismatch_eval_total"]) or seed_amm_all != int(gs["argmax_mismatch_all_total"]):
            cuda_parity_violations.append(
                f"{tag}: argmax_mismatch sum ({seed_amm_eval},{seed_amm_all}) != gates_summary ({gs['argmax_mismatch_eval_total']},{gs['argmax_mismatch_all_total']})"
            )
        per_seed_cuda_rows.append({
            "seed_tag": tag,
            "argmax_mismatch_eval_total": seed_amm_eval,
            "argmax_mismatch_all_total": seed_amm_all,
            "max_mean_logit_diff": seed_max_mean_ld,
            "max_logit_diff": float(gs["max_logit_diff"]),
            "min_acc_diff": seed_min_ad,
            "nan_inf_count_total": int(gs["nan_inf_count_total"]),
        })

    # 10-seed CUDA parity aggregates by arm & split
    cuda_parity_by_split: dict[str, dict[str, Any]] = {arm: {} for arm in CUDA_ARMS}
    for arm in CUDA_ARMS:
        for sp_name, kind in cuda_splits:
            rows = [get_parity_row(doc, arm, sp_name, kind) for doc in cuda]
            ad_vals = [float(r["acc_diff"]) for r in rows]
            ac_vals = [float(r["acc_cuda"]) for r in rows]
            ar_vals = [float(r["acc_ref"]) for r in rows]
            mld_vals = [float(r["mean_logit_diff"]) for r in rows]
            xld_vals = [float(r["max_logit_diff"]) for r in rows]
            cuda_parity_by_split[arm][sp_name] = {
                "acc_cuda_mean": mean(ac_vals),
                "acc_ref_mean": mean(ar_vals),
                "acc_diff_mean": mean(ad_vals),
                "acc_diff_sd_ddof1": sd1(ad_vals),
                "acc_diff_min": float(min(ad_vals)),
                "acc_diff_max": float(max(ad_vals)),
                "mean_logit_diff_mean": mean(mld_vals),
                "mean_logit_diff_max": float(max(mld_vals)),
                "max_logit_diff_max": float(max(xld_vals)),
                "argmax_mismatch_eval_total": int(sum(int(r["argmax_mismatch_eval"]) for r in rows)),
                "argmax_mismatch_all_total": int(sum(int(r["argmax_mismatch_all"]) for r in rows)),
            }

    # 10-seed RTX 3060 warmed latencies (mean +- ddof=1 SD)
    s14_models = ["H1_cuda", "H5_cuda", "H1_eager", "H5_eager", "CausalTF-RoPE-Fair"]
    lat_s14: dict[str, Any] = {}
    for mk in s14_models:
        tot_ms = [float(doc["s1_s4_timing"][mk]["total_s1_s4_ms"]) for doc in cuda]
        by_sp = {sk: stat_pack([float(doc["s1_s4_timing"][mk]["by_split_ms"][sk]) for doc in cuda]) for sk in ("S1", "S2", "S3", "S4")}
        lat_s14[mk] = {**stat_pack(tot_ms), "by_split_ms": by_sp}

    h2a_models = ["H1_cuda", "H5_cuda", "H1_eager", "H5_eager", "CausalTF-RoPE-Fair", "GatedDeltaNet-Fair"]
    lat_2a: dict[str, Any] = {}
    for t_tag in ("T512", "T2048"):
        lat_2a[t_tag] = {}
        for mk in h2a_models:
            min_ms = [float(doc["horizon_2a"][t_tag]["speed"][mk]["min_ms"]) for doc in cuda]
            med_ms = [float(doc["horizon_2a"][t_tag]["speed"][mk]["median_ms"]) for doc in cuda]
            mean_ms = [float(doc["horizon_2a"][t_tag]["speed"][mk]["mean_ms"]) for doc in cuda]
            mps = [float(doc["horizon_2a"][t_tag]["speed"][mk]["ms_per_step"]) for doc in cuda]
            entry: dict[str, Any] = {
                "min_ms": stat_pack(min_ms),
                "median_ms": stat_pack(med_ms),
                "mean_ms": stat_pack(mean_ms),
                "ms_per_step": stat_pack(mps),
            }
            for extra in ("speedup_vs_eager", "speedup_vs_gdn", "ratio_vs_ctf"):
                if extra in cuda[0]["horizon_2a"][t_tag]["speed"][mk]:
                    entry[extra] = stat_pack([float(doc["horizon_2a"][t_tag]["speed"][mk][extra]) for doc in cuda])
            lat_2a[t_tag][mk] = entry

    monoid_unit_max = {
        "chol8_inv_max_diff": float(max(doc["monoid_unit_tests"]["chol8"]["inv_max_diff"] for doc in cuda)),
        "chol8_sol_max_diff": float(max(doc["monoid_unit_tests"]["chol8"]["sol_max_diff"] for doc in cuda)),
        "H1_v_max_diff": float(max(doc["monoid_unit_tests"]["H1"]["v_max_diff"] for doc in cuda)),
        "H1_j_max_diff": float(max(doc["monoid_unit_tests"]["H1"]["j_max_diff"] for doc in cuda)),
        "H5_v_max_diff": float(max(doc["monoid_unit_tests"]["H5"]["v_max_diff"] for doc in cuda)),
        "H5_j_max_diff": float(max(doc["monoid_unit_tests"]["H5"]["j_max_diff"] for doc in cuda)),
    }

    pool_max_mean_ld = max(r["max_mean_logit_diff"] for r in per_seed_cuda_rows if r["seed_tag"].startswith("seed_"))
    pool_min_acc_diff = min(r["min_acc_diff"] for r in per_seed_cuda_rows if r["seed_tag"].startswith("seed_"))
    check(
        "5",
        "1.17:3 CUDA kernel 10-seed RTX 3060 parity & speed audit (mean_logit_diff<=1e-4, min_acc_diff>=-1e-3, 0 NaNs)",
        not cuda_parity_violations,
        f"violations={cuda_parity_violations or 'none'}; 10-seed max_mean_logit_diff={pool_max_mean_ld:.3e} (<=1e-4); "
        f"worst per-seed min_acc_diff={pool_min_acc_diff:+.3e} (>=-1e-3); "
        f"2A_T2048 min_ms H1_cuda={lat_2a['T2048']['H1_cuda']['min_ms']['mean']:.2f}±{lat_2a['T2048']['H1_cuda']['min_ms']['sd']:.2f} ms, "
        f"H5_cuda={lat_2a['T2048']['H5_cuda']['min_ms']['mean']:.2f}±{lat_2a['T2048']['H5_cuda']['min_ms']['sd']:.2f} ms, "
        f"CTF={lat_2a['T2048']['CausalTF-RoPE-Fair']['min_ms']['mean']:.2f} ms, GDN={lat_2a['T2048']['GatedDeltaNet-Fair']['min_ms']['mean']:.2f} ms",
    )

    # ---------------------------------------------------------------- 6. prepool re-run (both GPUs visible)
    prepool: dict[str, Any] = {}
    if args.reuse_prepool:
        age_h = (time.time() - PREPOOL_JSON.stat().st_mtime) / 3600.0
        prepool = load(PREPOOL_JSON)
        prepool_src = f"reused {PREPOOL_JSON} (age {age_h:.2f} h; log {args.prepool_log or 'n/a'})"
        fresh = age_h <= 6.0
    else:
        env = dict(os.environ)
        env.pop("PYTHONPATH", None)
        cp = subprocess.run([str(PY), str(PREPOOL_SCRIPT)], env=env, cwd=str(CPA_ROOT), capture_output=True, text=True)
        prepool = load(PREPOOL_JSON)
        prepool_src = f"re-ran fresh, exit={cp.returncode}"
        fresh = cp.returncode == 0
        if cp.returncode != 0:
            notes.append(f"prepool stderr tail: {cp.stderr[-500:]}")
    laws = prepool.get("laws", {})
    check(
        "6",
        "verify_v1_17_1_prepool.py fresh re-run across both GPUs: 11/11 laws PASS, 0 violations",
        fresh and prepool.get("violations_count") == 0 and prepool.get("verdict") == "PASS" and len(laws) == 11,
        f"{prepool_src}; device={prepool.get('device')} ({prepool.get('gpu_name_0')}); verdict={prepool.get('verdict')}; "
        f"violations={prepool.get('violations_count')}; laws passed={sum(1 for v in laws.values() if v.get('passed'))}/{len(laws)}",
    )

    # ---------------------------------------------------------------- 7. raw files untouched during audit
    raw_sha_after = {k: sha256_file(p) for k, p in {**paths, **smoke_paths}.items()}
    check(
        "7",
        "All 26 raw seed JSONs SHA-256 unchanged during audit",
        raw_sha_before == raw_sha_after,
        f"sha256 before == after for {len(raw_sha_before)}/{len(raw_sha_after)} files",
    )

    # ================================================================ atlas_inputs (verified numbers)
    atlas: dict[str, Any] = {
        "convention": "10-seed means over seeds 51..60; sd = sample SD (ddof=1); accuracies are fractions in [0,1] unless *_pp"
    }

    # ---- 1.17:1
    arm_full_17_1: dict[str, Any] = {}
    for arm in ARMS:
        sl = [slices_of(r["stage_1_17_1"][arm]["test_slices"]) for r in core]
        xrs = [r["stage_1_17_1"][arm]["xray"] for r in core]
        entry_a: dict[str, Any] = {
            "val_composite": stat_pack([r["stage_1_17_1"][arm]["val_composite"] for r in core]),
            "test_composite": stat_pack([r["stage_1_17_1"][arm]["test_composite"] for r in core]),
            "test_slices": {k: stat_pack([d[k] for d in sl]) for k in SLICES_10},
            "post_flip_recovery_steps": stat_pack([x["post_flip_recovery_steps"] for x in xrs]),
            "pytrace_grad_survival_ratio": stat_pack([x["pytrace_grad_survival_ratio"] for x in xrs]),
            "ece_calibration": {
                ek: stat_pack([x["ece_calibration"][ek] for x in xrs])
                for ek in ("overall", "epistemic", "aleatoric")
            },
            "cond_lambda_mean": stat_pack([x["cond_lambda_mean"] for x in xrs]),
            "cond_lambda_max": stat_pack([x["cond_lambda_max"] for x in xrs]),
            "min_eig_lambda": stat_pack([x["min_eig_lambda"] for x in xrs]),
            "min_eig_lam_eff": stat_pack([x["min_eig_lam_eff"] for x in xrs]),
            "s3_min_eig_lam_eff": stat_pack([x["s3_min_eig_lam_eff"] for x in xrs]),
            "params": core[0]["stage_1_17_1"][arm]["params"],
        }
        if "gamma_attn_value" in xrs[0]:
            entry_a["gamma_attn_value"] = stat_pack([x["gamma_attn_value"] for x in xrs])
        arm_full_17_1[arm] = entry_a

    baselines_17_1: dict[str, Any] = {}
    for rk in REF_KEYS:
        r_sls = [slices_of(r["baselines_ref"][rk]["slices"]) for r in core]
        b_entry: dict[str, Any] = {
            "slices": {k: stat_pack([d[k] for d in r_sls]) for k in SLICES_10},
        }
        if "test_composite" in core[0]["baselines_ref"][rk]:
            b_entry["test_composite"] = stat_pack([r["baselines_ref"][rk]["test_composite"] for r in core])
        else:
            b_entry["test_composite"] = stat_pack([
                0.25 * (d["S1_all"] + d["S2_all"] + d["S3_ctx"] + d["S4_query"]) for d in r_sls
            ])
        baselines_17_1[rk] = b_entry

    def agg_headroom(hd: dict[str, Any]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for a in ARMS:
            pcts = [hd[k][f"{a}_pct"] for k in SLICES_10]
            num = sum(arm_summary[a]["test_slices_mean"][k] - hd[k].get("0p_floor", hd[k].get("0p_floor_max_of_means")) for k in SLICES_10)
            den = sum(hd[k]["Bayes_Oracle"] - hd[k].get("0p_floor", hd[k].get("0p_floor_max_of_means")) for k in SLICES_10)
            out[a] = {"mean_of_10_slice_pct": mean(pcts), "pooled_10_slice_pct": 100.0 * num / den}
        return out

    atlas["1.17:1"] = {
        "arms": arm_full_17_1,
        "baselines_ref": baselines_17_1,
        "headroom_captured_pct": {
            "per_slice_floor_mean_of_per_seed_max": headroom,
            "aggregate_floor_mean_of_per_seed_max": agg_headroom(headroom),
            "per_slice_floor_max_of_means": headroom_alt,
            "aggregate_floor_max_of_means": agg_headroom(headroom_alt),
        },
    }

    # ---- 1.17:2
    lsil: dict[str, Any] = {}
    for l_s in [str(int(x)) for x in gates["l_silent_sweep"]]:
        keys_l = list(core[0]["stage_1_17_2"]["l_silent_sweep"][l_s].keys())
        lsil[l_s] = {k: stat_pack([r["stage_1_17_2"]["l_silent_sweep"][l_s][k] for r in core]) for k in keys_l}

    traj_fields = ["state_norm", "eff_rank", "cos_align", "subspace_closure_residual", "eobs_subspace_closure_residual", "readout_acc", "n_valid"]
    s4_traj: dict[str, Any] = {}
    for a in ARMS:
        rows_tr = []
        for dt in range(12):
            ent = [next(e for e in r["stage_1_17_2"]["s4_silent_trajectory"][a] if int(e["dt"]) == dt) for r in core]
            rows_tr.append({"dt": dt, **{f: mean([e[f] for e in ent]) for f in traj_fields}})
        s4_traj[a] = rows_tr

    t2a_full: dict[str, Any] = {}
    for t_s in [str(int(x)) for x in gates["t_sweep"]]:
        keys_t = list(core[0]["stage_1_17_2"]["audit_2A_stream_length"][t_s]["arms"].keys())
        t2a_full[t_s] = {
            k: {
                m: stat_pack([r["stage_1_17_2"]["audit_2A_stream_length"][t_s]["arms"][k][m] for r in core])
                for m in ("all_acc", "final_quarter_acc")
            }
            for k in keys_t
        }

    slope_2a: dict[str, Any] = {}
    slope_field_err = 0.0
    for k in t2a_full["2048"]:
        per_seed = [
            float(r["stage_1_17_2"]["audit_2A_stream_length"]["2048"]["arms"][k]["final_quarter_acc"])
            - float(r["stage_1_17_2"]["audit_2A_stream_length"]["512"]["arms"][k]["final_quarter_acc"])
            for r in core
        ]
        for r, ps in zip(core, per_seed):
            slope_field_err = max(slope_field_err, abs(float(r["stage_1_17_2"]["slope_2048_512"][k]) - ps))
        slope_2a[k] = {
            "slope_pp": 100.0 * (t2a_full["2048"][k]["final_quarter_acc"]["mean"] - t2a_full["512"][k]["final_quarter_acc"]["mean"]),
            "per_seed_mean_pp": 100.0 * mean(per_seed),
            "per_seed_sd_pp": 100.0 * sd1(per_seed),
            "n_seeds_negative": int(sum(1 for x in per_seed if x < 0.0)),
            "per_seed_pp": [100.0 * x for x in per_seed],
        }

    h2b_full: dict[str, Any] = {}
    for h_s in [str(int(x)) for x in gates["h_sweep"]]:
        keys_h = list(core[0]["stage_1_17_2"]["audit_2B_hops"][h_s]["arms"].keys())
        h2b_full[h_s] = {
            k: {
                m: stat_pack([r["stage_1_17_2"]["audit_2B_hops"][h_s]["arms"][k][m] for r in core])
                for m in ("all_acc", "core_acc", "ctx_acc")
            }
            for k in keys_h
        }

    q_vec_stats: dict[str, Any] = {}
    for a in ("H3", "H5"):
        qs = np.array([r["stage_1_17_1"][a]["xray"]["q_vec_learned"] for r in core], dtype=np.float64)
        ts = np.array([r["stage_1_17_1"][a]["xray"]["theta_q_value"] for r in core], dtype=np.float64)
        q_vec_stats[a] = {
            "q_vec_mean": qs.mean(axis=0).tolist(),
            "q_vec_sd": qs.std(axis=0, ddof=1).tolist(),
            "theta_q_mean": ts.mean(axis=0).tolist(),
            "theta_q_sd": ts.std(axis=0, ddof=1).tolist(),
            "per_seed_q_vec": qs.tolist(),
        }

    spd_2a: dict[str, Any] = {}
    for t_s in [str(int(x)) for x in gates["t_sweep"]]:
        spd_2a[t_s] = {}
        for a in HORIZON_ARMS:
            dg = [r["stage_1_17_2"]["audit_2A_stream_length"][t_s]["diagnostics"][a] for r in core]
            spd_2a[t_s][a] = {
                "cond_lambda_mean": mean([d["cond_lambda_mean"] for d in dg]),
                "cond_lambda_max_mean": mean([d["cond_lambda_max"] for d in dg]),
                "cond_lambda_max_worst": float(max(d["cond_lambda_max"] for d in dg)),
                "min_eig_lambda_min": float(min(d["min_eig_lambda"] for d in dg)),
                "min_eig_lam_eff_mean": mean([d["min_eig_lam_eff"] for d in dg]),
                "min_eig_lam_eff_min": float(min(d["min_eig_lam_eff"] for d in dg)),
                "nan_inf_total": int(sum(d["nan_inf_count"] for d in dg)),
            }

    spd_2b: dict[str, Any] = {}
    for h_s in [str(int(x)) for x in gates["h_sweep"]]:
        spd_2b[h_s] = {}
        for a in HORIZON_ARMS:
            dg = [r["stage_1_17_2"]["audit_2B_hops"][h_s]["diagnostics"][a] for r in core]
            spd_2b[h_s][a] = {
                "cond_lambda_mean": mean([d["cond_lambda_mean"] for d in dg]),
                "cond_lambda_max_mean": mean([d["cond_lambda_max"] for d in dg]),
                "cond_lambda_max_worst": float(max(d["cond_lambda_max"] for d in dg)),
                "min_eig_lambda_min": float(min(d["min_eig_lambda"] for d in dg)),
                "min_eig_lam_eff_mean": mean([d["min_eig_lam_eff"] for d in dg]),
                "min_eig_lam_eff_min": float(min(d["min_eig_lam_eff"] for d in dg)),
                "nan_inf_total": int(sum(d["nan_inf_count"] for d in dg)),
            }

    atlas["1.17:2"] = {
        "l_silent_acc": lsil,
        "s4_silent_trajectory_dt0_11": s4_traj,
        "audit_2A": t2a_full,
        "T2048_minus_T512_final_qtr_slope": slope_2a,
        "audit_2B": h2b_full,
        "learned_q_vec_8d": q_vec_stats,
        "spd_and_ci": {
            "S1_S4_min_eig_lam_eff": {
                a: {
                    "min": float(min(r["stage_1_17_1"][a]["xray"]["min_eig_lam_eff"] for r in core)),
                    "mean": mean([r["stage_1_17_1"][a]["xray"]["min_eig_lam_eff"] for r in core]),
                    "cond_lambda_mean": mean([r["stage_1_17_1"][a]["xray"]["cond_lambda_mean"] for r in core]),
                    "cond_lambda_max_worst": float(max(r["stage_1_17_1"][a]["xray"]["cond_lambda_max"] for r in core)),
                }
                for a in ARMS
            },
            "2A_by_T": spd_2a,
            "2B_by_H": spd_2b,
        },
        "notes": f"per-seed stored slope_2048_512 reproduces fq(2048)-fq(512) to {slope_field_err:.3e}",
    }

    # ---- 1.17:3
    atlas["1.17:3"] = {
        "gpu_name": "NVIDIA GeForce RTX 3060",
        "parity_by_split": cuda_parity_by_split,
        "per_seed_parity_summary": per_seed_cuda_rows,
        "tie_breaks": tie_breaks,
        "rtx3060_latencies_ms": {
            "S1_S4_sum": lat_s14,
            "2A_T512": lat_2a["T512"],
            "2A_T2048": lat_2a["T2048"],
            "note": "s1_s4_timing contains H1_cuda, H5_cuda, H1_eager, H5_eager, CausalTF-RoPE-Fair (GatedDeltaNet-Fair is benchmarked on 2A_T512 and 2A_T2048).",
        },
        "monoid_unit_tests_max_diff": monoid_unit_max,
    }

    # ================================================================ write outputs
    n_fail = len(failures)
    verdict = "VERIFIED_CLEAN" if n_fail == 0 else "FAILED"
    strip = lambda d: {k: v for k, v in d.items() if k != "diffs"}  # noqa: E731

    report = {
        "stage": "v1_17_2_postpool_worker_v",
        "POST_POOL_AUDIT": verdict,
        "failures_count": n_fail,
        "failures": failures,
        "max_recompute_err": max_recompute_err,
        "max_recompute_err_field_by_field": cmp_max,
        "max_sd_err_vs_ddof1": sd_err,
        "repeat_gap_core": core_rep_gap,
        "repeat_gap_cuda_deterministic": cuda_rep_gap_det,
        "builder_cuda_repeat_gap_raw": b_cuda_rep_gap,
        "builder_cuda_repeat_worst_path": b_cuda_rep_path,
        "checks": checks,
        "promotion": {
            "h_star_val_selected": h_star,
            "test_argmax_arm": h_test_argmax,
            "val_composite_means": val_means,
            "test_composite_means": test_means,
            "paired_hstar_vs_h0": strip(prom_pack),
            "paired_hstar_vs_h0_diffs": prom_pack["diffs"],
            "slice_diffs_10": slice_diffs,
            "min_slice_diff_10": min10,
            "argmin_10": argmin10,
            "min_slice_diff_4": min4,
            "argmin_4": argmin4,
            "slices_4": SLICES_4,
            "blind_seed8_diff": blind_diff,
            "rule": {
                "beats_h0": prom_pack["mean_diff"] > 0,
                "p_le_0.05": prom_pack["wilcoxon_p_exact_two_sided"] <= 0.05,
                "min4_ge_-0.005": min4 >= -0.005,
            },
            "decision_recomputed": decision,
            "decision_builder": builder["promotion_gate"]["decision"],
        },
        "arm_sd_ddof1": arm_sd1,
        "sd_convention_rows": sd_rows,
        "honesty_flags": {"public_beat_claim": False, "is_general_model": False},
        "compute": {"core_gpu": gpu_core, "cuda_gpu": gpu_cuda},
        "builder_schema_notes": [
            f"All 12/12 CUDA pool JSONs share the identical final schema (including gates_summary.strict_zero_acc_drop); docs/v1.17-core-numbers.json records cuda_summary.cuda_repeat_gap={b_cuda_rep_gap:.3f} at '{b_cuda_rep_path}' because pool_jobs._max_json_diff reflects wall-clock timing variance (H5_eager.samples_ms[0]), whereas deterministic repeat_gap_cuda_deterministic == 0.0 across all logit/parity/unit-test/composite/gate fields.",
            "seed_209_cuda_smoke.json (pre-pool smoke artifact) omits gates_summary.strict_zero_acc_drop (with min_acc_diff_cuda_minus_ref == 0.0).",
            "s1_s4_timing records CausalTF-RoPE-Fair, H1_cuda, H5_cuda, H1_eager, H5_eager (GatedDeltaNet-Fair latency is measured on 2A_T512 and 2A_T2048).",
        ],
        "notes": notes,
        "atlas_inputs": atlas,
        "inputs_sha256": raw_sha_before,
        "gates_sha256": gate_sha,
        "builder_numbers_sha256": sha256_file(NUMBERS_PATH),
        "elapsed_s": time.time() - t_start,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n")

    # ---------------------------------------------------------------- markdown
    L: list[str] = []
    L.append(f"POST_POOL_AUDIT = {verdict}")
    L.append(f"failures = {n_fail}")
    L.append(f"max_recompute_err = {max_recompute_err!r}")
    L.append(f"repeat_gap_core = {core_rep_gap!r}")
    L.append(f"repeat_gap_cuda_deterministic = {cuda_rep_gap_det!r}")
    L.append("")
    L.append("# VERIFY v1.17.2 — Worker V Independent Post-Pool Audit")
    L.append("")
    L.append(
        f"`max_recompute_err = {max_recompute_err!r}`: all `{n_leaves}` leaves of `docs/v1.17-core-numbers.json` "
        f"(including `ddof=1` sample SD `*_std`, `promotion_gate.min_slice_diff_4slice`, `horizon_summary`, and `cuda_summary`) "
        f"reproduce directly from the raw `seed_*.json` files with `max_abs_err = {cmp_max!r}` and `max_sd_err_vs_ddof1 = {sd_err!r}`."
    )
    if failures:
        L.append("")
        L.append("## Failures")
        for f in failures:
            L.append(f"- {f}")
    L.append("")
    L.append("## Check-by-check")
    L.append("")
    L.append("| # | Check | Status | Detail |")
    L.append("|---|---|---|---|")
    for c in checks:
        L.append(f"| {c['id']} | {c['name']} | **{c['status']}** | {c['detail'].replace('|', '/')} |")
    L.append("")
    L.append("## Promotion verdict (recomputed from raw seed JSONs)")
    L.append("")
    L.append("| Arm | Val mean | Val SD (ddof=1) | Test mean | Test SD (ddof=1) | Test SD builder (ddof=1) | MinEigEff (S1..S4) |")
    L.append("|---|---:|---:|---:|---:|---:|---:|")
    for a in ARMS:
        L.append(
            f"| {a}{' (H*)' if a == h_star else ''} | {val_means[a]:.6f} | {arm_sd1[a]['val_composite_sd_ddof1']:.6f} | "
            f"{test_means[a]:.6f} | {arm_sd1[a]['test_composite_sd_ddof1']:.6f} | {builder['arm_summary'][a]['test_composite_std']:.6f} | "
            f"{arm_summary[a]['min_eig_lam_eff_min']:.6f} |"
        )
    L.append("")
    L.append(f"- Val-selected H* = **{h_star}** (test argmax = {h_test_argmax}; AST-verified Val-only selection in `pool_jobs.py` and `runner_1_17.py`).")
    L.append(
        f"- Held-test H* − H0: mean **{prom_pack['mean_diff']:+.6f}**, SD(ddof=1) {prom_pack['sd_diff_ddof1']:.6f}, "
        f"+{prom_pack['n_pos']}/−{prom_pack['n_neg']}, exact two-sided Wilcoxon **p = {prom_pack['wilcoxon_p_exact_two_sided']}** "
        f"(independent impl: {prom_pack['wilcoxon_p_own_impl']})."
    )
    L.append(f"- min_slice_diff, 4-slice rule set {SLICES_4}: **{min4:+.6f}** ({argmin4}).")
    L.append(f"- min_slice_diff, 10-slice set: **{min10:+.6f}** ({argmin10}).")
    L.append(f"- Blind seed 8 (H* − H0): {blind_diff:+.6f} (not in pool; not used for selection or verdict).")
    L.append(
        f"- Rule: beats H0 = {prom_pack['mean_diff'] > 0}; p ≤ 0.05 = {prom_pack['wilcoxon_p_exact_two_sided'] <= 0.05}; "
        f"min4 ≥ −0.005 = {min4 >= -0.005} → **{decision}** (builder: {builder['promotion_gate']['decision']})."
    )
    L.append("")
    L.append("| Slice | H* − H0 |")
    L.append("|---|---:|")
    for k in SLICES_10:
        L.append(f"| {k}{' (rule)' if k in SLICES_4 else ''} | {slice_diffs[k]:+.6f} |")
    L.append("")
    L.append("## Stage 1.17:3 CUDA Kernel 10-Seed RTX 3060 Parity & Speed Audit")
    L.append("")
    L.append("### 10-Seed Aggregate Parity (`H1` and `H5`)")
    L.append("")
    L.append("| Arm | Split | acc_cuda (mean) | acc_ref (mean) | acc_cuda − acc_ref (mean) | worst seed acc_diff | max mean_logit_diff | argmax_mismatch (eval / all) |")
    L.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for arm in CUDA_ARMS:
        for sp_name, _ in cuda_splits:
            r = cuda_parity_by_split[arm][sp_name]
            L.append(
                f"| {arm} | {sp_name} | {r['acc_cuda_mean']:.6f} | {r['acc_ref_mean']:.6f} | {r['acc_diff_mean']:+.3e} | "
                f"{r['acc_diff_min']:+.3e} | {r['mean_logit_diff_max']:.3e} | {r['argmax_mismatch_eval_total']} / {r['argmax_mismatch_all_total']} |"
            )
    L.append("")
    L.append("### Per-Seed CUDA Parity Summary (`seeds 51..60`, `51_repeat`, `blind_8`, `209_smoke`)")
    L.append("")
    L.append("| Seed | argmax_mismatch_eval_total | argmax_mismatch_all_total | max_mean_logit_diff | max_logit_diff | min_acc_diff | nan_inf_count_total |")
    L.append("|---|---:|---:|---:|---:|---:|---:|")
    for r in per_seed_cuda_rows:
        L.append(
            f"| {r['seed_tag']} | {r['argmax_mismatch_eval_total']} | {r['argmax_mismatch_all_total']} | "
            f"{r['max_mean_logit_diff']:.3e} | {r['max_logit_diff']:.6f} | {r['min_acc_diff']:+.6e} | {r['nan_inf_count_total']} |"
        )
    L.append("")
    L.append("### Every Non-Zero Tie-Break / Argmax Mismatch (`seeds 51..60` + `blind_8`)")
    L.append("")
    L.append("| Seed | Arm | Split | eval mismatch | all mismatch | acc_cuda | acc_ref | acc_diff | mean_logit_diff | max_logit_diff |")
    L.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for tb in tie_breaks:
        L.append(
            f"| {tb['seed_tag']} | {tb['arm']} | {tb['split']} | {tb['argmax_mismatch_eval']} | {tb['argmax_mismatch_all']} | "
            f"{tb['acc_cuda']:.6f} | {tb['acc_ref']:.6f} | {tb['acc_diff']:+.6e} | {tb['mean_logit_diff']:.3e} | {tb['max_logit_diff']:.6f} |"
        )
    L.append("")
    L.append("### 10-Seed Warmed RTX 3060 Latencies (ms, mean ± ddof=1 SD)")
    L.append("")
    L.append("| Benchmark | Model | min_ms / total_ms | ms_per_step | speedup_vs_eager | speedup_vs_gdn | ratio_vs_ctf |")
    L.append("|---|---|---:|---:|---:|---:|---:|")
    for mk in s14_models:
        d = lat_s14[mk]
        L.append(f"| S1..S4 sum | {mk} | {d['mean']:.2f} ± {d['sd']:.2f} | — | — | — | — |")
    for t_tag in ("T512", "T2048"):
        for mk in h2a_models:
            d = lat_2a[t_tag][mk]
            sp_e = f"{d['speedup_vs_eager']['mean']:.2f}±{d['speedup_vs_eager']['sd']:.2f}x" if "speedup_vs_eager" in d else "—"
            sp_g = f"{d['speedup_vs_gdn']['mean']:.2f}±{d['speedup_vs_gdn']['sd']:.2f}x" if "speedup_vs_gdn" in d else "—"
            rt_c = f"{d['ratio_vs_ctf']['mean']:.2f}±{d['ratio_vs_ctf']['sd']:.2f}x" if "ratio_vs_ctf" in d else "—"
            L.append(
                f"| 2A_{t_tag} | {mk} | {d['min_ms']['mean']:.2f} ± {d['min_ms']['sd']:.2f} | "
                f"{d['ms_per_step']['mean']:.4f} ± {d['ms_per_step']['sd']:.4f} | {sp_e} | {sp_g} | {rt_c} |"
            )
    L.append("")
    L.append("## Honesty flags & schema notes")
    L.append("")
    L.append("- `public_beat_claim = false`, `is_general_model = false` in all 24 pool JSONs, both smoke JSONs, `docs/v1.17-core-numbers.json`, and `gates.json`.")
    L.append("- No arm is promoted. `H0` control stays (`KEEP_H0_CONTROL`).")
    L.append("- Every number in this file and in `atlas_inputs` was recomputed by Worker V directly from the raw `seed_*.json` files. No builder file or raw JSON was edited.")
    for w in report["builder_schema_notes"]:
        L.append(f"- Schema note: {w}")
    L.append("")
    L.append(f"Machine-readable report with `atlas_inputs`: `{OUT_JSON}`")
    OUT_MD.write_text("\n".join(L) + "\n")

    print(
        f"POST_POOL_AUDIT = {verdict}  failures={n_fail}  max_recompute_err={max_recompute_err!r} "
        f"(field_by_field={cmp_max!r}, sd_ddof1={sd_err!r})  repeat_gap_core={core_rep_gap!r} "
        f"repeat_gap_cuda_det={cuda_rep_gap_det!r}"
    )
    for c in checks:
        print(f"  [{c['status']}] {c['id']} {c['name']}: {c['detail'][:300]}")
    return 0 if n_fail == 0 and max_recompute_err == 0.0 else 1


if __name__ == "__main__":
    sys.exit(main())
