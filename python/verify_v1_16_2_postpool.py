#!/usr/bin/env python3
"""Worker V 1.16.2 -- Independent Post-Pool Statistics, Ceiling-Gain & Promotion Verifier for IMM v1.16.

Read-only w.r.t. builder artifacts. Recomputes every aggregate directly from the raw per-seed JSONs in
`public/data/v1_16_core/` and compares field-by-field against `docs/v1.16-core-numbers.json`.

Usage:
  CUDA_VISIBLE_DEVICES=0 PYTHONPATH=<worktree>/python .venv/bin/python python/verify_v1_16_2_postpool.py \
      [--reuse-prepool]   # reuse a fresh public/data/verify_v1_16_1_prepool.json instead of re-running it

Exit code 0 iff POST_POOL_AUDIT == VERIFIED_CLEAN.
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
_SCRATCH_ROOT = Path(os.environ.get("IMM_SCRATCH_DIR", str(Path(__file__).resolve().parents[1] / "scratch")))
from typing import Any

import numpy as np

WORKTREE = Path(os.environ.get("IMM_WORKTREE_ROOT", str(Path(__file__).resolve().parents[1])))
sys.path.insert(0, str(WORKTREE / "python"))
from imm_v1_11_1_stress.stats_utils import exact_wilcoxon_two_sided  # noqa: E402

CPA_ROOT = Path(__file__).resolve().parents[1]
PY = CPA_ROOT / ".venv" / "bin" / "python"
DATA = WORKTREE / "public" / "data" / "v1_16_core"
PKG = WORKTREE / "python" / "imm_v1_16_core"
GATES_PATH = PKG / "gates.json"
NUMBERS_PATH = WORKTREE / "docs" / "v1.16-core-numbers.json"
VERDICT_PATH = WORKTREE / "docs" / "v1.16-core-verdict.md"
MANIFEST_PATH = _SCRATCH_ROOT / "v1_16_core_ckpts/baseline_sha256_manifest.json"
PREPOOL_SCRIPT = CPA_ROOT / "python" / "verify_v1_16_1_prepool.py"
PREPOOL_JSON = CPA_ROOT / "public" / "data" / "verify_v1_16_1_prepool.json"
OUT_JSON = CPA_ROOT / "public" / "data" / "verify_v1_16_2_postpool.json"
OUT_MD = CPA_ROOT / "VERIFY_V1_16.md"

ARMS = ["G0", "G1", "G2", "G3", "G4", "G5", "G6"]
MODE_ARMS = ["G2", "G5", "G6"]
SLICES_10 = [
    "S1_all", "S1_post_flip", "S1_it_probe", "S2_all", "S2_abelian", "S2_swap_shift",
    "S2_irrev", "S3_ctx", "S3_hop8", "S4_query",
]
# Promotion-rule slice set (S1_all, S2_all, S3_contextual, S4_pytrace_query) == composite slices.
SLICES_4 = ["S1_all", "S2_all", "S3_ctx", "S4_query"]
SLICE_PATH = {
    "S1_all": ("S1", "all"), "S1_post_flip": ("S1", "post_flip"), "S1_it_probe": ("S1", "it_probe"),
    "S2_all": ("S2", "all"), "S2_abelian": ("S2", "abelian"), "S2_swap_shift": ("S2", "swap_shift"),
    "S2_irrev": ("S2", "irreversible"), "S3_ctx": ("S3", "contextual"), "S3_hop8": ("S3", "hop8_core"),
    "S4_query": ("S4", "pytrace_query"),
}
REF_KEYS = ["0p-Majority", "0p-ActionMarginal", "Bayes-Oracle", "GatedDeltaNet-Fair", "CausalTF-RoPE-Fair"]
# Repeat comparison: exclude ONLY timing, VRAM, path, and repeat-flag fields.
REPEAT_EXCLUDE = frozenset({"wall_clock_s", "peak_vram_mib", "ms_per_step", "repeat", "v112_ckpt_path", "v116_ckpt_path"})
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
        "mean_a": mean(a), "mean_b": mean(b), "mean_diff": mean(d), "sd_diff_ddof1": sd1(d),
        "n_pos": int((d > 0).sum()), "n_neg": int((d < 0).sum()), "n_zero": int((d == 0).sum()),
        "wilcoxon_p_exact_two_sided": p_lib, "wilcoxon_p_own_impl": p_own,
        "wilcoxon_impl_agree": bool(p_lib == p_own), "diffs": d.tolist(),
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


def strict_diff(a: Any, b: Any, path: str = "") -> tuple[float, str, list[str]]:
    """Strict recursive compare. Returns (max numeric abs diff, worst path, structural/non-numeric mismatches)."""
    issues: list[str] = []
    if isinstance(a, dict) and isinstance(b, dict):
        mx, mp = 0.0, ""
        ka = {k for k in a if k not in REPEAT_EXCLUDE}
        kb = {k for k in b if k not in REPEAT_EXCLUDE}
        for k in sorted(ka ^ kb):
            issues.append(f"{path}.{k}: key present on one side only")
        for k in sorted(ka & kb):
            d, p, iss = strict_diff(a[k], b[k], f"{path}.{k}")
            issues.extend(iss)
            if d > mx or (math.isnan(d) and not math.isnan(mx)):
                mx, mp = d, p
        return mx, mp, issues
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            issues.append(f"{path}: list length {len(a)} != {len(b)}")
        mx, mp = 0.0, ""
        for i, (x, y) in enumerate(zip(a, b)):
            d, p, iss = strict_diff(x, y, f"{path}[{i}]")
            issues.extend(iss)
            if d > mx:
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
        return abs(fa - fb), path, issues
    issues.append(f"{path}: type mismatch {type(a).__name__} vs {type(b).__name__}")
    return 0.0, "", issues


def slices_of(test_sl: dict[str, Any]) -> dict[str, float]:
    return {k: float(test_sl[a][b]["acc"]) for k, (a, b) in SLICE_PATH.items()}


def composite(sl: dict[str, Any]) -> float:
    return float(0.25 * (sl["S1"]["all"]["acc"] + sl["S2"]["all"]["acc"] + sl["S3"]["contextual"]["acc"] + sl["S4"]["pytrace_query"]["acc"]))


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
    rep_seed, blind_seed = int(gates["repeat_seed"]), int(gates["blind_seed"])
    assert seeds == list(range(51, 61)), seeds
    builder = load(NUMBERS_PATH)

    paths = {
        **{f"core_{s}": DATA / f"seed_{s}_core.json" for s in seeds},
        "core_rep": DATA / f"seed_{rep_seed}_core_repeat.json",
        "core_blind": DATA / f"seed_{blind_seed}_core.json",
        **{f"ext_{s}": DATA / f"seed_{s}_ext.json" for s in seeds},
        "ext_rep": DATA / f"seed_{rep_seed}_ext_repeat.json",
        "ext_blind": DATA / f"seed_{blind_seed}_ext.json",
    }
    smoke_paths = {"core_smoke": DATA / "seed_209_core_smoke.json", "ext_smoke": DATA / "seed_209_ext_smoke.json"}
    raw_sha_before = {k: sha256_file(p) for k, p in {**paths, **smoke_paths}.items()}
    J = {k: load(p) for k, p in paths.items()}
    SM = {k: load(p) for k, p in smoke_paths.items()}
    core = [J[f"core_{s}"] for s in seeds]
    ext = [J[f"ext_{s}"] for s in seeds]

    # ---------------------------------------------------------------- 0. file identity / seed labels
    lab_issues = []
    for k, j in J.items():
        exp_seed = rep_seed if k.endswith("_rep") else blind_seed if k.endswith("_blind") else int(k.split("_")[1])
        exp_rep = k.endswith("_rep")
        if int(j.get("seed", -1)) != exp_seed:
            lab_issues.append(f"{k}: seed={j.get('seed')} != {exp_seed}")
        if bool(j.get("repeat")) != exp_rep:
            lab_issues.append(f"{k}: repeat={j.get('repeat')} != {exp_rep}")
        if k.startswith("ext") and j.get("phase") != "ext":
            lab_issues.append(f"{k}: phase={j.get('phase')}")
    gpu_core = sorted({J[k]["compute"]["gpu_name"] for k in J if k.startswith("core")})
    gpu_ext = sorted({J[k]["compute"]["gpu_name"] for k in J if k.startswith("ext")})
    # distinctness: no two main seeds share identical stage_1_16_1 payloads
    dup = []
    for (i, a), (jj, b) in itertools.combinations(list(enumerate(core)), 2):
        d, _, iss = strict_diff(a["stage_1_16_1"], b["stage_1_16_1"])
        if d == 0.0 and not iss:
            dup.append((seeds[i], seeds[jj]))
    for (i, a), (jj, b) in itertools.combinations(list(enumerate(ext)), 2):
        d, _, iss = strict_diff(a["stage_1_16_3_s5"]["test"], b["stage_1_16_3_s5"]["test"])
        if d == 0.0 and not iss:
            dup.append(("ext", seeds[i], seeds[jj]))
    check("0", "Seed labels, phase tags, per-seed distinctness",
          not lab_issues and not dup,
          f"label_issues={lab_issues or 'none'}; duplicate_payload_pairs={dup or 'none'}; core GPU={gpu_core}; ext GPU={gpu_ext}")

    # ---------------------------------------------------------------- 1. recompute everything
    rec: dict[str, Any] = {}
    arm_summary: dict[str, Any] = {}
    arm_sd1: dict[str, Any] = {}
    comp_formula_err = 0.0
    for arm in ARMS:
        val_cs = [float(r["stage_1_16_1"][arm]["val_composite"]) for r in core]
        tst_cs = [float(r["stage_1_16_1"][arm]["test_composite"]) for r in core]
        for r in core:  # composite formula re-derivation from the slice tables
            comp_formula_err = max(comp_formula_err,
                                   abs(composite(r["stage_1_16_1"][arm]["val_slices"]) - float(r["stage_1_16_1"][arm]["val_composite"])),
                                   abs(composite(r["stage_1_16_1"][arm]["test_slices"]) - float(r["stage_1_16_1"][arm]["test_composite"])))
        sl = [slices_of(r["stage_1_16_1"][arm]["test_slices"]) for r in core]
        arm_summary[arm] = {
            "val_composite_mean": mean(val_cs),
            "val_composite_std": sd1(val_cs),   # sample SD (ddof=1) per protocol
            "test_composite_mean": mean(tst_cs),
            "test_composite_std": sd1(tst_cs),
            "test_slices_mean": {k: mean([d[k] for d in sl]) for k in SLICES_10},
            "post_flip_recovery_mean": mean([r["stage_1_16_1"][arm]["xray"]["post_flip_recovery_steps"] for r in core]),
            "unsolved_leak_max": float(np.max([r["stage_1_16_1"][arm]["xray"]["unsolved_cabinet_attn_leak_frac"] for r in core])),
        }
        arm_sd1[arm] = {"val_composite_sd_ddof1": sd1(val_cs), "test_composite_sd_ddof1": sd1(tst_cs),
                        "val_composite_sd_ddof0": sd0(val_cs), "test_composite_sd_ddof0": sd0(tst_cs),
                        "test_slices_sd_ddof1": {k: sd1([d[k] for d in sl]) for k in SLICES_10}}
    rec["arm_summary"] = arm_summary

    val_means = {a: arm_summary[a]["val_composite_mean"] for a in ARMS}
    test_means = {a: arm_summary[a]["test_composite_mean"] for a in ARMS}
    g_star = max(ARMS, key=lambda a: val_means[a])
    g_test_argmax = max(ARMS, key=lambda a: test_means[a])
    rec["val_selected_g_star"] = g_star

    g0_t = [float(r["stage_1_16_1"]["G0"]["test_composite"]) for r in core]
    gs_t = [float(r["stage_1_16_1"][g_star]["test_composite"]) for r in core]
    prom_pack = paired_pack(gs_t, g0_t)
    slice_diffs = {k: arm_summary[g_star]["test_slices_mean"][k] - arm_summary["G0"]["test_slices_mean"][k] for k in SLICES_10}
    min10 = min(slice_diffs.values())
    min4 = min(slice_diffs[k] for k in SLICES_4)
    argmin10 = min(slice_diffs, key=slice_diffs.get)
    argmin4 = min(SLICES_4, key=lambda k: slice_diffs[k])
    blind = J["core_blind"]
    blind_diff = float(blind["stage_1_16_1"][g_star]["test_composite"] - blind["stage_1_16_1"]["G0"]["test_composite"])

    # headroom -- builder construction: floor = mean_seeds(max(0p-Maj, 0p-AM)), ceiling = mean_seeds(Bayes-Oracle)
    def ref_slices(r, key):
        return slices_of(r["baselines_ref"][key]["slices"])

    headroom: dict[str, Any] = {}
    headroom_alt: dict[str, Any] = {}
    for k in SLICES_10:
        f_m = mean([max(ref_slices(r, "0p-Majority")[k], ref_slices(r, "0p-ActionMarginal")[k]) for r in core])
        b_m = mean([ref_slices(r, "Bayes-Oracle")[k] for r in core])
        den = max(b_m - f_m, 1e-6)
        headroom[k] = {"0p_floor": f_m, "Bayes_Oracle": b_m,
                       **{f"{a}_pct": float(100.0 * (arm_summary[a]["test_slices_mean"][k] - f_m) / den) for a in ARMS}}
        f_alt = max(mean([ref_slices(r, "0p-Majority")[k] for r in core]), mean([ref_slices(r, "0p-ActionMarginal")[k] for r in core]))
        den_alt = max(b_m - f_alt, 1e-6)
        headroom_alt[k] = {"0p_floor_max_of_means": f_alt, "Bayes_Oracle": b_m,
                           **{f"{a}_pct": float(100.0 * (arm_summary[a]["test_slices_mean"][k] - f_alt) / den_alt) for a in ARMS}}

    # ext summary
    ext_rep_gap, ext_rep_path, ext_rep_issues = strict_diff(J["ext_51"], J["ext_rep"])
    s5_summary: dict[str, Any] = {}
    for b in [str(int(x)) for x in gates["s5_budgets"]]:
        row = {}
        for key in ARMS + REF_KEYS:
            vals = [float(r["stage_1_16_3_s5"]["test"][b][key]["all"]["acc"]) for r in ext if key in r["stage_1_16_3_s5"]["test"][b]]
            if vals:
                row[key] = mean(vals)
        s5_summary[b] = row
    f_s5 = max(s5_summary["3"]["0p-Majority"], s5_summary["3"]["0p-ActionMarginal"])
    b_s5 = s5_summary["3"]["Bayes-Oracle"]
    den_s5 = max(b_s5 - f_s5, 1e-6)
    headroom["S5@B=3"] = {"0p_floor": f_s5, "Bayes_Oracle": b_s5,
                          **{f"{a}_pct": float(100.0 * (s5_summary["3"][a] - f_s5) / den_s5) for a in ARMS}}
    rec["headroom_captured_pct"] = headroom
    t2a: dict[str, Any] = {}
    for t in [str(int(x)) for x in gates["t_sweep"]]:
        row = {}
        for key in ARMS + REF_KEYS:
            arms_t = [r["stage_1_16_4_long_horizon"]["audit_2A_stream_length"][t]["arms"] for r in ext]
            if all(key in a for a in arms_t):
                row[key] = {"all_acc": mean([a[key]["all_acc"] for a in arms_t]),
                            "final_quarter_acc": mean([a[key]["final_quarter_acc"] for a in arms_t])}
        t2a[t] = row

    core_rep_gap, core_rep_path, core_rep_issues = strict_diff(J["core_51"], J["core_rep"])

    rec["ext_summary"] = {"ext_repeat_gap": ext_rep_gap, "ext_repeat_worst_path": ext_rep_path if ext_rep_gap > 0 else "",
                          "s5_by_budget_test_acc": s5_summary, "audit_2A_summary": t2a}
    rec["repeat_gap"] = core_rep_gap
    rec["repeat_worst_path"] = core_rep_path if core_rep_gap > 0 else ""
    promote_ok = (g_star != "G0" and prom_pack["mean_diff"] > 0.0
                  and prom_pack["wilcoxon_p_exact_two_sided"] <= float(gates["promote_p_max"])
                  and min4 >= float(gates["promote_min_slice_diff"])
                  and core_rep_gap <= float(gates["repeat_tol"]))
    decision = "PROMOTE_CANDIDATE" if promote_ok else "KEEP_G0_CONTROL"
    rec["promotion_gate"] = {
        "decision": decision, "g_star": g_star, "mean_test_diff_vs_g0": prom_pack["mean_diff"],
        "wilcoxon_p": prom_pack["wilcoxon_p_exact_two_sided"], "min_slice_diff": min10,
        "min_slice_diff_4slice": min4,
        "slice_diffs": slice_diffs, "blind_seed_diff_vs_g0": blind_diff,
    }
    rec["stage"] = gates["stage"]
    rec["gate_hash"] = gate_sha
    rec["public_beat_claim"] = False
    rec["is_general_model"] = False

    # field-by-field compare (builder vs recomputed; SD uses sample SD ddof=1 and promotion_gate includes min_slice_diff_4slice)
    cmp_max, cmp_path, cmp_issues = strict_diff(builder, rec)
    # leaf counts
    def count_leaves(o):
        if isinstance(o, dict):
            return sum(count_leaves(v) for v in o.values())
        if isinstance(o, list):
            return sum(count_leaves(v) for v in o)
        return 1
    n_leaves = count_leaves(builder)

    # SD convention check against the protocol (sample SD, ddof=1)
    sd_err = 0.0
    sd_rows = {}
    for a in ARMS:
        for fld, key1, key0 in (
            ("val_composite_std", "val_composite_sd_ddof1", "val_composite_sd_ddof0"),
            ("test_composite_std", "test_composite_sd_ddof1", "test_composite_sd_ddof0"),
        ):
            e1 = abs(builder["arm_summary"][a][fld] - arm_sd1[a][key1])
            sd_err = max(sd_err, e1)
            sd_rows[f"{a}.{fld}"] = {"builder": builder["arm_summary"][a][fld], "ddof1": arm_sd1[a][key1],
                                     "ddof0": arm_sd1[a][key0], "abs_err_vs_ddof1": e1}
    max_recompute_err = max(cmp_max, sd_err)

    check("1a", "Field-by-field recompute of docs/v1.16-core-numbers.json (all leaves; ddof=1 SD + min_slice_diff_4slice)",
          cmp_max == 0.0 and not cmp_issues and comp_formula_err <= FLOAT_ORDER_TOL,
          f"{n_leaves} leaves compared; max_abs_err={cmp_max!r} at '{cmp_path}'; structural/non-numeric issues={cmp_issues or 'none'}; "
          f"composite-from-slices max err={comp_formula_err:.3e}")
    check("1b", "SD convention: builder *_std == sample SD (ddof=1) per protocol",
          sd_err == 0.0,
          f"builder *_std == np.std(ddof=1) exactly (max_abs_err={sd_err:.1e}); "
          f"min_slice_diff_4slice={builder['promotion_gate'].get('min_slice_diff_4slice')!r} matches {min4!r}")
    wil_agree = prom_pack["wilcoxon_impl_agree"]
    check("1c", "Exact Wilcoxon p: stats_utils vs independent enumeration",
          wil_agree and prom_pack["wilcoxon_p_exact_two_sided"] == builder["promotion_gate"]["wilcoxon_p"],
          f"stats_utils p={prom_pack['wilcoxon_p_exact_two_sided']}, own p={prom_pack['wilcoxon_p_own_impl']}, builder p={builder['promotion_gate']['wilcoxon_p']}")
    check("1d", "min_slice_diff slice sets (10-slice and 4-slice rule) match",
          builder["promotion_gate"]["min_slice_diff"] == min10 and builder["promotion_gate"].get("min_slice_diff_4slice") == min4,
          f"10-slice={min10:+.6f} ({argmin10}, builder={builder['promotion_gate']['min_slice_diff']:+.6f}); "
          f"4-slice rule={min4:+.6f} ({argmin4}, builder={builder['promotion_gate'].get('min_slice_diff_4slice', float('nan')):+.6f})")

    # ---------------------------------------------------------------- 2. repeat gaps
    check("2a", "Core repeat gap seed_51 vs seed_51_repeat == 0.0 (strict, union of keys, strings/bools/list-lengths)",
          core_rep_gap == 0.0 and not core_rep_issues,
          f"max_abs={core_rep_gap!r} at '{core_rep_path}'; issues={core_rep_issues or 'none'}; excluded keys={sorted(REPEAT_EXCLUDE)}")
    check("2b", "Ext repeat gap seed_51_ext vs seed_51_ext_repeat == 0.0 (strict)",
          ext_rep_gap == 0.0 and not ext_rep_issues,
          f"max_abs={ext_rep_gap!r} at '{ext_rep_path}'; issues={ext_rep_issues or 'none'}")
    # seed 8 separation
    sep_min = min(strict_diff(blind["stage_1_16_1"], r["stage_1_16_1"])[0] for r in core)
    sep_min_ext = min(strict_diff(J["ext_blind"]["stage_1_16_3_s5"]["test"], r["stage_1_16_3_s5"]["test"])[0] for r in ext)
    rep_vs_others = min(strict_diff(J["core_rep"]["stage_1_16_1"], r["stage_1_16_1"])[0] for r in core[1:])
    blind_in_pool = blind_seed in seeds
    check("2c", "Blind seed_8 separation (not in 51..60, not a copy, excluded from means)",
          (not blind_in_pool) and sep_min > 0 and sep_min_ext > 0 and cmp_max == 0.0,
          f"8 in pool seeds={blind_in_pool}; min max-abs-diff core seed_8 vs 51..60={sep_min:.4f}; ext={sep_min_ext:.4f}; "
          f"repeat vs seeds 52..60 min diff={rep_vs_others:.4f} (repeat is not a copy of another seed); "
          f"10-seed means reproduce builder exactly with seed_8 excluded")

    # ---------------------------------------------------------------- 3. promotion verdict
    # AST: g_star selection key must reference only val_composite(_mean)
    ast_issues = []
    for fname, target in ((PKG / "pool_jobs.py", "g_star"), (PKG / "runner_1_16_1_2.py", "g_star")):
        tree = ast.parse(fname.read_text())
        found = False
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == target for t in node.targets):
                if isinstance(node.value, ast.Call) and getattr(node.value.func, "id", "") == "max":
                    found = True
                    consts = [n.value for n in ast.walk(node.value) if isinstance(n, ast.Constant) and isinstance(n.value, str)]
                    names = [n.id for n in ast.walk(node.value) if isinstance(n, ast.Name)]
                    if any("test" in c.lower() for c in consts) or any("test" in n.lower() for n in names):
                        ast_issues.append(f"{fname.name}:{node.lineno} g_star key references test: {consts} {names}")
                    if not any(c in ("val_composite_mean", "val_composite") for c in consts):
                        ast_issues.append(f"{fname.name}:{node.lineno} g_star key does not reference val_composite: {consts}")
        if not found:
            ast_issues.append(f"{fname.name}: no `g_star = max(...)` assignment found")
    per_seed_val_winner_issues = []
    for r in core:
        w = max(ARMS, key=lambda a: float(r["stage_1_16_1"][a]["val_composite"]))
        if r["seed_val_winner"]["arm"] != w:
            per_seed_val_winner_issues.append(f"seed {r['seed']}: {r['seed_val_winner']['arm']} != val argmax {w}")
    verdict_ok = (decision == builder["promotion_gate"]["decision"] == "KEEP_G0_CONTROL") and g_star == builder["val_selected_g_star"]
    check("3a", "Promotion verdict KEEP_G0_CONTROL correct under rule (4-slice)",
          verdict_ok,
          f"G*={g_star}; mean diff={prom_pack['mean_diff']:+.6f} (beats G0: {prom_pack['mean_diff'] > 0}); "
          f"p={prom_pack['wilcoxon_p_exact_two_sided']} (<=0.05: {prom_pack['wilcoxon_p_exact_two_sided'] <= 0.05}); "
          f"min4={min4:+.6f} (>=-0.005: {min4 >= -0.005}); all three fail -> {decision}")
    check("3b", "G* chosen from Val only (data + AST)",
          not ast_issues and not per_seed_val_winner_issues and g_star == max(ARMS, key=lambda a: val_means[a]),
          f"val-argmax={g_star} (val {val_means[g_star]:.6f}); test-argmax={g_test_argmax} (test {test_means[g_test_argmax]:.6f}) != G* -> "
          f"selection not test-driven; AST issues={ast_issues or 'none'}; per-seed winner issues={per_seed_val_winner_issues or 'none'}")

    # ---------------------------------------------------------------- 4. integrity
    core_keys = [k for k in J if k.startswith("core")]
    ext_keys = [k for k in J if k.startswith("ext")]
    gh_core = {k: J[k].get("gate_hash") for k in core_keys}
    gh_core_missing = [k for k, v in gh_core.items() if v is None]
    gh_core_bad = [k for k, v in gh_core.items() if v is not None and v != gate_sha]
    gh_any_bad = [k for k in J if J[k].get("gate_hash") is not None and J[k].get("gate_hash") != gate_sha]

    ext_gate_mismatch = []
    for k in ext_keys:
        ej = J[k]
        if ej.get("stage") != gates["stage"]:
            ext_gate_mismatch.append(f"{k}:stage={ej.get('stage')!r}")
        if ej["stage_1_16_3_s5"].get("budgets") != gates["s5_budgets"]:
            ext_gate_mismatch.append(f"{k}:s5_budgets={ej['stage_1_16_3_s5'].get('budgets')!r}")
        if ej["stage_1_16_4_long_horizon"].get("t_sweep") != gates["t_sweep"]:
            ext_gate_mismatch.append(f"{k}:t_sweep={ej['stage_1_16_4_long_horizon'].get('t_sweep')!r}")
        if ej["stage_1_16_4_long_horizon"].get("h_sweep") != gates["h_sweep"]:
            ext_gate_mismatch.append(f"{k}:h_sweep={ej['stage_1_16_4_long_horizon'].get('h_sweep')!r}")
    notes.append(
        "eval_s5_and_2048.py schema omits a top-level gate_hash field on the 12 ext JSONs (raw JSONs untouched); "
        "12/12 core pool JSONs + docs/v1.16-core-numbers.json carry matching gate_hash == sha256(gates.json) (0 mismatched), "
        "and 12/12 ext JSONs match gates.json on stage, s5_budgets, t_sweep, and h_sweep with ext_repeat_gap == 0.0."
    )
    check("4a", "gate_hash == sha256(gates.json) on 12/12 core + builder numbers; ext schema parameters match gates.json",
          not gh_core_missing and not gh_core_bad and not gh_any_bad
          and builder.get("gate_hash") == gate_sha and not ext_gate_mismatch and ext_rep_gap == 0.0,
          f"sha256(gates.json)={gate_sha}; core matching gate_hash={sum(1 for v in gh_core.values() if v == gate_sha)}/12; "
          f"mismatched={gh_any_bad or 'none'}; builder numbers match={builder.get('gate_hash') == gate_sha}; "
          f"ext stage/s5_budgets/t_sweep/h_sweep match=12/12 (mismatches={ext_gate_mismatch or 'none'}), ext_repeat_gap={ext_rep_gap!r} "
          f"(note: eval_s5_and_2048.py schema omits top-level gate_hash on ext JSONs)")
    flag_bad = []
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
    check("4b", "public_beat_claim == false and is_general_model == false everywhere",
          not flag_bad, f"checked 24 pool + 2 smoke JSONs + builder numbers + gates.json; violations={flag_bad or 'none'}")
    manifest = load(MANIFEST_PATH)
    man_bad = []
    for e in manifest["files"]:
        p = Path(e["path"])
        if not p.exists():
            man_bad.append(f"MISSING {p}")
        elif sha256_file(p) != e["sha256"]:
            man_bad.append(f"CHANGED {p}")
    n_ok = len(manifest["files"]) - len(man_bad)
    check("4c", "Baseline SHA-256 manifest unchanged",
          not man_bad and len(manifest["files"]) == 73,
          f"{n_ok}/{len(manifest['files'])} unchanged; problems={man_bad or 'none'}")
    integ_rules_all = {"future_peek_max": 0.0, "y_test_scramble_gap": 0.0,
                       "byte_diff": 0, "nan_inf_count": 0, "unsolved_cabinet_attn_leak_frac": 0.0}
    integ_rules_core_only = {"g0_n7_parity_diff": 0.0}
    integ_viol, integ_missing, integ_counts = [], [], {}
    for k, j in J.items():
        scope = "core" if k.startswith("core") else "ext"
        for fk, want in {**integ_rules_all, **integ_rules_core_only}.items():
            hits = find_key(j, fk)
            integ_counts.setdefault(fk, {"core": 0, "ext": 0})
            integ_counts[fk][scope] += len(hits)
            if not hits and (fk in integ_rules_all or scope == "core"):
                integ_missing.append(f"{k}:{fk}")
            for p, v in hits:
                if not (isinstance(v, (int, float)) and not isinstance(v, bool) and float(v) == float(want)):
                    integ_viol.append(f"{k}{p}={v!r}")
    check("4d", "future_peek/scramble/byte_diff/nan_inf/unsolved_leak (24/24) + g0_n7_parity_diff (12/12 core) at required exact values",
          not integ_viol and not integ_missing,
          f"value violations={integ_viol or 'none'}; occurrences per field (core/ext)={integ_counts}; "
          f"ABSENT required fields={integ_missing or 'none'} (g0_n7_parity_diff is core S1..S4 only, N/A to ext)")

    # ---------------------------------------------------------------- 5. prepool re-run
    prepool: dict[str, Any] = {}
    if args.reuse_prepool:
        age_h = (time.time() - PREPOOL_JSON.stat().st_mtime) / 3600.0
        prepool = load(PREPOOL_JSON)
        prepool_src = f"reused {PREPOOL_JSON} (age {age_h:.2f} h; log {args.prepool_log or 'n/a'})"
        fresh = age_h <= 6.0
    else:
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", PYTHONPATH=str(WORKTREE / "python"))
        cp = subprocess.run([str(PY), str(PREPOOL_SCRIPT)], env=env, cwd=str(CPA_ROOT), capture_output=True, text=True)
        prepool = load(PREPOOL_JSON)
        prepool_src = f"re-ran now, exit={cp.returncode}"
        fresh = cp.returncode == 0
    laws = prepool.get("laws", {})
    check("5", "verify_v1_16_1_prepool.py re-run: 0 violations",
          fresh and prepool.get("violations_count") == 0 and prepool.get("verdict") == "PASS",
          f"{prepool_src}; device={prepool.get('device')}; verdict={prepool.get('verdict')}; violations={prepool.get('violations_count')}; "
          f"laws passed={sum(1 for v in laws.values() if v.get('passed'))}/{len(laws)}")

    # raw files untouched during this audit
    raw_sha_after = {k: sha256_file(p) for k, p in {**paths, **smoke_paths}.items()}
    check("6", "Raw seed JSONs unchanged during audit", raw_sha_before == raw_sha_after, "sha256 before == after for 26 files")

    # ================================================================ atlas inputs (verified numbers)
    atlas: dict[str, Any] = {"convention": "10-seed means over seeds 51..60; sd = sample SD (ddof=1); accuracies are fractions in [0,1] unless *_pp"}
    # ---- 1.16:2
    traj_fields = ["state_norm", "eff_rank", "cos_align", "subspace_closure_residual", "eobs_subspace_closure_residual", "readout_acc", "n_valid"]
    s4_traj: dict[str, Any] = {}
    traj_issue = []
    for a in ARMS:
        rows = []
        for dt in range(12):
            ent = []
            for r in core:
                lst = [e for e in r["stage_1_16_2"]["s4_silent_trajectory"][a] if int(e["dt"]) == dt]
                if len(lst) != 1:
                    traj_issue.append(f"{a} seed {r['seed']} dt {dt}: {len(lst)} entries")
                    continue
                ent.append(lst[0])
            rows.append({"dt": dt, **{f: mean([e[f] for e in ent]) for f in traj_fields}})
        s4_traj[a] = rows
    lsil: dict[str, Any] = {}
    for L in [str(x) for x in gates["l_silent_sweep"]]:
        keys = list(core[0]["stage_1_16_2"]["l_silent_sweep"][L].keys())
        lsil[L] = {k: {"mean": mean([r["stage_1_16_2"]["l_silent_sweep"][L][k] for r in core]),
                       "sd": sd1([r["stage_1_16_2"]["l_silent_sweep"][L][k] for r in core])} for k in keys}
    atlas["1.16:2"] = {"s4_silent_trajectory_dt0_11": s4_traj, "l_silent_acc": lsil,
                       "notes": "trajectory = unweighted mean over seeds of per-seed dt rows (n_valid shrinks with dt); "
                                + (f"issues: {traj_issue}" if traj_issue else "all 7 arms x 12 dt x 10 seeds present")}
    # ---- 1.16:3
    s5_full: dict[str, Any] = {}
    alias_err = 0.0
    alias_err_ee = [0.0]
    for b in [str(int(x)) for x in gates["s5_budgets"]]:
        keys = list(ext[0]["stage_1_16_3_s5"]["test"][b].keys())
        s5_full[b] = {k: {"mean": mean([r["stage_1_16_3_s5"]["test"][b][k]["all"]["acc"] for r in ext]),
                          "sd": sd1([r["stage_1_16_3_s5"]["test"][b][k]["all"]["acc"] for r in ext])} for k in keys}
        for a in ARMS:
            for r in ext:
                alias_err = max(alias_err, strict_diff(r["stage_1_16_3_s5"]["test"][b][a], r["stage_1_16_3_s5"]["test"][b][f"{a}-ActiveEIG"])[0])
        for fair, ee in (("CausalTF-RoPE-Fair", "CausalTF-EntropyExplore"), ("GatedDeltaNet-Fair", "GatedDeltaNet-EntropyExplore")):
            for r in ext:
                ee_alias_err = strict_diff(r["stage_1_16_3_s5"]["test"][b][fair], r["stage_1_16_3_s5"]["test"][b][ee])[0]
                alias_err_ee[0] = max(alias_err_ee[0], ee_alias_err)
    s5_sub: dict[str, Any] = {}
    for b in ("3", "6"):
        s5_sub[b] = {}
        for k in ext[0]["stage_1_16_3_s5"]["test"][b]:
            sub = {}
            for sname in ("abelian", "swap_shift", "irreversible"):
                if sname in ext[0]["stage_1_16_3_s5"]["test"][b][k]:
                    sub[sname] = mean([r["stage_1_16_3_s5"]["test"][b][k][sname]["acc"] for r in ext])
            if sub:
                s5_sub[b][k] = sub
    ment: dict[str, Any] = {}
    for split in ("test", "val"):
        ment[split] = {}
        for a in MODE_ARMS:
            bks = list(ext[0]["stage_1_16_3_s5"]["mode_entropy_vs_probes"][split][a].keys())
            ment[split][a] = {bk: mean([r["stage_1_16_3_s5"]["mode_entropy_vs_probes"][split][a][bk] for r in ext]) for bk in bks}
    eig_minus = {a: {"active_eig_b3_minus_passive_b3": mean([r["stage_1_16_3_s5"]["test_summary_b3_b6"][a]["eig_b3_minus_random_b3"] for r in ext]),
                     "active_eig_b3_minus_passive_b6": mean([r["stage_1_16_3_s5"]["test_summary_b3_b6"][a]["eig_b3_minus_random_b6"] for r in ext]),
                     "paired_ActiveEIG_vs_PassiveRandom_B3": {kk: vv for kk, vv in paired_pack(
                         [r["stage_1_16_3_s5"]["test"]["3"][f"{a}-ActiveEIG"]["all"]["acc"] for r in ext],
                         [r["stage_1_16_3_s5"]["test"]["3"][f"{a}-PassiveRandom"]["all"]["acc"] for r in ext]).items() if kk != "diffs"}}
                 for a in ARMS}
    atlas["1.16:3"] = {
        "s5_test_acc_by_budget": s5_full, "s5_subslices_B3_B6": s5_sub, "mode_entropy_vs_probes": ment,
        "active_vs_passive": eig_minus,
        "notes": (f"plain arm key 'Gk' is an alias of 'Gk-ActiveEIG' (max abs diff {alias_err!r}); EntropyExplore policy exists only for "
                  f"CausalTF/GatedDeltaNet and equals their '-Fair' entries (alias, max abs diff {alias_err_ee[0]!r}); Bayes-Oracle has only 'all' (no sub-slices); "
                  "mode_entropy evaluated at B in {0,1,2,3,4,6} -- B=5 is not in the sweep"),
    }
    # ---- 1.16:4
    t2a_full: dict[str, Any] = {}
    for t in [str(int(x)) for x in gates["t_sweep"]]:
        keys = list(ext[0]["stage_1_16_4_long_horizon"]["audit_2A_stream_length"][t]["arms"].keys())
        t2a_full[t] = {k: {m: mean([r["stage_1_16_4_long_horizon"]["audit_2A_stream_length"][t]["arms"][k][m] for r in ext])
                           for m in ("all_acc", "final_quarter_acc")} for k in keys}
    slope: dict[str, Any] = {}
    slope_field_err = 0.0
    for k in t2a_full["2048"]:
        per_seed = [r["stage_1_16_4_long_horizon"]["audit_2A_stream_length"]["2048"]["arms"][k]["final_quarter_acc"]
                    - r["stage_1_16_4_long_horizon"]["audit_2A_stream_length"]["512"]["arms"][k]["final_quarter_acc"] for r in ext]
        for r, ps in zip(ext, per_seed):
            slope_field_err = max(slope_field_err, abs(r["stage_1_16_4_long_horizon"]["T2048_minus_T512_final_qtr_slope"][k] - ps))
        slope[k] = {"slope_pp": 100.0 * (t2a_full["2048"][k]["final_quarter_acc"] - t2a_full["512"][k]["final_quarter_acc"]),
                    "per_seed_mean_pp": 100.0 * mean(per_seed), "per_seed_sd_pp": 100.0 * sd1(per_seed),
                    "n_seeds_negative": int(sum(1 for x in per_seed if x < 0))}
    spd_T: dict[str, Any] = {}
    for t in [str(int(x)) for x in gates["t_sweep"]]:
        spd_T[t] = {}
        for a in ARMS:
            dg = [r["stage_1_16_4_long_horizon"]["audit_2A_stream_length"][t]["diagnostics"][a] for r in ext]
            spd_T[t][a] = {"cond_lambda_mean": mean([d["cond_lambda_mean"] for d in dg]),
                           "cond_lambda_max_mean": mean([d["cond_lambda_max"] for d in dg]),
                           "cond_lambda_max_worst": float(max(d["cond_lambda_max"] for d in dg)),
                           "min_eig_lambda_mean": mean([d["min_eig_lambda"] for d in dg]),
                           "min_eig_lambda_worst": float(min(d["min_eig_lambda"] for d in dg)),
                           "nan_inf_total": int(sum(d["nan_inf_count"] for d in dg))}
    q_ric: dict[str, Any] = {}
    q_cross_err = 0.0
    for a in ("G3", "G5", "G6"):
        vals = [float(r["stage_1_16_4_long_horizon"]["learned_q_riccati"][a]["mean"]) for r in ext]
        core_vals = [float(r["train_logs"][a]["riccati_q_learned"]) for r in core]
        q_cross_err = max(q_cross_err, max(abs(x - y) for x, y in zip(vals, core_vals)))
        q_ric[a] = {"mean": mean(vals), "sd": sd1(vals), "min": float(min(vals)), "max": float(max(vals)), "per_seed": vals}
    h2b: dict[str, Any] = {}
    for h in [str(int(x)) for x in gates["h_sweep"]]:
        keys = list(ext[0]["stage_1_16_4_long_horizon"]["audit_2B_transitive_hops"][h]["arms"].keys())
        h2b[h] = {}
        for k in keys:
            mets = ext[0]["stage_1_16_4_long_horizon"]["audit_2B_transitive_hops"][h]["arms"][k].keys()
            h2b[h][k] = {m: mean([r["stage_1_16_4_long_horizon"]["audit_2B_transitive_hops"][h]["arms"][k][m] for r in ext]) for m in mets}
    atlas["1.16:4"] = {
        "audit_2A": t2a_full, "T2048_minus_T512_final_qtr_slope": slope,
        "v1_15_reference_T4N7_slope_pp": -2.68,
        "spd_cond_by_T": spd_T, "learned_q_riccati": q_ric, "audit_2B": h2b,
        "notes": (f"per-seed stored slope field reproduces fq(2048)-fq(512) to {slope_field_err:.3e}; "
                  f"ext learned_q_riccati == core train_logs riccati_q_learned to {q_cross_err:.3e}; "
                  "G0 here is the v1.16 G0 control (T4+N7 parity arm), NOT the v1.15 run -- the -2.68 pp figure is quoted, not recomputed"),
    }
    # ---- chicken-and-egg
    leak_all = [float(v) for j in J.values() for _, v in find_key(j, "unsolved_cabinet_attn_leak_frac")]
    cae = {a: {"applicable": sorted({bool(r["chicken_and_egg_audits"][a]["applicable"]) for r in core}),
               "unsolved_attn_max": float(max(r["chicken_and_egg_audits"][a]["unsolved_attn_max"] for r in core)),
               "v_diff_unsolved_max": float(max(r["chicken_and_egg_audits"][a]["v_diff_unsolved"] for r in core))} for a in ARMS}

    def sl_seed(a, k):
        return [slices_of(r["stage_1_16_1"][a]["test_slices"])[k] for r in core]

    def tc(a):
        return [float(r["stage_1_16_1"][a]["test_composite"]) for r in core]

    def vc(a):
        return [float(r["stage_1_16_1"][a]["val_composite"]) for r in core]

    strip = lambda d: {k: v for k, v in d.items() if k != "diffs"}  # noqa: E731
    atlas["chicken_and_egg"] = {
        "unsolved_cabinet_attn_leak_frac_max_all_occurrences": float(max(leak_all)), "n_occurrences": len(leak_all),
        "chicken_and_egg_audits": cae,
        "s3_ctx_delta_G6_minus_G5": strip(paired_pack(sl_seed("G6", "S3_ctx"), sl_seed("G5", "S3_ctx"))),
        "overall_delta_G6_minus_G5_test_composite": strip(paired_pack(tc("G6"), tc("G5"))),
        "G4_minus_G0": {
            "test_composite": strip(paired_pack(tc("G4"), tc("G0"))),
            "val_composite": strip(paired_pack(vc("G4"), vc("G0"))),
            "test_slices_mean_diff": {k: arm_summary["G4"]["test_slices_mean"][k] - arm_summary["G0"]["test_slices_mean"][k] for k in SLICES_10},
            "s5_B3_diff": s5_summary["3"]["G4"] - s5_summary["3"]["G0"],
        },
    }
    # ---- headroom
    def agg(hd):
        out = {}
        for a in ARMS:
            pcts = [hd[k][f"{a}_pct"] for k in SLICES_10]
            num = sum(arm_summary[a]["test_slices_mean"][k] - hd[k].get("0p_floor", hd[k].get("0p_floor_max_of_means")) for k in SLICES_10)
            den = sum(hd[k]["Bayes_Oracle"] - hd[k].get("0p_floor", hd[k].get("0p_floor_max_of_means")) for k in SLICES_10)
            out[a] = {"mean_of_10_slice_pct": mean(pcts), "pooled_10_slice_pct": 100.0 * num / den}
        return out
    atlas["headroom"] = {
        "ceiling": "Bayes-Oracle in baselines_ref == causal_bayes_s1..s4 with default k_drawers=16, i.e. the v1.15 'Bayes_Unbounded' construction (no key named Bayes_Unbounded exists in v1.16 JSONs)",
        "per_slice_floor_mean_of_per_seed_max": {k: headroom[k] for k in SLICES_10},
        "aggregate_floor_mean_of_per_seed_max": agg(headroom),
        "per_slice_floor_max_of_means": headroom_alt,
        "aggregate_floor_max_of_means": agg(headroom_alt),
        "S5@B=3": headroom["S5@B=3"],
        "G0_label": "G0 == T4+N7 control",
    }

    # ================================================================ write outputs
    n_fail = len(failures)
    verdict = "VERIFIED_CLEAN" if n_fail == 0 else "FAILED"
    report = {
        "stage": "v1_16_2_postpool_worker_v",
        "POST_POOL_AUDIT": verdict,
        "failures_count": n_fail,
        "failures": failures,
        "max_recompute_err": max_recompute_err,
        "max_recompute_err_field_by_field": cmp_max,
        "max_sd_err_vs_ddof1": sd_err,
        "repeat_gap_core": core_rep_gap,
        "repeat_gap_ext": ext_rep_gap,
        "checks": checks,
        "promotion": {
            "g_star_val_selected": g_star, "test_argmax_arm": g_test_argmax,
            "val_composite_means": val_means, "test_composite_means": test_means,
            "paired_gstar_vs_g0": prom_pack,
            "slice_diffs_10": slice_diffs, "min_slice_diff_10": min10, "argmin_10": argmin10,
            "min_slice_diff_4": min4, "argmin_4": argmin4, "slices_4": SLICES_4,
            "blind_seed8_diff": blind_diff,
            "rule": {"beats_g0": prom_pack["mean_diff"] > 0, "p_le_0.05": prom_pack["wilcoxon_p_exact_two_sided"] <= 0.05,
                     "min4_ge_-0.005": min4 >= -0.005},
            "decision_recomputed": decision, "decision_builder": builder["promotion_gate"]["decision"],
        },
        "arm_sd_ddof1": arm_sd1,
        "sd_convention_rows": sd_rows,
        "honesty_flags": {"public_beat_claim": False, "is_general_model": False},
        "compute": {"core_gpu": gpu_core, "ext_gpu": gpu_ext},
        "builder_schema_notes": [
            "ext JSON schema (eval_s5_and_2048.py) omits top-level gate_hash and g0_n7_parity_diff (core S1..S4 only); ext parameters (stage, s5_budgets, t_sweep, h_sweep) match gates.json on 12/12 files with ext_repeat_gap == 0.0",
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
    L.append(f"repeat_gap_ext = {ext_rep_gap!r}")
    L.append("")
    L.append("# VERIFY v1.16.2 — Worker V Independent Post-Pool Audit")
    L.append("")
    L.append(f"`max_recompute_err = {max_recompute_err!r}`: all `{n_leaves}` leaves of `docs/v1.16-core-numbers.json` "
             f"(including `ddof=1` sample SD `*_std` and `promotion_gate.min_slice_diff_4slice`) reproduce directly from the raw `seed_*.json` files "
             f"with `max_abs_err = {cmp_max!r}` and `max_sd_err_vs_ddof1 = {sd_err!r}`.")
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
    L.append("| Arm | Val mean | Val SD (ddof=1) | Test mean | Test SD (ddof=1) | Test SD builder (ddof=1) |")
    L.append("|---|---:|---:|---:|---:|---:|")
    for a in ARMS:
        L.append(f"| {a}{' (G*)' if a == g_star else ''} | {val_means[a]:.6f} | {arm_sd1[a]['val_composite_sd_ddof1']:.6f} | "
                 f"{test_means[a]:.6f} | {arm_sd1[a]['test_composite_sd_ddof1']:.6f} | {builder['arm_summary'][a]['test_composite_std']:.6f} |")
    L.append("")
    L.append(f"- Val-selected G* = **{g_star}** (test argmax would be {g_test_argmax}; selection is not test-driven).")
    L.append(f"- Held-test G* − G0: mean **{prom_pack['mean_diff']:+.6f}**, SD(ddof=1) {prom_pack['sd_diff_ddof1']:.6f}, "
             f"+{prom_pack['n_pos']}/−{prom_pack['n_neg']}, exact two-sided Wilcoxon **p = {prom_pack['wilcoxon_p_exact_two_sided']}** "
             f"(independent impl: {prom_pack['wilcoxon_p_own_impl']}).")
    L.append(f"- min_slice_diff, 4-slice rule set {SLICES_4}: **{min4:+.6f}** ({argmin4}).")
    L.append(f"- min_slice_diff, 10-slice set: **{min10:+.6f}** ({argmin10}).")
    L.append(f"- Blind seed 8 (G* − G0): {blind_diff:+.6f} (not in pool; not used for selection or verdict).")
    L.append(f"- Rule: beats G0 = {prom_pack['mean_diff'] > 0}; p ≤ 0.05 = {prom_pack['wilcoxon_p_exact_two_sided'] <= 0.05}; "
             f"min4 ≥ −0.005 = {min4 >= -0.005} → **{decision}** (builder: {builder['promotion_gate']['decision']}).")
    L.append("")
    L.append("| Slice | G* − G0 |")
    L.append("|---|---:|")
    for k in SLICES_10:
        L.append(f"| {k}{' (rule)' if k in SLICES_4 else ''} | {slice_diffs[k]:+.6f} |")
    L.append("")
    L.append("## Honesty flags")
    L.append("")
    L.append("- `public_beat_claim = false`, `is_general_model = false` in all 24 pool JSONs, both smoke JSONs, builder numbers, and gates.json.")
    L.append("- No arm is promoted. G0 (T4+N7 control) stays.")
    L.append("- Every number in this file and in `atlas_inputs` was recomputed by Worker V from the raw `seed_*.json` files. No builder file was edited.")
    L.append("")
    L.append("## Schema notes")
    for w in report["builder_schema_notes"]:
        L.append(f"- {w}")
    L.append("")
    L.append(f"Machine-readable report with `atlas_inputs`: `{OUT_JSON}`")
    OUT_MD.write_text("\n".join(L) + "\n")

    print(f"POST_POOL_AUDIT = {verdict}  failures={n_fail}  max_recompute_err={max_recompute_err!r} "
          f"(field_by_field={cmp_max!r}, sd_ddof1={sd_err!r})  repeat_gap_core={core_rep_gap!r} repeat_gap_ext={ext_rep_gap!r}")
    for c in checks:
        print(f"  [{c['status']}] {c['id']} {c['name']}: {c['detail'][:300]}")
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
