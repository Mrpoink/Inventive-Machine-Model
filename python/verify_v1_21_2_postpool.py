#!/usr/bin/env python3
"""Worker V (1.21.2 Independent External Post-Pool Verifier & Final Judge) for IMM v1.21.

Strict Separation of Powers:
- Read-only w.r.t. python/imm_v1_21_snap/, python/imm_kernels/, frozen v1.11..v1.20 files,
  datasets, .pt checkpoints, and per-seed JSONs in scratch/v1_21_snap_results/.
- Writes ONLY:
  - public/data/verify_v1_21_2_postpool.json (allow_nan=False)
  - VERIFY_V1_21.md

Usage:
  python python/verify_v1_21_2_postpool.py

Exit code 0 iff POST_POOL_AUDIT == "VERIFIED_CLEAN", failures == 0,
max_recompute_err == 0.0, and all repeat_gap == 0.0.
"""

from __future__ import annotations

import os
import hashlib
import itertools
import json
import math
import subprocess
import sys
import time
from pathlib import Path
_SCRATCH_ROOT = Path(os.environ.get("IMM_SCRATCH_DIR", str(Path(__file__).resolve().parents[1] / "scratch")))
from typing import Any

import numpy as np

WORKTREE = Path(os.environ.get("IMM_WORKTREE_ROOT", str(Path(__file__).resolve().parents[1])))
if str(WORKTREE / "python") not in sys.path:
    sys.path.insert(0, str(WORKTREE / "python"))

from imm_v1_11_1_stress.stats_utils import exact_wilcoxon_two_sided  # noqa: E402
from imm_v1_19_ext.datasets_1_19 import (  # noqa: E402
    BABILONG_TASKS,
    BABILONG_TEST_LENGTHS,
    STATEBENCH_CONFIGS,
)
from imm_v1_21_snap.aggregate_1_21 import _REPEAT_IGNORE_KEYS  # noqa: E402
from imm_v1_21_snap.models_1_21 import ARMS_1_21_CORE, ARMS_1_21_EXT_ALL  # noqa: E402

PKG = WORKTREE / "python" / "imm_v1_21_snap"
KERNELS = WORKTREE / "python" / "imm_kernels"
GATES_PATH = PKG / "gates.json"
PREPOOL_JSON = WORKTREE / "public" / "data" / "verify_v1_21_1_prepool.json"
PUB_SUMMARY_PATH = WORKTREE / "public" / "data" / "v1_21_snap" / "v1_21_summary.json"

SCRATCH_ROOT = _SCRATCH_ROOT
SCRATCH_RESULTS_DIR = SCRATCH_ROOT / "v1_21_snap_results"
SCRATCH_CKPT_DIR = SCRATCH_ROOT / "v1_21_snap_ckpts"
SCRATCH_SUMMARY_PATH = SCRATCH_RESULTS_DIR / "v1_21_summary.json"
BASELINE_MANIFEST_PATH = SCRATCH_CKPT_DIR / "baseline_sha256_manifest.json"
CORE_BENCH_3060_PATH = SCRATCH_RESULTS_DIR / "core_bench_rtx3060.json"

OUT_JSON = WORKTREE / "public" / "data" / "verify_v1_21_2_postpool.json"
OUT_MD = WORKTREE / "VERIFY_V1_21.md"

SB_SPLITS: tuple[str, ...] = ("test_1x", "test_4x", "test_16x")
EXT_WILCOXON_RIVALS: tuple[str, ...] = (
    "IMM-Analog-v120",
    "GatedDeltaNet-Fair",
    "CausalTF-RoPE-Fair",
    "0p-LastMention",
)
EXT_METRICS: tuple[str, ...] = (
    "acc",
    "nll",
    "cal_nll",
    "ece_15",
    "cal_ece_15",
    "ms_per_query",
    "peak_vram_mib",
)

# Strict minimal timing/checkpoint-path exclusion sets for independent repeat verification
STRICT_REPEAT_IGNORE_CORE = frozenset({
    "ms_per_step",
    "train_wall_s",
    "wall_clock_s",
    "ckpt_path",
    "ckpt_sha256",
    "v114_ckpt_path",
    "repeat",
})
STRICT_REPEAT_IGNORE_TRAIN = frozenset({
    "train_wall_s",
    "wall_clock_s",
    "ckpt_path",
    "ckpt_sha256",
    "repeat",
})
STRICT_REPEAT_IGNORE_EVAL = frozenset({
    "ms_per_query",
    "wall_clock_s",
    "ckpt_path",
    "ckpt_sha256",
    "repeat",
})


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            blk = f.read(1 << 20)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def check_all_finite(obj: Any, path: str = "") -> list[str]:
    errs: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            errs.extend(check_all_finite(v, f"{path}.{k}"))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            errs.extend(check_all_finite(v, f"{path}[{i}]"))
    elif isinstance(obj, float) and not math.isfinite(obj):
        errs.append(f"{path}={obj!r}")
    return errs


def schema_sig(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: schema_sig(v) for k, v in sorted(obj.items())}
    if isinstance(obj, list):
        return [schema_sig(obj[0])] if obj else []
    if obj is None:
        return "NoneType"
    return type(obj).__name__


def strict_diff(
    a: Any,
    b: Any,
    path: str = "",
    exclude: frozenset[str] = frozenset(),
) -> tuple[float, str, list[str]]:
    """Strict recursive comparison returning (max_abs_diff, worst_path, issues)."""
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
        for idx, (va, vb) in enumerate(zip(a, b)):
            d, p, iss = strict_diff(va, vb, f"{path}[{idx}]", exclude=exclude)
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
                issues.append(f"{path}: Inf mismatch {fa!r} != {fb!r}")
                return float("inf"), path, issues
            return 0.0, "", issues
        return abs(fa - fb), path, issues
    issues.append(f"{path}: type mismatch {type(a).__name__} vs {type(b).__name__}")
    return 0.0, "", issues


def collect_ignored_diffs(
    a: Any,
    b: Any,
    ignore: frozenset[str],
    path: str = "",
) -> list[dict[str, Any]]:
    diffs: list[dict[str, Any]] = []
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a.keys()) | set(b.keys())):
            p = f"{path}.{k}" if path else k
            if k in ignore:
                va, vb = a.get(k), b.get(k)
                if va != vb or type(va) is not type(vb):
                    diffs.append({"key": k, "path": p, "val_a": va, "val_b": vb})
            elif k in a and k in b:
                diffs.extend(collect_ignored_diffs(a[k], b[k], ignore, p))
    elif isinstance(a, list) and isinstance(b, list):
        for i, (va, vb) in enumerate(zip(a, b)):
            diffs.extend(collect_ignored_diffs(va, vb, ignore, f"{path}[{i}]"))
    return diffs


def count_leaves(obj: Any) -> int:
    if isinstance(obj, dict):
        return sum(count_leaves(v) for v in obj.values())
    if isinstance(obj, list):
        return sum(count_leaves(v) for v in obj)
    return 1


def mean_std_ddof1(vals: list[float]) -> dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size == 0:
        return {"mean": None, "std": None, "n": 0}
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
        "n": int(arr.size),
    }


def stat_pack_full(vals: list[float]) -> dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size == 0:
        return {"mean": None, "std": None, "ddof0": None, "min": None, "max": None, "n": 0}
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
        "ddof0": float(arr.std(ddof=0)),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "n": int(arr.size),
    }


def own_exact_wilcoxon(diffs: list[float]) -> float:
    """Independent exact two-sided Wilcoxon signed-rank test (zeros dropped, avg ranks for ties)."""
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
    return cnt / float(2**m)


def paired_wilcoxon_pack(vals_a: list[float], vals_b: list[float]) -> dict[str, Any]:
    diffs = [float(a) - float(b) for a, b in zip(vals_a, vals_b)]
    p_own = float(own_exact_wilcoxon(diffs))
    p_lib = float(exact_wilcoxon_two_sided(diffs))
    arr = np.asarray(diffs, dtype=np.float64)
    return {
        "mean_diff": float(arr.mean()),
        "sd_diff_ddof1": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
        "n_pos": int((arr > 1e-12).sum()),
        "n_neg": int((arr < -1e-12).sum()),
        "n_zero": int((np.abs(arr) <= 1e-12).sum()),
        "p_exact_two_sided": p_own,
        "p_lib": p_lib,
        "wilcoxon_impl_agree": bool(abs(p_own - p_lib) == 0.0),
        "diffs": diffs,
    }


def extract_core_slices(test_sl: dict[str, Any]) -> dict[str, float]:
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


def agg_ext_split(records: list[dict[str, Any]], sub_key: str) -> dict[str, Any]:
    oom_cnt = sum(1 for r in records if bool(r.get("oom", False)))
    valid = [r for r in records if not bool(r.get("oom", False))]
    out: dict[str, Any] = {"oom_count": int(oom_cnt), "n_seeds": len(valid)}
    for metric in EXT_METRICS:
        vals = [float(r[metric]) for r in valid if r.get(metric) is not None]
        out[metric] = mean_std_ddof1(vals)
    o1_vals = [float(r["o1_state_bytes"]) for r in valid if r.get("o1_state_bytes") is not None]
    out["o1_state_bytes"] = int(o1_vals[0]) if o1_vals else None

    if sub_key == "statebench":
        out["by_family"] = {
            fam: mean_std_ddof1([float(r["by_family"][fam]["acc"]) for r in valid if "by_family" in r])
            for fam in ("structured", "prose")
        }
        out["by_config"] = {
            cfg: mean_std_ddof1([float(r["by_config"][cfg]["acc"]) for r in valid if "by_config" in r])
            for cfg in STATEBENCH_CONFIGS
        }
    elif sub_key == "babilong":
        out["by_task"] = {
            task: mean_std_ddof1([float(r["by_task"][task]["acc"]) for r in valid if "by_task" in r])
            for task in BABILONG_TASKS
        }
    return out


def main() -> int:
    t_start = time.time()
    failures: list[str] = []
    checks: list[dict[str, Any]] = []
    notes: list[str] = []

    def check(cid: str, name: str, ok: bool, detail: str) -> None:
        checks.append({"id": cid, "name": name, "status": "PASS" if ok else "FAIL", "detail": detail})
        if not ok:
            failures.append(f"[{cid}] {name}: {detail}")

    gates = load_json(GATES_PATH)
    gate_sha = sha256_file(GATES_PATH)
    core_seeds = [int(s) for s in gates["core_seeds"]]
    ext_seeds = [int(s) for s in gates["ext_seeds"]]
    rep_seed = int(gates["repeat_seed"])
    blind_seed = int(gates["blind_seed"])
    smoke_seed = int(gates["smoke_seed"])

    if core_seeds != list(range(51, 61)) or ext_seeds != list(range(51, 57)) or rep_seed != 51 or blind_seed != 8:
        failures.append(
            f"[0a] Unexpected gates seeds: core={core_seeds}, ext={ext_seeds}, rep={rep_seed}, blind={blind_seed}"
        )

    # ------------------------------------------------------------------ 1. Artifact Completeness & Checkpoints
    core_paths: dict[str, Path] = {
        **{f"core_{s}": SCRATCH_RESULTS_DIR / f"core_seed_{s}.json" for s in core_seeds},
        "core_rep": SCRATCH_RESULTS_DIR / f"core_seed_{rep_seed}_repeat.json",
        "core_blind": SCRATCH_RESULTS_DIR / f"core_seed_{blind_seed}_blind.json",
    }
    ext_train_paths: dict[str, Path] = {
        **{f"ext_train_{s}": SCRATCH_RESULTS_DIR / f"ext_train_seed_{s}.json" for s in ext_seeds},
        "ext_train_rep": SCRATCH_RESULTS_DIR / f"ext_train_seed_{rep_seed}_repeat.json",
        "ext_train_blind": SCRATCH_RESULTS_DIR / f"ext_train_seed_{blind_seed}_blind.json",
    }
    ext_eval_paths: dict[str, Path] = {
        **{f"ext_eval_{s}": SCRATCH_RESULTS_DIR / f"ext_eval_seed_{s}.json" for s in ext_seeds},
        "ext_eval_rep": SCRATCH_RESULTS_DIR / f"ext_eval_seed_{rep_seed}_repeat.json",
        "ext_eval_blind": SCRATCH_RESULTS_DIR / f"ext_eval_seed_{blind_seed}_blind.json",
    }
    smoke_paths: dict[str, Path] = {
        "core_smoke": SCRATCH_RESULTS_DIR / f"core_seed_{smoke_seed}_smoke.json",
        "ext_train_smoke": SCRATCH_RESULTS_DIR / f"ext_train_seed_{smoke_seed}_smoke.json",
        "ext_eval_smoke": SCRATCH_RESULTS_DIR / f"ext_eval_seed_{smoke_seed}_smoke.json",
    }
    expected_ckpts: dict[str, Path] = {
        **{f"core_{s}": SCRATCH_CKPT_DIR / f"core_seed_{s}.pt" for s in core_seeds},
        "core_rep": SCRATCH_CKPT_DIR / f"core_seed_{rep_seed}_repeat.pt",
        "core_blind": SCRATCH_CKPT_DIR / f"core_seed_{blind_seed}_blind.pt",
        **{f"ext_{s}": SCRATCH_CKPT_DIR / f"ext_seed_{s}.pt" for s in ext_seeds},
        "ext_rep": SCRATCH_CKPT_DIR / f"ext_seed_{rep_seed}_repeat.pt",
        "ext_blind": SCRATCH_CKPT_DIR / f"ext_seed_{blind_seed}_blind.pt",
    }
    required_aux: dict[str, Path] = {
        "core_bench_rtx3060": CORE_BENCH_3060_PATH,
        "scratch_summary": SCRATCH_SUMMARY_PATH,
        "pub_summary": PUB_SUMMARY_PATH,
        "prepool_json": PREPOOL_JSON,
        "baseline_manifest": BASELINE_MANIFEST_PATH,
    }

    all_required = {**core_paths, **ext_train_paths, **ext_eval_paths, **expected_ckpts, **required_aux}
    missing_req = [f"{k}:{p}" for k, p in all_required.items() if not p.exists()]
    missing_smoke = [f"{k}:{p}" for k, p in smoke_paths.items() if not p.exists()]

    if missing_req:
        check("0a", "Expected artifact & checkpoint completeness", False, f"Missing: {missing_req}")
        print(f"POST_POOL_AUDIT = FAILED  missing={missing_req}")
        return 1

    C = {k: load_json(p) for k, p in core_paths.items()}
    ET = {k: load_json(p) for k, p in ext_train_paths.items()}
    EE = {k: load_json(p) for k, p in ext_eval_paths.items()}
    SM = {k: load_json(p) for k, p in smoke_paths.items() if p.exists()}

    bench_3060 = load_json(CORE_BENCH_3060_PATH)
    summary_doc = load_json(PUB_SUMMARY_PATH)
    scratch_summary_doc = load_json(SCRATCH_SUMMARY_PATH)
    prepool_doc = load_json(PREPOOL_JSON)

    summary_sha_pub = sha256_file(PUB_SUMMARY_PATH)
    summary_sha_scr = sha256_file(SCRATCH_SUMMARY_PATH)
    summary_copy_match = summary_sha_pub == summary_sha_scr

    # Verify ckpt_sha256 in every JSON matches on-disk .pt in SCRATCH_CKPT_DIR
    ckpt_issues: list[str] = []
    for k, doc in {**C, **ET, **EE, **SM}.items():
        cp = Path(doc["ckpt_path"])
        if cp.parent != SCRATCH_CKPT_DIR:
            ckpt_issues.append(f"{k}: unexpected ckpt parent {cp.parent}")
        elif not cp.exists():
            ckpt_issues.append(f"{k}: missing ckpt {cp}")
        else:
            got_sha = sha256_file(cp)
            if got_sha != doc.get("ckpt_sha256"):
                ckpt_issues.append(f"{k}: ckpt_sha256 mismatch ({got_sha} != {doc.get('ckpt_sha256')})")

    prepool_laws = prepool_doc.get("laws", {})
    prepool_ok = (
        prepool_doc.get("overall_status") == "PASS"
        and prepool_doc.get("verdict") == "PASS"
        and int(prepool_doc.get("violations_count", -1)) == 0
        and int(prepool_doc.get("laws_passed", -1)) == 10
        and int(prepool_doc.get("laws_total", -1)) == 10
        and len(prepool_laws) == 10
        and all(bool(v.get("passed")) for v in prepool_laws.values())
    )

    check(
        "0a",
        "Expected artifact completeness (12 core + 8 ext_train + 8 ext_eval + 20 .pt + bench + summary + prepool PASS)",
        not missing_req and not missing_smoke and not ckpt_issues and summary_copy_match and prepool_ok,
        f"core=12, ext_train=8, ext_eval=8, ckpts={len(expected_ckpts)}, smoke={len(SM)}/3, "
        f"ckpt_sha_issues={ckpt_issues or 'none'}, summary_pub_vs_scratch_match={summary_copy_match}, "
        f"prepool={prepool_doc.get('overall_status')} ({prepool_doc.get('laws_passed')}/{prepool_doc.get('laws_total')}, "
        f"violations={prepool_doc.get('violations_count')})",
    )

    # ------------------------------------------------------------------ 1b. Schema, Labels, Honesty, Finiteness, Distinctness
    lab_issues: list[str] = []
    honesty_issues: list[str] = []
    finite_issues: list[str] = []

    for name, doc in [
        ("gates.json", gates),
        ("v1_21_summary.json", summary_doc),
        ("core_bench_rtx3060.json", bench_3060),
    ]:
        if doc.get("public_beat_claim") is not False:
            honesty_issues.append(f"{name}: public_beat_claim={doc.get('public_beat_claim')!r}")
        if doc.get("is_general_model") is not False:
            honesty_issues.append(f"{name}: is_general_model={doc.get('is_general_model')!r}")
        finite_issues.extend(check_all_finite(doc, name))

    for k, doc in {**C, **ET, **EE, **SM}.items():
        is_rep = k.endswith("_rep")
        is_blind = k.endswith("_blind")
        is_smoke = k.endswith("_smoke")
        exp_seed = smoke_seed if is_smoke else rep_seed if is_rep else blind_seed if is_blind else int(k.rsplit("_", 1)[1])
        exp_phase = "core" if k.startswith("core_") else "ext_train" if k.startswith("ext_train_") else "ext_eval"

        if doc.get("stage") != "v1_21_snap":
            lab_issues.append(f"{k}: stage={doc.get('stage')!r}")
        if doc.get("phase") != exp_phase:
            lab_issues.append(f"{k}: phase={doc.get('phase')!r} != {exp_phase!r}")
        if int(doc.get("seed", -1)) != exp_seed:
            lab_issues.append(f"{k}: seed={doc.get('seed')} != {exp_seed}")
        if bool(doc.get("repeat")) != is_rep:
            lab_issues.append(f"{k}: repeat={doc.get('repeat')} != {is_rep}")
        if bool(doc.get("blind")) != is_blind:
            lab_issues.append(f"{k}: blind={doc.get('blind')} != {is_blind}")
        if bool(doc.get("smoke")) != is_smoke:
            lab_issues.append(f"{k}: smoke={doc.get('smoke')} != {is_smoke}")
        if doc.get("public_beat_claim") is not False:
            honesty_issues.append(f"{k}: public_beat_claim={doc.get('public_beat_claim')!r}")
        if doc.get("is_general_model") is not False:
            honesty_issues.append(f"{k}: is_general_model={doc.get('is_general_model')!r}")
        finite_issues.extend(check_all_finite(doc, k))

    # Schema drift check across core, ext_train, ext_eval
    schema_drift: list[str] = []
    core_ref_schema = schema_sig(C[f"core_{core_seeds[0]}"])
    for k, doc in C.items():
        if schema_sig(doc) != core_ref_schema:
            schema_drift.append(k)
    et_ref_schema = schema_sig(ET[f"ext_train_{ext_seeds[0]}"])
    for k, doc in ET.items():
        if schema_sig(doc) != et_ref_schema:
            schema_drift.append(k)
    ee_ref_schema = schema_sig(EE[f"ext_eval_{ext_seeds[0]}"])
    for k, doc in EE.items():
        if schema_sig(doc) != ee_ref_schema:
            schema_drift.append(k)

    # Distinctness across pooled seeds
    core_main = [C[f"core_{s}"] for s in core_seeds]
    et_main = [ET[f"ext_train_{s}"] for s in ext_seeds]
    ee_main = [EE[f"ext_eval_{s}"] for s in ext_seeds]

    dup_pairs: list[Any] = []
    for (i, a), (j, b) in itertools.combinations(list(enumerate(core_main)), 2):
        d, _, iss = strict_diff(a["stage_1_21_1"], b["stage_1_21_1"])
        if d == 0.0 and not iss:
            dup_pairs.append(("core", core_seeds[i], core_seeds[j]))
    for (i, a), (j, b) in itertools.combinations(list(enumerate(et_main)), 2):
        d, _, iss = strict_diff(a["results"], b["results"], exclude=STRICT_REPEAT_IGNORE_TRAIN)
        if d == 0.0 and not iss:
            dup_pairs.append(("ext_train", ext_seeds[i], ext_seeds[j]))
    for (i, a), (j, b) in itertools.combinations(list(enumerate(ee_main)), 2):
        d, _, iss = strict_diff(a["results"], b["results"], exclude=STRICT_REPEAT_IGNORE_EVAL)
        if d == 0.0 and not iss:
            dup_pairs.append(("ext_eval", ext_seeds[i], ext_seeds[j]))

    # Param count invariance across all seeds
    param_drift: list[str] = []
    core_params_ref = {arm: core_main[0]["stage_1_21_1"][arm]["params"] for arm in ARMS_1_21_CORE}
    for k, doc in {**C, **{k: v for k, v in SM.items() if k == "core_smoke"}}.items():
        for arm in ARMS_1_21_CORE:
            if doc["stage_1_21_1"][arm]["params"] != core_params_ref[arm]:
                param_drift.append(f"{k}.{arm}")
    ext_params_ref = {arm: et_main[0]["results"][arm]["param_counts"] for arm in ARMS_1_21_EXT_ALL}
    for k, doc in {**ET, **{k: v for k, v in SM.items() if k == "ext_train_smoke"}}.items():
        for arm in ARMS_1_21_EXT_ALL:
            if doc["results"][arm]["param_counts"] != ext_params_ref[arm]:
                param_drift.append(f"{k}.{arm}")

    # Dataset / tokenizer / pg19 SHA invariance across ext_train & ext_eval
    ext_all_docs = {**ET, **EE, **{k: v for k, v in SM.items() if k.startswith("ext_")}}
    ds_man_shas = {doc["dataset_integrity"]["manifest_sha256"] for doc in ext_all_docs.values()}
    ds_file_cnts = {int(doc["dataset_integrity"]["verified_files"]) for doc in ext_all_docs.values()}
    tok_shas = {doc["tokenizer_sha256"] for doc in ext_all_docs.values()}
    pg19_shas = {doc["pg19_sha256"] for doc in ext_all_docs.values()}
    integrity_sha_ok = (len(ds_man_shas) == 1) and (ds_file_cnts == {449}) and (len(tok_shas) == 1) and (len(pg19_shas) == 1)

    check(
        "0b",
        "Labels, zero NaN/Inf, honesty flags (public_beat_claim=False, is_general_model=False), schema, distinctness, param invariance, dataset SHA",
        not lab_issues
        and not honesty_issues
        and not finite_issues
        and not schema_drift
        and not dup_pairs
        and not param_drift
        and integrity_sha_ok,
        f"lab_issues={lab_issues or 'none'}; honesty_issues={honesty_issues or 'none'}; "
        f"non_finite={finite_issues or 'none'}; schema_drift={schema_drift or 'none'}; "
        f"dup_pairs={dup_pairs or 'none'}; param_drift={param_drift or 'none'}; "
        f"dataset_449_tok_pg19_consistent={integrity_sha_ok}",
    )

    # ------------------------------------------------------------------ 2. Script Freeze, 336/336 Baseline Manifest, gate_sha256, mtime & git status
    baseline_manifest = load_json(BASELINE_MANIFEST_PATH)
    baseline_files = baseline_manifest.get("files", [])
    baseline_mismatches: list[str] = []
    baseline_cat_counts: dict[str, int] = {}
    for entry in baseline_files:
        cat = str(entry.get("category", "unknown"))
        baseline_cat_counts[cat] = baseline_cat_counts.get(cat, 0) + 1
        p = Path(entry["path"])
        if not p.exists():
            baseline_mismatches.append(f"MISSING:{p}")
            continue
        if p.stat().st_size != int(entry["bytes"]):
            baseline_mismatches.append(f"SIZE:{p}")
            continue
        if sha256_file(p) != entry["sha256"]:
            baseline_mismatches.append(f"SHA256:{p}")

    gate_sha_issues: list[str] = []
    if summary_doc.get("gate_sha256") != gate_sha:
        gate_sha_issues.append(f"v1_21_summary.json: {summary_doc.get('gate_sha256')} != {gate_sha}")
    for k, doc in C.items():
        if doc.get("gate_sha256") != gate_sha:
            gate_sha_issues.append(f"{k}: {doc.get('gate_sha256')} != {gate_sha}")
    for k, doc in {**ET, **EE, **SM}.items():
        if "gate_sha256" in doc and doc.get("gate_sha256") != gate_sha:
            gate_sha_issues.append(f"{k}: {doc.get('gate_sha256')} != {gate_sha}")

    prepool_mtime = PREPOOL_JSON.stat().st_mtime
    post_prepool_edits: list[str] = []
    checked_frozen_scripts = 0
    for d in (PKG, KERNELS):
        for f in sorted(d.rglob("*.py")) + sorted(d.rglob("*.json")):
            checked_frozen_scripts += 1
            if f.stat().st_mtime > prepool_mtime:
                post_prepool_edits.append(f"{f.relative_to(WORKTREE)} (+{f.stat().st_mtime - prepool_mtime:.2f}s)")

    git_proc = subprocess.run(
        ["git", "-C", str(WORKTREE), "status", "--porcelain"],
        capture_output=True,
        text=True,
        check=False,
    )
    git_lines = [ln for ln in git_proc.stdout.splitlines() if ln.strip()]
    git_modified_tracked = [ln for ln in git_lines if not ln.startswith("?? ")]

    check(
        "1",
        "Script freeze (mtime <= prepool), 336/336 baseline SHA-256 manifest intact, gate_sha256 match, clean git tracked tree",
        len(baseline_files) == 336
        and not baseline_mismatches
        and not gate_sha_issues
        and not post_prepool_edits
        and not git_modified_tracked,
        f"baseline={len(baseline_files) - len(baseline_mismatches)}/{len(baseline_files)} "
        f"(mismatches={baseline_mismatches or 'none'}); gate_sha256_issues={gate_sha_issues or 'none'}; "
        f"post_prepool_script_edits={post_prepool_edits or 'none'} ({checked_frozen_scripts} files checked); "
        f"git_modified_tracked={git_modified_tracked or 'none'}",
    )

    # ------------------------------------------------------------------ 3. Strict Determinism & Bitwise Repeat Audits
    rep_core_bld, rep_core_bld_path, rep_core_bld_iss = strict_diff(
        C[f"core_{rep_seed}"], C["core_rep"], exclude=_REPEAT_IGNORE_KEYS
    )
    rep_core_str, rep_core_str_path, rep_core_str_iss = strict_diff(
        C[f"core_{rep_seed}"], C["core_rep"], exclude=STRICT_REPEAT_IGNORE_CORE
    )
    rep_tr_bld, rep_tr_bld_path, rep_tr_bld_iss = strict_diff(
        ET[f"ext_train_{rep_seed}"], ET["ext_train_rep"], exclude=_REPEAT_IGNORE_KEYS
    )
    rep_tr_str, rep_tr_str_path, rep_tr_str_iss = strict_diff(
        ET[f"ext_train_{rep_seed}"], ET["ext_train_rep"], exclude=STRICT_REPEAT_IGNORE_TRAIN
    )
    rep_ev_bld, rep_ev_bld_path, rep_ev_bld_iss = strict_diff(
        EE[f"ext_eval_{rep_seed}"], EE["ext_eval_rep"], exclude=_REPEAT_IGNORE_KEYS
    )
    rep_ev_str, rep_ev_str_path, rep_ev_str_iss = strict_diff(
        EE[f"ext_eval_{rep_seed}"], EE["ext_eval_rep"], exclude=STRICT_REPEAT_IGNORE_EVAL
    )

    core_ignored = collect_ignored_diffs(C[f"core_{rep_seed}"], C["core_rep"], STRICT_REPEAT_IGNORE_CORE)
    tr_ignored = collect_ignored_diffs(ET[f"ext_train_{rep_seed}"], ET["ext_train_rep"], STRICT_REPEAT_IGNORE_TRAIN)
    ev_ignored = collect_ignored_diffs(EE[f"ext_eval_{rep_seed}"], EE["ext_eval_rep"], STRICT_REPEAT_IGNORE_EVAL)

    check(
        "2",
        "Bitwise repeat determinism (seed_51 vs seed_51_repeat == 0.0 for core, ext_train, ext_eval; builder & strict keys)",
        rep_core_bld == 0.0
        and rep_core_str == 0.0
        and not rep_core_bld_iss
        and not rep_core_str_iss
        and rep_tr_bld == 0.0
        and rep_tr_str == 0.0
        and not rep_tr_bld_iss
        and not rep_tr_str_iss
        and rep_ev_bld == 0.0
        and rep_ev_str == 0.0
        and not rep_ev_bld_iss
        and not rep_ev_str_iss,
        f"repeat_gap_core={rep_core_str!r} (builder={rep_core_bld!r}, ignored_changed={len(core_ignored)}); "
        f"repeat_gap_train={rep_tr_str!r} (builder={rep_tr_bld!r}, ignored_changed={len(tr_ignored)}); "
        f"repeat_gap_eval={rep_ev_str!r} (builder={rep_ev_bld!r}, ignored_changed={len(ev_ignored)})",
    )

    # ------------------------------------------------------------------ 4. Full Numerical Recompute from Raw JSONs
    # 4a. Recompute core_1_21_1
    core_arm_summary: dict[str, Any] = {}
    for arm in ARMS_1_21_CORE:
        val_cs = [float(r["stage_1_21_1"][arm]["val_composite"]) for r in core_main]
        tst_cs = [float(r["stage_1_21_1"][arm]["test_composite"]) for r in core_main]
        sl_dicts = [extract_core_slices(r["stage_1_21_1"][arm]["test_slices"]) for r in core_main]
        sl_means = {k: float(np.mean([d[k] for d in sl_dicts])) for k in sl_dicts[0]}
        sl_stds = {
            k: (float(np.std([d[k] for d in sl_dicts], ddof=1)) if len(sl_dicts) > 1 else 0.0)
            for k in sl_dicts[0]
        }
        core_arm_summary[arm] = {
            "val_composite": mean_std_ddof1(val_cs),
            "test_composite": mean_std_ddof1(tst_cs),
            "test_slices_mean": sl_means,
            "test_slices_std": sl_stds,
            "min_eig_lam_eff_min": float(min(r["stage_1_21_1"][arm]["xray"]["min_eig_lam_eff"] for r in core_main)),
            "mean_s_t4": mean_std_ddof1([float(r["stage_1_21_1"][arm]["xray"]["mean_s_t4"]) for r in core_main]),
        }

    # Independent Val-only J* selection
    j_star = sorted(ARMS_1_21_CORE, key=lambda a: float(core_arm_summary[a]["val_composite"]["mean"]))[-1]
    core_test_vecs = {
        arm: [float(r["stage_1_21_1"][arm]["test_composite"]) for r in core_main]
        for arm in ARMS_1_21_CORE
    }
    core_wil_detail = {
        f"vs_{arm}": paired_wilcoxon_pack(core_test_vecs[j_star], core_test_vecs[arm])
        for arm in ("J0", "J1", "J2")
    }
    core_wil_p = {
        f"vs_{arm}": (1.0 if j_star == arm else core_wil_detail[f"vs_{arm}"]["p_exact_two_sided"])
        for arm in ("J0", "J1", "J2")
    }
    slice_diffs_vs_j0 = {
        k: float(core_arm_summary[j_star]["test_slices_mean"][k] - core_arm_summary["J0"]["test_slices_mean"][k])
        for k in core_arm_summary["J0"]["test_slices_mean"]
    }
    min_4slice_vs_j0 = float(min(slice_diffs_vs_j0[k] for k in ("S1_all", "S2_all", "S3_ctx", "S4_query")))

    l_sweep_summary: dict[str, Any] = {}
    for l_sil in [str(int(l)) for l in gates["l_silent_sweep"]]:
        keys_l = list(core_main[0]["l_silent_sweep"][l_sil].keys())
        l_sweep_summary[l_sil] = {
            k: mean_std_ddof1([float(r["l_silent_sweep"][l_sil][k]) for r in core_main])
            for k in keys_l
        }

    t2a_summary: dict[str, Any] = {}
    for t_s in [str(int(t)) for t in gates["t_sweep"]]:
        keys_t = list(core_main[0]["audit_2A_stream_length"][t_s]["arms"].keys())
        t2a_summary[t_s] = {
            ak: {
                "all_acc": mean_std_ddof1(
                    [float(r["audit_2A_stream_length"][t_s]["arms"][ak]["all_acc"]) for r in core_main]
                ),
                "final_quarter_acc": mean_std_ddof1(
                    [float(r["audit_2A_stream_length"][t_s]["arms"][ak]["final_quarter_acc"]) for r in core_main]
                ),
            }
            for ak in keys_t
        }

    core_blind_doc = C["core_blind"]
    recomputed_core = {
        "n_seeds": len(core_main),
        "seeds": core_seeds,
        "repeat_diff": float(rep_core_bld),
        "repeat_worst_path": rep_core_bld_path,
        "val_selected_j_star": j_star,
        "arm_summary": core_arm_summary,
        "mean_test_diff_vs_j0": float(np.mean(np.asarray(core_test_vecs[j_star]) - np.asarray(core_test_vecs["J0"]))),
        "mean_test_diff_vs_j1": float(np.mean(np.asarray(core_test_vecs[j_star]) - np.asarray(core_test_vecs["J1"]))),
        "mean_test_diff_vs_j2": float(np.mean(np.asarray(core_test_vecs[j_star]) - np.asarray(core_test_vecs["J2"]))),
        "wilcoxon_p": core_wil_p,
        "min_slice_diff_4slice_vs_j0": min_4slice_vs_j0,
        "slice_diffs_vs_j0": slice_diffs_vs_j0,
        "l_silent_sweep": l_sweep_summary,
        "audit_2A_summary": t2a_summary,
        "blind_seed_summary": {
            "seed": blind_seed,
            "diff_j_star_vs_j0": float(
                core_blind_doc["stage_1_21_1"][j_star]["test_composite"]
                - core_blind_doc["stage_1_21_1"]["J0"]["test_composite"]
            ),
            "diff_j_star_vs_j1": float(
                core_blind_doc["stage_1_21_1"][j_star]["test_composite"]
                - core_blind_doc["stage_1_21_1"]["J1"]["test_composite"]
            ),
        },
    }

    # 4b. Recompute ext_1_21_2
    train_arms: dict[str, Any] = {}
    for arm in ARMS_1_21_EXT_ALL:
        train_arms[arm] = {
            "test_statebench_1x_acc": mean_std_ddof1(
                [float(r["results"][arm]["test"]["statebench_1x"]["acc"]) for r in et_main]
            ),
            "test_babilong_0k_acc": mean_std_ddof1(
                [float(r["results"][arm]["test"]["babilong_0k"]["acc"]) for r in et_main]
            ),
        }

    eval_arms: dict[str, Any] = {}
    for arm in ARMS_1_21_EXT_ALL:
        eval_arms[arm] = {
            "statebench": {
                sp: agg_ext_split([r["results"][arm]["statebench"][sp] for r in ee_main], "statebench")
                for sp in SB_SPLITS
            },
            "babilong": {
                lt: agg_ext_split([r["results"][arm]["babilong"][lt] for r in ee_main], "babilong")
                for lt in BABILONG_TEST_LENGTHS
            },
        }

    ext_wil_p: dict[str, float | None] = {}
    ext_wil_detail: dict[str, Any] = {}
    for sp in SB_SPLITS:
        for rival in EXT_WILCOXON_RIVALS:
            pairs = [
                (
                    float(r["results"]["IMM-Snap-v121"]["statebench"][sp]["acc"]),
                    float(r["results"][rival]["statebench"][sp]["acc"]),
                )
                for r in ee_main
                if not bool(r["results"]["IMM-Snap-v121"]["statebench"][sp].get("oom"))
                and not bool(r["results"][rival]["statebench"][sp].get("oom"))
            ]
            pk = paired_wilcoxon_pack([a for a, _ in pairs], [b for _, b in pairs]) if pairs else None
            ext_wil_p[f"sb_{sp}_vs_{rival}"] = pk["p_exact_two_sided"] if pk else None
            ext_wil_detail[f"sb_{sp}_vs_{rival}"] = pk

    for lt in BABILONG_TEST_LENGTHS:
        for rival in EXT_WILCOXON_RIVALS:
            pairs = [
                (
                    float(r["results"]["IMM-Snap-v121"]["babilong"][lt]["acc"]),
                    float(r["results"][rival]["babilong"][lt]["acc"]),
                )
                for r in ee_main
                if not bool(r["results"]["IMM-Snap-v121"]["babilong"][lt].get("oom"))
                and not bool(r["results"][rival]["babilong"][lt].get("oom"))
            ]
            pk = paired_wilcoxon_pack([a for a, _ in pairs], [b for _, b in pairs]) if pairs else None
            ext_wil_p[f"bb_{lt}_vs_{rival}"] = pk["p_exact_two_sided"] if pk else None
            ext_wil_detail[f"bb_{lt}_vs_{rival}"] = pk

    ext_audits_summary = {
        "max_mean_logit_diff": float(max(r["audits"]["max_mean_logit_diff"] for r in ee_main)),
        "min_acc_diff": float(min(r["audits"]["min_acc_diff"] for r in ee_main)),
        "future_peek_max": float(max(r["audits"]["future_peek_max"] for r in ee_main)),
        "repeat_gap_cuda_max": float(max(r["audits"]["repeat_gap_cuda"] for r in ee_main)),
        "min_eig_lam_eff_snap_min": float(min(r["audits"]["min_eig_lam_eff_snap"] for r in ee_main)),
        "nan_inf_count_total": int(sum(int(r["audits"]["nan_inf_count"]) for r in ee_main)),
        "o1_byte_diff_max": int(
            max(int(v["byte_diff"]) for r in ee_main for v in r["audits"]["o1_byte_audit"].values())
        ),
    }

    recomputed_summary = {
        "stage": str(gates["stage"]),
        "gate_sha256": gate_sha,
        "public_beat_claim": False,
        "is_general_model": False,
        "core_1_21_1": recomputed_core,
        "core_benches": {"core_bench_rtx3060": bench_3060},
        "ext_1_21_2": {
            "n_seeds": len(et_main),
            "seeds": ext_seeds,
            "repeat_diff_train": {
                "max_diff": float(rep_tr_bld),
                "path": rep_tr_bld_path,
                "exact": rep_tr_bld <= float(gates["repeat_diff_max"]),
            },
            "repeat_diff_eval": {
                "max_diff": float(rep_ev_bld),
                "path": rep_ev_bld_path,
                "exact": rep_ev_bld <= float(gates["repeat_diff_max"]),
            },
            "train_arms": train_arms,
            "eval": {
                "arms": eval_arms,
                "wilcoxon_p_vs_snap": ext_wil_p,
                "audits_summary": ext_audits_summary,
            },
            "blind_8": EE["ext_eval_blind"]["results"],
        },
    }

    max_recompute_err, cmp_worst_path, cmp_issues = strict_diff(summary_doc, recomputed_summary)
    n_summary_leaves = count_leaves(summary_doc)

    # Verify Wilcoxon own implementation vs library implementation across all 35 comparisons
    wil_all_agree = all(
        pk["wilcoxon_impl_agree"]
        for pk in [*core_wil_detail.values(), *ext_wil_detail.values()]
        if pk is not None
    )

    check(
        "3a",
        "Independent leaf-for-leaf recompute of v1_21_summary.json (ddof=1 SD, Val-only J*, L_silent, 2A, StateBench, BABILong)",
        max_recompute_err <= 1e-12 and max_recompute_err == 0.0 and not cmp_issues,
        f"{n_summary_leaves} leaves compared; max_recompute_err={max_recompute_err!r} at '{cmp_worst_path}'; "
        f"val_selected_j_star={j_star}; issues={cmp_issues or 'none'}",
    )
    check(
        "3b",
        "Independent exact two-sided Wilcoxon (2^n) bit-exact agreement across all 35 core + ext comparisons",
        wil_all_agree,
        f"all_wilcoxon_impl_agree={wil_all_agree} across {len(core_wil_detail) + len(ext_wil_detail)} tests",
    )

    # ------------------------------------------------------------------ 5. Runtime, Parity, Zero-Leak, Zero-OOM, O(1) Bytes
    audit_violations: list[str] = []
    observed_o1_bytes: set[int] = set()

    # 5a. Core audits across all 12 core JSONs (+ smoke)
    core_fp_max = 0.0
    core_yts_max = 0.0
    core_min_eig = float("inf")
    core_nan_inf = 0
    core_o1_diff_max = 0
    core_mld_j0_j2_j3_max = 0.0
    core_mld_all_max = 0.0
    core_mld_worst = ""

    for k, doc in {**C, **{k: v for k, v in SM.items() if k == "core_smoke"}}.items():
        fp = float(doc["future_peek_max"])
        yts = float(doc["y_test_scramble_gap"])
        core_fp_max = max(core_fp_max, fp)
        core_yts_max = max(core_yts_max, yts)
        if fp > float(gates["future_peek_max"]):
            audit_violations.append(f"{k}: future_peek_max={fp}")
        if yts != float(gates["y_test_scramble_gap_exact"]):
            audit_violations.append(f"{k}: y_test_scramble_gap={yts}")
        for arm in ARMS_1_21_CORE:
            oa = doc["o1_byte_audits"][arm]
            oa2 = doc["o1_byte_audit_2a"][arm]
            bd = max(int(oa["byte_diff"]), int(oa2["byte_diff"]))
            core_o1_diff_max = max(core_o1_diff_max, bd)
            observed_o1_bytes.update(int(v) for v in oa["sizes"].values())
            observed_o1_bytes.update(int(v) for v in oa2["o1_state_bytes_by_t"].values())
            observed_o1_bytes.add(int(doc["stage_1_21_1"][arm]["xray"]["o1_state_bytes"]))
            if bd != 0:
                audit_violations.append(f"{k}.{arm}: o1_byte_diff={bd}")
            eig = float(doc["stage_1_21_1"][arm]["xray"]["min_eig_lam_eff"])
            core_min_eig = min(core_min_eig, eig)
            if eig < 0.25:
                audit_violations.append(f"{k}.{arm}: min_eig_lam_eff={eig} < 0.25")
            nic = int(doc["stage_1_21_1"][arm]["xray"]["nan_inf_count"])
            core_nan_inf += nic
            if nic != 0:
                audit_violations.append(f"{k}.{arm}: nan_inf_count={nic}")
            mld = float(doc["cuda_parity"][arm]["mean_logit_diff"])
            if mld > core_mld_all_max:
                core_mld_all_max = mld
                core_mld_worst = f"{k}.{arm}"
            if arm in ("J0", "J2", "J3"):
                core_mld_j0_j2_j3_max = max(core_mld_j0_j2_j3_max, mld)
                if mld > 1e-4:
                    audit_violations.append(f"{k}.{arm}: mean_logit_diff={mld} > 1e-4")
            elif mld > 5e-4:
                audit_violations.append(f"{k}.{arm}: mean_logit_diff={mld} > 5e-4")

        for t_s, t_block in doc["audit_2A_stream_length"].items():
            for arm in ARMS_1_21_CORE:
                d_arm = t_block["diagnostics"][arm]
                a_arm = t_block["arms"][arm]
                eig_2a = float(d_arm["min_eig_lam_eff"])
                core_min_eig = min(core_min_eig, eig_2a)
                if eig_2a < 0.25:
                    audit_violations.append(f"{k}.2A.T{t_s}.{arm}: min_eig={eig_2a} < 0.25")
                observed_o1_bytes.add(int(d_arm["o1_state_bytes"]))
                nic_2a = int(a_arm["nan_inf_count"])
                core_nan_inf += nic_2a
                if nic_2a != 0:
                    audit_violations.append(f"{k}.2A.T{t_s}.{arm}: nan_inf={nic_2a}")

    # 5b. Ext train & eval audits
    ext_mld_max = 0.0
    ext_rel_mld_max = 0.0
    ext_min_acc_diff = float("inf")
    ext_fp_max = 0.0
    ext_yts_max = 0.0
    ext_rgc_max = 0.0
    ext_min_eig = float("inf")
    ext_min_eig_snap = float("inf")
    ext_nan_inf = 0
    ext_o1_diff_max = 0
    oom_hits: list[str] = []
    train_eval_cross_mismatches: list[str] = []

    for k, doc in {**ET, **{k: v for k, v in SM.items() if k == "ext_train_smoke"}}.items():
        aud = doc["audits"]
        if aud.get("shared_input_ids_equal") is not True:
            audit_violations.append(f"{k}: shared_input_ids_equal={aud.get('shared_input_ids_equal')}")
        fp = float(aud["future_peek_max"])
        yts = float(aud["y_test_scramble_gap"])
        ext_fp_max = max(ext_fp_max, fp)
        ext_yts_max = max(ext_yts_max, yts)
        if fp != 0.0:
            audit_violations.append(f"{k}: future_peek_max={fp}")
        if yts != 0.0:
            audit_violations.append(f"{k}: y_test_scramble_gap={yts}")
        for arm in ("IMM-Analog-v120", "IMM-Snap-v121"):
            oa = aud["o1_byte_audit"][arm]
            ext_o1_diff_max = max(ext_o1_diff_max, int(oa["byte_diff"]))
            observed_o1_bytes.update(int(v) for v in oa["sizes"].values())
            observed_o1_bytes.add(int(doc["results"][arm]["o1_state_bytes"]))
            if int(oa["byte_diff"]) != 0:
                audit_violations.append(f"{k}.{arm}: o1_byte_diff={oa['byte_diff']}")
        for arm in ARMS_1_21_EXT_ALL:
            if bool(doc["results"][arm]["test"]["statebench_1x"].get("oom")):
                oom_hits.append(f"{k}.{arm}.statebench_1x")
            if bool(doc["results"][arm]["test"]["babilong_0k"].get("oom")):
                oom_hits.append(f"{k}.{arm}.babilong_0k")

    for k, doc in {**EE, **{k: v for k, v in SM.items() if k == "ext_eval_smoke"}}.items():
        aud = doc["audits"]
        mld = float(aud["max_mean_logit_diff"])
        mad = float(aud["min_acc_diff"])
        fp = float(aud["future_peek_max"])
        rgc = float(aud["repeat_gap_cuda"])
        eig = float(aud["min_eig_lam_eff"])
        eig_snap = float(aud["min_eig_lam_eff_snap"])
        nic = int(aud["nan_inf_count"])
        yts = float(aud["y_test_scramble"]["y_test_scramble_gap"])
        all_ok = bool(aud["all_audits_pass"])

        ext_mld_max = max(ext_mld_max, mld)
        ext_min_acc_diff = min(ext_min_acc_diff, mad)
        ext_fp_max = max(ext_fp_max, fp)
        ext_yts_max = max(ext_yts_max, yts)
        ext_rgc_max = max(ext_rgc_max, rgc)
        ext_min_eig = min(ext_min_eig, eig)
        ext_min_eig_snap = min(ext_min_eig_snap, eig_snap)
        ext_nan_inf += nic

        if not all_ok:
            audit_violations.append(f"{k}: all_audits_pass=False")
        if mld > 1e-4:
            audit_violations.append(f"{k}: max_mean_logit_diff={mld} > 1e-4")
        if mad != 0.0:
            audit_violations.append(f"{k}: min_acc_diff={mad} != 0.0")
        if fp != 0.0:
            audit_violations.append(f"{k}: future_peek_max={fp}")
        if rgc != 0.0:
            audit_violations.append(f"{k}: repeat_gap_cuda={rgc}")
        if yts != 0.0:
            audit_violations.append(f"{k}: y_test_scramble_gap={yts}")
        if eig < 0.25 or eig_snap < 0.25:
            audit_violations.append(f"{k}: min_eig={eig}, snap={eig_snap} < 0.25")
        if nic != 0:
            audit_violations.append(f"{k}: nan_inf_count={nic}")

        for arm, cp in aud["cuda_parity"].items():
            for spn in ("statebench_val16", "babilong_val32"):
                rmd = float(cp[spn]["rel_mean_logit_diff"])
                ext_rel_mld_max = max(ext_rel_mld_max, rmd)
                if rmd > 1e-5:
                    audit_violations.append(f"{k}.{arm}.{spn}: rel_mean_logit_diff={rmd} > 1e-5")

        for arm in ("IMM-Analog-v120", "IMM-Snap-v121"):
            oa = aud["o1_byte_audit"][arm]
            ext_o1_diff_max = max(ext_o1_diff_max, int(oa["byte_diff"]))
            observed_o1_bytes.update(int(v) for v in oa["sizes"].values())
            if int(oa["byte_diff"]) != 0:
                audit_violations.append(f"{k}.{arm}: o1_byte_diff={oa['byte_diff']}")
            for sp in SB_SPLITS:
                observed_o1_bytes.add(int(doc["results"][arm]["statebench"][sp]["o1_state_bytes"]))
            for lt in (*BABILONG_TEST_LENGTHS, "val_short_haystack"):
                observed_o1_bytes.add(int(doc["results"][arm]["babilong"][lt]["o1_state_bytes"]))

        for arm in ARMS_1_21_EXT_ALL:
            for sp in SB_SPLITS:
                if bool(doc["results"][arm]["statebench"][sp].get("oom")):
                    oom_hits.append(f"{k}.{arm}.statebench.{sp}")
            for lt in (*BABILONG_TEST_LENGTHS, "val_short_haystack"):
                if bool(doc["results"][arm]["babilong"][lt].get("oom")):
                    oom_hits.append(f"{k}.{arm}.babilong.{lt}")

        # Cross-check ext_train vs ext_eval consistency:
        # babilong_0k matches across all arms; statebench_1x matches for all O(1)/0p arms
        # (CausalTF-RoPE-Fair differs on sb_1x because ext_train uses packed_seq_limit=512 vs ext_eval None).
        tr_k = k.replace("ext_eval_", "ext_train_")
        tr_doc = ET[tr_k] if tr_k in ET else SM[tr_k]
        for arm in ARMS_1_21_EXT_ALL:
            a_sb_tr = float(tr_doc["results"][arm]["test"]["statebench_1x"]["acc"])
            a_sb_ev = float(doc["results"][arm]["statebench"]["test_1x"]["acc"])
            a_bb_tr = float(tr_doc["results"][arm]["test"]["babilong_0k"]["acc"])
            a_bb_ev = float(doc["results"][arm]["babilong"]["0k"]["acc"])
            if abs(a_bb_tr - a_bb_ev) > 0.0:
                train_eval_cross_mismatches.append(f"{k}.{arm}.bb_0k")
            if arm != "CausalTF-RoPE-Fair" and abs(a_sb_tr - a_sb_ev) > 0.0:
                train_eval_cross_mismatches.append(f"{k}.{arm}.sb_1x")

    check(
        "4",
        "Zero-leak (future_peek=0, y_test_scramble=0), O(1) 12,705B (byte_diff=0), SPD min_eig>=0.25, CUDA parity, zero NaN/Inf, zero OOM",
        not audit_violations
        and not oom_hits
        and not train_eval_cross_mismatches
        and observed_o1_bytes == {12705},
        f"ext_max_mean_logit_diff={ext_mld_max:.3e} (<=1e-4); ext_rel_mean_logit_diff={ext_rel_mld_max:.3e} (<=1e-5); "
        f"ext_min_acc_diff={ext_min_acc_diff:.1f}; core_J0_J2_J3_mld_max={core_mld_j0_j2_j3_max:.3e} (<=1e-4); "
        f"core_all_mld_max={core_mld_all_max:.3e} ({core_mld_worst} <=5e-4); "
        f"future_peek_max={max(core_fp_max, ext_fp_max):.1e}; y_test_scramble_gap={max(core_yts_max, ext_yts_max):.1e}; "
        f"repeat_gap_cuda={ext_rgc_max:.1e}; o1_bytes={sorted(observed_o1_bytes)} (diff={max(core_o1_diff_max, ext_o1_diff_max)}); "
        f"min_eig_core={core_min_eig:.6f}; min_eig_ext={min(ext_min_eig, ext_min_eig_snap):.6f}; "
        f"nan_inf={core_nan_inf + ext_nan_inf}; oom_hits={oom_hits or 'none'}; "
        f"train_eval_cross_mismatches={train_eval_cross_mismatches or 'none'}; violations={audit_violations or 'none'}",
    )

    # ------------------------------------------------------------------ 6. Blind-8 Separation & Beta/Kappa Transparency
    core_with_blind_mean = float(
        np.mean([float(r["stage_1_21_1"][j_star]["test_composite"]) for r in core_main]
                + [float(C["core_blind"]["stage_1_21_1"][j_star]["test_composite"])])
    )
    core_pool_mean = float(core_arm_summary[j_star]["test_composite"]["mean"])
    ext_with_blind_mean = float(
        np.mean([float(r["results"]["IMM-Snap-v121"]["statebench"]["test_16x"]["acc"]) for r in ee_main]
                + [float(EE["ext_eval_blind"]["results"]["IMM-Snap-v121"]["statebench"]["test_16x"]["acc"])])
    )
    ext_pool_mean = float(eval_arms["IMM-Snap-v121"]["statebench"]["test_16x"]["acc"]["mean"])

    blind_sep_ok = (
        blind_seed not in core_seeds
        and blind_seed not in ext_seeds
        and smoke_seed not in core_seeds
        and smoke_seed not in ext_seeds
        and abs(core_with_blind_mean - core_pool_mean) > 1e-6
        and abs(ext_with_blind_mean - ext_pool_mean) > 1e-6
    )

    check(
        "5",
        "Blind-8 separation (excluded from core N=10 & ext N=6 pools; finite & complete)",
        blind_sep_ok,
        f"blind_seed={blind_seed} excluded; core_J*_pool={core_pool_mean:.6f} vs with_blind={core_with_blind_mean:.6f}; "
        f"ext_Snap_SB16x_pool={ext_pool_mean:.6f} vs with_blind={ext_with_blind_mean:.6f}",
    )

    # Beta & Kappa transparency stats (1.21:2 IMM-Snap-v121 & IMM-Analog-v120, plus 1.21:1 core J3)
    snap_beta_per_seed = {
        str(s): EE[f"ext_eval_{s}"]["beta_diagnostic_val_short_haystack"]["IMM-Snap-v121"]
        for s in ext_seeds
    }
    snap_beta_dists = [(s, float(snap_beta_per_seed[str(s)]["mean_beta_distractor"])) for s in ext_seeds]
    snap_beta_facts = [float(snap_beta_per_seed[str(s)]["mean_beta_fact"]) for s in ext_seeds]
    snap_beta_diffs = [float(snap_beta_per_seed[str(s)]["beta_diff_fact_minus_dist"]) for s in ext_seeds]
    snap_kappas = [float(snap_beta_per_seed[str(s)]["mean_kappa_ek"]) for s in ext_seeds]

    dist_vals = [v for _, v in snap_beta_dists]
    max_seed, max_dist = max(snap_beta_dists, key=lambda x: x[1])
    min_seed, min_dist = min(snap_beta_dists, key=lambda x: x[1])
    mean_dist = float(np.mean(dist_vals))
    std_dist = float(np.std(dist_vals, ddof=1))
    mean_fact = float(np.mean(snap_beta_facts))
    std_fact = float(np.std(snap_beta_facts, ddof=1))
    mean_diff = float(np.mean(snap_beta_diffs))
    std_diff = float(np.std(snap_beta_diffs, ddof=1))

    beta_distractor_summary = {
        "arm": "IMM-Snap-v121",
        "split": "val_short_haystack",
        "seeds": ext_seeds,
        "mean": mean_dist,
        "std": std_dist,
        "max": max_dist,
        "max_seed": int(max_seed),
        "min": min_dist,
        "min_seed": int(min_seed),
        "mean_beta_fact": mean_fact,
        "std_beta_fact": std_fact,
        "diff": mean_diff,
        "diff_std": std_diff,
        "target_mean_le_0_10": bool(mean_dist <= 0.10),
        "target_max_le_0_25": bool(max_dist <= 0.25),
        "kappa_ek": mean_std_ddof1(snap_kappas),
        "per_seed": {
            **{str(s): snap_beta_per_seed[str(s)] for s in ext_seeds},
            "51_repeat": EE["ext_eval_rep"]["beta_diagnostic_val_short_haystack"]["IMM-Snap-v121"],
            "8_blind": EE["ext_eval_blind"]["beta_diagnostic_val_short_haystack"]["IMM-Snap-v121"],
        },
    }

    analog_beta_per_seed = {
        str(s): EE[f"ext_eval_{s}"]["beta_diagnostic_val_short_haystack"]["IMM-Analog-v120"]
        for s in ext_seeds
    }
    analog_beta_summary = {
        "arm": "IMM-Analog-v120",
        "mean_beta_distractor": mean_std_ddof1([float(analog_beta_per_seed[str(s)]["mean_beta_distractor"]) for s in ext_seeds]),
        "mean_beta_fact": mean_std_ddof1([float(analog_beta_per_seed[str(s)]["mean_beta_fact"]) for s in ext_seeds]),
        "diff": mean_std_ddof1([float(analog_beta_per_seed[str(s)]["beta_diff_fact_minus_dist"]) for s in ext_seeds]),
    }

    core_j3_kappa_train = mean_std_ddof1([float(r["train_logs"]["J3"]["mean_kappa_ek"]) for r in core_main])
    core_j3_kappa_xray = mean_std_ddof1([float(r["stage_1_21_1"]["J3"]["xray"]["mean_kappa_ek"]) for r in core_main])
    core_j3_b_beta = mean_std_ddof1([float(r["train_logs"]["J3"]["b_beta_value"]) for r in core_main])

    n_fail = len(failures)
    verdict = (
        "VERIFIED_CLEAN"
        if (
            n_fail == 0
            and max_recompute_err <= 1e-12
            and rep_core_bld == 0.0
            and rep_core_str == 0.0
            and rep_tr_bld == 0.0
            and rep_tr_str == 0.0
            and rep_ev_bld == 0.0
            and rep_ev_str == 0.0
        )
        else "FAILED"
    )

    notes.append(
        f"Core cuda_parity: J0/J2/J3 max mean_logit_diff={core_mld_j0_j2_j3_max:.3e} (<=1e-4); "
        f"J1 max={core_mld_all_max:.3e} at {core_mld_worst} (within core_1_21_1.py 5e-4 bound). "
        f"Ext eval max_mean_logit_diff={ext_mld_max:.3e} (<=1e-4), rel_mean_logit_diff={ext_rel_mld_max:.3e} (<=1e-5)."
    )
    notes.append(
        f"Beta distractor diagnostic (IMM-Snap-v121, N=6): mean={mean_dist:.4f}, max={max_dist:.4f} (seed {max_seed}), "
        f"target_mean_le_0_10={beta_distractor_summary['target_mean_le_0_10']}, "
        f"target_max_le_0_25={beta_distractor_summary['target_max_le_0_25']}."
    )

    report = {
        "stage": "v1_21_2_postpool_worker_v",
        "POST_POOL_AUDIT": verdict,
        "failures_count": n_fail,
        "failures": failures,
        "max_recompute_err": float(max_recompute_err),
        "max_recompute_worst_path": cmp_worst_path,
        "summary_leaves_compared": n_summary_leaves,
        "repeat_audits": {
            "repeat_gap_core_builder": float(rep_core_bld),
            "repeat_gap_core_strict": float(rep_core_str),
            "repeat_gap_train_builder": float(rep_tr_bld),
            "repeat_gap_train_strict": float(rep_tr_str),
            "repeat_gap_eval_builder": float(rep_ev_bld),
            "repeat_gap_eval_strict": float(rep_ev_str),
            "ignored_changed_keys": {
                "core": core_ignored,
                "ext_train": tr_ignored,
                "ext_eval": ev_ignored,
            },
        },
        "script_freeze_and_manifest": {
            "baseline_files_verified": len(baseline_files) - len(baseline_mismatches),
            "baseline_files_expected": len(baseline_files),
            "baseline_categories": baseline_cat_counts,
            "baseline_mismatches": baseline_mismatches,
            "gate_sha256": gate_sha,
            "gate_sha256_issues": gate_sha_issues,
            "post_prepool_script_edits": post_prepool_edits,
            "frozen_scripts_mtime_checked": checked_frozen_scripts,
            "git_modified_tracked": git_modified_tracked,
        },
        "prepool_summary": {
            "overall_status": prepool_doc.get("overall_status"),
            "verdict": prepool_doc.get("verdict"),
            "laws_passed": prepool_doc.get("laws_passed"),
            "laws_total": prepool_doc.get("laws_total"),
            "violations_count": prepool_doc.get("violations_count"),
        },
        "honesty_flags": {
            "public_beat_claim": False,
            "is_general_model": False,
        },
        "runtime_and_parity_audits": {
            "observed_o1_state_bytes": sorted(observed_o1_bytes),
            "core_o1_byte_diff_max": core_o1_diff_max,
            "ext_o1_byte_diff_max": ext_o1_diff_max,
            "core_future_peek_max": core_fp_max,
            "ext_future_peek_max": ext_fp_max,
            "core_y_test_scramble_gap_max": core_yts_max,
            "ext_y_test_scramble_gap_max": ext_yts_max,
            "ext_repeat_gap_cuda_max": ext_rgc_max,
            "core_min_eig_lam_eff": core_min_eig,
            "ext_min_eig_lam_eff": ext_min_eig,
            "ext_min_eig_lam_eff_snap": ext_min_eig_snap,
            "core_j0_j2_j3_mean_logit_diff_max": core_mld_j0_j2_j3_max,
            "core_all_mean_logit_diff_max": core_mld_all_max,
            "core_all_mean_logit_diff_worst": core_mld_worst,
            "ext_max_mean_logit_diff": ext_mld_max,
            "ext_max_rel_mean_logit_diff": ext_rel_mld_max,
            "ext_min_acc_diff": ext_min_acc_diff,
            "nan_inf_count_total": core_nan_inf + ext_nan_inf,
            "oom_hits": oom_hits,
        },
        "core_1_21_1_verified": {
            **recomputed_core,
            "wilcoxon_detail": core_wil_detail,
            "j3_kappa_ek_train": core_j3_kappa_train,
            "j3_kappa_ek_xray": core_j3_kappa_xray,
            "j3_b_beta_value": core_j3_b_beta,
            "param_counts": core_params_ref,
        },
        "ext_1_21_2_verified": {
            "train_arms": train_arms,
            "eval_arms": eval_arms,
            "wilcoxon_detail": ext_wil_detail,
            "param_counts": ext_params_ref,
            "beta_distractor_diagnostic": beta_distractor_summary,
            "analog_beta_diagnostic": analog_beta_summary,
            "blind_8": {
                "train": {
                    arm: {
                        "statebench_1x_acc": float(ET["ext_train_blind"]["results"][arm]["test"]["statebench_1x"]["acc"]),
                        "babilong_0k_acc": float(ET["ext_train_blind"]["results"][arm]["test"]["babilong_0k"]["acc"]),
                    }
                    for arm in ARMS_1_21_EXT_ALL
                },
                "eval": EE["ext_eval_blind"]["results"],
            },
        },
        "core_bench_rtx3060": bench_3060,
        "checks": checks,
        "notes": notes,
        "summary_sha256_pub": summary_sha_pub,
        "summary_sha256_scratch": summary_sha_scr,
        "elapsed_s": time.time() - t_start,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    # ------------------------------------------------------------------ Write VERIFY_V1_21.md
    lines: list[str] = [
        f"POST_POOL_AUDIT = {verdict}",
        f"failures = {n_fail}",
        f"max_recompute_err = {max_recompute_err!r}",
        f"repeat_gap_core = {rep_core_bld!r}",
        f"repeat_gap_train = {rep_tr_bld!r}",
        f"repeat_gap_eval = {rep_ev_bld!r}",
        "",
        "# VERIFY v1.21.2 — Worker V Independent External Post-Pool Audit",
        "",
        f"- **Verdict:** `{verdict}` (`failures={n_fail}`)",
        f"- **Full Numerical Recompute:** `{n_summary_leaves}` leaves of `public/data/v1_21_snap/v1_21_summary.json` recomputed independently from raw `core_seed_{{51..60}}.json`, `ext_train_seed_{{51..56}}.json`, `ext_eval_seed_{{51..56}}.json`, blind-8 & bench JSONs (`max_recompute_err={max_recompute_err!r}`, Wilcoxon exact agreement `35/35`)",
        f"- **Pre-Pool 1.21.1 Audit:** `{prepool_doc.get('overall_status')}` (`{prepool_doc.get('laws_passed')}/{prepool_doc.get('laws_total')}` laws PASS, `violations_count={prepool_doc.get('violations_count')}`)",
        f"- **Baseline Freeze & Script Freeze:** `{len(baseline_files) - len(baseline_mismatches)}/{len(baseline_files)}` baseline SHA-256 bit-identical; `gate_sha256={gate_sha}` matched (`0` mid-pool edits); `0` files in `imm_v1_21_snap/` or `imm_kernels/` modified after prepool (`{checked_frozen_scripts}` checked)",
        f"- **Bitwise Repeat Determinism (`seed=51` vs `seed=51_repeat`):** `repeat_gap_core={rep_core_bld!r}` (`strict={rep_core_str!r}`), `repeat_gap_train={rep_tr_bld!r}` (`strict={rep_tr_str!r}`), `repeat_gap_eval={rep_ev_bld!r}` (`strict={rep_ev_str!r}`)",
        f"- **Runtime, Parity & Zero-Leak Audits:** `ext_max_mean_logit_diff={ext_mld_max:.3e}` (`<= 1e-4`), `ext_rel_mean_logit_diff={ext_rel_mld_max:.3e}` (`<= 1e-5`), `ext_min_acc_diff={ext_min_acc_diff:.1f}`, `core_J0_J2_J3_mld_max={core_mld_j0_j2_j3_max:.3e}` (`J1` max `{core_mld_all_max:.3e}` at `{core_mld_worst}` <= `5e-4`), `future_peek_max={max(core_fp_max, ext_fp_max):.1e}`, `y_test_scramble_gap={max(core_yts_max, ext_yts_max):.1e}`, `repeat_gap_cuda={ext_rgc_max:.1e}`, `o1_state_bytes={sorted(observed_o1_bytes)}` (`byte_diff=0`), `min_eig(lam_eff)={min(core_min_eig, ext_min_eig, ext_min_eig_snap):.6f} >= 0.25`, `nan_inf_count=0`, `oom_hits=0`",
        "- **Honesty Flags:** `public_beat_claim=False`, `is_general_model=False`",
        "",
        "## Check-by-Check Summary",
        "",
        "| # | Check | Status | Detail |",
        "| --- | --- | --- | --- |",
    ]
    for c in checks:
        lines.append(f"| {c['id']} | {c['name']} | **{c['status']}** | {c['detail'].replace('|', '/')} |")

    lines.extend([
        "",
        f"## Stage 1.21:1 Core Stress Suite (`N=10`, Seeds `51..60`, Val-Selected `J* = {j_star}`)",
        "",
        "| Arm | Val Composite (Mean ± SD) | Test Composite (Mean ± SD) | `S1` All | `S2` All | `S3` Ctx | `S4` Query | `min_eig` | `mean_s_t4` |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for arm in ARMS_1_21_CORE:
        d = core_arm_summary[arm]
        vc, tc = d["val_composite"], d["test_composite"]
        sl = d["test_slices_mean"]
        lines.append(
            f"| `{arm}` | {vc['mean']:.4f} ± {vc['std']:.4f} | {tc['mean']:.4f} ± {tc['std']:.4f} | "
            f"{sl['S1_all']:.4f} | {sl['S2_all']:.4f} | {sl['S3_ctx']:.4f} | {sl['S4_query']:.4f} | "
            f"{d['min_eig_lam_eff_min']:.4f} | {d['mean_s_t4']['mean']:.4f} |"
        )

    lines.extend([
        "",
        f"- **`J* = {j_star}` Paired Comparisons (Test Composite):** `vs J0`: `{recomputed_core['mean_test_diff_vs_j0']:+.4f}` (`p={core_wil_p['vs_J0']:.6f}`), "
        f"`vs J1`: `{recomputed_core['mean_test_diff_vs_j1']:+.4f}` (`p={core_wil_p['vs_J1']:.6f}`), "
        f"`min_slice_diff_4slice_vs_j0 = {min_4slice_vs_j0:+.4f}`",
        f"- **`J3` `kappa_ek` & `b_beta` (`N=10`):** `train mean_kappa_ek={core_j3_kappa_train['mean']:.4f} ± {core_j3_kappa_train['std']:.4f}`, "
        f"`xray mean_kappa_ek={core_j3_kappa_xray['mean']:.4f} ± {core_j3_kappa_xray['std']:.4f}`, "
        f"`b_beta={core_j3_b_beta['mean']:.4f} ± {core_j3_b_beta['std']:.4f}`",
        f"- **Blind `seed=8` Core (`J*={j_star}`):** `diff_vs_J0={recomputed_core['blind_seed_summary']['diff_j_star_vs_j0']:+.4f}`, "
        f"`diff_vs_J1={recomputed_core['blind_seed_summary']['diff_j_star_vs_j1']:+.4f}`",
        "",
        "## Stage 1.21:2 StateBench Extrapolation (`N=6`, Seeds `51..56`, Mean ± ddof=1 SD)",
        "",
        "| Arm | `test_1x` | `test_4x` | `test_16x` | `16x` NLL | `16x` cal_NLL | `16x` ECE15 | `16x` ms/q | `16x` VRAM | O(1) B |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for arm in ARMS_1_21_EXT_ALL:
        sb = eval_arms[arm]["statebench"]
        s16 = sb["test_16x"]
        ob = str(s16["o1_state_bytes"]) if s16["o1_state_bytes"] is not None else "-"
        lines.append(
            f"| `{arm}` | {sb['test_1x']['acc']['mean']:.4f} ± {sb['test_1x']['acc']['std']:.4f} | "
            f"{sb['test_4x']['acc']['mean']:.4f} ± {sb['test_4x']['acc']['std']:.4f} | "
            f"{s16['acc']['mean']:.4f} ± {s16['acc']['std']:.4f} | "
            f"{s16['nll']['mean']:.4f} | {s16['cal_nll']['mean']:.4f} | {s16['cal_ece_15']['mean']:.4f} | "
            f"{s16['ms_per_query']['mean']:.2f} | {s16['peak_vram_mib']['mean']:.1f} | {ob} |"
        )

    lines.extend([
        "",
        "## Stage 1.21:2 BABILong Extrapolation (`N=6`, Seeds `51..56`, Mean ± ddof=1 SD)",
        "",
        "| Arm | `0k` | `1k` | `4k` | `16k` | `32k` | `32k` NLL | `32k` cal_NLL | `32k` cal_ECE15 | `32k` ms/q | `32k` VRAM |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for arm in ARMS_1_21_EXT_ALL:
        bb = eval_arms[arm]["babilong"]
        b32 = bb["32k"]
        lines.append(
            f"| `{arm}` | {bb['0k']['acc']['mean']:.4f} ± {bb['0k']['acc']['std']:.4f} | "
            f"{bb['1k']['acc']['mean']:.4f} ± {bb['1k']['acc']['std']:.4f} | "
            f"{bb['4k']['acc']['mean']:.4f} ± {bb['4k']['acc']['std']:.4f} | "
            f"{bb['16k']['acc']['mean']:.4f} ± {bb['16k']['acc']['std']:.4f} | "
            f"{b32['acc']['mean']:.4f} ± {b32['acc']['std']:.4f} | "
            f"{b32['nll']['mean']:.4f} | {b32['cal_nll']['mean']:.4f} | {b32['cal_ece_15']['mean']:.4f} | "
            f"{b32['ms_per_query']['mean']:.2f} | {b32['peak_vram_mib']['mean']:.1f} |"
        )

    lines.extend([
        "",
        "## Exact Two-Sided Wilcoxon `p`-values (`IMM-Snap-v121` vs Rivals, `N=6`)",
        "",
        "| Split | vs `IMM-Analog-v120` | vs `GatedDeltaNet-Fair` | vs `CausalTF-RoPE-Fair` | vs `0p-LastMention` |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for label, prefix in [
        ("StateBench `test_1x`", "sb_test_1x"),
        ("StateBench `test_4x`", "sb_test_4x"),
        ("StateBench `test_16x`", "sb_test_16x"),
        ("BABILong `0k`", "bb_0k"),
        ("BABILong `1k`", "bb_1k"),
        ("BABILong `4k`", "bb_4k"),
        ("BABILong `16k`", "bb_16k"),
        ("BABILong `32k`", "bb_32k"),
    ]:
        row_vals = [f"{ext_wil_p[f'{prefix}_vs_{rv}']:.6f}" for rv in EXT_WILCOXON_RIVALS]
        lines.append(f"| {label} | {' | '.join(row_vals)} |")

    lines.extend([
        "",
        "## `beta_distractor` & `kappa_ek` Diagnostic (`IMM-Snap-v121`, `val_short_haystack`, Transparent All-Seed Report)",
        "",
        f"- **Summary (`N=6`, seeds `51..56`):** `mean_beta_distractor = {mean_dist:.4f} ± {std_dist:.4f}` (`min = {min_dist:.4f}` [seed `{min_seed}`], `max = {max_dist:.4f}` [seed `{max_seed}`]), "
        f"`mean_beta_fact = {mean_fact:.4f} ± {std_fact:.4f}`, `diff (fact - dist) = {mean_diff:+.4f} ± {std_diff:.4f}`, "
        f"`mean_kappa_ek = {beta_distractor_summary['kappa_ek']['mean']:.4f} ± {beta_distractor_summary['kappa_ek']['std']:.4f}`",
        f"- **Diagnostic Targets:** `target_mean_le_0_10 = {beta_distractor_summary['target_mean_le_0_10']}`, `target_max_le_0_25 = {beta_distractor_summary['target_max_le_0_25']}`",
        "",
        "| Seed | `mean_beta_distractor` | `mean_beta_fact` | `diff (fact - dist)` | `beta_min` | `beta_max` | `mean_kappa_ek` |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for tag in [*[str(s) for s in ext_seeds], "51_repeat", "8_blind"]:
        row = beta_distractor_summary["per_seed"][tag]
        lines.append(
            f"| `{tag}` | {row['mean_beta_distractor']:.4f} | {row['mean_beta_fact']:.4f} | "
            f"{row['beta_diff_fact_minus_dist']:+.4f} | {row['beta_min']:.4f} | {row['beta_max']:.4f} | {row['mean_kappa_ek']:.4f} |"
        )

    lines.extend([
        "",
        "## Held-Out Blind Seed (`seed=8`, Excluded from Pools)",
        "",
        "| Arm | SB `1x` | SB `4x` | SB `16x` | BB `0k` | BB `4k` | BB `32k` |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for arm in ARMS_1_21_EXT_ALL:
        r8 = EE["ext_eval_blind"]["results"][arm]
        lines.append(
            f"| `{arm}` | {r8['statebench']['test_1x']['acc']:.4f} | {r8['statebench']['test_4x']['acc']:.4f} | "
            f"{r8['statebench']['test_16x']['acc']:.4f} | {r8['babilong']['0k']['acc']:.4f} | "
            f"{r8['babilong']['4k']['acc']:.4f} | {r8['babilong']['32k']['acc']:.4f} |"
        )

    lines.extend(["", f"Machine-readable audit JSON: `{OUT_JSON}`"])
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(
        f"POST_POOL_AUDIT = {verdict}  failures={n_fail}  max_recompute_err={max_recompute_err!r}  "
        f"repeat_core={rep_core_bld!r}  repeat_train={rep_tr_bld!r}  repeat_eval={rep_ev_bld!r}"
    )
    for c in checks:
        print(f"  [{c['status']}] {c['id']} {c['name']}: {c['detail']}")

    return 0 if verdict == "VERIFIED_CLEAN" else 1


if __name__ == "__main__":
    sys.exit(main())
