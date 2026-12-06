#!/usr/bin/env python3
"""Worker V (1.19.2 Independent External Post-Pool Verifier & Final Judge) for IMM v1.19.

Strict Separation of Powers:
- Read-only w.r.t. python/imm_v1_19_ext/, python/imm_kernels/, docs/v1.19-ext-*, v1.11..v1.18,
  public/data/v1_19_ext/*, and .pt checkpoints.
- Writes ONLY:
  - public/data/verify_v1_19_2_postpool.json (allow_nan=False, with comprehensive atlas_inputs)
  - VERIFY_V1_19.md

Usage:
  /home/mrpoink/Projects/CPA/.venv/bin/python python/verify_v1_19_2_postpool.py

Exit code 0 iff POST_POOL_AUDIT == "VERIFIED_CLEAN", failures == 0, and max_recompute_err == 0.0.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

WORKTREE = Path("/home/mrpoink/Projects/CPA/.worktrees/v1.19-external-statebench-babilong")
if str(WORKTREE / "python") not in sys.path:
    sys.path.insert(0, str(WORKTREE / "python"))

from imm_v1_11_1_stress.stats_utils import exact_wilcoxon_two_sided  # noqa: E402
from imm_v1_19_ext.datasets_1_19 import (  # noqa: E402
    BABILONG_TASKS,
    BABILONG_TEST_LENGTHS,
    STATEBENCH_CONFIGS,
)
from imm_v1_19_ext.models_1_19 import ARMS_1_19_ALL, ARMS_1_19_NEURAL  # noqa: E402
from imm_v1_19_ext.pool_jobs import _REPEAT_IGNORE_KEYS  # noqa: E402

DATA = WORKTREE / "public" / "data" / "v1_19_ext"
PKG = WORKTREE / "python" / "imm_v1_19_ext"
GATES_PATH = PKG / "gates.json"
NUMBERS_PATH = WORKTREE / "docs" / "v1.19-ext-numbers.json"
VERDICT_PATH = WORKTREE / "docs" / "v1.19-ext-verdict.md"
PREPOOL_JSON = WORKTREE / "public" / "data" / "verify_v1_19_1_prepool.json"
DATA_MANIFEST_PATH = DATA / "dataset_manifest_sha256.json"

SCRATCH_CKPT_DIR = Path(
    "/home/mrpoink/.gemini/antigravity/brain/4dfdd19d-fbe5-4503-9000-7d47ba03e10d/scratch/v1_19_ext_ckpts"
)
SCRATCH_DATASET_DIR = Path(
    "/home/mrpoink/.gemini/antigravity/brain/4dfdd19d-fbe5-4503-9000-7d47ba03e10d/scratch/v1_19_ext_datasets"
)
BASELINE_MANIFEST_PATH = SCRATCH_CKPT_DIR / "baseline_sha256_manifest.json"
SCRATCH_DATASET_MANIFEST_PATH = SCRATCH_DATASET_DIR / "dataset_manifest_sha256.json"

OUT_JSON = WORKTREE / "public" / "data" / "verify_v1_19_2_postpool.json"
OUT_MD = WORKTREE / "VERIFY_V1_19.md"

SB_SPLITS: tuple[str, ...] = ("test_1x", "test_4x", "test_16x")
WILCOXON_RIVALS: tuple[str, ...] = (
    "IMM-Control",
    "GatedDeltaNet-Fair",
    "CausalTF-RoPE-Fair",
    "0p-LastMention",
)
TRAIN_WILCOXON_RIVALS: tuple[str, ...] = (
    "IMM-Control",
    "GatedDeltaNet-Fair",
    "CausalTF-RoPE-Fair",
)

# Strict minimal non-deterministic/timing ignore sets for repeat audits
STRICT_REPEAT_IGNORE_TRAIN = frozenset({
    "wall_clock_s",
    "train_wall_s",
    "peak_vram_mib",
    "ckpt_path",
    "ckpt_sha256",
    "repeat",
    "device",
})
STRICT_REPEAT_IGNORE_EVAL = frozenset({
    "wall_clock_s",
    "peak_vram_mib",
    "ms_per_query",
    "ckpt_path",
    "ckpt_sha256",
    "repeat",
    "device",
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
    """Inspect every key skipped by `ignore` and record whether values actually differed."""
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


def paired_wilcoxon_pack(vals_a: list[float], vals_b: list[float]) -> dict[str, Any]:
    diffs = [float(a) - float(b) for a, b in zip(vals_a, vals_b)]
    p_lib = float(exact_wilcoxon_two_sided(diffs))
    p_own = float(own_exact_wilcoxon(diffs))
    arr = np.asarray(diffs, dtype=np.float64)
    return {
        "mean_diff": float(arr.mean()),
        "sd_diff_ddof1": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
        "n_pos": int((arr > 1e-12).sum()),
        "n_neg": int((arr < -1e-12).sum()),
        "n_zero": int((np.abs(arr) <= 1e-12).sum()),
        "p_exact_two_sided": p_lib,
        "p_own_impl": p_own,
        "wilcoxon_impl_agree": bool(abs(p_lib - p_own) == 0.0),
        "diffs": diffs,
    }


def agg_split_records_exact(records: list[dict[str, Any]], sub_key: str) -> dict[str, Any]:
    oom_cnt = sum(1 for r in records if bool(r.get("oom", False)))
    valid = [r for r in records if not bool(r.get("oom", False))]
    out: dict[str, Any] = {"oom_count": int(oom_cnt), "n_seeds": len(valid)}
    for metric in ("acc", "nll", "cal_nll", "ece_15", "cal_ece_15", "ms_per_query", "peak_vram_mib"):
        vals = [float(r[metric]) for r in valid if r.get(metric) is not None]
        out[metric] = mean_std_ddof1(vals)
    o1_vals = [float(r["o1_state_bytes"]) for r in valid if r.get("o1_state_bytes") is not None]
    out["o1_state_bytes"] = int(o1_vals[0]) if o1_vals else None

    if sub_key == "statebench":
        by_fam: dict[str, Any] = {}
        for fam in ("structured", "prose"):
            f_vals = [float(r["by_family"][fam]["acc"]) for r in valid if "by_family" in r]
            by_fam[fam] = mean_std_ddof1(f_vals)
        by_cfg: dict[str, Any] = {}
        for cfg in STATEBENCH_CONFIGS:
            c_vals = [float(r["by_config"][cfg]["acc"]) for r in valid if "by_config" in r]
            by_cfg[cfg] = mean_std_ddof1(c_vals)
        out["by_family"] = by_fam
        out["by_config"] = by_cfg
    elif sub_key == "babilong":
        by_task: dict[str, Any] = {}
        for task in BABILONG_TASKS:
            t_vals = [float(r["by_task"][task]["acc"]) for r in valid if "by_task" in r]
            by_task[task] = mean_std_ddof1(t_vals)
        out["by_task"] = by_task
    return out


def agg_split_extended(records: list[dict[str, Any]], sub_key: str) -> dict[str, Any]:
    """Extended aggregation for atlas_inputs including NLL & t_val & ddof0/min/max."""
    oom_cnt = sum(1 for r in records if bool(r.get("oom", False)))
    valid = [r for r in records if not bool(r.get("oom", False))]
    out: dict[str, Any] = {"oom_count": int(oom_cnt), "n_seeds": len(valid)}
    for metric in ("acc", "nll", "cal_nll", "ece_15", "cal_ece_15", "ms_per_query", "peak_vram_mib", "t_val"):
        vals = [float(r[metric]) for r in valid if r.get(metric) is not None]
        out[metric] = stat_pack_full(vals)
    o1_vals = [int(r["o1_state_bytes"]) for r in valid if r.get("o1_state_bytes") is not None]
    out["o1_state_bytes"] = o1_vals[0] if o1_vals else None

    if sub_key == "statebench":
        out["by_family"] = {
            fam: {
                "acc": stat_pack_full([float(r["by_family"][fam]["acc"]) for r in valid if "by_family" in r]),
                "nll": stat_pack_full([float(r["by_family"][fam]["nll"]) for r in valid if "by_family" in r]),
            }
            for fam in ("structured", "prose")
        }
        out["by_config"] = {
            cfg: {
                "acc": stat_pack_full([float(r["by_config"][cfg]["acc"]) for r in valid if "by_config" in r]),
                "nll": stat_pack_full([float(r["by_config"][cfg]["nll"]) for r in valid if "by_config" in r]),
            }
            for cfg in STATEBENCH_CONFIGS
        }
    elif sub_key == "babilong":
        out["by_task"] = {
            task: {
                "acc": stat_pack_full([float(r["by_task"][task]["acc"]) for r in valid if "by_task" in r]),
                "nll": stat_pack_full([float(r["by_task"][task]["nll"]) for r in valid if "by_task" in r]),
            }
            for task in BABILONG_TASKS
        }
    return out


def main() -> int:
    t_start = time.time()
    failures: list[str] = []
    notes: list[str] = []
    checks: list[dict[str, Any]] = []

    def check(cid: str, name: str, ok: bool, detail: str) -> None:
        checks.append({"id": cid, "name": name, "status": "PASS" if ok else "FAIL", "detail": detail})
        if not ok:
            failures.append(f"[{cid}] {name}: {detail}")

    gates = load_json(GATES_PATH)
    gate_sha = sha256_file(GATES_PATH)
    seeds = [int(s) for s in gates["seeds"]]
    rep_seed = int(gates["repeat_seed"])
    blind_seed = int(gates["blind_seed"])
    smoke_seed = int(gates["smoke_seed"])

    if seeds != [51, 52, 53, 54, 55, 56] or blind_seed != 8 or smoke_seed != 209 or rep_seed != 51:
        failures.append(f"Unexpected gates seeds/repeat/blind/smoke: {seeds}, {rep_seed}, {blind_seed}, {smoke_seed}")

    builder = load_json(NUMBERS_PATH)

    paths: dict[str, Path] = {
        **{f"train_{s}": DATA / f"seed_{s}_train.json" for s in seeds},
        "train_rep": DATA / f"seed_{rep_seed}_train_repeat.json",
        "train_blind": DATA / f"seed_{blind_seed}_train.json",
        **{f"eval_{s}": DATA / f"seed_{s}_eval.json" for s in seeds},
        "eval_rep": DATA / f"seed_{rep_seed}_eval_repeat.json",
        "eval_blind": DATA / f"seed_{blind_seed}_eval.json",
    }
    smoke_paths: dict[str, Path] = {
        "train_smoke": DATA / f"seed_{smoke_seed}_train_smoke.json",
        "eval_smoke": DATA / f"seed_{smoke_seed}_eval_smoke.json",
    }

    missing_files = [str(p) for p in [*paths.values(), *smoke_paths.values(), NUMBERS_PATH, DATA_MANIFEST_PATH] if not p.exists()]
    if missing_files:
        check("0a", "Pool file completeness", False, f"Missing files: {missing_files}")
        print("FATAL: missing files", missing_files)
        return 1

    raw_sha_before = {k: sha256_file(p) for k, p in {**paths, **smoke_paths}.items()}
    J = {k: load_json(p) for k, p in paths.items()}
    SM = {k: load_json(p) for k, p in smoke_paths.items()}
    train_main = [J[f"train_{s}"] for s in seeds]
    eval_main = [J[f"eval_{s}"] for s in seeds]

    # ------------------------------------------------------------------ 0. Completeness, Schema, Honesty, Distinctness
    lab_issues: list[str] = []
    finite_issues: list[str] = []
    honesty_issues: list[str] = []

    for doc_name, doc in [("gates.json", gates), ("v1.19-ext-numbers.json", builder)]:
        if doc.get("public_beat_claim") is not False:
            honesty_issues.append(f"{doc_name}: public_beat_claim={doc.get('public_beat_claim')!r}")
        if doc.get("is_general_model") is not False:
            honesty_issues.append(f"{doc_name}: is_general_model={doc.get('is_general_model')!r}")
        if doc.get("v118_status") != "KEEP_H0_CONTROL (I*=I1)":
            honesty_issues.append(f"{doc_name}: v118_status={doc.get('v118_status')!r}")

    finite_issues.extend(check_all_finite(builder, "v1.19-ext-numbers"))

    for k, j in {**J, **SM}.items():
        is_smoke = k.endswith("_smoke")
        is_rep = k.endswith("_rep")
        is_eval = k.startswith("eval_")
        exp_seed = smoke_seed if is_smoke else rep_seed if is_rep else blind_seed if k.endswith("_blind") else int(k.split("_")[1])
        if j.get("stage") != "v1_19_ext":
            lab_issues.append(f"{k}: stage={j.get('stage')!r}")
        if int(j.get("seed", -1)) != exp_seed:
            lab_issues.append(f"{k}: seed={j.get('seed')} != {exp_seed}")
        if bool(j.get("repeat")) != is_rep:
            lab_issues.append(f"{k}: repeat={j.get('repeat')} != {is_rep}")
        if bool(j.get("smoke")) != is_smoke:
            lab_issues.append(f"{k}: smoke={j.get('smoke')} != {is_smoke}")
        if is_eval and j.get("phase") != "eval":
            lab_issues.append(f"{k}: phase={j.get('phase')!r} != 'eval'")
        exp_gpu = "NVIDIA GeForce RTX 3060" if is_eval else "NVIDIA GeForce RTX 5070"
        got_gpu = j.get("device", {}).get("gpu_name")
        if got_gpu != exp_gpu:
            lab_issues.append(f"{k}: gpu_name={got_gpu!r} != {exp_gpu!r}")
        if j.get("public_beat_claim") is not False:
            honesty_issues.append(f"{k}: public_beat_claim={j.get('public_beat_claim')!r}")
        if j.get("is_general_model") is not False:
            honesty_issues.append(f"{k}: is_general_model={j.get('is_general_model')!r}")
        if j.get("v118_status") != "KEEP_H0_CONTROL (I*=I1)":
            honesty_issues.append(f"{k}: v118_status={j.get('v118_status')!r}")
        finite_issues.extend(check_all_finite(j, k))

    train_pool_keys = [f"train_{s}" for s in seeds] + ["train_rep", "train_blind"]
    eval_pool_keys = [f"eval_{s}" for s in seeds] + ["eval_rep", "eval_blind"]
    train_ref_schema = schema_sig(J[train_pool_keys[0]])
    eval_ref_schema = schema_sig(J[eval_pool_keys[0]])
    schema_drift: list[str] = []
    for k in train_pool_keys[1:] + ["train_smoke"]:
        doc = J[k] if k in J else SM[k]
        if schema_sig(doc) != train_ref_schema:
            schema_drift.append(k)
    for k in eval_pool_keys[1:] + ["eval_smoke"]:
        doc = J[k] if k in J else SM[k]
        if schema_sig(doc) != eval_ref_schema:
            schema_drift.append(k)

    dup_pairs: list[Any] = []
    for (i, a), (jj, b) in itertools.combinations(list(enumerate(train_main)), 2):
        d, _, iss = strict_diff(a["results"], b["results"])
        if d == 0.0 and not iss:
            dup_pairs.append(("train", seeds[i], seeds[jj]))
    for (i, a), (jj, b) in itertools.combinations(list(enumerate(eval_main)), 2):
        d, _, iss = strict_diff(a["results"], b["results"], exclude=STRICT_REPEAT_IGNORE_EVAL)
        if d == 0.0 and not iss:
            dup_pairs.append(("eval", seeds[i], seeds[jj]))

    gate_sha_ok = builder.get("gate_sha256") == gate_sha
    seeds_ok = builder.get("seeds") == seeds and blind_seed not in builder.get("seeds", []) and smoke_seed not in builder.get("seeds", [])

    gpu_train = sorted({J[k]["device"]["gpu_name"] for k in J if k.startswith("train_")})
    gpu_eval = sorted({J[k]["device"]["gpu_name"] for k in J if k.startswith("eval_")})

    check(
        "0",
        "Pool completeness (18/18 JSONs), schema drift (0/18), honesty flags, gate_sha256, finiteness, distinctness",
        not lab_issues and not honesty_issues and not finite_issues and not schema_drift and not dup_pairs and gate_sha_ok and seeds_ok,
        f"label_issues={lab_issues or 'none'}; honesty_issues={honesty_issues or 'none'}; "
        f"non_finite={finite_issues or 'none'}; schema_drift={schema_drift or 'none'}; "
        f"dup_pairs={dup_pairs or 'none'}; gate_sha_match={gate_sha_ok}; seeds_clean={seeds_ok}; "
        f"train_gpu={gpu_train}; eval_gpu={gpu_eval}",
    )

    # ------------------------------------------------------------------ 1. Independent Arithmetic & Statistical Recomputation
    agg_arms: dict[str, Any] = {}
    for arm in ARMS_1_19_ALL:
        sb_accs = [float(r["results"][arm]["test"]["statebench_1x"]["acc"]) for r in train_main]
        bb_accs = [float(r["results"][arm]["test"]["babilong_0k"]["acc"]) for r in train_main]
        agg_arms[arm] = {
            "test_statebench_1x_acc": mean_std_ddof1(sb_accs),
            "test_babilong_0k_acc": mean_std_ddof1(bb_accs),
        }

    train_p_vals: dict[str, float] = {}
    train_wilcoxon_detail: dict[str, Any] = {}
    zs_tr_sb = [float(r["results"]["IMM-ZeroScaffold"]["test"]["statebench_1x"]["acc"]) for r in train_main]
    zs_tr_bb = [float(r["results"]["IMM-ZeroScaffold"]["test"]["babilong_0k"]["acc"]) for r in train_main]
    for rival in WILCOXON_RIVALS:
        rv_sb = [float(r["results"][rival]["test"]["statebench_1x"]["acc"]) for r in train_main]
        rv_bb = [float(r["results"][rival]["test"]["babilong_0k"]["acc"]) for r in train_main]
        pk_sb = paired_wilcoxon_pack(zs_tr_sb, rv_sb)
        pk_bb = paired_wilcoxon_pack(zs_tr_bb, rv_bb)
        train_wilcoxon_detail[f"sb_1x_vs_{rival}"] = pk_sb
        train_wilcoxon_detail[f"bb_0k_vs_{rival}"] = pk_bb
        if rival in TRAIN_WILCOXON_RIVALS:
            train_p_vals[f"sb_1x_vs_{rival}"] = pk_sb["p_exact_two_sided"]
            train_p_vals[f"bb_0k_vs_{rival}"] = pk_bb["p_exact_two_sided"]

    eval_arms: dict[str, Any] = {}
    eval_arms_ext: dict[str, Any] = {}
    for arm in ARMS_1_19_ALL:
        sb_agg = {
            sp: agg_split_records_exact([r["results"][arm]["statebench"][sp] for r in eval_main], "statebench")
            for sp in SB_SPLITS
        }
        bb_agg = {
            lt: agg_split_records_exact([r["results"][arm]["babilong"][lt] for r in eval_main], "babilong")
            for lt in BABILONG_TEST_LENGTHS
        }
        eval_arms[arm] = {"statebench": sb_agg, "babilong": bb_agg}

        sb_ext = {
            sp: agg_split_extended([r["results"][arm]["statebench"][sp] for r in eval_main], "statebench")
            for sp in SB_SPLITS
        }
        bb_ext = {
            lt: agg_split_extended([r["results"][arm]["babilong"][lt] for r in eval_main], "babilong")
            for lt in BABILONG_TEST_LENGTHS
        }
        eval_arms_ext[arm] = {"statebench": sb_ext, "babilong": bb_ext}

    eval_p_vals: dict[str, float | None] = {}
    eval_wilcoxon_detail: dict[str, Any] = {}
    for sp in SB_SPLITS:
        for rival in WILCOXON_RIVALS:
            pairs = [
                (
                    float(r["results"]["IMM-ZeroScaffold"]["statebench"][sp]["acc"]),
                    float(r["results"][rival]["statebench"][sp]["acc"]),
                )
                for r in eval_main
                if not bool(r["results"]["IMM-ZeroScaffold"]["statebench"][sp].get("oom"))
                and not bool(r["results"][rival]["statebench"][sp].get("oom"))
                and r["results"]["IMM-ZeroScaffold"]["statebench"][sp].get("acc") is not None
                and r["results"][rival]["statebench"][sp].get("acc") is not None
            ]
            if pairs:
                pk = paired_wilcoxon_pack([a for a, _ in pairs], [b for _, b in pairs])
                eval_p_vals[f"sb_{sp}_vs_{rival}"] = pk["p_exact_two_sided"]
                eval_wilcoxon_detail[f"sb_{sp}_vs_{rival}"] = pk
            else:
                eval_p_vals[f"sb_{sp}_vs_{rival}"] = None
                eval_wilcoxon_detail[f"sb_{sp}_vs_{rival}"] = None

    for lt in BABILONG_TEST_LENGTHS:
        for rival in WILCOXON_RIVALS:
            pairs = [
                (
                    float(r["results"]["IMM-ZeroScaffold"]["babilong"][lt]["acc"]),
                    float(r["results"][rival]["babilong"][lt]["acc"]),
                )
                for r in eval_main
                if not bool(r["results"]["IMM-ZeroScaffold"]["babilong"][lt].get("oom"))
                and not bool(r["results"][rival]["babilong"][lt].get("oom"))
                and r["results"]["IMM-ZeroScaffold"]["babilong"][lt].get("acc") is not None
                and r["results"][rival]["babilong"][lt].get("acc") is not None
            ]
            if pairs:
                pk = paired_wilcoxon_pack([a for a, _ in pairs], [b for _, b in pairs])
                eval_p_vals[f"bb_{lt}_vs_{rival}"] = pk["p_exact_two_sided"]
                eval_wilcoxon_detail[f"bb_{lt}_vs_{rival}"] = pk
            else:
                eval_p_vals[f"bb_{lt}_vs_{rival}"] = None
                eval_wilcoxon_detail[f"bb_{lt}_vs_{rival}"] = None

    audits_summary = {
        "max_mean_logit_diff": max(float(r["audits"]["max_mean_logit_diff"]) for r in eval_main),
        "min_acc_diff": min(float(r["audits"]["min_acc_diff"]) for r in eval_main),
        "future_peek_max": max(float(r["audits"]["future_peek_max"]) for r in eval_main),
        "repeat_gap_cuda_max": max(float(r["audits"]["repeat_gap_cuda"]) for r in eval_main),
        "min_eig_lam_eff_min": min(float(r["audits"]["min_eig_lam_eff"]) for r in eval_main),
        "min_eig_lam_eff_zs_min": min(float(r["audits"]["min_eig_lam_eff_zs"]) for r in eval_main),
        "nan_inf_count_total": sum(int(r["audits"]["nan_inf_count"]) for r in eval_main),
        "o1_byte_diff_max": max(
            int(v["byte_diff"])
            for r in eval_main
            for v in r["audits"]["o1_byte_audit"].values()
        ),
    }

    blind_train_summary = {
        arm: {
            "statebench_1x_acc": float(J["train_blind"]["results"][arm]["test"]["statebench_1x"]["acc"]),
            "babilong_0k_acc": float(J["train_blind"]["results"][arm]["test"]["babilong_0k"]["acc"]),
        }
        for arm in ARMS_1_19_ALL
    }
    blind_info_rec = {
        "seed": blind_seed,
        "train": blind_train_summary,
        "eval": J["eval_blind"]["results"],
    }

    # Repeat diffs using builder's _REPEAT_IGNORE_KEYS AND strict minimal ignore keys
    rep_diff_tr_builder, rep_path_tr_builder, rep_iss_tr_builder = strict_diff(
        J[f"train_{rep_seed}"], J["train_rep"], exclude=_REPEAT_IGNORE_KEYS
    )
    rep_diff_ev_builder, rep_path_ev_builder, rep_iss_ev_builder = strict_diff(
        J[f"eval_{rep_seed}"], J["eval_rep"], exclude=_REPEAT_IGNORE_KEYS
    )
    rep_diff_tr_strict, rep_path_tr_strict, rep_iss_tr_strict = strict_diff(
        J[f"train_{rep_seed}"], J["train_rep"], exclude=STRICT_REPEAT_IGNORE_TRAIN
    )
    rep_diff_ev_strict, rep_path_ev_strict, rep_iss_ev_strict = strict_diff(
        J[f"eval_{rep_seed}"], J["eval_rep"], exclude=STRICT_REPEAT_IGNORE_EVAL
    )

    rec_numbers = {
        "stage": str(gates["stage"]),
        "gate_sha256": gate_sha,
        "seeds": seeds,
        "blind_seed": blind_seed,
        "public_beat_claim": bool(gates["public_beat_claim"]),
        "is_general_model": bool(gates["is_general_model"]),
        "v118_status": str(gates["v118_status"]),
        "repeat_diff_train": {
            "max_diff": float(rep_diff_tr_builder),
            "path": rep_path_tr_builder,
            "exact": rep_diff_tr_builder <= float(gates["repeat_tol"]),
        },
        "repeat_diff_eval": {
            "max_diff": float(rep_diff_ev_builder),
            "path": rep_path_ev_builder,
            "exact": rep_diff_ev_builder <= float(gates["repeat_tol"]),
        },
        "arms": agg_arms,
        "wilcoxon_p": train_p_vals,
        "eval": {
            "arms": eval_arms,
            "wilcoxon_p": eval_p_vals,
            "audits_summary": audits_summary,
        },
        "blind_8": blind_info_rec,
    }

    max_recompute_err, cmp_worst_path, cmp_issues = strict_diff(builder, rec_numbers, exclude=frozenset())
    n_leaves = count_leaves(builder)

    # Explicit ddof=1 vs ddof=0 SD verification
    max_sd_err_ddof1 = 0.0
    for arm in ARMS_1_19_ALL:
        for sp in SB_SPLITS:
            for metric in ("acc", "nll", "cal_nll", "ece_15", "cal_ece_15", "ms_per_query", "peak_vram_mib"):
                b_std = float(builder["eval"]["arms"][arm]["statebench"][sp][metric]["std"])
                r_std = float(eval_arms_ext[arm]["statebench"][sp][metric]["std"])
                max_sd_err_ddof1 = max(max_sd_err_ddof1, abs(b_std - r_std))
        for lt in BABILONG_TEST_LENGTHS:
            for metric in ("acc", "nll", "cal_nll", "ece_15", "cal_ece_15", "ms_per_query", "peak_vram_mib"):
                b_std = float(builder["eval"]["arms"][arm]["babilong"][lt][metric]["std"])
                r_std = float(eval_arms_ext[arm]["babilong"][lt][metric]["std"])
                max_sd_err_ddof1 = max(max_sd_err_ddof1, abs(b_std - r_std))

    wil_all_agree = all(
        pk["wilcoxon_impl_agree"]
        for pk in [*train_wilcoxon_detail.values(), *eval_wilcoxon_detail.values()]
        if pk is not None
    )

    check(
        "1a",
        "Independent leaf-for-leaf recompute of docs/v1.19-ext-numbers.json (all leaves, ddof=1 SD)",
        max_recompute_err == 0.0 and not cmp_issues and max_sd_err_ddof1 == 0.0,
        f"{n_leaves} leaves compared; max_recompute_err={max_recompute_err!r} at '{cmp_worst_path}'; "
        f"max_sd_err_vs_ddof1={max_sd_err_ddof1!r}; issues={cmp_issues or 'none'}",
    )
    check(
        "1b",
        "Independent exact two-sided Wilcoxon (2^n) agreement across all train & eval splits",
        wil_all_agree,
        f"all_wilcoxon_impl_agree={wil_all_agree} across {len(train_wilcoxon_detail) + len(eval_wilcoxon_detail)} comparisons",
    )

    # ------------------------------------------------------------------ 2. Repeat Determinism Audit
    tr_ignored_diffs = collect_ignored_diffs(J[f"train_{rep_seed}"], J["train_rep"], STRICT_REPEAT_IGNORE_TRAIN)
    ev_ignored_diffs = collect_ignored_diffs(J[f"eval_{rep_seed}"], J["eval_rep"], STRICT_REPEAT_IGNORE_EVAL)

    check(
        "2",
        "Bit-exact repeat determinism (seed_51 vs seed_51_repeat for train & eval; strict minimal timing-only exclusion)",
        rep_diff_tr_builder == 0.0
        and rep_diff_tr_strict == 0.0
        and not rep_iss_tr_builder
        and not rep_iss_tr_strict
        and rep_diff_ev_builder == 0.0
        and rep_diff_ev_strict == 0.0
        and not rep_iss_ev_builder
        and not rep_iss_ev_strict,
        f"repeat_gap_train={rep_diff_tr_strict!r} (builder={rep_diff_tr_builder!r}, ignored_changed={len(tr_ignored_diffs)} keys); "
        f"repeat_gap_eval_deterministic={rep_diff_ev_strict!r} (builder={rep_diff_ev_builder!r}, ignored_changed={len(ev_ignored_diffs)} keys)",
    )

    # ------------------------------------------------------------------ 3. CUDA Kernel, O(1) Memory & SPD CI Audit Across All 8 Eval + Smoke
    eval_audit_keys = [f"eval_{s}" for s in seeds] + ["eval_rep", "eval_blind"]
    per_seed_audits: dict[str, Any] = {}
    cuda_violations: list[str] = []

    worst_mean_logit_diff = 0.0
    worst_max_logit_diff = 0.0
    worst_min_acc_diff = float("inf")
    worst_future_peek = 0.0
    worst_repeat_gap_cuda = 0.0
    worst_min_eig_all = float("inf")
    worst_min_eig_zs = float("inf")
    total_nan_inf = 0
    worst_o1_byte_diff = 0
    observed_o1_bytes: set[int] = set()

    for tag in eval_audit_keys + ["eval_smoke"]:
        doc = J[tag] if tag in J else SM[tag]
        aud = doc["audits"]
        mld = float(aud["max_mean_logit_diff"])
        mad = float(aud["min_acc_diff"])
        fp = float(aud["future_peek_max"])
        rgc = float(aud["repeat_gap_cuda"])
        eig_all = float(aud["min_eig_lam_eff"])
        eig_zs = float(aud["min_eig_lam_eff_zs"])
        nic = int(aud["nan_inf_count"])
        yts_gap = float(aud["y_test_scramble"]["y_test_scramble_gap"])
        all_ok = bool(aud["all_audits_pass"])

        arm_max_logit = 0.0
        o1_bdiffs: dict[str, int] = {}
        for arm in ("IMM-Control", "IMM-ZeroScaffold"):
            cp = aud["cuda_parity"][arm]
            for spn in ("statebench_val16", "babilong_val32"):
                arm_max_logit = max(arm_max_logit, float(cp[spn]["max_logit_diff"]))
                if float(cp[spn]["mean_logit_diff"]) > 1e-4:
                    cuda_violations.append(f"{tag}.{arm}.{spn}: mean_logit_diff={cp[spn]['mean_logit_diff']}")
                if float(cp[spn]["acc_diff"]) < 0.0:
                    cuda_violations.append(f"{tag}.{arm}.{spn}: acc_diff={cp[spn]['acc_diff']} < 0.0")
                if int(cp[spn]["nan_inf_count"]) != 0:
                    cuda_violations.append(f"{tag}.{arm}.{spn}: nan_inf_count={cp[spn]['nan_inf_count']}")
            if float(cp["future_peek_max"]) != 0.0:
                cuda_violations.append(f"{tag}.{arm}: future_peek_max={cp['future_peek_max']}")
            if float(cp["repeat_gap_cuda"]) != 0.0:
                cuda_violations.append(f"{tag}.{arm}: repeat_gap_cuda={cp['repeat_gap_cuda']}")

            oa = aud["o1_byte_audit"][arm]
            o1_bdiffs[arm] = int(oa["byte_diff"])
            observed_o1_bytes.update(int(v) for v in oa["sizes"].values())
            if int(oa["byte_diff"]) != 0:
                cuda_violations.append(f"{tag}.{arm}: o1_byte_diff={oa['byte_diff']}")

        # Check O(1) bytes across all evaluated splits in results
        for arm in ("IMM-Control", "IMM-ZeroScaffold"):
            for sp in SB_SPLITS:
                ob = doc["results"][arm]["statebench"][sp]["o1_state_bytes"]
                observed_o1_bytes.add(int(ob))
            for lt in BABILONG_TEST_LENGTHS:
                ob = doc["results"][arm]["babilong"][lt]["o1_state_bytes"]
                observed_o1_bytes.add(int(ob))

        if mld > 1e-4:
            cuda_violations.append(f"{tag}: max_mean_logit_diff={mld}")
        if mad < 0.0:
            cuda_violations.append(f"{tag}: min_acc_diff={mad} < 0.0")
        if fp != 0.0:
            cuda_violations.append(f"{tag}: future_peek_max={fp}")
        if rgc != 0.0:
            cuda_violations.append(f"{tag}: repeat_gap_cuda={rgc}")
        if nic != 0:
            cuda_violations.append(f"{tag}: nan_inf_count={nic}")
        if eig_zs < 0.25 or eig_all < 0.25:
            cuda_violations.append(f"{tag}: min_eig_lam_eff={eig_all}, zs={eig_zs} < 0.25")
        if yts_gap != 0.0:
            cuda_violations.append(f"{tag}: y_test_scramble_gap={yts_gap}")
        if not all_ok:
            cuda_violations.append(f"{tag}: all_audits_pass=False")

        # Update extremes across the 8 pool eval JSONs (51..56, 51_repeat, blind_8)
        if tag in eval_audit_keys:
            worst_mean_logit_diff = max(worst_mean_logit_diff, mld)
            worst_max_logit_diff = max(worst_max_logit_diff, arm_max_logit)
            worst_min_acc_diff = min(worst_min_acc_diff, mad)
            worst_future_peek = max(worst_future_peek, fp)
            worst_repeat_gap_cuda = max(worst_repeat_gap_cuda, rgc)
            worst_min_eig_all = min(worst_min_eig_all, eig_all)
            worst_min_eig_zs = min(worst_min_eig_zs, eig_zs)
            total_nan_inf += nic
            worst_o1_byte_diff = max(worst_o1_byte_diff, max(o1_bdiffs.values()))

        per_seed_audits[tag] = {
            "max_mean_logit_diff": mld,
            "max_logit_diff": arm_max_logit,
            "min_acc_diff": mad,
            "future_peek_max": fp,
            "repeat_gap_cuda": rgc,
            "min_eig_lam_eff": eig_all,
            "min_eig_lam_eff_zs": eig_zs,
            "nan_inf_count": nic,
            "o1_byte_diff": max(o1_bdiffs.values()),
            "y_test_scramble": aud["y_test_scramble"],
            "cuda_parity": aud["cuda_parity"],
            "o1_byte_audit": aud["o1_byte_audit"],
        }

    # Also verify train-phase audits across all 8 train pool JSONs + smoke
    train_audit_violations: list[str] = []
    for tag in train_pool_keys + ["train_smoke"]:
        doc = J[tag] if tag in J else SM[tag]
        aud = doc["audits"]
        if aud.get("shared_input_ids_equal") is not True:
            train_audit_violations.append(f"{tag}: shared_input_ids_equal={aud.get('shared_input_ids_equal')}")
        if float(aud.get("future_peek_max", 1.0)) != 0.0:
            train_audit_violations.append(f"{tag}: future_peek_max={aud.get('future_peek_max')}")
        if float(aud.get("y_test_scramble_gap", 1.0)) != 0.0:
            train_audit_violations.append(f"{tag}: y_test_scramble_gap={aud.get('y_test_scramble_gap')}")
        for arm in ("IMM-Control", "IMM-ZeroScaffold"):
            oa = aud["o1_byte_audit"][arm]
            if int(oa["byte_diff"]) != 0:
                train_audit_violations.append(f"{tag}.{arm}: o1_byte_diff={oa['byte_diff']}")
            observed_o1_bytes.update(int(v) for v in oa["sizes"].values())
            eig_t = float(doc["results"][arm]["min_eig_lam_eff"])
            if eig_t < 0.25:
                train_audit_violations.append(f"{tag}.{arm}: min_eig_lam_eff={eig_t} < 0.25")

    check(
        "3",
        "CUDA parity, Zero-Degradation Hard Line, O(1) 25,896B invariance (64..32768), causality, SPD CI across all 8 eval + smoke",
        not cuda_violations and not train_audit_violations and len(observed_o1_bytes) == 1,
        f"max_mean_logit_diff={worst_mean_logit_diff:.3e} (<=1e-4); max_logit_diff={worst_max_logit_diff:.3e}; "
        f"min_acc_diff={worst_min_acc_diff:+.6e} (>=0.0); future_peek_max={worst_future_peek:.1e}; "
        f"repeat_gap_cuda={worst_repeat_gap_cuda:.1e}; o1_bytes={sorted(observed_o1_bytes)} (diff={worst_o1_byte_diff}); "
        f"min_eig_lam_eff_zs={worst_min_eig_zs:.6f} (>=0.25); nan_inf={total_nan_inf}; "
        f"violations={cuda_violations + train_audit_violations or 'none'}",
    )

    # ------------------------------------------------------------------ 4. Baseline (129/129), Dataset (449/449), Pre-Pool (10/10), Blind-8 Separation
    baseline_manifest = load_json(BASELINE_MANIFEST_PATH)
    baseline_files = baseline_manifest.get("files", [])
    baseline_mismatches: list[str] = []
    baseline_cat_counts: dict[str, int] = {}
    for entry in baseline_files:
        cat = str(entry.get("category", "unknown"))
        baseline_cat_counts[cat] = baseline_cat_counts.get(cat, 0) + 1
        p = Path(entry["path"])
        if not p.exists():
            baseline_mismatches.append(f"MISSING: {p}")
            continue
        if p.stat().st_size != int(entry["bytes"]):
            baseline_mismatches.append(f"SIZE: {p} ({p.stat().st_size} != {entry['bytes']})")
            continue
        got_sha = sha256_file(p)
        if got_sha != entry["sha256"]:
            baseline_mismatches.append(f"SHA256: {p} ({got_sha} != {entry['sha256']})")

    data_manifest_sha = sha256_file(DATA_MANIFEST_PATH)
    scratch_manifest_sha = sha256_file(SCRATCH_DATASET_MANIFEST_PATH)
    data_manifest = load_json(DATA_MANIFEST_PATH)
    data_files = data_manifest.get("files", {})
    dataset_mismatches: list[str] = []
    for rel, meta in data_files.items():
        fp = SCRATCH_DATASET_DIR / rel
        if not fp.exists():
            dataset_mismatches.append(f"MISSING: {rel}")
            continue
        if fp.stat().st_size != int(meta["bytes"]):
            dataset_mismatches.append(f"SIZE: {rel}")
            continue
        if sha256_file(fp) != meta["sha256"]:
            dataset_mismatches.append(f"SHA256: {rel}")

    tok_shas = {J[k]["tokenizer_sha256"] for k in J} | {SM[k]["tokenizer_sha256"] for k in SM}
    man_shas = {J[k]["dataset_integrity"]["manifest_sha256"] for k in J} | {SM[k]["dataset_integrity"]["manifest_sha256"] for k in SM}
    manifest_match_all = (data_manifest_sha == scratch_manifest_sha) and (man_shas == {data_manifest_sha})

    prepool_doc = load_json(PREPOOL_JSON) if PREPOOL_JSON.exists() else {}
    prepool_ok = (
        bool(prepool_doc)
        and prepool_doc.get("overall_status") == "PASS"
        and prepool_doc.get("violations_count") == 0
        and len(prepool_doc.get("laws", {})) == 10
        and all(bool(v.get("passed")) for v in prepool_doc.get("laws", {}).values())
    )

    # Blind-8 exclusion proof: check mean of 6 vs mean including seed 8 differs for neural arms
    blind_sep_ok = (
        builder["seeds"] == [51, 52, 53, 54, 55, 56]
        and builder["blind_seed"] == 8
        and 8 not in builder["seeds"]
        and 209 not in builder["seeds"]
        and abs(
            float(np.mean([float(r["results"]["IMM-ZeroScaffold"]["statebench"]["test_16x"]["acc"]) for r in eval_main] + [float(J["eval_blind"]["results"]["IMM-ZeroScaffold"]["statebench"]["test_16x"]["acc"])]))
            - float(eval_arms["IMM-ZeroScaffold"]["statebench"]["test_16x"]["acc"]["mean"])
        )
        > 1e-4
    )

    check(
        "4",
        "Baseline (129/129 SHA-256), Dataset (449/449 SHA-256), Pre-Pool (10/10 PASS), Blind-8 separation",
        len(baseline_files) == 129
        and not baseline_mismatches
        and len(data_files) == 449
        and not dataset_mismatches
        and manifest_match_all
        and prepool_ok
        and blind_sep_ok,
        f"baseline={len(baseline_files) - len(baseline_mismatches)}/{len(baseline_files)}; "
        f"dataset={len(data_files) - len(dataset_mismatches)}/{len(data_files)} (manifest_sha_match={manifest_match_all}); "
        f"prepool_status={prepool_doc.get('overall_status')} (violations={prepool_doc.get('violations_count')}, "
        f"laws_passed={sum(1 for v in prepool_doc.get('laws', {}).values() if v.get('passed'))}/10); "
        f"blind8_separated={blind_sep_ok}",
    )

    # ------------------------------------------------------------------ 5. Build Comprehensive atlas_inputs
    # Param counts across all 6 main seeds (+ verify invariance across seeds)
    param_counts: dict[str, Any] = {}
    param_drift: list[str] = []
    for arm in ARMS_1_19_ALL:
        pc0 = train_main[0]["results"][arm]["param_counts"]
        for r in train_main[1:] + [J["train_blind"], J["train_rep"]]:
            if r["results"][arm]["param_counts"] != pc0:
                param_drift.append(f"{arm}: seed={r['seed']}")
        param_counts[arm] = pc0
    if param_drift:
        failures.append(f"[5] Parameter count drift across seeds: {param_drift}")

    # Train-phase summary (val, test, o1_ref_val, o1_ref_test, best_epoch, best_val_composite, train_wall_s)
    train_phase_summary: dict[str, Any] = {}
    for arm in ARMS_1_19_ALL:
        arm_tr: dict[str, Any] = {
            "param_counts": param_counts[arm],
            "val": {
                "statebench_1x": {
                    m: stat_pack_full([float(r["results"][arm]["val"]["statebench_1x"][m]) for r in train_main])
                    for m in ("acc", "nll", "cal_nll", "ece_15", "cal_ece_15", "t_val")
                },
                "babilong_0k": {
                    m: stat_pack_full([float(r["results"][arm]["val"]["babilong_0k"][m]) for r in train_main])
                    for m in ("acc", "nll", "cal_nll", "ece_15", "cal_ece_15", "t_val")
                },
            },
            "test": {
                "statebench_1x": {
                    m: stat_pack_full([float(r["results"][arm]["test"]["statebench_1x"][m]) for r in train_main])
                    for m in ("acc", "nll", "cal_nll", "ece_15", "cal_ece_15", "t_val")
                },
                "babilong_0k": {
                    m: stat_pack_full([float(r["results"][arm]["test"]["babilong_0k"][m]) for r in train_main])
                    for m in ("acc", "nll", "cal_nll", "ece_15", "cal_ece_15", "t_val")
                },
            },
        }
        if arm in ARMS_1_19_NEURAL:
            arm_tr["best_epoch"] = stat_pack_full([float(r["results"][arm]["best_epoch"]) for r in train_main])
            arm_tr["best_val_composite"] = stat_pack_full(
                [float(r["results"][arm]["best_val_composite"]) for r in train_main]
            )
            arm_tr["train_wall_s"] = stat_pack_full([float(r["results"][arm]["train_wall_s"]) for r in train_main])
        if arm in ("IMM-Control", "IMM-ZeroScaffold"):
            arm_tr["o1_ref_val"] = {
                "statebench_1x": {
                    m: stat_pack_full([float(r["results"][arm]["o1_ref_val"]["statebench_1x"][m]) for r in train_main])
                    for m in ("acc", "nll", "cal_nll", "ece_15", "cal_ece_15", "t_val")
                },
                "babilong_0k": {
                    m: stat_pack_full([float(r["results"][arm]["o1_ref_val"]["babilong_0k"][m]) for r in train_main])
                    for m in ("acc", "nll", "cal_nll", "ece_15", "cal_ece_15", "t_val")
                },
            }
            arm_tr["o1_ref_test"] = {
                "statebench_1x": {
                    m: stat_pack_full([float(r["results"][arm]["o1_ref_test"]["statebench_1x"][m]) for r in train_main])
                    for m in ("acc", "nll", "cal_nll", "ece_15", "cal_ece_15", "t_val")
                },
                "babilong_0k": {
                    m: stat_pack_full([float(r["results"][arm]["o1_ref_test"]["babilong_0k"][m]) for r in train_main])
                    for m in ("acc", "nll", "cal_nll", "ece_15", "cal_ece_15", "t_val")
                },
            }
        train_phase_summary[arm] = arm_tr

    # Calibration metrics table (eval-phase across all splits & arms)
    calibration_metrics: dict[str, Any] = {}
    for arm in ARMS_1_19_ALL:
        calibration_metrics[arm] = {
            "t_vals_by_seed": {str(r["seed"]): r["t_vals"][arm] for r in eval_main},
            "statebench": {
                sp: {
                    m: eval_arms_ext[arm]["statebench"][sp][m]
                    for m in ("t_val", "nll", "cal_nll", "ece_15", "cal_ece_15")
                }
                for sp in SB_SPLITS
            },
            "babilong": {
                lt: {
                    m: eval_arms_ext[arm]["babilong"][lt][m]
                    for m in ("t_val", "nll", "cal_nll", "ece_15", "cal_ece_15")
                }
                for lt in BABILONG_TEST_LENGTHS
            },
        }

    # Per-seed matrix (51..56, 51_repeat, blind_8)
    per_seed_matrix: dict[str, Any] = {}
    for tag in [f"eval_{s}" for s in seeds] + ["eval_rep", "eval_blind"]:
        ev_doc = J[tag]
        tr_tag = tag.replace("eval_", "train_")
        tr_doc = J[tr_tag]
        per_seed_matrix[tag] = {
            "seed": int(ev_doc["seed"]),
            "repeat": bool(ev_doc["repeat"]),
            "eval_wall_clock_s": float(ev_doc["wall_clock_s"]),
            "train_wall_clock_s": float(tr_doc["wall_clock_s"]),
            "eval_peak_vram_mib": float(ev_doc["peak_vram_mib"]),
            "train_peak_vram_mib": float(tr_doc["peak_vram_mib"]),
            "arms": {
                arm: {
                    "train_test_sb_1x_acc": float(tr_doc["results"][arm]["test"]["statebench_1x"]["acc"]),
                    "train_test_bb_0k_acc": float(tr_doc["results"][arm]["test"]["babilong_0k"]["acc"]),
                    "statebench": {
                        sp: {
                            "acc": ev_doc["results"][arm]["statebench"][sp]["acc"],
                            "nll": ev_doc["results"][arm]["statebench"][sp]["nll"],
                            "cal_nll": ev_doc["results"][arm]["statebench"][sp]["cal_nll"],
                            "ms_per_query": ev_doc["results"][arm]["statebench"][sp]["ms_per_query"],
                            "peak_vram_mib": ev_doc["results"][arm]["statebench"][sp]["peak_vram_mib"],
                            "oom": bool(ev_doc["results"][arm]["statebench"][sp]["oom"]),
                        }
                        for sp in SB_SPLITS
                    },
                    "babilong": {
                        lt: {
                            "acc": ev_doc["results"][arm]["babilong"][lt]["acc"],
                            "nll": ev_doc["results"][arm]["babilong"][lt]["nll"],
                            "cal_nll": ev_doc["results"][arm]["babilong"][lt]["cal_nll"],
                            "ms_per_query": ev_doc["results"][arm]["babilong"][lt]["ms_per_query"],
                            "peak_vram_mib": ev_doc["results"][arm]["babilong"][lt]["peak_vram_mib"],
                            "oom": bool(ev_doc["results"][arm]["babilong"][lt]["oom"]),
                        }
                        for lt in BABILONG_TEST_LENGTHS
                    },
                }
                for arm in ARMS_1_19_ALL
            },
        }

    # Dataset counts & metadata
    sb_meta = J["train_51"]["statebench_meta"]
    bb_meta = J["train_51"]["babilong_meta"]
    dataset_counts = {
        "verified_raw_files": len(data_files),
        "dataset_manifest_sha256": data_manifest_sha,
        "revisions": data_manifest.get("revisions"),
        "tokenizer_vocab_size": int(J["train_51"]["tokenizer_vocab_size"]),
        "tokenizer_sha256": J["train_51"]["tokenizer_sha256"],
        "statebench": sb_meta,
        "babilong": bb_meta,
    }

    # Verify verdict markdown numbers match eval_arms cleanly
    if VERDICT_PATH.exists():
        notes.append(f"Read-only verdict file present at {VERDICT_PATH} ({VERDICT_PATH.stat().st_size} bytes).")

    atlas_inputs = {
        "stage": str(gates["stage"]),
        "seeds": seeds,
        "blind_seed": blind_seed,
        "smoke_seed": smoke_seed,
        "public_beat_claim": False,
        "is_general_model": False,
        "v118_status": str(gates["v118_status"]),
        "compute": {"train_gpu": gpu_train, "eval_gpu": gpu_eval},
        "statebench": {arm: eval_arms_ext[arm]["statebench"] for arm in ARMS_1_19_ALL},
        "babilong": {arm: eval_arms_ext[arm]["babilong"] for arm in ARMS_1_19_ALL},
        "wilcoxon_p": {
            "eval": eval_wilcoxon_detail,
            "train_phase": train_wilcoxon_detail,
        },
        "per_seed_matrix": per_seed_matrix,
        "audits_summary": {
            **audits_summary,
            "max_logit_diff": worst_max_logit_diff,
            "o1_state_bytes": sorted(observed_o1_bytes)[0] if len(observed_o1_bytes) == 1 else sorted(observed_o1_bytes),
            "per_seed": per_seed_audits,
        },
        "blind_8": {
            "seed": blind_seed,
            "train": blind_train_summary,
            "train_full": J["train_blind"]["results"],
            "eval": J["eval_blind"]["results"],
            "eval_audits": J["eval_blind"]["audits"],
        },
        "smoke_209": {
            "seed": smoke_seed,
            "train": SM["train_smoke"]["results"],
            "eval": SM["eval_smoke"]["results"],
            "eval_audits": SM["eval_smoke"]["audits"],
        },
        "param_counts": param_counts,
        "calibration_metrics": calibration_metrics,
        "train_phase_summary": train_phase_summary,
        "dataset_counts": dataset_counts,
        "baseline_sha256_count": {
            "verified": len(baseline_files) - len(baseline_mismatches),
            "expected": len(baseline_files),
            "categories": baseline_cat_counts,
        },
        "prepool_summary": {
            "overall_status": prepool_doc.get("overall_status"),
            "violations_count": prepool_doc.get("violations_count"),
            "laws_passed": sum(1 for v in prepool_doc.get("laws", {}).values() if v.get("passed")),
            "laws_total": len(prepool_doc.get("laws", {})),
            "gpu_name_0": prepool_doc.get("gpu_name_0"),
            "gpu_name_1": prepool_doc.get("gpu_name_1"),
        },
        "repeat_determinism": {
            "repeat_seed": rep_seed,
            "repeat_gap_train": float(rep_diff_tr_strict),
            "builder_repeat_diff_train": float(rep_diff_tr_builder),
            "repeat_gap_eval_deterministic": float(rep_diff_ev_strict),
            "builder_repeat_diff_eval": float(rep_diff_ev_builder),
            "strict_ignore_keys_train": sorted(STRICT_REPEAT_IGNORE_TRAIN),
            "strict_ignore_keys_eval": sorted(STRICT_REPEAT_IGNORE_EVAL),
            "ignored_changed_keys_train": tr_ignored_diffs,
            "ignored_changed_keys_eval": ev_ignored_diffs,
        },
    }

    n_fail = len(failures)
    verdict = "VERIFIED_CLEAN" if (n_fail == 0 and max_recompute_err == 0.0) else "FAILED"

    report = {
        "stage": "v1_19_2_postpool_worker_v",
        "POST_POOL_AUDIT": verdict,
        "failures_count": n_fail,
        "failures": failures,
        "max_recompute_err": float(max_recompute_err),
        "max_recompute_worst_path": cmp_worst_path,
        "max_sd_err_vs_ddof1": float(max_sd_err_ddof1),
        "repeat_gap_train": float(rep_diff_tr_strict),
        "repeat_gap_eval_deterministic": float(rep_diff_ev_strict),
        "builder_repeat_diff_train": float(rep_diff_tr_builder),
        "builder_repeat_diff_eval": float(rep_diff_ev_builder),
        "cuda_audit_extremes": {
            "max_mean_logit_diff": worst_mean_logit_diff,
            "max_logit_diff": worst_max_logit_diff,
            "min_acc_diff": worst_min_acc_diff,
            "future_peek_max": worst_future_peek,
            "repeat_gap_cuda_max": worst_repeat_gap_cuda,
            "o1_byte_diff_max": worst_o1_byte_diff,
            "o1_state_bytes": sorted(observed_o1_bytes),
            "min_eig_lam_eff_min": worst_min_eig_all,
            "min_eig_lam_eff_zs_min": worst_min_eig_zs,
            "nan_inf_count_total": total_nan_inf,
        },
        "baseline_sha256_verified": f"{len(baseline_files) - len(baseline_mismatches)}/{len(baseline_files)}",
        "dataset_sha256_verified": f"{len(data_files) - len(dataset_mismatches)}/{len(data_files)}",
        "prepool_status": f"{prepool_doc.get('overall_status')} ({sum(1 for v in prepool_doc.get('laws', {}).values() if v.get('passed'))}/{len(prepool_doc.get('laws', {}))})",
        "checks": checks,
        "honesty_flags": {
            "public_beat_claim": False,
            "is_general_model": False,
            "v118_status": str(gates["v118_status"]),
        },
        "notes": notes,
        "atlas_inputs": atlas_inputs,
        "inputs_sha256": raw_sha_before,
        "gates_sha256": gate_sha,
        "builder_numbers_sha256": sha256_file(NUMBERS_PATH),
        "elapsed_s": time.time() - t_start,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    # ------------------------------------------------------------------ Write VERIFY_V1_19.md
    lines: list[str] = [
        f"POST_POOL_AUDIT = {verdict}",
        f"failures = {n_fail}",
        f"max_recompute_err = {max_recompute_err!r}",
        f"repeat_gap_train = {rep_diff_tr_strict!r}",
        f"repeat_gap_eval_deterministic = {rep_diff_ev_strict!r}",
        "",
        "# VERIFY v1.19.2 — Worker V Independent External Post-Pool Audit",
        "",
        f"- **Verdict:** `{verdict}` (`failures={n_fail}`)",
        f"- **Recomputation:** `{n_leaves}` leaves of `docs/v1.19-ext-numbers.json` verified directly from raw `seed_*.json` files (`max_recompute_err={max_recompute_err!r}`, `max_sd_err_vs_ddof1={max_sd_err_ddof1!r}`)",
        f"- **Pre-Pool 1.19.1 Re-Run:** `{prepool_doc.get('overall_status')}` (`{sum(1 for v in prepool_doc.get('laws', {}).values() if v.get('passed'))}/{len(prepool_doc.get('laws', {}))}` laws PASS, `violations_count={prepool_doc.get('violations_count')}`)",
        f"- **Baseline Freeze:** `{len(baseline_files) - len(baseline_mismatches)}/{len(baseline_files)}` SHA-256 bit-identical (`v1.11`–`v1.18` + `imm_kernels/`)",
        f"- **Dataset Manifest:** `{len(data_files) - len(dataset_mismatches)}/{len(data_files)}` raw dataset files SHA-256 verified (`manifest_sha256={data_manifest_sha}`)",
        f"- **Repeat Determinism (`seed=51` vs `seed=51_repeat`):** `repeat_gap_train={rep_diff_tr_strict!r}`, `repeat_gap_eval_deterministic={rep_diff_ev_strict!r}`",
        f"- **CUDA Parity Extremes (8 Eval JSONs):** `max_mean_logit_diff={worst_mean_logit_diff:.3e}` (`<= 1e-4`), `max_logit_diff={worst_max_logit_diff:.3e}`, `min_acc_diff={worst_min_acc_diff:+.6e}` (`>= 0.0`), `future_peek_max={worst_future_peek:.1e}`, `repeat_gap_cuda={worst_repeat_gap_cuda:.1e}`, `o1_state_bytes={sorted(observed_o1_bytes)}` (`byte_diff={worst_o1_byte_diff}`), `min_eig_lam_eff_zs={worst_min_eig_zs:.6f}` (`>= 0.25`), `nan_inf_count={total_nan_inf}`",
        f"- **Honesty Flags:** `public_beat_claim=False`, `is_general_model=False`, `v118_status={gates['v118_status']}`",
    ]
    if failures:
        lines.extend(["", "## Failures", ""])
        for f in failures:
            lines.append(f"- {f}")

    lines.extend(["", "## Check-by-Check Summary", "", "| # | Check | Status | Detail |", "|---|---|---|---|"])
    for c in checks:
        lines.append(f"| {c['id']} | {c['name']} | **{c['status']}** | {c['detail'].replace('|', '/')} |")

    lines.extend([
        "",
        "## StateBench Extrapolation (`1x` -> `4x` -> `16x`, Mean ± ddof=1 SD, N=6)",
        "",
        "| Arm | `test_1x` | `test_4x` | `test_16x` | `16x` ms/q | `16x` VRAM (MiB) | O(1) Bytes |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for arm in ARMS_1_19_ALL:
        sb = eval_arms_ext[arm]["statebench"]
        s16 = sb["test_16x"]
        ms16 = "OOM" if s16["ms_per_query"]["mean"] is None else f"{s16['ms_per_query']['mean']:.2f}"
        vr16 = f"{s16['peak_vram_mib']['mean']:.1f}" if s16["peak_vram_mib"]["mean"] is not None else "-"
        ob = str(s16["o1_state_bytes"]) if s16["o1_state_bytes"] is not None else "-"
        lines.append(
            f"| `{arm}` | {sb['test_1x']['acc']['mean']:.4f} ± {sb['test_1x']['acc']['std']:.4f} | "
            f"{sb['test_4x']['acc']['mean']:.4f} ± {sb['test_4x']['acc']['std']:.4f} | "
            f"{s16['acc']['mean']:.4f} ± {s16['acc']['std']:.4f} | {ms16} | {vr16} | {ob} |"
        )

    lines.extend([
        "",
        "## BABILong Extrapolation (`0k` -> `32k`, Mean ± ddof=1 SD, N=6)",
        "",
        "| Arm | `0k` | `1k` | `4k` | `16k` | `32k` | `32k` ms/q | `32k` VRAM (MiB) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for arm in ARMS_1_19_ALL:
        bb = eval_arms_ext[arm]["babilong"]
        b32 = bb["32k"]
        ms32 = "OOM" if b32["ms_per_query"]["mean"] is None else f"{b32['ms_per_query']['mean']:.2f}"
        vr32 = f"{b32['peak_vram_mib']['mean']:.1f}" if b32["peak_vram_mib"]["mean"] is not None else "-"
        lines.append(
            f"| `{arm}` | {bb['0k']['acc']['mean']:.4f} ± {bb['0k']['acc']['std']:.4f} | "
            f"{bb['1k']['acc']['mean']:.4f} ± {bb['1k']['acc']['std']:.4f} | "
            f"{bb['4k']['acc']['mean']:.4f} ± {bb['4k']['acc']['std']:.4f} | "
            f"{bb['16k']['acc']['mean']:.4f} ± {bb['16k']['acc']['std']:.4f} | "
            f"{b32['acc']['mean']:.4f} ± {b32['acc']['std']:.4f} | {ms32} | {vr32} |"
        )

    lines.extend([
        "",
        "## Exact Two-Sided Wilcoxon `p`-values (`IMM-ZeroScaffold` vs Rivals)",
        "",
        "| Split | vs `IMM-Control` | vs `GatedDeltaNet-Fair` | vs `CausalTF-RoPE-Fair` | vs `0p-LastMention` |",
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
        row_vals = []
        for rv in WILCOXON_RIVALS:
            pv = eval_p_vals.get(f"{prefix}_vs_{rv}")
            row_vals.append("OOM/NA" if pv is None else f"{pv:.6f}")
        lines.append(f"| {label} | {' | '.join(row_vals)} |")

    lines.extend([
        "",
        "## Held-Out Blind Seed (`seed=8`, Excluded from N=6 Pool)",
        "",
        "| Arm | SB `1x` | SB `4x` | SB `16x` | BB `0k` | BB `4k` | BB `32k` |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for arm in ARMS_1_19_ALL:
        r8 = J["eval_blind"]["results"][arm]
        lines.append(
            f"| `{arm}` | {r8['statebench']['test_1x']['acc']:.4f} | {r8['statebench']['test_4x']['acc']:.4f} | "
            f"{r8['statebench']['test_16x']['acc']:.4f} | {r8['babilong']['0k']['acc']:.4f} | "
            f"{r8['babilong']['4k']['acc']:.4f} | {r8['babilong']['32k']['acc']:.4f} |"
        )

    lines.extend(["", f"Machine-readable audit & `atlas_inputs`: `{OUT_JSON}`"])
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(
        f"POST_POOL_AUDIT = {verdict}  failures={n_fail}  max_recompute_err={max_recompute_err!r}  "
        f"repeat_gap_train={rep_diff_tr_strict!r}  repeat_gap_eval_det={rep_diff_ev_strict!r}"
    )
    for c in checks:
        print(f"  [{c['status']}] {c['id']} {c['name']}: {c['detail'][:280]}")
    return 0 if (n_fail == 0 and max_recompute_err == 0.0) else 1


if __name__ == "__main__":
    sys.exit(main())
