"""Extended AST Zero-Crutch, Zero-Cheat & Preflight Governance Scanner for IMM v1.42.

Enforces:
  1. All v1.41 zero-crutch AST rules (0 b_ext, 0 stationary_mean_l0, 0 Gram-Schmidt,
     0 BPE glyph/'startswith' runtime heuristics, 0 hardcoded tr(Sigma)/ponder_entropy
     cutoffs, 0 /home/ leaks, 0 'Worker #' aliases).
  2. Zero conv_ring bypass reads in ponder/fork modules.
  3. Zero hidden-test peeking in speculative Best-of-N rerankers/selectors
     (banning canonical_solution / hidden_tests / test_list / check_program inside
     any rerank/select/score function!).
  4. Mandatory machine-checked preflight_math validation (roofline HBM bytes/FLOPs/AI,
     VRAM tensor budget, closed-form hyperparameter derivations).
  5. Strict <= 2 GPU-run budget per track audited directly against SQLite queue.db!
"""

from __future__ import annotations

import ast
import json
import math
import re
import sqlite3
from pathlib import Path
from typing import Any

try:
    from imm_v1_41_inhouse.ast_zero_crutch_v141 import (
        FORBIDDEN_ATTR_CALLS_ON_PIECE,
        FORBIDDEN_IDENTIFIERS as V141_FORBIDDEN_IDENTIFIERS,
        FORBIDDEN_STRINGS_RUNTIME,
        FORBIDDEN_THRESHOLD_LHS_HINTS,
        HOME_LEAK_RE,
        PIECE_VAR_HINTS,
        WORKER_ALIAS_RE,
    )
except ImportError:
    from python.imm_v1_41_inhouse.ast_zero_crutch_v141 import (
        FORBIDDEN_ATTR_CALLS_ON_PIECE,
        FORBIDDEN_IDENTIFIERS as V141_FORBIDDEN_IDENTIFIERS,
        FORBIDDEN_STRINGS_RUNTIME,
        FORBIDDEN_THRESHOLD_LHS_HINTS,
        HOME_LEAK_RE,
        PIECE_VAR_HINTS,
        WORKER_ALIAS_RE,
    )

FORBIDDEN_IDENTIFIERS_V142: tuple[str, ...] = V141_FORBIDDEN_IDENTIFIERS + (
    "synthetic_gaussian_inject",
    "forced_reply",
    "peek_hidden_test",
)

# Identifiers strictly forbidden inside any speculative rollout selector / reranker function
HIDDEN_TEST_IDENTIFIERS: tuple[str, ...] = (
    "canonical_solution",
    "hidden_test",
    "hidden_tests",
    "grading_test",
    "grading_assert",
    "test_list",
    "challenge_test_list",
    "reference_solution",
)

RERANK_FUNC_HINTS: tuple[str, ...] = (
    "rerank",
    "select_branch",
    "score_branch",
    "choose_branch",
    "best_of",
    "speculative_select",
)

REQUIRED_PREFLIGHT_KEYS: tuple[str, ...] = (
    "track_id",
    "roofline",
    "vram_budget_mib",
    "closed_form_derivations",
    "signed_by_model",
)

REQUIRED_ROOFLINE_KEYS: tuple[str, ...] = (
    "hbm_bytes_per_token",
    "flops_per_token",
    "arithmetic_intensity_flops_per_byte",
    "rtx_5070_bw_gb_s",
    "rtx_3060_bw_gb_s",
)


def scan_python_file_v142(path: Path) -> list[dict[str, Any]]:
    """Scan a single Python source file for v1.42 zero-crutch & zero-cheat violations."""
    violations: list[dict[str, Any]] = []
    if path.name == "ast_zero_crutch_v142.py":
        return violations

    src = path.read_text(encoding="utf-8")
    for lineno, line in enumerate(src.splitlines(), 1):
        if HOME_LEAK_RE.search(line):
            violations.append(
                {
                    "file": path.name,
                    "line": lineno,
                    "rule": "no_home_path_leak",
                    "detail": line.strip()[:120],
                }
            )
        if WORKER_ALIAS_RE.search(line):
            violations.append(
                {
                    "file": path.name,
                    "line": lineno,
                    "rule": "no_worker_alias",
                    "detail": line.strip()[:120],
                }
            )

    tree = ast.parse(src, filename=str(path))
    is_test = path.name.startswith("test_")

    for node in ast.walk(tree):
        # 1. Forbidden identifiers everywhere
        if isinstance(node, ast.Name):
            low = node.id.lower()
            for bad in FORBIDDEN_IDENTIFIERS_V142:
                if bad in low:
                    violations.append(
                        {
                            "file": path.name,
                            "line": getattr(node, "lineno", 0),
                            "rule": f"forbidden_identifier:{bad}",
                            "detail": node.id,
                        }
                    )
        elif isinstance(node, ast.Attribute):
            low = node.attr.lower()
            for bad in FORBIDDEN_IDENTIFIERS_V142:
                if bad in low:
                    violations.append(
                        {
                            "file": path.name,
                            "line": getattr(node, "lineno", 0),
                            "rule": f"forbidden_attribute:{bad}",
                            "detail": node.attr,
                        }
                    )

        # 2. Runtime-only checks (non-test production code)
        if not is_test:
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                for glyph in FORBIDDEN_STRINGS_RUNTIME:
                    if glyph in node.value:
                        violations.append(
                            {
                                "file": path.name,
                                "line": getattr(node, "lineno", 0),
                                "rule": "forbidden_bpe_glyph_inspection",
                                "detail": repr(node.value[:40]),
                            }
                        )

            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr in FORBIDDEN_ATTR_CALLS_ON_PIECE
            ):
                base = node.func.value
                base_name = base.id.lower() if isinstance(base, ast.Name) else ""
                if any(h in base_name for h in PIECE_VAR_HINTS):
                    violations.append(
                        {
                            "file": path.name,
                            "line": getattr(node, "lineno", 0),
                            "rule": "forbidden_piece_prefix_heuristic",
                            "detail": f"{base_name}.{node.func.attr}(...)",
                        }
                    )

            if isinstance(node, ast.Compare):
                left_names = [
                    n.id.lower() for n in ast.walk(node.left) if isinstance(n, ast.Name)
                ] + [
                    n.attr.lower()
                    for n in ast.walk(node.left)
                    if isinstance(n, ast.Attribute)
                ]
                has_const_rhs = any(
                    isinstance(c, ast.Constant) and isinstance(c.value, (int, float))
                    for c in node.comparators
                )
                if has_const_rhs:
                    for nm in left_names:
                        if any(h in nm for h in FORBIDDEN_THRESHOLD_LHS_HINTS):
                            violations.append(
                                {
                                    "file": path.name,
                                    "line": getattr(node, "lineno", 0),
                                    "rule": "forbidden_hardcoded_uncertainty_cutoff",
                                    "detail": nm,
                                }
                            )

            # 3. Ban hidden-test peeking inside speculative rerank/select functions
            if isinstance(node, ast.FunctionDef):
                fn_low = node.name.lower()
                if any(h in fn_low for h in RERANK_FUNC_HINTS):
                    for sub in ast.walk(node):
                        if isinstance(sub, ast.Name):
                            sub_low = sub.id.lower()
                            for bad_t in HIDDEN_TEST_IDENTIFIERS:
                                if bad_t in sub_low:
                                    violations.append(
                                        {
                                            "file": path.name,
                                            "line": getattr(sub, "lineno", node.lineno),
                                            "rule": "forbidden_hidden_test_peeking",
                                            "detail": f"{node.name} references {sub.id}",
                                        }
                                    )
                        elif isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                            sub_low = sub.value.lower()
                            for bad_t in HIDDEN_TEST_IDENTIFIERS:
                                if bad_t == sub_low:
                                    violations.append(
                                        {
                                            "file": path.name,
                                            "line": getattr(sub, "lineno", node.lineno),
                                            "rule": "forbidden_hidden_test_key_peeking",
                                            "detail": f"{node.name} accesses key {sub.value!r}",
                                        }
                                    )

    return violations


def _audit_numeric_tree(
    obj: Any,
    prefix: str,
    errors: list[str],
    *,
    require_non_negative: bool = True,
) -> None:
    """Recursively assert every numeric leaf is finite (and >= 0 when required)."""
    if isinstance(obj, bool) or obj is None:
        return
    if isinstance(obj, (int, float)):
        fv = float(obj)
        if not math.isfinite(fv):
            err = f"non_finite:{prefix}"
            if err not in errors:
                errors.append(err)
        elif require_non_negative and fv < 0.0:
            err = f"negative_value:{prefix}"
            if err not in errors:
                errors.append(err)
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            _audit_numeric_tree(v, f"{prefix}.{k}", errors, require_non_negative=require_non_negative)
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _audit_numeric_tree(v, f"{prefix}[{i}]", errors, require_non_negative=require_non_negative)


def validate_preflight_math(payload: dict[str, Any]) -> dict[str, Any]:
    """Validate that a track's preflight_math receipt is complete and mathematically finite."""
    errors: list[str] = []
    for k in REQUIRED_PREFLIGHT_KEYS:
        if k not in payload or payload[k] is None:
            errors.append(f"missing_key:{k}")

    rl = payload.get("roofline")
    if not isinstance(rl, dict):
        errors.append("roofline_not_dict")
    else:
        for rk in REQUIRED_ROOFLINE_KEYS:
            val = rl.get(rk)
            if (
                isinstance(val, bool)
                or not isinstance(val, (int, float))
                or not math.isfinite(float(val))
                or float(val) <= 0.0
            ):
                errors.append(f"invalid_roofline:{rk}")
        _audit_numeric_tree(rl, "roofline", errors, require_non_negative=True)
        # Cross-check arithmetic intensity consistency within 2%
        hb = rl.get("hbm_bytes_per_token")
        fl = rl.get("flops_per_token")
        ai = rl.get("arithmetic_intensity_flops_per_byte")
        if (
            not isinstance(hb, bool)
            and not isinstance(fl, bool)
            and not isinstance(ai, bool)
            and isinstance(hb, (int, float))
            and isinstance(fl, (int, float))
            and isinstance(ai, (int, float))
            and math.isfinite(float(hb))
            and math.isfinite(float(fl))
            and math.isfinite(float(ai))
            and float(hb) > 0.0
        ):
            expected_ai = float(fl) / float(hb)
            if abs(expected_ai - float(ai)) / max(expected_ai, 1e-9) > 0.02:
                errors.append(
                    f"arithmetic_intensity_mismatch:got={float(ai):.4f},expected={expected_ai:.4f}"
                )

    vram = payload.get("vram_budget_mib")
    if not isinstance(vram, dict) or not vram:
        errors.append("vram_budget_mib_empty")
    else:
        _audit_numeric_tree(vram, "vram_budget_mib", errors, require_non_negative=True)

    deriv = payload.get("closed_form_derivations")
    if not isinstance(deriv, dict) or not deriv:
        errors.append("closed_form_derivations_empty")
    else:
        _audit_numeric_tree(deriv, "closed_form_derivations", errors, require_non_negative=False)
    _audit_numeric_tree(payload, "payload", errors, require_non_negative=False)

    sig = str(payload.get("signed_by_model", ""))
    if not sig.strip() or WORKER_ALIAS_RE.search(sig):
        errors.append("invalid_signed_by_model")

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "track_id": payload.get("track_id"),
    }


def audit_v142_gpu_run_budget(
    db_path: Path, max_runs_per_track: int = 2
) -> dict[str, Any]:
    """Audit SQLite queue.db to enforce <= 2 GPU runs per v1.42 track (N1..N4)."""
    counts: dict[str, list[str]] = {"N1": [], "N2": [], "N3": [], "N4": []}
    if db_path.is_file():
        conn = sqlite3.connect(str(db_path))
        try:
            rows = conn.execute(
                "SELECT job_id, status FROM jobs WHERE job_id LIKE 'v142_%' ORDER BY rowid ASC"
            ).fetchall()
        finally:
            conn.close()
        for job_id, status in rows:
            if status == "CANCELLED":
                continue
            m = re.search(r"_(N[1-4])(?:_|$)", str(job_id))
            if m:
                counts[m.group(1)].append(str(job_id))

    violations = [
        f"{track}:{len(jobs)}>{max_runs_per_track}"
        for track, jobs in counts.items()
        if len(jobs) > max_runs_per_track
    ]
    return {
        "max_runs_per_track": max_runs_per_track,
        "runs_by_track": {k: len(v) for k, v in counts.items()},
        "job_ids_by_track": counts,
        "violations": violations,
        "passed": len(violations) == 0,
    }


def scan_directory_v142(root: Path) -> dict[str, Any]:
    """Scan all .py files in root for v1.42 zero-crutch & zero-cheat violations."""
    files = sorted(p for p in root.rglob("*.py") if "__pycache__" not in p.parts)
    all_violations: list[dict[str, Any]] = []
    for f in files:
        all_violations.extend(scan_python_file_v142(f))
    return {
        "scanned_files": len(files),
        "violations_count": len(all_violations),
        "violations": all_violations,
        "passed": len(all_violations) == 0,
        "signed_by_model": "Gemini 4 Neon (gemini-4-neon-high)",
    }


if __name__ == "__main__":
    import sys

    targets = [Path(a).resolve() for a in sys.argv[1:] if not a.startswith("-")]
    if not targets:
        res = scan_directory_v142(Path(__file__).resolve().parent)
    else:
        all_v: list[dict[str, Any]] = []
        n_files = 0
        for t in targets:
            if t.is_dir():
                r = scan_directory_v142(t)
                all_v.extend(r["violations"])
                n_files += r["scanned_files"]
            elif t.is_file():
                all_v.extend(scan_python_file_v142(t))
                n_files += 1
        res = {
            "scanned_files": n_files,
            "violations_count": len(all_v),
            "violations": all_v,
            "passed": len(all_v) == 0,
            "signed_by_model": "Gemini 4 Neon (gemini-4-neon-high)",
        }
    print(json.dumps(res, indent=2))
    raise SystemExit(0 if res["passed"] else 1)
