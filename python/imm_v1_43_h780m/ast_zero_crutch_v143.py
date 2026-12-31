"""AST Zero-Crutch, AST-Diff Anti-Scalar-Tweak, Preflight & Budget Governance for IMM v1.43.

Enforces:
  1. All v1.42 zero-crutch, zero-scaffolding, zero-hidden-test-peeking, zero-/home/-leak rules.
  2. AST-Diff Structural Mutation Gate (`verify_structural_ast_diff`): rejects pure scalar
     LR/lambda/threshold nudges pre-GPU — every Loop K or Loop M candidate MUST introduce
     genuine structural AST changes (new/modified Triton/kernel ops, CTA tiling, tensor ops,
     recurrence/operator equations, or neural submodules), never just numeric constant edits!
  3. Machine-checked `validate_preflight_math_v143` requiring HBM bytes/tok, CTA count vs
     48-SM RTX 5070 / 28-SM RTX 3060, peak VRAM budget, and analytical stability bounds
     (tau, Jacobian spectral norm <= 1.0, PD Cholesky floor).
  4. Strict <= 2 GPU-run budget per structural hypothesis audited against SQLite queue.db.
"""

from __future__ import annotations

import ast
import json
import math
import re
import sqlite3
from pathlib import Path
from typing import Any, Iterable

try:
    from imm_v1_42_overnight.ast_zero_crutch_v142 import (
        scan_directory_v142,
        scan_python_file_v142,
        validate_preflight_math,
    )
    from imm_v1_41_inhouse.ast_zero_crutch_v141 import WORKER_ALIAS_RE
except ImportError:
    from python.imm_v1_42_overnight.ast_zero_crutch_v142 import (
        scan_directory_v142,
        scan_python_file_v142,
        validate_preflight_math,
    )
    from python.imm_v1_41_inhouse.ast_zero_crutch_v141 import WORKER_ALIAS_RE


def _is_scalar_constant_expr(expr: ast.AST) -> bool:
    if isinstance(expr, ast.Constant) and isinstance(
        expr.value, (int, float, complex, bool, str, bytes, type(None))
    ):
        return True
    if isinstance(expr, ast.UnaryOp) and isinstance(
        expr.op, (ast.USub, ast.UAdd, ast.Not, ast.Invert)
    ):
        return _is_scalar_constant_expr(expr.operand)
    return False


def _collect_func_args(args_node: ast.arguments) -> list[ast.arg]:
    collected: list[ast.arg] = []
    collected.extend(getattr(args_node, "posonlyargs", []))
    collected.extend(args_node.args)
    if args_node.vararg is not None:
        collected.append(args_node.vararg)
    collected.extend(args_node.kwonlyargs)
    if args_node.kwarg is not None:
        collected.append(args_node.kwarg)
    return collected


class _BoolOpAndNoopCleaner(ast.NodeTransformer):
    """Fold constant BoolOp wrappers and strip docstrings, Pass, and dead Expr(Constant) nodes."""

    @staticmethod
    def _clean_stmt_list(stmts: list[ast.stmt]) -> list[ast.stmt]:
        out: list[ast.stmt] = []
        for stmt in stmts:
            if isinstance(stmt, ast.Pass):
                continue
            if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant):
                continue
            out.append(stmt)
        return out

    def visit_BoolOp(self, node: ast.BoolOp) -> ast.AST:
        node.values = [self.visit(v) for v in node.values]  # type: ignore[misc]
        if isinstance(node.op, ast.And):
            kept = [
                v
                for v in node.values
                if not (isinstance(v, ast.Constant) and v.value is True)
            ]
            if not kept:
                return ast.copy_location(ast.Constant(value=True), node)
            if len(kept) == 1:
                return kept[0]
            node.values = kept
            return node
        if isinstance(node.op, ast.Or):
            kept = [
                v
                for v in node.values
                if not (isinstance(v, ast.Constant) and v.value is False)
            ]
            if not kept:
                return ast.copy_location(ast.Constant(value=False), node)
            if len(kept) == 1:
                return kept[0]
            node.values = kept
            return node
        return node

    def generic_visit(self, node: ast.AST) -> ast.AST:
        node = super().generic_visit(node)
        for attr in ("body", "orelse", "finalbody"):
            if hasattr(node, attr):
                val = getattr(node, attr)
                if isinstance(val, list):
                    setattr(node, attr, self._clean_stmt_list(val))
        return node


def _strip_dead_scalar_assigns(node: ast.AST) -> ast.AST:
    """Remove unused scalar-constant assignments (e.g. `_dummy = 1`) in non-class scopes."""

    def _filter_stmts(stmts: list[ast.stmt], loaded: set[str], in_class: bool) -> list[ast.stmt]:
        kept: list[ast.stmt] = []
        for stmt in stmts:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                _strip_in_scope(stmt, in_class=False)
                kept.append(stmt)
                continue
            if isinstance(stmt, ast.ClassDef):
                _strip_in_scope(stmt, in_class=True)
                kept.append(stmt)
                continue
            if not in_class:
                if (
                    isinstance(stmt, ast.Assign)
                    and len(stmt.targets) == 1
                    and isinstance(stmt.targets[0], ast.Name)
                    and isinstance(stmt.targets[0].ctx, ast.Store)
                    and _is_scalar_constant_expr(stmt.value)
                    and stmt.targets[0].id not in loaded
                ):
                    continue
                if (
                    isinstance(stmt, ast.AnnAssign)
                    and isinstance(stmt.target, ast.Name)
                    and stmt.value is not None
                    and _is_scalar_constant_expr(stmt.value)
                    and stmt.target.id not in loaded
                ):
                    continue
            for attr in ("body", "orelse", "finalbody"):
                sub = getattr(stmt, attr, None)
                if isinstance(sub, list):
                    setattr(stmt, attr, _filter_stmts(sub, loaded, in_class))
            if isinstance(stmt, ast.Try):
                for h in stmt.handlers:
                    h.body = _filter_stmts(h.body, loaded, in_class)
            kept.append(stmt)
        return kept

    def _strip_in_scope(scope: ast.AST, in_class: bool) -> None:
        if isinstance(scope, ast.ClassDef):
            for attr in ("body",):
                sub = getattr(scope, attr, None)
                if isinstance(sub, list):
                    setattr(scope, attr, _filter_stmts(sub, set(), in_class=True))
            return
        loaded = {
            n.id
            for n in ast.walk(scope)
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
        }
        if isinstance(scope, ast.Module):
            loaded |= {
                n.attr for n in ast.walk(scope) if isinstance(n, ast.Attribute)
            }
        body = getattr(scope, "body", None)
        if isinstance(body, list):
            setattr(scope, "body", _filter_stmts(body, loaded, in_class=in_class))

    _strip_in_scope(node, in_class=isinstance(node, ast.ClassDef))
    return node


def _alpha_normalize_locals(tree: ast.AST) -> ast.AST:
    """Alpha-normalize local variable and argument identifiers to __VAR_0__, __VAR_1__, ..."""

    def _direct_nonlocals(stmts: list[ast.stmt]) -> set[str]:
        out: set[str] = set()
        for s in stmts:
            if isinstance(s, (ast.Global, ast.Nonlocal)):
                out.update(s.names)
        return out

    def _bind_name(name: str, scope_map: dict[str, str], local_bound: set[str], nonlocals: set[str], counter: list[int]) -> str:
        if name in nonlocals:
            return scope_map.get(name, name)
        if name not in local_bound:
            canon = f"__VAR_{counter[0]}__"
            counter[0] += 1
            scope_map[name] = canon
            local_bound.add(name)
        return scope_map[name]

    def _bind_target(target: ast.AST, scope_map: dict[str, str], local_bound: set[str], nonlocals: set[str], counter: list[int]) -> None:
        if isinstance(target, ast.Name) and isinstance(target.ctx, ast.Store):
            target.id = _bind_name(target.id, scope_map, local_bound, nonlocals, counter)
        elif isinstance(target, (ast.Tuple, ast.List)):
            for elt in target.elts:
                _bind_target(elt, scope_map, local_bound, nonlocals, counter)
        elif isinstance(target, ast.Starred):
            _bind_target(target.value, scope_map, local_bound, nonlocals, counter)
        else:
            _visit_node(target, scope_map, local_bound, nonlocals, counter, in_class=False)

    def _visit_func(fn: ast.FunctionDef | ast.AsyncFunctionDef, parent_map: dict[str, str], counter: list[int]) -> None:
        for dec in fn.decorator_list:
            _visit_node(dec, parent_map, set(), set(), counter, in_class=False)
        for d in fn.args.defaults:
            _visit_node(d, parent_map, set(), set(), counter, in_class=False)
        for d in fn.args.kw_defaults:
            if d is not None:
                _visit_node(d, parent_map, set(), set(), counter, in_class=False)

        fn_map = dict(parent_map)
        local_bound: set[str] = set()
        nonlocals = _direct_nonlocals(fn.body)
        for arg in _collect_func_args(fn.args):
            arg.arg = _bind_name(arg.arg, fn_map, local_bound, nonlocals, counter)
        for s in fn.body:
            _visit_node(s, fn_map, local_bound, nonlocals, counter, in_class=False)

    def _visit_node(
        node: ast.AST,
        scope_map: dict[str, str],
        local_bound: set[str],
        nonlocals: set[str],
        counter: list[int],
        *,
        in_class: bool,
    ) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            _visit_func(node, scope_map, counter)
            return
        if isinstance(node, ast.ClassDef):
            for dec in node.decorator_list:
                _visit_node(dec, scope_map, local_bound, nonlocals, counter, in_class=False)
            for b in node.bases:
                _visit_node(b, scope_map, local_bound, nonlocals, counter, in_class=False)
            for kw in node.keywords:
                _visit_node(kw.value, scope_map, local_bound, nonlocals, counter, in_class=False)
            for s in node.body:
                _visit_node(s, scope_map, local_bound, nonlocals, counter, in_class=True)
            return
        if isinstance(node, ast.Lambda):
            for d in node.args.defaults:
                _visit_node(d, scope_map, local_bound, nonlocals, counter, in_class=False)
            for d in node.args.kw_defaults:
                if d is not None:
                    _visit_node(d, scope_map, local_bound, nonlocals, counter, in_class=False)
            lam_map = dict(scope_map)
            lam_bound: set[str] = set()
            for arg in _collect_func_args(node.args):
                arg.arg = _bind_name(arg.arg, lam_map, lam_bound, set(), counter)
            _visit_node(node.body, lam_map, lam_bound, set(), counter, in_class=False)
            return
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            comp_map = dict(scope_map)
            comp_bound: set[str] = set()
            for gen in node.generators:
                _visit_node(gen.iter, comp_map, comp_bound, set(), counter, in_class=False)
                _bind_target(gen.target, comp_map, comp_bound, set(), counter)
                for cond in gen.ifs:
                    _visit_node(cond, comp_map, comp_bound, set(), counter, in_class=False)
            if isinstance(node, ast.DictComp):
                _visit_node(node.key, comp_map, comp_bound, set(), counter, in_class=False)
                _visit_node(node.value, comp_map, comp_bound, set(), counter, in_class=False)
            else:
                _visit_node(node.elt, comp_map, comp_bound, set(), counter, in_class=False)
            return
        if isinstance(node, ast.Assign):
            _visit_node(node.value, scope_map, local_bound, nonlocals, counter, in_class=False)
            if not in_class:
                for tgt in node.targets:
                    _bind_target(tgt, scope_map, local_bound, nonlocals, counter)
            return
        if isinstance(node, ast.AnnAssign):
            if node.value is not None:
                _visit_node(node.value, scope_map, local_bound, nonlocals, counter, in_class=False)
            if not in_class:
                _bind_target(node.target, scope_map, local_bound, nonlocals, counter)
            return
        if isinstance(node, ast.AugAssign):
            _visit_node(node.value, scope_map, local_bound, nonlocals, counter, in_class=False)
            _visit_node(node.target, scope_map, local_bound, nonlocals, counter, in_class=False)
            return
        if isinstance(node, (ast.For, ast.AsyncFor)):
            _visit_node(node.iter, scope_map, local_bound, nonlocals, counter, in_class=False)
            _bind_target(node.target, scope_map, local_bound, nonlocals, counter)
            for s in node.body:
                _visit_node(s, scope_map, local_bound, nonlocals, counter, in_class=False)
            for s in node.orelse:
                _visit_node(s, scope_map, local_bound, nonlocals, counter, in_class=False)
            return
        if isinstance(node, (ast.With, ast.AsyncWith)):
            for item in node.items:
                _visit_node(item.context_expr, scope_map, local_bound, nonlocals, counter, in_class=False)
                if item.optional_vars is not None:
                    _bind_target(item.optional_vars, scope_map, local_bound, nonlocals, counter)
            for s in node.body:
                _visit_node(s, scope_map, local_bound, nonlocals, counter, in_class=False)
            return
        if isinstance(node, ast.ExceptHandler):
            if node.type is not None:
                _visit_node(node.type, scope_map, local_bound, nonlocals, counter, in_class=False)
            if isinstance(node.name, str):
                node.name = _bind_name(node.name, scope_map, local_bound, nonlocals, counter)
            for s in node.body:
                _visit_node(s, scope_map, local_bound, nonlocals, counter, in_class=False)
            return
        if isinstance(node, ast.Name):
            if node.id in scope_map:
                node.id = scope_map[node.id]
            return
        if isinstance(node, ast.Attribute):
            _visit_node(node.value, scope_map, local_bound, nonlocals, counter, in_class=False)
            return
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal)):
            return
        for child in ast.iter_child_nodes(node):
            _visit_node(child, scope_map, local_bound, nonlocals, counter, in_class=False)

    if isinstance(tree, ast.Module):
        mod_map: dict[str, str] = {}
        mod_bound: set[str] = set()
        mod_nonlocals = _direct_nonlocals(tree.body)
        counter = [0]
        for stmt in tree.body:
            _visit_node(stmt, mod_map, mod_bound, mod_nonlocals, counter, in_class=False)
    else:
        _visit_node(tree, {}, set(), set(), [0], in_class=False)
    return tree


def _normalize_scalar_constants(tree: ast.AST) -> ast.AST:
    """Normalize ASTs against scalar tweaks, no-ops, dead code, BoolOps, and alpha-renaming.

    If two ASTs are identical after normalization, the diff is purely a scalar/cosmetic
    tweak (never a genuine structural mutation) and MUST be rejected!
    """
    tree = _BoolOpAndNoopCleaner().visit(tree)
    tree = _strip_dead_scalar_assigns(tree)
    tree = _alpha_normalize_locals(tree)

    class _ScalarNormalizer(ast.NodeTransformer):
        def visit_Constant(self, node: ast.Constant) -> ast.AST:
            if isinstance(node.value, (int, float, complex, bool)):
                return ast.copy_location(ast.Constant(value="__SCALAR__"), node)
            return node

        def visit_UnaryOp(self, node: ast.UnaryOp) -> ast.AST:
            node = self.generic_visit(node)  # type: ignore[assignment]
            if isinstance(node.op, (ast.USub, ast.UAdd)) and isinstance(node.operand, ast.Constant):
                if node.operand.value == "__SCALAR__":
                    return ast.copy_location(ast.Constant(value="__SCALAR__"), node)
            return node

    return _ScalarNormalizer().visit(tree)


def _extract_structural_ops(tree: ast.AST) -> dict[str, int]:
    """Count structural operators (calls, classes, functions, loops, tensor/kernel ops)."""
    counts: dict[str, int] = {
        "functions": 0,
        "classes": 0,
        "calls": 0,
        "binops": 0,
        "loops": 0,
        "conditionals": 0,
    }
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            counts["functions"] += 1
        elif isinstance(node, ast.ClassDef):
            counts["classes"] += 1
        elif isinstance(node, ast.Call):
            counts["calls"] += 1
        elif isinstance(node, ast.BinOp):
            counts["binops"] += 1
        elif isinstance(node, (ast.For, ast.While)):
            counts["loops"] += 1
        elif isinstance(node, (ast.If, ast.IfExp)):
            counts["conditionals"] += 1
    return counts


def verify_structural_ast_diff(baseline_src: str, candidate_src: str) -> dict[str, Any]:
    """AST-Diff Gate: prove candidate introduces a genuine structural change, not a scalar nudge."""
    t_base = ast.parse(baseline_src)
    t_cand = ast.parse(candidate_src)
    ops_base = _extract_structural_ops(t_base)
    ops_cand = _extract_structural_ops(t_cand)

    norm_base = ast.dump(_normalize_scalar_constants(t_base), include_attributes=False)
    norm_cand = ast.dump(_normalize_scalar_constants(t_cand), include_attributes=False)
    structural_changed = norm_base != norm_cand

    op_deltas = {k: ops_cand[k] - ops_base[k] for k in ops_base}
    return {
        "structural_change_detected": bool(structural_changed),
        "scalar_only_rejected": not bool(structural_changed),
        "op_deltas": op_deltas,
        "passed": bool(structural_changed),
    }


def validate_preflight_math_v143(payload: dict[str, Any]) -> dict[str, Any]:
    """Validate v1.43 preflight_math JSON: roofline + SM CTA occupancy + stability bounds."""
    base_res = validate_preflight_math(payload)
    errors = list(base_res["errors"])

    roof = payload.get("roofline", {})
    if isinstance(roof, dict):
        cta_count = roof.get("cta_count")
        if cta_count is not None and (
            isinstance(cta_count, bool)
            or not isinstance(cta_count, (int, float))
            or not math.isfinite(float(cta_count))
            or float(cta_count) <= 0.0
        ):
            errors.append("invalid_cta_count")
        if "rtx_5070_sms" not in roof and "cta_vs_48_sms" not in roof and "cta_count" not in roof:
            errors.append("missing_sm_occupancy_analysis")

    vram = payload.get("vram_budget_mib", {})
    if isinstance(vram, dict):
        for pkey in ("peak_vram_mib", "total_peak_vram_mib", "estimated_peak_vram_mib", "total_vram_mib"):
            pv = vram.get(pkey)
            if pv is not None:
                if (
                    isinstance(pv, bool)
                    or not isinstance(pv, (int, float))
                    or not math.isfinite(float(pv))
                    or float(pv) < 0.0
                    or float(pv) > 9800.0
                ):
                    errors.append(f"vram_exceeds_h780m_ceiling:{pkey}")

    stab = payload.get("stability_bounds", {})
    if not isinstance(stab, dict) or not stab:
        errors.append("missing_stability_bounds")
    else:
        jac = stab.get("jacobian_spectral_norm_max")
        if (
            jac is None
            or isinstance(jac, bool)
            or not isinstance(jac, (int, float))
            or not math.isfinite(float(jac))
            or float(jac) < 0.0
            or float(jac) > 1.0 + 1e-6
        ):
            errors.append("jacobian_spectral_norm_exceeds_1_0")
        pd_floor = stab.get("pd_cholesky_floor")
        if (
            pd_floor is None
            or isinstance(pd_floor, bool)
            or not isinstance(pd_floor, (int, float))
            or not math.isfinite(float(pd_floor))
            or float(pd_floor) <= 0.0
        ):
            errors.append("invalid_pd_cholesky_floor")
        for tk, tv in stab.items():
            if (tk == "tau" or tk.startswith("tau_")) and not tk.endswith(("_formula", "_note", "_desc")):
                if (
                    isinstance(tv, bool)
                    or not isinstance(tv, (int, float))
                    or not math.isfinite(float(tv))
                    or float(tv) <= 0.0
                ):
                    errors.append(f"invalid_tau:{tk}")
        def _chk_stab(obj: Any, path: str) -> None:
            if isinstance(obj, bool) or obj is None:
                return
            if isinstance(obj, (int, float)):
                if not math.isfinite(float(obj)):
                    err = f"non_finite_stability_bound:{path}"
                    if err not in errors:
                        errors.append(err)
                elif float(obj) < 0.0 and ("log" not in path.lower() and "min_bias" not in path.lower()):
                    err = f"negative_stability_bound:{path}"
                    if err not in errors:
                        errors.append(err)
            elif isinstance(obj, dict):
                for k, v in obj.items():
                    _chk_stab(v, f"{path}.{k}")
            elif isinstance(obj, (list, tuple)):
                for i, v in enumerate(obj):
                    _chk_stab(v, f"{path}[{i}]")
        _chk_stab(stab, "stability_bounds")

    sig = str(payload.get("signed_by_model", ""))
    if not sig.strip() or WORKER_ALIAS_RE.search(sig):
        if "invalid_signed_by_model" not in errors:
            errors.append("invalid_signed_by_model")

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "track_id": payload.get("track_id"),
    }


def audit_v143_hypothesis_gpu_budget(
    db_path: Path, max_runs_per_hypothesis: int = 2
) -> dict[str, Any]:
    """Audit SQLite queue.db to enforce <= 2 GPU runs per structural hypothesis (Gen-K*, Gen-M*)."""
    counts: dict[str, list[str]] = {}
    if db_path.is_file():
        conn = sqlite3.connect(str(db_path))
        try:
            rows = conn.execute(
                "SELECT job_id, status FROM jobs WHERE job_id LIKE 'v143_%' ORDER BY rowid ASC"
            ).fetchall()
        finally:
            conn.close()
        for job_id, status in rows:
            if status == "CANCELLED":
                continue
            jid = str(job_id)
            # Group by structural hypothesis tag: e.g. v143_K1_*, v143_M2_*, v143_H780M_trunk
            m = re.match(r"^(v143_(?:K\d+|M\d+|H780M_trunk|milestone_[0-9]+M))", jid)
            hyp = m.group(1) if m else jid
            counts.setdefault(hyp, []).append(jid)

    violations = [
        f"{hyp}:{len(jobs)}>{max_runs_per_hypothesis}"
        for hyp, jobs in counts.items()
        if (not hyp.endswith("_trunk")) and len(jobs) > max_runs_per_hypothesis
    ]
    return {
        "max_runs_per_hypothesis": max_runs_per_hypothesis,
        "runs_by_hypothesis": {k: len(v) for k, v in counts.items()},
        "job_ids_by_hypothesis": counts,
        "violations": violations,
        "passed": len(violations) == 0,
    }


HELD_OUT_EVAL_TERMS_V143: tuple[str, ...] = (
    "brandon",
    "6_7",
    "looks-maxxing",
    "naenae",
    "skibidi-core",
    "rizz_quota",
    "yeet-drive",
    "delulu_arc",
    "vibecheck-v2",
    "glaze_factor",
    "aura-stack",
    "bussin_tier",
    "nocap-index",
    "goated_ops",
    "sigma-drift",
    "cringe_gate",
    "lowkey-mesh",
)

_EVAL_GATE_SCOPE_EXACT: tuple[str, ...] = (
    "seed_baseline_champion",
    "compute_promotion_composite",
    "promote_milestone_atomically",
    "run_five_part_promotion_gates",
)


def _is_eval_allowlisted_scope(name: str) -> bool:
    return (
        name.startswith("_gate2")
        or name.startswith("evaluate_")
        or name.startswith("test_")
        or name in _EVAL_GATE_SCOPE_EXACT
    )


def check_texts_disjoint_from_eval(
    texts: Iterable[str],
    *,
    forbidden_terms: tuple[str, ...] = HELD_OUT_EVAL_TERMS_V143,
) -> list[str]:
    """Return any held-out evaluation terms found (case-insensitive) in `texts`."""
    low_terms = [(str(t), str(t).lower()) for t in forbidden_terms if str(t).strip()]
    matched: list[str] = []
    seen: set[str] = set()
    for text in texts:
        low_text = str(text).lower()
        for orig_t, low_t in low_terms:
            if low_t in low_text and orig_t not in seen:
                seen.add(orig_t)
                matched.append(orig_t)
    return matched


def audit_eval_term_disjointness_v143(
    path: Path,
    *,
    forbidden_terms: tuple[str, ...] = HELD_OUT_EVAL_TERMS_V143,
) -> list[dict[str, Any]]:
    """Audit Python AST of `path` for held-out eval terms in non-eval/training/SFT/CLI scopes."""
    path = Path(path)
    if path.name == "ast_zero_crutch_v143.py":
        return []
    src = path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(path))
    low_terms = [(str(t), str(t).lower()) for t in forbidden_terms if str(t).strip()]
    violations: list[dict[str, Any]] = []

    def _visit(node: ast.AST, scope_name: str) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if _is_eval_allowlisted_scope(node.name):
                return
            next_scope = node.name
            for child in ast.iter_child_nodes(node):
                _visit(child, next_scope)
            return
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            low_val = node.value.lower()
            for orig_t, low_t in low_terms:
                if low_t in low_val:
                    violations.append(
                        {
                            "file": path.name,
                            "line": getattr(node, "lineno", 0),
                            "scope": scope_name,
                            "term": orig_t,
                            "rule": "eval_term_disjointness",
                            "detail": node.value[:120],
                        }
                    )
            return
        for child in ast.iter_child_nodes(node):
            _visit(child, scope_name)

    _visit(tree, "<module>")
    return violations


def scan_python_file_v143(path: Path) -> list[dict[str, Any]]:
    return scan_python_file_v142(path)


def scan_directory_v143(root: Path) -> dict[str, Any]:
    res = scan_directory_v142(root)
    res["scanner"] = "ast_zero_crutch_v143"
    return res


if __name__ == "__main__":
    import sys

    targets = [Path(a).resolve() for a in sys.argv[1:] if not a.startswith("-")]
    if not targets:
        res = scan_directory_v143(Path(__file__).resolve().parent)
    else:
        all_v: list[dict[str, Any]] = []
        n_files = 0
        for t in targets:
            if t.is_dir():
                r = scan_directory_v143(t)
                all_v.extend(r["violations"])
                n_files += r["scanned_files"]
            elif t.is_file():
                all_v.extend(scan_python_file_v143(t))
                n_files += 1
        res = {
            "scanner": "ast_zero_crutch_v143",
            "scanned_files": n_files,
            "violations_count": len(all_v),
            "violations": all_v,
            "passed": len(all_v) == 0,
            "signed_by_model": "Gemini 4 Flash",
        }
    print(json.dumps(res, indent=2))
    raise SystemExit(0 if res["passed"] else 1)
