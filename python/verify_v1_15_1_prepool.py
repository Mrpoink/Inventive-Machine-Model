#!/usr/bin/env python3
"""Independent Hostile Pre-Pool Gatekeeper 1.15.1 (Worker V) for Stage 1.15.

Enforces ALL 8 HARD DIAGNOSTIC LAWS on seed=209 (seed_209_smoke.json) + AST + live CUDA:
  Law 1: Strict Causal Bayes-Oracle Law (1.15:1 & 1.15:2)
  Law 2: Mathematical Dominance Sanity Law (1.15:1 10 slices, S5 budgets, 1.15:2 sweeps)
  Law 3: Identical-Input Tensor Law (register_forward_pre_hook + torch.equal, O(1) equiv)
  Law 4: Extreme O(1) Byte-Invariance Law (AST + live T=1..2048 & H=32, byte_diff == 0)
  Law 5: Positive-Definite Numerical Stability Law (ALL 2048 steps at T=2048)
  Law 6: Zero-Oracle Model AST, requires_grad=False, BayesCal-Dir probe, & Probe Train/Test Separation
  Law 7: SHA-256 Baseline Immutability Law (5 worktrees git diff, 4 baseline pkgs, 26/26 ckpts)
  Law 8: Locked Diagnostic gates.json & Honesty Scope Law

NEVER modifies any file inside imm_v1_15_diagnostics/, imm_v1_11_1_stress/,
imm_v1_12_tournament/, imm_v1_13_core/, imm_v1_14_native/, v1_12_trunks_ckpts/,
or v1_14_native_ckpts/.
"""

from __future__ import annotations

import os

for _env_k in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_env_k, "1")
os.environ.setdefault("PYTHONHASHSEED", "0")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import ast
import hashlib
import inspect
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

CPA_ROOT = Path("/home/mrpoink/Projects/CPA")
WT_111 = CPA_ROOT / ".worktrees" / "v1.11-baseline-stress"
WT_112 = CPA_ROOT / ".worktrees" / "v1.12-knockout-tournament"
WT_113 = CPA_ROOT / ".worktrees" / "v1.13-core-refinement"
WT_114 = CPA_ROOT / ".worktrees" / "v1.14-native-core-and-hazard"
WT_115 = CPA_ROOT / ".worktrees" / "v1.15-ceiling-and-long-horizon"

PKG_115 = WT_115 / "python" / "imm_v1_15_diagnostics"
SMOKE_JSON_PATH = WT_115 / "public" / "data" / "v1_15_diagnostics" / "seed_209_smoke.json"
GATES_JSON_PATH = PKG_115 / "gates.json"
OUT_JSON_PATH = CPA_ROOT / "public" / "data" / "verify_v1_15_1_prepool.json"
REF_V114_PREPOOL = CPA_ROOT / "public" / "data" / "verify_v1_14_1_prepool.json"

SCRATCH_DIR = Path("/home/mrpoink/.gemini/antigravity/brain/4dfdd19d-fbe5-4503-9000-7d47ba03e10d/scratch")
V112_CKPT_DIR = SCRATCH_DIR / "v1_12_trunks_ckpts"
V114_CKPT_DIR = SCRATCH_DIR / "v1_14_native_ckpts"

if str(WT_115 / "python") not in sys.path:
    sys.path.insert(0, str(WT_115 / "python"))


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _add_violation(violations: list[dict[str, Any]], law: str, file_path: Path | str, line: int, reason: str) -> None:
    violations.append({
        "law": str(law),
        "file": str(file_path),
        "line": int(line),
        "reason": str(reason),
    })


def _freeze_check(mod: torch.nn.Module) -> torch.nn.Module:
    mod.eval()
    for p in mod.parameters():
        p.requires_grad_(False)
    return mod


def _qout(mod: torch.nn.Module) -> dict[str, Any]:
    w_o = mod.readout.weight.detach().to(dtype=torch.float32)
    q_o, _ = torch.linalg.qr(w_o.T)
    return {"p_out": q_o.T, "sigma2_8": 0.25}


def _scramble_split(sp: Any, rng: np.random.Generator) -> Any:
    """Return a copy of StressSplit with targets, states, and meta arrays scrambled while keeping stream_tokens/reset_mask."""
    from imm_v1_11_1_stress.worlds_stress import StressSplit

    tg_sc = rng.permutation(sp.targets.reshape(-1)).reshape(sp.targets.shape)
    st_sc = rng.permutation(sp.states.reshape(-1)).reshape(sp.states.shape)
    ac_sc = rng.permutation(sp.actions.reshape(-1)).reshape(sp.actions.shape)
    meta_sc: dict[str, Any] = {}
    for k, v in (sp.meta or {}).items():
        if isinstance(v, np.ndarray):
            meta_sc[k] = rng.permutation(v.reshape(-1)).reshape(v.shape)
        else:
            meta_sc[k] = v
    return StressSplit(
        name=sp.name + "_SCRAMBLED",
        slice_id=sp.slice_id,
        stream_tokens=sp.stream_tokens.copy(),
        reset_mask=sp.reset_mask.copy(),
        valid_mask=sp.valid_mask.copy(),
        eval_mask=sp.eval_mask.copy(),
        targets=tg_sc,
        states=st_sc,
        actions=ac_sc,
        meta=meta_sc,
    )


def _capture_s5_bayes_logits(
    s5_split: dict[str, Any],
    s2_tokens: torch.Tensor,
    budgets: tuple[int, ...] = (3,),
) -> dict[str, np.ndarray]:
    """Run eval_bayes_s5_ceiling and capture exact logits2 passed to nll_acc_from_logits without modifying code."""
    import imm_v1_15_diagnostics.ceiling_1_15_1 as c15

    orig_fn = c15.nll_acc_from_logits
    captured: dict[str, np.ndarray] = {}
    idx = 0

    def _wrapped(logits: Any, targets: Any, mask: Any = None) -> dict[str, float]:
        nonlocal idx
        captured[str(budgets[idx])] = np.asarray(logits, dtype=np.float64).copy()
        idx += 1
        return orig_fn(logits, targets, mask=mask)

    c15.nll_acc_from_logits = _wrapped
    try:
        c15.eval_bayes_s5_ceiling(s5_split, s2_tokens, budgets=budgets)
    finally:
        c15.nll_acc_from_logits = orig_fn
    return captured


# ==============================================================================
# Law 1: Strict Causal Bayes-Oracle Law (1.15:1 & 1.15:2)
# ==============================================================================
def check_law1_causal_bayes(
    violations: list[dict[str, Any]],
    ctx: dict[str, Any],
) -> dict[str, Any]:
    from imm_v1_11_1_stress.worlds_stress import prepare_stress_inputs
    from imm_v1_14_native.active_s5 import build_s5_splits
    from imm_v1_15_diagnostics.ceiling_1_15_1 import (
        causal_bayes_s1,
        causal_bayes_s2,
        causal_bayes_s3,
        causal_bayes_s4,
    )
    from imm_v1_15_diagnostics.horizon_1_15_2 import _build_2a_split, _build_2b_split, _build_2c_split

    dev = ctx["device"]
    smoke = ctx["smoke"]
    suite = ctx["suite"]
    test_in = ctx["test_in"]

    # 1A. AST inspection of ceiling_1_15_1.py and horizon_1_15_2.py
    strict_banned_attrs = {
        "targets", "states", "meta", "t_flip", "t_blip", "law_gt",
        "is_filler", "prog_lengths", "valid_mask", "eval_mask",
        "actions", "s_true", "z_true", "_z_list", "_law_arr",
    }
    strict_banned_keys = {
        "targets", "states", "meta", "t_flip", "t_blip", "law_gt",
        "is_filler", "prog_lengths", "s_true", "z_true",
    }

    def _scan_func_ast(
        py_path: Path,
        fn_node: ast.FunctionDef,
        allow_final_scoring: bool = False,
    ) -> list[str]:
        issues: list[str] = []
        scoring_node_ids: set[int] = set()
        if allow_final_scoring:
            for sub in ast.walk(fn_node):
                if isinstance(sub, ast.Call):
                    fn_name = ""
                    if isinstance(sub.func, ast.Name):
                        fn_name = sub.func.id
                    elif isinstance(sub.func, ast.Attribute):
                        fn_name = sub.func.attr
                    if fn_name == "nll_acc_from_logits":
                        for child in ast.walk(sub):
                            scoring_node_ids.add(id(child))
                    elif fn_name == "zeros_like" and len(sub.args) == 1:
                        arg_src = ast.unparse(sub.args[0])
                        if arg_src == "sp.eval_mask":
                            for child in ast.walk(sub):
                                scoring_node_ids.add(id(child))

        for sub in ast.walk(fn_node):
            if id(sub) in scoring_node_ids:
                continue
            if isinstance(sub, ast.Attribute) and sub.attr in strict_banned_attrs:
                issues.append(f"L{sub.lineno}: attr .{sub.attr}")
            elif isinstance(sub, ast.Constant) and isinstance(sub.value, str) and sub.value in strict_banned_keys:
                issues.append(f"L{sub.lineno}: str key '{sub.value}'")
            elif isinstance(sub, ast.Name) and sub.id in {"t_flip", "t_blip", "law_gt", "is_filler"}:
                issues.append(f"L{sub.lineno}: name '{sub.id}'")
        return issues

    ceil_path = PKG_115 / "ceiling_1_15_1.py"
    ceil_tree = ast.parse(ceil_path.read_text(), filename=str(ceil_path))
    ceil_ast_report: dict[str, Any] = {}
    for node in ceil_tree.body:
        if isinstance(node, ast.FunctionDef):
            allow_score = node.name == "eval_bayes_s5_ceiling"
            iss = _scan_func_ast(ceil_path, node, allow_final_scoring=allow_score)
            ceil_ast_report[node.name] = {"clean": len(iss) == 0, "issues": iss}
            if iss:
                _add_violation(violations, "Law1-AST-Ceiling", ceil_path, node.lineno, f"{node.name}: {iss}")

    hor_path = PKG_115 / "horizon_1_15_2.py"
    hor_tree = ast.parse(hor_path.read_text(), filename=str(hor_path))
    hor_ast_report: dict[str, Any] = {}
    # Audit all inference / Bayes / audit functions (split builders _build_2a/2b/2c construct StressSplit)
    for node in hor_tree.body:
        if isinstance(node, ast.FunctionDef) and not node.name.startswith("_build_2"):
            allow_score = node.name == "run_long_horizon_audit_1_15_2"
            iss = _scan_func_ast(hor_path, node, allow_final_scoring=allow_score)
            hor_ast_report[node.name] = {"clean": len(iss) == 0, "issues": iss}
            if iss:
                _add_violation(violations, "Law1-AST-Horizon", hor_path, node.lineno, f"{node.name}: {iss}")

    # 1B. Live future-perturbation probes (future_peek_max == 0.0) across S1..S5 & 1.15:2 (T=128, H=8)
    future_probes: dict[str, float] = {}
    rng_f = np.random.default_rng(20901)

    for sk, fn in (
        ("S1_unbounded", lambda x, r: causal_bayes_s1(x, r, 16)),
        ("S1_8drawer", lambda x, r: causal_bayes_s1(x, r, 8)),
        ("S2", causal_bayes_s2),
        ("S3", causal_bayes_s3),
        ("S4_unbounded", lambda x, r: causal_bayes_s4(x, r, 16)),
        ("S4_8drawer", lambda x, r: causal_bayes_s4(x, r, 8)),
    ):
        base_k = sk.split("_")[0]
        x0 = test_in[base_k]["stream_tokens"]
        rm0 = test_in[base_k]["reset_mask"]
        tp = min(6, x0.shape[1] - 1)
        xp = x0.clone()
        xp[:, tp:, :] = torch.randint(10, 50, xp[:, tp:, :].shape, device=dev)
        rmp = rm0.clone()
        rmp[:, tp:] = ~rm0[:, tp:]
        o_ref = fn(x0, rm0)
        o_prt = fn(xp, rmp)
        gap = float(np.max(np.abs(o_ref[:, :tp] - o_prt[:, :tp])))
        future_probes[sk] = gap
        if gap != 0.0:
            _add_violation(violations, "Law1-FuturePeek", ceil_path, 1, f"{sk} future_peek={gap} != 0.0")

    # S5 Session-2 Bayes future-peek
    s5_pack = build_s5_splits(209)["test"]
    s2_in_s5 = prepare_stress_inputs(s5_pack["session2_split"], dev)
    s2_tok = s2_in_s5["stream_tokens"]
    tp_s5 = 4
    s2_tok_prt = s2_tok.clone()
    s2_tok_prt[:, tp_s5:, :] = torch.randint(10, 50, s2_tok_prt[:, tp_s5:, :].shape, device=dev)
    lg_s5_ref = _capture_s5_bayes_logits(s5_pack, s2_tok, budgets=(3,))["3"]
    lg_s5_prt = _capture_s5_bayes_logits(s5_pack, s2_tok_prt, budgets=(3,))["3"]
    gap_s5 = float(np.max(np.abs(lg_s5_ref[:, :tp_s5] - lg_s5_prt[:, :tp_s5])))
    future_probes["S5_B3_session2"] = gap_s5
    if gap_s5 != 0.0:
        _add_violation(violations, "Law1-FuturePeek-S5", ceil_path, 395, f"S5 future_peek={gap_s5} != 0.0")

    # 1.15:2 future-peek on 2A (T=128) & 2B (H=8) & 2C (L_silent=8)
    sp_2a_128 = _build_2a_split(128, 12, np.random.default_rng(209128))
    in_2a = prepare_stress_inputs(sp_2a_128, dev)
    xp_2a = in_2a["stream_tokens"].clone()
    rmp_2a = in_2a["reset_mask"].clone()
    tp_2a = 64
    xp_2a[:, tp_2a:, :] = 1
    rmp_2a[:, tp_2a:] = ~rmp_2a[:, tp_2a:]
    gap_2a = float(np.max(np.abs(
        causal_bayes_s1(in_2a["stream_tokens"], in_2a["reset_mask"], 8)[:, :tp_2a]
        - causal_bayes_s1(xp_2a, rmp_2a, 8)[:, :tp_2a]
    )))
    future_probes["1.15:2_2A_T128"] = gap_2a
    if gap_2a != 0.0:
        _add_violation(violations, "Law1-FuturePeek-2A", hor_path, 688, f"2A_T128 future_peek={gap_2a} != 0.0")

    sp_2b_8 = _build_2b_split(8, 12, np.random.default_rng(209008))
    in_2b = prepare_stress_inputs(sp_2b_8, dev)
    xp_2b = in_2b["stream_tokens"].clone()
    rmp_2b = in_2b["reset_mask"].clone()
    tp_2b = 16
    xp_2b[:, tp_2b:, :] = 1
    rmp_2b[:, tp_2b:] = ~rmp_2b[:, tp_2b:]
    gap_2b = float(np.max(np.abs(
        causal_bayes_s3(in_2b["stream_tokens"], in_2b["reset_mask"])[:, :tp_2b]
        - causal_bayes_s3(xp_2b, rmp_2b)[:, :tp_2b]
    )))
    future_probes["1.15:2_2B_H8"] = gap_2b
    if gap_2b != 0.0:
        _add_violation(violations, "Law1-FuturePeek-2B", hor_path, 734, f"2B_H8 future_peek={gap_2b} != 0.0")

    sp_2c_8 = _build_2c_split(8, 12, np.random.default_rng(209028))
    in_2c = prepare_stress_inputs(sp_2c_8, dev)
    xp_2c = in_2c["stream_tokens"].clone()
    rmp_2c = in_2c["reset_mask"].clone()
    tp_2c = 6
    xp_2c[:, tp_2c:, :] = 1
    rmp_2c[:, tp_2c:] = ~rmp_2c[:, tp_2c:]
    gap_2c = float(np.max(np.abs(
        causal_bayes_s4(in_2c["stream_tokens"], in_2c["reset_mask"], 8)[:, :tp_2c]
        - causal_bayes_s4(xp_2c, rmp_2c, 8)[:, :tp_2c]
    )))
    future_probes["1.15:2_2C_L8"] = gap_2c
    if gap_2c != 0.0:
        _add_violation(violations, "Law1-FuturePeek-2C", hor_path, 765, f"2C_L8 future_peek={gap_2c} != 0.0")

    # 1C. Live target-scramble probes (y_test_scramble_gap == 0.0) across S1..S5 & 1.15:2
    scramble_probes: dict[str, float] = {}
    for sk, fn in (
        ("S1_unbounded", lambda x, r: causal_bayes_s1(x, r, 16)),
        ("S2", causal_bayes_s2),
        ("S3", causal_bayes_s3),
        ("S4_unbounded", lambda x, r: causal_bayes_s4(x, r, 16)),
    ):
        base_k = sk.split("_")[0]
        sp_sc = _scramble_split(suite[base_k]["test"], rng_f)
        in_sc = prepare_stress_inputs(sp_sc, dev)
        assert torch.equal(test_in[base_k]["stream_tokens"], in_sc["stream_tokens"])
        o_orig = fn(test_in[base_k]["stream_tokens"], test_in[base_k]["reset_mask"])
        o_sc = fn(in_sc["stream_tokens"], in_sc["reset_mask"])
        sg = float(np.max(np.abs(o_orig - o_sc)))
        scramble_probes[sk] = sg
        if sg != 0.0:
            _add_violation(violations, "Law1-Scramble", ceil_path, 1, f"{sk} scramble_gap={sg} != 0.0")

    # S5 target/state scramble
    sp2_orig = s5_pack["session2_split"]
    s5_pack_sc = dict(s5_pack)
    s5_pack_sc["session2_split"] = _scramble_split(sp2_orig, rng_f)
    s2_in_sc = prepare_stress_inputs(s5_pack_sc["session2_split"], dev)
    lg_s5_sc = _capture_s5_bayes_logits(s5_pack_sc, s2_in_sc["stream_tokens"], budgets=(3,))["3"]
    sg_s5 = float(np.max(np.abs(lg_s5_ref - lg_s5_sc)))
    scramble_probes["S5_B3_session2"] = sg_s5
    if sg_s5 != 0.0:
        _add_violation(violations, "Law1-Scramble-S5", ceil_path, 395, f"S5 scramble_gap={sg_s5} != 0.0")

    # 1.15:2 target/state scramble (T=128, H=8)
    in_2a_sc = prepare_stress_inputs(_scramble_split(sp_2a_128, rng_f), dev)
    sg_2a = float(np.max(np.abs(
        causal_bayes_s1(in_2a["stream_tokens"], in_2a["reset_mask"], 8)
        - causal_bayes_s1(in_2a_sc["stream_tokens"], in_2a_sc["reset_mask"], 8)
    )))
    scramble_probes["1.15:2_2A_T128"] = sg_2a
    if sg_2a != 0.0:
        _add_violation(violations, "Law1-Scramble-2A", hor_path, 688, f"2A scramble_gap={sg_2a} != 0.0")

    in_2b_sc = prepare_stress_inputs(_scramble_split(sp_2b_8, rng_f), dev)
    sg_2b = float(np.max(np.abs(
        causal_bayes_s3(in_2b["stream_tokens"], in_2b["reset_mask"])
        - causal_bayes_s3(in_2b_sc["stream_tokens"], in_2b_sc["reset_mask"])
    )))
    scramble_probes["1.15:2_2B_H8"] = sg_2b
    if sg_2b != 0.0:
        _add_violation(violations, "Law1-Scramble-2B", hor_path, 734, f"2B scramble_gap={sg_2b} != 0.0")

    # 1D. Check seed_209_smoke.json invariants
    smoke_fp = float(smoke["future_peek_max"])
    smoke_sg = float(smoke["y_test_scramble_gap"])
    if smoke_fp != 0.0:
        _add_violation(violations, "Law1-SmokeJSON", SMOKE_JSON_PATH, 23, f"smoke future_peek_max={smoke_fp} != 0.0")
    if smoke_sg != 0.0:
        _add_violation(violations, "Law1-SmokeJSON", SMOKE_JSON_PATH, 24, f"smoke y_test_scramble_gap={smoke_sg} != 0.0")

    return {
        "ceiling_ast": ceil_ast_report,
        "horizon_ast": hor_ast_report,
        "live_future_peek_probes": future_probes,
        "live_future_peek_max": max(future_probes.values()),
        "live_scramble_probes": scramble_probes,
        "live_scramble_gap_max": max(scramble_probes.values()),
        "smoke_future_peek_max": smoke_fp,
        "smoke_y_test_scramble_gap": smoke_sg,
    }


# ==============================================================================
# Law 2: Mathematical Dominance Sanity Law + Live Seed 209 Re-Execution
# ==============================================================================
def check_law2_dominance_and_live_rerun(
    violations: list[dict[str, Any]],
    ctx: dict[str, Any],
) -> dict[str, Any]:
    from imm_v1_11_1_stress.run_stress import _slice_metrics_for_suite
    from imm_v1_11_1_stress.stats_utils import nll_acc_from_logits
    from imm_v1_11_1_stress.worlds_stress import prepare_stress_inputs
    from imm_v1_14_native.active_s5 import build_s5_splits, eval_s5_suite
    from imm_v1_15_diagnostics.ceiling_1_15_1 import (
        causal_bayes_s1,
        causal_bayes_s2,
        causal_bayes_s3,
        causal_bayes_s4,
        eval_bayes_s5_ceiling,
    )

    smoke = ctx["smoke"]
    gates = ctx["gates"]
    dev = ctx["device"]
    test_in = ctx["test_in"]
    suite = ctx["suite"]
    tol = float(gates["dominance_tol"])

    # 2A. Verify seed_209_smoke.json dominance across ALL 10 canonical slices
    expected_slices = {
        "S1_all", "S1_post_flip", "S1_it_probe",
        "S2_abelian", "S2_swap_shift", "S2_irrev",
        "S3_ctx", "S3_hop8", "S4_query", "S5@B=3",
    }
    board = smoke["stage_1_15_1"]["scoreboard"]
    seen_slices = {row["slice"] for row in board}
    if seen_slices != expected_slices:
        _add_violation(violations, "Law2-Slices", SMOKE_JSON_PATH, 54, f"Slice mismatch: {seen_slices} vs {expected_slices}")

    slice_dom: dict[str, Any] = {}
    for row in board:
        sl = row["slice"]
        bunb = float(row["Bayes_Unbounded"])
        best_non = max(
            float(row["0p_Majority"]),
            float(row["0p_ActionMarginal"]),
            float(row["T4+N7"]),
            float(row["U1+F0"]),
            float(row["GatedDeltaNet-Fair"]),
            float(row["CausalTF-RoPE-Fair"]),
        )
        margin = bunb - best_non
        ok = bunb >= best_non - tol
        slice_dom[sl] = {"Bayes_Unbounded": bunb, "max_non_bayes": best_non, "margin": margin, "ok": ok}
        if not ok:
            _add_violation(violations, "Law2-Dom-1.15:1", SMOKE_JSON_PATH, 54, f"{sl}: {bunb:.6f} < {best_non:.6f} - {tol}")

    if not smoke["stage_1_15_1"]["dominance_passed"] or smoke["stage_1_15_1"]["dominance_violations"]:
        _add_violation(violations, "Law2-Dom-Flag", SMOKE_JSON_PATH, 196, "dominance_passed != True or non-empty violations")

    # 2B. Verify ALL S5 budgets (1, 2, 3, 4, 6) in smoke AND live all 6 arms
    s5_curves = smoke["stage_1_15_1"]["s5_budget_curves"]
    s5_smoke_dom: dict[str, Any] = {}
    for b in gates["s5_budgets"]:
        bs = str(b)
        bo = float(s5_curves["Bayes_Oracle"][bs])
        best_m = max(float(s5_curves["T4+N7_ActiveEIG"][bs]), float(s5_curves["U1+F0_ActiveEIG"][bs]))
        ok = bo >= best_m - tol
        s5_smoke_dom[bs] = {"Bayes_Oracle": bo, "max_imm": best_m, "margin": bo - best_m, "ok": ok}
        if not ok:
            _add_violation(violations, "Law2-Dom-S5", SMOKE_JSON_PATH, 203, f"S5 B={bs}: {bo} < {best_m} - {tol}")

    # 2C. Verify 1.15:2 sweeps (2A T=32..2048, 2B H=4..32, 2C L_silent=1..24) in smoke
    a2_dom: dict[str, Any] = {}
    for t_val in gates["t_sweep"]:
        ts = str(t_val)
        arms = smoke["stage_1_15_2"]["audit_2A_stream_length"][ts]["arms"]
        for metric in ("overall_acc", "final_quarter_acc"):
            bo = float(arms["Bayes-Oracle"][metric])
            best_other = max(
                float(arms[k][metric])
                for k in ("0p-Majority", "0p-ActionMarginal", "CausalTF-RoPE-Fair", "GatedDeltaNet-Fair", "T4+N7")
            )
            ok = bo >= best_other - tol
            a2_dom[f"T{ts}_{metric}"] = {"Bayes_Oracle": bo, "max_non_bayes": best_other, "margin": bo - best_other, "ok": ok}
            if not ok:
                _add_violation(violations, "Law2-Dom-2A", SMOKE_JSON_PATH, 249, f"2A T={ts} {metric}: {bo} < {best_other} - {tol}")

    b2_dom: dict[str, Any] = {}
    for h_val in gates["h_sweep"]:
        hs = str(h_val)
        arms = smoke["stage_1_15_2"]["audit_2B_transitive_hops"][hs]
        for metric in ("core_acc", "ctx_acc"):
            bo = float(arms["Bayes-Oracle"][metric])
            best_other = max(
                float(arms[k][metric])
                for k in ("0p-Majority", "0p-ActionMarginal", "CausalTF-RoPE-Fair", "GatedDeltaNet-Fair", "T4+N7")
            )
            ok = bo >= best_other - tol
            b2_dom[f"H{hs}_{metric}"] = {"Bayes_Oracle": bo, "max_non_bayes": best_other, "margin": bo - best_other, "ok": ok}
            if not ok:
                _add_violation(violations, "Law2-Dom-2B", SMOKE_JSON_PATH, 391, f"2B H={hs} {metric}: {bo} < {best_other} - {tol}")

    c2_dom: dict[str, Any] = {}
    for l_val in gates["l_silent_sweep"]:
        ls = str(l_val)
        arms = smoke["stage_1_15_2"]["audit_2C_silent_rollout"][ls]
        bo = float(arms["Bayes-Oracle"])
        best_other = max(
            float(arms[k])
            for k in ("0p-Majority", "0p-ActionMarginal", "CausalTF-RoPE-Fair", "GatedDeltaNet-Fair", "T4+N7", "U1+F0")
        )
        ok = bo >= best_other - tol
        c2_dom[f"L{ls}"] = {"Bayes_Oracle": bo, "max_non_bayes": best_other, "margin": bo - best_other, "ok": ok}
        if not ok:
            _add_violation(violations, "Law2-Dom-2C", SMOKE_JSON_PATH, 497, f"2C L={ls}: {bo} < {best_other} - {tol}")

    # 2D. Independently re-run Bayes-Oracle on S1, S2, S3, S4, and S5 (all budgets 1..6) and compare to seed_209_smoke.json
    bayes_unb_lg = {
        "S1": causal_bayes_s1(test_in["S1"]["stream_tokens"], test_in["S1"]["reset_mask"], k_drawers=16),
        "S2": causal_bayes_s2(test_in["S2"]["stream_tokens"], test_in["S2"]["reset_mask"]),
        "S3": causal_bayes_s3(test_in["S3"]["stream_tokens"], test_in["S3"]["reset_mask"]),
        "S4": causal_bayes_s4(test_in["S4"]["stream_tokens"], test_in["S4"]["reset_mask"], k_drawers=16),
    }
    sl_bu = _slice_metrics_for_suite(suite, bayes_unb_lg)
    smoke_by_slice = {r["slice"]: r for r in board}
    live_bayes_cmp: dict[str, Any] = {}
    slice_map = (
        ("S1_all", "S1", "all"),
        ("S1_post_flip", "S1", "post_flip"),
        ("S1_it_probe", "S1", "it_probe"),
        ("S2_abelian", "S2", "abelian"),
        ("S2_swap_shift", "S2", "swap_shift"),
        ("S2_irrev", "S2", "irreversible"),
        ("S3_ctx", "S3", "contextual"),
        ("S3_hop8", "S3", "hop8_core"),
        ("S4_query", "S4", "pytrace_query"),
    )
    for sl_name, sk, sub in slice_map:
        live_acc = float(sl_bu[sk][sub]["acc"])
        smoke_acc = float(smoke_by_slice[sl_name]["Bayes_Unbounded"])
        diff = abs(live_acc - smoke_acc)
        live_bayes_cmp[sl_name] = {"live": live_acc, "smoke": smoke_acc, "abs_diff": diff}
        if diff > 1e-12:
            _add_violation(violations, "Law2-LiveMatch", SMOKE_JSON_PATH, 54, f"{sl_name} live Bayes {live_acc} != smoke {smoke_acc}")

    s5_pack = build_s5_splits(209)["test"]
    s2_tok_s5 = prepare_stress_inputs(s5_pack["session2_split"], dev)["stream_tokens"]
    s5_bayes_live = eval_bayes_s5_ceiling(s5_pack, s2_tok_s5, tuple(gates["s5_budgets"]))
    for b in gates["s5_budgets"]:
        bs = str(b)
        live_acc = float(s5_bayes_live[bs]["acc"])
        smoke_acc = float(s5_curves["Bayes_Oracle"][bs])
        diff = abs(live_acc - smoke_acc)
        live_bayes_cmp[f"S5@B={bs}"] = {"live": live_acc, "smoke": smoke_acc, "abs_diff": diff}
        if diff > 1e-12:
            _add_violation(violations, "Law2-LiveMatch-S5", SMOKE_JSON_PATH, 218, f"S5 B={bs} live {live_acc} != smoke {smoke_acc}")

    # Also verify live all 6 S5 arms at ALL 5 budgets satisfy Bayes_Oracle >= max(all 6 arms) - tol
    s5_t4_live = ctx["s5_t4_live_from_law3"]
    s5_u1_live = ctx["s5_u1_live_from_law3"]
    s5_all_arms_dom: dict[str, Any] = {}
    for b in gates["s5_budgets"]:
        bs = str(b)
        bo = float(s5_bayes_live[bs]["acc"])
        arm_accs = {
            arm: float(s5_t4_live["test"][arm][bs]["all"]["acc"])
            for arm in s5_t4_live["arms"]
        }
        arm_accs["U1+F0_ActiveEIG"] = float(s5_u1_live["test"]["1.14-IMM-ActiveEIG"][bs]["all"]["acc"])
        mx = max(arm_accs.values())
        ok = bo >= mx - tol
        s5_all_arms_dom[bs] = {"Bayes_Oracle": bo, "max_all_6_arms": mx, "margin": bo - mx, "ok": ok}
        if not ok:
            _add_violation(violations, "Law2-Dom-S5-AllArms", SMOKE_JSON_PATH, 218, f"S5 B={bs} Bayes {bo} < max_all_6_arms {mx} - {tol}")

    return {
        "slice_dominance_1_15_1": slice_dom,
        "s5_budget_dominance_smoke": s5_smoke_dom,
        "s5_budget_dominance_live_all_6_arms": s5_all_arms_dom,
        "audit_2A_dominance": a2_dom,
        "audit_2B_dominance": b2_dom,
        "audit_2C_dominance": c2_dom,
        "live_bayes_vs_smoke_match": live_bayes_cmp,
    }


# ==============================================================================
# Law 3: Identical-Input Tensor Law (1.15:1 & 1.15:2) + True O(1) Equivalence
# ==============================================================================
def check_law3_identical_inputs(
    violations: list[dict[str, Any]],
    ctx: dict[str, Any],
) -> dict[str, Any]:
    from imm_v1_11_1_stress.worlds_stress import prepare_stress_inputs
    from imm_v1_14_native.active_s5 import build_s5_splits, eval_s5_suite
    from imm_v1_14_native.filters_1_14_2 import filter_flags_1_14, precompute_trunk_cache_114, run_o1_streaming_114
    from imm_v1_15_diagnostics.ceiling_1_15_1 import (
        causal_bayes_s1,
        causal_bayes_s2,
        causal_bayes_s3,
        causal_bayes_s4,
        eval_bayes_s5_ceiling,
    )
    from imm_v1_15_diagnostics.horizon_1_15_2 import _build_2a_split, _chunked_seq_forward, run_true_o1_t4_n7

    dev = ctx["device"]
    t4_model = ctx["t4_model"]
    u1_model = ctx["u1_model"]
    dn_model = ctx["dn_model"]
    tf_model = ctx["tf_model"]
    qo_t4 = ctx["qo_t4"]
    qo_u1 = ctx["qo_u1"]
    v114_gates = ctx["v114_gates"]
    gates = ctx["gates"]
    test_in = ctx["test_in"]
    cfg_f0 = filter_flags_1_14("F0", v114_gates)

    # Helper: attach register_forward_pre_hook on .emb of all 4 models to capture exact stream_tokens seen
    def _hook_emb_captures(mods: dict[str, torch.nn.Module]) -> tuple[dict[str, list[torch.Tensor]], list[Any]]:
        caps: dict[str, list[torch.Tensor]] = {k: [] for k in mods}
        handles = []
        for k, m in mods.items():
            def _make_hk(name: str):
                def _hk(_mod: torch.nn.Module, args: tuple[Any, ...]) -> None:
                    caps[name].append(args[0].detach().clone())
                return _hk
            handles.append(m.emb.register_forward_pre_hook(_make_hk(k)))
        return caps, handles

    # 3A. S1..S4 (1.15:1) Identical-Input Tensor check via live register_forward_pre_hook
    s14_equal: dict[str, dict[str, bool]] = {}
    mods = {"T4": t4_model, "U1": u1_model, "GDN": dn_model, "CausalTF": tf_model}
    for sk in ("S1", "S2", "S3", "S4"):
        ref_tok = test_in[sk]["stream_tokens"].clone()
        ref_rm = test_in[sk]["reset_mask"].clone()
        caps, handles = _hook_emb_captures(mods)
        try:
            with torch.no_grad():
                tc_t4 = precompute_trunk_cache_114(t4_model, test_in[sk])
                _ = run_o1_streaming_114(t4_model, test_in[sk], qo_t4, cfg_f0, cache=tc_t4)
                tc_u1 = precompute_trunk_cache_114(u1_model, test_in[sk])
                _ = run_o1_streaming_114(u1_model, test_in[sk], qo_u1, cfg_f0, cache=tc_u1)
                _ = dn_model.forward_stream(ref_tok, ref_rm)
                _ = tf_model.forward_stream(ref_tok, ref_rm)
        finally:
            for h in handles:
                h.remove()

        # Also check Bayes-Oracle receives identical ref_tok
        bayes_seen: list[torch.Tensor] = []
        fn_b = {
            "S1": lambda x, r: (bayes_seen.append(x.detach().clone()), causal_bayes_s1(x, r, 16))[1],
            "S2": lambda x, r: (bayes_seen.append(x.detach().clone()), causal_bayes_s2(x, r))[1],
            "S3": lambda x, r: (bayes_seen.append(x.detach().clone()), causal_bayes_s3(x, r))[1],
            "S4": lambda x, r: (bayes_seen.append(x.detach().clone()), causal_bayes_s4(x, r, 16))[1],
        }[sk]
        _ = fn_b(ref_tok, ref_rm)

        eq_row: dict[str, bool] = {}
        for k in ("T4", "U1", "GDN", "CausalTF"):
            ok = len(caps[k]) == 1 and torch.equal(caps[k][0], ref_tok)
            eq_row[k] = bool(ok)
            if not ok:
                _add_violation(violations, "Law3-S14-Hook", WT_115 / "python/imm_v1_15_diagnostics/runner_1_15.py", 143, f"{sk} {k} emb hook torch.equal failed")
        ok_b = len(bayes_seen) == 1 and torch.equal(bayes_seen[0], ref_tok)
        eq_row["Bayes_Oracle"] = bool(ok_b)
        if not ok_b:
            _add_violation(violations, "Law3-S14-Bayes", WT_115 / "python/imm_v1_15_diagnostics/runner_1_15.py", 164, f"{sk} Bayes torch.equal failed")
        s14_equal[sk] = eq_row

    # 3B. 1.15:2 Identical-Input Tensor check across T = 32, 128, 512, 2048 + Law 5 (all 2048 steps!)
    t_equal: dict[str, Any] = {}
    rng_2a = np.random.default_rng(209 * 1000003 + 11502)
    t2048_stability: dict[str, Any] = {}

    for t_len in gates["t_sweep"]:
        sp = _build_2a_split(int(t_len), 24, rng_2a)
        inp = prepare_stress_inputs(sp, dev)
        tok_ref = inp["stream_tokens"].clone()
        rm_ref = inp["reset_mask"].clone()

        caps, handles = _hook_emb_captures({"T4": t4_model, "GDN": dn_model, "CausalTF": tf_model})
        step_lambda_stats: list[tuple[float, float, float, int]] = []  # (min_eig, max_cond, max_asym, nan_count)

        orig_solve = torch.linalg.solve
        if int(t_len) == 2048:
            def _audited_solve(a: torch.Tensor, b_mat: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
                f_back = inspect.currentframe().f_back
                # Line 370 of horizon_1_15_2.py: hinv_t = torch.linalg.solve(lam_cur + damping * eye_k.unsqueeze(0), eye_k.unsqueeze(0))
                if (
                    f_back is not None
                    and f_back.f_code.co_filename.endswith("horizon_1_15_2.py")
                    and f_back.f_code.co_name == "run_true_o1_t4_n7"
                    and b_mat.ndim == 3
                    and b_mat.shape == (1, 8, 8)
                    and a.shape == (24, 8, 8)
                ):
                    lam_e = a - 0.02 * torch.eye(8, device=a.device, dtype=a.dtype).unsqueeze(0)
                    asym = float((lam_e - lam_e.transpose(-1, -2)).abs().max().item())
                    nan_cnt = int((~torch.isfinite(lam_e)).sum().item())
                    ev = torch.linalg.eigvalsh(0.5 * (lam_e + lam_e.transpose(-1, -2)))
                    min_ev = float(ev.min().item())
                    max_cond = float((ev[:, -1] / ev[:, 0].clamp_min(1e-12)).max().item())
                    step_lambda_stats.append((min_ev, max_cond, asym, nan_cnt))
                return orig_solve(a, b_mat, *args, **kwargs)
            torch.linalg.solve = _audited_solve  # type: ignore[assignment]

        try:
            _ = _chunked_seq_forward(tf_model, tok_ref, rm_ref, chunk_b=8)
            _ = _chunked_seq_forward(dn_model, tok_ref, rm_ref, chunk_b=8)
            o_t4_2a = run_true_o1_t4_n7(t4_model, tok_ref, rm_ref, qo_t4)
        finally:
            if int(t_len) == 2048:
                torch.linalg.solve = orig_solve  # type: ignore[assignment]
            for h in handles:
                h.remove()

        # Reconstruct captured tensors: GDN/CausalTF chunk along batch (3 chunks of 8), T4 chunks along time (encode_chunk_t=256)
        gdn_cat = torch.cat(caps["GDN"], dim=0)
        ctf_cat = torch.cat(caps["CausalTF"], dim=0)
        t4_cat = torch.cat(caps["T4"], dim=1)
        bayes_ref = tok_ref.clone()
        _ = causal_bayes_s1(bayes_ref, rm_ref, k_drawers=8)

        ok_gdn = torch.equal(gdn_cat, tok_ref)
        ok_ctf = torch.equal(ctf_cat, tok_ref)
        ok_t4 = torch.equal(t4_cat, tok_ref)
        ok_bay = torch.equal(bayes_ref, tok_ref)
        t_equal[str(t_len)] = {
            "T4": ok_t4, "GDN": ok_gdn, "CausalTF": ok_ctf, "Bayes_Oracle": ok_bay,
            "o1_state_bytes": int(o_t4_2a["o1_state_bytes"]),
        }
        if not (ok_t4 and ok_gdn and ok_ctf and ok_bay):
            _add_violation(violations, "Law3-2A-Hook", WT_115 / "python/imm_v1_15_diagnostics/horizon_1_15_2.py", 681, f"T={t_len} torch.equal failed: {t_equal[str(t_len)]}")

        if int(t_len) == 2048:
            steps_checked = len(step_lambda_stats)
            all_min_eig = min(x[0] for x in step_lambda_stats) if step_lambda_stats else -1.0
            all_max_cond = max(x[1] for x in step_lambda_stats) if step_lambda_stats else float("inf")
            all_max_asym = max(x[2] for x in step_lambda_stats) if step_lambda_stats else float("inf")
            all_nan_inf = sum(x[3] for x in step_lambda_stats)
            t2048_stability = {
                "steps_checked": steps_checked,
                "expected_steps": 2048,
                "nan_inf_count": all_nan_inf,
                "max_asym": all_max_asym,
                "min_eig_lambda": all_min_eig,
                "max_cond_lambda": all_max_cond,
                "finite_cond": bool(np.isfinite(all_max_cond)),
                "runner_reported": {
                    "nan_inf_count": int(o_t4_2a["nan_inf_count"]),
                    "min_eig_lambda": float(o_t4_2a["min_eig_lambda"]),
                    "cond_lambda_max": float(o_t4_2a["cond_lambda_max"]),
                },
            }
            if steps_checked != 2048:
                _add_violation(violations, "Law5-Steps", WT_115 / "python/imm_v1_15_diagnostics/horizon_1_15_2.py", 370, f"Checked {steps_checked} != 2048 steps")
            if all_nan_inf != 0:
                _add_violation(violations, "Law5-NaNInf", WT_115 / "python/imm_v1_15_diagnostics/horizon_1_15_2.py", 370, f"nan_inf_count={all_nan_inf}")
            if all_max_asym > 1e-6:
                _add_violation(violations, "Law5-Symmetry", WT_115 / "python/imm_v1_15_diagnostics/horizon_1_15_2.py", 370, f"max_asym={all_max_asym} > 1e-6")
            if all_min_eig < 0.25:
                _add_violation(violations, "Law5-MinEig", WT_115 / "python/imm_v1_15_diagnostics/horizon_1_15_2.py", 370, f"min_eig_lambda={all_min_eig} < 0.25")
            if not np.isfinite(all_max_cond):
                _add_violation(violations, "Law5-Cond", WT_115 / "python/imm_v1_15_diagnostics/horizon_1_15_2.py", 370, f"non-finite cond={all_max_cond}")

    # 3C. S5 Session-2 locked probes Identical-Input check via register_forward_pre_hook
    s5_pack = build_s5_splits(209)["test"]
    s2_locked_ref = prepare_stress_inputs(s5_pack["session2_split"], dev)["stream_tokens"].clone()
    caps_s5, handles_s5 = _hook_emb_captures(mods)
    try:
        s5_t4_res = eval_s5_suite(t4_model, "T4+N7", cfg_f0, dn_model, tf_model, qo_t4, v114_gates, 209, dev)
        s5_u1_res = eval_s5_suite(u1_model, "U1+F0", cfg_f0, dn_model, tf_model, qo_u1, v114_gates, 209, dev)
    finally:
        for h in handles_s5:
            h.remove()
    _ = eval_bayes_s5_ceiling(s5_pack, s2_locked_ref, (3,))

    # In eval_s5_suite, the final Session-2 inference call for each model on test B=3,6 has batch 96 and trailing 8 steps == s2_locked_ref
    s5_s2_hook_ok: dict[str, bool] = {}
    for k in ("T4", "U1", "GDN", "CausalTF"):
        # Filter calls with batch==96 and seq_len >= 8 (Session-1 prefix + Session-2 8 steps)
        matched_96 = [c for c in caps_s5[k] if c.shape[0] == 96 and c.shape[1] >= 9]
        ok_all = len(matched_96) > 0 and all(torch.equal(c[:, -8:, :], s2_locked_ref) for c in matched_96)
        s5_s2_hook_ok[k] = bool(ok_all)
        if not ok_all:
            _add_violation(violations, "Law3-S5-Hook", WT_115 / "python/imm_v1_14_native/active_s5.py", 858, f"S5 Session-2 {k} hook torch.equal failed (matched={len(matched_96)})")
    s5_s2_hook_ok["eval_s5_suite_t4_reported"] = bool(s5_t4_res["session2_torch_equal_verified"])
    s5_s2_hook_ok["eval_s5_suite_u1_reported"] = bool(s5_u1_res["session2_torch_equal_verified"])

    # 3D. Check run_true_o1_t4_n7 vs run_o1_streaming_114 equivalence at T=32, 128
    equiv_live: dict[str, Any] = {}
    rng_eq = np.random.default_rng(209 * 1000003 + 11502)
    for t_chk in (32, 128):
        sp_c = _build_2a_split(t_chk, 4, rng_eq)
        inp_c = prepare_stress_inputs(sp_c, dev)
        o_true = run_true_o1_t4_n7(t4_model, inp_c["stream_tokens"], inp_c["reset_mask"], qo_t4)
        o_ref = run_o1_streaming_114(t4_model, inp_c, qo_t4, cfg_f0)
        max_d = float(np.max(np.abs(o_true["logits"] - o_ref["logits"])))
        mean_d = float(np.mean(np.abs(o_true["logits"] - o_ref["logits"])))
        pred_mm = float((o_true["logits"].argmax(axis=-1) != o_ref["logits"].argmax(axis=-1)).mean())
        equiv_live[f"T{t_chk}"] = {"max_diff": max_d, "mean_diff": mean_d, "pred_mismatch": pred_mm}
        if pred_mm != 0.0 or mean_d > 1e-5 or max_d > 5e-4:
            _add_violation(violations, "Law3-O1-Equiv", WT_115 / "python/imm_v1_15_diagnostics/horizon_1_15_2.py", 662, f"T={t_chk} mismatch max={max_d}, mean={mean_d}, pred_mm={pred_mm}")

    ctx["t2048_stability"] = t2048_stability
    ctx["s5_t4_live_from_law3"] = s5_t4_res
    ctx["s5_u1_live_from_law3"] = s5_u1_res

    return {
        "s1_s4_register_forward_pre_hook_torch_equal": s14_equal,
        "t_sweep_register_forward_pre_hook_torch_equal": t_equal,
        "s5_session2_register_forward_pre_hook_torch_equal": s5_s2_hook_ok,
        "true_o1_vs_streaming_114": equiv_live,
        "exact_reason_for_float_diff": (
            "run_true_o1_t4_n7 applies explicit 0.5*(lam+lam^T) symmetrization on lam_slots "
            "(horizon_1_15_2.py:274,307), computes _step_model_u per step rather than precompute_trunk_cache_114, "
            "and executes the 2-layer HybridKV pointer-tape step-by-step via StreamingKVStateO1 rather than "
            "full-sequence forward_kv_head float accumulation order."
        ),
    }


# ==============================================================================
# Law 4: Extreme O(1) Byte-Invariance Law
# ==============================================================================
def check_law4_o1_byte_invariance(
    violations: list[dict[str, Any]],
    ctx: dict[str, Any],
) -> dict[str, Any]:
    from imm_v1_11_1_stress.worlds_stress import prepare_stress_inputs
    from imm_v1_15_diagnostics.horizon_1_15_2 import _build_2b_split, run_true_o1_t4_n7

    dev = ctx["device"]
    t4_model = ctx["t4_model"]
    qo_t4 = ctx["qo_t4"]
    smoke = ctx["smoke"]

    # 4A. AST check for zero growing Python lists/containers inside state dataclasses & streaming loop
    hor_path = PKG_115 / "horizon_1_15_2.py"
    hor_tree = ast.parse(hor_path.read_text(), filename=str(hor_path))
    dc_issues: list[str] = []
    loop_issues: list[str] = []

    for node in hor_tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "StreamingKVStateO1":
            for item in node.body:
                if isinstance(item, ast.AnnAssign):
                    ann_src = ast.unparse(item.annotation)
                    if "Tensor" not in ann_src and "ndarray" not in ann_src:
                        dc_issues.append(f"L{item.lineno}: {ast.unparse(item.target)}: {ann_src}")
        if isinstance(node, ast.FunctionDef) and node.name == "run_true_o1_t4_n7":
            for sub in ast.walk(node):
                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute):
                    if sub.func.attr in ("append", "extend", "insert"):
                        target_src = ast.unparse(sub.func.value)
                        if target_src not in ("cond_means", "cond_maxs", "eig_mins", "upd_b", "upd_d", "upd_w"):
                            loop_issues.append(f"L{sub.lineno}: .{sub.func.attr} on {target_src}")

    if dc_issues:
        _add_violation(violations, "Law4-StateAST", hor_path, 43, f"StreamingKVStateO1 non-tensor fields: {dc_issues}")
    if loop_issues:
        _add_violation(violations, "Law4-LoopAST", hor_path, 85, f"Growing container calls: {loop_issues}")

    # Also verify CabinetStateO1 in filters_1_14_2.py has zero list/dict fields
    flt_path = WT_115 / "python" / "imm_v1_14_native" / "filters_1_14_2.py"
    flt_tree = ast.parse(flt_path.read_text(), filename=str(flt_path))
    cab_issues: list[str] = []
    for node in flt_tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "CabinetStateO1":
            for item in node.body:
                if isinstance(item, ast.AnnAssign):
                    ann_src = ast.unparse(item.annotation)
                    if "Tensor" not in ann_src and "ndarray" not in ann_src:
                        cab_issues.append(f"L{item.lineno}: {ast.unparse(item.target)}: {ann_src}")
    if cab_issues:
        _add_violation(violations, "Law4-CabAST", flt_path, 200, f"CabinetStateO1 non-tensor fields: {cab_issues}")

    # 4B. Live byte audit across T = 1, 48, 512, 2048 and H = 32 wiped episodes
    live_bytes: dict[str, int] = {}
    for t_chk in (1, 48, 512, 2048):
        dummy_x = torch.randint(10, 50, (2, t_chk, 16), device=dev)
        dummy_rm = torch.zeros((2, t_chk), dtype=torch.bool, device=dev)
        out = run_true_o1_t4_n7(t4_model, dummy_x, dummy_rm, qo_t4)
        live_bytes[f"T{t_chk}"] = int(out["o1_state_bytes"])

    sp_h32 = _build_2b_split(32, 8, np.random.default_rng(209032))
    in_h32 = prepare_stress_inputs(sp_h32, dev)
    out_h32 = run_true_o1_t4_n7(t4_model, in_h32["stream_tokens"], in_h32["reset_mask"], qo_t4)
    live_bytes["H32"] = int(out_h32["o1_state_bytes"])

    vals = list(live_bytes.values())
    byte_diff = max(vals) - min(vals)
    if byte_diff != 0 or vals[0] != 22374:
        _add_violation(violations, "Law4-LiveBytes", hor_path, 158, f"o1_state_bytes={live_bytes}, byte_diff={byte_diff} (expected all 22374)")

    smoke_bytes = smoke["stage_1_15_2"]["o1_state_bytes_audit"]
    if int(smoke_bytes["byte_diff"]) != 0 or not bool(smoke_bytes["invariant"]) or int(smoke_bytes["T2048"]) != 22374:
        _add_violation(violations, "Law4-SmokeBytes", SMOKE_JSON_PATH, 240, f"smoke o1_state_bytes_audit={smoke_bytes}")

    return {
        "ast_streaming_kv_clean": len(dc_issues) == 0,
        "ast_cabinet_clean": len(cab_issues) == 0,
        "ast_loop_clean": len(loop_issues) == 0,
        "live_o1_state_bytes": live_bytes,
        "live_byte_diff": int(byte_diff),
        "expected_bytes_per_stream": 22374,
        "smoke_o1_state_bytes_audit": smoke_bytes,
    }


# ==============================================================================
# Law 5: Positive-Definite Numerical Stability Law (T = 2048)
# ==============================================================================
def check_law5_pd_stability(
    violations: list[dict[str, Any]],
    ctx: dict[str, Any],
) -> dict[str, Any]:
    stab = ctx["t2048_stability"]
    smoke_2048 = ctx["smoke"]["stage_1_15_2"]["audit_2A_stream_length"]["2048"]
    if int(smoke_2048["nan_inf_count"]) != 0 or float(smoke_2048["min_eig_lambda"]) < 0.25 or not np.isfinite(float(smoke_2048["cond_lambda_max"])):
        _add_violation(violations, "Law5-Smoke2048", SMOKE_JSON_PATH, 355, f"smoke T=2048 stability issue: {smoke_2048}")
    return {
        "live_2048_all_steps": stab,
        "smoke_2048": {
            "nan_inf_count": int(smoke_2048["nan_inf_count"]),
            "min_eig_lambda": float(smoke_2048["min_eig_lambda"]),
            "cond_lambda_mean": float(smoke_2048["cond_lambda_mean"]),
            "cond_lambda_max": float(smoke_2048["cond_lambda_max"]),
        },
    }


# ==============================================================================
# Law 6: Zero-Oracle Model AST, requires_grad=False, BayesCal-Dir, & Probe Train/Test Separation
# ==============================================================================
def check_law6_zero_retrain_and_probe_sep(
    violations: list[dict[str, Any]],
    ctx: dict[str, Any],
) -> dict[str, Any]:
    from imm_v1_11_1_stress.stats_utils import (
        assert_model_parity,
        bayescal_dir_logits,
        verify_bayescal_dir_monotonicity,
    )
    from imm_v1_12_tournament.managers_1_12 import mackay_pi8_logits
    from imm_v1_15_diagnostics.deadzone_1_15_3 import run_deadzone_xray_1_15_3

    gates = ctx["gates"]
    smoke = ctx["smoke"]
    dev = ctx["device"]
    suite = ctx["suite"]
    qo_t4 = ctx["qo_t4"]

    # 6A. AST scan across ALL imm_v1_15_diagnostics/*.py for OOV constants & optimizer/backward/save calls
    banned_oov = {"RAW_ENT_START", "UNK_ENT", "UNK_HANDLE", "OOV_ENT", "RAW_ENT"}
    banned_train_calls = {"backward", "step", "zero_grad", "save"}
    banned_train_names = {"Adam", "AdamW", "SGD", "RMSprop", "optim"}

    ast_scan: dict[str, Any] = {}
    for py_path in sorted(PKG_115.glob("*.py")):
        tree = ast.parse(py_path.read_text(), filename=str(py_path))
        oov_hits: list[str] = []
        train_hits: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id in banned_oov:
                oov_hits.append(f"L{node.lineno}: {node.id}")
            elif isinstance(node, ast.alias) and node.name in banned_oov:
                oov_hits.append(f"L{node.lineno}: import {node.name}")
            elif isinstance(node, ast.Name) and node.id in banned_train_names:
                train_hits.append(f"L{node.lineno}: {node.id}")
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if node.func.attr in banned_train_calls:
                    # Allow only blind environment simulator sim.step(...) in S5
                    if node.func.attr == "step" and isinstance(node.func.value, ast.Name) and node.func.value.id == "sim":
                        pass
                    else:
                        train_hits.append(f"L{node.lineno}: .{node.func.attr}()")
                if node.func.attr == "requires_grad_" and node.args:
                    if isinstance(node.args[0], ast.Constant) and node.args[0].value is True:
                        train_hits.append(f"L{node.lineno}: .requires_grad_(True)")
        ast_scan[py_path.name] = {"oov_hits": oov_hits, "train_hits": train_hits}
        if oov_hits:
            _add_violation(violations, "Law6-AST-OOV", py_path, 1, f"Banned OOV constants: {oov_hits}")
        if train_hits:
            _add_violation(violations, "Law6-AST-Train", py_path, 1, f"Banned optimizer/backward/save calls: {train_hits}")

    # 6B. Check requires_grad == False, eval mode, param band, d_ff >= d_model=64, d_ff_kv >= 32
    band = tuple(gates["param_band_non_emb"])
    min_ff = int(gates["min_d_ff"])
    min_ff_kv = int(gates["min_d_ff_kv"])
    model_checks: dict[str, Any] = {}
    for name, mod in (
        ("T4", ctx["t4_model"]),
        ("U1", ctx["u1_model"]),
        ("GatedDeltaNet-Fair", ctx["dn_model"]),
        ("CausalTF-RoPE-Fair", ctx["tf_model"]),
    ):
        grad_params = [pn for pn, p in mod.named_parameters() if p.requires_grad]
        training_submods = [mn for mn, sm in mod.named_modules() if sm.training]
        bd = assert_model_parity(mod, name, band, min_ff, min_ff_kv)
        model_checks[name] = {
            "all_requires_grad_false": len(grad_params) == 0,
            "all_eval_mode": len(training_submods) == 0,
            "param_breakdown": bd,
            "matches_smoke_params": bd["non_emb"] == int(smoke["params"][name]["non_emb"]),
        }
        if grad_params:
            _add_violation(violations, "Law6-ReqGrad", WT_115 / "python/imm_v1_15_diagnostics/runner_1_15.py", 99, f"{name} has requires_grad=True on {grad_params[:5]}")
        if training_submods:
            _add_violation(violations, "Law6-EvalMode", WT_115 / "python/imm_v1_15_diagnostics/runner_1_15.py", 99, f"{name} has training=True submodules")
        if not model_checks[name]["matches_smoke_params"]:
            _add_violation(violations, "Law6-SmokeParams", SMOKE_JSON_PATH, 27, f"{name} params mismatch")

    # 6C. Live negative-logit BayesCal-Dir & MacKay-pi8 monotonicity probe
    bc_repo = verify_bayescal_dir_monotonicity()
    raw_neg = np.array([-5.0, -3.0, -8.0, -4.2, -6.5, -7.1, -9.0, -10.0], dtype=np.float64)
    dvs = [0.0, 0.5, 2.0, 8.0]
    p_tops_bc, ents_bc, argmaxs_bc = [], [], []
    p_tops_mk, ents_mk, argmaxs_mk = [], [], []
    for dv in dvs:
        for fn, p_list, e_list, a_list, kwargs in (
            (bayescal_dir_logits, p_tops_bc, ents_bc, argmaxs_bc, {"t_val": 1.0, "kappa": 0.5, "dir_var": np.array(dv)}),
            (mackay_pi8_logits, p_tops_mk, ents_mk, argmaxs_mk, {"sigma_z2": np.array(dv)}),
        ):
            lg = fn(raw_neg, **kwargs)
            a_list.append(int(np.argmax(lg)))
            ex = np.exp(lg - np.max(lg))
            pr = ex / ex.sum()
            p_list.append(float(np.max(pr)))
            e_list.append(float(-np.sum(pr * np.log(np.clip(pr, 1e-12, 1.0)))))
    bc_ok = (
        bool(bc_repo.get("monotonic", False))
        and len(set(argmaxs_bc)) == 1
        and all(p_tops_bc[i] > p_tops_bc[i + 1] for i in range(len(dvs) - 1))
        and all(ents_bc[i] < ents_bc[i + 1] for i in range(len(dvs) - 1))
    )
    mk_ok = (
        len(set(argmaxs_mk)) == 1
        and all(p_tops_mk[i] > p_tops_mk[i + 1] for i in range(len(dvs) - 1))
        and all(ents_mk[i] < ents_mk[i + 1] for i in range(len(dvs) - 1))
    )
    if not (bc_ok and mk_ok):
        _add_violation(violations, "Law6-BayesCalMonotone", WT_115 / "python/imm_v1_11_1_stress/stats_utils.py", 223, f"BayesCal-Dir/MacKay negative-logit monotonicity failed: bc={bc_ok}, mk={mk_ok}")

    # 6D. deadzone_1_15_3.py AST + live probe train/test separation verification
    dz_path = PKG_115 / "deadzone_1_15_3.py"
    dz_tree = ast.parse(dz_path.read_text(), filename=str(dz_path))
    fit_calls: list[dict[str, Any]] = []
    eval_calls: list[dict[str, Any]] = []
    for node in ast.walk(dz_tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id == "_fit_ridge_classifier":
                arg0 = ast.unparse(node.args[0])
                arg1 = ast.unparse(node.args[1])
                ok = ("_tr" in arg0 and "_tr" in arg1 and "_te" not in arg0 and "_te" not in arg1)
                fit_calls.append({"line": node.lineno, "x": arg0, "y": arg1, "strict_train": ok})
                if not ok:
                    _add_violation(violations, "Law6-ProbeFit-AST", dz_path, node.lineno, f"_fit_ridge_classifier non-train args: ({arg0}, {arg1})")
            elif node.func.id == "_eval_ridge_acc":
                arg1 = ast.unparse(node.args[1])
                arg2 = ast.unparse(node.args[2])
                ok = ("_te" in arg1 and "_te" in arg2 and "_tr" not in arg1 and "_tr" not in arg2)
                eval_calls.append({"line": node.lineno, "x": arg1, "y": arg2, "strict_test": ok})
                if not ok:
                    _add_violation(violations, "Law6-ProbeEval-AST", dz_path, node.lineno, f"_eval_ridge_acc non-test args: ({arg1}, {arg2})")

    if len(fit_calls) < 7 or len(eval_calls) < 7:
        _add_violation(violations, "Law6-ProbeCount", dz_path, 320, f"Unexpected probe call counts fit={len(fit_calls)}, eval={len(eval_calls)}")

    # Live instrumentation of run_deadzone_xray_1_15_3 to verify train-split fit tensors are strictly disjoint from test-split eval tensors
    import imm_v1_15_diagnostics.deadzone_1_15_3 as dz_mod
    orig_fit = dz_mod._fit_ridge_classifier
    orig_eval = dz_mod._eval_ridge_acc
    live_fit_tensors: list[tuple[torch.Tensor, torch.Tensor]] = []
    live_eval_tensors: list[tuple[torch.Tensor, torch.Tensor]] = []

    def _wrap_fit(x_tr: torch.Tensor, y_tr: torch.Tensor, n_cls: int, reg: float = 1e-1) -> torch.Tensor:
        live_fit_tensors.append((x_tr.detach().cpu().clone(), y_tr.detach().cpu().clone()))
        return orig_fit(x_tr, y_tr, n_cls, reg=reg)

    def _wrap_eval(w: torch.Tensor, x_te: torch.Tensor, y_te: torch.Tensor) -> float:
        live_eval_tensors.append((x_te.detach().cpu().clone(), y_te.detach().cpu().clone()))
        return orig_eval(w, x_te, y_te)

    dz_mod._fit_ridge_classifier = _wrap_fit
    dz_mod._eval_ridge_acc = _wrap_eval
    try:
        dz_live = run_deadzone_xray_1_15_3(ctx["t4_model"], suite, qo_t4, dev)
    finally:
        dz_mod._fit_ridge_classifier = orig_fit
        dz_mod._eval_ridge_acc = orig_eval

    disjoint_tensors = not any(
        torch.equal(xf, xe)
        for xf, _ in live_fit_tensors
        for xe, _ in live_eval_tensors
        if xf.shape == xe.shape
    )
    if not disjoint_tensors or len(live_fit_tensors) != 41 or len(live_eval_tensors) != 41:
        _add_violation(violations, "Law6-ProbeLiveSep", dz_path, 320, f"Live train/test probe separation failed: disjoint={disjoint_tensors}, fits={len(live_fit_tensors)}, evals={len(live_eval_tensors)}")

    # Compare sphere_renorm_comparison and s2_action_blindness against seed_209_smoke.json
    dz_diff_max = 0.0
    for sect in ("sphere_renorm_comparison", "s2_action_blindness"):
        for k, v in smoke["stage_1_15_3"][sect].items():
            dz_diff_max = max(dz_diff_max, abs(float(dz_live[sect][k]) - float(v)))
    if dz_diff_max > 1e-5:
        _add_violation(violations, "Law6-DeadzoneMatch", SMOKE_JSON_PATH, 883, f"Live 1.15:3 diff vs smoke = {dz_diff_max}")

    return {
        "ast_scan": ast_scan,
        "model_checks": model_checks,
        "bayescal_dir_negative_logit_ok": bc_ok,
        "mackay_pi8_negative_logit_ok": mk_ok,
        "deadzone_fit_calls_ast": fit_calls,
        "deadzone_eval_calls_ast": eval_calls,
        "deadzone_live_fit_count": len(live_fit_tensors),
        "deadzone_live_eval_count": len(live_eval_tensors),
        "deadzone_live_fit_eval_tensors_disjoint": disjoint_tensors,
        "deadzone_live_vs_smoke_max_diff": dz_diff_max,
    }


# ==============================================================================
# Law 7: SHA-256 Baseline Immutability Law
# ==============================================================================
def check_law7_sha256_immutability(violations: list[dict[str, Any]]) -> dict[str, Any]:
    # 7A. git diff --quiet HEAD across all 5 worktrees
    git_clean: dict[str, bool] = {}
    for lbl, wt in (
        ("v1.11-baseline-stress", WT_111),
        ("v1.12-knockout-tournament", WT_112),
        ("v1.13-core-refinement", WT_113),
        ("v1.14-native-core-and-hazard", WT_114),
        ("v1.15-ceiling-and-long-horizon", WT_115),
    ):
        rc = subprocess.run(["git", "-C", str(wt), "diff", "--quiet", "HEAD"], check=False).returncode
        ok = (rc == 0)
        git_clean[lbl] = ok
        if not ok:
            _add_violation(violations, "Law7-GitDiff", wt, 1, f"git diff --quiet HEAD returned {rc}")

    # 7B. File-by-file SHA-256 verification of all 4 baseline packages
    pkg_results: dict[str, Any] = {}
    for cur_dir, up_dir, up_wt, rel_git, name in (
        (WT_115 / "python" / "imm_v1_11_1_stress", WT_111 / "python" / "imm_v1_11_1_stress", WT_111, "python/imm_v1_11_1_stress", "imm_v1_11_1_stress"),
        (WT_115 / "python" / "imm_v1_12_tournament", WT_112 / "python" / "imm_v1_12_tournament", WT_112, "python/imm_v1_12_tournament", "imm_v1_12_tournament"),
        (WT_115 / "python" / "imm_v1_14_native", WT_114 / "python" / "imm_v1_14_native", WT_114, "python/imm_v1_14_native", "imm_v1_14_native"),
    ):
        cur_files = sorted(p.relative_to(cur_dir) for p in cur_dir.rglob("*") if p.is_file() and "__pycache__" not in p.parts)
        up_files = sorted(p.relative_to(up_dir) for p in up_dir.rglob("*") if p.is_file() and "__pycache__" not in p.parts)
        mismatches: list[str] = []
        for rel in sorted(set(cur_files) | set(up_files)):
            c_p, u_p = cur_dir / rel, up_dir / rel
            if not c_p.exists() or not u_p.exists():
                mismatches.append(f"missing:{rel}")
                _add_violation(violations, "Law7-Pkg", c_p, 1, f"Missing file vs upstream {up_dir}")
                continue
            sha_c = _sha256_file(c_p)
            sha_u = _sha256_file(u_p)
            blob = subprocess.run(["git", "-C", str(up_wt), "show", f"HEAD:{rel_git}/{rel.as_posix()}"], capture_output=True, check=False)
            if sha_c != sha_u or blob.returncode != 0 or hashlib.sha256(blob.stdout).hexdigest() != sha_u:
                mismatches.append(f"sha_diff:{rel}")
                _add_violation(violations, "Law7-Pkg-SHA", c_p, 1, f"SHA-256 mismatch vs {up_dir} / HEAD")
        pkg_results[name] = {"file_count": len(cur_files), "sha256_identical": len(mismatches) == 0, "mismatches": mismatches}

    # imm_v1_13_core in WT_113 vs WT_113 git HEAD
    dir_113 = WT_113 / "python" / "imm_v1_13_core"
    files_113 = sorted(p.relative_to(dir_113) for p in dir_113.rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    mismatches_113: list[str] = []
    for rel in files_113:
        p = dir_113 / rel
        blob = subprocess.run(["git", "-C", str(WT_113), "show", f"HEAD:python/imm_v1_13_core/{rel.as_posix()}"], capture_output=True, check=False)
        if blob.returncode != 0 or hashlib.sha256(blob.stdout).hexdigest() != _sha256_file(p):
            mismatches_113.append(f"sha_diff:{rel}")
            _add_violation(violations, "Law7-Pkg113-SHA", p, 1, "SHA-256 mismatch vs git HEAD")
    pkg_results["imm_v1_13_core"] = {"file_count": len(files_113), "sha256_identical": len(mismatches_113) == 0, "mismatches": mismatches_113}

    # 7C. All 26/26 checkpoints in v1_12_trunks_ckpts (13) & v1_14_native_ckpts (13)
    ref_v112_ckpts: dict[str, Any] = {}
    if REF_V114_PREPOOL.exists():
        ref_v112_ckpts = json.loads(REF_V114_PREPOOL.read_text()).get("law5_baseline_sha256_purity", {}).get("v1_12_trunks_ckpts", {})

    expected_ckpts = [f"seed_{s}.pt" for s in range(51, 61)] + ["seed_51_repeat.pt", "seed_8.pt", "seed_209.pt"]
    v115_earliest_mtime = min(p.stat().st_mtime for p in PKG_115.glob("*.py"))

    v112_recs: dict[str, Any] = {}
    for cname in expected_ckpts:
        cp = V112_CKPT_DIR / cname
        if not cp.is_file():
            _add_violation(violations, "Law7-Ckpt112", cp, 1, f"Missing {cname}")
            v112_recs[cname] = {"exists": False}
            continue
        sha_now = _sha256_file(cp)
        mtime_now = cp.stat().st_mtime
        ck = torch.load(cp, map_location="cpu", weights_only=True)
        has_t4 = "T4" in ck and isinstance(ck["T4"], dict) and len(ck["T4"]) > 0
        sha_ref = ref_v112_ckpts.get(cname, {}).get("sha256")
        sha_match = (sha_now == sha_ref) if sha_ref else True
        if not sha_match:
            _add_violation(violations, "Law7-Ckpt112-SHA", cp, 1, f"{cname} SHA {sha_now} != ref {sha_ref}")
        if mtime_now >= v115_earliest_mtime:
            _add_violation(violations, "Law7-Ckpt112-Time", cp, 1, f"{cname} mtime >= v1.15 earliest mtime")
        if not has_t4:
            _add_violation(violations, "Law7-Ckpt112-T4", cp, 1, f"{cname} missing T4 state_dict")
        v112_recs[cname] = {
            "exists": True, "sha256": sha_now, "matches_v114_ref_sha256": sha_match,
            "mtime_before_v115": bool(mtime_now < v115_earliest_mtime), "valid_t4": has_t4,
        }

    v114_recs: dict[str, Any] = {}
    for cname in expected_ckpts:
        cp = V114_CKPT_DIR / cname
        if not cp.is_file():
            _add_violation(violations, "Law7-Ckpt114", cp, 1, f"Missing {cname}")
            v114_recs[cname] = {"exists": False}
            continue
        sha_now = _sha256_file(cp)
        mtime_now = cp.stat().st_mtime
        ck = torch.load(cp, map_location="cpu", weights_only=True)
        has_req = all(k in ck and isinstance(ck[k], dict) and len(ck[k]) > 0 for k in ("U1", "GatedDeltaNet-Fair", "CausalTF-RoPE-Fair"))
        if mtime_now >= v115_earliest_mtime:
            _add_violation(violations, "Law7-Ckpt114-Time", cp, 1, f"{cname} mtime >= v1.15 earliest mtime")
        if not has_req:
            _add_violation(violations, "Law7-Ckpt114-Keys", cp, 1, f"{cname} missing U1/GDN/CausalTF state_dicts")
        v114_recs[cname] = {
            "exists": True, "sha256": sha_now,
            "mtime_before_v115": bool(mtime_now < v115_earliest_mtime), "valid_u1_gdn_ctf": has_req,
        }

    return {
        "git_diff_quiet_head": git_clean,
        "packages": pkg_results,
        "v1_12_trunks_ckpts_count": sum(1 for v in v112_recs.values() if v.get("exists")),
        "v1_12_trunks_ckpts": v112_recs,
        "v1_14_native_ckpts_count": sum(1 for v in v114_recs.values() if v.get("exists")),
        "v1_14_native_ckpts": v114_recs,
    }


# ==============================================================================
# Law 8: Locked Diagnostic gates.json & Honesty Scope Law
# ==============================================================================
def check_law8_gates_and_honesty(
    violations: list[dict[str, Any]],
    ctx: dict[str, Any],
) -> dict[str, Any]:
    gates = ctx["gates"]
    smoke = ctx["smoke"]
    gate_sha = _sha256_file(GATES_JSON_PATH)

    expected_exact = {
        "stage": "v1_15_diagnostics",
        "seeds": [51, 52, 53, 54, 55, 56, 57, 58, 59, 60],
        "repeat_seed": 51,
        "blind_seed": 8,
        "smoke_seed": 209,
        "t_sweep": [32, 128, 512, 2048],
        "h_sweep": [4, 8, 16, 32],
        "l_silent_sweep": [1, 2, 4, 8, 12, 24],
        "s5_budgets": [1, 2, 3, 4, 6],
        "s5_primary_budget": 3,
        "dominance_tol": 1e-3,
        "future_peek_max": 0.0,
        "y_test_scramble_gap_exact": 0.0,
        "o1_byte_diff_exact": 0,
        "public_beat_claim": False,
        "is_general_model": False,
        "param_band_non_emb": [83600, 92400],
        "min_d_ff": 64,
        "min_d_ff_kv": 32,
    }
    key_checks: dict[str, bool] = {}
    for k, exp_v in expected_exact.items():
        ok = (k in gates) and (gates[k] == exp_v)
        key_checks[k] = ok
        if not ok:
            _add_violation(violations, "Law8-Gates", GATES_JSON_PATH, 1, f"gates['{k}']={gates.get(k)!r} != {exp_v!r}")

    if gates.get("v112_ckpt_dir") != str(V112_CKPT_DIR):
        _add_violation(violations, "Law8-CkptDir", GATES_JSON_PATH, 21, f"v112_ckpt_dir mismatch")
    if gates.get("v114_ckpt_dir") != str(V114_CKPT_DIR):
        _add_violation(violations, "Law8-CkptDir", GATES_JSON_PATH, 22, f"v114_ckpt_dir mismatch")

    smoke_ok = (
        smoke.get("gate_hash") == gate_sha
        and smoke.get("public_beat_claim") is False
        and smoke.get("is_general_model") is False
        and smoke.get("zero_retraining_verified") is True
    )
    if not smoke_ok:
        _add_violation(violations, "Law8-SmokeScope", SMOKE_JSON_PATH, 5, "gate_hash / public_beat_claim / is_general_model / zero_retraining_verified check failed")

    return {
        "gate_sha256": gate_sha,
        "gates_key_checks": key_checks,
        "public_beat_claim_gates": gates.get("public_beat_claim"),
        "is_general_model_gates": gates.get("is_general_model"),
        "public_beat_claim_smoke": smoke.get("public_beat_claim"),
        "is_general_model_smoke": smoke.get("is_general_model"),
        "smoke_gate_hash_match": smoke.get("gate_hash") == gate_sha,
    }


def main() -> int:
    t0 = time.perf_counter()
    from imm_v1_11_1_stress.models import CausalTFRoPEFairModel, GatedDeltaNetFairModel
    from imm_v1_11_1_stress.pool_jobs import load_gates as load_v111_gates
    from imm_v1_11_1_stress.stats_utils import configure_determinism, device_report, set_device
    from imm_v1_11_1_stress.worlds_stress import VOCAB_SIZE, build_stress_suite, prepare_stress_inputs
    from imm_v1_12_tournament.pool_jobs import load_gates as load_v112_gates
    from imm_v1_12_tournament.trunks_1_12 import AffineMonoidNapkinModel
    from imm_v1_14_native.pool_jobs import load_gates as load_v114_gates
    from imm_v1_14_native.trunks_1_14_3 import U1ClusterMonoidModel

    configure_determinism(209)
    dev = set_device("cuda:0")
    gates = json.loads(GATES_JSON_PATH.read_text())
    smoke = json.loads(SMOKE_JSON_PATH.read_text())
    v111_gates = load_v111_gates()
    v112_gates = load_v112_gates()
    v114_gates = load_v114_gates()

    ck112 = torch.load(V112_CKPT_DIR / "seed_209.pt", map_location=dev, weights_only=True)
    ck114 = torch.load(V114_CKPT_DIR / "seed_209.pt", map_location=dev, weights_only=True)

    t4_model = _freeze_check(AffineMonoidNapkinModel(VOCAB_SIZE, k_stages=8, ff_trunk=int(v112_gates["ff_t4_trunk"])).to(dev))
    t4_model.load_state_dict(ck112["T4"])
    _freeze_check(t4_model)

    u1_model = _freeze_check(U1ClusterMonoidModel(VOCAB_SIZE, k_stages=8, ff_trunk=int(v114_gates["ff_u1_trunk"])).to(dev))
    u1_model.load_state_dict(ck114["U1"])
    _freeze_check(u1_model)

    dn_model = _freeze_check(GatedDeltaNetFairModel(VOCAB_SIZE, int(v111_gates["ff_trunk_seq"]), int(v111_gates["ff_dn"])).to(dev))
    dn_model.load_state_dict(ck114["GatedDeltaNet-Fair"])
    _freeze_check(dn_model)

    tf_model = _freeze_check(CausalTFRoPEFairModel(VOCAB_SIZE, int(v111_gates["ff_trunk_seq"]), int(v111_gates["ff_tf"])).to(dev))
    tf_model.load_state_dict(ck114["CausalTF-RoPE-Fair"])
    _freeze_check(tf_model)

    suite = build_stress_suite(209)
    test_in = {sk: prepare_stress_inputs(suite[sk]["test"], dev) for sk in ("S1", "S2", "S3", "S4")}

    ctx: dict[str, Any] = {
        "device": dev,
        "gates": gates,
        "smoke": smoke,
        "v111_gates": v111_gates,
        "v112_gates": v112_gates,
        "v114_gates": v114_gates,
        "t4_model": t4_model,
        "u1_model": u1_model,
        "dn_model": dn_model,
        "tf_model": tf_model,
        "qo_t4": _qout(t4_model),
        "qo_u1": _qout(u1_model),
        "suite": suite,
        "test_in": test_in,
    }

    violations: list[dict[str, Any]] = []
    # Run Law 3 first so ctx gets t2048_stability and s5_t4_live_from_law3 / s5_u1_live_from_law3
    law1 = check_law1_causal_bayes(violations, ctx)
    law3 = check_law3_identical_inputs(violations, ctx)
    law2 = check_law2_dominance_and_live_rerun(violations, ctx)
    law4 = check_law4_o1_byte_invariance(violations, ctx)
    law5 = check_law5_pd_stability(violations, ctx)
    law6 = check_law6_zero_retrain_and_probe_sep(violations, ctx)
    law7 = check_law7_sha256_immutability(violations)
    law8 = check_law8_gates_and_honesty(violations, ctx)

    verdict = "PASS" if len(violations) == 0 else "FAIL"
    report = {
        "stage": "v1_15_1_prepool_gatekeeper",
        "smoke_seed": 209,
        "verdict": verdict,
        "violation_count": len(violations),
        "violations": violations,
        "compute": device_report(),
        "wall_clock_s": float(time.perf_counter() - t0),
        "law1_strict_causal_bayes": law1,
        "law2_mathematical_dominance": law2,
        "law3_identical_input_tensor": law3,
        "law4_o1_byte_invariance": law4,
        "law5_pd_numerical_stability_2048": law5,
        "law6_zero_oracle_retrain_and_probes": law6,
        "law7_sha256_baseline_immutability": law7,
        "law8_locked_gates_and_honesty": law8,
    }
    OUT_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON_PATH.write_text(json.dumps(report, indent=2) + "\n")

    print(
        f"[verify_v1_15_1_prepool] verdict={verdict} violation_count={len(violations)} "
        f"wall={report['wall_clock_s']:.1f}s "
        f"peek={law1['live_future_peek_max']:.2e} scramble={law1['live_scramble_gap_max']:.2e} "
        f"o1_bytes={law4['live_o1_state_bytes']['T2048']} byte_diff={law4['live_byte_diff']} "
        f"t2048_steps={law5['live_2048_all_steps']['steps_checked']} min_eig={law5['live_2048_all_steps']['min_eig_lambda']:.4f}"
    )
    if violations:
        for v in violations:
            print(f"  VIOLATION [{v['law']}] {v['file']}:{v['line']} -> {v['reason']}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
