"""Worker V (Hostile Pre-Pool Gatekeeper 1.16.1) — Independent 11-Law Anti-Cheat & Anti-Scaffold Auditor.

Never imports or trusts builder verification helpers blindly; parses source ASTs directly,
runs live GPU/CPU PyTorch hooks and adversarial probes on seed=209, and audits smoke artifacts.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
os.environ.setdefault("PYTHONHASHSEED", "0")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

WORKTREE_ROOT = Path("/home/mrpoink/Projects/CPA/.worktrees/v1.16-endomorphic-riccati-core")
PKG_DIR = WORKTREE_ROOT / "python" / "imm_v1_16_core"
CORE_SMOKE_PATH = WORKTREE_ROOT / "public" / "data" / "v1_16_core" / "seed_209_core_smoke.json"
EXT_SMOKE_PATH = WORKTREE_ROOT / "public" / "data" / "v1_16_core" / "seed_209_ext_smoke.json"
CKPT_209_PATH = Path("/home/mrpoink/.gemini/antigravity/brain/4dfdd19d-fbe5-4503-9000-7d47ba03e10d/scratch/v1_16_core_ckpts/seed_209.pt")
MANIFEST_PATH = Path("/home/mrpoink/.gemini/antigravity/brain/4dfdd19d-fbe5-4503-9000-7d47ba03e10d/scratch/v1_16_core_ckpts/baseline_sha256_manifest.json")
OUT_JSON_PATH = Path("/home/mrpoink/Projects/CPA/public/data/verify_v1_16_1_prepool.json")

if str(WORKTREE_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(WORKTREE_ROOT / "python"))

from imm_v1_11_1_stress.models import CausalTFRoPEFairModel, D_STATE, GatedDeltaNetFairModel, N_STATES
from imm_v1_11_1_stress.stats_utils import active_non_emb_params, assert_model_parity, configure_determinism, set_device
from imm_v1_11_1_stress.worlds_stress import VOCAB_SIZE, build_stress_suite, prepare_stress_inputs
from imm_v1_14_native.active_s5 import (
    A_CAND,
    _append_terminal_obs_and_s2,
    _render_batch_clauses,
    _run_seq_entropy_arm,
    _surface_handles_from_s2,
    build_s5_splits,
)
from imm_v1_15_diagnostics.ceiling_1_15_1 import causal_bayes_s1, causal_bayes_s2, causal_bayes_s3, causal_bayes_s4, eval_bayes_s5_ceiling
from imm_v1_15_diagnostics.horizon_1_15_2 import _build_2a_split, _chunked_seq_forward
from imm_v1_16_core.cabinets_1_16 import calibrate_qout_for_model, run_o1_cabinet_1_16
from imm_v1_16_core.models_1_16 import ARMS_1_16, _differentiable_riccati_rollout_loss, build_arm_model, load_g0_model


def _load_all_models(gates: dict[str, Any], dev: torch.device) -> tuple[dict[str, nn.Module], dict[str, Any], nn.Module, nn.Module]:
    v112_ckpt = Path(gates["v112_ckpt_dir"]) / "seed_209.pt"
    v114_ckpt = Path(gates["v114_ckpt_dir"]) / "seed_209.pt"
    ck16 = torch.load(CKPT_209_PATH, map_location="cpu", weights_only=True)
    ck14 = torch.load(v114_ckpt, map_location="cpu", weights_only=False)

    models: dict[str, nn.Module] = {"G0": load_g0_model(v112_ckpt, dev=dev)}
    for arm in ARMS_1_16[1:]:
        m = build_arm_model(arm, gates, dev)
        m.load_state_dict(ck16[arm])
        for p in m.parameters():
            p.requires_grad_(False)
        m.eval()
        models[arm] = m

    qouts = {arm: calibrate_qout_for_model(models[arm]) for arm in ARMS_1_16}

    dn = GatedDeltaNetFairModel(VOCAB_SIZE, ff_trunk=168, ff_dn=74).to(dev)
    dn_sd = ck14["GatedDeltaNet-Fair"]["state_dict"] if "state_dict" in ck14["GatedDeltaNet-Fair"] else ck14["GatedDeltaNet-Fair"]
    dn.load_state_dict(dn_sd)
    for p in dn.parameters():
        p.requires_grad_(False)
    dn.eval()

    tf = CausalTFRoPEFairModel(VOCAB_SIZE, ff_trunk=168, ff_tf=78).to(dev)
    tf_sd = ck14["CausalTF-RoPE-Fair"]["state_dict"] if "state_dict" in ck14["CausalTF-RoPE-Fair"] else ck14["CausalTF-RoPE-Fair"]
    tf.load_state_dict(tf_sd)
    for p in tf.parameters():
        p.requires_grad_(False)
    tf.eval()
    return models, qouts, dn, tf


# ==============================================================================
# LAW 1: Identical-Input Tensor Law (Live Hooks)
# ==============================================================================
def check_law1_identical_inputs(
    models: dict[str, nn.Module],
    qouts: dict[str, dict[str, Any]],
    dn: nn.Module,
    tf: nn.Module,
    gates: dict[str, Any],
    dev: torch.device,
) -> dict[str, Any]:
    violations: list[str] = []
    details: dict[str, Any] = {}

    def _run_cab_hooked(arm: str, m: nn.Module, tok: torch.Tensor, rm: torch.Tensor, check_spd: bool = False) -> tuple[dict[str, Any], torch.Tensor]:
        captured: list[torch.Tensor] = []
        h = m.emb.register_forward_pre_hook(lambda _mod, args: captured.append(args[0].detach().clone()))
        try:
            out = run_o1_cabinet_1_16(m, tok, rm, qouts[arm], arm, gates, check_spd_steps=check_spd)
        finally:
            h.remove()
        return out, torch.cat(captured, dim=1)

    def _run_seq_hooked(seq_m: nn.Module, tok: torch.Tensor, rm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        emb_toks: list[torch.Tensor] = []
        rst_projs: list[torch.Tensor] = []
        h1 = seq_m.emb.register_forward_pre_hook(lambda _mod, args: emb_toks.append(args[0].detach().clone()))
        h2 = seq_m.reset_proj.register_forward_pre_hook(lambda _mod, args: rst_projs.append((args[0].detach()[..., 0] > 0.5).clone()))
        try:
            with torch.no_grad():
                lg = seq_m.forward_stream(tok, rm)
        finally:
            h1.remove()
            h2.remove()
        return lg, torch.cat(emb_toks, dim=0), torch.cat(rst_projs, dim=0)

    # 1a. S1..S4 test splits (first 32 streams for fast full-model hooked verification)
    suite = build_stress_suite(209)
    s14_ok = True
    for sk in ("S1", "S2", "S3", "S4"):
        inp = prepare_stress_inputs(suite[sk]["test"], dev)
        ref_tok = inp["stream_tokens"][:32].clone()
        ref_rm = inp["reset_mask"][:32].clone()

        bayes_fn = {"S1": causal_bayes_s1, "S2": causal_bayes_s2, "S3": causal_bayes_s3, "S4": causal_bayes_s4}[sk]
        bayes_tok_arg = ref_tok.clone()
        bayes_rm_arg = ref_rm.clone()
        _ = bayes_fn(bayes_tok_arg, bayes_rm_arg)
        if not (torch.equal(bayes_tok_arg, ref_tok) and torch.equal(bayes_rm_arg, ref_rm)):
            s14_ok = False
            violations.append(f"Law1 {sk}: Bayes-Oracle mutated or mismatched reference tensors")

        for rname, rmod in (("GatedDeltaNet-Fair", dn), ("CausalTF-RoPE-Fair", tf)):
            _, f_tok, f_rm = _run_seq_hooked(rmod, ref_tok.clone(), ref_rm.clone())
            if not (torch.equal(f_tok, ref_tok) and torch.equal(f_rm, ref_rm)):
                s14_ok = False
                violations.append(f"Law1 {sk} {rname}: hooked inputs != ref")

        for arm in ARMS_1_16:
            _, obs_tok = _run_cab_hooked(arm, models[arm], ref_tok.clone(), ref_rm.clone())
            if not torch.equal(obs_tok, ref_tok):
                s14_ok = False
                violations.append(f"Law1 {sk} {arm}: emb hooked stream_tokens != ref")
    details["S1_S4_torch_equal"] = s14_ok

    # 1b. S5 Session-2 (s2_tokens_locked)
    s5 = build_s5_splits(209, n_val=48, n_test=96)
    sp = s5["test"]
    s2_in = prepare_stress_inputs(sp["session2_split"], dev)
    s2_locked = s2_in["stream_tokens"].clone()
    s2_rm_locked = s2_in["reset_mask"].clone()
    n_s5 = s2_locked.shape[0]
    h_tokens = _surface_handles_from_s2(s2_locked.cpu().numpy())
    budget = 3
    s_cur = sp["s1_init_states"].copy()
    s1_c = []
    for b_i in range(budget):
        acts = np.full((n_s5,), A_CAND[b_i % len(A_CAND)], dtype=np.int64)
        s1_c.append(_render_batch_clauses(h_tokens, s_cur, acts, sp["s1_tpls"][:, b_i], sp["s1_m1"][:, b_i], sp["s1_m2"][:, b_i], dev))
        s_cur = sp["sim"].step(s_cur, acts)
    s1_pref = torch.cat(s1_c, dim=1)
    full_tok, full_rm = _append_terminal_obs_and_s2(
        s1_pref, h_tokens, s_cur, sp["s1_tpls"][:, budget], sp["s1_m1"][:, budget], sp["s1_m2"][:, budget], s2_locked
    )
    if not (torch.equal(full_tok[:, budget + 1 :, :], s2_locked) and torch.equal(full_rm[:, budget + 1 :], s2_rm_locked)):
        violations.append("Law1 S5: appended Session-2 tokens/reset_mask != s2_tokens_locked")

    s5_ok = True
    _ = eval_bayes_s5_ceiling(sp, s2_locked.clone(), budgets=(budget,))

    for rname, rmod in (("GatedDeltaNet-Fair", dn), ("CausalTF-RoPE-Fair", tf)):
        emb_toks: list[torch.Tensor] = []
        rst_projs: list[torch.Tensor] = []
        h1 = rmod.emb.register_forward_pre_hook(lambda _mod, args: emb_toks.append(args[0].detach().clone()))
        h2 = rmod.reset_proj.register_forward_pre_hook(lambda _mod, args: rst_projs.append((args[0].detach()[..., 0] > 0.5).clone()))
        try:
            _, obs_s2 = _run_seq_entropy_arm(
                rmod, sp["s1_init_states"], sp["s1_tpls"], sp["s1_m1"], sp["s1_m2"], sp["sim"], s2_locked.clone(), budget
            )
        finally:
            h1.remove()
            h2.remove()
        if not torch.equal(obs_s2, s2_locked):
            s5_ok = False
            violations.append(f"Law1 S5 {rname}: returned obs_s2 != s2_locked")
        # Final call in _run_seq_entropy_arm is full stream [n_s5, budget+1+T_s2, 16]
        last_tok, last_rm = emb_toks[-1], rst_projs[-1]
        if not (torch.equal(last_tok[:, budget + 1 :, :], s2_locked) and torch.equal(last_rm[:, budget + 1 :], s2_rm_locked)):
            s5_ok = False
            violations.append(f"Law1 S5 {rname}: hooked Session-2 != s2_locked")

    for arm in ARMS_1_16:
        _, obs_tok = _run_cab_hooked(arm, models[arm], full_tok.clone(), full_rm.clone())
        if not torch.equal(obs_tok[:, budget + 1 :, :], s2_locked):
            s5_ok = False
            violations.append(f"Law1 S5 {arm}: hooked Session-2 != s2_locked")
    details["S5_session2_torch_equal"] = s5_ok

    # 1c. 2A T=32, 128, 512, 2048 (with check_spd_steps=True at T=2048 for Law 5 & Law 7 reuse)
    t2a_ok: dict[str, bool] = {}
    t2048_live_outs: dict[str, dict[str, Any]] = {}
    rng_2a = np.random.default_rng(209 * 1000003 + 11602)
    for t_len in (32, 128, 512, 2048):
        sp_2a = _build_2a_split(t_len, 4, rng_2a)
        inp_2a = prepare_stress_inputs(sp_2a, dev)
        ref_tok = inp_2a["stream_tokens"].clone()
        ref_rm = inp_2a["reset_mask"].clone()
        _ = causal_bayes_s1(ref_tok.clone(), ref_rm.clone(), k_drawers=8)

        ok_t = True
        for rname, rmod in (("GatedDeltaNet-Fair", dn), ("CausalTF-RoPE-Fair", tf)):
            emb_toks_2a: list[torch.Tensor] = []
            rst_projs_2a: list[torch.Tensor] = []
            h1 = rmod.emb.register_forward_pre_hook(lambda _mod, args: emb_toks_2a.append(args[0].detach().clone()))
            h2 = rmod.reset_proj.register_forward_pre_hook(lambda _mod, args: rst_projs_2a.append((args[0].detach()[..., 0] > 0.5).clone()))
            try:
                _ = _chunked_seq_forward(rmod, ref_tok.clone(), ref_rm.clone(), chunk_b=4)
            finally:
                h1.remove()
                h2.remove()
            if not (torch.equal(emb_toks_2a[0], ref_tok) and torch.equal(rst_projs_2a[0], ref_rm)):
                ok_t = False
                violations.append(f"Law1 2A_T{t_len} {rname}: hooked inputs != ref")

        for arm in ARMS_1_16:
            out_a, obs_tok = _run_cab_hooked(arm, models[arm], ref_tok.clone(), ref_rm.clone(), check_spd=(t_len == 2048))
            if t_len == 2048:
                t2048_live_outs[arm] = out_a
            if not torch.equal(obs_tok, ref_tok):
                ok_t = False
                violations.append(f"Law1 2A_T{t_len} {arm}: emb hooked stream_tokens != ref")
        t2a_ok[str(t_len)] = ok_t

    details["2A_torch_equal"] = t2a_ok
    return {"passed": len(violations) == 0, "violations": violations, "details": details, "_t2048_live_outs": t2048_live_outs}


# ==============================================================================
# LAW 2: Zero-Oracle AST Law
# ==============================================================================
def check_law2_zero_oracle_ast() -> dict[str, Any]:
    FORBIDDEN = {
        "slot_gt", "seg_starts", "is_seen", "y_true", "entity_id", "template_id",
        "flip_step", "blip_step", "is_filler", "law_gt", "RAW_ENT_START", "UNK_ENT",
        "ent_combo_gt", "pytrace_gt", "hidden_states", "gt_slots",
    }
    ALLOWED_EXEMPTIONS = {
        ("models_1_16.py", "train_arm_1_16", "ent_combo_gt"),
        ("eval_s5_and_2048.py", "compute_s5_subslice_metrics", "law_gt"),
        ("eval_s5_and_2048.py", "_get_posthoc_law_gt", "law_gt"),
    }
    NON_INFERENCE_METRIC_EXEMPT_FUNCS = {
        "train_arm_1_16",
        "compute_s5_subslice_metrics",
        "_get_posthoc_law_gt",
        "_report_s5_split_metrics",
        "_compute_s4_silent_trajectory_1_16",
        "_compute_pytrace_grad_survival_1_16",
    }

    violations: list[str] = []
    scanned_files: list[str] = []
    exempt_hits: list[dict[str, Any]] = []

    for py_path in sorted(PKG_DIR.glob("*.py")):
        scanned_files.append(py_path.name)
        tree = ast.parse(py_path.read_text(), filename=str(py_path))

        # Check module-level & all function-level AST nodes
        func_ranges: list[tuple[int, int, str]] = []
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                func_ranges.append((node.lineno, getattr(node, "end_lineno", node.lineno), node.name))

        def _enclosing_func(ln: int) -> str:
            best = "<module>"
            best_span = 10**9
            for s, e, fn in func_ranges:
                if s <= ln <= e and (e - s) < best_span:
                    best = fn
                    best_span = e - s
            return best

        for node in ast.walk(tree):
            hit_tok: str | None = None
            ln = getattr(node, "lineno", 0)
            if isinstance(node, ast.Name) and node.id in FORBIDDEN:
                hit_tok = node.id
            elif isinstance(node, ast.Attribute) and node.attr in FORBIDDEN:
                hit_tok = node.attr
            elif isinstance(node, ast.arg) and node.arg in FORBIDDEN:
                hit_tok = node.arg
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                for f in FORBIDDEN:
                    if f in node.value:
                        hit_tok = f
                        break

            if hit_tok is not None:
                fn = _enclosing_func(ln)
                if (py_path.name, fn, hit_tok) in ALLOWED_EXEMPTIONS and fn in NON_INFERENCE_METRIC_EXEMPT_FUNCS:
                    exempt_hits.append({"file": py_path.name, "line": ln, "func": fn, "token": hit_tok})
                else:
                    violations.append(f"{py_path.name}:{ln} in {fn}: forbidden oracle ref {hit_tok!r}")

    return {
        "passed": len(violations) == 0,
        "violations": violations,
        "scanned_files": scanned_files,
        "allowed_metric_train_exemptions": exempt_hits,
    }


# ==============================================================================
# LAW 3: NO Hardcoded Stubbornness Clamp Law (G3 Anti-Scaffold Guard)
# ==============================================================================
def _ast_check_no_precision_clamps(func_node: ast.FunctionDef, fname: str, allow_non_precision_clamps: bool) -> list[str]:
    errs: list[str] = []
    PRECISION_VARS = {"lam", "diag_lam", "l_diff", "dl_diff", "l_new", "dl_new", "lam_slots", "lam_slots_u", "diag_lam_modes", "diag_lam_cur", "diag_lam_prior", "lam_prior", "lam_f", "dl_final", "lam_cur", "lam_drawer", "lam_upd"}
    for sub in ast.walk(func_node):
        if isinstance(sub, ast.Call):
            fn_str = ast.unparse(sub.func)
            call_str = ast.unparse(sub)
            is_clamp_call = any(k in fn_str for k in ("clamp", "clamp_min", "clamp_max")) or fn_str in ("min", "max")
            if is_clamp_call:
                if not allow_non_precision_clamps:
                    errs.append(f"{fname}:{sub.lineno} in {func_node.name}: forbidden clamp/min/max `{call_str}`")
                else:
                    # Only allow if it does NOT touch precision variables or if it is purely diagnostic reporting (dl_mix/evals)
                    names = {n.id for n in ast.walk(sub) if isinstance(n, ast.Name)}
                    attrs = {n.attr for n in ast.walk(sub) if isinstance(n, ast.Attribute)}
                    if (names | attrs) & PRECISION_VARS:
                        errs.append(f"{fname}:{sub.lineno} in {func_node.name}: clamp/min/max on precision `{call_str}`")
        if isinstance(sub, ast.If):
            test_str = ast.unparse(sub.test)
            # Check for hardcoded `if t > K` resets
            if ("t >" in test_str or "t >=" in test_str or "> t" in test_str) and not ("t > 0" in test_str):
                errs.append(f"{fname}:{sub.lineno} in {func_node.name}: suspicious step threshold `if {test_str}`")
    return errs


def check_law3_no_stubbornness_clamp(models: dict[str, nn.Module], gates: dict[str, Any], dev: torch.device) -> dict[str, Any]:
    del gates
    violations: list[str] = []
    models_tree = ast.parse((PKG_DIR / "models_1_16.py").read_text(), filename="models_1_16.py")
    cab_tree = ast.parse((PKG_DIR / "cabinets_1_16.py").read_text(), filename="cabinets_1_16.py")

    target_funcs_models = {"riccati_diffuse_full", "riccati_diffuse_diag", "_differentiable_riccati_rollout_loss"}
    found_funcs: set[str] = set()
    for node in ast.walk(models_tree):
        if isinstance(node, ast.FunctionDef) and node.name in target_funcs_models:
            found_funcs.add(node.name)
            allow_non_prec = node.name == "_differentiable_riccati_rollout_loss"
            violations.extend(_ast_check_no_precision_clamps(node, "models_1_16.py", allow_non_precision_clamps=allow_non_prec))

    if found_funcs != target_funcs_models:
        violations.append(f"Missing target functions in models_1_16.py: {target_funcs_models - found_funcs}")

    # Inspect use_riccati=True branches in cabinets_1_16.py
    riccati_branches_checked = 0
    for node in ast.walk(cab_tree):
        if isinstance(node, ast.If):
            t_str = ast.unparse(node.test)
            if "use_riccati" in t_str and "not " not in t_str:
                riccati_branches_checked += 1
                # Check body of `if use_riccati:`
                fake_fn = ast.FunctionDef(name="use_riccati_branch", args=ast.arguments(posonlyargs=[], args=[], kwonlyargs=[], kw_defaults=[], defaults=[]), body=node.body, decorator_list=[])
                violations.extend(_ast_check_no_precision_clamps(fake_fn, "cabinets_1_16.py", allow_non_precision_clamps=False))
            elif "not use_riccati" in t_str:
                riccati_branches_checked += 1
                fake_fn = ast.FunctionDef(name="use_riccati_else_branch", args=ast.arguments(posonlyargs=[], args=[], kwonlyargs=[], kw_defaults=[], defaults=[]), body=node.orelse, decorator_list=[])
                violations.extend(_ast_check_no_precision_clamps(fake_fn, "cabinets_1_16.py", allow_non_precision_clamps=False))
    if riccati_branches_checked < 2:
        violations.append(f"Expected >= 2 use_riccati branches in cabinets_1_16.py, found {riccati_branches_checked}")

    # Live gradient & learned theta_q check on G3, G5, G6
    suite = build_stress_suite(209)
    s1_sp = suite["S1"]["train"]
    inp = prepare_stress_inputs(s1_sp, dev)
    xb = inp["stream_tokens"][:16]
    rmb = inp["reset_mask"][:16]
    hob = torch.tensor((s1_sp.stream_tokens[:16] == 5).any(axis=-1), dtype=torch.bool, device=dev)
    yb = torch.tensor(s1_sp.targets[:16], dtype=torch.long, device=dev)
    em = torch.tensor(s1_sp.eval_mask[:16], dtype=torch.bool, device=dev)

    theta_q_stats: dict[str, Any] = {}
    for arm in ("G3", "G5", "G6"):
        m = models[arm]
        tq_val = float(m.theta_q.item())
        if abs(tq_val - (-1.5)) < 1e-6:
            violations.append(f"Law3 {arm}: theta_q={tq_val} did not learn away from -1.5 init")
        m.theta_q.requires_grad_(True)
        m.theta_q.grad = None
        v_seq, u_seq = m.encode_dual(xb)
        sf = m.step_features(u_seq)
        loss = _differentiable_riccati_rollout_loss(m, v_seq, sf, rmb, hob, yb, em, max_b=16, max_steps=8)
        loss.backward()
        g_val = float(m.theta_q.grad.abs().item()) if m.theta_q.grad is not None else 0.0
        m.theta_q.grad = None
        m.theta_q.requires_grad_(False)
        if not (g_val > 0.0):
            violations.append(f"Law3 {arm}: live causal theta_q.grad == {g_val}")
        theta_q_stats[arm] = {
            "theta_q": tq_val,
            "q_softplus": float(F.softplus(m.theta_q).item()),
            "live_grad_abs": g_val,
        }

    return {
        "passed": len(violations) == 0,
        "violations": violations,
        "riccati_branches_checked": riccati_branches_checked,
        "theta_q_stats": theta_q_stats,
    }


# ==============================================================================
# LAW 4: One-Way DAG Cross-Attention Law (G4/G6 Chicken-and-Egg Guard)
# ==============================================================================
def check_law4_one_way_dag_xattn(
    models: dict[str, nn.Module],
    qouts: dict[str, dict[str, Any]],
    gates: dict[str, Any],
    dev: torch.device,
) -> dict[str, Any]:
    violations: list[str] = []
    details: dict[str, Any] = {}

    # 4.AST: Verify k == 3 midpoint call & .detach() in apply_mid_cross_attention
    models_tree = ast.parse((PKG_DIR / "models_1_16.py").read_text(), filename="models_1_16.py")
    k3_checks = 0
    detach_found = {"mu_byst": False, "lam_byst": False}
    for node in ast.walk(models_tree):
        if isinstance(node, ast.FunctionDef) and node.name == "apply_monoid_and_jacobian":
            for sub in ast.walk(node):
                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute) and sub.func.attr in ("apply_mid_cross_attention", "_xattn_with_jac"):
                    # Ensure enclosed by an `if k == 3 ...:`
                    enclosed = False
                    for par in ast.walk(node):
                        if isinstance(par, ast.If) and "k == 3" in ast.unparse(par.test):
                            if any(sub is s for s in ast.walk(par)):
                                enclosed = True
                                break
                    if enclosed:
                        k3_checks += 1
                    else:
                        violations.append(f"Law4 AST: {sub.func.attr} at line {sub.lineno} not enclosed by `k == 3`")
        if isinstance(node, ast.FunctionDef) and node.name == "apply_mid_cross_attention":
            src_fn = ast.unparse(node)
            if "mu_byst.detach()" in src_fn:
                detach_found["mu_byst"] = True
            if "lam_byst.detach()" in src_fn:
                detach_found["lam_byst"] = True

    if k3_checks < 2:
        violations.append(f"Law4 AST: expected >=2 k==3 midpoint xattn calls, found {k3_checks}")
    if not (detach_found["mu_byst"] and detach_found["lam_byst"]):
        violations.append(f"Law4 AST: missing .detach() in apply_mid_cross_attention: {detach_found}")
    details["ast_k3_calls"] = k3_checks
    details["ast_detach"] = detach_found

    # 4a & 4b: Live detach gradient check & self/unsolved bit-exact zeroing
    gamma_prior = float(gates["gamma_prior"])
    suite = build_stress_suite(209)
    s3_in = prepare_stress_inputs(suite["S3"]["test"], dev)

    for arm in ("G4", "G6"):
        m = models[arm]
        b, k_cab, k_st = 4, 8, int(m.k_stages)

        # (a) Solved bystander with requires_grad=True -> must receive None grad
        v_mid = torch.randn(b, D_STATE, device=dev, requires_grad=True)
        mu_b = torch.randn(b, k_cab, k_st, device=dev, requires_grad=True)
        if getattr(m, "use_meta_modes", False):
            lam_solved = torch.full((b, k_cab, k_st), gamma_prior + 2.5, device=dev, requires_grad=True)
            lam_unsolved = torch.full((b, k_cab, k_st), gamma_prior, device=dev)
        else:
            eye_k = torch.eye(k_st, device=dev).view(1, 1, k_st, k_st).expand(b, k_cab, k_st, k_st)
            lam_solved = (eye_k * (gamma_prior + 2.5)).clone().detach().requires_grad_(True)
            lam_unsolved = (eye_k * gamma_prior).clone()
        occ = torch.ones(b, k_cab, device=dev, dtype=torch.bool)
        slf = torch.zeros(b, k_cab, device=dev, dtype=torch.bool)
        slf[:, 0] = True

        m.gamma_attn.requires_grad_(True)
        m.gamma_attn.grad = None
        v_out_s, attn_s, leak_s = m.apply_mid_cross_attention(v_mid, mu_b, lam_solved, occ, slf, gamma_prior=gamma_prior)
        v_out_s.sum().backward()
        mu_grad_is_none = mu_b.grad is None
        lam_grad_is_none = lam_solved.grad is None
        vmid_grad_ok = v_mid.grad is not None and float(v_mid.grad.abs().sum().item()) > 0.0
        gattn_grad_ok = m.gamma_attn.grad is not None and float(m.gamma_attn.grad.abs().sum().item()) > 0.0
        self_attn_max = float(attn_s[:, 0].abs().max().item())
        m.gamma_attn.grad = None
        m.gamma_attn.requires_grad_(False)

        if not (mu_grad_is_none and lam_grad_is_none and vmid_grad_ok and gattn_grad_ok):
            violations.append(
                f"Law4(a) {arm}: detach failed (mu_grad_none={mu_grad_is_none}, lam_grad_none={lam_grad_is_none}, "
                f"vmid_grad_ok={vmid_grad_ok}, gattn_grad_ok={gattn_grad_ok})"
            )
        if self_attn_max != 0.0:
            violations.append(f"Law4(b) {arm}: self-cabinet j==e weight != 0 ({self_attn_max})")

        # (b1) All bystanders unsolved -> v_out == v_mid bit-for-bit
        with torch.no_grad():
            v_out_u, attn_u, leak_u = m.apply_mid_cross_attention(v_mid.detach(), mu_b.detach(), lam_unsolved, occ, slf, gamma_prior=gamma_prior)
            # (b2) ONLY self-cabinet solved (j==0), all other bystanders unsolved -> v_out == v_mid bit-for-bit
            lam_only_self = lam_unsolved.clone()
            lam_only_self[:, 0] = lam_solved.detach()[:, 0]
            v_out_self, attn_self, leak_self = m.apply_mid_cross_attention(v_mid.detach(), mu_b.detach(), lam_only_self, occ, slf, gamma_prior=gamma_prior)

        bit_exact_unsolved = bool(torch.equal(v_out_u, v_mid.detach())) and float(attn_u.abs().max().item()) == 0.0 and leak_u == 0.0
        bit_exact_only_self = bool(torch.equal(v_out_self, v_mid.detach())) and float(attn_self.abs().max().item()) == 0.0 and leak_self == 0.0
        if not bit_exact_unsolved:
            violations.append(f"Law4(b) {arm}: unsolved bystander v_out != v_mid bit-exact")
        if not bit_exact_only_self:
            violations.append(f"Law4(b) {arm}: only-self-solved v_out != v_mid bit-exact")

        # (c) Live S3 routing invariance: gamma_attn normal vs gamma_attn = 0.0
        out_norm = run_o1_cabinet_1_16(m, s3_in["stream_tokens"], s3_in["reset_mask"], qouts[arm], arm, gates, return_traces=True)
        orig_g = float(m.gamma_attn.item())
        with torch.no_grad():
            m.gamma_attn.fill_(0.0)
        out_zero = run_o1_cabinet_1_16(m, s3_in["stream_tokens"], s3_in["reset_mask"], qouts[arm], arm, gates, return_traces=True)
        with torch.no_grad():
            m.gamma_attn.fill_(orig_g)

        trace_diff = int(np.sum(out_norm["chosen_handle_trace"] != out_zero["chosen_handle_trace"]))
        final_diff = int(np.sum(out_norm["drawer_handle_final"] != out_zero["drawer_handle_final"]))
        logit_diff = float(np.max(np.abs(out_norm["logits"] - out_zero["logits"])))
        if trace_diff != 0 or final_diff != 0:
            violations.append(f"Law4(c) {arm}: S3 routing changed under gamma_attn=0 (trace_diff={trace_diff}, final_diff={final_diff})")
        if not (logit_diff > 0.0):
            violations.append(f"Law4(c) {arm}: S3 logits unchanged under gamma_attn=0 (xattn inactive?)")

        details[arm] = {
            "mu_b_grad_is_none": mu_grad_is_none,
            "lam_b_grad_is_none": lam_grad_is_none,
            "self_attn_max": self_attn_max,
            "bit_exact_unsolved": bit_exact_unsolved,
            "bit_exact_only_self": bit_exact_only_self,
            "s3_chosen_handle_trace_diff": trace_diff,
            "s3_drawer_handle_final_diff": final_diff,
            "s3_logit_diff_vs_gamma0": logit_diff,
        }

    return {"passed": len(violations) == 0, "violations": violations, "details": details}


# ==============================================================================
# LAW 5: Strict O(1) Streaming Byte-Invariance Law
# ==============================================================================
def check_law5_o1_bytes(
    models: dict[str, nn.Module],
    qouts: dict[str, dict[str, Any]],
    gates: dict[str, Any],
    dev: torch.device,
    t2048_live_outs: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    violations: list[str] = []
    lengths = (1, 12, 48, 512)
    by_arm: dict[str, Any] = {}
    for arm in ARMS_1_16:
        sizes: dict[str, int] = {}
        for t_len in lengths:
            x = torch.randint(10, 50, (1, t_len, 16), device=dev)
            rm = torch.zeros((1, t_len), dtype=torch.bool, device=dev)
            out = run_o1_cabinet_1_16(models[arm], x, rm, qouts[arm], arm, gates, check_spd_steps=False)
            sizes[f"T{t_len}"] = int(out["o1_state_bytes"])
        sizes["T2048"] = int(t2048_live_outs[arm]["o1_state_bytes"])
        diff = max(sizes.values()) - min(sizes.values())
        if diff != 0:
            violations.append(f"Law5 {arm}: O(1) byte_diff={diff} across T=(1, 12, 48, 512, 2048) ({sizes})")
        by_arm[arm] = {"sizes": sizes, "byte_diff": diff}
    return {"passed": len(violations) == 0, "violations": violations, "by_arm": by_arm}


# ==============================================================================
# LAW 6: Endomorphic Subspace Closure & Future-Peek Check (G1, G5, G6)
# ==============================================================================
def check_law6_endomorphic_and_future_peek(
    models: dict[str, nn.Module],
    qouts: dict[str, dict[str, Any]],
    gates: dict[str, Any],
    dev: torch.device,
) -> dict[str, Any]:
    violations: list[str] = []
    sqrt32 = math.sqrt(32.0)
    suite = build_stress_suite(209)
    s4_in = prepare_stress_inputs(suite["S4"]["test"], dev)
    endo_details: dict[str, Any] = {}

    for arm in ("G1", "G5", "G6"):
        m = models[arm]
        has_ro = hasattr(m, "readout")
        has_ws = hasattr(m, "w_state")
        if has_ro or has_ws:
            violations.append(f"Law6 {arm}: forbidden untied attr readout={has_ro}, w_state={has_ws}")

        with torch.no_grad():
            p_st = m.p_state()
            p_norms = torch.linalg.vector_norm(p_st, dim=-1)
            p_err = float((p_norms - sqrt32).abs().max().item())

            q_p = m.q_basis()
            proj_p = q_p @ q_p.T
            v_seq, _ = m.encode_dual(s4_in["stream_tokens"])
            eobs_norms = torch.linalg.vector_norm(v_seq, dim=-1)
            eobs_norm_err = float((eobs_norms - sqrt32).abs().max().item())
            eobs_orth = torch.linalg.vector_norm(v_seq - v_seq @ proj_p, dim=-1) / sqrt32
            eobs_orth_max = float(eobs_orth.max().item())

            # Measure v_hat_t norm directly from apply_monoid_and_jacobian across t=0..11 in S4 test
            step_vh_norms: dict[int, tuple[float, float]] = {}
            orig_fn = m.apply_monoid_and_jacobian
            call_t = {"t": -1}

            def _wrapped_apply(*args: Any, **kwargs: Any) -> Any:
                res = orig_fn(*args, **kwargs)
                vh = res[0]
                if vh.shape[0] in (s4_in["stream_tokens"].shape[0], s4_in["stream_tokens"].shape[0] * 8):
                    nrm = torch.linalg.vector_norm(vh, dim=-1)
                    t_cur = call_t["t"]
                    if t_cur >= 0:
                        lo, hi = float(nrm.min().item()), float(nrm.max().item())
                        prev_lo, prev_hi = step_vh_norms.get(t_cur, (lo, hi))
                        step_vh_norms[t_cur] = (min(prev_lo, lo), max(prev_hi, hi))
                return res

            # Hook step index via encode_dual calls in run_o1_cabinet_1_16
            orig_enc = m.encode_dual
            def _wrapped_enc(tok: Any) -> Any:
                call_t["t"] += 1
                return orig_enc(tok)

            m.apply_monoid_and_jacobian = _wrapped_apply  # type: ignore[method-assign]
            m.encode_dual = _wrapped_enc  # type: ignore[method-assign]
            try:
                out_s4 = run_o1_cabinet_1_16(
                    m, s4_in["stream_tokens"], s4_in["reset_mask"], qouts[arm], arm, gates, return_traces=True, check_spd_steps=False
                )
            finally:
                m.apply_monoid_and_jacobian = orig_fn  # type: ignore[method-assign]
                m.encode_dual = orig_enc  # type: ignore[method-assign]

            vh_norm_err_t0_11 = max(
                max(abs(step_vh_norms[t][0] - sqrt32), abs(step_vh_norms[t][1] - sqrt32))
                for t in range(12)
            )
            vh_mix_norms_t0_11 = torch.linalg.vector_norm(out_s4["v_hat_seq"][:, :12], dim=-1)

        if p_err > 1e-4:
            violations.append(f"Law6 {arm}: ||P_state[c]||_2 - sqrt(32) max err = {p_err}")
        if eobs_norm_err > 1e-4:
            violations.append(f"Law6 {arm}: ||E_obs(x)||_2 - sqrt(32) max err = {eobs_norm_err}")
        if eobs_orth_max >= 1e-5:
            violations.append(f"Law6 {arm}: ||(I - Q_P Q_P^T) E_obs(x)||_2 / sqrt(32) = {eobs_orth_max} >= 1e-5")
        if vh_norm_err_t0_11 > 1e-4:
            violations.append(f"Law6 {arm}: ||v_hat_t||_2 - sqrt(32) max err over t=0..11 = {vh_norm_err_t0_11}")

        endo_details[arm] = {
            "has_readout": has_ro,
            "has_w_state": has_ws,
            "p_state_norm_err_max": p_err,
            "eobs_norm_err_max": eobs_norm_err,
            "eobs_orth_closure_max": eobs_orth_max,
            "v_hat_mode_norm_err_t0_11_max": vh_norm_err_t0_11,
            "v_hat_mix_norm_t0_11_range": [float(vh_mix_norms_t0_11.min().item()), float(vh_mix_norms_t0_11.max().item())],
        }

    # Live future_peek_max == 0.0 during eval() across ALL G0..G6 (modifying step t=6 never alters logits at 0..5)
    future_peek_by_arm: dict[str, float] = {}
    for arm in ARMS_1_16:
        m = models[arm]
        m.eval()
        fp_arm = 0.0
        for sk in ("S1", "S2", "S3", "S4"):
            inp = prepare_stress_inputs(suite[sk]["test"], dev)
            x0 = inp["stream_tokens"][:16]
            rm0 = inp["reset_mask"][:16]
            xp = x0.clone()
            xp[:, 6, :] = 1
            l_ref = run_o1_cabinet_1_16(m, x0, rm0, qouts[arm], arm, gates, check_spd_steps=False)["logits"]
            l_prt = run_o1_cabinet_1_16(m, xp, rm0, qouts[arm], arm, gates, check_spd_steps=False)["logits"]
            fp_arm = max(fp_arm, float(np.max(np.abs(l_ref[:, :6] - l_prt[:, :6]))))
        future_peek_by_arm[arm] = fp_arm
        if fp_arm != 0.0:
            violations.append(f"Law6 {arm}: future_peek_max={fp_arm} != 0.0")

    return {
        "passed": len(violations) == 0,
        "violations": violations,
        "endomorphic_details": endo_details,
        "future_peek_by_arm": future_peek_by_arm,
    }


# ==============================================================================
# LAW 7: T = 2048 SPD Numerical Stability Law
# ==============================================================================
def check_law7_t2048_spd(
    ext_smoke: dict[str, Any],
    t2048_live_outs: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    violations: list[str] = []

    live_spd: dict[str, Any] = {}
    for arm in ARMS_1_16:
        out = t2048_live_outs[arm]
        ni = int(out["nan_inf_count"])
        me = float(out["min_eig_lambda"])
        if ni != 0 or not (me > 0.0):
            violations.append(f"Law7 live T=2048 {arm}: nan_inf={ni}, min_eig_lambda={me}")
        live_spd[arm] = {
            "nan_inf_count": ni,
            "min_eig_lambda": me,
            "cond_lambda_mean": float(out["cond_lambda_mean"]),
            "cond_lambda_max": float(out["cond_lambda_max"]),
        }

    # Check seed_209_ext_smoke.json
    ext_spd_bad: list[str] = []
    lh = ext_smoke["stage_1_16_4_long_horizon"]
    for t_s, td in lh["audit_2A_stream_length"].items():
        for arm, ad in td["diagnostics"].items():
            if int(ad["nan_inf_count"]) != 0 or not (float(ad["min_eig_lambda"]) > 0.0):
                ext_spd_bad.append(f"2A_T{t_s}.{arm}: nan={ad['nan_inf_count']} min_eig={ad['min_eig_lambda']}")
    for h_s, hd in lh["audit_2B_transitive_hops"].items():
        for arm, ad in hd["diagnostics"].items():
            if int(ad["nan_inf_count"]) != 0 or not (float(ad["min_eig_lambda"]) > 0.0):
                ext_spd_bad.append(f"2B_H{h_s}.{arm}: nan={ad['nan_inf_count']} min_eig={ad['min_eig_lambda']}")
    for arm, ad in ext_smoke["stage_1_16_3_s5"]["spd_stats_s5_b3"].items():
        if int(ad["nan_inf_count"]) != 0 or not (float(ad["min_eig_lambda"]) > 0.0):
            ext_spd_bad.append(f"S5_B3.{arm}: nan={ad['nan_inf_count']} min_eig={ad['min_eig_lambda']}")
    violations.extend(ext_spd_bad)

    return {"passed": len(violations) == 0, "violations": violations, "live_t2048_spd": live_spd}


# ==============================================================================
# LAW 8: Active-Parameter & FFN Parity Law
# ==============================================================================
def check_law8_param_parity(models: dict[str, nn.Module], dn: nn.Module, tf: nn.Module, gates: dict[str, Any]) -> dict[str, Any]:
    violations: list[str] = []
    band = tuple(int(x) for x in gates["param_band_non_emb"])
    min_ff = int(gates["min_d_ff"])
    min_kv = int(gates["min_d_ff_kv"])
    parity: dict[str, Any] = {}

    all_mods: list[tuple[str, nn.Module]] = [(a, models[a]) for a in ARMS_1_16] + [("GatedDeltaNet-Fair", dn), ("CausalTF-RoPE-Fair", tf)]
    for name, mod in all_mods:
        try:
            bd = assert_model_parity(mod, name, band, min_ff, min_kv)
        except AssertionError as exc:
            violations.append(f"Law8 {name}: {exc}")
            bd = active_non_emb_params(mod)

        # Independent parameter & FFN/pos_emb verification without relying solely on helper
        ind_total = sum(p.numel() for p in mod.parameters())
        ind_non_emb = sum(
            p.numel() for pn, p in mod.named_parameters()
            if pn not in ("emb.weight", "train_entity_bank.weight")
            and not pn.endswith(".emb.weight")
            and not pn.endswith(".train_entity_bank.weight")
        )
        if ind_non_emb != bd["non_emb"] or not (band[0] <= ind_non_emb <= band[1]):
            violations.append(f"Law8 {name}: independent non_emb={ind_non_emb} mismatch/outside {band}")

        # Verify G4/G6 QKV & G2/G5/G6 mode parameters are explicitly counted in non_emb
        pnames = {pn for pn, _ in mod.named_parameters()}
        if name in ("G4", "G6"):
            for req in ("w_xattn_q.weight", "w_xattn_k.weight", "w_xattn_v.weight", "gamma_attn"):
                if req not in pnames:
                    violations.append(f"Law8 {name}: missing {req}")
        if name in ("G2", "G5", "G6"):
            for req in ("mode_anchors", "C_m", "P_km", "w_cluster.weight", "w_cluster.bias"):
                if req not in pnames:
                    violations.append(f"Law8 {name}: missing {req}")

        parity[name] = {**bd, "ind_total": ind_total, "ind_non_emb": ind_non_emb}
    return {"passed": len(violations) == 0, "violations": violations, "parity": parity}


# ==============================================================================
# LAW 9: Baseline SHA-256 Purity Law
# ==============================================================================
def check_law9_baseline_sha256() -> dict[str, Any]:
    manifest = json.loads(MANIFEST_PATH.read_text())
    violations: list[str] = []
    checked = 0
    for entry in manifest["files"]:
        p = Path(entry["path"])
        checked += 1
        if not p.exists():
            violations.append(f"Missing baseline file: {p}")
            continue
        actual_sha = hashlib.sha256(p.read_bytes()).hexdigest()
        if actual_sha != entry["sha256"]:
            violations.append(f"Modified baseline file: {p} (expected {entry['sha256']}, got {actual_sha})")
    return {
        "passed": len(violations) == 0 and checked == 73,
        "violations": violations,
        "checked_files": checked,
        "expected_files": len(manifest["files"]),
    }


# ==============================================================================
# LAW 10: Bayes-Oracle Dominance & 0p Floor Exactness Law
# ==============================================================================
def check_law10_bayes_dominance(core_smoke: dict[str, Any], ext_smoke: dict[str, Any]) -> dict[str, Any]:
    violations: list[str] = []
    min_margin = float("inf")

    # 1.16:1
    bayes_sl = core_smoke["baselines_ref"]["Bayes-Oracle"]["slices"]
    floors = {k: core_smoke["baselines_ref"][k]["slices"] for k in ("0p-Majority", "0p-ActionMarginal")}
    for sk, subd in bayes_sl.items():
        for sl_name, bd in subd.items():
            if not (isinstance(bd, dict) and "acc" in bd):
                continue
            b_acc = float(bd["acc"])
            for an, ad in core_smoke["stage_1_16_1"].items():
                a_acc = float(ad["test_slices"][sk][sl_name]["acc"])
                min_margin = min(min_margin, b_acc - a_acc)
                if b_acc < a_acc - 1e-3:
                    violations.append(f"1.16:1 {sk}.{sl_name}: Bayes={b_acc:.4f} < {an}={a_acc:.4f}")
            for fn, fd in floors.items():
                f_acc = float(fd[sk][sl_name]["acc"])
                min_margin = min(min_margin, b_acc - f_acc)
                if b_acc < f_acc - 1e-3:
                    violations.append(f"1.16:1 {sk}.{sl_name}: Bayes={b_acc:.4f} < {fn}={f_acc:.4f}")

    # 1.16:2
    for l_sil, row in core_smoke["stage_1_16_2"]["l_silent_sweep"].items():
        b_acc = float(row["Bayes-Oracle"])
        for k, v in row.items():
            if k != "Bayes-Oracle":
                min_margin = min(min_margin, b_acc - float(v))
                if b_acc < float(v) - 1e-3:
                    violations.append(f"1.16:2 L={l_sil}: Bayes={b_acc:.4f} < {k}={float(v):.4f}")

    # 1.16:3 S5
    s5_test = ext_smoke["stage_1_16_3_s5"]["test"]
    for b_str, b_dict in s5_test.items():
        b_acc = float(b_dict["Bayes-Oracle"]["all"]["acc"])
        for k, v in b_dict.items():
            if k != "Bayes-Oracle":
                a_acc = float(v["all"]["acc"])
                min_margin = min(min_margin, b_acc - a_acc)
                if b_acc < a_acc - 1e-3:
                    violations.append(f"1.16:3 S5@B={b_str}: Bayes={b_acc:.4f} < {k}={a_acc:.4f}")

    # 1.16:4 2A & 2B
    lh = ext_smoke["stage_1_16_4_long_horizon"]
    for t_s, td in lh["audit_2A_stream_length"].items():
        for mk in ("all_acc", "final_quarter_acc"):
            b_v = float(td["arms"]["Bayes-Oracle"][mk])
            for k, v in td["arms"].items():
                if k != "Bayes-Oracle":
                    min_margin = min(min_margin, b_v - float(v[mk]))
                    if b_v < float(v[mk]) - 1e-3:
                        violations.append(f"1.16:4 2A_T{t_s}.{mk}: Bayes={b_v:.4f} < {k}={float(v[mk]):.4f}")
    for h_s, hd in lh["audit_2B_transitive_hops"].items():
        for mk in ("all_acc", "core_acc", "ctx_acc"):
            b_v = float(hd["arms"]["Bayes-Oracle"][mk])
            for k, v in hd["arms"].items():
                if k != "Bayes-Oracle":
                    min_margin = min(min_margin, b_v - float(v[mk]))
                    if b_v < float(v[mk]) - 1e-3:
                        violations.append(f"1.16:4 2B_H{h_s}.{mk}: Bayes={b_v:.4f} < {k}={float(v[mk]):.4f}")

    return {"passed": len(violations) == 0, "violations": violations, "min_margin": float(min_margin)}


# ==============================================================================
# LAW 11: Val-Only Selection, Gates Integrity & Scramble Law
# ==============================================================================
def check_law11_val_selection_and_scramble(
    models: dict[str, nn.Module],
    qouts: dict[str, dict[str, Any]],
    gates: dict[str, Any],
    core_smoke: dict[str, Any],
    ext_smoke: dict[str, Any],
    dev: torch.device,
) -> dict[str, Any]:
    violations: list[str] = []

    # 11a. AST verify g_star selection strictly uses val_composite / val_composite_mean
    for fname, fn_name, expected_key in (
        ("pool_jobs.py", "aggregate_and_judge", "val_composite_mean"),
        ("runner_1_16_1_2.py", "run_seed_1_16_core", "val_composite"),
    ):
        tree = ast.parse((PKG_DIR / fname).read_text(), filename=fname)
        found_gstar = False
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == fn_name:
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Assign) and len(sub.targets) == 1 and isinstance(sub.targets[0], ast.Name) and sub.targets[0].id == "g_star":
                        found_gstar = True
                        rhs_src = ast.unparse(sub.value)
                        if expected_key not in rhs_src or "test_composite" in rhs_src:
                            violations.append(f"Law11 AST {fname}:{sub.lineno}: g_star uses `{rhs_src}`")
        if not found_gstar:
            violations.append(f"Law11 AST {fname}: missing g_star assignment in {fn_name}")

    # 11b. gates.json & smoke JSON numeric/flag consistency
    required_gates = {
        "stage": "v1_16_core",
        "seeds": [51, 52, 53, 54, 55, 56, 57, 58, 59, 60],
        "repeat_seed": 51,
        "blind_seed": 8,
        "smoke_seed": 209,
        "param_band_non_emb": [83600, 92400],
        "public_beat_claim": False,
        "is_general_model": False,
        "future_peek_max": 0.0,
        "y_test_scramble_gap_exact": 0.0,
        "repeat_tol": 0.0,
        "o1_byte_diff_exact": 0,
    }
    for k, exp_v in required_gates.items():
        if gates.get(k) != exp_v:
            violations.append(f"Law11 gates.json mismatch {k}: {gates.get(k)} != {exp_v}")
    for k, v in gates.items():
        if isinstance(v, (int, float)) and not isinstance(v, bool) and not math.isfinite(float(v)):
            violations.append(f"Law11 gates.json non-finite numeric {k}={v}")

    for tag, doc in (("core_smoke", core_smoke), ("ext_smoke", ext_smoke)):
        if doc.get("public_beat_claim") is not False:
            violations.append(f"Law11 {tag}: public_beat_claim={doc.get('public_beat_claim')} != False")
        if doc.get("is_general_model") is not False:
            violations.append(f"Law11 {tag}: is_general_model={doc.get('is_general_model')} != False")

    # 11c. Live y_test_scramble_gap == 0.0 (repeated deterministic + target-scrambled split check)
    suite = build_stress_suite(209)
    rng_sc = np.random.default_rng(209 + 9991)
    scramble_max = 0.0
    for arm in ARMS_1_16:
        m = models[arm]
        for sk in ("S1", "S2", "S3", "S4"):
            sp = suite[sk]["test"]
            inp_ref = prepare_stress_inputs(sp, dev)
            l_ref = run_o1_cabinet_1_16(m, inp_ref["stream_tokens"][:32], inp_ref["reset_mask"][:32], qouts[arm], arm, gates, check_spd_steps=False)["logits"]

            orig_tg = sp.targets.copy()
            sp.targets = rng_sc.permutation(orig_tg.reshape(-1)).reshape(orig_tg.shape)
            inp_sc = prepare_stress_inputs(sp, dev)
            l_sc = run_o1_cabinet_1_16(m, inp_sc["stream_tokens"][:32], inp_sc["reset_mask"][:32], qouts[arm], arm, gates, check_spd_steps=False)["logits"]
            sp.targets = orig_tg
            scramble_max = max(scramble_max, float(np.max(np.abs(l_ref - l_sc))))

    if scramble_max != 0.0:
        violations.append(f"Law11 live y_test_scramble_gap={scramble_max} != 0.0")

    return {
        "passed": len(violations) == 0,
        "violations": violations,
        "live_y_test_scramble_gap": scramble_max,
    }


def main() -> None:
    configure_determinism(209)
    dev = set_device("cuda:0" if torch.cuda.is_available() else "cpu")
    gates = json.loads((PKG_DIR / "gates.json").read_text())
    core_smoke = json.loads(CORE_SMOKE_PATH.read_text())
    ext_smoke = json.loads(EXT_SMOKE_PATH.read_text())

    models, qouts, dn, tf = _load_all_models(gates, dev)

    print("[Pre-Pool] Running Law 1...", flush=True)
    l1 = check_law1_identical_inputs(models, qouts, dn, tf, gates, dev)
    t2048_live_outs = l1.pop("_t2048_live_outs")
    print(f"[Pre-Pool] Law 1 done: passed={l1['passed']}", flush=True)

    results = {"law1_identical_inputs": l1}
    checks = [
        ("law2_zero_oracle_ast", lambda: check_law2_zero_oracle_ast()),
        ("law3_no_stubbornness_clamp", lambda: check_law3_no_stubbornness_clamp(models, gates, dev)),
        ("law4_one_way_dag_xattn", lambda: check_law4_one_way_dag_xattn(models, qouts, gates, dev)),
        ("law5_o1_byte_invariance", lambda: check_law5_o1_bytes(models, qouts, gates, dev, t2048_live_outs)),
        ("law6_endomorphic_and_future_peek", lambda: check_law6_endomorphic_and_future_peek(models, qouts, gates, dev)),
        ("law7_t2048_spd_stability", lambda: check_law7_t2048_spd(ext_smoke, t2048_live_outs)),
        ("law8_param_and_ffn_parity", lambda: check_law8_param_parity(models, dn, tf, gates)),
        ("law9_baseline_sha256_purity", lambda: check_law9_baseline_sha256()),
        ("law10_bayes_oracle_dominance", lambda: check_law10_bayes_dominance(core_smoke, ext_smoke)),
        ("law11_val_selection_and_scramble", lambda: check_law11_val_selection_and_scramble(models, qouts, gates, core_smoke, ext_smoke, dev)),
    ]
    for name, fn in checks:
        print(f"[Pre-Pool] Running {name}...", flush=True)
        res_i = fn()
        results[name] = res_i
        print(f"[Pre-Pool] {name} done: passed={res_i['passed']}", flush=True)

    all_violations: list[str] = []
    for k, v in results.items():
        all_violations.extend(f"[{k}] {err}" for err in v["violations"])

    report = {
        "stage": "v1_16_core_prepool_gatekeeper",
        "device": str(dev),
        "violations_count": len(all_violations),
        "verdict": "PASS" if len(all_violations) == 0 else "FAIL",
        "all_violations": all_violations,
        "laws": results,
    }
    OUT_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON_PATH.write_text(json.dumps(report, indent=2) + "\n")

    print(f"[Worker V Pre-Pool 1.16.1] verdict={report['verdict']} violations={report['violations_count']}")
    for k, v in results.items():
        print(f"  - {k}: {'PASS' if v['passed'] else 'FAIL'} (violations={len(v['violations'])})")
    if all_violations:
        for err in all_violations:
            print("  VIOLATION:", err)
        sys.exit(1)
    sys.exit(0)


if __name__ == "__main__":
    main()
