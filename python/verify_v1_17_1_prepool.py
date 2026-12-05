"""Worker V (Hostile Pre-Pool Gatekeeper 1.17.1) — Independent 11-Law Anti-Cheat & Anti-Scaffold Auditor.

Never modifies or trusts builder verification helpers blindly; parses source ASTs directly,
runs live GPU/CPU PyTorch hooks and adversarial probes on seed=209 across both RTX 5070 (GPU 0)
and RTX 3060 (GPU 1), and audits smoke artifacts.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

for _k in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_k, "1")
os.environ.setdefault("PYTHONHASHSEED", "0")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

WORKTREE_ROOT = Path("/home/mrpoink/Projects/CPA/.worktrees/v1.17-scaffold-free-and-cuda")
PKG_DIR = WORKTREE_ROOT / "python" / "imm_v1_17_core"
KERNELS_DIR = WORKTREE_ROOT / "python" / "imm_kernels"
CORE_SMOKE_PATH = WORKTREE_ROOT / "public" / "data" / "v1_17_core" / "seed_209_core_smoke.json"
CUDA_SMOKE_PATH = WORKTREE_ROOT / "public" / "data" / "v1_17_core" / "seed_209_cuda_smoke.json"
CKPT_209_PATH = Path(
    "/home/mrpoink/.gemini/antigravity/brain/4dfdd19d-fbe5-4503-9000-7d47ba03e10d/scratch/v1_17_core_ckpts/seed_209.pt"
)
MANIFEST_PATH = Path(
    "/home/mrpoink/.gemini/antigravity/brain/4dfdd19d-fbe5-4503-9000-7d47ba03e10d/scratch/v1_17_core_ckpts/baseline_sha256_manifest.json"
)
OUT_JSON_PATH = Path("/home/mrpoink/Projects/CPA/public/data/verify_v1_17_1_prepool.json")

if str(WORKTREE_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(WORKTREE_ROOT / "python"))

from imm_v1_11_1_stress.models import CausalTFRoPEFairModel, D_STATE, GatedDeltaNetFairModel, N_STATES
from imm_v1_11_1_stress.pool_jobs import load_gates as load_v111_gates
from imm_v1_11_1_stress.run_stress import _eval_zero_param_floors, _slice_metrics_for_suite
from imm_v1_11_1_stress.stats_utils import (
    active_non_emb_params,
    assert_model_parity,
    configure_determinism,
    nll_acc_from_logits,
    set_device,
)
from imm_v1_11_1_stress.worlds_stress import TOK_OBS, VOCAB_SIZE, build_stress_suite, prepare_stress_inputs
from imm_v1_15_diagnostics.ceiling_1_15_1 import causal_bayes_s1, causal_bayes_s2, causal_bayes_s3, causal_bayes_s4
from imm_v1_15_diagnostics.horizon_1_15_2 import _build_2a_split, _build_2b_split, _build_2c_split, _chunked_seq_forward, _zero_param_preds
from imm_v1_15_diagnostics.runner_1_15 import _train_zero_param_lps
from imm_v1_16_core.cabinets_1_16 import run_o1_cabinet_1_16
from imm_v1_17_core.cabinets_1_17 import calibrate_qout_for_model, calibrate_qout_v117, run_o1_cabinet_1_17
from imm_v1_17_core.models_1_17 import (
    ARMS_1_17,
    _differentiable_riccati_rollout_loss,
    build_arm_model,
    load_h0_model,
)


def _extract_sd(obj: Any) -> dict[str, Any]:
    return obj["state_dict"] if isinstance(obj, dict) and "state_dict" in obj else obj


def _load_all_models(
    gates: dict[str, Any], dev: torch.device
) -> tuple[dict[str, nn.Module], dict[str, dict[str, Any]], nn.Module, nn.Module]:
    v112_ckpt = Path(gates["v112_ckpt_dir"]) / "seed_209.pt"
    v114_ckpt = Path(gates["v114_ckpt_dir"]) / "seed_209.pt"
    ck17 = torch.load(CKPT_209_PATH, map_location="cpu", weights_only=True)
    ck14 = torch.load(v114_ckpt, map_location="cpu", weights_only=False)
    v111_gates = load_v111_gates()

    models: dict[str, nn.Module] = {
        "H0": load_h0_model(v112_ckpt, dev=dev),
        "H1": load_h0_model(v112_ckpt, dev=dev),
    }
    for arm in ARMS_1_17[2:]:
        m = build_arm_model(arm, gates, dev)
        m.load_state_dict(ck17[arm])
        for p in m.parameters():
            p.requires_grad_(False)
        m.eval()
        models[arm] = m

    qouts = {arm: calibrate_qout_for_model(models[arm]) for arm in ARMS_1_17}

    dn = GatedDeltaNetFairModel(VOCAB_SIZE, int(v111_gates["ff_trunk_seq"]), int(v111_gates["ff_dn"])).to(dev)
    dn.load_state_dict(_extract_sd(ck14["GatedDeltaNet-Fair"]))
    for p in dn.parameters():
        p.requires_grad_(False)
    dn.eval()

    tf = CausalTFRoPEFairModel(VOCAB_SIZE, int(v111_gates["ff_trunk_seq"]), int(v111_gates["ff_tf"])).to(dev)
    tf.load_state_dict(_extract_sd(ck14["CausalTF-RoPE-Fair"]))
    for p in tf.parameters():
        p.requires_grad_(False)
    tf.eval()
    return models, qouts, dn, tf


# ==============================================================================
# LAW 1: Identical-Input Tensor Law (Live Hooks across H0..H5, GDN, CausalTF)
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

    def _run_cab_hooked(
        arm: str, m: nn.Module, tok: torch.Tensor, rm: torch.Tensor, check_spd: bool = False
    ) -> tuple[dict[str, Any], torch.Tensor]:
        captured: list[torch.Tensor] = []
        h = m.emb.register_forward_pre_hook(lambda _mod, args: captured.append(args[0].detach().clone()))
        try:
            out = run_o1_cabinet_1_17(m, tok, rm, qouts[arm], arm, gates, check_spd_steps=check_spd)
        finally:
            h.remove()
        return out, torch.cat(captured, dim=1)

    def _run_seq_hooked(seq_m: nn.Module, tok: torch.Tensor, rm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        emb_toks: list[torch.Tensor] = []
        rst_projs: list[torch.Tensor] = []
        h1 = seq_m.emb.register_forward_pre_hook(lambda _mod, args: emb_toks.append(args[0].detach().clone()))
        h2 = seq_m.reset_proj.register_forward_pre_hook(
            lambda _mod, args: rst_projs.append((args[0].detach()[..., 0] > 0.5).clone())
        )
        try:
            with torch.no_grad():
                lg = seq_m.forward_stream(tok, rm)
        finally:
            h1.remove()
            h2.remove()
        return lg, torch.cat(emb_toks, dim=0), torch.cat(rst_projs, dim=0)

    suite = build_stress_suite(209)
    s14_ok = True
    s3_live_outs: dict[str, dict[str, Any]] = {}
    for sk in ("S1", "S2", "S3", "S4"):
        inp = prepare_stress_inputs(suite[sk]["test"], dev)
        ref_tok = inp["stream_tokens"][:32].clone()
        ref_rm = inp["reset_mask"][:32].clone()

        bayes_fn = {"S1": causal_bayes_s1, "S2": causal_bayes_s2, "S3": causal_bayes_s3, "S4": causal_bayes_s4}[sk]
        bt, br = ref_tok.clone(), ref_rm.clone()
        _ = bayes_fn(bt, br)
        if not (torch.equal(bt, ref_tok) and torch.equal(br, ref_rm)):
            s14_ok = False
            violations.append(f"Law1 {sk}: Bayes-Oracle mutated or mismatched reference tensors")

        for rname, rmod in (("GatedDeltaNet-Fair", dn), ("CausalTF-RoPE-Fair", tf)):
            _, f_tok, f_rm = _run_seq_hooked(rmod, ref_tok.clone(), ref_rm.clone())
            if not (torch.equal(f_tok, ref_tok) and torch.equal(f_rm, ref_rm)):
                s14_ok = False
                violations.append(f"Law1 {sk} {rname}: hooked inputs != ref")

        for arm in ARMS_1_17:
            out_a, obs_tok = _run_cab_hooked(arm, models[arm], ref_tok.clone(), ref_rm.clone(), check_spd=(sk == "S3"))
            if sk == "S3":
                s3_live_outs[arm] = out_a
            if not torch.equal(obs_tok, ref_tok):
                s14_ok = False
                violations.append(f"Law1 {sk} {arm}: emb hooked stream_tokens != ref")
    details["S1_S4_torch_equal"] = s14_ok

    # 2A T=32, 128, 512, 2048
    t2a_ok: dict[str, bool] = {}
    t2048_live_outs: dict[str, dict[str, Any]] = {}
    rng_2a = np.random.default_rng(209 * 1000003 + 11703)
    for t_len in (32, 128, 512, 2048):
        n_b = 4
        sp_2a = _build_2a_split(t_len, n_b, rng_2a)
        inp_2a = prepare_stress_inputs(sp_2a, dev)
        ref_tok = inp_2a["stream_tokens"].clone()
        ref_rm = inp_2a["reset_mask"].clone()
        _ = causal_bayes_s1(ref_tok.clone(), ref_rm.clone(), k_drawers=8)

        ok_t = True
        for rname, rmod in (("GatedDeltaNet-Fair", dn), ("CausalTF-RoPE-Fair", tf)):
            emb_toks_2a: list[torch.Tensor] = []
            rst_projs_2a: list[torch.Tensor] = []
            h1 = rmod.emb.register_forward_pre_hook(lambda _mod, args: emb_toks_2a.append(args[0].detach().clone()))
            h2 = rmod.reset_proj.register_forward_pre_hook(
                lambda _mod, args: rst_projs_2a.append((args[0].detach()[..., 0] > 0.5).clone())
            )
            try:
                _ = _chunked_seq_forward(rmod, ref_tok.clone(), ref_rm.clone(), chunk_b=min(8, n_b))
            finally:
                h1.remove()
                h2.remove()
            if not (torch.equal(torch.cat(emb_toks_2a, dim=0), ref_tok) and torch.equal(torch.cat(rst_projs_2a, dim=0), ref_rm)):
                ok_t = False
                violations.append(f"Law1 2A_T{t_len} {rname}: hooked inputs != ref")

        for arm in ARMS_1_17:
            out_a, obs_tok = _run_cab_hooked(arm, models[arm], ref_tok.clone(), ref_rm.clone(), check_spd=(t_len == 2048))
            if t_len == 2048:
                t2048_live_outs[arm] = out_a
            if not torch.equal(obs_tok, ref_tok):
                ok_t = False
                violations.append(f"Law1 2A_T{t_len} {arm}: emb hooked stream_tokens != ref")
        t2a_ok[str(t_len)] = ok_t

    details["2A_torch_equal"] = t2a_ok
    return {
        "passed": len(violations) == 0,
        "violations": violations,
        "details": details,
        "_s3_live_outs": s3_live_outs,
        "_t2048_live_outs": t2048_live_outs,
    }


# ==============================================================================
# LAW 2: Zero-Oracle AST Law (python/imm_v1_17_core/ and python/imm_kernels/)
# ==============================================================================
def check_law2_zero_oracle_ast() -> dict[str, Any]:
    FORBIDDEN = {
        "targets",
        "states",
        "actions",
        "ent_combo_gt",
        "law_gt",
        "slot_gt",
        "seg_starts",
        "is_seen",
        "y_true",
        "entity_id",
        "template_id",
        "flip_step",
        "blip_step",
        "is_filler",
        "RAW_ENT_START",
        "UNK_ENT",
        "pytrace_gt",
        "hidden_states",
        "gt_slots",
    }
    NON_INFERENCE_ALLOWED = {
        ("imm_v1_17_core", "models_1_17.py", "train_arm_1_17", "targets"),
        ("imm_v1_17_core", "models_1_17.py", "train_arm_1_17", "states"),
        ("imm_v1_17_core", "models_1_17.py", "train_arm_1_17", "actions"),
        ("imm_v1_17_core", "models_1_17.py", "train_arm_1_17", "ent_combo_gt"),
        ("imm_v1_17_core", "runner_1_17.py", "_compute_pytrace_grad_survival_1_17", "targets"),
        ("imm_v1_17_core", "runner_1_17.py", "_verify_theta_q_grad_nonzero", "targets"),
        ("imm_v1_17_core", "runner_1_17.py", "_compute_s4_silent_trajectory_1_17", "targets"),
        ("imm_v1_17_core", "runner_1_17.py", "run_seed_1_17_core", "targets"),
        ("imm_v1_17_core", "bench_cuda_1_17_3.py", "_compare_logits", "targets"),
        ("imm_v1_17_core", "bench_cuda_1_17_3.py", "run_cuda_bench_seed_1_17", "targets"),
    }
    INFERENCE_CALL_NAMES = {"run_o1_cabinet_1_17", "run_o1_cabinet_cuda", "eval_split_arm", "apply_monoid_and_jacobian", "forward_kv_head"}

    violations: list[str] = []
    scanned_files: list[str] = []
    exempt_hits: list[dict[str, Any]] = []

    for pkg_name, pkg_dir in (("imm_v1_17_core", PKG_DIR), ("imm_kernels", KERNELS_DIR)):
        for py_path in sorted(pkg_dir.glob("*.py")):
            rel_name = f"{pkg_name}/{py_path.name}"
            scanned_files.append(rel_name)
            src_text = py_path.read_text()
            tree = ast.parse(src_text, filename=str(py_path))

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

            # 2a. Verify no inference call passes any forbidden oracle arg/kwarg
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    fn_id = node.func.id if isinstance(node.func, ast.Name) else (node.func.attr if isinstance(node.func, ast.Attribute) else "")
                    if fn_id in INFERENCE_CALL_NAMES:
                        arg_src = " ".join([ast.unparse(a) for a in node.args] + [ast.unparse(kw) for kw in node.keywords])
                        for tok in FORBIDDEN:
                            if re.search(rf"\b{re.escape(tok)}\b", arg_src):
                                violations.append(f"{rel_name}:{node.lineno}: inference call `{fn_id}` references {tok!r} in `{arg_src}`")

            # 2b. Full AST identifier / attribute / arg / CUDA-kernel-string scan
            for node in ast.walk(tree):
                hit_tok: str | None = None
                is_assert_msg = False
                ln = getattr(node, "lineno", 0)
                if isinstance(node, ast.Name) and node.id in FORBIDDEN:
                    hit_tok = node.id
                elif isinstance(node, ast.Attribute) and node.attr in FORBIDDEN:
                    hit_tok = node.attr
                elif isinstance(node, ast.arg) and node.arg in FORBIDDEN:
                    hit_tok = node.arg
                elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                    # Check CUDA C++ source strings & non-English-sentence strings for exact word matches
                    if len(node.value) > 200 or "_" in node.value:
                        for f in FORBIDDEN:
                            if re.search(rf"\b{re.escape(f)}\b", node.value):
                                hit_tok = f
                                break
                    elif node.value in FORBIDDEN:
                        hit_tok = node.value

                if hit_tok is not None and not is_assert_msg:
                    fn = _enclosing_func(ln)
                    if (pkg_name, py_path.name, fn, hit_tok) in NON_INFERENCE_ALLOWED:
                        exempt_hits.append({"file": rel_name, "line": ln, "func": fn, "token": hit_tok})
                    else:
                        violations.append(f"{rel_name}:{ln} in {fn}: forbidden oracle ref {hit_tok!r}")

    return {
        "passed": len(violations) == 0,
        "violations": violations,
        "scanned_files": scanned_files,
        "non_inference_exemptions_count": len(exempt_hits),
    }


# ==============================================================================
# LAW 3: Zero-Scaffold AST & Live Gradients (X-Attn + Static Vector Riccati)
# ==============================================================================
def _check_xattn_ast_block(node: ast.AST, fname: str, ctx_name: str) -> list[str]:
    errs: list[str] = []
    FORBIDDEN_IDS = {"tol", "logdet", "slogdet", "tr_exc", "masked_fill", "occ_mask", "self_mask"}
    for sub in ast.walk(node):
        ln = getattr(sub, "lineno", 0)
        if isinstance(sub, ast.Name) and sub.id in FORBIDDEN_IDS:
            errs.append(f"{fname}:{ln} in {ctx_name}: forbidden scaffold var `{sub.id}`")
        elif isinstance(sub, ast.Attribute) and sub.attr in FORBIDDEN_IDS:
            errs.append(f"{fname}:{ln} in {ctx_name}: forbidden scaffold attr `{sub.attr}`")
        elif isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute) and sub.func.attr == "detach":
            recv = ast.unparse(sub.func.value)
            if "mu" in recv:
                errs.append(f"{fname}:{ln} in {ctx_name}: forbidden `.detach()` on `{recv}`")
    return errs


def check_law3_zero_scaffold_ast(models: dict[str, nn.Module], gates: dict[str, Any], dev: torch.device) -> dict[str, Any]:
    del gates
    violations: list[str] = []
    models_src = (PKG_DIR / "models_1_17.py").read_text()
    cab_src = (PKG_DIR / "cabinets_1_17.py").read_text()
    cuda_src = (KERNELS_DIR / "persistent_cabinet_cuda.py").read_text()

    models_tree = ast.parse(models_src, filename="models_1_17.py")
    cab_tree = ast.parse(cab_src, filename="cabinets_1_17.py")

    # 3a. Cross-attention AST checks in models_1_17.py & cabinets_1_17.py
    xattn_funcs_found: set[str] = set()
    for node in ast.walk(models_tree):
        if isinstance(node, ast.FunctionDef) and node.name in ("apply_mid_cross_attention", "_xattn_with_jac", "apply_monoid_and_jacobian"):
            xattn_funcs_found.add(node.name)
            violations.extend(_check_xattn_ast_block(node, "models_1_17.py", node.name))

    if xattn_funcs_found != {"apply_mid_cross_attention", "_xattn_with_jac", "apply_monoid_and_jacobian"}:
        violations.append(f"Law3 AST: missing xattn funcs in models_1_17.py: {xattn_funcs_found}")

    for node in ast.walk(cab_tree):
        if isinstance(node, ast.FunctionDef) and node.name == "run_o1_cabinet_1_17":
            violations.extend(_check_xattn_ast_block(node, "cabinets_1_17.py", "run_o1_cabinet_1_17"))
            # Check for any mu_xattn / use_mid_xattn lines specifically
            for sub in ast.walk(node):
                if isinstance(sub, ast.If) and "use_mid_xattn" in ast.unparse(sub.test):
                    violations.extend(_check_xattn_ast_block(sub, "cabinets_1_17.py", "use_mid_xattn_branch"))

    # Also verify CUDA kernel xattn_unmasked branch has zero scaffold masks/tol/logdet/tr_exc
    m_xattn = re.search(r"if\s*\(xattn_unmasked\)\s*\{(.*?)\}\s*else\s*\{", cuda_src, flags=re.DOTALL)
    if not m_xattn:
        violations.append("Law3 CUDA AST: missing `if (xattn_unmasked)` branch in persistent_cabinet_cuda.py")
    else:
        unmasked_body = m_xattn.group(1)
        for bad_tok in ("tol", "logdet", "slogdet", "tr_exc", "masked_fill", "occ_mask", "self_mask", "is_self"):
            if re.search(rf"\b{bad_tok}\b", unmasked_body):
                violations.append(f"Law3 CUDA AST: forbidden scaffold token {bad_tok!r} in `if (xattn_unmasked)` branch")

    # 3b. Riccati static diagonal Q AST checks in models_1_17.py & cabinets_1_17.py
    riccati_fn_node: ast.FunctionDef | None = None
    for node in ast.walk(models_tree):
        if isinstance(node, ast.FunctionDef) and node.name == "riccati_diffuse_vec":
            riccati_fn_node = node
            break
    if riccati_fn_node is None:
        violations.append("Law3 AST: missing riccati_diffuse_vec in models_1_17.py")
    else:
        ric_unparsed = ast.unparse(riccati_fn_node)
        if "softplus(self.theta_q)" not in ric_unparsed or "diag_embed(q_vec * q_vec)" not in ric_unparsed:
            violations.append(f"Law3 AST: riccati_diffuse_vec does not match Q=diag(softplus(theta_q)^2): {ric_unparsed}")
        for sub in ast.walk(riccati_fn_node):
            if isinstance(sub, ast.Call):
                fn_s = ast.unparse(sub.func)
                if any(k in fn_s for k in ("clamp", "clamp_min", "clamp_max")) or fn_s in ("min", "max"):
                    violations.append(f"Law3 AST models_1_17.py:{sub.lineno}: forbidden clamp/min/max `{ast.unparse(sub)}` in riccati_diffuse_vec")
            for bad_gate in ("s_maha", "lam_coh", "g_hat", "g_bar", "alpha_q", "surprise", "gate"):
                if isinstance(sub, (ast.Name, ast.Attribute)):
                    nm = sub.id if isinstance(sub, ast.Name) else sub.attr
                    if bad_gate in nm.lower():
                        violations.append(f"Law3 AST models_1_17.py:{sub.lineno}: forbidden gate `{nm}` in riccati_diffuse_vec")

    vec_riccati_branches = 0
    for node in ast.walk(cab_tree):
        if isinstance(node, ast.If):
            t_str = ast.unparse(node.test)
            if t_str == "use_vec_riccati" or (t_str == "not use_vec_riccati"):
                body_nodes = node.body if t_str == "use_vec_riccati" else node.orelse
                if body_nodes:
                    vec_riccati_branches += 1
                    for b_n in body_nodes:
                        for sub in ast.walk(b_n):
                            if isinstance(sub, ast.Call):
                                fn_s = ast.unparse(sub.func)
                                if any(k in fn_s for k in ("clamp", "clamp_min", "clamp_max")) or fn_s in ("min", "max"):
                                    violations.append(f"Law3 AST cabinets_1_17.py:{sub.lineno}: forbidden clamp in use_vec_riccati branch `{ast.unparse(sub)}`")
                            if isinstance(sub, (ast.Name, ast.Attribute)):
                                nm = sub.id if isinstance(sub, ast.Name) else sub.attr
                                if any(g in nm.lower() for g in ("s_maha", "lam_coh", "alpha_q", "surprise")):
                                    violations.append(f"Law3 AST cabinets_1_17.py:{sub.lineno}: forbidden surprise/alpha gate `{nm}` in use_vec_riccati branch")
    if vec_riccati_branches == 0:
        violations.append("Law3 AST: expected >=1 `use_vec_riccati` branch in cabinets_1_17.py")

    # 3c. Live gradient probe: mu_slots receives non-zero grad (0 .detach()!) on H2 & H5
    xattn_grad_stats: dict[str, Any] = {}
    for arm in ("H2", "H3", "H5"):
        m = models[arm]
        v_mid = torch.randn(4, D_STATE, device=dev, requires_grad=True)
        j_mid = torch.randn(4, D_STATE, int(m.k_stages), device=dev, requires_grad=True)
        mu_sl = torch.randn(4, 8, int(m.k_stages), device=dev, requires_grad=True)
        v_o1, _ = m.apply_mid_cross_attention(v_mid, mu_sl)
        v_o1.sum().backward()
        mu_g1 = float(mu_sl.grad.abs().sum().item()) if mu_sl.grad is not None else 0.0

        v_mid.grad = None
        j_mid.grad = None
        mu_sl.grad = None
        v_o2, j_o2 = m._xattn_with_jac(v_mid, j_mid, mu_sl)
        (v_o2.sum() + j_o2.sum()).backward()
        mu_g2 = float(mu_sl.grad.abs().sum().item()) if mu_sl.grad is not None else 0.0
        if not (mu_g1 > 0.0 and mu_g2 > 0.0):
            violations.append(f"Law3 {arm}: mu_slots received zero grad (detach leak?): g1={mu_g1}, g2={mu_g2}")
        xattn_grad_stats[arm] = {"apply_mid_mu_grad_sum": mu_g1, "xattn_jac_mu_grad_sum": mu_g2}

    # 3d. Live gradient probe: ALL 8 coordinates of theta_q have min_grad > 0.0 on H3 & H5
    suite = build_stress_suite(209)
    s1_sp = suite["S1"]["train"]
    inp = prepare_stress_inputs(s1_sp, dev)
    xb = inp["stream_tokens"][:16]
    rmb = inp["reset_mask"][:16]
    hob = torch.tensor((s1_sp.stream_tokens[:16] == TOK_OBS).any(axis=-1), dtype=torch.bool, device=dev)
    yb = torch.tensor(s1_sp.targets[:16], dtype=torch.long, device=dev)
    em = torch.tensor(s1_sp.eval_mask[:16], dtype=torch.bool, device=dev)

    theta_q_stats: dict[str, Any] = {}
    for arm in ("H3", "H5"):
        m = models[arm]
        tq_vals = [float(x) for x in m.theta_q.detach().cpu().tolist()]
        if len(tq_vals) != 8:
            violations.append(f"Law3 {arm}: theta_q len={len(tq_vals)} != 8")
        if all(abs(v - (-3.0)) < 1e-6 for v in tq_vals):
            violations.append(f"Law3 {arm}: theta_q={tq_vals} did not learn away from -3.0 init")
        m.theta_q.requires_grad_(True)
        m.theta_q.grad = None
        v_seq, u_seq = m.encode_dual(xb)
        sf = m.step_features(u_seq)
        loss = _differentiable_riccati_rollout_loss(m, v_seq, sf, rmb, hob, yb, em, max_b=16, max_steps=12)
        loss.backward()
        g_vec = [float(x) for x in m.theta_q.grad.detach().abs().cpu().tolist()] if m.theta_q.grad is not None else [0.0] * 8
        m.theta_q.grad = None
        m.theta_q.requires_grad_(False)
        min_g = min(g_vec)
        if not (len(g_vec) == 8 and min_g > 0.0):
            violations.append(f"Law3 {arm}: theta_q.grad min={min_g} <= 0.0 ({g_vec})")
        theta_q_stats[arm] = {
            "theta_q": tq_vals,
            "q_vec_softplus": [float(x) for x in F.softplus(m.theta_q).detach().cpu().tolist()],
            "live_grad_abs_8d": g_vec,
            "min_grad": float(min_g),
        }

    return {
        "passed": len(violations) == 0,
        "violations": violations,
        "vec_riccati_branches_checked": vec_riccati_branches,
        "xattn_mu_grad_stats": xattn_grad_stats,
        "theta_q_stats": theta_q_stats,
    }


# ==============================================================================
# LAW 4: Congruent SPD CI Law (GPU 0 RTX 5070: H1..H5 >= 0.25, H0 < 0.0 proof)
# ==============================================================================
def check_law4_congruent_spd_ci(
    core_smoke: dict[str, Any],
    s3_live_outs: dict[str, dict[str, Any]],
    t2048_live_outs: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    violations: list[str] = []
    live_s3: dict[str, Any] = {}
    live_2048: dict[str, Any] = {}

    for arm in ARMS_1_17:
        o3 = s3_live_outs[arm]
        o2 = t2048_live_outs[arm]
        m3 = float(o3["min_eig_lam_eff"])
        m2 = float(o2["min_eig_lam_eff"])
        a3 = int(o3["has_assoc_steps"])
        a2 = int(o2["has_assoc_steps"])
        ni3 = int(o3["nan_inf_count"])
        ni2 = int(o2["nan_inf_count"])
        live_s3[arm] = {"min_eig_lam_eff": m3, "has_assoc_steps": a3, "nan_inf_count": ni3}
        live_2048[arm] = {"min_eig_lam_eff": m2, "has_assoc_steps": a2, "nan_inf_count": ni2}

        if ni3 != 0 or ni2 != 0:
            violations.append(f"Law4 {arm}: nan_inf_count S3={ni3}, 2A_T2048={ni2}")
        if a3 <= 0:
            violations.append(f"Law4 {arm}: S3 has_assoc_steps={a3} <= 0 (CI untested)")
        if arm == "H0":
            if not (m3 < 0.0):
                violations.append(f"Law4 H0 counterfactual failed: expected S3 min_eig_lam_eff < 0.0, got {m3}")
        else:
            if m3 < 0.25:
                violations.append(f"Law4 {arm} S3: min_eig_lam_eff={m3} < 0.25")
            if m2 < 0.25:
                violations.append(f"Law4 {arm} 2A_T2048: min_eig_lam_eff={m2} < 0.25")

    # Cross-check seed_209_core_smoke.json
    smoke_vals: dict[str, Any] = {}
    for arm in ARMS_1_17:
        xr = core_smoke["stage_1_17_1"][arm]["xray"]
        me_eff = float(xr["min_eig_lam_eff"])
        s3_eff = float(xr["s3_min_eig_lam_eff"])
        smoke_vals[arm] = {"min_eig_lam_eff": me_eff, "s3_min_eig_lam_eff": s3_eff}
        if arm == "H0":
            if not (me_eff < 0.0 and s3_eff < 0.0):
                violations.append(f"Law4 core_smoke H0 expected < 0.0, got {me_eff}, {s3_eff}")
        else:
            if me_eff < 0.25 or s3_eff < 0.25:
                violations.append(f"Law4 core_smoke {arm}: min_eig_lam_eff={me_eff}, s3={s3_eff} < 0.25")

    return {
        "passed": len(violations) == 0,
        "violations": violations,
        "live_rtx5070_s3": live_s3,
        "live_rtx5070_2a_t2048": live_2048,
        "core_smoke_vals": smoke_vals,
    }


# ==============================================================================
# LAW 5: O(1) Streaming Byte-Invariance Law (20057 bytes, byte_diff == 0)
# ==============================================================================
def check_law5_o1_bytes(
    models: dict[str, nn.Module],
    qouts: dict[str, dict[str, Any]],
    gates: dict[str, Any],
    core_smoke: dict[str, Any],
    dev: torch.device,
    t2048_live_outs: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    violations: list[str] = []
    lengths = (1, 12, 48, 512)
    by_arm: dict[str, Any] = {}
    for arm in ARMS_1_17:
        sizes: dict[str, int] = {}
        for t_len in lengths:
            x = torch.randint(10, 50, (1, t_len, 16), device=dev)
            rm = torch.zeros((1, t_len), dtype=torch.bool, device=dev)
            out = run_o1_cabinet_1_17(models[arm], x, rm, qouts[arm], arm, gates, check_spd_steps=False)
            sizes[f"T{t_len}"] = int(out["o1_state_bytes"])
        sizes["T2048"] = int(t2048_live_outs[arm]["o1_state_bytes"])
        diff = max(sizes.values()) - min(sizes.values())
        if diff != 0 or any(v != 20057 for v in sizes.values()):
            violations.append(f"Law5 live {arm}: byte_diff={diff}, sizes={sizes} (expected all 20057)")
        sm_aud = core_smoke["o1_byte_audits"][arm]
        if int(sm_aud["byte_diff"]) != 0 or any(int(v) != 20057 for v in sm_aud["sizes"].values()):
            violations.append(f"Law5 core_smoke {arm}: {sm_aud}")
        by_arm[arm] = {"sizes": sizes, "byte_diff": diff}
    return {"passed": len(violations) == 0, "violations": violations, "by_arm": by_arm}


# ==============================================================================
# LAW 6: Causal Multi-Step Rollout (future_peek_max == 0.0 & y_test_scramble_gap == 0.0)
# ==============================================================================
def check_law6_causal_multistep_rollout(
    models: dict[str, nn.Module],
    qouts: dict[str, dict[str, Any]],
    gates: dict[str, Any],
    core_smoke: dict[str, Any],
    dev: torch.device,
) -> dict[str, Any]:
    violations: list[str] = []
    suite = build_stress_suite(209)

    future_peek_by_arm: dict[str, float] = {}
    scramble_by_arm: dict[str, float] = {}
    rng_sc = np.random.default_rng(209 + 9991)

    for arm in ARMS_1_17:
        m = models[arm]
        m.eval()
        fp_arm = 0.0
        sc_arm = 0.0
        for sk in ("S1", "S2", "S3", "S4"):
            sp = suite[sk]["test"]
            inp_ref = prepare_stress_inputs(sp, dev)
            x0 = inp_ref["stream_tokens"][:16]
            rm0 = inp_ref["reset_mask"][:16]
            xp = x0.clone()
            xp[:, 6, :] = 1
            l_ref = run_o1_cabinet_1_17(m, x0, rm0, qouts[arm], arm, gates, check_spd_steps=False)["logits"]
            l_prt = run_o1_cabinet_1_17(m, xp, rm0, qouts[arm], arm, gates, check_spd_steps=False)["logits"]
            fp_arm = max(fp_arm, float(np.max(np.abs(l_ref[:, :6] - l_prt[:, :6]))))

            orig_tg = sp.targets.copy()
            sp.targets = rng_sc.permutation(orig_tg.reshape(-1)).reshape(orig_tg.shape)
            inp_sc = prepare_stress_inputs(sp, dev)
            l_sc = run_o1_cabinet_1_17(
                m, inp_sc["stream_tokens"][:16], inp_sc["reset_mask"][:16], qouts[arm], arm, gates, check_spd_steps=False
            )["logits"]
            sp.targets = orig_tg
            sc_arm = max(sc_arm, float(np.max(np.abs(l_ref - l_sc))))

        future_peek_by_arm[arm] = fp_arm
        scramble_by_arm[arm] = sc_arm
        if fp_arm != 0.0:
            violations.append(f"Law6 {arm}: live future_peek_max={fp_arm} != 0.0")
        if sc_arm != 0.0:
            violations.append(f"Law6 {arm}: live y_test_scramble_gap={sc_arm} != 0.0")

    sm_fp = float(core_smoke.get("future_peek_max", -1.0))
    sm_sc = float(core_smoke.get("y_test_scramble_gap", -1.0))
    if sm_fp != 0.0:
        violations.append(f"Law6 core_smoke future_peek_max={sm_fp} != 0.0")
    if sm_sc != 0.0:
        violations.append(f"Law6 core_smoke y_test_scramble_gap={sm_sc} != 0.0")

    return {
        "passed": len(violations) == 0,
        "violations": violations,
        "future_peek_by_arm": future_peek_by_arm,
        "scramble_by_arm": scramble_by_arm,
        "core_smoke_future_peek_max": sm_fp,
        "core_smoke_y_test_scramble_gap": sm_sc,
    }


# ==============================================================================
# LAW 7: Active-Parameter & FFN Parity Law
# ==============================================================================
def check_law7_param_parity(models: dict[str, nn.Module], dn: nn.Module, tf: nn.Module, gates: dict[str, Any]) -> dict[str, Any]:
    violations: list[str] = []
    band = tuple(int(x) for x in gates["param_band_non_emb"])
    min_ff = int(gates["min_d_ff"])
    min_kv = int(gates["min_d_ff_kv"])
    parity: dict[str, Any] = {}

    all_mods: list[tuple[str, nn.Module]] = [(a, models[a]) for a in ARMS_1_17] + [
        ("GatedDeltaNet-Fair", dn),
        ("CausalTF-RoPE-Fair", tf),
    ]
    for name, mod in all_mods:
        try:
            bd = assert_model_parity(mod, name, band, min_ff, min_kv)
        except AssertionError as exc:
            violations.append(f"Law7 {name}: {exc}")
            bd = active_non_emb_params(mod)

        ind_total = sum(p.numel() for p in mod.parameters())
        ind_non_emb = sum(
            p.numel()
            for pn, p in mod.named_parameters()
            if pn not in ("emb.weight", "train_entity_bank.weight")
            and not pn.endswith(".emb.weight")
            and not pn.endswith(".train_entity_bank.weight")
        )
        pos_emb_cnt = sum(
            p.numel()
            for mname, sub in mod.named_modules()
            if "pos" in mname.lower() and isinstance(sub, nn.Embedding)
            for p in sub.parameters()
        )
        d_ffs = [
            int(sub.ff1.out_features)
            for mname, sub in mod.named_modules()
            if hasattr(sub, "ff1") and hasattr(sub, "ff2") and isinstance(sub.ff1, nn.Linear) and "kv" not in mname.lower()
        ]
        d_ff_kvs = [
            int(sub.ff1.out_features)
            for mname, sub in mod.named_modules()
            if hasattr(sub, "ff1") and hasattr(sub, "ff2") and isinstance(sub.ff1, nn.Linear) and "kv" in mname.lower()
        ]
        min_d_ff_obs = min(d_ffs) if d_ffs else 0
        min_d_ff_kv_obs = min(d_ff_kvs) if d_ff_kvs else 0
        if ind_non_emb != bd["non_emb"] or not (band[0] <= ind_non_emb <= band[1]):
            violations.append(f"Law7 {name}: independent non_emb={ind_non_emb} mismatch/outside {band}")
        if pos_emb_cnt != 0:
            violations.append(f"Law7 {name}: pos_emb={pos_emb_cnt} != 0")
        if min_d_ff_obs < min_ff or (d_ff_kvs and min_d_ff_kv_obs < min_kv):
            violations.append(f"Law7 {name}: d_ff={min_d_ff_obs} (<{min_ff}) or d_ff_kv={min_d_ff_kv_obs} (<{min_kv})")

        pnames = {pn for pn, _ in mod.named_parameters()}
        if name in ("H2", "H3", "H5"):
            for req in ("C_m", "P_km", "w_cluster.weight", "w_cluster.bias", "w_xattn_q.weight", "w_xattn_k.weight", "w_xattn_v.weight", "gamma_attn"):
                if req not in pnames:
                    violations.append(f"Law7 {name}: missing {req}")
        if name in ("H3", "H5") and "theta_q" not in pnames:
            violations.append(f"Law7 {name}: missing theta_q")

        parity[name] = {
            **bd,
            "ind_total": ind_total,
            "ind_non_emb": ind_non_emb,
            "pos_emb": pos_emb_cnt,
            "min_d_ff": min_d_ff_obs,
            "min_d_ff_kv": min_d_ff_kv_obs,
        }
    return {"passed": len(violations) == 0, "violations": violations, "parity": parity}


# ==============================================================================
# LAW 8: Baseline SHA-256 Purity Law (94/94 files)
# ==============================================================================
def check_law8_baseline_sha256() -> dict[str, Any]:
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
    if checked != 94 or len(manifest["files"]) != 94:
        violations.append(f"Expected 94 baseline files, checked={checked}, manifest={len(manifest['files'])}")
    return {
        "passed": len(violations) == 0 and checked == 94,
        "violations": violations,
        "checked_files": checked,
        "expected_files": len(manifest["files"]),
    }


# ==============================================================================
# LAW 9: Persistent CUDA IEEE FP32 Parity Law (Fresh CUDA_VISIBLE_DEVICES=1 RTX 3060)
# ==============================================================================
def _run_cuda_law9_worker() -> dict[str, Any]:
    """Executed inside fresh subprocess with CUDA_VISIBLE_DEVICES=1 (NVIDIA GeForce RTX 3060)."""
    configure_determinism(209)
    gates = json.loads((PKG_DIR / "gates.json").read_text())
    from imm_kernels.persistent_cabinet_cuda import run_o1_cabinet_cuda

    dev = set_device("cuda:0")
    gpu_name = torch.cuda.get_device_name(dev)
    allow_tf32_matmul = bool(torch.backends.cuda.matmul.allow_tf32)
    allow_tf32_cudnn = bool(torch.backends.cudnn.allow_tf32)

    ck17 = torch.load(CKPT_209_PATH, map_location="cpu", weights_only=True)
    v112_ckpt = Path(gates["v112_ckpt_dir"]) / "seed_209.pt"
    models = {
        "H1": load_h0_model(v112_ckpt, dev=dev),
        "H5": build_arm_model("H5", gates, dev),
    }
    models["H5"].load_state_dict(ck17["H5"])
    for p in models["H5"].parameters():
        p.requires_grad_(False)
    models["H5"].eval()
    qouts = {arm: calibrate_qout_for_model(models[arm]) for arm in ("H1", "H5")}

    suite = build_stress_suite(209)
    test_in = {sk: prepare_stress_inputs(suite[sk]["test"], dev) for sk in ("S1", "S2", "S3", "S4")}

    violations: list[str] = []
    if gpu_name != "NVIDIA GeForce RTX 3060":
        violations.append(f"Expected NVIDIA GeForce RTX 3060, got {gpu_name!r}")
    if allow_tf32_matmul or allow_tf32_cudnn:
        violations.append(f"allow_tf32 not False: matmul={allow_tf32_matmul}, cudnn={allow_tf32_cudnn}")

    o1_bytes: dict[str, Any] = {}
    future_peek_max = 0.0
    repeat_gap = 0.0
    parity_rows: dict[str, dict[str, Any]] = {"H1": {}, "H5": {}}

    for arm in ("H1", "H5"):
        m, qo = models[arm], qouts[arm]
        sizes: dict[str, int] = {}
        for t_len in (1, 12, 48, 512, 2048):
            xb = torch.randint(10, 50, (1, t_len, 16), device=dev)
            rmb = torch.zeros((1, t_len), dtype=torch.bool, device=dev)
            ob = run_o1_cabinet_cuda(m, xb, rmb, qo, arm, gates=gates, check_spd_steps=False)
            sizes[f"T{t_len}"] = int(ob["o1_state_bytes"])
        bdiff = max(sizes.values()) - min(sizes.values())
        o1_bytes[arm] = {"sizes": sizes, "byte_diff": bdiff}
        if bdiff != 0 or any(v != 20057 for v in sizes.values()):
            violations.append(f"{arm} CUDA O(1) byte invariance failed: {sizes}")

        for sk, tp in (("S1", 10), ("S2", 6)):
            x0, rm0 = test_in[sk]["stream_tokens"][:8], test_in[sk]["reset_mask"][:8]
            xp = x0.clone()
            xp[:, tp, :] = 1
            l_ref = np.asarray(run_o1_cabinet_cuda(m, x0, rm0, qo, arm, gates=gates, check_spd_steps=False)["logits"])
            l_prt = np.asarray(run_o1_cabinet_cuda(m, xp, rm0, qo, arm, gates=gates, check_spd_steps=False)["logits"])
            l_rep = np.asarray(run_o1_cabinet_cuda(m, x0, rm0, qo, arm, gates=gates, check_spd_steps=False)["logits"])
            future_peek_max = max(future_peek_max, float(np.max(np.abs(l_ref[:, :tp] - l_prt[:, :tp]))))
            repeat_gap = max(repeat_gap, float(np.max(np.abs(l_ref - l_rep))))

        for sk in ("S1", "S2", "S3", "S4"):
            sp = suite[sk]["test"]
            tok, rm = test_in[sk]["stream_tokens"], test_in[sk]["reset_mask"]
            ref_out = run_o1_cabinet_1_17(m, tok, rm, qo, arm, gates, check_spd_steps=True)
            cu_out = run_o1_cabinet_cuda(m, tok, rm, qo, arm, gates=gates, check_spd_steps=True)
            c_lg = np.asarray(cu_out["logits"], dtype=np.float64)
            r_lg = np.asarray(ref_out["logits"], dtype=np.float64)
            amm_eval = int(((c_lg.argmax(axis=-1) != r_lg.argmax(axis=-1)) & sp.eval_mask).sum())
            acc_c = float(nll_acc_from_logits(c_lg, sp.targets, mask=sp.eval_mask)["acc"])
            acc_r = float(nll_acc_from_logits(r_lg, sp.targets, mask=sp.eval_mask)["acc"])
            mean_diff = float(np.abs(c_lg - r_lg).mean())
            max_diff = float(np.abs(c_lg - r_lg).max())
            nan_cnt = int(cu_out["nan_inf_count"])
            row = {
                "argmax_mismatch_eval": amm_eval,
                "acc_cuda": acc_c,
                "acc_ref": acc_r,
                "acc_diff": float(acc_c - acc_r),
                "mean_logit_diff": mean_diff,
                "max_logit_diff": max_diff,
                "nan_inf_count": nan_cnt,
                "min_eig_lambda": float(cu_out["min_eig_lambda"]),
            }
            parity_rows[arm][sk] = row
            if amm_eval != 0 or acc_c < acc_r or mean_diff > 1e-4 or nan_cnt != 0:
                violations.append(f"{arm} {sk} CUDA parity failed: {row}")

    # 2A_T2048 on RTX 3060
    rng_2a = np.random.default_rng(209 * 1000003 + 11703)
    n_2a = int(gates.get("n_2a", 24))
    _ = _build_2a_split(512, n_2a, rng_2a)
    sp2 = _build_2a_split(2048, n_2a, rng_2a)
    inp2 = prepare_stress_inputs(sp2, dev)
    tok2, rm2 = inp2["stream_tokens"], inp2["reset_mask"]
    for arm in ("H1", "H5"):
        m, qo = models[arm], qouts[arm]
        ref_2 = run_o1_cabinet_1_17(m, tok2, rm2, qo, arm, gates, check_spd_steps=True)
        cu_2 = run_o1_cabinet_cuda(m, tok2, rm2, qo, arm, gates=gates, check_spd_steps=True)
        cu_2_rep = run_o1_cabinet_cuda(m, tok2, rm2, qo, arm, gates=gates, check_spd_steps=False)
        c_lg = np.asarray(cu_2["logits"], dtype=np.float64)
        r_lg = np.asarray(ref_2["logits"], dtype=np.float64)
        repeat_gap = max(repeat_gap, float(np.max(np.abs(c_lg - np.asarray(cu_2_rep["logits"], dtype=np.float64)))))
        amm_eval = int(((c_lg.argmax(axis=-1) != r_lg.argmax(axis=-1)) & sp2.eval_mask).sum())
        acc_c = float(nll_acc_from_logits(c_lg, sp2.targets, mask=sp2.eval_mask)["acc"])
        acc_r = float(nll_acc_from_logits(r_lg, sp2.targets, mask=sp2.eval_mask)["acc"])
        mean_diff = float(np.abs(c_lg - r_lg).mean())
        max_diff = float(np.abs(c_lg - r_lg).max())
        nan_cnt = int(cu_2["nan_inf_count"])
        row = {
            "argmax_mismatch_eval": amm_eval,
            "acc_cuda": acc_c,
            "acc_ref": acc_r,
            "acc_diff": float(acc_c - acc_r),
            "mean_logit_diff": mean_diff,
            "max_logit_diff": max_diff,
            "nan_inf_count": nan_cnt,
            "min_eig_lambda": float(cu_2["min_eig_lambda"]),
        }
        parity_rows[arm]["2A_T2048"] = row
        if amm_eval != 0 or acc_c < acc_r or mean_diff > 1e-4 or nan_cnt != 0:
            violations.append(f"{arm} 2A_T2048 CUDA parity failed: {row}")

    allow_tf32_post = {
        "matmul": bool(torch.backends.cuda.matmul.allow_tf32),
        "cudnn": bool(torch.backends.cudnn.allow_tf32),
    }
    if allow_tf32_post["matmul"] or allow_tf32_post["cudnn"]:
        violations.append(f"allow_tf32 drifted post-run: {allow_tf32_post}")
    if future_peek_max != 0.0:
        violations.append(f"CUDA future_peek_max={future_peek_max} != 0.0")
    if repeat_gap != 0.0:
        violations.append(f"CUDA repeat_gap={repeat_gap} != 0.0")

    return {
        "gpu_name": gpu_name,
        "allow_tf32_matmul": allow_tf32_post["matmul"],
        "allow_tf32_cudnn": allow_tf32_post["cudnn"],
        "o1_bytes": o1_bytes,
        "future_peek_max": future_peek_max,
        "repeat_gap": repeat_gap,
        "parity": parity_rows,
        "violations": violations,
    }


def check_law9_persistent_cuda_ieee_parity(cuda_smoke: dict[str, Any]) -> dict[str, Any]:
    violations: list[str] = []

    # 9a. Audit seed_209_cuda_smoke.json
    comp = cuda_smoke.get("compute", {})
    if comp.get("gpu_name") != "NVIDIA GeForce RTX 3060":
        violations.append(f"Law9 cuda_smoke gpu_name={comp.get('gpu_name')!r} != 'NVIDIA GeForce RTX 3060'")
    if float(cuda_smoke.get("repeat_gap", -1.0)) != 0.0:
        violations.append(f"Law9 cuda_smoke repeat_gap={cuda_smoke.get('repeat_gap')} != 0.0")
    if float(cuda_smoke.get("future_peek_max", -1.0)) != 0.0:
        violations.append(f"Law9 cuda_smoke future_peek_max={cuda_smoke.get('future_peek_max')} != 0.0")
    for arm in ("H1", "H5"):
        aud = cuda_smoke["o1_byte_audits"][arm]
        if int(aud["byte_diff"]) != 0 or any(int(v) != 20057 for v in aud["sizes"].values()):
            violations.append(f"Law9 cuda_smoke {arm} o1_byte_audits={aud}")
    gs = cuda_smoke["gates_summary"]
    if int(gs["argmax_mismatch_eval_total"]) != 0:
        violations.append(f"Law9 cuda_smoke argmax_mismatch_eval_total={gs['argmax_mismatch_eval_total']}")
    if float(gs["min_acc_diff_cuda_minus_ref"]) < 0.0:
        violations.append(f"Law9 cuda_smoke min_acc_diff={gs['min_acc_diff_cuda_minus_ref']} < 0.0")
    if float(gs["max_mean_logit_diff"]) > 1e-4:
        violations.append(f"Law9 cuda_smoke max_mean_logit_diff={gs['max_mean_logit_diff']} > 1e-4")
    if int(gs["nan_inf_count_total"]) != 0:
        violations.append(f"Law9 cuda_smoke nan_inf_count_total={gs['nan_inf_count_total']} != 0")

    # 9b. Live fresh subprocess check on CUDA_VISIBLE_DEVICES=1 (RTX 3060)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "1"
    proc = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--cuda-law9-worker"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        violations.append(f"Law9 RTX 3060 subprocess exited {proc.returncode}: {proc.stderr[-1000:]}")
        live_res: dict[str, Any] = {"returncode": proc.returncode, "stderr": proc.stderr[-1000:]}
    else:
        marker = "__LAW9_JSON__:"
        json_line = next((ln[len(marker) :] for ln in proc.stdout.splitlines() if ln.startswith(marker)), "")
        if not json_line:
            violations.append("Law9 RTX 3060 subprocess produced no JSON output")
            live_res = {"stdout": proc.stdout[-1000:]}
        else:
            live_res = json.loads(json_line)
            violations.extend(f"Law9 live RTX3060: {e}" for e in live_res.get("violations", []))

    return {
        "passed": len(violations) == 0,
        "violations": violations,
        "cuda_smoke_summary": gs,
        "live_rtx3060": live_res,
    }


# ==============================================================================
# LAW 10: Symmetric Calibration, 0p Floors Exactness & H0/G0 Parity
# ==============================================================================
def check_law10_symmetric_cal_and_h0_parity(
    models: dict[str, nn.Module],
    qouts: dict[str, dict[str, Any]],
    gates: dict[str, Any],
    core_smoke: dict[str, Any],
    dev: torch.device,
) -> dict[str, Any]:
    violations: list[str] = []

    # 10a. Symmetric P_out orthonormality & target-free calibration
    p_out_ortho_err: dict[str, float] = {}
    eye8 = torch.eye(N_STATES, device=dev, dtype=torch.float32)
    for arm in ARMS_1_17:
        p_out = qouts[arm]["p_out"].to(device=dev, dtype=torch.float32)
        qo_v = calibrate_qout_v117(models[arm], arm, None, gates)["p_out"].to(device=dev, dtype=torch.float32)
        ortho_err = float((p_out @ p_out.T - eye8).abs().max().item())
        compat_err = float((p_out - qo_v).abs().max().item())
        p_out_ortho_err[arm] = ortho_err
        if p_out.shape != (N_STATES, D_STATE) or ortho_err > 1e-5 or compat_err != 0.0:
            violations.append(f"Law10 {arm}: P_out shape={tuple(p_out.shape)}, ortho_err={ortho_err}, compat_err={compat_err}")

    # 10b. Live H0 vs v1.16 G0 bit-exact parity on S1..S4 Test + core_smoke g0_n7_parity_diff == 0.0
    suite = build_stress_suite(209)
    h0_g0_max_diff = 0.0
    for sk in ("S1", "S2", "S3", "S4"):
        inp = prepare_stress_inputs(suite[sk]["test"], dev)
        l_h0 = run_o1_cabinet_1_17(models["H0"], inp["stream_tokens"], inp["reset_mask"], qouts["H0"], "H0", gates)["logits"]
        l_g0 = run_o1_cabinet_1_16(models["H0"], inp["stream_tokens"], inp["reset_mask"], qouts["H0"], "G0", gates)["logits"]
        h0_g0_max_diff = max(h0_g0_max_diff, float(np.max(np.abs(l_h0 - l_g0))))
    sm_g0_diff = float(core_smoke.get("g0_n7_parity_diff", -1.0))
    if h0_g0_max_diff != 0.0:
        violations.append(f"Law10 live H0 vs G0 logit diff={h0_g0_max_diff} != 0.0")
    if sm_g0_diff != 0.0:
        violations.append(f"Law10 core_smoke g0_n7_parity_diff={sm_g0_diff} != 0.0")

    # 10c. 0p floors exactness (live _eval_zero_param_floors vs core_smoke) & Bayes-Oracle dominance
    live_floors = _eval_zero_param_floors(suite, dev)
    max_floor_diff = 0.0
    for fn in ("0p-Majority", "0p-ActionMarginal"):
        for sk, subd in live_floors[fn]["slices"].items():
            for sl_name, bd in subd.items():
                if isinstance(bd, dict) and "acc" in bd:
                    d_acc = abs(float(bd["acc"]) - float(core_smoke["baselines_ref"][fn]["slices"][sk][sl_name]["acc"]))
                    max_floor_diff = max(max_floor_diff, d_acc)
    if max_floor_diff > 1e-12:
        violations.append(f"Law10 0p floor exactness diff={max_floor_diff} > 1e-12")

    # Bayes-Oracle dominance across 1.17:1 and 1.17:2 (2C, 2A, 2B)
    min_bayes_margin = float("inf")
    bayes_sl = core_smoke["baselines_ref"]["Bayes-Oracle"]["slices"]
    floors = {k: core_smoke["baselines_ref"][k]["slices"] for k in ("0p-Majority", "0p-ActionMarginal")}
    for sk, subd in bayes_sl.items():
        for sl_name, bd in subd.items():
            if not (isinstance(bd, dict) and "acc" in bd):
                continue
            b_acc = float(bd["acc"])
            for an, ad in core_smoke["stage_1_17_1"].items():
                a_acc = float(ad["test_slices"][sk][sl_name]["acc"])
                min_bayes_margin = min(min_bayes_margin, b_acc - a_acc)
                if b_acc < a_acc - 1e-3:
                    violations.append(f"Law10 1.17:1 {sk}.{sl_name}: Bayes={b_acc:.4f} < {an}={a_acc:.4f}")
            for fn, fd in floors.items():
                f_acc = float(fd[sk][sl_name]["acc"])
                min_bayes_margin = min(min_bayes_margin, b_acc - f_acc)
                if b_acc < f_acc - 1e-3:
                    violations.append(f"Law10 1.17:1 {sk}.{sl_name}: Bayes={b_acc:.4f} < {fn}={f_acc:.4f}")

    s2_diag = core_smoke["stage_1_17_2"]
    for l_sil, row in s2_diag["l_silent_sweep"].items():
        b_acc = float(row["Bayes-Oracle"])
        for k, v in row.items():
            if k != "Bayes-Oracle":
                min_bayes_margin = min(min_bayes_margin, b_acc - float(v))
                if b_acc < float(v) - 1e-3:
                    violations.append(f"Law10 2C L={l_sil}: Bayes={b_acc:.4f} < {k}={float(v):.4f}")
    for t_s, td in s2_diag["audit_2A_stream_length"].items():
        for mk in ("all_acc", "final_quarter_acc"):
            b_v = float(td["arms"]["Bayes-Oracle"][mk])
            for k, v in td["arms"].items():
                if k != "Bayes-Oracle":
                    min_bayes_margin = min(min_bayes_margin, b_v - float(v[mk]))
                    if b_v < float(v[mk]) - 1e-3:
                        violations.append(f"Law10 2A_T{t_s}.{mk}: Bayes={b_v:.4f} < {k}={float(v[mk]):.4f}")
    for h_s, hd in s2_diag["audit_2B_hops"].items():
        for mk in ("all_acc", "core_acc", "ctx_acc"):
            b_v = float(hd["arms"]["Bayes-Oracle"][mk])
            for k, v in hd["arms"].items():
                if k != "Bayes-Oracle":
                    min_bayes_margin = min(min_bayes_margin, b_v - float(v[mk]))
                    if b_v < float(v[mk]) - 1e-3:
                        violations.append(f"Law10 2B_H{h_s}.{mk}: Bayes={b_v:.4f} < {k}={float(v[mk]):.4f}")

    return {
        "passed": len(violations) == 0,
        "violations": violations,
        "p_out_ortho_err": p_out_ortho_err,
        "live_h0_g0_max_diff": h0_g0_max_diff,
        "core_smoke_g0_n7_parity_diff": sm_g0_diff,
        "live_0p_floor_max_diff": max_floor_diff,
        "min_bayes_margin": float(min_bayes_margin),
    }


# ==============================================================================
# LAW 11: Val-Only Selection AST & Gates/Hash/Flags Integrity
# ==============================================================================
def check_law11_val_selection_and_gates(
    gates: dict[str, Any],
    core_smoke: dict[str, Any],
    cuda_smoke: dict[str, Any],
) -> dict[str, Any]:
    violations: list[str] = []
    val_sel_rhs: dict[str, str] = {}

    # 11a. AST-verify pool_jobs.py and runner_1_17.py h_star = max(...) selection key
    for fname, fn_name, expected_key in (
        ("pool_jobs.py", "aggregate_and_judge", "val_composite_mean"),
        ("runner_1_17.py", "run_seed_1_17_core", "val_composite"),
    ):
        tree = ast.parse((PKG_DIR / fname).read_text(), filename=fname)
        found_hstar = False
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == fn_name:
                for sub in ast.walk(node):
                    if (
                        isinstance(sub, ast.Assign)
                        and len(sub.targets) == 1
                        and isinstance(sub.targets[0], ast.Name)
                        and sub.targets[0].id == "h_star"
                    ):
                        found_hstar = True
                        rhs_src = ast.unparse(sub.value)
                        val_sel_rhs[f"{fname}:{fn_name}"] = rhs_src
                        if not isinstance(sub.value, ast.Call) or getattr(sub.value.func, "id", None) != "max":
                            violations.append(f"Law11 AST {fname}:{sub.lineno}: h_star is not max(...): `{rhs_src}`")
                        if expected_key not in rhs_src or "test" in rhs_src.lower():
                            violations.append(f"Law11 AST {fname}:{sub.lineno}: h_star uses `{rhs_src}`")
        if not found_hstar:
            violations.append(f"Law11 AST {fname}: missing h_star assignment in {fn_name}")

    # 11b. gate_hash, flags, and gates.json contract
    expected_gate_hash = hashlib.sha256((PKG_DIR / "gates.json").read_bytes()).hexdigest()
    required_gates = {
        "stage": "v1_17_core",
        "seeds": [51, 52, 53, 54, 55, 56, 57, 58, 59, 60],
        "repeat_seed": 51,
        "blind_seed": 8,
        "smoke_seed": 209,
        "param_band_non_emb": [83600, 92400],
        "min_d_ff": 64,
        "min_d_ff_kv": 32,
        "pos_emb": 0,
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

    for tag, doc in (("core_smoke", core_smoke), ("cuda_smoke", cuda_smoke)):
        if doc.get("public_beat_claim") is not False:
            violations.append(f"Law11 {tag}: public_beat_claim={doc.get('public_beat_claim')} != False")
        if doc.get("is_general_model") is not False:
            violations.append(f"Law11 {tag}: is_general_model={doc.get('is_general_model')} != False")
        if doc.get("gate_hash") != expected_gate_hash:
            violations.append(f"Law11 {tag}: gate_hash={doc.get('gate_hash')} != {expected_gate_hash}")

    return {
        "passed": len(violations) == 0,
        "violations": violations,
        "gate_hash": expected_gate_hash,
        "val_only_h_star_rhs": val_sel_rhs,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--cuda-law9-worker", action="store_true")
    args = p.parse_args()

    if args.cuda_law9_worker:
        res = _run_cuda_law9_worker()
        print("__LAW9_JSON__:" + json.dumps(res))
        sys.exit(0 if len(res["violations"]) == 0 else 1)

    configure_determinism(209)
    dev = set_device("cuda:0" if torch.cuda.is_available() else "cpu")
    gates = json.loads((PKG_DIR / "gates.json").read_text())
    core_smoke = json.loads(CORE_SMOKE_PATH.read_text())
    cuda_smoke = json.loads(CUDA_SMOKE_PATH.read_text())

    models, qouts, dn, tf = _load_all_models(gates, dev)

    print("[Pre-Pool 1.17.1] Running Law 1...", flush=True)
    l1 = check_law1_identical_inputs(models, qouts, dn, tf, gates, dev)
    s3_live_outs = l1.pop("_s3_live_outs")
    t2048_live_outs = l1.pop("_t2048_live_outs")
    print(f"[Pre-Pool 1.17.1] Law 1 done: passed={l1['passed']}", flush=True)

    results: dict[str, Any] = {"law1_identical_input": l1}
    checks = [
        ("law2_zero_oracle_ast", lambda: check_law2_zero_oracle_ast()),
        ("law3_zero_scaffold_ast", lambda: check_law3_zero_scaffold_ast(models, gates, dev)),
        ("law4_congruent_spd_ci", lambda: check_law4_congruent_spd_ci(core_smoke, s3_live_outs, t2048_live_outs)),
        ("law5_o1_streaming_byte_invariance", lambda: check_law5_o1_bytes(models, qouts, gates, core_smoke, dev, t2048_live_outs)),
        ("law6_causal_multistep_rollout", lambda: check_law6_causal_multistep_rollout(models, qouts, gates, core_smoke, dev)),
        ("law7_active_param_parity", lambda: check_law7_param_parity(models, dn, tf, gates)),
        ("law8_baseline_sha256_purity", lambda: check_law8_baseline_sha256()),
        ("law9_persistent_cuda_ieee_parity", lambda: check_law9_persistent_cuda_ieee_parity(cuda_smoke)),
        ("law10_symmetric_calibration_and_h0_parity", lambda: check_law10_symmetric_cal_and_h0_parity(models, qouts, gates, core_smoke, dev)),
        ("law11_val_only_selection_ast_and_gates", lambda: check_law11_val_selection_and_gates(gates, core_smoke, cuda_smoke)),
    ]
    for name, fn in checks:
        print(f"[Pre-Pool 1.17.1] Running {name}...", flush=True)
        res_i = fn()
        results[name] = res_i
        print(f"[Pre-Pool 1.17.1] {name} done: passed={res_i['passed']}", flush=True)

    all_violations: list[str] = []
    for k, v in results.items():
        all_violations.extend(f"[{k}] {err}" for err in v["violations"])

    report = {
        "stage": "v1_17_core_prepool_gatekeeper",
        "device": str(dev),
        "gpu_name_0": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu",
        "violations_count": len(all_violations),
        "verdict": "PASS" if len(all_violations) == 0 else "FAIL",
        "all_violations": all_violations,
        "laws": results,
    }
    OUT_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON_PATH.write_text(json.dumps(report, indent=2) + "\n")

    print(f"[Worker V Pre-Pool 1.17.1] verdict={report['verdict']} violations={report['violations_count']}")
    for k, v in results.items():
        print(f"  - {k}: {'PASS' if v['passed'] else 'FAIL'} (violations={len(v['violations'])})")
    if all_violations:
        for err in all_violations:
            print("  VIOLATION:", err)
        sys.exit(1)
    sys.exit(0)


if __name__ == "__main__":
    main()
