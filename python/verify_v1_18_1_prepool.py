"""Worker V (Hostile Pre-Pool Gatekeeper 1.18.1) — Independent 11-Law Anti-Cheat & Anti-Scaffold Auditor.

Never modifies or trusts builder verification helpers blindly; parses source ASTs directly,
runs live GPU/CPU PyTorch hooks and adversarial probes on seed=209 across both RTX 5070 (GPU 0)
and RTX 3060 (GPU 1), and audits smoke artifacts.
"""

from __future__ import annotations

import os

for _k in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_k] = "1"
os.environ["PYTHONHASHSEED"] = "0"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["TRITON_DEFAULT_FP_FUSION"] = "1"

import argparse
import ast
import copy
import hashlib
import json
import math
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

WORKTREE_ROOT = Path("/home/mrpoink/Projects/CPA/.worktrees/v1.18-bilinear-and-silent-rollout")
PKG_DIR = WORKTREE_ROOT / "python" / "imm_v1_18_core"
KERNELS_DIR = WORKTREE_ROOT / "python" / "imm_kernels"
CORE_SMOKE_PATH = WORKTREE_ROOT / "public" / "data" / "v1_18_core" / "seed_209_core_smoke.json"
CUDA_SMOKE_PATH = WORKTREE_ROOT / "public" / "data" / "v1_18_core" / "seed_209_cuda_smoke.json"
CKPT_209_PATH = Path(
    "/home/mrpoink/.gemini/antigravity/brain/4dfdd19d-fbe5-4503-9000-7d47ba03e10d/scratch/v1_18_core_ckpts/seed_209.pt"
)
MANIFEST_PATH = Path(
    "/home/mrpoink/.gemini/antigravity/brain/4dfdd19d-fbe5-4503-9000-7d47ba03e10d/scratch/v1_18_core_ckpts/baseline_sha256_manifest.json"
)
OUT_JSON_PATH = WORKTREE_ROOT / "public" / "data" / "verify_v1_18_1_prepool.json"

if str(WORKTREE_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(WORKTREE_ROOT / "python"))

from imm_v1_11_1_stress.models import CausalTFRoPEFairModel, D_STATE, GatedDeltaNetFairModel, N_STATES
from imm_v1_11_1_stress.pool_jobs import load_gates as load_v111_gates
from imm_v1_11_1_stress.run_stress import _eval_zero_param_floors
from imm_v1_11_1_stress.stats_utils import (
    active_non_emb_params,
    assert_model_parity,
    configure_determinism,
    nll_acc_from_logits,
    set_device,
)
from imm_v1_11_1_stress.worlds_stress import TOK_OBS, VOCAB_SIZE, build_stress_suite, prepare_stress_inputs
from imm_v1_15_diagnostics.ceiling_1_15_1 import causal_bayes_s1, causal_bayes_s2, causal_bayes_s3, causal_bayes_s4
from imm_v1_15_diagnostics.horizon_1_15_2 import _build_2a_split, _chunked_seq_forward
from imm_v1_16_core.cabinets_1_16 import run_o1_cabinet_1_16
from imm_v1_17_core.cabinets_1_17 import run_o1_cabinet_1_17
from imm_v1_18_core.cabinets_1_18 import calibrate_qout_for_model, calibrate_qout_v118, run_o1_cabinet_1_18
from imm_v1_18_core.models_1_18 import (
    ARMS_1_18,
    _differentiable_riccati_rollout_loss,
    _uncollapsed_s4_rollout_loss,
    build_arm_model,
    load_i0_model,
    load_i1_model,
)
from imm_v1_18_core.pool_jobs import _REPEAT_IGNORE_KEYS, _max_json_diff
from imm_v1_18_core.runner_1_18 import _compute_s4_silent_trajectory_1_18


def _extract_sd(obj: Any) -> dict[str, Any]:
    return obj["state_dict"] if isinstance(obj, dict) and "state_dict" in obj else obj


def _load_all_models(
    gates: dict[str, Any], dev: torch.device
) -> tuple[dict[str, nn.Module], dict[str, dict[str, Any]], nn.Module, nn.Module]:
    v112_ckpt = Path(gates["v112_ckpt_dir"]) / "seed_209.pt"
    v117_ckpt = Path(gates["v117_ckpt_dir"]) / "seed_209.pt"
    v114_ckpt = Path(gates["v114_ckpt_dir"]) / "seed_209.pt"
    ck18 = torch.load(CKPT_209_PATH, map_location="cpu", weights_only=True)
    ck14 = torch.load(v114_ckpt, map_location="cpu", weights_only=False)
    v111_gates = load_v111_gates()

    models: dict[str, nn.Module] = {
        "I0": load_i0_model(v112_ckpt, dev),
        "I1": load_i1_model(v117_ckpt, dev, gates=gates),
    }
    for arm in ARMS_1_18[2:]:
        m = build_arm_model(arm, gates, dev)
        m.load_state_dict(ck18[arm])
        for p in m.parameters():
            p.requires_grad_(False)
        m.eval()
        models[arm] = m

    qouts = {arm: calibrate_qout_for_model(models[arm]) for arm in ARMS_1_18}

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
# LAW 1: Identical-Input Tensor Law (Live Hooks across I0..I4, GDN, CausalTF, Bayes)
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
        arm: str,
        m: nn.Module,
        tok: torch.Tensor,
        rm: torch.Tensor,
        check_spd: bool = False,
        return_traces: bool = False,
    ) -> tuple[dict[str, Any], torch.Tensor, torch.Tensor, torch.Tensor]:
        captured: list[torch.Tensor] = []
        h = m.emb.register_forward_pre_hook(lambda _mod, args: captured.append(args[0].detach().clone()))
        tok_arg = tok.clone()
        rm_arg = rm.clone()
        try:
            out = run_o1_cabinet_1_18(
                m,
                tok_arg,
                rm_arg,
                qouts[arm],
                arm,
                gates,
                return_traces=return_traces,
                check_spd_steps=check_spd,
            )
        finally:
            h.remove()
        return out, torch.cat(captured, dim=1), tok_arg, rm_arg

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
    s4_live_outs: dict[str, dict[str, Any]] = {}
    for sk in ("S1", "S2", "S3", "S4"):
        inp = prepare_stress_inputs(suite[sk]["test"], dev)
        ref_tok = inp["stream_tokens"].clone() if sk == "S4" else inp["stream_tokens"][:32].clone()
        ref_rm = inp["reset_mask"].clone() if sk == "S4" else inp["reset_mask"][:32].clone()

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

        for arm in ARMS_1_18:
            out_a, obs_tok, post_tok, post_rm = _run_cab_hooked(
                arm,
                models[arm],
                ref_tok,
                ref_rm,
                check_spd=(sk == "S3"),
                return_traces=(sk == "S4"),
            )
            if sk == "S3":
                s3_live_outs[arm] = out_a
            if sk == "S4":
                s4_live_outs[arm] = out_a
            if not (torch.equal(obs_tok, ref_tok) and torch.equal(post_tok, ref_tok) and torch.equal(post_rm, ref_rm)):
                s14_ok = False
                violations.append(f"Law1 {sk} {arm}: hooked stream_tokens/reset_mask != ref")
    details["S1_S4_torch_equal"] = s14_ok

    # 2A T=32, 128, 512, 2048
    t2a_ok: dict[str, bool] = {}
    t2048_live_outs: dict[str, dict[str, Any]] = {}
    rng_2a = np.random.default_rng(209 * 1000003 + 11803)
    for t_len in (32, 128, 512, 2048):
        n_b = 4
        sp_2a = _build_2a_split(t_len, n_b, rng_2a)
        inp_2a = prepare_stress_inputs(sp_2a, dev)
        ref_tok = inp_2a["stream_tokens"].clone()
        ref_rm = inp_2a["reset_mask"].clone()
        bt, br = ref_tok.clone(), ref_rm.clone()
        _ = causal_bayes_s1(bt, br, k_drawers=8)
        ok_t = torch.equal(bt, ref_tok) and torch.equal(br, ref_rm)
        if not ok_t:
            violations.append(f"Law1 2A_T{t_len} Bayes-Oracle mutated inputs")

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

        for arm in ARMS_1_18:
            out_a, obs_tok, post_tok, post_rm = _run_cab_hooked(
                arm, models[arm], ref_tok, ref_rm, check_spd=(t_len == 2048)
            )
            if t_len == 2048:
                t2048_live_outs[arm] = out_a
            if not (torch.equal(obs_tok, ref_tok) and torch.equal(post_tok, ref_tok) and torch.equal(post_rm, ref_rm)):
                ok_t = False
                violations.append(f"Law1 2A_T{t_len} {arm}: hooked stream_tokens/reset_mask != ref")
        t2a_ok[str(t_len)] = ok_t

    details["2A_torch_equal"] = t2a_ok
    return {
        "passed": len(violations) == 0,
        "violations": violations,
        "details": details,
        "_s3_live_outs": s3_live_outs,
        "_s4_live_outs": s4_live_outs,
        "_t2048_live_outs": t2048_live_outs,
    }


# ==============================================================================
# LAW 2: Zero-Oracle AST Law (python/imm_v1_18_core/ and python/imm_kernels/)
# ==============================================================================
def _collect_exempt_str_ids(tree: ast.AST) -> set[int]:
    exempt_ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.body and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant):
                if isinstance(node.body[0].value.value, str):
                    exempt_ids.add(id(node.body[0].value))
        elif isinstance(node, ast.Assert) and isinstance(node.msg, ast.Constant) and isinstance(node.msg.value, str):
            exempt_ids.add(id(node.msg))
    return exempt_ids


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
        "oracle",
        "bayes",
        "causal_bayes_s1",
        "causal_bayes_s2",
        "causal_bayes_s3",
        "causal_bayes_s4",
        "Bayes-Oracle",
    }
    NON_INFERENCE_ALLOWED = {
        ("imm_v1_18_core", "models_1_18.py", "train_arm_1_18", "targets"),
        ("imm_v1_18_core", "models_1_18.py", "train_arm_1_18", "states"),
        ("imm_v1_18_core", "models_1_18.py", "train_arm_1_18", "actions"),
        ("imm_v1_18_core", "models_1_18.py", "train_arm_1_18", "ent_combo_gt"),
        ("imm_v1_18_core", "runner_1_18.py", "_compute_pytrace_grad_survival_1_18", "targets"),
        ("imm_v1_18_core", "runner_1_18.py", "_verify_live_grads_1_18", "targets"),
        ("imm_v1_18_core", "runner_1_18.py", "_compute_s4_silent_trajectory_1_18", "targets"),
        ("imm_v1_18_core", "runner_1_18.py", "run_seed_1_18_core", "targets"),
        ("imm_v1_18_core", "runner_1_18.py", "run_seed_1_18_core", "bayes_lg"),
        ("imm_v1_18_core", "runner_1_18.py", "run_seed_1_18_core", "bayes_sl"),
        ("imm_v1_18_core", "runner_1_18.py", "run_seed_1_18_core", "causal_bayes_s1"),
        ("imm_v1_18_core", "runner_1_18.py", "run_seed_1_18_core", "causal_bayes_s2"),
        ("imm_v1_18_core", "runner_1_18.py", "run_seed_1_18_core", "causal_bayes_s3"),
        ("imm_v1_18_core", "runner_1_18.py", "run_seed_1_18_core", "causal_bayes_s4"),
        ("imm_v1_18_core", "runner_1_18.py", "run_seed_1_18_core", "Bayes-Oracle"),
        ("imm_v1_18_core", "pool_jobs.py", "aggregate_and_judge", "Bayes-Oracle"),
        ("imm_v1_18_core", "pool_jobs.py", "aggregate_and_judge", "bayes_slices"),
        ("imm_v1_18_core", "bench_cuda_1_18_3.py", "_compare_logits", "targets"),
        ("imm_v1_18_core", "bench_cuda_1_18_3.py", "run_cuda_bench_seed_1_18", "targets"),
    }
    INFERENCE_CALL_NAMES = {
        "run_o1_cabinet_1_18",
        "run_o1_cabinet_cuda",
        "eval_split_arm",
        "apply_monoid_and_jacobian",
        "forward_kv_head",
        "apply_base_op",
        "riccati_diffuse_vec",
        "apply_mid_cross_attention",
        "_xattn_with_jac",
        "_build_causal_s3_bystanders",
    }

    violations: list[str] = []
    scanned_files: list[str] = []
    exempt_hits: list[dict[str, Any]] = []

    for pkg_name, pkg_dir in (("imm_v1_18_core", PKG_DIR), ("imm_kernels", KERNELS_DIR)):
        for py_path in sorted(pkg_dir.glob("*.py")):
            rel_name = f"{pkg_name}/{py_path.name}"
            scanned_files.append(rel_name)
            src_text = py_path.read_text()
            tree = ast.parse(src_text, filename=str(py_path))
            exempt_str_ids = _collect_exempt_str_ids(tree)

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
                    fn_id = (
                        node.func.id
                        if isinstance(node.func, ast.Name)
                        else (node.func.attr if isinstance(node.func, ast.Attribute) else "")
                    )
                    if fn_id in INFERENCE_CALL_NAMES:
                        arg_src = " ".join([ast.unparse(a) for a in node.args] + [ast.unparse(kw) for kw in node.keywords])
                        for tok in FORBIDDEN:
                            if re.search(rf"\b{re.escape(tok)}\b", arg_src, flags=re.IGNORECASE):
                                violations.append(
                                    f"{rel_name}:{node.lineno}: inference call `{fn_id}` references {tok!r} in `{arg_src}`"
                                )

            # 2b. Full AST identifier / attribute / arg / non-docstring-string scan
            for node in ast.walk(tree):
                hit_tok: str | None = None
                ln = getattr(node, "lineno", 0)
                if isinstance(node, ast.Name) and (node.id in FORBIDDEN or "oracle" in node.id.lower() or "bayes" in node.id.lower()):
                    if node.id != "bayescal_dir_logits":
                        hit_tok = node.id
                elif isinstance(node, ast.Attribute) and (node.attr in FORBIDDEN or "oracle" in node.attr.lower() or "bayes" in node.attr.lower()):
                    hit_tok = node.attr
                elif isinstance(node, ast.arg) and (node.arg in FORBIDDEN or "oracle" in node.arg.lower() or "bayes" in node.arg.lower()):
                    hit_tok = node.arg
                elif isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in exempt_str_ids:
                    if len(node.value) > 200 or "_" in node.value or "-" in node.value:
                        for f in FORBIDDEN:
                            if re.search(rf"\b{re.escape(f)}\b", node.value):
                                hit_tok = f
                                break
                    elif node.value in FORBIDDEN:
                        hit_tok = node.value

                if hit_tok is not None:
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
# LAW 3: Zero-Scaffold AST + Live Backward Gradients (I1..I4)
# ==============================================================================
def _check_ast_no_scaffolds(
    node: ast.AST,
    fname: str,
    ctx_name: str,
    forbid_clamp_minmax: bool = False,
    forbid_mu_detach: bool = True,
) -> list[str]:
    errs: list[str] = []
    FORBIDDEN_IDS = {"tol", "logdet", "slogdet", "tr_exc", "masked_fill", "occ_mask", "self_mask", "is_self"}
    for sub in ast.walk(node):
        ln = getattr(sub, "lineno", 0)
        if isinstance(sub, ast.Name) and sub.id in FORBIDDEN_IDS:
            errs.append(f"{fname}:{ln} in {ctx_name}: forbidden scaffold var `{sub.id}`")
        elif isinstance(sub, ast.Attribute) and sub.attr in FORBIDDEN_IDS:
            errs.append(f"{fname}:{ln} in {ctx_name}: forbidden scaffold attr `{sub.attr}`")
        elif forbid_mu_detach and isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute) and sub.func.attr == "detach":
            recv = ast.unparse(sub.func.value)
            if "mu" in recv:
                errs.append(f"{fname}:{ln} in {ctx_name}: forbidden `.detach()` on `{recv}`")
        elif forbid_clamp_minmax and isinstance(sub, ast.Call):
            fn_s = ast.unparse(sub.func)
            if any(k in fn_s for k in ("clamp", "clamp_min", "clamp_max")) or fn_s in ("min", "max"):
                errs.append(f"{fname}:{ln} in {ctx_name}: forbidden clamp/min/max `{ast.unparse(sub)}`")
    return errs


def check_law3_zero_scaffold_ast(models: dict[str, nn.Module], gates: dict[str, Any], dev: torch.device) -> dict[str, Any]:
    del gates
    violations: list[str] = []
    models_src = (PKG_DIR / "models_1_18.py").read_text()
    cab_src = (PKG_DIR / "cabinets_1_18.py").read_text()
    bench_src = (PKG_DIR / "bench_cuda_1_18_3.py").read_text()
    cuda_src = (KERNELS_DIR / "persistent_cabinet_cuda.py").read_text()

    models_tree = ast.parse(models_src, filename="models_1_18.py")
    cab_tree = ast.parse(cab_src, filename="cabinets_1_18.py")
    bench_tree = ast.parse(bench_src, filename="bench_cuda_1_18_3.py")

    # 3a. Cross-attention, bilinear monoid, RMS transport & uncollapsed octant AST checks in models_1_18.py
    target_model_funcs = {
        "apply_mid_cross_attention",
        "_xattn_with_jac",
        "apply_monoid_and_jacobian",
        "apply_base_op",
        "_apply_rms_transport",
        "_uncollapsed_s4_rollout_loss",
        "_differentiable_riccati_rollout_loss",
    }
    found_funcs: set[str] = set()
    for node in ast.walk(models_tree):
        if isinstance(node, ast.FunctionDef) and node.name in target_model_funcs:
            found_funcs.add(node.name)
            forbid_cm = node.name in ("apply_mid_cross_attention", "_xattn_with_jac", "apply_base_op", "_apply_rms_transport", "_uncollapsed_s4_rollout_loss")
            violations.extend(_check_ast_no_scaffolds(node, "models_1_18.py", node.name, forbid_clamp_minmax=forbid_cm))
            if node.name == "_differentiable_riccati_rollout_loss":
                # Check clamp is never called on theta_q, lam, l_diff, l_new, q_vec
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute) and "clamp" in sub.func.attr:
                        recv = ast.unparse(sub.func.value)
                        if any(k in recv.lower() for k in ("lam", "q_vec", "theta_q", "riccati")):
                            violations.append(f"models_1_18.py:{sub.lineno}: forbidden clamp on `{recv}`")

    if found_funcs != target_model_funcs:
        violations.append(f"Law3 AST: missing funcs in models_1_18.py: {sorted(target_model_funcs - found_funcs)}")

    # 3b. Riccati static diagonal Q AST check in models_1_18.py
    riccati_fn_node: ast.FunctionDef | None = None
    for node in ast.walk(models_tree):
        if isinstance(node, ast.FunctionDef) and node.name == "riccati_diffuse_vec":
            riccati_fn_node = node
            break
    if riccati_fn_node is None:
        violations.append("Law3 AST: missing riccati_diffuse_vec in models_1_18.py")
    else:
        ric_unparsed = ast.unparse(riccati_fn_node)
        if "softplus(self.theta_q)" not in ric_unparsed or "diag_embed(q_vec * q_vec)" not in ric_unparsed:
            violations.append(f"Law3 AST: riccati_diffuse_vec does not match Q=diag(softplus(theta_q)^2): {ric_unparsed}")
        violations.extend(_check_ast_no_scaffolds(riccati_fn_node, "models_1_18.py", "riccati_diffuse_vec", forbid_clamp_minmax=True))
        for sub in ast.walk(riccati_fn_node):
            for bad_gate in ("s_maha", "lam_coh", "g_hat", "g_bar", "alpha_q", "surprise", "gate"):
                if isinstance(sub, (ast.Name, ast.Attribute)):
                    nm = sub.id if isinstance(sub, ast.Name) else sub.attr
                    if bad_gate in nm.lower():
                        violations.append(f"Law3 AST models_1_18.py:{sub.lineno}: forbidden gate `{nm}` in riccati_diffuse_vec")

    # 3c. cabinets_1_18.py AST checks (full run_o1_cabinet_1_18 + use_vec_riccati + use_uncollapsed_octants + use_mid_xattn)
    vec_riccati_branches = 0
    uncollapsed_branches = 0
    for node in ast.walk(cab_tree):
        if isinstance(node, ast.FunctionDef) and node.name == "run_o1_cabinet_1_18":
            violations.extend(_check_ast_no_scaffolds(node, "cabinets_1_18.py", "run_o1_cabinet_1_18"))
            for sub in ast.walk(node):
                if isinstance(sub, ast.If):
                    t_str = ast.unparse(sub.test)
                    if t_str == "use_vec_riccati":
                        vec_riccati_branches += 1
                        for b_n in sub.body:
                            violations.extend(_check_ast_no_scaffolds(b_n, "cabinets_1_18.py", "use_vec_riccati_branch", forbid_clamp_minmax=True))
                            for sub2 in ast.walk(b_n):
                                if isinstance(sub2, (ast.Name, ast.Attribute)):
                                    nm = sub2.id if isinstance(sub2, ast.Name) else sub2.attr
                                    if any(g in nm.lower() for g in ("s_maha", "lam_coh", "alpha_q", "surprise")):
                                        violations.append(f"Law3 AST cabinets_1_18.py:{sub2.lineno}: forbidden surprise/alpha gate `{nm}`")
                    elif t_str == "use_uncollapsed_octants":
                        uncollapsed_branches += 1
                        for b_n in sub.body:
                            for sub2 in ast.walk(b_n):
                                if isinstance(sub2, ast.Call):
                                    fn_s = ast.unparse(sub2.func)
                                    full_s = ast.unparse(sub2)
                                    if any(k in fn_s for k in ("clamp", "clamp_min", "clamp_max")):
                                        if any(t in full_s.lower() for t in ("theta_w", "eps_w", "w_eff", "lam_eff", "oct_w")):
                                            violations.append(f"Law3 AST cabinets_1_18.py:{sub2.lineno}: forbidden clamp on `{full_s}`")
                                if isinstance(sub2, (ast.Name, ast.Attribute)):
                                    nm = sub2.id if isinstance(sub2, ast.Name) else sub2.attr
                                    if any(g in nm.lower() for g in ("s_maha", "lam_coh", "alpha_q", "surprise")):
                                        violations.append(f"Law3 AST cabinets_1_18.py:{sub2.lineno}: forbidden surprise/alpha gate `{nm}`")
                    elif "use_mid_xattn" in t_str:
                        violations.extend(_check_ast_no_scaffolds(sub, "cabinets_1_18.py", "use_mid_xattn_branch"))

    if vec_riccati_branches == 0:
        violations.append("Law3 AST: expected >=1 `use_vec_riccati` branch in cabinets_1_18.py")
    if uncollapsed_branches == 0:
        violations.append("Law3 AST: expected >=1 `use_uncollapsed_octants` branch in cabinets_1_18.py")

    # Also check bench_cuda_1_18_3.py AST for zero scaffold vars / mu.detach()
    violations.extend(_check_ast_no_scaffolds(bench_tree, "bench_cuda_1_18_3.py", "module"))

    # 3d. CUDA kernel source checks in persistent_cabinet_cuda.py
    # - `if (xattn_unmasked) { ... } else { ... }`: unmasked branch must have 0 scaffold tokens,
    #   and ALL `tr_exc` / `is_self` occurrences in the entire file must lie strictly inside that legacy `else` branch!
    m_xattn = re.search(r"if\s*\(xattn_unmasked\)\s*\{(.*?)\}\s*else\s*\{(.*?)\n\s{16}\}", cuda_src, flags=re.DOTALL)
    if not m_xattn:
        violations.append("Law3 CUDA AST: missing `if (xattn_unmasked) ... else ...` branch in persistent_cabinet_cuda.py")
    else:
        unmasked_body = m_xattn.group(1)
        else_body = m_xattn.group(2)
        for bad_tok in ("tol", "logdet", "slogdet", "tr_exc", "masked_fill", "occ_mask", "self_mask", "is_self"):
            if re.search(rf"\b{bad_tok}\b", unmasked_body):
                violations.append(f"Law3 CUDA AST: forbidden scaffold token {bad_tok!r} in `if (xattn_unmasked)` branch")
        # Confirm zero occurrences of tol/logdet/slogdet/masked_fill/occ_mask/self_mask anywhere,
        # and tr_exc/is_self ONLY inside the legacy else branch!
        for bad_tok in ("tol", "logdet", "slogdet", "masked_fill", "occ_mask", "self_mask"):
            if re.search(rf"\b{bad_tok}\b", cuda_src):
                violations.append(f"Law3 CUDA AST: forbidden scaffold token {bad_tok!r} in persistent_cabinet_cuda.py")
        for legacy_tok in ("tr_exc", "is_self"):
            total_hits = len(re.findall(rf"\b{legacy_tok}\b", cuda_src))
            else_hits = len(re.findall(rf"\b{legacy_tok}\b", else_body))
            if total_hits != else_hits:
                violations.append(
                    f"Law3 CUDA AST: {legacy_tok!r} leaked outside legacy `if (!xattn_unmasked)` branch ({else_hits}/{total_hits})"
                )

    # Check warp_riccati_full8 & warp_monoid_stages_v118 have zero clamp/fmaxf/fminf/surprise gates
    m_ric = re.search(r"void\s+warp_riccati_full8\s*\(.*?\n\}", cuda_src, flags=re.DOTALL)
    if not m_ric:
        violations.append("Law3 CUDA AST: missing warp_riccati_full8 in persistent_cabinet_cuda.py")
    else:
        for bad_tok in ("fmaxf", "fminf", "clamp", "tol", "logdet", "slogdet", "tr_exc", "lam_coh", "s_maha"):
            if re.search(rf"\b{bad_tok}\b", m_ric.group(0)):
                violations.append(f"Law3 CUDA AST: forbidden {bad_tok!r} in warp_riccati_full8")

    # Check `if (use_uncollapsed_octants)` CUDA block has no clamp/fmaxf/fminf on eps_w/lam_eff/theta_w
    m_unc = re.search(r"if\s*\(use_uncollapsed_octants\)\s*\{(.*?)\n\s{8}\}\s*else\s*\{", cuda_src, flags=re.DOTALL)
    if not m_unc:
        violations.append("Law3 CUDA AST: missing `if (use_uncollapsed_octants)` block in persistent_cabinet_cuda.py")
    else:
        for ln_str in m_unc.group(1).splitlines():
            if any(t in ln_str for t in ("eps_w", "lam_eff", "theta_w", "oct_w_save")):
                if any(c in ln_str for c in ("clamp", "fminf", "fmaxf")):
                    violations.append(f"Law3 CUDA AST: forbidden clamp/min/max on uncollapsed octant var: {ln_str.strip()}")

    # 3e. Live gradient probe: mu_slots receives non-zero grad (0 .detach()!) on I1..I4
    xattn_grad_stats: dict[str, Any] = {}
    for arm in ("I1", "I2", "I3", "I4"):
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

    # 3f. Live backward gradient probes on seed_209.pt across I1..I4:
    #     theta_q (every coord), gamma_attn, theta_w (I2, I4), phi_u/phi_v & psi_u/psi_v (I3, I4)
    suite = build_stress_suite(209)
    s1_sp = suite["S1"]["train"]
    inp1 = prepare_stress_inputs(s1_sp, dev)
    xb1 = inp1["stream_tokens"][:16]
    rm1 = inp1["reset_mask"][:16]
    hob1 = torch.tensor((s1_sp.stream_tokens[:16] == TOK_OBS).any(axis=-1), dtype=torch.bool, device=dev)
    yb1 = torch.tensor(s1_sp.targets[:16], dtype=torch.long, device=dev)
    em1 = torch.tensor(s1_sp.eval_mask[:16], dtype=torch.bool, device=dev)

    s4_sp = suite["S4"]["train"]
    inp4 = prepare_stress_inputs(s4_sp, dev)
    xb4 = inp4["stream_tokens"][:16]
    rm4 = inp4["reset_mask"][:16]
    hob4 = torch.tensor((s4_sp.stream_tokens[:16] == TOK_OBS).any(axis=-1), dtype=torch.bool, device=dev)
    yb4 = torch.tensor(s4_sp.targets[:16], dtype=torch.long, device=dev)
    em4 = torch.tensor(s4_sp.eval_mask[:16], dtype=torch.bool, device=dev)

    grad_probe_stats: dict[str, Any] = {}
    for arm in ("I1", "I2", "I3", "I4"):
        m = models[arm]
        row_stat: dict[str, Any] = {}

        # theta_q + bilinear phi_u/phi_v/psi_u/psi_v
        tq_vals = [float(x) for x in m.theta_q.detach().cpu().tolist()]
        if len(tq_vals) != 8:
            violations.append(f"Law3 {arm}: theta_q len={len(tq_vals)} != 8")
        if all(abs(v - (-3.0)) < 1e-6 for v in tq_vals):
            violations.append(f"Law3 {arm}: theta_q={tq_vals} did not learn away from -3.0 init")

        probe_params = [m.theta_q]
        if arm in ("I3", "I4"):
            probe_params.extend([m.phi_u, m.phi_v, m.psi_u, m.psi_v])
        for p in probe_params:
            p.requires_grad_(True)
            p.grad = None
        v_seq, u_seq = m.encode_dual(xb1)
        sf = m.step_features(u_seq)
        if arm == "I1":
            from imm_v1_17_core.models_1_17 import _differentiable_riccati_rollout_loss as ric_117
            loss_ric = ric_117(m, v_seq, sf, rm1, hob1, yb1, em1, max_b=16, max_steps=12)
        else:
            loss_ric = _differentiable_riccati_rollout_loss(m, v_seq, sf, rm1, hob1, yb1, em1, max_b=16, max_steps=12)
        loss_ric.backward()

        g_tq = [float(x) for x in m.theta_q.grad.detach().abs().cpu().tolist()] if m.theta_q.grad is not None else [0.0] * 8
        min_tq = min(g_tq)
        if not (len(g_tq) == 8 and min_tq > 0.0):
            violations.append(f"Law3 {arm}: theta_q.grad min={min_tq} <= 0.0 ({g_tq})")
        row_stat["theta_q"] = tq_vals
        row_stat["theta_q_grad_abs"] = g_tq
        row_stat["theta_q_grad_min"] = float(min_tq)

        if arm in ("I3", "I4"):
            for pname in ("phi_u", "phi_v", "psi_u", "psi_v"):
                param = getattr(m, pname)
                g_sum = float(param.grad.detach().abs().sum().item()) if param.grad is not None else 0.0
                row_stat[f"{pname}_grad_abs_sum"] = g_sum
                if not (g_sum > 0.0):
                    violations.append(f"Law3 {arm}: {pname}.grad abs sum={g_sum} <= 0.0")

        for p in probe_params:
            p.grad = None
            p.requires_grad_(False)

        # gamma_attn
        m.gamma_attn.requires_grad_(True)
        m.gamma_attn.grad = None
        gen_p = torch.Generator(device="cpu").manual_seed(209)
        mu_sl = (0.35 * torch.randn(16, 8, int(m.k_stages), generator=gen_p)).to(dev)
        v_seq_g, u_seq_g = m.encode_dual(xb1)
        sf_g = m.step_features(u_seq_g)
        if arm == "I1":
            v0_g = torch.bmm(sf_g["a0"][:, 0], v_seq_g[:, 0].unsqueeze(-1)).squeeze(-1)
            vo_g, _ = m.apply_monoid_and_jacobian(
                v0_g,
                sf_g["alpha"][:, 0],
                sf_g["erase_g"][:, 0],
                sf_g["p_anc"][:, 0],
                torch.zeros(16, int(m.k_stages), device=dev),
                sf_g["gens"],
                c_cb=sf_g["c_cb"][:, 0],
                p_cb=sf_g["p_cb"][:, 0],
                compute_jac=False,
                mu_slots=mu_sl,
            )
        else:
            v0_g = m.apply_base_op(sf_g["a0"][:, 0], v_seq_g[:, 0])
            vo_g, _ = m.apply_monoid_and_jacobian(
                v0_g,
                sf_g["alpha"][:, 0],
                sf_g["erase_g"][:, 0],
                sf_g["p_anc"][:, 0],
                torch.zeros(16, int(m.k_stages), device=dev),
                sf_g["gens"],
                c_cb=sf_g["c_cb"][:, 0] if "c_cb" in sf_g else None,
                p_cb=sf_g["p_cb"][:, 0] if "p_cb" in sf_g else None,
                compute_jac=False,
                mu_slots=mu_sl,
                phi=sf_g["phi"][:, 0] if "phi" in sf_g else None,
                psi=sf_g["psi"][:, 0] if "psi" in sf_g else None,
                erase_logit=sf_g["erase_logit"][:, 0] if "erase_logit" in sf_g else None,
            )
        F.cross_entropy(m.readout(vo_g), yb1[:, 0]).backward()
        g_ga = float(m.gamma_attn.grad.detach().abs().item()) if m.gamma_attn.grad is not None else 0.0
        m.gamma_attn.grad = None
        m.gamma_attn.requires_grad_(False)
        row_stat["gamma_attn"] = float(m.gamma_attn.item())
        row_stat["gamma_attn_grad_abs"] = g_ga
        if not (g_ga > 0.0):
            violations.append(f"Law3 {arm}: gamma_attn.grad={g_ga} <= 0.0")

        # theta_w on I2 & I4
        if arm in ("I2", "I4"):
            tw_val = float(m.theta_w.item())
            m.theta_w.requires_grad_(True)
            m.theta_w.grad = None
            v_seq4, u_seq4 = m.encode_dual(xb4)
            sf4 = m.step_features(u_seq4)
            loss4 = _uncollapsed_s4_rollout_loss(m, v_seq4, sf4, rm4, hob4, yb4, em4)
            loss4.backward()
            g_tw = float(m.theta_w.grad.detach().abs().item()) if m.theta_w.grad is not None else 0.0
            m.theta_w.grad = None
            m.theta_w.requires_grad_(False)
            row_stat["theta_w"] = tw_val
            row_stat["theta_w_grad_abs"] = g_tw
            if abs(tw_val - (-3.5)) < 1e-6:
                violations.append(f"Law3 {arm}: theta_w={tw_val} did not learn away from -3.5 init")
            if not (g_tw > 0.0):
                violations.append(f"Law3 {arm}: theta_w.grad={g_tw} <= 0.0")

        grad_probe_stats[arm] = row_stat

    return {
        "passed": len(violations) == 0,
        "violations": violations,
        "vec_riccati_branches_checked": vec_riccati_branches,
        "uncollapsed_branches_checked": uncollapsed_branches,
        "xattn_mu_grad_stats": xattn_grad_stats,
        "grad_probe_stats": grad_probe_stats,
    }


# ==============================================================================
# LAW 4: Congruent SPD CI Law (GPU 0 RTX 5070: I1..I4 >= 0.25, I0 < 0.0 proof)
# ==============================================================================
def check_law4_congruent_spd_ci(
    core_smoke: dict[str, Any],
    s3_live_outs: dict[str, dict[str, Any]],
    t2048_live_outs: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    violations: list[str] = []
    live_s3: dict[str, Any] = {}
    live_2048: dict[str, Any] = {}

    for arm in ARMS_1_18:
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
        if arm == "I0":
            if not (m3 < 0.0):
                violations.append(f"Law4 I0 counterfactual failed: expected S3 min_eig_lam_eff < 0.0, got {m3}")
        else:
            if m3 < 0.25:
                violations.append(f"Law4 {arm} S3: min_eig_lam_eff={m3} < 0.25")
            if m2 < 0.25:
                violations.append(f"Law4 {arm} 2A_T2048: min_eig_lam_eff={m2} < 0.25")

    smoke_vals: dict[str, Any] = {}
    for arm in ARMS_1_18:
        xr = core_smoke["stage_1_18_1"][arm]["xray"]
        me_eff = float(xr["min_eig_lam_eff"])
        s3_eff = float(xr["s3_min_eig_lam_eff"])
        smoke_vals[arm] = {"min_eig_lam_eff": me_eff, "s3_min_eig_lam_eff": s3_eff}
        if arm == "I0":
            if not (me_eff < 0.0 and s3_eff < 0.0):
                violations.append(f"Law4 core_smoke I0 expected < 0.0, got {me_eff}, {s3_eff}")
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
# LAW 5: Strict O(1) Streaming Byte-Invariance (26,201 bytes, T=1..4096)
# ==============================================================================
def check_law5_o1_bytes(
    models: dict[str, nn.Module],
    qouts: dict[str, dict[str, Any]],
    gates: dict[str, Any],
    core_smoke: dict[str, Any],
    cuda_smoke: dict[str, Any],
    dev: torch.device,
    t2048_live_outs: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    violations: list[str] = []
    lengths = (1, 12, 48, 512, 4096)
    by_arm: dict[str, Any] = {}
    for arm in ARMS_1_18:
        sizes: dict[str, int] = {}
        for t_len in lengths:
            x = torch.randint(10, 50, (1, t_len, 16), device=dev)
            rm = torch.zeros((1, t_len), dtype=torch.bool, device=dev)
            out = run_o1_cabinet_1_18(models[arm], x, rm, qouts[arm], arm, gates, check_spd_steps=False)
            sizes[f"T{t_len}"] = int(out["o1_state_bytes"])
        sizes["T2048"] = int(t2048_live_outs[arm]["o1_state_bytes"])
        diff = max(sizes.values()) - min(sizes.values())
        if diff != 0 or any(v != 26201 for v in sizes.values()):
            violations.append(f"Law5 live {arm}: byte_diff={diff}, sizes={sizes} (expected all 26201)")

        sm_aud = core_smoke["o1_byte_audits"][arm]
        if int(sm_aud["byte_diff"]) != 0 or set(sm_aud["sizes"].keys()) != {"T1", "T12", "T48", "T512", "T2048", "T4096"} or any(int(v) != 26201 for v in sm_aud["sizes"].values()):
            violations.append(f"Law5 core_smoke {arm}: {sm_aud}")

        sm_2ab = core_smoke["stage_1_18_2"]["o1_byte_audit_2ab"][arm]
        if int(sm_2ab["byte_diff"]) != 0 or any(int(v) != 26201 for v in sm_2ab["o1_state_bytes_by_t"].values()):
            violations.append(f"Law5 core_smoke 2ab {arm}: {sm_2ab}")

        by_arm[arm] = {"sizes": sizes, "byte_diff": diff}

    for arm in ("I1", "I4"):
        cu_aud = cuda_smoke["o1_byte_audits"][arm]
        if int(cu_aud["byte_diff"]) != 0 or set(cu_aud["sizes"].keys()) != {"T1", "T12", "T48", "T512", "T2048", "T4096"} or any(int(v) != 26201 for v in cu_aud["sizes"].values()):
            violations.append(f"Law5 cuda_smoke {arm}: {cu_aud}")

    return {"passed": len(violations) == 0, "violations": violations, "by_arm": by_arm}


# ==============================================================================
# LAW 6: Per-Octant Silent Norm Preservation (I2, I4) & Causality / Target-Scramble
# ==============================================================================
def check_law6_silent_norm_and_causality(
    models: dict[str, nn.Module],
    qouts: dict[str, dict[str, Any]],
    gates: dict[str, Any],
    core_smoke: dict[str, Any],
    s4_live_outs: dict[str, dict[str, Any]],
    dev: torch.device,
) -> dict[str, Any]:
    violations: list[str] = []
    suite = build_stress_suite(209)

    # 6a. S4 silent trajectory (dt=0..11): I2 & I4 retain >= 95%, I0 & I1 decay > 95%
    smoke_ratios: dict[str, dict[str, Any]] = {}
    live_ratios: dict[str, dict[str, Any]] = {}
    s4_te_sp = suite["S4"]["test"]
    for arm in ARMS_1_18:
        curve_sm = core_smoke["stage_1_18_2"]["s4_silent_trajectory"][arm]
        if len(curve_sm) < 12 or int(curve_sm[0]["dt"]) != 0 or int(curve_sm[11]["dt"]) != 11:
            violations.append(f"Law6 core_smoke {arm}: expected dt=0..11 in s4_silent_trajectory, got len={len(curve_sm)}")
        else:
            n0 = float(curve_sm[0]["per_oct_norm_mean"])
            n11 = float(curve_sm[11]["per_oct_norm_mean"])
            ratio = n11 / max(n0, 1e-12)
            smoke_ratios[arm] = {"dt0_norm": n0, "dt11_norm": n11, "ratio_dt11_over_dt0": ratio}
            if arm in ("I2", "I4") and ratio < 0.95:
                violations.append(f"Law6 core_smoke {arm}: S4 per_oct_norm_mean ratio={ratio:.4f} < 0.95 (silent collapse)")
            if arm in ("I0", "I1") and ratio >= 0.05:
                violations.append(f"Law6 core_smoke {arm}: expected >95% collapse (ratio < 0.05), got {ratio:.4f}")

        o4 = s4_live_outs[arm]
        curve_live = _compute_s4_silent_trajectory_1_18(
            models[arm],
            o4["v_hat_seq"],
            o4["per_oct_norms"],
            o4["mix_norms"],
            s4_te_sp,
            o4["logits"],
            dev,
            v_seq_obs=o4.get("v_seq_obs"),
        )
        if len(curve_live) < 12 or int(curve_live[0]["dt"]) != 0 or int(curve_live[11]["dt"]) != 11:
            violations.append(f"Law6 live {arm}: expected dt=0..11 in S4 trajectory")
        else:
            ln0 = float(curve_live[0]["per_oct_norm_mean"])
            ln11 = float(curve_live[11]["per_oct_norm_mean"])
            lratio = ln11 / max(ln0, 1e-12)
            live_ratios[arm] = {"dt0_norm": ln0, "dt11_norm": ln11, "ratio_dt11_over_dt0": lratio}
            if arm in ("I2", "I4") and lratio < 0.95:
                violations.append(f"Law6 live {arm}: S4 per_oct_norm_mean ratio={lratio:.4f} < 0.95")
            if arm in ("I0", "I1") and lratio >= 0.05:
                violations.append(f"Law6 live {arm}: expected >95% collapse (ratio < 0.05), got {lratio:.4f}")

    # 6b. Live future_peek_max == 0.0 and y_test_scramble_gap == 0.0
    future_peek_by_arm: dict[str, float] = {}
    scramble_by_arm: dict[str, float] = {}
    rng_sc = np.random.default_rng(209 + 9991)

    for arm in ARMS_1_18:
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
            l_ref = run_o1_cabinet_1_18(m, x0, rm0, qouts[arm], arm, gates, check_spd_steps=False)["logits"]
            l_prt = run_o1_cabinet_1_18(m, xp, rm0, qouts[arm], arm, gates, check_spd_steps=False)["logits"]
            fp_arm = max(fp_arm, float(np.max(np.abs(l_ref[:, :6] - l_prt[:, :6]))))

            orig_tg = sp.targets.copy()
            sp.targets = rng_sc.permutation(orig_tg.reshape(-1)).reshape(orig_tg.shape)
            inp_sc = prepare_stress_inputs(sp, dev)
            l_sc = run_o1_cabinet_1_18(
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
        "s4_silent_norm_core_smoke": smoke_ratios,
        "s4_silent_norm_live": live_ratios,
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

    all_mods: list[tuple[str, nn.Module]] = [(a, models[a]) for a in ARMS_1_18] + [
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
        if name in ("I1", "I2", "I3", "I4"):
            for req in (
                "C_m",
                "P_km",
                "w_cluster.weight",
                "w_cluster.bias",
                "w_xattn_q.weight",
                "w_xattn_k.weight",
                "w_xattn_v.weight",
                "gamma_attn",
                "theta_q",
            ):
                if req not in pnames:
                    violations.append(f"Law7 {name}: missing {req}")
        if name in ("I2", "I4") and "theta_w" not in pnames:
            violations.append(f"Law7 {name}: missing theta_w")
        if name in ("I3", "I4"):
            for req in ("phi_u", "phi_v", "w_phi_mix.weight", "w_phi_mix.bias", "psi_u", "psi_v", "w_psi_mix.weight", "w_psi_mix.bias"):
                if req not in pnames:
                    violations.append(f"Law7 {name}: missing {req}")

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
# LAW 8 & LAW 9 SUBPROCESS WORKER (RTX 3060, CUDA_VISIBLE_DEVICES=1)
# ==============================================================================
def _run_cuda_rtx3060_worker() -> dict[str, Any]:
    """Executed inside fresh subprocess with CUDA_VISIBLE_DEVICES=1 (NVIDIA GeForce RTX 3060)."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    configure_determinism(209)
    gates = json.loads((PKG_DIR / "gates.json").read_text())
    from imm_kernels.persistent_cabinet_cuda import run_o1_cabinet_cuda
    from imm_v1_17_core.bench_cuda_1_17_3 import _run_unit_checks as _run_unit_117
    from imm_v1_17_core.cabinets_1_17 import load_or_build_v117_models
    from imm_v1_17_core.pool_jobs import load_gates as load_v117_gates
    from imm_v1_18_core.bench_cuda_1_18_3 import _run_unit_checks as _run_unit_118

    dev = set_device("cuda:0")
    gpu_name = torch.cuda.get_device_name(dev)
    allow_tf32_matmul = bool(torch.backends.cuda.matmul.allow_tf32)
    allow_tf32_cudnn = bool(torch.backends.cudnn.allow_tf32)

    ck18 = torch.load(CKPT_209_PATH, map_location="cpu", weights_only=True)
    v117_ckpt = Path(gates["v117_ckpt_dir"]) / "seed_209.pt"
    models = {
        "I1": load_i1_model(v117_ckpt, dev, gates=gates),
        "I4": build_arm_model("I4", gates, dev),
    }
    models["I4"].load_state_dict(ck18["I4"])
    for p in models["I4"].parameters():
        p.requires_grad_(False)
    models["I4"].eval()
    qouts = {arm: calibrate_qout_for_model(models[arm]) for arm in ("I1", "I4")}

    suite = build_stress_suite(209)
    test_in = {sk: prepare_stress_inputs(suite[sk]["test"], dev) for sk in ("S1", "S2", "S3", "S4")}

    violations_law9: list[str] = []
    violations_law8_compat: list[str] = []
    if gpu_name != "NVIDIA GeForce RTX 3060":
        violations_law9.append(f"Expected NVIDIA GeForce RTX 3060, got {gpu_name!r}")
    if allow_tf32_matmul or allow_tf32_cudnn:
        violations_law9.append(f"allow_tf32 not False: matmul={allow_tf32_matmul}, cudnn={allow_tf32_cudnn}")

    # 9.1 Unit tests (chol8 & monoid I1/I4)
    unit_118 = _run_unit_118(models, dev)
    if unit_118["chol8"]["inv_max_diff"] > 1e-4 or unit_118["chol8"]["sol_max_diff"] > 1e-4:
        violations_law9.append(f"chol8 unit check failed: {unit_118['chol8']}")
    for arm in ("I1", "I4"):
        if unit_118[arm]["v_max_diff"] > 1e-4 or unit_118[arm]["j_max_diff"] > 1e-4:
            violations_law9.append(f"{arm} monoid unit check failed: {unit_118[arm]}")

    # 9.2 O(1) byte invariance, future_peek, repeat_gap, S1..S4 + T=512 parity
    o1_bytes: dict[str, Any] = {}
    future_peek_max = 0.0
    repeat_gap = 0.0
    parity_rows: dict[str, dict[str, Any]] = {"I1": {}, "I4": {}}

    for arm in ("I1", "I4"):
        m, qo = models[arm], qouts[arm]
        sizes: dict[str, int] = {}
        for t_len in (1, 12, 48, 512, 2048, 4096):
            xb = torch.randint(10, 50, (1, t_len, 16), device=dev)
            rmb = torch.zeros((1, t_len), dtype=torch.bool, device=dev)
            ob = run_o1_cabinet_cuda(m, xb, rmb, qo, arm, gates=gates, check_spd_steps=False)
            sizes[f"T{t_len}"] = int(ob["o1_state_bytes"])
        bdiff = max(sizes.values()) - min(sizes.values())
        o1_bytes[arm] = {"sizes": sizes, "byte_diff": bdiff}
        if bdiff != 0 or any(v != 26201 for v in sizes.values()):
            violations_law9.append(f"{arm} CUDA O(1) byte invariance failed: {sizes}")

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
            ref_out = run_o1_cabinet_1_18(m, tok, rm, qo, arm, gates, check_spd_steps=True)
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
                violations_law9.append(f"{arm} {sk} CUDA parity failed: {row}")

    # 2A_T512 on RTX 3060
    rng_2a = np.random.default_rng(209 * 1000003 + 11803)
    n_2a = int(gates.get("n_2a", 24))
    sp512 = _build_2a_split(512, n_2a, rng_2a)
    inp512 = prepare_stress_inputs(sp512, dev)
    tok512, rm512 = inp512["stream_tokens"], inp512["reset_mask"]
    for arm in ("I1", "I4"):
        m, qo = models[arm], qouts[arm]
        ref_2 = run_o1_cabinet_1_18(m, tok512, rm512, qo, arm, gates, check_spd_steps=True)
        cu_2 = run_o1_cabinet_cuda(m, tok512, rm512, qo, arm, gates=gates, check_spd_steps=True)
        cu_2_rep = run_o1_cabinet_cuda(m, tok512, rm512, qo, arm, gates=gates, check_spd_steps=False)
        c_lg = np.asarray(cu_2["logits"], dtype=np.float64)
        r_lg = np.asarray(ref_2["logits"], dtype=np.float64)
        repeat_gap = max(repeat_gap, float(np.max(np.abs(c_lg - np.asarray(cu_2_rep["logits"], dtype=np.float64)))))
        amm_eval = int(((c_lg.argmax(axis=-1) != r_lg.argmax(axis=-1)) & sp512.eval_mask).sum())
        acc_c = float(nll_acc_from_logits(c_lg, sp512.targets, mask=sp512.eval_mask)["acc"])
        acc_r = float(nll_acc_from_logits(r_lg, sp512.targets, mask=sp512.eval_mask)["acc"])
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
        parity_rows[arm]["2A_T512"] = row
        if amm_eval != 0 or acc_c < acc_r or mean_diff > 1e-4 or nan_cnt != 0:
            violations_law9.append(f"{arm} 2A_T512 CUDA parity failed: {row}")

    allow_tf32_post = {
        "matmul": bool(torch.backends.cuda.matmul.allow_tf32),
        "cudnn": bool(torch.backends.cudnn.allow_tf32),
    }
    if allow_tf32_post["matmul"] or allow_tf32_post["cudnn"]:
        violations_law9.append(f"allow_tf32 drifted post-run: {allow_tf32_post}")
    if future_peek_max != 0.0:
        violations_law9.append(f"CUDA future_peek_max={future_peek_max} != 0.0")
    if repeat_gap != 0.0:
        violations_law9.append(f"CUDA repeat_gap={repeat_gap} != 0.0")

    # Law 8 v1.17 Backward Compat check (bench_cuda_1_17_3 unit + H1/H5 S1..S4 stream check)
    v117_gates = load_v117_gates()
    m117_all, q117_all, _ = load_or_build_v117_models(209, False, v117_gates, dev)
    m117 = {"H1": m117_all["H1"], "H5": m117_all["H5"]}
    unit_117 = _run_unit_117(m117, dev)
    if unit_117["chol8"]["inv_max_diff"] > 1e-4 or unit_117["chol8"]["sol_max_diff"] > 1e-4:
        violations_law8_compat.append(f"v1.17 chol8 unit check failed: {unit_117['chol8']}")
    for arm17 in ("H1", "H5"):
        if unit_117[arm17]["v_max_diff"] > 1e-4 or unit_117[arm17]["j_max_diff"] > 1e-4:
            violations_law8_compat.append(f"v1.17 {arm17} monoid unit check failed: {unit_117[arm17]}")

    v117_stream_parity: dict[str, dict[str, Any]] = {"H1": {}, "H5": {}}
    for arm17 in ("H1", "H5"):
        m17, q17 = m117[arm17], q117_all[arm17]
        for sk in ("S1", "S2", "S3", "S4"):
            sp = suite[sk]["test"]
            tok, rm = test_in[sk]["stream_tokens"], test_in[sk]["reset_mask"]
            ref_17 = run_o1_cabinet_1_17(m17, tok, rm, q17, arm17, v117_gates, check_spd_steps=True)
            cu_17 = run_o1_cabinet_cuda(m17, tok, rm, q17, arm17, gates=v117_gates, check_spd_steps=True)
            c_lg = np.asarray(cu_17["logits"], dtype=np.float64)
            r_lg = np.asarray(ref_17["logits"], dtype=np.float64)
            amm_eval = int(((c_lg.argmax(axis=-1) != r_lg.argmax(axis=-1)) & sp.eval_mask).sum())
            mean_diff = float(np.abs(c_lg - r_lg).mean())
            nan_cnt = int(cu_17["nan_inf_count"])
            v117_stream_parity[arm17][sk] = {
                "argmax_mismatch_eval": amm_eval,
                "mean_logit_diff": mean_diff,
                "nan_inf_count": nan_cnt,
            }
            if amm_eval != 0 or mean_diff >= 1e-4 or nan_cnt != 0:
                violations_law8_compat.append(f"v1.17 {arm17} {sk} compat failed: {v117_stream_parity[arm17][sk]}")

    return {
        "gpu_name": gpu_name,
        "allow_tf32_matmul": allow_tf32_post["matmul"],
        "allow_tf32_cudnn": allow_tf32_post["cudnn"],
        "unit_118": unit_118,
        "o1_bytes": o1_bytes,
        "future_peek_max": future_peek_max,
        "repeat_gap": repeat_gap,
        "parity": parity_rows,
        "violations_law9": violations_law9,
        "v117_compat": {
            "unit_117": unit_117,
            "stream_parity": v117_stream_parity,
            "violations": violations_law8_compat,
        },
    }


# ==============================================================================
# LAW 8: Baseline SHA-256 Purity (104/104) + v1.17 Backward Compat
# ==============================================================================
def check_law8_baseline_sha256_and_compat(rtx3060_res: dict[str, Any]) -> dict[str, Any]:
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
    if checked != 104 or len(manifest["files"]) != 104:
        violations.append(f"Expected 104 baseline files, checked={checked}, manifest={len(manifest['files'])}")

    v117_compat = rtx3060_res.get("v117_compat", {})
    for err in v117_compat.get("violations", ["v1.17 compat check did not run"]):
        violations.append(f"Law8 v1.17 compat: {err}")

    return {
        "passed": len(violations) == 0 and checked == 104,
        "violations": violations,
        "checked_files": checked,
        "expected_files": len(manifest["files"]),
        "v117_compat": v117_compat,
    }


# ==============================================================================
# LAW 9: Locked Persistent CUDA Kernel Parity (RTX 3060, GPU 1)
# ==============================================================================
def check_law9_persistent_cuda_ieee_parity(cuda_smoke: dict[str, Any], rtx3060_res: dict[str, Any]) -> dict[str, Any]:
    violations: list[str] = []

    comp = cuda_smoke.get("compute", {})
    if comp.get("gpu_name") != "NVIDIA GeForce RTX 3060":
        violations.append(f"Law9 cuda_smoke gpu_name={comp.get('gpu_name')!r} != 'NVIDIA GeForce RTX 3060'")
    if float(cuda_smoke.get("repeat_gap", -1.0)) != 0.0:
        violations.append(f"Law9 cuda_smoke repeat_gap={cuda_smoke.get('repeat_gap')} != 0.0")
    if float(cuda_smoke.get("future_peek_max", -1.0)) != 0.0:
        violations.append(f"Law9 cuda_smoke future_peek_max={cuda_smoke.get('future_peek_max')} != 0.0")

    for arm in ("I1", "I4"):
        aud = cuda_smoke["o1_byte_audits"][arm]
        if int(aud["byte_diff"]) != 0 or any(int(v) != 26201 for v in aud["sizes"].values()):
            violations.append(f"Law9 cuda_smoke {arm} o1_byte_audits={aud}")

    unit = cuda_smoke.get("monoid_unit_tests", {})
    if unit.get("chol8", {}).get("inv_max_diff", 1.0) > 1e-4 or unit.get("chol8", {}).get("sol_max_diff", 1.0) > 1e-4:
        violations.append(f"Law9 cuda_smoke chol8 unit failed: {unit.get('chol8')}")
    for arm in ("I1", "I4"):
        if unit.get(arm, {}).get("v_max_diff", 1.0) > 1e-4 or unit.get(arm, {}).get("j_max_diff", 1.0) > 1e-4:
            violations.append(f"Law9 cuda_smoke {arm} monoid unit failed: {unit.get(arm)}")

    gs = cuda_smoke["gates_summary"]
    if int(gs["argmax_mismatch_eval_total"]) != 0:
        violations.append(f"Law9 cuda_smoke argmax_mismatch_eval_total={gs['argmax_mismatch_eval_total']}")
    if float(gs["min_acc_diff_cuda_minus_ref"]) < 0.0:
        violations.append(f"Law9 cuda_smoke min_acc_diff={gs['min_acc_diff_cuda_minus_ref']} < 0.0")
    if float(gs["max_mean_logit_diff"]) > 1e-4:
        violations.append(f"Law9 cuda_smoke max_mean_logit_diff={gs['max_mean_logit_diff']} > 1e-4")
    if int(gs["nan_inf_count_total"]) != 0:
        violations.append(f"Law9 cuda_smoke nan_inf_count_total={gs['nan_inf_count_total']} != 0")
    if float(gs.get("repeat_gap_cuda_deterministic", -1.0)) != 0.0:
        violations.append(f"Law9 cuda_smoke repeat_gap_cuda_deterministic={gs.get('repeat_gap_cuda_deterministic')} != 0.0")

    # T=4096 latency & VRAM audit
    t4096_sp = cuda_smoke["horizon_2a"]["T4096"]["speed"]
    i1_ms = float(t4096_sp["I1_cuda"]["min_ms"])
    i1_vram = float(t4096_sp["I1_cuda"]["peak_vram_mib"])
    i4_ms = float(t4096_sp["I4_cuda"]["min_ms"])
    i4_vram = float(t4096_sp["I4_cuda"]["peak_vram_mib"])
    ctf_ms = float(t4096_sp["CausalTF-RoPE-Fair"]["min_ms"])
    ctf_vram = float(t4096_sp["CausalTF-RoPE-Fair"]["peak_vram_mib"])
    if not (i1_ms < ctf_ms):
        violations.append(f"Law9 T4096 I1_cuda={i1_ms:.2f}ms >= CausalTF={ctf_ms:.2f}ms")
    if i1_vram > 1978.0 or i4_vram > 1978.0:
        violations.append(f"Law9 T4096 VRAM > 1978 MiB: I1={i1_vram}, I4={i4_vram}")

    for err in rtx3060_res.get("violations_law9", []):
        violations.append(f"Law9 live RTX3060: {err}")

    return {
        "passed": len(violations) == 0,
        "violations": violations,
        "cuda_smoke_summary": gs,
        "t4096_crossover": {
            "I1_cuda_ms": i1_ms,
            "I1_cuda_vram_mib": i1_vram,
            "I4_cuda_ms": i4_ms,
            "I4_cuda_vram_mib": i4_vram,
            "CausalTF_ms": ctf_ms,
            "CausalTF_vram_mib": ctf_vram,
        },
        "live_rtx3060": {
            k: v for k, v in rtx3060_res.items() if k != "v117_compat"
        },
    }


# ==============================================================================
# LAW 10: Bayes-Oracle Dominance, 0p Floor Exactness, Symmetric Cal & I0/I1 Parity
# ==============================================================================
def check_law10_bayes_dominance_and_floors(
    models: dict[str, nn.Module],
    qouts: dict[str, dict[str, Any]],
    gates: dict[str, Any],
    core_smoke: dict[str, Any],
    dev: torch.device,
) -> dict[str, Any]:
    violations: list[str] = []

    # 10a. Symmetric P_out orthonormality
    p_out_ortho_err: dict[str, float] = {}
    eye8 = torch.eye(N_STATES, device=dev, dtype=torch.float32)
    for arm in ARMS_1_18:
        p_out = qouts[arm]["p_out"].to(device=dev, dtype=torch.float32)
        qo_v = calibrate_qout_v118(models[arm], arm, None, gates)["p_out"].to(device=dev, dtype=torch.float32)
        ortho_err = float((p_out @ p_out.T - eye8).abs().max().item())
        compat_err = float((p_out - qo_v).abs().max().item())
        p_out_ortho_err[arm] = ortho_err
        if p_out.shape != (N_STATES, D_STATE) or ortho_err > 1e-5 or compat_err != 0.0:
            violations.append(f"Law10 {arm}: P_out shape={tuple(p_out.shape)}, ortho_err={ortho_err}, compat_err={compat_err}")

    # 10b. Live I0 vs v1.16 G0 and I1 vs v1.17 H5 bit-exact parity
    suite = build_stress_suite(209)
    i0_g0_max_diff = 0.0
    i1_h5_max_diff = 0.0
    for sk in ("S1", "S2", "S3", "S4"):
        inp = prepare_stress_inputs(suite[sk]["test"], dev)
        l_i0 = run_o1_cabinet_1_18(models["I0"], inp["stream_tokens"], inp["reset_mask"], qouts["I0"], "I0", gates)["logits"]
        l_g0 = run_o1_cabinet_1_16(models["I0"], inp["stream_tokens"], inp["reset_mask"], qouts["I0"], "G0", gates)["logits"]
        i0_g0_max_diff = max(i0_g0_max_diff, float(np.max(np.abs(l_i0 - l_g0))))

        l_i1 = run_o1_cabinet_1_18(models["I1"], inp["stream_tokens"], inp["reset_mask"], qouts["I1"], "I1", gates)["logits"]
        l_h5 = run_o1_cabinet_1_17(models["I1"], inp["stream_tokens"], inp["reset_mask"], qouts["I1"], "H5", gates)["logits"]
        i1_h5_max_diff = max(i1_h5_max_diff, float(np.max(np.abs(l_i1 - l_h5))))

    sm_g0_diff = float(core_smoke.get("g0_n7_parity_diff", -1.0))
    sm_i1_diff = float(core_smoke.get("i1_h5_parity_diff", -1.0))
    if i0_g0_max_diff != 0.0:
        violations.append(f"Law10 live I0 vs G0 logit diff={i0_g0_max_diff} != 0.0")
    if i1_h5_max_diff != 0.0:
        violations.append(f"Law10 live I1 vs H5 logit diff={i1_h5_max_diff} != 0.0")
    if sm_g0_diff != 0.0:
        violations.append(f"Law10 core_smoke g0_n7_parity_diff={sm_g0_diff} != 0.0")
    if sm_i1_diff != 0.0:
        violations.append(f"Law10 core_smoke i1_h5_parity_diff={sm_i1_diff} != 0.0")

    # 10c. 0p floors exactness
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

    # 10d. Bayes-Oracle dominance (composite & slices across 1.18:1 and 1.18:2)
    bayes_comp = float(core_smoke["baselines_ref"]["Bayes-Oracle"]["test_composite"])
    if not (0.75 <= bayes_comp <= 0.90):
        violations.append(f"Law10 Bayes-Oracle composite={bayes_comp} outside expected ~0.82 band")
    for an, ad in core_smoke["stage_1_18_1"].items():
        if bayes_comp <= float(ad["test_composite"]):
            violations.append(f"Law10 Bayes composite={bayes_comp:.4f} <= {an}={float(ad['test_composite']):.4f}")
    for rname in ("GatedDeltaNet-Fair", "CausalTF-RoPE-Fair"):
        rc = float(core_smoke["baselines_ref"][rname]["test_composite"])
        if bayes_comp <= rc:
            violations.append(f"Law10 Bayes composite={bayes_comp:.4f} <= {rname}={rc:.4f}")

    min_bayes_margin = float("inf")
    bayes_sl = core_smoke["baselines_ref"]["Bayes-Oracle"]["slices"]
    floors = {k: core_smoke["baselines_ref"][k]["slices"] for k in ("0p-Majority", "0p-ActionMarginal")}
    for sk, subd in bayes_sl.items():
        for sl_name, bd in subd.items():
            if not (isinstance(bd, dict) and "acc" in bd):
                continue
            b_acc = float(bd["acc"])
            for an, ad in core_smoke["stage_1_18_1"].items():
                a_acc = float(ad["test_slices"][sk][sl_name]["acc"])
                min_bayes_margin = min(min_bayes_margin, b_acc - a_acc)
                if b_acc < a_acc - 1e-3:
                    violations.append(f"Law10 1.18:1 {sk}.{sl_name}: Bayes={b_acc:.4f} < {an}={a_acc:.4f}")
            for fn, fd in floors.items():
                f_acc = float(fd[sk][sl_name]["acc"])
                min_bayes_margin = min(min_bayes_margin, b_acc - f_acc)
                if b_acc < f_acc - 1e-3:
                    violations.append(f"Law10 1.18:1 {sk}.{sl_name}: Bayes={b_acc:.4f} < {fn}={f_acc:.4f}")

    s2_diag = core_smoke["stage_1_18_2"]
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
        "live_i0_g0_max_diff": i0_g0_max_diff,
        "live_i1_h5_max_diff": i1_h5_max_diff,
        "core_smoke_g0_n7_parity_diff": sm_g0_diff,
        "core_smoke_i1_h5_parity_diff": sm_i1_diff,
        "live_0p_floor_max_diff": max_floor_diff,
        "bayes_test_composite": bayes_comp,
        "min_bayes_margin": float(min_bayes_margin),
    }


# ==============================================================================
# LAW 11: Val-Only Selection & Promotion AST, ddof=1, No NaN/Inf, Flags, _REPEAT_IGNORE_KEYS
# ==============================================================================
def _check_all_finite(obj: Any, path: str, errs: list[str]) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            _check_all_finite(v, f"{path}.{k}", errs)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _check_all_finite(v, f"{path}[{i}]", errs)
    elif isinstance(obj, float) and not math.isfinite(obj):
        errs.append(f"Non-finite float at {path}: {obj}")


def check_law11_val_selection_and_gates(
    gates: dict[str, Any],
    core_smoke: dict[str, Any],
    cuda_smoke: dict[str, Any],
) -> dict[str, Any]:
    violations: list[str] = []
    val_sel_rhs: dict[str, str] = {}

    # 11a. AST-verify pool_jobs.py and runner_1_18.py i_star = max(...) selection key,
    #      promotion gate vs I0, ddof=1, allow_nan=False, public_beat_claim=False, is_general_model=False
    for fname, fn_name, expected_key in (
        ("pool_jobs.py", "aggregate_and_judge", "val_composite_mean"),
        ("runner_1_18.py", "run_seed_1_18_core", "val_composite"),
    ):
        tree = ast.parse((PKG_DIR / fname).read_text(), filename=fname)
        found_istar = False
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == fn_name:
                for sub in ast.walk(node):
                    if (
                        isinstance(sub, ast.Assign)
                        and len(sub.targets) == 1
                        and isinstance(sub.targets[0], ast.Name)
                        and sub.targets[0].id == "i_star"
                    ):
                        found_istar = True
                        rhs_src = ast.unparse(sub.value)
                        val_sel_rhs[f"{fname}:{fn_name}"] = rhs_src
                        if not isinstance(sub.value, ast.Call) or getattr(sub.value.func, "id", None) != "max":
                            violations.append(f"Law11 AST {fname}:{sub.lineno}: i_star is not max(...): `{rhs_src}`")
                        if expected_key not in rhs_src or "test" in rhs_src.lower():
                            violations.append(f"Law11 AST {fname}:{sub.lineno}: i_star uses `{rhs_src}`")
        if not found_istar:
            violations.append(f"Law11 AST {fname}: missing i_star assignment in {fn_name}")

    pool_tree = ast.parse((PKG_DIR / "pool_jobs.py").read_text(), filename="pool_jobs.py")
    found_promote = False
    std_calls = 0
    dumps_calls = 0
    for node in ast.walk(pool_tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id == "promote_ok":
                found_promote = True
                p_src = ast.unparse(node.value)
                for req in ("i_star != 'I0'", "wilcoxon_p_vs_i0", "promote_p_max", "min_slice_diff_4slice_vs_i0", "promote_min_slice_diff", "repeat_gap"):
                    if req not in p_src:
                        violations.append(f"Law11 AST pool_jobs.py:{node.lineno}: promote_ok missing `{req}` in `{p_src}`")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "std":
            std_calls += 1
            kw = {k.arg: ast.unparse(k.value) for k in node.keywords if k.arg}
            if kw.get("ddof") != "1":
                violations.append(f"Law11 AST pool_jobs.py:{node.lineno}: np.std without ddof=1: {ast.unparse(node)}")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "dumps":
            dumps_calls += 1
            kw = {k.arg: ast.unparse(k.value) for k in node.keywords if k.arg}
            if kw.get("allow_nan") != "False":
                violations.append(f"Law11 AST pool_jobs.py:{node.lineno}: json.dumps without allow_nan=False")
    if not found_promote:
        violations.append("Law11 AST pool_jobs.py: missing promote_ok")
    if std_calls == 0 or dumps_calls == 0:
        violations.append(f"Law11 AST pool_jobs.py: std_calls={std_calls}, dumps_calls={dumps_calls}")

    # Check bench_cuda_1_18_3.py np.std(..., ddof=1)
    bench_tree = ast.parse((PKG_DIR / "bench_cuda_1_18_3.py").read_text(), filename="bench_cuda_1_18_3.py")
    for node in ast.walk(bench_tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "std":
            kw = {k.arg: ast.unparse(k.value) for k in node.keywords if k.arg}
            if kw.get("ddof") != "1":
                violations.append(f"Law11 AST bench_cuda_1_18_3.py:{node.lineno}: np.std without ddof=1")

    # 11b. gate_hash, flags, and non-empty numeric gates.json contract
    if not gates:
        violations.append("Law11 gates.json is empty")
    expected_gate_hash = hashlib.sha256((PKG_DIR / "gates.json").read_bytes()).hexdigest()
    required_gates = {
        "stage": "v1_18_core",
        "seeds": [51, 52, 53, 54, 55, 56, 57, 58, 59, 60],
        "repeat_seed": 51,
        "blind_seed": 8,
        "smoke_seed": 209,
        "param_band_non_emb": [83600, 92400],
        "min_d_ff": 64,
        "min_d_ff_kv": 32,
        "pos_emb": 0,
        "promote_p_max": 0.05,
        "promote_min_slice_diff": -0.005,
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
    _check_all_finite(gates, "gates", violations)
    _check_all_finite(core_smoke, "core_smoke", violations)
    _check_all_finite(cuda_smoke, "cuda_smoke", violations)

    for tag, doc in (("core_smoke", core_smoke), ("cuda_smoke", cuda_smoke)):
        if doc.get("public_beat_claim") is not False:
            violations.append(f"Law11 {tag}: public_beat_claim={doc.get('public_beat_claim')} != False")
        if doc.get("is_general_model") is not False:
            violations.append(f"Law11 {tag}: is_general_model={doc.get('is_general_model')} != False")
        if doc.get("gate_hash") != expected_gate_hash:
            violations.append(f"Law11 {tag}: gate_hash={doc.get('gate_hash')} != {expected_gate_hash}")

    # 11c. Verify _REPEAT_IGNORE_KEYS covers every timing/VRAM/path key in seed_209_cuda_smoke.json & seed_209_core_smoke.json
    unignored_timing_vram_path: list[str] = []

    def _scan_keys(obj: Any, path: str) -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                p = f"{path}.{k}" if path else k
                kl = k.lower()
                is_jitter = (
                    kl.endswith("_ms")
                    or "_ms_" in kl
                    or "vram" in kl
                    or "wall_clock" in kl
                    or "ckpt_path" in kl
                    or "speedup" in kl
                    or "ratio_vs_ctf" in kl
                    or kl in ("compute", "repeat", "samples_ms")
                )
                if is_jitter and k not in _REPEAT_IGNORE_KEYS:
                    unignored_timing_vram_path.append(p)
                _scan_keys(v, p)
        elif isinstance(obj, list):
            for idx, v in enumerate(obj):
                _scan_keys(v, f"{path}[{idx}]")

    _scan_keys(cuda_smoke, "cuda_smoke")
    _scan_keys(core_smoke, "core_smoke")
    if unignored_timing_vram_path:
        violations.append(f"Law11 _REPEAT_IGNORE_KEYS missing keys: {unignored_timing_vram_path}")

    # Simulate perturbed timing/VRAM/path in cuda_smoke -> _max_json_diff must be 0.0
    cuda_perturbed = copy.deepcopy(cuda_smoke)
    cuda_perturbed["wall_clock_s"] = 9999.0
    cuda_perturbed["peak_vram_mib"] = 1234.5
    cuda_perturbed["repeat"] = True
    cuda_perturbed["compute"]["gpu_name"] = "Perturbed"
    cuda_perturbed["horizon_2a"]["T4096"]["speed"]["I1_cuda"]["min_ms"] = 888.8
    cuda_perturbed["horizon_2a"]["T4096"]["speed"]["I1_cuda"]["samples_ms"] = [1.0, 2.0]
    cuda_perturbed["s1_s4_parity"]["I1"]["S1"]["cuda_min_ms"] = 777.7
    sim_gap, sim_path = _max_json_diff(cuda_smoke, cuda_perturbed)
    if sim_gap != 0.0:
        violations.append(f"Law11 _max_json_diff perturbed timing test failed: gap={sim_gap} at {sim_path}")

    return {
        "passed": len(violations) == 0,
        "violations": violations,
        "gate_hash": expected_gate_hash,
        "val_only_i_star_rhs": val_sel_rhs,
        "repeat_ignore_keys_count": len(_REPEAT_IGNORE_KEYS),
        "simulated_cuda_repeat_jitter_diff": float(sim_gap),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--cuda-rtx3060-worker", action="store_true")
    args = p.parse_args()

    if args.cuda_rtx3060_worker:
        res = _run_cuda_rtx3060_worker()
        print("__RTX3060_JSON__:" + json.dumps(res, allow_nan=False))
        sys.exit(0 if (len(res["violations_law9"]) == 0 and len(res["v117_compat"]["violations"]) == 0) else 1)

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    configure_determinism(209)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    dev = set_device("cuda:0" if torch.cuda.is_available() else "cpu")
    gates = json.loads((PKG_DIR / "gates.json").read_text())
    core_smoke = json.loads(CORE_SMOKE_PATH.read_text())
    cuda_smoke = json.loads(CUDA_SMOKE_PATH.read_text())

    models, qouts, dn, tf = _load_all_models(gates, dev)

    print("[Pre-Pool 1.18.1] Running Law 1...", flush=True)
    l1 = check_law1_identical_inputs(models, qouts, dn, tf, gates, dev)
    s3_live_outs = l1.pop("_s3_live_outs")
    s4_live_outs = l1.pop("_s4_live_outs")
    t2048_live_outs = l1.pop("_t2048_live_outs")
    print(f"[Pre-Pool 1.18.1] Law 1 done: passed={l1['passed']}", flush=True)

    # Spawn fresh RTX 3060 (CUDA_VISIBLE_DEVICES=1) worker for Law 8 v1.17 compat & Law 9 parity
    print("[Pre-Pool 1.18.1] Launching RTX 3060 (GPU 1) worker for Law 8 compat & Law 9...", flush=True)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "1"
    proc = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--cuda-rtx3060-worker"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    marker = "__RTX3060_JSON__:"
    json_line = next((ln[len(marker) :] for ln in proc.stdout.splitlines() if ln.startswith(marker)), "")
    if json_line:
        rtx3060_res = json.loads(json_line)
    else:
        rtx3060_res = {
            "violations_law9": [f"RTX 3060 worker failed (rc={proc.returncode}): {proc.stderr[-1000:]}"],
            "v117_compat": {"violations": [f"RTX 3060 worker produced no JSON (rc={proc.returncode})"]},
        }

    results: dict[str, Any] = {"law1_identical_input": l1}
    checks = [
        ("law2_zero_oracle_ast", lambda: check_law2_zero_oracle_ast()),
        ("law3_zero_scaffold_ast_and_grads", lambda: check_law3_zero_scaffold_ast(models, gates, dev)),
        ("law4_congruent_spd_ci", lambda: check_law4_congruent_spd_ci(core_smoke, s3_live_outs, t2048_live_outs)),
        ("law5_o1_streaming_byte_invariance", lambda: check_law5_o1_bytes(models, qouts, gates, core_smoke, cuda_smoke, dev, t2048_live_outs)),
        ("law6_silent_norm_and_causality", lambda: check_law6_silent_norm_and_causality(models, qouts, gates, core_smoke, s4_live_outs, dev)),
        ("law7_active_param_parity", lambda: check_law7_param_parity(models, dn, tf, gates)),
        ("law8_baseline_sha256_and_v117_compat", lambda: check_law8_baseline_sha256_and_compat(rtx3060_res)),
        ("law9_persistent_cuda_ieee_parity", lambda: check_law9_persistent_cuda_ieee_parity(cuda_smoke, rtx3060_res)),
        ("law10_bayes_dominance_and_0p_floors", lambda: check_law10_bayes_dominance_and_floors(models, qouts, gates, core_smoke, dev)),
        ("law11_val_only_selection_ast_and_gates", lambda: check_law11_val_selection_and_gates(gates, core_smoke, cuda_smoke)),
    ]
    for name, fn in checks:
        print(f"[Pre-Pool 1.18.1] Running {name}...", flush=True)
        res_i = fn()
        results[name] = res_i
        print(f"[Pre-Pool 1.18.1] {name} done: passed={res_i['passed']}", flush=True)

    all_violations: list[str] = []
    for k, v in results.items():
        all_violations.extend(f"[{k}] {err}" for err in v["violations"])

    status = "PASS" if len(all_violations) == 0 else "FAIL"
    report = {
        "stage": "v1_18_core_prepool_gatekeeper",
        "device": str(dev),
        "gpu_name_0": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu",
        "overall_status": status,
        "verdict": status,
        "violations_count": len(all_violations),
        "all_violations": all_violations,
        "laws": results,
    }
    OUT_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON_PATH.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")

    print(f"[Worker V Pre-Pool 1.18.1] overall_status={status} violations_count={report['violations_count']}")
    for k, v in results.items():
        print(f"  - {k}: {'PASS' if v['passed'] else 'FAIL'} (violations={len(v['violations'])})")
    if all_violations:
        for err in all_violations:
            print("  VIOLATION:", err)
        sys.exit(1)
    sys.exit(0)


if __name__ == "__main__":
    main()
