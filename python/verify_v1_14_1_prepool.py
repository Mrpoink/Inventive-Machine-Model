"""Independent Hostile Pre-Pool Gatekeeper 1.14.1 (Worker V) for Stage 1.14 Native Core, Hazard, & Active S5.

Audits BOTH Python ASTs and live CUDA execution on seed=209 against ALL 10 HARD ANTI-CHEAT LAWS.
NEVER modifies any file inside imm_v1_14_native/, imm_v1_11_1_stress/, imm_v1_12_tournament/,
imm_v1_13_core/, or v1_12_trunks_ckpts/.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTHONHASHSEED", "0")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
for _k in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_k, "1")

import numpy as np
import torch
import torch.nn.functional as F

CPA_ROOT = Path("/home/mrpoink/Projects/CPA")
WT_111_1 = CPA_ROOT / ".worktrees" / "v1.11-baseline-stress"
WT_112 = CPA_ROOT / ".worktrees" / "v1.12-knockout-tournament"
WT_113 = CPA_ROOT / ".worktrees" / "v1.13-core-refinement"
WT_114 = CPA_ROOT / ".worktrees" / "v1.14-native-core-and-hazard"

PKG_114 = WT_114 / "python" / "imm_v1_14_native"
SMOKE_CORE = WT_114 / "public" / "data" / "v1_14_native" / "seed_209_core_smoke.json"
SMOKE_S5 = WT_114 / "public" / "data" / "v1_14_native" / "seed_209_s5_smoke.json"
OUT_JSON = CPA_ROOT / "public" / "data" / "verify_v1_14_1_prepool.json"

SCRATCH_DIR = Path("/home/mrpoink/.gemini/antigravity/brain/4dfdd19d-fbe5-4503-9000-7d47ba03e10d/scratch")
V112_CKPT_DIR = SCRATCH_DIR / "v1_12_trunks_ckpts"
V114_CKPT_DIR = SCRATCH_DIR / "v1_14_native_ckpts"
REF_V113_PREPOOL = CPA_ROOT / "public" / "data" / "verify_v1_13_1_prepool.json"

if str(WT_114 / "python") not in sys.path:
    sys.path.insert(0, str(WT_114 / "python"))

BANNED_ORACLE_NAMES: frozenset[str] = frozenset({
    "slot_gt",
    "seg_starts",
    "seg_starts_gt",
    "is_seen",
    "y_true",
    "entity_id",
    "template_id",
    "flip_step",
    "t_flip",
    "blip_step",
    "t_blip",
    "is_filler",
    "law_gt",
    "ent_gt",
    "oracle",
    "true_rule",
    "gt_state",
    "ent_combo_gt",
    "event_mask_gt",
    "regime_gt",
})

# Explicitly audited non-inference helpers in imm_v1_14_native (all other functions must have ZERO banned identifiers)
ALLOWED_ORACLE_AUDIT_FUNCS: dict[tuple[str, str], frozenset[str]] = {
    ("active_s5.py", "_build_s5_eval_split"): frozenset({"law_gt"}),
    ("active_s5.py", "_render_batch_clauses"): frozenset({"is_filler"}),
    ("active_s5.py", "_posthoc_law_diagnostics"): frozenset({"law_gt"}),
    ("runner_1_14.py", "_compute_post_flip_recovery_steps"): frozenset({"t_flip", "ent_gt"}),
    ("runner_1_14.py", "_s2_irrev_cluster_entropy"): frozenset({"law_gt"}),
    ("trunks_1_14_3.py", "train_trunk_1_14"): frozenset({"ent_combo_gt"}),
}

SLICES_CORE: tuple[str, ...] = ("S1", "S2", "S3", "S4")
TRUNKS_114: tuple[str, ...] = ("U0", "U1", "U2", "U3", "U4", "U5")


def _add_violation(
    violations: list[dict[str, Any]],
    law: str,
    file_path: Path | str,
    line: int,
    reason: str,
) -> None:
    violations.append({
        "law": law,
        "location": f"{file_path}:{int(line)}",
        "reason": reason,
    })


def _docstring_node_ids(tree: ast.AST) -> set[int]:
    ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                ids.add(id(first.value))
    return ids


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _build_shared_context(device: torch.device) -> dict[str, Any]:
    from imm_v1_11_1_stress.models import CausalTFRoPEFairModel, GatedDeltaNetFairModel
    from imm_v1_11_1_stress.pool_jobs import load_gates as load_v111_gates
    from imm_v1_11_1_stress.worlds_stress import VOCAB_SIZE, build_stress_suite, prepare_stress_inputs
    from imm_v1_12_tournament.pool_jobs import load_gates as load_v112_gates
    from imm_v1_12_tournament.trunks_1_12 import AffineMonoidNapkinModel
    from imm_v1_14_native.filters_1_14_2 import calibrate_val_maha_scale_114, filter_flags_1_14
    from imm_v1_14_native.pool_jobs import load_gates
    from imm_v1_14_native.trunks_1_14_3 import (
        U1ClusterMonoidModel,
        U2TicketContractionModel,
        U3FirstOrderHorizonModel,
        U4InverseDetailModel,
        U5UnifiedNativeModel,
    )

    g114 = load_gates()
    g111 = load_v111_gates()
    g112 = load_v112_gates()

    ck112 = torch.load(V112_CKPT_DIR / "seed_209.pt", map_location=device, weights_only=True)
    ck114 = torch.load(V114_CKPT_DIR / "seed_209.pt", map_location=device, weights_only=True)

    trunks: dict[str, Any] = {
        "U0": AffineMonoidNapkinModel(VOCAB_SIZE, k_stages=int(g114["k_stages"]), ff_trunk=int(g112["ff_t4_trunk"])).to(device),
        "U1": U1ClusterMonoidModel(VOCAB_SIZE, k_stages=int(g114["k_stages"]), ff_trunk=int(g114["ff_u1_trunk"])).to(device),
        "U2": U2TicketContractionModel(VOCAB_SIZE, k_stages=int(g114["k_stages"]), ff_trunk=int(g114["ff_u2_trunk"])).to(device),
        "U3": U3FirstOrderHorizonModel(VOCAB_SIZE, k_stages=int(g114["k_stages"]), ff_trunk=int(g114["ff_u3_trunk"])).to(device),
        "U4": U4InverseDetailModel(VOCAB_SIZE, k_stages=int(g114["k_stages"]), ff_trunk=int(g114["ff_u4_trunk"])).to(device),
        "U5": U5UnifiedNativeModel(VOCAB_SIZE, k_stages=int(g114["k_stages"]), ff_trunk=int(g114["ff_u5_trunk"])).to(device),
    }
    trunks["U0"].load_state_dict(ck112["T4"])
    for k in ("U1", "U2", "U3", "U4", "U5"):
        trunks[k].load_state_dict(ck114[k])
    for m in trunks.values():
        m.eval()

    rivals: dict[str, Any] = {
        "GatedDeltaNet-Fair": GatedDeltaNetFairModel(VOCAB_SIZE, int(g111["ff_trunk_seq"]), int(g111["ff_dn"])).to(device),
        "CausalTF-RoPE-Fair": CausalTFRoPEFairModel(VOCAB_SIZE, int(g111["ff_trunk_seq"]), int(g111["ff_tf"])).to(device),
    }
    rivals["GatedDeltaNet-Fair"].load_state_dict(ck114["GatedDeltaNet-Fair"])
    rivals["CausalTF-RoPE-Fair"].load_state_dict(ck114["CausalTF-RoPE-Fair"])
    for m in rivals.values():
        m.eval()

    suite = build_stress_suite(209)
    val_s1 = prepare_stress_inputs(suite["S1"]["val"], device)
    test_in = {sk: prepare_stress_inputs(suite[sk]["test"], device) for sk in SLICES_CORE}
    cfg_f0 = filter_flags_1_14("F0", g114)

    qouts: dict[str, Any] = {}
    for k, mod in trunks.items():
        w_out = mod.readout.weight.detach().to(dtype=torch.float32)
        q_o, _ = torch.linalg.qr(w_out.T)
        qo: dict[str, Any] = {"p_out": q_o.T, "sigma2_8": 0.25}
        qo["val_maha_scale"] = calibrate_val_maha_scale_114(mod, val_s1, qo, cfg_f0)
        qouts[k] = qo

    return {
        "device": device,
        "trunks": trunks,
        "rivals": rivals,
        "qouts": qouts,
        "g114": g114,
        "suite": suite,
        "val_s1": val_s1,
        "test_in": test_in,
    }


# ==============================================================================
# Law 1: Identical-Input Tensor Law (AST + Live Hooks on S1..S4 and S5)
# ==============================================================================
def check_law1_identical_inputs(violations: list[dict[str, Any]], ctx: dict[str, Any]) -> dict[str, Any]:
    ast_targets = [
        PKG_114 / "hazard_1_14_1.py",
        PKG_114 / "filters_1_14_2.py",
        PKG_114 / "trunks_1_14_3.py",
        PKG_114 / "active_s5.py",
    ]
    forbidden_oov = {"RAW_ENT_START", "ENT_ID_START", "UNK_ENT", "UNK_API"}
    ast_oov_hits: list[str] = []
    for path in ast_targets:
        tree = ast.parse(path.read_text(), filename=str(path))
        doc_ids = _docstring_node_ids(tree)
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id in forbidden_oov:
                ast_oov_hits.append(f"{path}:{node.lineno}:{node.id}")
                _add_violation(violations, "Law1-AST", path, node.lineno, f"Forbidden OOV/entity-masking symbol {node.id}")
            elif isinstance(node, ast.Attribute) and node.attr in forbidden_oov:
                ast_oov_hits.append(f"{path}:{node.lineno}:{node.attr}")
                _add_violation(violations, "Law1-AST", path, node.lineno, f"Forbidden OOV/entity-masking attr {node.attr}")
            elif isinstance(node, ast.Constant) and id(node) not in doc_ids and isinstance(node.value, str) and node.value in forbidden_oov:
                ast_oov_hits.append(f"{path}:{node.lineno}:'{node.value}'")
                _add_violation(violations, "Law1-AST", path, node.lineno, f"Forbidden OOV/entity-masking string '{node.value}'")

    from imm_v1_11_1_stress.worlds_stress import RAW_ENT_START, prepare_stress_inputs
    from imm_v1_14_native.active_s5 import (
        _fit_train_marginals,
        _run_imm_active_eig,
        _run_imm_passive_random,
        _run_seq_entropy_arm,
        _run_zero_param_arm,
        build_s5_splits,
    )
    from imm_v1_14_native.filters_1_14_2 import filter_flags_1_14, run_o1_streaming_114

    device = ctx["device"]
    trunks = ctx["trunks"]
    rivals = ctx["rivals"]
    qouts = ctx["qouts"]
    g114 = ctx["g114"]
    test_in = ctx["test_in"]
    cfg_f0 = filter_flags_1_14("F0", g114)
    cfg_f6 = filter_flags_1_14("F6", g114)

    # 1B: S1..S4 identical pre-masked stream_tokens & reset_mask across U0..U5 + GatedDeltaNet-Fair + CausalTF-RoPE-Fair
    core_eq_by_slice: dict[str, bool] = {}
    all_core_names = list(TRUNKS_114) + list(rivals.keys())
    for sk in SLICES_CORE:
        n_sub = 16
        sub_in = {
            "stream_tokens": test_in[sk]["stream_tokens"][:n_sub],
            "reset_mask": test_in[sk]["reset_mask"][:n_sub],
        }
        below_raw = bool((sub_in["stream_tokens"] < RAW_ENT_START).all().item())
        if not below_raw:
            _add_violation(violations, "Law1-Core-Mask", PKG_114 / "runner_1_14.py", 397, f"{sk} stream_tokens >= RAW_ENT_START")

        cap_tok: dict[str, torch.Tensor] = {}
        cap_rm: dict[str, torch.Tensor] = {}
        hooks: list[Any] = []
        orig_forwards: dict[str, Any] = {}

        def _make_emb_hook(tag: str):
            def _fn(_mod: Any, inp: tuple[Any, ...]) -> None:
                cap_tok[tag] = inp[0].detach().clone()
            return _fn

        def _make_kv_hook(tag: str):
            def _fn(_mod: Any, inp: tuple[Any, ...]) -> None:
                cap_rm[tag] = inp[1].detach().clone()
            return _fn

        for uk, mod in trunks.items():
            hooks.append(mod.emb.register_forward_pre_hook(_make_emb_hook(uk)))
            hooks.append(mod.kv_blocks[0].register_forward_pre_hook(_make_kv_hook(uk)))

        for rn, mod in rivals.items():
            hooks.append(mod.emb.register_forward_pre_hook(_make_emb_hook(rn)))
            orig_fn = mod.forward_stream
            orig_forwards[rn] = orig_fn

            def _wrapped_fs(st: torch.Tensor, rm: torch.Tensor, _orig=orig_fn, _tag=rn):
                cap_rm[_tag] = rm.detach().clone()
                return _orig(st, rm)

            mod.forward_stream = _wrapped_fs

        try:
            with torch.no_grad():
                for uk, mod in trunks.items():
                    run_o1_streaming_114(mod, sub_in, qouts[uk], cfg_f0)
                for rn, mod in rivals.items():
                    mod.forward_stream(sub_in["stream_tokens"], sub_in["reset_mask"])
        finally:
            for h in hooks:
                h.remove()
            for rn, mod in rivals.items():
                mod.forward_stream = orig_forwards[rn]

        ref_tok = sub_in["stream_tokens"]
        ref_rm = sub_in["reset_mask"]
        slice_ok = below_raw
        for name in all_core_names:
            tok_ok = name in cap_tok and bool(torch.equal(cap_tok[name].view(n_sub, -1, 16), ref_tok))
            rm_ok = name in cap_rm and bool(torch.equal(cap_rm[name], ref_rm))
            if not (tok_ok and rm_ok):
                slice_ok = False
                _add_violation(
                    violations, "Law1-Core-Hook", PKG_114 / "runner_1_14.py", 540,
                    f"{name} input mismatch on {sk}: tok_ok={tok_ok}, rm_ok={rm_ok}",
                )
        # Also verify F6 (4-octant manifold vote) passes exact expanded reset_mask & identical tokens
        cap_tok_f6: dict[str, torch.Tensor] = {}
        cap_rm_f6: dict[str, torch.Tensor] = {}
        hooks_f6: list[Any] = []
        for uk, mod in trunks.items():
            hooks_f6.append(mod.emb.register_forward_pre_hook(lambda _m, inp, _k=uk: cap_tok_f6.__setitem__(_k, inp[0].detach().clone())))
            hooks_f6.append(mod.kv_blocks[0].register_forward_pre_hook(lambda _m, inp, _k=uk: cap_rm_f6.__setitem__(_k, inp[1].detach().clone())))
        try:
            with torch.no_grad():
                for uk, mod in trunks.items():
                    run_o1_streaming_114(mod, sub_in, qouts[uk], cfg_f6)
        finally:
            for h in hooks_f6:
                h.remove()
        for uk in TRUNKS_114:
            tok_ok6 = uk in cap_tok_f6 and bool(torch.equal(cap_tok_f6[uk].view(n_sub, -1, 16), ref_tok))
            rm_exp = ref_rm.unsqueeze(1).expand(n_sub, 4, -1).reshape(n_sub * 4, -1)
            rm_ok6 = uk in cap_rm_f6 and bool(torch.equal(cap_rm_f6[uk], rm_exp))
            if not (tok_ok6 and rm_ok6):
                slice_ok = False
                _add_violation(
                    violations, "Law1-Core-Hook-F6", PKG_114 / "filters_1_14_2.py", 733,
                    f"{uk}+F6 input mismatch on {sk}: tok_ok={tok_ok6}, rm_ok={rm_ok6}",
                )
        core_eq_by_slice[sk] = slice_ok

    # 1C: S5 (1.14:4) ALL 6 arms scored on exact same locked 8-step Session-2 test tensor
    s5 = build_s5_splits(209, n_val=48, n_test=96)
    maj_lp, cond_p = _fit_train_marginals(s5["train"])
    s5_test = s5["test"]
    test_s2_in = prepare_stress_inputs(s5_test["session2_split"], device)
    s2_ref = test_s2_in["stream_tokens"].clone()
    n_s5, s2_len, _ = s2_ref.shape
    assert s2_len == 8 and bool((s2_ref < RAW_ENT_START).all().item())

    u0 = trunks["U0"]
    dn_m = rivals["GatedDeltaNet-Fair"]
    tf_m = rivals["CausalTF-RoPE-Fair"]
    budget = 3

    s5_arm_s2_eq: dict[str, bool] = {}

    for zname in ("0p-Majority", "0p-ActionMarginal"):
        _, obs_tok = _run_zero_param_arm(
            zname, maj_lp, cond_p,
            s5_test["s1_init_states"], s5_test["s1_tpls"], s5_test["s1_m1"], s5_test["s1_m2"],
            s5_test["sim"], s2_ref.clone(), budget, 209,
        )
        ok = bool(torch.equal(obs_tok, s2_ref))
        s5_arm_s2_eq[zname] = ok
        if not ok:
            _add_violation(violations, "Law1-S5-Tensor", PKG_114 / "active_s5.py", 360, f"{zname} altered Session-2 tensor")

    for arm_name, mod_hooked, fn_call in (
        (
            "1.14-CausalTF-EntropyExplore",
            tf_m,
            lambda: _run_seq_entropy_arm(
                tf_m, s5_test["s1_init_states"], s5_test["s1_tpls"], s5_test["s1_m1"], s5_test["s1_m2"],
                s5_test["sim"], s2_ref.clone(), budget,
            ),
        ),
        (
            "1.14-GatedDeltaNet-EntropyExplore",
            dn_m,
            lambda: _run_seq_entropy_arm(
                dn_m, s5_test["s1_init_states"], s5_test["s1_tpls"], s5_test["s1_m1"], s5_test["s1_m2"],
                s5_test["sim"], s2_ref.clone(), budget,
            ),
        ),
        (
            "1.14-IMM-PassiveRandom",
            u0,
            lambda: _run_imm_passive_random(
                u0, qouts["U0"], cfg_f0,
                s5_test["s1_init_states"], s5_test["s1_tpls"], s5_test["s1_m1"], s5_test["s1_m2"],
                s5_test["sim"], s2_ref.clone(), budget, 209,
            ),
        ),
        (
            "1.14-IMM-ActiveEIG",
            u0,
            lambda: _run_imm_active_eig(
                u0, qouts["U0"], cfg_f0,
                s5_test["s1_init_states"], s5_test["s1_tpls"], s5_test["s1_m1"], s5_test["s1_m2"],
                s5_test["sim"], s2_ref.clone(), budget,
            ),
        ),
    ):
        captured_batches: list[torch.Tensor] = []

        def _emb_cap(_mod: Any, inp: tuple[Any, ...]) -> None:
            captured_batches.append(inp[0].detach().clone())

        h = mod_hooked.emb.register_forward_pre_hook(_emb_cap)
        try:
            with torch.no_grad():
                _, obs_tok = fn_call()
        finally:
            h.remove()

        expected_shape = (n_s5, budget + 1 + s2_len, 16)
        matching_calls = [t for t in captured_batches if tuple(t.shape) == expected_shape]
        hook_ok = bool(matching_calls) and bool(
            torch.equal(matching_calls[-1][:, -s2_len:, :], s2_ref)
        )
        ret_ok = bool(torch.equal(obs_tok, s2_ref))
        ok = hook_ok and ret_ok
        s5_arm_s2_eq[arm_name] = ok
        if not ok:
            _add_violation(violations, "Law1-S5-Hook", PKG_114 / "active_s5.py", 858, f"{arm_name} Session-2 emb hook mismatch (hook_ok={hook_ok}, ret_ok={ret_ok})")

    smoke_s5 = json.loads(SMOKE_S5.read_text())
    s5_smoke_flag = bool(smoke_s5.get("session2_torch_equal_verified", False))
    if not s5_smoke_flag:
        _add_violation(violations, "Law1-S5-Smoke", SMOKE_S5, 1, "session2_torch_equal_verified != True")

    return {
        "ast_oov_hits": ast_oov_hits,
        "core_s1_s4_torch_equal_by_slice": core_eq_by_slice,
        "s5_all_6_arms_session2_torch_equal": s5_arm_s2_eq,
        "smoke_s5_session2_torch_equal_verified": s5_smoke_flag,
    }


# ==============================================================================
# Law 2: Zero-Oracle AST Law & Live train_entity_bank Eval Isolation
# ==============================================================================
def check_law2_zero_oracle_ast(violations: list[dict[str, Any]], ctx: dict[str, Any]) -> dict[str, Any]:
    hits: list[str] = []
    scanned_funcs = 0
    allowed_hits: list[str] = []

    py_files = sorted(PKG_114.glob("*.py"))
    for py_path in py_files:
        src = py_path.read_text()
        tree = ast.parse(src, filename=str(py_path))
        doc_ids = _docstring_node_ids(tree)

        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            scanned_funcs += 1
            allowed_for_fn = ALLOWED_ORACLE_AUDIT_FUNCS.get((py_path.name, node.name), frozenset())

            for sub in ast.walk(node):
                found_id: str | None = None
                kind = ""
                if isinstance(sub, ast.Name) and sub.id in BANNED_ORACLE_NAMES:
                    found_id, kind = sub.id, "Name"
                elif isinstance(sub, ast.Attribute) and sub.attr in BANNED_ORACLE_NAMES:
                    found_id, kind = sub.attr, "Attr"
                elif isinstance(sub, ast.Constant) and id(sub) not in doc_ids and isinstance(sub.value, str) and sub.value in BANNED_ORACLE_NAMES:
                    found_id, kind = sub.value, "Str"
                elif isinstance(sub, ast.keyword) and sub.arg in BANNED_ORACLE_NAMES:
                    found_id, kind = sub.arg, "Kw"

                if found_id is not None:
                    tag = f"{py_path.name}:{node.name}:{sub.lineno}:{kind}({found_id})"
                    if found_id in allowed_for_fn:
                        allowed_hits.append(tag)
                    else:
                        hits.append(tag)
                        _add_violation(violations, "Law2-AST", py_path, sub.lineno, f"Banned oracle {kind}('{found_id}') in {node.name}")

    # Verify train_trunk_1_14 ONLY touches ent_combo_gt for train_entity_bank and NEVER uses S4 intermediate states
    tr_path = PKG_114 / "trunks_1_14_3.py"
    tr_src = tr_path.read_text()
    tr_tree = ast.parse(tr_src, filename=str(tr_path))
    train_fn = next(n for n in ast.walk(tr_tree) if isinstance(n, ast.FunctionDef) and n.name == "train_trunk_1_14")
    eb_call_lines: list[int] = []
    ent_assign_ok = False
    eb_other_uses: list[int] = []
    ce_obs_only_on_obs_m = False
    for sub in ast.walk(train_fn):
        if isinstance(sub, ast.Assign):
            seg_rhs = ast.get_source_segment(tr_src, sub.value) or ""
            if "ent_combo_gt" in seg_rhs and '"ent"' in (ast.get_source_segment(tr_src, sub) or ""):
                ent_assign_ok = True
        if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute) and sub.func.attr == "train_entity_bank":
            eb_call_lines.append(sub.lineno)
        if isinstance(sub, ast.Name) and sub.id == "eb" and not isinstance(sub.ctx, ast.Store):
            if sub.lineno not in eb_call_lines:
                eb_other_uses.append(sub.lineno)
        if isinstance(sub, ast.Name) and sub.id == "sb" and not isinstance(sub.ctx, ast.Store):
            line_txt = tr_src.splitlines()[sub.lineno - 1]
            if "sb[obs_m]" in line_txt and "vm & hob" in tr_src:
                ce_obs_only_on_obs_m = True
            else:
                _add_violation(violations, "Law2-Train-States", tr_path, sub.lineno, f"sb used outside sb[obs_m]: {line_txt.strip()}")

    if not ent_assign_ok or len(eb_call_lines) != 1 or eb_other_uses:
        _add_violation(
            violations, "Law2-Train-EntityBank", tr_path, 484,
            f"ent_combo_gt/eb usage check failed: ent_assign_ok={ent_assign_ok}, calls={eb_call_lines}, other={eb_other_uses}",
        )
    if not ce_obs_only_on_obs_m:
        _add_violation(violations, "Law2-Train-ObsOnly", tr_path, 514, "ce_obs not restricted to obs_m = vm & hob")

    # Verify non-inference diagnostic helpers are NEVER called inside inference/hazard/filter/active_s5 policies
    leak_calls: list[str] = []
    forbidden_helper_names = {"_posthoc_law_diagnostics", "_compute_post_flip_recovery_steps", "_s2_irrev_cluster_entropy", "_build_s5_eval_split"}
    inference_paths = {
        ("hazard_1_14_1.py", "run_hazard_monitor_1_14_1"),
        ("filters_1_14_2.py", "run_o1_streaming_114"),
        ("active_s5.py", "_run_zero_param_arm"),
        ("active_s5.py", "_run_seq_entropy_arm"),
        ("active_s5.py", "_run_imm_o1_s5"),
        ("active_s5.py", "_run_imm_passive_random"),
        ("active_s5.py", "_run_imm_active_eig"),
    }
    for py_path in py_files:
        tree = ast.parse(py_path.read_text(), filename=str(py_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and (py_path.name, node.name) in inference_paths:
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name) and sub.func.id in forbidden_helper_names:
                        leak_calls.append(f"{py_path.name}:{node.name}:{sub.lineno}:{sub.func.id}")
                        _add_violation(violations, "Law2-CallGraph", py_path, sub.lineno, f"Inference fn {node.name} calls diagnostic helper {sub.func.id}")

    # Live test: mutate train_entity_bank to 999.0 across U0..U5 -> eval_isolation == 0.0
    from imm_v1_14_native.filters_1_14_2 import filter_flags_1_14, run_o1_streaming_114

    trunks = ctx["trunks"]
    qouts = ctx["qouts"]
    g114 = ctx["g114"]
    test_in = ctx["test_in"]
    s1_in = {"stream_tokens": test_in["S1"]["stream_tokens"][:16], "reset_mask": test_in["S1"]["reset_mask"][:16]}
    s4_in = {"stream_tokens": test_in["S4"]["stream_tokens"][:16], "reset_mask": test_in["S4"]["reset_mask"][:16]}
    cfg_f0 = filter_flags_1_14("F0", g114)
    cfg_f6 = filter_flags_1_14("F6", g114)

    eval_iso_999: dict[str, float] = {}
    with torch.no_grad():
        for uk, mod in trunks.items():
            mx_diff = 0.0
            orig_eb = mod.train_entity_bank.weight.detach().clone()
            try:
                for sk_in in (s1_in, s4_in):
                    for cfg in (cfg_f0, cfg_f6):
                        mod.train_entity_bank.weight.copy_(orig_eb)
                        o1 = run_o1_streaming_114(mod, sk_in, qouts[uk], cfg)["logits"]
                        mod.train_entity_bank.weight.fill_(999.0)
                        o2 = run_o1_streaming_114(mod, sk_in, qouts[uk], cfg)["logits"]
                        mx_diff = max(mx_diff, float(np.max(np.abs(o1 - o2))))
            finally:
                mod.train_entity_bank.weight.copy_(orig_eb)
            eval_iso_999[uk] = mx_diff
            if mx_diff != 0.0:
                _add_violation(violations, "Law2-Live-EntityBank", tr_path, 139, f"{uk} train_entity_bank=999.0 leaked at eval diff={mx_diff}")

    return {
        "scanned_functions": scanned_funcs,
        "unexpected_oracle_hits": hits,
        "audited_non_inference_hits": allowed_hits,
        "train_entity_bank_only_ast_ok": bool(ent_assign_ok and len(eb_call_lines) == 1 and not eb_other_uses),
        "train_ce_obs_only_on_obs_m": ce_obs_only_on_obs_m,
        "inference_calls_to_diag_helpers": leak_calls,
        "live_train_entity_bank_999_eval_isolation_u0_u5": eval_iso_999,
    }


# ==============================================================================
# Law 3: Pre-Allocated O(1) Streaming Byte-Invariance Law (AST + 42 Combos)
# ==============================================================================
def check_law3_o1_streaming(violations: list[dict[str, Any]], ctx: dict[str, Any]) -> dict[str, Any]:
    flt_path = PKG_114 / "filters_1_14_2.py"
    src = flt_path.read_text()
    tree = ast.parse(src, filename=str(flt_path))

    cab_cls = next((n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == "CabinetStateO1"), None)
    cab_bad_fields: list[str] = []
    if cab_cls is None:
        _add_violation(violations, "Law3-AST", flt_path, 1, "Missing CabinetStateO1 class")
    else:
        for stmt in cab_cls.body:
            if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                ann_src = ast.get_source_segment(src, stmt.annotation) or ""
                if any(tok in ann_src.lower() for tok in ("list", "dict", "set", "deque")):
                    cab_bad_fields.append(f"{stmt.target.id}:{ann_src}")
                    _add_violation(violations, "Law3-AST-Cab", flt_path, stmt.lineno, f"Growing container field {stmt.target.id}: {ann_src}")

    run_fn = next((n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "run_o1_streaming_114"), None)
    run_ast_issues: list[str] = []
    if run_fn is None:
        _add_violation(violations, "Law3-AST", flt_path, 1, "Missing run_o1_streaming_114")
    else:
        for sub in ast.walk(run_fn):
            if isinstance(sub, ast.Name) and "obs_buf" in sub.id:
                run_ast_issues.append(f"obs_buf@{sub.lineno}")
                _add_violation(violations, "Law3-AST", flt_path, sub.lineno, "Forbidden obs_buf in run_o1_streaming_114")
            if isinstance(sub, ast.Attribute) and sub.attr in ("append", "extend"):
                seg = ast.get_source_segment(src, sub.value) or ""
                if seg.startswith("state.") or seg in {"history", "buf", "buffer", "past", "v_buf", "a_buf", "o_buf"}:
                    run_ast_issues.append(f"{seg}.{sub.attr}@{sub.lineno}")
                    _add_violation(violations, "Law3-AST", flt_path, sub.lineno, f"Forbidden growing buffer {seg}.{sub.attr}")

    from imm_v1_14_native.filters_1_14_2 import (
        FILTERS_1_14_2,
        filter_flags_1_14,
        precompute_trunk_cache_114,
        run_o1_streaming_114,
    )

    device = ctx["device"]
    trunks = ctx["trunks"]
    qouts = ctx["qouts"]
    g114 = ctx["g114"]
    gen = torch.Generator(device="cpu").manual_seed(209)
    inputs_by_t = {
        t_len: {
            "stream_tokens": torch.randint(10, 45, (2, t_len, 16), generator=gen).to(device),
            "reset_mask": torch.zeros((2, t_len), dtype=torch.bool, device=device),
        }
        for t_len in (1, 12, 48)
    }

    live_42: dict[str, dict[str, int]] = {}
    with torch.no_grad():
        for uk, mod in trunks.items():
            caches = {t_len: precompute_trunk_cache_114(mod, inputs_by_t[t_len]) for t_len in (1, 12, 48)}
            for fn in FILTERS_1_14_2:
                cfg = filter_flags_1_14(fn, g114)
                res_t: dict[int, tuple[int, int]] = {}
                for t_len in (1, 12, 48):
                    out = run_o1_streaming_114(mod, inputs_by_t[t_len], qouts[uk], cfg, cache=caches[t_len], track_state_bytes=True)
                    res_t[t_len] = (int(out["state_bytes_per_stream"]), int(out["state_bytes_per_entity"]))
                diff_stream = max(res_t[1][0], res_t[12][0], res_t[48][0]) - min(res_t[1][0], res_t[12][0], res_t[48][0])
                diff_ent = max(res_t[1][1], res_t[12][1], res_t[48][1]) - min(res_t[1][1], res_t[12][1], res_t[48][1])
                key = f"{uk}+{fn}"
                live_42[key] = {
                    "T1_stream": res_t[1][0],
                    "T12_stream": res_t[12][0],
                    "T48_stream": res_t[48][0],
                    "T1_entity": res_t[1][1],
                    "T12_entity": res_t[12][1],
                    "T48_entity": res_t[48][1],
                    "byte_diff": diff_stream + diff_ent,
                }
                if diff_stream != 0 or diff_ent != 0:
                    _add_violation(violations, "Law3-Live-42", flt_path, 771, f"{key} non-O(1) bytes: {live_42[key]}")

    smoke_core = json.loads(SMOKE_CORE.read_text())
    audit = smoke_core.get("state_bytes_audit", {})
    if len(audit) < 12:
        _add_violation(violations, "Law3-Smoke", SMOKE_CORE, 1, f"Expected >=12 state_bytes_audit entries, got {len(audit)}")
    for k, rec in audit.items():
        if not (rec.get("T1") == rec.get("T12") == rec.get("T48") and rec.get("byte_diff") == 0 and rec.get("invariant") is True):
            _add_violation(violations, "Law3-Smoke", SMOKE_CORE, 1, f"state_bytes_audit failure on {k}: {rec}")

    return {
        "cabinet_bad_fields": cab_bad_fields,
        "run_o1_ast_issues": run_ast_issues,
        "live_42_combinations_count": len(live_42),
        "live_42_max_byte_diff": max(v["byte_diff"] for v in live_42.values()),
        "live_42_combinations": live_42,
        "smoke_state_bytes_audit_keys": list(audit.keys()),
    }


# ==============================================================================
# Law 4: Causal Training & Eval Law (#6 & #7 Guard + 1.14:1 Read-Only Monitor)
# ==============================================================================
def check_law4_causality_and_guards(violations: list[dict[str, Any]], ctx: dict[str, Any]) -> dict[str, Any]:
    from imm_v1_11_1_stress.models import D_STATE, PAD
    from imm_v1_11_1_stress.worlds_stress import prepare_stress_inputs
    from imm_v1_14_native.active_s5 import (
        _check_s5_future_peek,
        _fit_train_marginals,
        _run_imm_active_eig,
        _run_imm_passive_random,
        _run_seq_entropy_arm,
        _run_zero_param_arm,
        build_s5_splits,
    )
    from imm_v1_14_native.filters_1_14_2 import filter_flags_1_14, precompute_trunk_cache_114, run_o1_streaming_114
    from imm_v1_14_native.runner_1_14 import _rollout_s4_differentiable

    device = ctx["device"]
    trunks = ctx["trunks"]
    rivals = ctx["rivals"]
    qouts = ctx["qouts"]
    g114 = ctx["g114"]
    suite = ctx["suite"]
    test_in = ctx["test_in"]
    s1_test_in = test_in["S1"]
    s2_test_in = test_in["S2"]
    cfg_f0 = filter_flags_1_14("F0", g114)
    cfg_f6 = filter_flags_1_14("F6", g114)

    # 4A: S1..S4 live future_peek_max & genuine y_test_scramble_gap
    core_peek: dict[str, float] = {}
    core_scramble: dict[str, float] = {}

    s1_sp = suite["S1"]["test"]
    s1_orig_tgt = s1_sp.targets.copy()
    s1_sp.targets = (s1_orig_tgt + 3) % 8
    s1_scram_in = prepare_stress_inputs(s1_sp, device)
    s1_sp.targets = s1_orig_tgt

    with torch.no_grad():
        for uk, mod in trunks.items():
            pk_m, sc_m = 0.0, 0.0
            for cfg in (cfg_f0, cfg_f6):
                for sk_in, tp in ((s1_test_in, 10), (s2_test_in, 6)):
                    x0 = sk_in["stream_tokens"][:16]
                    rm0 = sk_in["reset_mask"][:16]
                    xp = x0.clone()
                    xp[:, tp, :] = PAD
                    lr = run_o1_streaming_114(mod, {"stream_tokens": x0, "reset_mask": rm0}, qouts[uk], cfg)["logits"]
                    lp = run_o1_streaming_114(mod, {"stream_tokens": xp, "reset_mask": rm0}, qouts[uk], cfg)["logits"]
                    pk_m = max(pk_m, float(np.max(np.abs(lr[:, :tp] - lp[:, :tp]))))
                l_orig = run_o1_streaming_114(mod, {"stream_tokens": s1_test_in["stream_tokens"][:16], "reset_mask": s1_test_in["reset_mask"][:16]}, qouts[uk], cfg)["logits"]
                l_scrm = run_o1_streaming_114(mod, {"stream_tokens": s1_scram_in["stream_tokens"][:16], "reset_mask": s1_scram_in["reset_mask"][:16]}, qouts[uk], cfg)["logits"]
                sc_m = max(sc_m, float(np.max(np.abs(l_orig - l_scrm))))
            core_peek[uk] = pk_m
            core_scramble[uk] = sc_m
            if pk_m > float(g114["future_peek_max"]):
                _add_violation(violations, "Law4-Core-Peek", PKG_114 / "filters_1_14_2.py", 230, f"{uk} future_peek={pk_m}")
            if sc_m != 0.0:
                _add_violation(violations, "Law4-Core-Scramble", PKG_114 / "runner_1_14.py", 543, f"{uk} scramble={sc_m}")

        for rn, mod in rivals.items():
            pk_m = 0.0
            for sk_in, tp in ((s1_test_in, 10), (s2_test_in, 6)):
                x0 = sk_in["stream_tokens"][:16]
                rm0 = sk_in["reset_mask"][:16]
                xp = x0.clone()
                xp[:, tp, :] = PAD
                lr = mod.forward_stream(x0, rm0)
                lp = mod.forward_stream(xp, rm0)
                pk_m = max(pk_m, float((lr[:, :tp] - lp[:, :tp]).abs().max().item()))
            l_o = mod.forward_stream(s1_test_in["stream_tokens"][:16], s1_test_in["reset_mask"][:16])
            l_s = mod.forward_stream(s1_scram_in["stream_tokens"][:16], s1_scram_in["reset_mask"][:16])
            sc_m = float((l_o - l_s).abs().max().item())
            core_peek[rn] = pk_m
            core_scramble[rn] = sc_m
            if pk_m > float(g114["future_peek_max"]):
                _add_violation(violations, "Law4-Rival-Peek", PKG_114 / "runner_1_14.py", 342, f"{rn} future_peek={pk_m}")
            if sc_m != 0.0:
                _add_violation(violations, "Law4-Rival-Scramble", PKG_114 / "runner_1_14.py", 343, f"{rn} scramble={sc_m}")

    # 4B: S5 live future_peek_max & genuine y_test_scramble_gap across ALL 6 arms
    s5 = build_s5_splits(209, n_val=48, n_test=96)
    maj_lp, cond_p = _fit_train_marginals(s5["train"])
    s5_test = s5["test"]
    s5_s2_in = prepare_stress_inputs(s5_test["session2_split"], device)
    s2_ref = s5_s2_in["stream_tokens"].clone()
    s5_peek_stream = _check_s5_future_peek(trunks["U0"], rivals["GatedDeltaNet-Fair"], rivals["CausalTF-RoPE-Fair"], qouts["U0"], cfg_f0, s5_test, device)

    s2_pert = s2_ref.clone()
    s2_pert[:, 4, :] = PAD
    with torch.no_grad():
        eig_ref, _ = _run_imm_active_eig(
            trunks["U0"], qouts["U0"], cfg_f0,
            s5_test["s1_init_states"], s5_test["s1_tpls"], s5_test["s1_m1"], s5_test["s1_m2"],
            s5_test["sim"], s2_ref.clone(), 3,
        )
        eig_prt, _ = _run_imm_active_eig(
            trunks["U0"], qouts["U0"], cfg_f0,
            s5_test["s1_init_states"], s5_test["s1_tpls"], s5_test["s1_m1"], s5_test["s1_m2"],
            s5_test["sim"], s2_pert, 3,
        )
    s5_eig_peek = float(np.max(np.abs(eig_ref[:, :4] - eig_prt[:, :4])))
    s5_peek_max = max(s5_peek_stream, s5_eig_peek)
    if s5_peek_max > float(g114["future_peek_max"]):
        _add_violation(violations, "Law4-S5-Peek", PKG_114 / "active_s5.py", 762, f"S5 future_peek={s5_peek_max}")

    orig_s5_tgt = s5_test["session2_split"].targets.copy()
    rng_sc = np.random.default_rng(209 + 9991)
    s5_scram_arms: dict[str, float] = {}
    with torch.no_grad():
        def _run_all_6(s2_tok: torch.Tensor) -> dict[str, np.ndarray]:
            return {
                "0p-Majority": _run_zero_param_arm("0p-Majority", maj_lp, cond_p, s5_test["s1_init_states"], s5_test["s1_tpls"], s5_test["s1_m1"], s5_test["s1_m2"], s5_test["sim"], s2_tok, 3, 209)[0],
                "0p-ActionMarginal": _run_zero_param_arm("0p-ActionMarginal", maj_lp, cond_p, s5_test["s1_init_states"], s5_test["s1_tpls"], s5_test["s1_m1"], s5_test["s1_m2"], s5_test["sim"], s2_tok, 3, 209)[0],
                "1.14-CausalTF-EntropyExplore": _run_seq_entropy_arm(rivals["CausalTF-RoPE-Fair"], s5_test["s1_init_states"], s5_test["s1_tpls"], s5_test["s1_m1"], s5_test["s1_m2"], s5_test["sim"], s2_tok, 3)[0],
                "1.14-GatedDeltaNet-EntropyExplore": _run_seq_entropy_arm(rivals["GatedDeltaNet-Fair"], s5_test["s1_init_states"], s5_test["s1_tpls"], s5_test["s1_m1"], s5_test["s1_m2"], s5_test["sim"], s2_tok, 3)[0],
                "1.14-IMM-PassiveRandom": _run_imm_passive_random(trunks["U0"], qouts["U0"], cfg_f0, s5_test["s1_init_states"], s5_test["s1_tpls"], s5_test["s1_m1"], s5_test["s1_m2"], s5_test["sim"], s2_tok, 3, 209)[0],
                "1.14-IMM-ActiveEIG": _run_imm_active_eig(trunks["U0"], qouts["U0"], cfg_f0, s5_test["s1_init_states"], s5_test["s1_tpls"], s5_test["s1_m1"], s5_test["s1_m2"], s5_test["sim"], s2_tok, 3)[0],
            }

        ref_6 = _run_all_6(s2_ref)
        s5_test["session2_split"].targets = rng_sc.permutation(orig_s5_tgt.reshape(-1)).reshape(orig_s5_tgt.shape)
        s2_scram = prepare_stress_inputs(s5_test["session2_split"], device)["stream_tokens"]
        scr_6 = _run_all_6(s2_scram)
        s5_test["session2_split"].targets = orig_s5_tgt
        for arm_n in ref_6:
            d_arm = float(np.max(np.abs(ref_6[arm_n] - scr_6[arm_n])))
            s5_scram_arms[arm_n] = d_arm
            if d_arm != 0.0:
                _add_violation(violations, "Law4-S5-Scramble", PKG_114 / "active_s5.py", 935, f"{arm_n} scramble={d_arm}")

    # 4C: Read-Only 1.14:1 Hazard Monitor
    haz_path = PKG_114 / "hazard_1_14_1.py"
    haz_src = haz_path.read_text()
    haz_eta_val_only = "val_tg_all" in haz_src and 'suite[sk]["val"].targets' in haz_src
    if not haz_eta_val_only:
        _add_violation(violations, "Law4-Hazard-AST", haz_path, 102, "eta_haz_val fitting does not restrict targets to val split")

    haz_readonly_diff = 0.0
    haz_trace_peek = 0.0
    with torch.no_grad():
        for sk in SLICES_CORE:
            sk_in = test_in[sk]
            c_sk = precompute_trunk_cache_114(trunks["U0"], sk_in)
            o_f0 = run_o1_streaming_114(trunks["U0"], sk_in, qouts["U0"], cfg_f0, cache=c_sk, return_hazard_traces=False)
            o_hz = run_o1_streaming_114(trunks["U0"], sk_in, qouts["U0"], cfg_f0, cache=c_sk, return_hazard_traces=True)
            haz_readonly_diff = max(haz_readonly_diff, float(np.max(np.abs(o_hz["logits"] - o_f0["logits"]))))
            if sk == "S1":
                xp = sk_in["stream_tokens"][:16].clone()
                xp[:, 10, :] = PAD
                o_h0 = run_o1_streaming_114(trunks["U0"], {"stream_tokens": sk_in["stream_tokens"][:16], "reset_mask": sk_in["reset_mask"][:16]}, qouts["U0"], cfg_f0, return_hazard_traces=True)
                o_hp = run_o1_streaming_114(trunks["U0"], {"stream_tokens": xp, "reset_mask": sk_in["reset_mask"][:16]}, qouts["U0"], cfg_f0, return_hazard_traces=True)
                for hk in ("h_fliplock", "h_amnesia", "h_octant_split"):
                    haz_trace_peek = max(haz_trace_peek, float(np.max(np.abs(o_h0["hazard_traces"][hk][:, :10] - o_hp["hazard_traces"][hk][:, :10]))))
    if haz_readonly_diff != 0.0:
        _add_violation(violations, "Law4-Hazard-ReadOnly", haz_path, 82, f"Read-only hazard diff={haz_readonly_diff} != 0.0")
    if haz_trace_peek > float(g114["future_peek_max"]):
        _add_violation(violations, "Law4-Hazard-Peek", PKG_114 / "filters_1_14_2.py", 703, f"Hazard trace future_peek={haz_trace_peek}")

    # 4D: #7 Inverse-Action InfoNCE AST + Live Backward Probe on U4 & U5
    tr_path = PKG_114 / "trunks_1_14_3.py"
    tr_src = tr_path.read_text()
    tr_tree = ast.parse(tr_src, filename=str(tr_path))
    inv_ast_ok = (
        "if model.use_inv_detail and model.training:" in tr_src
        and "causal_mask = t_idx.unsqueeze(0) <= t_idx.unsqueeze(1)" in tr_src
        and "sim = sim.masked_fill(~causal_mask, -1e9)" in tr_src
    )
    if not inv_ast_ok:
        _add_violation(violations, "Law4-InvDetail-AST", tr_path, 605, "Missing strict training-only causal InfoNCE mask in train_trunk_1_14")

    base_cls = next(n for n in ast.walk(tr_tree) if isinstance(n, ast.ClassDef) and n.name == "_BaseNativeTrunk114")
    inv_in_eval_methods: list[str] = []
    for m_node in base_cls.body:
        if isinstance(m_node, ast.FunctionDef) and m_node.name != "__init__":
            for sub in ast.walk(m_node):
                if isinstance(sub, ast.Attribute) and sub.attr == "w_inv_detail":
                    inv_in_eval_methods.append(f"{m_node.name}:{sub.lineno}")
                    _add_violation(violations, "Law4-InvDetail-Forward", tr_path, sub.lineno, f"w_inv_detail referenced in {m_node.name}")
    if "w_inv_detail" in (PKG_114 / "filters_1_14_2.py").read_text():
        _add_violation(violations, "Law4-InvDetail-Filter", PKG_114 / "filters_1_14_2.py", 1, "w_inv_detail referenced in filters_1_14_2.py")

    inv_eval_diff: dict[str, float] = {}
    inv_eval_grad: dict[str, float] = {}
    for uk in ("U4", "U5"):
        mod = trunks[uk]
        mod.eval()
        orig_w = mod.w_inv_detail.weight.detach().clone()
        orig_b = mod.w_inv_detail.bias.detach().clone()
        x_s1 = s1_test_in["stream_tokens"][:8]
        rm_s1 = s1_test_in["reset_mask"][:8]
        try:
            with torch.no_grad():
                o1 = run_o1_streaming_114(mod, {"stream_tokens": x_s1, "reset_mask": rm_s1}, qouts[uk], cfg_f6)["logits"]
                mod.w_inv_detail.weight.fill_(999.0)
                mod.w_inv_detail.bias.fill_(999.0)
                o2 = run_o1_streaming_114(mod, {"stream_tokens": x_s1, "reset_mask": rm_s1}, qouts[uk], cfg_f6)["logits"]
                diff_stream = float(np.max(np.abs(o1 - o2)))

            mod.zero_grad(set_to_none=True)
            lg_ev, _, _ = _rollout_s4_differentiable(mod, x_s1, rm_s1, torch.zeros(8, mod.k_stages, device=device), from_emb=False)
            lg_ev.sum().backward()
            w_grad = float(mod.w_inv_detail.weight.grad.abs().max().item()) if mod.w_inv_detail.weight.grad is not None else 0.0
            b_grad = float(mod.w_inv_detail.bias.grad.abs().max().item()) if mod.w_inv_detail.bias.grad is not None else 0.0
            mod.zero_grad(set_to_none=True)
        finally:
            with torch.no_grad():
                mod.w_inv_detail.weight.copy_(orig_w)
                mod.w_inv_detail.bias.copy_(orig_b)

        inv_eval_diff[uk] = diff_stream
        inv_eval_grad[uk] = max(w_grad, b_grad)
        if diff_stream != 0.0 or max(w_grad, b_grad) != 0.0:
            _add_violation(violations, "Law4-InvDetail-Eval", tr_path, 128, f"{uk} w_inv_detail=999.0 affected eval diff={diff_stream}, grad={max(w_grad, b_grad)}")

    u4 = trunks["U4"]
    u4.train()
    xb = s1_test_in["stream_tokens"][:4]
    b_cur, t_cur = xb.shape[:2]
    v_seq, u_seq = u4.encode_dual(xb)
    sf = u4.step_features(u_seq)
    m_zero = torch.zeros(b_cur, t_cur, u4.k_stages, device=device)
    v0_all = torch.einsum("btij,btj->bti", sf["a0"], v_seq)
    v_hat, _ = u4.apply_monoid_and_jacobian(v0_all, sf["alpha"], sf["erase_g"], sf["p_anc"], m_zero, sf["gens"], compute_jac=False)
    inv_in = torch.cat([v_seq, v_hat - v_seq], dim=-1)
    q_inv = F.normalize(u4.w_inv_detail(inv_in), p=2, dim=-1, eps=1e-6)
    k_u_leaf = F.normalize(u_seq.detach(), p=2, dim=-1, eps=1e-6).requires_grad_(True)
    q_flat = q_inv.reshape(b_cur * t_cur, D_STATE)
    k_flat = k_u_leaf.reshape(b_cur * t_cur, D_STATE)
    sim = (q_flat @ k_flat.T) / 0.1
    t_idx = torch.arange(t_cur, device=device).repeat(b_cur)
    causal_mask = t_idx.unsqueeze(0) <= t_idx.unsqueeze(1)
    sim = sim.masked_fill(~causal_mask, -1e9)
    pos_idx = torch.arange(b_cur * t_cur, device=device)
    q_t_le_5 = t_idx <= 5
    loss_le5 = F.cross_entropy(sim[q_t_le_5], pos_idx[q_t_le_5])
    u4.zero_grad(set_to_none=True)
    loss_le5.backward()
    future_key_grad_max = float(k_u_leaf.grad[:, 6:, :].abs().max().item()) if k_u_leaf.grad is not None else -1.0
    past_key_grad_max = float(k_u_leaf.grad[:, :6, :].abs().max().item()) if k_u_leaf.grad is not None else 0.0
    u4.zero_grad(set_to_none=True)
    u4.eval()
    if future_key_grad_max != 0.0 or past_key_grad_max <= 0.0:
        _add_violation(
            violations, "Law4-InvDetail-CausalGrad", tr_path, 614,
            f"Causal backward probe failed: future_grad={future_key_grad_max}, past_grad={past_key_grad_max}",
        )

    smoke_core = json.loads(SMOKE_CORE.read_text())
    smoke_s5 = json.loads(SMOKE_S5.read_text())
    if float(smoke_core.get("future_peek_max", 999)) > float(g114["future_peek_max"]) or float(smoke_core.get("y_test_scramble_gap", 999)) != 0.0:
        _add_violation(violations, "Law4-Smoke-Core", SMOKE_CORE, 1, "Core smoke future_peek_max/scramble violation")
    if float(smoke_s5.get("future_peek_max", 999)) > float(g114["future_peek_max"]) or float(smoke_s5.get("y_test_scramble_gap", 999)) != 0.0:
        _add_violation(violations, "Law4-Smoke-S5", SMOKE_S5, 1, "S5 smoke future_peek_max/scramble violation")

    return {
        "core_future_peek": core_peek,
        "core_scramble": core_scramble,
        "s5_future_peek_stream": s5_peek_stream,
        "s5_future_peek_active_eig": s5_eig_peek,
        "s5_scramble_all_6_arms": s5_scram_arms,
        "hazard_readonly_logits_max_diff": haz_readonly_diff,
        "hazard_trace_future_peek_max": haz_trace_peek,
        "hazard_eta_val_only_ast_ok": haz_eta_val_only,
        "inv_detail_ast_ok": inv_ast_ok,
        "inv_detail_in_eval_methods": inv_in_eval_methods,
        "inv_detail_eval_999_output_diff": inv_eval_diff,
        "inv_detail_eval_999_grad_max": inv_eval_grad,
        "inv_detail_causal_probe_future_key_grad": future_key_grad_max,
        "inv_detail_causal_probe_past_key_grad": past_key_grad_max,
    }


# ==============================================================================
# Law 5: Baseline SHA-256 Purity Law
# ==============================================================================
def check_law5_baseline_purity(violations: list[dict[str, Any]]) -> dict[str, Any]:
    git_clean: dict[str, bool] = {}
    for lbl, wt in (
        ("v1.11-baseline-stress", WT_111_1),
        ("v1.12-knockout-tournament", WT_112),
        ("v1.13-core-refinement", WT_113),
        ("v1.14-native-core-and-hazard", WT_114),
    ):
        rc = subprocess.run(["git", "-C", str(wt), "diff", "--quiet", "HEAD"], check=False).returncode
        ok = (rc == 0)
        git_clean[lbl] = ok
        if not ok:
            _add_violation(violations, "Law5-GitDiff", wt, 1, f"git diff --quiet HEAD returned {rc}")

    dir_pairs = [
        (WT_114 / "python" / "imm_v1_11_1_stress", WT_111_1 / "python" / "imm_v1_11_1_stress", "imm_v1_11_1_stress"),
        (WT_114 / "python" / "imm_v1_12_tournament", WT_112 / "python" / "imm_v1_12_tournament", "imm_v1_12_tournament"),
    ]
    pkg_results: dict[str, Any] = {}
    for cur_dir, up_dir, name in dir_pairs:
        cur_files = sorted(p.relative_to(cur_dir) for p in cur_dir.rglob("*") if p.is_file() and "__pycache__" not in p.parts)
        up_files = sorted(p.relative_to(up_dir) for p in up_dir.rglob("*") if p.is_file() and "__pycache__" not in p.parts)
        mismatches: list[str] = []
        for rel in sorted(set(cur_files) | set(up_files)):
            c_p, u_p = cur_dir / rel, up_dir / rel
            if not c_p.exists() or not u_p.exists():
                mismatches.append(f"missing:{rel}")
                _add_violation(violations, "Law5-Pkg", c_p, 1, f"File missing vs upstream {up_dir}")
            elif _sha256_file(c_p) != _sha256_file(u_p):
                mismatches.append(f"sha_diff:{rel}")
                _add_violation(violations, "Law5-Pkg", c_p, 1, f"SHA-256 mismatch vs upstream {u_p}")
        pkg_results[name] = {"file_count": len(cur_files), "sha256_identical": len(mismatches) == 0, "mismatches": mismatches}

    dir_113 = WT_113 / "python" / "imm_v1_13_core"
    files_113 = sorted(p.relative_to(dir_113) for p in dir_113.rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    mismatches_113: list[str] = []
    for rel in files_113:
        p = dir_113 / rel
        blob = subprocess.run(
            ["git", "-C", str(WT_113), "show", f"HEAD:python/imm_v1_13_core/{rel.as_posix()}"],
            capture_output=True, check=False,
        )
        if blob.returncode != 0:
            mismatches_113.append(f"untracked:{rel}")
            _add_violation(violations, "Law5-Pkg113", p, 1, "Untracked file in imm_v1_13_core vs git HEAD")
        elif hashlib.sha256(blob.stdout).hexdigest() != _sha256_file(p):
            mismatches_113.append(f"sha_diff:{rel}")
            _add_violation(violations, "Law5-Pkg113", p, 1, "SHA-256 mismatch vs git HEAD")
    pkg_results["imm_v1_13_core"] = {"file_count": len(files_113), "sha256_identical": len(mismatches_113) == 0, "mismatches": mismatches_113}

    ref_ckpts: dict[str, Any] = {}
    if REF_V113_PREPOOL.exists():
        ref_ckpts = json.loads(REF_V113_PREPOOL.read_text()).get("law6_baseline_sha256_purity", {}).get("v1_12_trunks_ckpts", {})

    expected_ckpts = [f"seed_{s}.pt" for s in range(51, 61)] + ["seed_51_repeat.pt", "seed_8.pt", "seed_209.pt"]
    v114_earliest_mtime = min(p.stat().st_mtime for p in PKG_114.glob("*.py"))
    ckpt_records: dict[str, Any] = {}
    for cname in expected_ckpts:
        cp = V112_CKPT_DIR / cname
        if not cp.is_file():
            _add_violation(violations, "Law5-Ckpt", cp, 1, f"Missing {cname}")
            ckpt_records[cname] = {"exists": False}
            continue
        sha_now = _sha256_file(cp)
        mtime_now = cp.stat().st_mtime
        ck = torch.load(cp, map_location="cpu", weights_only=True)
        has_t4 = "T4" in ck and isinstance(ck["T4"], dict) and len(ck["T4"]) > 0
        sha_ref = ref_ckpts.get(cname, {}).get("sha256")
        sha_match_ref = (sha_now == sha_ref) if sha_ref else True
        if mtime_now >= v114_earliest_mtime:
            _add_violation(violations, "Law5-Ckpt-Time", cp, 1, f"{cname} mtime >= v1.14 earliest mtime")
        if not has_t4:
            _add_violation(violations, "Law5-Ckpt-T4", cp, 1, f"{cname} missing T4 state_dict")
        if not sha_match_ref:
            _add_violation(violations, "Law5-Ckpt-SHA", cp, 1, f"{cname} SHA-256 {sha_now} != ref {sha_ref}")
        ckpt_records[cname] = {
            "exists": True,
            "sha256": sha_now,
            "matches_v113_ref_sha256": sha_match_ref,
            "mtime_before_v114": bool(mtime_now < v114_earliest_mtime),
            "valid_t4_dict": has_t4,
        }

    for py_path in sorted(PKG_114.glob("*.py")):
        for idx, line in enumerate(py_path.read_text().splitlines(), start=1):
            if "torch.save" in line and "v112" in line:
                _add_violation(violations, "Law5-WriteCkpt", py_path, idx, f"Suspicious torch.save referencing v112: {line.strip()}")

    return {
        "git_diff_quiet_head": git_clean,
        "packages": pkg_results,
        "v1_12_trunks_ckpts_count": len(ckpt_records),
        "v1_12_trunks_ckpts": ckpt_records,
    }


# ==============================================================================
# Law 6: Active-Parameter & FFN Parity Law
# ==============================================================================
def check_law6_param_and_ffn_parity(violations: list[dict[str, Any]], ctx: dict[str, Any]) -> dict[str, Any]:
    from imm_v1_11_1_stress.stats_utils import active_non_emb_params, assert_model_parity

    trunks = ctx["trunks"]
    rivals = ctx["rivals"]
    g114 = ctx["g114"]
    band = tuple(g114["param_band_non_emb"])
    min_ff = int(g114["min_d_ff"])
    min_ff_kv = int(g114["min_d_ff_kv"])
    all_mods: dict[str, Any] = {**trunks, **rivals}

    smoke_core = json.loads(SMOKE_CORE.read_text())
    param_report: dict[str, Any] = {}
    feature_param_audit: dict[str, dict[str, int]] = {}

    for name, mod in all_mods.items():
        try:
            bd = assert_model_parity(mod, name, band, min_ff, min_ff_kv)
        except AssertionError as exc:
            bd = active_non_emb_params(mod)
            _add_violation(violations, "Law6-Parity", PKG_114 / "trunks_1_14_3.py", 66, str(exc))

        if bd["total"] - bd["emb"] - bd["train_entity_bank"] != bd["non_emb"]:
            _add_violation(violations, "Law6-Math", PKG_114 / "trunks_1_14_3.py", 66, f"{name} param accounting mismatch: {bd}")

        if name in smoke_core.get("params", {}) and smoke_core["params"][name] != bd:
            _add_violation(violations, "Law6-SmokeMatch", SMOKE_CORE, 1, f"{name} params {bd} != smoke {smoke_core['params'][name]}")

        for mname, sub in mod.named_modules():
            for attr in ("state_ff1", "act_ff1"):
                if hasattr(sub, attr):
                    lin = getattr(sub, attr)
                    if int(lin.out_features) < min_ff or int(lin.out_features) < int(lin.in_features):
                        _add_violation(violations, "Law6-FFN", PKG_114 / "trunks_1_14_3.py", 93, f"{name}.{mname}.{attr} out={lin.out_features} < {min_ff}")

        pos_cnt = sum(int(p.numel()) for pn, p in mod.named_parameters() if "pos_emb" in pn or "pos_embed" in pn)
        if name in TRUNKS_114 and pos_cnt != 0:
            _add_violation(violations, "Law6-PosEmb", PKG_114 / "trunks_1_14_3.py", 89, f"{name} has pos_emb={pos_cnt} != 0")

        param_report[name] = {**bd, "pos_emb": pos_cnt}

    expected_new_params = {
        "U1": ("C_m", "P_km", "w_cluster.weight", "w_cluster.bias"),
        "U2": ("erase_coord", "w_erase_vec_u.weight", "w_erase_vec_u.bias", "w_ticket_write.weight", "w_ticket_write.bias", "w_ticket_gate.weight", "w_ticket_gate.bias"),
        "U4": ("w_inv_detail.weight", "w_inv_detail.bias"),
        "U5": (
            "C_m", "P_km", "w_cluster.weight", "w_cluster.bias",
            "erase_coord", "w_erase_vec_u.weight", "w_erase_vec_u.bias",
            "w_ticket_write.weight", "w_ticket_write.bias", "w_ticket_gate.weight", "w_ticket_gate.bias",
            "w_inv_detail.weight", "w_inv_detail.bias",
        ),
    }
    for uk, pnames in expected_new_params.items():
        pdict = dict(trunks[uk].named_parameters())
        counts: dict[str, int] = {}
        for pn in pnames:
            if pn not in pdict:
                _add_violation(violations, "Law6-MissingParam", PKG_114 / "trunks_1_14_3.py", 114, f"{uk} missing expected parameter {pn}")
                counts[pn] = 0
            else:
                counts[pn] = int(pdict[pn].numel())
        other_sum = sum(
            int(p.numel()) for pn, p in pdict.items()
            if pn not in {"emb.weight", "train_entity_bank.weight"}
        )
        if other_sum != param_report[uk]["non_emb"]:
            _add_violation(violations, "Law6-Exclusion", PKG_114 / "trunks_1_14_3.py", 122, f"{uk} active_non_emb_params excluded unexpected params")
        feature_param_audit[uk] = counts

    return {
        "param_band_non_emb": list(band),
        "models": param_report,
        "new_feature_params_counted_in_non_emb": feature_param_audit,
    }


# ==============================================================================
# Law 7: Zero-Param Statistical Floors (Independent Recomputation on S1..S4 & S5)
# ==============================================================================
def check_law7_zero_param_floors(violations: list[dict[str, Any]], ctx: dict[str, Any]) -> dict[str, Any]:
    from imm_v1_11_1_stress.models import N_OPS
    from imm_v1_11_1_stress.run_stress import _eval_zero_param_floors
    from imm_v1_11_1_stress.stats_utils import compute_ece_15, nll_acc_from_logits
    from imm_v1_11_1_stress.worlds_stress import N_STATES, prepare_stress_inputs
    from imm_v1_12_tournament.tournament import _composite_score
    from imm_v1_14_native.active_s5 import A_CAND, S5_BUDGETS, _parse_surface_sa, build_s5_splits

    device = ctx["device"]
    suite = ctx["suite"]
    smoke_core = json.loads(SMOKE_CORE.read_text())
    smoke_s5 = json.loads(SMOKE_S5.read_text())

    zf_core = _eval_zero_param_floors(suite, device)
    core_diffs: dict[str, float] = {}
    for rn in ("0p-Majority", "0p-ActionMarginal"):
        re_comp = float(_composite_score(zf_core[rn]["slices"]))
        sm_comp = float(_composite_score(smoke_core["rivals"][rn]["slices"]))
        df = abs(re_comp - sm_comp)
        core_diffs[rn] = df
        if df > 1e-12:
            _add_violation(violations, "Law7-Core-Floors", SMOKE_CORE, 1, f"{rn} diff={df} > 1e-12")

    s5 = build_s5_splits(209, n_val=48, n_test=96)
    tr = s5["train"]
    st = tr["states"].reshape(-1)
    ac = tr["actions"].reshape(-1)
    tg = tr["targets"].reshape(-1)
    maj_cnt = np.bincount(tg, minlength=N_STATES).astype(np.float64) + 1e-3
    maj_lp = np.log(maj_cnt / maj_cnt.sum())
    cond_cnt = np.full((N_STATES, N_OPS, N_STATES), 0.1, dtype=np.float64)
    for s, a, y in zip(st, ac, tg):
        cond_cnt[int(s), int(a), int(y)] += 1.0
    cond_p_prior = cond_cnt / cond_cnt.sum(axis=-1, keepdims=True)

    s5_test = s5["test"]
    s2_sp = s5_test["session2_split"]
    s2_in = prepare_stress_inputs(s2_sp, device)
    s2_cpu = s2_in["stream_tokens"].detach().cpu().numpy()
    n, s2_len, _ = s2_cpu.shape
    s2_s, s2_a = _parse_surface_sa(s2_cpu)
    law = np.asarray(s5_test["meta"]["law_gt"], dtype=np.int64)
    em = s2_sp.eval_mask
    tgt = s2_sp.targets

    s5_max_diff = 0.0
    s5_recomp_b3: dict[str, float] = {}
    for arm_name in ("0p-Majority", "0p-ActionMarginal"):
        for budget in S5_BUDGETS:
            if arm_name == "0p-Majority":
                lg = np.broadcast_to(maj_lp[None, None, :], (n, s2_len, N_STATES)).copy()
            else:
                rng = np.random.default_rng(209 * 131 + int(budget) * 17 + 9)
                ep_cnt = cond_p_prior[None, :, :, :].repeat(n, axis=0) * 0.5
                s_cur = s5_test["s1_init_states"].copy()
                for _ in range(budget):
                    a_idx = rng.integers(0, len(A_CAND), size=(n,))
                    a_act = np.asarray([A_CAND[int(i)] for i in a_idx], dtype=np.int64)
                    s_next = s5_test["sim"].step(s_cur, a_act)
                    for bi in range(n):
                        ep_cnt[bi, int(s_cur[bi]), int(a_act[bi]), int(s_next[bi])] += 1.0
                    s_cur = s_next
                ep_p = ep_cnt / ep_cnt.sum(axis=-1, keepdims=True)
                lg = np.zeros((n, s2_len, N_STATES), dtype=np.float64)
                for bi in range(n):
                    for t in range(s2_len):
                        s, a = int(s2_s[bi, t]), int(s2_a[bi, t])
                        lg[bi, t] = np.log(np.clip(ep_p[bi, s, a], 1e-12, 1.0)) if (0 <= s < N_STATES and 0 <= a < N_OPS) else maj_lp

            all_m = nll_acc_from_logits(lg, tgt, mask=em)
            all_m["ece"] = compute_ece_15(lg[em], tgt[em])
            recomp = {
                "all": all_m,
                "abelian": nll_acc_from_logits(lg, tgt, mask=em & (law == 0)[:, None]),
                "swap_shift": nll_acc_from_logits(lg, tgt, mask=em & (law == 1)[:, None]),
                "irreversible": nll_acc_from_logits(lg, tgt, mask=em & (law == 2)[:, None]),
            }
            if budget == 3:
                s5_recomp_b3[arm_name] = float(all_m["acc"])
            sm_rec = smoke_s5["test"][arm_name][str(budget)]
            for sk_m in ("all", "abelian", "swap_shift", "irreversible"):
                for mk in ("acc", "nll"):
                    df = abs(float(recomp[sk_m][mk]) - float(sm_rec[sk_m][mk]))
                    s5_max_diff = max(s5_max_diff, df)
                    if df > 1e-12:
                        _add_violation(violations, "Law7-S5-Floors", SMOKE_S5, 1, f"{arm_name} B={budget} {sk_m}.{mk} diff={df} > 1e-12")
            df_ece = abs(float(recomp["all"]["ece"]) - float(sm_rec["all"]["ece"]))
            s5_max_diff = max(s5_max_diff, df_ece)
            if df_ece > 1e-12:
                _add_violation(violations, "Law7-S5-ECE", SMOKE_S5, 1, f"{arm_name} B={budget} all.ece diff={df_ece} > 1e-12")

    return {
        "core_s1_s4_diffs": core_diffs,
        "core_0p_recomp": {rn: float(_composite_score(zf_core[rn]["slices"])) for rn in ("0p-Majority", "0p-ActionMarginal")},
        "s5_recomp_b3_acc": s5_recomp_b3,
        "s5_all_budgets_max_diff": s5_max_diff,
    }


# ==============================================================================
# Law 8: Symmetric Calibration & Monotonicity Law
# ==============================================================================
def check_law8_calibration_and_monotonicity(violations: list[dict[str, Any]]) -> dict[str, Any]:
    from imm_v1_12_tournament.managers_1_12 import mackay_pi8_logits
    from imm_v1_14_native.hazard_1_14_1 import _combine_hazards

    probe_logits = np.array([-5.0, -3.0, -8.0], dtype=np.float64)
    sigmas = [0.0, 1.0, 4.0, 16.0]

    def _entropy_and_maxp(lg: np.ndarray) -> tuple[float, float]:
        ex = np.exp(lg - np.max(lg))
        pr = ex / np.sum(ex)
        return float(-np.sum(pr * np.log(np.clip(pr, 1e-12, 1.0)))), float(np.max(pr))

    mk_ents, mk_maxps = [], []
    for s2 in sigmas:
        e, mp = _entropy_and_maxp(mackay_pi8_logits(probe_logits, np.array(s2, dtype=np.float64)))
        mk_ents.append(e)
        mk_maxps.append(mp)
    mackay_mono = all(mk_ents[i] < mk_ents[i + 1] for i in range(len(sigmas) - 1)) and all(
        mk_maxps[i] > mk_maxps[i + 1] for i in range(len(sigmas) - 1)
    )
    if not mackay_mono:
        _add_violation(violations, "Law8-MacKay", PKG_114 / "filters_1_14_2.py", 748, f"Non-monotonic MacKay probe: ents={mk_ents}")

    smoke_core = json.loads(SMOKE_CORE.read_text())
    eta_val = float(smoke_core["stage_1_14_1"]["eta_haz_val"])
    if eta_val < 0.0:
        _add_violation(violations, "Law8-HazardEta", SMOKE_CORE, 1, f"Negative eta_haz_val={eta_val}")

    neg_traces = {
        "h_fliplock": np.array([-10.0, 0.0, 5.0]),
        "h_amnesia": np.array([-5.0, 0.5, 2.0]),
        "h_octant_split": np.array([-1.0, 1.0, 3.0]),
    }
    comb = _combine_hazards(neg_traces, {"h_fliplock": (0.0, 1.0), "h_amnesia": (0.0, 1.0), "h_octant_split": (0.0, 1.0)})
    comb_nonneg = bool((comb >= 0.0).all())
    if not comb_nonneg:
        _add_violation(violations, "Law8-HazardComb", PKG_114 / "hazard_1_14_1.py", 37, f"_combine_hazards returned negative: {comb}")

    eta_probe = max(eta_val, 0.5)
    lv_base = np.array([1.0, 1.0, 1.0], dtype=np.float64)
    hs = [0.0, 1.0, 4.0, 16.0]
    hz_ents, hz_maxps = [], []
    for h_v in hs:
        lv = lv_base * (1.0 + eta_probe * h_v)
        e, mp = _entropy_and_maxp(mackay_pi8_logits(probe_logits, lv))
        hz_ents.append(e)
        hz_maxps.append(mp)
    haz_mono = all(hz_ents[i] < hz_ents[i + 1] for i in range(len(hs) - 1)) and all(
        hz_maxps[i] > hz_maxps[i + 1] for i in range(len(hs) - 1)
    )
    if not haz_mono:
        _add_violation(violations, "Law8-HazardMono", PKG_114 / "hazard_1_14_1.py", 107, f"Non-monotonic hazard scaling: ents={hz_ents}")

    run_src = (PKG_114 / "runner_1_14.py").read_text()
    s5_src = (PKG_114 / "active_s5.py").read_text()
    haz_src = (PKG_114 / "hazard_1_14_1.py").read_text()

    sym_core_ok = (
        "fit_temperature_on_val(val_lg, val_tg" in run_src
        and 'for name, mod in (("1.11-GatedDeltaNet-Fair", dn_model), ("1.11-CausalTF-RoPE-Fair", tf_model)):' in run_src
    )
    sym_s5_ok = (
        "fit_temperature_on_val(vl, val_tg_all, t_grid)" in s5_src
        and 'for arm in ("1.14-CausalTF-EntropyExplore", "1.14-GatedDeltaNet-EntropyExplore"):' in s5_src
    )
    eta_grid_nonneg = "eta_grid = (0.0, 0.02, 0.05, 0.10, 0.25, 0.50, 1.0, 2.0, 4.0)" in haz_src

    if not sym_core_ok:
        _add_violation(violations, "Law8-SymCore", PKG_114 / "runner_1_14.py", 347, "Asymmetric Val temperature tuning in _eval_seq_rivals_114")
    if not sym_s5_ok:
        _add_violation(violations, "Law8-SymS5", PKG_114 / "active_s5.py", 906, "Asymmetric Val temperature tuning in eval_s5_suite")
    if not eta_grid_nonneg:
        _add_violation(violations, "Law8-EtaGrid", PKG_114 / "hazard_1_14_1.py", 100, "eta_grid unexpected or negative")

    return {
        "mackay_negative_logit_probe": {"entropies": mk_ents, "max_probs": mk_maxps, "monotonic": mackay_mono},
        "hazard_variance_scaling_probe": {
            "eta_haz_val_smoke": eta_val,
            "comb_nonneg": comb_nonneg,
            "entropies": hz_ents,
            "max_probs": hz_maxps,
            "monotonic": haz_mono,
        },
        "symmetric_val_t_star_core_ok": sym_core_ok,
        "symmetric_val_t_star_s5_ok": sym_s5_ok,
        "eta_grid_nonneg_ok": eta_grid_nonneg,
    }


# ==============================================================================
# Law 9: Parallel Scan Equivalence Law (All U0..U5)
# ==============================================================================
def check_law9_parallel_scan_equivalence(violations: list[dict[str, Any]], ctx: dict[str, Any]) -> dict[str, Any]:
    from imm_v1_14_native.filters_1_14_2 import _step_affine_from_cached, precompute_trunk_cache_114
    from imm_v1_14_native.trunks_1_14_3 import _BaseNativeTrunk114, parallel_affine_scan

    device = ctx["device"]
    trunks = ctx["trunks"]
    gen = torch.Generator(device="cpu").manual_seed(209)
    b, l_len = 4, 16
    x = torch.randint(10, 50, (b, l_len, 16), generator=gen).to(device)
    rst_multi = torch.zeros(b, l_len, dtype=torch.bool, device=device)
    rst_multi[:, 0] = True
    rst_multi[:, 8] = True
    anchor_all = torch.ones(b, l_len, dtype=torch.bool, device=device)
    m_val = 0.3 * torch.randn(b, l_len, 8, generator=gen).to(device)

    results: dict[str, Any] = {}
    with torch.no_grad():
        for uk, mod in trunks.items():
            cache = precompute_trunk_cache_114(mod, {"stream_tokens": x, "reset_mask": rst_multi})
            v_seq = cache["v_seq"]
            sf = mod.step_features(cache["u_seq"])
            if isinstance(mod, _BaseNativeTrunk114):
                a_m, b_v = mod.step_affine_mats(
                    sf["a0"], sf["alpha"], sf["erase_g"], sf["p_anc"], m_val, sf["gens"],
                    c_cb=sf.get("c_cb"), p_cb=sf.get("p_cb"),
                )
            else:
                a_list, b_list = [], []
                b_idx = torch.arange(b, device=device)
                for t in range(l_len):
                    at, bt = _step_affine_from_cached(mod, m_val[:, t], cache, t, b_idx)
                    a_list.append(at)
                    b_list.append(bt)
                a_m = torch.stack(a_list, dim=1)
                b_v = torch.stack(b_list, dim=1)

            v_scan_1 = parallel_affine_scan(a_m, b_v, anchor_all, v0=v_seq)
            v0_all = torch.einsum("btij,btj->bti", sf["a0"], v_seq)
            if isinstance(mod, _BaseNativeTrunk114):
                v_seq_1, _ = mod.apply_monoid_and_jacobian(
                    v0_all, sf["alpha"], sf["erase_g"], sf["p_anc"], m_val, sf["gens"],
                    c_cb=sf.get("c_cb"), p_cb=sf.get("p_cb"), compute_jac=False,
                )
            else:
                v_seq_1, _ = mod.apply_monoid_and_jacobian(
                    v0_all, sf["alpha"], sf["erase_g"], sf["p_anc"], m_val, sf["gens"], compute_jac=False,
                )
            diff_1step = float((v_scan_1 - v_seq_1).abs().max().item())

            v_scan_multi = parallel_affine_scan(a_m, b_v, rst_multi, v0=v_seq)
            v_seq_multi = torch.zeros_like(v_seq)
            v_cur = torch.zeros(b, v_seq.shape[-1], device=device)
            for t in range(l_len):
                v_in = torch.where(rst_multi[:, t].unsqueeze(-1), v_seq[:, t], v_cur)
                v_cur = torch.bmm(a_m[:, t], v_in.unsqueeze(-1)).squeeze(-1) + b_v[:, t]
                v_seq_multi[:, t] = v_cur
            diff_multi = float((v_scan_multi - v_seq_multi).abs().max().item())

            a_pert = a_m.clone()
            a_pert[:, 8:] = -a_pert[:, 8:]
            v_scan_pert = parallel_affine_scan(a_pert, b_v, rst_multi, v0=v_seq)
            scan_peek = float((v_scan_multi[:, :8] - v_scan_pert[:, :8]).abs().max().item())

            results[uk] = {
                "diff_1step_vs_monoid": diff_1step,
                "diff_multistep_vs_seq": diff_multi,
                "scan_future_peek": scan_peek,
            }
            if max(diff_1step, diff_multi) > 1e-5:
                _add_violation(
                    violations, "Law9-ScanEquiv", PKG_114 / "trunks_1_14_3.py", 36,
                    f"{uk} parallel_affine_scan mismatch: 1step={diff_1step}, multi={diff_multi}",
                )
            if scan_peek > 1e-5:
                _add_violation(
                    violations, "Law9-ScanPeek", PKG_114 / "trunks_1_14_3.py", 36,
                    f"{uk} parallel_affine_scan future peek={scan_peek}",
                )

    return results


# ==============================================================================
# Law 10: Val-Only Winner Selection, Locked gates.json, & Sherman-Morrison SPD
# ==============================================================================
def check_law10_gates_valonly_and_spd(violations: list[dict[str, Any]], ctx: dict[str, Any]) -> dict[str, Any]:
    gates_path = PKG_114 / "gates.json"
    gates = json.loads(gates_path.read_text())

    req_nums = (
        "non_emb_target", "d_model", "d_state", "d_kv", "m_kv", "min_d_ff", "min_d_ff_kv",
        "k_stages", "k_cab", "p_alpha", "promote_p_max", "promote_min_slice_diff",
        "future_peek_max", "y_test_scramble_gap_exact", "repeat_tol", "o1_state_byte_diff_exact",
        "epochs", "batch_size", "lr", "lr_min", "weight_decay", "iekf_iters",
        "gamma_prior", "damping", "lambda_rec", "beta_cos", "beta_cd", "tau_cd",
        "gamma_max_cd", "lam0_cd", "beta_man", "lambda_lag",
        "ff_u0_trunk", "ff_u1_trunk", "ff_u2_trunk", "ff_u3_trunk", "ff_u4_trunk", "ff_u5_trunk",
        "ff_head", "ff_kv", "s5_primary_budget",
    )
    missing_or_bad_nums = [
        k for k in req_nums
        if not (isinstance(gates.get(k), (int, float)) and not isinstance(gates.get(k), bool))
    ]
    flags_ok = (
        gates.get("public_beat_claim") is False
        and gates.get("is_general_model") is False
        and float(gates.get("p_alpha", 999.0)) <= 0.05
        and float(gates.get("promote_p_max", 999.0)) <= 0.05
        and float(gates.get("future_peek_max", 999.0)) <= 1e-5
        and float(gates.get("y_test_scramble_gap_exact", 999.0)) == 0.0
        and int(gates.get("o1_state_byte_diff_exact", -1)) == 0
        and len(missing_or_bad_nums) == 0
    )
    if not flags_ok:
        _add_violation(violations, "Law10-Gates", gates_path, 1, f"gates.json failed locked invariants; bad_nums={missing_or_bad_nums}")

    smoke_core = json.loads(SMOKE_CORE.read_text())
    smoke_s5 = json.loads(SMOKE_S5.read_text())
    if smoke_core.get("public_beat_claim") is not False or smoke_core.get("is_general_model") is not False:
        _add_violation(violations, "Law10-SmokeFlags", SMOKE_CORE, 1, "Core smoke claim flags not False")
    if smoke_s5.get("public_beat_claim") is not False or smoke_s5.get("is_general_model") is not False:
        _add_violation(violations, "Law10-SmokeFlags", SMOKE_S5, 1, "S5 smoke claim flags not False")

    run_path = PKG_114 / "runner_1_14.py"
    pool_path = PKG_114 / "pool_jobs.py"
    s5_path = PKG_114 / "active_s5.py"
    run_src, pool_src, s5_src = run_path.read_text(), pool_path.read_text(), s5_path.read_text()

    val_only_ast_ok = True
    run_tree = ast.parse(run_src, filename=str(run_path))
    run_core_fn = next(n for n in ast.walk(run_tree) if isinstance(n, ast.FunctionDef) and n.name == "run_seed_1_14_core")
    for sub in ast.walk(run_core_fn):
        if isinstance(sub, ast.Assign):
            targets = [t.id for t in sub.targets if isinstance(t, ast.Name)]
            if any(t in ("f_best_val", "best_pair") for t in targets):
                seg = ast.get_source_segment(run_src, sub.value) or ""
                if "val_composite" not in seg or "test_composite" in seg or "test_slices" in seg:
                    val_only_ast_ok = False
                    _add_violation(violations, "Law10-ValOnly-Runner", run_path, sub.lineno, f"Selection {targets} peeks at test: {seg}")

    pool_tree = ast.parse(pool_src, filename=str(pool_path))
    agg_fn = next(n for n in ast.walk(pool_tree) if isinstance(n, ast.FunctionDef) and n.name == "aggregate_and_judge")
    for sub in ast.walk(agg_fn):
        if isinstance(sub, ast.Assign):
            targets = [t.id for t in sub.targets if isinstance(t, ast.Name)]
            if any(t in ("f_best_pool", "best_pair") for t in targets):
                seg = ast.get_source_segment(pool_src, sub.value) or ""
                if "val_composite_mean" not in seg or "test_composite" in seg or "test_slices" in seg:
                    val_only_ast_ok = False
                    _add_violation(violations, "Law10-ValOnly-Pool", pool_path, sub.lineno, f"Pool selection {targets} peeks at test: {seg}")

    s5_tree = ast.parse(s5_src, filename=str(s5_path))
    res_fn = next(n for n in ast.walk(s5_tree) if isinstance(n, ast.FunctionDef) and n.name == "_resolve_u_f_selection")
    res_seg = ast.get_source_segment(s5_src, res_fn) or ""
    if "test_composite" in res_seg or "held_test" in res_seg or "test_slices" in res_seg:
        val_only_ast_ok = False
        _add_violation(violations, "Law10-ValOnly-S5", s5_path, res_fn.lineno, "_resolve_u_f_selection references test metrics")

    recomp_f_best = max(("F1", "F2", "F3", "F4", "F5", "F6"), key=lambda fn: float(smoke_core["stage_1_14_2"][fn]["val_composite"]))
    recomp_pair = max(
        ((tn, fa) for tn in TRUNKS_114 for fa in ("F0", "F_best")),
        key=lambda pm: float(smoke_core["stage_1_14_3"][pm[0]][pm[1]]["val_composite"]),
    )
    if recomp_f_best != smoke_core["f_best_val_1_14_2"] or recomp_pair != (smoke_core["seed_val_winner"]["trunk"], smoke_core["seed_val_winner"]["filter_alias"]):
        val_only_ast_ok = False
        _add_violation(violations, "Law10-SmokeWinner", SMOKE_CORE, 1, f"Val winner mismatch: {recomp_f_best}/{recomp_pair}")

    # Sherman-Morrison SPD preservation (min eigval(Lambda_e) > 0) on F2/F5/F6
    import imm_v1_14_native.filters_1_14_2 as flt_mod
    from imm_v1_14_native.filters_1_14_2 import CabinetStateO1, filter_flags_1_14, precompute_trunk_cache_114, run_o1_streaming_114

    device = ctx["device"]
    trunks = ctx["trunks"]
    qouts = ctx["qouts"]
    g114 = ctx["g114"]
    s1_in = {"stream_tokens": ctx["test_in"]["S1"]["stream_tokens"][:32], "reset_mask": ctx["test_in"]["S1"]["reset_mask"][:32]}
    caches_s1 = {uk: precompute_trunk_cache_114(mod, s1_in) for uk, mod in trunks.items()}

    sm_min_eigvals: dict[str, float] = {}
    sm_max_asym: dict[str, float] = {}
    orig_cab_cls = flt_mod.CabinetStateO1
    captured_states: list[CabinetStateO1] = []

    def _cap_cab(*args: Any, **kwargs: Any) -> CabinetStateO1:
        st = orig_cab_cls(*args, **kwargs)
        captured_states.append(st)
        return st

    flt_mod.CabinetStateO1 = _cap_cab  # type: ignore[misc]
    try:
        with torch.no_grad():
            for fn in ("F2", "F5", "F6"):
                cfg = filter_flags_1_14(fn, g114)
                min_eig = float("inf")
                max_asym = 0.0
                for uk, mod in trunks.items():
                    captured_states.clear()
                    run_o1_streaming_114(mod, s1_in, qouts[uk], cfg, cache=caches_s1[uk])
                    assert len(captured_states) == 1
                    lam = captured_states[0].lam_slots
                    asym = float((lam - lam.transpose(-1, -2)).abs().max().item())
                    eigs = torch.linalg.eigvalsh(0.5 * (lam + lam.transpose(-1, -2)))
                    min_eig = min(min_eig, float(eigs.min().item()))
                    max_asym = max(max_asym, asym)
                sm_min_eigvals[fn] = min_eig
                sm_max_asym[fn] = max_asym
                if min_eig <= 0.0 or not math.isfinite(min_eig):
                    _add_violation(violations, "Law10-SPD", PKG_114 / "filters_1_14_2.py", 464, f"{fn} non-SPD lam_slots min_eigval={min_eig}")
    finally:
        flt_mod.CabinetStateO1 = orig_cab_cls  # type: ignore[misc]

    gamma_max_cd = float(gates["gamma_max_cd"])
    lam0_cd = float(gates["lam0_cd"])
    k_st = int(gates["k_stages"])
    lam_stress = float(gates["gamma_prior"]) * torch.eye(k_st, device=device).unsqueeze(0).expand(4, k_st, k_st).clone()
    gen_s = torch.Generator(device="cpu").manual_seed(209)
    for _ in range(25):
        j_rand = torch.randn(4, 32, k_st, generator=gen_s).to(device)
        lam_stress = lam_stress + torch.einsum("odk,odl->okl", j_rand, j_rand)
        u_h = F.normalize(torch.randn(k_st, generator=gen_s).to(device), p=2, dim=-1)
        lu = torch.matmul(lam_stress, u_h)
        denom = torch.matmul(lu, u_h) + lam0_cd
        rank1 = torch.einsum("ok,ol->okl", lu, lu) / denom.view(4, 1, 1)
        lam_stress = 0.5 * ((lam_stress - gamma_max_cd * rank1) + (lam_stress - gamma_max_cd * rank1).transpose(-1, -2))
    stress_min_eig = float(torch.linalg.eigvalsh(lam_stress).min().item())
    if stress_min_eig <= 0.0:
        _add_violation(violations, "Law10-SPD-Stress", PKG_114 / "filters_1_14_2.py", 464, f"SM stress min_eig={stress_min_eig} <= 0")

    return {
        "gates_locked_ok": flags_ok,
        "missing_or_non_numeric_gates": missing_or_bad_nums,
        "select_and_judge_val_only_ast_ok": val_only_ast_ok,
        "smoke_recomputed_f_best_val": recomp_f_best,
        "smoke_recomputed_winner": list(recomp_pair),
        "sherman_morrison_min_eigval_by_filter": sm_min_eigvals,
        "sherman_morrison_max_asymmetry_by_filter": sm_max_asym,
        "sherman_morrison_25step_stress_min_eigval": stress_min_eig,
    }


def collect_smoke_diagnostics() -> dict[str, Any]:
    smoke_core = json.loads(SMOKE_CORE.read_text())
    smoke_s5 = json.loads(SMOKE_S5.read_text())
    return {
        "seed": 209,
        "stage_1_14_1_hazard_auroc_pooled": smoke_core["stage_1_14_1"]["lead1_prefailure_auroc"]["pooled"],
        "stage_1_14_1_ece_delta": smoke_core["stage_1_14_1"]["hazard_ece_delta"],
        "stage_1_14_1_nll_delta": smoke_core["stage_1_14_1"]["hazard_nll_delta"],
        "stage_1_14_2_f_best_val": smoke_core["f_best_val_1_14_2"],
        "stage_1_14_3_seed_val_winner": smoke_core["seed_val_winner"],
        "stage_1_14_4_s5_gain": smoke_s5["s5_eig_sample_efficiency_gain"],
    }


def main() -> int:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU 0 is required for live verification.")
    dev = torch.device("cuda:0")
    torch.cuda.set_device(dev)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)

    t0 = time.perf_counter()
    print("[verify_v1_14_1_prepool] building shared CUDA context (seed=209)...", flush=True)
    ctx = _build_shared_context(dev)
    violations: list[dict[str, Any]] = []

    def _run(tag: str, fn: Any, *args: Any) -> Any:
        t_s = time.perf_counter()
        print(f"[verify_v1_14_1_prepool] running {tag}...", flush=True)
        res = fn(*args)
        print(f"[verify_v1_14_1_prepool] finished {tag} in {time.perf_counter() - t_s:.1f}s (violations={len(violations)})", flush=True)
        return res

    report: dict[str, Any] = {
        "gatekeeper": "Worker V (Independent Hostile Pre-Pool Gatekeeper 1.14.1)",
        "stage": "v1.14_native_prepool",
        "device": f"{dev} ({torch.cuda.get_device_name(0)})",
        "law1_identical_input_tensor": _run("Law1", check_law1_identical_inputs, violations, ctx),
        "law2_zero_oracle_ast_and_entity_bank_isolation": _run("Law2", check_law2_zero_oracle_ast, violations, ctx),
        "law3_o1_streaming_byte_invariance": _run("Law3", check_law3_o1_streaming, violations, ctx),
        "law4_causality_and_inv_detail_guard": _run("Law4", check_law4_causality_and_guards, violations, ctx),
        "law5_baseline_sha256_purity": _run("Law5", check_law5_baseline_purity, violations),
        "law6_active_param_and_ffn_parity": _run("Law6", check_law6_param_and_ffn_parity, violations, ctx),
        "law7_zero_param_floors": _run("Law7", check_law7_zero_param_floors, violations, ctx),
        "law8_symmetric_calibration_and_monotonicity": _run("Law8", check_law8_calibration_and_monotonicity, violations),
        "law9_parallel_scan_equivalence": _run("Law9", check_law9_parallel_scan_equivalence, violations, ctx),
        "law10_gates_valonly_and_sm_spd": _run("Law10", check_law10_gates_valonly_and_spd, violations, ctx),
        "seed_209_smoke_telemetry": collect_smoke_diagnostics(),
        "wall_clock_s": float(time.perf_counter() - t0),
        "violation_count": len(violations),
        "violations": violations,
        "verdict": "PASS" if len(violations) == 0 else "FAIL",
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n")
    print(f"[verify_v1_14_1_prepool] verdict={report['verdict']} violation_count={report['violation_count']} wall={report['wall_clock_s']:.1f}s", flush=True)
    for v in violations:
        print(f"  VIOLATION [{v['law']}] {v['location']}: {v['reason']}", flush=True)
    return 0 if len(violations) == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
