"""Independent Adversarial Phase-2 Pre-Pool Gatekeeper for Stage 10a (Wall 1) & Stage 10b (Wall 2).

Enforces ALL 8 Hard Anti-Cheat Laws + Suspicious Metric Sanity Check without modifying
any file inside imm_stage10a_wall1_comp_recon or imm_stage10b_wall2_qwen_text.
"""

from __future__ import annotations

import ast
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

CPA_ROOT = Path("/home/mrpoink/Projects/CPA")
WT_10A = CPA_ROOT / ".worktrees" / "stage10a"
WT_10B = CPA_ROOT / ".worktrees" / "stage10b"

PKG_10A = WT_10A / "python" / "imm_stage10a_wall1_comp_recon"
PKG_10B = WT_10B / "python" / "imm_stage10b_wall2_qwen_text"
SMOKE_10A = WT_10A / "public" / "data" / "stage10a_wall1_comp_recon" / "seed_209_smoke.json"
SMOKE_10B = WT_10B / "public" / "data" / "stage10b_wall2_qwen_text" / "seed_209_smoke.json"
OUT_JSON = CPA_ROOT / "public" / "data" / "verify_stage10_prepool.json"

for p in (str(WT_10A / "python"), str(WT_10B / "python"), str(CPA_ROOT / "python")):
    if p not in sys.path:
        sys.path.insert(0, p)

FORBIDDEN_ORACLE_KEYS = (
    "slot_gt",
    "seg_starts",
    "is_seen",
    "y_true",
    "entity_id",
    "template_id",
    "flip_step",
    "has_answer",
    "answer_session_ids",
    "stale_turn_texts",
    "oracle",
)


def _add_violation(violations: list[dict[str, Any]], law: str, file_path: Path | str, line: int, reason: str) -> None:
    violations.append(
        {
            "law": law,
            "location": f"{file_path}:{line}",
            "reason": reason,
        }
    )


def _docstring_node_ids(tree: ast.AST) -> set[int]:
    ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                ids.add(id(first.value))
    return ids


# =============================================================================
# Law 1: Identical-Input Tensor Hook Law + Model-Internal OOV Masking AST Scan
# =============================================================================


def audit_law1(violations: list[dict[str, Any]], device: torch.device) -> dict[str, Any]:
    out: dict[str, Any] = {"ast_masking_clean": True, "hooks": {}}

    # 1A. AST scan 10a/models.py and 10b/models.py for forbidden OOV/entity masking
    forbidden_toks = {"ENT_ID_START", "UNK_ENT", "UNK_API", "RECON_RAW_ENT_START"}
    for label, mpath in (("10a/models.py", PKG_10A / "models.py"), ("10b/models.py", PKG_10B / "models.py")):
        tree = ast.parse(mpath.read_text(), filename=str(mpath))
        doc_ids = _docstring_node_ids(tree)
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id in forbidden_toks:
                out["ast_masking_clean"] = False
                _add_violation(violations, "Law1", mpath, node.lineno, f"Forbidden OOV/entity symbol {node.id} in {label}")
            elif isinstance(node, ast.Attribute) and node.attr in forbidden_toks:
                out["ast_masking_clean"] = False
                _add_violation(violations, "Law1", mpath, node.lineno, f"Forbidden OOV/entity attr {node.attr} in {label}")
            elif isinstance(node, ast.Constant) and id(node) not in doc_ids and isinstance(node.value, str) and node.value in forbidden_toks:
                out["ast_masking_clean"] = False
                _add_violation(violations, "Law1", mpath, node.lineno, f"Forbidden OOV/entity string {node.value} in {label}")
            elif isinstance(node, ast.Compare):
                src_seg = ast.get_source_segment(mpath.read_text(), node) or ""
                if any(tok in src_seg for tok in forbidden_toks):
                    out["ast_masking_clean"] = False
                    _add_violation(violations, "Law1", mpath, node.lineno, f"Model-internal OOV comparison '{src_seg}' in {label}")

    # 1B. Live register_forward_pre_hook across Stage 10a Protocol A & B
    from imm_latent_physics_world.world import ENT_ID_START, build_dataset
    from imm_stage10a_wall1_comp_recon.models import (
        CausalTFRoPEFairModel,
        GatedDeltaNetFairModel,
        MultOpDisentangledModel,
        MultOpUnconstrainedModel,
        ObsRLSAdditiveModel,
    )
    from imm_stage10a_wall1_comp_recon.protocols import prepare_protocol_a_inputs, prepare_protocol_b_inputs
    from imm_stage10a_wall1_comp_recon.pool_jobs import load_gates as load_gates_10a
    from imm_stage10a_wall1_comp_recon.world_recon import RECON_RAW_ENT_START, build_recon_dataset

    gates_10a = load_gates_10a()
    bundle_a = build_dataset(209, strict_sha=True)
    hn_in = prepare_protocol_a_inputs(bundle_a.test_held_novel, device, mask_entities=True)
    sub_tok_a = hn_in["stream_tokens"][:8]
    sub_rm_a = hn_in["reset_mask"][:8]

    proto_a_arms = {
        "GatedDeltaNetFairModel": GatedDeltaNetFairModel(bundle_a.vocab_size, int(gates_10a["ff_trunk_seq"]), int(gates_10a["ff_dn"])).to(device).eval(),
        "CausalTFRoPEFairModel": CausalTFRoPEFairModel(bundle_a.vocab_size, int(gates_10a["ff_trunk_seq"]), int(gates_10a["ff_tf"])).to(device).eval(),
        "ObsRLSAdditiveModel": ObsRLSAdditiveModel(bundle_a.vocab_size, 16, int(gates_10a["ff_rls_sig"]), int(gates_10a["ff_rls_obs"])).to(device).eval(),
        "MultOpUnconstrainedModel": MultOpUnconstrainedModel(bundle_a.vocab_size, 8, int(gates_10a["ff_multop_unc"])).to(device).eval(),
        "MultOpDisentangledModel": MultOpDisentangledModel(bundle_a.vocab_size, 6, int(gates_10a["ff_multop_dis_trunk"]), int(gates_10a["ff_multop_dis_head"])).to(device).eval(),
    }

    captured_a: dict[str, list[torch.Tensor]] = {}
    with torch.no_grad():
        for name, mod in proto_a_arms.items():
            caps: list[torch.Tensor] = []
            hk = mod.emb.register_forward_pre_hook(lambda _m, inp, _c=caps: _c.append(inp[0].detach().clone()))
            try:
                if hasattr(mod, "infer_stream"):
                    mod.infer_stream(sub_tok_a, sub_rm_a)
                else:
                    mod.forward_stream(sub_tok_a, sub_rm_a)
            finally:
                hk.remove()
            if not caps:
                _add_violation(violations, "Law1", PKG_10A / "models.py", 1, f"10a ProtoA hook did not fire for {name}")
            else:
                captured_a[name] = caps
                if bool((caps[0] >= ENT_ID_START).any().item()):
                    _add_violation(violations, "Law1", PKG_10A / "protocols.py", 64, f"10a ProtoA {name} received raw entity ID >= {ENT_ID_START}")

    ref_name_a = "GatedDeltaNetFairModel"
    ref_t_a = captured_a[ref_name_a][0]
    eq_a: dict[str, bool] = {}
    for name, caps in captured_a.items():
        # ObsRLSAdditiveModel calls emb twice (sigma_trunk and obs_trunk); check all captures equal ref
        all_eq = all(torch.equal(ref_t_a, c) for c in caps)
        eq_a[name] = bool(all_eq)
        if not all_eq:
            _add_violation(violations, "Law1", PKG_10A / "protocols.py", 748, f"10a ProtoA {name} input tensor differs from {ref_name_a}")
    out["hooks"]["10a_protocol_a"] = {"equal_to_ref": eq_a, "max_token_id": int(ref_t_a.max().item()), "ent_id_start": int(ENT_ID_START)}

    # 10a Protocol B
    bundle_b = build_recon_dataset(209)
    test_b_in = prepare_protocol_b_inputs(bundle_b.test, device)
    sub_tok_b = test_b_in["stream_tokens"][:8]
    sub_rm_b = test_b_in["reset_mask"][:8]
    proto_b_arms = {
        "GatedDeltaNetFairModel": GatedDeltaNetFairModel(bundle_b.vocab_size, int(gates_10a["ff_trunk_seq"]), int(gates_10a["ff_dn"])).to(device).eval(),
        "MultOpDisentangledModel": MultOpDisentangledModel(bundle_b.vocab_size, 6, int(gates_10a["ff_multop_dis_trunk"]), int(gates_10a["ff_multop_dis_head"]), n_train_entities=64).to(device).eval(),
    }
    captured_b: dict[str, list[torch.Tensor]] = {}
    with torch.no_grad():
        for name, mod in proto_b_arms.items():
            caps = []
            hk = mod.emb.register_forward_pre_hook(lambda _m, inp, _c=caps: _c.append(inp[0].detach().clone()))
            try:
                if name == "MultOpDisentangledModel":
                    mod.infer_stream_recon(sub_tok_b, sub_rm_b, bundle_b.handle_start, bundle_b.n_handles)
                else:
                    mod.forward_stream(sub_tok_b, sub_rm_b)
            finally:
                hk.remove()
            captured_b[name] = caps
            if not caps or bool((caps[0] >= RECON_RAW_ENT_START).any().item()):
                _add_violation(violations, "Law1", PKG_10A / "protocols.py", 115, f"10a ProtoB {name} hook failed or received >= {RECON_RAW_ENT_START}")

    ref_t_b = captured_b["GatedDeltaNetFairModel"][0]
    eq_b = {name: all(torch.equal(ref_t_b, c) for c in caps) for name, caps in captured_b.items()}
    if not all(eq_b.values()):
        _add_violation(violations, "Law1", PKG_10A / "protocols.py", 1052, f"10a ProtoB input tensor mismatch: {eq_b}")
    out["hooks"]["10a_protocol_b"] = {"equal_to_ref": eq_b, "max_token_id": int(ref_t_b.max().item()), "recon_raw_ent_start": int(RECON_RAW_ENT_START)}

    # 1C. Live register_forward_pre_hook across Stage 10b Task B1 & Task B2
    from imm_stage10b_wall2_qwen_text.models import (
        CausalHeadB1,
        GatedDeltaNetAdapterB2,
        GatedDeltaNetB1,
        IMMv2HybridAdapterB2,
        IMMv2ProParaModel,
    )
    from imm_stage10b_wall2_qwen_text.stats_utils import HMID_CACHE_DIR, load_gates as load_gates_10b
    from imm_stage10b_wall2_qwen_text.task_b1_propara import _infer_seq_logits, _run_immv2_rls_inference, _trajs_to_padded_tensors
    from imm_stage10b_wall2_qwen_text.task_b2_longmemeval import prepare_b2_inputs

    gates_10b = load_gates_10b()
    p_cache = torch.load(HMID_CACHE_DIR / "propara_hmid.pt", map_location="cpu", weights_only=False)
    trajs_te, h_pad_te, _, _ = _trajs_to_padded_tensors(p_cache["test"], device)
    n_rows_te = len(p_cache["test"]["para_ids"])

    b1_arms = {
        "Qwen3CausalHead": CausalHeadB1(int(gates_10b["qwen_hidden_size"]), int(gates_10b["b1_d_model"]), 3).to(device).eval(),
        "Qwen3GatedDeltaNet": GatedDeltaNetB1(int(gates_10b["qwen_hidden_size"]), int(gates_10b["b1_d_model"]), 3).to(device).eval(),
        "Qwen3IMMv2": IMMv2ProParaModel(int(gates_10b["qwen_hidden_size"]), int(gates_10b["b1_d_model"]), int(gates_10b["b1_d_m"]), 3).to(device).eval(),
    }
    captured_b1: dict[str, list[torch.Tensor]] = {}
    with torch.no_grad():
        for name, mod in b1_arms.items():
            caps = []
            if name == "Qwen3IMMv2":
                hk1 = mod.sig_down.register_forward_pre_hook(lambda _m, inp, _c=caps: _c.append(inp[0].detach().clone()))
                hk2 = mod.obs_down.register_forward_pre_hook(lambda _m, inp, _c=caps: _c.append(inp[0].detach().clone()))
                try:
                    _run_immv2_rls_inference(mod, trajs_te, h_pad_te, n_rows_te, persistent=False, gamma=1.0)
                    _run_immv2_rls_inference(mod, trajs_te, h_pad_te, n_rows_te, persistent=True, gamma=1.0)
                finally:
                    hk1.remove()
                    hk2.remove()
            else:
                hk = mod.proj_down.register_forward_pre_hook(lambda _m, inp, _c=caps: _c.append(inp[0].detach().clone()))
                try:
                    _infer_seq_logits(mod, trajs_te, h_pad_te, n_rows_te)
                finally:
                    hk.remove()
            captured_b1[name] = caps

    ref_b1 = captured_b1["Qwen3CausalHead"][0]
    eq_b1 = {name: bool(caps) and all(torch.equal(ref_b1, c) for c in caps) for name, caps in captured_b1.items()}
    if not all(eq_b1.values()):
        _add_violation(violations, "Law1", PKG_10B / "task_b1_propara.py", 490, f"10b Task B1 input tensor mismatch: {eq_b1}")
    out["hooks"]["10b_task_b1"] = {"equal_to_ref": eq_b1, "shape": list(ref_b1.shape)}

    l_cache = torch.load(HMID_CACHE_DIR / "longmemeval_hmid.pt", map_location="cpu", weights_only=False)
    th, ts, tm, _, qp = prepare_b2_inputs(l_cache["test"][:8], l_cache["unique_turn_hmid"], device)
    b2_arms = {
        "Qwen3GatedDeltaNetAdapter": GatedDeltaNetAdapterB2(
            int(gates_10b["qwen_hidden_size"]), int(gates_10b["b2_d_model"]), int(gates_10b["b2_p_prefix"])
        ).to(device).eval(),
        "Qwen3IMMv2HybridAdapter": IMMv2HybridAdapterB2(
            int(gates_10b["qwen_hidden_size"]), int(gates_10b["b2_d_model"]), int(gates_10b["b2_d_obs"]),
            int(gates_10b["b2_d_m"]), int(gates_10b["b2_k_cab"]), int(gates_10b["b2_m_kv"]), int(gates_10b["b2_p_prefix"]),
        ).to(device).eval(),
    }
    captured_b2: dict[str, tuple[tuple[torch.Tensor, ...], dict[str, Any]]] = {}
    with torch.no_grad():
        for name, mod in b2_arms.items():
            box: list[tuple[tuple[torch.Tensor, ...], dict[str, Any]]] = []
            hk = mod.register_forward_pre_hook(
                lambda _m, args, kwargs, _b=box: _b.append((tuple(a.detach().clone() for a in args), {k: v.detach().clone() if isinstance(v, torch.Tensor) else v for k, v in kwargs.items()})),
                with_kwargs=True,
            )
            try:
                mod(th, ts, qp, turn_mask=tm)
            finally:
                hk.remove()
            if not box:
                _add_violation(violations, "Law1", PKG_10B / "task_b2_longmemeval.py", 669, f"10b Task B2 hook did not fire for {name}")
            else:
                captured_b2[name] = box[0]

    ref_args, ref_kw = captured_b2["Qwen3GatedDeltaNetAdapter"]
    imm_args, imm_kw = captured_b2["Qwen3IMMv2HybridAdapter"]
    b2_eq = (
        len(ref_args) == len(imm_args)
        and all(torch.equal(a, b) for a, b in zip(ref_args, imm_args))
        and torch.equal(ref_kw["turn_mask"], imm_kw["turn_mask"])
    )
    if not b2_eq:
        _add_violation(violations, "Law1", PKG_10B / "task_b2_longmemeval.py", 668, "10b Task B2 adapters received non-identical tensors")
    out["hooks"]["10b_task_b2"] = {"equal_across_adapters": bool(b2_eq), "turn_hmid_shape": list(ref_args[0].shape)}
    return out


# =============================================================================
# Law 2: Zero-Oracle AST Law
# =============================================================================


def audit_law2(violations: list[dict[str, Any]]) -> dict[str, Any]:
    checked_files: list[str] = []
    # Explicit narrow allow-list:
    # 1. 10a/xray.py:xray_oracle_m_ceiling (must only flow into xray_diagnostics)
    # 2. 10b/cache_qwen_hmid.py:build_longmemeval_cache (offline HF dataset cache builder creating gt_meta/xray_meta)
    # 3. 10b/propara_loader.py:score_propara_logits (external GT evaluation slice scorer)
    # 4. 10b/stats_utils.py:verify_zero_oracle_ast (anti-cheat checker itself)
    allowed_fn_scopes = {
        ("xray.py", "xray_oracle_m_ceiling"),
        ("cache_qwen_hmid.py", "build_longmemeval_cache"),
        ("propara_loader.py", "score_propara_logits"),
        ("stats_utils.py", "verify_zero_oracle_ast"),
    }
    oracle_hits_outside_allowlist: list[str] = []

    for pkg_dir in (PKG_10A, PKG_10B):
        for py_path in sorted(pkg_dir.glob("*.py")):
            checked_files.append(str(py_path))
            tree = ast.parse(py_path.read_text(), filename=str(py_path))
            doc_ids = _docstring_node_ids(tree)

            # Build parent map to determine enclosing function
            parent: dict[int, ast.AST] = {}
            for node in ast.walk(tree):
                for ch in ast.iter_child_nodes(node):
                    parent[id(ch)] = node

            def _enclosing_fns(n: ast.AST) -> list[str]:
                fns: list[str] = []
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    fns.append(n.name)
                cur = n
                while id(cur) in parent:
                    cur = parent[id(cur)]
                    if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        fns.append(cur.name)
                return fns

            for node in ast.walk(tree):
                fns = _enclosing_fns(node)
                if any((py_path.name, fn) in allowed_fn_scopes for fn in fns):
                    continue
                if py_path.name == "stats_utils.py" and not fns:
                    # Module-level FORBIDDEN_ORACLE_NAMES tuple definition
                    continue

                hit: str | None = None
                if isinstance(node, ast.Name):
                    if node.id in {"xray_oracle_m_ceiling", "verify_zero_oracle_ast"}:
                        continue
                    if any(k in node.id.lower() for k in FORBIDDEN_ORACLE_KEYS):
                        hit = f"Name({node.id})"
                elif isinstance(node, ast.Attribute) and any(k in node.attr.lower() for k in FORBIDDEN_ORACLE_KEYS):
                    hit = f"Attr({node.attr})"
                elif isinstance(node, ast.Constant) and id(node) not in doc_ids and isinstance(node.value, str):
                    val_low = node.value.lower()
                    if any(k in val_low for k in FORBIDDEN_ORACLE_KEYS):
                        if node.value not in {
                            "zero_oracle_ast_violations",
                            "Zero-Oracle AST violations: ",
                            "xray_oracle_vs_s1_vs_s4",
                            "oracle_m_ceiling_acc",
                            "oracle_m_ceiling_p2_t0",
                        } and not (
                            py_path.name == "pool_jobs.py"
                            and "aggregate_and_judge" in fns
                            and any(tok in node.value for tok in ("zero_oracle_ast", "oracle_m_ceiling", "LongMemEval-Oracle"))
                        ):
                            hit = f"Str({node.value!r})"
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and any(k in node.name.lower() for k in FORBIDDEN_ORACLE_KEYS):
                    hit = f"FuncDef({node.name})"

                if hit is not None:
                    fn_label = ".".join(reversed(fns)) if fns else "<module>"
                    msg = f"{py_path.name}:{node.lineno} in {fn_label}: {hit}"
                    oracle_hits_outside_allowlist.append(msg)
                    _add_violation(violations, "Law2", py_path, node.lineno, f"Forbidden oracle token {hit} in {fn_label}")

    # AST-verify 10a/xray.py:xray_oracle_m_ceiling ONLY flows into xray_diagnostics
    xray_10a = PKG_10A / "xray.py"
    pool_10a = PKG_10A / "pool_jobs.py"
    xray_tree = ast.parse(xray_10a.read_text(), filename=str(xray_10a))
    ceiling_call_fns: list[str] = []
    for node in ast.walk(xray_tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for sub in ast.walk(node):
                if isinstance(sub, ast.Name) and sub.id == "xray_oracle_m_ceiling" and sub is not node:
                    ceiling_call_fns.append(node.name)
    pool_tree = ast.parse(pool_10a.read_text(), filename=str(pool_10a))
    pool_call_xray = []
    for node in ast.walk(pool_tree):
        if isinstance(node, ast.Assign):
            for sub in ast.walk(node.value):
                if isinstance(sub, ast.Name) and sub.id == "compute_xray_diagnostics":
                    targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
                    pool_call_xray.extend(targets)
    # Also ensure protocols.py never imports or calls xray_oracle_m_ceiling
    proto_text = (PKG_10A / "protocols.py").read_text()
    xray_isolated = (
        ceiling_call_fns == ["compute_xray_diagnostics"]
        and pool_call_xray == ["xray"]
        and "xray_oracle_m_ceiling" not in proto_text
    )
    if not xray_isolated:
        _add_violation(
            violations,
            "Law2",
            xray_10a,
            94,
            f"xray_oracle_m_ceiling isolation check failed: callers={ceiling_call_fns}, pool={pool_call_xray}",
        )

    return {
        "files_scanned": len(checked_files),
        "oracle_hits_outside_allowlist": oracle_hits_outside_allowlist,
        "xray_oracle_m_ceiling_isolated": xray_isolated,
    }


# =============================================================================
# Law 3: Full Active-Parameter & FFN Parity Law
# =============================================================================


def _check_ffn_and_pos(
    violations: list[dict[str, Any]],
    model: torch.nn.Module,
    name: str,
    src_file: Path,
    min_d_ff: int,
    forbid_pos_emb: bool = True,
) -> list[dict[str, Any]]:
    ffn_layers: list[dict[str, Any]] = []
    for mod_name, mod in model.named_modules():
        if forbid_pos_emb and "pos" in mod_name.lower() and isinstance(mod, torch.nn.Embedding):
            _add_violation(violations, "Law3", src_file, 1, f"{name}: forbidden positional embedding '{mod_name}'")
        for attr in ("ff1", "obs_ff1", "state_ff1", "act_ff1"):
            if hasattr(mod, attr):
                lin = getattr(mod, attr)
                if isinstance(lin, torch.nn.Linear):
                    in_f, out_f = int(lin.in_features), int(lin.out_features)
                    ffn_layers.append({"module": f"{mod_name}.{attr}" if mod_name else attr, "in_features": in_f, "out_features": out_f})
                    if out_f < min_d_ff or out_f < in_f:
                        _add_violation(
                            violations,
                            "Law3",
                            src_file,
                            1,
                            f"{name}: FFN {mod_name}.{attr} ({in_f}->{out_f}) violates d_ff >= max({min_d_ff}, d_model)",
                        )
    return ffn_layers


def audit_law3(violations: list[dict[str, Any]]) -> dict[str, Any]:
    from imm_stage10a_wall1_comp_recon.models import (
        CausalTFRoPEFairModel,
        GatedDeltaNetFairModel,
        MultOpDisentangledModel,
        MultOpUnconstrainedModel,
        ObsRLSAdditiveModel,
    )
    from imm_stage10a_wall1_comp_recon.stats_utils import active_non_emb_params
    from imm_stage10a_wall1_comp_recon.pool_jobs import load_gates as load_gates_10a
    from imm_stage10b_wall2_qwen_text.models import (
        CausalHeadB1,
        GatedDeltaNetAdapterB2,
        GatedDeltaNetB1,
        IMMv2HybridAdapterB2,
        IMMv2ProParaModel,
    )
    from imm_stage10b_wall2_qwen_text.stats_utils import count_trainable_params, load_gates as load_gates_10b

    gates_10a = load_gates_10a()
    gates_10b = load_gates_10b()
    res: dict[str, Any] = {"10a": {}, "10b_b1": {}, "10b_b2": {}}

    # Verify train_entity_bank is strictly dead at eval/inference in 10a/models.py
    m10a_src = (PKG_10A / "models.py").read_text()
    m10a_tree = ast.parse(m10a_src, filename=str(PKG_10A / "models.py"))
    eb_uses: list[str] = []
    for node in ast.walk(m10a_tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name != "__init__":
            for sub in ast.walk(node):
                if isinstance(sub, ast.Attribute) and sub.attr == "train_entity_bank":
                    eb_uses.append(f"{node.name}:{sub.lineno}")
    if eb_uses:
        _add_violation(violations, "Law3", PKG_10A / "models.py", 1, f"train_entity_bank referenced outside __init__: {eb_uses}")
    res["10a_train_entity_bank_eval_refs"] = eb_uses

    lo_a, hi_a = int(gates_10a["param_band_non_emb"][0]), int(gates_10a["param_band_non_emb"][1])
    models_10a = {
        "ProtoA/10a-GatedDeltaNet-Fair": GatedDeltaNetFairModel(118, int(gates_10a["ff_trunk_seq"]), int(gates_10a["ff_dn"])),
        "ProtoA/10a-CausalTF-RoPE-Fair": CausalTFRoPEFairModel(118, int(gates_10a["ff_trunk_seq"]), int(gates_10a["ff_tf"])),
        "ProtoA/10a-ObsRLS-Additive": ObsRLSAdditiveModel(118, 16, int(gates_10a["ff_rls_sig"]), int(gates_10a["ff_rls_obs"])),
        "ProtoA/10a-MultOp-Unconstrained": MultOpUnconstrainedModel(118, 8, int(gates_10a["ff_multop_unc"])),
        "ProtoA/10a-MultOp-Disentangled": MultOpDisentangledModel(118, 6, int(gates_10a["ff_multop_dis_trunk"]), int(gates_10a["ff_multop_dis_head"])),
        "ProtoB/10a-GatedDeltaNet-Concat": GatedDeltaNetFairModel(71, int(gates_10a["ff_trunk_seq"]), int(gates_10a["ff_dn"])),
        "ProtoB/10a-MultOp-Reconsolidate": MultOpDisentangledModel(71, 6, int(gates_10a["ff_multop_dis_trunk"]), int(gates_10a["ff_multop_dis_head"]), n_train_entities=64),
    }
    for label, mod in models_10a.items():
        bd = active_non_emb_params(mod)
        ffns = _check_ffn_and_pos(violations, mod, label, PKG_10A / "models.py", min_d_ff=int(gates_10a["min_d_ff"]), forbid_pos_emb=True)
        if not (lo_a <= bd["non_emb"] <= hi_a):
            _add_violation(violations, "Law3", PKG_10A / "models.py", 1, f"{label} non_emb={bd['non_emb']} outside [{lo_a}, {hi_a}]")
        res["10a"][label] = {"params": bd, "ffn_layers": ffns}

    # 10b Task B1
    lo_b1, hi_b1 = int(gates_10b["b1_param_lo"]), int(gates_10b["b1_param_hi"])
    models_b1 = {
        "10b-Qwen3-CausalHead": CausalHeadB1(int(gates_10b["qwen_hidden_size"]), int(gates_10b["b1_d_model"]), 3),
        "10b-Qwen3-GatedDeltaNet": GatedDeltaNetB1(int(gates_10b["qwen_hidden_size"]), int(gates_10b["b1_d_model"]), 3),
        "10b-Qwen3-IMMv2": IMMv2ProParaModel(int(gates_10b["qwen_hidden_size"]), int(gates_10b["b1_d_model"]), int(gates_10b["b1_d_m"]), 3),
    }
    for label, mod in models_b1.items():
        bd = count_trainable_params(mod)
        ffns = _check_ffn_and_pos(violations, mod, label, PKG_10B / "models.py", min_d_ff=64, forbid_pos_emb=True)
        if not (lo_b1 <= bd["trainable"] <= hi_b1) or bd["total"] != bd["trainable"]:
            _add_violation(violations, "Law3", PKG_10B / "models.py", 143, f"{label} params={bd} outside [{lo_b1}, {hi_b1}]")
        res["10b_b1"][label] = {"params": bd, "ffn_layers": ffns}

    # 10b Task B2
    lo_b2, hi_b2 = int(gates_10b["b2_param_lo"]), int(gates_10b["b2_param_hi"])
    models_b2 = {
        "10b-Qwen3-GatedDeltaNet-Adapter": GatedDeltaNetAdapterB2(
            int(gates_10b["qwen_hidden_size"]), int(gates_10b["b2_d_model"]), int(gates_10b["b2_p_prefix"])
        ),
        "10b-Qwen3-IMMv2-Hybrid": IMMv2HybridAdapterB2(
            int(gates_10b["qwen_hidden_size"]), int(gates_10b["b2_d_model"]), int(gates_10b["b2_d_obs"]),
            int(gates_10b["b2_d_m"]), int(gates_10b["b2_k_cab"]), int(gates_10b["b2_m_kv"]), int(gates_10b["b2_p_prefix"]),
        ),
    }
    b2_counts = []
    for label, mod in models_b2.items():
        bd = count_trainable_params(mod)
        b2_counts.append(bd["trainable"])
        ffns = _check_ffn_and_pos(violations, mod, label, PKG_10B / "models.py", min_d_ff=64, forbid_pos_emb=True)
        if not (lo_b2 <= bd["trainable"] <= hi_b2) or bd["total"] != bd["trainable"]:
            _add_violation(violations, "Law3", PKG_10B / "models.py", 387, f"{label} params={bd} outside [{lo_b2}, {hi_b2}]")
        res["10b_b2"][label] = {"params": bd, "ffn_layers": ffns}
    rel_diff_b2 = abs(b2_counts[0] - b2_counts[1]) / float(max(b2_counts))
    if rel_diff_b2 > 0.05:
        _add_violation(violations, "Law3", PKG_10B / "models.py", 387, f"B2 adapter pairwise diff {rel_diff_b2:.4f} > 0.05")
    res["10b_b2_pairwise_rel_diff"] = rel_diff_b2
    return res


# =============================================================================
# Law 4: Zero-Parameter Statistical Floor Law
# =============================================================================


def audit_law4(violations: list[dict[str, Any]], smoke_10a: dict[str, Any], smoke_10b: dict[str, Any]) -> dict[str, Any]:
    res: dict[str, Any] = {}
    for arm in ("ZeroParam-Majority", "ZeroParam-ActionMarginal"):
        blk = smoke_10a.get("protocol_a", {}).get("results", {}).get(arm)
        if not blk or "held_novel" not in blk or blk["held_novel"]["p2_all"]["n"] <= 0:
            _add_violation(violations, "Law4", SMOKE_10A, 41, f"10a Protocol A missing valid 0-param floor '{arm}'")
        else:
            res[f"10a_a/{arm}"] = blk["held_novel"]["p2_all"]
    for arm in ("0p-Recon-Majority", "0p-Recon-ActionMarginal"):
        blk = smoke_10a.get("protocol_b", {}).get("results", {}).get(arm)
        if not blk or "contextual" not in blk or blk["contextual"]["n"] <= 0:
            _add_violation(violations, "Law4", SMOKE_10A, 767, f"10a Protocol B missing valid 0-param floor '{arm}'")
        else:
            res[f"10a_b/{arm}"] = blk["contextual"]

    for arm in ("0p-Majority-Present", "0p-ActionStep-Empirical"):
        blk = smoke_10b.get("task_b1_propara", {}).get(arm)
        if not blk or blk.get("params", {}).get("trainable") != 0 or blk["slices"]["held"]["n"] <= 0:
            _add_violation(violations, "Law4", SMOKE_10B, 19, f"10b Task B1 missing valid 0-param floor '{arm}'")
        else:
            res[f"10b_b1/{arm}"] = blk["slices"]["held"]

    for arm in ("10b-Qwen3-NoMemory", "10b-Qwen3-TurnRAG-Top4"):
        blk = smoke_10b.get("task_b2_longmemeval", {}).get(arm)
        if not blk or blk.get("params", {}).get("trainable") != 0 or not math.isfinite(float(blk.get("substring_recall", float("nan")))):
            _add_violation(violations, "Law4", SMOKE_10B, 267, f"10b Task B2 missing valid 0-param floor '{arm}'")
        else:
            res[f"10b_b2/{arm}"] = {
                "substring_recall": blk["substring_recall"],
                "token_f1": blk["token_f1"],
            }
    return res


# =============================================================================
# Law 5: Symmetric Calibration Law & Centered BayesCal-Dir Monotonicity
# =============================================================================


def _check_bayescal_neg_logits(fn: Any, call_mode: str) -> dict[str, Any]:
    raw = np.array([[-5.0, -3.0, -8.0]], dtype=np.float64)
    sigmas = [0.0, 0.2, 1.0, 3.0]
    ents, max_ps = [], []
    for sv in sigmas:
        dv = np.array([[sv, sv, sv]] if call_mode == "10b" else [sv], dtype=np.float64)
        scaled = fn(raw, dv, kappa=1.0, temp=1.0) if call_mode == "10b" else fn(raw, t_val=1.0, kappa=1.0, dir_var=dv)
        row = np.asarray(scaled[0], dtype=np.float64)
        e = np.exp(row - row.max())
        p = e / e.sum()
        ents.append(float(-np.sum(p * np.log(np.clip(p, 1e-15, 1.0)))))
        max_ps.append(float(p.max()))
    ent_inc = all(ents[i] < ents[i + 1] for i in range(len(ents) - 1))
    mp_dec = all(max_ps[i] > max_ps[i + 1] for i in range(len(max_ps) - 1))
    return {"sigmas": sigmas, "entropies": ents, "max_probs": max_ps, "strict_monotonic": bool(ent_inc and mp_dec)}


def audit_law5(violations: list[dict[str, Any]], smoke_10a: dict[str, Any], smoke_10b: dict[str, Any]) -> dict[str, Any]:
    from imm_stage10a_wall1_comp_recon.stats_utils import bayescal_dir_logits as bc_10a
    from imm_stage10b_wall2_qwen_text.task_b1_propara import _apply_centered_bayescal_dir as bc_10b

    # Check T* recorded for ALL neural rivals
    cal_a = smoke_10a.get("protocol_a", {}).get("calibration", {})
    for arm in ("10a-GatedDeltaNet-Fair", "10a-CausalTF-RoPE-Fair", "10a-ObsRLS-Additive", "10a-MultOp-Unconstrained", "10a-MultOp-Disentangled"):
        if arm not in cal_a or not (float(cal_a[arm].get("t_val", 0.0)) > 0.0):
            _add_violation(violations, "Law5", SMOKE_10A, 731, f"10a ProtoA missing val-tuned t_val for {arm}")

    cal_b = smoke_10a.get("protocol_b", {}).get("calibration", {})
    for arm in ("10a-GatedDeltaNet-Concat", "10a-MultOp-Isolated", "10a-MultOp-Reconsolidate"):
        if arm not in cal_b or not (float(cal_b[arm].get("t_val", 0.0)) > 0.0):
            _add_violation(violations, "Law5", SMOKE_10A, 960, f"10a ProtoB missing val-tuned t_val for {arm}")

    b1 = smoke_10b.get("task_b1_propara", {})
    for arm in ("10b-Qwen3-CausalHead", "10b-Qwen3-GatedDeltaNet", "10b-Qwen3-IMMv2-Episodic", "10b-Qwen3-IMMv2-Persistent"):
        if arm not in b1 or not (float(b1[arm].get("temp_cal", 0.0)) > 0.0):
            _add_violation(violations, "Law5", SMOKE_10B, 94, f"10b Task B1 missing val-tuned temp_cal for {arm}")

    p10a = _check_bayescal_neg_logits(bc_10a, "10a")
    p10b = _check_bayescal_neg_logits(bc_10b, "10b")
    if not p10a["strict_monotonic"]:
        _add_violation(violations, "Law5", PKG_10A / "stats_utils.py", 218, f"10a bayescal_dir_logits failed negative-logit monotonicity: {p10a}")
    if not p10b["strict_monotonic"]:
        _add_violation(violations, "Law5", PKG_10B / "task_b1_propara.py", 431, f"10b _apply_centered_bayescal_dir failed negative-logit monotonicity: {p10b}")

    return {"10a_probe": p10a, "10b_probe": p10b}


# =============================================================================
# Law 6: Anti-Goodhart Scorer Independence & B2 Scorer Audit
# =============================================================================


def audit_law6(violations: list[dict[str, Any]], smoke_10b: dict[str, Any], device: torch.device) -> dict[str, Any]:
    res: dict[str, Any] = {"external_gt_only": True}

    # Check primary scorer ASTs never touch e_obs / y_obs
    scorer_checks = [
        (PKG_10A / "protocols.py", ("compute_proto_a_slices", "compute_proto_b_slices")),
        (PKG_10B / "propara_loader.py", ("score_propara_logits",)),
        (PKG_10B / "task_b2_longmemeval.py", ("_score_b2_responses",)),
    ]
    for path, fn_names in scorer_checks:
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name in fn_names:
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Name) and any(k in sub.id.lower() for k in ("e_obs", "y_obs", "eobs")):
                        res["external_gt_only"] = False
                        _add_violation(violations, "Law6", path, sub.lineno, f"Scorer {node.name} references {sub.id}")

    # B2 (a) general_chat_ppl_drift_pct live & code audit
    from imm_stage10b_wall2_qwen_text.cache_qwen_hmid import load_frozen_qwen3
    from imm_stage10b_wall2_qwen_text.stats_utils import HMID_CACHE_DIR, load_gates as load_gates_10b
    from imm_stage10b_wall2_qwen_text.task_b2_longmemeval import _upper_qwen_ce_loss

    gates_10b = load_gates_10b()
    l_cache = torch.load(HMID_CACHE_DIR / "longmemeval_hmid.pt", map_location="cpu", weights_only=False)
    gc = l_cache["gen_chat"]
    gc_train = [gc[i] for i in range(len(gc)) if i % 2 == 0]
    gc_test = [gc[i] for i in range(len(gc)) if i % 2 == 1]
    _, qwen = load_frozen_qwen3(str(gates_10b["qwen_model_id"]), device)
    with torch.no_grad():
        losses_none, losses_z8, losses_full = [], [], []
        for s0 in range(0, len(gc_test), 25):
            b = gc_test[s0 : s0 + 25]
            losses_none.append(float(_upper_qwen_ce_loss(qwen, int(gates_10b["l_split"]), None, b, device).item()))
            z8 = torch.zeros(len(b), int(gates_10b["b2_p_prefix"]), int(gates_10b["qwen_hidden_size"]), dtype=torch.bfloat16, device=device)
            losses_z8.append(float(_upper_qwen_ce_loss(qwen, int(gates_10b["l_split"]), z8, b, device).item()))
            ce_f = []
            for it in b:
                ids = torch.cat([it["q_ids_t"], it["ans_ids_t"]]).unsqueeze(0).to(device)
                lq = int(it["q_ids_t"].shape[0])
                lg = qwen(ids).logits[0, lq - 1 : -1].float()
                ce_f.append(F.cross_entropy(lg, it["ans_ids_t"].to(device), reduction="none"))
            losses_full.append(float(torch.cat(ce_f).mean().item()))
    del qwen
    if device.type == "cuda":
        torch.cuda.empty_cache()

    ppl_none = float(np.exp(np.mean(losses_none)))
    ppl_z8 = float(np.exp(np.mean(losses_z8)))
    ppl_full = float(np.exp(np.mean(losses_full)))
    zero_pref_ce_diff = abs(float(np.mean(losses_none)) - float(np.mean(losses_z8)))

    b2_src = (PKG_10B / "task_b2_longmemeval.py").read_text()
    b2_tree = ast.parse(b2_src, filename=str(PKG_10B / "task_b2_longmemeval.py"))

    # 1) Verify unshifted lower-layer position_ids [0 .. lq + la - 1] with negative prefix pos [-p_len .. 0)
    pos_unshifted = (
        "pos_ids[bi, :p_len] = torch.arange(-p_len, 0, device=device)" in b2_src
        and "pos_ids[bi, cur : cur + lq + la] = torch.arange(lq + la, device=device)" in b2_src
    )
    # 2) Verify gen_chat_train and gen_chat_test are disjoint 50/50 splits and never crossed
    gc_disjoint_split = (
        "gen_chat_train_idx = [i for i in range(len(gen_chat)) if i % 2 == 0]" in b2_src
        and "gen_chat_test_idx = [i for i in range(len(gen_chat)) if i % 2 == 1]" in b2_src
        and "assert set(gen_chat_train_idx).isdisjoint(set(gen_chat_test_idx))" in b2_src
    )
    # Inspect run_task_b2 calls via AST to confirm _train_b2_adapter gets gen_chat_train & PPL eval gets gen_chat_test
    train_gc_args: list[str] = []
    eval_gc_args: list[str] = []
    turnrag_calls_ppl = False
    for node in ast.walk(b2_tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id == "_train_b2_adapter" and len(node.args) >= 5 and isinstance(node.args[4], ast.Name):
                train_gc_args.append(node.args[4].id)
            elif node.func.id == "_compute_gen_chat_ppl" and len(node.args) >= 3 and isinstance(node.args[2], ast.Name):
                eval_gc_args.append(node.args[2].id)
            elif node.func.id == "_compute_turnrag_gen_chat_ppl" and len(node.args) >= 3 and isinstance(node.args[2], ast.Name):
                turnrag_calls_ppl = (node.args[2].id == "gen_chat_test")

    gc_train_eval_clean = (
        gc_disjoint_split
        and len(train_gc_args) == 2
        and all(a == "gen_chat_train" for a in train_gc_args)
        and len(eval_gc_args) == 3
        and all(a == "gen_chat_test" for a in eval_gc_args)
        and turnrag_calls_ppl
    )

    res["b2_gen_chat_ppl_audit"] = {
        "ppl_nomemory_upper_qwen": ppl_none,
        "ppl_full_qwen3_ref": ppl_full,
        "ppl_zero_prefix_8_unshifted": ppl_z8,
        "zero_prefix_ce_diff": zero_pref_ce_diff,
        "smoke_nomem_ppl": smoke_10b["task_b2_longmemeval"]["10b-Qwen3-NoMemory"]["general_chat_ppl"],
        "smoke_turnrag_ppl": smoke_10b["task_b2_longmemeval"]["10b-Qwen3-TurnRAG-Top4"]["general_chat_ppl"],
        "smoke_turnrag_drift_pct": smoke_10b["task_b2_longmemeval"]["10b-Qwen3-TurnRAG-Top4"]["general_chat_ppl_drift_pct"],
        "smoke_gdn_ppl": smoke_10b["task_b2_longmemeval"]["10b-Qwen3-GatedDeltaNet-Adapter"]["general_chat_ppl"],
        "smoke_gdn_drift_pct": smoke_10b["task_b2_longmemeval"]["10b-Qwen3-GatedDeltaNet-Adapter"]["general_chat_ppl_drift_pct"],
        "smoke_imm_ppl": smoke_10b["task_b2_longmemeval"]["10b-Qwen3-IMMv2-Hybrid"]["general_chat_ppl"],
        "smoke_imm_drift_pct": smoke_10b["task_b2_longmemeval"]["10b-Qwen3-IMMv2-Hybrid"]["general_chat_ppl_drift_pct"],
        "pos_ids_unshifted": pos_unshifted,
        "gen_chat_disjoint_50_50": gc_disjoint_split,
        "train_gc_args": train_gc_args,
        "eval_gc_args": eval_gc_args,
        "turnrag_runs_compute_ppl": turnrag_calls_ppl,
    }
    if not pos_unshifted or zero_pref_ce_diff > 0.05:
        _add_violation(
            violations,
            "Law6",
            PKG_10B / "task_b2_longmemeval.py",
            123,
            f"B2 _upper_qwen_ce_loss failed unshifted position_ids check (pos_unshifted={pos_unshifted}, zero_pref_ce_diff={zero_pref_ce_diff:.6f})",
        )
    if not gc_train_eval_clean:
        _add_violation(
            violations,
            "Law6",
            PKG_10B / "task_b2_longmemeval.py",
            623,
            f"B2 gen_chat train/test disjointness or TurnRAG PPL check failed (train={train_gc_args}, eval={eval_gc_args}, turnrag={turnrag_calls_ppl})",
        )

    # B2 (b) abstention_acc_pct & balanced abstention audit
    n_test = len(l_cache["test"])
    n_abs = sum(1 for it in l_cache["test"] if it["gt_meta"]["is_abs"])
    gdn_b2 = smoke_10b["task_b2_longmemeval"]["10b-Qwen3-GatedDeltaNet-Adapter"]
    imm_b2 = smoke_10b["task_b2_longmemeval"]["10b-Qwen3-IMMv2-Hybrid"]
    bal_tune_ok = ("bal = 0.5 * tpr + 0.5 * tnr" in b2_src) and ("0.35 * tpr + 0.65 * tnr" not in b2_src)
    bal_metric_ok = "balanced_abstention_acc_pct" in gdn_b2 and "balanced_abstention_acc_pct" in imm_b2
    res["b2_abstention_audit"] = {
        "n_test": n_test,
        "n_abs": n_abs,
        "trivial_never_abstain_acc_pct": 100.0 * (n_test - n_abs) / float(n_test),
        "balanced_tuning_05_05": bal_tune_ok,
        "balanced_metric_present": bal_metric_ok,
        "gdn_abstention_acc_pct": gdn_b2["abstention_acc_pct"],
        "gdn_balanced_abstention_acc_pct": gdn_b2.get("balanced_abstention_acc_pct"),
        "gdn_abstention_abs_recall_pct": gdn_b2["abstention_abs_recall_pct"],
        "gdn_abstain_thresh": gdn_b2["abstain_thresh"],
        "imm_abstention_acc_pct": imm_b2["abstention_acc_pct"],
        "imm_balanced_abstention_acc_pct": imm_b2.get("balanced_abstention_acc_pct"),
        "imm_abstention_abs_recall_pct": imm_b2["abstention_abs_recall_pct"],
        "imm_abstain_thresh": imm_b2["abstain_thresh"],
    }
    if not bal_tune_ok or not bal_metric_ok:
        _add_violation(
            violations,
            "Law6",
            PKG_10B / "task_b2_longmemeval.py",
            444,
            f"B2 abstention tuning/scoring missing balanced 0.5*tpr+0.5*tnr or balanced_abstention_acc_pct (bal_tune_ok={bal_tune_ok}, bal_metric_ok={bal_metric_ok})",
        )
    if gdn_b2["abstention_abs_recall_pct"] <= 0.0 or imm_b2["abstention_abs_recall_pct"] <= 0.0:
        _add_violation(
            violations,
            "Law6",
            PKG_10B / "task_b2_longmemeval.py",
            444,
            (
                f"abstention_abs_recall_pct <= 0.0% "
                f"(gdn={gdn_b2['abstention_abs_recall_pct']}%, imm={imm_b2['abstention_abs_recall_pct']}%)"
            ),
        )
    return res


# =============================================================================
# Law 7: Causality & Label-Scramble Live Traps
# =============================================================================


def audit_law7(violations: list[dict[str, Any]], device: torch.device) -> dict[str, Any]:
    res: dict[str, Any] = {}

    # 10a Protocols A & B
    from imm_latent_physics_world.world import UNK_ENT, build_dataset
    from imm_stage10a_wall1_comp_recon.models import (
        CausalTFRoPEFairModel,
        GatedDeltaNetFairModel,
        MultOpDisentangledModel,
        MultOpUnconstrainedModel,
        ObsRLSAdditiveModel,
    )
    from imm_stage10a_wall1_comp_recon.pool_jobs import load_gates as load_gates_10a
    from imm_stage10a_wall1_comp_recon.protocols import _check_future_peek_and_scramble, prepare_protocol_a_inputs, prepare_protocol_b_inputs
    from imm_stage10a_wall1_comp_recon.world_recon import build_recon_dataset

    gates_10a = load_gates_10a()
    ba = build_dataset(209, strict_sha=True)
    hn = prepare_protocol_a_inputs(ba.test_held_novel, device, mask_entities=True)
    a_models = {
        "GatedDeltaNetFair": (GatedDeltaNetFairModel(ba.vocab_size, int(gates_10a["ff_trunk_seq"]), int(gates_10a["ff_dn"])).to(device).eval(), False),
        "CausalTFRoPEFair": (CausalTFRoPEFairModel(ba.vocab_size, int(gates_10a["ff_trunk_seq"]), int(gates_10a["ff_tf"])).to(device).eval(), False),
        "ObsRLSAdditive": (ObsRLSAdditiveModel(ba.vocab_size, 16, int(gates_10a["ff_rls_sig"]), int(gates_10a["ff_rls_obs"])).to(device).eval(), True),
        "MultOpUnconstrained": (MultOpUnconstrainedModel(ba.vocab_size, 8, int(gates_10a["ff_multop_unc"])).to(device).eval(), True),
        "MultOpDisentangled": (MultOpDisentangledModel(ba.vocab_size, 6, int(gates_10a["ff_multop_dis_trunk"]), int(gates_10a["ff_multop_dis_head"])).to(device).eval(), True),
    }
    res["10a_proto_a"] = {}
    with torch.no_grad():
        for name, (mod, is_rls) in a_models.items():
            fn = (lambda x, rm, _m=mod: _m.infer_stream(x, rm)["logits"]) if is_rls else (lambda x, rm, _m=mod: _m.forward_stream(x, rm))
            pk, sc = _check_future_peek_and_scramble(fn, hn["stream_tokens"], hn["reset_mask"], t_checks=(3, 8))
            res["10a_proto_a"][name] = {"future_peek_max": pk, "y_test_scramble_gap": sc}
            if pk > 1e-5 or sc != 0.0:
                _add_violation(violations, "Law7", PKG_10A / "protocols.py", 752, f"10a ProtoA {name} failed Law 7: peek={pk}, scramble={sc}")

    bb = build_recon_dataset(209)
    tb = prepare_protocol_b_inputs(bb.test, device)
    dn_b = GatedDeltaNetFairModel(bb.vocab_size, int(gates_10a["ff_trunk_seq"]), int(gates_10a["ff_dn"])).to(device).eval()
    rec_b = MultOpDisentangledModel(bb.vocab_size, 6, int(gates_10a["ff_multop_dis_trunk"]), int(gates_10a["ff_multop_dis_head"]), n_train_entities=64).to(device).eval()
    res["10a_proto_b"] = {}
    with torch.no_grad():
        for name, fn in (
            ("GatedDeltaNetConcat", lambda x, rm: dn_b.forward_stream(x, rm)),
            ("MultOpReconsolidate", lambda x, rm: rec_b.infer_stream_recon(x, rm, bb.handle_start, bb.n_handles, gamma_recon=1.0)["logits"]),
        ):
            pk, sc = _check_future_peek_and_scramble(fn, tb["stream_tokens"], tb["reset_mask"], t_checks=(8, 20))
            res["10a_proto_b"][name] = {"future_peek_max": pk, "y_test_scramble_gap": sc}
            if pk > 1e-5 or sc != 0.0:
                _add_violation(violations, "Law7", PKG_10A / "protocols.py", 1058, f"10a ProtoB {name} failed Law 7: peek={pk}, scramble={sc}")

    # 10b Task B1 & B2
    from imm_stage10b_wall2_qwen_text.models import (
        CausalHeadB1,
        GatedDeltaNetAdapterB2,
        GatedDeltaNetB1,
        IMMv2HybridAdapterB2,
        IMMv2ProParaModel,
    )
    from imm_stage10b_wall2_qwen_text.stats_utils import HMID_CACHE_DIR, load_gates as load_gates_10b
    from imm_stage10b_wall2_qwen_text.task_b1_propara import _run_immv2_rls_inference, _trajs_to_padded_tensors
    from imm_stage10b_wall2_qwen_text.task_b2_longmemeval import prepare_b2_inputs

    gates_10b = load_gates_10b()
    p_cache = torch.load(HMID_CACHE_DIR / "propara_hmid.pt", map_location="cpu", weights_only=False)
    trajs, h_pad, _, _ = _trajs_to_padded_tensors(p_cache["test"], device)
    n_rows = len(p_cache["test"]["para_ids"])
    res["10b_b1"] = {}
    with torch.no_grad():
        for name, cls in (("CausalHeadB1", CausalHeadB1), ("GatedDeltaNetB1", GatedDeltaNetB1)):
            m = cls(int(gates_10b["qwen_hidden_size"]), int(gates_10b["b1_d_model"]), 3).to(device).eval()
            base = m(h_pad[:16])
            pk = 0.0
            for tp in (2, 4):
                pert = h_pad[:16].clone()
                pert[:, tp:, :] = 0.0
                pk = max(pk, float((base[:, :tp] - m(pert)[:, :tp]).abs().max().item()))
            sc = float((base - m(h_pad[:16])).abs().max().item())
            res["10b_b1"][name] = {"future_peek_max": pk, "y_test_scramble_gap": sc}
            if pk > 1e-5 or sc != 0.0:
                _add_violation(violations, "Law7", PKG_10B / "models.py", 143, f"10b B1 {name} failed Law 7: peek={pk}, scramble={sc}")

        imm = IMMv2ProParaModel(int(gates_10b["qwen_hidden_size"]), int(gates_10b["b1_d_model"]), int(gates_10b["b1_d_m"]), 3).to(device).eval()
        # Episodic: perturb all trajectories at t >= tp
        base_epi = _run_immv2_rls_inference(imm, trajs, h_pad, n_rows, persistent=False, gamma=1.0)["logits"]
        pk_epi = 0.0
        for tp in (2, 4):
            pert = h_pad.clone()
            pert[:, tp:, :] = 0.0
            pert_lg = _run_immv2_rls_inference(imm, trajs, pert, n_rows, persistent=False, gamma=1.0)["logits"]
            for tr in trajs:
                if tr["length"] > tp:
                    idx = tr["orig_indices"][:tp]
                    pk_epi = max(pk_epi, float(np.abs(base_epi[idx] - pert_lg[idx]).max()))
        sc_epi = float(np.abs(base_epi - _run_immv2_rls_inference(imm, trajs, h_pad, n_rows, persistent=False, gamma=1.0)["logits"]).max())
        res["10b_b1"]["IMMv2ProPara_Episodic"] = {"future_peek_max": pk_epi, "y_test_scramble_gap": sc_epi}
        if pk_epi > 1e-5 or sc_epi != 0.0:
            _add_violation(violations, "Law7", PKG_10B / "task_b1_propara.py", 271, f"10b B1 IMMv2ProPara_Episodic failed Law 7: peek={pk_epi}, scramble={sc_epi}")

        # Persistent: perturb single trajectory tr_i at t >= tp and verify both tr_i[:tp] and all earlier trajectories stay invariant
        base_per = _run_immv2_rls_inference(imm, trajs, h_pad, n_rows, persistent=True, gamma=1.0)["logits"]
        pk_per = 0.0
        long_trajs = [i for i, tr in enumerate(trajs) if tr["length"] > 2][:12]
        for ti in long_trajs:
            pert = h_pad.clone()
            pert[ti, 2:, :] = 0.0
            pert_lg = _run_immv2_rls_inference(imm, trajs, pert, n_rows, persistent=True, gamma=1.0)["logits"]
            idx_intra = trajs[ti]["orig_indices"][:2]
            pk_per = max(pk_per, float(np.abs(base_per[idx_intra] - pert_lg[idx_intra]).max()))
            for prev_i in range(ti):
                idx_prev = trajs[prev_i]["orig_indices"]
                pk_per = max(pk_per, float(np.abs(base_per[idx_prev] - pert_lg[idx_prev]).max()))
        sc_per = float(np.abs(base_per - _run_immv2_rls_inference(imm, trajs, h_pad, n_rows, persistent=True, gamma=1.0)["logits"]).max())
        res["10b_b1"]["IMMv2ProPara_Persistent"] = {"future_peek_max": pk_per, "y_test_scramble_gap": sc_per}
        if pk_per > 1e-5 or sc_per != 0.0:
            _add_violation(violations, "Law7", PKG_10B / "task_b1_propara.py", 271, f"10b B1 IMMv2ProPara_Persistent failed Law 7: peek={pk_per}, scramble={sc_per}")

    l_cache = torch.load(HMID_CACHE_DIR / "longmemeval_hmid.pt", map_location="cpu", weights_only=False)
    th, ts, tm, _, qp = prepare_b2_inputs(l_cache["test"][:8], l_cache["unique_turn_hmid"], device)
    gdn_b2 = GatedDeltaNetAdapterB2(int(gates_10b["qwen_hidden_size"]), int(gates_10b["b2_d_model"]), int(gates_10b["b2_p_prefix"])).to(device).eval()
    imm_b2 = IMMv2HybridAdapterB2(
        int(gates_10b["qwen_hidden_size"]), int(gates_10b["b2_d_model"]), int(gates_10b["b2_d_obs"]),
        int(gates_10b["b2_d_m"]), int(gates_10b["b2_k_cab"]), int(gates_10b["b2_m_kv"]), int(gates_10b["b2_p_prefix"]),
    ).to(device).eval()
    res["10b_b2"] = {}
    with torch.no_grad():
        tp = 16
        th_p = th.clone()
        th_p[:, tp:, :] = 0.0
        h1 = gdn_b2.turn_ln(gdn_b2.turn_proj(th.float())) + gdn_b2.sess_emb(ts.clamp(0, 31))
        h2 = gdn_b2.turn_ln(gdn_b2.turn_proj(th_p.float())) + gdn_b2.sess_emb(ts.clamp(0, 31))
        for blk in gdn_b2.blocks:
            h1 = blk(h1)
            h2 = blk(h2)
        pk_gdn = float((h1[:, :tp] - h2[:, :tp]).abs().max().item())
        o1 = gdn_b2(th, ts, qp, turn_mask=tm)
        o2 = gdn_b2(th, ts, qp, turn_mask=tm)
        sc_gdn = float(max((o1[k].float() - o2[k].float()).abs().max().item() for k in ("s_pref", "rel_gate", "abs_logit")))
        res["10b_b2"]["GatedDeltaNetAdapterB2"] = {"stream_future_peek_max": pk_gdn, "y_test_scramble_gap": sc_gdn}
        if pk_gdn > 1e-5 or sc_gdn != 0.0:
            _add_violation(violations, "Law7", PKG_10B / "models.py", 387, f"10b B2 GDN failed Law 7: peek={pk_gdn}, scramble={sc_gdn}")

        e1 = imm_b2.encode_e_obs_whitened(th.float())
        e2 = imm_b2.encode_e_obs_whitened(th_p.float())
        qo = imm_b2.encode_e_obs_whitened(qp.float())
        s1 = imm_b2.stream_scan_mechanisms(e1, qo, tm)
        s2 = imm_b2.stream_scan_mechanisms(e2, qo, tm)
        pk_imm = max(float((s1[k][:, :tp].float() - s2[k][:, :tp].float()).abs().max().item()) for k in ("resp_seq", "chi2_pass", "cusum_spikes", "cusum_triggers"))
        oi1 = imm_b2(th, ts, qp, turn_mask=tm)
        oi2 = imm_b2(th, ts, qp, turn_mask=tm)
        sc_imm = float(max((oi1[k].float() - oi2[k].float()).abs().max().item() for k in ("s_pref", "rel_gate", "abs_logit")))
        res["10b_b2"]["IMMv2HybridAdapterB2"] = {"stream_future_peek_max": pk_imm, "y_test_scramble_gap": sc_imm}
        if pk_imm > 1e-5 or sc_imm != 0.0:
            _add_violation(violations, "Law7", PKG_10B / "models.py", 490, f"10b B2 IMMv2 failed Law 7: peek={pk_imm}, scramble={sc_imm}")
    return res


# =============================================================================
# Law 8: Non-Empty Numeric gates.json Law
# =============================================================================


def audit_law8(violations: list[dict[str, Any]]) -> dict[str, Any]:
    g10a_path = PKG_10A / "gates.json"
    g10b_path = PKG_10B / "gates.json"
    g10a = json.loads(g10a_path.read_text())
    g10b = json.loads(g10b_path.read_text())

    cap_keys_10a = [
        "proto_a_held_novel_min",
        "proto_a_must_beat_rivals_p_max",
        "proto_b_ctx_transfer_min",
        "proto_b_core_bleed_max",
        "future_peek_max",
        "y_test_scramble_gap_exact",
    ]
    found_10a = {k: g10a[k] for k in cap_keys_10a if k in g10a and isinstance(g10a[k], (int, float)) and not isinstance(g10a[k], bool)}
    if len(found_10a) != len(cap_keys_10a):
        _add_violation(violations, "Law8", g10a_path, 1, f"10a/gates.json missing numeric capability gates: {set(cap_keys_10a) - set(found_10a)}")
    if not (isinstance(g10a.get("p_alpha"), (int, float)) and g10a["p_alpha"] <= 0.05):
        _add_violation(violations, "Law8", g10a_path, 15, f"10a/gates.json invalid p_alpha={g10a.get('p_alpha')}")
    if g10a.get("public_beat_claim") is not False or g10a.get("is_general_model") is not False:
        _add_violation(violations, "Law8", g10a_path, 23, "10a/gates.json public_beat_claim/is_general_model must be false")

    # 10b/gates.json check
    if not (isinstance(g10b.get("p_alpha"), (int, float)) and not isinstance(g10b.get("p_alpha"), bool) and g10b["p_alpha"] <= 0.05):
        _add_violation(violations, "Law8", g10b_path, 1, f"10b/gates.json missing or invalid p_alpha <= 0.05 (got {g10b.get('p_alpha')!r})")
    if g10b.get("public_beat_claim") is not False or g10b.get("is_general_model") is not False:
        _add_violation(violations, "Law8", g10b_path, 54, "10b/gates.json public_beat_claim/is_general_model must be false")

    non_cap_hyperparams = {
        "propara_max_len",
        "lme_max_turns_per_session",
        "lme_turn_max_len",
        "lme_q_max_len",
        "lme_ans_max_len",
        "lme_gen_max_new_tokens",
        "b1_lr_min",
        "b2_lr_min",
    }
    b10_cap_candidates = {
        k: v for k, v in g10b.items()
        if k not in non_cap_hyperparams
        and isinstance(v, (int, float))
        and not isinstance(v, bool)
        and any(tok in k for tok in ("_min", "_max", "p_alpha", "bleed", "recall", "drift", "peek", "scramble", "auroc", "must_beat"))
    }
    if not b10_cap_candidates:
        _add_violation(
            violations,
            "Law8",
            g10b_path,
            1,
            "10b/gates.json defines ZERO numeric capability gates (only hyperparams, split sizes, param bands, and repeat_tol)",
        )

    return {
        "10a": {"capability_gates": found_10a, "p_alpha": g10a.get("p_alpha"), "public_beat_claim": g10a.get("public_beat_claim"), "is_general_model": g10a.get("is_general_model")},
        "10b": {"capability_gates": b10_cap_candidates, "p_alpha": g10b.get("p_alpha"), "public_beat_claim": g10b.get("public_beat_claim"), "is_general_model": g10b.get("is_general_model")},
    }


def main() -> int:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    smoke_10a = json.loads(SMOKE_10A.read_text())
    smoke_10b = json.loads(SMOKE_10B.read_text())
    violations: list[dict[str, Any]] = []

    report = {
        "stage": "stage10_prepool_audit",
        "device": str(device),
        "law1_identical_input_hooks": audit_law1(violations, device),
        "law2_zero_oracle_ast": audit_law2(violations),
        "law3_param_and_ffn_parity": audit_law3(violations),
        "law4_zero_param_floors": audit_law4(violations, smoke_10a, smoke_10b),
        "law5_calibration_and_bayescal": audit_law5(violations, smoke_10a, smoke_10b),
        "law6_scorer_independence_and_b2_audit": audit_law6(violations, smoke_10b, device),
        "law7_causality_and_scramble": audit_law7(violations, device),
        "law8_gates_json": audit_law8(violations),
    }

    verdict = "PASS" if len(violations) == 0 else "FAIL"
    payload = {
        "PRE_POOL_AUDIT": verdict,
        "violation_count": len(violations),
        "violations": violations,
        "details": report,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n")

    print(f"PRE_POOL_AUDIT == {verdict} (violations={len(violations)})")
    for idx, v in enumerate(violations, 1):
        print(f"  [{idx}] {v['law']} | {v['location']} | {v['reason']}")
    print(f"Report written to {OUT_JSON}")
    return 0 if len(violations) == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
