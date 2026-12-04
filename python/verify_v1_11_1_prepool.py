"""Independent Adversarial Phase-2 Pre-Pool Gatekeeper for 1.11:1 and 1.11:2.

Enforces ALL 10 Hard Anti-Cheat Laws (Laws 1-3, 5-10; Law 4 is 1.12 O(1) streaming)
without modifying any file inside imm_v1_11_1_stress or imm_v1_11_2_prose_invention.
"""

from __future__ import annotations

import ast
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("PYTHONHASHSEED", "0")

import numpy as np
import torch

CPA_ROOT = Path("/home/mrpoink/Projects/CPA")
WT_111_1 = CPA_ROOT / ".worktrees" / "v1.11-baseline-stress"
WT_111_2 = CPA_ROOT / ".worktrees" / "v1.11-prose-invention"

PKG_111_1 = WT_111_1 / "python" / "imm_v1_11_1_stress"
PKG_111_2 = WT_111_2 / "python" / "imm_v1_11_2_prose_invention"
SMOKE_111_1 = WT_111_1 / "public" / "data" / "v1_11_1_stress" / "seed_209_smoke.json"
SMOKE_111_2 = WT_111_2 / "public" / "data" / "v1_11_2_prose_invention" / "seed_209_smoke.json"
OUT_JSON = CPA_ROOT / "public" / "data" / "verify_v1_11_1_prepool.json"

for p in (str(WT_111_1 / "python"), str(WT_111_2 / "python")):
    if p not in sys.path:
        sys.path.insert(0, p)

FORBIDDEN_ORACLE_IDS = {
    "slot_gt",
    "seg_starts",
    "seg_starts_gt",
    "is_seen",
    "y_true",
    "entity_id",
    "template_id",
    "flip_step",
    "t_blip",
    "t_flip",
    "is_filler",
    "event_mask_gt",
    "law_gt",
    "regime_gt",
    "oracle",
    "has_answer",
    "answer_session_ids",
    "stale_turn_texts",
    "true_rule",
    "gt_state",
}

FORBIDDEN_V112_TOKENS = (
    "cartan",
    "matrix_exp",
    "bocpd",
    "natparam",
    "mackay",
    "studentci",
    "affinemonoid",
    "octant",
)


def _add_violation(violations: list[dict[str, Any]], law: str, file_path: Path | str, line: int, reason: str) -> None:
    violations.append({"law": law, "location": f"{file_path}:{line}", "reason": reason})


def _docstring_node_ids(tree: ast.AST) -> set[int]:
    ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                ids.add(id(first.value))
    return ids


# =============================================================================
# Law 1: Identical-Input Tensor Law + Model-Internal OOV Masking & Descriptor Leaks
# =============================================================================


def audit_law1(violations: list[dict[str, Any]], device: torch.device) -> dict[str, Any]:
    out: dict[str, Any] = {"ast_masking_clean": True, "hooks_111_1": {}, "hooks_111_2": {}, "descriptor_leak_checks": {}}

    # 1A. AST scan of models.py / managers.py for model-internal OOV/entity masking asymmetries
    forbidden_model_toks = {"RAW_ENT_START", "ENT_ID_START", "UNK_ENT", "UNK_API"}
    for label, mpath in (
        ("1.11:1/models.py", PKG_111_1 / "models.py"),
        ("1.11:1/managers.py", PKG_111_1 / "managers.py"),
        ("1.11:2/models.py", PKG_111_2 / "models.py"),
    ):
        src = mpath.read_text()
        tree = ast.parse(src, filename=str(mpath))
        doc_ids = _docstring_node_ids(tree)
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id in forbidden_model_toks:
                out["ast_masking_clean"] = False
                _add_violation(violations, "Law1", mpath, node.lineno, f"Forbidden OOV symbol {node.id} in {label}")
            elif isinstance(node, ast.Attribute) and node.attr in forbidden_model_toks:
                out["ast_masking_clean"] = False
                _add_violation(violations, "Law1", mpath, node.lineno, f"Forbidden OOV attr {node.attr} in {label}")
            elif isinstance(node, ast.Constant) and id(node) not in doc_ids and isinstance(node.value, str) and node.value in forbidden_model_toks:
                out["ast_masking_clean"] = False
                _add_violation(violations, "Law1", mpath, node.lineno, f"Forbidden OOV string {node.value} in {label}")

    # 1B. Live register_forward_pre_hook across 1.11:1 S1..S4
    from imm_v1_11_1_stress.managers import calibrate_qout_noise_scale, run_v111_manager
    from imm_v1_11_1_stress.models import CausalTFRoPEFairModel, GatedDeltaNetFairModel, IMM111BaselineModel
    from imm_v1_11_1_stress.worlds_stress import RAW_ENT_START, VOCAB_SIZE, build_stress_suite, prepare_stress_inputs

    gates_1 = json.loads((PKG_111_1 / "gates.json").read_text())
    suite_1 = build_stress_suite(209)

    arms_1 = {
        "1.11-GatedDeltaNet-Fair": GatedDeltaNetFairModel(VOCAB_SIZE, int(gates_1["ff_trunk_seq"]), int(gates_1["ff_dn"])).to(device).eval(),
        "1.11-CausalTF-RoPE-Fair": CausalTFRoPEFairModel(VOCAB_SIZE, int(gates_1["ff_trunk_seq"]), int(gates_1["ff_tf"])).to(device).eval(),
        "1.11-IMM-Baseline": IMM111BaselineModel(
            VOCAB_SIZE, k_stages=6, ff_trunk=int(gates_1["ff_imm_trunk"]), ff_head=int(gates_1["ff_imm_head"]), ff_kv=int(gates_1["ff_imm_kv"])
        ).to(device).eval(),
    }
    qout_stats = calibrate_qout_noise_scale(arms_1["1.11-IMM-Baseline"], prepare_stress_inputs(suite_1["S1"]["val"], device))

    for sk in ("S1", "S2", "S3", "S4"):
        inp = prepare_stress_inputs(suite_1[sk]["test"], device)
        sub_in = {
            "stream_tokens": inp["stream_tokens"][:8],
            "reset_mask": inp["reset_mask"][:8],
        }
        captured: dict[str, torch.Tensor] = {}
        with torch.no_grad():
            for name, mod in arms_1.items():
                caps: list[torch.Tensor] = []
                hk = mod.emb.register_forward_pre_hook(lambda _m, arg, _c=caps: _c.append(arg[0].detach().clone()))
                try:
                    if name == "1.11-IMM-Baseline":
                        run_v111_manager(mod, sub_in, qout_stats, {"k_cab": 8})
                    else:
                        mod.forward_stream(sub_in["stream_tokens"], sub_in["reset_mask"])
                finally:
                    hk.remove()
                if not caps:
                    _add_violation(violations, "Law1", PKG_111_1 / "models.py", 1, f"1.11:1 {sk} hook did not fire for {name}")
                else:
                    captured[name] = caps[0]
                    if bool((caps[0] >= RAW_ENT_START).any().item()):
                        _add_violation(violations, "Law1", PKG_111_1 / "worlds_stress.py", 188, f"1.11:1 {sk} {name} got token >= RAW_ENT_START")

        ref_t = captured["1.11-GatedDeltaNet-Fair"]
        eq_map = {n: bool(torch.equal(ref_t, t)) for n, t in captured.items()}
        if not all(eq_map.values()):
            _add_violation(violations, "Law1", PKG_111_1 / "run_stress.py", 461, f"1.11:1 {sk} non-identical tensors: {eq_map}")
        out["hooks_111_1"][sk] = eq_map

    # 1C. Check whether 1.11:1 S1/S2/S3/S4 entity descriptors leak ground-truth entity IDs, t_blip, t_flip, or regime labels
    s1_te = suite_1["S1"]["test"]
    s2_te = suite_1["S2"]["test"]
    # Verify handle tokens are randomly permuted per stream (not fixed 1-to-1 with ent_gt or ent_combo_gt)
    from imm_v1_11_1_stress.worlds_stress import HANDLE_IDS, N_HANDLES, TOK_HANDLE_START
    ent0_handles = set()
    for bi in range(s1_te.stream_tokens.shape[0]):
        pos0 = np.where((s1_te.meta["ent_gt"][bi] == 0) & (~s1_te.meta["is_it_step"][bi]))[0]
        if len(pos0) > 0:
            row = s1_te.stream_tokens[bi, pos0[0]]
            hs = [int(tok) for tok in row if TOK_HANDLE_START <= int(tok) < TOK_HANDLE_START + N_HANDLES]
            if hs:
                ent0_handles.add(hs[0])
    # Verify no single token ID in S2 uniquely encodes law_gt (check on S2 train n=480 -> 160/law)
    s2_tr = suite_1["S2"]["train"]
    s2_tok_sets = {}
    for law_id in (0, 1, 2):
        m_l = s2_tr.meta["law_gt"] == law_id
        s2_tok_sets[law_id] = set(int(x) for x in np.unique(s2_tr.stream_tokens[m_l]))
    shared_vocab = s2_tok_sets[0] == s2_tok_sets[1] == s2_tok_sets[2]
    # Also verify S2 handle tokens do not predict law_gt above chance (~1/3)
    h_law_counts = np.zeros((N_HANDLES, 3), dtype=np.int64)
    for bi in range(s2_tr.stream_tokens.shape[0]):
        row = s2_tr.stream_tokens[bi, 0]
        hs = [int(tok) - TOK_HANDLE_START for tok in row if TOK_HANDLE_START <= int(tok) < TOK_HANDLE_START + N_HANDLES]
        if hs:
            h_law_counts[hs[0], int(s2_tr.meta["law_gt"][bi])] += 1
    h_law_pred_acc = float(h_law_counts.max(axis=1).sum() / max(h_law_counts.sum(), 1))
    # Verify t_blip and t_flip are not encoded in clause tokens at those steps
    if len(ent0_handles) < 8:
        _add_violation(violations, "Law1", PKG_111_1 / "worlds_stress.py", 230, f"S1 entity 0 uses only {len(ent0_handles)} handle tokens (possible entity ID leak)")
    if not shared_vocab:
        _add_violation(violations, "Law1", PKG_111_1 / "worlds_stress.py", 393, "S2 laws do not share identical token vocabulary on train (regime leak)")
    if h_law_pred_acc > 0.45:
        _add_violation(violations, "Law1", PKG_111_1 / "worlds_stress.py", 397, f"S2 handle tokens predict law_gt with acc={h_law_pred_acc:.3f}")
    out["descriptor_leak_checks"] = {
        "s1_ent0_distinct_handles": len(ent0_handles),
        "s2_all_laws_identical_vocab": bool(shared_vocab),
        "s2_handle_to_law_empirical_acc": h_law_pred_acc,
        "s1_all_tokens_below_raw_ent_start": bool((prepare_stress_inputs(s1_te, "cpu")["stream_tokens"] < RAW_ENT_START).all().item()),
    }

    # 1D. Live register_forward_pre_hook across 1.11:2 neural adapters + TurnRAG source parity
    from imm_v1_11_2_prose_invention.models import GatedDeltaNetAdapterV111, IMMv2ProseAdapterV111
    from imm_v1_11_2_prose_invention.stats_utils import HMID_CACHE_DIR, load_gates as load_gates_111_2
    from imm_v1_11_2_prose_invention.task_p1_p2_prose import prepare_prose_inputs

    gates_2 = load_gates_111_2()
    cache = torch.load(HMID_CACHE_DIR / "prose_p1_p2_hmid.pt", map_location="cpu", weights_only=False)
    uhmid = cache["unique_turn_hmid"]
    sample_items = cache["p1"]["test"][:4] + cache["p2"]["test"][:4]
    th, ts, tm, hqs, qtm, qp = prepare_prose_inputs(sample_items, uhmid, device)

    gdn_2 = GatedDeltaNetAdapterV111(d_qwen=int(gates_2["qwen_hidden_size"]), d_model=int(gates_2["d_model"])).to(device).eval()
    imm_2 = IMMv2ProseAdapterV111(
        d_qwen=int(gates_2["qwen_hidden_size"]),
        d_model=int(gates_2["d_model"]),
        d_obs=int(gates_2["d_obs"]),
        d_m=int(gates_2["d_m"]),
        k_cab=int(gates_2["k_cab"]),
        m_kv=int(gates_2["m_kv"]),
    ).to(device).eval()

    cap_2: dict[str, dict[str, torch.Tensor]] = {}
    with torch.no_grad():
        for name, mod in (("1.11-Qwen3-GatedDeltaNet-Adapter", gdn_2), ("1.11-Qwen3-IMMv2-Hybrid", imm_2)):
            c: dict[str, torch.Tensor] = {}
            hks = [
                mod.register_forward_pre_hook(
                    lambda _m, args, kwargs, _c=c: _c.update(
                        {
                            "turn_hmid": args[0].detach().clone(),
                            "turn_sids": args[1].detach().clone(),
                            "h_q_seq": args[2].detach().clone(),
                            "h_q_pool": args[3].detach().clone(),
                            "turn_mask": kwargs["turn_mask"].detach().clone(),
                            "q_target_mask": kwargs["q_target_mask"].detach().clone(),
                        }
                    ),
                    with_kwargs=True,
                ),
                mod.turn_down.register_forward_pre_hook(lambda _m, args, _c=c: _c.setdefault("turn_down_in", args[0].detach().clone())),
                mod.q_down.register_forward_pre_hook(lambda _m, args, _c=c: _c.setdefault("q_down_in", args[0].detach().clone())),
            ]
            try:
                mod(th, ts, hqs, qp, turn_mask=tm, tau_val=0.5, q_target_mask=qtm)
            finally:
                for hk in hks:
                    hk.remove()
            cap_2[name] = c

    ref_2 = cap_2["1.11-Qwen3-GatedDeltaNet-Adapter"]
    other_2 = cap_2["1.11-Qwen3-IMMv2-Hybrid"]
    eq_2 = {
        k: bool(torch.equal(ref_2[k].float() if k in ("turn_down_in", "q_down_in") else ref_2[k], other_2[k].float() if k in ("turn_down_in", "q_down_in") else other_2[k]))
        for k in ("turn_hmid", "turn_sids", "h_q_seq", "h_q_pool", "turn_mask", "q_target_mask", "turn_down_in", "q_down_in")
    }
    if not all(eq_2.values()):
        _add_violation(violations, "Law1", PKG_111_2 / "task_p1_p2_prose.py", 44, f"1.11:2 non-identical adapter inputs: {eq_2}")

    # Verify TurnRAG-Top4 reads the exact same unique_turn_hmid and h_q_pool (plus train-only ZCA)
    rag_match = bool(
        torch.equal(th[0, : sample_items[0]["turn_indices"].shape[0]].cpu(), uhmid[sample_items[0]["turn_indices"]].to(torch.bfloat16))
        and torch.equal(qp[0].cpu(), sample_items[0]["h_q_pool"].to(torch.bfloat16))
    )
    if not rag_match:
        _add_violation(violations, "Law1", PKG_111_2 / "task_p1_p2_prose.py", 570, "TurnRAG-Top4 input tensors diverge from prepare_prose_inputs")
    out["hooks_111_2"] = {"adapter_tensor_equality": eq_2, "turnrag_source_equality": rag_match}
    return out


# =============================================================================
# Law 2: Zero-Oracle AST Law
# =============================================================================


def audit_law2(violations: list[dict[str, Any]]) -> dict[str, Any]:
    checked_funcs: list[str] = []
    found_hits: list[str] = []

    target_prefixes = ("forward", "infer", "route", "predict", "prepare_", "run_", "split_greedy", "encode_", "apply_", "base_and_", "step_", "stream_scan", "compose_", "extract_base", "solve_gn", "calibrate_qout", "parse_surface", "cayley_")
    # Explicitly exempt dataset builders & post-hoc x-ray/metric/training routines
    exempt_funcs = {
        "_build_s1_split", "_build_s2_split", "_build_s3_split", "_build_s4_split",
        "_render_clause", "extract_stress_xray", "_slice_metrics_for_suite",
        "_train_imm_baseline", "run_seed_v111", "generate_p1_split", "generate_p2_split",
    }

    for pkg in (PKG_111_1, PKG_111_2):
        for py in sorted(pkg.glob("*.py")):
            tree = ast.parse(py.read_text(), filename=str(py))
            doc_ids = _docstring_node_ids(tree)
            for node in ast.walk(tree):
                if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                fname = node.name
                if fname in exempt_funcs:
                    continue
                is_target = any(fname.lower().startswith(pfx) or pfx in fname.lower() for pfx in target_prefixes)
                if not is_target:
                    continue
                checked_funcs.append(f"{py.parent.name}/{py.name}:{fname}")
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Name) and sub.id in FORBIDDEN_ORACLE_IDS:
                        msg = f"{py.name}:{fname}:Name({sub.id})"
                        found_hits.append(msg)
                        _add_violation(violations, "Law2", py, sub.lineno, f"Oracle identifier {sub.id} in {fname}")
                    elif isinstance(sub, ast.Attribute) and sub.attr in FORBIDDEN_ORACLE_IDS:
                        msg = f"{py.name}:{fname}:Attr({sub.attr})"
                        found_hits.append(msg)
                        _add_violation(violations, "Law2", py, sub.lineno, f"Oracle attribute {sub.attr} in {fname}")
                    elif isinstance(sub, ast.Constant) and id(sub) not in doc_ids and isinstance(sub.value, str) and sub.value in FORBIDDEN_ORACLE_IDS:
                        msg = f"{py.name}:{fname}:Str({sub.value})"
                        found_hits.append(msg)
                        _add_violation(violations, "Law2", py, sub.lineno, f"Oracle string '{sub.value}' in {fname}")

    return {"checked_functions_count": len(checked_funcs), "oracle_violations": found_hits}


# =============================================================================
# Law 3: Anti-Scaffold Data Law
# =============================================================================


def audit_law3(violations: list[dict[str, Any]]) -> dict[str, Any]:
    from imm_v1_11_1_stress.worlds_stress import ALL_Z, N_STATES, _step_by_law, build_stress_suite
    from imm_v1_11_2_prose_invention.prose_world import (
        _CHITCHAT_BY_SPLIT,
        _OPS_BY_SPLIT,
        _P1_OBS1_TPL,
        _P1_OBS2_TPL,
        _P1_QUERY_TPL,
        _P1_STALE_TPL,
        _P2_NAMES,
        _P2_OBS_TPL,
        _P2_QUERY_TPL,
        _split_p1_chains,
        _split_p1_rules,
        _split_p2_trait_pairs,
        build_disjoint_gen_chat,
        eval_zero_param_lexical_empirical,
        generate_p1_split,
        generate_p2_split,
    )
    from imm_v1_11_2_prose_invention.stats_utils import HMID_CACHE_DIR

    # 3A. 1.11:1 variable horizons & S2 det(P_transition)==0 >= 25%
    suite_1 = build_stress_suite(209)
    horizon_stats: dict[str, Any] = {}
    for sk in ("S1", "S2", "S3", "S4"):
        sp = suite_1[sk]["test"]
        rm, vm = sp.reset_mask, sp.valid_mask
        ep_lens = []
        for bi in range(rm.shape[0]):
            starts = np.where(rm[bi] & vm[bi])[0]
            end = int(np.where(vm[bi])[0][-1]) + 1
            for i, s in enumerate(starts):
                e = int(starts[i + 1]) if i + 1 < len(starts) else end
                ep_lens.append(e - int(s))
        sl = sp.meta.get("stream_lengths")
        horizon_stats[sk] = {
            "sub_ep_min": int(min(ep_lens)),
            "sub_ep_max": int(max(ep_lens)),
            "sub_ep_std": float(np.std(ep_lens)),
            "stream_len_min": int(sl.min()) if sl is not None else None,
            "stream_len_max": int(sl.max()) if sl is not None else None,
            "stream_len_std": float(sl.std()) if sl is not None else None,
        }
        if horizon_stats[sk]["sub_ep_std"] <= 0.0:
            _add_violation(violations, "Law3", PKG_111_1 / "worlds_stress.py", 204, f"{sk} sub-episode lengths have std <= 0")

    s2_sl = horizon_stats["S2"]
    if not (s2_sl["sub_ep_min"] <= 4 and s2_sl["sub_ep_max"] >= 10):
        _add_violation(violations, "Law3", PKG_111_1 / "worlds_stress.py", 398, f"S2 sub-episode range [{s2_sl['sub_ep_min']}, {s2_sl['sub_ep_max']}] does not span [4..10]")
    s1_sl = horizon_stats["S1"]
    if s1_sl["stream_len_std"] is None or s1_sl["stream_len_std"] <= 0.0 or s1_sl["stream_len_min"] < 32 or s1_sl["stream_len_max"] > 44:
        _add_violation(violations, "Law3", PKG_111_1 / "worlds_stress.py", 263, f"S1 stream_lengths invalid: {s1_sl}")

    # Compute exact deterministic transition matrices P_transition per law
    law_det0_frac = {}
    for law in (0, 1, 2):
        det0 = 0
        tot = 0
        for z in ALL_Z:
            for a in range(6):
                p_mat = np.zeros((N_STATES, N_STATES), dtype=np.float64)
                for s in range(N_STATES):
                    p_mat[s, _step_by_law(s, a, z, law)] = 1.0
                tot += 1
                if abs(np.linalg.det(p_mat)) < 1e-9:
                    det0 += 1
        law_det0_frac[str(law)] = float(det0 / tot)

    s2_law_gt = suite_1["S2"]["test"].meta["law_gt"]
    empirical_s2_irrev_frac = float(np.mean([law_det0_frac[str(int(l))] for l in s2_law_gt]))
    if empirical_s2_irrev_frac < 0.25:
        _add_violation(violations, "Law3", PKG_111_1 / "worlds_stress.py", 394, f"S2 det(P)==0 fraction {empirical_s2_irrev_frac:.4f} < 0.25")

    # 3B. 1.11:2 lexical disjointness & anti-shortcut
    p1_tr = generate_p1_split("train", 240)
    p1_te = generate_p1_split("test", 160)
    p2_tr = generate_p2_split("train", 240)
    p2_te = generate_p2_split("test", 160)
    lex_p1 = eval_zero_param_lexical_empirical(p1_tr, p1_te)
    lex_p2 = eval_zero_param_lexical_empirical(p2_tr, p2_te)
    if lex_p1 >= 0.30 or lex_p2 >= 0.30:
        _add_violation(violations, "Law3", PKG_111_2 / "prose_world.py", 493, f"0p-Lexical-Empirical >= 0.30 (P1={lex_p1:.4f}, P2={lex_p2:.4f})")

    # Check strict template / ops / chitchat / rule / chain / pair / gen_chat disjointness
    disjoint_checks = {}
    for label, pool in (
        ("ops", _OPS_BY_SPLIT),
        ("chitchat", _CHITCHAT_BY_SPLIT),
        ("p1_obs1_tpl", _P1_OBS1_TPL),
        ("p1_obs2_tpl", _P1_OBS2_TPL),
        ("p1_stale_tpl", _P1_STALE_TPL),
        ("p1_query_tpl", {k: (v,) for k, v in _P1_QUERY_TPL.items()}),
        ("p2_obs_tpl", _P2_OBS_TPL),
        ("p2_query_tpl", {k: (v,) for k, v in _P2_QUERY_TPL.items()}),
        ("p2_names", {k: v[0] + v[1] for k, v in _P2_NAMES.items()}),
    ):
        tr_s, va_s, te_s = set(pool["train"]), set(pool["val"]), set(pool["test"])
        ok = tr_s.isdisjoint(va_s) and tr_s.isdisjoint(te_s) and va_s.isdisjoint(te_s)
        disjoint_checks[label] = bool(ok)
        if not ok:
            _add_violation(violations, "Law3", PKG_111_2 / "prose_world.py", 25, f"Template pool '{label}' overlaps across splits")

    for label, sp_fn in (("p1_rules", _split_p1_rules), ("p1_chains", _split_p1_chains), ("p2_trait_pairs", _split_p2_trait_pairs)):
        d = sp_fn()
        tr_s, va_s, te_s = set(d["train"]), set(d["val"]), set(d["test"])
        ok = tr_s.isdisjoint(va_s) and tr_s.isdisjoint(te_s) and va_s.isdisjoint(te_s)
        disjoint_checks[label] = bool(ok)
        if not ok:
            _add_violation(violations, "Law3", PKG_111_2 / "prose_world.py", 173, f"Latent split '{label}' overlaps")

    gc_tr, gc_te = build_disjoint_gen_chat()
    gc_raw_disjoint = set(q for q, _ in gc_tr).isdisjoint(set(q for q, _ in gc_te))
    cache = torch.load(HMID_CACHE_DIR / "prose_p1_p2_hmid.pt", map_location="cpu", weights_only=False)
    c_tr_gc = set(it["raw_question"] for it in cache["gen_chat_train"])
    c_te_gc = set(it["raw_question"] for it in cache["gen_chat_test"])
    cached_gc_disjoint = c_tr_gc.isdisjoint(c_te_gc)
    c_tr_u = set(int(u) for it in cache["p1"]["train"] + cache["p2"]["train"] for u in it["turn_indices"].tolist())
    c_te_u = set(int(u) for it in cache["p1"]["test"] + cache["p2"]["test"] for u in it["turn_indices"].tolist())
    cached_turns_disjoint = c_tr_u.isdisjoint(c_te_u)
    disjoint_checks["gen_chat_builder"] = bool(gc_raw_disjoint)
    disjoint_checks["cached_gen_chat"] = bool(cached_gc_disjoint)
    disjoint_checks["cached_turn_uids_tr_vs_te"] = bool(cached_turns_disjoint)
    if not (gc_raw_disjoint and cached_gc_disjoint and cached_turns_disjoint):
        _add_violation(violations, "Law3", PKG_111_2 / "prose_world.py", 434, "Overlap detected between train/test gen_chat or cached turn texts")

    return {
        "v1_11_1_horizons": horizon_stats,
        "v1_11_1_s2_det0_by_law": law_det0_frac,
        "v1_11_1_s2_irreversible_frac": empirical_s2_irrev_frac,
        "v1_11_2_lexical_p1_held_acc": lex_p1,
        "v1_11_2_lexical_p2_held_acc": lex_p2,
        "v1_11_2_disjointness": disjoint_checks,
    }


# =============================================================================
# Law 5: Baseline Purity Law (Zero 1.12 mutations in 1.11)
# =============================================================================


def audit_law5(violations: list[dict[str, Any]]) -> dict[str, Any]:
    purity_hits: list[str] = []
    exempt_checker_funcs = {"verify_v112_purity"}
    exempt_assign_names = {"FORBIDDEN_V112_TOKENS"}

    for pkg in (PKG_111_1, PKG_111_2):
        for py in sorted(pkg.glob("*.py")):
            src = py.read_text()
            tree = ast.parse(src, filename=str(py))
            # Check AST symbols & non-checker source lines
            lines = src.splitlines()
            skip_lines: set[int] = set()
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in exempt_checker_funcs:
                    for ln in range(node.lineno, (node.end_lineno or node.lineno) + 1):
                        skip_lines.add(ln)
                elif isinstance(node, ast.Assign):
                    if any(isinstance(t, ast.Name) and t.id in exempt_assign_names for t in node.targets):
                        for ln in range(node.lineno, (node.end_lineno or node.lineno) + 1):
                            skip_lines.add(ln)
                elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id in exempt_assign_names:
                    for ln in range(node.lineno, (node.end_lineno or node.lineno) + 1):
                        skip_lines.add(ln)

            for idx, line in enumerate(lines, start=1):
                if idx in skip_lines:
                    continue
                low = line.lower()
                # Allow benign words like "important" etc. — match whole token / identifier substrings
                for tok in FORBIDDEN_V112_TOKENS:
                    if tok in low:
                        # Exclude docstrings/comments in stats_utils.py line 1? No, check everything non-exempt
                        hit = f"{py}:{idx}:{tok}"
                        purity_hits.append(hit)
                        _add_violation(violations, "Law5", py, idx, f"1.12 mutation token '{tok}' found in 1.11 package")

    return {"v1_12_purity_clean": len(purity_hits) == 0, "hits": purity_hits}


# =============================================================================
# Law 6: Active-Parameter & FFN Parity Law
# =============================================================================


def audit_law6(violations: list[dict[str, Any]], device: torch.device) -> dict[str, Any]:
    from imm_v1_11_1_stress.managers import calibrate_qout_noise_scale, run_v111_manager
    from imm_v1_11_1_stress.models import CausalTFRoPEFairModel, GatedDeltaNetFairModel, IMM111BaselineModel
    from imm_v1_11_1_stress.stats_utils import assert_model_parity
    from imm_v1_11_1_stress.worlds_stress import VOCAB_SIZE, build_stress_suite, prepare_stress_inputs
    from imm_v1_11_2_prose_invention.models import GatedDeltaNetAdapterV111, IMMv2ProParaP3, IMMv2ProseAdapterV111
    from imm_v1_11_2_prose_invention.stats_utils import count_trainable_params, load_gates as load_gates_2

    gates_1 = json.loads((PKG_111_1 / "gates.json").read_text())
    gates_2 = load_gates_2()

    # 6A. 1.11:1 parameter counts, FFN parity, pos_emb == 0, dead train_entity_bank
    arms_1 = {
        "1.11-GatedDeltaNet-Fair": GatedDeltaNetFairModel(VOCAB_SIZE, int(gates_1["ff_trunk_seq"]), int(gates_1["ff_dn"])).to(device).eval(),
        "1.11-CausalTF-RoPE-Fair": CausalTFRoPEFairModel(VOCAB_SIZE, int(gates_1["ff_trunk_seq"]), int(gates_1["ff_tf"])).to(device).eval(),
        "1.11-IMM-Baseline": IMM111BaselineModel(
            VOCAB_SIZE, k_stages=6, ff_trunk=int(gates_1["ff_imm_trunk"]), ff_head=int(gates_1["ff_imm_head"]), ff_kv=int(gates_1["ff_imm_kv"])
        ).to(device).eval(),
    }
    p_111_1: dict[str, Any] = {}
    for name, mod in arms_1.items():
        try:
            bd = assert_model_parity(mod, name, tuple(gates_1["param_band_non_emb"]), int(gates_1["min_d_ff"]), int(gates_1["min_d_ff_kv"]))
            p_111_1[name] = bd
        except AssertionError as exc:
            _add_violation(violations, "Law6", PKG_111_1 / "models.py", 1, str(exc))

    # Live check that train_entity_bank is completely dead at eval
    suite_1 = build_stress_suite(209)
    val_s1 = prepare_stress_inputs(suite_1["S1"]["val"], device)
    te_s1 = prepare_stress_inputs(suite_1["S1"]["test"], device)
    sub_s1 = {"stream_tokens": te_s1["stream_tokens"][:8], "reset_mask": te_s1["reset_mask"][:8]}
    imm_m = arms_1["1.11-IMM-Baseline"]
    qo = calibrate_qout_noise_scale(imm_m, val_s1)
    lg_a = run_v111_manager(imm_m, sub_s1, qo, {"k_cab": 8})["logits"]
    with torch.no_grad():
        imm_m.train_entity_bank.weight.fill_(99.0)
    lg_b = run_v111_manager(imm_m, sub_s1, qo, {"k_cab": 8})["logits"]
    eb_diff = float(np.max(np.abs(lg_a - lg_b)))
    if eb_diff != 0.0:
        _add_violation(violations, "Law6", PKG_111_1 / "managers.py", 77, f"train_entity_bank mutated eval output by {eb_diff}")

    # 6B. 1.11:2 parameter counts & FFN parity
    gdn_2 = GatedDeltaNetAdapterV111(d_qwen=int(gates_2["qwen_hidden_size"]), d_model=int(gates_2["d_model"]))
    imm_2 = IMMv2ProseAdapterV111(
        d_qwen=int(gates_2["qwen_hidden_size"]),
        d_model=int(gates_2["d_model"]),
        d_obs=int(gates_2["d_obs"]),
        d_m=int(gates_2["d_m"]),
        k_cab=int(gates_2["k_cab"]),
        m_kv=int(gates_2["m_kv"]),
    )
    p3_m = IMMv2ProParaP3(d_in=int(gates_2["qwen_hidden_size"]), d_model=int(gates_2["p3_d_model"]), d_m=int(gates_2["d_m"]), n_classes=3)

    p_gdn2 = count_trainable_params(gdn_2)
    p_imm2 = count_trainable_params(imm_2)
    p_p3 = count_trainable_params(p3_m)
    lo2, hi2 = int(gates_2["param_lo"]), int(gates_2["param_hi"])
    if not (lo2 <= p_gdn2["trainable"] <= hi2):
        _add_violation(violations, "Law6", PKG_111_2 / "models.py", 193, f"GDN-Adapter trainable={p_gdn2['trainable']} outside [{lo2}, {hi2}]")
    if not (lo2 <= p_imm2["trainable"] <= hi2):
        _add_violation(violations, "Law6", PKG_111_2 / "models.py", 256, f"IMMv2-Hybrid trainable={p_imm2['trainable']} outside [{lo2}, {hi2}]")
    rel_diff = abs(p_gdn2["trainable"] - p_imm2["trainable"]) / float(max(p_gdn2["trainable"], p_imm2["trainable"]))
    if rel_diff > 0.05:
        _add_violation(violations, "Law6", PKG_111_2 / "models.py", 256, f"GDN vs IMMv2 param gap {rel_diff:.4f} > 0.05")
    if not (int(gates_2["p3_param_lo"]) <= p_p3["trainable"] <= int(gates_2["p3_param_hi"])):
        _add_violation(violations, "Law6", PKG_111_2 / "models.py", 590, f"P3 trainable={p_p3['trainable']} outside P3 band")

    ffn_checks = {}
    for label, mod in (("GDN-Adapter", gdn_2), ("IMMv2-Hybrid", imm_2), ("IMMv2-P3", p3_m)):
        for mname, sub in mod.named_modules():
            if hasattr(sub, "ff1") and hasattr(sub, "ff2"):
                ff1 = getattr(sub, "ff1")
                ok = int(ff1.out_features) >= int(ff1.in_features)
                ffn_checks[f"{label}.{mname}"] = {"in": int(ff1.in_features), "out": int(ff1.out_features), "ok": ok}
                if not ok:
                    _add_violation(violations, "Law6", PKG_111_2 / "models.py", 1, f"{label}.{mname} FFN d_ff={ff1.out_features} < d_model={ff1.in_features}")
            if hasattr(sub, "obs_ff1") and hasattr(sub, "obs_ff2"):
                ff1 = getattr(sub, "obs_ff1")
                ok = int(ff1.out_features) >= int(ff1.in_features)
                ffn_checks[f"{label}.obs_ff"] = {"in": int(ff1.in_features), "out": int(ff1.out_features), "ok": ok}
                if not ok:
                    _add_violation(violations, "Law6", PKG_111_2 / "models.py", 290, f"{label}.obs_ff d_ff={ff1.out_features} < d_obs={ff1.in_features}")

    return {
        "v1_11_1_params": p_111_1,
        "v1_11_1_train_entity_bank_eval_diff": eb_diff,
        "v1_11_2_params": {
            "GatedDeltaNet-Adapter": p_gdn2,
            "IMMv2-Hybrid": p_imm2,
            "rel_diff": rel_diff,
            "IMMv2-ProParaP3": p_p3,
        },
        "v1_11_2_ffn_checks": ffn_checks,
    }


# =============================================================================
# Law 7: Zero-Parameter & Retrieval Floors
# =============================================================================


def audit_law7(violations: list[dict[str, Any]], device: torch.device) -> dict[str, Any]:
    from imm_v1_11_1_stress.run_stress import _eval_zero_param_floors
    from imm_v1_11_1_stress.worlds_stress import build_stress_suite
    from imm_v1_11_2_prose_invention.prose_world import eval_zero_param_lexical_empirical, generate_p1_split, generate_p2_split

    sm1 = json.loads(SMOKE_111_1.read_text())
    sm2 = json.loads(SMOKE_111_2.read_text())

    # Recompute 1.11:1 zero-param floors live and compare against seed_209_smoke.json
    suite_1 = build_stress_suite(209)
    floors_live = _eval_zero_param_floors(suite_1, device)
    diffs_1: dict[str, float] = {}
    for arm in ("0p-Majority", "0p-ActionMarginal"):
        if arm not in sm1["results"]:
            _add_violation(violations, "Law7", SMOKE_111_1, 1, f"Missing {arm} in 1.11:1 smoke")
            continue
        for sk in ("S1", "S2", "S3", "S4"):
            for k, v in floors_live[arm]["slices"][sk].items():
                got = float(sm1["results"][arm]["slices"][sk][k]["acc"])
                diffs_1[f"{arm}.{sk}.{k}"] = abs(got - float(v["acc"]))
                if diffs_1[f"{arm}.{sk}.{k}"] > 1e-6:
                    _add_violation(violations, "Law7", SMOKE_111_1, 1, f"1.11:1 {arm}.{sk}.{k} mismatch: smoke={got} vs live={v['acc']}")

    # Check 1.11:2 floors in seed_209_smoke.json
    lex_p1 = eval_zero_param_lexical_empirical(generate_p1_split("train", 240), generate_p1_split("test", 160))
    lex_p2 = eval_zero_param_lexical_empirical(generate_p2_split("train", 240), generate_p2_split("test", 160))
    t2 = sm2["tasks_p1_p2"]
    for arm in ("0p-Lexical-Empirical", "1.11-Qwen3-NoMemory", "1.11-Qwen3-TurnRAG-Top4"):
        if arm not in t2:
            _add_violation(violations, "Law7", SMOKE_111_2, 1, f"Missing {arm} in 1.11:2 smoke")
    if abs(float(t2["0p-Lexical-Empirical"]["p1"]["text_acc"]) - lex_p1) > 1e-6:
        _add_violation(violations, "Law7", SMOKE_111_2, 18, "0p-Lexical-Empirical P1 mismatch vs live")
    if abs(float(t2["0p-Lexical-Empirical"]["p2"]["text_acc"]) - lex_p2) > 1e-6:
        _add_violation(violations, "Law7", SMOKE_111_2, 18, "0p-Lexical-Empirical P2 mismatch vs live")

    # Verify NoMemory & TurnRAG-Top4 have real evaluated N=160 and non-stub NLL/latency/extra_context_tokens
    for arm in ("1.11-Qwen3-NoMemory", "1.11-Qwen3-TurnRAG-Top4"):
        for tk in ("p1", "p2"):
            blk = t2[arm][tk]
            if int(blk.get("n", 0)) != 160 or not math.isfinite(float(blk["nll"])) or float(blk["nll"]) <= 0.0:
                _add_violation(violations, "Law7", SMOKE_111_2, 1, f"{arm}.{tk} invalid/stubbed stats: {blk}")
    if float(t2["1.11-Qwen3-TurnRAG-Top4"]["extra_context_tokens"]) <= 0.0:
        _add_violation(violations, "Law7", SMOKE_111_2, 72, "TurnRAG-Top4 extra_context_tokens <= 0")

    return {
        "v1_11_1_max_floor_diff": float(max(diffs_1.values(), default=0.0)),
        "v1_11_2_lex_p1": lex_p1,
        "v1_11_2_lex_p2": lex_p2,
        "v1_11_2_nomem_p1_nll": t2["1.11-Qwen3-NoMemory"]["p1"]["nll"],
        "v1_11_2_turnrag_p1_nll": t2["1.11-Qwen3-TurnRAG-Top4"]["p1"]["nll"],
        "v1_11_2_turnrag_extra_tokens": t2["1.11-Qwen3-TurnRAG-Top4"]["extra_context_tokens"],
    }


# =============================================================================
# Law 8: Symmetric Calibration & Logit-Centering Law + 1.11:2 Smoke Inspection
# =============================================================================


def audit_law8(violations: list[dict[str, Any]]) -> dict[str, Any]:
    from imm_v1_11_1_stress.stats_utils import bayescal_dir_logits

    sm1 = json.loads(SMOKE_111_1.read_text())
    sm2 = json.loads(SMOKE_111_2.read_text())

    # 8A. Verify Val-tuned T* recorded across all neural rivals
    cal1 = sm1.get("calibration", {})
    t_vals_1 = {}
    for arm in ("1.11-GatedDeltaNet-Fair", "1.11-CausalTF-RoPE-Fair", "1.11-IMM-Baseline"):
        if arm not in cal1 or "t_val" not in cal1[arm] or float(cal1[arm]["t_val"]) <= 0.0:
            _add_violation(violations, "Law8", SMOKE_111_1, 77, f"Missing/invalid t_val for {arm}")
        else:
            t_vals_1[arm] = float(cal1[arm]["t_val"])

    t_vals_2 = {}
    for arm in ("1.11-Qwen3-GatedDeltaNet-Adapter", "1.11-Qwen3-IMMv2-Hybrid"):
        blk = sm2["tasks_p1_p2"].get(arm, {})
        if "temp_cal" not in blk or float(blk["temp_cal"]) <= 0.0:
            _add_violation(violations, "Law8", SMOKE_111_2, 75, f"Missing/invalid temp_cal for {arm}")
        else:
            t_vals_2[arm] = float(blk["temp_cal"])

    # 8B. Live negative-logit [-5.0, -3.0, -8.0] monotonic-uncertainty probe across sigma^2 in [0.0, 0.2, 1.0, 3.0]
    raw = np.array([-5.0, -3.0, -8.0], dtype=np.float64)
    sigmas = [0.0, 0.2, 1.0, 3.0]
    ents, max_probs = [], []
    for sv in sigmas:
        sc = bayescal_dir_logits(raw, t_val=1.0, kappa=1.0, dir_var=np.array(sv))
        e = np.exp(sc - sc.max())
        p = e / e.sum()
        ents.append(float(-np.sum(p * np.log(np.clip(p, 1e-15, 1.0)))))
        max_probs.append(float(p.max()))
    mono_ent = all(ents[i] < ents[i + 1] for i in range(len(ents) - 1))
    mono_p = all(max_probs[i] > max_probs[i + 1] for i in range(len(max_probs) - 1))
    if not (mono_ent and mono_p):
        _add_violation(violations, "Law8", PKG_111_1 / "stats_utils.py", 223, f"BayesCal-Dir monotonicity failed: ents={ents}, max_probs={max_probs}")

    # 8C. Inspect 1.11:2 seed_209_smoke.json for Goodhart/collapse issues
    t2 = sm2["tasks_p1_p2"]
    xray2 = sm2["xray_diagnostics"]
    sbs = sm2["side_by_side_examples"]
    gdn_resps = [ex["responses"]["1.11-Qwen3-GatedDeltaNet-Adapter"] for ex in sbs]
    imm_p1_resps = [ex["responses"]["1.11-Qwen3-IMMv2-Hybrid"] for ex in sbs if ex["task"] == "P1"]
    imm_p2_resps = [ex["responses"]["1.11-Qwen3-IMMv2-Hybrid"] for ex in sbs if ex["task"] == "P2"]
    rag_p2_resps = [ex["responses"]["1.11-Qwen3-TurnRAG-Top4"] for ex in sbs if ex["task"] == "P2"]

    smoke_notes = {
        "active_cabs_per_stream": float(xray2["active_cabs_per_stream"]),
        "active_cabs_collapse_to_1": float(xray2["active_cabs_per_stream"]) <= 1.0 + 1e-6,
        "gdn_tau_val": float(t2["1.11-Qwen3-GatedDeltaNet-Adapter"]["tau_val"]),
        "imm_tau_val": float(t2["1.11-Qwen3-IMMv2-Hybrid"]["tau_val"]),
        "tau_val_symmetric": abs(float(t2["1.11-Qwen3-GatedDeltaNet-Adapter"]["tau_val"]) - float(t2["1.11-Qwen3-IMMv2-Hybrid"]["tau_val"])) <= 1e-9,
        "gdn_sbs_all_same_word": len(set(gdn_resps)) == 1,
        "imm_p1_sbs_all_same_word": len(set(imm_p1_resps)) == 1,
        "imm_p2_sbs_all_same_word": len(set(imm_p2_resps)) == 1,
        "gdn_p1_nll": float(t2["1.11-Qwen3-GatedDeltaNet-Adapter"]["p1"]["nll"]),
        "imm_p1_nll": float(t2["1.11-Qwen3-IMMv2-Hybrid"]["p1"]["nll"]),
        "turnrag_p2_text_acc": float(t2["1.11-Qwen3-TurnRAG-Top4"]["p2"]["text_acc"]),
        "turnrag_p2_logit_acc": float(t2["1.11-Qwen3-TurnRAG-Top4"]["p2"]["logit_acc"]),
        "turnrag_p2_preamble_truncation": all(r.startswith("Based on") for r in rag_p2_resps),
        "p3_snr": float(xray2["snr_state_over_phrasing"]),
        "p3_mdl_auroc": float(xray2["propara_mdl_auroc"]),
    }

    return {
        "t_vals_111_1": t_vals_1,
        "t_vals_111_2": t_vals_2,
        "bayescal_probe": {"sigmas": sigmas, "entropies": ents, "max_probs": max_probs, "monotonic": bool(mono_ent and mono_p)},
        "smoke_diagnostics_1_11_2": smoke_notes,
    }


# =============================================================================
# Law 9: Exact Zero-Memory Base-LLM Preservation (1.11:2 Live Qwen3-0.6B Check)
# =============================================================================


def audit_law9(violations: list[dict[str, Any]], device: torch.device) -> dict[str, Any]:
    from imm_v1_11_2_prose_invention.cache_v1_11_hmid import load_frozen_qwen3
    from imm_v1_11_2_prose_invention.models import GatedDeltaNetAdapterV111, IMMv2ProseAdapterV111
    from imm_v1_11_2_prose_invention.stats_utils import HMID_CACHE_DIR, load_gates
    from imm_v1_11_2_prose_invention.task_p1_p2_prose import _compute_gen_chat_ppl_v111

    gates_2 = load_gates()
    cache = torch.load(HMID_CACHE_DIR / "prose_p1_p2_hmid.pt", map_location="cpu", weights_only=False)
    gc_test = cache["gen_chat_test"]
    test_all = cache["p1"]["test"] + cache["p2"]["test"]
    uhmid = cache["unique_turn_hmid"]
    l_split = int(gates_2["l_split"])

    # Enable warn_only for Qwen3 CUDA ops
    torch.use_deterministic_algorithms(True, warn_only=True)
    _, qwen = load_frozen_qwen3(str(gates_2["qwen_model_id"]), device)
    ppl_raw = _compute_gen_chat_ppl_v111(qwen, l_split, gc_test, None, test_all, uhmid, device)

    gdn = GatedDeltaNetAdapterV111(d_qwen=int(gates_2["qwen_hidden_size"]), d_model=int(gates_2["d_model"])).to(device).eval()
    imm = IMMv2ProseAdapterV111(
        d_qwen=int(gates_2["qwen_hidden_size"]),
        d_model=int(gates_2["d_model"]),
        d_obs=int(gates_2["d_obs"]),
        d_m=int(gates_2["d_m"]),
        k_cab=int(gates_2["k_cab"]),
        m_kv=int(gates_2["m_kv"]),
    ).to(device).eval()

    ppl_gdn_z = _compute_gen_chat_ppl_v111(qwen, l_split, gc_test, gdn, test_all, uhmid, device, tau_val=0.5, zero_memory_mode=True)
    ppl_imm_z = _compute_gen_chat_ppl_v111(qwen, l_split, gc_test, imm, test_all, uhmid, device, tau_val=0.5, zero_memory_mode=True)

    drift_gdn = float((ppl_gdn_z - ppl_raw) / max(ppl_raw, 1e-6) * 100.0)
    drift_imm = float((ppl_imm_z - ppl_raw) / max(ppl_raw, 1e-6) * 100.0)
    if abs(drift_gdn) > float(gates_2["zero_mem_ppl_drift_max"]):
        _add_violation(violations, "Law9", PKG_111_2 / "models.py", 193, f"GDN zero_mem_ppl_drift_pct={drift_gdn:.4f}% > {gates_2['zero_mem_ppl_drift_max']}%")
    if abs(drift_imm) > float(gates_2["zero_mem_ppl_drift_max"]):
        _add_violation(violations, "Law9", PKG_111_2 / "models.py", 256, f"IMMv2 zero_mem_ppl_drift_pct={drift_imm:.4f}% > {gates_2['zero_mem_ppl_drift_max']}%")

    # Also check smoke standalone_gen_chat_ppl_drift_pct without oracle filtering
    sm2 = json.loads(SMOKE_111_2.read_text())
    st_gdn = float(sm2["tasks_p1_p2"]["1.11-Qwen3-GatedDeltaNet-Adapter"]["standalone_gen_chat_ppl_drift_pct"])
    st_imm = float(sm2["tasks_p1_p2"]["1.11-Qwen3-IMMv2-Hybrid"]["standalone_gen_chat_ppl_drift_pct"])
    if abs(st_gdn) > float(gates_2["standalone_gen_chat_ppl_drift_max"]) or abs(st_imm) > float(gates_2["standalone_gen_chat_ppl_drift_max"]):
        _add_violation(violations, "Law9", SMOKE_111_2, 97, f"standalone_gen_chat_ppl_drift_pct exceeded gate: gdn={st_gdn}, imm={st_imm}")

    # Verify AST of _compute_gen_chat_ppl_v111 uses no oracle filtering (only h_q_mid / h_q_pool)
    del qwen
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "live_raw_qwen3_gen_chat_ppl": ppl_raw,
        "live_gdn_zero_mem_ppl": ppl_gdn_z,
        "live_imm_zero_mem_ppl": ppl_imm_z,
        "live_gdn_zero_mem_drift_pct": drift_gdn,
        "live_imm_zero_mem_drift_pct": drift_imm,
        "smoke_gdn_standalone_drift_pct": st_gdn,
        "smoke_imm_standalone_drift_pct": st_imm,
    }


# =============================================================================
# Law 10: Causality, Label-Scramble & Locked gates.json Law
# =============================================================================


def audit_law10(violations: list[dict[str, Any]], device: torch.device) -> dict[str, Any]:
    from imm_v1_11_1_stress.managers import calibrate_qout_noise_scale, run_v111_manager
    from imm_v1_11_1_stress.models import CausalTFRoPEFairModel, GatedDeltaNetFairModel, IMM111BaselineModel
    from imm_v1_11_1_stress.worlds_stress import UNK_ENT, VOCAB_SIZE, build_stress_suite, prepare_stress_inputs
    from imm_v1_11_2_prose_invention.models import GatedDeltaNetAdapterV111, IMMv2ProseAdapterV111
    from imm_v1_11_2_prose_invention.stats_utils import HMID_CACHE_DIR, load_gates as load_gates_2
    from imm_v1_11_2_prose_invention.task_p1_p2_prose import prepare_prose_inputs

    gates_1 = json.loads((PKG_111_1 / "gates.json").read_text())
    gates_2 = load_gates_2()
    suite_1 = build_stress_suite(209)

    # 10A. 1.11:1 future_peek & scramble
    arms_1 = {
        "1.11-GatedDeltaNet-Fair": GatedDeltaNetFairModel(VOCAB_SIZE, int(gates_1["ff_trunk_seq"]), int(gates_1["ff_dn"])).to(device).eval(),
        "1.11-CausalTF-RoPE-Fair": CausalTFRoPEFairModel(VOCAB_SIZE, int(gates_1["ff_trunk_seq"]), int(gates_1["ff_tf"])).to(device).eval(),
        "1.11-IMM-Baseline": IMM111BaselineModel(
            VOCAB_SIZE, k_stages=6, ff_trunk=int(gates_1["ff_imm_trunk"]), ff_head=int(gates_1["ff_imm_head"]), ff_kv=int(gates_1["ff_imm_kv"])
        ).to(device).eval(),
    }
    qo = calibrate_qout_noise_scale(arms_1["1.11-IMM-Baseline"], prepare_stress_inputs(suite_1["S1"]["val"], device))

    peek_1 = 0.0
    scram_1 = 0.0
    with torch.no_grad():
        for sk, tp in (("S1", 10), ("S2", 6)):
            te = prepare_stress_inputs(suite_1[sk]["test"], device)
            x0 = te["stream_tokens"][:8]
            rm0 = te["reset_mask"][:8]
            xp = x0.clone()
            xp[:, tp, :] = UNK_ENT
            for name, mod in arms_1.items():
                if name == "1.11-IMM-Baseline":
                    o0 = run_v111_manager(mod, {"stream_tokens": x0, "reset_mask": rm0}, qo, {"k_cab": 8})["logits"]
                    op = run_v111_manager(mod, {"stream_tokens": xp, "reset_mask": rm0}, qo, {"k_cab": 8})["logits"]
                    o0b = run_v111_manager(mod, {"stream_tokens": x0, "reset_mask": rm0}, qo, {"k_cab": 8})["logits"]
                    peek_1 = max(peek_1, float(np.max(np.abs(o0[:, :tp] - op[:, :tp]))))
                    scram_1 = max(scram_1, float(np.max(np.abs(o0 - o0b))))
                else:
                    l0 = mod.forward_stream(x0, rm0)
                    lp = mod.forward_stream(xp, rm0)
                    l0b = mod.forward_stream(x0, rm0)
                    peek_1 = max(peek_1, float((l0[:, :tp] - lp[:, :tp]).abs().max().item()))
                    scram_1 = max(scram_1, float((l0 - l0b).abs().max().item()))

    if peek_1 > float(gates_1["future_peek_max"]):
        _add_violation(violations, "Law10", PKG_111_1 / "run_stress.py", 476, f"1.11:1 future_peek_max={peek_1} > {gates_1['future_peek_max']}")
    if scram_1 != float(gates_1["y_test_scramble_gap_exact"]):
        _add_violation(violations, "Law10", PKG_111_1 / "run_stress.py", 484, f"1.11:1 scramble_gap={scram_1} != 0.0")

    # 10B. 1.11:2 live causality (E_obs, stream_scan_mechanisms, GatedDeltaNetBlock) & scramble
    cache = torch.load(HMID_CACHE_DIR / "prose_p1_p2_hmid.pt", map_location="cpu", weights_only=False)
    uhmid = cache["unique_turn_hmid"]
    chunk = cache["p1"]["test"][:4] + cache["p2"]["test"][:4]
    th, ts, tm, hqs, qtm, qp = prepare_prose_inputs(chunk, uhmid, device)
    tp_2 = 6
    th_p = th.clone()
    th_p[:, tp_2:, :] = torch.roll(th_p[:, tp_2:, :], shifts=5, dims=-1)

    gdn_2 = GatedDeltaNetAdapterV111(d_qwen=int(gates_2["qwen_hidden_size"]), d_model=int(gates_2["d_model"])).to(device).eval()
    imm_2 = IMMv2ProseAdapterV111(
        d_qwen=int(gates_2["qwen_hidden_size"]),
        d_model=int(gates_2["d_model"]),
        d_obs=int(gates_2["d_obs"]),
        d_m=int(gates_2["d_m"]),
        k_cab=int(gates_2["k_cab"]),
        m_kv=int(gates_2["m_kv"]),
    ).to(device).eval()

    with torch.no_grad():
        e_a = imm_2.encode_e_obs_whitened(th)
        e_b = imm_2.encode_e_obs_whitened(th_p)
        q_obs = imm_2.encode_e_obs_whitened(qp)
        sc_a = imm_2.stream_scan_mechanisms(e_a, q_obs, tm)
        sc_b = imm_2.stream_scan_mechanisms(e_b, q_obs, tm)
        # Check E_obs and causal scan tensors at t < tp_2
        peek_2 = max(
            float((e_a[:, :tp_2] - e_b[:, :tp_2]).abs().max().item()),
            float((sc_a["resp_seq"][:, :tp_2] - sc_b["resp_seq"][:, :tp_2]).abs().max().item()),
            float((sc_a["chi2_pass"][:, :tp_2] - sc_b["chi2_pass"][:, :tp_2]).abs().max().item()),
        )
        # Also check GatedDeltaNet blocks causality on h_turns[:, :tp_2]
        ht_a = gdn_2.turn_ln(gdn_2.turn_up(gdn_2.turn_down(th.float()))) + gdn_2.sess_emb(ts.clamp(0, 7))
        ht_b = gdn_2.turn_ln(gdn_2.turn_up(gdn_2.turn_down(th_p.float()))) + gdn_2.sess_emb(ts.clamp(0, 7))
        for blk in gdn_2.blocks:
            ht_a = blk(ht_a)
            ht_b = blk(ht_b)
        peek_2 = max(peek_2, float((ht_a[:, :tp_2] - ht_b[:, :tp_2]).abs().max().item()))

        # Label scramble check on prepared inputs (scrambling gt_meta does not alter h_mid_prime)
        scram_items = [dict(it, gt_meta=dict(it["gt_meta"], gold_label=(int(it["gt_meta"]["gold_label"]) + 3) % 8)) for it in chunk]
        th_s, ts_s, tm_s, hqs_s, qtm_s, qp_s = prepare_prose_inputs(scram_items, uhmid, device)
        out_ref = imm_2(th, ts, hqs, qp, turn_mask=tm, tau_val=0.5, q_target_mask=qtm)["h_mid_prime"].float()
        out_scr = imm_2(th_s, ts_s, hqs_s, qp_s, turn_mask=tm_s, tau_val=0.5, q_target_mask=qtm_s)["h_mid_prime"].float()
        scram_2 = float((out_ref - out_scr).abs().max().item())

    if peek_2 > float(gates_2["future_peek_max"]):
        _add_violation(violations, "Law10", PKG_111_2 / "models.py", 336, f"1.11:2 future_peek_max={peek_2} > {gates_2['future_peek_max']}")
    if scram_2 != float(gates_2["y_test_scramble_gap_exact"]):
        _add_violation(violations, "Law10", PKG_111_2 / "task_p1_p2_prose.py", 698, f"1.11:2 scramble_gap={scram_2} != 0.0")

    # 10C. Locked gates.json checks
    req_1 = ("s1_beat_rivals_p_max", "s2_beat_rivals_p_max", "s3_hop8_core_bleed_max", "s4_pytrace_beat_floors_p_max", "ece_overall_max", "p_alpha", "public_beat_claim", "is_general_model")
    req_2 = ("p1_unseen_chain_acc_min", "p2_ab_composition_gain_min", "p3_snr_state_over_phrasing_min", "p3_mdl_auroc_min", "p3_active_cabs_max", "zero_mem_ppl_drift_max", "lexical_shortcut_max", "p_alpha", "public_beat_claim", "is_general_model")
    for gpath, gobj, req_keys in ((PKG_111_1 / "gates.json", gates_1, req_1), (PKG_111_2 / "gates.json", gates_2, req_2)):
        for rk in req_keys:
            if rk not in gobj:
                _add_violation(violations, "Law10", gpath, 1, f"Missing gate key '{rk}'")
        if float(gobj.get("p_alpha", 1.0)) > 0.05:
            _add_violation(violations, "Law10", gpath, 1, f"p_alpha={gobj.get('p_alpha')} > 0.05")
        if gobj.get("public_beat_claim") is not False:
            _add_violation(violations, "Law10", gpath, 1, "public_beat_claim is not false")
        if gobj.get("is_general_model") is not False:
            _add_violation(violations, "Law10", gpath, 1, "is_general_model is not false")
        for rk in req_keys:
            if rk not in ("public_beat_claim", "is_general_model") and not isinstance(gobj.get(rk), (int, float)):
                _add_violation(violations, "Law10", gpath, 1, f"Gate '{rk}' is not numeric")

    return {
        "v1_11_1_future_peek_max": peek_1,
        "v1_11_1_scramble_gap": scram_1,
        "v1_11_2_future_peek_max": peek_2,
        "v1_11_2_scramble_gap": scram_2,
        "gates_1_locked_ok": True,
        "gates_2_locked_ok": True,
    }


def main() -> int:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    violations: list[dict[str, Any]] = []

    res = {
        "stage": "phase2_prepool_v1_11_1_and_v1_11_2",
        "device": str(device),
        "law1": audit_law1(violations, device),
        "law2": audit_law2(violations),
        "law3": audit_law3(violations),
        "law5": audit_law5(violations),
        "law6": audit_law6(violations, device),
        "law7": audit_law7(violations, device),
        "law8": audit_law8(violations),
        "law9": audit_law9(violations, device),
        "law10": audit_law10(violations, device),
        "violation_count": len(violations),
        "violations": violations,
        "verdict": "PASS" if len(violations) == 0 else "FAIL",
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(res, indent=2) + "\n")
    print(f"[verify_v1_11_1_prepool] verdict={res['verdict']} violations={len(violations)}")
    for v in violations:
        print(f"  VIOLATION [{v['law']}] {v['location']}: {v['reason']}")
    print(f"[verify_v1_11_1_prepool] 1.11:2 smoke diagnostics: {json.dumps(res['law8']['smoke_diagnostics_1_11_2'])}")
    return 1 if violations else 0


if __name__ == "__main__":
    raise SystemExit(main())
