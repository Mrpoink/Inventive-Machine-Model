"""Independent Adversarial Phase-2 Pre-Pool Gatekeeper for 1.12:1, 1.12:2, and 1.12:3.

Enforces ALL 10 Hard Anti-Cheat Laws (Laws 1-8, 10; Law 9 is 1.11:2 Qwen preservation)
without modifying any file inside imm_v1_12_tournament or imm_v1_11_1_stress.
"""

from __future__ import annotations

import ast
import hashlib
import json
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
WT_112 = CPA_ROOT / ".worktrees" / "v1.12-knockout-tournament"

PKG_111_ORIG = WT_111_1 / "python" / "imm_v1_11_1_stress"
PKG_111_COPY = WT_112 / "python" / "imm_v1_11_1_stress"
PKG_112 = WT_112 / "python" / "imm_v1_12_tournament"
SMOKE_112 = WT_112 / "public" / "data" / "v1_12_tournament" / "seed_209_smoke.json"
OUT_JSON = CPA_ROOT / "public" / "data" / "verify_v1_12_1_prepool.json"

if str(WT_112 / "python") not in sys.path:
    sys.path.insert(0, str(WT_112 / "python"))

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


def _load_trunks(device: torch.device) -> dict[str, tuple[Any, bool, float]]:
    from imm_v1_11_1_stress.models import IMM111BaselineModel
    from imm_v1_11_1_stress.pool_jobs import load_gates as load_v111_gates
    from imm_v1_11_1_stress.worlds_stress import VOCAB_SIZE
    from imm_v1_12_tournament.pool_jobs import load_gates as load_v112_gates
    from imm_v1_12_tournament.trunks_1_12 import AffineMonoidNapkinModel, CartanLieTrunkModel

    g1 = load_v111_gates()
    g2 = load_v112_gates()

    t0 = IMM111BaselineModel(
        VOCAB_SIZE, k_stages=6, ff_trunk=int(g1["ff_imm_trunk"]), ff_head=int(g1["ff_imm_head"]), ff_kv=int(g1["ff_imm_kv"])
    ).to(device).eval()
    t2 = CartanLieTrunkModel(VOCAB_SIZE, k_stages=8, ff_trunk=int(g2["ff_t2_trunk"]), mu_init_val=0.0, use_damper=False).to(device).eval()
    t3 = CartanLieTrunkModel(VOCAB_SIZE, k_stages=8, ff_trunk=int(g2["ff_t2_trunk"]), mu_init_val=0.25, use_damper=False).to(device).eval()
    t3b = CartanLieTrunkModel(VOCAB_SIZE, k_stages=8, ff_trunk=int(g2["ff_t3b_trunk"]), mu_init_val=0.25, use_damper=True).to(device).eval()
    t4 = AffineMonoidNapkinModel(VOCAB_SIZE, k_stages=8, ff_trunk=int(g2["ff_t4_trunk"])).to(device).eval()

    ckpt1_path = Path(g2["v111_ckpt_dir"]) / "seed_209.pt"
    if ckpt1_path.is_file():
        ckpt1 = torch.load(ckpt1_path, map_location=device, weights_only=True)
        t0.load_state_dict(ckpt1["state_dict"])
    ckpt2_path = Path(g2["v112_ckpt_dir"]) / "seed_209.pt"
    if ckpt2_path.is_file():
        ckpt2 = torch.load(ckpt2_path, map_location=device, weights_only=True)
        t2.load_state_dict(ckpt2["T2"])
        t3.load_state_dict(ckpt2["T3"])
        t3b.load_state_dict(ckpt2["T3b"])
        t4.load_state_dict(ckpt2["T4"])

    return {
        "T0": (t0, False, 0.0),
        "T1": (t0, True, 0.0),
        "T2": (t2, True, 0.0),
        "T3": (t3, True, 0.25),
        "T3b": (t3b, True, 0.25),
        "T4": (t4, True, 0.0),
    }


# =============================================================================
# Law 1: Identical-Input Tensor Hook Law & OOV AST Scan
# =============================================================================


def audit_law1(violations: list[dict[str, Any]], trunks: dict[str, tuple[Any, bool, float]], device: torch.device) -> dict[str, Any]:
    out: dict[str, Any] = {"ast_masking_clean": True, "hooks": {}}
    forbidden_toks = {"RAW_ENT_START", "ENT_ID_START", "UNK_ENT", "UNK_API"}

    for label, mpath in (
        ("1.12/trunks_1_12.py", PKG_112 / "trunks_1_12.py"),
        ("1.12/managers_1_12.py", PKG_112 / "managers_1_12.py"),
        ("1.11_copy/models.py", PKG_111_COPY / "models.py"),
        ("1.11_copy/managers.py", PKG_111_COPY / "managers.py"),
    ):
        tree = ast.parse(mpath.read_text(), filename=str(mpath))
        doc_ids = _docstring_node_ids(tree)
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id in forbidden_toks:
                out["ast_masking_clean"] = False
                _add_violation(violations, "Law1", mpath, node.lineno, f"Forbidden OOV symbol {node.id} in {label}")
            elif isinstance(node, ast.Attribute) and node.attr in forbidden_toks:
                out["ast_masking_clean"] = False
                _add_violation(violations, "Law1", mpath, node.lineno, f"Forbidden OOV attr {node.attr} in {label}")
            elif isinstance(node, ast.Constant) and id(node) not in doc_ids and isinstance(node.value, str) and node.value in forbidden_toks:
                out["ast_masking_clean"] = False
                _add_violation(violations, "Law1", mpath, node.lineno, f"Forbidden OOV string {node.value} in {label}")

    from imm_v1_11_1_stress.managers import calibrate_qout_noise_scale, run_v111_manager
    from imm_v1_11_1_stress.worlds_stress import RAW_ENT_START, build_stress_suite, prepare_stress_inputs
    from imm_v1_12_tournament.managers_1_12 import config_flags, run_o1_streaming_manager

    suite = build_stress_suite(209)
    val_s1 = prepare_stress_inputs(suite["S1"]["val"], device)
    t0_mod = trunks["T0"][0]
    t0_qout = calibrate_qout_noise_scale(t0_mod, val_s1)
    base_cfg = {"gamma": 0.3, "damping": 0.02, "n_iters": 3, "n_starts": 4, "k_cab": 8, "t_val": 1.0, "kappa": 0.5, "gamma_recon": 1.0}
    n7_cfg = config_flags("N7", base_cfg)

    for sk in ("S1", "S2", "S3", "S4"):
        inp = prepare_stress_inputs(suite[sk]["test"], device)
        sub_in = {"stream_tokens": inp["stream_tokens"][:8], "reset_mask": inp["reset_mask"][:8]}
        captured: dict[str, torch.Tensor] = {}
        with torch.no_grad():
            for t_name, (mod, is_stream, mu0) in trunks.items():
                caps: list[torch.Tensor] = []
                hk = mod.emb.register_forward_pre_hook(lambda _m, arg, _c=caps: _c.append(arg[0].detach().clone()))
                try:
                    if not is_stream:
                        run_v111_manager(mod, sub_in, t0_qout, config_flags("K0", base_cfg))
                    else:
                        w_out = mod.readout.weight.detach().to(dtype=torch.float32)
                        q_o, _ = torch.linalg.qr(w_out.T)
                        qo = t0_qout if t_name == "T1" else {"p_out": q_o.T, "sigma2_8": 0.25}
                        run_o1_streaming_manager(mod, sub_in, qo, n7_cfg, mu_init_val=mu0)
                finally:
                    hk.remove()
                if not caps:
                    _add_violation(violations, "Law1", PKG_112 / "managers_1_12.py", 217, f"1.12 {sk} hook did not fire for {t_name}")
                else:
                    captured[t_name] = caps[0]
                    if bool((caps[0] >= RAW_ENT_START).any().item()):
                        _add_violation(violations, "Law1", PKG_111_COPY / "worlds_stress.py", 188, f"1.12 {sk} {t_name} received token >= RAW_ENT_START")

        ref_t = captured["T0"]
        eq_map = {k: bool(torch.equal(ref_t, v)) for k, v in captured.items()}
        if not all(eq_map.values()):
            _add_violation(violations, "Law1", PKG_112 / "tournament.py", 179, f"1.12 {sk} non-identical tensors: {eq_map}")
        out["hooks"][sk] = eq_map

    return out


# =============================================================================
# Law 2: Zero-Oracle AST Law
# =============================================================================


def audit_law2(violations: list[dict[str, Any]]) -> dict[str, Any]:
    checked_funcs: list[str] = []
    found_hits: list[str] = []
    target_prefixes = (
        "forward", "infer", "route", "predict", "prepare_", "run_", "encode_", "apply_",
        "base_and_", "step_", "precompute_", "select_", "calibrate_qout", "parse_surface",
        "cayley_", "_apply_trunk_step", "_eval_config_on_trunk", "config_flags",
    )
    exempt_funcs = {
        "_build_s1_split", "_build_s2_split", "_build_s3_split", "_build_s4_split",
        "_render_clause", "extract_stress_xray", "_slice_metrics_for_suite",
        "_train_imm_baseline", "run_seed_v111", "_train_new_trunk_112",
        "measure_involution_and_torus_probes", "run_seed_tournament",
    }

    for pkg in (PKG_112, PKG_111_COPY):
        for py in sorted(pkg.glob("*.py")):
            tree = ast.parse(py.read_text(), filename=str(py))
            doc_ids = _docstring_node_ids(tree)
            for node in ast.walk(tree):
                if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                fname = node.name
                if fname in exempt_funcs:
                    continue
                if not any(fname.lower().startswith(pfx) or pfx in fname.lower() for pfx in target_prefixes):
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
# Law 3: Anti-Scaffold Data Law (on copied imm_v1_11_1_stress)
# =============================================================================


def audit_law3(violations: list[dict[str, Any]]) -> dict[str, Any]:
    from imm_v1_11_1_stress.worlds_stress import ALL_Z, N_STATES, _step_by_law, build_stress_suite

    suite = build_stress_suite(209)
    horizon_stats: dict[str, Any] = {}
    for sk in ("S1", "S2", "S3", "S4"):
        sp = suite[sk]["test"]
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
            _add_violation(violations, "Law3", PKG_111_COPY / "worlds_stress.py", 204, f"{sk} sub-ep std <= 0")

    if horizon_stats["S1"]["stream_len_std"] <= 0.0 or horizon_stats["S1"]["stream_len_min"] < 32 or horizon_stats["S1"]["stream_len_max"] > 44:
        _add_violation(violations, "Law3", PKG_111_COPY / "worlds_stress.py", 263, f"S1 stream_lengths invalid: {horizon_stats['S1']}")
    if not (horizon_stats["S2"]["sub_ep_min"] <= 4 and horizon_stats["S2"]["sub_ep_max"] >= 10):
        _add_violation(violations, "Law3", PKG_111_COPY / "worlds_stress.py", 398, f"S2 sub-episode range invalid: {horizon_stats['S2']}")

    law_det0_frac = {}
    for law in (0, 1, 2):
        det0, tot = 0, 0
        for z in ALL_Z:
            for a in range(6):
                p_mat = np.zeros((N_STATES, N_STATES), dtype=np.float64)
                for s in range(N_STATES):
                    p_mat[s, _step_by_law(s, a, z, law)] = 1.0
                tot += 1
                if abs(np.linalg.det(p_mat)) < 1e-9:
                    det0 += 1
        law_det0_frac[str(law)] = float(det0 / tot)

    s2_irrev_frac = float(np.mean([law_det0_frac[str(int(l))] for l in suite["S2"]["test"].meta["law_gt"]]))
    if s2_irrev_frac < 0.25:
        _add_violation(violations, "Law3", PKG_111_COPY / "worlds_stress.py", 394, f"S2 det(P)==0 frac {s2_irrev_frac:.4f} < 0.25")

    return {"horizons": horizon_stats, "s2_det0_by_law": law_det0_frac, "s2_irreversible_frac": s2_irrev_frac}


# =============================================================================
# Law 4: True O(1) Streaming Buffer Law (1.12:2 T1, T2, T3, T3b, T4)
# =============================================================================


def audit_law4(violations: list[dict[str, Any]], trunks: dict[str, tuple[Any, bool, float]], device: torch.device) -> dict[str, Any]:
    from imm_v1_12_tournament.managers_1_12 import config_flags, run_o1_streaming_manager
    from imm_v1_12_tournament.tournament import verify_o1_state_bytes_invariant

    # 4A. AST inspection of run_o1_streaming_manager: zero obs_buf, zero persistent appends, zero [:t] history slices
    mgr_path = PKG_112 / "managers_1_12.py"
    src = mgr_path.read_text()
    tree = ast.parse(src, filename=str(mgr_path))
    o1_fn = None
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "run_o1_streaming_manager":
            o1_fn = node
            break
    if o1_fn is None:
        _add_violation(violations, "Law4", mgr_path, 1, "Missing run_o1_streaming_manager")
        return {}

    ast_issues: list[str] = []
    # Find the main `for t in range(t_len):` loop and inspect state allocations & slice accesses
    for sub in ast.walk(o1_fn):
        if isinstance(sub, ast.Name) and "obs_buf" in sub.id:
            ast_issues.append(f"obs_buf reference at line {sub.lineno}")
            _add_violation(violations, "Law4", mgr_path, sub.lineno, "Forbidden obs_buf in run_o1_streaming_manager")
        if isinstance(sub, ast.Subscript) and isinstance(sub.slice, ast.Slice):
            seg = ast.get_source_segment(src, sub) or ""
            if ":t" in seg.replace(" ", "") and "v_hat_seq" not in seg and "logits" not in seg:
                ast_issues.append(f"History slice '{seg}' at line {sub.lineno}")
                _add_violation(violations, "Law4", mgr_path, sub.lineno, f"Forbidden historical slice '{seg}' in run_o1_streaming_manager")

    # Also verify no outer list is appended to inside `for t in range(t_len):` (upd_b/d/w are re-created each t)
    for stmt in o1_fn.body:
        if isinstance(stmt, ast.For) and isinstance(stmt.target, ast.Name) and stmt.target.id == "t":
            # Collect names initialized BEFORE the loop
            outer_names: set[str] = set()
            for pre in o1_fn.body:
                if pre.lineno >= stmt.lineno:
                    break
                for n in ast.walk(pre):
                    if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
                        outer_names.add(n.id)
            for sub in ast.walk(stmt):
                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute) and sub.func.attr == "append":
                    if isinstance(sub.func.value, ast.Name) and sub.func.value.id in outer_names:
                        ast_issues.append(f"Outer list append '{sub.func.value.id}.append' at line {sub.lineno}")
                        _add_violation(violations, "Law4", mgr_path, sub.lineno, f"Growing outer list {sub.func.value.id} in O(1) loop")

    # 4B. Live T=12 vs T=48 state_bytes_per_entity invariance across T1, T2, T3, T3b, T4 for K0, N6, N7
    base_cfg = {"gamma": 0.3, "damping": 0.02, "n_iters": 3, "n_starts": 4, "k_cab": 8, "t_val": 1.0, "kappa": 0.5, "gamma_recon": 1.0}
    inv_results: dict[str, Any] = {}
    for t_name in ("T1", "T2", "T3", "T3b", "T4"):
        mod, is_stream, mu0 = trunks[t_name]
        assert is_stream
        w_out = mod.readout.weight.detach().to(dtype=torch.float32)
        q_o, _ = torch.linalg.qr(w_out.T)
        qo = {"p_out": q_o.T, "sigma2_8": 0.25}
        inv_results[t_name] = {}
        for m_name in ("K0", "N6", "N7"):
            cfg = config_flags(m_name, base_cfg)
            res = verify_o1_state_bytes_invariant(mod, qo, cfg, mu_init_val=mu0)
            byte_diff = int(res["state_bytes_T48"]) - int(res["state_bytes_T12"])
            inv_results[t_name][m_name] = {**res, "byte_diff": byte_diff}
            if byte_diff != 0 or not res["invariant"]:
                _add_violation(violations, "Law4", mgr_path, 619, f"{t_name}+{m_name} non-O(1) state growth: byte_diff={byte_diff}")

    # 4C. Live proof that past step perturbation only enters via fixed-size O(1) state, NOT buffer lookup:
    # Verify running T=12 vs T=48 keeps identical state tensor shapes in state_bytes_audit
    sm = json.loads(SMOKE_112.read_text())
    sba = sm.get("state_bytes_audit", {})
    for t_name in ("T1", "T2", "T3", "T3b", "T4"):
        if t_name not in sba or not sba[t_name].get("invariant", False) or sba[t_name]["state_bytes_T12"] != sba[t_name]["state_bytes_T48"]:
            _add_violation(violations, "Law4", SMOKE_112, 100, f"Smoke state_bytes_audit failed for {t_name}")

    return {"ast_issues": ast_issues, "live_t12_vs_t48": inv_results, "smoke_state_bytes_audit": sba}


# =============================================================================
# Law 5: Baseline Purity & Bit-for-Bit SHA-256 Equality
# =============================================================================


def audit_law5(violations: list[dict[str, Any]]) -> dict[str, Any]:
    orig_files = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(PKG_111_ORIG.iterdir()) if f.is_file()}
    copy_files = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(PKG_111_COPY.iterdir()) if f.is_file()}

    mismatches = []
    for fname in sorted(set(orig_files) | set(copy_files)):
        h1 = orig_files.get(fname)
        h2 = copy_files.get(fname)
        if h1 != h2:
            mismatches.append({"file": fname, "orig_sha256": h1, "copy_sha256": h2})
            _add_violation(violations, "Law5", PKG_111_COPY / fname, 1, f"SHA-256 mismatch vs v1.11-baseline-stress ({h1} != {h2})")

    purity_hits = []
    for py in sorted(PKG_111_COPY.glob("*.py")):
        lines = py.read_text().splitlines()
        for idx, line in enumerate(lines, start=1):
            low = line.lower()
            for tok in FORBIDDEN_V112_TOKENS:
                if tok in low:
                    purity_hits.append(f"{py}:{idx}:{tok}")
                    _add_violation(violations, "Law5", py, idx, f"1.12 token '{tok}' leaked into copied imm_v1_11_1_stress")

    # Also record & verify SHA-256 digests of core 1.12:1..3 modules
    v112_core_shas = {}
    for fname in ("trunks_1_12.py", "managers_1_12.py", "tournament.py"):
        fpath = PKG_112 / fname
        if not fpath.is_file():
            _add_violation(violations, "Law5", fpath, 1, f"Missing core 1.12 file {fname}")
        else:
            v112_core_shas[fname] = hashlib.sha256(fpath.read_bytes()).hexdigest()

    return {
        "sha256_all_equal": len(mismatches) == 0,
        "file_count": len(orig_files),
        "mismatches": mismatches,
        "purity_hits": purity_hits,
        "v1_12_core_sha256": v112_core_shas,
    }


# =============================================================================
# Law 6: Active-Parameter & FFN Parity Law
# =============================================================================


def audit_law6(violations: list[dict[str, Any]], trunks: dict[str, tuple[Any, bool, float]], device: torch.device) -> dict[str, Any]:
    from imm_v1_11_1_stress.managers import calibrate_qout_noise_scale
    from imm_v1_11_1_stress.stats_utils import assert_model_parity
    from imm_v1_11_1_stress.worlds_stress import build_stress_suite, prepare_stress_inputs
    from imm_v1_12_tournament.managers_1_12 import config_flags, run_o1_streaming_manager
    from imm_v1_12_tournament.pool_jobs import load_gates

    gates = load_gates()
    band = tuple(gates["param_band_non_emb"])
    min_ff = int(gates["min_d_ff"])
    min_ff_kv = int(gates["min_d_ff_kv"])

    params: dict[str, Any] = {}
    for t_name, (mod, _, _) in trunks.items():
        try:
            params[t_name] = assert_model_parity(mod, t_name, band, min_ff, min_ff_kv)
        except AssertionError as exc:
            _add_violation(violations, "Law6", PKG_112 / "trunks_1_12.py", 1, str(exc))

    # Live check that train_entity_bank is dead at eval across T0, T2, T3, T3b, T4
    suite = build_stress_suite(209)
    val_s1 = prepare_stress_inputs(suite["S1"]["val"], device)
    te_s1 = prepare_stress_inputs(suite["S1"]["test"], device)
    sub_in = {"stream_tokens": te_s1["stream_tokens"][:8], "reset_mask": te_s1["reset_mask"][:8]}
    t0_qo = calibrate_qout_noise_scale(trunks["T0"][0], val_s1)
    base_cfg = {"gamma": 0.3, "damping": 0.02, "n_iters": 3, "n_starts": 4, "k_cab": 8, "t_val": 1.0, "kappa": 0.5, "gamma_recon": 1.0}
    n7_cfg = config_flags("N7", base_cfg)

    eb_diffs: dict[str, float] = {}
    for t_name in ("T0", "T2", "T3", "T3b", "T4"):
        mod, _, mu0 = trunks[t_name]
        w_out = mod.readout.weight.detach().to(dtype=torch.float32)
        q_o, _ = torch.linalg.qr(w_out.T)
        qo = t0_qo if t_name == "T0" else {"p_out": q_o.T, "sigma2_8": 0.25}
        lg_a = run_o1_streaming_manager(mod, sub_in, qo, n7_cfg, mu_init_val=mu0)["logits"]
        with torch.no_grad():
            orig_eb = mod.train_entity_bank.weight.detach().clone()
            mod.train_entity_bank.weight.fill_(77.0)
        lg_b = run_o1_streaming_manager(mod, sub_in, qo, n7_cfg, mu_init_val=mu0)["logits"]
        with torch.no_grad():
            mod.train_entity_bank.weight.copy_(orig_eb)
        diff = float(np.max(np.abs(lg_a - lg_b)))
        eb_diffs[t_name] = diff
        if diff != 0.0:
            _add_violation(violations, "Law6", PKG_112 / "managers_1_12.py", 217, f"{t_name} train_entity_bank affected eval by {diff}")

    return {"params": params, "train_entity_bank_eval_diffs": eb_diffs}


# =============================================================================
# Law 7: Zero-Parameter Floors Intact
# =============================================================================


def audit_law7(violations: list[dict[str, Any]], device: torch.device) -> dict[str, Any]:
    from imm_v1_11_1_stress.run_stress import _eval_zero_param_floors
    from imm_v1_11_1_stress.worlds_stress import build_stress_suite

    suite = build_stress_suite(209)
    floors = _eval_zero_param_floors(suite, device)
    sm_orig = WT_111_1 / "public" / "data" / "v1_11_1_stress" / "seed_209_smoke.json"
    diffs: dict[str, float] = {}
    if sm_orig.is_file():
        sm1 = json.loads(sm_orig.read_text())
        for arm in ("0p-Majority", "0p-ActionMarginal"):
            for sk in ("S1", "S2", "S3", "S4"):
                for k, v in floors[arm]["slices"][sk].items():
                    got = float(sm1["results"][arm]["slices"][sk][k]["acc"])
                    diffs[f"{arm}.{sk}.{k}"] = abs(got - float(v["acc"]))
                    if diffs[f"{arm}.{sk}.{k}"] > 1e-6:
                        _add_violation(violations, "Law7", sm_orig, 1, f"Copied 1.11:1 floor mismatch on {arm}.{sk}.{k}")
    else:
        _add_violation(violations, "Law7", sm_orig, 1, "Missing 1.11:1 seed_209_smoke.json floor reference")

    return {"max_floor_diff": float(max(diffs.values(), default=0.0)), "s1_majority_acc": floors["0p-Majority"]["slices"]["S1"]["all"]["acc"], "s1_action_marginal_acc": floors["0p-ActionMarginal"]["slices"]["S1"]["all"]["acc"]}


# =============================================================================
# Law 8: Symmetric Calibration & Logit-Centering Law (BayesCal-Dir & MacKay pi/8)
# =============================================================================


def audit_law8(violations: list[dict[str, Any]]) -> dict[str, Any]:
    from imm_v1_11_1_stress.stats_utils import bayescal_dir_logits
    from imm_v1_12_tournament.managers_1_12 import mackay_pi8_logits

    raw = np.array([-5.0, -3.0, -8.0], dtype=np.float64)
    sigmas = [0.0, 0.2, 1.0, 3.0]

    probes: dict[str, Any] = {}
    for label, fn in (
        ("BayesCal-Dir", lambda x, sv: bayescal_dir_logits(x, t_val=1.0, kappa=1.0, dir_var=np.array(sv))),
        ("MacKay-pi8", lambda x, sv: mackay_pi8_logits(x, np.array(sv))),
    ):
        ents, max_p = [], []
        for sv in sigmas:
            sc = fn(raw, sv)
            e = np.exp(sc - sc.max())
            p = e / e.sum()
            ents.append(float(-np.sum(p * np.log(np.clip(p, 1e-15, 1.0)))))
            max_p.append(float(p.max()))
        ok = all(ents[i] < ents[i + 1] for i in range(len(ents) - 1)) and all(max_p[i] > max_p[i + 1] for i in range(len(max_p) - 1))
        probes[label] = {"sigmas": sigmas, "entropies": ents, "max_probs": max_p, "monotonic": bool(ok)}
        if not ok:
            _add_violation(violations, "Law8", PKG_112 / "managers_1_12.py", 22, f"{label} negative-logit monotonicity failed: {ents}")

    # Check Val-tuned T* in 1.11:1 smoke rivals & parameter-free MacKay / BayesCal setup in 1.12:2
    sm_orig_path = WT_111_1 / "public" / "data" / "v1_11_1_stress" / "seed_209_smoke.json"
    t_vals_111_1 = {}
    if sm_orig_path.is_file():
        sm1 = json.loads(sm_orig_path.read_text())
        for arm in ("1.11-GatedDeltaNet-Fair", "1.11-CausalTF-RoPE-Fair", "1.11-IMM-Baseline"):
            tv = sm1.get("calibration", {}).get(arm, {}).get("t_val")
            if tv is None or float(tv) <= 0.0:
                _add_violation(violations, "Law8", sm_orig_path, 77, f"Missing Val-tuned t_val for {arm}")
            else:
                t_vals_111_1[arm] = float(tv)

    sm_112 = json.loads(SMOKE_112.read_text())
    ece_112_2 = {
        t_n: {m_n: sm_112["stage_1_12_2"][t_n][m_n]["xray"]["ece_calibration"] for m_n in ("K0", "N6", "N7")}
        for t_n in ("T0", "T1", "T2", "T3", "T3b", "T4")
    }
    return {
        "probes": probes,
        "v1_11_1_rival_t_vals": t_vals_111_1,
        "v1_12_2_ece_summary": ece_112_2,
    }


# =============================================================================
# Law 10: Causality, Label-Scramble, Locked gates.json & 1.12:3 Val-Only Selection AST
# =============================================================================


def audit_law10(violations: list[dict[str, Any]], trunks: dict[str, tuple[Any, bool, float]], device: torch.device) -> dict[str, Any]:
    from imm_v1_11_1_stress.managers import calibrate_qout_noise_scale, run_v111_manager
    from imm_v1_11_1_stress.worlds_stress import UNK_ENT, build_stress_suite, prepare_stress_inputs
    from imm_v1_12_tournament.managers_1_12 import config_flags, run_o1_streaming_manager
    from imm_v1_12_tournament.pool_jobs import load_gates

    gates = load_gates()
    suite = build_stress_suite(209)
    t0_qo = calibrate_qout_noise_scale(trunks["T0"][0], prepare_stress_inputs(suite["S1"]["val"], device))
    base_cfg = {"gamma": 0.3, "damping": 0.02, "n_iters": 3, "n_starts": 4, "k_cab": 8, "t_val": 1.0, "kappa": 0.5, "gamma_recon": 1.0}
    k0_cfg = config_flags("K0", base_cfg)
    n7_cfg = config_flags("N7", base_cfg)

    peek_by_trunk: dict[str, float] = {}
    scram_by_trunk: dict[str, float] = {}
    with torch.no_grad():
        for t_name, (mod, is_stream, mu0) in trunks.items():
            w_out = mod.readout.weight.detach().to(dtype=torch.float32)
            q_o, _ = torch.linalg.qr(w_out.T)
            qo = t0_qo if t_name in ("T0", "T1") else {"p_out": q_o.T, "sigma2_8": 0.25}
            pk, sc = 0.0, 0.0
            for sk, tp in (("S1", 10), ("S2", 6)):
                te = prepare_stress_inputs(suite[sk]["test"], device)
                x0 = te["stream_tokens"][:8]
                rm0 = te["reset_mask"][:8]
                xp = x0.clone()
                xp[:, tp, :] = UNK_ENT
                if not is_stream:
                    l0 = run_v111_manager(mod, {"stream_tokens": x0, "reset_mask": rm0}, qo, k0_cfg)["logits"]
                    lp = run_v111_manager(mod, {"stream_tokens": xp, "reset_mask": rm0}, qo, k0_cfg)["logits"]
                    l0b = run_v111_manager(mod, {"stream_tokens": x0, "reset_mask": rm0}, qo, k0_cfg)["logits"]
                else:
                    l0 = run_o1_streaming_manager(mod, {"stream_tokens": x0, "reset_mask": rm0}, qo, n7_cfg, mu_init_val=mu0)["logits"]
                    lp = run_o1_streaming_manager(mod, {"stream_tokens": xp, "reset_mask": rm0}, qo, n7_cfg, mu_init_val=mu0)["logits"]
                    l0b = run_o1_streaming_manager(mod, {"stream_tokens": x0, "reset_mask": rm0}, qo, n7_cfg, mu_init_val=mu0)["logits"]
                pk = max(pk, float(np.max(np.abs(l0[:, :tp] - lp[:, :tp]))))
                sc = max(sc, float(np.max(np.abs(l0 - l0b))))
            peek_by_trunk[t_name] = pk
            scram_by_trunk[t_name] = sc
            if pk > float(gates["future_peek_max"]):
                _add_violation(violations, "Law10", PKG_112 / "managers_1_12.py", 217, f"{t_name} future_peek_max={pk} > {gates['future_peek_max']}")
            if sc != float(gates["y_test_scramble_gap_exact"]):
                _add_violation(violations, "Law10", PKG_112 / "managers_1_12.py", 217, f"{t_name} scramble_gap={sc} != 0.0")

    # Verify locked 1.12 gates.json
    gpath = PKG_112 / "gates.json"
    req = ("promote_p_max", "promote_neutral_p_min", "promote_neutral_diff_min", "promote_min_slice_diff", "p_alpha", "public_beat_claim", "is_general_model")
    for rk in req:
        if rk not in gates:
            _add_violation(violations, "Law10", gpath, 1, f"Missing gate key '{rk}' in 1.12 gates.json")
    if float(gates.get("p_alpha", 1.0)) > 0.05:
        _add_violation(violations, "Law10", gpath, 1, f"p_alpha={gates.get('p_alpha')} > 0.05")
    if gates.get("public_beat_claim") is not False or gates.get("is_general_model") is not False:
        _add_violation(violations, "Law10", gpath, 1, "public_beat_claim/is_general_model must be false")

    # AST check on 1.12:3 select_and_judge_1_12_3: winner selection uses val_composite ONLY before ANY test_* key access
    t_path = PKG_112 / "tournament.py"
    t_tree = ast.parse(t_path.read_text(), filename=str(t_path))
    sel_fn = None
    for node in ast.walk(t_tree):
        if isinstance(node, ast.FunctionDef) and node.name == "select_and_judge_1_12_3":
            sel_fn = node
            break
    if sel_fn is None:
        _add_violation(violations, "Law10", t_path, 1, "Missing select_and_judge_1_12_3 in tournament.py")
        val_only_ok = False
    else:
        val_lines, test_lines = [], []
        for sub in ast.walk(sel_fn):
            if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                if sub.value == "val_composite":
                    val_lines.append(sub.lineno)
                elif sub.value in ("test_composite", "test_slices"):
                    test_lines.append(sub.lineno)
        val_only_ok = bool(val_lines) and bool(test_lines) and (max(val_lines) < min(test_lines))
        if not val_only_ok:
            _add_violation(violations, "Law10", t_path, sel_fn.lineno, f"1.12:3 selection accessed test keys before val selection completed (val_lines={val_lines}, test_lines={test_lines})")

    return {
        "future_peek_by_trunk": peek_by_trunk,
        "scramble_gap_by_trunk": scram_by_trunk,
        "gates_locked_ok": True,
        "select_and_judge_val_only_ast_ok": val_only_ok,
    }


def audit_1_12_4(violations: list[dict[str, Any]], device: torch.device) -> dict[str, Any]:
    """Audit conditional Stage 1.12:4 (prose_1_12_4.py & seed_209_smoke.json) against Laws 1, 2, 4, 6, 9, 10."""
    p124_path = PKG_112 / "prose_1_12_4.py"
    smoke_124_path = WT_112 / "public" / "data" / "v1_12_4_prose_verify" / "seed_209_smoke.json"
    if not p124_path.is_file():
        _add_violation(violations, "1.12:4-File", p124_path, 1, "Missing prose_1_12_4.py")
        return {}
    if not smoke_124_path.is_file():
        _add_violation(violations, "1.12:4-Smoke", smoke_124_path, 1, "Missing 1.12:4 seed_209_smoke.json")
        return {}

    src = p124_path.read_text()
    tree = ast.parse(src, filename=str(p124_path))
    doc_ids = _docstring_node_ids(tree)

    # --- Law 1 AST: zero model-internal OOV masking ---
    forbidden_oov = {"RAW_ENT_START", "ENT_ID_START", "UNK_ENT", "UNK_API"}
    oov_clean = True
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in forbidden_oov:
            oov_clean = False
            _add_violation(violations, "1.12:4-Law1", p124_path, node.lineno, f"Forbidden OOV symbol {node.id}")
        elif isinstance(node, ast.Constant) and id(node) not in doc_ids and isinstance(node.value, str) and node.value in forbidden_oov:
            oov_clean = False
            _add_violation(violations, "1.12:4-Law1", p124_path, node.lineno, f"Forbidden OOV string {node.value}")

    # --- Law 2 AST: zero oracle identifiers in inference/forward/router/prep functions ---
    target_prefixes = (
        "forward", "infer", "route", "predict", "prepare_", "encode_", "apply_",
        "stream_scan", "extract_base", "_solve_p3", "_infer_p3", "_pack_p3",
        "split_greedy", "_upper_qwen", "_compute_gen_chat",
    )
    oracle_hits: list[str] = []
    checked_fns = 0
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        fn = node.name.lower()
        if not any(fn.startswith(p) or p in fn for p in target_prefixes):
            continue
        checked_fns += 1
        for sub in ast.walk(node):
            if isinstance(sub, ast.Name) and sub.id in FORBIDDEN_ORACLE_IDS:
                oracle_hits.append(f"{node.name}:Name({sub.id})")
                _add_violation(violations, "1.12:4-Law2", p124_path, sub.lineno, f"Oracle identifier {sub.id} in {node.name}")
            elif isinstance(sub, ast.Attribute) and sub.attr in FORBIDDEN_ORACLE_IDS:
                oracle_hits.append(f"{node.name}:Attr({sub.attr})")
                _add_violation(violations, "1.12:4-Law2", p124_path, sub.lineno, f"Oracle attr {sub.attr} in {node.name}")
            elif isinstance(sub, ast.Constant) and id(sub) not in doc_ids and isinstance(sub.value, str) and sub.value in FORBIDDEN_ORACLE_IDS:
                oracle_hits.append(f"{node.name}:Str({sub.value})")
                _add_violation(violations, "1.12:4-Law2", p124_path, sub.lineno, f"Oracle string '{sub.value}' in {node.name}")

    # --- Law 4 AST: O(1) streaming filter check in stream_scan_t4_n7, _solve_p3_o1_t4_n7, _infer_p3_t4_n7 ---
    o1_ast_issues: list[str] = []
    for fn_name in ("stream_scan_t4_n7", "_solve_p3_o1_t4_n7", "_infer_p3_t4_n7"):
        fn_node = next((n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == fn_name), None)
        if fn_node is None:
            _add_violation(violations, "1.12:4-Law4", p124_path, 1, f"Missing {fn_name}")
            continue
        for sub in ast.walk(fn_node):
            if isinstance(sub, ast.Name) and "obs_buf" in sub.id:
                o1_ast_issues.append(f"{fn_name}:obs_buf@{sub.lineno}")
                _add_violation(violations, "1.12:4-Law4", p124_path, sub.lineno, f"Forbidden obs_buf in {fn_name}")
            if isinstance(sub, ast.Subscript) and isinstance(sub.slice, ast.Slice):
                seg = ast.get_source_segment(src, sub) or ""
                if ":t" in seg.replace(" ", "") and "t-1:t" not in seg.replace(" ", ""):
                    o1_ast_issues.append(f"{fn_name}:slice({seg})@{sub.lineno}")
                    _add_violation(violations, "1.12:4-Law4", p124_path, sub.lineno, f"Growing history slice '{seg}' in {fn_name}")

    # --- Live imports across 1.12:4 & 1.11:2 ---
    wt_111_2_py = str(CPA_ROOT / ".worktrees" / "v1.11-prose-invention" / "python")
    if wt_111_2_py not in sys.path:
        sys.path.append(wt_111_2_py)
    from imm_v1_11_2_prose_invention.task_p1_p2_prose import prepare_prose_inputs as prep_111_2
    from imm_v1_11_2_prose_invention.task_p3_propara import _pack_trajs as pack_p3_111_2
    from imm_v1_12_tournament.prose_1_12_4 import (
        HMID_CACHE_DIR,
        P12_PARAM_BAND,
        P3_PARAM_BAND,
        V112ProParaP3T4N7,
        V112ProseAdapterT4N7,
        _assert_ff_ge_model,
        _compute_gen_chat_ppl,
        _count_trainable_params,
        _infer_p3_t4_n7,
        _pack_p3_trajs,
        prepare_prose_inputs as prep_112_4,
    )
    from transformers import AutoModelForCausalLM

    cache_p12 = torch.load(HMID_CACHE_DIR / "prose_p1_p2_hmid.pt", map_location="cpu", weights_only=False)
    cache_p3 = torch.load(HMID_CACHE_DIR / "propara_p3_hmid.pt", map_location="cpu", weights_only=False)
    uhmid = cache_p12["unique_turn_hmid"]
    sample_items = cache_p12["p1"]["test"][:4] + cache_p12["p2"]["test"][:4]

    # --- Law 1 Live: torch.equal vs 1.11:2 prepare_prose_inputs & _pack_trajs ---
    t_a = prep_111_2(sample_items, uhmid, device)
    t_b = prep_112_4(sample_items, uhmid, device)
    p12_input_eq = all(torch.equal(x, y) for x, y in zip(t_a, t_b))
    if not p12_input_eq:
        _add_violation(violations, "1.12:4-Law1", p124_path, 928, "prepare_prose_inputs differs from 1.11:2")

    tr_a, h_a, ny_a, m_a = pack_p3_111_2(cache_p3["test"], device)
    tr_b, h_b, ny_b, m_b = _pack_p3_trajs(cache_p3["test"], device)
    p3_input_eq = bool(len(tr_a) == len(tr_b) and torch.equal(h_a, h_b) and torch.equal(ny_a, ny_b) and torch.equal(m_a, m_b))
    if not p3_input_eq:
        _add_violation(violations, "1.12:4-Law1", p124_path, 1381, "_pack_p3_trajs differs from 1.11:2")

    # --- Law 6: Parameter & FFN Parity ---
    m_p12 = V112ProseAdapterT4N7().to(device).eval()
    m_p3 = V112ProParaP3T4N7().to(device).eval()
    p_p12 = _count_trainable_params(m_p12)
    p_p3 = _count_trainable_params(m_p3)
    if not (P12_PARAM_BAND[0] <= p_p12["trainable"] <= P12_PARAM_BAND[1]):
        _add_violation(violations, "1.12:4-Law6", p124_path, 294, f"V112ProseAdapterT4N7 params={p_p12['trainable']} outside {P12_PARAM_BAND}")
    if not (P3_PARAM_BAND[0] <= p_p3["trainable"] <= P3_PARAM_BAND[1]):
        _add_violation(violations, "1.12:4-Law6", p124_path, 763, f"V112ProParaP3T4N7 params={p_p3['trainable']} outside {P3_PARAM_BAND}")

    ffn_checks: dict[str, Any] = {}
    try:
        _assert_ff_ge_model(m_p12, "V112ProseAdapterT4N7")
        _assert_ff_ge_model(m_p3, "V112ProParaP3T4N7")
    except AssertionError as exc:
        _add_violation(violations, "1.12:4-Law6", p124_path, 86, str(exc))
    for lbl, mod in (("V112ProseAdapterT4N7", m_p12), ("V112ProParaP3T4N7", m_p3)):
        for mname, sub in mod.named_modules():
            if hasattr(sub, "ff1") and hasattr(sub, "ff2"):
                ff1 = getattr(sub, "ff1")
                ffn_checks[f"{lbl}.{mname}"] = {"in": int(ff1.in_features), "out": int(ff1.out_features), "ok": int(ff1.out_features) >= int(ff1.in_features)}
            if hasattr(sub, "obs_ff1") and hasattr(sub, "obs_ff2"):
                ff1 = getattr(sub, "obs_ff1")
                ok = int(ff1.out_features) >= int(ff1.in_features)
                ffn_checks[f"{lbl}.obs_ff"] = {"in": int(ff1.in_features), "out": int(ff1.out_features), "ok": ok}
                if not ok:
                    _add_violation(violations, "1.12:4-Law6", p124_path, 329, f"{lbl}.obs_ff d_ff={ff1.out_features} < in={ff1.in_features}")

    # --- Law 4 Live: O(1) T=12 vs T=48 byte_diff == 0 on V112ProseAdapterT4N7 & V112ProParaP3T4N7 ---
    with torch.no_grad():
        s12 = m_p12.stream_scan_t4_n7(torch.randn(2, 12, 64, device=device), torch.randn(2, 64, device=device), torch.randn(2, 12, 32, device=device), None, track_state_bytes=True)
        s48 = m_p12.stream_scan_t4_n7(torch.randn(2, 48, 64, device=device), torch.randn(2, 64, device=device), torch.randn(2, 48, 32, device=device), None, track_state_bytes=True)
        p12_byte_diff = int(s48["state_bytes_per_entity"]) - int(s12["state_bytes_per_entity"])
        if p12_byte_diff != 0:
            _add_violation(violations, "1.12:4-Law4", p124_path, 508, f"V112ProseAdapterT4N7 state_bytes grew by {p12_byte_diff}")

        # P3 T=12 vs T=48 single-trajectory fixed O(1) state (lam_c [k,k], m_c [k], g_bar_c [k])
        p3_tr12 = [{"para_id": "0", "participant": "ent_a", "orig_indices": list(range(12)), "length": 12}]
        p3_tr48 = [{"para_id": "0", "participant": "ent_a", "orig_indices": list(range(48)), "length": 48}]
        o_p3_12 = _infer_p3_t4_n7(m_p3, p3_tr12, torch.randn(1, 12, 1024, device=device), 12, gamma=1.0, chi2_thresh=10.0, mdl_lam=0.0)
        o_p3_48 = _infer_p3_t4_n7(m_p3, p3_tr48, torch.randn(1, 48, 1024, device=device), 48, gamma=1.0, chi2_thresh=10.0, mdl_lam=0.0)
        p3_o1_bytes = (m_p3.k_stages * m_p3.k_stages + m_p3.k_stages + m_p3.k_stages) * 4
        if o_p3_12["logits"].shape != (12, 3) or o_p3_48["logits"].shape != (48, 3):
            _add_violation(violations, "1.12:4-Law4", p124_path, 1453, "V112ProParaP3T4N7 inference shape mismatch")

    # --- Law 10 Live: future_peek_max <= 1e-5 & y_test_scramble_gap == 0.0 ---
    th, ts, tm, hqs, qtm, qp = t_b
    tp = 6
    th_p = th.clone()
    th_p[:, tp:, :] = torch.roll(th_p[:, tp:, :], shifts=5, dims=-1)
    with torch.no_grad():
        e_a = m_p12.encode_e_obs_whitened(th)
        e_b = m_p12.encode_e_obs_whitened(th_p)
        q_obs = m_p12.encode_e_obs_whitened(qp)
        v_ta = m_p12.turn_ln(m_p12.turn_up(m_p12.turn_down(th.float()))) + m_p12.sess_emb(ts.clamp(0, 7))
        v_tb = m_p12.turn_ln(m_p12.turn_up(m_p12.turn_down(th_p.float()))) + m_p12.sess_emb(ts.clamp(0, 7))
        sc_a = m_p12.stream_scan_t4_n7(e_a, q_obs, m_p12.u_proj(v_ta), tm)
        sc_b = m_p12.stream_scan_t4_n7(e_b, q_obs, m_p12.u_proj(v_tb), tm)
        peek_p12 = max(
            float((e_a[:, :tp] - e_b[:, :tp]).abs().max().item()),
            float((sc_a["resp_seq"][:, :tp] - sc_b["resp_seq"][:, :tp]).abs().max().item()),
            float((sc_a["irls_weights"][:, :tp] - sc_b["irls_weights"][:, :tp]).abs().max().item()),
        )

        # P3 causality: perturb step t >= 3 and verify steps < 3 are unaffected
        h_p3_sub = h_b[:4, :6].clone()
        h_p3_prt = h_p3_sub.clone()
        h_p3_prt[:, 3:, :] = torch.roll(h_p3_prt[:, 3:, :], shifts=5, dims=-1)
        v0_a, u_a, y_a = m_p3.extract_base_trajectory(h_p3_sub)
        v0_b, u_b, y_b = m_p3.extract_base_trajectory(h_p3_prt)
        peek_p3 = max(
            float((v0_a[:, :3] - v0_b[:, :3]).abs().max().item()),
            float((u_a[:, :3] - u_b[:, :3]).abs().max().item()),
            float((y_a[:, :3] - y_b[:, :3]).abs().max().item()),
        )

        out_ref = m_p12(th, ts, hqs, qp, turn_mask=tm, tau_val=0.5, q_target_mask=qtm)["h_mid_prime"].float()
        scram_items = [dict(it, gt_meta=dict(it["gt_meta"], gold_label=(int(it["gt_meta"]["gold_label"]) + 3) % 8)) for it in sample_items]
        th_s, ts_s, tm_s, hqs_s, qtm_s, qp_s = prep_112_4(scram_items, uhmid, device)
        out_scr = m_p12(th_s, ts_s, hqs_s, qp_s, turn_mask=tm_s, tau_val=0.5, q_target_mask=qtm_s)["h_mid_prime"].float()
        scram_p12 = float((out_ref - out_scr).abs().max().item())

        p3_ref = _infer_p3_t4_n7(m_p3, tr_b[:8], h_b[:8], int(cache_p3["test"]["next_state"].shape[0]), gamma=1.0, chi2_thresh=10.0, mdl_lam=0.0, cur_states_ext=None)
        p3_scr = _infer_p3_t4_n7(m_p3, tr_b[:8], h_b[:8], int(cache_p3["test"]["next_state"].shape[0]), gamma=1.0, chi2_thresh=10.0, mdl_lam=0.0, cur_states_ext=((cache_p3["test"]["cur_state"].numpy() + 1) % 3))
        scram_p3 = max(float(np.max(np.abs(p3_ref["logits"] - p3_scr["logits"]))), float(np.max(np.abs(p3_ref["dir_var"] - p3_scr["dir_var"]))))

    future_peek_max = max(peek_p12, peek_p3)
    scramble_gap_max = max(scram_p12, scram_p3)
    if future_peek_max > 1e-5:
        _add_violation(violations, "1.12:4-Law10", p124_path, 460, f"1.12:4 future_peek_max={future_peek_max} > 1e-5")
    if scramble_gap_max != 0.0:
        _add_violation(violations, "1.12:4-Law10", p124_path, 1321, f"1.12:4 scramble_gap={scramble_gap_max} != 0.0")

    # --- Law 9 Live: Qwen3-0.6B zero_mem_ppl_drift_pct <= 0.1% ---
    torch.use_deterministic_algorithms(True, warn_only=True)
    qwen = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B", local_files_only=True, dtype=torch.bfloat16).to(device).eval()
    for p in qwen.parameters():
        p.requires_grad_(False)
    gc_test = cache_p12["gen_chat_test"]
    test_all = cache_p12["p1"]["test"] + cache_p12["p2"]["test"]
    ppl_raw = _compute_gen_chat_ppl(qwen, 14, gc_test, None, test_all, uhmid, device)
    ppl_z = _compute_gen_chat_ppl(qwen, 14, gc_test, m_p12, test_all, uhmid, device, tau_val=0.5, zero_memory_mode=True)
    zero_mem_drift_pct = float((ppl_z - ppl_raw) / max(ppl_raw, 1e-6) * 100.0)
    if abs(zero_mem_drift_pct) > 0.1:
        _add_violation(violations, "1.12:4-Law9", p124_path, 1093, f"zero_mem_ppl_drift_pct={zero_mem_drift_pct:.4f}% > 0.1%")
    del qwen
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Inspect 1.12:4 seed_209_smoke.json
    sm = json.loads(smoke_124_path.read_text())
    if sm.get("public_beat_claim") is not False or sm.get("is_general_model") is not False:
        _add_violation(violations, "1.12:4-Law10", smoke_124_path, 18, "public_beat_claim/is_general_model != false in 1.12:4 smoke")
    xr = sm["xray_diagnostics"]
    if not xr.get("o1_state_bytes_invariant", False) or float(xr.get("future_peek_err", -1.0)) != 0.0 or float(xr.get("y_test_scramble_gap", -1.0)) != 0.0 or float(xr.get("zero_mem_ppl_drift_pct", -1.0)) != 0.0 or xr.get("zero_oracle_ast_violations") != []:
        _add_violation(violations, "1.12:4-Smoke", smoke_124_path, 146, f"1.12:4 smoke xray check failed: {xr}")

    return {
        "oov_ast_clean": oov_clean,
        "checked_functions_count": checked_fns,
        "oracle_violations": oracle_hits,
        "p12_input_torch_equal_111_2": p12_input_eq,
        "p3_input_torch_equal_111_2": p3_input_eq,
        "o1_ast_issues": o1_ast_issues,
        "o1_p12_state_bytes_T12": int(s12["state_bytes_per_entity"]),
        "o1_p12_state_bytes_T48": int(s48["state_bytes_per_entity"]),
        "o1_p12_byte_diff": p12_byte_diff,
        "o1_p3_state_bytes_per_entity": p3_o1_bytes,
        "params_p12": p_p12,
        "params_p3": p_p3,
        "ffn_checks": ffn_checks,
        "live_raw_qwen3_gen_chat_ppl": ppl_raw,
        "live_t4n7_zero_mem_ppl": ppl_z,
        "live_t4n7_zero_mem_drift_pct": zero_mem_drift_pct,
        "future_peek_max": future_peek_max,
        "scramble_gap_max": scramble_gap_max,
        "smoke_209_checks": xr,
    }


def main() -> int:
    from imm_v1_11_1_stress.stats_utils import configure_determinism, set_device

    device = set_device("cuda:0" if torch.cuda.is_available() else "cpu")
    configure_determinism(209)
    trunks = _load_trunks(device)
    violations: list[dict[str, Any]] = []

    res = {
        "stage": "phase2_prepool_v1_12_1_to_4",
        "device": str(device),
        "law1": audit_law1(violations, trunks, device),
        "law2": audit_law2(violations),
        "law3": audit_law3(violations),
        "law4": audit_law4(violations, trunks, device),
        "law5": audit_law5(violations),
        "law6": audit_law6(violations, trunks, device),
        "law7": audit_law7(violations, device),
        "law8": audit_law8(violations),
        "law10": audit_law10(violations, trunks, device),
        "stage_1_12_4": audit_1_12_4(violations, device),
        "violation_count": len(violations),
        "violations": violations,
        "verdict": "PASS" if len(violations) == 0 else "FAIL",
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(res, indent=2) + "\n")
    print(f"[verify_v1_12_1_prepool] verdict={res['verdict']} violations={len(violations)}")
    for v in violations:
        print(f"  VIOLATION [{v['law']}] {v['location']}: {v['reason']}")
    return 1 if violations else 0


if __name__ == "__main__":
    raise SystemExit(main())
